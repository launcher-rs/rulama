/*
 * rulama-sys — 基于 llama.cpp 的 C ABI 实现（shim）。
 *
 * 职责：
 *   - 把 llama.cpp 的 C++ 异常统一捕获为错误码 + 线程局部错误信息；
 *   - 把句柄 / 字符串 / 数组的所有权规则收敛到 capi.h 的约定；
 *   - 屏蔽 llama.cpp C API 的版本差异（如新版 llama_process + llama_batch_ext）。
 */

#include "capi.h"

#include <algorithm>
#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <fstream>
#include <string>
#include <vector>

#include "ggml-backend.h"
#include "llama.h"

namespace {

/* 线程局部错误信息：仅在同一线程的下一次 rulama_* 调用前有效。 */
thread_local std::string g_last_error;

void set_error(const std::string & msg) {
    g_last_error = msg;
}

void clear_error() {
    g_last_error.clear();
}

/* malloc 分配一份 NUL 结尾的字符串副本（交给调用方用 rulama_free_string 释放）。 */
char * dup_cstr(const std::string & s) {
    char * p = static_cast<char *>(std::malloc(s.size() + 1));
    if (!p) {
        return nullptr;
    }
    std::memcpy(p, s.data(), s.size());
    p[s.size()] = '\0';
    return p;
}

/* JSON 字符串转义（UTF-8 字节原样保留，控制字符与引号/反斜杠转义）。 */
std::string json_escape(const char * data, size_t len) {
    std::string out;
    out.reserve(len + 8);
    for (size_t i = 0; i < len; ++i) {
        const unsigned char c = static_cast<unsigned char>(data[i]);
        switch (c) {
            case '"': out += "\\\""; break;
            case '\\': out += "\\\\"; break;
            case '\b': out += "\\b"; break;
            case '\f': out += "\\f"; break;
            case '\n': out += "\\n"; break;
            case '\r': out += "\\r"; break;
            case '\t': out += "\\t"; break;
            default:
                if (c < 0x20) {
                    char buf[8];
                    std::snprintf(buf, sizeof(buf), "\\u%04x", static_cast<unsigned>(c));
                    out += buf;
                } else {
                    out += static_cast<char>(c);
                }
                break;
        }
    }
    return out;
}

std::string json_str(const std::string & s) {
    return "\"" + json_escape(s.data(), s.size()) + "\"";
}

std::string json_cstr(const char * s) {
    return s ? json_str(std::string(s)) : std::string("null");
}

const char * device_type_name(enum ggml_backend_dev_type t) {
    switch (t) {
        case GGML_BACKEND_DEVICE_TYPE_CPU:  return "cpu";
        case GGML_BACKEND_DEVICE_TYPE_GPU:  return "gpu";
        case GGML_BACKEND_DEVICE_TYPE_IGPU: return "igpu";
        case GGML_BACKEND_DEVICE_TYPE_ACCEL: return "accel";
        case GGML_BACKEND_DEVICE_TYPE_META: return "meta";
        default: return "unknown";
    }
}

bool device_is_gpu(ggml_backend_dev_t dev) {
    if (!dev) {
        return false;
    }
    const enum ggml_backend_dev_type t = ggml_backend_dev_type(dev);
    return t == GGML_BACKEND_DEVICE_TYPE_GPU || t == GGML_BACKEND_DEVICE_TYPE_IGPU;
}

/* 自动模式下选择空闲显存最大的 GPU 设备；没有 GPU 返回 nullptr。 */
ggml_backend_dev_t pick_best_gpu_device() {
    ggml_backend_dev_t best = nullptr;
    size_t best_free = 0;
    const size_t n = ggml_backend_dev_count();
    for (size_t i = 0; i < n; ++i) {
        ggml_backend_dev_t dev = ggml_backend_dev_get(i);
        if (!device_is_gpu(dev)) {
            continue;
        }
        size_t free_b = 0, total_b = 0;
        ggml_backend_dev_memory(dev, &free_b, &total_b);
        if (!best || free_b > best_free) {
            best = dev;
            best_free = free_b;
        }
    }
    return best;
}

/* 读取模型文件大小（字节）；失败返回 0。 */
uint64_t file_size_bytes(const char * path) {
    std::ifstream in(path, std::ios::binary | std::ios::ate);
    if (!in) {
        return 0;
    }
    const std::streamoff size = in.tellg();
    return size > 0 ? static_cast<uint64_t>(size) : 0;
}

/*
 * 按空闲显存估算可卸载的层数，返回 llama_model_params.n_gpu_layers 的取值：
 *   -1 表示全部层上 GPU；0 表示纯 CPU；正数表示卸载前 N 层。
 *
 * 估算方法：用 vocab_only 轻量加载读出 n_layer，按 模型文件大小 / n_layer
 * 作为单层平均权重（含非层权重，偏保守），预留 15% 显存给 KV/计算缓冲。
 * 探测失败或驱动不报告显存时返回 -1（交给 llama.cpp 尝试全量卸载）。
 */
/* ---- 日志过滤回调 ---- */
std::atomic<int> g_log_level{static_cast<int>(GGML_LOG_LEVEL_INFO)};
std::atomic<bool> g_log_cont{false};

void rulama_log_callback(enum ggml_log_level level, const char * text, void * /*user_data*/) {
    if (!text) {
        return;
    }
    const int min_level = g_log_level.load(std::memory_order_relaxed);
    if (min_level <= static_cast<int>(GGML_LOG_LEVEL_NONE)) {
        return; /* 关闭全部日志 */
    }
    if (level == GGML_LOG_LEVEL_CONT) {
        /* 续行：仅当上一行已输出时才输出，避免残留半行。 */
        if (g_log_cont.load(std::memory_order_relaxed)) {
            std::fputs(text, stderr);
            std::fflush(stderr);
        }
        return;
    }
    if (static_cast<int>(level) < min_level) {
        g_log_cont.store(false, std::memory_order_relaxed);
        return;
    }
    g_log_cont.store(true, std::memory_order_relaxed);
    std::fputs(text, stderr);
    std::fflush(stderr);
}

int32_t estimate_gpu_layers(const char * path,
                            const llama_model_params & base_mp,
                            ggml_backend_dev_t gpu_dev,
                            int32_t requested_gpu_layers) {
    if (requested_gpu_layers >= 0) {
        return requested_gpu_layers;
    }
    size_t free_b = 0, total_b = 0;
    ggml_backend_dev_memory(gpu_dev, &free_b, &total_b);
    if (free_b == 0) {
        return -1;
    }

    llama_model_params probe_mp = base_mp;
    probe_mp.vocab_only = true;
    probe_mp.n_gpu_layers = 0;
    probe_mp.devices = nullptr;
    probe_mp.check_tensors = false;
    llama_model * probe = llama_model_load_from_file(path, probe_mp);
    if (!probe) {
        return -1;
    }
    const int32_t n_layer = llama_model_n_layer(probe);
    llama_model_free(probe);
    if (n_layer <= 0) {
        return -1;
    }

    const uint64_t file_size = file_size_bytes(path);
    if (file_size == 0) {
        return -1;
    }
    const uint64_t per_layer = std::max<uint64_t>(file_size / static_cast<uint64_t>(n_layer), 1);
    const uint64_t usable = static_cast<uint64_t>(static_cast<double>(free_b) * 0.85);

    if (usable >= file_size) {
        return -1; /* 权重能整体放进显存 */
    }
    const uint64_t layers = usable / per_layer;
    if (layers == 0) {
        return 0;
    }
    if (layers >= static_cast<uint64_t>(n_layer)) {
        return -1;
    }
    return static_cast<int32_t>(layers);
}

} // namespace

/* 句柄的真实定义（C++ 侧持有上游对象与必要的附加状态）。 */
struct rulama_model {
    llama_model * ptr = nullptr;
    std::string path;
};

struct rulama_context {
    llama_context * ptr = nullptr;
    const rulama_model * model = nullptr;
};

struct rulama_sampler {
    llama_sampler * ptr = nullptr;
};

extern "C" {

/* ------------------------------------------------------------------ */
/* 错误与内存释放                                                      */
/* ------------------------------------------------------------------ */

const char * rulama_last_error(void) {
    return g_last_error.empty() ? nullptr : g_last_error.c_str();
}

void rulama_free_string(char * s) {
    std::free(s);
}

void rulama_free_tokens(int32_t * tokens) {
    std::free(tokens);
}

void rulama_free_floats(float * data) {
    std::free(data);
}

/* ------------------------------------------------------------------ */
/* 后端初始化                                                          */
/* ------------------------------------------------------------------ */

void rulama_backend_init(void) {
    try {
        llama_backend_init();
    } catch (...) {
        /* 初始化失败没有可传播的途径；后续模型加载会给出具体错误。 */
    }
}

void rulama_backend_free(void) {
    try {
        llama_backend_free();
    } catch (...) {
    }
}

int rulama_log_set(int32_t level) {
    clear_error();
    if (level < RULAMA_LOG_LEVEL_NONE || level > RULAMA_LOG_LEVEL_ERROR) {
        set_error("rulama_log_set: 日志级别非法（应为 0..4）");
        return -1;
    }
    g_log_level.store(level, std::memory_order_relaxed);
    g_log_cont.store(false, std::memory_order_relaxed);
    llama_log_set(rulama_log_callback, nullptr);
    return 0;
}

const char * rulama_system_info(void) {
    return llama_print_system_info();
}

int rulama_devices_json(char ** out_json) {
    clear_error();
    if (!out_json) {
        set_error("rulama_devices_json: out_json 为 NULL");
        return -1;
    }
    *out_json = nullptr;
    try {
        llama_backend_init();
        std::string js = "[";
        const size_t n = ggml_backend_dev_count();
        bool first = true;
        for (size_t i = 0; i < n; ++i) {
            ggml_backend_dev_t dev = ggml_backend_dev_get(i);
            if (!dev) {
                continue;
            }
            size_t free_b = 0, total_b = 0;
            ggml_backend_dev_memory(dev, &free_b, &total_b);
            if (!first) {
                js += ",";
            }
            first = false;
            js += "{";
            js += "\"index\":" + std::to_string(static_cast<unsigned long long>(i));
            js += ",\"name\":" + json_cstr(ggml_backend_dev_name(dev));
            js += ",\"description\":" + json_cstr(ggml_backend_dev_description(dev));
            js += ",\"type\":" + json_str(device_type_name(ggml_backend_dev_type(dev)));
            js += ",\"free_bytes\":" + std::to_string(static_cast<unsigned long long>(free_b));
            js += ",\"total_bytes\":" + std::to_string(static_cast<unsigned long long>(total_b));
            js += "}";
        }
        js += "]";
        char * out = dup_cstr(js);
        if (!out) {
            set_error("rulama_devices_json: 内存分配失败");
            return -1;
        }
        *out_json = out;
        return 0;
    } catch (const std::exception & e) {
        set_error(std::string("rulama_devices_json 异常：") + e.what());
        return -1;
    } catch (...) {
        set_error("rulama_devices_json 异常：未知错误");
        return -1;
    }
}

int32_t rulama_device_find(const char * name) {
    clear_error();
    if (!name) {
        set_error("rulama_device_find: name 为 NULL");
        return -1;
    }
    try {
        llama_backend_init();
        const size_t n = ggml_backend_dev_count();
        /* 先精确匹配 name，再匹配 description。 */
        for (size_t i = 0; i < n; ++i) {
            ggml_backend_dev_t dev = ggml_backend_dev_get(i);
            const char * dev_name = dev ? ggml_backend_dev_name(dev) : nullptr;
            if (dev_name && std::strcmp(dev_name, name) == 0) {
                return static_cast<int32_t>(i);
            }
        }
        for (size_t i = 0; i < n; ++i) {
            ggml_backend_dev_t dev = ggml_backend_dev_get(i);
            const char * desc = dev ? ggml_backend_dev_description(dev) : nullptr;
            if (desc && std::strcmp(desc, name) == 0) {
                return static_cast<int32_t>(i);
            }
        }
        return -1;
    } catch (...) {
        return -1;
    }
}

/* ------------------------------------------------------------------ */
/* 模型                                                                */
/* ------------------------------------------------------------------ */

rulama_model * rulama_model_load(const char * path, const rulama_model_params * params) {
    clear_error();
    if (!path) {
        set_error("rulama_model_load: path 为 NULL");
        return nullptr;
    }
    try {
        llama_model_params mp = llama_model_default_params();
        if (params) {
            mp.n_gpu_layers = params->n_gpu_layers;
            mp.main_gpu = params->main_gpu;
            mp.load_mode = static_cast<llama_load_mode>(params->load_mode);
            mp.lazy_mode = static_cast<llama_lazy_mode>(params->lazy_mode);
            mp.vocab_only = params->vocab_only != 0;
            mp.check_tensors = params->check_tensors != 0;
            mp.use_extra_bufts = params->use_extra_bufts != 0;
            mp.no_host = params->no_host != 0;
            mp.no_alloc = params->no_alloc != 0;
        }
        llama_backend_init();

        /*
         * 设备选择与自动分层（降低使用复杂度）：
         *   - device_index >= 0：使用指定设备；CPU 设备则强制纯 CPU；
         *   - device_index < 0：自动选择空闲显存最大的 GPU，没有 GPU 则回退 CPU；
         *   - 选中 GPU 且 n_gpu_layers < 0 且 auto_fit 开启：按显存估算层数，
         *     放得下全量卸载、放不下部分卸载；
         *   - GPU 加载失败时自动重试一次纯 CPU 加载。
         */
        ggml_backend_dev_t gpu_dev = nullptr;
        const bool vocab_only = mp.vocab_only;
        const bool auto_fit = !params || params->auto_fit != 0;
        const int32_t device_index = params ? params->device_index : -1;

        if (!vocab_only) {
            if (device_index >= 0) {
                if (static_cast<size_t>(device_index) < ggml_backend_dev_count()) {
                    ggml_backend_dev_t dev = ggml_backend_dev_get(static_cast<size_t>(device_index));
                    if (device_is_gpu(dev)) {
                        gpu_dev = dev;
                    } else {
                        /* 指定了 CPU 等非 GPU 设备：不卸载。 */
                        mp.n_gpu_layers = 0;
                    }
                } else {
                    set_error("设备索引越界");
                    return nullptr;
                }
            } else if (mp.n_gpu_layers != 0) {
                gpu_dev = pick_best_gpu_device();
                if (!gpu_dev) {
                    /* 当前运行时没有可用 GPU：静默回退 CPU。 */
                    mp.n_gpu_layers = 0;
                }
            }
        }
        if (vocab_only) {
            mp.n_gpu_layers = 0;
        }

        ggml_backend_dev_t dev_list[2] = {nullptr, nullptr};
        if (gpu_dev) {
            dev_list[0] = gpu_dev;
            mp.devices = dev_list;
            mp.main_gpu = 0;
            if (auto_fit && mp.n_gpu_layers < 0) {
                mp.n_gpu_layers = estimate_gpu_layers(path, mp, gpu_dev, -1);
            }
        }

        llama_model * m = llama_model_load_from_file(path, mp);
        if (!m && gpu_dev) {
            /* GPU 路径失败（常见于驱动问题或显存被占用）：回退纯 CPU 再试一次。 */
            mp.devices = nullptr;
            mp.n_gpu_layers = 0;
            m = llama_model_load_from_file(path, mp);
        }
        if (!m) {
            set_error(std::string("加载模型失败：") + path);
            return nullptr;
        }
        auto * out = new rulama_model();
        out->ptr = m;
        out->path = path;
        return out;
    } catch (const std::exception & e) {
        set_error(std::string("加载模型异常：") + e.what());
        return nullptr;
    } catch (...) {
        set_error("加载模型异常：未知错误");
        return nullptr;
    }
}

void rulama_model_free(rulama_model * model) {
    if (!model) {
        return;
    }
    try {
        if (model->ptr) {
            llama_model_free(model->ptr);
        }
    } catch (...) {
    }
    delete model;
}

int rulama_model_info_json(const rulama_model * model, char ** out_json) {
    clear_error();
    if (!model || !model->ptr || !out_json) {
        set_error("rulama_model_info_json: 参数为空");
        return -1;
    }
    *out_json = nullptr;
    try {
        const llama_model * m = model->ptr;
        const llama_vocab * vocab = llama_model_get_vocab(m);

        char desc_buf[256] = {0};
        llama_model_desc(m, desc_buf, sizeof(desc_buf));
        const char * chat_template = llama_model_chat_template(m, nullptr);

        std::string js;
        js.reserve(1024);
        js += "{";
        js += "\"path\":" + json_str(model->path);
        js += ",\"desc\":" + json_cstr(desc_buf);
        js += ",\"size\":" + std::to_string(static_cast<unsigned long long>(llama_model_size(m)));
        js += ",\"n_params\":" + std::to_string(static_cast<unsigned long long>(llama_model_n_params(m)));
        js += ",\"n_ctx_train\":" + std::to_string(llama_model_n_ctx_train(m));
        js += ",\"n_embd\":" + std::to_string(llama_model_n_embd(m));
        js += ",\"n_embd_out\":" + std::to_string(llama_model_n_embd_out(m));
        js += ",\"n_vocab\":" + std::to_string(llama_vocab_n_tokens(vocab));
        js += std::string(",\"has_encoder\":") + (llama_model_has_encoder(m) ? "true" : "false");
        js += std::string(",\"has_decoder\":") + (llama_model_has_decoder(m) ? "true" : "false");
        js += std::string(",\"is_recurrent\":") + (llama_model_is_recurrent(m) ? "true" : "false");
        js += ",\"chat_template\":" + (chat_template ? json_str(chat_template) : std::string("null"));
        js += ",\"bos_token_id\":" + std::to_string(llama_vocab_bos(vocab));
        js += ",\"eos_token_id\":" + std::to_string(llama_vocab_eos(vocab));
        js += ",\"eot_token_id\":" + std::to_string(llama_vocab_eot(vocab));
        js += std::string(",\"add_bos\":") + (llama_vocab_get_add_bos(vocab) ? "true" : "false");
        js += std::string(",\"add_eos\":") + (llama_vocab_get_add_eos(vocab) ? "true" : "false");

        js += ",\"metadata\":{";
        const int32_t n_meta = llama_model_meta_count(m);
        bool first = true;
        for (int32_t i = 0; i < n_meta; ++i) {
            char key_buf[512] = {0};
            if (llama_model_meta_key_by_index(m, i, key_buf, sizeof(key_buf)) < 0) {
                continue;
            }
            char val_buf[8192] = {0};
            if (llama_model_meta_val_str_by_index(m, i, val_buf, sizeof(val_buf)) < 0) {
                continue;
            }
            if (!first) {
                js += ",";
            }
            first = false;
            js += json_str(key_buf) + ":" + json_str(val_buf);
        }
        js += "}}";

        char * out = dup_cstr(js);
        if (!out) {
            set_error("rulama_model_info_json: 内存分配失败");
            return -1;
        }
        *out_json = out;
        return 0;
    } catch (const std::exception & e) {
        set_error(std::string("rulama_model_info_json 异常：") + e.what());
        return -1;
    } catch (...) {
        set_error("rulama_model_info_json 异常：未知错误");
        return -1;
    }
}

const char * rulama_model_chat_template(const rulama_model * model) {
    if (!model || !model->ptr) {
        return nullptr;
    }
    return llama_model_chat_template(model->ptr, nullptr);
}

int32_t rulama_model_n_vocab(const rulama_model * model) {
    if (!model || !model->ptr) {
        return 0;
    }
    return llama_vocab_n_tokens(llama_model_get_vocab(model->ptr));
}

int32_t rulama_model_n_ctx_train(const rulama_model * model) {
    if (!model || !model->ptr) {
        return 0;
    }
    return llama_model_n_ctx_train(model->ptr);
}

int32_t rulama_model_n_embd(const rulama_model * model) {
    if (!model || !model->ptr) {
        return 0;
    }
    return llama_model_n_embd(model->ptr);
}

int32_t rulama_model_n_embd_out(const rulama_model * model) {
    if (!model || !model->ptr) {
        return 0;
    }
    return llama_model_n_embd_out(model->ptr);
}

int32_t rulama_vocab_bos(const rulama_model * model) {
    if (!model || !model->ptr) {
        return -1;
    }
    return llama_vocab_bos(llama_model_get_vocab(model->ptr));
}

int32_t rulama_vocab_eos(const rulama_model * model) {
    if (!model || !model->ptr) {
        return -1;
    }
    return llama_vocab_eos(llama_model_get_vocab(model->ptr));
}

int32_t rulama_vocab_eot(const rulama_model * model) {
    if (!model || !model->ptr) {
        return -1;
    }
    return llama_vocab_eot(llama_model_get_vocab(model->ptr));
}

int32_t rulama_vocab_add_bos(const rulama_model * model) {
    if (!model || !model->ptr) {
        return 0;
    }
    return llama_vocab_get_add_bos(llama_model_get_vocab(model->ptr)) ? 1 : 0;
}

int32_t rulama_vocab_add_eos(const rulama_model * model) {
    if (!model || !model->ptr) {
        return 0;
    }
    return llama_vocab_get_add_eos(llama_model_get_vocab(model->ptr)) ? 1 : 0;
}

int32_t rulama_vocab_is_eog(const rulama_model * model, int32_t token) {
    if (!model || !model->ptr) {
        return 0;
    }
    return llama_vocab_is_eog(llama_model_get_vocab(model->ptr), token) ? 1 : 0;
}

/* ------------------------------------------------------------------ */
/* 分词 / 反分词 / 聊天模板                                            */
/* ------------------------------------------------------------------ */

int rulama_tokenize(const rulama_model * model,
                    const char * text,
                    int32_t add_special,
                    int32_t parse_special,
                    int32_t ** out_tokens,
                    size_t * out_len) {
    clear_error();
    if (!model || !model->ptr || !text || !out_tokens || !out_len) {
        set_error("rulama_tokenize: 参数为空");
        return -1;
    }
    *out_tokens = nullptr;
    *out_len = 0;
    try {
        const llama_vocab * vocab = llama_model_get_vocab(model->ptr);
        const int32_t text_len = static_cast<int32_t>(std::strlen(text));
        const bool add_sp = add_special != 0;
        const bool parse_sp = parse_special != 0;

        /* 先查询所需 token 数（返回负值表示需要 -n 个槽位）。 */
        int32_t n = llama_tokenize(vocab, text, text_len, nullptr, 0, add_sp, parse_sp);
        if (n < 0) {
            n = -n;
        }
        if (n == 0) {
            return 0;
        }

        std::vector<llama_token> buf(static_cast<size_t>(n));
        int32_t got = llama_tokenize(vocab, text, text_len, buf.data(), n, add_sp, parse_sp);
        if (got < 0) {
            buf.resize(static_cast<size_t>(-got));
            got = llama_tokenize(vocab, text, text_len, buf.data(),
                                 static_cast<int32_t>(buf.size()), add_sp, parse_sp);
        }
        if (got < 0) {
            set_error("tokenize 失败");
            return -1;
        }

        int32_t * arr = static_cast<int32_t *>(
            std::malloc(sizeof(int32_t) * static_cast<size_t>(got > 0 ? got : 1)));
        if (!arr) {
            set_error("rulama_tokenize: 内存分配失败");
            return -1;
        }
        if (got > 0) {
            std::memcpy(arr, buf.data(), sizeof(int32_t) * static_cast<size_t>(got));
        }
        *out_tokens = arr;
        *out_len = static_cast<size_t>(got);
        return 0;
    } catch (const std::exception & e) {
        set_error(std::string("rulama_tokenize 异常：") + e.what());
        return -1;
    } catch (...) {
        set_error("rulama_tokenize 异常：未知错误");
        return -1;
    }
}

int rulama_token_to_piece(const rulama_model * model,
                          int32_t token,
                          int32_t lstrip,
                          int32_t special,
                          char ** out_piece,
                          size_t * out_len) {
    clear_error();
    if (!model || !model->ptr || !out_piece || !out_len) {
        set_error("rulama_token_to_piece: 参数为空");
        return -1;
    }
    *out_piece = nullptr;
    *out_len = 0;
    try {
        const llama_vocab * vocab = llama_model_get_vocab(model->ptr);
        const bool sp = special != 0;

        char stack_buf[256];
        int32_t n = llama_token_to_piece(vocab, token, stack_buf,
                                         static_cast<int32_t>(sizeof(stack_buf)), lstrip, sp);
        std::string piece;
        if (n >= 0) {
            piece.assign(stack_buf, static_cast<size_t>(n));
        } else {
            std::vector<char> buf(static_cast<size_t>(-n));
            n = llama_token_to_piece(vocab, token, buf.data(),
                                     static_cast<int32_t>(buf.size()), lstrip, sp);
            if (n < 0) {
                set_error("token_to_piece 失败");
                return -1;
            }
            piece.assign(buf.data(), static_cast<size_t>(n));
        }

        char * out = dup_cstr(piece);
        if (!out) {
            set_error("rulama_token_to_piece: 内存分配失败");
            return -1;
        }
        *out_piece = out;
        *out_len = piece.size();
        return 0;
    } catch (const std::exception & e) {
        set_error(std::string("rulama_token_to_piece 异常：") + e.what());
        return -1;
    } catch (...) {
        set_error("rulama_token_to_piece 异常：未知错误");
        return -1;
    }
}

int rulama_detokenize(const rulama_model * model,
                      const int32_t * tokens,
                      size_t n_tokens,
                      int32_t remove_special,
                      int32_t unparse_special,
                      char ** out_text,
                      size_t * out_len) {
    clear_error();
    if (!model || !model->ptr || !out_text || !out_len || (!tokens && n_tokens > 0)) {
        set_error("rulama_detokenize: 参数为空");
        return -1;
    }
    *out_text = nullptr;
    *out_len = 0;
    if (n_tokens == 0) {
        char * out = dup_cstr("");
        if (!out) {
            set_error("rulama_detokenize: 内存分配失败");
            return -1;
        }
        *out_text = out;
        return 0;
    }
    try {
        const llama_vocab * vocab = llama_model_get_vocab(model->ptr);
        const bool rm_sp = remove_special != 0;
        const bool unparse_sp = unparse_special != 0;
        const auto * toks = reinterpret_cast<const llama_token *>(tokens);

        /* 先给一个经验上界，不足时按返回的所需长度重试。 */
        size_t cap = n_tokens * 32 + 64;
        std::vector<char> buf(cap);
        int32_t n = llama_detokenize(vocab, toks, static_cast<int32_t>(n_tokens),
                                     buf.data(), static_cast<int32_t>(cap), rm_sp, unparse_sp);
        if (n < 0) {
            cap = static_cast<size_t>(-n) + 1;
            buf.resize(cap);
            n = llama_detokenize(vocab, toks, static_cast<int32_t>(n_tokens),
                                 buf.data(), static_cast<int32_t>(cap), rm_sp, unparse_sp);
        }
        if (n < 0) {
            set_error("detokenize 失败");
            return -1;
        }

        std::string text(buf.data(), static_cast<size_t>(n));
        char * out = dup_cstr(text);
        if (!out) {
            set_error("rulama_detokenize: 内存分配失败");
            return -1;
        }
        *out_text = out;
        *out_len = text.size();
        return 0;
    } catch (const std::exception & e) {
        set_error(std::string("rulama_detokenize 异常：") + e.what());
        return -1;
    } catch (...) {
        set_error("rulama_detokenize 异常：未知错误");
        return -1;
    }
}

int rulama_chat_apply_template(const rulama_model * model,
                               const char * tmpl,
                               const rulama_chat_message * messages,
                               size_t n_messages,
                               int32_t add_assistant,
                               char ** out_text,
                               size_t * out_len) {
    clear_error();
    if (!model || !model->ptr || !out_text || !out_len || (!messages && n_messages > 0)) {
        set_error("rulama_chat_apply_template: 参数为空");
        return -1;
    }
    *out_text = nullptr;
    *out_len = 0;
    try {
        const char * t = tmpl;
        if (!t) {
            t = llama_model_chat_template(model->ptr, nullptr);
        }
        if (!t) {
            set_error("模型没有内置聊天模板，请显式提供 tmpl");
            return -1;
        }

        std::vector<llama_chat_message> chat;
        chat.reserve(n_messages);
        for (size_t i = 0; i < n_messages; ++i) {
            chat.push_back(llama_chat_message{
                messages[i].role ? messages[i].role : "",
                messages[i].content ? messages[i].content : "",
            });
        }

        /* 先查询所需长度（返回负值表示错误）。 */
        int32_t needed = llama_chat_apply_template(
            t, chat.data(), chat.size(), add_assistant != 0, nullptr, 0);
        if (needed < 0) {
            set_error("应用聊天模板失败");
            return -1;
        }
        std::vector<char> buf(static_cast<size_t>(needed) + 1, '\0');
        int32_t n = llama_chat_apply_template(
            t, chat.data(), chat.size(), add_assistant != 0, buf.data(), needed);
        if (n < 0) {
            set_error("应用聊天模板失败");
            return -1;
        }

        std::string text(buf.data(), static_cast<size_t>(std::min(n, needed)));
        char * out = dup_cstr(text);
        if (!out) {
            set_error("rulama_chat_apply_template: 内存分配失败");
            return -1;
        }
        *out_text = out;
        *out_len = text.size();
        return 0;
    } catch (const std::exception & e) {
        set_error(std::string("rulama_chat_apply_template 异常：") + e.what());
        return -1;
    } catch (...) {
        set_error("rulama_chat_apply_template 异常：未知错误");
        return -1;
    }
}

/* ------------------------------------------------------------------ */
/* 上下文                                                              */
/* ------------------------------------------------------------------ */

rulama_context * rulama_context_new(const rulama_model * model,
                                    const rulama_context_params * params) {
    clear_error();
    if (!model || !model->ptr) {
        set_error("rulama_context_new: model 为 NULL");
        return nullptr;
    }
    try {
        llama_context_params cp = llama_context_default_params();
        if (params) {
            if (params->n_ctx > 0) cp.n_ctx = params->n_ctx;
            if (params->n_batch > 0) cp.n_batch = params->n_batch;
            if (params->n_ubatch > 0) cp.n_ubatch = params->n_ubatch;
            if (params->n_seq_max > 0) cp.n_seq_max = params->n_seq_max;
            if (params->n_threads > 0) cp.n_threads = params->n_threads;
            if (params->n_threads_batch > 0) cp.n_threads_batch = params->n_threads_batch;
            cp.flash_attn_type = static_cast<enum llama_flash_attn_type>(params->flash_attn);
            cp.pooling_type = static_cast<enum llama_pooling_type>(params->pooling_type);
            cp.embeddings = params->embeddings != 0;
            if (params->offload_kqv >= 0) cp.offload_kqv = params->offload_kqv != 0;
            if (params->no_perf >= 0) cp.no_perf = params->no_perf != 0;
            if (params->rope_freq_base > 0.0f) cp.rope_freq_base = params->rope_freq_base;
            if (params->rope_freq_scale > 0.0f) cp.rope_freq_scale = params->rope_freq_scale;
        }

        llama_context * c = llama_init_from_model(model->ptr, cp);
        if (!c) {
            set_error("创建上下文失败（可尝试减小 n_ctx 或 n_batch）");
            return nullptr;
        }
        auto * out = new rulama_context();
        out->ptr = c;
        out->model = model;
        return out;
    } catch (const std::exception & e) {
        set_error(std::string("创建上下文异常：") + e.what());
        return nullptr;
    } catch (...) {
        set_error("创建上下文异常：未知错误");
        return nullptr;
    }
}

void rulama_context_free(rulama_context * ctx) {
    if (!ctx) {
        return;
    }
    try {
        if (ctx->ptr) {
            llama_free(ctx->ptr);
        }
    } catch (...) {
    }
    delete ctx;
}

int rulama_context_clear(rulama_context * ctx) {
    clear_error();
    if (!ctx || !ctx->ptr) {
        set_error("rulama_context_clear: ctx 为 NULL");
        return -1;
    }
    try {
        llama_memory_clear(llama_get_memory(ctx->ptr), true);
        return 0;
    } catch (const std::exception & e) {
        set_error(std::string("清空 KV 缓存异常：") + e.what());
        return -1;
    } catch (...) {
        set_error("清空 KV 缓存异常：未知错误");
        return -1;
    }
}

uint32_t rulama_context_n_ctx(const rulama_context * ctx) {
    return (ctx && ctx->ptr) ? llama_n_ctx(ctx->ptr) : 0;
}

uint32_t rulama_context_n_batch(const rulama_context * ctx) {
    return (ctx && ctx->ptr) ? llama_n_batch(ctx->ptr) : 0;
}

uint32_t rulama_context_n_ubatch(const rulama_context * ctx) {
    return (ctx && ctx->ptr) ? llama_n_ubatch(ctx->ptr) : 0;
}

int rulama_context_decode(rulama_context * ctx,
                          const int32_t * tokens,
                          size_t n_tokens,
                          int32_t pos0,
                          int32_t seq_id) {
    clear_error();
    if (!ctx || !ctx->ptr || !tokens || n_tokens == 0) {
        set_error("rulama_context_decode: 参数无效");
        return -1;
    }
    try {
        llama_batch_ext * batch = llama_batch_ext_init(ctx->ptr);
        if (!batch) {
            set_error("llama_batch_ext_init 失败");
            return -1;
        }
        for (size_t i = 0; i < n_tokens; ++i) {
            const int32_t idx = llama_batch_ext_add_token(batch, seq_id, tokens[i]);
            if (idx < 0) {
                llama_batch_ext_free(batch);
                set_error("向 batch 添加 token 失败（idx=" + std::to_string(idx) + "）");
                return -1;
            }
            const llama_pos pos = static_cast<llama_pos>(pos0) + static_cast<llama_pos>(i);
            if (!llama_batch_ext_set_pos(batch, idx, &pos)) {
                llama_batch_ext_free(batch);
                set_error("设置 batch 位置失败");
                return -1;
            }
            /* 仅最后一个 token 需要 logits（next-token 生成）。 */
            if (i + 1 == n_tokens) {
                llama_batch_ext_set_output_logits(batch, idx, true);
            }
        }
        const int32_t rc = llama_process(ctx->ptr, LLAMA_PROCESS_TYPE_DECODE, batch);
        llama_batch_ext_free(batch);
        if (rc != 0) {
            set_error("decode 失败（rc=" + std::to_string(rc) +
                      "；rc=1 表示 KV 槽位不足，可减小 batch 或增大 n_ctx）");
            return rc < 0 ? -1 : rc;
        }
        return 0;
    } catch (const std::exception & e) {
        set_error(std::string("decode 异常：") + e.what());
        return -1;
    } catch (...) {
        set_error("decode 异常：未知错误");
        return -1;
    }
}

const float * rulama_context_logits(rulama_context * ctx, int32_t * out_n_vocab) {
    if (!ctx || !ctx->ptr) {
        return nullptr;
    }
    if (out_n_vocab) {
        *out_n_vocab = llama_vocab_n_tokens(llama_model_get_vocab(ctx->model->ptr));
    }
    return llama_get_logits_ith(ctx->ptr, -1);
}

int rulama_context_embed(rulama_context * ctx,
                         const int32_t * tokens,
                         size_t n_tokens,
                         int32_t seq_id,
                         float ** out_embd,
                         size_t * out_dim) {
    clear_error();
    if (!ctx || !ctx->ptr || !tokens || n_tokens == 0 || !out_embd || !out_dim) {
        set_error("rulama_context_embed: 参数无效");
        return -1;
    }
    *out_embd = nullptr;
    *out_dim = 0;
    try {
        /* embedding 每次独立计算：先清空 KV 缓存。 */
        llama_memory_clear(llama_get_memory(ctx->ptr), true);

        llama_batch_ext * batch = llama_batch_ext_init(ctx->ptr);
        if (!batch) {
            set_error("llama_batch_ext_init 失败");
            return -1;
        }
        for (size_t i = 0; i < n_tokens; ++i) {
            const int32_t idx = llama_batch_ext_add_token(batch, seq_id, tokens[i]);
            if (idx < 0) {
                llama_batch_ext_free(batch);
                set_error("向 batch 添加 token 失败（idx=" + std::to_string(idx) + "）");
                return -1;
            }
            const llama_pos pos = static_cast<llama_pos>(i);
            if (!llama_batch_ext_set_pos(batch, idx, &pos)) {
                llama_batch_ext_free(batch);
                set_error("设置 batch 位置失败");
                return -1;
            }
            if (i + 1 == n_tokens) {
                llama_batch_ext_set_output_logits(batch, idx, true);
            }
        }
        const int32_t rc = llama_process(ctx->ptr, LLAMA_PROCESS_TYPE_DECODE, batch);
        llama_batch_ext_free(batch);
        if (rc != 0) {
            set_error("embedding decode 失败（rc=" + std::to_string(rc) + "）");
            return rc < 0 ? -1 : rc;
        }

        const llama_model * m = ctx->model->ptr;
        const float * emb = nullptr;
        size_t dim = 0;
        if (llama_pooling_type(ctx->ptr) == LLAMA_POOLING_TYPE_NONE) {
            emb = llama_get_embeddings_ith(ctx->ptr, -1);
            dim = static_cast<size_t>(llama_model_n_embd(m));
        } else {
            emb = llama_get_embeddings_seq(ctx->ptr, seq_id);
            dim = static_cast<size_t>(llama_model_n_embd_out(m));
        }
        if (!emb || dim == 0) {
            set_error("模型未输出 embedding（确认上下文已开启 embeddings，且 pooling 类型与模型匹配）");
            return -1;
        }

        float * out = static_cast<float *>(std::malloc(dim * sizeof(float)));
        if (!out) {
            set_error("rulama_context_embed: 内存分配失败");
            return -1;
        }
        std::memcpy(out, emb, dim * sizeof(float));
        *out_embd = out;
        *out_dim = dim;
        return 0;
    } catch (const std::exception & e) {
        set_error(std::string("embedding 异常：") + e.what());
        return -1;
    } catch (...) {
        set_error("embedding 异常：未知错误");
        return -1;
    }
}

/* ------------------------------------------------------------------ */
/* 采样器                                                              */
/* ------------------------------------------------------------------ */

rulama_sampler * rulama_sampler_new(const rulama_model * model,
                                    const rulama_sampler_params * params) {
    clear_error();
    if (!model || !model->ptr) {
        set_error("rulama_sampler_new: model 为 NULL");
        return nullptr;
    }
    try {
        rulama_sampler_params p;
        if (params) {
            p = *params;
        } else {
            p.temperature = 0.0f;
            p.top_p = 1.0f;
            p.top_k = 0;
            p.min_p = 0.0f;
            p.repeat_penalty = 1.0f;
            p.repeat_last_n = 0;
            p.seed = 0;
        }

        llama_sampler_chain_params cp = llama_sampler_chain_default_params();
        llama_sampler * chain = llama_sampler_chain_init(cp);
        if (!chain) {
            set_error("创建采样链失败");
            return nullptr;
        }

        const int32_t n_vocab =
            llama_vocab_n_tokens(llama_model_get_vocab(model->ptr));

        if (p.repeat_penalty > 0.0f && p.repeat_penalty != 1.0f && p.repeat_last_n > 0) {
            llama_sampler_chain_add(
                chain,
                llama_sampler_init_penalties(n_vocab, p.repeat_last_n, p.repeat_penalty, 0.0f, 0.0f));
        }

        if (p.temperature <= 0.0f) {
            /* 贪婪采样：直接取 argmax。 */
            llama_sampler_chain_add(chain, llama_sampler_init_greedy());
        } else {
            if (p.top_k > 0) {
                llama_sampler_chain_add(chain, llama_sampler_init_top_k(p.top_k));
            }
            if (p.top_p > 0.0f && p.top_p < 1.0f) {
                llama_sampler_chain_add(chain, llama_sampler_init_top_p(p.top_p, 1));
            }
            if (p.min_p > 0.0f) {
                llama_sampler_chain_add(chain, llama_sampler_init_min_p(p.min_p, 1));
            }
            llama_sampler_chain_add(chain, llama_sampler_init_temp(p.temperature));
            llama_sampler_chain_add(chain, llama_sampler_init_dist(p.seed));
        }

        auto * out = new rulama_sampler();
        out->ptr = chain;
        return out;
    } catch (const std::exception & e) {
        set_error(std::string("创建采样器异常：") + e.what());
        return nullptr;
    } catch (...) {
        set_error("创建采样器异常：未知错误");
        return nullptr;
    }
}

void rulama_sampler_free(rulama_sampler * sampler) {
    if (!sampler) {
        return;
    }
    try {
        if (sampler->ptr) {
            llama_sampler_free(sampler->ptr);
        }
    } catch (...) {
    }
    delete sampler;
}

void rulama_sampler_reset(rulama_sampler * sampler) {
    if (!sampler || !sampler->ptr) {
        return;
    }
    try {
        llama_sampler_reset(sampler->ptr);
    } catch (...) {
    }
}

int32_t rulama_sampler_sample(rulama_sampler * sampler, rulama_context * ctx) {
    clear_error();
    if (!sampler || !sampler->ptr || !ctx || !ctx->ptr) {
        set_error("rulama_sampler_sample: sampler 或 ctx 为空");
        return -1;
    }
    try {
        const llama_token id = llama_sampler_sample(sampler->ptr, ctx->ptr, -1);
        if (id < 0) {
            set_error("采样失败（可能没有可用 logits，请先 decode）");
            return -1;
        }
        return static_cast<int32_t>(id);
    } catch (const std::exception & e) {
        set_error(std::string("采样异常：") + e.what());
        return -1;
    } catch (...) {
        set_error("采样异常：未知错误");
        return -1;
    }
}

} // extern "C"
