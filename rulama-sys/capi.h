/*
 * rulama-sys — 基于 llama.cpp 的 C ABI 封装。
 *
 * 设计约定：
 *   - 所有结构化数据（模型信息等）以 JSON 字符串跨过 ABI 边界（UTF-8，以 \0 结尾）。
 *   - token / logits / embedding 以数组跨过边界（高频路径，避免 JSON 开销）。
 *   - C++ 侧持有所有对象；句柄是不透明指针，必须用对应的 free() 释放。
 *   - 函数返回 0 表示成功，非 0 表示出错；最近一次错误信息可通过
 *     rulama_last_error() 获取。
 *   - llama.cpp 内部抛出的异常在本边界处被捕获，转换为错误码 + 错误信息，
 *     绝不会向 C 传播。
 *   - 本头文件只依赖标准头（stddef.h / stdint.h），不包含 llama.h，
 *     以便 bindgen 无需上游头文件即可生成绑定。
 */

#pragma once

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* 不透明的句柄类型：模型 / 上下文 / 采样器 */
typedef struct rulama_model rulama_model;
typedef struct rulama_context rulama_context;
typedef struct rulama_sampler rulama_sampler;

/* ------------------------------------------------------------------ */
/* 错误与内存释放                                                      */
/* ------------------------------------------------------------------ */

/* 返回最近一次错误的描述信息；若无错误则返回 NULL。
   线程局部：仅在同一线程的下一次 rulama_* 调用前有效，跨线程读无意义。 */
const char * rulama_last_error(void);

/* 释放由 rulama_* 返回的字符串（char*）。 */
void rulama_free_string(char * s);

/* 释放由 rulama_tokenize 返回的 token 数组（int32_t*）。 */
void rulama_free_tokens(int32_t * tokens);

/* 释放由 rulama_context_embed 返回的浮点数组（float*）。 */
void rulama_free_floats(float * data);

/* ------------------------------------------------------------------ */
/* 后端初始化                                                          */
/* ------------------------------------------------------------------ */

/* 初始化 llama.cpp 后端（进程内幂等；模型加载前会自动调用，通常无需手动调用）。 */
void rulama_backend_init(void);

/* 释放后端资源（进程退出前可选调用；调用后不应再使用任何句柄）。 */
void rulama_backend_free(void);

/* 日志级别（数值越大越严重，与 ggml_log_level 对齐）。 */
typedef enum rulama_log_level {
    RULAMA_LOG_LEVEL_NONE  = 0, /* 关闭全部日志 */
    RULAMA_LOG_LEVEL_DEBUG = 1,
    RULAMA_LOG_LEVEL_INFO  = 2,
    RULAMA_LOG_LEVEL_WARN  = 3,
    RULAMA_LOG_LEVEL_ERROR = 4
} rulama_log_level;

/* 设置 llama.cpp / ggml 全局日志最低输出级别：低于 level 的日志被丢弃。
   RULAMA_LOG_LEVEL_NONE(0) 关闭全部日志；默认保持上游行为（通常 INFO）。
   全局生效、线程安全。level 超出 0..4 返回非 0 并设置错误信息。 */
int rulama_log_set(int32_t level);

/* 借用指针：llama.cpp 的构建/后端系统信息（如 "AVX2 = 1 | ..."）；可能为 NULL。 */
const char * rulama_system_info(void);

/* 列出所有已注册的计算设备（JSON 数组，含 CPU 与各 GPU）。
   每个元素：{"index","name","description","type","free_bytes","total_bytes"}，
   type 取值 "cpu" / "gpu" / "igpu" / "accel" / "meta"。
   成功时 *out_json 用 rulama_free_string 释放。 */
int rulama_devices_json(char ** out_json);

/* 按设备名查找索引：先精确匹配 name，再匹配 description；未找到返回 -1。 */
int32_t rulama_device_find(const char * name);

/* ------------------------------------------------------------------ */
/* 模型（Model）                                                       */
/* ------------------------------------------------------------------ */

/* 模型加载选项。所有字段显式生效（无哨兵值）。 */
typedef struct rulama_model_params {
    int32_t n_gpu_layers;    /* 卸载到 GPU 的层数：0=仅 CPU，-1=全部层，正数=前 N 层 */
    int32_t main_gpu;        /* 主 GPU 编号（split_mode=none 时整模型放在该 GPU） */
    int32_t load_mode;       /* -1=auto, 0=none, 1=mmap, 2=mlock, 3=mmap+mlock, 4=direct_io */
    int32_t lazy_mode;       /* 0=off, 1=auto, 2=on（按需读取张量，需要 mmap） */
    int32_t vocab_only;      /* 非 0：只加载词表与元数据，不加载权重 */
    int32_t check_tensors;   /* 非 0：校验张量数据 */
    int32_t use_extra_bufts; /* 非 0：允许额外 buffer 类型（权重重排） */
    int32_t no_host;         /* 非 0：绕过 host buffer */
    int32_t no_alloc;        /* 非 0：只加载元数据并模拟内存分配 */
    int32_t device_index;    /* 目标设备索引（rulama_devices_json 的 index）；-1=自动（有 GPU 用 GPU，否则 CPU） */
    int32_t auto_fit;        /* 非 0 且 n_gpu_layers < 0：按空闲显存自动决定卸载层数，放不下时部分卸载 */
} rulama_model_params;

/* 加载模型。path 必填；params 可传 NULL 表示使用 llama.cpp 默认参数。
   失败返回 NULL，错误信息见 rulama_last_error()。 */
rulama_model * rulama_model_load(const char * path, const rulama_model_params * params);

void rulama_model_free(rulama_model * model);

/* JSON 对象：模型元数据（desc / path / size / n_params / n_ctx_train / n_embd /
   n_embd_out / n_vocab / has_encoder / has_decoder / is_recurrent /
   chat_template / bos_token_id / eos_token_id / add_bos / add_eos / metadata）。 */
int rulama_model_info_json(const rulama_model * model, char ** out_json);

/* 借用指针：模型的默认聊天模板（chat_template）；不存在时返回 NULL。 */
const char * rulama_model_chat_template(const rulama_model * model);

int32_t rulama_model_n_vocab(const rulama_model * model);
int32_t rulama_model_n_ctx_train(const rulama_model * model);
int32_t rulama_model_n_embd(const rulama_model * model);
int32_t rulama_model_n_embd_out(const rulama_model * model);

/* 词表特殊 token 查询。 */
int32_t rulama_vocab_bos(const rulama_model * model);
int32_t rulama_vocab_eos(const rulama_model * model);
int32_t rulama_vocab_eot(const rulama_model * model);
int32_t rulama_vocab_add_bos(const rulama_model * model); /* 返回 0/1 */
int32_t rulama_vocab_add_eos(const rulama_model * model); /* 返回 0/1 */
int32_t rulama_vocab_is_eog(const rulama_model * model, int32_t token); /* 返回 0/1 */

/* ------------------------------------------------------------------ */
/* 分词 / 反分词 / 聊天模板                                            */
/* ------------------------------------------------------------------ */

/* 文本 -> token 数组。add_special 非 0 时按词表配置添加 BOS/EOS；
   parse_special 非 0 时解析文本中的特殊 token（如 "<|im_start|>"）。
   成功时 *out_tokens 为 malloc 分配的 int32_t 数组（空文本时为 NULL），
   用 rulama_free_tokens 释放。 */
int rulama_tokenize(const rulama_model * model,
                    const char * text,
                    int32_t add_special,
                    int32_t parse_special,
                    int32_t ** out_tokens,
                    size_t * out_len);

/* 单个 token -> 文本片段（UTF-8 字节）。lstrip 为跳过前导空格的个数
   （拼接多个 token 时可传 0）；special 非 0 时保留特殊 token 文本。
   成功时 *out_piece 为 malloc 分配的 NUL 结尾字符串，用 rulama_free_string 释放。 */
int rulama_token_to_piece(const rulama_model * model,
                          int32_t token,
                          int32_t lstrip,
                          int32_t special,
                          char ** out_piece,
                          size_t * out_len);

/* token 数组 -> 文本。remove_special 非 0 时移除 BOS/EOS 等特殊 token；
   unparse_special 非 0 时把特殊 token 渲染进输出文本。 */
int rulama_detokenize(const rulama_model * model,
                      const int32_t * tokens,
                      size_t n_tokens,
                      int32_t remove_special,
                      int32_t unparse_special,
                      char ** out_text,
                      size_t * out_len);

/* 聊天消息（供 rulama_chat_apply_template 使用）。 */
typedef struct rulama_chat_message {
    const char * role;    /* 如 "system" / "user" / "assistant" */
    const char * content; /* UTF-8 文本 */
} rulama_chat_message;

/* 应用聊天模板，输出渲染后的 prompt 文本。
   tmpl 可传 NULL 表示使用模型内置模板；add_assistant 非 0 时追加 assistant 起始标记。 */
int rulama_chat_apply_template(const rulama_model * model,
                               const char * tmpl,
                               const rulama_chat_message * messages,
                               size_t n_messages,
                               int32_t add_assistant,
                               char ** out_text,
                               size_t * out_len);

/* ------------------------------------------------------------------ */
/* 上下文（Context）                                                   */
/* ------------------------------------------------------------------ */

/* 上下文选项。0 表示使用 llama.cpp 默认值（除 flash_attn / pooling_type /
   offload_kqv / no_perf 用 -1 表示“默认”）。 */
typedef struct rulama_context_params {
    uint32_t n_ctx;           /* 文本上下文长度；0 = 使用模型训练上下文 */
    uint32_t n_batch;         /* 单次 decode 提交的最大逻辑批大小；0 = llama.cpp 默认（2048） */
    uint32_t n_ubatch;        /* 物理批大小；0 = llama.cpp 默认（512） */
    uint32_t n_seq_max;       /* 最大并行序列数；0 = llama.cpp 默认（1） */
    int32_t  n_threads;       /* 生成线程数；0 = llama.cpp 默认（硬件线程数） */
    int32_t  n_threads_batch; /* 批处理线程数；0 = llama.cpp 默认 */
    int32_t  flash_attn;      /* -1=auto, 0=off, 1=on */
    int32_t  pooling_type;    /* -1=默认, 0=none, 1=mean, 2=cls, 3=last, 4=rank */
    int32_t  embeddings;      /* 非 0：输出 embedding（embedding 模型必须开启） */
    int32_t  offload_kqv;     /* -1=默认, 0=off, 1=on */
    int32_t  no_perf;         /* -1=默认, 0=off, 1=on（关闭性能计时） */
    float    rope_freq_base;  /* RoPE 基频；0 = 模型默认 */
    float    rope_freq_scale; /* RoPE 缩放系数；0 = 模型默认 */
} rulama_context_params;

/* 创建上下文。params 可传 NULL 表示使用默认参数。
   上下文借用 model（model 必须在 context 释放前保持存活）。 */
rulama_context * rulama_context_new(const rulama_model * model,
                                    const rulama_context_params * params);

void rulama_context_free(rulama_context * ctx);

/* 清空 KV 缓存（相当于开始一次全新对话）。 */
int rulama_context_clear(rulama_context * ctx);

uint32_t rulama_context_n_ctx(const rulama_context * ctx);
uint32_t rulama_context_n_batch(const rulama_context * ctx);
uint32_t rulama_context_n_ubatch(const rulama_context * ctx);

/* 解码一批 token：pos0 为第一个 token 的位置（从 0 起算，由调用方维护），
   seq_id 为序列编号。仅最后一个 token 请求输出 logits（next-token 生成）。
   返回 0 成功；1 表示 KV 槽位不足（可减小 batch 或增大 n_ctx）；其余非 0 为出错。 */
int rulama_context_decode(rulama_context * ctx,
                          const int32_t * tokens,
                          size_t n_tokens,
                          int32_t pos0,
                          int32_t seq_id);

/* 借用指针：最近一次 decode 的最后一个 token 的 logits（长度 n_vocab）。
   在下一次 decode 前有效；无可用 logits 时返回 NULL。 */
const float * rulama_context_logits(rulama_context * ctx, int32_t * out_n_vocab);

/* 计算一段 token 的 embedding（内部会先清空 KV 缓存）。
   成功时 *out_embd 为 malloc 分配的 float 数组，用 rulama_free_floats 释放。
   上下文需在创建时开启 embeddings。 */
int rulama_context_embed(rulama_context * ctx,
                         const int32_t * tokens,
                         size_t n_tokens,
                         int32_t seq_id,
                         float ** out_embd,
                         size_t * out_dim);

/* ------------------------------------------------------------------ */
/* 采样器（Sampler）                                                   */
/* ------------------------------------------------------------------ */

/* 采样参数。temperature <= 0 表示贪婪采样（忽略 top_k / top_p / min_p）。 */
typedef struct rulama_sampler_params {
    float temperature;     /* <= 0：贪婪采样 */
    float top_p;           /* (0, 1]，>= 1 禁用 */
    int32_t top_k;         /* <= 0 禁用 */
    float min_p;           /* <= 0 禁用 */
    float repeat_penalty;  /* 1.0 禁用；> 1.0 惩罚已出现 token */
    int32_t repeat_last_n; /* 惩罚窗口（最近 N 个 token）；0 禁用 */
    uint32_t seed;         /* 随机种子（仅非贪婪采样使用） */
} rulama_sampler_params;

/* 创建采样链。params 可传 NULL 表示默认（贪婪采样）。
   model 仅用于查询词表大小（repeat penalty 需要），不持有其引用。 */
rulama_sampler * rulama_sampler_new(const rulama_model * model,
                                    const rulama_sampler_params * params);

void rulama_sampler_free(rulama_sampler * sampler);

/* 重置采样器内部状态（清空惩罚窗口等）。 */
void rulama_sampler_reset(rulama_sampler * sampler);

/* 在上下文最近一次 decode 的 logits 上采样一个 token，并接受该 token
   （更新采样器内部状态）。出错返回负数，详情见 rulama_last_error()。 */
int32_t rulama_sampler_sample(rulama_sampler * sampler, rulama_context * ctx);

#ifdef __cplusplus
}
#endif
