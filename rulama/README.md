# rulama

[![crates.io](https://img.shields.io/crates/v/rulama.svg)](https://crates.io/crates/rulama)
[![docs.rs](https://docs.rs/rulama/badge.svg)](https://docs.rs/rulama)
[![license](https://img.shields.io/crates/l/rulama.svg)](LICENSE)

[llama.cpp](https://github.com/ggml-org/llama.cpp) 的高层、安全 Rust 封装。
底层 FFI 在 [`rulama-sys`](https://crates.io/crates/rulama-sys)，本 crate 提供类型安全的
`Model` / `Context` / `Sampler` API 与生成循环。

当前版本：**0.1.1**（crates.io：[rulama](https://crates.io/crates/rulama) · [docs.rs](https://docs.rs/rulama)）。

## 快速上手

### 最简用法（推荐先用这个）

```rust
use rulama::{ChatMessage, Model};

fn main() -> Result<(), rulama::Error> {
    // 自动：有 GPU（已编译 Vulkan/Metal 等后端）就用 GPU，没有回退 CPU；
    // 模型放得下显存就全量卸载，放不下按空闲显存自动部分卸载。
    let model = Model::load("model.gguf")?;

    // 一次性生成（贪婪采样）
    println!("{}", model.complete("用一句话介绍 Rust。", 128)?);

    // 对话（自动套用模型内置聊天模板）
    let answer = model.chat(
        &[
            ChatMessage::system("你是一个简洁的中文助手。"),
            ChatMessage::user("用一句话介绍 Rust。"),
        ],
        128,
    )?;
    println!("{answer}");
    Ok(())
}
```

流式版本用 `complete_stream` / `chat_stream`（回调返回 `false` 可提前停止）。
需要复用上下文或调参时再用下面的底层组合。

### 选择设备 / 查看显存

```rust
use rulama::{Model, ModelParams};

// 列出所有可用设备（CPU 与已编译后端发现的 GPU）
for d in rulama::devices()? {
    println!("{} [{}] {} free={} / total={}", d.name, d.kind, d.description, d.free_bytes, d.total_bytes);
}

// 按名字（或 with_device_index）指定设备；卸载层数仍然自动
let model = Model::load_with("model.gguf", ModelParams::auto().with_device("Vulkan0"))?;

// 只跑 CPU；或显式指定层数、关闭自动分层
let _ = Model::load_with("model.gguf", ModelParams::cpu())?;
let _ = Model::load_with("model.gguf", ModelParams::auto().with_n_gpu_layers(12).with_auto_fit(false))?;
```

### 高级用法（复用上下文与采样器）

```rust
use rulama::{ChatMessage, Context, ContextParams, Model, Sampler, SamplerParams};

fn main() -> Result<(), rulama::Error> {
    let model = Model::load("model.gguf")?;
    println!("{} | n_ctx_train={}", model.info()?.desc, model.n_ctx_train());

    let messages = [
        ChatMessage::system("你是一个简洁的中文助手。"),
        ChatMessage::user("用一句话介绍 Rust。"),
    ];
    let prompt = model.apply_chat_template(&messages, None, true)?;
    let tokens = model.tokenize(&prompt, true, true)?;

    let mut ctx = Context::new(&model, ContextParams::default())?;
    let mut sampler = Sampler::new(&model, SamplerParams::greedy())?;
    let stats = ctx.generate(&tokens, &mut sampler, 128, |piece| {
        print!("{piece}");
        true
    })?;
    println!("\n生成 {} 个 token", stats.generated_tokens);
    Ok(())
}
```

## 核心类型

| 类型 | 说明 |
|---|---|
| [`Model`] | 已加载的模型：`complete()` / `chat()` / `complete_stream()` / `chat_stream()`（最简）/ `info()` / `tokenize()` / `detokenize()` / `token_to_piece()` / `token_to_bytes()` / `apply_chat_template()` / 词表特殊 token 查询 |
| [`Context<'m>`] | 推理上下文（借用 `Model`）：`decode()` / `logits()` / `embed()` / `generate()` / `clear()` |
| [`Sampler`] | 采样链：`SamplerParams`（temperature / top-k / top-p / min-p / repeat penalty / seed） |
| [`StreamDetokenizer`] | 流式反分词：缓冲跨 token 的多字节 UTF-8 字节，只产出完整文本 |
| [`DeviceInfo`] / [`DeviceKind`] | [`devices()`] 枚举可用设备（名字、类型、空闲/总显存），供 `with_device` 选择 |
| [`ContextParams`] | 上下文选项：`n_ctx` / `n_batch` / `n_threads` / `flash_attn` / `embeddings` / `pooling_type` … |
| [`ModelParams`] | 模型加载选项：默认自动（设备选择 + 按显存分层 `auto_fit`）；另有 `device` / `n_gpu_layers` / `load_mode` / `lazy_mode` … |
| [`LogLevel`] | 日志级别（Off/Debug/Info/Warn/Error），配合 [`set_log_level`] 使用 |

## 生成流程说明

[`Context::generate`] 封装了标准自回归循环：

1. 按 `n_batch` 分块解码 prompt；
2. 采样下一个 token，遇到 EOG（EOS / EOT）结束；
3. 用 [`StreamDetokenizer`] 把 token 字节流拼成完整 UTF-8 文本后交给回调（返回 `false` 可提前停止），再解码回上下文继续生成；
4. 最多生成 `max_tokens` 个 token。

byte-fallback 词表会把 emoji / 中文等多字节字符拆到多个 token 上，逐 token
`token_to_piece` 会得到 `U+FFFD` 乱码；回调只会收到完整文本（跨 token 的字符
等字节凑齐后一次性交付）。需要更细粒度控制时，请用 `decode` + `Sampler::sample`
+ [`StreamDetokenizer`] 自行编写循环，而不是直接使用 `token_to_piece`。

## 示例

```bash
cargo run -p rulama --example simple_generate -- model.gguf "用一句话介绍 Rust。"
cargo run -p rulama --example embeddings -- embedding-model.gguf "hello world"
```

## Features

所有 feature 原样转发给 `rulama-sys`：

| Feature | 作用 |
|---|---|
| `prebuilt` | 自动下载匹配当前平台的预编译 llama.cpp 静态库，失败回落源码构建 |
| `cuda` / `hip` / `vulkan` / `metal` | 计算后端 |
| `openmp` | OpenMP 并行（`crt-static` 下强制关闭） |
| `native` | 针对本机 CPU 指令集优化（默认关闭） |

## 日志级别

`rulama::set_log_level` 控制 llama.cpp / ggml 的全局最低日志输出级别（默认保持上游行为，通常为 INFO）：

```rust
use rulama::LogLevel;

rulama::set_log_level(LogLevel::Warn); // 只输出警告与错误
rulama::set_log_level(LogLevel::Off);  // 关闭全部日志
rulama::set_log_level(LogLevel::Info); // 恢复默认
```

对应 C ABI 为 `rulama_log_set(int32_t level)`（0=关闭、1=DEBUG、2=INFO、3=WARN、4=ERROR），
全局生效、线程安全，可在任意时刻调用。

## 错误处理

所有回退路径统一返回 [`Error`]：

- `Error::Ffi(String)`：C ABI 调用失败（附 shim 错误信息）；
- `Error::NullHandle(String)`：C++ 侧返回空句柄（加载模型 / 创建上下文失败）；
- `Error::KvSlotUnavailable`：KV 槽位不足（减小 batch 或增大 `n_ctx`）；
- `Error::Nul` / `Error::NonUtf8Path` / `Error::Json` / `Error::Other`。

## 许可

Apache-2.0，见 [LICENSE](LICENSE)。上游 llama.cpp 采用 MIT 许可。
