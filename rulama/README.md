# rulama

[![license](https://img.shields.io/crates/l/rulama.svg)](../LICENSE)

[llama.cpp](https://github.com/ggml-org/llama.cpp) 的高层、安全 Rust 封装。
底层 FFI 在 [`rulama-sys`](../rulama-sys/)，本 crate 提供类型安全的
`Model` / `Context` / `Sampler` API 与生成循环。

## 快速上手

```rust
use rulama::{ChatMessage, Context, ContextParams, Model, Sampler, SamplerParams};

fn main() -> Result<(), rulama::Error> {
    // 1. 加载模型（默认参数：能卸载的层全部卸载到 GPU；纯 CPU 可用 ModelParams::cpu()）
    let model = Model::load("model.gguf")?;
    println!("{} | n_ctx_train={}", model.info()?.desc, model.n_ctx_train());

    // 2. 应用聊天模板并分词
    let messages = [
        ChatMessage::system("你是一个简洁的中文助手。"),
        ChatMessage::user("用一句话介绍 Rust。"),
    ];
    let prompt = model.apply_chat_template(&messages, None, true)?;
    let tokens = model.tokenize(&prompt, true, true)?;

    // 3. 创建上下文与采样器，开始生成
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
| [`Model`] | 已加载的模型：`info()` / `tokenize()` / `detokenize()` / `token_to_piece()` / `apply_chat_template()` / 词表特殊 token 查询 |
| [`Context<'m>`] | 推理上下文（借用 `Model`）：`decode()` / `logits()` / `embed()` / `generate()` / `clear()` |
| [`Sampler`] | 采样链：`SamplerParams`（temperature / top-k / top-p / min-p / repeat penalty / seed） |
| [`ContextParams`] | 上下文选项：`n_ctx` / `n_batch` / `n_threads` / `flash_attn` / `embeddings` / `pooling_type` … |
| [`ModelParams`] | 模型加载选项：`n_gpu_layers` / `load_mode`（mmap/mlock）/ `lazy_mode` … |

## 生成流程说明

[`Context::generate`] 封装了标准自回归循环：

1. 按 `n_batch` 分块解码 prompt；
2. 采样下一个 token，遇到 EOG（EOS / EOT）结束；
3. 把 token 转成文本片段交给回调（返回 `false` 可提前停止），再解码回上下文继续生成；
4. 最多生成 `max_tokens` 个 token。

需要更细粒度控制时，可直接使用 `decode` + `Sampler::sample` + `Model::token_to_piece` 自行编写循环。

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

## 错误处理

所有回退路径统一返回 [`Error`]：

- `Error::Ffi(String)`：C ABI 调用失败（附 shim 错误信息）；
- `Error::NullHandle(String)`：C++ 侧返回空句柄（加载模型 / 创建上下文失败）；
- `Error::KvSlotUnavailable`：KV 槽位不足（减小 batch 或增大 `n_ctx`）；
- `Error::Nul` / `Error::NonUtf8Path` / `Error::Json` / `Error::Other`。

## 许可

Apache-2.0，见 [LICENSE](../LICENSE)。上游 llama.cpp 采用 MIT 许可。
