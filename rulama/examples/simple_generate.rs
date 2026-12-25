//! 最小生成示例：加载 GGUF 模型，按聊天模板构造 prompt 并流式打印生成结果。
//!
//! 用法：
//! ```bash
//! cargo run -p rulama --example simple_generate -- model.gguf "用一句话介绍 Rust。"
//! ```
//!
//! 可选环境变量：
//! - `RULAMA_MAX_TOKENS`：最多生成的 token 数（默认 128）；
//! - `RULAMA_TEMP`：采样温度（默认 0，贪婪采样）。

use std::io::{self, Write};

use rulama::{ChatMessage, Context, ContextParams, Model, Sampler, SamplerParams};

fn main() -> Result<(), rulama::Error> {
    let mut args = std::env::args().skip(1);
    let model_path = args.next().unwrap_or_else(|| {
        eprintln!("用法: simple_generate <model.gguf> [prompt]");
        std::process::exit(2);
    });
    let user_prompt = args
        .next()
        .unwrap_or_else(|| "用一句话介绍 Rust。".to_string());

    let max_tokens = std::env::var("RULAMA_MAX_TOKENS")
        .ok()
        .and_then(|s| s.parse::<usize>().ok())
        .unwrap_or(128);
    let temperature = std::env::var("RULAMA_TEMP")
        .ok()
        .and_then(|s| s.parse::<f32>().ok())
        .unwrap_or(0.0);

    println!("加载模型: {model_path}");
    let model = Model::load(&model_path)?;
    let info = model.info()?;
    println!(
        "模型: {} | 参数量: {} | n_ctx_train: {} | n_vocab: {}",
        info.desc, info.n_params, info.n_ctx_train, info.n_vocab
    );

    let messages = [
        ChatMessage::system("你是一个简洁、准确的中文助手。"),
        ChatMessage::user(&user_prompt),
    ];
    let prompt = model.apply_chat_template(&messages, None, true)?;
    let tokens = model.tokenize(&prompt, true, true)?;
    println!("prompt token 数: {}", tokens.len());

    let mut ctx = Context::new(&model, ContextParams::default())?;
    let mut sampler = Sampler::new(
        &model,
        SamplerParams {
            temperature,
            ..SamplerParams::default()
        },
    )?;

    println!("--- 生成开始 ---");
    let stats = ctx.generate(&tokens, &mut sampler, max_tokens, |piece| {
        print!("{piece}");
        let _ = io::stdout().flush();
        true
    })?;
    println!("\n--- 生成结束 ---");
    println!(
        "prompt_tokens={} generated_tokens={}",
        stats.prompt_tokens, stats.generated_tokens
    );
    Ok(())
}
