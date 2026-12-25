//! 词表 / 元数据自检示例：以 `vocab_only` 模式加载模型（不读取权重），
//! 打印元数据并演示 tokenize / detokenize。
//!
//! 适合用 llama.cpp 仓库自带的极小词表文件（`models/ggml-vocab-*.gguf`）验证链路：
//! ```bash
//! cargo run -p rulama --example vocab_info -- rulama-sys/llama.cpp/models/ggml-vocab-bge.gguf
//! ```

use rulama::{Model, ModelParams};

fn main() -> Result<(), rulama::Error> {
    let path = std::env::args().nth(1).unwrap_or_else(|| {
        eprintln!("用法: vocab_info <model.gguf>");
        std::process::exit(2);
    });

    let params = ModelParams {
        vocab_only: true,
        ..ModelParams::default()
    };
    let model = Model::load_with(&path, params)?;

    let info = model.info()?;
    println!("desc: {}", info.desc);
    println!("n_vocab: {}", info.n_vocab);
    println!("n_ctx_train: {}", info.n_ctx_train);
    println!(
        "bos/eos/eot: {}/{}/{}",
        info.bos_token_id, info.eos_token_id, info.eot_token_id
    );
    println!(
        "chat_template: {:?}",
        info.chat_template.as_deref().map(str::len)
    );
    println!("metadata keys: {}", info.metadata.len());

    let text = "Hello, 世界!";
    let tokens = model.tokenize(text, true, true)?;
    println!("tokenize({text:?}) -> {tokens:?}");

    let back = model.detokenize(&tokens, true, false)?;
    println!("detokenize -> {back:?}");

    let pieces: Vec<String> = tokens
        .iter()
        .map(|&t| model.token_to_piece(t, true).unwrap_or_default())
        .collect();
    println!("pieces -> {:?}", pieces.join("|"));

    println!("system_info: {}", rulama::system_info());
    Ok(())
}
