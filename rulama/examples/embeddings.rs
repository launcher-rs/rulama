//! embedding 示例：为一段文本计算句向量并打印维度与前几个分量。
//!
//! 需要 embedding 模型（如 bge / nomic-embed 等 GGUF）。
//!
//! 用法：
//! ```bash
//! cargo run -p rulama --example embeddings -- embedding-model.gguf "hello world"
//! ```

use rulama::{Context, ContextParams, Model};

fn main() -> Result<(), rulama::Error> {
    let mut args = std::env::args().skip(1);
    let model_path = args.next().unwrap_or_else(|| {
        eprintln!("用法: embeddings <embedding-model.gguf> [text]");
        std::process::exit(2);
    });
    let text = args.next().unwrap_or_else(|| "hello world".to_string());

    let model = Model::load(&model_path)?;
    let tokens = model.tokenize(&text, true, true)?;
    println!("token 数: {}", tokens.len());

    let params = ContextParams {
        embeddings: true,
        n_threads: 4,
        ..ContextParams::default()
    };
    let mut ctx = Context::new(&model, params)?;
    let vector = ctx.embed(&tokens, 0)?;

    println!("embedding 维度: {}", vector.len());
    let head: Vec<String> = vector.iter().take(8).map(|v| format!("{v:.4}")).collect();
    println!("前 8 个分量: [{}]", head.join(", "));

    // 顺带演示 L2 范数（归一化后可直接做余弦相似度）。
    let norm = vector.iter().map(|v| v * v).sum::<f32>().sqrt();
    println!("L2 范数: {norm:.4}");
    Ok(())
}
