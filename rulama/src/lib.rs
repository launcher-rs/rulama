//! # rulama
//!
//! llama.cpp（基于 ggml 的大语言模型推理引擎）的高层安全 Rust 封装。
//!
//! 底层 FFI 位于 [`rulama_sys`]；本 crate 在其之上提供类型安全的
//! [`Model`] / [`Context`] / [`Sampler`] API 与生成循环，并把所有跨 C 边界的
//! 资源管理（句柄释放、字符串 / 数组所有权）封装在安全的 `Drop` 与类型系统中。
//!
//! ## 快速上手
//!
//! ```no_run
//! use rulama::{Context, Model, Sampler, SamplerParams};
//!
//! let model = Model::load("model.gguf")?;
//! let mut ctx = Context::new(&model, Default::default())?;
//! let mut sampler = Sampler::new(&model, SamplerParams::default())?;
//!
//! let tokens = model.tokenize("你好", true, true)?;
//! ctx.generate(&tokens, &mut sampler, 64, |piece| {
//!     print!("{piece}");
//!     true
//! })?;
//! # Ok::<(), rulama::Error>(())
//! ```
//!
//! ## 资源生命周期
//!
//! - [`Model`]、[`Context`]、[`Sampler`] 各自持有 C 句柄并在 `Drop` 中释放；
//! - [`Context`] 借用 [`Model`]（`Context<'m>`），编译期保证模型比上下文活得久；
//! - [`Sampler`] 独立于模型（仅构造时查询词表大小），可在多个上下文间复用
//!   （但生成状态会累积，切换对话时请 [`Sampler::reset`]）。

#![deny(clippy::undocumented_unsafe_blocks)]

pub use rulama_sys;

mod error;
pub use error::Error;

mod ffi;

mod types;
pub use types::{
    ChatMessage, ContextParams, FlashAttn, GenerationStats, LazyMode, LoadMode, ModelInfo,
    ModelParams, PoolingType, SamplerParams,
};

mod model;
pub use model::Model;

mod detokenizer;
pub use detokenizer::StreamDetokenizer;

mod context;
pub use context::Context;

mod sampler;
pub use sampler::Sampler;

/// 初始化 llama.cpp 后端（进程内幂等；[`Model::load`] 会自动调用）。
pub fn backend_init() {
    model::ensure_backend();
}

/// 释放 llama.cpp 后端资源（进程退出前可选调用；调用后不应再使用任何句柄）。
pub fn backend_free() {
    // SAFETY: 由调用方保证此时已无存活句柄。
    unsafe { rulama_sys::rulama_backend_free() };
}

/// llama.cpp 的构建 / 后端系统信息（如启用的指令集与设备）。
pub fn system_info() -> String {
    // SAFETY: 返回 llama.cpp 内部的借用字符串（可能为 NULL）。
    let p = unsafe { rulama_sys::rulama_system_info() };
    if p.is_null() {
        return String::new();
    }
    // SAFETY: p 非空且为 NUL 结尾字符串。
    unsafe { std::ffi::CStr::from_ptr(p) }
        .to_string_lossy()
        .into_owned()
}
