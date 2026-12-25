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
//! 最简用法（自动选设备、自动分层、贪婪采样）：
//!
//! ```no_run
//! use rulama::{ChatMessage, Model};
//!
//! let model = Model::load("model.gguf")?;
//! println!("{}", model.complete("用一句话介绍 Rust。", 128)?);
//!
//! let answer = model.chat(&[ChatMessage::user("你好")], 128)?;
//! println!("{answer}");
//! # Ok::<(), rulama::Error>(())
//! ```
//!
//! 需要复用上下文、流式输出或调参时使用底层组合：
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
    ChatMessage, ContextParams, DeviceInfo, DeviceKind, FlashAttn, GenerationStats, LazyMode,
    LoadMode, ModelInfo, ModelParams, PoolingType, SamplerParams,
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

/// 列出当前可用的计算设备（CPU 与已编译后端发现的 GPU）。
///
/// 返回顺序与 [`DeviceInfo::index`] 一致；设备名可传给
/// [`ModelParams::with_device`] 指定推理设备。
///
/// # Errors
///
/// 设备枚举失败或返回的 JSON 无法解析时返回 [`Error`]。
pub fn devices() -> Result<Vec<DeviceInfo>, Error> {
    model::ensure_backend();
    let mut out: *mut std::os::raw::c_char = std::ptr::null_mut();
    // SAFETY: out 为栈上有效指针；C ABI 成功时写入 malloc 分配的字符串。
    let rc = unsafe { rulama_sys::rulama_devices_json(&mut out) };
    ffi::check_rc(rc)?;
    // SAFETY: 成功路径下 out 由 C 侧分配，需用 rulama_free_string 释放。
    let json = unsafe { ffi::take_string(out)? };
    Ok(serde_json::from_str(&json)?)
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

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used)]
mod tests {
    use super::*;

    #[test]
    fn devices_lists_at_least_cpu() {
        let devs = devices().expect("设备枚举失败");
        assert!(
            devs.iter().any(|d| d.kind == DeviceKind::Cpu),
            "设备列表应至少包含 CPU: {devs:?}"
        );
        for (i, d) in devs.iter().enumerate() {
            assert_eq!(d.index as usize, i);
        }
    }
}
