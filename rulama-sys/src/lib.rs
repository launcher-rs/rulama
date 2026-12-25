//! # rulama-sys
//!
//! llama.cpp（基于 ggml 的大语言模型推理引擎）的底层 FFI 绑定。
//!
//! 本 crate 只做两件事：
//! 1. 在 `build.rs` 里用 CMake 构建上游 `llama` / `ggml` 静态库，并用
//!    bindgen 从 `capi.h` 生成绑定；
//! 2. 在 `lib.rs` 里把生成的绑定导出为 `rulama_sys::*`。
//!
//! 高层、安全的 API 位于 `rulama` crate。

#![allow(non_camel_case_types)]
#![allow(non_snake_case)]
#![allow(non_upper_case_globals)]

// 由 build.rs 生成的 C ABI 绑定（来自 capi.h）。
//
// 句柄类型：
// - `rulama_model`   —— 已加载的模型（词表 / 元数据 / tokenize）；
// - `rulama_context` —— 推理上下文（KV 缓存 / decode / logits / embedding）；
// - `rulama_sampler` —— 采样链。
//
// 约定：函数返回 0 成功 / 非 0 出错；错误信息由 `rulama_last_error()`
// 获取；`char*` / `int32_t*` / `float*` 返回值非 NULL 时需用对应的 free() 释放。
include!(concat!(env!("OUT_DIR"), "/bindings.rs"));
