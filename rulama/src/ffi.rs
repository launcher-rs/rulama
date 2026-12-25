//! 内部工具：把原始 C ABI 调用包装成安全的 `Result`。
//!
//! `rulama-sys` 的约定（见 `capi.h`）：
//! - 函数返回 0 成功、非 0 出错；
//! - 出错时可用 `rulama_last_error()` 取得错误信息；
//! - 所有返回的 `char*` / `int32_t*` / `float*` 归调用方所有，用对应的 free 函数释放。

use std::ffi::{CStr, CString};
use std::os::raw::c_char;

use rulama_sys::*;

use crate::error::Error;

/// 将 shim 返回的 `char*` 取出为 UTF-8 字符串并立即释放。
///
/// 非 UTF-8 内容以替换字符（U+FFFD）代替（lossy）：C 侧正常输出均为 UTF-8
/// 文本 / JSON，若含非法序列，调用方看到的是替换后的文本。
///
/// # Safety
///
/// `ptr` 必须是由 `rulama_*` 函数返回且尚未释放的 `char*`，且恰调用一次；
/// 失败路径（C 侧已置 NULL）不得调用。
pub(crate) unsafe fn take_string(ptr: *mut c_char) -> Result<String, Error> {
    if ptr.is_null() {
        return Ok(String::new());
    }
    // SAFETY: 调用方保证 ptr 是 shim 返回的、尚未释放的 char*（见函数 Safety 说明）。
    let s = unsafe { CStr::from_ptr(ptr) }
        .to_string_lossy()
        .into_owned();
    // SAFETY: 同上，shim 要求返回的 char* 用 rulama_free_string 释放。
    unsafe { rulama_free_string(ptr) };
    Ok(s)
}

/// 将 shim 返回的 `char*` 按原始字节拷出并立即释放（不做 UTF-8 转换）。
///
/// 供字节级流式反分词使用：单个 token 的字节可能只是某个 UTF-8 字符的一部分。
///
/// # Safety
///
/// `ptr` 必须是由 `rulama_*` 函数返回且尚未释放的 `char*`（长度 `len`），
/// 且恰调用一次；`ptr` 为 NULL 时不会解引用。
pub(crate) unsafe fn take_bytes(ptr: *mut c_char, len: usize) -> Vec<u8> {
    if ptr.is_null() {
        return Vec::new();
    }
    let v = if len == 0 {
        Vec::new()
    } else {
        // SAFETY: 调用方保证 ptr 有效且至少可读 len 个字节。
        unsafe { std::slice::from_raw_parts(ptr.cast::<u8>(), len) }.to_vec()
    };
    // SAFETY: 同上，shim 要求返回的 char* 用 rulama_free_string 释放。
    unsafe { rulama_free_string(ptr) };
    v
}

/// 将 `rulama_tokenize` 返回的 token 数组拷贝为 `Vec` 并释放。
///
/// # Safety
///
/// `ptr` 必须是 `rulama_tokenize` 返回且尚未释放的 `int32_t*`（长度 `len`）。
pub(crate) unsafe fn take_tokens(ptr: *mut i32, len: usize) -> Vec<i32> {
    if ptr.is_null() || len == 0 {
        if !ptr.is_null() {
            // SAFETY: ptr 由 rulama_tokenize 分配，此处释放一次。
            unsafe { rulama_free_tokens(ptr) };
        }
        return Vec::new();
    }
    // SAFETY: 调用方保证 ptr 有效且长度至少为 len。
    let v = unsafe { std::slice::from_raw_parts(ptr, len) }.to_vec();
    // SAFETY: 同上，释放一次。
    unsafe { rulama_free_tokens(ptr) };
    v
}

/// 将 `rulama_context_embed` 返回的浮点数组拷贝为 `Vec` 并释放。
///
/// # Safety
///
/// `ptr` 必须是 `rulama_context_embed` 返回且尚未释放的 `float*`（长度 `len`）。
pub(crate) unsafe fn take_floats(ptr: *mut f32, len: usize) -> Vec<f32> {
    if ptr.is_null() || len == 0 {
        if !ptr.is_null() {
            // SAFETY: ptr 由 rulama_context_embed 分配，此处释放一次。
            unsafe { rulama_free_floats(ptr) };
        }
        return Vec::new();
    }
    // SAFETY: 调用方保证 ptr 有效且长度至少为 len。
    let v = unsafe { std::slice::from_raw_parts(ptr, len) }.to_vec();
    // SAFETY: 同上，释放一次。
    unsafe { rulama_free_floats(ptr) };
    v
}

/// 获取最近一次错误的描述信息（由 shim 持有，无需释放）。
pub(crate) fn last_error() -> String {
    // SAFETY: rulama_last_error 返回线程局部缓冲的借用指针，可能为 NULL。
    unsafe {
        let p = rulama_last_error();
        if p.is_null() {
            String::from("(无错误信息)")
        } else {
            CStr::from_ptr(p).to_string_lossy().into_owned()
        }
    }
}

/// 检查 C ABI 返回值，非 0 时附加错误信息并返回 `Err`。
pub(crate) fn check_rc(rc: i32) -> Result<(), Error> {
    if rc == 0 {
        Ok(())
    } else {
        Err(Error::Ffi(last_error()))
    }
}

/// 构造 CString，用于把 UTF-8 字符串传给 C 边界。
pub(crate) fn cstring(s: &str) -> Result<CString, Error> {
    CString::new(s).map_err(Error::from)
}
