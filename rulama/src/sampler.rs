//! 采样器：封装 llama.cpp 的采样链（temperature / top-k / top-p / min-p / 重复惩罚）。

use rulama_sys as sys;

use crate::context::Context;
use crate::error::Error;
use crate::ffi;
use crate::model::Model;
use crate::types::SamplerParams;

/// 采样器（持有 llama.cpp 采样链）。
pub struct Sampler {
    ptr: *mut sys::rulama_sampler,
}

// SAFETY: 采样器内部状态只通过 &mut self 访问（sample/reset 均需可变借用）。
unsafe impl Send for Sampler {}

impl Sampler {
    /// 创建采样器。`model` 仅用于查询词表大小（重复惩罚需要），不持有其引用。
    ///
    /// # Errors
    ///
    /// 底层采样链创建失败时返回 [`Error`]。
    pub fn new(model: &Model, params: SamplerParams) -> Result<Self, Error> {
        let sys_params = params.to_sys();
        // SAFETY: model.as_ptr() 有效；sys_params 为栈上有效结构体。
        let ptr = unsafe { sys::rulama_sampler_new(model.as_ptr(), &sys_params) };
        if ptr.is_null() {
            return Err(Error::NullHandle(ffi::last_error()));
        }
        Ok(Self { ptr })
    }

    /// 重置采样器内部状态（清空惩罚窗口等）。
    pub fn reset(&mut self) {
        // SAFETY: self.ptr 有效。
        unsafe { sys::rulama_sampler_reset(self.ptr) };
    }

    /// 在上下文最近一次 decode 的 logits 上采样一个 token，并接受该 token
    /// （更新采样器内部状态）。
    ///
    /// # Errors
    ///
    /// 上下文尚无可用 logits 或底层采样失败时返回 [`Error`]。
    pub fn sample(&mut self, ctx: &mut Context<'_>) -> Result<i32, Error> {
        // SAFETY: self.ptr 与 ctx.ptr 均有效，且 ctx 为可变借用（无并发访问）。
        let id = unsafe { sys::rulama_sampler_sample(self.ptr, ctx.as_ptr()) };
        if id < 0 {
            return Err(Error::Ffi(ffi::last_error()));
        }
        Ok(id)
    }
}

impl Drop for Sampler {
    fn drop(&mut self) {
        // SAFETY: self.ptr 由 rulama_sampler_new 返回，此处释放一次。
        unsafe { sys::rulama_sampler_free(self.ptr) };
    }
}
