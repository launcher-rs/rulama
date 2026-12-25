//! 推理上下文：KV 缓存、decode、logits、embedding 与生成循环。

use std::ptr;

use rulama_sys as sys;

use crate::detokenizer::StreamDetokenizer;
use crate::error::Error;
use crate::ffi;
use crate::model::Model;
use crate::sampler::Sampler;
use crate::types::{ContextParams, GenerationStats};

/// 推理上下文（一次会话的 KV 缓存与状态）。
///
/// 借用 [`Model`]：上下文必须在模型释放前销毁（类型系统保证）。
/// 上下文内部维护 `n_past`（下一个待写入位置），`decode` 会自动推进；
/// [`clear`](Context::clear) 会清空 KV 缓存并把 `n_past` 归零。
pub struct Context<'m> {
    ptr: *mut sys::rulama_context,
    model: &'m Model,
    n_past: i32,
}

impl<'m> Context<'m> {
    /// 创建上下文（`params` 为默认配置时可用 `ContextParams::default()`）。
    ///
    /// # Errors
    ///
    /// 上下文创建失败（如 `n_ctx` 过大、内存不足）时返回 [`Error`]。
    pub fn new(model: &'m Model, params: ContextParams) -> Result<Self, Error> {
        let sys_params = params.to_sys();
        // SAFETY: model.as_ptr() 有效；sys_params 为栈上有效结构体。
        let ptr = unsafe { sys::rulama_context_new(model.as_ptr(), &sys_params) };
        if ptr.is_null() {
            return Err(Error::NullHandle(ffi::last_error()));
        }
        Ok(Self {
            ptr,
            model,
            n_past: 0,
        })
    }

    /// 借用底层上下文指针（供 `Sampler::sample` 使用）。
    pub(crate) fn as_ptr(&mut self) -> *mut sys::rulama_context {
        self.ptr
    }

    /// 上下文实际使用的长度。
    pub fn n_ctx(&self) -> u32 {
        // SAFETY: self.ptr 有效。
        unsafe { sys::rulama_context_n_ctx(self.ptr) }
    }

    /// 单次 decode 允许的最大逻辑批大小。
    pub fn n_batch(&self) -> u32 {
        // SAFETY: self.ptr 有效。
        unsafe { sys::rulama_context_n_batch(self.ptr) }
    }

    /// 物理批大小。
    pub fn n_ubatch(&self) -> u32 {
        // SAFETY: self.ptr 有效。
        unsafe { sys::rulama_context_n_ubatch(self.ptr) }
    }

    /// 下一个待写入的 token 位置（即当前已解码的 token 数）。
    pub fn n_past(&self) -> i32 {
        self.n_past
    }

    /// 清空 KV 缓存并重置位置计数（开始一次全新对话）。
    ///
    /// # Errors
    ///
    /// 底层 C ABI 调用失败时返回 [`Error`]。
    pub fn clear(&mut self) -> Result<(), Error> {
        // SAFETY: self.ptr 有效。
        let rc = unsafe { sys::rulama_context_clear(self.ptr) };
        ffi::check_rc(rc)?;
        self.n_past = 0;
        Ok(())
    }

    /// 在当前 `n_past` 位置解码一批 token（自动推进 `n_past`）。
    ///
    /// 仅最后一个 token 输出 logits，可随后用 [`logits`](Context::logits)
    /// 读取或用 [`Sampler::sample`] 采样。
    ///
    /// # Errors
    ///
    /// KV 槽位不足时返回 [`Error::KvSlotUnavailable`]；其他底层失败返回 [`Error::Ffi`]。
    pub fn decode(&mut self, tokens: &[i32], seq_id: i32) -> Result<(), Error> {
        if tokens.is_empty() {
            return Ok(());
        }
        let pos0 = self.n_past;
        self.decode_at(tokens, pos0, seq_id)?;
        self.n_past = pos0 + tokens.len() as i32;
        Ok(())
    }

    /// 在指定位置 `pos0` 解码一批 token（不修改 `n_past`）。
    ///
    /// # Errors
    ///
    /// `tokens` 为空、KV 槽位不足或底层 decode 失败时返回 [`Error`]。
    pub fn decode_at(&mut self, tokens: &[i32], pos0: i32, seq_id: i32) -> Result<(), Error> {
        if tokens.is_empty() {
            return Err(Error::Other("tokens 不能为空".to_string()));
        }
        // SAFETY: self.ptr 有效；tokens 切片在调用期间有效。
        let rc = unsafe {
            sys::rulama_context_decode(self.ptr, tokens.as_ptr(), tokens.len(), pos0, seq_id)
        };
        match rc {
            0 => Ok(()),
            1 => Err(Error::KvSlotUnavailable),
            _ => Err(Error::Ffi(ffi::last_error())),
        }
    }

    /// 最近一次 decode 的最后一个 token 的 logits（长度 `n_vocab`）。
    ///
    /// 借用指针，在下一次 decode 前有效；尚无可用 logits 时返回 `None`。
    pub fn logits(&self) -> Option<&[f32]> {
        let mut n_vocab: i32 = 0;
        // SAFETY: self.ptr 有效；返回值由 llama.cpp 借用，生命周期受 &self 约束。
        let p = unsafe { sys::rulama_context_logits(self.ptr, &mut n_vocab) };
        if p.is_null() || n_vocab <= 0 {
            None
        } else {
            // SAFETY: p 指向至少 n_vocab 个 f32，借用期间保持有效。
            Some(unsafe { std::slice::from_raw_parts(p, n_vocab as usize) })
        }
    }

    /// 计算一段 token 的 embedding（内部会先清空 KV 缓存）。
    ///
    /// 上下文创建时须开启 `embeddings`；池化类型由 [`ContextParams::pooling_type`]
    /// 或模型元数据决定。
    ///
    /// # Errors
    ///
    /// `tokens` 为空、上下文未开启 `embeddings` 或底层 decode 失败时返回 [`Error`]。
    pub fn embed(&mut self, tokens: &[i32], seq_id: i32) -> Result<Vec<f32>, Error> {
        if tokens.is_empty() {
            return Err(Error::Other("tokens 不能为空".to_string()));
        }
        let mut out: *mut f32 = ptr::null_mut();
        let mut dim: usize = 0;
        // SAFETY: self.ptr 有效；tokens 切片在调用期间有效；out / dim 为栈上指针。
        let rc = unsafe {
            sys::rulama_context_embed(
                self.ptr,
                tokens.as_ptr(),
                tokens.len(),
                seq_id,
                &mut out,
                &mut dim,
            )
        };
        ffi::check_rc(rc)?;
        self.n_past = 0;
        // SAFETY: 成功路径下 out 由 C 侧 malloc 分配，长度 dim，需用 rulama_free_floats 释放。
        Ok(unsafe { ffi::take_floats(out, dim) })
    }

    /// 从当前 `n_past` 位置开始执行一次生成循环。
    ///
    /// 1. 分块（按 `n_batch`）解码 `prompt_tokens`；
    /// 2. 循环采样：遇到 EOG 结束符停止；用 [`StreamDetokenizer`] 把 token
    ///    字节流拼成完整 UTF-8 文本后交给 `on_piece`（返回 `false` 可提前停止）；
    ///    再把该 token 解码回去继续生成；
    /// 3. 最多生成 `max_tokens` 个 token。
    ///
    /// 回调只会收到完整文本：byte-fallback 词表中跨 token 的多字节字符会等
    /// 字节凑齐后再一次性交付，不会出现 `U+FFFD` 乱码。正常结束（EOG 或达到
    /// `max_tokens`）时会冲刷缓冲区尾部。
    ///
    /// 生成前如需全新对话，请先调用 [`clear`](Context::clear)。
    ///
    /// # Errors
    ///
    /// `prompt_tokens` 为空、KV 槽位不足、采样或解码失败时返回 [`Error`]。
    pub fn generate<F>(
        &mut self,
        prompt_tokens: &[i32],
        sampler: &mut Sampler,
        max_tokens: usize,
        mut on_piece: F,
    ) -> Result<GenerationStats, Error>
    where
        F: FnMut(&str) -> bool,
    {
        if prompt_tokens.is_empty() {
            return Err(Error::Other("prompt_tokens 不能为空".to_string()));
        }

        let batch = self.n_batch().max(1) as usize;
        for chunk in prompt_tokens.chunks(batch) {
            self.decode(chunk, 0)?;
        }

        let mut detok = StreamDetokenizer::new(self.model, true);
        let mut generated = 0usize;
        let mut stopped = false;
        while generated < max_tokens {
            let token = sampler.sample(self)?;
            if self.model.is_eog(token) {
                break;
            }
            generated += 1;
            let piece = detok.push(token)?;
            if !piece.is_empty() && !on_piece(&piece) {
                stopped = true;
                break;
            }
            self.decode(&[token], 0)?;
        }
        if !stopped {
            let tail = detok.finish();
            if !tail.is_empty() {
                on_piece(&tail);
            }
        }

        Ok(GenerationStats {
            prompt_tokens: prompt_tokens.len(),
            generated_tokens: generated,
        })
    }
}

impl Drop for Context<'_> {
    fn drop(&mut self) {
        // SAFETY: self.ptr 由 rulama_context_new 返回，此处释放一次。
        unsafe { sys::rulama_context_free(self.ptr) };
    }
}
