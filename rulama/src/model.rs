//! 已加载的模型：元数据 / 词表 / 分词 / 聊天模板。

use std::ffi::{CStr, CString};
use std::path::Path;
use std::ptr;
use std::sync::Once;

use rulama_sys as sys;

use crate::context::Context;
use crate::error::Error;
use crate::ffi;
use crate::sampler::Sampler;
use crate::types::{
    ChatMessage, ContextParams, GenerationStats, ModelInfo, ModelParams, SamplerParams,
};

/// 进程内只初始化一次 llama.cpp 后端。
pub(crate) fn ensure_backend() {
    static ONCE: Once = Once::new();
    ONCE.call_once(|| {
        // SAFETY: llama_backend_init 进程内幂等，Once 保证只调用一次。
        unsafe { sys::rulama_backend_init() };
    });
}

/// 已加载的模型。
///
/// 模型在加载后只读，可在多个线程间共享（`Send + Sync`）。
/// [`Context`](crate::Context) 借用 `Model`，因此 `Model` 必须在所有
/// 由它创建的 `Context` 释放前保持存活。
pub struct Model {
    ptr: *mut sys::rulama_model,
}

// SAFETY: 模型加载后只读；llama.cpp 的 tokenize / 词表查询等只读操作可并发。
unsafe impl Send for Model {}
// SAFETY: 同上。
unsafe impl Sync for Model {}

impl Model {
    /// 以默认参数加载模型（`n_gpu_layers = -1`，即能卸载的层全部卸载到 GPU）。
    ///
    /// # Errors
    ///
    /// 路径非法、模型文件损坏或加载失败时返回 [`Error`]。
    pub fn load<P: AsRef<Path>>(path: P) -> Result<Self, Error> {
        Self::load_with(path, ModelParams::default())
    }

    /// 以指定参数加载模型。
    ///
    /// 默认参数即自动模式：有 GPU 用 GPU、没有回退 CPU，并按显存自动分层。
    ///
    /// # Errors
    ///
    /// 路径非法、指定设备不存在、模型文件损坏或加载失败时返回 [`Error`]。
    pub fn load_with<P: AsRef<Path>>(path: P, params: ModelParams) -> Result<Self, Error> {
        ensure_backend();
        let path_ref = path.as_ref();
        let path_str = path_ref
            .to_str()
            .ok_or_else(|| Error::NonUtf8Path(path_ref.to_path_buf()))?;
        let c_path = ffi::cstring(path_str)?;
        let device_index: i32 = if let Some(index) = params.device_index {
            i32::try_from(index).map_err(|_| Error::Other(format!("设备索引越界: {index}")))?
        } else if let Some(name) = params.device.as_deref() {
            let c_name = ffi::cstring(name)?;
            // SAFETY: c_name 为有效的 NUL 结尾字符串。
            let idx = unsafe { sys::rulama_device_find(c_name.as_ptr()) };
            if idx < 0 {
                return Err(Error::Other(format!("未找到设备: {name}")));
            }
            idx
        } else {
            -1
        };
        let sys_params = params.to_sys(device_index);
        // SAFETY: c_path 为有效的 NUL 结尾字符串；sys_params 为栈上有效结构体。
        let ptr = unsafe { sys::rulama_model_load(c_path.as_ptr(), &sys_params) };
        if ptr.is_null() {
            return Err(Error::NullHandle(ffi::last_error()));
        }
        Ok(Self { ptr })
    }

    /// 最简生成：用默认自动配置创建上下文与采样器（贪婪采样），返回完整文本。
    ///
    /// 不想理解 `Context` / `Sampler` / 层数的话用这个即可；适合一次性调用。
    /// 需要多轮复用、流式输出或调参时请用 [`Context`] + [`Sampler`]，
    /// 或 [`complete_stream`](Model::complete_stream)。
    ///
    /// # Errors
    ///
    /// 分词、创建上下文、采样或解码失败时返回 [`Error`]。
    pub fn complete(&self, prompt: &str, max_tokens: usize) -> Result<String, Error> {
        let mut text = String::new();
        self.complete_stream(prompt, max_tokens, |piece| {
            text.push_str(piece);
            true
        })?;
        Ok(text)
    }

    /// 最简生成的流式版本：每凑齐一段完整 UTF-8 文本就调用一次 `on_piece`
    /// （返回 `false` 可提前停止）。
    ///
    /// # Errors
    ///
    /// 分词、创建上下文、采样或解码失败时返回 [`Error`]。
    pub fn complete_stream<F>(
        &self,
        prompt: &str,
        max_tokens: usize,
        on_piece: F,
    ) -> Result<GenerationStats, Error>
    where
        F: FnMut(&str) -> bool,
    {
        let tokens = self.tokenize(prompt, true, true)?;
        let mut ctx = Context::new(self, ContextParams::default())?;
        let mut sampler = Sampler::new(self, SamplerParams::default())?;
        ctx.generate(&tokens, &mut sampler, max_tokens, on_piece)
    }

    /// 最简对话：套用模型内置聊天模板后生成回答（贪婪采样）。
    ///
    /// 模板渲染结果已包含特殊 token，因此分词时不额外添加 BOS/EOS。
    ///
    /// # Errors
    ///
    /// 无可用聊天模板、分词、创建上下文、采样或解码失败时返回 [`Error`]。
    pub fn chat(&self, messages: &[ChatMessage<'_>], max_tokens: usize) -> Result<String, Error> {
        let mut text = String::new();
        self.chat_stream(messages, max_tokens, |piece| {
            text.push_str(piece);
            true
        })?;
        Ok(text)
    }

    /// 最简对话的流式版本。
    ///
    /// # Errors
    ///
    /// 无可用聊天模板、分词、创建上下文、采样或解码失败时返回 [`Error`]。
    pub fn chat_stream<F>(
        &self,
        messages: &[ChatMessage<'_>],
        max_tokens: usize,
        on_piece: F,
    ) -> Result<GenerationStats, Error>
    where
        F: FnMut(&str) -> bool,
    {
        let prompt = self.apply_chat_template(messages, None, true)?;
        let tokens = self.tokenize(&prompt, false, true)?;
        let mut ctx = Context::new(self, ContextParams::default())?;
        let mut sampler = Sampler::new(self, SamplerParams::default())?;
        ctx.generate(&tokens, &mut sampler, max_tokens, on_piece)
    }

    pub(crate) fn as_ptr(&self) -> *const sys::rulama_model {
        self.ptr
    }

    /// 读取模型元数据（JSON 由 C 侧生成后反序列化）。
    ///
    /// # Errors
    ///
    /// C ABI 调用失败或 JSON 解析失败时返回 [`Error`]。
    pub fn info(&self) -> Result<ModelInfo, Error> {
        let mut out: *mut std::os::raw::c_char = ptr::null_mut();
        // SAFETY: self.ptr 有效；out 为栈上指针。
        let rc = unsafe { sys::rulama_model_info_json(self.ptr, &mut out) };
        ffi::check_rc(rc)?;
        // SAFETY: 成功路径下 out 由 C 侧分配，需用 rulama_free_string 释放。
        let json = unsafe { ffi::take_string(out)? };
        Ok(serde_json::from_str(&json)?)
    }

    /// 模型的默认聊天模板（不存在时为 `None`）。
    pub fn chat_template(&self) -> Option<&str> {
        // SAFETY: 返回借用指针，生命周期与模型相同。
        let p = unsafe { sys::rulama_model_chat_template(self.ptr) };
        if p.is_null() {
            None
        } else {
            // SAFETY: p 非空且由 llama.cpp 保证为 NUL 结尾的 UTF-8 文本。
            Some(unsafe { CStr::from_ptr(p) }.to_str().unwrap_or(""))
        }
    }

    /// 词表大小。
    pub fn n_vocab(&self) -> i32 {
        // SAFETY: self.ptr 有效。
        unsafe { sys::rulama_model_n_vocab(self.ptr) }
    }

    /// 训练时的上下文长度。
    pub fn n_ctx_train(&self) -> i32 {
        // SAFETY: self.ptr 有效。
        unsafe { sys::rulama_model_n_ctx_train(self.ptr) }
    }

    /// 嵌入维度。
    pub fn n_embd(&self) -> i32 {
        // SAFETY: self.ptr 有效。
        unsafe { sys::rulama_model_n_embd(self.ptr) }
    }

    /// 输出嵌入维度。
    pub fn n_embd_out(&self) -> i32 {
        // SAFETY: self.ptr 有效。
        unsafe { sys::rulama_model_n_embd_out(self.ptr) }
    }

    /// BOS token id。
    pub fn bos_token_id(&self) -> i32 {
        // SAFETY: self.ptr 有效。
        unsafe { sys::rulama_vocab_bos(self.ptr) }
    }

    /// EOS token id。
    pub fn eos_token_id(&self) -> i32 {
        // SAFETY: self.ptr 有效。
        unsafe { sys::rulama_vocab_eos(self.ptr) }
    }

    /// EOT（end-of-turn）token id。
    pub fn eot_token_id(&self) -> i32 {
        // SAFETY: self.ptr 有效。
        unsafe { sys::rulama_vocab_eot(self.ptr) }
    }

    /// 词表是否默认添加 BOS。
    pub fn add_bos(&self) -> bool {
        // SAFETY: self.ptr 有效。
        unsafe { sys::rulama_vocab_add_bos(self.ptr) != 0 }
    }

    /// 词表是否默认添加 EOS。
    pub fn add_eos(&self) -> bool {
        // SAFETY: self.ptr 有效。
        unsafe { sys::rulama_vocab_add_eos(self.ptr) != 0 }
    }

    /// 判断 token 是否为生成结束符（EOG：EOS / EOT 等）。
    pub fn is_eog(&self, token: i32) -> bool {
        // SAFETY: self.ptr 有效。
        unsafe { sys::rulama_vocab_is_eog(self.ptr, token) != 0 }
    }

    /// 文本 -> token 数组。
    ///
    /// - `add_special`：按词表配置添加 BOS/EOS；
    /// - `parse_special`：解析文本中的特殊 token（如 `"<|im_start|>"`）。
    ///
    /// # Errors
    ///
    /// 文本含 NUL 字节或底层分词失败时返回 [`Error`]。
    pub fn tokenize(
        &self,
        text: &str,
        add_special: bool,
        parse_special: bool,
    ) -> Result<Vec<i32>, Error> {
        let c_text = ffi::cstring(text)?;
        let mut out: *mut i32 = ptr::null_mut();
        let mut len: usize = 0;
        // SAFETY: c_text 有效；out / len 为栈上指针。
        let rc = unsafe {
            sys::rulama_tokenize(
                self.ptr,
                c_text.as_ptr(),
                i32::from(add_special),
                i32::from(parse_special),
                &mut out,
                &mut len,
            )
        };
        ffi::check_rc(rc)?;
        // SAFETY: 成功路径下 out 由 C 侧 malloc 分配，长度 len，需用 rulama_free_tokens 释放。
        Ok(unsafe { ffi::take_tokens(out, len) })
    }

    /// 单个 token -> 原始字节片段（不做 UTF-8 解码）。
    ///
    /// byte-fallback 词表会把一个多字节字符拆到多个 token 上，此时单个 token
    /// 的字节不是合法 UTF-8。需要逐 token 拼接文本时用
    /// [`StreamDetokenizer`](crate::StreamDetokenizer)
    /// （或 [`Context::generate`](crate::Context::generate)），不要直接转 `String`。
    ///
    /// # Errors
    ///
    /// 底层 C ABI 调用失败时返回 [`Error`]。
    pub fn token_to_bytes(&self, token: i32, special: bool) -> Result<Vec<u8>, Error> {
        let mut out: *mut std::os::raw::c_char = ptr::null_mut();
        let mut len: usize = 0;
        // SAFETY: self.ptr 有效；out / len 为栈上指针。
        let rc = unsafe {
            sys::rulama_token_to_piece(self.ptr, token, 0, i32::from(special), &mut out, &mut len)
        };
        ffi::check_rc(rc)?;
        // SAFETY: 成功路径下 out 由 C 侧分配（长度 len），需用 rulama_free_string 释放。
        Ok(unsafe { ffi::take_bytes(out, len) })
    }

    /// 单个 token -> 文本片段（UTF-8 宽松解码：非法字节替换为 `U+FFFD`）。
    ///
    /// 注意：byte-fallback 词表下跨 token 的字符会在此处变成替换字符；
    /// 流式拼接请用 [`StreamDetokenizer`](crate::StreamDetokenizer)。
    ///
    /// # Errors
    ///
    /// 底层 C ABI 调用失败时返回 [`Error`]。
    pub fn token_to_piece(&self, token: i32, special: bool) -> Result<String, Error> {
        Ok(String::from_utf8_lossy(&self.token_to_bytes(token, special)?).into_owned())
    }

    /// token 数组 -> 文本。
    ///
    /// - `remove_special`：移除 BOS/EOS 等特殊 token；
    /// - `unparse_special`：把特殊 token 渲染进输出文本。
    ///
    /// # Errors
    ///
    /// 底层 C ABI 调用失败时返回 [`Error`]。
    pub fn detokenize(
        &self,
        tokens: &[i32],
        remove_special: bool,
        unparse_special: bool,
    ) -> Result<String, Error> {
        let mut out: *mut std::os::raw::c_char = ptr::null_mut();
        let mut len: usize = 0;
        // SAFETY: self.ptr 有效；tokens 切片有效（空切片允许空指针）；out / len 为栈上指针。
        let rc = unsafe {
            sys::rulama_detokenize(
                self.ptr,
                tokens.as_ptr(),
                tokens.len(),
                i32::from(remove_special),
                i32::from(unparse_special),
                &mut out,
                &mut len,
            )
        };
        ffi::check_rc(rc)?;
        // SAFETY: 成功路径下 out 由 C 侧分配，需用 rulama_free_string 释放。
        unsafe { ffi::take_string(out) }
    }

    /// 应用聊天模板，输出渲染后的 prompt 文本。
    ///
    /// - `template`：`None` 表示使用模型内置模板；
    /// - `add_assistant`：是否追加 assistant 起始标记。
    ///
    /// # Errors
    ///
    /// 无可用模板、消息含 NUL 字节或底层调用失败时返回 [`Error`]。
    pub fn apply_chat_template(
        &self,
        messages: &[ChatMessage<'_>],
        template: Option<&str>,
        add_assistant: bool,
    ) -> Result<String, Error> {
        let roles: Vec<CString> = messages
            .iter()
            .map(|m| ffi::cstring(m.role))
            .collect::<Result<_, _>>()?;
        let contents: Vec<CString> = messages
            .iter()
            .map(|m| ffi::cstring(m.content))
            .collect::<Result<_, _>>()?;
        let sys_messages: Vec<sys::rulama_chat_message> = roles
            .iter()
            .zip(contents.iter())
            .map(|(role, content)| sys::rulama_chat_message {
                role: role.as_ptr(),
                content: content.as_ptr(),
            })
            .collect();
        let tmpl_c = match template {
            Some(t) => Some(ffi::cstring(t)?),
            None => None,
        };
        let tmpl_ptr = tmpl_c.as_ref().map_or(ptr::null(), |c| c.as_ptr());

        let mut out: *mut std::os::raw::c_char = ptr::null_mut();
        let mut len: usize = 0;
        // SAFETY: 所有指针均指向在本次调用期间有效的 NUL 结尾字符串。
        let rc = unsafe {
            sys::rulama_chat_apply_template(
                self.ptr,
                tmpl_ptr,
                sys_messages.as_ptr(),
                sys_messages.len(),
                i32::from(add_assistant),
                &mut out,
                &mut len,
            )
        };
        ffi::check_rc(rc)?;
        // SAFETY: 成功路径下 out 由 C 侧分配，需用 rulama_free_string 释放。
        unsafe { ffi::take_string(out) }
    }
}

impl Drop for Model {
    fn drop(&mut self) {
        // SAFETY: self.ptr 由 rulama_model_load 返回，此处释放一次。
        unsafe { sys::rulama_model_free(self.ptr) };
    }
}
