//! 流式反分词：把逐个 token 的原始字节拼接成完整 UTF-8 文本。
//!
//! byte-fallback 词表会把一个多字节字符（emoji、CJK、重音字母等）拆到多个
//! token 上，逐 token 解码会产生 `U+FFFD` 乱码。本模块缓冲未完成的字节尾部，
//! 只输出已经完整的文本。

use crate::error::Error;
use crate::model::Model;

/// 流式反分词器：逐 token 喂入，只产出完整 UTF-8 文本。
///
/// ```
/// # use rulama::{Model, StreamDetokenizer};
/// # fn demo(model: &Model, tokens: &[i32]) -> Result<String, rulama::Error> {
/// let mut detok = StreamDetokenizer::new(model, true);
/// let mut text = String::new();
/// for &token in tokens {
///     text.push_str(&detok.push(token)?);
/// }
/// text.push_str(&detok.finish());
/// # Ok(text)
/// # }
/// ```
pub struct StreamDetokenizer<'m> {
    model: &'m Model,
    special: bool,
    pending: Vec<u8>,
}

impl<'m> StreamDetokenizer<'m> {
    /// 创建反分词器。`special` 为 `true` 时保留特殊 token 文本（同
    /// [`Model::token_to_piece`]）。
    pub fn new(model: &'m Model, special: bool) -> Self {
        Self {
            model,
            special,
            pending: Vec::new(),
        }
    }

    /// 喂入一个 token，返回本次新增的完整文本（可能为空：字节还未凑齐一个字符）。
    ///
    /// # Errors
    ///
    /// 底层 token 转字节失败时返回 [`Error`]。
    pub fn push(&mut self, token: i32) -> Result<String, Error> {
        self.pending
            .extend_from_slice(&self.model.token_to_bytes(token, self.special)?);
        Ok(take_complete_utf8(&mut self.pending))
    }

    /// 冲刷缓冲区中剩余的字节（不完整或被中断的序列用 `U+FFFD` 替代）。
    pub fn finish(&mut self) -> String {
        let rest = std::mem::take(&mut self.pending);
        String::from_utf8_lossy(&rest).into_owned()
    }

    /// 缓冲区中尚未构成完整字符的字节数。
    pub fn pending_len(&self) -> usize {
        self.pending.len()
    }
}

/// 从 `pending` 头部取出所有可确定的文本，并把未完成的 UTF-8 尾部留在缓冲区。
///
/// - 合法序列 → 立即产出；
/// - 非法序列（`error_len` 为 `Some`）→ 产出 `U+FFFD` 并跳过；
/// - 不完整尾部（`error_len` 为 `None`）→ 保留，等后续字节。
fn take_complete_utf8(pending: &mut Vec<u8>) -> String {
    let mut out = String::new();
    loop {
        match std::str::from_utf8(pending) {
            Ok(s) => {
                out.push_str(s);
                pending.clear();
                break;
            }
            Err(e) => {
                let valid = e.valid_up_to();
                if valid > 0 {
                    // valid_up_to 保证前缀是合法 UTF-8，lossy 转换不会产生替换字符。
                    out.push_str(&String::from_utf8_lossy(&pending[..valid]));
                }
                match e.error_len() {
                    Some(n) => {
                        out.push(char::REPLACEMENT_CHARACTER);
                        pending.drain(..valid + n);
                    }
                    None => {
                        pending.drain(..valid);
                        break;
                    }
                }
            }
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn passes_ascii_through() {
        let mut pending = b"hello".to_vec();
        assert_eq!(take_complete_utf8(&mut pending), "hello");
        assert!(pending.is_empty());
    }

    #[test]
    fn buffers_split_multibyte_char() {
        // "你" = E4 BD A0，按字节拆成三次喂入。
        let mut pending = vec![0xE4];
        assert_eq!(take_complete_utf8(&mut pending), "");
        assert_eq!(pending, vec![0xE4]);

        pending.push(0xBD);
        assert_eq!(take_complete_utf8(&mut pending), "");
        assert_eq!(pending, vec![0xE4, 0xBD]);

        pending.push(0xA0);
        assert_eq!(take_complete_utf8(&mut pending), "你");
        assert!(pending.is_empty());
    }

    #[test]
    fn keeps_tail_after_valid_prefix() {
        // "a" + 不完整的 "你" 前两字节。
        let mut pending = b"a".to_vec();
        pending.extend_from_slice(&[0xE4, 0xBD]);
        assert_eq!(take_complete_utf8(&mut pending), "a");
        assert_eq!(pending, vec![0xE4, 0xBD]);
    }

    #[test]
    fn replaces_invalid_sequence_and_continues() {
        // 0xFF 是非法起始字节，后续 "ok" 仍应产出。
        let mut pending = vec![0xFF, b'o', b'k'];
        assert_eq!(take_complete_utf8(&mut pending), "\u{FFFD}ok");
        assert!(pending.is_empty());
    }

    #[test]
    fn finish_lossy_on_incomplete_tail() {
        let mut pending = vec![0xE4];
        assert_eq!(take_complete_utf8(&mut pending), "");
        assert_eq!(String::from_utf8_lossy(&pending), "\u{FFFD}");
    }
}
