//! 类型化的参数与数据结构（对应 capi.h 中的 C 结构体与 JSON 输出）。

use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};

use rulama_sys as sys;

/// 模型加载时的内存加载模式（对应 llama.cpp 的 `llama_load_mode`）。
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum LoadMode {
    /// 按设备能力自动选择（默认）。
    #[default]
    Auto,
    /// 不使用特殊加载模式。
    Plain,
    /// 使用 mmap 映射模型文件。
    Mmap,
    /// 强制把模型锁在内存中，避免换出。
    Mlock,
    /// mmap + mlock。
    MmapMlock,
    /// 使用 direct I/O（若可用）。
    DirectIo,
}

impl LoadMode {
    pub(crate) fn as_i32(self) -> i32 {
        match self {
            Self::Auto => -1,
            Self::Plain => 0,
            Self::Mmap => 1,
            Self::Mlock => 2,
            Self::MmapMlock => 3,
            Self::DirectIo => 4,
        }
    }
}

/// 模型张量的按需读取模式（对应 llama.cpp 的 `llama_lazy_mode`，需要 mmap）。
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum LazyMode {
    /// 总是预先读取整个张量。
    Off,
    /// 仅对标记的大张量（> 4 GiB）按需读取（默认）。
    #[default]
    Auto,
    /// 对标记的张量按需读取行。
    On,
}

impl LazyMode {
    pub(crate) fn as_i32(self) -> i32 {
        match self {
            Self::Off => 0,
            Self::Auto => 1,
            Self::On => 2,
        }
    }
}

/// 日志级别（数值越大越严重，与 ggml_log_level 对齐）。
///
/// 传给 [`crate::set_log_level`] 控制 llama.cpp / ggml 的最低输出级别。
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(i32)]
pub enum LogLevel {
    /// 关闭全部日志。
    Off = 0,
    /// 调试信息。
    Debug = 1,
    /// 一般信息（默认级别）。
    Info = 2,
    /// 警告。
    Warn = 3,
    /// 仅错误。
    Error = 4,
}

impl LogLevel {
    pub(crate) fn as_i32(self) -> i32 {
        self as i32
    }
}

/// 计算设备类型（对应 ggml 的 `ggml_backend_dev_type`）。
#[derive(Debug, Clone, Copy, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum DeviceKind {
    /// CPU。
    Cpu,
    /// 独立 GPU（Vulkan / CUDA / Metal 等）。
    Gpu,
    /// 集成 GPU。
    Igpu,
    /// 加速器（如 BLAS 等）。
    Accel,
    /// 元设备（多设备聚合）。
    Meta,
    /// 未知类型（上游新增类型时的兜底）。
    #[serde(other)]
    Unknown,
}

impl std::fmt::Display for DeviceKind {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let s = match self {
            Self::Cpu => "cpu",
            Self::Gpu => "gpu",
            Self::Igpu => "igpu",
            Self::Accel => "accel",
            Self::Meta => "meta",
            Self::Unknown => "unknown",
        };
        f.write_str(s)
    }
}

/// 一个可用计算设备的信息（由 [`crate::devices`] 返回）。
#[derive(Debug, Clone, Deserialize)]
pub struct DeviceInfo {
    /// 设备索引（传给 [`ModelParams::with_device_index`]）。
    pub index: u32,
    /// 设备名（如 `"Vulkan0"`、`"CPU"`）。
    pub name: String,
    /// 设备描述（如 GPU 型号）。
    pub description: String,
    /// 设备类型。
    #[serde(rename = "type")]
    pub kind: DeviceKind,
    /// 空闲显存/内存（字节）；不支持查询的设备为 0。
    pub free_bytes: u64,
    /// 总显存/内存（字节）；不支持查询的设备为 0。
    pub total_bytes: u64,
}

impl DeviceInfo {
    /// 该设备是否可用于 GPU offload（独立或集成 GPU）。
    pub fn is_gpu(&self) -> bool {
        matches!(self.kind, DeviceKind::Gpu | DeviceKind::Igpu)
    }
}

/// 模型加载选项。
///
/// 默认值即“自动模式”：有可用 GPU（已编译对应后端）就用 GPU，没有则静默
/// 回退 CPU；模型放得下显存时全量卸载，放不下时按显存自动部分卸载。
#[derive(Debug, Clone)]
pub struct ModelParams {
    /// 卸载到 GPU 的层数：`-1` = 自动（配合 `auto_fit` 按显存决定，否则全部层），
    /// `0` = 仅 CPU，正数 = 前 N 层。
    pub n_gpu_layers: i32,
    /// 主 GPU 编号。
    pub main_gpu: i32,
    /// 内存加载模式。
    pub load_mode: LoadMode,
    /// 张量按需读取模式。
    pub lazy_mode: LazyMode,
    /// 只加载词表与元数据，不加载权重。
    pub vocab_only: bool,
    /// 校验张量数据。
    pub check_tensors: bool,
    /// 允许额外 buffer 类型（权重重排）。
    pub use_extra_bufts: bool,
    /// 绕过 host buffer。
    pub no_host: bool,
    /// 只加载元数据并模拟内存分配。
    pub no_alloc: bool,
    /// 目标设备名（如 `"Vulkan0"`、`"CPU"`）；`None` = 自动选择。
    pub device: Option<String>,
    /// 目标设备索引（[`DeviceInfo::index`]）；优先级高于 `device`，`None` = 未指定。
    pub device_index: Option<u32>,
    /// 当 `n_gpu_layers < 0` 时，是否按空闲显存自动计算卸载层数（默认开启）。
    pub auto_fit: bool,
}

impl Default for ModelParams {
    fn default() -> Self {
        Self {
            n_gpu_layers: -1,
            main_gpu: 0,
            load_mode: LoadMode::Auto,
            lazy_mode: LazyMode::Auto,
            vocab_only: false,
            check_tensors: false,
            use_extra_bufts: true,
            no_host: false,
            no_alloc: false,
            device: None,
            device_index: None,
            auto_fit: true,
        }
    }
}

impl ModelParams {
    /// 自动模式（等价于 [`ModelParams::default`]）：
    /// 有 GPU 用 GPU、没有回退 CPU，并按显存自动决定卸载层数。
    pub fn auto() -> Self {
        Self::default()
    }

    /// 构造“仅 CPU、全部层留在内存”的常用配置。
    pub fn cpu() -> Self {
        Self {
            n_gpu_layers: 0,
            device: None,
            device_index: None,
            ..Self::default()
        }
    }

    /// 指定设备名（可传 [`DeviceInfo::name`] 或描述；找不到时加载报错）。
    pub fn with_device(mut self, name: impl Into<String>) -> Self {
        self.device = Some(name.into());
        self.device_index = None;
        self
    }

    /// 按设备索引指定设备（即 [`DeviceInfo::index`]）。
    pub fn with_device_index(mut self, index: u32) -> Self {
        self.device_index = Some(index);
        self.device = None;
        self
    }

    /// 显式设置卸载层数；`-1` 恢复自动，`0` 强制 CPU，正数为前 N 层。
    pub fn with_n_gpu_layers(mut self, n_gpu_layers: i32) -> Self {
        self.n_gpu_layers = n_gpu_layers;
        self
    }

    /// 关闭/开启按显存自动分层（仅在 `n_gpu_layers < 0` 时生效）。
    pub fn with_auto_fit(mut self, auto_fit: bool) -> Self {
        self.auto_fit = auto_fit;
        self
    }

    pub(crate) fn to_sys(&self, device_index: i32) -> sys::rulama_model_params {
        sys::rulama_model_params {
            n_gpu_layers: self.n_gpu_layers,
            main_gpu: self.main_gpu,
            load_mode: self.load_mode.as_i32(),
            lazy_mode: self.lazy_mode.as_i32(),
            vocab_only: i32::from(self.vocab_only),
            check_tensors: i32::from(self.check_tensors),
            use_extra_bufts: i32::from(self.use_extra_bufts),
            no_host: i32::from(self.no_host),
            no_alloc: i32::from(self.no_alloc),
            device_index,
            auto_fit: i32::from(self.auto_fit),
        }
    }
}

/// Flash Attention 开关。
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum FlashAttn {
    /// 自动（llama.cpp 默认）。
    #[default]
    Auto,
    /// 关闭。
    Off,
    /// 开启。
    On,
}

impl FlashAttn {
    pub(crate) fn as_i32(self) -> i32 {
        match self {
            Self::Auto => -1,
            Self::Off => 0,
            Self::On => 1,
        }
    }
}

/// 上下文池化类型（对应 llama.cpp 的 `llama_pooling_type`）。
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum PoolingType {
    /// 使用模型/llama.cpp 默认。
    #[default]
    Default,
    /// 不池化（逐 token 输出）。
    None,
    /// 平均池化。
    Mean,
    /// CLS 池化。
    Cls,
    /// 取最后一个 token。
    Last,
    /// 重排模型（rerank）的分数输出。
    Rank,
}

impl PoolingType {
    pub(crate) fn as_i32(self) -> i32 {
        match self {
            Self::Default => -1,
            Self::None => 0,
            Self::Mean => 1,
            Self::Cls => 2,
            Self::Last => 3,
            Self::Rank => 4,
        }
    }
}

/// 上下文（推理会话）选项。
///
/// 数值型字段为 0 表示使用 llama.cpp 默认值；`Option<bool>` 字段为 `None`
/// 表示使用默认值。
#[derive(Debug, Clone, Default)]
pub struct ContextParams {
    /// 文本上下文长度；0 = 使用模型训练上下文。
    pub n_ctx: u32,
    /// 单次 decode 提交的最大逻辑批大小；0 = llama.cpp 默认（2048）。
    pub n_batch: u32,
    /// 物理批大小；0 = llama.cpp 默认（512）。
    pub n_ubatch: u32,
    /// 最大并行序列数；0 = llama.cpp 默认（1）。
    pub n_seq_max: u32,
    /// 生成线程数；0 = llama.cpp 默认（硬件线程数）。
    pub n_threads: i32,
    /// 批处理线程数；0 = llama.cpp 默认。
    pub n_threads_batch: i32,
    /// Flash Attention 开关。
    pub flash_attn: FlashAttn,
    /// 池化类型（embedding 模型按模型需要设置）。
    pub pooling_type: PoolingType,
    /// 是否输出 embedding（embedding 模型必须开启）。
    pub embeddings: bool,
    /// 是否把 KQV 卸载到 GPU；`None` = 默认（开启）。
    pub offload_kqv: Option<bool>,
    /// 是否关闭性能计时；`None` = 默认（不关闭）。
    pub no_perf: Option<bool>,
    /// RoPE 基频；0 = 模型默认。
    pub rope_freq_base: f32,
    /// RoPE 缩放系数；0 = 模型默认。
    pub rope_freq_scale: f32,
}

impl ContextParams {
    pub(crate) fn to_sys(&self) -> sys::rulama_context_params {
        sys::rulama_context_params {
            n_ctx: self.n_ctx,
            n_batch: self.n_batch,
            n_ubatch: self.n_ubatch,
            n_seq_max: self.n_seq_max,
            n_threads: self.n_threads,
            n_threads_batch: self.n_threads_batch,
            flash_attn: self.flash_attn.as_i32(),
            pooling_type: self.pooling_type.as_i32(),
            embeddings: i32::from(self.embeddings),
            offload_kqv: self.offload_kqv.map_or(-1, i32::from),
            no_perf: self.no_perf.map_or(-1, i32::from),
            rope_freq_base: self.rope_freq_base,
            rope_freq_scale: self.rope_freq_scale,
        }
    }
}

/// 采样参数。`temperature <= 0.0` 表示贪婪采样（忽略 `top_k` / `top_p` / `min_p`）。
#[derive(Debug, Clone, Copy)]
pub struct SamplerParams {
    /// 温度；`<= 0.0` 表示贪婪采样。
    pub temperature: f32,
    /// 核采样阈值（0, 1]；`>= 1.0` 禁用。
    pub top_p: f32,
    /// 取前 K 个候选；`<= 0` 禁用。
    pub top_k: i32,
    /// min-p 阈值；`<= 0.0` 禁用。
    pub min_p: f32,
    /// 重复惩罚；1.0 禁用。
    pub repeat_penalty: f32,
    /// 惩罚窗口（最近 N 个 token）；0 禁用。
    pub repeat_last_n: i32,
    /// 随机种子（仅非贪婪采样使用）。
    pub seed: u32,
}

impl Default for SamplerParams {
    fn default() -> Self {
        Self {
            temperature: 0.0,
            top_p: 1.0,
            top_k: 0,
            min_p: 0.0,
            repeat_penalty: 1.0,
            repeat_last_n: 0,
            seed: 0,
        }
    }
}

impl SamplerParams {
    /// 贪婪采样（确定性）。
    pub fn greedy() -> Self {
        Self::default()
    }

    /// 常用随机采样配置：温度 + top-p + top-k + 重复惩罚。
    pub fn creative(temperature: f32, top_p: f32, top_k: i32, repeat_penalty: f32) -> Self {
        Self {
            temperature,
            top_p,
            top_k,
            min_p: 0.0,
            repeat_penalty,
            repeat_last_n: 64,
            seed: 0,
        }
    }

    pub(crate) fn to_sys(self) -> sys::rulama_sampler_params {
        sys::rulama_sampler_params {
            temperature: self.temperature,
            top_p: self.top_p,
            top_k: self.top_k,
            min_p: self.min_p,
            repeat_penalty: self.repeat_penalty,
            repeat_last_n: self.repeat_last_n,
            seed: self.seed,
        }
    }
}

/// 模型元数据（由 `rulama_model_info_json` 反序列化）。
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ModelInfo {
    /// 模型文件路径。
    pub path: String,
    /// 模型描述（如 `"Qwen2 0.5B Q4_K - Medium"`）。
    pub desc: String,
    /// 模型文件大小（字节）。
    pub size: u64,
    /// 参数量。
    pub n_params: u64,
    /// 训练时的上下文长度。
    pub n_ctx_train: i32,
    /// 嵌入维度。
    pub n_embd: i32,
    /// 输出嵌入维度。
    pub n_embd_out: i32,
    /// 词表大小。
    pub n_vocab: i32,
    /// 是否包含 encoder。
    pub has_encoder: bool,
    /// 是否包含 decoder。
    pub has_decoder: bool,
    /// 是否为循环结构模型（如 Mamba / RWKV）。
    pub is_recurrent: bool,
    /// 默认聊天模板（不存在时为 `None`）。
    pub chat_template: Option<String>,
    /// BOS token id。
    pub bos_token_id: i32,
    /// EOS token id。
    pub eos_token_id: i32,
    /// EOT（end-of-turn）token id。
    pub eot_token_id: i32,
    /// 词表是否默认添加 BOS。
    pub add_bos: bool,
    /// 词表是否默认添加 EOS。
    pub add_eos: bool,
    /// GGUF 元数据键值对（字符串形式）。
    #[serde(default)]
    pub metadata: BTreeMap<String, String>,
}

/// 一条聊天消息（用于应用聊天模板）。
#[derive(Debug, Clone, Copy)]
pub struct ChatMessage<'a> {
    /// 角色：`"system"` / `"user"` / `"assistant"` 等。
    pub role: &'a str,
    /// 消息内容（UTF-8 文本）。
    pub content: &'a str,
}

impl<'a> ChatMessage<'a> {
    /// 构造一条 `system` 消息。
    pub fn system(content: &'a str) -> Self {
        Self {
            role: "system",
            content,
        }
    }

    /// 构造一条 `user` 消息。
    pub fn user(content: &'a str) -> Self {
        Self {
            role: "user",
            content,
        }
    }

    /// 构造一条 `assistant` 消息。
    pub fn assistant(content: &'a str) -> Self {
        Self {
            role: "assistant",
            content,
        }
    }
}

/// 一次生成的统计信息。
#[derive(Debug, Clone, Copy, Default)]
pub struct GenerationStats {
    /// prompt 的 token 数。
    pub prompt_tokens: usize,
    /// 实际生成的 token 数（不含因 EOG 或回调提前停止而未生成的 token）。
    pub generated_tokens: usize,
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used)]
mod tests {
    use super::*;

    #[test]
    fn model_params_default_maps_to_sys() {
        let params = ModelParams::default();
        assert_eq!(params.device, None);
        assert!(params.auto_fit);
        let sys = params.to_sys(-1);
        assert_eq!(sys.n_gpu_layers, -1);
        assert_eq!(sys.main_gpu, 0);
        assert_eq!(sys.load_mode, LoadMode::Auto.as_i32());
        assert_eq!(sys.lazy_mode, LazyMode::Auto.as_i32());
        assert_eq!(sys.use_extra_bufts, 1);
        assert_eq!(sys.vocab_only, 0);
        assert_eq!(sys.device_index, -1);
        assert_eq!(sys.auto_fit, 1);
    }

    #[test]
    fn model_params_cpu_disables_gpu_offload() {
        assert_eq!(ModelParams::cpu().to_sys(-1).n_gpu_layers, 0);
    }

    #[test]
    fn model_params_builders() {
        let params = ModelParams::auto()
            .with_device("Vulkan0")
            .with_n_gpu_layers(12)
            .with_auto_fit(false);
        assert_eq!(params.device.as_deref(), Some("Vulkan0"));
        assert_eq!(params.device_index, None);
        assert_eq!(params.n_gpu_layers, 12);
        assert!(!params.auto_fit);

        let params = ModelParams::auto().with_device_index(2);
        assert_eq!(params.device_index, Some(2));
        assert_eq!(params.device, None);
        let sys = params.to_sys(2);
        assert_eq!(sys.device_index, 2);
    }

    #[test]
    fn device_info_deserializes() {
        let json = r#"[{"index":0,"name":"Vulkan0","description":"NVIDIA GeForce RTX 4090",
            "type":"gpu","free_bytes":100,"total_bytes":200},
            {"index":1,"name":"CPU","description":"CPU","type":"cpu","free_bytes":0,"total_bytes":0}]"#;
        let devs: Vec<DeviceInfo> = serde_json::from_str(json).unwrap();
        assert_eq!(devs.len(), 2);
        assert_eq!(devs[0].kind, DeviceKind::Gpu);
        assert!(devs[0].is_gpu());
        assert_eq!(devs[0].free_bytes, 100);
        assert_eq!(devs[1].kind, DeviceKind::Cpu);
        assert!(!devs[1].is_gpu());
        assert_eq!(devs[1].kind.to_string(), "cpu");
    }

    #[test]
    fn context_params_default_maps_to_sys() {
        let sys = ContextParams::default().to_sys();
        // 0 表示交给 llama.cpp 默认值；flash_attn 等三态字段用 -1 表示默认。
        assert_eq!(sys.n_ctx, 0);
        assert_eq!(sys.flash_attn, -1);
        assert_eq!(sys.offload_kqv, -1);
        assert_eq!(sys.no_perf, -1);
        assert_eq!(sys.embeddings, 0);
    }

    #[test]
    fn sampler_params_greedy_and_creative() {
        let greedy = SamplerParams::greedy().to_sys();
        assert_eq!(greedy.temperature, 0.0);
        assert_eq!(greedy.top_p, 1.0);
        assert_eq!(greedy.repeat_penalty, 1.0);

        let creative = SamplerParams::creative(0.8, 0.95, 40, 1.1).to_sys();
        assert_eq!(creative.temperature, 0.8);
        assert_eq!(creative.top_p, 0.95);
        assert_eq!(creative.top_k, 40);
        assert_eq!(creative.repeat_penalty, 1.1);
        assert_eq!(creative.repeat_last_n, 64);
    }
}
