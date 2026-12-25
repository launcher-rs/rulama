# rulama

[![crates.io](https://img.shields.io/crates/v/rulama.svg?label=rulama)](https://crates.io/crates/rulama)
[![crates.io](https://img.shields.io/crates/v/rulama-sys.svg?label=rulama-sys)](https://crates.io/crates/rulama-sys)
[![docs.rs](https://docs.rs/rulama/badge.svg)](https://docs.rs/rulama)
[![license](https://img.shields.io/crates/l/rulama.svg)](LICENSE)

当前版本：`rulama` **0.1.1**（[crates.io](https://crates.io/crates/rulama) · [docs.rs](https://docs.rs/rulama)）/
`rulama-sys` **0.1.1**（[crates.io](https://crates.io/crates/rulama-sys) · [docs.rs](https://docs.rs/rulama-sys)）。

> 用 Rust 封装 [llama.cpp](https://github.com/ggml-org/llama.cpp) —— 基于 ggml 的高性能本地大语言模型推理引擎。

`rulama` 直接复用 llama.cpp 的 C++ 运行时实现，在其上提供安全、符合 Rust 习惯的高层 API，
并提供**预编译静态库自动下载**（`prebuilt` feature），免去下游用户每次从源码编译 llama.cpp 的负担。

## 工作区结构

| Crate | 说明 |
|---|---|
| [`rulama-sys`](rulama-sys/) | **底层 FFI**：CMake 构建 `llama`/`ggml` 静态库，bindgen 生成 C ABI 绑定 |
| [`rulama`](rulama/) | **高层安全封装**：Model / Context / Sampler / 生成循环。使用指南见 [`rulama/README.md`](rulama/README.md) |

```
rulama/
├── rulama-sys/           # 底层绑定 crate
│   ├── build.rs          # CMake(Ninja) 构建 llama/ggml + cc 编译 shim + bindgen
│   ├── prebuilt_download.rs  # prebuilt feature：从 GitHub Release 下载预编译静态库
│   ├── capi.h            # C ABI 头文件（跨边界契约的全部内容）
│   ├── capi.cpp          # C++ shim：把 llama.cpp 的异常转换为 C 错误码
│   └── llama.cpp/        # ⚠️ git submodule 引入的上游源码（内容不入库）
├── rulama/               # 高层安全封装 crate
│   ├── src/              # Model / Context / Sampler / 生成循环 / 设备枚举与自动分层
│   └── examples/         # simple_generate / embeddings 示例
└── .github/workflows/    # CI 与预编译资产构建
```

### 关于上游源码（git submodule）

上游 `llama.cpp` 以 **git submodule** 引入：`.gitmodules` → `https://github.com/ggml-org/llama.cpp.git`，
内容**不提交进本仓库**。克隆本项目后需先补齐子模块：

```bash
git submodule update --init --recursive
```

`build.rs` 在源码缺失时会尝试自动执行 `git submodule update --init --recursive`；
不在 git 仓库内（如 crates.io 包）时按固定 commit（`build.rs` 的 `LLAMA_CPP_COMMIT`）
检出到 `OUT_DIR`，保证与发布版本、预编译资产一致。

## 在下游项目中使用

```toml
[dependencies]
# 常见组合 1：预编译 CPU（零 C++ 构建，最快）
rulama = { version = "0.1", features = ["prebuilt"] }

# 常见组合 2：预编译 Vulkan（有 GPU 用 GPU，没有自动回退 CPU）
rulama = { version = "0.1", features = ["prebuilt", "vulkan"] }

# 需要源码构建 / CUDA / HIP 等暂无预编译资产的后端
rulama = { version = "0.1", features = ["vulkan"] }
```

运行时无需任何额外配置：`Model::load` 会自动选择 GPU 或回退 CPU，并按显存
自动决定卸载层数（详见 [`rulama/README.md`](rulama/README.md)）。

`features` 说明见下方“构建”一节；`prebuilt` 的资产生成方式、环境变量与排障见
“预编译静态库”。

## 快速上手

```rust
use rulama::Model;

fn main() -> Result<(), rulama::Error> {
    // 自动：有 GPU 用 GPU、没有回退 CPU；显存放得下全量卸载，放不下自动部分卸载
    let model = Model::load("model.gguf")?;

    // 小白一行可用；流式 / 对话模板 / 手动选设备见 rulama/README.md
    println!("{}", model.complete("用一句话介绍 Rust。", 128)?);
    Ok(())
}
```

需要手动查看/选择设备：

```rust
use rulama::ModelParams;

for d in rulama::devices()? {
    println!("{} [{}] {} free={}", d.name, d.kind, d.description, d.free_bytes);
}
let _ = rulama::Model::load_with("model.gguf", ModelParams::auto().with_device("Vulkan0"))?;
```

高级用法（复用 `Context` / `Sampler`、自定义参数与流式循环）见 [`rulama/README.md`](rulama/README.md)。
日志默认 INFO 级别，可用 `rulama::set_log_level(rulama::LogLevel::Warn)` 调整或 `LogLevel::Off` 关闭。

## 设计约定（C ABI）

跨边界契约固定在 `capi.h` / `capi.cpp`：

- **结构化数据**（模型信息）以 JSON 字符串（UTF-8，`\0` 结尾）跨过 ABI 边界；
- **token / logits / embedding** 以数组跨过边界（高频路径，避免 JSON 开销）；
- **所有权**：C++ 侧持有对象，返回的句柄 / 字符串 / 数组缓冲都必须用对应的 `free()` 释放；
- **错误**：函数返回 0 成功、非 0 失败，最近一次错误信息可用 `rulama_last_error()` 获取；
  llama.cpp 抛出的异常在 shim 边界被捕获，绝不会泄漏进 C。

### 对象模型

```
Model（已加载的模型：元数据 / 词表 / tokenize / detokenize / chat template）
  └─ Context（推理上下文：KV 缓存、decode、logits、embedding、生成循环）
       └─ Sampler（采样链：temperature / top-k / top-p / min-p / repeat penalty）
```

## 构建

依赖：CMake ≥ 3.20、Ninja、C/C++ 编译器（MSVC 或 GCC/Clang）、（bindgen 需要）LLVM/clang 与 MSVC 环境。

```bash
cargo build            # 默认：CPU 后端
cargo build --release
```

可选的 Cargo features（两个 crate 均可使用，`rulama` 会原样转发给 `rulama-sys`）：

| Feature | llama.cpp 映射 | 作用 |
|---|---|---|
| `prebuilt` | — | 从 GitHub Release 自动下载匹配当前平台/后端的预编译静态库，缺失/校验失败时回落源码构建 |
| `cuda` | `GGML_CUDA=ON` | NVIDIA CUDA 后端（与 `hip` 互斥；缺 CUDA Toolkit 时警告并降级为不启用该后端） |
| `hip` | `GGML_HIP=ON` | AMD ROCm/HIP 后端（缺 ROCm 时警告并降级） |
| `vulkan` | `GGML_VULKAN=ON` | Vulkan 后端（跨厂商 GPU；缺 Vulkan SDK / 头文件 / glslc 时警告并降级） |
| `metal` | `GGML_METAL=ON` | Apple Metal 后端（Apple 平台默认开启） |
| `openmp` | `GGML_OPENMP=ON` | OpenMP 并行（`crt-static` 下强制关闭） |
| `native` | `GGML_NATIVE=ON` | 针对本机 CPU 指令集优化（产物不可移植，默认关闭） |

> 后端开关只由 Cargo feature 决定：`GGML_CUDA` / `GGML_HIP` / `GGML_VULKAN` /
> `GGML_METAL` / `GGML_OPENMP` / `GGML_NATIVE` 这几个环境变量会被忽略并警告
> （避免绕过 feature 导致 CMake 配置与 Rust 链接不一致）。其他 `LLAMA_*` / `CMAKE_*` /
> `GGML_*`（如 `GGML_CUDA_ARCHITECTURES`）仍会透传给 CMake。

```powershell
cargo build --features prebuilt          # 尝试下载预编译静态库，失败则回落源码构建
cargo build --features vulkan            # 源码构建 Vulkan 后端
$env:GGML_CUDA_ARCHITECTURES = "89"; cargo build --features cuda   # 透传 GGML_* 环境变量
```

### 预编译静态库

`prebuilt` feature 会按当前 target / 后端 / CRT 变体从 GitHub Releases 下载预编译归档
（tag 默认 `v{CARGO_PKG_VERSION}`）：

```
rulama-prebuilt-{os}-{target}-{backend}[-{crt}]-static-{llama_commit}.tar.gz
```

当前每个 tag 发布的资产矩阵：

| 资产后缀 | 平台 / 目标 | 对应 features |
|---|---|---|
| `linux-x86_64-unknown-linux-gnu-cpu` | Linux x64 | `prebuilt` |
| `linux-x86_64-unknown-linux-gnu-vulkan` | Linux x64 | `prebuilt,vulkan` |
| `linux-aarch64-unknown-linux-gnu-cpu` | Linux arm64 | `prebuilt` |
| `windows-x86_64-pc-windows-msvc-cpu-md` | Windows x64 | `prebuilt` |
| `windows-x86_64-pc-windows-msvc-vulkan-md` | Windows x64 | `prebuilt,vulkan` |
| `macos-aarch64-apple-darwin-metal` | macOS arm64 | `prebuilt`（Metal 默认开启） |

要点：

- `backend`：`cpu` / `vulkan` / `metal`（`cuda` / `hip` 暂无预编译资产，走源码构建）；
- `crt`：仅 Windows，目前只发布 `md`（动态 CRT，默认）；`crt-static`（`mt`）缺资产 → 回落源码构建；
- `llama_commit`：本地 `llama.cpp` submodule 完整 SHA 前 12 位（git 检出场景精确寻址）；
- 归档内容：`lib/`（`llama` / `ggml` 等静态库）、`include/` 与 `ggml/include/`（头文件）、
  `metadata.json`（`llama_commit` / `crate_version` / `target` / `backend` / 可选 `msvc_ver`）。
  因为头文件随归档提供，使用预编译时**不需要**本地存在 `llama.cpp` 源码；
- 身份校验（fail-closed）：git 检出场景比对 `llama_commit`；crates.io 场景比对
  `crate_version`；Windows 另校验归档 `msvc_ver` 不高于本地 MSVC。任一不符、资产不存在、
  下载失败或解压后缺库，都会打印 `cargo:warning=...` 并自动回落源码构建；
- 缓存位置：`target/rulama-prebuilt-cache/<tag>/<asset名>/`，命中且校验通过时直接复用。

#### 手动下载 / 离线使用

1. 打开对应 tag 的 GitHub Release，下载匹配的 `.tar.gz` 并解压到任意目录
   （目录内应有 `lib/`、`metadata.json`，新版归档还含 `include/` 与 `ggml/include/`）；
2. 设置环境变量后构建：

```powershell
$env:RULAMA_PREBUILT_DIR = "D:\prebuilt\rulama-prebuilt-windows-x86_64-pc-windows-msvc-vulkan-md-static-xxxx"
cargo build
```

`RULAMA_PREBUILT_DIR` 优先级最高：设置后跳过下载与 CMake，直接链接该目录里的静态库。
归档内缺少头文件（旧资产）时仍会获取 llama.cpp 源码来编译 C shim。

#### 可用环境变量

| 变量 | 作用 |
|---|---|
| `RULAMA_PREBUILT_DIR` | 显式本地预编译目录，优先级最高（跳过下载与 CMake） |
| `RULAMA_PREBUILT_OFF` | 真值（`1/true/yes/on`）禁用自动下载，强制源码构建 |
| `RULAMA_PREBUILT_TAG` | 指定 Release tag，默认 `v{version}`（发布前本地测试指向已有 tag） |
| `RULAMA_PREBUILT_REPO` | 指定 GitHub 仓库，默认 `launcher-rs/rulama`（fork 场景） |
| `RULAMA_PREBUILT_URL` | 下载地址模板，可含 `{tag}` / `{asset}` 占位符；`file://` 前缀表示本地归档 |
| `RULAMA_PREBUILT_API` | Release 资产清单 API 模板（含 `{repo}` / `{tag}`），自建镜像用 |
| `GITHUB_TOKEN` / `GH_TOKEN` | 可选，提高 GitHub API 限流配额；不会打印到日志 |

#### 排障

- 想确认到底走了预编译还是源码：看 `cargo build` 输出的 `cargo:warning=...`
  （或用 `cargo build -vv`）；命中预编译会打印“使用预编译 llama.cpp 静态库”。
- 预编译下载/校验失败不会让构建失败，只会回落源码构建（需要能获取 `llama.cpp` 源码）。
- 强制重新下载/源码构建：`cargo clean -p rulama-sys` 或删除 `target/rulama-prebuilt-cache/`，
  或设置 `RULAMA_PREBUILT_OFF=1`。
- Windows `crt-static` 目标（`-C target-feature=+crt-static`）不在预编译矩阵内，会回落源码构建。
- 资产由 `.github/workflows/prebuilt-rulama.yml` 在推送 `v*` tag 时构建上传；
  也可在 Actions 页面 `workflow_dispatch` 仅验证构建（不创建 Release）。

## 许可

Apache-2.0，见 [LICENSE](LICENSE)。上游 llama.cpp 采用 MIT 许可。
