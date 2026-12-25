# rulama-sys

[![crates.io](https://img.shields.io/crates/v/rulama-sys.svg)](https://crates.io/crates/rulama-sys)
[![docs.rs](https://docs.rs/rulama-sys/badge.svg)](https://docs.rs/rulama-sys)
[![license](https://img.shields.io/crates/l/rulama-sys.svg)](LICENSE)

[llama.cpp](https://github.com/ggml-org/llama.cpp)（ggml 大语言模型推理引擎）的底层 FFI 绑定，
是 [`rulama`](https://crates.io/crates/rulama) 的底层 crate。

当前版本：**0.1.1**（crates.io：[rulama-sys](https://crates.io/crates/rulama-sys) · [docs.rs](https://docs.rs/rulama-sys)）。

- 构建：`build.rs` 用 CMake + Ninja 构建 `llama` / `ggml` 静态库，`cc` 编译 C shim
  （`capi.h` / `capi.cpp`），`bindgen` 生成绑定；
- 预编译：启用 `prebuilt` feature 时，优先从 GitHub Release 下载匹配平台的预编译静态库，
  免去本地 C++ 工具链与 CMake 构建；失败/不匹配时自动回落源码构建；
- C ABI 边界固定在 `capi.h`：返回 0 成功 / 非 0 失败，错误信息用 `rulama_last_error()` 获取；
- 日志：`rulama_log_set(level)` 设置全局最低日志级别（0 关闭 / 1 DEBUG / 2 INFO / 3 WARN / 4 ERROR）。

## 使用

通常直接依赖高层 crate：

```toml
[dependencies]
# 预编译 CPU 静态库（推荐给不想装 CMake/MSVC/Clang 的用户）
rulama = { version = "0.1", features = ["prebuilt"] }

# 预编译 Vulkan（运行时自动检测 GPU，无 GPU 自动回退 CPU）
rulama = { version = "0.1", features = ["prebuilt", "vulkan"] }
```

只依赖底层绑定时：

```toml
[dependencies]
rulama-sys = { version = "0.1", features = ["prebuilt", "vulkan"] }
```

### 预编译资产

资产命名：`rulama-prebuilt-{os}-{target}-{backend}[-{crt}]-static-{llama_commit}.tar.gz`

| 平台 | 后端 | features |
|---|---|---|
| Linux x86_64 / aarch64 | cpu | `prebuilt` |
| Linux x86_64 | vulkan | `prebuilt,vulkan` |
| Windows x86_64（MSVC，动态 CRT） | cpu / vulkan | `prebuilt` / `prebuilt,vulkan` |
| macOS arm64 | metal | `prebuilt`（Metal 默认开启） |

`cuda` / `hip` 暂无预编译资产；Windows `crt-static`（`mt`）暂无资产，均回落源码构建。
归档内包含静态库、`include/` 与 `ggml/include/` 头文件及 `metadata.json`；启用预编译后
不需要本地 `llama.cpp` 源码（旧归档缺头文件时除外）。

常用环境变量：

| 变量 | 作用 |
|---|---|
| `RULAMA_PREBUILT_DIR` | 指定本地预编译目录（解压后的归档），跳过下载与 CMake |
| `RULAMA_PREBUILT_OFF` | 设为 `1/true/yes/on` 禁用自动下载，强制源码构建 |
| `RULAMA_PREBUILT_TAG` | Release tag，默认 `v{version}` |
| `RULAMA_PREBUILT_REPO` | GitHub 仓库，默认 `launcher-rs/rulama` |
| `RULAMA_PREBUILT_URL` | 下载地址模板（`{tag}` / `{asset}` 占位符或固定地址，支持 `file://`） |
| `RULAMA_PREBUILT_API` | Release 资产清单 API 模板（含 `{repo}` / `{tag}`） |
| `GITHUB_TOKEN` / `GH_TOKEN` | 可选，提高 GitHub API 限流配额 |

预编译校验失败（资产缺失、`llama_commit` / `crate_version` / MSVC 版本不符、下载失败）
只会输出 `cargo:warning=...` 并回落源码构建，不会让构建失败。各环境变量的完整语义、
资产矩阵与排障说明见[仓库根 README](https://github.com/launcher-rs/rulama#预编译静态库)。

### 源码构建

依赖 CMake ≥ 3.20、Ninja、C/C++ 编译器（MSVC 或 GCC/Clang）、LLVM/clang（bindgen）。
源码来自 `llama.cpp` submodule；crates.io 包内不含上游源码，缺失时会按 `build.rs` 中的
`LLAMA_CPP_COMMIT` 固定 commit 检出到 `OUT_DIR`（需要网络与 git）。

其他 features：`cuda`、`hip`、`vulkan`、`metal`、`openmp`、`native`，含义见根 README。

## 文档

docs.rs 使用随包附带的预生成绑定 `bindings.docsrs.rs`（不执行 CMake / bindgen）。

## 许可

Apache-2.0，见 [LICENSE](LICENSE)；上游 llama.cpp 采用 MIT 许可。
