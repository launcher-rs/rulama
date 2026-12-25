# AGENTS.md

本文件为在此仓库中工作的 AI 代理提供项目上下文与约定。

## 项目概览

`rulama` 是把 C++ 大语言模型推理框架 [llama.cpp](https://github.com/ggml-org/llama.cpp)
封装为 Rust 库的项目。目标是**共享 C++ 运行时实现**，而非重写；并提供开箱可用的
预编译静态库下载（`prebuilt` feature），弥补现有 Rust 绑定“缺少预编译库”的短板。

工作区（resolver = 3，edition 2024）：

- **`rulama-sys/`** — 底层 FFI crate。`build.rs` 负责全部本地构建：
  1. CMake + **Ninja** 构建上游 `llama` / `ggml` 静态库（submodule at `rulama-sys/llama.cpp`）；
  2. `cc` 编译 C shim（`capi.h` / `capi.cpp`）；
  3. `bindgen` 生成绑定，输出到 `OUT_DIR/bindings.rs`，由 `src/lib.rs` 用 `include!` 引入。
- **`rulama/`** — 高层安全封装 crate（Model / Context / Sampler / 生成循环，见 `rulama/README.md`）。

`links = "rulama"` 声明在 `rulama-sys/Cargo.toml`，防止同一程序出现两份本地运行时。

## 关键约束

### 1. 上游源码以 git submodule 引入
`rulama-sys/llama.cpp` 是 git submodule（`.gitmodules` → `https://github.com/ggml-org/llama.cpp.git`），
**内容不入库**。克隆本项目后必须执行 `git submodule update --init --recursive` 补齐。
任何操作都不应假定该目录存在且保持内容；不要在编辑 `git` 版本历史时删除/改动它。
`build.rs` 会在启动时断言其存在（`llama.cpp/CMakeLists.txt`），缺失时报错提示。

### 2. C ABI 边界不可破坏
跨 C/Rust 的契约全部定义在 `rulama-sys/capi.h`。修改结构或语义时，必须**同步修改**：
- `capi.h`（声明）、`capi.cpp`（实现）、build.rs bindgen allowlist（`rulama_.*`）；
- 高层 `rulama` crate 的消耗代码；
- `bindings.docsrs.rs`（docs.rs 预生成绑定：改 `capi.h` 后本地完整构建一次，
  把 `target/debug/build/rulama-sys-*/out/bindings.rs` 拷回；否则下次发布的
  docs.rs 文档与新 ABI 脱节）。

约定：函数返回 0 成功 / 非 0 失败，错误信息用 `rulama_last_error()` 获取；返回的
`char*` / `int32_t*`（token）/ `float*` 缓冲归调用方所有，分别用 `rulama_free_string` /
`rulama_free_tokens` / `rulama_free_floats` 释放；句柄用对应的 `rulama_*_free` 释放；
C++ 异常在 shim 内捕获为错误码 + `rulama_last_error()`，绝不向 C 传播。
模型信息等结构化数据走 JSON 字符串，token 与 logits/embedding 走数组。

### 3. 注释语言
项目约定中文注释。`capi.h`、`capi.cpp`、`build.rs`、Cargo.toml 的说明性注释为中文；
代码本身保持原有语言（C++/Rust）。

### 4. 构建环境（win32）
- 工具：PowerShell 7（`pwsh`）、CMake、Ninja（build.rs 强制 `generator("Ninja")`）、MSVC 或 GCC/Clang、bindgen 需要 clang 与 MSVC `INCLUDE` 环境。
- **中文乱码约定**：本机 pwsh 的 `[Console]::OutputEncoding` 默认是系统代码页（936/GB2312），
  执行含中文输出的命令前先设置 UTF-8：
  ```powershell
  [Console]::OutputEncoding = [System.Text.Encoding]::UTF8
  [Console]::InputEncoding = [System.Text.Encoding]::UTF8
  $OutputEncoding = [System.Text.Encoding]::UTF8
  $PSStyle.OutputRendering = 'PlainText'
  ```
- 构建命令：`cargo build`（默认 CPU）、`cargo build --features vulkan`、`BUILD_DEBUG=1 cargo build`（构建脚本调试日志）。

### 5. feature → llama.cpp 映射
| Cargo feature | CMake 选项 |
|---|---|
| `prebuilt` | 启用预编译自动下载（tag 默认 `v{version}`，见预编译节） |
| `cuda` | `GGML_CUDA=ON`（与 `hip` 互斥，build.rs 已硬校验；缺 Toolkit 时警告并降级） |
| `hip` | `GGML_HIP=ON`（缺 ROCm 时警告并降级） |
| `vulkan` | `GGML_VULKAN=ON`（缺 SDK / 头文件 / glslc 时警告并降级） |
| `metal` | `GGML_METAL=ON`（Apple 默认；非 Apple 可用 `RULAMA_FORCE_METAL=1` 强制） |
| `openmp` | `GGML_OPENMP=ON`（crt-static 下强制关闭） |
| `native` | `GGML_NATIVE=ON`（默认 OFF，保证产物可移植） |

后端开关（`GGML_CUDA` / `GGML_HIP` / `GGML_VULKAN` / `GGML_METAL` / `GGML_OPENMP` /
`GGML_NATIVE`）只由 feature 决定：这些环境变量会被 build.rs 忽略并警告。其他
`LLAMA_*` / `CMAKE_*` / `GGML_*` 环境变量仍透传给 CMake。

### 6. 发布 / 标签 / Release 操作需显式授权
AI 代理**不得擅自**执行以下“对外发布”类操作，除非用户在对话中**明确命令**：
- 发布到 crates.io（`cargo publish`）；
- 创建 / 删除 GitHub Release（含 `gh release create` / `delete` / `upload`）；
- 创建 / 删除 / 推送 git tag（含 `git tag`、`git push --delete <tag>`，以及 `gh release create` 顺带建出的 tag）。
以上操作多为**不可逆**，即便推断“应该”这么做，代理也必须先停下、向用户确认。

## llama.cpp 升级检查清单

每次把 `rulama-sys/llama.cpp` submodule 更新到上游新 commit 后，按下表顺序审查：

0. **切换工作树（先做）**：submodule 是 detached HEAD，正确做法：
   `git -C rulama-sys/llama.cpp fetch origin && git -C rulama-sys/llama.cpp reset --hard origin/main`；
   随后核对 `git -C rulama-sys/llama.cpp log -1` 与父仓库 `git ls-tree HEAD rulama-sys/llama.cpp` 一致；
   并把新 commit SHA 同步写入 `rulama-sys/build.rs` 的 `LLAMA_CPP_COMMIT`（registry/预编译场景
   按它精确检出，与 submodule HEAD 不一致会导致源码兜底拉错版本）。
1. **定位 diff**：`git -C rulama-sys/llama.cpp diff <旧commit>..HEAD --stat -- include/llama.h`，
   先看公共头改动面。
2. **C ABI 边界**：diff `include/llama.h`：
   - 被 shim 引用的结构体（`llama_model_params` / `llama_context_params` / `llama_batch`）字段
     增删改 → 同步 `capi.cpp` 与 `capi.h`（本 shim 只暴露自有结构体，不跨边界传 llama 结构体）；
   - 函数签名 / 枚举值变化（如 `llama_decode` → `llama_process` + `llama_batch_ext_*`）→ 同步
     `capi.cpp`；上游新增的 `DEPRECATED(...)` 标记要留意，优先迁移到新 API 避免告警。
3. **构建验证（必跑）**：
   - `cargo fmt --all -- --check`；
   - `cargo build --workspace`——验证 shim 对新引擎编译链接通过；build.rs 已跟踪
     submodule HEAD 指针会自动触发重编；
   - 涉及生成/采样行为变化时用真实 GGUF 模型跑示例验证。
4. **预编译资产**：`metadata.json.llama_commit` 与 submodule HEAD 不一致会强制回落源码构建
   （预编译自动下载被跳过），无需代理干预。`.github/workflows/prebuilt-rulama.yml`
   **仅**在推送 `v*` tag 或手动 `workflow_dispatch` 时构建并上传预编译资产。
   「升级 submodule 后重新发布预编译资产」属于第 6 节定义的发布操作，必须由用户显式下达命令。

## 当前状态

- 初始骨架：workspace 结构、C ABI、构建脚本、预编译下载、高层封装与示例均已建立；
  尚未做端到端生成验证（需要本地 GGUF 权重）。
- crate 版本 **0.1.0**（已发布：`rulama-sys` / `rulama` 均已上 crates.io；预编译资产由 `v0.1.0` Release 提供）。
- 上游 submodule 初始 commit 见 `git ls-tree HEAD rulama-sys/llama.cpp`。

## 常用命令速查
```bash
git submodule update --init --recursive                                  # 补齐 rulama-sys/llama.cpp（克隆后必需）
git -C rulama-sys/llama.cpp fetch origin                                 # 拉取上游（submodule 是 detached HEAD）
git -C rulama-sys/llama.cpp reset --hard origin/main                     # 切换工作树到最新（不要用 pull --ff-only）
cargo build -p rulama-sys                                                # 单独构建底层
BUILD_DEBUG=1 cargo build                                                # 调试构建脚本
RULAMA_PREBUILT_DIR=<预编译目录> cargo build                             # 跳过 CMake，直接用预编译静态库
cargo run -p rulama --example simple_generate -- model.gguf "你好"
```
