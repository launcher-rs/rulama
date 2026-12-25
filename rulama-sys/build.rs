// 构建脚本中 expect/unwrap 是惯用法：环境变量缺失、git/编译命令失败等
// 都应立即 panic 中止构建并给出明确信息，展开错误链无实际收益。
#![allow(clippy::expect_used, clippy::unwrap_used)]

use std::collections::hash_map::DefaultHasher;
use std::env;
use std::hash::{Hash, Hasher};
use std::path::{Path, PathBuf};

use cmake::Config;
use glob::glob;

/// `prebuilt` feature 启用时提供自动下载预编译库的模块。
#[cfg(feature = "prebuilt")]
mod prebuilt_download;

/// 通过 BUILD_DEBUG 环境变量控制构建脚本调试日志输出。
macro_rules! debug_log {
    ($($arg:tt)*) => {
        if std::env::var("BUILD_DEBUG").is_ok() {
            println!("cargo:warning=[DEBUG] {}", format!($($arg)*));
        }
    };
}

/// llama.cpp 上游源码树位于 `$CARGO_MANIFEST_DIR/llama.cpp`。
///
/// 该目录通常是 git submodule（`.gitmodules` 指向
/// `https://github.com/ggml-org/llama.cpp.git`），内容不提交进本仓库。
/// 克隆本项目后需先 `git submodule update --init --recursive`。
fn llama_src_dir() -> PathBuf {
    let manifest_dir = env::var("CARGO_MANIFEST_DIR").expect("CARGO_MANIFEST_DIR 未设置");
    Path::new(&manifest_dir).join("llama.cpp")
}

/// 上游源码 URL（crates.io 打包场景没有 .git 上下文，无法走 submodule，
/// 需要用本 URL 直接 clone）。
const LLAMA_CPP_URL: &str = "https://github.com/ggml-org/llama.cpp.git";

/// 固定的 llama.cpp 上游 commit（镜像 git submodule 的 gitlink）。
///
/// 只用于“registry 包 / 无 submodule”场景的 clone 兜底：必须检出与
/// `metadata.json.llama_commit` 一致的版本，否则 ABI 与发布标签会脱节。
/// 升级 submodule 时同步更新本常量（见 AGENTS.md 升级检查清单）。
const LLAMA_CPP_COMMIT: &str = "5090ef2882aa8c665218b633b840ef48afd186c0";

/// 让 cargo 在 submodule 指针变化时重跑构建脚本。
///
/// llama.cpp 内容不入库，cargo 无法精准跟踪整个目录（对目录用 rerun-if-changed
/// 会退化为“总是重跑”）。按以下顺序寻找 submodule 的 HEAD 指针文件：
///
/// 1. `llama.cpp/.git` 文件（`gitdir: <相对路径>`）→ 真实 git 目录下的 `HEAD`；
///    这是 git submodule 与 worktree 的标准布局；
/// 2. `llama.cpp/.git` 目录（独立 clone，非 submodule）→ `.git/HEAD`；
/// 3. 父仓库 `.git/modules/<crate>/llama.cpp/HEAD`（旧布局兜底）；
/// 4. 以上都不存在时退化为跟踪 submodule 目录本身。
///
/// `git submodule update` / `git -C llama.cpp checkout|pull` 都会改写 HEAD，
/// commit hash 变化即触发 build.rs 重跑。
fn emit_submodule_rerun_if_changed() {
    let src_dir = llama_src_dir();
    let dot_git = src_dir.join(".git");

    // 1. submodule：.git 是文件，内容为 "gitdir: ../../.git/modules/.../llama.cpp"
    if dot_git.is_file()
        && let Ok(text) = std::fs::read_to_string(&dot_git)
        && let Some(rel) = text.trim().strip_prefix("gitdir:")
    {
        let head = src_dir.join(rel.trim()).join("HEAD");
        if head.is_file() {
            println!("cargo:rerun-if-changed={}", head.display());
            return;
        }
    }

    // 2. 独立 clone：.git 是目录
    if dot_git.is_dir() {
        let head = dot_git.join("HEAD");
        if head.is_file() {
            println!("cargo:rerun-if-changed={}", head.display());
            return;
        }
    }

    // 3. 旧布局兜底：父仓库 .git/modules/<crate>/llama.cpp/HEAD
    let manifest_dir = env::var("CARGO_MANIFEST_DIR").expect("CARGO_MANIFEST_DIR 未设置");
    let crate_dir = Path::new(&manifest_dir).file_name().unwrap_or_default();
    let head_file = Path::new(&manifest_dir)
        .join("..")
        .join(".git")
        .join("modules")
        .join(crate_dir)
        .join("llama.cpp")
        .join("HEAD");
    if head_file.is_file() {
        println!("cargo:rerun-if-changed={}", head_file.display());
    } else {
        println!("cargo:rerun-if-changed=llama.cpp");
    }
}

/// 确保 `llama.cpp` 源码树存在；缺失时自动获取。
///
/// 获取策略：
/// 1. 源码已存在（`$CARGO_MANIFEST_DIR/llama.cpp`）→ 直接返回；
/// 2. 处于 git 仓库内 → `git submodule update --init --recursive`；
/// 3. 否则（如 crates.io 打包验证场景，manifest 目录只读）→ `git clone --depth 1`
///    到 `OUT_DIR/llama.cpp`（build.rs 只允许写 OUT_DIR）。
fn ensure_llama_src() -> PathBuf {
    let manifest_src = llama_src_dir();
    if manifest_src.join("CMakeLists.txt").exists() {
        return manifest_src;
    }

    // 从 manifest 目录向上找 .git，判断是否处于 git 仓库。
    let manifest_dir = env::var("CARGO_MANIFEST_DIR")
        .map(PathBuf::from)
        .unwrap_or_else(|_| manifest_src.clone());
    let mut dir = manifest_dir.clone();
    let mut in_git_repo = false;
    loop {
        if dir.join(".git").exists() {
            in_git_repo = true;
            break;
        }
        if !dir.pop() {
            break;
        }
    }

    if in_git_repo {
        debug_log!("llama.cpp 缺失，执行 git submodule update --init ...");
        let status = std::process::Command::new("git")
            .args(["submodule", "update", "--init", "--recursive"])
            .current_dir(&manifest_dir)
            .status()
            .expect("failed to run git submodule update");
        if status.success() && manifest_src.join("CMakeLists.txt").exists() {
            return manifest_src;
        }
        debug_log!("submodule 更新失败，回退到 git clone");
    }

    // 不在 git 仓库（或 submodule 不可用）：检出固定 commit 到 OUT_DIR。
    let out_dir = PathBuf::from(env::var("OUT_DIR").expect("OUT_DIR 未设置"));
    let src_dir = out_dir.join("llama.cpp");
    if !src_dir.join("CMakeLists.txt").exists() {
        debug_log!("llama.cpp 缺失，按固定 commit {LLAMA_CPP_COMMIT} 获取源码到 OUT_DIR ...");
        let ok = fetch_pinned_llama(&src_dir);
        assert!(
            ok && src_dir.join("CMakeLists.txt").exists(),
            "无法自动获取 llama.cpp 源码（commit {LLAMA_CPP_COMMIT}）。请确认网络可用，\
             或手动把源码放到 {}",
            manifest_src.display()
        );
    }
    src_dir
}

/// 按 [`LLAMA_CPP_COMMIT`] 检出精确版本的 llama.cpp 到 `dest`。
///
/// 先尝试 `git init` + `git fetch --depth 1 origin <commit>`（只取需要的 commit）；
/// 若服务器不支持按 SHA 拉取，退回完整 clone 后再 `checkout <commit>`。
/// 返回 `true` 表示 `dest/CMakeLists.txt` 可用。
fn fetch_pinned_llama(dest: &Path) -> bool {
    let run = |args: &[&str], dir: Option<&Path>| -> bool {
        let mut cmd = std::process::Command::new("git");
        cmd.args(args);
        if let Some(d) = dir {
            cmd.current_dir(d);
        }
        cmd.status().map(|s| s.success()).unwrap_or(false)
    };

    let _ = std::fs::remove_dir_all(dest);
    if std::fs::create_dir_all(dest).is_err() {
        return false;
    }
    run(&["init", "-q"], Some(dest));
    run(&["remote", "add", "origin", LLAMA_CPP_URL], Some(dest));
    if run(
        &["fetch", "--depth", "1", "origin", LLAMA_CPP_COMMIT],
        Some(dest),
    ) && run(&["checkout", "-q", "FETCH_HEAD"], Some(dest))
    {
        return true;
    }

    debug_log!("按 SHA 拉取失败，退回 clone + checkout {LLAMA_CPP_COMMIT}");
    let _ = std::fs::remove_dir_all(dest);
    let parent = dest.parent().unwrap_or_else(|| Path::new("."));
    let dir_name = dest
        .file_name()
        .and_then(|n| n.to_str())
        .unwrap_or("llama.cpp");
    if !run(
        &[
            "clone",
            "--filter=blob:none",
            "--no-checkout",
            LLAMA_CPP_URL,
            dir_name,
        ],
        Some(parent),
    ) {
        return false;
    }
    run(&["checkout", "-q", LLAMA_CPP_COMMIT], Some(dest))
}

/// 从 Rust 目标三元组推断出粗粒度的操作系统类别。
fn target_os() -> String {
    let target = env::var("TARGET").unwrap_or_default();
    if target.contains("windows") {
        "windows".to_string()
    } else if target.contains("apple") {
        "apple".to_string()
    } else if target.contains("android") {
        "android".to_string()
    } else if target.contains("linux") {
        "linux".to_string()
    } else {
        target
    }
}

/// 是否启用了 Rust 目标的 `crt-static`（静态 CRT 链接）。
///
/// MSVC 下开启后 cc 编译的 shim 与 Rust std 都是 `/MT`，CMake 构建的 llama/ggml
/// 若仍是默认 `/MD` 会链接报 LNK2038/LNK2019，因此需强制全目标 `/MT`。
fn crt_static_enabled() -> bool {
    env::var("CARGO_CFG_TARGET_FEATURE")
        .map(|f| f.split(',').any(|s| s.trim() == "crt-static"))
        .unwrap_or(false)
}

/// 收集 llama.cpp CMake 构建产出的静态库文件名（去掉前缀/后缀）。
///
/// 产出：`llama`、`ggml`、`ggml-base`、`ggml-cpu`，以及可选的各后端库
/// （`ggml-vulkan` / `ggml-cuda` / `ggml-hip` / `ggml-metal` / `ggml-blas` 等）。
///
/// 链接顺序：GNU ld 对静态库单遍从左到右解析，被依赖者在前会漏符号；
/// 因此 `llama` 固定排首位，其余按字母序稳定输出。
fn extract_static_lib_names(search_dirs: &[PathBuf], os: &str) -> Vec<String> {
    let ext = if os == "windows" { "lib" } else { "a" };
    let mut names: Vec<String> = Vec::new();
    for dir in search_dirs {
        let Ok(entries) = std::fs::read_dir(dir) else {
            continue;
        };
        for entry in entries.flatten() {
            let path = entry.path();
            if !path.is_file() || path.extension().and_then(|s| s.to_str()) != Some(ext) {
                continue;
            }
            let Some(stem) = path.file_stem() else {
                continue;
            };
            let mut name = stem.to_string_lossy().into_owned();
            if name.starts_with("lib") {
                name = name.strip_prefix("lib").unwrap_or(&name).to_string();
            }
            if name.ends_with("-static") {
                name = name.strip_suffix("-static").unwrap_or(&name).to_string();
            }
            if !names.contains(&name) {
                names.push(name);
            }
        }
    }
    // 静态链接顺序（GNU ld 单遍解析）：依赖者在前、被依赖者在后。
    // 顺序：rulama_capi → llama → ggml → 各后端库（ggml-vulkan 紧跟其 shaderc）
    // → ggml-cpu → 未知库 → ggml-base。
    names.sort_by_key(|n| match n.as_str() {
        "rulama_capi" => 0,
        "llama" => 1,
        "ggml" => 2,
        "ggml-metal" | "ggml-cuda" | "ggml-hip" => 3,
        "ggml-vulkan" => 4,
        "ggml-vulkan-shaderc-combined" => 5,
        "ggml-cpu" => 6,
        "ggml-base" => 8,
        _ => 7,
    });
    names
}

/// 把 Vulkan 后端依赖的 shaderc 合并归档复制到 `cmake_dir/lib`。
///
/// ggml-vulkan 通过 ExternalProject 在 `build/vk-shaderc/` 下单独构建 shaderc，
/// 其合并归档（`shaderc_combined`）不在 CMAKE_ARCHIVE_OUTPUT_DIRECTORY 管理范围内，
/// 且其内部子目录还散落着 SPIRV/glslang 等中间归档。统一复制为
/// `ggml-vulkan-shaderc-combined` 放在 lib 目录，供链接与预编译打包收集。
fn copy_shaderc_combined(build_dir: &Path, cmake_dir: &Path, profile: &str, os: &str) {
    let (prefix, ext) = if os == "windows" {
        ("", "lib")
    } else {
        ("lib", "a")
    };
    let shaderc_root = build_dir.join("vk-shaderc").join("lib");
    let candidates = [
        shaderc_root
            .join(profile)
            .join(format!("{prefix}shaderc_combined.{ext}")),
        shaderc_root.join(format!("{prefix}shaderc_combined.{ext}")),
    ];
    let Some(src) = candidates.into_iter().find(|p| p.is_file()) else {
        return;
    };
    let dest_dir = cmake_dir.join("lib");
    if std::fs::create_dir_all(&dest_dir).is_err() {
        return;
    }
    let dest = dest_dir.join(format!("{prefix}ggml-vulkan-shaderc-combined.{ext}"));
    if std::fs::copy(&src, &dest).is_ok() {
        debug_log!(
            "已收集 shaderc 合并归档：{} -> {}",
            src.display(),
            dest.display()
        );
    }
}

/// 为发现的每个静态库输出 `cargo:rustc-link-lib=static=` 指令。
fn link_static_libs(names: &[String]) {
    if !names.iter().any(|n| n == "llama") {
        println!(
            "cargo:warning=未找到 llama 静态库（找到: {:?}），最终链接可能失败；\
             若走预编译路径请检查归档是否完整（含 llama*.lib/*.a）",
            names
        );
    }
    for name in names {
        println!("cargo:rustc-link-lib=static={}", name);
    }
}

/// 解析 `RULAMA_PREBUILT_DIR` 环境变量指向的预编译库目录。
///
/// 目录应包含 llama.cpp 的静态库归档（llama / ggml 等），可放在 `<dir>`、
/// `<dir>/lib`、`<dir>/lib64` 或 `<dir>/bin`。设置后跳过整个 CMake 构建，
/// 仅编译 C shim 与生成绑定。
///
/// 若未设置该变量，且启用了 `prebuilt` feature，则尝试从 GitHub Releases
/// 自动下载匹配当前平台/后端的归档（见 `prebuilt_download` 模块）。
fn resolve_prebuilt_directory() -> Option<PathBuf> {
    if let Ok(raw) = env::var("RULAMA_PREBUILT_DIR")
        && !raw.is_empty()
    {
        let dir = PathBuf::from(&raw);
        if !dir.is_dir() {
            panic!("RULAMA_PREBUILT_DIR 指向的目录不存在：{}", dir.display());
        }
        return Some(dir);
    }

    #[cfg(feature = "prebuilt")]
    {
        let target = env::var("TARGET").unwrap_or_default();
        prebuilt_download::ensure_prebuilt(&target)
    }

    #[cfg(not(feature = "prebuilt"))]
    {
        None
    }
}

/// 实际启用的计算后端集合（经工具链探测后确定）。
///
/// Cargo feature 只表达“想要哪个后端”，最终是否启用要结合本机工具链探测，
/// 让 CMake 的 `GGML_*` 开关与 Rust 侧的链接指令来自同一份判断。
#[derive(Debug, Clone, Copy)]
struct Backends {
    cuda: bool,
    hip: bool,
    vulkan: bool,
    metal: bool,
}

impl Backends {
    /// 按 feature + 工具链探测决定最终启用的后端。
    ///
    /// 可选 GPU 后端（cuda / hip / vulkan）缺少工具链时输出 warning 并降级为
    /// 不启用该后端，避免 CMake 在 configure 阶段硬失败（仍可构建 CPU 版本）。
    fn detect(os: &str) -> Self {
        let cuda = if cfg!(feature = "cuda") {
            let available = cuda_toolkit_lib_dir(os).is_some();
            if !available {
                println!(
                    "cargo:warning=cuda feature 已启用但未找到 CUDA Toolkit（检查 CUDA_PATH / nvcc），\
                     将在无 CUDA 后端的情况下继续构建"
                );
            }
            available
        } else {
            false
        };

        let hip = if cfg!(feature = "hip") {
            let available = hip_lib_dir().is_some();
            if !available {
                println!(
                    "cargo:warning=hip feature 已启用但未找到 ROCm（ROCM_PATH / HIP_PATH / /opt/rocm），\
                     将在无 HIP 后端的情况下继续构建"
                );
            }
            available
        } else {
            false
        };

        let vulkan = if cfg!(feature = "vulkan") {
            let available = vulkan_sdk_lib_dir(os).is_some() || vulkan_system_available(os);
            if !available {
                println!(
                    "cargo:warning=vulkan feature 已启用但未找到 Vulkan 工具链（Vulkan SDK / \
                     libvulkan 头文件 / glslc），将在无 Vulkan 后端的情况下继续构建"
                );
            }
            available
        } else {
            false
        };

        // RULAMA_FORCE_METAL：强制开关，用于非 Apple 平台交叉实验。
        let force_metal = env::var("RULAMA_FORCE_METAL")
            .map(|v| matches!(v.to_ascii_lowercase().as_str(), "1" | "true" | "yes" | "on"))
            .unwrap_or(false);
        let metal = cfg!(feature = "metal") || (os == "apple") || force_metal;

        let backends = Self {
            cuda,
            hip,
            vulkan,
            metal,
        };
        debug_log!("启用的计算后端: {:?}", backends);
        backends
    }
}

/// 非 Windows 平台用发行版包（libvulkan-dev 等）也能满足 Vulkan 构建：
/// 检查系统头文件与 `glslc` 着色器编译器。
fn vulkan_system_available(os: &str) -> bool {
    if os == "windows" {
        return false;
    }
    let has_header = Path::new("/usr/include/vulkan/vulkan.h").is_file();
    let has_glslc = env::var("PATH")
        .map(|path| {
            env::split_paths(&path)
                .any(|d| d.join("glslc").is_file() || d.join("glslc.exe").is_file())
        })
        .unwrap_or(false);
    has_header && has_glslc
}

/// 定位 CUDA Toolkit 的库目录（`lib/x64` 或 `lib64`）。
fn cuda_toolkit_lib_dir(os: &str) -> Option<PathBuf> {
    let env_root: Option<PathBuf> = env::var("CUDA_PATH")
        .ok()
        .or_else(|| {
            let mut versions: Vec<String> = env::vars()
                .filter_map(|(k, v)| k.strip_prefix("CUDA_PATH_V").map(|_| v))
                .collect();
            versions.sort();
            versions.pop()
        })
        .map(PathBuf::from);
    let from_nvcc = env::var("PATH").ok().and_then(|path| {
        let nvcc_name = if os == "windows" { "nvcc.exe" } else { "nvcc" };
        env::split_paths(&path)
            .map(|d| d.join(nvcc_name))
            .find(|p| p.is_file())
            .and_then(|p| {
                p.parent()
                    .and_then(|d| d.parent())
                    .map(std::path::Path::to_path_buf)
            })
    });
    let common = || -> Option<PathBuf> {
        let candidates: Vec<PathBuf> = match os {
            "windows" => glob("C:/Program Files/NVIDIA GPU Computing Toolkit/CUDA/v*")
                .ok()?
                .filter_map(std::result::Result::ok)
                .collect(),
            "linux" => vec![PathBuf::from("/usr/local/cuda")],
            _ => vec![],
        };
        candidates.into_iter().max()
    };
    let root = env_root.or(from_nvcc).or_else(common)?;
    let lib = if os == "windows" {
        root.join("lib").join("x64")
    } else {
        root.join("lib64")
    };
    lib.is_dir().then_some(lib)
}

/// CUDA 后端启用时为最终链接补上 CUDA 运行时库。
///
/// llama/ggml-cuda 以静态库参与链接，它们在 CMake 里 PRIVATE 声明的 CUDA 依赖
/// 不会传导到最终可执行文件，因此这里显式输出。
fn emit_cuda_links(os: &str, backends: &Backends) {
    if !backends.cuda {
        return;
    }
    println!("cargo:rerun-if-env-changed=CUDA_PATH");
    println!("cargo:rerun-if-env-changed=PATH");
    for (key, _) in env::vars() {
        if key.starts_with("CUDA_PATH_V") {
            println!("cargo:rerun-if-env-changed={key}");
        }
    }
    let Some(lib_dir) = cuda_toolkit_lib_dir(os) else {
        return;
    };
    println!("cargo:rustc-link-search=native={}", lib_dir.display());
    for lib in ["cudart", "cublas", "cublasLt", "cuda"] {
        println!("cargo:rustc-link-lib={}", lib);
    }
    debug_log!("CUDA 链接库目录: {}", lib_dir.display());
}

/// 定位 Vulkan SDK 根目录：优先 `VULKAN_SDK` 环境变量（非空），否则 Windows 下
/// 取 `C:/VulkanSDK` 里版本最大的子目录（LunarG 安装器默认布局 `1.4.xxx.y`，
/// 老版本可能带 `v` 前缀，直接取字典序最大目录即可）。
fn vulkan_sdk_root(os: &str) -> Option<PathBuf> {
    if let Ok(v) = env::var("VULKAN_SDK") {
        let v = v.trim();
        if !v.is_empty() && Path::new(v).is_dir() {
            return Some(PathBuf::from(v));
        }
    }
    if os != "windows" {
        return None;
    }
    let mut dirs: Vec<PathBuf> = std::fs::read_dir("C:/VulkanSDK")
        .ok()?
        .filter_map(|e| e.ok().map(|e| e.path()))
        .filter(|p| p.is_dir())
        .collect();
    dirs.sort();
    dirs.pop()
}

/// 定位 Vulkan SDK 的库目录（Windows 为 `Lib`，其余为 `lib`）。
fn vulkan_sdk_lib_dir(os: &str) -> Option<PathBuf> {
    let root = vulkan_sdk_root(os)?;
    let lib = if os == "windows" {
        root.join("Lib")
    } else {
        root.join("lib")
    };
    lib.is_dir().then_some(lib)
}

/// vulkan feature 启用时为最终链接补上 Vulkan loader 库。
fn emit_vulkan_links(os: &str, backends: &Backends) {
    if !backends.vulkan {
        return;
    }
    println!("cargo:rerun-if-env-changed=VULKAN_SDK");
    let lib_name = if os == "windows" {
        "vulkan-1"
    } else {
        "vulkan"
    };
    if let Some(lib_dir) = vulkan_sdk_lib_dir(os) {
        println!("cargo:rustc-link-search=native={}", lib_dir.display());
        debug_log!("Vulkan loader 库目录: {}", lib_dir.display());
    }
    println!("cargo:rustc-link-lib={}", lib_name);
}

/// 定位 ROCm/HIP 的库目录（`<root>/lib`）。
fn hip_lib_dir() -> Option<PathBuf> {
    let root = env::var("ROCM_PATH")
        .map(PathBuf::from)
        .or_else(|_| env::var("HIP_PATH").map(PathBuf::from))
        .ok()
        .or_else(|| {
            let p = PathBuf::from("/opt/rocm");
            p.is_dir().then_some(p)
        })?;
    let lib = root.join("lib");
    lib.is_dir().then_some(lib)
}

/// hip feature 启用时为最终链接补上 ROCm 运行时库。
fn emit_hip_links(backends: &Backends) {
    if !backends.hip {
        return;
    }
    println!("cargo:rerun-if-env-changed=ROCM_PATH");
    println!("cargo:rerun-if-env-changed=HIP_PATH");
    let Some(dir) = hip_lib_dir() else {
        return;
    };
    println!("cargo:rustc-link-search=native={}", dir.display());
    for lib in ["amdhip64", "rocblas", "hipblas"] {
        println!("cargo:rustc-link-lib={}", lib);
    }
    debug_log!("HIP 链接库目录: {}", dir.display());
}

/// metal feature（或 Apple 平台）启用时为最终链接补上系统框架。
fn emit_metal_links(os: &str, backends: &Backends) {
    if !backends.metal || os == "windows" {
        return;
    }
    // Accelerate：ggml-cpu 在 Apple 平台使用 vDSP（BLAS/向量运算）符号。
    for fw in ["Foundation", "Metal", "CoreFoundation", "Accelerate"] {
        println!("cargo:rustc-link-lib=framework={}", fw);
    }
}

/// 输出平台相关的系统库链接指令（CMake 路径与预编译路径共用）。
fn emit_platform_links(os: &str, backends: &Backends) {
    if os == "windows" {
        // ggml-cpu 在 Windows 上可能用到系统 DLL 的导入库；补齐以防 LNK2019。
        println!("cargo:rustc-link-lib=advapi32");
        if cfg!(feature = "openmp") && !crt_static_enabled() {
            // MSVC 的 OpenMP 运行时导入库（vcomp140.dll）。
            println!("cargo:rustc-link-lib=vcomp");
        }
    } else if os == "linux" || os == "android" {
        println!("cargo:rustc-link-lib=m");
        if cfg!(feature = "openmp") {
            println!("cargo:rustc-link-lib=gomp");
        }
    }

    emit_cuda_links(os, backends);
    emit_hip_links(backends);
    emit_vulkan_links(os, backends);
    emit_metal_links(os, backends);
}

/// 编译 C shim（capi.cpp）为独立静态库 `rulama_capi`。
///
/// 需要 llama.cpp 源码头文件（llama.h 及 ggml 头），因此 prebuilt 旁路也依赖
/// `ensure_llama_src()` 的源码树；只是不进行 CMake 构建。
fn compile_capi_shim(manifest_dir: &Path, src_dir: &Path, os: &str) {
    let mut cpp = cc::Build::new();
    cpp.cpp(true)
        .file(manifest_dir.join("capi.cpp"))
        .include(src_dir.join("include"))
        .include(src_dir.join("ggml").join("include"))
        .pic(true);
    if os == "windows" {
        // MSVC 使用 /std:c++17；同时开启 /utf-8（capi.cpp 含中文注释）。
        cpp.flag("/std:c++17").flag("/utf-8").flag("/EHsc");
    } else {
        cpp.flag_if_supported("-std=c++17");
    }
    if !cfg!(feature = "openmp") {
        cpp.flag_if_supported("-fno-openmp");
    }
    cpp.compile("rulama_capi");
}

/// 用 bindgen 为 capi.h 生成 Rust FFI 绑定，写入 OUT_DIR/bindings.rs。
fn generate_bindings(manifest_dir: &Path, out_dir: &Path, os: &str) {
    let mut bindings_builder = bindgen::Builder::default()
        .header(manifest_dir.join("capi.h").to_str().unwrap())
        .allowlist_function("rulama_.*")
        .allowlist_type("rulama_.*")
        .parse_callbacks(Box::new(bindgen::CargoCallbacks::new()))
        .derive_partialeq(true);

    // MSVC 目标下，把编译器（cc crate 探测到的）INCLUDE 环境变量透传给
    // bindgen 的 clang，否则标准头文件无法解析。
    if os == "windows" {
        let cc = cc::Build::new();
        let compiler = cc.try_get_compiler().expect("探测 C 编译器失败");
        if let Some((_, include_env)) = compiler
            .get_envs()
            .find(|(k, _)| k.to_string_lossy().eq_ignore_ascii_case("INCLUDE"))
        {
            for inc in include_env
                .to_string_lossy()
                .split(';')
                .filter(|s| !s.is_empty())
            {
                bindings_builder = bindings_builder.clang_arg("-isystem").clang_arg(inc);
            }
        }
        let target = env::var("TARGET").unwrap_or_default();
        bindings_builder = bindings_builder
            .clang_arg(format!("--target={}", target))
            .clang_arg("-fms-compatibility")
            .clang_arg("-fms-extensions");
    }

    let bindings = bindings_builder.generate().expect("生成 capi 绑定失败");
    bindings
        .write_to_file(out_dir.join("bindings.rs"))
        .expect("写入 bindings.rs 失败");
}

fn main() {
    // docs.rs 专用旁路（必须放最前）：沙箱无网络，且 crates.io 包不含
    // `llama.cpp` 子模块源码，既做不了 CMake 构建也跑不了 bindgen（缺上游
    // 头文件）。rustdoc 只需类型声明、无需链接，此处直接把随包附带的预生成
    // 绑定（`bindings.docsrs.rs`）拷入 OUT_DIR 后返回，不输出任何链接指令。
    println!("cargo:rerun-if-env-changed=DOCS_RS");
    if env::var("DOCS_RS").is_ok() {
        println!("cargo:rerun-if-changed=build.rs");
        println!("cargo:rerun-if-changed=bindings.docsrs.rs");
        let manifest_dir =
            PathBuf::from(env::var("CARGO_MANIFEST_DIR").expect("CARGO_MANIFEST_DIR 未设置"));
        let out_dir = PathBuf::from(env::var("OUT_DIR").expect("OUT_DIR 未设置"));
        std::fs::copy(
            manifest_dir.join("bindings.docsrs.rs"),
            out_dir.join("bindings.rs"),
        )
        .expect("拷贝 docs.rs 预生成绑定失败");
        return;
    }

    // cuda 与 hip 互斥：上游 CMake 同时启用会报错，这里提前拦截并指明 feature。
    if cfg!(feature = "cuda") && cfg!(feature = "hip") {
        panic!("feature `cuda` 与 `hip` 互斥，不可同时启用（上游 CMake 会报错）");
    }

    println!("cargo:rerun-if-changed=build.rs");
    println!("cargo:rerun-if-changed=Cargo.toml");
    println!("cargo:rerun-if-changed=capi.h");
    println!("cargo:rerun-if-changed=capi.cpp");
    println!("cargo:rerun-if-changed=prebuilt_download.rs");
    emit_submodule_rerun_if_changed();
    println!("cargo:rerun-if-env-changed=RULAMA_PREBUILT_DIR");
    println!("cargo:rerun-if-env-changed=CARGO_CFG_TARGET_FEATURE");
    println!("cargo:rerun-if-env-changed=RULAMA_PREBUILT_TAG");
    println!("cargo:rerun-if-env-changed=RULAMA_PREBUILT_REPO");
    println!("cargo:rerun-if-env-changed=RULAMA_PREBUILT_URL");
    println!("cargo:rerun-if-env-changed=RULAMA_PREBUILT_API");
    println!("cargo:rerun-if-env-changed=RULAMA_PREBUILT_OFF");
    println!("cargo:rerun-if-env-changed=RULAMA_FORCE_METAL");
    println!("cargo:rerun-if-env-changed=GITHUB_TOKEN");
    println!("cargo:rerun-if-env-changed=GH_TOKEN");

    let manifest_dir = env::var("CARGO_MANIFEST_DIR").expect("CARGO_MANIFEST_DIR 未设置");
    let manifest_dir = PathBuf::from(&manifest_dir);
    let out_dir = PathBuf::from(env::var("OUT_DIR").unwrap());
    let os = target_os();
    let crt_static = crt_static_enabled();
    // 后端集合按 feature + 工具链探测统一决定（CMake 与链接指令共用）。
    let backends = Backends::detect(&os);

    // ------------------------------------------------------------------
    // 可选预编译旁路：设置 RULAMA_PREBUILT_DIR 或启用 prebuilt feature 后
    // 跳过整个 CMake 构建，直接链接外部提供的 llama/ggml 静态库。
    // 仍依赖 llama.cpp 源码头文件编译 C shim（capi.cpp）。
    // ------------------------------------------------------------------
    if let Some(prebuilt_dir) = resolve_prebuilt_directory() {
        println!(
            "cargo:warning=使用预编译 llama.cpp 静态库：{}（跳过 CMake 构建）",
            prebuilt_dir.display()
        );

        // 预编译归档若自带头文件（include/llama.h + ggml/include/），直接用归档内
        // 头文件编译 C shim，无需 llama.cpp 源码；旧归档不含头文件时回落获取源码。
        let has_headers = prebuilt_dir.join("include").join("llama.h").is_file()
            && prebuilt_dir.join("ggml").join("include").is_dir();
        let src_dir = if has_headers {
            debug_log!("预编译目录自带头文件，跳过 llama.cpp 源码获取");
            prebuilt_dir.clone()
        } else {
            ensure_llama_src()
        };

        let mut search_dirs = vec![
            prebuilt_dir.clone(),
            prebuilt_dir.join("lib"),
            prebuilt_dir.join("lib64"),
            prebuilt_dir.join("bin"),
        ];
        search_dirs.retain(|d| d.is_dir());
        for d in &search_dirs {
            println!("cargo:rustc-link-search=native={}", d.display());
        }
        debug_log!("prebuilt 链接搜索目录: {:?}", search_dirs);

        let lib_names = extract_static_lib_names(&search_dirs, &os);
        assert!(
            lib_names.iter().any(|n| n == "llama"),
            "RULAMA_PREBUILT_DIR 下未找到 llama 静态库（找到: {:?}）",
            lib_names
        );
        link_static_libs(&lib_names);
        debug_log!("prebuilt 静态库: {:?}", lib_names);

        emit_platform_links(&os, &backends);
        compile_capi_shim(&manifest_dir, &src_dir, &os);
        generate_bindings(&manifest_dir, &out_dir, &os);
        return;
    }

    let src_dir = ensure_llama_src();

    // ------------------------------------------------------------------
    // Windows 路径长度规避：MSVC 工具链在路径超过 ~250 字符时会失败，
    // 构建目录嵌套较深时把 CMake 构建目录重定向到系统临时目录下的短路径
    // （按 OUT_DIR 哈希取唯一子目录，保住跨构建的增量缓存）。
    // ------------------------------------------------------------------
    const MAX_SAFE_PATH: usize = 240;
    let build_root = out_dir.join("build");
    let projected_len = build_root.to_string_lossy().len();
    let cmake_dir = if projected_len > MAX_SAFE_PATH {
        let mut h = DefaultHasher::new();
        out_dir.to_string_lossy().hash(&mut h);
        let short = std::env::temp_dir().join(format!("rlb{:012x}", h.finish()));
        println!(
            "cargo:warning=构建路径过长（预计 {} 字符），CMake 构建目录重定向到 {}",
            projected_len,
            short.display()
        );
        short
    } else {
        out_dir.clone()
    };

    // ------------------------------------------------------------------
    // 1. 用 CMake 构建 llama.cpp 的 llama / ggml 静态库。
    //    强制使用 Ninja 生成器，保证单一配置（single-config）的输出布局。
    // ------------------------------------------------------------------
    let mut config = Config::new(&src_dir);
    config.generator("Ninja");
    if cmake_dir != out_dir {
        config.out_dir(&cmake_dir);
    }

    // 透传 LLAMA_*/CMAKE_* 与非后端开关类的 GGML_* 环境变量（如
    // GGML_CUDA_ARCHITECTURES），方便下游按需微调。由 Cargo feature 控制的后端
    // 开关一律忽略：Rust 侧链接指令与 feature 绑定，环境变量绕过 feature 会
    // 造成 CMake 配置与链接不一致。必须先于下方显式 define：后出现的 -D 覆盖
    // 先出现的。
    const FEATURE_MANAGED_GGML: [&str; 6] = [
        "GGML_CUDA",
        "GGML_HIP",
        "GGML_VULKAN",
        "GGML_METAL",
        "GGML_OPENMP",
        "GGML_NATIVE",
    ];
    for (key, value) in env::vars() {
        if key.starts_with("GGML_") && FEATURE_MANAGED_GGML.contains(&key.as_str()) {
            println!("cargo:warning=忽略环境变量 {key}（该后端开关由 Cargo feature 控制）");
            continue;
        }
        if key.starts_with("GGML_") || key.starts_with("LLAMA_") || key.starts_with("CMAKE_") {
            println!("cargo:rerun-if-env-changed={key}");
            config.define(&key, &value);
        }
    }

    // MSVC 目标下全局注入编译选项，并处理 crt-static（与 audio-cpp-rs 同口径）。
    if os == "windows" {
        config.cxxflag("/utf-8").cxxflag("/EHsc");
        config.cflag("/utf-8");
        if crt_static {
            let profile = env::var("RULAMA_LIB_PROFILE").unwrap_or_else(|_| "Release".to_string());
            let runtime = if profile.contains("Debug") {
                "MultiThreadedDebug"
            } else {
                "MultiThreaded"
            };
            config.define("CMAKE_POLICY_DEFAULT_CMP0091", "NEW");
            config.define("CMAKE_MSVC_RUNTIME_LIBRARY", runtime);
            println!(
                "cargo:warning=crt-static 已启用：CMake 全目标强制 /MT（{}）",
                runtime
            );
        }
    }

    // 只构建库本身，关闭示例/工具/测试/服务端，避免无关目标进入构建图。
    config.define("BUILD_SHARED_LIBS", "OFF");
    config.define("LLAMA_BUILD_TESTS", "OFF");
    config.define("LLAMA_BUILD_TOOLS", "OFF");
    config.define("LLAMA_BUILD_EXAMPLES", "OFF");
    config.define("LLAMA_BUILD_SERVER", "OFF");
    config.define("LLAMA_BUILD_APP", "OFF");
    config.define("LLAMA_BUILD_COMMON", "OFF");
    config.define("LLAMA_BUILD_UI", "OFF");
    config.define("LLAMA_BUILD_MTMD", "OFF");
    config.define("LLAMA_OPENSSL", "OFF");

    // 后端选项由 Cargo feature 映射（缺工具链时已在 Backends::detect 中降级）。
    config.define("GGML_CUDA", if backends.cuda { "ON" } else { "OFF" });
    config.define("GGML_HIP", if backends.hip { "ON" } else { "OFF" });
    config.define("GGML_VULKAN", if backends.vulkan { "ON" } else { "OFF" });
    config.define("GGML_METAL", if backends.metal { "ON" } else { "OFF" });
    // OpenMP：MSVC 的 OpenMP 运行时只有 DLL 版（vcomp140，无静态库），因此
    // crt-static（静态 CRT）下必须彻底关闭。
    let openmp_on = cfg!(feature = "openmp") && !(crt_static && os == "windows");
    config.define("GGML_OPENMP", if openmp_on { "ON" } else { "OFF" });
    if crt_static && os == "windows" && cfg!(feature = "openmp") {
        println!(
            "cargo:warning=crt-static 已启用：MSVC OpenMP 运行时无静态版（vcomp140.dll），强制关闭 OpenMP"
        );
    }
    // 默认关闭 GGML_NATIVE，保证产物可移植；启用 `native` feature 才针对本机优化。
    config.define(
        "GGML_NATIVE",
        if cfg!(feature = "native") {
            "ON"
        } else {
            "OFF"
        },
    );

    // 把所有静态归档统一输出到 OUT_DIR/lib，便于后续 glob 收集与链接。
    config.define(
        "CMAKE_ARCHIVE_OUTPUT_DIRECTORY",
        cmake_dir.join("lib").to_string_lossy().into_owned(),
    );

    // Windows 下若探测到 Vulkan SDK，把 VULKAN_SDK 与 SDK 的 Bin 目录注入 CMake
    // 子进程（FindVulkan 与 glslc 查找都依赖它们），避免必须手动配置环境变量。
    let sdk_bin = if os == "windows" && backends.vulkan {
        vulkan_sdk_root(&os).and_then(|root| {
            debug_log!("注入 VULKAN_SDK={}", root.display());
            config.env("VULKAN_SDK", &root);
            let bin = root.join("Bin");
            bin.is_dir().then_some(bin)
        })
    } else {
        None
    };

    // 用 cc crate 探测 MSVC 编译器，把正确解析出的 INCLUDE/LIB/PATH 环境注入
    // CMake 子进程，避免未运行 vcvarsall 的 shell 下找不到标准头。
    if os == "windows" {
        let cc = cc::Build::new();
        let compiler = cc.try_get_compiler().expect("探测 C 编译器失败");
        for (key, value) in compiler.get_envs().filter(|(k, _)| {
            let k = k.to_string_lossy();
            k.eq_ignore_ascii_case("INCLUDE")
                || k.eq_ignore_ascii_case("LIB")
                || k.eq_ignore_ascii_case("PATH")
        }) {
            let mut value = value.to_os_string();
            if key.to_string_lossy().eq_ignore_ascii_case("PATH")
                && let Some(bin) = &sdk_bin
            {
                let mut combined = bin.as_os_str().to_os_string();
                combined.push(";");
                combined.push(&value);
                value = combined;
            }
            debug_log!(
                "注入 MSVC 环境变量 {}={}",
                key.to_string_lossy(),
                value.to_string_lossy()
            );
            config.env(key, value);
        }
    }

    let profile = env::var("RULAMA_LIB_PROFILE").unwrap_or_else(|_| "Release".to_string());
    let build_dir = config
        .profile(&profile)
        .build_target("llama")
        .very_verbose(env::var("CMAKE_VERBOSE").is_ok())
        .always_configure(true)
        .build();

    println!("cargo:rerun-if-env-changed=RULAMA_LIB_PROFILE");

    if backends.vulkan {
        // cmake crate 的二进制目录：未重定向时为 OUT_DIR/build，重定向时即 cmake_dir。
        let binary_dir = if cmake_dir != out_dir {
            cmake_dir.clone()
        } else {
            out_dir.join("build")
        };
        copy_shaderc_combined(&binary_dir, &cmake_dir, &profile, &os);
    }

    // cmake crate 会把归档放在 cmake_dir/lib（及 lib64）；多配置生成器下
    // 还会出现 cmake_dir/lib/<Config> 子目录。全部加入链接搜索路径。
    let mut search_dirs = vec![
        cmake_dir.join("lib"),
        cmake_dir.join("lib64"),
        build_dir.clone(),
    ];
    debug_log!(
        "out_dir={} cmake_dir={} build_dir={}",
        out_dir.display(),
        cmake_dir.display(),
        build_dir.display()
    );
    search_dirs.retain(|d| d.is_dir());
    for cfg in ["Release", "RelWithDebInfo", "Debug"] {
        for base in [&cmake_dir, &build_dir] {
            let d = base.join("lib").join(cfg);
            if d.is_dir() {
                search_dirs.push(d);
            }
        }
    }
    let mut seen: Vec<PathBuf> = Vec::new();
    for d in &search_dirs {
        if !seen.contains(d) {
            println!("cargo:rustc-link-search=native={}", d.display());
            seen.push(d.clone());
        }
    }

    let lib_names = extract_static_lib_names(&search_dirs, &os);
    assert!(
        lib_names.iter().any(|n| n == "llama"),
        "在 OUT_DIR 下未找到 llama 静态库（找到: {:?}）",
        lib_names
    );
    link_static_libs(&lib_names);
    debug_log!("发现的静态库: {:?}", lib_names);

    emit_platform_links(&os, &backends);

    // 2. 用 cc crate 编译 C shim（capi.cpp），以独立静态库形式提供 C ABI 符号。
    compile_capi_shim(&manifest_dir, &src_dir, &os);

    // 3. 用 bindgen 为 C shim 生成 Rust 绑定。
    generate_bindings(&manifest_dir, &out_dir, &os);
}
