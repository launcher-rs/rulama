//! 下载并缓存 llama.cpp 预编译静态库（`prebuilt` feature 专用）。
//!
//! 资产由 CI（.github/workflows/prebuilt-rulama.yml）在打 tag 时生成并上传到
//! GitHub Releases，命名约定：
//! `rulama-prebuilt-{os}-{target}-{backend}[-{crt}]-static-{commit}.tar.gz`
//! 其中：
//!   - `backend`：cpu / vulkan / metal（cuda / hip 暂不发布预编译）；
//!     macOS 默认构建即 Metal（与 build.rs 的 `metal_on` 同口径），故 mac 只有 metal 资产；
//!   - `commit`：本地 llama.cpp submodule 完整 SHA 的前 12 位（精确寻址，见 `local_llama_commit`）；
//!   - `crt`：**仅 Windows**。`md`（动态 CRT，默认）/ `mt`（静态 CRT，crt-static）。
//!
//! 身份校验：归档内的 `metadata.json` 记录 `llama_commit`（打包时 llama.cpp
//! submodule 的 HEAD）。本地 git 检出场景比对本地 submodule HEAD，不符则视为
//! 不可用并回落源码构建（fail-closed）。registry（crates.io）场景无本地 submodule：
//! 改以 `crate_version` 判定（见 `identity_matches_registry`）。
//!
//! 环境变量（均可在 build.rs 侧通过 rerun-if-env-changed 触发重新构建）：
//!   - `RULAMA_PREBUILT_OFF`：真值（1/true/yes/on，大小写不敏感）禁用自动下载；
//!   - `RULAMA_PREBUILT_DIR`：显式本地目录，优先级高于自动下载（见 build.rs）；
//!   - `RULAMA_PREBUILT_TAG`：GitHub Release tag，默认 `v{version}`；
//!   - `RULAMA_PREBUILT_REPO`：GitHub 仓库，默认 `launcher-rs/rulama`；
//!   - `RULAMA_PREBUILT_URL`：下载地址模板，可含 `{tag}` / `{asset}` 占位符；
//!     不含占位符视为完整地址；`file://` 前缀表示本地归档，直接复制不走网络；
//!   - `RULAMA_PREBUILT_API`：Release 资产清单 API 地址模板（含 `{repo}` / `{tag}`）；
//!   - `GITHUB_TOKEN` / `GH_TOKEN`：可选，提高 Releases API 限流配额，永不打印。

use std::env;
use std::fs::{self, File};
use std::io::{BufReader, copy};
use std::path::{Path, PathBuf};

use serde_json::Value;

const DEFAULT_REPO: &str = "launcher-rs/rulama";

/// 按各段拼资产名（crt 仅 Windows 存在，其余平台为 None；commit 为完整 SHA 的前 12 位）。
///
/// 本地 git 检出场景由 `fetch_prebuilt` 用此拼精确资产名；registry 场景由
/// `select_release_asset` 按此前缀（commit 段通配）匹配。CI 资产命名须与此保持一致。
fn asset_name_of(os: &str, target: &str, backend: &str, crt: Option<&str>, commit: &str) -> String {
    match crt {
        Some(crt) => {
            format!("rulama-prebuilt-{os}-{target}-{backend}-{crt}-static-{commit}.tar.gz")
        }
        None => format!("rulama-prebuilt-{os}-{target}-{backend}-static-{commit}.tar.gz"),
    }
}

/// 确保预编译库可用；缺失时下载并解压。
///
/// 返回 `None` 表示应走源码构建：自动下载被禁用、平台/后端无对应资产、
/// 下载失败，或归档身份校验未过。
pub fn ensure_prebuilt(target: &str) -> Option<PathBuf> {
    // 本地 llama.cpp 的 commit 可取（git 检出 + submodule 已初始化且干净）时，
    // 按资产名精确寻址；否则（submodule 未初始化 / registry 包内无 submodule）
    // 走“版本锚定 + Release 资产清单发现”路径。
    if let Some(commit) = local_llama_commit() {
        return fetch_prebuilt(target, &commit);
    }
    ensure_prebuilt_registry(target)
}

/// 本地 git 检出场景：按精确资产名寻址、下载并做身份校验。
fn fetch_prebuilt(target: &str, commit: &str) -> Option<PathBuf> {
    if is_disabled() {
        return None;
    }
    if env::var("RULAMA_PREBUILT_DIR").is_ok() {
        // 显式目录由 build.rs 的 resolve_prebuilt_directory() 处理。
        return None;
    }
    let os = platform_os(target)?;
    let backend = backend_suffix(target)?;
    let asset = asset_name_of(os, target, &backend, crt_suffix(target).as_deref(), commit);
    let tag = release_tag();
    let cache_root = cache_root().or_else(|| {
        println!(
            "cargo:warning=无法定位预编译缓存目录（OUT_DIR/PROFILE 布局非标准），跳过预编译下载"
        );
        None
    })?;
    let extract_dir = cache_root
        .join(tag.trim_start_matches('v'))
        .join(asset.strip_suffix(".tar.gz").unwrap_or(&asset));

    if is_valid_prebuilt_root(&extract_dir) && identity_matches(&extract_dir, target) {
        println!(
            "cargo:warning=使用缓存中的 llama.cpp 预编译库：{}",
            extract_dir.display()
        );
        return Some(extract_dir);
    }

    let url = download_url(&tag, &asset);
    println!("cargo:warning=下载 llama.cpp 预编译库：{url}");

    match download_and_extract(&url, &extract_dir) {
        Ok(()) if is_valid_prebuilt_root(&extract_dir) => {
            if !identity_matches(&extract_dir, target) {
                println!(
                    "cargo:warning=预编译归档的 llama.cpp commit 与本地 submodule 不符，回落到源码构建"
                );
                let _ = fs::remove_dir_all(&extract_dir);
                return None;
            }
            println!(
                "cargo:warning=llama.cpp 预编译库就绪：{}",
                extract_dir.display()
            );
            Some(extract_dir)
        }
        Ok(()) => {
            println!("cargo:warning=预编译归档已解压但未找到库文件，回落到源码构建");
            let _ = fs::remove_dir_all(&extract_dir);
            None
        }
        Err(err) => {
            println!("cargo:warning=预编译库下载失败（{err}），该资产不可用");
            let _ = fs::remove_dir_all(&extract_dir);
            None
        }
    }
}

/// Release 资产清单里的一项（GitHub Releases API `assets[]` 的子集）。
struct ReleaseAsset {
    name: String,
    url: String,
}

/// registry 场景（无本地 submodule）走“版本锚定 + Release 资产清单发现”路径。
fn ensure_prebuilt_registry(target: &str) -> Option<PathBuf> {
    if is_disabled() {
        return None;
    }
    if env::var("RULAMA_PREBUILT_DIR").is_ok() {
        return None;
    }
    println!(
        "cargo:warning=无本地 llama.cpp submodule（registry 包场景），改按 crate 版本 {} \
         从 Release {} 发现预编译资产",
        pkg_version(),
        release_tag()
    );
    fetch_prebuilt_registry(target)
}

/// registry 场景下获取预编译库（清单发现 + 下载 + 身份校验）。
fn fetch_prebuilt_registry(target: &str) -> Option<PathBuf> {
    let os = platform_os(target)?;
    let backend = backend_suffix(target)?;
    let crt = crt_suffix(target);
    let tag = release_tag();
    let repo = github_repo();
    let explicit = is_explicit_request();
    let cache_root = cache_root().or_else(|| {
        println!(
            "cargo:warning=无法定位预编译缓存目录（OUT_DIR/PROFILE 布局非标准），跳过预编译下载"
        );
        None
    })?;

    // 显式完整 URL（无占位符）直接用，无需发现；否则经 Release 资产清单发现。
    let url_template = env::var("RULAMA_PREBUILT_URL").ok();
    let (asset_name, url) = match url_template.as_deref() {
        Some(t) if !t.contains("{tag}") && !t.contains("{asset}") => {
            println!(
                "cargo:warning=RULAMA_PREBUILT_URL 为完整地址，直接使用（tag={tag} 仅作缓存分组）"
            );
            let name = t.rsplit('/').next().unwrap_or("custom-url").to_string();
            (name, t.to_string())
        }
        _ => {
            let listing = match list_release_assets(&repo, &tag) {
                Ok(v) => v,
                Err(err) => {
                    println!(
                        "cargo:warning=预编译 Release 资产清单获取失败（{err}），回落到源码构建；\
                         可手动下载归档并设置 RULAMA_PREBUILT_DIR 指向解压目录来加速"
                    );
                    return None;
                }
            };
            let Some(found) = select_release_asset(&listing, os, target, &backend, crt.as_deref())
            else {
                println!(
                    "cargo:warning=Release {tag} 中无匹配资产 \
                     （os={os} target={target} backend={backend}），回落到源码构建"
                );
                return None;
            };
            let url = match url_template.as_deref() {
                Some(t) => t.replace("{tag}", &tag).replace("{asset}", &found.name),
                None => found.url.clone(),
            };
            println!(
                "cargo:warning=发现预编译资产：{}（Release {tag}）",
                found.name
            );
            (found.name.clone(), url)
        }
    };

    let extract_dir = cache_root
        .join(tag.trim_start_matches('v'))
        .join(asset_name.strip_suffix(".tar.gz").unwrap_or(&asset_name));

    if is_valid_prebuilt_root(&extract_dir)
        && identity_matches_registry(&extract_dir, target, explicit)
    {
        println!(
            "cargo:warning=使用缓存中的 llama.cpp 预编译库：{}",
            extract_dir.display()
        );
        return Some(extract_dir);
    }

    println!("cargo:warning=下载 llama.cpp 预编译库：{url}");

    match download_and_extract(&url, &extract_dir) {
        Ok(()) if is_valid_prebuilt_root(&extract_dir) => {
            if !identity_matches_registry(&extract_dir, target, explicit) {
                println!("cargo:warning=预编译归档身份校验未通过，回落到源码构建");
                let _ = fs::remove_dir_all(&extract_dir);
                return None;
            }
            println!(
                "cargo:warning=llama.cpp 预编译库就绪：{}",
                extract_dir.display()
            );
            Some(extract_dir)
        }
        Ok(()) => {
            println!("cargo:warning=预编译归档已解压但未找到库文件，回落到源码构建");
            let _ = fs::remove_dir_all(&extract_dir);
            None
        }
        Err(err) => {
            println!("cargo:warning=预编译库下载失败（{err}），该资产不可用");
            let _ = fs::remove_dir_all(&extract_dir);
            None
        }
    }
}

/// 按“前缀 + `.tar.gz` 后缀”从 Release 资产清单里挑与当前配置匹配的归档。
fn select_release_asset<'a>(
    assets: &'a [ReleaseAsset],
    os: &str,
    target: &str,
    backend: &str,
    crt: Option<&str>,
) -> Option<&'a ReleaseAsset> {
    let prefix = match crt {
        Some(crt) => format!("rulama-prebuilt-{os}-{target}-{backend}-{crt}-static-"),
        None => format!("rulama-prebuilt-{os}-{target}-{backend}-static-"),
    };
    assets
        .iter()
        .find(|a| a.name.starts_with(&prefix) && a.name.ends_with(".tar.gz"))
}

/// 正在构建的 crate 版本（`CARGO_PKG_VERSION`，cargo 给 build script 注入）。
fn pkg_version() -> String {
    env::var("CARGO_PKG_VERSION").unwrap_or_default()
}

/// 用户是否显式覆盖了寻址三要素（TAG / REPO / URL）中的任一。
fn is_explicit_request() -> bool {
    env::var("RULAMA_PREBUILT_TAG").is_ok()
        || env::var("RULAMA_PREBUILT_REPO").is_ok()
        || env::var("RULAMA_PREBUILT_URL").is_ok()
}

/// Release 资产清单 API 的地址模板（含 `{repo}` / `{tag}` 占位符）。
fn release_api_url(repo: &str, tag: &str) -> String {
    env::var("RULAMA_PREBUILT_API")
        .map(|t| t.replace("{repo}", repo).replace("{tag}", tag))
        .unwrap_or_else(|_| format!("https://api.github.com/repos/{repo}/releases/tags/{tag}"))
}

/// GitHub API 认证 token（`GITHUB_TOKEN` 优先，其次 `GH_TOKEN`）。永不打印到日志。
fn github_token() -> Option<String> {
    env::var("GITHUB_TOKEN")
        .or_else(|_| env::var("GH_TOKEN"))
        .ok()
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty())
}

/// 拉取指定 Release 的资产清单（name + browser_download_url）。
fn list_release_assets(repo: &str, tag: &str) -> Result<Vec<ReleaseAsset>, String> {
    let url = release_api_url(repo, tag);
    let text = api_get_with_retry(&url)?;
    let json: Value =
        serde_json::from_str(&text).map_err(|e| format!("Release 清单解析失败：{e}"))?;
    let assets = json
        .get("assets")
        .and_then(|v| v.as_array())
        .ok_or_else(|| "Release 清单无 assets 字段".to_string())?;
    let mut out = Vec::new();
    for a in assets {
        let (Some(name), Some(dl)) = (
            a.get("name").and_then(|v| v.as_str()),
            a.get("browser_download_url").and_then(|v| v.as_str()),
        ) else {
            continue;
        };
        out.push(ReleaseAsset {
            name: name.to_string(),
            url: dl.to_string(),
        });
    }
    if out.is_empty() {
        return Err(format!("Release {tag} 下无可用资产"));
    }
    Ok(out)
}

fn api_get_with_retry(url: &str) -> Result<String, String> {
    const MAX_ATTEMPTS: usize = 3;
    let mut last_err = format!("请求 {url} 失败");
    for attempt in 1..=MAX_ATTEMPTS {
        match api_get(url) {
            Ok(text) => return Ok(text),
            Err(err) => {
                if is_non_retryable(&err) {
                    return Err(err);
                }
                println!("cargo:warning=Release 清单第 {attempt}/{MAX_ATTEMPTS} 次获取失败：{err}");
                last_err = err;
                std::thread::sleep(std::time::Duration::from_secs(attempt as u64));
            }
        }
    }
    Err(last_err)
}

fn api_get(url: &str) -> Result<String, String> {
    let mut req = ureq::get(url)
        .timeout(std::time::Duration::from_secs(30))
        .set("Accept", "application/vnd.github+json")
        .set(
            "User-Agent",
            &format!("rulama-sys-prebuilt/{}", pkg_version()),
        )
        .set("X-GitHub-Api-Version", "2022-11-28");
    if let Some(token) = github_token() {
        req = req.set("Authorization", &format!("Bearer {token}"));
    }
    let response = match req.call() {
        Ok(resp) => resp,
        Err(ureq::Error::Status(404, _)) => {
            return Err(format!("Release 不存在（HTTP 404）：{url} [non-retryable]"));
        }
        Err(ureq::Error::Status(403, _)) => {
            return Err(format!(
                "Release 查询被拒（HTTP 403，可能是 API 限流）：{url} [non-retryable]，\
                 可设置 GITHUB_TOKEN 后重试"
            ));
        }
        Err(ureq::Error::Status(code, _)) if (400..500).contains(&code) && code != 429 => {
            return Err(format!("Release 查询 HTTP {code}：{url} [non-retryable]"));
        }
        Err(e) => return Err(format!("Release 查询 {url}：{e}")),
    };
    if !(200..300).contains(&response.status()) {
        return Err(format!("Release 查询 HTTP {}：{url}", response.status()));
    }
    response
        .into_string()
        .map_err(|e| format!("Release 响应读取失败：{e}"))
}

fn is_disabled() -> bool {
    matches!(
        env::var("RULAMA_PREBUILT_OFF")
            .unwrap_or_default()
            .to_ascii_lowercase()
            .as_str(),
        "1" | "true" | "yes" | "on"
    )
}

fn release_tag() -> String {
    env::var("RULAMA_PREBUILT_TAG").unwrap_or_else(|_| {
        format!(
            "v{}",
            env::var("CARGO_PKG_VERSION").unwrap_or_else(|_| "0.1.0".into())
        )
    })
}

fn github_repo() -> String {
    env::var("RULAMA_PREBUILT_REPO").unwrap_or_else(|_| DEFAULT_REPO.to_string())
}

/// 计算资产下载地址（`RULAMA_PREBUILT_URL` 模板优先，默认走 GitHub Releases）。
fn download_url(tag: &str, asset: &str) -> String {
    if let Ok(template) = env::var("RULAMA_PREBUILT_URL") {
        if !template.contains("{tag}") && !template.contains("{asset}") {
            println!(
                "cargo:warning=RULAMA_PREBUILT_URL 不含 {{tag}}/{{asset}} 占位符，\
                 tag={tag} asset={asset} 均被忽略，共用固定地址"
            );
        }
        return template.replace("{tag}", tag).replace("{asset}", asset);
    }
    format!(
        "https://github.com/{}/releases/download/{}/{}",
        github_repo(),
        tag,
        asset
    )
}

fn cache_root() -> Option<PathBuf> {
    let out_dir = env::var("OUT_DIR").ok()?;
    let profile = env::var("PROFILE").ok()?;
    let mut target_dir = None;
    let mut sub_path = Path::new(&out_dir);
    while let Some(parent) = sub_path.parent() {
        if parent.ends_with(&profile) {
            target_dir = Some(parent);
            break;
        }
        sub_path = parent;
    }
    Some(target_dir?.join("rulama-prebuilt-cache"))
}

fn platform_os(target: &str) -> Option<&'static str> {
    if target.contains("linux") {
        Some("linux")
    } else if target.contains("windows") {
        Some("windows")
    } else if target.contains("apple") {
        Some("macos")
    } else {
        None
    }
}

/// 把启用的计算后端 feature 映射为 CI 资产名里的 backend 后缀。
///
/// 口径与 build.rs 的 `metal_on` 一致：显式 `metal` feature，或 Apple
/// target（macOS 默认即 Metal 构建，CI 也只发布 macos-metal 资产）。
fn backend_suffix(target: &str) -> Option<String> {
    if cfg!(feature = "cuda") || cfg!(feature = "hip") {
        // 尚无这些后端的预编译资产（仍需本地 SDK 链接，收益有限）。
        return None;
    }
    if cfg!(feature = "metal") || target.contains("apple") {
        return Some("metal".to_string());
    }
    if cfg!(feature = "vulkan") {
        return Some("vulkan".to_string());
    }
    Some("cpu".to_string())
}

/// MSVC 目标的 CRT 变体后缀：`mt`（静态 CRT）/ `md`（动态 CRT，默认）。
fn crt_suffix(target: &str) -> Option<String> {
    if !target.contains("windows") {
        return None;
    }
    let static_crt = env::var("CARGO_CFG_TARGET_FEATURE")
        .map(|f| f.split(',').any(|s| s.trim() == "crt-static"))
        .unwrap_or(false);
    Some(if static_crt {
        "mt".to_string()
    } else {
        "md".to_string()
    })
}

/// 校验归档内的 `metadata.json.llama_commit` 与本地 submodule HEAD 一致。
/// fail-closed：任一侧 commit 取不到、无 metadata、读失败或解析失败都返回 false。
fn identity_matches(root: &Path, target: &str) -> bool {
    let local_commit = local_llama_commit();
    let metadata_path = root.join("metadata.json");
    if local_commit.is_none() || !metadata_path.is_file() {
        return false;
    }
    let Ok(text) = fs::read_to_string(&metadata_path) else {
        return false;
    };
    let Ok(json) = serde_json::from_str::<Value>(&text) else {
        return false;
    };
    if !metadata_commit_ok(&json, local_commit.as_deref().unwrap_or("")) {
        return false;
    }
    msvc_identity_ok(&json, target, local_msvc_ver())
}

/// 归档 `metadata.llama_commit` 的前 12 位须等于本地 submodule commit（fail-closed）。
///
/// metadata.json 可能记录完整 40 位 SHA（CI 写 `git rev-parse HEAD`），也可能记录
/// 资产名里使用的 12 位短 SHA；两种形式统一按前 12 位比较。
fn metadata_commit_ok(json: &Value, local_commit: &str) -> bool {
    let Some(recorded) = json.get("llama_commit").and_then(|v| v.as_str()) else {
        return false;
    };
    short_commit(recorded).eq_ignore_ascii_case(short_commit(local_commit))
}

/// 取 commit SHA 的前 12 位（不足 12 位则原样返回）。
fn short_commit(s: &str) -> &str {
    s.get(..12).unwrap_or(s)
}

/// registry 场景的身份校验：无本地 submodule 可比对，改以“版本锚定”判定。
fn identity_matches_registry(root: &Path, target: &str, explicit: bool) -> bool {
    let metadata_path = root.join("metadata.json");
    if !metadata_path.is_file() {
        return false;
    }
    let Ok(text) = fs::read_to_string(&metadata_path) else {
        return false;
    };
    let Ok(json) = serde_json::from_str::<Value>(&text) else {
        return false;
    };
    if !registry_version_ok(&json, &pkg_version(), explicit) {
        return false;
    }
    msvc_identity_ok(&json, target, local_msvc_ver())
}

/// registry 版本锚定判定：`crate_version` 须等于当前构建的 crate 版本。
fn registry_version_ok(json: &Value, pkg_version: &str, explicit: bool) -> bool {
    match json.get("crate_version").and_then(|v| v.as_str()) {
        Some(recorded) => {
            if recorded != pkg_version {
                println!(
                    "cargo:warning=预编译归档的 crate_version={recorded} 与当前 crate 版本 \
                     {pkg_version} 不符，回落到源码构建"
                );
                return false;
            }
            true
        }
        None => {
            if explicit {
                println!(
                    "cargo:warning=预编译归档无 crate_version 记录，且下载地址被显式覆盖 \
                     （TAG / REPO / URL）：按用户指定放行（ABI 风险自担），请核对版本一致"
                );
            } else {
                println!(
                    "cargo:warning=预编译归档无 crate_version 记录（老资产）：信任官方 Release \
                     {} 的同版本资产并放行",
                    release_tag()
                );
            }
            true
        }
    }
}

/// MSVC 静态库与工具集版本强绑定：生产者 `_MSC_VER` 高于本地时回落源码构建。
fn msvc_identity_ok(json: &Value, target: &str, local_msvc: Option<i64>) -> bool {
    if !target.contains("windows") {
        return true;
    }
    if let Some(recorded_msvc) = json.get("msvc_ver").and_then(Value::as_i64)
        && recorded_msvc > 0
        && let Some(local) = local_msvc
        && local < recorded_msvc
    {
        println!(
            "cargo:warning=预编译归档由 MSVC {} 构建，本地为 MSVC {}（偏低），\
             可能导致链接失败，回落到源码构建",
            recorded_msvc, local
        );
        return false;
    }
    true
}

/// 探测本地 MSVC 编译器版本（`_MSC_VER`，如 14.44 → 1944）。
fn local_msvc_ver() -> Option<i64> {
    if std::env::consts::OS != "windows" {
        return None;
    }
    let cc = cc::Build::new();
    let compiler = cc.try_get_compiler().ok()?;
    if !compiler.is_like_msvc() {
        return None;
    }
    let cl = compiler.path();
    let banner = std::process::Command::new(cl).arg("/Bv").output().ok()?;
    let text = String::from_utf8_lossy(&banner.stdout);
    let text = format!("{}{}", text, String::from_utf8_lossy(&banner.stderr));
    let nums: Vec<i64> = text
        .split(|c: char| !c.is_ascii_digit())
        .filter_map(|tok| tok.parse().ok())
        .collect();
    for w in nums.windows(2) {
        if w[0] == 19 && (40..=99).contains(&w[1]) {
            return Some(1900 + w[1]);
        }
    }
    None
}

/// 运行 git 并取 stdout（trim）。失败返回 None。
fn git_capture(args: &[&str], dir: &Path) -> Option<String> {
    let out = std::process::Command::new("git")
        .args(args)
        .current_dir(dir)
        .output()
        .ok()?;
    if !out.status.success() {
        return None;
    }
    let s = String::from_utf8(out.stdout).ok()?;
    Some(s.trim().to_string())
}

/// 读取本地 llama.cpp submodule 的“权威 commit”，用于预编译资产精确寻址。
///
/// 要求：父仓库 gitlink 与子模块工作树 HEAD 一致，且工作树干净；任一不满足
/// 返回 None，迫使消费端回落源码构建。
fn local_llama_commit() -> Option<String> {
    let manifest_dir_str = env::var("CARGO_MANIFEST_DIR").ok()?;
    let manifest_dir = Path::new(&manifest_dir_str);
    let sub = manifest_dir.join("llama.cpp");
    if !sub.join("CMakeLists.txt").exists() {
        return None;
    }
    let gitlink_line = git_capture(&["ls-tree", "HEAD", "llama.cpp"], manifest_dir)?;
    let gitlink = gitlink_line.split_whitespace().nth(2)?.to_string();
    if gitlink.len() != 40 {
        return None;
    }
    let wt = git_capture(&["-C", sub.to_str()?, "rev-parse", "HEAD"], manifest_dir)?;
    if wt != gitlink {
        return None;
    }
    let dirty = git_capture(
        &["-C", sub.to_str()?, "status", "--porcelain"],
        manifest_dir,
    );
    if dirty.map(|s| !s.is_empty()).unwrap_or(true) {
        return None;
    }
    Some(gitlink.get(..12).unwrap_or(&gitlink).to_string())
}

fn is_valid_prebuilt_root(root: &Path) -> bool {
    if !root.is_dir() {
        return false;
    }
    for dir in [
        root.to_path_buf(),
        root.join("lib"),
        root.join("lib64"),
        root.join("bin"),
    ] {
        if !dir.is_dir() {
            continue;
        }
        let Ok(entries) = fs::read_dir(&dir) else {
            continue;
        };
        for entry in entries.flatten() {
            let Ok(file_type) = entry.file_type() else {
                continue;
            };
            if !file_type.is_file() && !file_type.is_symlink() {
                continue;
            }
            let name = entry.file_name();
            let Some(name) = name.to_str() else {
                continue;
            };
            if is_llama_lib_name(name) {
                return true;
            }
        }
    }
    false
}

fn is_llama_lib_name(name: &str) -> bool {
    let base = name
        .strip_prefix("lib")
        .unwrap_or(name)
        .split('.')
        .next()
        .unwrap_or(name);
    let base = base.strip_suffix("-static").unwrap_or(base);
    matches!(
        base,
        "llama"
            | "ggml"
            | "ggml-base"
            | "ggml-cpu"
            | "ggml-vulkan"
            | "ggml-cuda"
            | "ggml-hip"
            | "ggml-metal"
            | "ggml-blas"
            | "ggml-vulkan-shaderc-combined"
    )
}

fn download_and_extract(url: &str, extract_dir: &Path) -> Result<(), String> {
    if extract_dir.exists() {
        fs::remove_dir_all(extract_dir).map_err(|e| e.to_string())?;
    }
    fs::create_dir_all(extract_dir).map_err(|e| e.to_string())?;

    let archive_path = extract_dir.with_extension("tar.gz");
    download_file(url, &archive_path)?;

    let file = File::open(&archive_path).map_err(|e| e.to_string())?;
    let reader = BufReader::new(file);
    let decoder = flate2::read::GzDecoder::new(reader);
    let mut archive = tar::Archive::new(decoder);
    archive.unpack(extract_dir).map_err(|e| e.to_string())?;
    let _ = fs::remove_file(&archive_path);
    Ok(())
}

fn download_file(url: &str, dest: &Path) -> Result<(), String> {
    if let Some(parent) = dest.parent() {
        fs::create_dir_all(parent).map_err(|e| e.to_string())?;
    }
    if let Some(local) = url.strip_prefix("file://") {
        // 本地归档：直接复制，绕开网络。Windows 下 file:///C:/... 会剩前导 `/`。
        let src = match local.strip_prefix('/') {
            Some(stripped) => {
                let mut c = stripped.chars();
                if matches!(c.next(), Some(d) if d.is_ascii_alphabetic()) && c.next() == Some(':') {
                    PathBuf::from(stripped)
                } else {
                    PathBuf::from(local)
                }
            }
            None => PathBuf::from(local),
        };
        if !src.is_file() {
            return Err(format!("本地归档不存在：{}", src.display()));
        }
        fs::copy(&src, dest).map_err(|e| e.to_string())?;
        return Ok(());
    }
    let partial = dest.with_extension("partial");
    download_with_retry(url, &partial)?;
    fs::rename(&partial, dest).map_err(|e| e.to_string())?;
    Ok(())
}

/// 下载到临时文件；网络抖动时重试若干次，全部失败返回最后一次错误。
fn download_with_retry(url: &str, partial: &Path) -> Result<(), String> {
    const MAX_ATTEMPTS: usize = 3;
    let mut last_err = format!("下载 {url} 失败");
    for attempt in 1..=MAX_ATTEMPTS {
        match try_download(url, partial) {
            Ok(()) => return Ok(()),
            Err(err) => {
                if is_non_retryable(&err) {
                    println!("cargo:warning=预编译下载失败（{err}）");
                    return Err(err);
                }
                println!("cargo:warning=预编译下载第 {attempt}/{MAX_ATTEMPTS} 次失败：{err}");
                last_err = err;
                std::thread::sleep(std::time::Duration::from_secs(attempt as u64));
            }
        }
    }
    Err(last_err)
}

/// 判断下载错误是否不可重试：HTTP 4xx（除 429 限流外）为确定性失败。
fn is_non_retryable(err: &str) -> bool {
    if err.contains("[non-retryable]") {
        return true;
    }
    if let Some(pos) = err.rfind("status code ")
        && let Some(code) = err[pos + "status code ".len()..].split_whitespace().next()
        && let Ok(n) = code.parse::<u16>()
    {
        return (400..500).contains(&n) && n != 429;
    }
    false
}

fn try_download(url: &str, partial: &Path) -> Result<(), String> {
    let result = ureq::get(url)
        .timeout(std::time::Duration::from_secs(60))
        .call();
    let response = match result {
        Ok(resp) => resp,
        Err(ureq::Error::Status(code, _)) if (400..500).contains(&code) && code != 429 => {
            return Err(format!("HTTP {code} for {url} [non-retryable]"));
        }
        Err(e) => return Err(format!("HTTP GET {url}: {e}")),
    };
    if !(200..300).contains(&response.status()) {
        return Err(format!("HTTP {} for {url}", response.status()));
    }
    let mut reader = response.into_reader();
    let mut file = File::create(partial).map_err(|e| e.to_string())?;
    copy(&mut reader, &mut file).map_err(|e| e.to_string())?;
    Ok(())
}
