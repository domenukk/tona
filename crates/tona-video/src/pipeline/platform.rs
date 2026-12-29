//! Platform-specific GPU initialization helpers (Linux Lavapipe ICD, Windows SDK DXC
//! runtime discovery, and Windows 8 MiB GPU-compiler stack isolation).

#[cfg(any(target_os = "windows", test))]
use std::{ffi::OsStr, path::PathBuf};
use std::{path::Path, sync::OnceLock};

#[cfg(target_os = "windows")]
use gpu_compute::DeviceError;

use super::VideoError;

const LVP_ICD_PATH_DEBIAN: &str = "/usr/share/vulkan/icd.d/lvp_icd.x86_64-linux-gnu.json";
const LVP_ICD_PATH_GENERIC: &str = "/usr/share/vulkan/icd.d/lvp_icd.json";
const ENV_VIDEO_TRACE_STAGES: &str = "TONA_VIDEO_TRACE_STAGES";

#[cfg(any(target_os = "windows", test))]
const DXCOMPILER_DLL: &str = "dxcompiler.dll";
#[cfg(any(target_os = "windows", test))]
const DXIL_DLL: &str = "dxil.dll";
#[cfg(target_os = "windows")]
const ENV_WINDOWS_DXC_DIR: &str = "TONA_WINDOWS_DXC_DIR";
#[cfg(target_os = "windows")]
const WINDOWS_GPU_COMPILER_STACK_BYTES: usize = 8 * 1024 * 1024;

static VULKAN_ICD_INIT: OnceLock<()> = OnceLock::new();
#[cfg(target_os = "windows")]
static WINDOWS_DXC_INIT: OnceLock<()> = OnceLock::new();

/// Outcome of probing for `dxcompiler.dll` + `dxil.dll` on Windows.
#[cfg(any(target_os = "windows", test))]
#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) enum DxcDiscovery {
    /// Both DLLs are already alongside the executable or on `PATH`.
    AlreadyAvailable,
    /// Both DLLs were discovered in an installed Windows SDK or configured override directory.
    FoundSdkDir(PathBuf),
    /// Neither the app directory, `PATH`, nor Windows Kits contained both DLLs.
    NotFound,
}

/// Logs an optional diagnostic stage marker when `TONA_VIDEO_TRACE_STAGES` is set.
pub(super) fn trace_video_stage(msg: &str) {
    if std::env::var_os(ENV_VIDEO_TRACE_STAGES).is_some() {
        eprintln!("[tona-video] {msg}");
    }
}

/// Executes GPU device initialization or shader compilation on an 8 MiB stack on Windows so
/// `naga` + DX12 shader compilation never overflows the 1 MiB default main-thread stack of
/// Windows host processes (including Flutter apps and `flutter_tester.exe` over `dart:ffi`).
pub(super) fn run_on_gpu_compiler_stack<T, F>(f: F) -> Result<T, VideoError>
where
    T: Send + 'static,
    F: FnOnce() -> Result<T, VideoError> + Send + 'static,
{
    #[cfg(target_os = "windows")]
    {
        let handle = std::thread::Builder::new()
            .name(String::from("tona-video-gpu-init"))
            .stack_size(WINDOWS_GPU_COMPILER_STACK_BYTES)
            .spawn(f)
            .map_err(|err| {
                VideoError::Device(DeviceError::Backend {
                    message: format!("failed to spawn GPU shader compiler thread: {err}"),
                })
            })?;
        handle.join().map_err(|panic_payload| {
            let detail = if let Some(s) = panic_payload.downcast_ref::<&str>() {
                (*s).to_owned()
            } else if let Some(s) = panic_payload.downcast_ref::<String>() {
                s.clone()
            } else {
                String::from("unknown panic payload")
            };
            VideoError::Device(DeviceError::Backend {
                message: format!("GPU shader compiler thread panicked: {detail}"),
            })
        })?
    }
    #[cfg(not(target_os = "windows"))]
    {
        f()
    }
}

/// Ensures a headless Mesa Lavapipe Vulkan ICD is visible on Linux runners when no explicit
/// Vulkan ICD override has been configured.
pub(super) fn ensure_headless_vulkan_icd() {
    VULKAN_ICD_INIT.get_or_init(|| {
        if std::env::var_os("VK_DRIVER_FILES").is_none()
            && std::env::var_os("VK_ICD_FILENAMES").is_none()
        {
            for candidate in [LVP_ICD_PATH_DEBIAN, LVP_ICD_PATH_GENERIC] {
                if Path::new(candidate).exists() {
                    // SAFETY: Called once via OnceLock prior to Vulkan/wgpu loader initialization.
                    unsafe {
                        std::env::set_var("VK_DRIVER_FILES", candidate);
                    }
                    break;
                }
            }
        }
    });
}

#[cfg(any(target_os = "windows", test))]
fn dir_has_dxc_dlls(dir: &Path) -> bool {
    dir.join(DXCOMPILER_DLL).is_file() && dir.join(DXIL_DLL).is_file()
}

#[cfg(any(target_os = "windows", test))]
fn parse_sdk_version_key(name: &OsStr) -> Option<Vec<u64>> {
    let text = name.to_str()?;
    let mut parts = Vec::new();
    for segment in text.split('.') {
        if segment.is_empty() {
            return None;
        }
        let num = match segment.parse::<u64>() {
            Ok(val) => val,
            Err(err) => {
                audio_engine::logging::trace!(
                    "Ignoring non-numeric Windows SDK version segment {segment:?}: {err}"
                );
                return None;
            }
        };
        parts.push(num);
    }
    if parts.is_empty() { None } else { Some(parts) }
}

/// Probes `explicit_dir`, `exe_dir`, `path_var`, and installed Windows Kits `bin` roots for a
/// directory containing both `dxcompiler.dll` and `dxil.dll`.
#[cfg(any(target_os = "windows", test))]
pub(super) fn discover_windows_dxc_dir(
    explicit_dir: Option<&Path>,
    exe_dir: Option<&Path>,
    path_var: Option<&OsStr>,
    kits_bin_roots: &[PathBuf],
    arch_subdir: &str,
) -> DxcDiscovery {
    if let Some(dir) = explicit_dir
        && dir_has_dxc_dlls(dir)
    {
        return DxcDiscovery::FoundSdkDir(dir.to_path_buf());
    }
    if let Some(dir) = exe_dir
        && dir_has_dxc_dlls(dir)
    {
        return DxcDiscovery::AlreadyAvailable;
    }
    if let Some(raw_path) = path_var {
        for entry in std::env::split_paths(raw_path) {
            if dir_has_dxc_dlls(&entry) {
                return DxcDiscovery::AlreadyAvailable;
            }
        }
    }

    let mut versioned_candidates: Vec<(Vec<u64>, PathBuf)> = Vec::new();
    let mut unversioned_candidates: Vec<PathBuf> = Vec::new();
    for root in kits_bin_roots {
        let entries = match std::fs::read_dir(root) {
            Ok(entries) => entries,
            Err(err) => {
                audio_engine::logging::debug!(
                    "Skipping Windows Kits DXC scan at {}: {err}",
                    root.display()
                );
                continue;
            }
        };
        for entry_res in entries {
            let entry = match entry_res {
                Ok(e) => e,
                Err(err) => {
                    audio_engine::logging::debug!(
                        "Failed reading Windows Kits directory entry under {}: {err}",
                        root.display()
                    );
                    continue;
                }
            };
            let path = entry.path();
            if !path.is_dir() {
                continue;
            }
            if let Some(ver_key) = parse_sdk_version_key(&entry.file_name()) {
                let arch_dir = path.join(arch_subdir);
                if dir_has_dxc_dlls(&arch_dir) {
                    versioned_candidates.push((ver_key, arch_dir));
                }
            }
        }
        let direct_arch = root.join(arch_subdir);
        if dir_has_dxc_dlls(&direct_arch) {
            unversioned_candidates.push(direct_arch);
        }
    }

    versioned_candidates.sort_by(|(a_ver, a_path), (b_ver, b_path)| {
        b_ver.cmp(a_ver).then_with(|| a_path.cmp(b_path))
    });
    if let Some((_, best_dir)) = versioned_candidates.into_iter().next() {
        return DxcDiscovery::FoundSdkDir(best_dir);
    }
    if let Some(fallback_dir) = unversioned_candidates.into_iter().next() {
        return DxcDiscovery::FoundSdkDir(fallback_dir);
    }
    DxcDiscovery::NotFound
}

#[cfg(target_os = "windows")]
const fn windows_dxc_arch_subdir() -> &'static str {
    if cfg!(target_arch = "aarch64") {
        "arm64"
    } else if cfg!(target_arch = "x86") {
        "x86"
    } else {
        "x64"
    }
}

/// Ensures Windows `wgpu` DX12 can load `dxcompiler.dll` + `dxil.dll` via `Dx12Compiler::Auto`,
/// preventing fallback to legacy FXC (`d3dcompiler_47.dll`), which crashes with `0xc0000005` on
/// large raymarching compute shaders on Windows WARP and headless DX12 setups.
///
/// Bundled Windows desktop builds ship `dxcompiler.dll` + `dxil.dll` next to the executable
/// (resolved immediately without mutating `PATH`). Standalone CLI/test runs automatically
/// discover an installed Windows Kits 10 SDK directory and prepend it to `PATH` once per process.
#[cfg(target_os = "windows")]
pub(super) fn ensure_windows_dxc_available() {
    WINDOWS_DXC_INIT.get_or_init(|| {
        let explicit_dir = std::env::var_os(ENV_WINDOWS_DXC_DIR)
            .filter(|v| !v.is_empty())
            .map(PathBuf::from);
        let exe_dir = match std::env::current_exe() {
            Ok(exe_path) => exe_path.parent().map(Path::to_path_buf),
            Err(err) => {
                audio_engine::logging::debug!("Could not resolve current_exe for DXC probe: {err}");
                None
            }
        };
        let path_var = std::env::var_os("PATH");

        let mut kits_roots: Vec<PathBuf> = Vec::new();
        for env_key in ["ProgramFiles(x86)", "ProgramFiles"] {
            if let Some(root) = std::env::var_os(env_key).filter(|v| !v.is_empty()) {
                kits_roots.push(PathBuf::from(root).join("Windows Kits").join("10").join("bin"));
            }
        }
        let default_kits = PathBuf::from(r"C:\Program Files (x86)\Windows Kits\10\bin");
        if !kits_roots.iter().any(|p| p == &default_kits) {
            kits_roots.push(default_kits);
        }

        match discover_windows_dxc_dir(
            explicit_dir.as_deref(),
            exe_dir.as_deref(),
            path_var.as_deref(),
            &kits_roots,
            windows_dxc_arch_subdir(),
        ) {
            DxcDiscovery::AlreadyAvailable => {
                trace_video_stage("windows DXC already available next to exe or on PATH");
            }
            DxcDiscovery::FoundSdkDir(sdk_dir) => {
                let mut entries: Vec<PathBuf> = Vec::new();
                entries.push(sdk_dir.clone());
                if let Some(existing) = path_var.as_deref() {
                    entries.extend(std::env::split_paths(existing));
                }
                match std::env::join_paths(&entries) {
                    Ok(updated_path) => {
                        trace_video_stage(&format!(
                            "windows DXC discovered at {}; prepended to PATH",
                            sdk_dir.display()
                        ));
                        // SAFETY: Executed once via OnceLock prior to wgpu::Instance initialization.
                        unsafe {
                            std::env::set_var("PATH", updated_path);
                        }
                    }
                    Err(err) => {
                        audio_engine::logging::warn!(
                            "Failed joining PATH with Windows DXC directory {}: {err}",
                            sdk_dir.display()
                        );
                    }
                }
            }
            DxcDiscovery::NotFound => {
                audio_engine::logging::warn!(
                    "dxcompiler.dll and dxil.dll were not found alongside the executable, on PATH, or in Windows Kits; DX12 may fall back to legacy FXC"
                );
            }
        }
    });
}

#[cfg(not(target_os = "windows"))]
pub(super) const fn ensure_windows_dxc_available() {}

#[cfg(test)]
mod tests {
    use std::fs;

    use super::*;

    fn make_temp_dir(label: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!(
            "tona_video_platform_{label}_{}_{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map_or(0, |d| d.as_nanos())
        ));
        fs::create_dir_all(&dir).expect("create temp test dir");
        dir
    }

    fn touch_dxc_pair(dir: &Path) {
        fs::create_dir_all(dir).expect("create dxc dir");
        fs::write(dir.join(DXCOMPILER_DLL), b"stub-dxc").expect("write dxcompiler.dll");
        fs::write(dir.join(DXIL_DLL), b"stub-dxil").expect("write dxil.dll");
    }

    #[test]
    fn selects_highest_numeric_windows_sdk_version_with_both_dlls() {
        let root = make_temp_dir("sdk_ver");
        let older = root.join("10.0.19041.0").join("x64");
        let lex_higher_but_older = root.join("10.0.9999.0").join("x64");
        let newest = root.join("10.0.26100.0").join("x64");
        let incomplete_newer = root.join("10.0.30000.0").join("x64");

        touch_dxc_pair(&older);
        touch_dxc_pair(&lex_higher_but_older);
        touch_dxc_pair(&newest);
        fs::create_dir_all(&incomplete_newer).expect("create incomplete dir");
        fs::write(incomplete_newer.join(DXCOMPILER_DLL), b"only-dxcompiler")
            .expect("write partial dxcompiler");

        let found = discover_windows_dxc_dir(None, None, None, std::slice::from_ref(&root), "x64");
        assert_eq!(found, DxcDiscovery::FoundSdkDir(newest));

        fs::remove_dir_all(&root).expect("cleanup temp dir");
    }

    #[test]
    fn returns_already_available_when_bundled_next_to_exe_or_on_path() {
        let root = make_temp_dir("bundled");
        let exe_dir = root.join("app");
        let sdk_root = root.join("kits");
        touch_dxc_pair(&exe_dir);
        touch_dxc_pair(&sdk_root.join("10.0.26100.0").join("x64"));

        let bundled = discover_windows_dxc_dir(
            None,
            Some(&exe_dir),
            None,
            std::slice::from_ref(&sdk_root),
            "x64",
        );
        assert_eq!(bundled, DxcDiscovery::AlreadyAvailable);

        let path_joined = std::env::join_paths([exe_dir.as_path()]).expect("join PATH");
        let on_path = discover_windows_dxc_dir(
            None,
            None,
            Some(path_joined.as_os_str()),
            &[sdk_root],
            "x64",
        );
        assert_eq!(on_path, DxcDiscovery::AlreadyAvailable);

        fs::remove_dir_all(&root).expect("cleanup temp dir");
    }

    #[test]
    fn prefers_explicit_override_and_reports_not_found_when_absent() {
        let root = make_temp_dir("override");
        let custom_dir = root.join("custom_dxc");
        let empty_root = root.join("empty_kits");
        fs::create_dir_all(&empty_root).expect("create empty kits dir");

        let missing =
            discover_windows_dxc_dir(None, None, None, std::slice::from_ref(&empty_root), "x64");
        assert_eq!(missing, DxcDiscovery::NotFound);

        touch_dxc_pair(&custom_dir);
        let explicit =
            discover_windows_dxc_dir(Some(&custom_dir), None, None, &[empty_root], "x64");
        assert_eq!(explicit, DxcDiscovery::FoundSdkDir(custom_dir));

        fs::remove_dir_all(&root).expect("cleanup temp dir");
    }
}
