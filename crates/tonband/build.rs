/// `--cfg` name set for hard-float ARMv8-M Mainline / ARMv8.1-M targets (Cortex-M33/M35P/M55/M85),
/// whose `FPv5` FPU has `vmaxnm.f32`/`vminnm.f32` (`FPv4` Cortex-M4F targets do not).
const FPV5_CFG: &str = "tonband_fpv5";
/// Target-triple prefixes of the ARMv8-M Mainline / ARMv8.1-M Mainline architectures.
const FPV5_TARGET_PREFIXES: [&str; 2] = ["thumbv8m.main-", "thumbv8.1m.main-"];
/// Target-triple suffix of the hard-float ABI (FPU present).
const HARD_FLOAT_TARGET_SUFFIX: &str = "eabihf";
/// `--cfg` name set when the compiler has the `#[optimize]` attribute (stable since Rust 1.101):
/// size-optimized MCU builds (`opt-level = "z"`) compile their hot DSP loops for speed with it.
const OPTIMIZE_ATTR_CFG: &str = "tonband_optimize_attr";
/// First stable Rust 1.x minor release with the `#[optimize]` attribute.
const OPTIMIZE_ATTR_STABLE_MINOR: u32 = 101;

/// Whether `$RUSTC` is a 1.x release that has the `#[optimize]` attribute (a pre-release of the
/// stabilizing version counts only from the next one, as it may predate the stabilization).
fn rustc_has_optimize_attr() -> bool {
    let Some(rustc) = std::env::var_os("RUSTC") else {
        return false;
    };
    let Ok(out) = std::process::Command::new(rustc).arg("--version").output() else {
        return false;
    };
    let Ok(version) = String::from_utf8(out.stdout) else {
        return false;
    };
    // "rustc 1.101.0 (4fe83d837 2026-12-22)" or "rustc 1.102.0-nightly (...)"
    let Some(number) = version.split_whitespace().nth(1) else {
        return false;
    };
    let pre_release = number.contains('-');
    let mut parts = number.split(['.', '-']);
    let (Some(Ok(1)), Some(Ok(minor))) = (
        parts.next().map(str::parse::<u32>),
        parts.next().map(str::parse::<u32>),
    ) else {
        return false;
    };
    minor > OPTIMIZE_ATTR_STABLE_MINOR || (minor == OPTIMIZE_ATTR_STABLE_MINOR && !pre_release)
}

fn main() {
    println!("cargo::rustc-check-cfg=cfg({FPV5_CFG})");
    println!("cargo::rustc-check-cfg=cfg({OPTIMIZE_ATTR_CFG})");
    if rustc_has_optimize_attr() {
        println!("cargo::rustc-cfg={OPTIMIZE_ATTR_CFG}");
    }
    if let Ok(target) = std::env::var("TARGET")
        && target.ends_with(HARD_FLOAT_TARGET_SUFFIX)
        && FPV5_TARGET_PREFIXES.iter().any(|prefix| target.starts_with(prefix))
    {
        println!("cargo::rustc-cfg={FPV5_CFG}");
    }

    #[cfg(feature = "cxx")]
    {
        let target_arch =
            std::env::var("CARGO_CFG_TARGET_ARCH").expect("CARGO_CFG_TARGET_ARCH set by Cargo");
        let target_os =
            std::env::var("CARGO_CFG_TARGET_OS").expect("CARGO_CFG_TARGET_OS set by Cargo");
        let has_all_modules = std::env::var_os("CARGO_FEATURE_ALL_MODULES").is_some();
        if target_arch != "wasm32" && target_os != "none" && has_all_modules {
            cxx_build::bridge("src/modules/ara.rs")
                .file("src/modules/ara_ffi.cc")
                .include("include")
                .flag_if_supported("-std=c++14")
                .compile("ara_host");

            println!("cargo:rerun-if-changed=src/modules/ara.rs");
            println!("cargo:rerun-if-changed=src/modules/ara_ffi.cc");
            println!("cargo:rerun-if-changed=include/ara/AraInterface.h");
        }
    }

    println!("cargo:rerun-if-changed=src/c_api.rs");
}
