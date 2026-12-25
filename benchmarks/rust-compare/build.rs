use std::fs;
use std::path::Path;
use std::process::Command;

fn extract_lock_version(lock: &str, crate_name: &str) -> Option<String> {
    let target = format!("name = \"{crate_name}\"");
    let mut in_pkg = false;
    for line in lock.lines() {
        let trimmed = line.trim();
        if trimmed == "[[package]]" {
            in_pkg = false;
        } else if trimmed == target {
            in_pkg = true;
        } else if in_pkg && let Some(rest) = trimmed.strip_prefix("version = \"") {
            return rest.strip_suffix('"').map(ToOwned::to_owned);
        }
    }
    None
}

fn main() {
    println!("cargo:rerun-if-changed=Cargo.lock");
    let lock_path = Path::new("Cargo.lock");
    let lock = fs::read_to_string(lock_path).unwrap_or_default();
    let fast_ver =
        extract_lock_version(&lock, "fast-bpe-rs").unwrap_or_else(|| "unknown".to_owned());
    let bpe_ver = extract_lock_version(&lock, "bpe").unwrap_or_else(|| "unknown".to_owned());
    let rustc_ver = Command::new(std::env::var("RUSTC").unwrap_or_else(|_| "rustc".to_owned()))
        .arg("--version")
        .output()
        .ok()
        .and_then(|o| String::from_utf8(o.stdout).ok())
        .map(|s| s.trim().to_owned())
        .unwrap_or_else(|| "unknown".to_owned());

    println!("cargo:rustc-env=BENCH_FAST_BPE_VERSION={fast_ver}");
    println!("cargo:rustc-env=BENCH_BPE_CRATE_VERSION={bpe_ver}");
    println!("cargo:rustc-env=BENCH_RUSTC_VERSION={rustc_ver}");
}
