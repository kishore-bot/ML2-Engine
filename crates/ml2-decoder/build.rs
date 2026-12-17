fn main() {
    println!("cargo:rustc-check-cfg=cfg(ml2_c_math)");
    #[cfg(feature = "native-math")]
    build_math();
}

#[cfg(feature = "native-math")]
fn build_math() {
    use std::env;
    let target = env::var("TARGET").unwrap();
    if env::var_os("CARGO_CFG_MIRI").is_some()
        || !matches!(
            target.as_str(),
            "aarch64-linux-android"
                | "aarch64-unknown-linux-musl"
                | "aarch64-unknown-linux-gnu"
                | "x86_64-unknown-linux-gnu"
        )
    {
        return;
    }
    let mut c = cc::Build::new();
    if target == "aarch64-linux-android" {
        let key = "CARGO_TARGET_AARCH64_LINUX_ANDROID_LINKER";
        println!("cargo:rerun-if-env-changed={key}");
        if let Some(linker) = env::var_os(key) {
            let clang = std::path::PathBuf::from(linker);
            c.archiver(clang.with_file_name("llvm-ar")).compiler(clang);
        }
    } else if target == "aarch64-unknown-linux-musl" && target != env::var("HOST").unwrap() {
        // The emulator build uses rust-lld without a musl C sysroot.
        c.compiler("clang")
            .archiver("llvm-ar")
            .flag("-ffreestanding")
            .flag("-nostdlibinc");
    }
    println!("cargo:rerun-if-changed=src/profiles/kernels.c");
    c.file("src/profiles/kernels.c")
        .flag("-std=c23")
        .flag("-fno-fast-math")
        .flag("-ffp-contract=off")
        .flag("-fno-math-errno")
        .compile("ml2_math");
    println!("cargo:rustc-cfg=ml2_c_math");
}
