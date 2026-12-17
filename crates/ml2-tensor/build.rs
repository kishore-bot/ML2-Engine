fn main() {
    println!("cargo:rustc-check-cfg=cfg(ml2_cpp_q6)");
    println!("cargo:rustc-check-cfg=cfg(ml2_cpp_q4)");
    #[cfg(any(feature = "native-q6", feature = "native-q4"))]
    build_projections();
}

#[cfg(any(feature = "native-q6", feature = "native-q4"))]
fn build_projections() {
    use std::env;
    let target = env::var("TARGET").unwrap();
    if env::var_os("CARGO_CFG_MIRI").is_some()
        || !matches!(
            target.as_str(),
            "aarch64-linux-android" | "aarch64-unknown-linux-musl"
        )
    {
        return;
    }
    let mut cpp = cc::Build::new();
    cpp.cpp(true).cpp_link_stdlib(None);
    if target == "aarch64-linux-android" {
        let key = "CARGO_TARGET_AARCH64_LINUX_ANDROID_LINKER";
        println!("cargo:rerun-if-env-changed={key}");
        if let Some(linker) = env::var_os(key) {
            let clang = std::path::PathBuf::from(linker);
            cpp.archiver(clang.with_file_name("llvm-ar"))
                .compiler(clang);
        }
    } else {
        cpp.compiler("clang++")
            .archiver("llvm-ar")
            .flag("-ffreestanding")
            .flag("-nostdlibinc");
    }
    for (kernel, enabled) in [
        ("q6", cfg!(feature = "native-q6")),
        ("q4", cfg!(feature = "native-q4")),
    ] {
        if enabled {
            let path = format!("src/quant/arm/{kernel}.cpp");
            println!("cargo:rerun-if-changed={path}");
            cpp.file(path);
            println!("cargo:rustc-cfg=ml2_cpp_{kernel}");
        }
    }
    cpp.flag("-std=c++26")
        .flag("-fno-exceptions")
        .flag("-fno-rtti")
        .flag("-fno-fast-math")
        .flag("-ffp-contract=off")
        .flag("-march=armv8-a+dotprod")
        .compile("ml2_projections");
}
