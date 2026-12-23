use std::{
    env,
    fs::{create_dir_all, read_dir, remove_dir_all},
    path::{Path, PathBuf},
};

use cmake::Config;

// Inspired by https://github.com/tazz4843/whisper-rs/blob/master/sys/build.rs

fn main() {
    // Link C++ standard library
    let target = env::var("TARGET").unwrap();
    if let Some(cpp_stdlib) = get_cpp_link_stdlib(&target) {
        println!("cargo:rustc-link-lib=dylib={cpp_stdlib}");
    }

    println!("cargo:rerun-if-changed=wrapper.h");
    // Track the whole vendored tree (Cargo scans directories recursively) so
    // any edit under stable-diffusion.cpp/ triggers a native rebuild.
    println!("cargo:rerun-if-changed=stable-diffusion.cpp");
    println!("cargo:rerun-if-changed=stable-diffusion.cpp/include/stable-diffusion.h");

    // Mirror stable-diffusion code into the build script directory.
    // We sync instead of wipe-and-copy so that CMake/Ninja can do incremental
    // builds: unchanged files keep their paths, contents and mtimes, so the
    // native build system only recompiles what actually changed.
    let out = PathBuf::from(env::var("OUT_DIR").unwrap());
    let diffusion_root = out.join("stable-diffusion.cpp/");

    sync_tree(Path::new("./stable-diffusion.cpp"), &diffusion_root).unwrap_or_else(|e| {
        panic!(
            "Failed to sync stable-diffusion sources into {}: {}",
            diffusion_root.display(),
            e
        )
    });

    // Bindgen
    let bindings = bindgen::Builder::default()
        .header("wrapper.h")
        .clang_arg("-I./stable-diffusion.cpp")
        .clang_arg("-I./stable-diffusion.cpp/include")
        .clang_arg("-I./stable-diffusion.cpp/ggml/include")
        .rustified_non_exhaustive_enum(".*")
        .parse_callbacks(Box::new(bindgen::CargoCallbacks::new()))
        .generate()
        .unwrap()
        .write_to_file(out.join("bindings.rs"));

    if let Err(e) = bindings {
        println!("cargo:warning=Unable to generate bindings: {e}");
        println!("cargo:warning=Using bundled bindings.rs, which may be out of date");
    }

    // stop if we're on docs.rs
    if env::var("DOCS_RS").is_ok() {
        return;
    }

    // Configure cmake for building
    let mut config = Config::new(&diffusion_root);
    let debug = false;
    if target.contains("msvc") {
        config.generator("Ninja");
        if debug {
            config.define("CMAKE_BUILD_TYPE", "Debug");
            // Rust's std links against the release CRT (/MD), so the native
            // libraries must use it too. CMake's Debug configuration defaults to
            // /MDd, and the resulting objects reference debug-only CRT symbols
            // (_CrtDbgReport, _calloc_dbg, _malloc_dbg, _free_dbg) that the final
            // link never pulls in. Keep the Debug build type (so -O0 -g and no
            // NDEBUG) but swap the runtime library back to the release CRT.
            let debug_flags =
                "-O0 -g -Xclang -gcodeview -D_DLL -D_MT -Xclang --dependent-lib=msvcrt";
            config.define("CMAKE_C_FLAGS_DEBUG", debug_flags);
            config.define("CMAKE_CXX_FLAGS_DEBUG", debug_flags);
        } else {
            config.define("CMAKE_BUILD_TYPE", "Release");
        }
        config.define("CMAKE_C_COMPILER", "cl.exe");
        config.define("CMAKE_CXX_COMPILER", "cl.exe");
        config.define("CMAKE_CXX_FLAGS", "'/bigobj'");
    }
    config
        .profile(if debug { "Debug" } else { "Release" })
        .define("SD_BUILD_SHARED_LIBS", "OFF")
        .define("SD_BUILD_EXAMPLES", "OFF")
        .define("SD_BUILD_SERVER", "OFF")
        // Upstream's PCH globs every `*.hpp` in SD_LIB_SOURCES into one header,
        // so touching any `.hpp` when pulling stable-diffusion.cpp invalidates
        // the PCH and forces a full recompile of `stable-diffusion`. Disabling
        // it keeps incremental builds scoped to actually affected TUs.
        .define("SD_BUILD_PCH", "OFF")
        // The web UI lives in an uninitialized git submodule, so the frontend
        // directory exists but is empty. pnpm would then fail with
        // ERR_PNPM_NO_PKG_MANIFEST. The Rust bindings don't need the UI.
        .define("SD_SERVER_BUILD_FRONTEND", "OFF")
        .define("GGML_OPENMP", "OFF")
        .define("SD_WEBP", "OFF")
        .define("SD_WEBM", "OFF")
        .define("GGML_VK_FORCE_MAX_ALLOCATION_SIZE", "1073741824")
        .very_verbose(true)
        .pic(true);

    #[allow(unused_assignments)]
    #[allow(unused_mut)]
    let mut use_metal = false;

    #[allow(unused_assignments)]
    #[allow(unused_mut)]
    let mut use_vulkan = false;

    #[cfg(feature = "metal")]
    {
        use_metal = true;
        use_vulkan = false;
    }

    #[cfg(feature = "vulkan")]
    {
        use_vulkan = true;
        use_metal = false;
    }

    if target.contains("apple") && !use_vulkan {
        use_metal = true;
    }

    //Enable cmake feature flags
    #[cfg(feature = "cuda")]
    {
        println!("cargo:rerun-if-env-changed=CUDA_PATH");
        println!("cargo:rustc-link-lib=cublas");
        println!("cargo:rustc-link-lib=cudart");
        println!("cargo:rustc-link-lib=cublasLt");
        println!("cargo:rustc-link-lib=cuda");

        if target.contains("msvc") {
            let cuda_path = PathBuf::from(env::var("CUDA_PATH").unwrap()).join("lib/x64");
            println!("cargo:rustc-link-search={}", cuda_path.display());
        } else {
            println!("cargo:rustc-link-lib=culibos");
            println!("cargo:rustc-link-search=/usr/local/cuda/lib64");
            println!("cargo:rustc-link-search=/usr/local/cuda/lib64/stubs");
            println!("cargo:rustc-link-search=/opt/cuda/lib64");
            println!("cargo:rustc-link-search=/opt/cuda/lib64/stubs");
        }

        config.define("SD_CUDA", "ON");
        if let Ok(target) = env::var("CUDA_COMPUTE_CAP") {
            config.define("CUDA_COMPUTE_CAP", target);
        }
    }

    #[cfg(feature = "hipblas")]
    {
        println!("cargo:rerun-if-env-changed=HIP_PATH");
        println!("cargo:rustc-link-lib=hipblas");
        println!("cargo:rustc-link-lib=hipblaslt");
        println!("cargo:rustc-link-lib=rocblas");
        println!("cargo:rustc-link-lib=amdhip64");

        config.generator("Ninja");
        config.define("CMAKE_C_COMPILER", "clang");
        config.define("CMAKE_CXX_COMPILER", "clang++");
        config.define("CMAKE_C_FLAGS", "-Wignore=unknown-argument");
        config.define("CMAKE_CXX_FLAGS", "-Wignore=unknown-argument");
        config.define("CMAKE_BUILD_WITH_INSTALL_RPATH", "ON");
        config.define("CMAKE_POSITION_INDEPENDENT_CODE", "ON");
        let hip_lib_path = if target.contains("msvc") {
            let hip_path = env::var("HIP_PATH").expect("Missing HIP_PATH env variable");
            PathBuf::from(hip_path).join("lib")
        } else {
            let hip_path = match env::var("HIP_PATH") {
                Ok(path) => PathBuf::from(path),
                Err(_) => PathBuf::from("/opt/rocm"),
            };
            hip_path.join("lib")
        };
        println!("cargo:rustc-link-search={}", hip_lib_path.display());

        config.define("SD_HIPBLAS", "ON");
        if let Ok::<std::string::String, std::env::VarError>(target) =
            env::var("GFX_NAME").or_else(|_| Ok("gfx1100".to_string()))
        //default to gfx1100 if GFX_NAME is not set
        {
            config.define("AMDGPU_TARGETS", &target);
            config.define("GPU_TARGETS", target);
        }
    }

    if target.contains("apple") {
        println!("cargo:rustc-link-lib=framework=Accelerate");
        println!("cargo:rustc-link-lib=framework=Foundation");
    }

    if use_metal {
        config.define("SD_METAL", "ON");
        println!("cargo:rustc-link-lib=framework=Metal");
        println!("cargo:rustc-link-lib=framework=MetalKit");
    }

    if use_vulkan {
        let vulkan_path = env::var("VULKAN_SDK").map(PathBuf::from);
        if target.contains("msvc") {
            println!("cargo:rerun-if-env-changed=VULKAN_SDK");
            println!("cargo:rustc-link-lib=vulkan-1");

            let vulkan_lib_path = vulkan_path
                .expect("Please install Vulkan SDK and ensure that VULKAN_SDK env variable is set")
                .join("Lib");
            println!("cargo:rustc-link-search={}", vulkan_lib_path.display());
        } else {
            if let Ok(vulkan_path) = vulkan_path {
                let vulkan_lib_path = vulkan_path.join("lib");
                println!("cargo:rustc-link-search={}", vulkan_lib_path.display());
            }
            if target.contains("darwin") {
                println!("cargo:rustc-link-search=/usr/local/lib");
            }
            println!("cargo:rustc-link-lib=vulkan");
        }
        config.define("SD_VULKAN", "ON");
    }

    #[cfg(feature = "sycl")]
    {
        env::var("ONEAPI_ROOT").expect("Please load the oneAPi environment before building. See https://github.com/ggerganov/llama.cpp/blob/master/docs/backend/SYCL.md");
        let sycl_lib_path = PathBuf::from(env::var("ONEAPI_ROOT").unwrap()).join("mkl/latest/lib");
        println!("cargo:rustc-link-search={}", sycl_lib_path.display());

        println!("cargo:rustc-link-lib=static=mkl_sycl");
        println!("cargo:rustc-link-lib=static=mkl_core");
        println!("cargo:rustc-link-lib=static=mkl_scalapack_ilp64");
        println!("cargo:rustc-link-lib=static=mkl_intel_ilp64");
        println!("cargo:rustc-link-lib=static=mkl_blacs_intelmpi_ilp64");
        println!("cargo:rustc-link-lib=static=mkl_tbb_thread");

        println!("cargo:rustc-link-lib=tbb");
        println!("cargo:rustc-link-lib=OpenCL");
        println!("cargo:rustc-link-lib=svml");
        println!("cargo:rustc-link-lib=imf");
        println!("cargo:rustc-link-lib=intlc");
        println!("cargo:rustc-link-lib=ur_loader");
        println!("cargo:rustc-link-lib=m");
        println!("cargo-rustc-link-lib=dl");
        println!("cargo:rustc-link-lib=sycl");
        println!("cargo:rustc-link-lib=dnnl");

        if target.contains("msvc") {
            config.generator("Ninja");
            config.define("CMAKE_C_COMPILER", "cl");
            config.define("CMAKE_CXX_COMPILER", "icx");
        } else {
            config.define("CMAKE_C_COMPILER", "icx");
            config.define("CMAKE_CXX_COMPILER", "icpx");
        }
        config.define("SD_SYCL", "ON");
    }

    // Build stable-diffusion
    let destination = config.build();

    add_link_search_path(&out.join("lib")).unwrap();
    add_link_search_path(&out.join("build")).unwrap();

    println!("cargo:rustc-link-search=native={}", destination.display());
    println!("cargo:rustc-link-lib=static=stable-diffusion");
    println!("cargo:rustc-link-lib=static=ggml-base");
    println!("cargo:rustc-link-lib=static=ggml-cpu");
    println!("cargo:rustc-link-lib=static=ggml");

    #[cfg(feature = "cuda")]
    println!("cargo:rustc-link-lib=static=ggml-cuda");

    #[cfg(feature = "hipblas")]
    println!("cargo:rustc-link-lib=static=ggml-hip");

    if use_metal {
        println!("cargo:rustc-link-lib=static=ggml-blas");
        println!("cargo:rustc-link-lib=static=ggml-metal");
    }

    if use_vulkan {
        println!("cargo:rustc-link-lib=static=ggml-vulkan");
    }

    #[cfg(feature = "sycl")]
    println!("cargo:rustc-link-lib=static=ggml-sycl");
}

fn add_link_search_path(dir: &Path) -> std::io::Result<()> {
    if !dir.is_dir() {
        return Ok(());
    }
    if dir.file_name().is_some_and(|name| name == "CMakeFiles") {
        return Ok(());
    }

    let mut has_lib = false;
    let mut subdirs = Vec::new();
    for entry in read_dir(dir)? {
        let path = entry?.path();
        if path.is_dir() {
            subdirs.push(path);
        } else if !has_lib && is_library_file(&path) {
            has_lib = true;
        }
    }

    if has_lib {
        println!("cargo:rustc-link-search=native={}", dir.display());
    }
    for subdir in subdirs {
        add_link_search_path(&subdir)?;
    }
    Ok(())
}

fn is_library_file(path: &Path) -> bool {
    path.extension()
        .and_then(|ext| ext.to_str())
        .is_some_and(|ext| matches!(ext, "lib" | "a" | "so" | "dylib" | "dll"))
}

/// Mirror `src` into `dst` preserving mtimes of unchanged files.
/// - New/changed files are copied with their source mtime.
/// - Files removed from `src` are deleted from `dst` (except build dirs).
///   This lets CMake/Ninja perform incremental rebuilds: unchanged files keep
///   their original timestamps, so only edited sources are recompiled.
fn sync_tree(src: &Path, dst: &Path) -> std::io::Result<()> {
    const SKIP_DIRS: &[&str] = &[".git", "build", "CMakeFiles", "examples", "tests", "docs"];

    if !dst.exists() {
        create_dir_all(dst)?;
    }

    // Sync files & recurse into subdirectories
    for entry in read_dir(src)? {
        let entry = entry?;
        let src_path = entry.path();
        let file_name = entry.file_name();
        let dst_path = dst.join(&file_name);

        let file_type = entry.file_type()?;
        if file_type.is_dir() {
            if SKIP_DIRS.contains(&file_name.to_string_lossy().as_ref()) {
                continue;
            }
            sync_tree(&src_path, &dst_path)?;
        } else if file_type.is_file() {
            let dst_mtime = dst_path.metadata().and_then(|m| m.modified()).ok();
            let src_mtime = src_path.metadata()?.modified()?;

            let needs_copy = match dst_mtime {
                Some(t) => t != src_mtime,
                None => true,
            };
            if needs_copy {
                if dst_path.exists() {
                    std::fs::remove_file(&dst_path)?;
                }
                std::fs::copy(&src_path, &dst_path)?;
                // Restore source mtime so ninja's "is this file newer than the
                // object file?" check behaves as if it built from src directly.
                let filetime = filetime::FileTime::from_system_time(src_mtime);
                filetime::set_file_times(&dst_path, filetime, filetime)?;
            }
        }
    }

    // Remove stale files/dirs that no longer exist in src (except skipped dirs)
    for entry in read_dir(dst)? {
        let entry = entry?;
        let dst_path = entry.path();
        let file_name = entry.file_name();
        let src_path = src.join(&file_name);
        if !src_path.exists() && !SKIP_DIRS.contains(&file_name.to_string_lossy().as_ref()) {
            if entry.file_type()?.is_dir() {
                remove_dir_all(&dst_path)?;
            } else {
                std::fs::remove_file(&dst_path)?;
            }
        }
    }
    Ok(())
}

// From https://github.com/alexcrichton/cc-rs/blob/fba7feded71ee4f63cfe885673ead6d7b4f2f454/src/lib.rs#L2462
fn get_cpp_link_stdlib(target: &str) -> Option<&'static str> {
    if target.contains("msvc") {
        None
    } else if target.contains("apple") || target.contains("freebsd") || target.contains("openbsd") {
        Some("c++")
    } else if target.contains("android") {
        Some("c++_shared")
    } else {
        Some("stdc++")
    }
}
