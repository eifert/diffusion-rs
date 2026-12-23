mod config;
mod context;
mod dgl;
mod native;
mod types;
mod upscaler;

use std::ffi::CStr;
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::ptr::null_mut;
use std::sync::{Arc, OnceLock, RwLock};

use diffusion_rs_sys as sys;

pub use config::{
    ImageConfig, ImageConfigBuilder, ImageMedia, ModelConfig, ModelConfigBuilder, UpscalerConfig,
    UpscalerConfigBuilder, VideoConfig, VideoConfigBuilder, VideoMedia,
};
pub use context::{DiffusionContext, GenerationCancelHandle, gen_img, save_images};
pub use dgl::{
    DglCancelHandle, DglContext, DglInput, DglResult, DglValue, dgl_builtin_catalog, dgl_check,
    dgl_check_inputs,
};
pub use types::{
    AudioBuffer, CacheConfig, ClipSkip, ConfigBuilderError, ControlType, DbCacheParams,
    DbCacheParamsBuilder, DecodedVideo, DeviceInfo, DeviceMemory, DiffusionError, EasyCacheParams,
    EasyCacheParamsBuilder, Embedding, ExtProgress, FileAccess, GenerationCancelMode, HiresConfig,
    HiresConfigBuilder, HiresUpscaler, ImageOutput, InputImage, LoadingProgress, LogLevel,
    LoopConfig, LoopConfigBuilder, Lora,
    LoraApplyMode, NativeStatus, Prediction, PreviewMode, Progress, ProgressStageData, ResultKind,
    RngFunction,
    SampleMethod, SampleParams, SampleParamsBuilder, SamplingProgress, Scheduler,
    SpectrumCacheParams, SpectrumCacheParamsBuilder, TaylorSeerCacheParams,
    TaylorSeerCacheParamsBuilder, UCacheParams, UCacheParamsBuilder, VaeFormat, VaeTilingConfig,
    VaeTilingConfigBuilder, Video, VideoOutput, WeightType, sampler_from_name, sampler_names,
    scheduler_from_name, scheduler_names, weight_type_from_name, weight_type_name,
    weight_type_names,
};
pub use upscaler::Upscaler;

use config::cstring;
use native::{Tensor, log_level_from_sys, status_error};

type SdLogger = dyn Fn(LogLevel, &str) + Send + Sync + 'static;
static SD_LOGGER: OnceLock<RwLock<Option<Arc<SdLogger>>>> = OnceLock::new();

fn sd_logger() -> &'static RwLock<Option<Arc<SdLogger>>> {
    SD_LOGGER.get_or_init(|| RwLock::new(None))
}

unsafe extern "C" fn sd_log_callback(
    level: sys::sd_log_level_t,
    text: *const std::ffi::c_char,
    _data: *mut std::ffi::c_void,
) {
    let logger = {
        let guard = sd_logger().read().unwrap();
        guard.as_ref().cloned()
    };
    let Some(logger) = logger else {
        return;
    };
    let msg = if text.is_null() {
        String::new()
    } else {
        unsafe { CStr::from_ptr(text) }
            .to_string_lossy()
            .into_owned()
    };
    let _ = catch_unwind(AssertUnwindSafe(|| logger(log_level_from_sys(level), &msg)));
}

/// Install a process-global `stable-diffusion.cpp` logger callback.
pub fn set_sd_logger<F>(logger: F)
where
    F: Fn(LogLevel, &str) + Send + Sync + 'static,
{
    {
        let mut guard = sd_logger().write().unwrap();
        *guard = Some(Arc::new(logger));
    }
    unsafe {
        sys::sd_set_log_callback(Some(sd_log_callback), null_mut(), false);
    }
}

/// Remove the process-global `stable-diffusion.cpp` logger callback.
pub fn clear_sd_logger() {
    {
        let mut guard = sd_logger().write().unwrap();
        *guard = None;
    }
    unsafe {
        sys::sd_set_log_callback(None, null_mut(), false);
    }
}

/// List available ggml backend devices.
pub fn list_devices() -> Vec<DeviceInfo> {
    let needed = unsafe { sys::sd_list_devices(null_mut(), 0) };
    if needed == 0 {
        return Vec::new();
    }
    let mut buf = vec![0u8; needed + 1];
    let written = unsafe { sys::sd_list_devices(buf.as_mut_ptr().cast(), buf.len()) };
    let text = String::from_utf8_lossy(&buf[..written.min(buf.len())]);
    text.lines()
        .filter(|line| !line.is_empty())
        .map(|line| {
            let (name, desc) = line.split_once('\t').unwrap_or((line, ""));
            DeviceInfo {
                name: name.to_owned(),
                description: desc.to_owned(),
            }
        })
        .collect()
}

/// Query free and total memory (in bytes) for a device name from [`list_devices`].
pub fn device_memory(device: &str) -> Result<Option<DeviceMemory>, DiffusionError> {
    let c_dev = cstring(device)?;
    let mut free_bytes = 0usize;
    let mut total_bytes = 0usize;
    let ok = unsafe { sys::sd_device_memory(c_dev.as_ptr(), &mut free_bytes, &mut total_bytes) };
    Ok(ok.then_some(DeviceMemory {
        free_bytes,
        total_bytes,
    }))
}

/// Register comma-separated RPC endpoints (`host:port`) before listing devices.
pub fn add_rpc_servers(servers: &str) -> Result<bool, DiffusionError> {
    let c_servers = cstring(servers)?;
    Ok(unsafe { sys::sd_add_rpc_servers(c_servers.as_ptr()) })
}

/// Return `stable-diffusion.cpp` physical core count.
pub fn num_physical_cores() -> i32 {
    unsafe { sys::sd_get_num_physical_cores() }
}

/// Return `stable-diffusion.cpp` system/SIMD/backend summary string.
pub fn system_info() -> String {
    let ptr = unsafe { sys::sd_get_system_info() };
    if ptr.is_null() {
        String::new()
    } else {
        unsafe { CStr::from_ptr(ptr) }
            .to_string_lossy()
            .into_owned()
    }
}

/// Return the vendored `stable-diffusion.cpp` git commit hash.
pub fn sd_commit() -> String {
    let ptr = unsafe { sys::sd_commit() };
    if ptr.is_null() {
        String::new()
    } else {
        unsafe { CStr::from_ptr(ptr) }
            .to_string_lossy()
            .into_owned()
    }
}

/// Return the vendored `stable-diffusion.cpp` version string.
pub fn sd_version() -> String {
    let ptr = unsafe { sys::sd_version() };
    if ptr.is_null() {
        String::new()
    } else {
        unsafe { CStr::from_ptr(ptr) }
            .to_string_lossy()
            .into_owned()
    }
}

/// Infer image parameters and WebUI infotext JSON from a DGL program source.
pub fn get_generation_metadata(source: &str) -> Result<String, DiffusionError> {
    let c_src = cstring(source)?;
    let ptr = unsafe { sys::sd_get_generation_metadata(c_src.as_ptr()) };
    if ptr.is_null() {
        Err(status_error(
            sys::sd_status_t::SD_STATUS_INVALID_ARGUMENT,
            "get generation metadata",
        ))
    } else {
        Ok(unsafe { CStr::from_ptr(ptr) }
            .to_string_lossy()
            .into_owned())
    }
}

/// Read container metadata (format, entries, embedded DGL) from encoded image/video bytes.
pub fn read_media_metadata(data: &[u8], include_raw: bool) -> Result<String, DiffusionError> {
    let ptr = unsafe { sys::sd_read_media_metadata(data.as_ptr().cast(), data.len(), include_raw) };
    if ptr.is_null() {
        Err(status_error(
            sys::sd_status_t::SD_STATUS_INVALID_ARGUMENT,
            "read media metadata",
        ))
    } else {
        Ok(unsafe { CStr::from_ptr(ptr) }
            .to_string_lossy()
            .into_owned())
    }
}

/// Decode an in-memory video (AVI, animated WebP, VP8 WebM, or FFmpeg if enabled).
pub fn decode_video(
    data: &[u8],
    fps: i32,
    max_frames: usize,
) -> Result<DecodedVideo, DiffusionError> {
    let mut frames_ptr = null_mut();
    let mut samples_ptr = null_mut();
    let mut sample_rate = 0u32;
    let status = unsafe {
        sys::sd_video_decode(
            data.as_ptr().cast(),
            data.len(),
            fps,
            max_frames,
            &mut frames_ptr,
            &mut samples_ptr,
            &mut sample_rate,
        )
    };
    let frames_tensor = if frames_ptr.is_null() {
        None
    } else {
        Some(Tensor::retain_ptr(frames_ptr))
    };
    if !frames_ptr.is_null() {
        unsafe { sys::sd_tensor_free(frames_ptr) };
    }
    let samples_tensor = if samples_ptr.is_null() {
        None
    } else {
        let retained = Tensor::retain_ptr(samples_ptr);
        unsafe { sys::sd_tensor_free(samples_ptr) };
        retained
    };

    if status != sys::sd_status_t::SD_STATUS_OK {
        return Err(status_error(status, "decode video"));
    }

    let mut frames = Vec::new();
    if let Some(Some(tensor)) = frames_tensor {
        let view = tensor.view();
        if view.rank() == 4 {
            let channels = usize::try_from(view.dim(0)).unwrap_or(0);
            let width = u32::try_from(view.dim(1)).unwrap_or(0);
            let height = u32::try_from(view.dim(2)).unwrap_or(0);
            let count = usize::try_from(view.dim(3)).unwrap_or(0);
            let frame_bytes = (width as usize)
                .saturating_mul(height as usize)
                .saturating_mul(channels);
            if channels == 3
                && width > 0
                && height > 0
                && frame_bytes > 0
                && let Some(bytes) = view.bytes()
            {
                for i in 0..count {
                    let start = i * frame_bytes;
                    let end = start + frame_bytes;
                    if let Some(chunk) = bytes.get(start..end)
                        && let Some(img) = image::RgbImage::from_raw(width, height, chunk.to_vec())
                    {
                        frames.push(img);
                    }
                }
            }
        }
    }

    let audio = samples_tensor.and_then(|t| t.view().into_audio(sample_rate));

    Ok(DecodedVideo { frames, audio })
}

#[cfg(test)]
mod tests {
    use std::ffi::CString;
    use std::path::PathBuf;

    use super::*;

    #[test]
    fn enum_wire_name_round_trips() {
        for m in SampleMethod::ALL {
            assert_eq!(SampleMethod::from_wire_name(m.as_wire_name()), Some(*m));
            assert_eq!(sampler_from_name(m.as_wire_name()), Some(*m));
        }
        for s in Scheduler::ALL {
            assert_eq!(Scheduler::from_wire_name(s.as_wire_name()), Some(*s));
            assert_eq!(scheduler_from_name(s.as_wire_name()), Some(*s));
        }
        assert_eq!(Scheduler::from_wire_name("normal"), Some(Scheduler::Discrete));
        for p in Prediction::ALL {
            assert_eq!(Prediction::from_wire_name(p.as_wire_name()), Some(*p));
        }
        for r in RngFunction::ALL {
            assert_eq!(RngFunction::from_wire_name(r.as_wire_name()), Some(*r));
        }
        for l in LoraApplyMode::ALL {
            assert_eq!(LoraApplyMode::from_wire_name(l.as_wire_name()), Some(*l));
        }
        for pm in PreviewMode::ALL {
            assert_eq!(PreviewMode::from_wire_name(pm.as_wire_name()), Some(*pm));
        }
        for vf in VaeFormat::ALL {
            assert_eq!(VaeFormat::from_wire_name(vf.as_wire_name()), Some(*vf));
        }
        for ct in ControlType::ALL {
            assert_eq!(ControlType::from_wire_name(ct.as_wire_name()), Some(*ct));
        }
        assert_eq!(ControlType::from_wire_name("hed"), Some(ControlType::Canny));
        for wt in WeightType::ALL {
            assert_eq!(WeightType::from_wire_name(wt.as_wire_name()), Some(*wt));
            let c_name = CString::new(wt.as_wire_name()).unwrap();
            let raw = unsafe { sys::str_to_sd_type(c_name.as_ptr()) };
            assert_ne!(
                raw,
                sys::sd_type_t::SD_TYPE_COUNT,
                "unknown weight type wire name: {}",
                wt.as_wire_name()
            );
            let round_trip_ptr = unsafe { sys::sd_type_name(raw) };
            let round_trip = unsafe { CStr::from_ptr(round_trip_ptr) }.to_str().unwrap();
            assert_eq!(round_trip, wt.as_wire_name());
        }
        for name in weight_type_names() {
            let wt = weight_type_from_name(name).unwrap();
            assert_eq!(weight_type_name(wt), Some(name));
        }
    }

    #[test]
    fn serde_configs_and_apply_to() {
        let model: ModelConfig = serde_json::from_str(
            r#"{"model":"model.gguf","weight_type":"q4_0","attn_type":"auto,diffusion=sol","linear_type":"dit=i8","max_ram":"16","run_once":true}"#,
        )
        .unwrap();
        assert_eq!(model.weight_type, Some(WeightType::Q4_0));
        assert_eq!(model.attn_type.as_deref(), Some("auto,diffusion=sol"));
        assert_eq!(model.linear_type.as_deref(), Some("dit=i8"));
        assert_eq!(model.max_ram.as_deref(), Some("16"));
        assert_eq!(model.run_once, Some(true));

        let json = serde_json::to_string(&model).unwrap();
        let round_trip: ModelConfig = serde_json::from_str(&json).unwrap();
        assert_eq!(model, round_trip);

        let mut builder = ModelConfigBuilder::default();
        model.apply_to(&mut builder);
        builder.run_once(false);
        let built = builder.build().unwrap();
        assert_eq!(built.run_once, Some(false));
        assert_eq!(built.attn_type.as_deref(), Some("auto,diffusion=sol"));

        assert!(serde_json::from_str::<ImageConfig>(r#"{"prompt":"cat","unknown":1}"#).is_err());
        assert!(serde_json::from_str::<VideoConfig>(r#"{"prompt":"cat","unknown":1}"#).is_err());
        assert!(serde_json::from_str::<UpscalerConfig>(r#"{"model":"up.pth","unknown":1}"#).is_err());
    }

    #[test]
    fn sample_params_defaults_and_validation() {
        let defaults = SampleParams::default();
        assert_eq!(defaults, SampleParamsBuilder::default().build().unwrap());
        assert_eq!(defaults.steps, None);
        assert_eq!(defaults.cfg_scale, None);
        assert_eq!(defaults.eta, None);
        assert!(matches!(
            SampleParamsBuilder::default().steps(0).build(),
            Err(ConfigBuilderError::ValidationError(_))
        ));
    }

    #[test]
    fn all_option_keys_accepted_by_cpp() {
        let default_model = ModelConfigBuilder::default()
            .model("test.ckpt")
            .build()
            .unwrap();
        assert_eq!(default_model.n_threads, None);
        default_model.to_ctx_opt().unwrap();

        let explicit_model = ModelConfigBuilder::default()
            .model("test.ckpt")
            .n_threads(4)
            .weight_type(WeightType::Q4_0)
            .rng(RngFunction::Cuda)
            .sampler_rng_type(RngFunction::Cpu)
            .prediction(Prediction::Flow)
            .lora_apply_mode(LoraApplyMode::Auto)
            .vae_format(VaeFormat::Flux)
            .enable_mmap(true)
            .eager_load(false)
            .run_once(true)
            .disable_prefetch(false)
            .disable_segmented_compute(false)
            .batched_cfg(true)
            .conditioning_cache_size(4)
            .flash_attn(true)
            .diffusion_flash_attn(true)
            .sage_attn(false)
            .attn_type("auto")
            .attn_scale(1.0_f32)
            .linear_type("auto")
            .linear_scale(1.0_f32)
            .diffusion_conv_direct(false)
            .vae_conv_direct(false)
            .force_sdxl_vae_conv_scale(false)
            .tae_preview_only(false)
            .max_vram("8")
            .max_ram("16")
            .backend("cpu")
            .params_backend("*=cpu")
            .auto_fit(true)
            .model_args("foo=bar")
            .build()
            .unwrap();
        explicit_model.to_ctx_opt().unwrap();

        let default_image = ImageConfigBuilder::default().prompt("cat").build().unwrap();
        default_image.to_image_opt().unwrap();

        let explicit_image = ImageConfigBuilder::default()
            .prompt("cat")
            .negative_prompt("blur")
            .width(768)
            .height(768)
            .strength(0.75_f32)
            .seed(42)
            .batch_count(1)
            .control_type(ControlType::Canny)
            .control_strength(0.8_f32)
            .circular_x(true)
            .circular_y(false)
            .loras(vec![Lora::new("lora.safetensors", 0.8)])
            .steps(20)
            .cfg_scale(5.0_f32)
            .img_cfg_scale(2.0_f32)
            .guidance(3.5_f32)
            .eta(0.5_f32)
            .sampling_method(SampleMethod::Euler)
            .scheduler(Scheduler::Karras)
            .sigmas(vec![1.0, 0.5, 0.0])
            .flow_shift(3.0_f32)
            .cache(CacheConfig::EasyCache(EasyCacheParamsBuilder::default().build().unwrap()))
            .hires(HiresConfigBuilder::default().upscaler(HiresUpscaler::Latent).scale(2.0_f32).build().unwrap())
            .vae_tiling(VaeTilingConfigBuilder::default().enabled(true).build().unwrap())
            .build()
            .unwrap();
        explicit_image.to_image_opt().unwrap();

        let default_video = VideoConfigBuilder::default().prompt("cat").build().unwrap();
        default_video.to_video_opt().unwrap();

        let explicit_video = VideoConfigBuilder::default()
            .prompt("cat")
            .width(512)
            .height(512)
            .video_frames(9)
            .fps(16)
            .moe_boundary(0.875_f32)
            .high_noise_steps(4)
            .vace_strength(1.0_f32)
            .steps(20)
            .build()
            .unwrap();
        explicit_video.to_video_opt().unwrap();

        let upscaler_cfg = UpscalerConfigBuilder::default()
            .model(PathBuf::from("upscaler.pth"))
            .tile_size(128)
            .conv_direct(false)
            .n_threads(4)
            .backend("cpu")
            .params_backend("*=cpu")
            .linear_type("auto")
            .build()
            .unwrap();
        upscaler_cfg.to_upscaler_opt().unwrap();
    }

    #[test]
    fn dgl_and_system_utilities_work() {
        assert!(num_physical_cores() >= 1);
        assert!(!sd_version().is_empty());
        assert!(!sd_commit().is_empty());
        assert!(!system_info().is_empty());
        let _devices = list_devices();

        assert!(!dgl_builtin_catalog().is_empty());
        dgl_check("fn main() { return 1 + 2 }", false).unwrap();
        let mut ctx = DglContext::new().unwrap();
        let res = ctx.run("fn main() { return 1 + 2 }", &[]).unwrap();
        assert_eq!(res.root, DglValue::Int(3));

        let meta = get_generation_metadata("").unwrap();
        assert!(!meta.is_empty());
    }

    #[test]
    fn loop_config_and_circular_pad_work() {
        let loop_cfg = LoopConfigBuilder::default()
            .enabled(true)
            .pad_clips(2)
            .views(2)
            .rotate(false)
            .build()
            .unwrap();
        let json = serde_json::to_string(&loop_cfg).unwrap();
        let decoded: LoopConfig = serde_json::from_str(&json).unwrap();
        assert_eq!(loop_cfg, decoded);

        let video = VideoConfigBuilder::default()
            .prompt("looping jellyfish")
            .video_frames(107)
            .loop_video(loop_cfg)
            .build()
            .unwrap();
        video.to_video_opt().unwrap();

        assert!(
            VideoConfigBuilder::default()
                .prompt("bad")
                .loop_video(LoopConfigBuilder::default().enabled(true).pad_clips(0).build().unwrap())
                .build()
                .is_err()
        );
        assert!(
            VideoConfigBuilder::default()
                .prompt("bad")
                .loop_video(LoopConfigBuilder::default().enabled(true).pad_clips(9).build().unwrap())
                .build()
                .is_err()
        );
        assert!(
            VideoConfigBuilder::default()
                .prompt("bad")
                .loop_video(LoopConfigBuilder::default().enabled(true).views(3).build().unwrap())
                .build()
                .is_err()
        );

        let script = std::fs::read_to_string(
            "sys/stable-diffusion.cpp/dgl-templates/minimax_h3/minimax-h3-loop.dgl",
        )
        .unwrap();
        dgl_check(&script, false).unwrap();

        let mut ctx = DglContext::new().unwrap();
        // pad < n
        let res = ctx
            .run(
                r#"fn main() {
                    x = tensor::vector([10, 20, 30], dtype = "i64")
                    return tensor::to_list(tensor::pad(x, [1, 2], mode = "circular"))
                }"#,
                &[],
            )
            .unwrap();
        assert_eq!(
            res.root,
            DglValue::List(vec![
                DglValue::Int(30),
                DglValue::Int(10),
                DglValue::Int(20),
                DglValue::Int(30),
                DglValue::Int(10),
                DglValue::Int(20),
            ])
        );
        // pad > n (multiple wraps)
        let res2 = ctx
            .run(
                r#"fn main() {
                    x = tensor::vector([1, 2], dtype = "i64")
                    return tensor::to_list(tensor::pad(x, [3, 3], mode = "circular"))
                }"#,
                &[],
            )
            .unwrap();
        assert_eq!(
            res2.root,
            DglValue::List(vec![
                DglValue::Int(2),
                DglValue::Int(1),
                DglValue::Int(2),
                DglValue::Int(1),
                DglValue::Int(2),
                DglValue::Int(1),
                DglValue::Int(2),
                DglValue::Int(1),
            ])
        );
    }
}
