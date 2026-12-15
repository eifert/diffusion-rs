use std::collections::HashMap;
use std::ffi::CStr;
use std::ffi::CString;
use std::ffi::c_char;
use std::ffi::c_void;
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::path::Path;
use std::path::PathBuf;
use std::ptr::{null, null_mut};
use std::str::FromStr;
use std::sync::atomic::{AtomicI32, Ordering};
use std::sync::mpsc::Sender;
use std::sync::{Arc, Mutex, OnceLock, RwLock};
use std::time::Instant;

use chrono::Local;
use derive_builder::Builder;
use diffusion_rs_sys::sd_audio_t;
use diffusion_rs_sys::sd_cache_mode_t;
use diffusion_rs_sys::sd_cancel_generation;
use diffusion_rs_sys::sd_cancel_mode_t;
use diffusion_rs_sys::sd_ctx_create;
use diffusion_rs_sys::sd_ctx_free;
use diffusion_rs_sys::sd_ctx_get_dgl_ctx;
use diffusion_rs_sys::sd_ctx_set_progress_callback;
use diffusion_rs_sys::sd_ctx_supports_image_generation;
use diffusion_rs_sys::sd_ctx_supports_video_generation;
use diffusion_rs_sys::sd_dgl_ctx_unload_models;
use diffusion_rs_sys::sd_embedding_t;
use diffusion_rs_sys::sd_generate_image;
use diffusion_rs_sys::sd_generate_video;
use diffusion_rs_sys::sd_generation_progress_t;
use diffusion_rs_sys::sd_loading_progress_t;
use diffusion_rs_sys::sd_log_level_t;
use diffusion_rs_sys::sd_lora_apply_mode_name;
use diffusion_rs_sys::sd_lora_t;
use diffusion_rs_sys::sd_prediction_name;
use diffusion_rs_sys::sd_preview_options_t;
use diffusion_rs_sys::sd_progress_frames_t;
use diffusion_rs_sys::sd_progress_options_t;
use diffusion_rs_sys::sd_rng_type_name;
use diffusion_rs_sys::sd_sample_method_name;
use diffusion_rs_sys::sd_sampling_progress_t;
use diffusion_rs_sys::sd_scheduler_name;
use diffusion_rs_sys::sd_set_log_callback;
use diffusion_rs_sys::sd_tensor_t;
use diffusion_rs_sys::sd_type_name;
use diffusion_rs_sys::sd_upscale;
use diffusion_rs_sys::sd_upscaler_create;
use diffusion_rs_sys::sd_upscaler_free;
use diffusion_rs_sys::sd_vae_format_t;
use diffusion_rs_sys::sd_video_t;
use image::ImageError;
use image::RgbImage;
use little_exif::exif_tag::ExifTag;
use little_exif::metadata::Metadata;
use thiserror::Error;
use walkdir::DirEntry;
use walkdir::WalkDir;

use diffusion_rs_sys::sd_ctx_t;

mod native;

use native::Opt;
use native::SdResult as NativeResult;
use native::Tensor;
use native::TensorView;
use native::status_error;

/// Specify the range function
pub use diffusion_rs_sys::rng_type_t as RngFunction;

/// Sampling methods
pub use diffusion_rs_sys::sample_method_t as SampleMethod;

/// Denoiser sigma schedule
pub use diffusion_rs_sys::scheduler_t as Scheduler;

/// Prediction override
pub use diffusion_rs_sys::prediction_t as Prediction;

/// Weight type
pub use diffusion_rs_sys::sd_type_t as WeightType;

/// Preview mode
pub use diffusion_rs_sys::preview_t as PreviewType;

/// Lora mode
pub use diffusion_rs_sys::lora_apply_mode_t as LoraModeType;

/// Hires mode
pub use diffusion_rs_sys::sd_hires_upscaler_t as Upscaler;

/// Log level reported by stable-diffusion.cpp
pub use diffusion_rs_sys::sd_log_level_t as LogLevel;

static VALID_EXT: [&str; 3] = ["gguf", "safetensors", "pt"];
const SAMPLE_METHODS: [SampleMethod; SampleMethod::SAMPLE_METHOD_COUNT as usize] = [
    SampleMethod::EULER_SAMPLE_METHOD,
    SampleMethod::EULER_A_SAMPLE_METHOD,
    SampleMethod::HEUN_SAMPLE_METHOD,
    SampleMethod::DPM2_SAMPLE_METHOD,
    SampleMethod::DPMPP2S_A_SAMPLE_METHOD,
    SampleMethod::DPMPP2M_SAMPLE_METHOD,
    SampleMethod::DPMPP2Mv2_SAMPLE_METHOD,
    SampleMethod::IPNDM_SAMPLE_METHOD,
    SampleMethod::IPNDM_V_SAMPLE_METHOD,
    SampleMethod::LCM_SAMPLE_METHOD,
    SampleMethod::DDIM_TRAILING_SAMPLE_METHOD,
    SampleMethod::TCD_SAMPLE_METHOD,
    SampleMethod::RES_MULTISTEP_SAMPLE_METHOD,
    SampleMethod::RES_2S_SAMPLE_METHOD,
    SampleMethod::ER_SDE_SAMPLE_METHOD,
    SampleMethod::EULER_CFG_PP_SAMPLE_METHOD,
    SampleMethod::EULER_A_CFG_PP_SAMPLE_METHOD,
    SampleMethod::EULER_GE_SAMPLE_METHOD,
    SampleMethod::DPMPP2M_SDE_SAMPLE_METHOD,
    SampleMethod::DPMPP2M_SDE_BT_SAMPLE_METHOD,
    SampleMethod::LMS_SAMPLE_METHOD,
];
const SCHEDULERS: [Scheduler; Scheduler::SCHEDULER_COUNT as usize] = [
    Scheduler::DISCRETE_SCHEDULER,
    Scheduler::KARRAS_SCHEDULER,
    Scheduler::EXPONENTIAL_SCHEDULER,
    Scheduler::AYS_SCHEDULER,
    Scheduler::GITS_SCHEDULER,
    Scheduler::SGM_UNIFORM_SCHEDULER,
    Scheduler::SIMPLE_SCHEDULER,
    Scheduler::SMOOTHSTEP_SCHEDULER,
    Scheduler::KL_OPTIMAL_SCHEDULER,
    Scheduler::LCM_SCHEDULER,
    Scheduler::BONG_TANGENT_SCHEDULER,
    Scheduler::LTX2_SCHEDULER,
    Scheduler::LOGIT_NORMAL_SCHEDULER,
    Scheduler::FLUX2_SCHEDULER,
    Scheduler::FLUX_SCHEDULER,
    Scheduler::BETA_SCHEDULER,
    Scheduler::LLADA_IMAGE_SCHEDULER,
];
// The sd_type_t enum has gaps in its discriminants, so the list is shorter than SD_TYPE_COUNT.
const WEIGHT_TYPES: [WeightType; 37] = [
    WeightType::SD_TYPE_F32,
    WeightType::SD_TYPE_F16,
    WeightType::SD_TYPE_Q4_0,
    WeightType::SD_TYPE_Q4_1,
    WeightType::SD_TYPE_Q5_0,
    WeightType::SD_TYPE_Q5_1,
    WeightType::SD_TYPE_Q8_0,
    WeightType::SD_TYPE_Q8_1,
    WeightType::SD_TYPE_Q2_K,
    WeightType::SD_TYPE_Q3_K,
    WeightType::SD_TYPE_Q4_K,
    WeightType::SD_TYPE_Q5_K,
    WeightType::SD_TYPE_Q6_K,
    WeightType::SD_TYPE_Q8_K,
    WeightType::SD_TYPE_IQ2_XXS,
    WeightType::SD_TYPE_IQ2_XS,
    WeightType::SD_TYPE_IQ3_XXS,
    WeightType::SD_TYPE_IQ1_S,
    WeightType::SD_TYPE_IQ4_NL,
    WeightType::SD_TYPE_IQ3_S,
    WeightType::SD_TYPE_IQ2_S,
    WeightType::SD_TYPE_IQ4_XS,
    WeightType::SD_TYPE_I8,
    WeightType::SD_TYPE_I16,
    WeightType::SD_TYPE_I32,
    WeightType::SD_TYPE_I64,
    WeightType::SD_TYPE_F64,
    WeightType::SD_TYPE_IQ1_M,
    WeightType::SD_TYPE_BF16,
    WeightType::SD_TYPE_TQ1_0,
    WeightType::SD_TYPE_TQ2_0,
    WeightType::SD_TYPE_MXFP4,
    WeightType::SD_TYPE_NVFP4,
    WeightType::SD_TYPE_Q1_0,
    WeightType::SD_TYPE_Q2_0,
    WeightType::SD_TYPE_F8_E4M3,
    WeightType::SD_TYPE_F8_E5M2,
];
// Keep these assertions in sync with stable-diffusion.cpp so enum drift fails the build.
const _: [(); 0] = [(); SampleMethod::EULER_SAMPLE_METHOD as usize];
const _: [(); 1] = [(); SampleMethod::EULER_A_SAMPLE_METHOD as usize];
const _: [(); 2] = [(); SampleMethod::HEUN_SAMPLE_METHOD as usize];
const _: [(); 3] = [(); SampleMethod::DPM2_SAMPLE_METHOD as usize];
const _: [(); 4] = [(); SampleMethod::DPMPP2S_A_SAMPLE_METHOD as usize];
const _: [(); 5] = [(); SampleMethod::DPMPP2M_SAMPLE_METHOD as usize];
const _: [(); 6] = [(); SampleMethod::DPMPP2Mv2_SAMPLE_METHOD as usize];
const _: [(); 7] = [(); SampleMethod::IPNDM_SAMPLE_METHOD as usize];
const _: [(); 8] = [(); SampleMethod::IPNDM_V_SAMPLE_METHOD as usize];
const _: [(); 9] = [(); SampleMethod::LCM_SAMPLE_METHOD as usize];
const _: [(); 10] = [(); SampleMethod::DDIM_TRAILING_SAMPLE_METHOD as usize];
const _: [(); 11] = [(); SampleMethod::TCD_SAMPLE_METHOD as usize];
const _: [(); 12] = [(); SampleMethod::RES_MULTISTEP_SAMPLE_METHOD as usize];
const _: [(); 13] = [(); SampleMethod::RES_2S_SAMPLE_METHOD as usize];
const _: [(); 14] = [(); SampleMethod::ER_SDE_SAMPLE_METHOD as usize];
const _: [(); 15] = [(); SampleMethod::EULER_CFG_PP_SAMPLE_METHOD as usize];
const _: [(); 16] = [(); SampleMethod::EULER_A_CFG_PP_SAMPLE_METHOD as usize];
const _: [(); 17] = [(); SampleMethod::EULER_GE_SAMPLE_METHOD as usize];
const _: [(); 18] = [(); SampleMethod::DPMPP2M_SDE_SAMPLE_METHOD as usize];
const _: [(); 19] = [(); SampleMethod::DPMPP2M_SDE_BT_SAMPLE_METHOD as usize];
const _: [(); 20] = [(); SampleMethod::LMS_SAMPLE_METHOD as usize];
const _: [(); 21] = [(); SampleMethod::SAMPLE_METHOD_COUNT as usize];
const _: [(); 0] = [(); Scheduler::DISCRETE_SCHEDULER as usize];
const _: [(); 1] = [(); Scheduler::KARRAS_SCHEDULER as usize];
const _: [(); 2] = [(); Scheduler::EXPONENTIAL_SCHEDULER as usize];
const _: [(); 3] = [(); Scheduler::AYS_SCHEDULER as usize];
const _: [(); 4] = [(); Scheduler::GITS_SCHEDULER as usize];
const _: [(); 5] = [(); Scheduler::SGM_UNIFORM_SCHEDULER as usize];
const _: [(); 6] = [(); Scheduler::SIMPLE_SCHEDULER as usize];
const _: [(); 7] = [(); Scheduler::SMOOTHSTEP_SCHEDULER as usize];
const _: [(); 8] = [(); Scheduler::KL_OPTIMAL_SCHEDULER as usize];
const _: [(); 9] = [(); Scheduler::LCM_SCHEDULER as usize];
const _: [(); 10] = [(); Scheduler::BONG_TANGENT_SCHEDULER as usize];
const _: [(); 11] = [(); Scheduler::LTX2_SCHEDULER as usize];
const _: [(); 12] = [(); Scheduler::LOGIT_NORMAL_SCHEDULER as usize];
const _: [(); 13] = [(); Scheduler::FLUX2_SCHEDULER as usize];
const _: [(); 14] = [(); Scheduler::FLUX_SCHEDULER as usize];
const _: [(); 15] = [(); Scheduler::BETA_SCHEDULER as usize];
const _: [(); 16] = [(); Scheduler::LLADA_IMAGE_SCHEDULER as usize];
const _: [(); 17] = [(); Scheduler::SCHEDULER_COUNT as usize];
const _: [(); 0] = [(); WeightType::SD_TYPE_F32 as usize];
const _: [(); 1] = [(); WeightType::SD_TYPE_F16 as usize];
const _: [(); 2] = [(); WeightType::SD_TYPE_Q4_0 as usize];
const _: [(); 3] = [(); WeightType::SD_TYPE_Q4_1 as usize];
const _: [(); 6] = [(); WeightType::SD_TYPE_Q5_0 as usize];
const _: [(); 7] = [(); WeightType::SD_TYPE_Q5_1 as usize];
const _: [(); 8] = [(); WeightType::SD_TYPE_Q8_0 as usize];
const _: [(); 9] = [(); WeightType::SD_TYPE_Q8_1 as usize];
const _: [(); 10] = [(); WeightType::SD_TYPE_Q2_K as usize];
const _: [(); 11] = [(); WeightType::SD_TYPE_Q3_K as usize];
const _: [(); 12] = [(); WeightType::SD_TYPE_Q4_K as usize];
const _: [(); 13] = [(); WeightType::SD_TYPE_Q5_K as usize];
const _: [(); 14] = [(); WeightType::SD_TYPE_Q6_K as usize];
const _: [(); 15] = [(); WeightType::SD_TYPE_Q8_K as usize];
const _: [(); 16] = [(); WeightType::SD_TYPE_IQ2_XXS as usize];
const _: [(); 17] = [(); WeightType::SD_TYPE_IQ2_XS as usize];
const _: [(); 18] = [(); WeightType::SD_TYPE_IQ3_XXS as usize];
const _: [(); 19] = [(); WeightType::SD_TYPE_IQ1_S as usize];
const _: [(); 20] = [(); WeightType::SD_TYPE_IQ4_NL as usize];
const _: [(); 21] = [(); WeightType::SD_TYPE_IQ3_S as usize];
const _: [(); 22] = [(); WeightType::SD_TYPE_IQ2_S as usize];
const _: [(); 23] = [(); WeightType::SD_TYPE_IQ4_XS as usize];
const _: [(); 24] = [(); WeightType::SD_TYPE_I8 as usize];
const _: [(); 25] = [(); WeightType::SD_TYPE_I16 as usize];
const _: [(); 26] = [(); WeightType::SD_TYPE_I32 as usize];
const _: [(); 27] = [(); WeightType::SD_TYPE_I64 as usize];
const _: [(); 28] = [(); WeightType::SD_TYPE_F64 as usize];
const _: [(); 29] = [(); WeightType::SD_TYPE_IQ1_M as usize];
const _: [(); 30] = [(); WeightType::SD_TYPE_BF16 as usize];
const _: [(); 34] = [(); WeightType::SD_TYPE_TQ1_0 as usize];
const _: [(); 35] = [(); WeightType::SD_TYPE_TQ2_0 as usize];
const _: [(); 39] = [(); WeightType::SD_TYPE_MXFP4 as usize];
const _: [(); 40] = [(); WeightType::SD_TYPE_NVFP4 as usize];
const _: [(); 41] = [(); WeightType::SD_TYPE_Q1_0 as usize];
const _: [(); 42] = [(); WeightType::SD_TYPE_Q2_0 as usize];
const _: [(); 43] = [(); WeightType::SD_TYPE_F8_E4M3 as usize];
const _: [(); 44] = [(); WeightType::SD_TYPE_F8_E5M2 as usize];
const _: [(); 45] = [(); WeightType::SD_TYPE_COUNT as usize];
type SdLogger = dyn Fn(LogLevel, &str) + Send + Sync + 'static;
static SD_LOGGER: OnceLock<RwLock<Option<Arc<SdLogger>>>> = OnceLock::new();
static SAMPLER_NAMES: OnceLock<Vec<String>> = OnceLock::new();
static SCHEDULER_NAMES: OnceLock<Vec<String>> = OnceLock::new();
static WEIGHT_TYPE_NAMES: OnceLock<Vec<String>> = OnceLock::new();

fn sd_logger() -> &'static RwLock<Option<Arc<SdLogger>>> {
    SD_LOGGER.get_or_init(|| RwLock::new(None))
}

fn native_name(ptr: *const c_char) -> Option<String> {
    if ptr.is_null() {
        None
    } else {
        Some(
            unsafe { CStr::from_ptr(ptr) }
                .to_string_lossy()
                .into_owned(),
        )
    }
}

fn native_sampler_name(sample_method: SampleMethod) -> Option<String> {
    native_name(unsafe { sd_sample_method_name(sample_method) })
}

fn native_scheduler_name(scheduler: Scheduler) -> Option<String> {
    native_name(unsafe { sd_scheduler_name(scheduler) })
}

fn native_weight_type_name(weight_type: WeightType) -> Option<String> {
    native_name(unsafe { sd_type_name(weight_type) })
}

/// Return the stable-diffusion.cpp name for a weight type.
pub fn weight_type_name(weight_type: WeightType) -> Option<&'static str> {
    WEIGHT_TYPES
        .iter()
        .position(|candidate| *candidate == weight_type)
        .and_then(|index| weight_type_names().get(index))
        .map(String::as_str)
}

/// Return all weight type names exposed by stable-diffusion.cpp.
pub fn weight_type_names() -> &'static [String] {
    WEIGHT_TYPE_NAMES.get_or_init(|| {
        WEIGHT_TYPES
            .iter()
            .map(|weight_type| {
                native_weight_type_name(*weight_type)
                    .expect("stable-diffusion.cpp returned a null weight type name")
            })
            .collect()
    })
}

/// Return the stable-diffusion.cpp name for a sampler.
pub fn sampler_name(sample_method: SampleMethod) -> Option<&'static str> {
    SAMPLE_METHODS
        .iter()
        .position(|candidate| *candidate == sample_method)
        .and_then(|index| sampler_names().get(index))
        .map(String::as_str)
}

/// Look up a sampler by its stable-diffusion.cpp name (case-insensitive).
pub fn sampler_from_name(name: &str) -> Option<SampleMethod> {
    let name = name.to_ascii_lowercase();
    sampler_names()
        .iter()
        .position(|candidate| candidate.eq_ignore_ascii_case(&name))
        .map(|index| SAMPLE_METHODS[index])
}

/// Look up a scheduler by its stable-diffusion.cpp name (case-insensitive).
pub fn scheduler_from_name(name: &str) -> Option<Scheduler> {
    let name = name.to_ascii_lowercase();
    scheduler_names()
        .iter()
        .position(|candidate| candidate.eq_ignore_ascii_case(&name))
        .map(|index| SCHEDULERS[index])
}

/// Look up a weight type by its stable-diffusion.cpp name (case-insensitive).
pub fn weight_type_from_name(name: &str) -> Option<WeightType> {
    let name = name.to_ascii_lowercase();
    weight_type_names()
        .iter()
        .position(|candidate| candidate.eq_ignore_ascii_case(&name))
        .map(|index| WEIGHT_TYPES[index])
}

/// Return the stable-diffusion.cpp name for a scheduler.
pub fn scheduler_name(scheduler: Scheduler) -> Option<&'static str> {
    SCHEDULERS
        .iter()
        .position(|candidate| *candidate == scheduler)
        .and_then(|index| scheduler_names().get(index))
        .map(String::as_str)
}

/// Return all sampler names exposed by stable-diffusion.cpp.
pub fn sampler_names() -> &'static [String] {
    SAMPLER_NAMES.get_or_init(|| {
        SAMPLE_METHODS
            .iter()
            .map(|sample_method| {
                native_sampler_name(*sample_method)
                    .expect("stable-diffusion.cpp returned a null sampler name")
            })
            .collect()
    })
}

/// Return all scheduler names exposed by stable-diffusion.cpp.
pub fn scheduler_names() -> &'static [String] {
    SCHEDULER_NAMES.get_or_init(|| {
        SCHEDULERS
            .iter()
            .map(|scheduler| {
                native_scheduler_name(*scheduler)
                    .expect("stable-diffusion.cpp returned a null scheduler name")
            })
            .collect()
    })
}

/// Wire name accepted by `hires.upscaler`.
///
/// The bound `sd_hires_upscaler_name()` helper returns display names, while the
/// option parser expects these snake_case wire names.
fn upscaler_wire_name(upscaler: Upscaler) -> &'static str {
    const NAMES: [&str; Upscaler::SD_HIRES_UPSCALER_COUNT as usize] = [
        "none",
        "latent",
        "latent_nearest",
        "latent_nearest_exact",
        "latent_antialiased",
        "latent_bicubic",
        "latent_bicubic_antialiased",
        "lanczos",
        "nearest",
        "model",
    ];
    NAMES.get(upscaler as usize).copied().unwrap_or("none")
}

/// Wire name accepted by `vae_format`.
fn vae_format_wire_name(format: sd_vae_format_t) -> Option<&'static str> {
    match format {
        sd_vae_format_t::SD_VAE_FORMAT_AUTO => Some("auto"),
        sd_vae_format_t::SD_VAE_FORMAT_FLUX => Some("flux"),
        sd_vae_format_t::SD_VAE_FORMAT_SD3 => Some("sd3"),
        sd_vae_format_t::SD_VAE_FORMAT_FLUX2 => Some("flux2"),
        sd_vae_format_t::SD_VAE_FORMAT_WAN => Some("wan"),
        _ => None,
    }
}

/// Wire name accepted by `cache.mode`.
fn cache_mode_wire_name(mode: sd_cache_mode_t) -> Option<&'static str> {
    match mode {
        sd_cache_mode_t::SD_CACHE_DISABLED => Some("disabled"),
        sd_cache_mode_t::SD_CACHE_EASYCACHE => Some("easycache"),
        sd_cache_mode_t::SD_CACHE_UCACHE => Some("ucache"),
        sd_cache_mode_t::SD_CACHE_DBCACHE => Some("dbcache"),
        sd_cache_mode_t::SD_CACHE_TAYLORSEER => Some("taylorseer"),
        sd_cache_mode_t::SD_CACHE_CACHE_DIT => Some("cache_dit"),
        sd_cache_mode_t::SD_CACHE_SPECTRUM => Some("spectrum"),
        _ => None,
    }
}

/// Wire name accepted by the preview registration call.
fn preview_mode_wire_name(mode: PreviewType) -> &'static str {
    match mode {
        PreviewType::PREVIEW_PROJ => "proj",
        PreviewType::PREVIEW_TAE => "tae",
        PreviewType::PREVIEW_VAE => "vae",
        _ => "none",
    }
}

fn cstring(value: &str) -> CString {
    CString::new(value).expect("string values never contain NUL bytes")
}

#[repr(i32)]
#[derive(Debug, Copy, Clone, Hash, PartialEq, Eq)]
/// Cancellation mode for an active generation.
pub enum GenerationCancelMode {
    /// Stop the current generation as soon as possible.
    All = sd_cancel_mode_t::SD_CANCEL_ALL as i32,
    /// Finish the current image sample, then skip remaining batch latents.
    NewLatents = sd_cancel_mode_t::SD_CANCEL_NEW_LATENTS as i32,
    /// Clear a pending cancellation request.
    Reset = sd_cancel_mode_t::SD_CANCEL_RESET as i32,
}

impl From<GenerationCancelMode> for sd_cancel_mode_t {
    fn from(value: GenerationCancelMode) -> Self {
        match value {
            GenerationCancelMode::All => sd_cancel_mode_t::SD_CANCEL_ALL,
            GenerationCancelMode::NewLatents => sd_cancel_mode_t::SD_CANCEL_NEW_LATENTS,
            GenerationCancelMode::Reset => sd_cancel_mode_t::SD_CANCEL_RESET,
        }
    }
}

#[derive(Debug)]
struct GenerationCancelState {
    ctx: Mutex<usize>,
    mode: AtomicI32,
}

impl Default for GenerationCancelState {
    fn default() -> Self {
        Self {
            ctx: Mutex::new(0),
            mode: AtomicI32::new(GenerationCancelMode::Reset as i32),
        }
    }
}

impl GenerationCancelState {
    fn attach(&self, ctx: *mut sd_ctx_t) {
        *self.ctx.lock().unwrap() = ctx as usize;
    }

    unsafe fn free_attached(&self, ctx: *mut sd_ctx_t) {
        let mut guard = self.ctx.lock().unwrap();
        if *guard == ctx as usize {
            *guard = 0;
        }
        if ctx.is_null() {
            return;
        }
        unsafe {
            sd_ctx_free(ctx);
        }
    }

    fn set_mode(&self, mode: GenerationCancelMode) -> bool {
        let guard = self.ctx.lock().unwrap();
        let ctx = *guard as *mut sd_ctx_t;
        if ctx.is_null() {
            return false;
        }
        self.mode.store(mode as i32, Ordering::SeqCst);
        unsafe {
            sd_cancel_generation(ctx, mode.into());
        }
        true
    }

    fn reset(&self) -> bool {
        self.set_mode(GenerationCancelMode::Reset)
    }

    fn mode(&self) -> GenerationCancelMode {
        match self.mode.load(Ordering::SeqCst) {
            value if value == GenerationCancelMode::All as i32 => GenerationCancelMode::All,
            value if value == GenerationCancelMode::NewLatents as i32 => {
                GenerationCancelMode::NewLatents
            }
            _ => GenerationCancelMode::Reset,
        }
    }
}

#[derive(Debug, Clone)]
/// Cloneable handle that can cancel an active generation from another thread.
pub struct GenerationCancelHandle {
    state: Arc<GenerationCancelState>,
}

impl GenerationCancelHandle {
    /// Stop the current generation as soon as possible.
    pub fn cancel(&self) -> bool {
        self.set_mode(GenerationCancelMode::All)
    }

    /// Finish the current image sample, then skip remaining batch latents.
    pub fn cancel_new_latents(&self) -> bool {
        self.set_mode(GenerationCancelMode::NewLatents)
    }

    /// Clear a pending cancellation request.
    pub fn reset(&self) -> bool {
        self.set_mode(GenerationCancelMode::Reset)
    }

    /// Forward a cancellation mode to the active native context.
    pub fn set_mode(&self, mode: GenerationCancelMode) -> bool {
        self.state.set_mode(mode)
    }
}

unsafe extern "C" fn sd_log_callback(
    level: sd_log_level_t,
    text: *const c_char,
    _data: *mut c_void,
) {
    let logger = {
        let guard = sd_logger().read().unwrap();
        guard.as_ref().cloned()
    };

    let Some(logger) = logger else {
        return;
    };

    let message = unsafe {
        if text.is_null() {
            None
        } else {
            Some(CStr::from_ptr(text).to_string_lossy())
        }
    };

    let _ = catch_unwind(AssertUnwindSafe(|| {
        logger(level, message.as_deref().unwrap_or(""))
    }));
}

/// Install a process-global stable-diffusion.cpp logger callback.
///
/// The callback may be invoked from native worker threads and remains active
/// until replaced or cleared with [clear_sd_logger].
pub fn set_sd_logger<F>(logger: F)
where
    F: Fn(LogLevel, &str) + Send + Sync + 'static,
{
    {
        let mut guard = sd_logger().write().unwrap();
        *guard = Some(Arc::new(logger));
    }

    unsafe {
        sd_set_log_callback(Some(sd_log_callback), null_mut(), false);
    }
}

/// Remove the process-global stable-diffusion.cpp logger callback.
pub fn clear_sd_logger() {
    {
        let mut guard = sd_logger().write().unwrap();
        *guard = None;
    }

    unsafe {
        sd_set_log_callback(None, null_mut(), false);
    }
}

/// Sampling-stage progress payload reported by `stable-diffusion.cpp`.
#[derive(Debug, Clone, PartialEq)]
pub struct SamplingProgress {
    /// 1-based sampling pass counter within the current request (continues across batch images).
    pub sample_pass: i32,
    /// Duration of the completed logical step in seconds (`0.0` at the start of a pass).
    pub step_seconds: f32,
    /// Denoised preview frames decoded for this step (empty if not requested or not emitted).
    pub denoised: Vec<RgbImage>,
    /// Noisy preview frames decoded for this step (empty if not requested or not emitted).
    pub noisy: Vec<RgbImage>,
}

/// Weight-loading progress payload reported by `stable-diffusion.cpp`.
#[derive(Debug, Clone, PartialEq)]
pub struct LoadingProgress {
    /// Total bytes processed so far.
    pub bytes_processed: u64,
    /// Elapsed loading time in seconds.
    pub elapsed_seconds: f32,
}

/// Stage-specific payload attached to a [Progress] event.
#[derive(Debug, Clone, PartialEq)]
pub enum ProgressStageData {
    /// Payload for `"sampling"` progress events.
    Sampling(SamplingProgress),
    /// Payload for counted `"loading"` progress events.
    Loading(LoadingProgress),
}

#[allow(unused)]
#[derive(Debug, Clone, PartialEq)]
/// Progress event returned from [gen_img_with_progress], [gen_video_with_progress],
/// [gen_img_with_ext_progress], and [gen_video_with_ext_progress].
pub struct Progress {
    pub stage: String,
    pub detail: String,
    pub unit: String,
    pub completed: i64,
    pub total: Option<i64>,
    /// Elapsed seconds for this event (`step_seconds` for sampling, `elapsed_seconds` for
    /// counted loading, or the wall-clock delta since the previous event otherwise).
    pub time: f32,
    /// Optional stage-specific payload (`Some(ProgressStageData::Sampling(..))` for `"sampling"`,
    /// `Some(ProgressStageData::Loading(..))` for counted `"loading"`, `None` otherwise).
    pub stage_data: Option<ProgressStageData>,
}

impl Progress {
    /// Returns the sampling payload if this is a `"sampling"` event with stage data.
    pub fn sampling(&self) -> Option<&SamplingProgress> {
        match &self.stage_data {
            Some(ProgressStageData::Sampling(sampling)) => Some(sampling),
            _ => None,
        }
    }

    /// Returns the loading payload if this is a counted `"loading"` event with stage data.
    pub fn loading(&self) -> Option<&LoadingProgress> {
        match &self.stage_data {
            Some(ProgressStageData::Loading(loading)) => Some(loading),
            _ => None,
        }
    }

    /// Returns the 1-based sampling pass number if this is a sampling event.
    pub fn sample_pass(&self) -> Option<i32> {
        self.sampling().map(|sampling| sampling.sample_pass)
    }
}

#[allow(unused)]
#[derive(Debug, Clone, PartialEq)]
/// Owned PCM audio buffer returned by video generation progress events.
pub struct AudioBuffer {
    pub sample_rate: u32,
    pub channels: u32,
    pub samples: Vec<f32>,
}

#[allow(unused)]
#[derive(Debug, Clone, PartialEq)]
pub struct Video {
    pub frames: Vec<InputImage>,
    pub fps: i32,
    pub audio: Option<AudioBuffer>,
}

#[allow(unused)]
#[derive(Debug)]
pub enum ExtProgress {
    Progress(Progress),
    Preview(RgbImage),
    PreviewFrames(Vec<RgbImage>),
    FinalImage(RgbImage),
    FinalFrames(Vec<RgbImage>),
    FinalFramesWithAudio(Vec<RgbImage>, AudioBuffer),
}

#[non_exhaustive]
#[derive(Error, Debug)]
/// Error that can occurs while forwarding models
pub enum DiffusionError {
    #[error("The underling stablediffusion.cpp function returned NULL")]
    Forward,
    #[error("Failed to initialize the stable-diffusion.cpp context")]
    ContextInit,
    #[error("Generation was cancelled")]
    Cancelled,
    #[error(transparent)]
    StoreImages(#[from] ImageError),
    #[error(transparent)]
    Io(#[from] std::io::Error),
    #[error("The underling upscaler model returned a NULL image")]
    Upscaler,
    #[error("Failed to allocate a native stable-diffusion.cpp string")]
    NativeString,
    #[error(transparent)]
    Utf8(#[from] std::ffi::IntoStringError),
    #[error("stable-diffusion.cpp returned {status:?} while trying to {context}: {detail}")]
    Native {
        status: diffusion_rs_sys::sd_status_t,
        context: String,
        detail: String,
    },
}

#[repr(i32)]
#[non_exhaustive]
#[derive(Debug, Default, Copy, Clone, Hash, PartialEq, Eq)]
/// Ignore the lower X layers of CLIP network
pub enum ClipSkip {
    /// Will be [ClipSkip::None] for SD1.x, [ClipSkip::OneLayer] for SD2.x
    #[default]
    Unspecified = 0,
    None = 1,
    OneLayer = 2,
}

#[derive(Debug, Clone, PartialEq)]
/// Image source used by generation configs
pub enum InputImage {
    Path(PathBuf),
    Image(RgbImage),
}

impl Default for InputImage {
    fn default() -> Self {
        Self::Path(PathBuf::new())
    }
}

impl From<PathBuf> for InputImage {
    fn from(value: PathBuf) -> Self {
        Self::Path(value)
    }
}

impl From<&Path> for InputImage {
    fn from(value: &Path) -> Self {
        Self::Path(value.to_path_buf())
    }
}

impl From<&str> for InputImage {
    fn from(value: &str) -> Self {
        Self::Path(PathBuf::from(value))
    }
}

impl From<String> for InputImage {
    fn from(value: String) -> Self {
        Self::Path(PathBuf::from(value))
    }
}

impl From<RgbImage> for InputImage {
    fn from(value: RgbImage) -> Self {
        Self::Image(value)
    }
}

impl InputImage {
    fn is_present(&self) -> bool {
        match self {
            Self::Path(path) => !path.as_os_str().is_empty(),
            Self::Image(_) => true,
        }
    }
}

type EmbeddingsStorage = (PathBuf, Vec<(CLibString, CLibPath)>, Vec<sd_embedding_t>);
type LoraStorage = Vec<(CLibPath, LoraSpec)>;

/// Specify the instructions for a Lora model
#[derive(Default, Debug, Clone)]
pub struct LoraSpec {
    pub file_name: String,
    pub is_high_noise: bool,
    pub multiplier: f32,
}

/// Parameters for Spectrum Caching
#[derive(Builder, Debug, Clone)]
pub struct SpectrumCacheParams {
    /// Chebyshev vs Taylor blend weight (0=Taylor, 1=Chebyshev)
    #[builder(default = "0.40")]
    w: f32,

    /// Chebyshev polynomial degree
    #[builder(default = "3")]
    m: i32,

    /// Ridge regression regularization
    #[builder(default = "1.0")]
    lam: f32,

    /// Initial window size (compute every N steps)
    #[builder(default = "2")]
    window: i32,

    /// Window growth per computed step after warmup
    #[builder(default = "0.50")]
    flex: f32,

    /// Steps to always compute before caching starts
    #[builder(default = "4")]
    warmup: i32,

    /// Stop caching at this fraction of total steps
    #[builder(default = "0.9")]
    stop: f32,

    #[builder(default = "-1")]
    max_cached_steps: i32,

    #[builder(default = "-1")]
    max_continuous_cached_steps: i32,
}

/// Parameters for UCache
#[derive(Builder, Debug, Clone)]
pub struct UCacheParams {
    /// Error threshold for reuse decision
    #[builder(default = "1.0")]
    threshold: f32,

    /// Start caching at this percent of steps
    #[builder(default = "0.15")]
    start: f32,

    /// Stop caching at this percent of steps
    #[builder(default = "0.95")]
    end: f32,

    /// Error decay rate (0-1)
    #[builder(default = "1.0")]
    decay: f32,

    /// Scale threshold by output norm
    #[builder(default = "true")]
    relative: bool,

    /// Reset error after computing
    /// true: Resets accumulated error after each computed step. More aggressive caching, works well with most samplers.
    /// false: Keeps error accumulated. More conservative, recommended for euler_a sampler
    #[builder(default = "true")]
    reset: bool,

    #[builder(default = "-1")]
    max_cached_steps: i32,

    #[builder(default = "-1")]
    max_continuous_cached_steps: i32,
}

/// Parameters for Easy Cache
#[derive(Builder, Debug, Clone)]
pub struct EasyCacheParams {
    /// Error threshold for reuse decision
    #[builder(default = "0.2")]
    threshold: f32,

    /// Start caching at this percent of steps
    #[builder(default = "0.15")]
    start: f32,

    /// Stop caching at this percent of steps
    #[builder(default = "0.95")]
    end: f32,

    #[builder(default = "-1")]
    max_cached_steps: i32,

    #[builder(default = "-1")]
    max_continuous_cached_steps: i32,
}

/// Parameters for Db Cache
#[derive(Builder, Debug, Clone)]
pub struct DbCacheParams {
    /// Front blocks to always compute
    #[builder(default = "8")]
    fn_blocks: i32,

    /// Back blocks to always compute
    #[builder(default = "0")]
    bn_blocks: i32,

    /// L1 residual difference threshold
    #[builder(default = "0.08")]
    threshold: f32,

    /// Steps before caching starts
    #[builder(default = "8")]
    warmup: i32,

    /// Steps Computation Mask controls which steps can be cached
    /// E.g.: "1,1,1,1,0,0,1,0,0,0,1,0,0,0,1,0,0,0,1,1"
    /// where 1 means compute, 0 means cache
    #[builder(default = "CLibString::default()")]
    scm_mask: CLibString,

    /// Scm Policy
    #[builder(default = "ScmPolicy::default()")]
    scm_policy_dynamic: ScmPolicy,

    #[builder(default = "-1")]
    max_cached_steps: i32,

    #[builder(default = "-1")]
    max_continuous_cached_steps: i32,
}

/// Parameters for TaylorSeer caching.
#[derive(Builder, Debug, Clone)]
pub struct TaylorSeerCacheParams {
    #[builder(default = "1")]
    n_derivatives: i32,

    #[builder(default = "1")]
    skip_interval: i32,

    #[builder(default = "-1")]
    max_cached_steps: i32,

    #[builder(default = "-1")]
    max_continuous_cached_steps: i32,
}

/// Steps Computation Mask Policy controls when to cache steps
#[derive(Debug, Default, Clone)]
pub enum ScmPolicy {
    /// Always cache on cacheable steps
    Static,
    #[default]
    /// Check threshold before caching
    Dynamic,
}

/// Sampling parameters shared by image and video generation. They map onto the
/// `sample.*` / `high_noise_sample.*` option keys.
#[derive(Builder, Debug, Clone)]
#[builder(
    setter(into, strip_option),
    build_fn(error = "ConfigBuilderError", validate = "Self::validate")
)]
pub struct SampleParams {
    /// Sampling method (`None` defers to `stable-diffusion.cpp`'s model default)
    #[builder(default)]
    sampling_method: Option<SampleMethod>,

    /// Number of sample steps (`None` defers to `stable-diffusion.cpp`'s default)
    #[builder(default)]
    steps: Option<i32>,

    /// eta in DDIM, only for DDIM/TCD/res_multistep/res_2s (`None` defers to `stable-diffusion.cpp`'s default)
    #[builder(default)]
    eta: Option<f32>,

    /// Denoiser sigma schedule (`None` defers to `stable-diffusion.cpp`'s model/sampler default)
    #[builder(default)]
    scheduler: Option<Scheduler>,

    /// Custom sigma values for the sampler (overrides the scheduler schedule)
    #[builder(default)]
    sigmas: Option<Vec<f32>>,

    /// Unconditional guidance scale (`None` defers to `stable-diffusion.cpp`'s model default)
    #[builder(default)]
    cfg_scale: Option<f32>,

    /// Image conditioning guidance scale (`None` or non-finite defers to `stable-diffusion.cpp`'s default)
    #[builder(default)]
    img_cfg_scale: Option<f32>,

    /// Distilled guidance scale for models with guidance input (`None` defers to `stable-diffusion.cpp`'s default)
    #[builder(default)]
    guidance: Option<f32>,

    /// skip layer guidance (SLG) scale, only for DiT models (`None` defers to `stable-diffusion.cpp`'s default)
    #[builder(default)]
    slg_scale: Option<f32>,

    /// Layers to skip for SLG steps (`None` defers to `stable-diffusion.cpp`'s default)
    #[builder(default)]
    skip_layer: Option<Vec<i32>>,

    /// SLG enabling point (`None` defers to `stable-diffusion.cpp`'s default)
    #[builder(default)]
    skip_layer_start: Option<f32>,

    /// SLG disabling point (`None` defers to `stable-diffusion.cpp`'s default)
    #[builder(default)]
    skip_layer_end: Option<f32>,
}

impl SampleParamsBuilder {
    fn validate(&self) -> Result<(), ConfigBuilderError> {
        if let Some(Some(steps)) = self.steps
            && steps <= 0
        {
            return Err(ConfigBuilderError::ValidationError(
                "steps must be greater than 0".to_owned(),
            ));
        }
        Ok(())
    }
}

impl Default for SampleParams {
    fn default() -> Self {
        SampleParamsBuilder::default().build().unwrap()
    }
}

/// Hires parameters
#[derive(Builder, Debug, Clone)]
pub struct HiresParams {
    /// highres fix target width, 0 to use scale (default: 0)
    #[builder(default = "0")]
    width: i32,
    /// highres fix target height, 0 to use scale (default: 0)
    #[builder(default = "0")]
    height: i32,
    /// highres fix target width, 0 to use scale (default: 0)
    #[builder(default = "0")]
    steps: i32,
    /// highres fix upscaler tile size, reserved for model-backed upscalers (default: 128)
    #[builder(default = "128")]
    upscale_tile_size: i32,
    /// highres fix scale when sizes is not set (default: 2.0)
    #[builder(default = "2.0")]
    scale: f32,
    /// highres fix second pass denoising strength (default: 0.7)
    #[builder(default = "0.7")]
    denoising_strength: f32,

    /// Custom sigma values for the highres pass
    #[builder(default = "Default::default()")]
    custom_sigmas: Vec<f32>,
}

#[derive(Debug, Clone)]
struct CacheParams {
    mode: sd_cache_mode_t,
    reuse_threshold: f32,
    start_percent: f32,
    end_percent: f32,
    error_decay_rate: f32,
    use_relative_threshold: bool,
    reset_error_on_compute: bool,
    fn_compute_blocks: i32,
    bn_compute_blocks: i32,
    residual_diff_threshold: f32,
    max_warmup_steps: i32,
    max_cached_steps: i32,
    max_continuous_cached_steps: i32,
    taylorseer_n_derivatives: i32,
    taylorseer_skip_interval: i32,
    scm_policy_dynamic: bool,
    spectrum_w: f32,
    spectrum_m: i32,
    spectrum_lam: f32,
    spectrum_window_size: i32,
    spectrum_flex_window: f32,
    spectrum_warmup_steps: i32,
    spectrum_stop_percent: f32,
}

impl Default for CacheParams {
    fn default() -> Self {
        Self {
            mode: sd_cache_mode_t::SD_CACHE_DISABLED,
            reuse_threshold: f32::INFINITY,
            start_percent: 0.15,
            end_percent: 0.95,
            error_decay_rate: 1.0,
            use_relative_threshold: true,
            reset_error_on_compute: true,
            fn_compute_blocks: 8,
            bn_compute_blocks: 0,
            residual_diff_threshold: 0.08,
            max_warmup_steps: 8,
            max_cached_steps: -1,
            max_continuous_cached_steps: -1,
            taylorseer_n_derivatives: 1,
            taylorseer_skip_interval: 1,
            scm_policy_dynamic: true,
            spectrum_w: 0.4,
            spectrum_m: 3,
            spectrum_lam: 1.0,
            spectrum_window_size: 2,
            spectrum_flex_window: 0.5,
            spectrum_warmup_steps: 4,
            spectrum_stop_percent: 0.9,
        }
    }
}

fn apply_cache_params(
    opt: &Opt,
    cache: &CacheParams,
    scm_mask: Option<&CLibString>,
) -> Result<(), DiffusionError> {
    if cache.mode == sd_cache_mode_t::SD_CACHE_DISABLED {
        return Ok(());
    }
    if let Some(mode) = cache_mode_wire_name(cache.mode) {
        opt.set_str("cache.mode", &cstring(mode))?;
    }
    if let Some(scm_mask) = scm_mask {
        opt.set_str("cache.scm_mask", scm_mask.as_c_str())?;
    }
    if cache.reuse_threshold.is_finite() {
        opt.set_float("cache.reuse_threshold", cache.reuse_threshold as f64)?;
    }
    opt.set_float("cache.start_percent", cache.start_percent as f64)?;
    opt.set_float("cache.end_percent", cache.end_percent as f64)?;
    opt.set_float("cache.error_decay_rate", cache.error_decay_rate as f64)?;
    opt.set_bool("cache.use_relative_threshold", cache.use_relative_threshold)?;
    opt.set_bool("cache.reset_error_on_compute", cache.reset_error_on_compute)?;
    opt.set_int("cache.fn_compute_blocks", cache.fn_compute_blocks as i64)?;
    opt.set_int("cache.bn_compute_blocks", cache.bn_compute_blocks as i64)?;
    opt.set_float(
        "cache.residual_diff_threshold",
        cache.residual_diff_threshold as f64,
    )?;
    opt.set_int("cache.max_warmup_steps", cache.max_warmup_steps as i64)?;
    opt.set_int("cache.max_cached_steps", cache.max_cached_steps as i64)?;
    opt.set_int(
        "cache.max_continuous_cached_steps",
        cache.max_continuous_cached_steps as i64,
    )?;
    opt.set_int(
        "cache.taylorseer_n_derivatives",
        cache.taylorseer_n_derivatives as i64,
    )?;
    opt.set_int(
        "cache.taylorseer_skip_interval",
        cache.taylorseer_skip_interval as i64,
    )?;
    opt.set_bool("cache.scm_policy_dynamic", cache.scm_policy_dynamic)?;
    opt.set_float("cache.spectrum_w", cache.spectrum_w as f64)?;
    opt.set_int("cache.spectrum_m", cache.spectrum_m as i64)?;
    opt.set_float("cache.spectrum_lam", cache.spectrum_lam as f64)?;
    opt.set_int(
        "cache.spectrum_window_size",
        cache.spectrum_window_size as i64,
    )?;
    opt.set_float(
        "cache.spectrum_flex_window",
        cache.spectrum_flex_window as f64,
    )?;
    opt.set_int(
        "cache.spectrum_warmup_steps",
        cache.spectrum_warmup_steps as i64,
    )?;
    opt.set_float(
        "cache.spectrum_stop_percent",
        cache.spectrum_stop_percent as f64,
    )?;
    Ok(())
}

/// Config struct for a specific diffusion model
#[derive(Builder, Debug)]
#[builder(
    setter(into, strip_option),
    build_fn(error = "ConfigBuilderError", validate = "Self::validate")
)]
pub struct ModelConfig {
    /// Number of threads to use during computation (`None` defers to `stable-diffusion.cpp`'s physical core count).
    /// Values `<= 0` reset to `None`.
    #[builder(default, setter(custom))]
    n_threads: Option<i32>,

    /// Whether to memory-map model (default: false)
    #[builder(default = "false")]
    enable_mmap: bool,

    /// Place the weights in RAM to save VRAM, and automatically load them into VRAM when needed
    #[builder(default = "false")]
    offload_params_to_cpu: bool,

    /// Optional per-device VRAM budget in GiB for managed weights, runner buffers, and idle backend buffers.
    /// 0 (default) uses live free VRAM without an explicit budget; a positive value caps managed VRAM;
    /// a negative value reserves that many GiB of free VRAM.
    #[builder(default = "0.0")]
    max_vram: f32,

    /// Maximum VRAM assignment spec, overriding max_vram when set
    #[builder(default = "CLibString::default()")]
    max_vram_spec: CLibString,

    /// Enable asynchronous next-segment weight prefetch during segmented execution (default: true).
    #[builder(default = "true")]
    stream_layers: bool,

    /// Load all parameters eagerly when creating the model context.
    #[builder(default = "false")]
    eager_load: bool,

    /// Path to esrgan model. Upscale images after generate, just RealESRGAN_x4plus_anime_6B supported by now
    #[builder(default = "Default::default()")]
    upscale_model: Option<CLibPath>,

    /// Run the ESRGAN upscaler this many times (default 1)
    #[builder(default = "1")]
    upscale_repeats: i32,

    /// Tile size for ESRGAN upscaler (default 128)
    #[builder(default = "128")]
    upscale_tile_size: i32,

    /// Path to full model
    #[builder(default = "Default::default()")]
    model: CLibPath,

    /// Path to the standalone diffusion model
    #[builder(default = "Default::default()")]
    diffusion_model: CLibPath,

    /// Path to the unconditional diffusion model
    #[builder(default = "Default::default()")]
    uncond_diffusion_model: CLibPath,

    /// Path to the qwen2vl text encoder
    #[builder(default = "Default::default()")]
    llm: CLibPath,

    /// Path to the qwen2vl vit
    #[builder(default = "Default::default()")]
    llm_vision: CLibPath,

    /// Path to the clip-l text encoder
    #[builder(default = "Default::default()")]
    clip_l: CLibPath,

    /// Path to the clip-g text encoder
    #[builder(default = "Default::default()")]
    clip_g: CLibPath,

    /// Path to the clip-vision encoder
    #[builder(default = "Default::default()")]
    clip_vision: CLibPath,

    /// Path to the t5xxl text encoder
    #[builder(default = "Default::default()")]
    t5xxl: CLibPath,

    /// Path to vae
    #[builder(default = "Default::default()")]
    vae: CLibPath,

    /// Path to audio vae
    #[builder(default = "Default::default()")]
    audio_vae: CLibPath,

    /// Path to taesd. Using Tiny AutoEncoder for fast decoding (low quality)
    #[builder(default = "Default::default()")]
    taesd: CLibPath,

    /// Path to control net model
    #[builder(default = "Default::default()")]
    control_net: CLibPath,

    /// Path to embeddings
    #[builder(default = "Default::default()", setter(custom))]
    embeddings: EmbeddingsStorage,

    /// Path to embeddings connectors
    #[builder(default = "Default::default()")]
    embeddings_connectors: CLibPath,

    /// Path to PHOTOMAKER model
    #[builder(default = "Default::default()")]
    photo_maker: CLibPath,

    /// Path to PuLID Flux weights
    #[builder(default = "Default::default()")]
    pulid_weights: CLibPath,

    /// Path to PHOTOMAKER v2 id embed
    #[builder(default = "Default::default()")]
    pm_id_embed_path: CLibPath,

    /// Weight type. If not specified, the default is the type of the weight file
    #[builder(default = "WeightType::SD_TYPE_COUNT")]
    weight_type: WeightType,

    /// Per-tensor weight type rules in stable-diffusion.cpp format.
    #[builder(default = "CLibString::default()")]
    tensor_type_rules: CLibString,

    /// Lora model directory
    #[builder(default = "Default::default()", setter(custom))]
    lora_models: LoraStorage,

    /// Path to the standalone high noise diffusion model
    #[builder(default = "Default::default()")]
    high_noise_diffusion_model: CLibPath,

    /// Process vae in tiles to reduce memory usage (default: false)
    #[builder(default = "false")]
    vae_tiling: bool,

    /// Tile size for vae tiling (default: 0x0)
    #[builder(default = "(0,0)")]
    vae_tile_size: (i32, i32),

    /// Relative tile size for vae tiling, in fraction of image size if < 1, in number of tiles per dim if >=1 (overrides vae_tile_size)
    #[builder(default = "(0.,0.)")]
    vae_relative_tile_size: (f32, f32),

    /// Tile overlap for vae tiling, in fraction of tile size (default: 0.5)
    #[builder(default = "0.5")]
    vae_tile_overlap: f32,

    /// Enable temporal vae tiling
    #[builder(default = "false")]
    vae_temporal_tiling: bool,

    /// Extra vae tiling arguments, in backend-specific string format
    #[builder(default = "CLibString::default()")]
    vae_extra_tiling_args: CLibString,

    /// Preferred VAE format hint (default: auto)
    #[builder(default = "sd_vae_format_t::SD_VAE_FORMAT_AUTO")]
    vae_format: sd_vae_format_t,

    /// RNG (default: CUDA)
    #[builder(default = "RngFunction::CUDA_RNG")]
    rng: RngFunction,

    /// Sampler RNG. If [RngFunction::RNG_TYPE_COUNT] is used will default to rng value. (default: [RngFunction::RNG_TYPE_COUNT])",
    #[builder(default = "RngFunction::RNG_TYPE_COUNT")]
    sampler_rng_type: RngFunction,

    /// Denoiser sigma schedule (default: [Scheduler::SCHEDULER_COUNT]).
    /// Will default to [Scheduler::EXPONENTIAL_SCHEDULER] if a denoiser is already instantiated.
    /// Otherwise, [Scheduler::DISCRETE_SCHEDULER] is used.
    #[builder(default = "Scheduler::SCHEDULER_COUNT")]
    scheduler: Scheduler,

    /// Prediction type override (default: PREDICTION_COUNT)
    #[builder(default = "Prediction::PREDICTION_COUNT")]
    prediction: Prediction,

    /// Keep vae in cpu (for low vram) (default: false)
    #[builder(default = "false")]
    vae_on_cpu: bool,

    /// keep clip in cpu (for low vram) (default: false)
    #[builder(default = "false")]
    clip_on_cpu: bool,

    /// Keep controlnet in cpu (for low vram) (default: false)
    #[builder(default = "false")]
    control_net_cpu: bool,

    /// Use flash attention to reduce memory usage (model only).
    /// For most backends, it slows things down, but for cuda it generally speeds it up too. At the moment, it is only supported for some models and some backends (like cpu, cuda/rocm, metal).
    #[builder(default = "false")]
    diffusion_flash_attention: bool,

    /// Use flash attention to reduce memory usage.
    /// For most backends, it slows things down, but for cuda it generally speeds it up too. At the moment, it is only supported for some models and some backends (like cpu, cuda/rocm, metal).
    #[builder(default = "false")]
    flash_attention: bool,

    /// Disable dit mask for chroma
    #[builder(default = "false")]
    chroma_disable_dit_mask: bool,

    /// Enable t5 mask for chroma
    #[builder(default = "false")]
    chroma_enable_t5_mask: bool,

    /// t5 mask pad size of chroma
    #[builder(default = "1")]
    chroma_t5_mask_pad: i32,

    /// Use qwen image zero cond true optimization
    #[builder(default = "false")]
    use_qwen_image_zero_cond_true: bool,

    /// Use Conv2d direct in the diffusion model
    /// This might crash if it is not supported by the backend.
    #[builder(default = "false")]
    diffusion_conv_direct: bool,

    /// Use Conv2d direct in the vae model (should improve the performance)
    /// This might crash if it is not supported by the backend.
    #[builder(default = "false")]
    vae_conv_direct: bool,

    /// Force use of conv scale on sdxl vae
    #[builder(default = "false")]
    force_sdxl_vae_conv_scale: bool,

    /// Shift value for Flow models like SD3.x or WAN (default: auto)
    #[builder(default = "f32::INFINITY")]
    flow_shift: f32,

    /// Shift timestep for NitroFusion models, default: 0, recommended N for NitroSD-Realism around 250 and 500 for NitroSD-Vibrant
    #[builder(default = "0")]
    timestep_shift: i32,

    /// Prevents usage of taesd for decoding the final image
    #[builder(default = "false")]
    taesd_preview_only: bool,

    /// In auto mode, if the model weights contain any quantized parameters, the forward mode will be used; otherwise, merge will be used. Merge mode may have precision and compatibility issues with quantized parameters, but it usually offers faster inference speed and, in some cases, lower memory usage. Forward mode, on the other hand, is the opposite.
    #[builder(default = "LoraModeType::LORA_APPLY_AUTO")]
    lora_apply_mode: LoraModeType,

    /// Enable circular padding for convolutions
    #[builder(default = "false")]
    circular: bool,

    /// Enable circular RoPE wrapping on x-axis (width) only
    #[builder(default = "false")]
    circular_x: bool,

    /// Enable circular RoPE wrapping on y-axis (height) only
    #[builder(default = "false")]
    circular_y: bool,

    #[builder(default = "None", private)]
    upscaler_ctx: Option<*mut diffusion_rs_sys::sd_upscaler_t>,

    #[builder(default = "None", private)]
    diffusion_ctx: Option<*mut sd_ctx_t>,

    #[builder(default = "Arc::new(GenerationCancelState::default())", private)]
    cancel_state: Arc<GenerationCancelState>,

    /// Hires fix parameters and upscaler model.
    #[builder(default = "Self::hires_init()", setter(custom))]
    hires_params: (Upscaler, HiresParams, Option<CLibPath>),

    /// Extra parameters for sampling, currently used for SDXL sample params, in json string format
    #[builder(default = "CLibString::default()")]
    extra_sample_params: CLibString,

    /// Backend name for model computation
    #[builder(default = "CLibString::default()")]
    backend: CLibString,

    /// Backend name for parameter storage/loading
    #[builder(default = "CLibString::default()")]
    params_backend: CLibString,

    /// Multi-device weight split mode or per-module split assignments.
    #[builder(default = "CLibString::default()")]
    split_mode: CLibString,

    /// Automatically fit model execution to available device memory (default: true).
    #[builder(default = "true")]
    auto_fit: bool,

    /// Comma-separated RPC server list
    #[builder(default = "CLibString::default()")]
    rpc_servers: CLibString,

    /// Additional model-specific key/value arguments.
    #[builder(default = "CLibString::default()")]
    model_args: CLibString,

    /// Path to a Hugging Face `tokenizer.json`, or slot assignments such as
    /// `main=FILE,clip-l=FILE,clip-g=FILE`. A plain path is equivalent to `main=FILE`.
    /// Required for PiD and Lens; other models keep their embedded tokenizer when omitted.
    #[builder(default = "CLibString::default()")]
    tokenizer: CLibString,
}

impl ModelConfigBuilder {
    fn validate(&self) -> Result<(), ConfigBuilderError> {
        self.validate_model()
    }

    fn validate_model(&self) -> Result<(), ConfigBuilderError> {
        self.model
            .as_ref()
            .or(self.diffusion_model.as_ref())
            .map(|_| ())
            .ok_or(ConfigBuilderError::UninitializedField(
                "Model OR DiffusionModel must be valorized",
            ))
    }

    fn filter_valid_extensions(path: &Path) -> impl Iterator<Item = DirEntry> {
        WalkDir::new(path)
            .into_iter()
            .filter_map(|entry| entry.ok())
            .filter(|entry| {
                entry
                    .path()
                    .extension()
                    .and_then(|ext| ext.to_str())
                    .map(|ext_str| VALID_EXT.contains(&ext_str))
                    .unwrap_or(false)
            })
    }
    fn build_single_lora_storage(
        spec: &LoraSpec,
        valid_loras: &HashMap<String, PathBuf>,
    ) -> (CLibPath, LoraSpec) {
        let path = valid_loras.get(&spec.file_name).unwrap().as_path();
        let c_path = CLibPath::from(path);
        (c_path, spec.clone())
    }

    pub fn embeddings(&mut self, embeddings_dir: &Path) -> &mut Self {
        let data: Vec<(CLibString, CLibPath)> = Self::filter_valid_extensions(embeddings_dir)
            .map(|entry| {
                let file_stem = entry
                    .path()
                    .file_stem()
                    .and_then(|stem| stem.to_str())
                    .unwrap_or_default()
                    .to_owned();
                (CLibString::from(file_stem), CLibPath::from(entry.path()))
            })
            .collect();
        let data_pointer = data
            .iter()
            .map(|(name, path)| sd_embedding_t {
                name: name.as_ptr(),
                path: path.as_ptr(),
            })
            .collect();
        self.embeddings = Some((embeddings_dir.to_path_buf(), data, data_pointer));
        self
    }

    pub fn lora_models(&mut self, lora_model_dir: &Path, specs: Vec<LoraSpec>) -> &mut Self {
        let valid_loras: HashMap<String, PathBuf> = Self::filter_valid_extensions(lora_model_dir)
            .map(|entry| {
                let path = entry.path();
                (
                    path.file_stem()
                        .and_then(|stem| stem.to_str())
                        .unwrap_or_default()
                        .to_owned(),
                    path.to_path_buf(),
                )
            })
            .collect();
        let valid_lora_names: Vec<&String> = valid_loras.keys().collect();
        let standard = specs
            .iter()
            .filter(|s| valid_lora_names.contains(&&s.file_name) && !s.is_high_noise)
            .map(|s| Self::build_single_lora_storage(s, &valid_loras));
        let high_noise = specs
            .iter()
            .filter(|s| valid_lora_names.contains(&&s.file_name) && s.is_high_noise)
            .map(|s| Self::build_single_lora_storage(s, &valid_loras));

        self.lora_models_internal(standard.chain(high_noise).collect())
    }

    fn lora_models_internal(&mut self, lora_storage: LoraStorage) -> &mut Self {
        self.lora_models = Some(lora_storage);
        self
    }

    pub fn n_threads(&mut self, value: i32) -> &mut Self {
        self.n_threads = Some(if value > 0 { Some(value) } else { None });
        self
    }

    pub fn hires_params(
        &mut self,
        upscaler: Upscaler,
        params: HiresParams,
        custom_model: Option<&Path>,
    ) -> &mut Self {
        if upscaler == Upscaler::SD_HIRES_UPSCALER_COUNT
            || (upscaler == Upscaler::SD_HIRES_UPSCALER_MODEL && custom_model.is_none())
        {
            panic!("Invalid combination for {upscaler:?} and {custom_model:?}")
        }
        self.hires_params = Some((upscaler, params, custom_model.map(Into::into)));

        self
    }

    fn hires_init() -> (Upscaler, HiresParams, Option<CLibPath>) {
        (
            Upscaler::SD_HIRES_UPSCALER_NONE,
            HiresParamsBuilder::default().build().unwrap(),
            None,
        )
    }
}

impl ModelConfig {
    /// Returns a cloneable handle that can cancel an active generation.
    pub fn cancel_handle(&self) -> GenerationCancelHandle {
        GenerationCancelHandle {
            state: Arc::clone(&self.cancel_state),
        }
    }

    /// Returns whether the configured context supports image generation.
    ///
    /// This lazily initializes the diffusion context if needed.
    pub fn supports_image_generation(&mut self) -> bool {
        unsafe {
            self.diffusion_ctx()
                .map(|ctx| sd_ctx_supports_image_generation(ctx))
                .unwrap_or(false)
        }
    }

    /// Returns whether the configured context supports video generation.
    ///
    /// This lazily initializes the diffusion context if needed.
    pub fn supports_video_generation(&mut self) -> bool {
        unsafe {
            self.diffusion_ctx()
                .map(|ctx| sd_ctx_supports_video_generation(ctx))
                .unwrap_or(false)
        }
    }

    /// Unloads cached model components and clears idle backend buffer caches.
    ///
    /// The context keeps its settings and callbacks, and reloads components on subsequent
    /// generation calls. No-op if the diffusion context has not been initialized yet.
    pub fn unload_models(&mut self) -> Result<(), DiffusionError> {
        let Some(ctx) = self.diffusion_ctx.filter(|ctx| !ctx.is_null()) else {
            return Ok(());
        };
        let dgl_ctx = unsafe { sd_ctx_get_dgl_ctx(ctx) };
        if dgl_ctx.is_null() {
            return Ok(());
        }
        let status = unsafe { sd_dgl_ctx_unload_models(dgl_ctx) };
        if status != diffusion_rs_sys::sd_status_t::SD_STATUS_OK {
            return Err(status_error(status, "unload models"));
        }
        Ok(())
    }

    unsafe fn upscaler_ctx(
        &mut self,
    ) -> Result<Option<*mut diffusion_rs_sys::sd_upscaler_t>, DiffusionError> {
        if self.upscale_model.is_none() || self.upscale_repeats == 0 {
            return Ok(None);
        }
        if self.upscaler_ctx.is_none() {
            let model = self.upscale_model.as_ref().expect("checked above");
            let opt = Opt::upscaler()?;
            opt.set_str("model_path", model.as_c_str())?;
            opt.set_int("tile_size", self.upscale_tile_size as i64)?;
            opt.set_bool("conv_direct", self.diffusion_conv_direct)?;
            if let Some(n_threads) = self.n_threads {
                opt.set_int("n_threads", n_threads as i64)?;
            }
            set_optional_string(&opt, "backend", &self.backend)?;
            set_optional_string(&opt, "params_backend", &self.params_backend)?;

            let mut upscaler = null_mut();
            let status = unsafe { sd_upscaler_create(opt.raw(), &mut upscaler) };
            if status != diffusion_rs_sys::sd_status_t::SD_STATUS_OK {
                return Err(status_error(status, "create upscaler"));
            }
            if upscaler.is_null() {
                return Err(DiffusionError::Upscaler);
            }
            self.upscaler_ctx = Some(upscaler);
        }
        Ok(self.upscaler_ctx)
    }

    fn ctx_opt(&self) -> Result<Opt, DiffusionError> {
        let runtime_assignments: Vec<&str> = [
            (self.clip_on_cpu, "te=cpu"),
            (self.vae_on_cpu, "vae=cpu"),
            (self.control_net_cpu, "controlnet=cpu"),
        ]
        .into_iter()
        .filter_map(|(enabled, assignment)| enabled.then_some(assignment))
        .collect();
        let params_assignments: Vec<&str> = self
            .offload_params_to_cpu
            .then_some("*=cpu")
            .into_iter()
            .collect();
        let backend = prepend_backend_assignment(&self.backend, &runtime_assignments);
        let params_backend = prepend_backend_assignment(&self.params_backend, &params_assignments);
        let max_vram = if !self.max_vram_spec.is_empty() {
            Some(self.max_vram_spec.clone())
        } else if self.max_vram != 0.0 {
            Some(CLibString::from(self.max_vram.to_string()))
        } else {
            None
        };
        let compatibility_model_args = [
            format!("chroma_use_dit_mask={}", !self.chroma_disable_dit_mask),
            format!("chroma_use_t5_mask={}", self.chroma_enable_t5_mask),
            format!("chroma_t5_mask_pad={}", self.chroma_t5_mask_pad),
            format!(
                "qwen_image_zero_cond_t={}",
                self.use_qwen_image_zero_cond_true
            ),
        ];
        let model_args = append_key_value_args(&compatibility_model_args, &self.model_args);

        let opt = Opt::ctx()?;
        set_optional_path(&opt, "model_path", &self.model)?;
        set_optional_path(&opt, "diffusion_model_path", &self.diffusion_model)?;
        set_optional_path(
            &opt,
            "high_noise_diffusion_model_path",
            &self.high_noise_diffusion_model,
        )?;
        set_optional_path(
            &opt,
            "uncond_diffusion_model_path",
            &self.uncond_diffusion_model,
        )?;
        set_optional_path(&opt, "llm_path", &self.llm)?;
        set_optional_path(&opt, "llm_vision_path", &self.llm_vision)?;
        set_optional_path(&opt, "clip_l_path", &self.clip_l)?;
        set_optional_path(&opt, "clip_g_path", &self.clip_g)?;
        set_optional_path(&opt, "clip_vision_path", &self.clip_vision)?;
        set_optional_path(&opt, "t5xxl_path", &self.t5xxl)?;
        set_optional_path(&opt, "vae_path", &self.vae)?;
        set_optional_path(&opt, "audio_vae_path", &self.audio_vae)?;
        set_optional_path(&opt, "taesd_path", &self.taesd)?;
        set_optional_path(&opt, "control_net_path", &self.control_net)?;
        set_optional_path(
            &opt,
            "embeddings_connectors_path",
            &self.embeddings_connectors,
        )?;
        set_optional_path(&opt, "photo_maker_path", &self.photo_maker)?;
        set_optional_path(&opt, "pulid_weights_path", &self.pulid_weights)?;
        set_optional_string(&opt, "tensor_type_rules", &self.tensor_type_rules)?;
        if let Some(n_threads) = self.n_threads {
            opt.set_int("n_threads", n_threads as i64)?;
        }
        if self.weight_type != WeightType::SD_TYPE_COUNT {
            let name = weight_type_name(self.weight_type).ok_or(DiffusionError::Forward)?;
            opt.set_str("wtype", &cstring(name))?;
        }
        let rng =
            native_name(unsafe { sd_rng_type_name(self.rng) }).ok_or(DiffusionError::Forward)?;
        opt.set_str("rng_type", &cstring(&rng))?;
        if self.sampler_rng_type != RngFunction::RNG_TYPE_COUNT {
            let name = native_name(unsafe { sd_rng_type_name(self.sampler_rng_type) })
                .ok_or(DiffusionError::Forward)?;
            opt.set_str("sampler_rng_type", &cstring(&name))?;
        }
        if self.prediction != Prediction::PREDICTION_COUNT {
            let name = native_name(unsafe { sd_prediction_name(self.prediction) })
                .ok_or(DiffusionError::Forward)?;
            opt.set_str("prediction", &cstring(&name))?;
        }
        let lora_mode = native_name(unsafe { sd_lora_apply_mode_name(self.lora_apply_mode) })
            .ok_or(DiffusionError::Forward)?;
        opt.set_str("lora_apply_mode", &cstring(&lora_mode))?;
        opt.set_bool("enable_mmap", self.enable_mmap)?;
        opt.set_bool("flash_attn", self.flash_attention)?;
        opt.set_bool("diffusion_flash_attn", self.diffusion_flash_attention)?;
        opt.set_bool("tae_preview_only", self.taesd_preview_only)?;
        opt.set_bool("diffusion_conv_direct", self.diffusion_conv_direct)?;
        opt.set_bool("vae_conv_direct", self.vae_conv_direct)?;
        opt.set_bool("force_sdxl_vae_conv_scale", self.force_sdxl_vae_conv_scale)?;
        if let Some(vae_format) = vae_format_wire_name(self.vae_format)
            && self.vae_format != sd_vae_format_t::SD_VAE_FORMAT_AUTO
        {
            opt.set_str("vae_format", &cstring(vae_format))?;
        }
        if let Some(max_vram) = &max_vram {
            opt.set_str("max_vram", max_vram.as_c_str())?;
        }
        // Upstream replaced stream_layers with automatic layer streaming under
        // max_vram; disable_prefetch only turns off the async next-segment
        // prefetch. Keep the old builder flag working as an on/off switch.
        opt.set_bool("disable_prefetch", !self.stream_layers)?;
        opt.set_bool("eager_load", self.eager_load)?;
        set_optional_string(&opt, "backend", &backend)?;
        set_optional_string(&opt, "params_backend", &params_backend)?;
        set_optional_string(&opt, "split_mode", &self.split_mode)?;
        opt.set_bool("auto_fit", self.auto_fit)?;
        set_optional_string(&opt, "rpc_servers", &self.rpc_servers)?;
        opt.set_str("model_args", model_args.as_c_str())?;
        set_optional_string(&opt, "tokenizer", &self.tokenizer)?;
        if !self.embeddings.2.is_empty() {
            opt.set_embeddings("embeddings", &self.embeddings.2)?;
        }
        Ok(opt)
    }

    unsafe fn diffusion_ctx(&mut self) -> Result<*mut sd_ctx_t, DiffusionError> {
        if self.diffusion_ctx.is_none() {
            let opt = self.ctx_opt()?;
            let mut ctx = null_mut();
            let status = unsafe { sd_ctx_create(opt.raw(), &mut ctx) };
            if status != diffusion_rs_sys::sd_status_t::SD_STATUS_OK || ctx.is_null() {
                return Err(if status == diffusion_rs_sys::sd_status_t::SD_STATUS_OK {
                    DiffusionError::ContextInit
                } else {
                    status_error(status, "create context")
                });
            }
            self.cancel_state.attach(ctx);
            self.diffusion_ctx = Some(ctx);
        }
        Ok(self.diffusion_ctx.expect("context initialized"))
    }
}

fn set_optional_string(opt: &Opt, key: &str, value: &CLibString) -> Result<(), DiffusionError> {
    if !value.is_empty() {
        opt.set_str(key, value.as_c_str())?;
    }
    Ok(())
}

fn set_optional_path(opt: &Opt, key: &str, value: &CLibPath) -> Result<(), DiffusionError> {
    if !value.is_empty() {
        opt.set_str(key, value.as_c_str())?;
    }
    Ok(())
}

impl Drop for ModelConfig {
    fn drop(&mut self) {
        //Cleanup CTX section
        unsafe {
            if let Some(sd_ctx) = self.diffusion_ctx.filter(|ctx| !ctx.is_null()) {
                self.cancel_state.free_attached(sd_ctx);
            }

            if let Some(upscaler_ctx) = self.upscaler_ctx.filter(|ctx| !ctx.is_null()) {
                sd_upscaler_free(upscaler_ctx);
            }
        }
    }
}

impl From<&ModelConfig> for ModelConfigBuilder {
    fn from(value: &ModelConfig) -> Self {
        let mut builder = ModelConfigBuilder::default();
        let hires_path = value
            .hires_params
            .2
            .clone()
            .map(|f| PathBuf::from_str(&f.0.into_string().unwrap()).unwrap());
        builder
            .max_vram(value.max_vram)
            .max_vram_spec(value.max_vram_spec.clone())
            .stream_layers(value.stream_layers)
            .eager_load(value.eager_load)
            .offload_params_to_cpu(value.offload_params_to_cpu)
            .upscale_repeats(value.upscale_repeats)
            .model(value.model.clone())
            .diffusion_model(value.diffusion_model.clone())
            .llm(value.llm.clone())
            .llm_vision(value.llm_vision.clone())
            .clip_l(value.clip_l.clone())
            .clip_g(value.clip_g.clone())
            .clip_vision(value.clip_vision.clone())
            .t5xxl(value.t5xxl.clone())
            .vae(value.vae.clone())
            .audio_vae(value.audio_vae.clone())
            .taesd(value.taesd.clone())
            .control_net(value.control_net.clone())
            .embeddings(&value.embeddings.0)
            .embeddings_connectors(value.embeddings_connectors.clone())
            .photo_maker(value.photo_maker.clone())
            .pulid_weights(value.pulid_weights.clone())
            .pm_id_embed_path(value.pm_id_embed_path.clone())
            .weight_type(value.weight_type)
            .tensor_type_rules(value.tensor_type_rules.clone())
            .high_noise_diffusion_model(value.high_noise_diffusion_model.clone())
            .vae_tiling(value.vae_tiling)
            .vae_tile_size(value.vae_tile_size)
            .vae_relative_tile_size(value.vae_relative_tile_size)
            .vae_tile_overlap(value.vae_tile_overlap)
            .vae_temporal_tiling(value.vae_temporal_tiling)
            .vae_extra_tiling_args(value.vae_extra_tiling_args.clone())
            .vae_format(value.vae_format)
            .rng(value.rng)
            .sampler_rng_type(value.sampler_rng_type)
            .scheduler(value.scheduler)
            .prediction(value.prediction)
            .vae_on_cpu(value.vae_on_cpu)
            .clip_on_cpu(value.clip_on_cpu)
            .control_net(value.control_net.clone())
            .control_net_cpu(value.control_net_cpu)
            .flash_attention(value.flash_attention)
            .chroma_disable_dit_mask(value.chroma_disable_dit_mask)
            .chroma_enable_t5_mask(value.chroma_enable_t5_mask)
            .chroma_t5_mask_pad(value.chroma_t5_mask_pad)
            .diffusion_conv_direct(value.diffusion_conv_direct)
            .vae_conv_direct(value.vae_conv_direct)
            .force_sdxl_vae_conv_scale(value.force_sdxl_vae_conv_scale)
            .flow_shift(value.flow_shift)
            .timestep_shift(value.timestep_shift)
            .taesd_preview_only(value.taesd_preview_only)
            .lora_apply_mode(value.lora_apply_mode)
            .circular(value.circular)
            .circular_x(value.circular_x)
            .circular_y(value.circular_y)
            .use_qwen_image_zero_cond_true(value.use_qwen_image_zero_cond_true)
            .hires_params(
                value.hires_params.0,
                value.hires_params.1.clone(),
                hires_path.as_deref(),
            )
            .extra_sample_params(value.extra_sample_params.clone())
            .backend(value.backend.clone())
            .params_backend(value.params_backend.clone())
            .split_mode(value.split_mode.clone())
            .auto_fit(value.auto_fit)
            .rpc_servers(value.rpc_servers.clone())
            .model_args(value.model_args.clone())
            .tokenizer(value.tokenizer.clone());
        if let Some(n_threads) = value.n_threads {
            builder.n_threads(n_threads);
        }

        builder.lora_models_internal(value.lora_models.clone());

        if let Some(model) = &value.upscale_model {
            builder.upscale_model(model.clone());
        }
        builder
    }
}

/// Default number of editable layers for Qwen Image Layered models, matching the
/// stable-diffusion.cpp `ImageConfig` default.
const DEFAULT_QWEN_IMAGE_LAYERS: i32 = 3;
const DEFAULT_PM_STYLE_STRENGTH: f32 = 20.0;
const DEFAULT_PULID_ID_WEIGHT: f32 = 1.0;

#[derive(Builder, Debug)]
#[builder(setter(into, strip_option), build_fn(validate = "Self::validate"))]
/// Config struct common to all diffusion methods
pub struct Config {
    /// Path to PHOTOMAKER input id images dir
    #[builder(default = "Default::default()")]
    pm_id_images_dir: CLibPath,

    /// Path to the input image, required by img2img
    #[builder(default = "Default::default()")]
    init_img: InputImage,

    /// Path to the image used as a mask for img2img
    #[builder(default = "Default::default()")]
    mask_img: InputImage,

    /// Path to image condition, control net
    #[builder(default = "Default::default()")]
    control_image: CLibPath,

    /// Paths to reference images for in-context conditioning (e.g. for Flux2)
    #[builder(default = "Default::default()", setter(custom))]
    ref_images: Vec<InputImage>,

    /// Optional path to write result image to
    #[builder(default = "None")]
    output: Option<PathBuf>,

    /// Optional path to write preview image updates to
    #[builder(default = "None")]
    preview_output: Option<PathBuf>,

    /// Preview method
    #[builder(default = "PreviewType::PREVIEW_NONE")]
    preview_mode: PreviewType,

    /// Enables previewing denoised outputs of the model.
    /// When unset (`None`), defaults to `!preview_noisy`. Set to `true` alongside
    /// `preview_noisy(true)` to emit both denoised and noisy preview frames.
    #[builder(default = "None")]
    preview_denoised: Option<bool>,

    /// Enables previewing noisy inputs of the models rather than the denoised outputs
    #[builder(default = "false")]
    preview_noisy: bool,

    /// Interval in denoising steps between consecutive preview updates (default is 1).
    /// Positive `N` previews every `N`th logical step, negative `-N` previews only
    /// logical step `N`, and `0` previews the final step of the first sampling pass.
    #[builder(default = "1")]
    preview_interval: i32,

    /// Controls `stable-diffusion.cpp`'s built-in console progress bar.
    /// When unset (`None`), built-in console progress is disabled if a progress channel
    /// is registered and enabled otherwise.
    #[builder(default = "None")]
    console_progress: Option<bool>,

    /// The prompt to render
    prompt: String,

    /// The negative prompt (default: "")
    #[builder(default = "\"\".into()")]
    negative_prompt: CLibString,

    /// Sampling parameters (steps, guidance, scheduler, sigmas, ...)
    #[builder(default = "SampleParams::default()", setter(custom))]
    sample_params: SampleParams,

    /// Strength for noising/unnoising (`None` defers to `stable-diffusion.cpp`'s default)
    #[builder(default)]
    strength: Option<f32>,

    /// Strength for keeping input identity (default: 20%)
    #[builder(default = "DEFAULT_PM_STYLE_STRENGTH")]
    pm_style_strength: f32,

    /// Path to PuLID id embedding
    #[builder(default = "Default::default()")]
    pulid_id_embedding: CLibPath,

    /// Strength of PuLID identity injection (default: 1.0)
    #[builder(default = "DEFAULT_PULID_ID_WEIGHT")]
    pulid_id_weight: f32,

    /// Strength to apply Control Net (`None` defers to `stable-diffusion.cpp`'s default)
    /// 1.0 corresponds to full destruction of information in init
    #[builder(default)]
    control_strength: Option<f32>,

    /// Image height, in pixel space (`None` defers to `stable-diffusion.cpp`'s default)
    #[builder(default)]
    height: Option<i32>,

    /// Image width, in pixel space (`None` defers to `stable-diffusion.cpp`'s default)
    #[builder(default)]
    width: Option<i32>,

    /// RNG seed (`None` or `< 0` uses a random seed)
    #[builder(default)]
    seed: Option<i64>,

    /// Number of images to generate (`None` defers to `stable-diffusion.cpp`'s default)
    #[builder(default)]
    batch_count: Option<i32>,

    /// Number of editable layers emitted by Qwen Image Layered models.
    #[builder(default = "DEFAULT_QWEN_IMAGE_LAYERS")]
    qwen_image_layers: i32,

    /// Ignore last layers of CLIP network; 1 ignores none, 2 ignores one layer (default: -1)
    /// <= 0 represents unspecified, will be 1 for SD1.x, 2 for SD2.x
    #[builder(default = "ClipSkip::Unspecified")]
    clip_skip: ClipSkip,

    /// Apply canny preprocessor (edge detection) to the init image (default: false).
    /// This is a shortcut that appends `target=init,canny=true` to
    /// [Config::image_preprocess].
    #[builder(default = "false")]
    canny: bool,

    /// Image preprocessing rules forwarded to stable-diffusion.cpp, as a
    /// semicolon-separated list of `target=...,key=value` entries (for example
    /// `target=init,mode=crop-resize,filter=lanczos;target=mask,filter=nearest-exact`).
    /// Targets are `init`, `end`, `mask`, `control`, `ref`, `ip-adapter`, `id` and
    /// `control-frame`. Leave empty to use the upstream input presets.
    #[builder(default = "CLibString::default()")]
    image_preprocess: CLibString,

    #[builder(default = "Self::cache_init()", private)]
    cache: (CacheParams, Option<CLibString>),
}

#[derive(Builder, Debug, Clone)]
#[builder(
    setter(into, strip_option),
    build_fn(error = "ConfigBuilderError", validate = "Self::validate")
)]
/// Config struct for in-memory video generation
pub struct VideoConfig {
    /// Path to the input image, used as a starting frame
    #[builder(default = "Default::default()")]
    init_img: InputImage,

    /// Path to the ending image, required by some video models
    #[builder(default = "Default::default()")]
    end_img: InputImage,

    #[builder(default = "Default::default()")]
    ref_images: Vec<InputImage>,

    #[builder(default = "Default::default()")]
    ref_videos: Vec<Video>,

    #[builder(default = "Default::default()")]
    ref_audios: Vec<AudioBuffer>,

    /// Paths to control video frames
    #[builder(default = "Default::default()", setter(custom))]
    control_frames: Vec<InputImage>,

    /// Preview method
    #[builder(default = "PreviewType::PREVIEW_NONE")]
    preview_mode: PreviewType,

    /// Enables previewing denoised outputs of the model.
    /// When unset (`None`), defaults to `!preview_noisy`. Set to `true` alongside
    /// `preview_noisy(true)` to emit both denoised and noisy preview frames.
    #[builder(default = "None")]
    preview_denoised: Option<bool>,

    /// Enables previewing noisy inputs of the models rather than the denoised outputs
    #[builder(default = "false")]
    preview_noisy: bool,

    /// Interval in denoising steps between consecutive preview updates (default is 1).
    /// Positive `N` previews every `N`th logical step, negative `-N` previews only
    /// logical step `N`, and `0` previews the final step of the first sampling pass.
    #[builder(default = "1")]
    preview_interval: i32,

    /// Controls `stable-diffusion.cpp`'s built-in console progress bar.
    /// When unset (`None`), built-in console progress is disabled if a progress channel
    /// is registered and enabled otherwise.
    #[builder(default = "None")]
    console_progress: Option<bool>,

    /// The prompt to render
    prompt: String,

    /// The negative prompt (default: "")
    #[builder(default = "\"\".into()")]
    negative_prompt: CLibString,

    /// Sampling parameters for the main denoising phase
    #[builder(default = "SampleParams::default()", setter(custom))]
    sample_params: SampleParams,

    /// Sampling parameters for the high-noise phase (Wan 2.2 MoE models)
    #[builder(default = "SampleParams::default()", setter(custom))]
    high_noise_sample_params: SampleParams,

    /// Strength for noising/unnoising (`None` defers to `stable-diffusion.cpp`'s default)
    #[builder(default)]
    strength: Option<f32>,

    /// Image height, in pixel space (`None` defers to `stable-diffusion.cpp`'s default)
    #[builder(default)]
    height: Option<i32>,

    /// Image width, in pixel space (`None` defers to `stable-diffusion.cpp`'s default)
    #[builder(default)]
    width: Option<i32>,

    /// RNG seed (`None` or `< 0` uses a random seed)
    #[builder(default)]
    seed: Option<i64>,

    /// Number of frames requested from the backend (`None` defers to `stable-diffusion.cpp`'s default)
    #[builder(default)]
    video_frames: Option<i32>,

    /// Output frames per second metadata/conditioning for video generation (default: 0)
    #[builder(default = "0")]
    fps: i32,

    /// Ignore last layers of CLIP network; 1 ignores none, 2 ignores one layer (default: -1)
    #[builder(default = "ClipSkip::Unspecified")]
    clip_skip: ClipSkip,

    /// timestep boundary for Wan2.2 MoE model (`None` defers to `stable-diffusion.cpp`'s default)
    #[builder(default)]
    moe_boundary: Option<f32>,

    /// Wan VACE strength (`None` defers to `stable-diffusion.cpp`'s default)
    #[builder(default)]
    vace_strength: Option<f32>,

    /// Video-specific hires fix parameters and upscaler model.
    #[builder(default = "ModelConfigBuilder::hires_init()", setter(custom))]
    hires_params: (Upscaler, HiresParams, Option<CLibPath>),

    /// Image preprocessing rules forwarded to stable-diffusion.cpp, as a
    /// semicolon-separated list of `target=...,key=value` entries (for example
    /// `target=init,mode=fit-pad,filter=bicubic;target=control-frame,index=0,canny=true`).
    /// Targets are `init`, `end`, `mask`, `control`, `ref`, `ip-adapter`, `id` and
    /// `control-frame`. Leave empty to use the upstream input presets.
    #[builder(default = "CLibString::default()")]
    image_preprocess: CLibString,

    #[builder(default = "ConfigBuilder::cache_init()", private)]
    cache: (CacheParams, Option<CLibString>),
}

impl ConfigBuilder {
    fn validate(&self) -> Result<(), ConfigBuilderError> {
        self.validate_output_dir()
    }

    fn validate_output_dir(&self) -> Result<(), ConfigBuilderError> {
        let Some(output) = self.output.as_ref().and_then(|output| output.as_ref()) else {
            return Ok(());
        };
        let is_dir = output.is_dir();
        let multiple_items = self.batch_count.flatten().is_some_and(|val| val > 1);
        if is_dir == multiple_items {
            Ok(())
        } else {
            Err(ConfigBuilderError::ValidationError(
                "When batch_count > 1, output should point to folder and vice versa".to_owned(),
            ))
        }
    }

    fn cache_init() -> (CacheParams, Option<CLibString>) {
        (CacheParams::default(), None)
    }

    pub fn no_caching(&mut self) -> &mut Self {
        let mut cache = Self::cache_init();
        cache.0.mode = sd_cache_mode_t::SD_CACHE_DISABLED;
        self.cache = Some(cache);
        self
    }

    pub fn ref_images<I>(&mut self, ref_images: Vec<I>) -> &mut Self
    where
        I: Into<InputImage>,
    {
        self.ref_images = Some(ref_images.into_iter().map(Into::into).collect());
        self
    }

    pub fn spectrum_caching(&mut self, params: SpectrumCacheParams) -> &mut Self {
        let (mut cache, mask) = Self::cache_init();
        cache.mode = sd_cache_mode_t::SD_CACHE_SPECTRUM;
        cache.spectrum_w = params.w;
        cache.spectrum_m = params.m;
        cache.spectrum_lam = params.lam;
        cache.spectrum_window_size = params.window;
        cache.spectrum_flex_window = params.flex;
        cache.spectrum_warmup_steps = params.warmup;
        cache.spectrum_stop_percent = params.stop;
        cache.max_cached_steps = params.max_cached_steps;
        cache.max_continuous_cached_steps = params.max_continuous_cached_steps;
        self.cache = Some((cache, mask));
        self
    }

    pub fn ucache_caching(&mut self, params: UCacheParams) -> &mut Self {
        let (mut cache, mask) = Self::cache_init();
        cache.mode = sd_cache_mode_t::SD_CACHE_UCACHE;
        cache.reuse_threshold = params.threshold;
        cache.start_percent = params.start;
        cache.end_percent = params.end;
        cache.error_decay_rate = params.decay;
        cache.use_relative_threshold = params.relative;
        cache.reset_error_on_compute = params.reset;
        cache.max_cached_steps = params.max_cached_steps;
        cache.max_continuous_cached_steps = params.max_continuous_cached_steps;
        self.cache = Some((cache, mask));
        self
    }

    pub fn easy_cache_caching(&mut self, params: EasyCacheParams) -> &mut Self {
        let (mut cache, mask) = Self::cache_init();
        cache.mode = sd_cache_mode_t::SD_CACHE_EASYCACHE;
        cache.reuse_threshold = params.threshold;
        cache.start_percent = params.start;
        cache.end_percent = params.end;
        cache.max_cached_steps = params.max_cached_steps;
        cache.max_continuous_cached_steps = params.max_continuous_cached_steps;
        self.cache = Some((cache, mask));
        self
    }

    pub fn db_cache_caching(&mut self, params: DbCacheParams) -> &mut Self {
        let (mut cache, _) = Self::cache_init();
        cache.mode = sd_cache_mode_t::SD_CACHE_DBCACHE;
        cache.fn_compute_blocks = params.fn_blocks;
        cache.bn_compute_blocks = params.bn_blocks;
        cache.residual_diff_threshold = params.threshold;
        cache.max_warmup_steps = params.warmup;
        cache.max_cached_steps = params.max_cached_steps;
        cache.max_continuous_cached_steps = params.max_continuous_cached_steps;
        cache.scm_policy_dynamic = match params.scm_policy_dynamic {
            ScmPolicy::Static => false,
            ScmPolicy::Dynamic => true,
        };
        self.cache = Some((cache, Some(params.scm_mask)));
        self
    }

    pub fn taylor_seer_caching(&mut self) -> &mut Self {
        self.taylor_seer_caching_with_params(
            TaylorSeerCacheParamsBuilder::default().build().unwrap(),
        )
    }

    pub fn taylor_seer_caching_with_params(&mut self, params: TaylorSeerCacheParams) -> &mut Self {
        let (mut cache, mask) = Self::cache_init();
        cache.mode = sd_cache_mode_t::SD_CACHE_TAYLORSEER;
        cache.taylorseer_n_derivatives = params.n_derivatives;
        cache.taylorseer_skip_interval = params.skip_interval;
        cache.max_cached_steps = params.max_cached_steps;
        cache.max_continuous_cached_steps = params.max_continuous_cached_steps;
        self.cache = Some((cache, mask));
        self
    }

    pub fn cache_dit_caching(&mut self, params: DbCacheParams) -> &mut Self {
        self.db_cache_caching(params).cache.as_mut().unwrap().0.mode =
            sd_cache_mode_t::SD_CACHE_CACHE_DIT;
        self
    }

    /// Set the sampling parameters as a whole.
    pub fn sample_params(&mut self, params: SampleParams) -> &mut Self {
        self.sample_params = Some(params);
        self
    }

    fn sample_params_mut(&mut self) -> &mut SampleParams {
        self.sample_params.get_or_insert_with(SampleParams::default)
    }

    /// Convenience setter: number of sample steps.
    pub fn steps(&mut self, steps: i32) -> &mut Self {
        self.sample_params_mut().steps = Some(steps);
        self
    }

    /// Convenience setter: unconditional guidance scale.
    pub fn cfg_scale(&mut self, cfg_scale: f32) -> &mut Self {
        self.sample_params_mut().cfg_scale = Some(cfg_scale);
        self
    }

    /// Convenience setter: image conditioning guidance scale.
    pub fn img_cfg_scale(&mut self, img_cfg_scale: f32) -> &mut Self {
        self.sample_params_mut().img_cfg_scale = Some(img_cfg_scale);
        self
    }

    /// Convenience setter: distilled guidance scale.
    pub fn guidance(&mut self, guidance: f32) -> &mut Self {
        self.sample_params_mut().guidance = Some(guidance);
        self
    }

    /// Convenience setter: sampling method.
    pub fn sampling_method(&mut self, sampling_method: SampleMethod) -> &mut Self {
        self.sample_params_mut().sampling_method = Some(sampling_method);
        self
    }

    /// Convenience setter: eta in DDIM-like samplers.
    pub fn eta(&mut self, eta: f32) -> &mut Self {
        self.sample_params_mut().eta = Some(eta);
        self
    }

    /// Convenience setter: denoiser sigma schedule.
    pub fn scheduler(&mut self, scheduler: Scheduler) -> &mut Self {
        self.sample_params_mut().scheduler = Some(scheduler);
        self
    }

    /// Convenience setter: custom sigma values for the sampler.
    pub fn sigmas(&mut self, sigmas: Vec<f32>) -> &mut Self {
        self.sample_params_mut().sigmas = Some(sigmas);
        self
    }

    /// Convenience setter: skip layer guidance (SLG) scale.
    pub fn slg_scale(&mut self, slg_scale: f32) -> &mut Self {
        self.sample_params_mut().slg_scale = Some(slg_scale);
        self
    }

    /// Convenience setter: layers to skip for SLG steps.
    pub fn skip_layer(&mut self, skip_layer: Vec<i32>) -> &mut Self {
        self.sample_params_mut().skip_layer = Some(skip_layer);
        self
    }

    /// Convenience setter: SLG enabling point.
    pub fn skip_layer_start(&mut self, skip_layer_start: f32) -> &mut Self {
        self.sample_params_mut().skip_layer_start = Some(skip_layer_start);
        self
    }

    /// Convenience setter: SLG disabling point.
    pub fn skip_layer_end(&mut self, skip_layer_end: f32) -> &mut Self {
        self.sample_params_mut().skip_layer_end = Some(skip_layer_end);
        self
    }
}

impl VideoConfigBuilder {
    fn validate(&self) -> Result<(), ConfigBuilderError> {
        self.validate_video_frames()?;
        self.validate_image_paths()
    }

    fn validate_video_frames(&self) -> Result<(), ConfigBuilderError> {
        if self.video_frames.flatten().is_none_or(|frames| frames > 0) {
            Ok(())
        } else {
            Err(ConfigBuilderError::ValidationError(
                "video_frames must be greater than 0".to_owned(),
            ))
        }
    }

    fn validate_image_paths(&self) -> Result<(), ConfigBuilderError> {
        for (label, maybe_path) in [
            ("init_img", self.init_img.as_ref()),
            ("end_img", self.end_img.as_ref()),
        ] {
            if let Some(image) = maybe_path
                && image.is_present()
            {
                validate_readable_image(image, label)?;
            }
        }

        if let Some(control_frames) = self.control_frames.as_ref() {
            for image in control_frames {
                validate_readable_image(image, "control_frames")?;
            }
        }

        Ok(())
    }

    pub fn control_frames<I>(&mut self, control_frames: Vec<I>) -> &mut Self
    where
        I: Into<InputImage>,
    {
        self.control_frames = Some(control_frames.into_iter().map(Into::into).collect());
        self
    }

    pub fn hires_params(
        &mut self,
        upscaler: Upscaler,
        params: HiresParams,
        custom_model: Option<&Path>,
    ) -> &mut Self {
        if upscaler == Upscaler::SD_HIRES_UPSCALER_COUNT
            || (upscaler == Upscaler::SD_HIRES_UPSCALER_MODEL && custom_model.is_none())
        {
            panic!("Invalid combination for {upscaler:?} and {custom_model:?}")
        }
        self.hires_params = Some((upscaler, params, custom_model.map(Into::into)));
        self
    }

    pub fn video_hires_params(
        &mut self,
        upscaler: Upscaler,
        params: HiresParams,
        custom_model: Option<&Path>,
    ) -> &mut Self {
        self.hires_params(upscaler, params, custom_model)
    }

    /// Set the sampling parameters for the main denoising phase.
    pub fn sample_params(&mut self, params: SampleParams) -> &mut Self {
        self.sample_params = Some(params);
        self
    }

    /// Set the sampling parameters for the high-noise phase (Wan 2.2 MoE models).
    pub fn high_noise_sample_params(&mut self, params: SampleParams) -> &mut Self {
        self.high_noise_sample_params = Some(params);
        self
    }

    fn sample_params_mut(&mut self) -> &mut SampleParams {
        self.sample_params.get_or_insert_with(SampleParams::default)
    }

    fn high_noise_sample_params_mut(&mut self) -> &mut SampleParams {
        self.high_noise_sample_params
            .get_or_insert_with(SampleParams::default)
    }

    /// Convenience setter: number of sample steps for the main phase.
    pub fn steps(&mut self, steps: i32) -> &mut Self {
        self.sample_params_mut().steps = Some(steps);
        self
    }

    /// Convenience setter: number of sample steps for the high-noise phase.
    pub fn high_noise_steps(&mut self, steps: i32) -> &mut Self {
        self.high_noise_sample_params_mut().steps = Some(steps);
        self
    }

    /// Convenience setter: unconditional guidance scale for the main phase.
    pub fn cfg_scale(&mut self, cfg_scale: f32) -> &mut Self {
        self.sample_params_mut().cfg_scale = Some(cfg_scale);
        self
    }

    /// Convenience setter: unconditional guidance scale for the high-noise phase.
    pub fn high_noise_cfg_scale(&mut self, cfg_scale: f32) -> &mut Self {
        self.high_noise_sample_params_mut().cfg_scale = Some(cfg_scale);
        self
    }

    /// Convenience setter: image conditioning guidance scale for the main phase.
    pub fn img_cfg_scale(&mut self, img_cfg_scale: f32) -> &mut Self {
        self.sample_params_mut().img_cfg_scale = Some(img_cfg_scale);
        self
    }

    /// Convenience setter: image conditioning guidance scale for the high-noise phase.
    pub fn high_noise_img_cfg_scale(&mut self, img_cfg_scale: f32) -> &mut Self {
        self.high_noise_sample_params_mut().img_cfg_scale = Some(img_cfg_scale);
        self
    }

    /// Convenience setter: distilled guidance scale for the main phase.
    pub fn guidance(&mut self, guidance: f32) -> &mut Self {
        self.sample_params_mut().guidance = Some(guidance);
        self
    }

    /// Convenience setter: distilled guidance scale for the high-noise phase.
    pub fn high_noise_guidance(&mut self, guidance: f32) -> &mut Self {
        self.high_noise_sample_params_mut().guidance = Some(guidance);
        self
    }

    /// Convenience setter: sampling method for the main phase.
    pub fn sampling_method(&mut self, sampling_method: SampleMethod) -> &mut Self {
        self.sample_params_mut().sampling_method = Some(sampling_method);
        self
    }

    /// Convenience setter: sampling method for the high-noise phase.
    pub fn high_noise_sampling_method(&mut self, sampling_method: SampleMethod) -> &mut Self {
        self.high_noise_sample_params_mut().sampling_method = Some(sampling_method);
        self
    }

    /// Convenience setter: eta for the main phase.
    pub fn eta(&mut self, eta: f32) -> &mut Self {
        self.sample_params_mut().eta = Some(eta);
        self
    }

    /// Convenience setter: eta for the high-noise phase.
    pub fn high_noise_eta(&mut self, eta: f32) -> &mut Self {
        self.high_noise_sample_params_mut().eta = Some(eta);
        self
    }

    /// Convenience setter: denoiser sigma schedule for the main phase.
    pub fn scheduler(&mut self, scheduler: Scheduler) -> &mut Self {
        self.sample_params_mut().scheduler = Some(scheduler);
        self
    }

    /// Convenience setter: denoiser sigma schedule for the high-noise phase.
    pub fn high_noise_scheduler(&mut self, scheduler: Scheduler) -> &mut Self {
        self.high_noise_sample_params_mut().scheduler = Some(scheduler);
        self
    }

    /// Convenience setter: custom sigma values for the main phase.
    pub fn sigmas(&mut self, sigmas: Vec<f32>) -> &mut Self {
        self.sample_params_mut().sigmas = Some(sigmas);
        self
    }

    /// Convenience setter: custom sigma values for the high-noise phase.
    pub fn high_noise_sigmas(&mut self, sigmas: Vec<f32>) -> &mut Self {
        self.high_noise_sample_params_mut().sigmas = Some(sigmas);
        self
    }

    /// Convenience setter: SLG scale for the main phase.
    pub fn slg_scale(&mut self, slg_scale: f32) -> &mut Self {
        self.sample_params_mut().slg_scale = Some(slg_scale);
        self
    }

    /// Convenience setter: SLG scale for the high-noise phase.
    pub fn high_noise_slg_scale(&mut self, slg_scale: f32) -> &mut Self {
        self.high_noise_sample_params_mut().slg_scale = Some(slg_scale);
        self
    }

    /// Convenience setter: layers to skip for SLG steps in the main phase.
    pub fn skip_layer(&mut self, skip_layer: Vec<i32>) -> &mut Self {
        self.sample_params_mut().skip_layer = Some(skip_layer);
        self
    }

    /// Convenience setter: layers to skip for SLG steps in the high-noise phase.
    pub fn high_noise_skip_layer(&mut self, skip_layer: Vec<i32>) -> &mut Self {
        self.high_noise_sample_params_mut().skip_layer = Some(skip_layer);
        self
    }

    /// Convenience setter: SLG enabling point for the main phase.
    pub fn skip_layer_start(&mut self, skip_layer_start: f32) -> &mut Self {
        self.sample_params_mut().skip_layer_start = Some(skip_layer_start);
        self
    }

    /// Convenience setter: SLG enabling point for the high-noise phase.
    pub fn high_noise_skip_layer_start(&mut self, skip_layer_start: f32) -> &mut Self {
        self.high_noise_sample_params_mut().skip_layer_start = Some(skip_layer_start);
        self
    }

    /// Convenience setter: SLG disabling point for the main phase.
    pub fn skip_layer_end(&mut self, skip_layer_end: f32) -> &mut Self {
        self.sample_params_mut().skip_layer_end = Some(skip_layer_end);
        self
    }

    /// Convenience setter: SLG disabling point for the high-noise phase.
    pub fn high_noise_skip_layer_end(&mut self, skip_layer_end: f32) -> &mut Self {
        self.high_noise_sample_params_mut().skip_layer_end = Some(skip_layer_end);
        self
    }

    pub fn no_caching(&mut self) -> &mut Self {
        let mut cache = ConfigBuilder::cache_init();
        cache.0.mode = sd_cache_mode_t::SD_CACHE_DISABLED;
        self.cache = Some(cache);
        self
    }

    pub fn spectrum_caching(&mut self, params: SpectrumCacheParams) -> &mut Self {
        let (mut cache, mask) = ConfigBuilder::cache_init();
        cache.mode = sd_cache_mode_t::SD_CACHE_SPECTRUM;
        cache.spectrum_w = params.w;
        cache.spectrum_m = params.m;
        cache.spectrum_lam = params.lam;
        cache.spectrum_window_size = params.window;
        cache.spectrum_flex_window = params.flex;
        cache.spectrum_warmup_steps = params.warmup;
        cache.spectrum_stop_percent = params.stop;
        cache.max_cached_steps = params.max_cached_steps;
        cache.max_continuous_cached_steps = params.max_continuous_cached_steps;
        self.cache = Some((cache, mask));
        self
    }

    pub fn ucache_caching(&mut self, params: UCacheParams) -> &mut Self {
        let (mut cache, mask) = ConfigBuilder::cache_init();
        cache.mode = sd_cache_mode_t::SD_CACHE_UCACHE;
        cache.reuse_threshold = params.threshold;
        cache.start_percent = params.start;
        cache.end_percent = params.end;
        cache.error_decay_rate = params.decay;
        cache.use_relative_threshold = params.relative;
        cache.reset_error_on_compute = params.reset;
        cache.max_cached_steps = params.max_cached_steps;
        cache.max_continuous_cached_steps = params.max_continuous_cached_steps;
        self.cache = Some((cache, mask));
        self
    }

    pub fn easy_cache_caching(&mut self, params: EasyCacheParams) -> &mut Self {
        let (mut cache, mask) = ConfigBuilder::cache_init();
        cache.mode = sd_cache_mode_t::SD_CACHE_EASYCACHE;
        cache.reuse_threshold = params.threshold;
        cache.start_percent = params.start;
        cache.end_percent = params.end;
        cache.max_cached_steps = params.max_cached_steps;
        cache.max_continuous_cached_steps = params.max_continuous_cached_steps;
        self.cache = Some((cache, mask));
        self
    }

    pub fn db_cache_caching(&mut self, params: DbCacheParams) -> &mut Self {
        let (mut cache, _) = ConfigBuilder::cache_init();
        cache.mode = sd_cache_mode_t::SD_CACHE_DBCACHE;
        cache.fn_compute_blocks = params.fn_blocks;
        cache.bn_compute_blocks = params.bn_blocks;
        cache.residual_diff_threshold = params.threshold;
        cache.max_warmup_steps = params.warmup;
        cache.max_cached_steps = params.max_cached_steps;
        cache.max_continuous_cached_steps = params.max_continuous_cached_steps;
        cache.scm_policy_dynamic = match params.scm_policy_dynamic {
            ScmPolicy::Static => false,
            ScmPolicy::Dynamic => true,
        };
        self.cache = Some((cache, Some(params.scm_mask)));
        self
    }

    pub fn taylor_seer_caching(&mut self) -> &mut Self {
        self.taylor_seer_caching_with_params(
            TaylorSeerCacheParamsBuilder::default().build().unwrap(),
        )
    }

    pub fn taylor_seer_caching_with_params(&mut self, params: TaylorSeerCacheParams) -> &mut Self {
        let (mut cache, mask) = ConfigBuilder::cache_init();
        cache.mode = sd_cache_mode_t::SD_CACHE_TAYLORSEER;
        cache.taylorseer_n_derivatives = params.n_derivatives;
        cache.taylorseer_skip_interval = params.skip_interval;
        cache.max_cached_steps = params.max_cached_steps;
        cache.max_continuous_cached_steps = params.max_continuous_cached_steps;
        self.cache = Some((cache, mask));
        self
    }

    pub fn cache_dit_caching(&mut self, params: DbCacheParams) -> &mut Self {
        self.db_cache_caching(params).cache.as_mut().unwrap().0.mode =
            sd_cache_mode_t::SD_CACHE_CACHE_DIT;
        self
    }
}

impl From<&Config> for ConfigBuilder {
    fn from(value: &Config) -> Self {
        let mut builder = ConfigBuilder::default();
        builder
            .pm_id_images_dir(value.pm_id_images_dir.clone())
            .init_img(value.init_img.clone())
            .mask_img(value.mask_img.clone())
            .control_image(value.control_image.clone())
            .ref_images(value.ref_images.clone())
            .prompt(value.prompt.clone())
            .negative_prompt(value.negative_prompt.clone())
            .sample_params(value.sample_params.clone())
            .pm_style_strength(value.pm_style_strength)
            .pulid_id_embedding(value.pulid_id_embedding.clone())
            .pulid_id_weight(value.pulid_id_weight)
            .qwen_image_layers(value.qwen_image_layers)
            .clip_skip(value.clip_skip)
            .canny(value.canny)
            .image_preprocess(value.image_preprocess.clone())
            .preview_mode(value.preview_mode)
            .preview_noisy(value.preview_noisy)
            .preview_interval(value.preview_interval)
            .cache(value.cache.clone());
        if let Some(strength) = value.strength {
            builder.strength(strength);
        }
        if let Some(control_strength) = value.control_strength {
            builder.control_strength(control_strength);
        }
        if let Some(height) = value.height {
            builder.height(height);
        }
        if let Some(width) = value.width {
            builder.width(width);
        }
        if let Some(seed) = value.seed {
            builder.seed(seed);
        }
        if let Some(batch_count) = value.batch_count {
            builder.batch_count(batch_count);
        }
        if let Some(output) = &value.output {
            builder.output(output.clone());
        }
        if let Some(preview_output) = &value.preview_output {
            builder.preview_output(preview_output.clone());
        }
        if let Some(preview_denoised) = value.preview_denoised {
            builder.preview_denoised(preview_denoised);
        }
        if let Some(console_progress) = value.console_progress {
            builder.console_progress(console_progress);
        }
        builder
    }
}

impl From<VideoConfig> for VideoConfigBuilder {
    fn from(value: VideoConfig) -> Self {
        let mut builder = VideoConfigBuilder::default();
        let hires_path = value.hires_params.2.as_ref().map(PathBuf::from);
        builder
            .init_img(value.init_img)
            .end_img(value.end_img)
            .control_frames(value.control_frames)
            .prompt(value.prompt)
            .negative_prompt(value.negative_prompt)
            .sample_params(value.sample_params.clone())
            .high_noise_sample_params(value.high_noise_sample_params.clone())
            .fps(value.fps)
            .clip_skip(value.clip_skip)
            .image_preprocess(value.image_preprocess.clone())
            .preview_mode(value.preview_mode)
            .preview_noisy(value.preview_noisy)
            .preview_interval(value.preview_interval)
            .hires_params(
                value.hires_params.0,
                value.hires_params.1,
                hires_path.as_deref(),
            )
            .cache(value.cache.clone());
        if let Some(strength) = value.strength {
            builder.strength(strength);
        }
        if let Some(height) = value.height {
            builder.height(height);
        }
        if let Some(width) = value.width {
            builder.width(width);
        }
        if let Some(seed) = value.seed {
            builder.seed(seed);
        }
        if let Some(video_frames) = value.video_frames {
            builder.video_frames(video_frames);
        }
        if let Some(moe_boundary) = value.moe_boundary {
            builder.moe_boundary(moe_boundary);
        }
        if let Some(vace_strength) = value.vace_strength {
            builder.vace_strength(vace_strength);
        }
        if let Some(preview_denoised) = value.preview_denoised {
            builder.preview_denoised(preview_denoised);
        }
        if let Some(console_progress) = value.console_progress {
            builder.console_progress(console_progress);
        }
        builder
    }
}

#[derive(Debug, Clone, Default)]
struct CLibString(CString);

impl CLibString {
    fn as_ptr(&self) -> *const c_char {
        self.0.as_ptr()
    }

    fn as_c_str(&self) -> &CStr {
        self.0.as_c_str()
    }

    fn is_empty(&self) -> bool {
        self.0.as_bytes().is_empty()
    }

    fn to_string_lossy(&self) -> String {
        self.0.to_string_lossy().into_owned()
    }
}

impl From<&str> for CLibString {
    fn from(value: &str) -> Self {
        Self(CString::new(value).unwrap())
    }
}

impl From<String> for CLibString {
    fn from(value: String) -> Self {
        Self(CString::new(value).unwrap())
    }
}

fn prepend_backend_assignment(base: &CLibString, assignments: &[&str]) -> CLibString {
    let mut parts: Vec<String> = assignments
        .iter()
        .map(|assignment| assignment.to_string())
        .collect();
    if !base.is_empty() {
        parts.push(base.to_string_lossy());
    }
    CLibString::from(parts.join(","))
}

fn append_key_value_args(defaults: &[String], overrides: &CLibString) -> CLibString {
    let mut parts = defaults.to_vec();
    if !overrides.is_empty() {
        parts.push(overrides.to_string_lossy());
    }
    CLibString::from(parts.join(","))
}

/// Combine the user-supplied preprocessing rules with the legacy `canny`
/// shortcut. The shortcut appends a `target=init,canny=true` rule so existing
/// callers keep working after upstream replaced the old `--canny` flag.
fn image_preprocess_rules(base: &CLibString, canny: bool) -> CLibString {
    if !canny {
        return base.clone();
    }
    let mut parts: Vec<String> = Vec::new();
    if !base.is_empty() {
        parts.push(base.to_string_lossy());
    }
    parts.push("target=init,canny=true".to_owned());
    CLibString::from(parts.join(";"))
}

#[derive(Debug, Clone, Default)]
struct CLibPath(CString);

impl CLibPath {
    fn as_ptr(&self) -> *const c_char {
        self.0.as_ptr()
    }

    fn as_c_str(&self) -> &CStr {
        self.0.as_c_str()
    }

    fn is_empty(&self) -> bool {
        self.0.as_bytes().is_empty()
    }
}

impl From<PathBuf> for CLibPath {
    fn from(value: PathBuf) -> Self {
        Self(CString::new(value.to_str().unwrap_or_default()).unwrap())
    }
}

impl From<&Path> for CLibPath {
    fn from(value: &Path) -> Self {
        Self(CString::new(value.to_str().unwrap_or_default()).unwrap())
    }
}

impl From<&CLibPath> for PathBuf {
    fn from(value: &CLibPath) -> Self {
        PathBuf::from(value.0.to_str().unwrap())
    }
}

fn output_files(path: Option<&Path>, batch_size: i32) -> Vec<PathBuf> {
    let Some(path) = path else {
        return Vec::new();
    };
    let date = Local::now().format("%Y.%m.%d-%H.%M.%S");
    if batch_size == 1 {
        vec![path.into()]
    } else {
        (1..=batch_size)
            .map(|id| path.join(format!("output_{date}_{id}.png")))
            .collect()
    }
}

fn validate_readable_image(image: &InputImage, label: &str) -> Result<(), ConfigBuilderError> {
    if let InputImage::Path(path) = image {
        if !path.exists() {
            return Err(ConfigBuilderError::ValidationError(format!(
                "{label} path does not exist: {}",
                path.display()
            )));
        }

        image::open(path).map_err(|err| {
            ConfigBuilderError::ValidationError(format!(
                "{label} path is not a readable image ({}): {err}",
                path.display()
            ))
        })?;
    }

    Ok(())
}

fn load_rgb_image(source: &InputImage) -> Result<RgbImage, DiffusionError> {
    match source {
        InputImage::Path(path) => Ok(image::open(path)?.to_rgb8()),
        InputImage::Image(image) => Ok(image.clone()),
    }
}

fn key_with_prefix(prefix: &str, suffix: &str) -> String {
    if prefix.is_empty() {
        suffix.to_owned()
    } else {
        format!("{prefix}.{suffix}")
    }
}

#[allow(clippy::too_many_arguments)]
fn apply_sample_params(
    opt: &Opt,
    params: &SampleParams,
    prefix: &str,
    extra_args: &CLibString,
    shifted_timestep: i32,
    flow_shift: f32,
    fallback_scheduler: Scheduler,
    high_noise: bool,
) -> Result<(), DiffusionError> {
    if high_noise {
        // stable-diffusion.cpp's options C API rejects every `high_noise_sample.*`
        // key except `high_noise_sample.steps` as requiring an explicit DGL workflow.
        if let Some(steps) = params.steps {
            opt.set_int(&key_with_prefix(prefix, "steps"), steps as i64)?;
        }
        return Ok(());
    }

    if let Some(method) = params.sampling_method
        && method != SampleMethod::SAMPLE_METHOD_COUNT
    {
        let name = sampler_name(method).ok_or(DiffusionError::Forward)?;
        opt.set_str(&key_with_prefix(prefix, "method"), &cstring(name))?;
    }
    if let Some(steps) = params.steps {
        opt.set_int(&key_with_prefix(prefix, "steps"), steps as i64)?;
    }
    if let Some(eta) = params.eta
        && eta.is_finite()
    {
        opt.set_float(&key_with_prefix(prefix, "eta"), eta as f64)?;
    }
    let scheduler = match params.scheduler {
        Some(scheduler) if scheduler != Scheduler::SCHEDULER_COUNT => Some(scheduler),
        _ if fallback_scheduler != Scheduler::SCHEDULER_COUNT => Some(fallback_scheduler),
        _ => None,
    };
    if let Some(scheduler) = scheduler {
        let name = scheduler_name(scheduler).ok_or(DiffusionError::Forward)?;
        opt.set_str(&key_with_prefix(prefix, "scheduler"), &cstring(name))?;
    }
    if let Some(sigmas) = &params.sigmas
        && !sigmas.is_empty()
    {
        opt.set_floats(&key_with_prefix(prefix, "sigmas"), sigmas)?;
    }

    if let Some(cfg_scale) = params.cfg_scale {
        opt.set_float(
            &key_with_prefix(prefix, "guidance.txt_cfg"),
            cfg_scale as f64,
        )?;
    }
    // Non-finite values are the Rust-side "auto" sentinel and must be omitted:
    // upstream keeps its own INFINITY default and rejects non-finite floats.
    if let Some(img_cfg_scale) = params.img_cfg_scale
        && img_cfg_scale.is_finite()
    {
        opt.set_float(
            &key_with_prefix(prefix, "guidance.img_cfg"),
            img_cfg_scale as f64,
        )?;
    }
    if let Some(guidance) = params.guidance {
        opt.set_float(
            &key_with_prefix(prefix, "guidance.distilled_guidance"),
            guidance as f64,
        )?;
    }
    // `sample.guidance.slg.*` is rejected by the options C API outside DGL
    // workflows, so omit it when SLG is unset or disabled (`slg_scale == 0.0`).
    if let Some(slg_scale) = params.slg_scale
        && slg_scale != 0.0
    {
        opt.set_float(
            &key_with_prefix(prefix, "guidance.slg.scale"),
            slg_scale as f64,
        )?;
        if let Some(skip_layer) = &params.skip_layer
            && !skip_layer.is_empty()
        {
            opt.set_ints(&key_with_prefix(prefix, "guidance.slg.layers"), skip_layer)?;
        }
        if let Some(skip_layer_start) = params.skip_layer_start {
            opt.set_float(
                &key_with_prefix(prefix, "guidance.slg.layer_start"),
                skip_layer_start as f64,
            )?;
        }
        if let Some(skip_layer_end) = params.skip_layer_end {
            opt.set_float(
                &key_with_prefix(prefix, "guidance.slg.layer_end"),
                skip_layer_end as f64,
            )?;
        }
    }

    if shifted_timestep != 0 {
        opt.set_int("sample.shifted_timestep", shifted_timestep as i64)?;
    }
    if flow_shift.is_finite() {
        opt.set_float("sample.flow_shift", flow_shift as f64)?;
    }
    if !extra_args.is_empty() {
        opt.set_str(&key_with_prefix(prefix, "args"), extra_args.as_c_str())?;
    }
    Ok(())
}

fn apply_hires_params(
    opt: &Opt,
    upscaler: Upscaler,
    params: &HiresParams,
    custom_model: Option<&CLibPath>,
) -> Result<(), DiffusionError> {
    if upscaler == Upscaler::SD_HIRES_UPSCALER_NONE {
        return Ok(());
    }
    opt.set_bool("hires.enabled", true)?;
    opt.set_str("hires.upscaler", &cstring(upscaler_wire_name(upscaler)))?;
    if let Some(model) = custom_model {
        set_optional_path(opt, "hires.model_path", model)?;
    }
    opt.set_float("hires.scale", params.scale as f64)?;
    opt.set_int("hires.target_width", params.width as i64)?;
    opt.set_int("hires.target_height", params.height as i64)?;
    opt.set_int("hires.steps", params.steps as i64)?;
    opt.set_float("hires.denoising_strength", params.denoising_strength as f64)?;
    opt.set_int("hires.upscale_tile_size", params.upscale_tile_size as i64)?;
    if !params.custom_sigmas.is_empty() {
        opt.set_floats("hires.sigmas", &params.custom_sigmas)?;
    }
    Ok(())
}

fn apply_tiling_params(opt: &Opt, model_config: &ModelConfig) -> Result<(), DiffusionError> {
    if !model_config.vae_tiling && !model_config.vae_temporal_tiling {
        return Ok(());
    }
    opt.set_bool("vae_tiling.enabled", model_config.vae_tiling)?;
    opt.set_bool(
        "vae_tiling.temporal_tiling",
        model_config.vae_temporal_tiling,
    )?;
    opt.set_int(
        "vae_tiling.tile_size_w",
        model_config.vae_tile_size.0 as i64,
    )?;
    opt.set_int(
        "vae_tiling.tile_size_h",
        model_config.vae_tile_size.1 as i64,
    )?;
    opt.set_float(
        "vae_tiling.target_overlap",
        model_config.vae_tile_overlap as f64,
    )?;
    opt.set_float(
        "vae_tiling.rel_size_w",
        model_config.vae_relative_tile_size.0 as f64,
    )?;
    opt.set_float(
        "vae_tiling.rel_size_h",
        model_config.vae_relative_tile_size.1 as f64,
    )?;
    set_optional_string(
        opt,
        "vae_tiling.extra_tiling_args",
        &model_config.vae_extra_tiling_args,
    )?;
    Ok(())
}

fn load_rgb_tensor(source: &InputImage) -> Result<Tensor, DiffusionError> {
    let image = load_rgb_image(source)?;
    Tensor::from_rgb(&image)
}

fn load_mask_tensor(source: &InputImage) -> Result<Tensor, DiffusionError> {
    let image = load_rgb_image(source)?;
    let gray = image::DynamicImage::ImageRgb8(image).to_luma8();
    Tensor::from_gray(&gray)
}

fn load_control_tensor(path: &CLibPath) -> Result<Option<Tensor>, DiffusionError> {
    if path.is_empty() {
        return Ok(None);
    }
    let image = image::open(PathBuf::from(path))?.to_rgb8();
    Tensor::from_rgb(&image).map(Some)
}

fn preview_images(frames: *const *const sd_tensor_t, frame_count: i32) -> Vec<RgbImage> {
    if frames.is_null() || frame_count <= 0 {
        return Vec::new();
    }
    unsafe { std::slice::from_raw_parts(frames, frame_count as usize) }
        .iter()
        .filter_map(|&frame| TensorView::from_ptr(frame))
        .filter_map(|frame| frame.into_rgb())
        .collect()
}

fn native_audio_descriptor(audio: &AudioBuffer) -> Result<(Tensor, sd_audio_t), DiffusionError> {
    let tensor = Tensor::from_audio(&audio.samples, audio.channels)?;
    let descriptor = sd_audio_t {
        sample_rate: audio.sample_rate,
        data: tensor.raw(),
    };
    Ok((tensor, descriptor))
}

fn upscale_image(
    upscale_repeats: i32,
    upscaler: *mut diffusion_rs_sys::sd_upscaler_t,
    image: RgbImage,
) -> Result<RgbImage, DiffusionError> {
    if upscaler.is_null() || upscale_repeats <= 0 {
        return Ok(image);
    }
    let mut current = image;
    for _ in 0..upscale_repeats {
        let input = Tensor::from_rgb(&current)?;
        let opt = Opt::upscale()?;
        opt.set_tensor("image", &input)?;
        let mut result_out = null_mut();
        let status = unsafe { sd_upscale(upscaler, opt.raw(), &mut result_out) };
        if status != diffusion_rs_sys::sd_status_t::SD_STATUS_OK {
            return Err(status_error(status, "upscale image"));
        }
        let result = NativeResult::from_raw(result_out).ok_or(DiffusionError::Upscaler)?;
        current = result
            .image(0)
            .and_then(|view| view.into_rgb())
            .ok_or(DiffusionError::Upscaler)?;
    }
    Ok(current)
}

fn final_video_progress(final_frames: Vec<RgbImage>, audio: Option<AudioBuffer>) -> ExtProgress {
    match audio {
        Some(audio) => ExtProgress::FinalFramesWithAudio(final_frames, audio),
        None => ExtProgress::FinalFrames(final_frames),
    }
}

/// Generate an image and receive progress, preview images and final images
/// via callback.
/// Note: All images are exclusively delivered in-memory via the callback, and the file output specified in the config is ignored when using this function.
pub fn gen_img_with_ext_progress(
    config: &Config,
    model_config: &mut ModelConfig,
    sender: Sender<ExtProgress>,
) -> Result<(), DiffusionError> {
    gen_img_maybe_progress(config, model_config, None, Some(sender))
}

/// Generate a video and stream previews/final frames in-memory.
///
/// Callers should expect `ExtProgress::PreviewFrames` preview events and a final
/// `ExtProgress::FinalFrames` or `ExtProgress::FinalFramesWithAudio` event.
/// `stable-diffusion.cpp` may normalize the final frame count to `4n+1`, so the
/// returned frame count can differ from the requested `video_frames`.
pub fn gen_video_with_ext_progress(
    config: &VideoConfig,
    model_config: &mut ModelConfig,
    sender: Sender<ExtProgress>,
) -> Result<(), DiffusionError> {
    gen_video_maybe_progress(config, model_config, None, Some(sender))
}

/// Generate an image and receive update via queue
pub fn gen_img_with_progress(
    config: &Config,
    model_config: &mut ModelConfig,
    sender: Sender<Progress>,
) -> Result<(), DiffusionError> {
    gen_img_maybe_progress(config, model_config, Some(sender), None)
}

/// Generate a video while only receiving step-based progress updates.
pub fn gen_video_with_progress(
    config: &VideoConfig,
    model_config: &mut ModelConfig,
    sender: Sender<Progress>,
) -> Result<(), DiffusionError> {
    gen_video_maybe_progress(config, model_config, Some(sender), None)
}

/// Generate an image
pub fn gen_img(config: &Config, model_config: &mut ModelConfig) -> Result<(), DiffusionError> {
    gen_img_maybe_progress(config, model_config, None, None)
}

fn progress_frames(frames: &sd_progress_frames_t) -> Vec<RgbImage> {
    preview_images(frames.frames, frames.frame_count)
}

enum ProgressSink {
    None,
    Simple(Sender<Progress>),
    Ext(Sender<ExtProgress>),
}

struct ProgressRegistration<'a> {
    sender: Option<&'a Sender<Progress>>,
    ext_sender: Option<&'a Sender<ExtProgress>>,
    preview_output: Option<&'a Path>,
    preview_mode: PreviewType,
    preview_interval: i32,
    preview_denoised: Option<bool>,
    preview_noisy: bool,
    console_progress: Option<bool>,
}

struct GenerationProgressState {
    sink: ProgressSink,
    preview_output: Option<PathBuf>,
    prefer_noisy_preview_output: bool,
    last_event: Option<Instant>,
}

struct GenerationCallbacksGuard {
    sd_ctx: *mut sd_ctx_t,
    registered: bool,
    progress_state: Option<Box<GenerationProgressState>>,
}

impl GenerationCallbacksGuard {
    fn new(sd_ctx: *mut sd_ctx_t) -> Self {
        Self {
            sd_ctx,
            registered: false,
            progress_state: None,
        }
    }

    fn register_progress(&mut self, reg: ProgressRegistration<'_>) -> Result<(), DiffusionError> {
        let has_channel = reg.sender.is_some() || reg.ext_sender.is_some();
        let preview_enabled = reg.preview_mode != PreviewType::PREVIEW_NONE
            && (has_channel || reg.preview_output.is_some());
        let console_progress = reg.console_progress.unwrap_or(!has_channel);
        if !has_channel && !preview_enabled && console_progress {
            return Ok(());
        }

        let sink = if let Some(sender) = reg.sender {
            ProgressSink::Simple(sender.clone())
        } else if let Some(ext_sender) = reg.ext_sender {
            ProgressSink::Ext(ext_sender.clone())
        } else {
            ProgressSink::None
        };

        let preview_denoised = if preview_enabled {
            reg.preview_denoised.unwrap_or(!reg.preview_noisy)
        } else {
            false
        };
        let preview_noisy = if preview_enabled {
            reg.preview_noisy
        } else {
            false
        };

        unsafe extern "C" fn generation_progress_callback(
            progress: *const sd_generation_progress_t,
            data: *mut c_void,
        ) {
            let _ = catch_unwind(|| unsafe {
                if progress.is_null() || data.is_null() {
                    return;
                }
                let state = &mut *data.cast::<GenerationProgressState>();
                let event = generation_progress_from_raw(&*progress, &mut state.last_event);
                if let Some(path) = &state.preview_output
                    && let Some(sampling) = event.sampling()
                {
                    let frame = if state.prefer_noisy_preview_output {
                        sampling.noisy.first().or_else(|| sampling.denoised.first())
                    } else {
                        sampling.denoised.first().or_else(|| sampling.noisy.first())
                    };
                    if let Some(image) = frame {
                        let _ = image.save(path);
                    }
                }
                match &state.sink {
                    ProgressSink::None => {}
                    ProgressSink::Simple(sender) => {
                        let _ = sender.send(event);
                    }
                    ProgressSink::Ext(sender) => {
                        let (denoised, noisy) = event
                            .sampling()
                            .map(|sampling| (sampling.denoised.clone(), sampling.noisy.clone()))
                            .unwrap_or_default();
                        let _ = sender.send(ExtProgress::Progress(event));
                        if !denoised.is_empty() {
                            let _ = sender.send(ExtProgress::PreviewFrames(denoised));
                        }
                        if !noisy.is_empty() {
                            let _ = sender.send(ExtProgress::PreviewFrames(noisy));
                        }
                    }
                }
            });
        }

        let mode = cstring(if preview_enabled {
            preview_mode_wire_name(reg.preview_mode)
        } else {
            "none"
        });
        let options = sd_progress_options_t {
            console_progress,
            preview: sd_preview_options_t {
                mode: mode.as_ptr(),
                interval: reg.preview_interval,
                denoised: preview_denoised,
                noisy: preview_noisy,
            },
        };

        let mut state = Box::new(GenerationProgressState {
            sink,
            preview_output: reg.preview_output.map(Path::to_path_buf),
            prefer_noisy_preview_output: !preview_denoised && preview_noisy,
            last_event: None,
        });
        let state_ptr = (&mut *state as *mut GenerationProgressState).cast::<c_void>();
        let status = unsafe {
            sd_ctx_set_progress_callback(
                self.sd_ctx,
                Some(generation_progress_callback),
                state_ptr,
                &options,
            )
        };
        if status != diffusion_rs_sys::sd_status_t::SD_STATUS_OK {
            return Err(status_error(status, "register progress callback"));
        }
        self.progress_state = Some(state);
        self.registered = true;
        Ok(())
    }
}

impl Drop for GenerationCallbacksGuard {
    fn drop(&mut self) {
        if self.registered {
            unsafe {
                sd_ctx_set_progress_callback(self.sd_ctx, None, null_mut(), null());
            }
        }
    }
}

unsafe fn c_str_to_string(ptr: *const c_char) -> String {
    if ptr.is_null() {
        String::new()
    } else {
        unsafe { CStr::from_ptr(ptr) }
            .to_string_lossy()
            .into_owned()
    }
}

unsafe fn generation_progress_from_raw(
    raw: &sd_generation_progress_t,
    last_event: &mut Option<Instant>,
) -> Progress {
    let now = Instant::now();
    let delta = last_event
        .replace(now)
        .map_or(0.0, |prev| now.duration_since(prev).as_secs_f32());
    let stage = unsafe { c_str_to_string(raw.stage) };
    let stage_data = if raw.stage_data.is_null() {
        None
    } else {
        match stage.as_str() {
            "sampling" => {
                let sampling = unsafe { &*raw.stage_data.cast::<sd_sampling_progress_t>() };
                Some(ProgressStageData::Sampling(SamplingProgress {
                    sample_pass: sampling.sample_pass,
                    step_seconds: sampling.step_seconds,
                    denoised: progress_frames(&sampling.denoised),
                    noisy: progress_frames(&sampling.noisy),
                }))
            }
            "loading" => {
                let loading = unsafe { &*raw.stage_data.cast::<sd_loading_progress_t>() };
                Some(ProgressStageData::Loading(LoadingProgress {
                    bytes_processed: loading.bytes_processed,
                    elapsed_seconds: loading.elapsed_seconds,
                }))
            }
            _ => None,
        }
    };
    let time = match &stage_data {
        Some(ProgressStageData::Sampling(sampling)) => sampling.step_seconds,
        Some(ProgressStageData::Loading(loading)) => loading.elapsed_seconds,
        None => delta,
    };
    Progress {
        stage,
        detail: unsafe { c_str_to_string(raw.detail) },
        unit: unsafe { c_str_to_string(raw.unit) },
        completed: raw.completed,
        total: (raw.total > 0).then_some(raw.total),
        time,
        stage_data,
    }
}

fn gen_img_maybe_progress(
    config: &Config,
    model_config: &mut ModelConfig,
    sender: Option<Sender<Progress>>,
    ext_sender: Option<Sender<ExtProgress>>,
) -> Result<(), DiffusionError> {
    let files = output_files(config.output.as_deref(), config.batch_count.unwrap_or(1));

    let has_init_image = config.init_img.is_present();
    let has_mask_image = config.mask_img.is_present();

    let sd_ctx = unsafe { model_config.diffusion_ctx()? };
    let mut _guard = GenerationCallbacksGuard::new(sd_ctx);
    model_config.cancel_state.reset();
    let upscaler_ctx = unsafe { model_config.upscaler_ctx()? }.unwrap_or(null_mut());

    let opt = Opt::image()?;
    opt.set_str("prompt", &cstring(&config.prompt))?;
    opt.set_str("negative_prompt", config.negative_prompt.as_c_str())?;
    if config.clip_skip != ClipSkip::Unspecified {
        opt.set_int("clip_skip", config.clip_skip as i64)?;
    }
    if let Some(width) = config.width {
        opt.set_int("width", width as i64)?;
    }
    if let Some(height) = config.height {
        opt.set_int("height", height as i64)?;
    }
    if let Some(strength) = config.strength {
        opt.set_float("strength", strength as f64)?;
    }
    if let Some(seed) = config.seed {
        opt.set_int("seed", seed)?;
    }
    if let Some(batch_count) = config.batch_count {
        opt.set_int("batch_count", batch_count as i64)?;
    }
    // The C API treats the presence of this key as an explicit request for the
    // Qwen Image Layered model and rejects it for every other model. Omit it at
    // the upstream default, which stable-diffusion.cpp already applies.
    if config.qwen_image_layers != DEFAULT_QWEN_IMAGE_LAYERS {
        opt.set_int("qwen_image_layers", config.qwen_image_layers as i64)?;
    }
    if let Some(control_strength) = config.control_strength {
        opt.set_float("control_strength", control_strength as f64)?;
    }
    if !model_config.photo_maker.is_empty()
        || config.pm_style_strength != DEFAULT_PM_STYLE_STRENGTH
    {
        opt.set_float("photomaker.style_strength", config.pm_style_strength as f64)?;
    }
    set_optional_path(&opt, "pulid.id_embedding_path", &config.pulid_id_embedding)?;
    if !config.pulid_id_embedding.is_empty()
        || !model_config.pulid_weights.is_empty()
        || config.pulid_id_weight != DEFAULT_PULID_ID_WEIGHT
    {
        opt.set_float("pulid.id_weight", config.pulid_id_weight as f64)?;
    }
    opt.set_bool(
        "circular_x",
        model_config.circular || model_config.circular_x,
    )?;
    opt.set_bool(
        "circular_y",
        model_config.circular || model_config.circular_y,
    )?;

    // Keep every tensor alive until after the generation call. The setters retain
    // their own reference, but holding the handles keeps the intent explicit.
    let mut init_tensor = None;
    if has_init_image {
        let tensor = load_rgb_tensor(&config.init_img)?;
        opt.set_tensor("init_image", &tensor)?;
        init_tensor = Some(tensor);
    }
    let mut mask_tensor = None;
    if has_mask_image {
        let tensor = load_mask_tensor(&config.mask_img)?;
        opt.set_tensor("mask_image", &tensor)?;
        mask_tensor = Some(tensor);
    }
    let mut control_tensor = load_control_tensor(&config.control_image)?;
    if let Some(tensor) = &control_tensor {
        opt.set_tensor("control_image", tensor)?;
    }
    let ref_tensors = config
        .ref_images
        .iter()
        .map(load_rgb_tensor)
        .collect::<Result<Vec<_>, _>>()?;
    if !ref_tensors.is_empty() {
        opt.set_tensors("ref_images", &ref_tensors)?;
    }

    apply_sample_params(
        &opt,
        &config.sample_params,
        "sample",
        &model_config.extra_sample_params,
        model_config.timestep_shift,
        model_config.flow_shift,
        model_config.scheduler,
        false,
    )?;
    apply_cache_params(&opt, &config.cache.0, config.cache.1.as_ref())?;
    apply_hires_params(
        &opt,
        model_config.hires_params.0,
        &model_config.hires_params.1,
        model_config.hires_params.2.as_ref(),
    )?;
    apply_tiling_params(&opt, model_config)?;

    let loras: Vec<sd_lora_t> = model_config
        .lora_models
        .iter()
        .map(|(c_path, spec)| sd_lora_t {
            is_high_noise: spec.is_high_noise,
            multiplier: spec.multiplier,
            path: c_path.as_ptr(),
        })
        .collect();
    if !loras.is_empty() {
        opt.set_loras("loras", &loras)?;
    }

    let image_preprocess = image_preprocess_rules(&config.image_preprocess, config.canny);
    if !image_preprocess.is_empty() {
        opt.set_str("image_preprocess.rules", image_preprocess.as_c_str())?;
    }

    _guard.register_progress(ProgressRegistration {
        sender: sender.as_ref(),
        ext_sender: ext_sender.as_ref(),
        preview_output: if ext_sender.is_some() {
            None
        } else {
            config.preview_output.as_deref()
        },
        preview_mode: config.preview_mode,
        preview_interval: config.preview_interval,
        preview_denoised: config.preview_denoised,
        preview_noisy: config.preview_noisy,
        console_progress: config.console_progress,
    })?;

    let mut result_out = null_mut();
    let status = unsafe { sd_generate_image(sd_ctx, opt.raw(), &mut result_out) };
    if status != diffusion_rs_sys::sd_status_t::SD_STATUS_OK {
        return Err(status_error(status, "generate image"));
    }
    let result = NativeResult::from_raw(result_out).ok_or(DiffusionError::Forward)?;
    let completed_images = result.image_count();
    if completed_images == 0 {
        return Err(
            if model_config.cancel_state.mode() == GenerationCancelMode::Reset {
                DiffusionError::Forward
            } else {
                DiffusionError::Cancelled
            },
        );
    }

    if let Some(ext_sender) = ext_sender.as_ref() {
        for index in 0..completed_images {
            let image = result
                .image(index)
                .and_then(|view| view.into_rgb())
                .ok_or(DiffusionError::Forward)?;
            let image = upscale_image(model_config.upscale_repeats, upscaler_ctx, image)?;
            let _ = ext_sender.send(ExtProgress::FinalImage(image));
        }
    } else {
        for (index, path) in (0..completed_images).zip(files) {
            let image = result
                .image(index)
                .and_then(|view| view.into_rgb())
                .ok_or(DiffusionError::Forward)?;
            let params = result.generation_info(index);
            let image = upscale_image(model_config.upscale_repeats, upscaler_ctx, image)?;
            save_img(&image, &path, params.as_deref())?;
        }
    }

    drop(control_tensor.take());
    drop(init_tensor.take());
    drop(mask_tensor.take());
    drop(ref_tensors);
    drop(loras);
    Ok(())
}

fn gen_video_maybe_progress(
    config: &VideoConfig,
    model_config: &mut ModelConfig,
    sender: Option<Sender<Progress>>,
    ext_sender: Option<Sender<ExtProgress>>,
) -> Result<(), DiffusionError> {
    let has_init_image = config.init_img.is_present();
    let has_end_image = config.end_img.is_present();

    let sd_ctx = unsafe { model_config.diffusion_ctx()? };
    let mut _guard = GenerationCallbacksGuard::new(sd_ctx);
    model_config.cancel_state.reset();

    let opt = Opt::video()?;
    opt.set_str("prompt", &cstring(&config.prompt))?;
    opt.set_str("negative_prompt", config.negative_prompt.as_c_str())?;
    if config.clip_skip != ClipSkip::Unspecified {
        opt.set_int("clip_skip", config.clip_skip as i64)?;
    }
    if let Some(width) = config.width {
        opt.set_int("width", width as i64)?;
    }
    if let Some(height) = config.height {
        opt.set_int("height", height as i64)?;
    }
    if let Some(strength) = config.strength {
        opt.set_float("strength", strength as f64)?;
    }
    if let Some(seed) = config.seed {
        opt.set_int("seed", seed)?;
    }
    if let Some(video_frames) = config.video_frames {
        opt.set_int("video_frames", video_frames as i64)?;
    }
    if config.fps > 0 {
        opt.set_int("fps", config.fps as i64)?;
    }
    if let Some(moe_boundary) = config.moe_boundary {
        opt.set_float("moe_boundary", moe_boundary as f64)?;
    }
    if let Some(vace_strength) = config.vace_strength {
        opt.set_float("vace_strength", vace_strength as f64)?;
    }
    opt.set_bool(
        "circular_x",
        model_config.circular || model_config.circular_x,
    )?;
    opt.set_bool(
        "circular_y",
        model_config.circular || model_config.circular_y,
    )?;

    let mut init_tensor = None;
    if has_init_image {
        let tensor = load_rgb_tensor(&config.init_img)?;
        opt.set_tensor("init_image", &tensor)?;
        init_tensor = Some(tensor);
    }
    let mut end_tensor = None;
    if has_end_image {
        let tensor = load_rgb_tensor(&config.end_img)?;
        opt.set_tensor("end_image", &tensor)?;
        end_tensor = Some(tensor);
    }
    let ref_tensors = config
        .ref_images
        .iter()
        .map(load_rgb_tensor)
        .collect::<Result<Vec<_>, _>>()?;
    if !ref_tensors.is_empty() {
        opt.set_tensors("ref_images", &ref_tensors)?;
    }

    let mut control_frame_tensors = Vec::new();
    if !config.control_frames.is_empty() {
        let frames = config
            .control_frames
            .iter()
            .map(load_rgb_image)
            .collect::<Result<Vec<_>, _>>()?;
        let tensor = Tensor::from_frames(&frames)?;
        opt.set_tensor("control_frames", &tensor)?;
        control_frame_tensors.push(tensor);
    }

    let mut ref_video_tensors = Vec::new();
    let mut ref_video_audio_tensors = Vec::new();
    let mut ref_videos = Vec::new();
    for video in &config.ref_videos {
        let frames = video
            .frames
            .iter()
            .map(load_rgb_image)
            .collect::<Result<Vec<_>, _>>()?;
        let tensor = Tensor::from_frames(&frames)?;
        let audio = if let Some(audio) = &video.audio {
            let (audio_tensor, descriptor) = native_audio_descriptor(audio)?;
            ref_video_audio_tensors.push(audio_tensor);
            descriptor
        } else {
            sd_audio_t {
                sample_rate: 0,
                data: std::ptr::null(),
            }
        };
        ref_videos.push(sd_video_t {
            data: tensor.raw(),
            fps: video.fps,
            audio,
        });
        ref_video_tensors.push(tensor);
    }
    if !ref_videos.is_empty() {
        opt.set_videos("ref_videos", &ref_videos)?;
    }

    let mut ref_audio_tensors = Vec::new();
    let mut ref_audios = Vec::new();
    for audio in &config.ref_audios {
        let (tensor, descriptor) = native_audio_descriptor(audio)?;
        ref_audios.push(descriptor);
        ref_audio_tensors.push(tensor);
    }
    if !ref_audios.is_empty() {
        opt.set_audios("ref_audios", &ref_audios)?;
    }

    apply_sample_params(
        &opt,
        &config.sample_params,
        "sample",
        &model_config.extra_sample_params,
        model_config.timestep_shift,
        model_config.flow_shift,
        model_config.scheduler,
        false,
    )?;
    apply_sample_params(
        &opt,
        &config.high_noise_sample_params,
        "high_noise_sample",
        &model_config.extra_sample_params,
        0,
        f32::INFINITY,
        Scheduler::SCHEDULER_COUNT,
        true,
    )?;
    apply_cache_params(&opt, &config.cache.0, config.cache.1.as_ref())?;
    apply_hires_params(
        &opt,
        config.hires_params.0,
        &config.hires_params.1,
        config.hires_params.2.as_ref(),
    )?;
    apply_tiling_params(&opt, model_config)?;

    let loras: Vec<sd_lora_t> = model_config
        .lora_models
        .iter()
        .map(|(c_path, spec)| sd_lora_t {
            is_high_noise: spec.is_high_noise,
            multiplier: spec.multiplier,
            path: c_path.as_ptr(),
        })
        .collect();
    if !loras.is_empty() {
        opt.set_loras("loras", &loras)?;
    }

    if !config.image_preprocess.is_empty() {
        opt.set_str("image_preprocess.rules", config.image_preprocess.as_c_str())?;
    }

    _guard.register_progress(ProgressRegistration {
        sender: sender.as_ref(),
        ext_sender: ext_sender.as_ref(),
        preview_output: None,
        preview_mode: config.preview_mode,
        preview_interval: config.preview_interval,
        preview_denoised: config.preview_denoised,
        preview_noisy: config.preview_noisy,
        console_progress: config.console_progress,
    })?;

    let mut result_out = null_mut();
    let status = unsafe { sd_generate_video(sd_ctx, opt.raw(), &mut result_out) };
    if status != diffusion_rs_sys::sd_status_t::SD_STATUS_OK {
        return Err(status_error(status, "generate video"));
    }
    let result = NativeResult::from_raw(result_out).ok_or(DiffusionError::Forward)?;
    let mut frames = Vec::with_capacity(result.image_count());
    for index in 0..result.image_count() {
        if let Some(image) = result.image(index).and_then(|view| view.into_rgb()) {
            frames.push(image);
        }
    }
    if let Some(sender) = ext_sender.as_ref() {
        let _ = sender.send(final_video_progress(frames, result.audio()));
    }

    drop(init_tensor.take());
    drop(end_tensor.take());
    drop(ref_tensors);
    drop(control_frame_tensors);
    drop(ref_video_tensors);
    drop(ref_video_audio_tensors);
    drop(ref_audio_tensors);
    drop(loras);
    Ok(())
}

fn save_img(image: &RgbImage, path: &Path, params: Option<&str>) -> Result<(), DiffusionError> {
    image.save(path).map_err(DiffusionError::StoreImages)?;
    if let Some(params) = params {
        let mut metadata = Metadata::new();
        metadata.set_tag(ExifTag::ImageDescription(params.to_string()));
        metadata.write_to_file(path)?;
    }
    Ok(())
}
#[cfg(test)]
mod tests {
    use image::{DynamicImage, ImageBuffer, Rgb, Rgba};
    use std::fs;
    use std::path::PathBuf;

    use crate::{
        api::{ConfigBuilderError, ModelConfigBuilder},
        util::download_file_hf_hub,
    };

    use super::{
        AudioBuffer, ConfigBuilder, ExtProgress, GenerationCancelMode, HiresParamsBuilder,
        SampleMethod, SampleParamsBuilder, Scheduler, TaylorSeerCacheParamsBuilder, Tensor,
        Upscaler, VideoConfigBuilder, final_video_progress, gen_img, image_preprocess_rules,
        preview_images,
    };

    #[test]
    fn test_required_args_txt2img() {
        assert!(ConfigBuilder::default().build().is_err());
        assert!(ModelConfigBuilder::default().build().is_err());
        ModelConfigBuilder::default()
            .model(PathBuf::from("./test.ckpt"))
            .build()
            .unwrap();

        ConfigBuilder::default()
            .prompt("a lovely cat driving a sport car")
            .build()
            .unwrap();

        assert!(matches!(
            ConfigBuilder::default()
                .prompt("a lovely cat driving a sport car")
                .batch_count(10)
                .output(PathBuf::from("./output.png"))
                .build(),
            Err(ConfigBuilderError::ValidationError(_))
        ));

        ConfigBuilder::default()
            .prompt("a lovely cat driving a sport car")
            .batch_count(10)
            .build()
            .unwrap();

        ConfigBuilder::default()
            .prompt("a lovely cat driving a sport car")
            .build()
            .unwrap();

        ConfigBuilder::default()
            .prompt("a lovely duck drinking water from a bottle")
            .batch_count(2)
            .output(PathBuf::from("./"))
            .build()
            .unwrap();
    }

    #[test]
    fn test_required_args_video() {
        VideoConfigBuilder::default()
            .prompt("a lovely cat driving a sport car")
            .build()
            .unwrap();

        assert!(matches!(
            VideoConfigBuilder::default()
                .prompt("a lovely cat driving a sport car")
                .video_frames(0)
                .build(),
            Err(ConfigBuilderError::ValidationError(_))
        ));
    }

    #[test]
    fn test_video_control_frame_validation() {
        let control_path = PathBuf::from("video_control_validation_test.png");
        let frame = ImageBuffer::from_pixel(2, 2, Rgb([255u8, 0, 0]));
        frame.save(&control_path).unwrap();

        let result = VideoConfigBuilder::default()
            .prompt("a lovely cat driving a sport car")
            .control_frames(vec![control_path.clone()])
            .build();

        fs::remove_file(&control_path).unwrap();
        assert!(result.is_ok());
    }

    #[test]
    fn test_in_memory_image_sources_build() {
        let image = ImageBuffer::from_pixel(2, 2, Rgb([255u8, 0, 0]));

        let config = ConfigBuilder::default()
            .prompt("a lovely cat driving a sport car")
            .init_img(image.clone())
            .mask_img(image.clone())
            .ref_images(vec![image.clone()])
            .build();
        assert!(config.is_ok());

        let video_config = VideoConfigBuilder::default()
            .prompt("a lovely cat driving a sport car")
            .init_img(image.clone())
            .end_img(image.clone())
            .control_frames(vec![image])
            .build();
        assert!(video_config.is_ok());
    }

    #[test]
    fn test_new_api_params_build() {
        let hires = HiresParamsBuilder::default()
            .custom_sigmas(vec![1.0, 0.5])
            .build()
            .unwrap();

        let model_config = ModelConfigBuilder::default()
            .model(PathBuf::from("./test.ckpt"))
            .audio_vae(PathBuf::from("./audio_vae.gguf"))
            .embeddings_connectors(PathBuf::from("./connectors"))
            .pulid_weights(PathBuf::from("./pulid.safetensors"))
            .vae_temporal_tiling(true)
            .vae_extra_tiling_args("{\"temporal\":true}")
            .extra_sample_params("{\"sample\":true}")
            .backend("cpu")
            .params_backend("cpu")
            .eager_load(true)
            .tensor_type_rules("vae=f16")
            .split_mode("diffusion=row")
            .auto_fit(true)
            .model_args("custom_arg=true")
            .rpc_servers("127.0.0.1:50052")
            .max_vram_spec("cuda=8,cpu=0")
            .hires_params(Upscaler::SD_HIRES_UPSCALER_LATENT, hires.clone(), None)
            .build()
            .unwrap();
        model_config.ctx_opt().unwrap();

        assert_eq!(
            PathBuf::from(&model_config.audio_vae),
            PathBuf::from("./audio_vae.gguf")
        );
        assert_eq!(
            PathBuf::from(&model_config.embeddings_connectors),
            PathBuf::from("./connectors")
        );
        assert_eq!(
            PathBuf::from(&model_config.pulid_weights),
            PathBuf::from("./pulid.safetensors")
        );
        assert!(model_config.vae_temporal_tiling);
        assert_eq!(
            model_config.vae_extra_tiling_args.0.to_str().unwrap(),
            "{\"temporal\":true}"
        );
        assert_eq!(
            model_config.extra_sample_params.0.to_str().unwrap(),
            "{\"sample\":true}"
        );
        assert_eq!(model_config.backend.0.to_str().unwrap(), "cpu");
        assert_eq!(model_config.params_backend.0.to_str().unwrap(), "cpu");
        assert!(model_config.eager_load);
        assert!(model_config.auto_fit);
        assert_eq!(
            model_config.tensor_type_rules.0.to_str().unwrap(),
            "vae=f16"
        );
        assert_eq!(model_config.split_mode.0.to_str().unwrap(), "diffusion=row");
        assert_eq!(
            model_config.model_args.0.to_str().unwrap(),
            "custom_arg=true"
        );
        assert_eq!(
            model_config.rpc_servers.0.to_str().unwrap(),
            "127.0.0.1:50052"
        );
        assert_eq!(
            model_config.max_vram_spec.0.to_str().unwrap(),
            "cuda=8,cpu=0"
        );
        assert_eq!(model_config.hires_params.1.custom_sigmas, vec![1.0, 0.5]);

        let video_config = VideoConfigBuilder::default()
            .prompt("a lovely cat driving a sport car")
            .fps(24)
            .img_cfg_scale(2.0_f32)
            .high_noise_sample_params(
                SampleParamsBuilder::default()
                    .img_cfg_scale(1.5_f32)
                    .sigmas(vec![1.0, 0.25])
                    .scheduler(Scheduler::KARRAS_SCHEDULER)
                    .build()
                    .unwrap(),
            )
            .sigmas(vec![1.0, 0.5])
            .video_hires_params(Upscaler::SD_HIRES_UPSCALER_LATENT, hires, None)
            .build()
            .unwrap();
        assert_eq!(video_config.fps, 24);
        assert_eq!(video_config.sample_params.img_cfg_scale, Some(2.0));
        assert_eq!(video_config.sample_params.sigmas, Some(vec![1.0, 0.5]));
        assert_eq!(
            video_config.high_noise_sample_params.img_cfg_scale,
            Some(1.5)
        );
        assert_eq!(
            video_config.high_noise_sample_params.sigmas,
            Some(vec![1.0, 0.25])
        );
        assert_eq!(
            video_config.high_noise_sample_params.scheduler,
            Some(Scheduler::KARRAS_SCHEDULER)
        );
        assert_eq!(video_config.hires_params.1.custom_sigmas, vec![1.0, 0.5]);

        let rebuilt = VideoConfigBuilder::from(video_config).build().unwrap();
        assert_eq!(rebuilt.fps, 24);
        assert_eq!(rebuilt.sample_params.sigmas, Some(vec![1.0, 0.5]));
        assert_eq!(
            rebuilt.high_noise_sample_params.sigmas,
            Some(vec![1.0, 0.25])
        );
        assert_eq!(rebuilt.hires_params.1.custom_sigmas, vec![1.0, 0.5]);

        let image_config = ConfigBuilder::default()
            .prompt("a lovely cat driving a sport car")
            .pulid_id_embedding(PathBuf::from("./pulid-id.safetensors"))
            .pulid_id_weight(0.75_f32)
            .img_cfg_scale(2.5_f32)
            .qwen_image_layers(5)
            .build()
            .unwrap();
        assert_eq!(
            PathBuf::from(&image_config.pulid_id_embedding),
            PathBuf::from("./pulid-id.safetensors")
        );
        assert_eq!(image_config.pulid_id_weight, 0.75);
        assert_eq!(image_config.sample_params.img_cfg_scale, Some(2.5));
        assert_eq!(image_config.qwen_image_layers, 5);

        let taylor = TaylorSeerCacheParamsBuilder::default()
            .n_derivatives(3)
            .skip_interval(2)
            .max_cached_steps(10)
            .max_continuous_cached_steps(4)
            .build()
            .unwrap();
        let cached = ConfigBuilder::default()
            .prompt("cache")
            .taylor_seer_caching_with_params(taylor)
            .build()
            .unwrap();
        assert_eq!(cached.cache.0.taylorseer_n_derivatives, 3);
        assert_eq!(cached.cache.0.max_cached_steps, 10);
    }

    #[test]
    fn test_default_option_keys_are_accepted() {
        let hires = HiresParamsBuilder::default().build().unwrap();
        let model_config = ModelConfigBuilder::default()
            .model(PathBuf::from("./test.ckpt"))
            .build()
            .unwrap();

        model_config.ctx_opt().unwrap();

        let image_opt = super::Opt::image().unwrap();
        super::apply_sample_params(
            &image_opt,
            &SampleParamsBuilder::default().build().unwrap(),
            "sample",
            &super::CLibString::default(),
            0,
            f32::INFINITY,
            Scheduler::SCHEDULER_COUNT,
            false,
        )
        .unwrap();
        super::apply_cache_params(&image_opt, &super::CacheParams::default(), None).unwrap();
        super::apply_hires_params(&image_opt, Upscaler::SD_HIRES_UPSCALER_NONE, &hires, None)
            .unwrap();
        super::apply_tiling_params(&image_opt, &model_config).unwrap();

        let video_opt = super::Opt::video().unwrap();
        super::apply_sample_params(
            &video_opt,
            &SampleParamsBuilder::default().build().unwrap(),
            "high_noise_sample",
            &super::CLibString::default(),
            0,
            f32::INFINITY,
            Scheduler::SCHEDULER_COUNT,
            true,
        )
        .unwrap();
        super::apply_hires_params(&video_opt, Upscaler::SD_HIRES_UPSCALER_NONE, &hires, None)
            .unwrap();
    }

    #[test]
    fn test_sample_params_default_none_and_validation() {
        let defaults = super::SampleParams::default();
        assert_eq!(defaults.sampling_method, None);
        assert_eq!(defaults.steps, None);
        assert_eq!(defaults.eta, None);
        assert_eq!(defaults.scheduler, None);
        assert_eq!(defaults.sigmas, None);
        assert_eq!(defaults.cfg_scale, None);
        assert_eq!(defaults.img_cfg_scale, None);
        assert_eq!(defaults.guidance, None);
        assert_eq!(defaults.slg_scale, None);
        assert_eq!(defaults.skip_layer, None);
        assert_eq!(defaults.skip_layer_start, None);
        assert_eq!(defaults.skip_layer_end, None);

        assert!(matches!(
            SampleParamsBuilder::default().steps(0).build(),
            Err(ConfigBuilderError::ValidationError(_))
        ));

        let explicit = SampleParamsBuilder::default()
            .sampling_method(SampleMethod::EULER_SAMPLE_METHOD)
            .steps(12)
            .eta(0.5_f32)
            .scheduler(Scheduler::KARRAS_SCHEDULER)
            .sigmas(vec![1.0, 0.5, 0.0])
            .cfg_scale(4.5_f32)
            .img_cfg_scale(2.0_f32)
            .guidance(3.0_f32)
            .build()
            .unwrap();
        let image_opt = super::Opt::image().unwrap();
        super::apply_sample_params(
            &image_opt,
            &explicit,
            "sample",
            &super::CLibString::default(),
            0,
            f32::INFINITY,
            Scheduler::SCHEDULER_COUNT,
            false,
        )
        .unwrap();

        let video_opt = super::Opt::video().unwrap();
        super::apply_sample_params(
            &video_opt,
            &explicit,
            "high_noise_sample",
            &super::CLibString::default(),
            0,
            f32::INFINITY,
            Scheduler::SCHEDULER_COUNT,
            true,
        )
        .unwrap();
    }

    #[test]
    fn test_remaining_params_default_to_none() {
        let model_default = ModelConfigBuilder::default()
            .model(PathBuf::from("./test.ckpt"))
            .build()
            .unwrap();
        assert_eq!(model_default.n_threads, None);

        let model_explicit = ModelConfigBuilder::default()
            .model(PathBuf::from("./test.ckpt"))
            .n_threads(4)
            .build()
            .unwrap();
        assert_eq!(model_explicit.n_threads, Some(4));

        let model_reset = ModelConfigBuilder::default()
            .model(PathBuf::from("./test.ckpt"))
            .n_threads(4)
            .n_threads(0)
            .build()
            .unwrap();
        assert_eq!(model_reset.n_threads, None);

        let image_default = ConfigBuilder::default().prompt("cat").build().unwrap();
        assert_eq!(image_default.strength, None);
        assert_eq!(image_default.control_strength, None);
        assert_eq!(image_default.height, None);
        assert_eq!(image_default.width, None);
        assert_eq!(image_default.seed, None);
        assert_eq!(image_default.batch_count, None);

        let video_default = VideoConfigBuilder::default().prompt("cat").build().unwrap();
        assert_eq!(video_default.strength, None);
        assert_eq!(video_default.height, None);
        assert_eq!(video_default.width, None);
        assert_eq!(video_default.seed, None);
        assert_eq!(video_default.video_frames, None);
        assert_eq!(video_default.moe_boundary, None);
        assert_eq!(video_default.vace_strength, None);
    }

    #[test]
    fn test_image_preprocess_rules_build() {
        use super::CLibString;

        // Empty rules and no canny fall back to the upstream input presets (NULL).
        let empty = image_preprocess_rules(&CLibString::default(), false);
        assert!(empty.is_empty());

        // The legacy canny flag becomes an explicit init rule.
        let canny = image_preprocess_rules(&CLibString::default(), true);
        assert_eq!(canny.to_string_lossy(), "target=init,canny=true");

        // User rules and the canny shortcut are joined with a semicolon.
        let combined =
            image_preprocess_rules(&CLibString::from("target=mask,filter=nearest-exact"), true);
        assert_eq!(
            combined.to_string_lossy(),
            "target=mask,filter=nearest-exact;target=init,canny=true"
        );

        let config = ConfigBuilder::default()
            .prompt("a lovely cat driving a sport car")
            .image_preprocess("target=ref,index=0,mode=none")
            .build()
            .unwrap();
        assert_eq!(
            config.image_preprocess.to_string_lossy(),
            "target=ref,index=0,mode=none"
        );

        let rebuilt = ConfigBuilder::from(&config).build().unwrap();
        assert_eq!(
            rebuilt.image_preprocess.to_string_lossy(),
            "target=ref,index=0,mode=none"
        );

        let video_config = VideoConfigBuilder::default()
            .prompt("a lovely cat driving a sport car")
            .image_preprocess("target=control-frame,index=0,canny=true")
            .build()
            .unwrap();
        let rebuilt_video = VideoConfigBuilder::from(video_config).build().unwrap();
        assert_eq!(
            rebuilt_video.image_preprocess.to_string_lossy(),
            "target=control-frame,index=0,canny=true"
        );
    }

    #[test]
    fn test_cancel_handle_without_context() {
        let model_config = ModelConfigBuilder::default()
            .model(PathBuf::from("./test.ckpt"))
            .build()
            .unwrap();
        let handle = model_config.cancel_handle();

        assert!(!handle.cancel());
        assert!(!handle.cancel_new_latents());
        assert!(!handle.reset());
    }

    #[test]
    fn test_generation_cancel_mode_mapping() {
        assert_eq!(
            diffusion_rs_sys::sd_cancel_mode_t::from(GenerationCancelMode::All),
            diffusion_rs_sys::sd_cancel_mode_t::SD_CANCEL_ALL
        );
        assert_eq!(
            diffusion_rs_sys::sd_cancel_mode_t::from(GenerationCancelMode::NewLatents),
            diffusion_rs_sys::sd_cancel_mode_t::SD_CANCEL_NEW_LATENTS
        );
        assert_eq!(
            diffusion_rs_sys::sd_cancel_mode_t::from(GenerationCancelMode::Reset),
            diffusion_rs_sys::sd_cancel_mode_t::SD_CANCEL_RESET
        );
    }

    #[test]
    fn test_sampler_names_exposed() {
        let names = super::sampler_names();

        assert_eq!(names.len(), SampleMethod::SAMPLE_METHOD_COUNT as usize);
        assert_eq!(
            super::sampler_name(SampleMethod::EULER_SAMPLE_METHOD),
            Some("euler")
        );
        assert!(names.iter().any(|name| name == "dpm++2m_sde_bt"));
    }

    #[test]
    fn test_scheduler_names_exposed() {
        let names = super::scheduler_names();

        assert_eq!(names.len(), Scheduler::SCHEDULER_COUNT as usize);
        assert_eq!(
            super::scheduler_name(Scheduler::DISCRETE_SCHEDULER),
            Some("discrete")
        );
        assert!(names.iter().any(|name| name == "sgm_uniform"));
    }

    #[test]
    fn test_preview_images_from_tensors() {
        let frame_a = Tensor::from_rgb(&ImageBuffer::from_pixel(2, 1, Rgb([255u8, 0, 0]))).unwrap();
        let frame_b = Tensor::from_rgb(&ImageBuffer::from_pixel(2, 1, Rgb([0u8, 0, 255]))).unwrap();
        let frames = [frame_a.raw(), frame_b.raw()];

        let images = preview_images(frames.as_ptr(), frames.len() as i32);
        assert_eq!(images.len(), 2);
        assert_eq!(images[0].get_pixel(0, 0).0, [255, 0, 0]);
        assert_eq!(images[1].get_pixel(0, 0).0, [0, 0, 255]);
    }

    #[test]
    fn test_preview_images_rejects_null_data() {
        assert!(preview_images(std::ptr::null(), 1).is_empty());
        let frames = [std::ptr::null()];
        assert!(preview_images(frames.as_ptr(), 1).is_empty());
    }

    #[test]
    fn test_final_video_progress_without_audio() {
        let frame = ImageBuffer::from_pixel(1, 1, Rgb([10u8, 20, 30]));

        match final_video_progress(vec![frame], None) {
            ExtProgress::FinalFrames(frames) => {
                assert_eq!(frames.len(), 1);
                assert_eq!(frames[0].get_pixel(0, 0).0, [10, 20, 30]);
            }
            other => panic!("expected FinalFrames, got {other:?}"),
        }
    }

    #[test]
    fn test_final_video_progress_with_audio() {
        let frame_a = ImageBuffer::from_pixel(1, 1, Rgb([1u8, 2, 3]));
        let frame_b = ImageBuffer::from_pixel(1, 1, Rgb([4u8, 5, 6]));
        let samples = vec![0.1, 0.2, 0.3, 0.4];
        let audio = AudioBuffer {
            sample_rate: 48_000,
            channels: 2,
            samples: samples.clone(),
        };

        match final_video_progress(vec![frame_a, frame_b], Some(audio)) {
            ExtProgress::FinalFramesWithAudio(frames, audio) => {
                assert_eq!(frames.len(), 2);
                assert_eq!(frames[0].get_pixel(0, 0).0, [1, 2, 3]);
                assert_eq!(frames[1].get_pixel(0, 0).0, [4, 5, 6]);
                assert_eq!(audio.sample_rate, 48_000);
                assert_eq!(audio.channels, 2);
                assert_eq!(audio.samples, samples);
            }
            other => panic!("expected FinalFramesWithAudio, got {other:?}"),
        }
    }

    #[test]
    fn test_generation_progress_from_raw_maps_fields_and_stage_data() {
        use std::ffi::c_void;
        use std::ptr::null;

        let mut last_event = None;
        let first = diffusion_rs_sys::sd_generation_progress_t {
            stage: c"preparing".as_ptr(),
            detail: null(),
            unit: null(),
            completed: 0,
            total: 0,
            stage_data: null(),
        };
        let first_event = unsafe { super::generation_progress_from_raw(&first, &mut last_event) };
        assert_eq!(first_event.stage, "preparing");
        assert_eq!(first_event.detail, "");
        assert_eq!(first_event.unit, "");
        assert_eq!(first_event.sample_pass(), None);
        assert_eq!(first_event.completed, 0);
        assert_eq!(first_event.total, None);
        assert_eq!(first_event.time, 0.0);
        assert_eq!(first_event.stage_data, None);
        assert!(last_event.is_some());

        let denoised_tensor =
            Tensor::from_rgb(&ImageBuffer::from_pixel(2, 1, Rgb([255u8, 0, 0]))).unwrap();
        let noisy_tensor =
            Tensor::from_rgb(&ImageBuffer::from_pixel(2, 1, Rgb([0u8, 255, 0]))).unwrap();
        let denoised_ptrs = [denoised_tensor.raw()];
        let noisy_ptrs = [noisy_tensor.raw()];
        let sampling_raw = diffusion_rs_sys::sd_sampling_progress_t {
            sample_pass: 2,
            step_seconds: 0.42,
            denoised: diffusion_rs_sys::sd_progress_frames_t {
                frame_count: denoised_ptrs.len() as i32,
                frames: denoised_ptrs.as_ptr(),
            },
            noisy: diffusion_rs_sys::sd_progress_frames_t {
                frame_count: noisy_ptrs.len() as i32,
                frames: noisy_ptrs.as_ptr(),
            },
        };
        let sampling_event = diffusion_rs_sys::sd_generation_progress_t {
            stage: c"sampling".as_ptr(),
            detail: c"high_noise".as_ptr(),
            unit: c"steps".as_ptr(),
            completed: 5,
            total: 20,
            stage_data: (&sampling_raw as *const diffusion_rs_sys::sd_sampling_progress_t)
                .cast::<c_void>(),
        };
        let second_event =
            unsafe { super::generation_progress_from_raw(&sampling_event, &mut last_event) };
        assert_eq!(second_event.stage, "sampling");
        assert_eq!(second_event.detail, "high_noise");
        assert_eq!(second_event.unit, "steps");
        assert_eq!(second_event.sample_pass(), Some(2));
        assert_eq!(second_event.completed, 5);
        assert_eq!(second_event.total, Some(20));
        assert_eq!(second_event.time, 0.42);
        let sampling = second_event.sampling().expect("expected sampling payload");
        assert_eq!(sampling.sample_pass, 2);
        assert_eq!(sampling.step_seconds, 0.42);
        assert_eq!(sampling.denoised.len(), 1);
        assert_eq!(sampling.denoised[0].get_pixel(0, 0).0, [255, 0, 0]);
        assert_eq!(sampling.noisy.len(), 1);
        assert_eq!(sampling.noisy[0].get_pixel(0, 0).0, [0, 255, 0]);

        let loading_raw = diffusion_rs_sys::sd_loading_progress_t {
            bytes_processed: 1024 * 1024,
            elapsed_seconds: 1.25,
        };
        let loading_event = diffusion_rs_sys::sd_generation_progress_t {
            stage: c"loading".as_ptr(),
            detail: c"".as_ptr(),
            unit: c"tensors".as_ptr(),
            completed: 10,
            total: 100,
            stage_data: (&loading_raw as *const diffusion_rs_sys::sd_loading_progress_t)
                .cast::<c_void>(),
        };
        let third_event =
            unsafe { super::generation_progress_from_raw(&loading_event, &mut last_event) };
        assert_eq!(third_event.stage, "loading");
        assert_eq!(third_event.unit, "tensors");
        assert_eq!(third_event.completed, 10);
        assert_eq!(third_event.total, Some(100));
        assert_eq!(third_event.time, 1.25);
        assert_eq!(
            third_event.loading(),
            Some(&super::LoadingProgress {
                bytes_processed: 1024 * 1024,
                elapsed_seconds: 1.25,
            })
        );

        let unknown_stage = diffusion_rs_sys::sd_generation_progress_t {
            stage: c"custom_future_stage".as_ptr(),
            detail: null(),
            unit: c"items".as_ptr(),
            completed: 1,
            total: 3,
            // Non-null opaque pointer must not be dereferenced for unrecognized stages.
            stage_data: (&loading_raw as *const diffusion_rs_sys::sd_loading_progress_t)
                .cast::<c_void>(),
        };
        let fourth_event =
            unsafe { super::generation_progress_from_raw(&unknown_stage, &mut last_event) };
        assert_eq!(fourth_event.stage, "custom_future_stage");
        assert_eq!(fourth_event.stage_data, None);
        assert!(fourth_event.time >= 0.0);
    }

    #[test]
    fn test_progress_and_preview_options_round_trip() {
        let config = ConfigBuilder::default()
            .prompt("a cat")
            .preview_mode(super::PreviewType::PREVIEW_PROJ)
            .preview_denoised(true)
            .preview_noisy(true)
            .preview_interval(-3)
            .console_progress(true)
            .build()
            .unwrap();
        assert_eq!(config.preview_denoised, Some(true));
        assert!(config.preview_noisy);
        assert_eq!(config.preview_interval, -3);
        assert_eq!(config.console_progress, Some(true));

        let rebuilt = ConfigBuilder::from(&config).build().unwrap();
        assert_eq!(rebuilt.preview_denoised, Some(true));
        assert!(rebuilt.preview_noisy);
        assert_eq!(rebuilt.preview_interval, -3);
        assert_eq!(rebuilt.console_progress, Some(true));

        let video_config = VideoConfigBuilder::default()
            .prompt("a cat")
            .preview_mode(super::PreviewType::PREVIEW_TAE)
            .preview_denoised(true)
            .preview_noisy(true)
            .preview_interval(0)
            .console_progress(false)
            .build()
            .unwrap();
        let rebuilt_video = VideoConfigBuilder::from(video_config).build().unwrap();
        assert_eq!(rebuilt_video.preview_denoised, Some(true));
        assert!(rebuilt_video.preview_noisy);
        assert_eq!(rebuilt_video.preview_interval, 0);
        assert_eq!(rebuilt_video.console_progress, Some(false));
    }

    #[ignore]
    #[test]
    fn test_img2img_gen() {
        let model_path =
            download_file_hf_hub("CompVis/stable-diffusion-v-1-4-original", "sd-v1-4.ckpt")
                .unwrap();
        let gen_img_output = "./output_img.png";
        let config = ConfigBuilder::default()
            .prompt("A high quality 3d texture")
            .output(PathBuf::from(gen_img_output))
            .batch_count(1)
            .build()
            .unwrap();

        let mut model_config = ModelConfigBuilder::default()
            .model(model_path)
            .build()
            .unwrap();

        gen_img(&config, &mut model_config).unwrap();

        // 2. Create conditioning image: Gradient square
        let mut cond = ImageBuffer::new(512, 512);
        for (x, y, pixel) in cond.enumerate_pixels_mut() {
            let r = (x as f32 / 512.0 * 255.0) as u8;
            let g = (y as f32 / 512.0 * 255.0) as u8;
            let b = 127;
            *pixel = Rgba([r, g, b, 255]);
        }
        let cond_path = "test_cond_image.png";
        DynamicImage::ImageRgba8(cond)
            .save(cond_path)
            .expect("Failed to save reference image");

        // 3. Call refinement using the generated image as input
        let refine_prompt = "PBR texture map, matching the lighting and micro-detail density of the reference image.";
        let img2img_config = ConfigBuilder::default()
            .prompt(refine_prompt)
            .output(PathBuf::from("./output_img_ref.png"))
            .ref_images(vec![PathBuf::from(cond_path)])
            .init_img(PathBuf::from(gen_img_output))
            .batch_count(1)
            .build()
            .unwrap();
        gen_img(&img2img_config, &mut model_config).unwrap();

        // 4. Ensure decoder only mode works after img2img generation
        gen_img(&config, &mut model_config).unwrap();
    }

    #[ignore]
    #[test]
    fn test_img_gen() {
        let model_path =
            download_file_hf_hub("CompVis/stable-diffusion-v-1-4-original", "sd-v1-4.ckpt")
                .unwrap();

        let upscaler_path = download_file_hf_hub(
            "ximso/RealESRGAN_x4plus_anime_6B",
            "RealESRGAN_x4plus_anime_6B.pth",
        )
        .unwrap();
        let config = ConfigBuilder::default()
            .prompt("a lovely duck drinking water from a bottle")
            .output(PathBuf::from("./output_1.png"))
            .batch_count(1)
            .build()
            .unwrap();
        let mut model_config = ModelConfigBuilder::default()
            .model(model_path)
            .upscale_model(upscaler_path)
            .upscale_repeats(1)
            .build()
            .unwrap();

        gen_img(&config, &mut model_config).unwrap();
        let config2 = ConfigBuilder::from(&config)
            .prompt("a lovely duck drinking water from a straw")
            .output(PathBuf::from("./output_2.png"))
            .build()
            .unwrap();
        gen_img(&config2, &mut model_config).unwrap();

        let config3 = ConfigBuilder::from(&config)
            .prompt("a lovely dog drinking water from a starbucks cup")
            .batch_count(2)
            .output(PathBuf::from("./"))
            .build()
            .unwrap();

        gen_img(&config3, &mut model_config).unwrap();
    }

    #[test]
    fn test_model_config_upstream_vram_defaults() {
        let model_config = ModelConfigBuilder::default()
            .model(PathBuf::from("./test.ckpt"))
            .build()
            .unwrap();

        assert!(model_config.auto_fit);
        assert_eq!(model_config.max_vram, 0.0);
        assert!(model_config.max_vram_spec.is_empty());
        assert!(model_config.stream_layers);
        assert!(!model_config.eager_load);
        assert!(!model_config.enable_mmap);
        model_config.ctx_opt().unwrap();
    }
}
