use std::ffi::CStr;
use std::fmt;
use std::path::{Path, PathBuf};
use std::str::FromStr;

use derive_builder::Builder;
use diffusion_rs_sys as sys;
use image::{ImageError, RgbImage};
use serde::{Deserialize, Serialize};
use thiserror::Error;

pub use diffusion_rs_sys::sd_dgl_file_access_t as FileAccess;
pub use diffusion_rs_sys::sd_log_level_t as LogLevel;
pub use diffusion_rs_sys::sd_result_kind_t as ResultKind;
pub use diffusion_rs_sys::sd_type_t as WeightType;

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

/// Return the `stable-diffusion.cpp` wire name for a weight type.
pub fn weight_type_name(weight_type: WeightType) -> Option<&'static str> {
    if weight_type == WeightType::SD_TYPE_COUNT {
        return None;
    }
    let ptr = unsafe { sys::sd_type_name(weight_type) };
    if ptr.is_null() {
        None
    } else {
        unsafe { CStr::from_ptr(ptr) }.to_str().ok()
    }
}

/// Return all weight type names exposed by `stable-diffusion.cpp`.
pub fn weight_type_names() -> Vec<&'static str> {
    WEIGHT_TYPES
        .iter()
        .filter_map(|wt| weight_type_name(*wt))
        .collect()
}

/// Look up a weight type by its `stable-diffusion.cpp` name (case-insensitive).
pub fn weight_type_from_name(name: &str) -> Option<WeightType> {
    WEIGHT_TYPES
        .iter()
        .copied()
        .find(|wt| weight_type_name(*wt).is_some_and(|n| n.eq_ignore_ascii_case(name)))
}

/// Serde helper for `Option<WeightType>` serialized as a `stable-diffusion.cpp` weight type name.
pub mod weight_type_serde {
    use super::{WeightType, weight_type_from_name, weight_type_name};
    use serde::{Deserialize, Deserializer, Serializer, de::Error};

    pub fn serialize<S>(value: &Option<WeightType>, serializer: S) -> Result<S::Ok, S::Error>
    where
        S: Serializer,
    {
        match value.and_then(weight_type_name) {
            Some(name) => serializer.serialize_some(name),
            None => serializer.serialize_none(),
        }
    }

    pub fn deserialize<'de, D>(deserializer: D) -> Result<Option<WeightType>, D::Error>
    where
        D: Deserializer<'de>,
    {
        let opt = Option::<String>::deserialize(deserializer)?;
        match opt {
            None => Ok(None),
            Some(name) => weight_type_from_name(&name)
                .map(Some)
                .ok_or_else(|| D::Error::custom(format!("unknown weight type '{name}'"))),
        }
    }
}

macro_rules! wire_enum {
    (
        $(#[$meta:meta])*
        pub enum $name:ident {
            $(
                $(#[$vmeta:meta])*
                $variant:ident => $wire:literal $(| $alias:literal)*
            ),+ $(,)?
        }
    ) => {
        $(#[$meta])*
        #[derive(Debug, Copy, Clone, Hash, PartialEq, Eq, Serialize, Deserialize)]
        pub enum $name {
            $(
                $(#[$vmeta])*
                #[serde(rename = $wire)]
                $variant,
            )+
        }

        impl $name {
            /// All variants of this enum.
            pub const ALL: &'static [Self] = &[$(Self::$variant),+];

            /// All wire names accepted by `stable-diffusion.cpp`.
            pub const NAMES: &'static [&'static str] = &[$($wire),+];

            /// Return the `stable-diffusion.cpp` wire name for this variant.
            pub const fn as_wire_name(self) -> &'static str {
                match self {
                    $(Self::$variant => $wire,)+
                }
            }

            /// Parse a `stable-diffusion.cpp` wire name (case-insensitive).
            pub fn from_wire_name(name: &str) -> Option<Self> {
                $(
                    if name.eq_ignore_ascii_case($wire) $(|| name.eq_ignore_ascii_case($alias))* {
                        return Some(Self::$variant);
                    }
                )+
                None
            }
        }

        impl fmt::Display for $name {
            fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
                f.write_str(self.as_wire_name())
            }
        }

        impl FromStr for $name {
            type Err = String;

            fn from_str(s: &str) -> Result<Self, Self::Err> {
                Self::from_wire_name(s).ok_or_else(|| format!("unknown {}: '{s}'", stringify!($name)))
            }
        }
    };
}

wire_enum! {
    /// Sampling method (`sample.method`).
    pub enum SampleMethod {
        Euler => "euler",
        EulerA => "euler_a",
        Heun => "heun",
        Dpm2 => "dpm2",
        Dpmpp2sA => "dpm++2s_a",
        Dpmpp2m => "dpm++2m",
        Dpmpp2mv2 => "dpm++2mv2",
        Ipndm => "ipndm",
        IpndmV => "ipndm_v",
        Lcm => "lcm",
        DdimTrailing => "ddim_trailing",
        Tcd => "tcd",
        ResMultistep => "res_multistep",
        Res2s => "res_2s",
        ErSde => "er_sde",
        EulerCfgPp => "euler_cfg_pp",
        EulerACfgPp => "euler_a_cfg_pp",
        EulerGe => "euler_ge",
        Dpmpp2mSde => "dpm++2m_sde",
        Dpmpp2mSdeBt => "dpm++2m_sde_bt",
        Lms => "lms",
    }
}

wire_enum! {
    /// Denoiser sigma schedule (`sample.scheduler`).
    pub enum Scheduler {
        Discrete => "discrete" | "normal",
        Karras => "karras",
        Exponential => "exponential",
        Ays => "ays",
        Gits => "gits",
        SgmUniform => "sgm_uniform",
        Simple => "simple",
        Smoothstep => "smoothstep",
        KlOptimal => "kl_optimal",
        Lcm => "lcm",
        BongTangent => "bong_tangent",
        Ltx2 => "ltx2",
        LogitNormal => "logit_normal",
        Flux2 => "flux2",
        Flux => "flux",
        Beta => "beta",
        LladaImage => "llada_image",
    }
}

wire_enum! {
    /// Prediction type override (`prediction`).
    pub enum Prediction {
        Eps => "eps",
        V => "v",
        EdmV => "edm_v",
        Flow => "flow",
        FluxFlow => "flux_flow",
        SefiFlow => "sefi_flow",
        Minit2iFlow => "minit2i_flow",
        SensenovaU1Flow => "sensenova_u1_flow",
        Flux3Flow => "flux3_flow",
        H3AvFlow => "h3_av_flow",
        MingImageFlow => "ming_image_flow",
    }
}

wire_enum! {
    /// Random number generator (`rng_type` / `sampler_rng_type`).
    pub enum RngFunction {
        StdDefault => "std_default",
        Cuda => "cuda",
        Cpu => "cpu",
    }
}

wire_enum! {
    /// LoRA application mode (`lora_apply_mode`).
    pub enum LoraApplyMode {
        Auto => "auto",
        Merge => "merge" | "immediately",
        Forward => "forward" | "at_runtime",
    }
}

wire_enum! {
    /// Preview decoding mode for sampling progress callbacks.
    pub enum PreviewMode {
        None => "none",
        Proj => "proj",
        Tae => "tae",
        Vae => "vae",
    }
}

wire_enum! {
    /// Preferred VAE format hint (`vae_format`).
    pub enum VaeFormat {
        Auto => "auto",
        Flux => "flux",
        Sd3 => "sd3",
        Flux2 => "flux2",
        Wan => "wan",
    }
}

wire_enum! {
    /// ControlNet conditioning type (`control_type`).
    pub enum ControlType {
        None => "none",
        Openpose => "openpose",
        Depth => "depth",
        Scribble => "scribble",
        Canny => "canny" | "softedge" | "hed" | "lineart" | "mlsd",
        Normal => "normal",
        Segment => "segment",
        Tile => "tile",
        Repaint => "repaint",
    }
}

/// Return all sampler names exposed by `stable-diffusion.cpp`.
pub fn sampler_names() -> &'static [&'static str] {
    SampleMethod::NAMES
}

/// Return all scheduler names exposed by `stable-diffusion.cpp`.
pub fn scheduler_names() -> &'static [&'static str] {
    Scheduler::NAMES
}

/// Look up a sampler by its `stable-diffusion.cpp` name (case-insensitive).
pub fn sampler_from_name(name: &str) -> Option<SampleMethod> {
    SampleMethod::from_wire_name(name)
}

/// Look up a scheduler by its `stable-diffusion.cpp` name (case-insensitive).
pub fn scheduler_from_name(name: &str) -> Option<Scheduler> {
    Scheduler::from_wire_name(name)
}

/// Hires fix upscaler selection (`hires.upscaler` / `hires.model_path`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum HiresUpscaler {
    Latent,
    LatentNearest,
    LatentNearestExact,
    LatentAntialiased,
    LatentBicubic,
    LatentBicubicAntialiased,
    Lanczos,
    Nearest,
    Model(PathBuf),
}

impl HiresUpscaler {
    pub fn wire_name(&self) -> &'static str {
        match self {
            Self::Latent => "latent",
            Self::LatentNearest => "latent_nearest",
            Self::LatentNearestExact => "latent_nearest_exact",
            Self::LatentAntialiased => "latent_antialiased",
            Self::LatentBicubic => "latent_bicubic",
            Self::LatentBicubicAntialiased => "latent_bicubic_antialiased",
            Self::Lanczos => "lanczos",
            Self::Nearest => "nearest",
            Self::Model(_) => "model",
        }
    }

    pub fn model_path(&self) -> Option<&Path> {
        match self {
            Self::Model(path) => Some(path.as_path()),
            _ => None,
        }
    }
}

/// Hires fix configuration (`hires.*`).
#[derive(Builder, Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
#[builder(default, setter(into, strip_option))]
pub struct HiresConfig {
    /// Upscaler method or custom upscaler model path (default: `HiresUpscaler::Latent`).
    pub upscaler: HiresUpscaler,
    /// Target scale factor when `target_width` / `target_height` are `None` or `0`.
    pub scale: Option<f32>,
    /// Target width in pixels (`0` or `None` uses `scale`).
    pub target_width: Option<i32>,
    /// Target height in pixels (`0` or `None` uses `scale`).
    pub target_height: Option<i32>,
    /// Refinement steps (`0` or `None` inherits base steps).
    pub steps: Option<i32>,
    /// Second-pass denoising strength in `0.0001..=1.0`.
    pub denoising_strength: Option<f32>,
    /// Tile size for model-backed upscalers (default: `128`).
    pub upscale_tile_size: Option<i32>,
    /// Optional custom sigma schedule for the refinement pass.
    pub sigmas: Option<Vec<f32>>,
}

impl Default for HiresConfig {
    fn default() -> Self {
        Self {
            upscaler: HiresUpscaler::Latent,
            scale: None,
            target_width: None,
            target_height: None,
            steps: None,
            denoising_strength: None,
            upscale_tile_size: None,
            sigmas: None,
        }
    }
}

/// Spatial and temporal VAE tiling configuration (`vae_tiling.*`).
#[derive(Builder, Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
#[builder(default, setter(into, strip_option))]
pub struct VaeTilingConfig {
    /// Enable spatial VAE tiling.
    pub enabled: bool,
    /// Enable temporal VAE tiling.
    pub temporal_tiling: Option<bool>,
    /// Tile width in pixels (`0` = auto).
    pub tile_size_w: Option<i32>,
    /// Tile height in pixels (`0` = auto).
    pub tile_size_h: Option<i32>,
    /// Target overlap fraction (`0.0..0.99`).
    pub target_overlap: Option<f32>,
    /// Relative tile width (`<1` fraction of image, `>=1` tile count).
    pub rel_size_w: Option<f32>,
    /// Relative tile height (`<1` fraction of image, `>=1` tile count).
    pub rel_size_h: Option<f32>,
    /// Backend-specific extra tiling arguments.
    pub extra_tiling_args: Option<String>,
}

/// Native seamless looping video configuration (MiniMax-H3).
///
/// Uses circular wrap-padding during every denoising step and during video/audio VAE decoding
/// (no first/last-frame pinning or post-process crossfade).
///
/// `video_frames` uses the `17k + 5` latent grid (minimum `22`); the 5-frame wrapped tail is
/// discarded on decode, so the output contains exactly `17k` seamless loop frames. Values where
/// `k` is a multiple of 3 keep the 40-latent/s audio loop exact at 24 fps
/// (`56`, `107`, `158`, `209`, `260`, `311` -> `51`, `102`, `153`, `204`, `255`, `306` frames).
#[derive(Builder, Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
#[builder(default, setter(into, strip_option))]
pub struct LoopConfig {
    /// Enable circular wrap-padding during sampling and VAE decoding.
    ///
    /// When `false`, the remaining fields are ignored and normal linear generation runs.
    /// When `true`, requires a MiniMax-H3 model and `video_frames >= 22`.
    pub enabled: bool,
    /// Number of 17-frame clips (5 video latents each) of wrapped context added on **both**
    /// sides of the loop during sampling and decoding (`1..=8`, default `1`).
    ///
    /// Each clip adds 34 effective frames (17 before + 17 after) to what the DiT processes,
    /// increasing VRAM and sampling time (roughly +34% at 209 frames with `pad_clips = 1`).
    /// MiniMax-H3's native max length is 362 frames (`311` + `pad_clips = 1` = `345` fits;
    /// `362` + `pad_clips = 1` = `396` exceeds it). `1` is usually sufficient; try `2` only if
    /// fast motion needs wider temporal context across the seam.
    pub pad_clips: Option<i32>,
    /// Number of rotated views evaluated per denoising step (`1..=2`, default `2`).
    ///
    /// - `2` (default, best for audio): evaluates the unrotated view (`shift = 0`) and a second
    ///   half-loop-rotated view (`shift = clips / 2`). Video comes solely from view 1 (avoids
    ///   opposing motion directions fighting), while audio is blended by circular distance from
    ///   each view's wrap seam to prevent loud/garbled audio near the seam. Costs ~1.8–2× sampling
    ///   time; ignored for single-clip (`22`-frame) videos.
    /// - `1` (faster): evaluates one view per step. Best paired with `rotate = true` for drafts
    ///   or silent loops.
    pub views: Option<i32>,
    /// Whether to shift the wrap seam by one 17-frame clip each sampling step (default `true`).
    ///
    /// Only takes effect when `views` is `1` (no effect when `views` is `2`). Rotating the seam
    /// (`shift = (step - 1) % clips`) prevents any single frame from staying at the wrap boundary
    /// for the entire run, reducing motion jumps at the loop point.
    pub rotate: Option<bool>,
}

/// Sampling parameters (`sample.*`).
///
/// Unset (`None`) fields are omitted so `stable-diffusion.cpp` applies its
/// own model- and sampler-specific defaults.
#[derive(Builder, Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
#[builder(
    default,
    setter(into, strip_option),
    build_fn(error = "ConfigBuilderError", validate = "Self::validate")
)]
pub struct SampleParams {
    /// Sampling method (`sample.method`).
    pub method: Option<SampleMethod>,
    /// Number of sample steps (`sample.steps`, must be `> 0`).
    pub steps: Option<i32>,
    /// Eta in DDIM-like samplers (`sample.eta`).
    pub eta: Option<f32>,
    /// Denoiser sigma schedule (`sample.scheduler`).
    pub scheduler: Option<Scheduler>,
    /// Custom sigma schedule (`sample.sigmas`).
    pub sigmas: Option<Vec<f32>>,
    /// Unconditional text guidance scale (`sample.guidance.txt_cfg`).
    pub cfg_scale: Option<f32>,
    /// Image conditioning guidance scale (`sample.guidance.img_cfg`).
    pub img_cfg_scale: Option<f32>,
    /// Distilled guidance scale (`sample.guidance.distilled_guidance`).
    pub guidance: Option<f32>,
    /// Flow shift for Flow models like SD3.x, Flux, or Wan (`sample.flow_shift`).
    pub flow_shift: Option<f32>,
    /// Extra sampling arguments (`sample.args`).
    pub extra_args: Option<String>,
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

/// Parameters for UCache (`cache.mode = "ucache"`).
#[derive(Builder, Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
#[builder(default, setter(into, strip_option))]
pub struct UCacheParams {
    pub reuse_threshold: Option<f32>,
    pub start_percent: Option<f32>,
    pub end_percent: Option<f32>,
    pub error_decay_rate: Option<f32>,
    pub use_relative_threshold: Option<bool>,
    pub reset_error_on_compute: Option<bool>,
}

/// Parameters for EasyCache (`cache.mode = "easycache"`).
#[derive(Builder, Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
#[builder(default, setter(into, strip_option))]
pub struct EasyCacheParams {
    pub reuse_threshold: Option<f32>,
    pub start_percent: Option<f32>,
    pub end_percent: Option<f32>,
    pub max_cached_steps: Option<i32>,
    pub max_continuous_cached_steps: Option<i32>,
}

/// Parameters for DBCache and Cache-DiT (`cache.mode = "dbcache"` / `"cache_dit"`).
#[derive(Builder, Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
#[builder(default, setter(into, strip_option))]
pub struct DbCacheParams {
    pub fn_compute_blocks: Option<i32>,
    pub bn_compute_blocks: Option<i32>,
    pub residual_diff_threshold: Option<f32>,
    pub max_warmup_steps: Option<i32>,
    pub max_cached_steps: Option<i32>,
    pub max_continuous_cached_steps: Option<i32>,
    pub scm_mask: Option<String>,
    pub scm_policy_dynamic: Option<bool>,
}

/// Parameters for TaylorSeer (`cache.mode = "taylorseer"`).
#[derive(Builder, Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
#[builder(default, setter(into, strip_option))]
pub struct TaylorSeerCacheParams {
    pub n_derivatives: Option<i32>,
    pub skip_interval: Option<i32>,
    pub max_cached_steps: Option<i32>,
    pub max_continuous_cached_steps: Option<i32>,
}

/// Parameters for Spectrum (`cache.mode = "spectrum"`).
#[derive(Builder, Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
#[builder(default, setter(into, strip_option))]
pub struct SpectrumCacheParams {
    pub w: Option<f32>,
    pub m: Option<i32>,
    pub lam: Option<f32>,
    pub window_size: Option<i32>,
    pub flex_window: Option<f32>,
    pub warmup_steps: Option<i32>,
    pub stop_percent: Option<f32>,
    pub max_cached_steps: Option<i32>,
    pub max_continuous_cached_steps: Option<i32>,
}

/// Inference caching configuration (`cache.*`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "mode", rename_all = "snake_case")]
pub enum CacheConfig {
    EasyCache(EasyCacheParams),
    UCache(UCacheParams),
    DbCache(DbCacheParams),
    CacheDit(DbCacheParams),
    TaylorSeer(TaylorSeerCacheParams),
    Spectrum(SpectrumCacheParams),
}

/// LoRA specification (`loras`).
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct Lora {
    pub path: PathBuf,
    pub multiplier: f32,
    pub is_high_noise: bool,
}

impl Lora {
    pub fn new(path: impl Into<PathBuf>, multiplier: f32) -> Self {
        Self {
            path: path.into(),
            multiplier,
            is_high_noise: false,
        }
    }
}

/// Embedding specification (`embeddings`).
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct Embedding {
    pub name: String,
    pub path: PathBuf,
}

/// Ignore the lower X layers of the CLIP network.
#[repr(i32)]
#[non_exhaustive]
#[derive(Debug, Default, Copy, Clone, Hash, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ClipSkip {
    /// Let `stable-diffusion.cpp` use its model default (`1` for SD1.x, `2` for SD2.x).
    #[default]
    Unspecified = 0,
    None = 1,
    OneLayer = 2,
}

/// Image source used by generation configs.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(untagged)]
pub enum InputImage {
    Path(PathBuf),
    #[serde(skip)]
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
    pub(super) fn is_present(&self) -> bool {
        match self {
            Self::Path(path) => !path.as_os_str().is_empty(),
            Self::Image(_) => true,
        }
    }
}

/// Owned PCM audio buffer.
#[derive(Debug, Clone, PartialEq)]
pub struct AudioBuffer {
    pub sample_rate: u32,
    pub channels: u32,
    pub samples: Vec<f32>,
}

/// Video input descriptor (`ref_videos`).
#[derive(Debug, Clone, PartialEq)]
pub struct Video {
    pub frames: Vec<InputImage>,
    pub fps: i32,
    pub audio: Option<AudioBuffer>,
}

/// Decoded video returned by `decode_video`.
#[derive(Debug, Clone, PartialEq)]
pub struct DecodedVideo {
    pub frames: Vec<RgbImage>,
    pub audio: Option<AudioBuffer>,
}

/// Output returned by image generation.
#[derive(Debug, Clone, PartialEq)]
pub struct ImageOutput {
    pub images: Vec<RgbImage>,
    /// Exact DGL source executed for each image.
    pub generation_info: Vec<String>,
}

/// Output returned by video generation.
#[derive(Debug, Clone, PartialEq)]
pub struct VideoOutput {
    pub frames: Vec<RgbImage>,
    pub fps: i32,
    pub audio: Option<AudioBuffer>,
    /// Exact DGL source executed for the video.
    pub generation_info: Option<String>,
}

/// Device descriptor returned by `list_devices`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DeviceInfo {
    pub name: String,
    pub description: String,
}

/// Device memory report returned by `device_memory`.
#[derive(Debug, Copy, Clone, PartialEq, Eq)]
pub struct DeviceMemory {
    pub free_bytes: usize,
    pub total_bytes: usize,
}

/// Cancellation mode for an active generation.
#[repr(i32)]
#[derive(Debug, Copy, Clone, Hash, PartialEq, Eq)]
pub enum GenerationCancelMode {
    All = sys::sd_cancel_mode_t::SD_CANCEL_ALL as i32,
    NewLatents = sys::sd_cancel_mode_t::SD_CANCEL_NEW_LATENTS as i32,
    Reset = sys::sd_cancel_mode_t::SD_CANCEL_RESET as i32,
}

impl From<GenerationCancelMode> for sys::sd_cancel_mode_t {
    fn from(value: GenerationCancelMode) -> Self {
        match value {
            GenerationCancelMode::All => sys::sd_cancel_mode_t::SD_CANCEL_ALL,
            GenerationCancelMode::NewLatents => sys::sd_cancel_mode_t::SD_CANCEL_NEW_LATENTS,
            GenerationCancelMode::Reset => sys::sd_cancel_mode_t::SD_CANCEL_RESET,
        }
    }
}

/// Sampling-stage progress payload reported by `stable-diffusion.cpp`.
#[derive(Debug, Clone, PartialEq)]
pub struct SamplingProgress {
    pub sample_pass: i32,
    pub step_seconds: f32,
    pub denoised: Vec<RgbImage>,
    pub noisy: Vec<RgbImage>,
}

/// Weight-loading progress payload reported by `stable-diffusion.cpp`.
#[derive(Debug, Clone, PartialEq)]
pub struct LoadingProgress {
    pub bytes_processed: u64,
    pub elapsed_seconds: f32,
}

/// Stage-specific payload attached to a [Progress] event.
#[derive(Debug, Clone, PartialEq)]
pub enum ProgressStageData {
    Sampling(SamplingProgress),
    Loading(LoadingProgress),
}

/// Progress event emitted during generation.
#[derive(Debug, Clone, PartialEq)]
pub struct Progress {
    pub stage: String,
    pub detail: String,
    pub unit: String,
    pub completed: i64,
    pub total: Option<i64>,
    pub time: f32,
    pub stage_data: Option<ProgressStageData>,
}

impl Progress {
    pub fn sampling(&self) -> Option<&SamplingProgress> {
        match &self.stage_data {
            Some(ProgressStageData::Sampling(sampling)) => Some(sampling),
            _ => None,
        }
    }

    pub fn loading(&self) -> Option<&LoadingProgress> {
        match &self.stage_data {
            Some(ProgressStageData::Loading(loading)) => Some(loading),
            _ => None,
        }
    }

    pub fn sample_pass(&self) -> Option<i32> {
        self.sampling().map(|sampling| sampling.sample_pass)
    }
}

/// Extended progress event including preview and final outputs.
#[derive(Debug)]
pub enum ExtProgress {
    Progress(Progress),
    Preview(RgbImage),
    PreviewFrames(Vec<RgbImage>),
    FinalImage(RgbImage),
    FinalFrames(Vec<RgbImage>),
    FinalFramesWithAudio(Vec<RgbImage>, AudioBuffer),
}

/// Builder validation error returned by `*ConfigBuilder::build()`.
#[derive(Error, Debug)]
pub enum ConfigBuilderError {
    #[error("uninitialized field `{0}`")]
    UninitializedField(&'static str),
    #[error("{0}")]
    ValidationError(String),
}

impl From<derive_builder::UninitializedFieldError> for ConfigBuilderError {
    fn from(value: derive_builder::UninitializedFieldError) -> Self {
        Self::UninitializedField(value.field_name())
    }
}

/// Errors returned by `stable-diffusion.cpp` operations and media helpers.
#[non_exhaustive]
#[derive(Error, Debug)]
pub enum DiffusionError {
    #[error("The underlying stable-diffusion.cpp function returned NULL")]
    Forward,
    #[error("Failed to initialize the stable-diffusion.cpp context")]
    ContextInit,
    #[error("Generation was cancelled")]
    Cancelled,
    #[error(transparent)]
    StoreImages(#[from] ImageError),
    #[error(transparent)]
    Io(#[from] std::io::Error),
    #[error("The underlying upscaler model returned a NULL image")]
    Upscaler,
    #[error("Failed to allocate a native stable-diffusion.cpp string")]
    NativeString,
    #[error(transparent)]
    Utf8(#[from] std::ffi::IntoStringError),
    #[error("stable-diffusion.cpp returned {status:?} while trying to {context}: {detail}")]
    Native {
        status: sys::sd_status_t,
        context: String,
        detail: String,
    },
}
