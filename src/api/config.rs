use std::ffi::CString;
use std::path::{Path, PathBuf};

use derive_builder::Builder;
use diffusion_rs_sys as sys;
use image::{GrayImage, ImageReader, RgbImage};
use serde::{Deserialize, Serialize};

use super::native::{Opt, Tensor};
use super::types::{
    CacheConfig, ClipSkip, ConfigBuilderError, ControlType, DiffusionError, Embedding,
    HiresConfig, InputImage, LoopConfig, Lora, LoraApplyMode, Prediction, PreviewMode,
    RngFunction, SampleMethod, SampleParams, Scheduler, VaeFormat, VaeTilingConfig, Video,
    WeightType, weight_type_name, weight_type_serde,
};

pub(super) fn cstring(value: &str) -> Result<CString, DiffusionError> {
    CString::new(value).map_err(|_| DiffusionError::NativeString)
}

fn path_to_cstring(path: &Path) -> Result<CString, DiffusionError> {
    let s = path.to_str().ok_or(DiffusionError::NativeString)?;
    cstring(s)
}

fn set_opt_path(opt: &Opt, key: &str, path: &Option<PathBuf>) -> Result<(), DiffusionError> {
    if let Some(path) = path {
        opt.set_str(key, &path_to_cstring(path)?)?;
    }
    Ok(())
}

fn set_opt_str(opt: &Opt, key: &str, value: &Option<String>) -> Result<(), DiffusionError> {
    if let Some(value) = value {
        opt.set_str(key, &cstring(value)?)?;
    }
    Ok(())
}

fn load_rgb_tensor(input: &InputImage) -> Result<Tensor, DiffusionError> {
    match input {
        InputImage::Path(path) => {
            let img = ImageReader::open(path)?.decode()?.to_rgb8();
            Tensor::from_rgb(&img)
        }
        InputImage::Image(img) => Tensor::from_rgb(img),
    }
}

fn load_gray_tensor(input: &InputImage) -> Result<Tensor, DiffusionError> {
    match input {
        InputImage::Path(path) => {
            let img = ImageReader::open(path)?.decode()?.to_luma8();
            Tensor::from_gray(&img)
        }
        InputImage::Image(img) => {
            let gray: GrayImage = image::DynamicImage::ImageRgb8(img.clone()).to_luma8();
            Tensor::from_gray(&gray)
        }
    }
}

fn load_frames_tensor(frames: &[InputImage]) -> Result<Tensor, DiffusionError> {
    let rgb_frames: Vec<RgbImage> = frames
        .iter()
        .map(|frame| match frame {
            InputImage::Path(path) => Ok(ImageReader::open(path)?.decode()?.to_rgb8()),
            InputImage::Image(img) => Ok(img.clone()),
        })
        .collect::<Result<Vec<_>, DiffusionError>>()?;
    Tensor::from_frames(&rgb_frames)
}

/// Pure-data configuration for creating or updating a [super::DiffusionContext].
///
/// Unset (`None`) fields are omitted so `stable-diffusion.cpp` applies its own defaults.
#[derive(Builder, Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
#[builder(
    default,
    setter(into, strip_option),
    build_fn(error = "ConfigBuilderError", validate = "Self::validate")
)]
pub struct ModelConfig {
    /// Path to full model checkpoint (`model_path`).
    pub model: Option<PathBuf>,
    /// Path to standalone diffusion model (`diffusion_model_path`).
    pub diffusion_model: Option<PathBuf>,
    /// Path to standalone high-noise diffusion model (`high_noise_diffusion_model_path`).
    pub high_noise_diffusion_model: Option<PathBuf>,
    /// Path to unconditional diffusion model (`uncond_diffusion_model_path`).
    pub uncond_diffusion_model: Option<PathBuf>,
    /// Path to CLIP-L text encoder (`clip_l_path`).
    pub clip_l: Option<PathBuf>,
    /// Path to CLIP-G text encoder (`clip_g_path`).
    pub clip_g: Option<PathBuf>,
    /// Path to CLIP vision encoder (`clip_vision_path`).
    pub clip_vision: Option<PathBuf>,
    /// Path to T5-XXL text encoder (`t5xxl_path`).
    pub t5xxl: Option<PathBuf>,
    /// Path to LLM text encoder (`llm_path`).
    pub llm: Option<PathBuf>,
    /// Path to LLM vision encoder (`llm_vision_path`).
    pub llm_vision: Option<PathBuf>,
    /// Path to VAE (`vae_path`).
    pub vae: Option<PathBuf>,
    /// Path to audio VAE (`audio_vae_path`).
    pub audio_vae: Option<PathBuf>,
    /// Path to audio encoder (`audio_encoder_path`).
    pub audio_encoder: Option<PathBuf>,
    /// Path to TAESD (`taesd_path`).
    pub taesd: Option<PathBuf>,
    /// Path to ControlNet model (`control_net_path`).
    pub control_net: Option<PathBuf>,
    /// Path to embedding connectors (`embeddings_connectors_path`).
    pub embeddings_connectors: Option<PathBuf>,
    /// Textual inversion embeddings (`embeddings`).
    pub embeddings: Vec<Embedding>,

    /// Number of CPU threads (`n_threads`). Values `<= 0` are ignored.
    #[builder(setter(custom))]
    pub n_threads: Option<i32>,
    /// Weight quantization type (`wtype`).
    #[serde(with = "weight_type_serde")]
    pub weight_type: Option<WeightType>,
    /// Per-tensor weight type rules (`tensor_type_rules`).
    pub tensor_type_rules: Option<String>,
    /// RNG type (`rng_type`).
    pub rng: Option<RngFunction>,
    /// Sampler RNG type (`sampler_rng_type`).
    pub sampler_rng_type: Option<RngFunction>,
    /// Prediction type override (`prediction`).
    pub prediction: Option<Prediction>,
    /// LoRA application mode (`lora_apply_mode`).
    pub lora_apply_mode: Option<LoraApplyMode>,
    /// Preferred VAE format hint (`vae_format`).
    pub vae_format: Option<VaeFormat>,

    /// Memory-map model weights (`enable_mmap`).
    pub enable_mmap: Option<bool>,
    /// Load all parameters eagerly on context creation (`eager_load`).
    pub eager_load: Option<bool>,
    /// Release each component after its last use in a run (`run_once`).
    pub run_once: Option<bool>,
    /// Disable async next-segment weight prefetch (`disable_prefetch`).
    pub disable_prefetch: Option<bool>,
    /// Disable segmented compute (`disable_segmented_compute`).
    pub disable_segmented_compute: Option<bool>,
    /// Batch conditional and unconditional CFG passes together (`batched_cfg`).
    pub batched_cfg: Option<bool>,
    /// Conditioning cache capacity (`conditioning_cache_size`).
    pub conditioning_cache_size: Option<i32>,

    /// Enable flash attention (`flash_attn`).
    pub flash_attn: Option<bool>,
    /// Flash attention mode (`flash_attn_mode`).
    pub flash_attn_mode: Option<String>,
    /// Enable diffusion-only flash attention (`diffusion_flash_attn`).
    pub diffusion_flash_attn: Option<bool>,
    /// Enable SageAttention (`sage_attn`).
    pub sage_attn: Option<bool>,
    /// Attention backend/type spec (`attn_type`).
    ///
    /// Accepts `auto`, `flash`, `sage`, `sage1`, `sage2`, `sage2++`, `sage3`, `int8` (`i8`),
    /// `sol`, `spark`, `off`, or module assignments such as `auto,diffusion=sol`.
    /// All sage modes, `int8`, `sol`, and `spark` are diffusion-only.
    pub attn_type: Option<String>,
    /// Attention scale (`attn_scale`).
    pub attn_scale: Option<f32>,
    /// Linear quantization/backend spec (`linear_type`).
    pub linear_type: Option<String>,
    /// Linear scale (`linear_scale`).
    pub linear_scale: Option<f32>,
    /// Direct Conv2d in diffusion model (`diffusion_conv_direct`).
    pub diffusion_conv_direct: Option<bool>,
    /// Direct Conv2d in VAE (`vae_conv_direct`).
    pub vae_conv_direct: Option<bool>,
    /// Direct Conv2d mode (`conv_direct_mode`).
    pub conv_direct_mode: Option<String>,
    /// Force SDXL VAE conv scaling (`force_sdxl_vae_conv_scale`).
    pub force_sdxl_vae_conv_scale: Option<bool>,
    /// Use TAESD only for previews (`tae_preview_only`).
    pub tae_preview_only: Option<bool>,

    /// Per-device VRAM budget spec (`max_vram`, e.g. `"8"` or `"cuda=8,cpu=0"`).
    pub max_vram: Option<String>,
    /// System RAM budget spec (`max_ram`).
    pub max_ram: Option<String>,
    /// Compute backend assignment spec (`backend`).
    pub backend: Option<String>,
    /// Parameter storage backend assignment spec (`params_backend`).
    pub params_backend: Option<String>,
    /// Multi-device split mode (`split_mode`).
    pub split_mode: Option<String>,
    /// Automatically fit execution to device memory (`auto_fit`).
    pub auto_fit: Option<bool>,
    /// Comma-separated RPC server endpoints (`rpc_servers`).
    pub rpc_servers: Option<String>,
    /// Additional model-specific key/value arguments (`model_args`).
    pub model_args: Option<String>,
    /// Hugging Face `tokenizer.json` path or slot assignments (`tokenizer`).
    pub tokenizer: Option<String>,
}

impl ModelConfigBuilder {
    fn validate(&self) -> Result<(), ConfigBuilderError> {
        let has_model = self.model.as_ref().is_some_and(Option::is_some)
            || self.diffusion_model.as_ref().is_some_and(Option::is_some);
        if has_model {
            Ok(())
        } else {
            Err(ConfigBuilderError::UninitializedField(
                "model or diffusion_model must be set",
            ))
        }
    }

    /// Set `n_threads` (`<= 0` resets to `None` so `stable-diffusion.cpp` uses physical cores).
    pub fn n_threads(&mut self, value: i32) -> &mut Self {
        self.n_threads = Some(if value > 0 { Some(value) } else { None });
        self
    }

    /// Convenience helper to set `max_vram` from a GiB float.
    pub fn max_vram_gb(&mut self, gib: f32) -> &mut Self {
        self.max_vram = Some(Some(gib.to_string()));
        self
    }
}

impl ModelConfig {
    /// Overlay populated (`Some`) fields from `other` onto `self`.
    pub fn merge_from(&mut self, other: &Self) {
        macro_rules! set_opt {
            ($field:ident) => {
                if other.$field.is_some() {
                    self.$field = other.$field.clone();
                }
            };
        }
        set_opt!(model);
        set_opt!(diffusion_model);
        set_opt!(high_noise_diffusion_model);
        set_opt!(uncond_diffusion_model);
        set_opt!(clip_l);
        set_opt!(clip_g);
        set_opt!(clip_vision);
        set_opt!(t5xxl);
        set_opt!(llm);
        set_opt!(llm_vision);
        set_opt!(vae);
        set_opt!(audio_vae);
        set_opt!(audio_encoder);
        set_opt!(taesd);
        set_opt!(control_net);
        set_opt!(embeddings_connectors);
        if !other.embeddings.is_empty() {
            self.embeddings = other.embeddings.clone();
        }
        if let Some(n_threads) = other.n_threads {
            self.n_threads = if n_threads > 0 { Some(n_threads) } else { None };
        }
        set_opt!(weight_type);
        set_opt!(tensor_type_rules);
        set_opt!(rng);
        set_opt!(sampler_rng_type);
        set_opt!(prediction);
        set_opt!(lora_apply_mode);
        set_opt!(vae_format);
        set_opt!(enable_mmap);
        set_opt!(eager_load);
        set_opt!(run_once);
        set_opt!(disable_prefetch);
        set_opt!(disable_segmented_compute);
        set_opt!(batched_cfg);
        set_opt!(conditioning_cache_size);
        set_opt!(flash_attn);
        set_opt!(flash_attn_mode);
        set_opt!(diffusion_flash_attn);
        set_opt!(sage_attn);
        set_opt!(attn_type);
        set_opt!(attn_scale);
        set_opt!(linear_type);
        set_opt!(linear_scale);
        set_opt!(diffusion_conv_direct);
        set_opt!(vae_conv_direct);
        set_opt!(conv_direct_mode);
        set_opt!(force_sdxl_vae_conv_scale);
        set_opt!(tae_preview_only);
        set_opt!(max_vram);
        set_opt!(max_ram);
        set_opt!(backend);
        set_opt!(params_backend);
        set_opt!(split_mode);
        set_opt!(auto_fit);
        set_opt!(rpc_servers);
        set_opt!(model_args);
        set_opt!(tokenizer);
    }

    /// Layer populated (`Some`) fields onto an existing [`ModelConfigBuilder`].
    pub fn apply_to(&self, b: &mut ModelConfigBuilder) {
        macro_rules! set_opt {
            ($field:ident) => {
                if let Some(v) = &self.$field {
                    b.$field(v.clone());
                }
            };
        }
        set_opt!(model);
        set_opt!(diffusion_model);
        set_opt!(high_noise_diffusion_model);
        set_opt!(uncond_diffusion_model);
        set_opt!(clip_l);
        set_opt!(clip_g);
        set_opt!(clip_vision);
        set_opt!(t5xxl);
        set_opt!(llm);
        set_opt!(llm_vision);
        set_opt!(vae);
        set_opt!(audio_vae);
        set_opt!(audio_encoder);
        set_opt!(taesd);
        set_opt!(control_net);
        set_opt!(embeddings_connectors);
        if !self.embeddings.is_empty() {
            b.embeddings(self.embeddings.clone());
        }
        if let Some(n_threads) = self.n_threads {
            b.n_threads(n_threads);
        }
        set_opt!(weight_type);
        set_opt!(tensor_type_rules);
        set_opt!(rng);
        set_opt!(sampler_rng_type);
        set_opt!(prediction);
        set_opt!(lora_apply_mode);
        set_opt!(vae_format);
        set_opt!(enable_mmap);
        set_opt!(eager_load);
        set_opt!(run_once);
        set_opt!(disable_prefetch);
        set_opt!(disable_segmented_compute);
        set_opt!(batched_cfg);
        set_opt!(conditioning_cache_size);
        set_opt!(flash_attn);
        set_opt!(flash_attn_mode);
        set_opt!(diffusion_flash_attn);
        set_opt!(sage_attn);
        set_opt!(attn_type);
        set_opt!(attn_scale);
        set_opt!(linear_type);
        set_opt!(linear_scale);
        set_opt!(diffusion_conv_direct);
        set_opt!(vae_conv_direct);
        set_opt!(conv_direct_mode);
        set_opt!(force_sdxl_vae_conv_scale);
        set_opt!(tae_preview_only);
        set_opt!(max_vram);
        set_opt!(max_ram);
        set_opt!(backend);
        set_opt!(params_backend);
        set_opt!(split_mode);
        set_opt!(auto_fit);
        set_opt!(rpc_servers);
        set_opt!(model_args);
        set_opt!(tokenizer);
    }

    pub(super) fn to_ctx_opt(&self) -> Result<Opt, DiffusionError> {
        let opt = Opt::ctx()?;
        set_opt_path(&opt, "model_path", &self.model)?;
        set_opt_path(&opt, "diffusion_model_path", &self.diffusion_model)?;
        set_opt_path(
            &opt,
            "high_noise_diffusion_model_path",
            &self.high_noise_diffusion_model,
        )?;
        set_opt_path(
            &opt,
            "uncond_diffusion_model_path",
            &self.uncond_diffusion_model,
        )?;
        set_opt_path(&opt, "clip_l_path", &self.clip_l)?;
        set_opt_path(&opt, "clip_g_path", &self.clip_g)?;
        set_opt_path(&opt, "clip_vision_path", &self.clip_vision)?;
        set_opt_path(&opt, "t5xxl_path", &self.t5xxl)?;
        set_opt_path(&opt, "llm_path", &self.llm)?;
        set_opt_path(&opt, "llm_vision_path", &self.llm_vision)?;
        set_opt_path(&opt, "vae_path", &self.vae)?;
        set_opt_path(&opt, "audio_vae_path", &self.audio_vae)?;
        set_opt_path(&opt, "audio_encoder_path", &self.audio_encoder)?;
        set_opt_path(&opt, "taesd_path", &self.taesd)?;
        set_opt_path(&opt, "control_net_path", &self.control_net)?;
        set_opt_path(&opt, "embeddings_connectors_path", &self.embeddings_connectors)?;

        if !self.embeddings.is_empty() {
            let c_pairs: Vec<(CString, CString)> = self
                .embeddings
                .iter()
                .map(|e| Ok((cstring(&e.name)?, path_to_cstring(&e.path)?)))
                .collect::<Result<Vec<_>, DiffusionError>>()?;
            let raw: Vec<sys::sd_embedding_t> = c_pairs
                .iter()
                .map(|(name, path)| sys::sd_embedding_t {
                    name: name.as_ptr(),
                    path: path.as_ptr(),
                })
                .collect();
            opt.set_embeddings("embeddings", &raw)?;
        }

        if let Some(n_threads) = self.n_threads {
            opt.set_int("n_threads", i64::from(n_threads))?;
        }
        if let Some(wt) = self.weight_type {
            let name = weight_type_name(wt).ok_or(DiffusionError::Forward)?;
            opt.set_str("wtype", &cstring(name)?)?;
        }
        set_opt_str(&opt, "tensor_type_rules", &self.tensor_type_rules)?;
        if let Some(rng) = self.rng {
            opt.set_str("rng_type", &cstring(rng.as_wire_name())?)?;
        }
        if let Some(srng) = self.sampler_rng_type {
            opt.set_str("sampler_rng_type", &cstring(srng.as_wire_name())?)?;
        }
        if let Some(pred) = self.prediction {
            opt.set_str("prediction", &cstring(pred.as_wire_name())?)?;
        }
        if let Some(mode) = self.lora_apply_mode {
            opt.set_str("lora_apply_mode", &cstring(mode.as_wire_name())?)?;
        }
        if let Some(fmt) = self.vae_format {
            opt.set_str("vae_format", &cstring(fmt.as_wire_name())?)?;
        }

        macro_rules! set_bool {
            ($field:ident, $key:literal) => {
                if let Some(v) = self.$field {
                    opt.set_bool($key, v)?;
                }
            };
        }
        set_bool!(enable_mmap, "enable_mmap");
        set_bool!(eager_load, "eager_load");
        set_bool!(run_once, "run_once");
        set_bool!(disable_prefetch, "disable_prefetch");
        set_bool!(disable_segmented_compute, "disable_segmented_compute");
        set_bool!(batched_cfg, "batched_cfg");
        if let Some(size) = self.conditioning_cache_size {
            opt.set_int("conditioning_cache_size", i64::from(size))?;
        }
        set_bool!(flash_attn, "flash_attn");
        set_opt_str(&opt, "flash_attn_mode", &self.flash_attn_mode)?;
        set_bool!(diffusion_flash_attn, "diffusion_flash_attn");
        set_bool!(sage_attn, "sage_attn");
        set_opt_str(&opt, "attn_type", &self.attn_type)?;
        if let Some(scale) = self.attn_scale {
            opt.set_float("attn_scale", f64::from(scale))?;
        }
        set_opt_str(&opt, "linear_type", &self.linear_type)?;
        if let Some(scale) = self.linear_scale {
            opt.set_float("linear_scale", f64::from(scale))?;
        }
        set_bool!(diffusion_conv_direct, "diffusion_conv_direct");
        set_bool!(vae_conv_direct, "vae_conv_direct");
        set_opt_str(&opt, "conv_direct_mode", &self.conv_direct_mode)?;
        set_bool!(force_sdxl_vae_conv_scale, "force_sdxl_vae_conv_scale");
        set_bool!(tae_preview_only, "tae_preview_only");
        set_opt_str(&opt, "max_vram", &self.max_vram)?;
        set_opt_str(&opt, "max_ram", &self.max_ram)?;
        set_opt_str(&opt, "backend", &self.backend)?;
        set_opt_str(&opt, "params_backend", &self.params_backend)?;
        set_opt_str(&opt, "split_mode", &self.split_mode)?;
        set_bool!(auto_fit, "auto_fit");
        set_opt_str(&opt, "rpc_servers", &self.rpc_servers)?;
        set_opt_str(&opt, "model_args", &self.model_args)?;
        set_opt_str(&opt, "tokenizer", &self.tokenizer)?;

        Ok(opt)
    }
}

/// Configuration for standalone image upscaling (`sd_upscaler_opt_t`).
#[derive(Builder, Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
#[builder(setter(into, strip_option))]
pub struct UpscalerConfig {
    /// Path to ESRGAN/upscaler model (`model_path`).
    pub model: PathBuf,
    /// Tile size (`tile_size`, default `128`).
    #[builder(default)]
    pub tile_size: Option<i32>,
    /// Use direct Conv2d (`conv_direct`).
    #[builder(default)]
    pub conv_direct: Option<bool>,
    /// Number of CPU threads (`n_threads`).
    #[builder(default)]
    pub n_threads: Option<i32>,
    /// Compute backend spec (`backend`).
    #[builder(default)]
    pub backend: Option<String>,
    /// Parameter storage backend spec (`params_backend`).
    #[builder(default)]
    pub params_backend: Option<String>,
    /// Linear quantization/backend spec (`linear_type`).
    #[builder(default)]
    pub linear_type: Option<String>,
}

impl UpscalerConfig {
    pub(super) fn to_upscaler_opt(&self) -> Result<Opt, DiffusionError> {
        let opt = Opt::upscaler()?;
        opt.set_str("model_path", &path_to_cstring(&self.model)?)?;
        if let Some(tile_size) = self.tile_size {
            opt.set_int("tile_size", i64::from(tile_size))?;
        }
        if let Some(conv_direct) = self.conv_direct {
            opt.set_bool("conv_direct", conv_direct)?;
        }
        if let Some(n_threads) = self.n_threads {
            opt.set_int("n_threads", i64::from(n_threads))?;
        }
        set_opt_str(&opt, "backend", &self.backend)?;
        set_opt_str(&opt, "params_backend", &self.params_backend)?;
        set_opt_str(&opt, "linear_type", &self.linear_type)?;
        Ok(opt)
    }
}

/// Image generation request (`sd_img_gen_opt_t`).
#[derive(Builder, Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
#[builder(
    setter(into, strip_option),
    build_fn(error = "ConfigBuilderError", validate = "Self::validate")
)]
pub struct ImageConfig {
    /// Prompt to render.
    pub prompt: String,
    /// Negative prompt.
    #[builder(default)]
    pub negative_prompt: Option<String>,
    /// Initial image for img2img / inpainting.
    #[builder(default)]
    pub init_image: Option<InputImage>,
    /// Mask image for inpainting.
    #[builder(default)]
    pub mask_image: Option<InputImage>,
    /// ControlNet conditioning image.
    #[builder(default)]
    pub control_image: Option<InputImage>,
    /// ControlNet conditioning type (`control_type`).
    #[builder(default)]
    pub control_type: Option<ControlType>,
    /// ControlNet strength (`control_strength`).
    #[builder(default)]
    pub control_strength: Option<f32>,
    /// Reference images (`ref_images`).
    #[builder(default)]
    pub ref_images: Vec<InputImage>,
    /// Width in pixels.
    #[builder(default)]
    pub width: Option<i32>,
    /// Height in pixels.
    #[builder(default)]
    pub height: Option<i32>,
    /// Denoising strength in `0.0..=1.0`.
    #[builder(default)]
    pub strength: Option<f32>,
    /// RNG seed (`-1` or `None` for random).
    #[builder(default)]
    pub seed: Option<i64>,
    /// Number of images to generate.
    #[builder(default)]
    pub batch_count: Option<i32>,
    /// Number of layers emitted by Qwen Image Layered models.
    #[builder(default)]
    pub qwen_image_layers: Option<i32>,
    /// CLIP skip.
    #[builder(default)]
    pub clip_skip: ClipSkip,
    /// Circular RoPE/padding on x-axis.
    #[builder(default)]
    pub circular_x: Option<bool>,
    /// Circular RoPE/padding on y-axis.
    #[builder(default)]
    pub circular_y: Option<bool>,
    /// LoRAs applied during this generation.
    #[builder(default)]
    pub loras: Vec<Lora>,
    /// Sampling parameters.
    #[builder(default)]
    pub sample: SampleParams,
    /// Inference caching configuration.
    #[builder(default)]
    pub cache: Option<CacheConfig>,
    /// Hires fix configuration.
    #[builder(default)]
    pub hires: Option<HiresConfig>,
    /// VAE tiling configuration.
    #[builder(default)]
    pub vae_tiling: Option<VaeTilingConfig>,

    /// Optional output path used by `gen_img` / `save_images`.
    #[builder(default)]
    pub output: Option<PathBuf>,
    /// Optional path to write preview images during progress callbacks.
    #[builder(default)]
    pub preview_output: Option<PathBuf>,
    /// Preview mode for progress callbacks.
    #[builder(default)]
    pub preview_mode: Option<PreviewMode>,
    /// Preview denoised frames (`None` defaults to `!preview_noisy`).
    #[builder(default)]
    pub preview_denoised: Option<bool>,
    /// Preview noisy inputs.
    #[builder(default)]
    pub preview_noisy: bool,
    /// Preview step interval (`None` uses `stable-diffusion.cpp`'s default `0`: first pass's final step).
    ///
    /// Positive `N` previews every `N`th logical step; negative `-N` previews logical step `N`.
    #[builder(default)]
    pub preview_interval: Option<i32>,
    /// Built-in console progress bar (`None` disables when a Rust progress callback is attached).
    #[builder(default)]
    pub console_progress: Option<bool>,
}

impl ImageConfigBuilder {
    fn validate(&self) -> Result<(), ConfigBuilderError> {
        if let Some(sample) = &self.sample {
            sample.validate()?;
        }
        let Some(output) = self.output.as_ref().and_then(Option::as_ref) else {
            return Ok(());
        };
        let multiple = self.batch_count.flatten().is_some_and(|v| v > 1);
        if output.is_dir() == multiple {
            Ok(())
        } else if multiple {
            Err(ConfigBuilderError::ValidationError(
                "output must be an existing directory when batch_count > 1".to_owned(),
            ))
        } else {
            Err(ConfigBuilderError::ValidationError(
                "output must be a file path when batch_count is 1".to_owned(),
            ))
        }
    }

    fn sample_mut(&mut self) -> &mut SampleParams {
        self.sample.get_or_insert_with(SampleParams::default)
    }

    pub fn steps(&mut self, steps: i32) -> &mut Self {
        self.sample_mut().steps = Some(steps);
        self
    }

    pub fn cfg_scale(&mut self, cfg_scale: f32) -> &mut Self {
        self.sample_mut().cfg_scale = Some(cfg_scale);
        self
    }

    pub fn img_cfg_scale(&mut self, img_cfg_scale: f32) -> &mut Self {
        self.sample_mut().img_cfg_scale = Some(img_cfg_scale);
        self
    }

    pub fn guidance(&mut self, guidance: f32) -> &mut Self {
        self.sample_mut().guidance = Some(guidance);
        self
    }

    pub fn sampling_method(&mut self, method: SampleMethod) -> &mut Self {
        self.sample_mut().method = Some(method);
        self
    }

    pub fn eta(&mut self, eta: f32) -> &mut Self {
        self.sample_mut().eta = Some(eta);
        self
    }

    pub fn scheduler(&mut self, scheduler: Scheduler) -> &mut Self {
        self.sample_mut().scheduler = Some(scheduler);
        self
    }

    pub fn sigmas(&mut self, sigmas: Vec<f32>) -> &mut Self {
        self.sample_mut().sigmas = Some(sigmas);
        self
    }

    pub fn flow_shift(&mut self, flow_shift: f32) -> &mut Self {
        self.sample_mut().flow_shift = Some(flow_shift);
        self
    }

    pub fn extra_sample_args(&mut self, args: impl Into<String>) -> &mut Self {
        self.sample_mut().extra_args = Some(args.into());
        self
    }
}

/// Video generation request (`sd_vid_gen_opt_t`).
#[derive(Builder, Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
#[builder(
    setter(into, strip_option),
    build_fn(error = "ConfigBuilderError", validate = "Self::validate")
)]
pub struct VideoConfig {
    /// Prompt to render.
    pub prompt: String,
    /// Negative prompt.
    #[builder(default)]
    pub negative_prompt: Option<String>,
    /// Starting frame image.
    #[builder(default)]
    pub init_image: Option<InputImage>,
    /// Ending frame image.
    #[builder(default)]
    pub end_image: Option<InputImage>,
    /// Reference images.
    #[builder(default)]
    pub ref_images: Vec<InputImage>,
    /// Reference videos (`ref_videos`).
    #[serde(skip)]
    #[builder(default)]
    pub ref_videos: Vec<Video>,
    /// Reference audio tracks (`ref_audios`).
    #[serde(skip)]
    #[builder(default)]
    pub ref_audios: Vec<super::types::AudioBuffer>,
    /// Control video frames (`control_frames`).
    #[builder(default)]
    pub control_frames: Vec<InputImage>,
    /// Width in pixels.
    #[builder(default)]
    pub width: Option<i32>,
    /// Height in pixels.
    #[builder(default)]
    pub height: Option<i32>,
    /// Denoising strength in `0.0..=1.0`.
    #[builder(default)]
    pub strength: Option<f32>,
    /// RNG seed (`-1` or `None` for random).
    #[builder(default)]
    pub seed: Option<i64>,
    /// Number of frames requested.
    #[builder(default)]
    pub video_frames: Option<i32>,
    /// Frames per second (`>= 1`).
    #[builder(default)]
    pub fps: Option<i32>,
    /// CLIP skip.
    #[builder(default)]
    pub clip_skip: ClipSkip,
    /// Wan 2.2 MoE timestep boundary in `0.0..=1.0`.
    #[builder(default)]
    pub moe_boundary: Option<f32>,
    /// High-noise expert step count (`high_noise_sample.steps`, `-1` or `>= 0`).
    #[builder(default)]
    pub high_noise_steps: Option<i32>,
    /// Wan VACE strength (`>= 0.0`).
    #[builder(default)]
    pub vace_strength: Option<f32>,
    /// Circular RoPE/padding on x-axis.
    #[builder(default)]
    pub circular_x: Option<bool>,
    /// Circular RoPE/padding on y-axis.
    #[builder(default)]
    pub circular_y: Option<bool>,
    /// Seamless looping video configuration (MiniMax-H3).
    ///
    /// See [`LoopConfig`] for details on `pad_clips`, `views`, and `rotate`.
    /// When enabled, `video_frames` uses the `17k + 5` latent grid (min `22`) and decodes to
    /// `17k` loop frames (the 5-frame wrapped tail is discarded).
    #[builder(default)]
    pub loop_video: Option<LoopConfig>,
    /// LoRAs applied during this generation.
    #[builder(default)]
    pub loras: Vec<Lora>,
    /// Sampling parameters.
    #[builder(default)]
    pub sample: SampleParams,
    /// Inference caching configuration.
    #[builder(default)]
    pub cache: Option<CacheConfig>,
    /// Hires fix configuration.
    #[builder(default)]
    pub hires: Option<HiresConfig>,
    /// VAE tiling configuration.
    #[builder(default)]
    pub vae_tiling: Option<VaeTilingConfig>,

    /// Preview mode for progress callbacks.
    #[builder(default)]
    pub preview_mode: Option<PreviewMode>,
    /// Preview denoised frames (`None` defaults to `!preview_noisy`).
    #[builder(default)]
    pub preview_denoised: Option<bool>,
    /// Preview noisy inputs.
    #[builder(default)]
    pub preview_noisy: bool,
    /// Preview step interval (`None` uses `stable-diffusion.cpp`'s default `0`: first pass's final step).
    ///
    /// Positive `N` previews every `N`th logical step; negative `-N` previews logical step `N`.
    #[builder(default)]
    pub preview_interval: Option<i32>,
    /// Built-in console progress bar.
    #[builder(default)]
    pub console_progress: Option<bool>,
}

impl VideoConfigBuilder {
    fn validate(&self) -> Result<(), ConfigBuilderError> {
        if let Some(sample) = &self.sample {
            sample.validate()?;
        }
        if self.video_frames.flatten().is_some_and(|frames| frames <= 0) {
            return Err(ConfigBuilderError::ValidationError(
                "video_frames must be greater than 0".to_owned(),
            ));
        }
        if let Some(Some(loop_cfg)) = &self.loop_video {
            loop_cfg.validate()?;
        }
        Ok(())
    }

    fn sample_mut(&mut self) -> &mut SampleParams {
        self.sample.get_or_insert_with(SampleParams::default)
    }

    pub fn steps(&mut self, steps: i32) -> &mut Self {
        self.sample_mut().steps = Some(steps);
        self
    }

    pub fn cfg_scale(&mut self, cfg_scale: f32) -> &mut Self {
        self.sample_mut().cfg_scale = Some(cfg_scale);
        self
    }

    pub fn img_cfg_scale(&mut self, img_cfg_scale: f32) -> &mut Self {
        self.sample_mut().img_cfg_scale = Some(img_cfg_scale);
        self
    }

    pub fn guidance(&mut self, guidance: f32) -> &mut Self {
        self.sample_mut().guidance = Some(guidance);
        self
    }

    pub fn sampling_method(&mut self, method: SampleMethod) -> &mut Self {
        self.sample_mut().method = Some(method);
        self
    }

    pub fn eta(&mut self, eta: f32) -> &mut Self {
        self.sample_mut().eta = Some(eta);
        self
    }

    pub fn scheduler(&mut self, scheduler: Scheduler) -> &mut Self {
        self.sample_mut().scheduler = Some(scheduler);
        self
    }

    pub fn sigmas(&mut self, sigmas: Vec<f32>) -> &mut Self {
        self.sample_mut().sigmas = Some(sigmas);
        self
    }

    pub fn flow_shift(&mut self, flow_shift: f32) -> &mut Self {
        self.sample_mut().flow_shift = Some(flow_shift);
        self
    }

    pub fn extra_sample_args(&mut self, args: impl Into<String>) -> &mut Self {
        self.sample_mut().extra_args = Some(args.into());
        self
    }
}

pub(super) fn apply_sample_params(opt: &Opt, params: &SampleParams) -> Result<(), DiffusionError> {
    if let Some(method) = params.method {
        opt.set_str("sample.method", &cstring(method.as_wire_name())?)?;
    }
    if let Some(steps) = params.steps {
        opt.set_int("sample.steps", i64::from(steps))?;
    }
    if let Some(eta) = params.eta
        && eta.is_finite()
    {
        opt.set_float("sample.eta", f64::from(eta))?;
    }
    if let Some(scheduler) = params.scheduler {
        opt.set_str("sample.scheduler", &cstring(scheduler.as_wire_name())?)?;
    }
    if let Some(sigmas) = &params.sigmas
        && !sigmas.is_empty()
    {
        opt.set_floats("sample.sigmas", sigmas)?;
    }
    if let Some(cfg_scale) = params.cfg_scale {
        opt.set_float("sample.guidance.txt_cfg", f64::from(cfg_scale))?;
    }
    if let Some(img_cfg_scale) = params.img_cfg_scale
        && img_cfg_scale.is_finite()
    {
        opt.set_float("sample.guidance.img_cfg", f64::from(img_cfg_scale))?;
    }
    if let Some(guidance) = params.guidance {
        opt.set_float("sample.guidance.distilled_guidance", f64::from(guidance))?;
    }
    if let Some(flow_shift) = params.flow_shift
        && flow_shift.is_finite()
    {
        opt.set_float("sample.flow_shift", f64::from(flow_shift))?;
    }
    set_opt_str(opt, "sample.args", &params.extra_args)?;
    Ok(())
}

pub(super) fn apply_cache_config(opt: &Opt, cache: &Option<CacheConfig>) -> Result<(), DiffusionError> {
    let Some(cache) = cache else {
        return Ok(());
    };
    let set_f = |k: &str, v: Option<f32>| -> Result<(), DiffusionError> {
        if let Some(v) = v
            && v.is_finite()
        {
            opt.set_float(k, f64::from(v))?;
        }
        Ok(())
    };
    let set_i = |k: &str, v: Option<i32>| -> Result<(), DiffusionError> {
        if let Some(v) = v {
            opt.set_int(k, i64::from(v))?;
        }
        Ok(())
    };
    let set_b = |k: &str, v: Option<bool>| -> Result<(), DiffusionError> {
        if let Some(v) = v {
            opt.set_bool(k, v)?;
        }
        Ok(())
    };

    match cache {
        CacheConfig::EasyCache(p) => {
            opt.set_str("cache.mode", &cstring("easycache")?)?;
            set_f("cache.reuse_threshold", p.reuse_threshold)?;
            set_f("cache.start_percent", p.start_percent)?;
            set_f("cache.end_percent", p.end_percent)?;
            set_i("cache.max_cached_steps", p.max_cached_steps)?;
            set_i("cache.max_continuous_cached_steps", p.max_continuous_cached_steps)?;
        }
        CacheConfig::UCache(p) => {
            opt.set_str("cache.mode", &cstring("ucache")?)?;
            set_f("cache.reuse_threshold", p.reuse_threshold)?;
            set_f("cache.start_percent", p.start_percent)?;
            set_f("cache.end_percent", p.end_percent)?;
            set_f("cache.error_decay_rate", p.error_decay_rate)?;
            set_b("cache.use_relative_threshold", p.use_relative_threshold)?;
            set_b("cache.reset_error_on_compute", p.reset_error_on_compute)?;
        }
        CacheConfig::DbCache(p) | CacheConfig::CacheDit(p) => {
            let mode = match cache {
                CacheConfig::CacheDit(_) => "cache_dit",
                _ => "dbcache",
            };
            opt.set_str("cache.mode", &cstring(mode)?)?;
            set_i("cache.fn_compute_blocks", p.fn_compute_blocks)?;
            set_i("cache.bn_compute_blocks", p.bn_compute_blocks)?;
            set_f("cache.residual_diff_threshold", p.residual_diff_threshold)?;
            set_i("cache.max_warmup_steps", p.max_warmup_steps)?;
            set_i("cache.max_cached_steps", p.max_cached_steps)?;
            set_i("cache.max_continuous_cached_steps", p.max_continuous_cached_steps)?;
            set_opt_str(opt, "cache.scm_mask", &p.scm_mask)?;
            set_b("cache.scm_policy_dynamic", p.scm_policy_dynamic)?;
        }
        CacheConfig::TaylorSeer(p) => {
            opt.set_str("cache.mode", &cstring("taylorseer")?)?;
            set_i("cache.taylorseer_n_derivatives", p.n_derivatives)?;
            set_i("cache.taylorseer_skip_interval", p.skip_interval)?;
            set_i("cache.max_cached_steps", p.max_cached_steps)?;
            set_i("cache.max_continuous_cached_steps", p.max_continuous_cached_steps)?;
        }
        CacheConfig::Spectrum(p) => {
            opt.set_str("cache.mode", &cstring("spectrum")?)?;
            set_f("cache.spectrum_w", p.w)?;
            set_i("cache.spectrum_m", p.m)?;
            set_f("cache.spectrum_lam", p.lam)?;
            set_i("cache.spectrum_window_size", p.window_size)?;
            set_f("cache.spectrum_flex_window", p.flex_window)?;
            set_i("cache.spectrum_warmup_steps", p.warmup_steps)?;
            set_f("cache.spectrum_stop_percent", p.stop_percent)?;
            set_i("cache.max_cached_steps", p.max_cached_steps)?;
            set_i("cache.max_continuous_cached_steps", p.max_continuous_cached_steps)?;
        }
    }
    Ok(())
}

pub(super) fn apply_hires_config(opt: &Opt, hires: &Option<HiresConfig>) -> Result<(), DiffusionError> {
    let Some(hires) = hires else {
        return Ok(());
    };
    opt.set_bool("hires.enabled", true)?;
    opt.set_str("hires.upscaler", &cstring(hires.upscaler.wire_name())?)?;
    if let Some(model_path) = hires.upscaler.model_path() {
        opt.set_str("hires.model_path", &path_to_cstring(model_path)?)?;
    }
    if let Some(scale) = hires.scale {
        opt.set_float("hires.scale", f64::from(scale))?;
    }
    if let Some(w) = hires.target_width {
        opt.set_int("hires.target_width", i64::from(w))?;
    }
    if let Some(h) = hires.target_height {
        opt.set_int("hires.target_height", i64::from(h))?;
    }
    if let Some(steps) = hires.steps {
        opt.set_int("hires.steps", i64::from(steps))?;
    }
    if let Some(ds) = hires.denoising_strength {
        opt.set_float("hires.denoising_strength", f64::from(ds))?;
    }
    if let Some(tile) = hires.upscale_tile_size {
        opt.set_int("hires.upscale_tile_size", i64::from(tile))?;
    }
    if let Some(sigmas) = &hires.sigmas
        && !sigmas.is_empty()
    {
        opt.set_floats("hires.sigmas", sigmas)?;
    }
    Ok(())
}

pub(super) fn apply_loop_config(
    opt: &Opt,
    loop_cfg: &Option<LoopConfig>,
) -> Result<(), DiffusionError> {
    let Some(loop_cfg) = loop_cfg else {
        return Ok(());
    };
    if !loop_cfg.enabled {
        return Ok(());
    }
    opt.set_bool("loop", true)?;
    if let Some(pad_clips) = loop_cfg.pad_clips {
        opt.set_int("loop_pad_clips", i64::from(pad_clips))?;
    }
    if let Some(views) = loop_cfg.views {
        opt.set_int("loop_views", i64::from(views))?;
    }
    if let Some(rotate) = loop_cfg.rotate {
        opt.set_bool("loop_rotate", rotate)?;
    }
    Ok(())
}

pub(super) fn apply_tiling_config(
    opt: &Opt,
    tiling: &Option<VaeTilingConfig>,
) -> Result<(), DiffusionError> {
    let Some(tiling) = tiling else {
        return Ok(());
    };
    if !tiling.enabled && !tiling.temporal_tiling.unwrap_or(false) {
        return Ok(());
    }
    opt.set_bool("vae_tiling.enabled", tiling.enabled)?;
    if let Some(temporal) = tiling.temporal_tiling {
        opt.set_bool("vae_tiling.temporal_tiling", temporal)?;
    }
    if let Some(w) = tiling.tile_size_w {
        opt.set_int("vae_tiling.tile_size_w", i64::from(w))?;
    }
    if let Some(h) = tiling.tile_size_h {
        opt.set_int("vae_tiling.tile_size_h", i64::from(h))?;
    }
    if let Some(overlap) = tiling.target_overlap {
        opt.set_float("vae_tiling.target_overlap", f64::from(overlap))?;
    }
    if let Some(rw) = tiling.rel_size_w {
        opt.set_float("vae_tiling.rel_size_w", f64::from(rw))?;
    }
    if let Some(rh) = tiling.rel_size_h {
        opt.set_float("vae_tiling.rel_size_h", f64::from(rh))?;
    }
    set_opt_str(opt, "vae_tiling.extra_tiling_args", &tiling.extra_tiling_args)?;
    Ok(())
}

fn apply_loras(opt: &Opt, loras: &[Lora]) -> Result<(), DiffusionError> {
    if loras.is_empty() {
        return Ok(());
    }
    let paths: Vec<CString> = loras
        .iter()
        .map(|l| path_to_cstring(&l.path))
        .collect::<Result<Vec<_>, _>>()?;
    let raw: Vec<sys::sd_lora_t> = loras
        .iter()
        .zip(paths.iter())
        .map(|(lora, path)| sys::sd_lora_t {
            is_high_noise: lora.is_high_noise,
            multiplier: lora.multiplier,
            path: path.as_ptr(),
        })
        .collect();
    opt.set_loras("loras", &raw)
}

/// Owned tensors held alive while `Opt` is passed to `sd_generate_*`.
pub(super) struct BuiltOpt {
    pub(super) opt: Opt,
    _tensors: Vec<Tensor>,
}

/// In-memory or file-backed media fields separated from [`ImageConfig`].
///
/// Useful when serializing/merging pure-data config overrides (because
/// [`InputImage::Image`] is skipped by serde).
#[derive(Debug, Clone, Default, PartialEq)]
pub struct ImageMedia {
    pub init_image: Option<InputImage>,
    pub mask_image: Option<InputImage>,
    pub control_image: Option<InputImage>,
    pub ref_images: Vec<InputImage>,
}

/// In-memory or file-backed media fields separated from [`VideoConfig`].
///
/// Useful when serializing/merging pure-data config overrides (because
/// [`InputImage::Image`], `ref_videos`, and `ref_audios` are skipped by serde).
#[derive(Debug, Clone, Default, PartialEq)]
pub struct VideoMedia {
    pub init_image: Option<InputImage>,
    pub end_image: Option<InputImage>,
    pub ref_images: Vec<InputImage>,
    pub ref_videos: Vec<Video>,
    pub ref_audios: Vec<super::types::AudioBuffer>,
    pub control_frames: Vec<InputImage>,
}

impl ImageConfig {
    /// Remove all media fields from `self` and return them as an [`ImageMedia`] sidecar.
    pub fn take_media(&mut self) -> ImageMedia {
        ImageMedia {
            init_image: self.init_image.take(),
            mask_image: self.mask_image.take(),
            control_image: self.control_image.take(),
            ref_images: std::mem::take(&mut self.ref_images),
        }
    }

    /// Re-attach an [`ImageMedia`] sidecar onto `self`.
    ///
    /// `Option` fields overwrite only when `Some`; `ref_images` are extended.
    pub fn apply_media(&mut self, media: ImageMedia) {
        if media.init_image.is_some() {
            self.init_image = media.init_image;
        }
        if media.mask_image.is_some() {
            self.mask_image = media.mask_image;
        }
        if media.control_image.is_some() {
            self.control_image = media.control_image;
        }
        if !media.ref_images.is_empty() {
            self.ref_images.extend(media.ref_images);
        }
    }

    /// Layer populated fields from `self` onto an existing [`ImageConfigBuilder`].
    pub fn apply_to(&self, b: &mut ImageConfigBuilder) {
        if !self.prompt.is_empty() {
            b.prompt(self.prompt.clone());
        }
        macro_rules! set_opt {
            ($field:ident) => {
                if let Some(v) = &self.$field {
                    b.$field(v.clone());
                }
            };
        }
        set_opt!(negative_prompt);
        set_opt!(init_image);
        set_opt!(mask_image);
        set_opt!(control_image);
        set_opt!(control_type);
        set_opt!(control_strength);
        if !self.ref_images.is_empty() {
            b.ref_images(self.ref_images.clone());
        }
        set_opt!(width);
        set_opt!(height);
        set_opt!(strength);
        set_opt!(seed);
        set_opt!(batch_count);
        set_opt!(qwen_image_layers);
        if self.clip_skip != ClipSkip::Unspecified {
            b.clip_skip(self.clip_skip);
        }
        set_opt!(circular_x);
        set_opt!(circular_y);
        if !self.loras.is_empty() {
            b.loras(self.loras.clone());
        }
        if !self.sample.is_empty() {
            let mut sample = b.sample.clone().unwrap_or_default();
            sample.merge_from(&self.sample);
            b.sample(sample);
        }
        set_opt!(cache);
        set_opt!(hires);
        set_opt!(vae_tiling);
        set_opt!(output);
        set_opt!(preview_output);
        set_opt!(preview_mode);
        set_opt!(preview_denoised);
        if self.preview_noisy {
            b.preview_noisy(true);
        }
        set_opt!(preview_interval);
        set_opt!(console_progress);
    }

    /// Overlay populated fields from `other` onto `self`.
    pub fn merge_from(&mut self, other: &Self) {
        if !other.prompt.is_empty() {
            self.prompt = other.prompt.clone();
        }
        macro_rules! set_opt {
            ($field:ident) => {
                if other.$field.is_some() {
                    self.$field = other.$field.clone();
                }
            };
        }
        set_opt!(negative_prompt);
        set_opt!(init_image);
        set_opt!(mask_image);
        set_opt!(control_image);
        set_opt!(control_type);
        set_opt!(control_strength);
        if !other.ref_images.is_empty() {
            self.ref_images = other.ref_images.clone();
        }
        set_opt!(width);
        set_opt!(height);
        set_opt!(strength);
        set_opt!(seed);
        set_opt!(batch_count);
        set_opt!(qwen_image_layers);
        if other.clip_skip != ClipSkip::Unspecified {
            self.clip_skip = other.clip_skip;
        }
        set_opt!(circular_x);
        set_opt!(circular_y);
        if !other.loras.is_empty() {
            self.loras = other.loras.clone();
        }
        self.sample.merge_from(&other.sample);
        set_opt!(cache);
        set_opt!(hires);
        set_opt!(vae_tiling);
        set_opt!(output);
        set_opt!(preview_output);
        set_opt!(preview_mode);
        set_opt!(preview_denoised);
        if other.preview_noisy {
            self.preview_noisy = true;
        }
        set_opt!(preview_interval);
        set_opt!(console_progress);
    }

    /// Validate image generation config constraints.
    pub fn validate(&self) -> Result<(), ConfigBuilderError> {
        self.sample.validate()?;
        if let Some(output) = &self.output {
            let multiple = self.batch_count.is_some_and(|v| v > 1);
            if output.is_dir() != multiple {
                return Err(ConfigBuilderError::ValidationError(if multiple {
                    "output must be an existing directory when batch_count > 1".to_owned()
                } else {
                    "output must be a file path when batch_count is 1".to_owned()
                }));
            }
        }
        Ok(())
    }

    pub(super) fn to_image_opt(&self) -> Result<BuiltOpt, DiffusionError> {
        let opt = Opt::image()?;
        let mut tensors = Vec::new();

        opt.set_str("prompt", &cstring(&self.prompt)?)?;
        set_opt_str(&opt, "negative_prompt", &self.negative_prompt)?;
        if self.clip_skip != ClipSkip::Unspecified {
            opt.set_int("clip_skip", i64::from(self.clip_skip as i32))?;
        }
        if let Some(width) = self.width {
            opt.set_int("width", i64::from(width))?;
        }
        if let Some(height) = self.height {
            opt.set_int("height", i64::from(height))?;
        }
        if let Some(strength) = self.strength {
            opt.set_float("strength", f64::from(strength))?;
        }
        if let Some(seed) = self.seed {
            opt.set_int("seed", seed)?;
        }
        if let Some(batch_count) = self.batch_count {
            opt.set_int("batch_count", i64::from(batch_count))?;
        }
        if let Some(layers) = self.qwen_image_layers {
            opt.set_int("qwen_image_layers", i64::from(layers))?;
        }
        if let Some(cs) = self.control_strength {
            opt.set_float("control_strength", f64::from(cs))?;
        }
        if let Some(ct) = self.control_type {
            opt.set_str("control_type", &cstring(ct.as_wire_name())?)?;
        }
        if let Some(cx) = self.circular_x {
            opt.set_bool("circular_x", cx)?;
        }
        if let Some(cy) = self.circular_y {
            opt.set_bool("circular_y", cy)?;
        }

        if let Some(init) = &self.init_image
            && init.is_present()
        {
            let tensor = load_rgb_tensor(init)?;
            opt.set_tensor("init_image", &tensor)?;
            tensors.push(tensor);
        }
        if let Some(mask) = &self.mask_image
            && mask.is_present()
        {
            let tensor = load_gray_tensor(mask)?;
            opt.set_tensor("mask_image", &tensor)?;
            tensors.push(tensor);
        }
        if let Some(control) = &self.control_image
            && control.is_present()
        {
            let tensor = load_rgb_tensor(control)?;
            opt.set_tensor("control_image", &tensor)?;
            tensors.push(tensor);
        }
        if !self.ref_images.is_empty() {
            let ref_tensors: Vec<Tensor> = self
                .ref_images
                .iter()
                .filter(|r| r.is_present())
                .map(load_rgb_tensor)
                .collect::<Result<Vec<_>, _>>()?;
            if !ref_tensors.is_empty() {
                opt.set_tensors("ref_images", &ref_tensors)?;
                tensors.extend(ref_tensors);
            }
        }

        apply_sample_params(&opt, &self.sample)?;
        apply_cache_config(&opt, &self.cache)?;
        apply_hires_config(&opt, &self.hires)?;
        apply_tiling_config(&opt, &self.vae_tiling)?;
        apply_loras(&opt, &self.loras)?;

        Ok(BuiltOpt {
            opt,
            _tensors: tensors,
        })
    }
}

impl VideoConfig {
    /// Remove all media fields from `self` and return them as a [`VideoMedia`] sidecar.
    pub fn take_media(&mut self) -> VideoMedia {
        VideoMedia {
            init_image: self.init_image.take(),
            end_image: self.end_image.take(),
            ref_images: std::mem::take(&mut self.ref_images),
            ref_videos: std::mem::take(&mut self.ref_videos),
            ref_audios: std::mem::take(&mut self.ref_audios),
            control_frames: std::mem::take(&mut self.control_frames),
        }
    }

    /// Re-attach a [`VideoMedia`] sidecar onto `self`.
    ///
    /// `Option` fields overwrite only when `Some`; list fields are extended.
    pub fn apply_media(&mut self, media: VideoMedia) {
        if media.init_image.is_some() {
            self.init_image = media.init_image;
        }
        if media.end_image.is_some() {
            self.end_image = media.end_image;
        }
        if !media.ref_images.is_empty() {
            self.ref_images.extend(media.ref_images);
        }
        if !media.ref_videos.is_empty() {
            self.ref_videos.extend(media.ref_videos);
        }
        if !media.ref_audios.is_empty() {
            self.ref_audios.extend(media.ref_audios);
        }
        if !media.control_frames.is_empty() {
            self.control_frames.extend(media.control_frames);
        }
    }

    /// Layer populated fields from `self` onto an existing [`VideoConfigBuilder`].
    pub fn apply_to(&self, b: &mut VideoConfigBuilder) {
        if !self.prompt.is_empty() {
            b.prompt(self.prompt.clone());
        }
        macro_rules! set_opt {
            ($field:ident) => {
                if let Some(v) = &self.$field {
                    b.$field(v.clone());
                }
            };
        }
        set_opt!(negative_prompt);
        set_opt!(init_image);
        set_opt!(end_image);
        if !self.ref_images.is_empty() {
            b.ref_images(self.ref_images.clone());
        }
        if !self.ref_videos.is_empty() {
            b.ref_videos(self.ref_videos.clone());
        }
        if !self.ref_audios.is_empty() {
            b.ref_audios(self.ref_audios.clone());
        }
        if !self.control_frames.is_empty() {
            b.control_frames(self.control_frames.clone());
        }
        set_opt!(width);
        set_opt!(height);
        set_opt!(strength);
        set_opt!(seed);
        set_opt!(video_frames);
        set_opt!(fps);
        if self.clip_skip != ClipSkip::Unspecified {
            b.clip_skip(self.clip_skip);
        }
        set_opt!(moe_boundary);
        set_opt!(high_noise_steps);
        set_opt!(vace_strength);
        set_opt!(circular_x);
        set_opt!(circular_y);
        set_opt!(loop_video);
        if !self.loras.is_empty() {
            b.loras(self.loras.clone());
        }
        if !self.sample.is_empty() {
            let mut sample = b.sample.clone().unwrap_or_default();
            sample.merge_from(&self.sample);
            b.sample(sample);
        }
        set_opt!(cache);
        set_opt!(hires);
        set_opt!(vae_tiling);
        set_opt!(preview_mode);
        set_opt!(preview_denoised);
        if self.preview_noisy {
            b.preview_noisy(true);
        }
        set_opt!(preview_interval);
        set_opt!(console_progress);
    }

    /// Overlay populated fields from `other` onto `self`.
    pub fn merge_from(&mut self, other: &Self) {
        if !other.prompt.is_empty() {
            self.prompt = other.prompt.clone();
        }
        macro_rules! set_opt {
            ($field:ident) => {
                if other.$field.is_some() {
                    self.$field = other.$field.clone();
                }
            };
        }
        set_opt!(negative_prompt);
        set_opt!(init_image);
        set_opt!(end_image);
        if !other.ref_images.is_empty() {
            self.ref_images = other.ref_images.clone();
        }
        if !other.ref_videos.is_empty() {
            self.ref_videos = other.ref_videos.clone();
        }
        if !other.ref_audios.is_empty() {
            self.ref_audios = other.ref_audios.clone();
        }
        if !other.control_frames.is_empty() {
            self.control_frames = other.control_frames.clone();
        }
        set_opt!(width);
        set_opt!(height);
        set_opt!(strength);
        set_opt!(seed);
        set_opt!(video_frames);
        set_opt!(fps);
        if other.clip_skip != ClipSkip::Unspecified {
            self.clip_skip = other.clip_skip;
        }
        set_opt!(moe_boundary);
        set_opt!(high_noise_steps);
        set_opt!(vace_strength);
        set_opt!(circular_x);
        set_opt!(circular_y);
        set_opt!(loop_video);
        if !other.loras.is_empty() {
            self.loras = other.loras.clone();
        }
        self.sample.merge_from(&other.sample);
        set_opt!(cache);
        set_opt!(hires);
        set_opt!(vae_tiling);
        set_opt!(preview_mode);
        set_opt!(preview_denoised);
        if other.preview_noisy {
            self.preview_noisy = true;
        }
        set_opt!(preview_interval);
        set_opt!(console_progress);
    }

    /// Validate video generation config constraints.
    pub fn validate(&self) -> Result<(), ConfigBuilderError> {
        if self.video_frames.is_some_and(|frames| frames <= 0) {
            return Err(ConfigBuilderError::ValidationError(
                "video_frames must be greater than 0".to_owned(),
            ));
        }
        self.sample.validate()?;
        if let Some(loop_cfg) = &self.loop_video {
            loop_cfg.validate()?;
        }
        Ok(())
    }

    pub(super) fn to_video_opt(&self) -> Result<BuiltOpt, DiffusionError> {
        let opt = Opt::video()?;
        let mut tensors = Vec::new();

        opt.set_str("prompt", &cstring(&self.prompt)?)?;
        set_opt_str(&opt, "negative_prompt", &self.negative_prompt)?;
        if self.clip_skip != ClipSkip::Unspecified {
            opt.set_int("clip_skip", i64::from(self.clip_skip as i32))?;
        }
        if let Some(width) = self.width {
            opt.set_int("width", i64::from(width))?;
        }
        if let Some(height) = self.height {
            opt.set_int("height", i64::from(height))?;
        }
        if let Some(strength) = self.strength {
            opt.set_float("strength", f64::from(strength))?;
        }
        if let Some(seed) = self.seed {
            opt.set_int("seed", seed)?;
        }
        if let Some(frames) = self.video_frames {
            opt.set_int("video_frames", i64::from(frames))?;
        }
        if let Some(fps) = self.fps {
            opt.set_int("fps", i64::from(fps))?;
        }
        if let Some(moe) = self.moe_boundary {
            opt.set_float("moe_boundary", f64::from(moe))?;
        }
        if let Some(steps) = self.high_noise_steps {
            opt.set_int("high_noise_sample.steps", i64::from(steps))?;
        }
        if let Some(vace) = self.vace_strength {
            opt.set_float("vace_strength", f64::from(vace))?;
        }
        if let Some(cx) = self.circular_x {
            opt.set_bool("circular_x", cx)?;
        }
        if let Some(cy) = self.circular_y {
            opt.set_bool("circular_y", cy)?;
        }

        if let Some(init) = &self.init_image
            && init.is_present()
        {
            let tensor = load_rgb_tensor(init)?;
            opt.set_tensor("init_image", &tensor)?;
            tensors.push(tensor);
        }
        if let Some(end) = &self.end_image
            && end.is_present()
        {
            let tensor = load_rgb_tensor(end)?;
            opt.set_tensor("end_image", &tensor)?;
            tensors.push(tensor);
        }
        if !self.ref_images.is_empty() {
            let ref_tensors: Vec<Tensor> = self
                .ref_images
                .iter()
                .filter(|r| r.is_present())
                .map(load_rgb_tensor)
                .collect::<Result<Vec<_>, _>>()?;
            if !ref_tensors.is_empty() {
                opt.set_tensors("ref_images", &ref_tensors)?;
                tensors.extend(ref_tensors);
            }
        }
        if !self.control_frames.is_empty() {
            let tensor = load_frames_tensor(&self.control_frames)?;
            opt.set_tensor("control_frames", &tensor)?;
            tensors.push(tensor);
        }
        if !self.ref_videos.is_empty() {
            let mut raw_videos = Vec::with_capacity(self.ref_videos.len());
            for video in &self.ref_videos {
                let frame_tensor = load_frames_tensor(&video.frames)?;
                let audio = if let Some(audio) = &video.audio {
                    let audio_tensor = Tensor::from_audio(&audio.samples, audio.channels)?;
                    let raw_audio = sys::sd_audio_t {
                        sample_rate: audio.sample_rate,
                        data: audio_tensor.raw(),
                    };
                    tensors.push(audio_tensor);
                    raw_audio
                } else {
                    sys::sd_audio_t {
                        sample_rate: 0,
                        data: std::ptr::null(),
                    }
                };
                raw_videos.push(sys::sd_video_t {
                    data: frame_tensor.raw(),
                    fps: video.fps,
                    audio,
                });
                tensors.push(frame_tensor);
            }
            opt.set_videos("ref_videos", &raw_videos)?;
        }
        if !self.ref_audios.is_empty() {
            let mut raw_audios = Vec::with_capacity(self.ref_audios.len());
            for audio in &self.ref_audios {
                let tensor = Tensor::from_audio(&audio.samples, audio.channels)?;
                raw_audios.push(sys::sd_audio_t {
                    sample_rate: audio.sample_rate,
                    data: tensor.raw(),
                });
                tensors.push(tensor);
            }
            opt.set_audios("ref_audios", &raw_audios)?;
        }

        apply_sample_params(&opt, &self.sample)?;
        apply_cache_config(&opt, &self.cache)?;
        apply_hires_config(&opt, &self.hires)?;
        apply_tiling_config(&opt, &self.vae_tiling)?;
        apply_loop_config(&opt, &self.loop_video)?;
        apply_loras(&opt, &self.loras)?;

        Ok(BuiltOpt {
            opt,
            _tensors: tensors,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use image::Rgb;

    #[test]
    fn sample_params_merge_and_validate() {
        let mut base = SampleParams {
            steps: Some(20),
            cfg_scale: Some(7.0),
            ..Default::default()
        };
        assert!(!base.is_empty());
        assert!(base.validate().is_ok());

        let patch = SampleParams {
            cfg_scale: Some(5.5),
            flow_shift: Some(3.0),
            ..Default::default()
        };
        base.merge_from(&patch);
        assert_eq!(base.steps, Some(20));
        assert_eq!(base.cfg_scale, Some(5.5));
        assert_eq!(base.flow_shift, Some(3.0));

        let invalid = SampleParams {
            steps: Some(0),
            ..Default::default()
        };
        assert!(invalid.validate().is_err());
    }

    #[test]
    fn image_config_apply_to_merge_and_media_sidecar() {
        let img = RgbImage::from_pixel(2, 2, Rgb([1, 2, 3]));
        let mut cfg = ImageConfig {
            prompt: "hello".to_owned(),
            width: Some(512),
            height: Some(512),
            init_image: Some(InputImage::Image(img.clone())),
            ref_images: vec![InputImage::Image(img.clone())],
            sample: SampleParams {
                steps: Some(12),
                ..Default::default()
            },
            preview_interval: Some(4),
            ..Default::default()
        };

        let media = cfg.take_media();
        assert!(cfg.init_image.is_none());
        assert!(cfg.ref_images.is_empty());

        let mut builder = ImageConfigBuilder::default();
        builder.cfg_scale(4.5).steps(8);
        cfg.apply_to(&mut builder);
        let mut built = builder.build().expect("should build");
        assert_eq!(built.prompt, "hello");
        assert_eq!(built.sample.steps, Some(12));
        assert_eq!(built.sample.cfg_scale, Some(4.5));
        assert_eq!(built.preview_interval, Some(4));

        // Unset preview_interval in a default patch must not clobber Some(4).
        let patch = ImageConfig::default();
        built.merge_from(&patch);
        assert_eq!(built.preview_interval, Some(4));

        // Explicit Some(0) must override.
        let explicit_zero = ImageConfig {
            preview_interval: Some(0),
            ..Default::default()
        };
        built.merge_from(&explicit_zero);
        assert_eq!(built.preview_interval, Some(0));

        assert!(
            ImageConfigBuilder::default()
                .prompt("bad")
                .sample(SampleParams {
                    steps: Some(0),
                    ..Default::default()
                })
                .build()
                .is_err()
        );

        built.apply_media(media);
        assert_eq!(built.init_image, Some(InputImage::Image(img.clone())));
        assert_eq!(built.ref_images, vec![InputImage::Image(img)]);
        assert!(built.validate().is_ok());
    }

    #[test]
    fn video_config_validate_and_media_sidecar() {
        let frame = RgbImage::from_pixel(2, 2, Rgb([9, 8, 7]));
        let audio = super::super::types::AudioBuffer {
            sample_rate: 48_000,
            channels: 1,
            samples: vec![0.25],
        };
        let mut cfg = VideoConfig {
            prompt: "clip".to_owned(),
            video_frames: Some(17),
            end_image: Some(InputImage::Image(frame.clone())),
            ref_videos: vec![Video {
                frames: vec![InputImage::Image(frame.clone())],
                fps: 24,
                audio: None,
            }],
            ref_audios: vec![audio.clone()],
            loop_video: Some(LoopConfig {
                enabled: true,
                pad_clips: Some(1),
                views: Some(2),
                rotate: Some(true),
            }),
            preview_interval: Some(2),
            ..Default::default()
        };
        assert!(cfg.validate().is_ok());

        let patch = VideoConfig::default();
        cfg.merge_from(&patch);
        assert_eq!(cfg.preview_interval, Some(2));

        assert!(
            VideoConfigBuilder::default()
                .prompt("bad")
                .sample(SampleParams {
                    steps: Some(0),
                    ..Default::default()
                })
                .build()
                .is_err()
        );

        let media = cfg.take_media();
        assert!(cfg.end_image.is_none());
        assert!(cfg.ref_videos.is_empty());
        assert!(cfg.ref_audios.is_empty());

        cfg.apply_media(media);
        assert_eq!(cfg.end_image, Some(InputImage::Image(frame)));
        assert_eq!(cfg.ref_videos.len(), 1);
        assert_eq!(cfg.ref_audios, vec![audio]);

        cfg.loop_video = Some(LoopConfig {
            enabled: true,
            pad_clips: Some(9),
            views: None,
            rotate: None,
        });
        assert!(cfg.validate().is_err());
    }

    #[test]
    fn model_config_merge_from_layers_fields() {
        let mut base = ModelConfig {
            enable_mmap: Some(true),
            n_threads: Some(8),
            ..Default::default()
        };
        let patch = ModelConfig {
            enable_mmap: Some(false),
            flash_attn: Some(true),
            ..Default::default()
        };
        base.merge_from(&patch);
        assert_eq!(base.enable_mmap, Some(false));
        assert_eq!(base.n_threads, Some(8));
        assert_eq!(base.flash_attn, Some(true));
    }

    #[test]
    fn hires_and_vae_tiling_merge_helpers() {
        use super::super::types::HiresUpscaler;
        let mut hires = HiresConfig {
            upscaler: HiresUpscaler::Lanczos,
            scale: Some(2.0),
            steps: Some(10),
            ..Default::default()
        };
        let hires_patch = HiresConfig {
            upscaler: HiresUpscaler::Nearest,
            steps: Some(15),
            denoising_strength: Some(0.5),
            ..Default::default()
        };
        hires.merge_options_from(&hires_patch);
        assert_eq!(hires.upscaler, HiresUpscaler::Lanczos);
        assert_eq!(hires.scale, Some(2.0));
        assert_eq!(hires.steps, Some(15));
        assert_eq!(hires.denoising_strength, Some(0.5));

        let mut tiling = VaeTilingConfig {
            enabled: false,
            tile_size_w: Some(512),
            ..Default::default()
        };
        let tiling_patch = VaeTilingConfig {
            enabled: true,
            tile_size_h: Some(256),
            ..Default::default()
        };
        tiling.merge_from(&tiling_patch);
        assert!(tiling.enabled);
        assert_eq!(tiling.tile_size_w, Some(512));
        assert_eq!(tiling.tile_size_h, Some(256));
    }
}
