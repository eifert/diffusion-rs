# Migration Guide: `diffusion-rs`

## `0.2.0` -> `0.3.0`

`0.3.0` removes all remaining `diffusion_rs_sys` C FFI types from the public `diffusion_rs::api` surface.

### Summary of Breaking Changes

| 0.2.0 | 0.3.0 | Notes |
| --- | --- | --- |
| `WeightType` (`sd_type_t` re-export, `WeightType::SD_TYPE_*`) | Pure Rust `WeightType` (`wire_enum!`) | Variants match `preset::WeightType` (`F32`, `F16`, `Q4_0`, `Q2_K`, `IQ4_NL`, `BF16`, `MXFP4`, `F8_E4M3`, etc.). `SD_TYPE_COUNT` removed; adds `ALL`, `NAMES`, `as_wire_name`, `from_wire_name`, `Display`, `FromStr`, `Serialize`, `Deserialize`. |
| `FileAccess` (`sd_dgl_file_access_t` re-export) | Pure Rust `FileAccess` (`#[repr(i32)]`, `#[non_exhaustive]`) | Variants: `Read`, `ReadModel`, `Write`. Unknown C values fail closed (`false`) in the callback trampoline. |
| `LogLevel` (`sd_log_level_t` re-export) | Pure Rust `LogLevel` (`#[repr(i32)]`, `#[non_exhaustive]`, `PartialOrd`, `Ord`) | Variants: `Debug`, `Verbose`, `Info`, `Warn`, `Error`. Unknown C values map to `LogLevel::Info`. |
| `ResultKind` (`sd_result_kind_t` re-export) | Pure Rust `ResultKind` (`#[repr(i32)]`, `#[non_exhaustive]`) | Variants: `Invalid`, `Image`, `Video`. |
| `DiffusionError::Native { status: sys::sd_status_t, .. }` | `DiffusionError::Native { status: NativeStatus, .. }` | Pure Rust `#[non_exhaustive]` `NativeStatus` (`Ok`, `InvalidArgument`, `UnknownKey`, `TypeMismatch`, `OutOfRange`, `Unsupported`, `OutOfMemory`, `LoadFailed`, `GenerationFailed`, `Busy`, `Cancelled`, `Unknown(i32)`). Re-exported from `diffusion_rs::api`. |
| `impl From<GenerationCancelMode> for sys::sd_cancel_mode_t` | Removed | Conversion is now internal to `src/api/native.rs`. |
| `ImageConfig::preview_interval: i32` / `VideoConfig::preview_interval: i32` | `Option<i32>` | `None` defers to `stable-diffusion.cpp`'s default (`0`: first pass's final step); prevents partial patches from clobbering `preview_interval`. |

`weight_type_name`, `weight_type_names`, and `weight_type_from_name` retain their signatures and now delegate directly to the pure Rust `WeightType` methods.

### Before & After

**0.2.0**
```rust
use diffusion_rs::api::{DiffusionError, FileAccess, LogLevel, ModelConfigBuilder, ResultKind, WeightType};

let model = ModelConfigBuilder::default()
    .model("model.gguf")
    .weight_type(WeightType::SD_TYPE_Q4_0)
    .build()?;
```

**0.3.0**
```rust
use diffusion_rs::api::{
    DiffusionError, FileAccess, LogLevel, ModelConfigBuilder, NativeStatus, ResultKind, WeightType,
};

let model = ModelConfigBuilder::default()
    .model("model.gguf")
    .weight_type(WeightType::Q4_0)
    .build()?;
```

---

## `0.1.x` -> `0.2.0`

`diffusion-rs` `0.2.0` is a clean-break release aligned with `stable-diffusion.cpp`'s opaque key/value C API (`sd_opt_t`, `sd_tensor_t`, `sd_result_t`, `sd_upscaler_t`, and `sd_dgl_ctx_t`).

---

## 1. Quick Overview of What Changed

1. **`ModelConfig` is now pure data**, and `DiffusionContext` owns the live `sd_ctx_t` handle.
2. **`Config` is renamed to `ImageConfig`** (`ConfigBuilder` -> `ImageConfigBuilder`).
3. **Unset (`None`) fields defer to `stable-diffusion.cpp` defaults** instead of unconditionally sending hardcoded Rust defaults (`steps = 20`, `cfg_scale = 7.0`, `eta = 0.0`, `n_threads`, etc.).
4. **`params` module removed**: `ModelConfig`, `ImageConfig`, `VideoConfig`, `UpscalerConfig`, `SampleParams`, etc. derive `Serialize` and `Deserialize` directly.
5. **Pure Rust enums**: `SampleMethod`, `Scheduler`, `Prediction`, `RngFunction`, `LoraApplyMode`, `PreviewMode`, `VaeFormat`, `ControlType`, and `HiresUpscaler` replace the old C-style `*_COUNT` / `SCREAMING_SNAKE_CASE` variants.
6. **Per-generation options moved to `ImageConfig` / `VideoConfig`**: `loras`, `vae_tiling`, `hires`, `flow_shift`, `circular_x`, `circular_y`, and `sample.extra_args`.
7. **Standalone `Upscaler`** replaces `ModelConfig::upscale_model` / `upscale()`.
8. **DGL-only features removed from standard configs** (PhotoMaker, PuLID, SLG, `timestep_shift`, `image_preprocess` / `canny`) and replaced by a first-class **`DglContext`** API.

---

## 2. Before & After Examples

### Image Generation

**0.1.x**
```rust
use diffusion_rs::api::{ConfigBuilder, ModelConfigBuilder, SampleMethod, gen_img};

let mut model = ModelConfigBuilder::default()
    .model("model.safetensors")
    .offload_params_to_cpu(true)
    .flash_attention(true)
    .vae_tiling(true)
    .build()?;

let config = ConfigBuilder::default()
    .prompt("a lovely cat")
    .sampling_method(SampleMethod::EULER_SAMPLE_METHOD)
    .steps(20)
    .output("out.png")
    .build()?;

gen_img(&config, &mut model)?;
```

**0.2.0**
```rust
use diffusion_rs::api::{
    DiffusionContext, ImageConfigBuilder, ModelConfigBuilder, SampleMethod,
    VaeTilingConfigBuilder, gen_img, save_images,
};

let model = ModelConfigBuilder::default()
    .model("model.safetensors")
    .params_backend("*=cpu")
    .flash_attn(true)
    .build()?;

let config = ImageConfigBuilder::default()
    .prompt("a lovely cat")
    .sampling_method(SampleMethod::Euler)
    .steps(20)
    .vae_tiling(VaeTilingConfigBuilder::default().enabled(true).build()?)
    .output("out.png")
    .build()?;

// One-shot helper (creates context, generates, and saves if `output` is set):
let output = gen_img(&config, &model)?;

// Or reuse a persistent context across multiple requests:
let mut ctx = DiffusionContext::new(&model)?;
let output = ctx.generate_image(&config)?;
save_images(&output, std::path::Path::new("out.png"))?;
```

### Video Generation

**0.1.x**
```rust
let config = VideoConfigBuilder::default()
    .prompt("a cat running")
    .video_frames(9)
    .high_noise_steps(4)
    .build()?;
let (frames, fps, audio) = gen_video(&config, &mut model)?;
```

**0.2.0**
```rust
let config = VideoConfigBuilder::default()
    .prompt("a cat running")
    .video_frames(9)
    .high_noise_steps(4)
    .build()?;
let mut ctx = DiffusionContext::new(&model)?;
let video = ctx.generate_video(&config)?;
// video.frames, video.fps, video.audio, video.generation_info
```

### Standalone Upscaling

**0.1.x**
```rust
model.upscale_model("esrgan.pth").upscale_repeats(2);
let upscaled = upscale(&img, &mut model)?;
```

**0.2.0**
```rust
use diffusion_rs::api::{Upscaler, UpscalerConfigBuilder};

let cfg = UpscalerConfigBuilder::default()
    .model("esrgan.pth")
    .build()?;
let mut upscaler = Upscaler::new(&cfg)?;
let upscaled = upscaler.upscale_repeated(&img, 2)?;
```

### JSON / Serde Configs (replacing `diffusion_rs::params`)

**0.1.x**
```rust
let img_json: diffusion_rs::params::ImageParams = serde_json::from_str(s)?;
let config = diffusion_rs::api::Config::try_from(img_json)?;
```

**0.2.0**
```rust
let config: diffusion_rs::api::ImageConfig = serde_json::from_str(s)?;
```

### DGL Workflows (replacing removed DGL-only options)

```rust
use diffusion_rs::api::{DglContext, DglInput, dgl_check};

dgl_check(script, true)?;
let mut dgl = DglContext::new()?;
let result = dgl.run(script, &[DglInput::image("input", img)])?;
```

---

## 3. Type & Method Mapping

### Core Types

| 0.1.x | 0.2.0 | Notes |
| --- | --- | --- |
| `Config` / `ConfigBuilder` | `ImageConfig` / `ImageConfigBuilder` | Pure data, `Serialize`/`Deserialize` |
| `ModelConfig` (owned `sd_ctx_t`) | `ModelConfig` (data) + `DiffusionContext` (live handle) | `ModelConfig` is now `Clone`, `PartialEq`, `Serialize`/`Deserialize` |
| `PreviewType` | `PreviewMode` | `PreviewMode::{None, Proj, Tae, Vae}` |
| `Upscaler` (enum) | `HiresUpscaler` (enum) + `Upscaler` (struct) | `HiresUpscaler::Model(PathBuf)` carries the model path |
| `HiresParams` | `HiresConfig` | Attached to `ImageConfig::hires` / `VideoConfig::hires` |
| `LoraSpec` + `lora_models(dir, specs)` | `Lora { path, multiplier, is_high_noise }` | Attached to `ImageConfig::loras` / `VideoConfig::loras` |
| `params::{ModelParams, ImageParams, VideoParams, SampleParamsJson}` | Removed | Deserialize `ModelConfig`, `ImageConfig`, `VideoConfig`, `SampleParams` directly |
| `gen_img(&config, &mut model)` | `gen_img(&config, &model)` or `DiffusionContext::generate_image` | Returns `Result<ImageOutput, DiffusionError>` |
| `gen_video(&config, &mut model)` | `DiffusionContext::generate_video` | Returns `Result<VideoOutput, DiffusionError>` |
| `upscale(&img, &mut model)` | `Upscaler::upscale` / `upscale_repeated` | Standalone struct |
| `ModelConfig::unload_models()` | `DiffusionContext::unload_models()` | On `DiffusionContext` |
| `ModelConfig::cancel_handle()` | `DiffusionContext::cancel_handle()` | On `DiffusionContext` |

### Enums (No More `*_COUNT` Sentinels)

All option enums now use idiomatic PascalCase variants and are wrapped in `Option<T>` on configs (`None` = auto/unset):

- `SampleMethod`: `Euler`, `EulerA`, `Heun`, `Dpm2`, `Dpmpp2sA`, `Dpmpp2m`, `Dpmpp2mv2`, `Ipndm`, `IpndmV`, `Lcm`, `DdimTrailing`, `Tcd`, `ResMultistep`, `Res2s`, `ErSde`, `EulerCfgPp`, `EulerACfgPp`, `EulerGe`, `Dpmpp2mSde`, `Dpmpp2mSdeBt`, `Lms`
- `Scheduler`: `Discrete`, `Karras`, `Exponential`, `Ays`, `Gits`, `SgmUniform`, `Simple`, `Smoothstep`, `KlOptimal`, `Lcm`, `BongTangent`, `Ltx2`, `LogitNormal`, `Flux2`, `Flux`, `Beta`, `LladaImage`
- `Prediction`: `Eps`, `V`, `EdmV`, `Flow`, `FluxFlow`, `SefiFlow`, `Minit2iFlow`, `SensenovaU1Flow`, `Flux3Flow`, `H3AvFlow`, `MingImageFlow`
- `RngFunction`: `StdDefault`, `Cuda`, `Cpu`
- `LoraApplyMode`: `Auto`, `Merge`, `Forward`
- `VaeFormat`: `Auto`, `Flux`, `Sd3`, `Flux2`, `Wan`
- `ControlType`: `None`, `Openpose`, `Depth`, `Scribble`, `Canny`, `Normal`, `Segment`, `Tile`, `Repaint`

### Relocated & Renamed Fields

| 0.1.x location | 0.2.0 location |
| --- | --- |
| `ModelConfig::vae_tiling*` | `ImageConfig::vae_tiling` / `VideoConfig::vae_tiling` (`VaeTilingConfig`) |
| `ModelConfig::hires_params` | `ImageConfig::hires` / `VideoConfig::hires` (`HiresConfig`) |
| `ModelConfig::lora_models` | `ImageConfig::loras` / `VideoConfig::loras` (`Vec<Lora>`) |
| `ModelConfig::flow_shift` | `ImageConfig::sample.flow_shift` / `VideoConfig::sample.flow_shift` |
| `ModelConfig::extra_sample_params` | `ImageConfig::sample.extra_args` / `VideoConfig::sample.extra_args` |
| `ModelConfig::scheduler` | `ImageConfig::sample.scheduler` / `VideoConfig::sample.scheduler` |
| `ModelConfig::circular*` | `ImageConfig::circular_x` / `circular_y` (and `VideoConfig`) |
| `ModelConfig::flash_attention` / `diffusion_flash_attention` | `ModelConfig::flash_attn` / `diffusion_flash_attn` |
| `ModelConfig::taesd_preview_only` | `ModelConfig::tae_preview_only` |
| `ModelConfig::max_vram(f32)` + `max_vram_spec(String)` | `ModelConfig::max_vram(String)` (or `ModelConfigBuilder::max_vram_gb(f32)`) |
| `Config::init_img` / `mask_img` | `ImageConfig::init_image` / `mask_image` |
| `VideoConfig::init_img` / `end_img` | `VideoConfig::init_image` / `end_image` |
| `VideoConfig::high_noise_sample_params` | `VideoConfig::high_noise_steps: Option<i32>` |
| `ConfigBuilder::*caching*` | `ImageConfigBuilder::cache(CacheConfig::...)` (same on `VideoConfigBuilder`) |

### Removed Legacy Shims -> Direct Replacements

| Removed 0.1.x shim | 0.2.0 replacement |
| --- | --- |
| `offload_params_to_cpu(true)` | `ModelConfigBuilder::params_backend("*=cpu")` |
| `clip_on_cpu(true)` | `ModelConfigBuilder::backend("te=cpu")` |
| `vae_on_cpu(true)` | `ModelConfigBuilder::backend("vae=cpu")` |
| `control_net_cpu(true)` | `ModelConfigBuilder::backend("controlnet=cpu")` |
| `stream_layers(false)` | `ModelConfigBuilder::disable_prefetch(true)` |
| `chroma_disable_dit_mask` / `chroma_enable_t5_mask` / `chroma_t5_mask_pad` / `use_qwen_image_zero_cond_true` | `ModelConfigBuilder::model_args(...)` |

### Removed DGL-Only Fields

`stable-diffusion.cpp` now rejects these keys outside explicit DGL scripts, so they have been removed from the standard option structs:

- PhotoMaker (`ModelConfig::photo_maker`, `Config::pm_style_strength`, `pm_id_images_dir`, `pm_id_embed_path`)
- PuLID (`ModelConfig::pulid_weights`, `Config::pulid_id_embedding`, `pulid_id_weight`)
- SLG (`SampleParams::slg_scale`, `skip_layer`, `skip_layer_start`, `skip_layer_end`)
- `ModelConfig::timestep_shift`
- `Config::canny`, `Config::image_preprocess`, `VideoConfig::image_preprocess`

Use [`DglContext`](src/api/dgl.rs) for these workflows.

---

## 4. New Capabilities in `0.2.0`

- **Model / Context options**: `max_ram`, `run_once`, `batched_cfg`, `conditioning_cache_size`, `disable_segmented_compute`, `attn_type`, `flash_attn_mode`, `sage_attn`, `attn_scale`, `linear_type`, `linear_scale`, `conv_direct_mode`, `audio_encoder`.
- **Generation options**: `ImageConfig::control_type`.
- **Context hot-swap & queries**: `DiffusionContext::set_model_options`, `set_model_options_for_generation`, `model_version_name`, `video_frame_count`, `set_file_access_callback`.
- **Upscaler probing**: `Upscaler::scale`, `Upscaler::probe_scale`.
- **DGL execution**: `DglContext`, `dgl_check`, `dgl_check_inputs`, `dgl_builtin_catalog`.
- **System, device, and metadata utilities**: `list_devices`, `device_memory`, `add_rpc_servers`, `num_physical_cores`, `system_info`, `sd_commit`, `sd_version`, `get_generation_metadata`, `read_media_metadata`, `decode_video`.
