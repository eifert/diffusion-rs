use std::ffi::{CStr, c_void};
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::path::{Path, PathBuf};
use std::ptr::{null, null_mut};
use std::slice;
use std::sync::atomic::{AtomicI32, Ordering};
use std::sync::mpsc::Sender;
use std::sync::{Arc, Mutex};
use std::time::Instant;

use chrono::Local;
use diffusion_rs_sys as sys;
use image::RgbImage;
use little_exif::exif_tag::ExifTag;
use little_exif::metadata::Metadata;

use super::config::{ImageConfig, ModelConfig, VideoConfig, cstring};
use super::native::{
    SdResult, TensorView, cancel_mode_to_sys, file_access_from_sys, result_kind_to_sys,
    status_error,
};
use super::types::{
    DiffusionError, ExtProgress, FileAccess, GenerationCancelMode, ImageOutput, LoadingProgress,
    PreviewMode, Progress, ProgressStageData, ResultKind, SamplingProgress, VideoOutput,
};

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
    fn attach(&self, ctx: *mut sys::sd_ctx_t) {
        *self.ctx.lock().unwrap() = ctx as usize;
    }

    unsafe fn free_attached(&self, ctx: *mut sys::sd_ctx_t) {
        let mut guard = self.ctx.lock().unwrap();
        if *guard == ctx as usize {
            *guard = 0;
        }
        if !ctx.is_null() {
            unsafe { sys::sd_ctx_free(ctx) };
        }
    }

    fn set_mode(&self, mode: GenerationCancelMode) -> bool {
        let guard = self.ctx.lock().unwrap();
        let ctx = *guard as *mut sys::sd_ctx_t;
        if ctx.is_null() {
            return false;
        }
        self.mode.store(mode as i32, Ordering::SeqCst);
        unsafe { sys::sd_cancel_generation(ctx, cancel_mode_to_sys(mode)) };
        true
    }
}

/// Cloneable handle that can cancel an active generation from another thread.
#[derive(Debug, Clone)]
pub struct GenerationCancelHandle {
    state: Arc<GenerationCancelState>,
}

impl GenerationCancelHandle {
    pub fn cancel(&self) -> bool {
        self.set_mode(GenerationCancelMode::All)
    }

    pub fn cancel_new_latents(&self) -> bool {
        self.set_mode(GenerationCancelMode::NewLatents)
    }

    pub fn reset(&self) -> bool {
        self.set_mode(GenerationCancelMode::Reset)
    }

    pub fn set_mode(&self, mode: GenerationCancelMode) -> bool {
        self.state.set_mode(mode)
    }
}

type FileAccessBox = Box<dyn FnMut(&Path, FileAccess) -> bool + Send>;

/// Owning `stable-diffusion.cpp` context (`sd_ctx_t`) for image and video generation.
pub struct DiffusionContext {
    ptr: *mut sys::sd_ctx_t,
    cancel_state: Arc<GenerationCancelState>,
    file_access_cb: Option<*mut FileAccessBox>,
}

unsafe impl Send for DiffusionContext {}

impl std::fmt::Debug for DiffusionContext {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("DiffusionContext")
            .field("ptr", &self.ptr)
            .finish_non_exhaustive()
    }
}

impl Drop for DiffusionContext {
    fn drop(&mut self) {
        unsafe {
            self.cancel_state.free_attached(self.ptr);
            if let Some(cb_ptr) = self.file_access_cb.take() {
                drop(Box::from_raw(cb_ptr));
            }
        }
    }
}

impl DiffusionContext {
    /// Create a new generation context from [`ModelConfig`].
    pub fn new(model: &ModelConfig) -> Result<Self, DiffusionError> {
        let opt = model.to_ctx_opt()?;
        let mut ptr = null_mut();
        let status = unsafe { sys::sd_ctx_create(opt.raw(), &mut ptr) };
        if status != sys::sd_status_t::SD_STATUS_OK || ptr.is_null() {
            return Err(if status == sys::sd_status_t::SD_STATUS_OK {
                DiffusionError::ContextInit
            } else {
                status_error(status, "create context")
            });
        }
        let cancel_state = Arc::new(GenerationCancelState::default());
        cancel_state.attach(ptr);
        Ok(Self {
            ptr,
            cancel_state,
            file_access_cb: None,
        })
    }

    /// Return a cloneable handle to cancel an active generation on this context.
    pub fn cancel_handle(&self) -> GenerationCancelHandle {
        GenerationCancelHandle {
            state: Arc::clone(&self.cancel_state),
        }
    }

    /// Replace the context's model configuration while keeping its execution settings and cache.
    pub fn set_model_options(&mut self, model: &ModelConfig) -> Result<(), DiffusionError> {
        let opt = model.to_ctx_opt()?;
        let status = unsafe { sys::sd_ctx_set_model_options(self.ptr, opt.raw()) };
        if status == sys::sd_status_t::SD_STATUS_OK {
            Ok(())
        } else {
            Err(status_error(status, "set model options"))
        }
    }

    /// Probe a candidate model configuration for `kind` before replacing the current configuration.
    pub fn set_model_options_for_generation(
        &mut self,
        model: &ModelConfig,
        kind: ResultKind,
    ) -> Result<(), DiffusionError> {
        let opt = model.to_ctx_opt()?;
        let status = unsafe {
            sys::sd_ctx_set_model_options_for_generation(
                self.ptr,
                opt.raw(),
                result_kind_to_sys(kind),
            )
        };
        if status == sys::sd_status_t::SD_STATUS_OK {
            Ok(())
        } else {
            Err(status_error(status, "set model options for generation"))
        }
    }

    /// Return whether the configured model supports image generation.
    pub fn supports_image_generation(&self) -> bool {
        unsafe { sys::sd_ctx_supports_image_generation(self.ptr) }
    }

    /// Return whether the configured model supports video generation.
    pub fn supports_video_generation(&self) -> bool {
        unsafe { sys::sd_ctx_supports_video_generation(self.ptr) }
    }

    /// Probe model metadata lazily and return the model version name.
    pub fn model_version_name(&self) -> String {
        let ptr = unsafe { sys::sd_get_model_version_name(self.ptr) };
        if ptr.is_null() {
            "Unknown".to_owned()
        } else {
            unsafe { CStr::from_ptr(ptr) }
                .to_string_lossy()
                .into_owned()
        }
    }

    /// Return the aligned frame count a video request for `frames` produces (`0` on error).
    pub fn video_frame_count(
        &mut self,
        model_override: Option<&ModelConfig>,
        frames: i32,
    ) -> Result<i32, DiffusionError> {
        let opt = match model_override {
            Some(cfg) => Some(cfg.to_ctx_opt()?),
            None => None,
        };
        let opt_ptr = opt.as_ref().map_or(null(), |o| o.raw());
        Ok(unsafe { sys::sd_ctx_get_video_frame_count(self.ptr, opt_ptr, frames) })
    }

    /// Load the configured generation components into the cache without running inference.
    ///
    /// Weight placement follows `eager_load` and the memory budgets.
    /// Returns an invalid-argument error for a `run_once` context.
    pub fn preload_models(&mut self) -> Result<(), DiffusionError> {
        let status = unsafe { sys::sd_ctx_preload_models(self.ptr) };
        if status == sys::sd_status_t::SD_STATUS_OK {
            Ok(())
        } else {
            Err(status_error(status, "preload models"))
        }
    }

    /// Unload cached model components and clear idle backend buffer caches.
    pub fn unload_models(&mut self) -> Result<(), DiffusionError> {
        let dgl_ctx = unsafe { sys::sd_ctx_get_dgl_ctx(self.ptr) };
        if dgl_ctx.is_null() {
            return Ok(());
        }
        let status = unsafe { sys::sd_dgl_ctx_unload_models(dgl_ctx) };
        if status == sys::sd_status_t::SD_STATUS_OK {
            Ok(())
        } else {
            Err(status_error(status, "unload models"))
        }
    }

    /// Register a file-access policy callback for generation, probing, and borrowed DGL scripts.
    pub fn set_file_access_callback<F>(&mut self, callback: F) -> Result<(), DiffusionError>
    where
        F: FnMut(&Path, FileAccess) -> bool + Send + 'static,
    {
        unsafe extern "C" fn trampoline(
            path: *const std::ffi::c_char,
            access: sys::sd_dgl_file_access_t,
            userdata: *mut c_void,
        ) -> bool {
            if userdata.is_null() || path.is_null() {
                return false;
            }
            let Some(access) = file_access_from_sys(access) else {
                return false;
            };
            let cb = unsafe { &mut *(userdata as *mut FileAccessBox) };
            let path_str = unsafe { CStr::from_ptr(path) }.to_string_lossy();
            catch_unwind(AssertUnwindSafe(|| cb(Path::new(path_str.as_ref()), access)))
                .unwrap_or(false)
        }

        let boxed: Box<FileAccessBox> = Box::new(Box::new(callback));
        let raw = Box::into_raw(boxed);
        let status = unsafe {
            sys::sd_ctx_set_file_access_callback(self.ptr, Some(trampoline), raw.cast())
        };
        if status == sys::sd_status_t::SD_STATUS_OK {
            if let Some(prev) = self.file_access_cb.replace(raw) {
                unsafe { drop(Box::from_raw(prev)) };
            }
            Ok(())
        } else {
            unsafe { drop(Box::from_raw(raw)) };
            Err(status_error(status, "set file access callback"))
        }
    }

    /// Clear any registered file-access callback.
    pub fn clear_file_access_callback(&mut self) -> Result<(), DiffusionError> {
        let status = unsafe { sys::sd_ctx_set_file_access_callback(self.ptr, None, null_mut()) };
        if status == sys::sd_status_t::SD_STATUS_OK {
            if let Some(prev) = self.file_access_cb.take() {
                unsafe { drop(Box::from_raw(prev)) };
            }
            Ok(())
        } else {
            Err(status_error(status, "clear file access callback"))
        }
    }

    /// Generate images from [`ImageConfig`].
    pub fn generate_image(&mut self, config: &ImageConfig) -> Result<ImageOutput, DiffusionError> {
        self.generate_image_inner(config, None, None)
    }

    /// Generate images while streaming [`Progress`] events.
    pub fn generate_image_with_progress(
        &mut self,
        config: &ImageConfig,
        sender: Sender<Progress>,
    ) -> Result<ImageOutput, DiffusionError> {
        self.generate_image_inner(config, Some(sender), None)
    }

    /// Generate images while streaming [`ExtProgress`] events (including previews and final images).
    pub fn generate_image_with_ext_progress(
        &mut self,
        config: &ImageConfig,
        sender: Sender<ExtProgress>,
    ) -> Result<ImageOutput, DiffusionError> {
        self.generate_image_inner(config, None, Some(sender))
    }

    /// Generate a video from [`VideoConfig`].
    pub fn generate_video(&mut self, config: &VideoConfig) -> Result<VideoOutput, DiffusionError> {
        self.generate_video_inner(config, None, None)
    }

    /// Generate a video while streaming [`Progress`] events.
    pub fn generate_video_with_progress(
        &mut self,
        config: &VideoConfig,
        sender: Sender<Progress>,
    ) -> Result<VideoOutput, DiffusionError> {
        self.generate_video_inner(config, Some(sender), None)
    }

    /// Generate a video while streaming [`ExtProgress`] events.
    pub fn generate_video_with_ext_progress(
        &mut self,
        config: &VideoConfig,
        sender: Sender<ExtProgress>,
    ) -> Result<VideoOutput, DiffusionError> {
        self.generate_video_inner(config, None, Some(sender))
    }

    fn generate_image_inner(
        &mut self,
        config: &ImageConfig,
        sender: Option<Sender<Progress>>,
        ext_sender: Option<Sender<ExtProgress>>,
    ) -> Result<ImageOutput, DiffusionError> {
        self.cancel_state.set_mode(GenerationCancelMode::Reset);
        let built = config.to_image_opt()?;

        let mut _cb_guard = ProgressCallbackGuard::attach(
            self.ptr,
            sender,
            ext_sender.clone(),
            config.preview_mode.unwrap_or(PreviewMode::None),
            config.preview_interval.unwrap_or(0),
            config.preview_denoised,
            config.preview_noisy,
            config.console_progress,
            config.preview_output.as_deref(),
            false,
        )?;

        let mut result_ptr = null_mut();
        let status =
            unsafe { sys::sd_generate_image(self.ptr, built.opt.raw(), &mut result_ptr) };
        let result = SdResult::from_raw(result_ptr);
        if status != sys::sd_status_t::SD_STATUS_OK {
            return Err(status_error(status, "generate image"));
        }
        let result = result.ok_or(DiffusionError::Forward)?;
        let count = result.image_count();
        let mut images = Vec::with_capacity(count);
        let mut generation_info = Vec::with_capacity(count);
        for index in 0..count {
            let Some(rgb) = result.image(index).and_then(|v| v.into_rgb()) else {
                continue;
            };
            if let Some(ext) = &ext_sender {
                let _ = ext.send(ExtProgress::FinalImage(rgb.clone()));
            }
            images.push(rgb);
            generation_info.push(result.generation_info(index).unwrap_or_default());
        }
        Ok(ImageOutput {
            images,
            generation_info,
        })
    }

    fn generate_video_inner(
        &mut self,
        config: &VideoConfig,
        sender: Option<Sender<Progress>>,
        ext_sender: Option<Sender<ExtProgress>>,
    ) -> Result<VideoOutput, DiffusionError> {
        self.cancel_state.set_mode(GenerationCancelMode::Reset);
        let built = config.to_video_opt()?;

        let mut _cb_guard = ProgressCallbackGuard::attach(
            self.ptr,
            sender,
            ext_sender.clone(),
            config.preview_mode.unwrap_or(PreviewMode::None),
            config.preview_interval.unwrap_or(0),
            config.preview_denoised,
            config.preview_noisy,
            config.console_progress,
            None,
            true,
        )?;

        let mut result_ptr = null_mut();
        let status =
            unsafe { sys::sd_generate_video(self.ptr, built.opt.raw(), &mut result_ptr) };
        let result = SdResult::from_raw(result_ptr);
        if status != sys::sd_status_t::SD_STATUS_OK {
            return Err(status_error(status, "generate video"));
        }
        let result = result.ok_or(DiffusionError::Forward)?;
        let count = result.image_count();
        let frames: Vec<RgbImage> = (0..count)
            .filter_map(|index| result.image(index).and_then(|v| v.into_rgb()))
            .collect();
        let audio = result.audio();
        let fps = result.fps();
        let generation_info = result.generation_info(0);

        if let Some(ext) = &ext_sender {
            let msg = match audio.clone() {
                Some(audio) => ExtProgress::FinalFramesWithAudio(frames.clone(), audio),
                None => ExtProgress::FinalFrames(frames.clone()),
            };
            let _ = ext.send(msg);
        }

        Ok(VideoOutput {
            frames,
            fps,
            audio,
            generation_info,
        })
    }
}

/// Save generated images to `path` (a file path for 1 image, or a directory for batches).
pub fn save_images(output: &ImageOutput, path: &Path) -> Result<Vec<PathBuf>, DiffusionError> {
    let files = output_files(path, output.images.len());
    let mut saved = Vec::with_capacity(output.images.len());
    for (index, img) in output.images.iter().enumerate() {
        let Some(out_path) = files.get(index) else {
            break;
        };
        let info = output
            .generation_info
            .get(index)
            .map(String::as_str)
            .unwrap_or("");
        save_img(img, out_path, info)?;
        saved.push(out_path.clone());
    }
    Ok(saved)
}

/// One-shot convenience helper: create a [`DiffusionContext`], generate images, and save if `config.output` is set.
pub fn gen_img(config: &ImageConfig, model: &ModelConfig) -> Result<ImageOutput, DiffusionError> {
    let mut ctx = DiffusionContext::new(model)?;
    let out = ctx.generate_image(config)?;
    if let Some(path) = &config.output {
        save_images(&out, path)?;
    }
    Ok(out)
}

fn output_files(path: &Path, count: usize) -> Vec<PathBuf> {
    let batch = count > 1;
    let is_dir = path.is_dir();
    let base = if is_dir {
        path.join(format!("output_{}", Local::now().format("%Y-%m-%d_%H-%M-%S")))
    } else {
        path.to_path_buf()
    };
    if !batch {
        return vec![if is_dir { base.with_extension("png") } else { base }];
    }
    let dir = base.parent().unwrap_or_else(|| Path::new("."));
    let stem = base
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or("output");
    let ext = base.extension().and_then(|s| s.to_str()).unwrap_or("png");
    (0..count)
        .map(|i| dir.join(format!("{stem}_{i}.{ext}")))
        .collect()
}

fn save_img(img: &RgbImage, path: &Path, info: &str) -> Result<(), DiffusionError> {
    img.save(path)?;
    if !info.is_empty() {
        let mut metadata = Metadata::new();
        metadata.set_tag(ExifTag::ImageDescription(info.to_owned()));
        metadata.write_to_file(path)?;
    }
    Ok(())
}

// --- Progress & Preview Callback Bridge ---

struct ProgressCallbackState {
    sender: Option<Sender<Progress>>,
    ext_sender: Option<Sender<ExtProgress>>,
    last_time: Instant,
    preview_output: Option<PathBuf>,
    video_preview: bool,
}

struct ProgressCallbackGuard {
    ctx: *mut sys::sd_ctx_t,
    state_ptr: Option<*mut ProgressCallbackState>,
}

impl ProgressCallbackGuard {
    #[allow(clippy::too_many_arguments)]
    fn attach(
        ctx: *mut sys::sd_ctx_t,
        sender: Option<Sender<Progress>>,
        ext_sender: Option<Sender<ExtProgress>>,
        preview_mode: PreviewMode,
        preview_interval: i32,
        preview_denoised: Option<bool>,
        preview_noisy: bool,
        console_progress: Option<bool>,
        preview_output: Option<&Path>,
        video_preview: bool,
    ) -> Result<Self, DiffusionError> {
        let wants_preview = preview_mode != PreviewMode::None;
        if sender.is_none() && ext_sender.is_none() && !wants_preview && console_progress.is_none() {
            return Ok(Self {
                ctx,
                state_ptr: None,
            });
        }

        let mode_c = cstring(preview_mode.as_wire_name())?;
        let denoised = preview_denoised.unwrap_or(!preview_noisy);
        let console = console_progress.unwrap_or(sender.is_none() && ext_sender.is_none());

        let options = sys::sd_progress_options_t {
            console_progress: console,
            preview: sys::sd_preview_options_t {
                mode: mode_c.as_ptr(),
                interval: preview_interval,
                denoised,
                noisy: preview_noisy,
            },
        };

        let state = Box::new(ProgressCallbackState {
            sender,
            ext_sender,
            last_time: Instant::now(),
            preview_output: preview_output.map(Path::to_path_buf),
            video_preview,
        });
        let state_ptr = Box::into_raw(state);

        let status = unsafe {
            sys::sd_ctx_set_progress_callback(
                ctx,
                Some(generation_progress_cb),
                state_ptr.cast(),
                &options,
            )
        };
        if status != sys::sd_status_t::SD_STATUS_OK {
            unsafe { drop(Box::from_raw(state_ptr)) };
            return Err(status_error(status, "register progress callback"));
        }

        Ok(Self {
            ctx,
            state_ptr: Some(state_ptr),
        })
    }
}

impl Drop for ProgressCallbackGuard {
    fn drop(&mut self) {
        if let Some(state_ptr) = self.state_ptr.take() {
            unsafe {
                sys::sd_ctx_set_progress_callback(self.ctx, None, null_mut(), null());
                drop(Box::from_raw(state_ptr));
            }
        }
    }
}

unsafe fn decode_frames(frames: &sys::sd_progress_frames_t) -> Vec<RgbImage> {
    if frames.frame_count <= 0 || frames.frames.is_null() {
        return Vec::new();
    }
    let slice = unsafe { slice::from_raw_parts(frames.frames, frames.frame_count as usize) };
    slice
        .iter()
        .filter_map(|&ptr| TensorView::from_ptr(ptr).and_then(|v| v.into_rgb()))
        .collect()
}

pub(super) unsafe fn decode_progress_event(
    raw: &sys::sd_generation_progress_t,
    last_time: &mut Instant,
) -> (Progress, Option<Vec<RgbImage>>) {
    let cstr = |p: *const std::ffi::c_char| -> String {
        if p.is_null() {
            String::new()
        } else {
            unsafe { CStr::from_ptr(p) }.to_string_lossy().into_owned()
        }
    };

    let stage = cstr(raw.stage);
    let detail = cstr(raw.detail);
    let unit = cstr(raw.unit);
    let total = (raw.total > 0).then_some(raw.total);

    let now = Instant::now();
    let fallback_time = (now - *last_time).as_secs_f32();
    *last_time = now;

    let mut preview_frames = None;
    let (time, stage_data) = if stage == "sampling" && !raw.stage_data.is_null() {
        let sp = unsafe { &*(raw.stage_data as *const sys::sd_sampling_progress_t) };
        let denoised = unsafe { decode_frames(&sp.denoised) };
        let noisy = unsafe { decode_frames(&sp.noisy) };

        let frames = if !denoised.is_empty() {
            denoised.clone()
        } else {
            noisy.clone()
        };
        if !frames.is_empty() {
            preview_frames = Some(frames);
        }

        (
            sp.step_seconds,
            Some(ProgressStageData::Sampling(SamplingProgress {
                sample_pass: sp.sample_pass,
                step_seconds: sp.step_seconds,
                denoised,
                noisy,
            })),
        )
    } else if stage == "loading" && !raw.stage_data.is_null() {
        let lp = unsafe { &*(raw.stage_data as *const sys::sd_loading_progress_t) };
        (
            lp.elapsed_seconds,
            Some(ProgressStageData::Loading(LoadingProgress {
                bytes_processed: lp.bytes_processed,
                elapsed_seconds: lp.elapsed_seconds,
            })),
        )
    } else {
        (fallback_time, None)
    };

    (
        Progress {
            stage,
            detail,
            unit,
            completed: raw.completed,
            total,
            time,
            stage_data,
        },
        preview_frames,
    )
}

unsafe extern "C" fn generation_progress_cb(
    raw: *const sys::sd_generation_progress_t,
    data: *mut c_void,
) {
    if raw.is_null() || data.is_null() {
        return;
    }
    let state = unsafe { &mut *(data as *mut ProgressCallbackState) };
    let ev = unsafe { &*raw };

    let (progress, preview_frames) = unsafe { decode_progress_event(ev, &mut state.last_time) };

    if let Some(frames) = &preview_frames {
        if let Some(out) = &state.preview_output
            && let Some(first) = frames.first()
        {
            let _ = first.save(out);
        }
        if let Some(ext) = &state.ext_sender {
            if state.video_preview {
                let _ = ext.send(ExtProgress::PreviewFrames(frames.clone()));
            } else if let Some(first) = frames.first() {
                let _ = ext.send(ExtProgress::Preview(first.clone()));
            }
        }
    }

    if let Some(sender) = &state.sender {
        let _ = sender.send(progress.clone());
    }
    if let Some(ext) = &state.ext_sender {
        let _ = ext.send(ExtProgress::Progress(progress));
    }
}
