//! Private RAII wrappers around the opaque stable-diffusion.cpp C API.
//!
//! Every setter is checked and converted into a [`DiffusionError`] on failure,
//! so callers can never silently drop a setting.

use std::ffi::CStr;
use std::ffi::CString;
use std::slice;

use diffusion_rs_sys as sys;
use image::GrayImage;
use image::ImageBuffer;
use image::RgbImage;

use super::AudioBuffer;
use super::DiffusionError;
use super::FileAccess;
use super::GenerationCancelMode;
use super::LogLevel;
use super::NativeStatus;
use super::ResultKind;

pub(super) fn file_access_from_sys(access: sys::sd_dgl_file_access_t) -> Option<FileAccess> {
    match access {
        sys::sd_dgl_file_access_t::SD_DGL_FILE_READ => Some(FileAccess::Read),
        sys::sd_dgl_file_access_t::SD_DGL_FILE_READ_MODEL => Some(FileAccess::ReadModel),
        sys::sd_dgl_file_access_t::SD_DGL_FILE_WRITE => Some(FileAccess::Write),
        _ => None,
    }
}

pub(super) fn log_level_from_sys(level: sys::sd_log_level_t) -> LogLevel {
    match level {
        sys::sd_log_level_t::SD_LOG_DEBUG => LogLevel::Debug,
        sys::sd_log_level_t::SD_LOG_VERBOSE => LogLevel::Verbose,
        sys::sd_log_level_t::SD_LOG_INFO => LogLevel::Info,
        sys::sd_log_level_t::SD_LOG_WARN => LogLevel::Warn,
        sys::sd_log_level_t::SD_LOG_ERROR => LogLevel::Error,
        _ => LogLevel::Info,
    }
}

pub(super) fn result_kind_to_sys(kind: ResultKind) -> sys::sd_result_kind_t {
    match kind {
        ResultKind::Invalid => sys::sd_result_kind_t::SD_RESULT_INVALID,
        ResultKind::Image => sys::sd_result_kind_t::SD_RESULT_IMAGE,
        ResultKind::Video => sys::sd_result_kind_t::SD_RESULT_VIDEO,
    }
}

pub(super) fn cancel_mode_to_sys(mode: GenerationCancelMode) -> sys::sd_cancel_mode_t {
    match mode {
        GenerationCancelMode::All => sys::sd_cancel_mode_t::SD_CANCEL_ALL,
        GenerationCancelMode::NewLatents => sys::sd_cancel_mode_t::SD_CANCEL_NEW_LATENTS,
        GenerationCancelMode::Reset => sys::sd_cancel_mode_t::SD_CANCEL_RESET,
    }
}

pub(super) fn status_from_sys(status: sys::sd_status_t) -> NativeStatus {
    match status {
        sys::sd_status_t::SD_STATUS_OK => NativeStatus::Ok,
        sys::sd_status_t::SD_STATUS_INVALID_ARGUMENT => NativeStatus::InvalidArgument,
        sys::sd_status_t::SD_STATUS_UNKNOWN_KEY => NativeStatus::UnknownKey,
        sys::sd_status_t::SD_STATUS_TYPE_MISMATCH => NativeStatus::TypeMismatch,
        sys::sd_status_t::SD_STATUS_OUT_OF_RANGE => NativeStatus::OutOfRange,
        sys::sd_status_t::SD_STATUS_UNSUPPORTED => NativeStatus::Unsupported,
        sys::sd_status_t::SD_STATUS_OUT_OF_MEMORY => NativeStatus::OutOfMemory,
        sys::sd_status_t::SD_STATUS_LOAD_FAILED => NativeStatus::LoadFailed,
        sys::sd_status_t::SD_STATUS_GENERATION_FAILED => NativeStatus::GenerationFailed,
        sys::sd_status_t::SD_STATUS_BUSY => NativeStatus::Busy,
        sys::sd_status_t::SD_STATUS_CANCELLED => NativeStatus::Cancelled,
        other => NativeStatus::Unknown(other as i32),
    }
}

pub(super) fn last_error() -> String {
    unsafe {
        let ptr = sys::sd_get_last_error();
        if ptr.is_null() {
            String::new()
        } else {
            CStr::from_ptr(ptr).to_string_lossy().into_owned()
        }
    }
}

pub(super) fn status_error(status: sys::sd_status_t, context: &str) -> DiffusionError {
    let detail = last_error();
    match status {
        sys::sd_status_t::SD_STATUS_CANCELLED => DiffusionError::Cancelled,
        sys::sd_status_t::SD_STATUS_LOAD_FAILED => DiffusionError::ContextInit,
        other => DiffusionError::Native {
            status: status_from_sys(other),
            context: context.to_owned(),
            detail,
        },
    }
}

fn check(status: sys::sd_status_t, context: &str) -> Result<(), DiffusionError> {
    if status == sys::sd_status_t::SD_STATUS_OK {
        Ok(())
    } else {
        Err(status_error(status, context))
    }
}

/// Purpose-bound option object. The purpose is fixed by the constructor.
#[derive(Debug)]
pub(super) struct Opt {
    ptr: *mut sys::sd_opt_t,
}

impl Opt {
    fn from_raw(ptr: *mut sys::sd_opt_t, purpose: &str) -> Result<Self, DiffusionError> {
        if ptr.is_null() {
            Err(DiffusionError::Native {
                status: NativeStatus::OutOfMemory,
                context: format!("create {purpose} options"),
                detail: last_error(),
            })
        } else {
            Ok(Self { ptr })
        }
    }

    pub(super) fn ctx() -> Result<Self, DiffusionError> {
        Self::from_raw(unsafe { sys::sd_ctx_opt_create() }, "context")
    }

    pub(super) fn image() -> Result<Self, DiffusionError> {
        Self::from_raw(unsafe { sys::sd_img_gen_opt_create() }, "image generation")
    }

    pub(super) fn video() -> Result<Self, DiffusionError> {
        Self::from_raw(unsafe { sys::sd_vid_gen_opt_create() }, "video generation")
    }

    pub(super) fn upscaler() -> Result<Self, DiffusionError> {
        Self::from_raw(unsafe { sys::sd_upscaler_opt_create() }, "upscaler")
    }

    pub(super) fn upscale() -> Result<Self, DiffusionError> {
        Self::from_raw(unsafe { sys::sd_upscale_opt_create() }, "upscale")
    }

    pub(super) fn raw(&self) -> *mut sys::sd_opt_t {
        self.ptr
    }

    fn key(key: &str) -> CString {
        CString::new(key).expect("option keys never contain NUL bytes")
    }

    fn context(key: &str) -> String {
        format!("set option `{key}`")
    }

    pub(super) fn set_bool(&self, key: &str, value: bool) -> Result<(), DiffusionError> {
        let key_c = Self::key(key);
        let status = unsafe { sys::sd_opt_set_bool(self.ptr, key_c.as_ptr(), value) };
        check(status, &Self::context(key))
    }

    pub(super) fn set_int(&self, key: &str, value: i64) -> Result<(), DiffusionError> {
        let key_c = Self::key(key);
        let status = unsafe { sys::sd_opt_set_int(self.ptr, key_c.as_ptr(), value) };
        check(status, &Self::context(key))
    }

    pub(super) fn set_float(&self, key: &str, value: f64) -> Result<(), DiffusionError> {
        let key_c = Self::key(key);
        let status = unsafe { sys::sd_opt_set_float(self.ptr, key_c.as_ptr(), value) };
        check(status, &Self::context(key))
    }

    pub(super) fn set_str(&self, key: &str, value: &CStr) -> Result<(), DiffusionError> {
        let key_c = Self::key(key);
        let status = unsafe { sys::sd_opt_set_string(self.ptr, key_c.as_ptr(), value.as_ptr()) };
        check(status, &Self::context(key))
    }

    pub(super) fn set_tensor(&self, key: &str, tensor: &Tensor) -> Result<(), DiffusionError> {
        let key_c = Self::key(key);
        let status = unsafe { sys::sd_opt_set_tensor(self.ptr, key_c.as_ptr(), tensor.raw()) };
        check(status, &Self::context(key))
    }

    pub(super) fn set_tensors(&self, key: &str, tensors: &[Tensor]) -> Result<(), DiffusionError> {
        let key_c = Self::key(key);
        let ptrs: Vec<*const sys::sd_tensor_t> = tensors.iter().map(Tensor::raw).collect();
        let status =
            unsafe { sys::sd_opt_set_tensors(self.ptr, key_c.as_ptr(), ptrs.as_ptr(), ptrs.len()) };
        check(status, &Self::context(key))
    }

    pub(super) fn set_floats(&self, key: &str, values: &[f32]) -> Result<(), DiffusionError> {
        let key_c = Self::key(key);
        let status = unsafe {
            sys::sd_opt_set_floats(self.ptr, key_c.as_ptr(), values.as_ptr(), values.len())
        };
        check(status, &Self::context(key))
    }

    #[allow(dead_code)]
    pub(super) fn set_ints(&self, key: &str, values: &[i32]) -> Result<(), DiffusionError> {
        let key_c = Self::key(key);
        let status = unsafe {
            sys::sd_opt_set_ints(self.ptr, key_c.as_ptr(), values.as_ptr(), values.len())
        };
        check(status, &Self::context(key))
    }

    pub(super) fn set_loras(
        &self,
        key: &str,
        values: &[sys::sd_lora_t],
    ) -> Result<(), DiffusionError> {
        let key_c = Self::key(key);
        let status = unsafe {
            sys::sd_opt_set_loras(self.ptr, key_c.as_ptr(), values.as_ptr(), values.len())
        };
        check(status, &Self::context(key))
    }

    pub(super) fn set_embeddings(
        &self,
        key: &str,
        values: &[sys::sd_embedding_t],
    ) -> Result<(), DiffusionError> {
        let key_c = Self::key(key);
        let status = unsafe {
            sys::sd_opt_set_embeddings(self.ptr, key_c.as_ptr(), values.as_ptr(), values.len())
        };
        check(status, &Self::context(key))
    }

    pub(super) fn set_audios(
        &self,
        key: &str,
        values: &[sys::sd_audio_t],
    ) -> Result<(), DiffusionError> {
        let key_c = Self::key(key);
        let status = unsafe {
            sys::sd_opt_set_audios(self.ptr, key_c.as_ptr(), values.as_ptr(), values.len())
        };
        check(status, &Self::context(key))
    }

    pub(super) fn set_videos(
        &self,
        key: &str,
        values: &[sys::sd_video_t],
    ) -> Result<(), DiffusionError> {
        let key_c = Self::key(key);
        let status = unsafe {
            sys::sd_opt_set_videos(self.ptr, key_c.as_ptr(), values.as_ptr(), values.len())
        };
        check(status, &Self::context(key))
    }

    #[allow(dead_code)]
    pub(super) fn unset(&self, key: &str) -> Result<(), DiffusionError> {
        let key_c = Self::key(key);
        let status = unsafe { sys::sd_opt_unset(self.ptr, key_c.as_ptr()) };
        check(status, &format!("unset option `{key}`"))
    }
}

impl Drop for Opt {
    fn drop(&mut self) {
        if !self.ptr.is_null() {
            unsafe { sys::sd_opt_free(self.ptr) };
        }
    }
}

/// Owned, immutable tensor handle.
#[derive(Debug)]
pub(super) struct Tensor {
    ptr: *mut sys::sd_tensor_t,
}

impl Tensor {
    pub(super) fn from_bytes(
        tensor_type: sys::sd_tensor_type_t,
        shape: &[i64],
        data: &[u8],
        context: &str,
    ) -> Result<Self, DiffusionError> {
        let ptr = unsafe {
            sys::sd_tensor_create(
                tensor_type,
                shape.len(),
                shape.as_ptr(),
                data.as_ptr().cast(),
                data.len(),
            )
        };
        if ptr.is_null() {
            Err(DiffusionError::Native {
                status: NativeStatus::InvalidArgument,
                context: context.to_owned(),
                detail: last_error(),
            })
        } else {
            Ok(Self { ptr })
        }
    }

    pub(super) fn from_rgb(image: &RgbImage) -> Result<Self, DiffusionError> {
        let (width, height) = image.dimensions();
        let shape = [3i64, i64::from(width), i64::from(height)];
        Self::from_bytes(
            sys::SD_TENSOR_U8 as sys::sd_tensor_type_t,
            &shape,
            image.as_raw(),
            "create RGB image tensor",
        )
    }

    pub(super) fn from_gray(image: &GrayImage) -> Result<Self, DiffusionError> {
        let (width, height) = image.dimensions();
        let shape = [1i64, i64::from(width), i64::from(height)];
        Self::from_bytes(
            sys::SD_TENSOR_U8 as sys::sd_tensor_type_t,
            &shape,
            image.as_raw(),
            "create grayscale image tensor",
        )
    }

    pub(super) fn from_frames(frames: &[RgbImage]) -> Result<Self, DiffusionError> {
        let Some(first) = frames.first() else {
            return Err(DiffusionError::Native {
                status: NativeStatus::InvalidArgument,
                context: "create video frame tensor".to_owned(),
                detail: "at least one frame is required".to_owned(),
            });
        };
        let (width, height) = first.dimensions();
        let mut data = Vec::with_capacity(frames.len() * width as usize * height as usize * 3);
        for frame in frames {
            if frame.dimensions() != (width, height) {
                return Err(DiffusionError::Native {
                    status: NativeStatus::InvalidArgument,
                    context: "create video frame tensor".to_owned(),
                    detail: "all frames must share the same dimensions".to_owned(),
                });
            }
            data.extend_from_slice(frame.as_raw());
        }
        let shape = [
            3i64,
            i64::from(width),
            i64::from(height),
            i64::try_from(frames.len()).unwrap_or(i64::MAX),
        ];
        Self::from_bytes(
            sys::SD_TENSOR_U8 as sys::sd_tensor_type_t,
            &shape,
            &data,
            "create video frame tensor",
        )
    }

    pub(super) fn from_audio(samples: &[f32], channels: u32) -> Result<Self, DiffusionError> {
        if channels == 0 || !samples.len().is_multiple_of(channels as usize) {
            return Err(DiffusionError::Native {
                status: NativeStatus::InvalidArgument,
                context: "create audio tensor".to_owned(),
                detail: "sample count must be divisible by the channel count".to_owned(),
            });
        }
        let frames = samples.len() / channels as usize;
        let shape = [
            i64::from(channels),
            i64::try_from(frames).unwrap_or(i64::MAX),
        ];
        let bytes = unsafe {
            slice::from_raw_parts(
                samples.as_ptr().cast::<u8>(),
                std::mem::size_of_val(samples),
            )
        };
        Self::from_bytes(
            sys::SD_TENSOR_F32 as sys::sd_tensor_type_t,
            &shape,
            bytes,
            "create audio tensor",
        )
    }

    pub(super) fn raw(&self) -> *const sys::sd_tensor_t {
        self.ptr
    }

    pub(super) fn retain_ptr(ptr: *const sys::sd_tensor_t) -> Option<Self> {
        if ptr.is_null() {
            return None;
        }
        let retained = unsafe { sys::sd_tensor_retain(ptr) };
        (!retained.is_null()).then_some(Self { ptr: retained })
    }

    pub(super) fn view(&self) -> TensorView {
        TensorView { ptr: self.ptr }
    }
}

impl Drop for Tensor {
    fn drop(&mut self) {
        if !self.ptr.is_null() {
            unsafe { sys::sd_tensor_free(self.ptr) };
        }
    }
}

/// Borrowed tensor view. Valid until the owning result/tensor is freed.
#[derive(Debug, Clone, Copy)]
pub(super) struct TensorView {
    ptr: *const sys::sd_tensor_t,
}

impl TensorView {
    pub(super) fn from_ptr(ptr: *const sys::sd_tensor_t) -> Option<Self> {
        (!ptr.is_null()).then_some(Self { ptr })
    }

    pub(super) fn tensor_type(&self) -> sys::sd_tensor_type_t {
        unsafe { sys::sd_tensor_type(self.ptr) }
    }

    pub(super) fn rank(&self) -> usize {
        unsafe { sys::sd_tensor_rank(self.ptr) }
    }

    pub(super) fn dim(&self, axis: usize) -> i64 {
        unsafe { sys::sd_tensor_dim(self.ptr, axis) }
    }

    #[allow(dead_code)]
    pub(super) fn dims(&self) -> Vec<i64> {
        (0..self.rank()).map(|axis| self.dim(axis)).collect()
    }

    pub(super) fn byte_size(&self) -> usize {
        unsafe { sys::sd_tensor_byte_size(self.ptr) }
    }

    pub(super) fn data(&self) -> *const u8 {
        unsafe { sys::sd_tensor_data(self.ptr) }.cast()
    }

    pub(super) fn bytes(&self) -> Option<&[u8]> {
        let ptr = self.data();
        if ptr.is_null() {
            return None;
        }
        Some(unsafe { slice::from_raw_parts(ptr, self.byte_size()) })
    }

    /// Convert a `U8 [C,W,H]` tensor into an RGB image, handling C=1/3/4.
    pub(super) fn into_rgb(self) -> Option<RgbImage> {
        if self.rank() != 3 || self.tensor_type() != sys::SD_TENSOR_U8 as sys::sd_tensor_type_t {
            return None;
        }
        let channels = usize::try_from(self.dim(0)).ok()?;
        let width = u32::try_from(self.dim(1)).ok()?;
        let height = u32::try_from(self.dim(2)).ok()?;
        if width == 0 || height == 0 {
            return None;
        }
        let len = (width as usize)
            .checked_mul(height as usize)?
            .checked_mul(channels)?;
        let buffer = self.bytes()?;
        if buffer.len() < len {
            return None;
        }
        let buffer = &buffer[..len];
        match channels {
            3 => ImageBuffer::from_raw(width, height, buffer.to_vec()),
            4 => {
                let mut rgb = Vec::with_capacity(len / 4 * 3);
                for chunk in buffer.as_chunks::<4>().0 {
                    rgb.extend_from_slice(&chunk[..3]);
                }
                ImageBuffer::from_raw(width, height, rgb)
            }
            1 => {
                let mut rgb = Vec::with_capacity(len * 3);
                for &value in buffer {
                    rgb.extend_from_slice(&[value, value, value]);
                }
                ImageBuffer::from_raw(width, height, rgb)
            }
            _ => None,
        }
    }

    /// Convert an `F32 [C,N]` tensor into an interleaved audio buffer.
    pub(super) fn into_audio(self, sample_rate: u32) -> Option<AudioBuffer> {
        if self.rank() != 2 || self.tensor_type() != sys::SD_TENSOR_F32 as sys::sd_tensor_type_t {
            return None;
        }
        let channels = u32::try_from(self.dim(0)).ok()?;
        let frame_count = usize::try_from(self.dim(1)).ok()?;
        if channels == 0 || frame_count == 0 {
            return None;
        }
        let len = (channels as usize).checked_mul(frame_count)?;
        let bytes = self.bytes()?;
        if bytes.len() < len * std::mem::size_of::<f32>() {
            return None;
        }
        let samples = unsafe { slice::from_raw_parts(bytes.as_ptr().cast::<f32>(), len) }.to_vec();
        Some(AudioBuffer {
            sample_rate,
            channels,
            samples,
        })
    }
}

/// Owned generation/upscale result.
#[derive(Debug)]
pub(super) struct SdResult {
    ptr: *mut sys::sd_result_t,
}

impl SdResult {
    pub(super) fn from_raw(ptr: *mut sys::sd_result_t) -> Option<Self> {
        (!ptr.is_null()).then_some(Self { ptr })
    }

    pub(super) fn image_count(&self) -> usize {
        unsafe { sys::sd_result_get_image_count(self.ptr) }
    }

    pub(super) fn image(&self, index: usize) -> Option<TensorView> {
        TensorView::from_ptr(unsafe { sys::sd_result_get_image(self.ptr, index) })
    }

    pub(super) fn generation_info(&self, index: usize) -> Option<String> {
        let ptr = unsafe { sys::sd_result_get_generation_info(self.ptr, index) };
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

    pub(super) fn audio(&self) -> Option<AudioBuffer> {
        let audio = unsafe { sys::sd_result_get_audio(self.ptr) };
        if audio.is_null() {
            return None;
        }
        let audio = unsafe { &*audio };
        TensorView::from_ptr(audio.data)?.into_audio(audio.sample_rate)
    }

    pub(super) fn fps(&self) -> i32 {
        unsafe { sys::sd_result_get_fps(self.ptr) }
    }
}

impl Drop for SdResult {
    fn drop(&mut self) {
        if !self.ptr.is_null() {
            unsafe { sys::sd_result_free(self.ptr) };
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use image::Rgb;

    #[test]
    fn tensor_rgb_round_trip() {
        let image = RgbImage::from_pixel(2, 1, Rgb([10, 20, 30]));
        let tensor = Tensor::from_rgb(&image).unwrap();
        let decoded = tensor.view().into_rgb().unwrap();
        assert_eq!(decoded.dimensions(), (2, 1));
        assert_eq!(decoded.get_pixel(0, 0).0, [10, 20, 30]);
    }

    #[test]
    fn tensor_grayscale_round_trip() {
        let image = GrayImage::from_raw(2, 1, vec![10, 200]).unwrap();
        let tensor = Tensor::from_gray(&image).unwrap();
        let decoded = tensor.view().into_rgb().unwrap();
        assert_eq!(decoded.get_pixel(0, 0).0, [10, 10, 10]);
        assert_eq!(decoded.get_pixel(1, 0).0, [200, 200, 200]);
    }

    #[test]
    fn tensor_rejects_bad_channels() {
        let shape = [2i64, 1, 1];
        let data = [0u8; 2];
        let tensor = Tensor::from_bytes(
            sys::SD_TENSOR_U8 as sys::sd_tensor_type_t,
            &shape,
            &data,
            "test",
        )
        .unwrap();
        assert!(tensor.view().into_rgb().is_none());
    }

    #[test]
    fn tensor_audio_round_trip() {
        let samples = vec![0.25, -0.25, 0.5, -0.5];
        let tensor = Tensor::from_audio(&samples, 2).unwrap();
        assert_eq!(tensor.view().dims(), vec![2, 2]);
        let audio = tensor.view().into_audio(44_100).unwrap();
        assert_eq!(audio.sample_rate, 44_100);
        assert_eq!(audio.channels, 2);
        assert_eq!(audio.samples, samples);
    }

    #[test]
    fn tensor_frames_round_trip() {
        let a = RgbImage::from_pixel(1, 1, Rgb([1, 2, 3]));
        let b = RgbImage::from_pixel(1, 1, Rgb([4, 5, 6]));
        let tensor = Tensor::from_frames(&[a, b]).unwrap();
        assert_eq!(tensor.view().dims(), vec![3, 1, 1, 2]);
    }

    #[test]
    fn setter_errors_are_reported() {
        let opt = Opt::image().unwrap();
        assert!(opt.set_int("not.a.real.key", 1).is_err());
        assert!(opt.set_int("prompt", 1).is_err());
        assert!(opt.set_int("not.a.real.key", 1).is_err());
        assert!(opt.set_float("sample.guidance.txt_cfg", f64::NAN).is_err());
        assert!(opt.set_float("sample.flow_shift", f64::INFINITY).is_err());
        assert!(opt.set_int("sample.steps", 0).is_err());
        // Valid setter succeeds and a later invalid one leaves it untouched.
        assert!(opt.set_int("width", 64).is_ok());
    }
}
