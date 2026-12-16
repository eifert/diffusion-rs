use std::path::Path;
use std::ptr::null_mut;

use diffusion_rs_sys as sys;
use image::RgbImage;

use super::config::{UpscalerConfig, cstring};
use super::native::{SdResult, Tensor, status_error};
use super::types::DiffusionError;

/// Standalone image upscaler (`sd_upscaler_t`).
#[derive(Debug)]
pub struct Upscaler {
    ptr: *mut sys::sd_upscaler_t,
}

unsafe impl Send for Upscaler {}

impl Upscaler {
    /// Load an upscaler model from [`UpscalerConfig`].
    pub fn new(config: &UpscalerConfig) -> Result<Self, DiffusionError> {
        let opt = config.to_upscaler_opt()?;
        let mut ptr = null_mut();
        let status = unsafe { sys::sd_upscaler_create(opt.raw(), &mut ptr) };
        if status != sys::sd_status_t::SD_STATUS_OK || ptr.is_null() {
            return Err(if status == sys::sd_status_t::SD_STATUS_OK {
                DiffusionError::Upscaler
            } else {
                status_error(status, "create upscaler")
            });
        }
        Ok(Self { ptr })
    }

    /// Return the fixed scale factor of the loaded upscaler model.
    pub fn scale(&self) -> i32 {
        unsafe { sys::sd_upscaler_get_scale(self.ptr) }
    }

    /// Probe an upscaler model file without loading weights; returns `0` if unrecognized.
    pub fn probe_scale(model_path: &Path) -> Result<i32, DiffusionError> {
        let s = model_path.to_str().ok_or(DiffusionError::NativeString)?;
        let c_path = cstring(s)?;
        Ok(unsafe { sys::sd_upscaler_probe_scale(c_path.as_ptr()) })
    }

    /// Upscale an RGB image once.
    pub fn upscale(&mut self, image: &RgbImage) -> Result<RgbImage, DiffusionError> {
        let input = Tensor::from_rgb(image)?;
        let opt = super::native::Opt::upscale()?;
        opt.set_tensor("image", &input)?;

        let mut out_ptr = null_mut();
        let status = unsafe { sys::sd_upscale(self.ptr, opt.raw(), &mut out_ptr) };
        let result = SdResult::from_raw(out_ptr);
        if status != sys::sd_status_t::SD_STATUS_OK {
            return Err(status_error(status, "upscale image"));
        }
        let result = result.ok_or(DiffusionError::Upscaler)?;
        result
            .image(0)
            .and_then(|view| view.into_rgb())
            .ok_or(DiffusionError::Upscaler)
    }

    /// Upscale an RGB image `repeats` times.
    pub fn upscale_repeated(
        &mut self,
        image: &RgbImage,
        repeats: u32,
    ) -> Result<RgbImage, DiffusionError> {
        let mut current = image.clone();
        for _ in 0..repeats {
            current = self.upscale(&current)?;
        }
        Ok(current)
    }
}

impl Drop for Upscaler {
    fn drop(&mut self) {
        if !self.ptr.is_null() {
            unsafe { sys::sd_upscaler_free(self.ptr) };
        }
    }
}
