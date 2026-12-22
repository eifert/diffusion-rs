use std::ffi::{CStr, CString};
use std::ptr::null_mut;
use std::slice;

use diffusion_rs_sys as sys;

use super::config::cstring;
use super::native::{Tensor, TensorView, status_error};
use super::types::DiffusionError;

/// Named input binding passed to [`dgl_check_inputs`] or [`DglContext::run`].
#[derive(Debug, Clone)]
pub enum DglInput {
    String { name: String, value: String },
    Bytes { name: String, value: Vec<u8> },
    Image { name: String, value: image::RgbImage },
}

impl DglInput {
    pub fn string(name: impl Into<String>, value: impl Into<String>) -> Self {
        Self::String {
            name: name.into(),
            value: value.into(),
        }
    }

    pub fn bytes(name: impl Into<String>, value: impl Into<Vec<u8>>) -> Self {
        Self::Bytes {
            name: name.into(),
            value: value.into(),
        }
    }

    pub fn image(name: impl Into<String>, value: image::RgbImage) -> Self {
        Self::Image {
            name: name.into(),
            value,
        }
    }
}

/// Decoded DGL execution result value.
#[derive(Debug, Clone, PartialEq)]
pub enum DglValue {
    Void,
    Bool(bool),
    Int(i64),
    Number(f64),
    String(String),
    Bytes(Vec<u8>),
    Image(image::RgbImage),
    Opaque,
    List(Vec<DglValue>),
    Dict(Vec<(String, DglValue)>),
}

/// Result returned by [`DglContext::run`].
#[derive(Debug, Clone, PartialEq)]
pub struct DglResult {
    pub root: DglValue,
    pub result_type: Option<String>,
}

struct PreparedInputs {
    _names: Vec<CString>,
    _strings: Vec<CString>,
    _tensors: Vec<Tensor>,
    raw: Vec<sys::sd_dgl_input_t>,
}

fn prepare_inputs(inputs: &[DglInput]) -> Result<PreparedInputs, DiffusionError> {
    let mut names = Vec::with_capacity(inputs.len());
    let mut strings = Vec::new();
    let mut tensors = Vec::new();
    let mut raw = Vec::with_capacity(inputs.len());

    enum KindSlot {
        Str(usize),
        Bytes(usize),
        Tensor(usize),
    }

    let mut slots = Vec::with_capacity(inputs.len());
    for (idx, input) in inputs.iter().enumerate() {
        match input {
            DglInput::String { name, value } => {
                names.push(cstring(name)?);
                let s_idx = strings.len();
                strings.push(cstring(value)?);
                slots.push((idx, KindSlot::Str(s_idx)));
            }
            DglInput::Bytes { name, .. } => {
                names.push(cstring(name)?);
                slots.push((idx, KindSlot::Bytes(idx)));
            }
            DglInput::Image { name, value } => {
                names.push(cstring(name)?);
                let t_idx = tensors.len();
                tensors.push(Tensor::from_rgb(value)?);
                slots.push((idx, KindSlot::Tensor(t_idx)));
            }
        }
    }

    for (i, (orig_idx, slot)) in slots.into_iter().enumerate() {
        let name_ptr = names[i].as_ptr();
        let item = match slot {
            KindSlot::Str(s_idx) => sys::sd_dgl_input_t {
                name: name_ptr,
                kind: sys::sd_dgl_input_kind_t::SD_DGL_INPUT_STRING,
                value: sys::sd_dgl_input_t__bindgen_ty_1 {
                    string: strings[s_idx].as_ptr(),
                },
            },
            KindSlot::Bytes(b_idx) => {
                let DglInput::Bytes { value, .. } = &inputs[b_idx] else {
                    unreachable!();
                };
                sys::sd_dgl_input_t {
                    name: name_ptr,
                    kind: sys::sd_dgl_input_kind_t::SD_DGL_INPUT_BYTES,
                    value: sys::sd_dgl_input_t__bindgen_ty_1 {
                        bytes: sys::sd_dgl_input_t__bindgen_ty_1__bindgen_ty_1 {
                            data: value.as_ptr().cast(),
                            size: value.len(),
                        },
                    },
                }
            }
            KindSlot::Tensor(t_idx) => sys::sd_dgl_input_t {
                name: name_ptr,
                kind: sys::sd_dgl_input_kind_t::SD_DGL_INPUT_TENSOR,
                value: sys::sd_dgl_input_t__bindgen_ty_1 {
                    tensor: tensors[t_idx].raw(),
                },
            },
        };
        let _ = orig_idx;
        raw.push(item);
    }

    Ok(PreparedInputs {
        _names: names,
        _strings: strings,
        _tensors: tensors,
        raw,
    })
}

unsafe fn decode_dgl_value(val: *const sys::sd_dgl_value_t) -> DglValue {
    if val.is_null() {
        return DglValue::Void;
    }
    match unsafe { sys::sd_dgl_value_kind(val) } {
        sys::sd_dgl_value_kind_t::SD_DGL_VALUE_VOID
        | sys::sd_dgl_value_kind_t::SD_DGL_VALUE_INVALID => DglValue::Void,
        sys::sd_dgl_value_kind_t::SD_DGL_VALUE_BOOL => {
            let mut out = false;
            unsafe { sys::sd_dgl_value_get_bool(val, &mut out) };
            DglValue::Bool(out)
        }
        sys::sd_dgl_value_kind_t::SD_DGL_VALUE_INT => {
            let mut out = 0i64;
            unsafe { sys::sd_dgl_value_get_int(val, &mut out) };
            DglValue::Int(out)
        }
        sys::sd_dgl_value_kind_t::SD_DGL_VALUE_NUMBER => {
            let mut out = 0.0f64;
            unsafe { sys::sd_dgl_value_get_number(val, &mut out) };
            DglValue::Number(out)
        }
        sys::sd_dgl_value_kind_t::SD_DGL_VALUE_STRING => {
            let mut ptr = std::ptr::null();
            let mut size = 0usize;
            if unsafe { sys::sd_dgl_value_get_string(val, &mut ptr, &mut size) }
                == sys::sd_status_t::SD_STATUS_OK
                && !ptr.is_null()
            {
                let bytes = unsafe { slice::from_raw_parts(ptr.cast::<u8>(), size) };
                DglValue::String(String::from_utf8_lossy(bytes).into_owned())
            } else {
                DglValue::String(String::new())
            }
        }
        sys::sd_dgl_value_kind_t::SD_DGL_VALUE_BYTES => {
            let mut ptr = std::ptr::null();
            let mut size = 0usize;
            if unsafe { sys::sd_dgl_value_get_bytes(val, &mut ptr, &mut size) }
                == sys::sd_status_t::SD_STATUS_OK
                && !ptr.is_null()
            {
                let bytes = unsafe { slice::from_raw_parts(ptr.cast::<u8>(), size) };
                DglValue::Bytes(bytes.to_vec())
            } else {
                DglValue::Bytes(Vec::new())
            }
        }
        sys::sd_dgl_value_kind_t::SD_DGL_VALUE_TENSOR => {
            let t = unsafe { sys::sd_dgl_value_tensor(val) };
            TensorView::from_ptr(t)
                .and_then(|v| v.into_rgb())
                .map(DglValue::Image)
                .unwrap_or(DglValue::Opaque)
        }
        sys::sd_dgl_value_kind_t::SD_DGL_VALUE_LIST => {
            let count = unsafe { sys::sd_dgl_value_count(val) };
            let mut items = Vec::with_capacity(count);
            for i in 0..count {
                let item = unsafe { sys::sd_dgl_value_at(val, i) };
                items.push(unsafe { decode_dgl_value(item) });
            }
            DglValue::List(items)
        }
        sys::sd_dgl_value_kind_t::SD_DGL_VALUE_DICT => {
            let count = unsafe { sys::sd_dgl_value_count(val) };
            let mut entries = Vec::with_capacity(count);
            for i in 0..count {
                let item = unsafe { sys::sd_dgl_value_at(val, i) };
                let name_ptr = unsafe { sys::sd_dgl_value_name(item) };
                let name = if name_ptr.is_null() {
                    String::new()
                } else {
                    unsafe { CStr::from_ptr(name_ptr) }
                        .to_string_lossy()
                        .into_owned()
                };
                entries.push((name, unsafe { decode_dgl_value(item) }));
            }
            DglValue::Dict(entries)
        }
        sys::sd_dgl_value_kind_t::SD_DGL_VALUE_OPAQUE | _ => DglValue::Opaque,
    }
}

/// Owned DGL execution context (`sd_dgl_ctx_t`).
///
/// For the DGL language reference, built-ins, and ready-to-run templates (such as
/// Kandinsky ImageSR 2.0), see the upstream `stable-diffusion.cpp` docs:
/// - <https://github.com/leejet/stable-diffusion.cpp/blob/master/docs/dgl/README.md>
/// - <https://github.com/leejet/stable-diffusion.cpp/tree/master/dgl-templates>
/// - <https://github.com/leejet/stable-diffusion.cpp/blob/master/docs/models/kandinsky_imagesr.md>
#[derive(Debug)]
pub struct DglContext {
    ptr: *mut sys::sd_dgl_ctx_t,
}

unsafe impl Send for DglContext {}

impl DglContext {
    /// Create a persistent DGL execution context.
    pub fn new() -> Result<Self, DiffusionError> {
        let ptr = unsafe { sys::sd_dgl_ctx_create() };
        if ptr.is_null() {
            Err(DiffusionError::ContextInit)
        } else {
            Ok(Self { ptr })
        }
    }

    /// Create a DGL context that releases models after their last use in each run.
    pub fn new_once() -> Result<Self, DiffusionError> {
        let ptr = unsafe { sys::sd_dgl_ctx_create_once() };
        if ptr.is_null() {
            Err(DiffusionError::ContextInit)
        } else {
            Ok(Self { ptr })
        }
    }

    /// Set a DGL context option (`max_vram`, `max_ram`, `n_threads`, etc.).
    pub fn set(&mut self, key: &str, value: &str) -> Result<(), DiffusionError> {
        let c_key = cstring(key)?;
        let c_val = cstring(value)?;
        if unsafe { sys::sd_dgl_ctx_set(self.ptr, c_key.as_ptr(), c_val.as_ptr()) } {
            Ok(())
        } else {
            Err(status_error(
                sys::sd_status_t::SD_STATUS_INVALID_ARGUMENT,
                &format!("set DGL context option `{key}`"),
            ))
        }
    }

    /// Unload cached model components and clear idle backend buffer caches.
    pub fn unload_models(&mut self) -> Result<(), DiffusionError> {
        let status = unsafe { sys::sd_dgl_ctx_unload_models(self.ptr) };
        if status == sys::sd_status_t::SD_STATUS_OK {
            Ok(())
        } else {
            Err(status_error(status, "unload DGL models"))
        }
    }

    /// Request cooperative cancellation of the current DGL run.
    pub fn cancel(&self) -> Result<(), DiffusionError> {
        let status = unsafe { sys::sd_dgl_ctx_cancel(self.ptr) };
        if status == sys::sd_status_t::SD_STATUS_OK {
            Ok(())
        } else {
            Err(status_error(status, "cancel DGL execution"))
        }
    }

    /// Compile and execute a DGL script with optional named inputs.
    pub fn run(&mut self, source: &str, inputs: &[DglInput]) -> Result<DglResult, DiffusionError> {
        let c_source = cstring(source)?;
        let prepared = prepare_inputs(inputs)?;
        let mut out = null_mut();
        let status = unsafe {
            sys::sd_dgl_run(
                self.ptr,
                c_source.as_ptr(),
                if prepared.raw.is_empty() {
                    std::ptr::null()
                } else {
                    prepared.raw.as_ptr()
                },
                prepared.raw.len(),
                &mut out,
            )
        };
        if status != sys::sd_status_t::SD_STATUS_OK {
            if !out.is_null() {
                unsafe { sys::sd_dgl_result_free(out) };
            }
            return Err(status_error(status, "run DGL script"));
        }
        if out.is_null() {
            return Err(DiffusionError::Forward);
        }
        let root = unsafe { decode_dgl_value(sys::sd_dgl_result_root(out)) };
        let type_ptr = unsafe { sys::sd_dgl_result_type(out) };
        let result_type = if type_ptr.is_null() {
            None
        } else {
            Some(
                unsafe { CStr::from_ptr(type_ptr) }
                    .to_string_lossy()
                    .into_owned(),
            )
        };
        unsafe { sys::sd_dgl_result_free(out) };
        Ok(DglResult { root, result_type })
    }
}

impl Drop for DglContext {
    fn drop(&mut self) {
        if !self.ptr.is_null() {
            unsafe { sys::sd_dgl_ctx_free(self.ptr) };
        }
    }
}

/// Check DGL script syntax and types without loading models.
pub fn dgl_check(source: &str, allow_tensor_inputs: bool) -> Result<(), DiffusionError> {
    let c_source = cstring(source)?;
    let status = unsafe { sys::sd_dgl_check(c_source.as_ptr(), allow_tensor_inputs) };
    if status == sys::sd_status_t::SD_STATUS_OK {
        Ok(())
    } else {
        Err(status_error(status, "check DGL script"))
    }
}

/// Check DGL script with named input bindings without loading models.
pub fn dgl_check_inputs(source: &str, inputs: &[DglInput]) -> Result<(), DiffusionError> {
    let c_source = cstring(source)?;
    let prepared = prepare_inputs(inputs)?;
    let status = unsafe {
        sys::sd_dgl_check_inputs(
            c_source.as_ptr(),
            if prepared.raw.is_empty() {
                std::ptr::null()
            } else {
                prepared.raw.as_ptr()
            },
            prepared.raw.len(),
        )
    };
    if status == sys::sd_status_t::SD_STATUS_OK {
        Ok(())
    } else {
        Err(status_error(status, "check DGL script inputs"))
    }
}

/// Return the JSON catalog of built-in DGL functions and modules.
pub fn dgl_builtin_catalog() -> String {
    let ptr = unsafe { sys::sd_dgl_builtin_catalog() };
    if ptr.is_null() {
        String::new()
    } else {
        unsafe { CStr::from_ptr(ptr) }
            .to_string_lossy()
            .into_owned()
    }
}
