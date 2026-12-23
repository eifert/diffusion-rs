use std::ffi::{CStr, CString, c_void};
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::ptr::{null, null_mut};
use std::slice;
use std::sync::{Arc, Mutex};
use std::time::Instant;

use diffusion_rs_sys as sys;

use super::config::cstring;
use super::context::decode_progress_event;
use super::native::{Tensor, TensorView, status_error};
use super::types::{DiffusionError, ExtProgress, PreviewMode};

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

#[derive(Debug)]
struct DglCancelState {
    ctx: Mutex<usize>,
}

impl DglCancelState {
    fn new(ctx: *mut sys::sd_dgl_ctx_t) -> Self {
        Self {
            ctx: Mutex::new(ctx as usize),
        }
    }

    unsafe fn free_attached(&self, ctx: *mut sys::sd_dgl_ctx_t) {
        let mut guard = self.ctx.lock().unwrap();
        if *guard == ctx as usize {
            *guard = 0;
        }
        if !ctx.is_null() {
            unsafe { sys::sd_dgl_ctx_free(ctx) };
        }
    }

    fn cancel(&self) -> Result<bool, DiffusionError> {
        let guard = self.ctx.lock().unwrap();
        let ctx = *guard as *mut sys::sd_dgl_ctx_t;
        if ctx.is_null() {
            return Ok(false);
        }
        let status = unsafe { sys::sd_dgl_ctx_cancel(ctx) };
        if status == sys::sd_status_t::SD_STATUS_OK {
            Ok(true)
        } else {
            Err(status_error(status, "cancel DGL execution"))
        }
    }
}

/// Cloneable, thread-safe handle that can cancel an active [`DglContext`] run from another thread.
#[derive(Debug, Clone)]
pub struct DglCancelHandle {
    state: Arc<DglCancelState>,
}

impl DglCancelHandle {
    /// Request cooperative cancellation of the current DGL run.
    ///
    /// Returns `Ok(true)` if cancellation was forwarded to a live context,
    /// or `Ok(false)` if the owning [`DglContext`] has already been dropped (safe no-op).
    pub fn cancel(&self) -> Result<bool, DiffusionError> {
        self.state.cancel()
    }
}

struct DglProgressState<'a> {
    callback: &'a mut (dyn FnMut(ExtProgress) + 'a),
    last_time: Instant,
}

type DglPersistentProgressBox = Box<dyn FnMut(ExtProgress) + Send + 'static>;

struct DglPersistentProgressState {
    callback: DglPersistentProgressBox,
    last_time: Instant,
}

unsafe fn emit_dgl_progress(
    ev: &sys::sd_generation_progress_t,
    last_time: &mut Instant,
    callback: &mut dyn FnMut(ExtProgress),
) {
    let (progress, preview_frames) = unsafe { decode_progress_event(ev, last_time) };
    if let Some(frames) = preview_frames {
        if frames.len() > 1 {
            let _ = catch_unwind(AssertUnwindSafe(|| {
                callback(ExtProgress::PreviewFrames(frames));
            }));
        } else if let Some(first) = frames.into_iter().next() {
            let _ = catch_unwind(AssertUnwindSafe(|| {
                callback(ExtProgress::Preview(first));
            }));
        }
    }
    let _ = catch_unwind(AssertUnwindSafe(|| {
        callback(ExtProgress::Progress(progress));
    }));
}

unsafe extern "C" fn dgl_scoped_progress_cb(
    raw: *const sys::sd_generation_progress_t,
    data: *mut c_void,
) {
    if raw.is_null() || data.is_null() {
        return;
    }
    let state = unsafe { &mut *(data as *mut DglProgressState<'_>) };
    let ev = unsafe { &*raw };
    unsafe { emit_dgl_progress(ev, &mut state.last_time, state.callback) };
}

unsafe extern "C" fn dgl_persistent_progress_cb(
    raw: *const sys::sd_generation_progress_t,
    data: *mut c_void,
) {
    if raw.is_null() || data.is_null() {
        return;
    }
    let state = unsafe { &mut *(data as *mut DglPersistentProgressState) };
    let ev = unsafe { &*raw };
    unsafe { emit_dgl_progress(ev, &mut state.last_time, &mut *state.callback) };
}

fn dgl_progress_options(preview_mode: PreviewMode) -> Result<(CString, sys::sd_progress_options_t), DiffusionError> {
    let mode_c = cstring(preview_mode.as_wire_name())?;
    let opts = sys::sd_progress_options_t {
        console_progress: false,
        preview: sys::sd_preview_options_t {
            mode: mode_c.as_ptr(),
            interval: 0,
            denoised: preview_mode != PreviewMode::None,
            noisy: false,
        },
    };
    Ok((mode_c, opts))
}

struct DglProgressGuard {
    ctx: *mut sys::sd_dgl_ctx_t,
    restore: Option<*mut DglPersistentProgressState>,
}

impl Drop for DglProgressGuard {
    fn drop(&mut self) {
        unsafe {
            if let Some(prev) = self.restore {
                if let Ok((_mode_c, opts)) = dgl_progress_options(PreviewMode::None) {
                    let _ = sys::sd_dgl_ctx_set_progress_callback(
                        self.ctx,
                        Some(dgl_persistent_progress_cb),
                        prev.cast(),
                        &opts,
                    );
                } else {
                    let _ = sys::sd_dgl_ctx_set_progress_callback(self.ctx, None, null_mut(), null());
                }
            } else {
                let _ = sys::sd_dgl_ctx_set_progress_callback(self.ctx, None, null_mut(), null());
            }
        }
    }
}

/// Owned DGL execution context (`sd_dgl_ctx_t`).
///
/// For the DGL language reference, built-ins, and ready-to-run templates (such as
/// Kandinsky ImageSR 2.0), see the upstream `stable-diffusion.cpp` docs:
/// - <https://github.com/leejet/stable-diffusion.cpp/blob/master/docs/dgl/README.md>
/// - <https://github.com/leejet/stable-diffusion.cpp/tree/master/dgl-templates>
/// - <https://github.com/leejet/stable-diffusion.cpp/blob/master/docs/models/kandinsky_imagesr.md>
pub struct DglContext {
    ptr: *mut sys::sd_dgl_ctx_t,
    cancel_state: Arc<DglCancelState>,
    progress_cb: Option<*mut DglPersistentProgressState>,
}

impl std::fmt::Debug for DglContext {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("DglContext")
            .field("ptr", &self.ptr)
            .finish_non_exhaustive()
    }
}

unsafe impl Send for DglContext {}

impl DglContext {
    /// Create a persistent DGL execution context.
    pub fn new() -> Result<Self, DiffusionError> {
        let ptr = unsafe { sys::sd_dgl_ctx_create() };
        if ptr.is_null() {
            Err(DiffusionError::ContextInit)
        } else {
            let cancel_state = Arc::new(DglCancelState::new(ptr));
            Ok(Self {
                ptr,
                cancel_state,
                progress_cb: None,
            })
        }
    }

    /// Create a DGL context that releases models after their last use in each run.
    pub fn new_once() -> Result<Self, DiffusionError> {
        let ptr = unsafe { sys::sd_dgl_ctx_create_once() };
        if ptr.is_null() {
            Err(DiffusionError::ContextInit)
        } else {
            let cancel_state = Arc::new(DglCancelState::new(ptr));
            Ok(Self {
                ptr,
                cancel_state,
                progress_cb: None,
            })
        }
    }

    /// Return a cloneable, thread-safe handle to cancel an active DGL run on this context.
    pub fn cancel_handle(&self) -> DglCancelHandle {
        DglCancelHandle {
            state: Arc::clone(&self.cancel_state),
        }
    }

    /// Register a progress callback on an idle DGL context.
    ///
    /// Panics inside `callback` are caught so they never unwind across the FFI boundary.
    pub fn set_progress_callback<F>(&mut self, callback: F) -> Result<(), DiffusionError>
    where
        F: FnMut(ExtProgress) + Send + 'static,
    {
        let (_mode_c, opts) = dgl_progress_options(PreviewMode::None)?;
        let boxed = Box::new(DglPersistentProgressState {
            callback: Box::new(callback),
            last_time: Instant::now(),
        });
        let raw = Box::into_raw(boxed);
        let status = unsafe {
            sys::sd_dgl_ctx_set_progress_callback(
                self.ptr,
                Some(dgl_persistent_progress_cb),
                raw.cast(),
                &opts,
            )
        };
        if status == sys::sd_status_t::SD_STATUS_OK {
            if let Some(prev) = self.progress_cb.replace(raw) {
                unsafe { drop(Box::from_raw(prev)) };
            }
            Ok(())
        } else {
            unsafe { drop(Box::from_raw(raw)) };
            Err(status_error(status, "set DGL progress callback"))
        }
    }

    /// Clear any persistent progress callback registered on this DGL context.
    pub fn clear_progress_callback(&mut self) -> Result<(), DiffusionError> {
        let status =
            unsafe { sys::sd_dgl_ctx_set_progress_callback(self.ptr, None, null_mut(), null()) };
        if status == sys::sd_status_t::SD_STATUS_OK {
            if let Some(prev) = self.progress_cb.take() {
                unsafe { drop(Box::from_raw(prev)) };
            }
            Ok(())
        } else {
            Err(status_error(status, "clear DGL progress callback"))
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

    /// Compile and execute a DGL script while forwarding progress events to `on_progress`.
    ///
    /// Registers the callback before `sd_dgl_run` and clears it (or restores any previously
    /// registered persistent callback) via a drop guard afterward. Panics inside `on_progress`
    /// are caught so they never unwind across the FFI boundary.
    pub fn run_with_progress<F>(
        &mut self,
        source: &str,
        inputs: &[DglInput],
        mut on_progress: F,
    ) -> Result<DglResult, DiffusionError>
    where
        F: FnMut(ExtProgress),
    {
        let (_mode_c, opts) = dgl_progress_options(PreviewMode::None)?;
        let mut state = DglProgressState {
            callback: &mut on_progress,
            last_time: Instant::now(),
        };
        let status = unsafe {
            sys::sd_dgl_ctx_set_progress_callback(
                self.ptr,
                Some(dgl_scoped_progress_cb),
                (&mut state as *mut DglProgressState<'_>).cast(),
                &opts,
            )
        };
        if status != sys::sd_status_t::SD_STATUS_OK {
            return Err(status_error(status, "set DGL progress callback"));
        }
        let _guard = DglProgressGuard {
            ctx: self.ptr,
            restore: self.progress_cb,
        };
        let result = self.run(source, inputs);
        drop(_guard);
        result
    }
}

impl Drop for DglContext {
    fn drop(&mut self) {
        if !self.ptr.is_null() {
            unsafe {
                let _ = sys::sd_dgl_ctx_set_progress_callback(self.ptr, None, null_mut(), null());
                self.cancel_state.free_attached(self.ptr);
                if let Some(prev) = self.progress_cb.take() {
                    drop(Box::from_raw(prev));
                }
            }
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

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::thread;

    #[test]
    fn cancel_handle_is_clone_send_sync_and_safe_after_drop() {
        fn assert_traits<T: Clone + Send + Sync>() {}
        assert_traits::<DglCancelHandle>();

        let mut ctx = DglContext::new().unwrap();
        let handle = ctx.cancel_handle();
        let handle2 = handle.clone();

        // Idle live context accepts cancellation without queuing it for the next run.
        assert_eq!(handle.cancel().unwrap(), true);
        let res = ctx.run("fn main() { return 40 + 2 }", &[]).unwrap();
        assert_eq!(res.root, DglValue::Int(42));

        // Dropping the context makes subsequent cancel calls from another thread safe no-ops.
        drop(ctx);
        let result = thread::spawn(move || handle2.cancel()).join().unwrap();
        assert_eq!(result.unwrap(), false);
        assert_eq!(handle.cancel().unwrap(), false);
    }

    #[test]
    fn run_with_progress_and_persistent_callback_lifecycle() {
        let mut ctx = DglContext::new().unwrap();

        // Persistent callback set/clear lifecycle.
        let calls = Arc::new(AtomicUsize::new(0));
        let calls_cb = Arc::clone(&calls);
        ctx.set_progress_callback(move |_ev| {
            calls_cb.fetch_add(1, Ordering::SeqCst);
        })
        .unwrap();

        // Scoped run_with_progress works while a persistent callback is installed and restores it on drop.
        let res = ctx
            .run_with_progress("fn main() { return 1 + 2 }", &[], |_ev| {})
            .unwrap();
        assert_eq!(res.root, DglValue::Int(3));

        // Clear persistent callback and ensure subsequent runs succeed with no dangling pointer.
        ctx.clear_progress_callback().unwrap();
        let res2 = ctx.run("fn main() { return 3 + 4 }", &[]).unwrap();
        assert_eq!(res2.root, DglValue::Int(7));
    }

    #[test]
    fn progress_callback_panic_is_caught_and_guard_clears_callback() {
        let stage = CString::new("loading").unwrap();
        let detail = CString::new("weights").unwrap();
        let unit = CString::new("bytes").unwrap();
        let ev = sys::sd_generation_progress_t {
            stage: stage.as_ptr(),
            detail: detail.as_ptr(),
            unit: unit.as_ptr(),
            completed: 5,
            total: 10,
            stage_data: null(),
        };

        let mut last_time = Instant::now();
        let mut panicked = false;
        let mut cb = |_progress: ExtProgress| {
            panicked = true;
            panic!("boom inside progress callback");
        };

        // Must not unwind out of emit_dgl_progress.
        unsafe { emit_dgl_progress(&ev, &mut last_time, &mut cb) };
        assert!(panicked);

        // Verify DglProgressGuard clears the registered callback on drop.
        let ctx = DglContext::new().unwrap();
        {
            let _guard = DglProgressGuard {
                ctx: ctx.ptr,
                restore: None,
            };
        }
        // Dropping the context after the guard has run must be clean.
        drop(ctx);
    }

    #[test]
    fn cancel_handle_works_across_worker_thread_drop() {
        let (tx, rx) = std::sync::mpsc::channel();
        let worker = thread::spawn(move || {
            let mut ctx = DglContext::new().unwrap();
            let handle = ctx.cancel_handle();
            tx.send(handle).unwrap();
            let res = ctx.run("fn main() { return 7 * 6 }", &[]).unwrap();
            assert_eq!(res.root, DglValue::Int(42));
            // ctx drops here when the worker exits.
        });

        let handle = rx.recv().unwrap();
        worker.join().unwrap();
        // Calling cancel after the worker dropped DglContext must be a safe no-op.
        assert_eq!(handle.cancel().unwrap(), false);
    }
}
