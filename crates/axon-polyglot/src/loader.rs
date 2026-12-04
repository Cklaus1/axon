use std::ffi::{CStr, CString};
use std::path::Path;

use crate::error::{PolyglotError, Result};

/// Safe RAII wrapper around `dlopen` / `dlsym` / `dlclose` for invoking compiled `.so` kernels directly.
pub struct NativeLibrary {
    handle: *mut libc::c_void,
}

impl NativeLibrary {
    /// Load a shared library (`.so`) into the current process with `RTLD_NOW | RTLD_LOCAL`.
    pub fn load(path: &Path) -> Result<Self> {
        let abs_path = if path.is_absolute() {
            path.to_path_buf()
        } else {
            std::env::current_dir()?.join(path)
        };
        let c_path = CString::new(abs_path.to_string_lossy().as_bytes()).map_err(|e| {
            PolyglotError::LoadError(format!("invalid library path '{}': {e}", abs_path.display()))
        })?;

        let handle = unsafe { libc::dlopen(c_path.as_ptr(), libc::RTLD_NOW | libc::RTLD_LOCAL) };
        if handle.is_null() {
            let err = unsafe {
                let ptr = libc::dlerror();
                if ptr.is_null() {
                    "unknown dlopen error".to_string()
                } else {
                    CStr::from_ptr(ptr).to_string_lossy().into_owned()
                }
            };
            return Err(PolyglotError::LoadError(format!(
                "dlopen('{}') failed: {err}",
                abs_path.display()
            )));
        }
        Ok(Self { handle })
    }

    /// Resolve a C-ABI function symbol from the loaded `.so`.
    ///
    /// # Safety
    /// Caller must ensure `T` is a `Copy` `extern "C" fn(...)` matching the symbol's exact ABI.
    pub unsafe fn get_symbol<T: Copy>(&self, name: &str) -> Result<T> {
        assert_eq!(
            std::mem::size_of::<T>(),
            std::mem::size_of::<*mut libc::c_void>(),
            "symbol type T must be a function pointer"
        );
        let c_name = CString::new(name).map_err(|e| {
            PolyglotError::LoadError(format!("invalid symbol name '{name}': {e}"))
        })?;

        // Clear any prior error
        libc::dlerror();
        let sym = libc::dlsym(self.handle, c_name.as_ptr());
        let err_ptr = libc::dlerror();
        if !err_ptr.is_null() {
            let err = CStr::from_ptr(err_ptr).to_string_lossy().into_owned();
            return Err(PolyglotError::LoadError(format!(
                "dlsym('{name}') failed: {err}"
            )));
        }
        if sym.is_null() {
            return Err(PolyglotError::LoadError(format!(
                "dlsym('{name}') returned null"
            )));
        }
        Ok(std::mem::transmute_copy(&sym))
    }
}

impl Drop for NativeLibrary {
    fn drop(&mut self) {
        if !self.handle.is_null() {
            unsafe {
                libc::dlclose(self.handle);
            }
            self.handle = std::ptr::null_mut();
        }
    }
}
