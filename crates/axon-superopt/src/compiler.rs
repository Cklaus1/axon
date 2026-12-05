use crate::ticket::{KernelSignature, SourceLang};
use std::ffi::{CStr, CString};
use std::fs;
use std::path::PathBuf;
use std::process::Command;
use tempfile::TempDir;
use thiserror::Error;

#[derive(Debug, Error)]
pub enum CompileError {
    #[error("I/O error during compilation: {0}")]
    Io(#[from] std::io::Error),
    #[error("clang compilation failed (exit={status}):\n{stderr}")]
    ClangFailed { status: i32, stderr: String },
    #[error("dlopen failed for {path}: {reason}")]
    DlOpenFailed { path: String, reason: String },
    #[error("dlsym failed for symbol '{symbol}': {reason}")]
    DlSymFailed { symbol: String, reason: String },
    #[error("invalid symbol or path containing NUL byte")]
    NulByte,
}

#[derive(Debug, Clone)]
pub struct CompilerConfig {
    pub clang_path: PathBuf,
    pub opt_level: String,
    pub extra_flags: Vec<String>,
}

impl Default for CompilerConfig {
    fn default() -> Self {
        Self {
            clang_path: PathBuf::from("/usr/bin/clang"),
            opt_level: "-O3".to_string(),
            extra_flags: Vec::new(),
        }
    }
}

pub type FnScalarI64 = unsafe extern "C" fn(i64) -> i64;
pub type FnBinaryI64 = unsafe extern "C" fn(i64, i64) -> i64;
pub type FnArrayI64Reduce = unsafe extern "C" fn(*const i64, i64) -> i64;
pub type FnArrayF64Reduce = unsafe extern "C" fn(*const f64, i64) -> f64;
pub type FnArrayI64Transform = unsafe extern "C" fn(*const i64, *mut i64, i64);
pub type FnArrayF32Reduce = unsafe extern "C" fn(*const f32, i64) -> f32;
pub type FnArrayF32Transform = unsafe extern "C" fn(*const f32, *mut f32, i64);
pub type FnBytesScanI64 = unsafe extern "C" fn(*const u8, i64) -> i64;
pub type FnArrayI32Reduce = unsafe extern "C" fn(*const i32, i64) -> i64;
pub type FnArenaBytesTransform = unsafe extern "C" fn(*const u8, i64, *mut u8, i64) -> i64;

/// Isolated, dynamically loaded native `.so` kernel compiled via `/usr/bin/clang -O3 -shared -fPIC`.
///
/// Loaded with `RTLD_NOW | RTLD_LOCAL` so multiple versions of the same exported symbol
/// (baseline vs candidate) can coexist in-process without symbol interposition collisions.
pub struct CompiledKernel {
    handle: *mut libc::c_void,
    symbol: *mut libc::c_void,
    signature: KernelSignature,
    fn_name: String,
    so_path: PathBuf,
    _temp_dir: TempDir,
}

// The compiled C functions are pure stateless native code loaded via dlopen.
unsafe impl Send for CompiledKernel {}
unsafe impl Sync for CompiledKernel {}

impl Drop for CompiledKernel {
    fn drop(&mut self) {
        if !self.handle.is_null() {
            unsafe {
                libc::dlclose(self.handle);
            }
            self.handle = std::ptr::null_mut();
        }
    }
}

impl CompiledKernel {
    /// Compile C or LLVM-IR source into an isolated `.so` and resolve `fn_name`.
    pub fn compile(
        source: &str,
        lang: SourceLang,
        fn_name: &str,
        signature: KernelSignature,
        config: &CompilerConfig,
    ) -> Result<Self, CompileError> {
        let temp_dir = tempfile::Builder::new()
            .prefix("axon_superopt_")
            .tempdir()?;

        let src_path = temp_dir
            .path()
            .join(format!("kernel.{}", lang.file_extension()));
        let so_path = temp_dir.path().join("libkernel.so");

        let prepared_source = match lang {
            SourceLang::C => ensure_c_headers(source),
            SourceLang::LlvmIr | SourceLang::Rust => source.to_string(),
        };
        fs::write(&src_path, prepared_source)?;

        let mut cmd = Command::new(&config.clang_path);
        cmd.arg(&config.opt_level)
            .arg("-shared")
            .arg("-fPIC");
        if lang == SourceLang::C {
            cmd.arg("-Wno-unused-parameter")
                .arg("-Wno-unused-variable");
        }
        for flag in &config.extra_flags {
            cmd.arg(flag);
        }
        cmd.arg(&src_path).arg("-o").arg(&so_path);

        let output = cmd.output()?;
        if !output.status.success() {
            return Err(CompileError::ClangFailed {
                status: output.status.code().unwrap_or(-1),
                stderr: String::from_utf8_lossy(&output.stderr).into_owned(),
            });
        }

        let c_so_path =
            CString::new(so_path.to_string_lossy().as_bytes()).map_err(|_| CompileError::NulByte)?;
        let c_sym = CString::new(fn_name).map_err(|_| CompileError::NulByte)?;

        let handle = unsafe { libc::dlopen(c_so_path.as_ptr(), libc::RTLD_NOW | libc::RTLD_LOCAL) };
        if handle.is_null() {
            return Err(CompileError::DlOpenFailed {
                path: so_path.display().to_string(),
                reason: last_dlerror(),
            });
        }

        // Clear any stale dlerror before dlsym.
        unsafe {
            libc::dlerror();
        }
        let symbol = unsafe { libc::dlsym(handle, c_sym.as_ptr()) };
        if symbol.is_null() {
            let reason = last_dlerror();
            unsafe {
                libc::dlclose(handle);
            }
            return Err(CompileError::DlSymFailed {
                symbol: fn_name.to_string(),
                reason,
            });
        }

        Ok(Self {
            handle,
            symbol,
            signature,
            fn_name: fn_name.to_string(),
            so_path,
            _temp_dir: temp_dir,
        })
    }

    pub fn signature(&self) -> KernelSignature {
        self.signature
    }

    pub fn fn_name(&self) -> &str {
        &self.fn_name
    }

    pub fn so_path(&self) -> &PathBuf {
        &self.so_path
    }

    #[inline]
    pub fn as_scalar_i64(&self) -> FnScalarI64 {
        debug_assert_eq!(self.signature, KernelSignature::ScalarI64);
        unsafe { std::mem::transmute::<*mut libc::c_void, FnScalarI64>(self.symbol) }
    }

    #[inline]
    pub fn as_binary_i64(&self) -> FnBinaryI64 {
        debug_assert_eq!(self.signature, KernelSignature::BinaryI64);
        unsafe { std::mem::transmute::<*mut libc::c_void, FnBinaryI64>(self.symbol) }
    }

    #[inline]
    pub fn as_array_i64_reduce(&self) -> FnArrayI64Reduce {
        debug_assert_eq!(self.signature, KernelSignature::ArrayI64Reduce);
        unsafe { std::mem::transmute::<*mut libc::c_void, FnArrayI64Reduce>(self.symbol) }
    }

    #[inline]
    pub fn as_array_f64_reduce(&self) -> FnArrayF64Reduce {
        debug_assert_eq!(self.signature, KernelSignature::ArrayF64Reduce);
        unsafe { std::mem::transmute::<*mut libc::c_void, FnArrayF64Reduce>(self.symbol) }
    }

    #[inline]
    pub fn as_array_i64_transform(&self) -> FnArrayI64Transform {
        debug_assert_eq!(self.signature, KernelSignature::ArrayI64Transform);
        unsafe { std::mem::transmute::<*mut libc::c_void, FnArrayI64Transform>(self.symbol) }
    }

    #[inline]
    pub fn as_array_f32_reduce(&self) -> FnArrayF32Reduce {
        debug_assert_eq!(self.signature, KernelSignature::ArrayF32Reduce);
        unsafe { std::mem::transmute::<*mut libc::c_void, FnArrayF32Reduce>(self.symbol) }
    }

    #[inline]
    pub fn as_array_f32_transform(&self) -> FnArrayF32Transform {
        debug_assert_eq!(self.signature, KernelSignature::ArrayF32Transform);
        unsafe { std::mem::transmute::<*mut libc::c_void, FnArrayF32Transform>(self.symbol) }
    }

    #[inline]
    pub fn as_bytes_scan_i64(&self) -> FnBytesScanI64 {
        debug_assert_eq!(self.signature, KernelSignature::BytesScanI64);
        unsafe { std::mem::transmute::<*mut libc::c_void, FnBytesScanI64>(self.symbol) }
    }

    #[inline]
    pub fn as_array_i32_reduce(&self) -> FnArrayI32Reduce {
        debug_assert_eq!(self.signature, KernelSignature::ArrayI32Reduce);
        unsafe { std::mem::transmute::<*mut libc::c_void, FnArrayI32Reduce>(self.symbol) }
    }

    #[inline]
    pub fn as_arena_bytes_transform(&self) -> FnArenaBytesTransform {
        debug_assert_eq!(self.signature, KernelSignature::ArenaBytesTransform);
        unsafe { std::mem::transmute::<*mut libc::c_void, FnArenaBytesTransform>(self.symbol) }
    }

    #[inline]
    pub fn call_scalar_i64(&self, x: i64) -> i64 {
        let f = self.as_scalar_i64();
        unsafe { f(x) }
    }

    #[inline]
    pub fn call_binary_i64(&self, a: i64, b: i64) -> i64 {
        let f = self.as_binary_i64();
        unsafe { f(a, b) }
    }

    #[inline]
    pub fn call_array_i64_reduce(&self, data: &[i64]) -> i64 {
        let f = self.as_array_i64_reduce();
        unsafe { f(data.as_ptr(), data.len() as i64) }
    }

    #[inline]
    pub fn call_array_f64_reduce(&self, data: &[f64]) -> f64 {
        let f = self.as_array_f64_reduce();
        unsafe { f(data.as_ptr(), data.len() as i64) }
    }

    #[inline]
    pub fn call_array_i64_transform(&self, input: &[i64], output: &mut [i64]) {
        assert_eq!(input.len(), output.len());
        let f = self.as_array_i64_transform();
        unsafe { f(input.as_ptr(), output.as_mut_ptr(), input.len() as i64) }
    }

    #[inline]
    pub fn call_array_f32_reduce(&self, data: &[f32]) -> f32 {
        let f = self.as_array_f32_reduce();
        unsafe { f(data.as_ptr(), data.len() as i64) }
    }

    #[inline]
    pub fn call_array_f32_transform(&self, input: &[f32], output: &mut [f32]) {
        assert_eq!(input.len(), output.len());
        let f = self.as_array_f32_transform();
        unsafe { f(input.as_ptr(), output.as_mut_ptr(), input.len() as i64) }
    }

    #[inline]
    pub fn call_bytes_scan_i64(&self, data: &[u8]) -> i64 {
        let f = self.as_bytes_scan_i64();
        unsafe { f(data.as_ptr(), data.len() as i64) }
    }

    #[inline]
    pub fn call_array_i32_reduce(&self, data: &[i32]) -> i64 {
        let f = self.as_array_i32_reduce();
        unsafe { f(data.as_ptr(), data.len() as i64) }
    }

    #[inline]
    pub fn call_arena_bytes_transform(&self, input: &[u8], output: &mut [u8]) -> i64 {
        let f = self.as_arena_bytes_transform();
        unsafe {
            f(
                input.as_ptr(),
                input.len() as i64,
                output.as_mut_ptr(),
                output.len() as i64,
            )
        }
    }
}

fn ensure_c_headers(source: &str) -> String {
    let mut preamble = String::new();
    if !source.contains("<stdint.h>") && !source.contains("\"stdint.h\"") {
        preamble.push_str("#include <stdint.h>\n");
    }
    if !source.contains("<stddef.h>") && !source.contains("\"stddef.h\"") {
        preamble.push_str("#include <stddef.h>\n");
    }
    if preamble.is_empty() {
        source.to_string()
    } else {
        format!("{preamble}{source}")
    }
}

fn last_dlerror() -> String {
    unsafe {
        let ptr = libc::dlerror();
        if ptr.is_null() {
            "unknown dlerror".to_string()
        } else {
            CStr::from_ptr(ptr).to_string_lossy().into_owned()
        }
    }
}
