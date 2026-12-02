//! Dynamic sandboxed WebAssembly (WASM) & MicroVM plugin primitives (Forge Primitives v2 Pillar 1).
//!
//! Provides a zero-dependency, pure-Rust deterministic WebAssembly MVP binary
//! parser and fuel/memory-metered bytecode interpreter:
//! - Parses real standard WebAssembly binary modules (`\0asm\x01\x00\x00\x00`).
//! - Enforces exact per-instruction fuel metering (`max_steps` -> `BUDGET_EXHAUSTED`),
//!   bounded linear memory (`max_memory_bytes`), deadline, and `CancelToken`.
//! - Allows zero imports, zero syscalls, zero network, and zero clock access.
//! - Verifies `sha256(wasm_bytes) == manifest.reference_implementation().artifact_digest`
//!   at load time and emits a checkable `wasm_execution_certificate` [`ProofWitness`].
//! - Also defines [`MicroVmPluginSpec`] for dynamically mounted hardware-isolated
//!   `linux-microvm-protected` plugins executed via `axon-forge-fabric`.

use std::collections::BTreeMap;
use std::time::Instant;

use serde_json::json;
use sha2::{Digest, Sha256};

use crate::contracts::{Backend, Contract, ExecutionStatus, ForgePrimitiveManifest};
use crate::error::{ForgeError, Result};
use crate::primitive::witness::ProofWitness;
use crate::primitive::{
    Applicability, Bound, Context, ExecutionResult, ForgePrimitive, ResourceEstimate, TypedValue,
};
use crate::proc::CancelToken;

/// Default maximum WebAssembly instructions (fuel) per plugin invocation.
pub const DEFAULT_WASM_MAX_STEPS: u64 = 100_000;
/// Default maximum WebAssembly linear memory in bytes (256 KiB = 4 pages).
pub const DEFAULT_WASM_MAX_MEMORY_BYTES: u64 = 4 * 65_536;
/// Maximum accepted `.wasm` module size in bytes (1 MiB).
pub const MAX_WASM_MODULE_BYTES: usize = 1024 * 1024;

/// A validated, parsed WebAssembly MVP module ready for bounded execution.
#[derive(Debug, Clone)]
pub struct WasmModule {
    types: Vec<FuncType>,
    func_type_indices: Vec<usize>,
    exports: BTreeMap<String, usize>,
    bodies: Vec<FuncBody>,
    initial_memory_pages: u32,
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct FuncType {
    params: Vec<ValType>,
    results: Vec<ValType>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ValType {
    I32,
    I64,
}

#[derive(Debug, Clone)]
struct FuncBody {
    locals: Vec<ValType>,
    code: Vec<u8>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Val {
    I32(i32),
    I64(i64),
}

impl Val {
    fn as_i32(self) -> std::result::Result<i32, String> {
        match self {
            Val::I32(v) => Ok(v),
            Val::I64(_) => Err("type mismatch: expected i32".into()),
        }
    }
    fn as_i64(self) -> std::result::Result<i64, String> {
        match self {
            Val::I64(v) => Ok(v),
            Val::I32(_) => Err("type mismatch: expected i64".into()),
        }
    }
}

struct Reader<'a> {
    buf: &'a [u8],
    pos: usize,
}

impl<'a> Reader<'a> {
    fn new(buf: &'a [u8]) -> Self {
        Self { buf, pos: 0 }
    }
    fn remaining(&self) -> usize {
        self.buf.len().saturating_sub(self.pos)
    }
    fn read_u8(&mut self) -> std::result::Result<u8, String> {
        let b = *self.buf.get(self.pos).ok_or("unexpected EOF")?;
        self.pos += 1;
        Ok(b)
    }
    fn read_bytes(&mut self, n: usize) -> std::result::Result<&'a [u8], String> {
        let end = self.pos.checked_add(n).ok_or("length overflow")?;
        let slice = self.buf.get(self.pos..end).ok_or("unexpected EOF")?;
        self.pos = end;
        Ok(slice)
    }
    fn read_u32_leb(&mut self) -> std::result::Result<u32, String> {
        let mut res = 0u32;
        let mut shift = 0u32;
        for _ in 0..5 {
            let b = self.read_u8()?;
            res |= u32::from(b & 0x7f) << shift;
            if b & 0x80 == 0 {
                return Ok(res);
            }
            shift += 7;
        }
        Err("invalid u32 LEB128".into())
    }
    fn read_i32_leb(&mut self) -> std::result::Result<i32, String> {
        let mut res = 0i32;
        let mut shift = 0u32;
        for _ in 0..5 {
            let b = self.read_u8()?;
            res |= i32::from(b & 0x7f) << shift;
            shift += 7;
            if b & 0x80 == 0 {
                if shift < 32 && (b & 0x40) != 0 {
                    res |= !0i32 << shift;
                }
                return Ok(res);
            }
        }
        Err("invalid i32 LEB128".into())
    }
    fn read_i64_leb(&mut self) -> std::result::Result<i64, String> {
        let mut res = 0i64;
        let mut shift = 0u32;
        for _ in 0..10 {
            let b = self.read_u8()?;
            res |= i64::from(b & 0x7f) << shift;
            shift += 7;
            if b & 0x80 == 0 {
                if shift < 64 && (b & 0x40) != 0 {
                    res |= !0i64 << shift;
                }
                return Ok(res);
            }
        }
        Err("invalid i64 LEB128".into())
    }
    fn read_val_type(&mut self) -> std::result::Result<ValType, String> {
        match self.read_u8()? {
            0x7f => Ok(ValType::I32),
            0x7e => Ok(ValType::I64),
            other => Err(format!("unsupported wasm valtype 0x{other:02x}")),
        }
    }
}

impl WasmModule {
    /// Parse and validate a pure, import-free WebAssembly MVP binary module.
    pub fn parse(bytes: &[u8]) -> std::result::Result<Self, String> {
        if bytes.len() > MAX_WASM_MODULE_BYTES {
            return Err("wasm module exceeds size limit".into());
        }
        let mut r = Reader::new(bytes);
        if r.read_bytes(4)? != b"\0asm" {
            return Err("missing wasm magic \\0asm".into());
        }
        if r.read_bytes(4)? != [1, 0, 0, 0] {
            return Err("unsupported wasm version (expected 1)".into());
        }

        let mut types = Vec::new();
        let mut func_type_indices = Vec::new();
        let mut exports = BTreeMap::new();
        let mut bodies = Vec::new();
        let mut initial_memory_pages = 0u32;

        while r.remaining() > 0 {
            let sec_id = r.read_u8()?;
            let sec_len = r.read_u32_leb()? as usize;
            let sec_bytes = r.read_bytes(sec_len)?;
            let mut sr = Reader::new(sec_bytes);
            match sec_id {
                0 => {} // custom section ignored
                1 => {
                    // Type section
                    let count = sr.read_u32_leb()? as usize;
                    for _ in 0..count {
                        if sr.read_u8()? != 0x60 {
                            return Err("expected functype 0x60".into());
                        }
                        let np = sr.read_u32_leb()? as usize;
                        let mut params = Vec::with_capacity(np);
                        for _ in 0..np {
                            params.push(sr.read_val_type()?);
                        }
                        let nr = sr.read_u32_leb()? as usize;
                        let mut results = Vec::with_capacity(nr);
                        for _ in 0..nr {
                            results.push(sr.read_val_type()?);
                        }
                        types.push(FuncType { params, results });
                    }
                }
                2 => {
                    // Import section: strictly refused in pure deterministic sandbox!
                    let count = sr.read_u32_leb()?;
                    if count > 0 {
                        return Err("wasm imports are forbidden in pure sandbox".into());
                    }
                }
                3 => {
                    // Function section
                    let count = sr.read_u32_leb()? as usize;
                    for _ in 0..count {
                        let idx = sr.read_u32_leb()? as usize;
                        if idx >= types.len() {
                            return Err("function type index out of range".into());
                        }
                        func_type_indices.push(idx);
                    }
                }
                5 => {
                    // Memory section
                    let count = sr.read_u32_leb()?;
                    if count > 1 {
                        return Err("at most one linear memory is supported".into());
                    }
                    if count == 1 {
                        let flags = sr.read_u8()?;
                        initial_memory_pages = sr.read_u32_leb()?;
                        if flags == 1 {
                            let _max_pages = sr.read_u32_leb()?;
                        }
                    }
                }
                7 => {
                    // Export section
                    let count = sr.read_u32_leb()? as usize;
                    for _ in 0..count {
                        let nlen = sr.read_u32_leb()? as usize;
                        let name = std::str::from_utf8(sr.read_bytes(nlen)?)
                            .map_err(|_| "invalid utf8 export name")?
                            .to_string();
                        let kind = sr.read_u8()?;
                        let idx = sr.read_u32_leb()? as usize;
                        if kind == 0 {
                            exports.insert(name, idx);
                        }
                    }
                }
                10 => {
                    // Code section
                    let count = sr.read_u32_leb()? as usize;
                    for _ in 0..count {
                        let blen = sr.read_u32_leb()? as usize;
                        let bbytes = sr.read_bytes(blen)?;
                        let mut br = Reader::new(bbytes);
                        let local_groups = br.read_u32_leb()? as usize;
                        let mut locals = Vec::new();
                        for _ in 0..local_groups {
                            let n = br.read_u32_leb()? as usize;
                            let vt = br.read_val_type()?;
                            for _ in 0..n {
                                locals.push(vt);
                            }
                        }
                        let code = br.read_bytes(br.remaining())?.to_vec();
                        bodies.push(FuncBody { locals, code });
                    }
                }
                other => {
                    return Err(format!("unsupported wasm section id {other}"));
                }
            }
        }

        if func_type_indices.len() != bodies.len() {
            return Err("function/code section count mismatch".into());
        }
        Ok(WasmModule {
            types,
            func_type_indices,
            exports,
            bodies,
            initial_memory_pages,
        })
    }

    /// Return the expected `i64` arity of exported function `name`, if it takes `N` `i64`s and returns `i64`.
    pub fn i64_export_arity(&self, name: &str) -> Option<usize> {
        let &fidx = self.exports.get(name)?;
        let &tidx = self.func_type_indices.get(fidx)?;
        let ft = self.types.get(tidx)?;
        if ft.results == [ValType::I64] && ft.params.iter().all(|&p| p == ValType::I64) {
            Some(ft.params.len())
        } else {
            None
        }
    }

    /// Return whether the module declares linear memory.
    pub fn has_memory(&self) -> bool {
        self.initial_memory_pages > 0
    }

    /// Execute exported `i64` function `name` with bounded fuel, memory, deadline, and cancellation.
    pub fn exec_i64(
        &self,
        name: &str,
        args: &[i64],
        max_steps: u64,
        max_memory_bytes: u64,
        deadline: Instant,
        cancel: &CancelToken,
    ) -> std::result::Result<(i64, u64, u64), WasmTrap> {
        self.exec_i64_with_array(name, args, None, max_steps, max_memory_bytes, deadline, cancel)
    }

    /// Execute exported `i64` function `name`, optionally pre-populating linear memory
    /// at byte offset `0` with little-endian `i64` elements from `initial_array`.
    #[allow(clippy::too_many_arguments)]
    pub fn exec_i64_with_array(
        &self,
        name: &str,
        args: &[i64],
        initial_array: Option<&[i64]>,
        max_steps: u64,
        max_memory_bytes: u64,
        deadline: Instant,
        cancel: &CancelToken,
    ) -> std::result::Result<(i64, u64, u64), WasmTrap> {
        let mem_bytes = u64::from(self.initial_memory_pages) * 65_536;
        if mem_bytes > max_memory_bytes {
            return Err(WasmTrap::MemoryLimit);
        }
        let &fidx = self
            .exports
            .get(name)
            .ok_or_else(|| WasmTrap::Fault(format!("missing export {name}")))?;
        let mut memory = vec![0u8; mem_bytes as usize];
        if let Some(arr) = initial_array {
            let needed = arr
                .len()
                .checked_mul(8)
                .ok_or(WasmTrap::MemoryLimit)?;
            if needed > memory.len() {
                return Err(WasmTrap::MemoryLimit);
            }
            for (i, &v) in arr.iter().enumerate() {
                let off = i * 8;
                memory[off..off + 8].copy_from_slice(&v.to_le_bytes());
            }
        }
        let mut steps = 0u64;
        let vals: Vec<Val> = args.iter().copied().map(Val::I64).collect();
        let ret = self.exec_func(
            fidx,
            &vals,
            &mut memory,
            &mut steps,
            max_steps,
            deadline,
            cancel,
            0,
        )?;
        let out = ret
            .ok_or_else(|| WasmTrap::Fault("function returned no value".into()))?
            .as_i64()
            .map_err(WasmTrap::Fault)?;
        Ok((out, steps, mem_bytes))
    }

    #[allow(clippy::too_many_arguments)]
    fn exec_func(
        &self,
        fidx: usize,
        args: &[Val],
        memory: &mut [u8],
        steps: &mut u64,
        max_steps: u64,
        deadline: Instant,
        cancel: &CancelToken,
        depth: usize,
    ) -> std::result::Result<Option<Val>, WasmTrap> {
        if depth > 64 {
            return Err(WasmTrap::Fault("call stack overflow".into()));
        }
        let ft = &self.types[self.func_type_indices[fidx]];
        let body = &self.bodies[fidx];
        if args.len() != ft.params.len() {
            return Err(WasmTrap::Fault("arity mismatch".into()));
        }
        let mut locals = Vec::with_capacity(args.len() + body.locals.len());
        locals.extend_from_slice(args);
        for vt in &body.locals {
            locals.push(match vt {
                ValType::I32 => Val::I32(0),
                ValType::I64 => Val::I64(0),
            });
        }

        // Pre-scan structured control flow targets (block/loop/if/else/end).
        let targets = build_control_map(&body.code).map_err(WasmTrap::Fault)?;

        #[derive(Clone, Copy)]
        enum FrameKind {
            Block,
            Loop,
            If,
        }
        struct Frame {
            kind: FrameKind,
            start_pc: usize,
            end_pc: usize,
        }

        let mut stack: Vec<Val> = Vec::new();
        let mut frames: Vec<Frame> = Vec::new();
        let mut r = Reader::new(&body.code);

        while r.remaining() > 0 {
            if cancel.is_cancelled() {
                return Err(WasmTrap::Cancelled);
            }
            if *steps % 128 == 0 && Instant::now() >= deadline {
                return Err(WasmTrap::Timeout);
            }
            if *steps >= max_steps {
                return Err(WasmTrap::FuelExhausted);
            }
            let op_pc = r.pos;
            let op = r.read_u8().map_err(WasmTrap::Fault)?;
            *steps += 1;

            match op {
                0x00 => return Err(WasmTrap::Fault("unreachable".into())),
                0x01 => {} // nop
                0x02 => {
                    // block
                    let _bt = r.read_u8().map_err(WasmTrap::Fault)?;
                    let end_pc = *targets
                        .end_of
                        .get(&op_pc)
                        .ok_or_else(|| WasmTrap::Fault("malformed block".into()))?;
                    frames.push(Frame {
                        kind: FrameKind::Block,
                        start_pc: r.pos,
                        end_pc,
                    });
                }
                0x03 => {
                    // loop
                    let _bt = r.read_u8().map_err(WasmTrap::Fault)?;
                    let end_pc = *targets
                        .end_of
                        .get(&op_pc)
                        .ok_or_else(|| WasmTrap::Fault("malformed loop".into()))?;
                    frames.push(Frame {
                        kind: FrameKind::Loop,
                        start_pc: r.pos,
                        end_pc,
                    });
                }
                0x04 => {
                    // if
                    let _bt = r.read_u8().map_err(WasmTrap::Fault)?;
                    let cond = pop_val(&mut stack)?.as_i32().map_err(WasmTrap::Fault)?;
                    let end_pc = *targets
                        .end_of
                        .get(&op_pc)
                        .ok_or_else(|| WasmTrap::Fault("malformed if".into()))?;
                    if cond != 0 {
                        frames.push(Frame {
                            kind: FrameKind::If,
                            start_pc: r.pos,
                            end_pc,
                        });
                    } else if let Some(&else_pc) = targets.else_of.get(&op_pc) {
                        frames.push(Frame {
                            kind: FrameKind::If,
                            start_pc: else_pc + 1,
                            end_pc,
                        });
                        r.pos = else_pc + 1;
                    } else {
                        r.pos = end_pc + 1;
                    }
                }
                0x05 => {
                    // else (reached from end of true-arm -> jump past end)
                    let f = frames
                        .pop()
                        .ok_or_else(|| WasmTrap::Fault("stray else".into()))?;
                    r.pos = f.end_pc + 1;
                }
                0x0b => {
                    // end
                    if frames.pop().is_none() {
                        break;
                    }
                }
                0x0c | 0x0d => {
                    // br / br_if
                    let rel = r.read_u32_leb().map_err(WasmTrap::Fault)? as usize;
                    let take = if op == 0x0d {
                        pop_val(&mut stack)?.as_i32().map_err(WasmTrap::Fault)? != 0
                    } else {
                        true
                    };
                    if take {
                        if rel == frames.len() {
                            break;
                        }
                        if rel > frames.len() {
                            return Err(WasmTrap::Fault("branch depth out of range".into()));
                        }
                        let keep = frames.len() - 1 - rel;
                        let target_frame = &frames[keep];
                        match target_frame.kind {
                            FrameKind::Loop => {
                                let pc = target_frame.start_pc;
                                frames.truncate(keep + 1);
                                r.pos = pc;
                            }
                            FrameKind::Block | FrameKind::If => {
                                let pc = target_frame.end_pc + 1;
                                frames.truncate(keep);
                                r.pos = pc;
                            }
                        }
                    }
                }
                0x0f => break, // return
                0x10 => {
                    // call
                    let callee = r.read_u32_leb().map_err(WasmTrap::Fault)? as usize;
                    if callee >= self.func_type_indices.len() {
                        return Err(WasmTrap::Fault("callee index out of range".into()));
                    }
                    let c_arity = self.types[self.func_type_indices[callee]].params.len();
                    if stack.len() < c_arity {
                        return Err(WasmTrap::Fault("stack underflow on call".into()));
                    }
                    let split = stack.len() - c_arity;
                    let c_args = stack.split_off(split);
                    if let Some(v) = self.exec_func(
                        callee,
                        &c_args,
                        memory,
                        steps,
                        max_steps,
                        deadline,
                        cancel,
                        depth + 1,
                    )? {
                        stack.push(v);
                    }
                }
                0x1a => {
                    let _ = pop_val(&mut stack)?;
                }
                0x1b => {
                    // select
                    let c = pop_val(&mut stack)?.as_i32().map_err(WasmTrap::Fault)?;
                    let v2 = pop_val(&mut stack)?;
                    let v1 = pop_val(&mut stack)?;
                    stack.push(if c != 0 { v1 } else { v2 });
                }
                0x20 => {
                    // local.get
                    let idx = r.read_u32_leb().map_err(WasmTrap::Fault)? as usize;
                    let v = *locals
                        .get(idx)
                        .ok_or_else(|| WasmTrap::Fault("local index out of range".into()))?;
                    stack.push(v);
                }
                0x21 => {
                    // local.set
                    let idx = r.read_u32_leb().map_err(WasmTrap::Fault)? as usize;
                    let v = pop_val(&mut stack)?;
                    *locals
                        .get_mut(idx)
                        .ok_or_else(|| WasmTrap::Fault("local index out of range".into()))? = v;
                }
                0x22 => {
                    // local.tee
                    let idx = r.read_u32_leb().map_err(WasmTrap::Fault)? as usize;
                    let v = *stack
                        .last()
                        .ok_or_else(|| WasmTrap::Fault("stack underflow".into()))?;
                    *locals
                        .get_mut(idx)
                        .ok_or_else(|| WasmTrap::Fault("local index out of range".into()))? = v;
                }
                0x28 | 0x29 => {
                    // i32.load / i64.load
                    let _align = r.read_u32_leb().map_err(WasmTrap::Fault)?;
                    let offset = r.read_u32_leb().map_err(WasmTrap::Fault)? as usize;
                    let base = pop_val(&mut stack)?.as_i32().map_err(WasmTrap::Fault)? as u32 as usize;
                    let addr = base.checked_add(offset).ok_or(WasmTrap::MemoryLimit)?;
                    if op == 0x28 {
                        let slice = memory.get(addr..addr + 4).ok_or(WasmTrap::MemoryLimit)?;
                        stack.push(Val::I32(i32::from_le_bytes(slice.try_into().unwrap())));
                    } else {
                        let slice = memory.get(addr..addr + 8).ok_or(WasmTrap::MemoryLimit)?;
                        stack.push(Val::I64(i64::from_le_bytes(slice.try_into().unwrap())));
                    }
                }
                0x36 | 0x37 => {
                    // i32.store / i64.store
                    let _align = r.read_u32_leb().map_err(WasmTrap::Fault)?;
                    let offset = r.read_u32_leb().map_err(WasmTrap::Fault)? as usize;
                    let val = pop_val(&mut stack)?;
                    let base = pop_val(&mut stack)?.as_i32().map_err(WasmTrap::Fault)? as u32 as usize;
                    let addr = base.checked_add(offset).ok_or(WasmTrap::MemoryLimit)?;
                    if op == 0x36 {
                        let v = val.as_i32().map_err(WasmTrap::Fault)?;
                        let slice = memory.get_mut(addr..addr + 4).ok_or(WasmTrap::MemoryLimit)?;
                        slice.copy_from_slice(&v.to_le_bytes());
                    } else {
                        let v = val.as_i64().map_err(WasmTrap::Fault)?;
                        let slice = memory.get_mut(addr..addr + 8).ok_or(WasmTrap::MemoryLimit)?;
                        slice.copy_from_slice(&v.to_le_bytes());
                    }
                }
                0x41 => {
                    let v = r.read_i32_leb().map_err(WasmTrap::Fault)?;
                    stack.push(Val::I32(v));
                }
                0x42 => {
                    let v = r.read_i64_leb().map_err(WasmTrap::Fault)?;
                    stack.push(Val::I64(v));
                }
                // i32 comparisons & arithmetic
                0x45 => {
                    let a = pop_val(&mut stack)?.as_i32().map_err(WasmTrap::Fault)?;
                    stack.push(Val::I32(i32::from(a == 0)));
                }
                0x46..=0x4f => {
                    let b = pop_val(&mut stack)?.as_i32().map_err(WasmTrap::Fault)?;
                    let a = pop_val(&mut stack)?.as_i32().map_err(WasmTrap::Fault)?;
                    let res = match op {
                        0x46 => a == b,
                        0x47 => a != b,
                        0x48 => a < b,
                        0x49 => (a as u32) < (b as u32),
                        0x4a => a > b,
                        0x4b => (a as u32) > (b as u32),
                        0x4c => a <= b,
                        0x4d => (a as u32) <= (b as u32),
                        0x4e => a >= b,
                        0x4f => (a as u32) >= (b as u32),
                        _ => unreachable!(),
                    };
                    stack.push(Val::I32(i32::from(res)));
                }
                0x6a..=0x6c => {
                    let b = pop_val(&mut stack)?.as_i32().map_err(WasmTrap::Fault)?;
                    let a = pop_val(&mut stack)?.as_i32().map_err(WasmTrap::Fault)?;
                    let v = match op {
                        0x6a => a.wrapping_add(b),
                        0x6b => a.wrapping_sub(b),
                        0x6c => a.wrapping_mul(b),
                        _ => unreachable!(),
                    };
                    stack.push(Val::I32(v));
                }
                // i64 comparisons
                0x50 => {
                    let a = pop_val(&mut stack)?.as_i64().map_err(WasmTrap::Fault)?;
                    stack.push(Val::I32(i32::from(a == 0)));
                }
                0x51..=0x5a => {
                    let b = pop_val(&mut stack)?.as_i64().map_err(WasmTrap::Fault)?;
                    let a = pop_val(&mut stack)?.as_i64().map_err(WasmTrap::Fault)?;
                    let res = match op {
                        0x51 => a == b,
                        0x52 => a != b,
                        0x53 => a < b,
                        0x54 => (a as u64) < (b as u64),
                        0x55 => a > b,
                        0x56 => (a as u64) > (b as u64),
                        0x57 => a <= b,
                        0x58 => (a as u64) <= (b as u64),
                        0x59 => a >= b,
                        0x5a => (a as u64) >= (b as u64),
                        _ => unreachable!(),
                    };
                    stack.push(Val::I32(i32::from(res)));
                }
                // i64 arithmetic & bitwise
                0x7c..=0x88 => {
                    let b = pop_val(&mut stack)?.as_i64().map_err(WasmTrap::Fault)?;
                    let a = pop_val(&mut stack)?.as_i64().map_err(WasmTrap::Fault)?;
                    let v = match op {
                        0x7c => a.wrapping_add(b),
                        0x7d => a.wrapping_sub(b),
                        0x7e => a.wrapping_mul(b),
                        0x7f => {
                            if b == 0 || (a == i64::MIN && b == -1) {
                                return Err(WasmTrap::Fault("integer divide trap".into()));
                            }
                            a / b
                        }
                        0x80 => {
                            if b == 0 {
                                return Err(WasmTrap::Fault("integer divide by zero".into()));
                            }
                            ((a as u64) / (b as u64)) as i64
                        }
                        0x81 => {
                            if b == 0 {
                                return Err(WasmTrap::Fault("integer rem by zero".into()));
                            }
                            if a == i64::MIN && b == -1 {
                                0
                            } else {
                                a % b
                            }
                        }
                        0x82 => {
                            if b == 0 {
                                return Err(WasmTrap::Fault("integer rem_u by zero".into()));
                            }
                            ((a as u64) % (b as u64)) as i64
                        }
                        0x83 => a & b,
                        0x84 => a | b,
                        0x85 => a ^ b,
                        0x86 => a.wrapping_shl(b as u32),
                        0x87 => a.wrapping_shr(b as u32),
                        0x88 => ((a as u64).wrapping_shr(b as u32)) as i64,
                        _ => unreachable!(),
                    };
                    stack.push(Val::I64(v));
                }
                0x71..=0x73 => {
                    let b = pop_val(&mut stack)?.as_i32().map_err(WasmTrap::Fault)?;
                    let a = pop_val(&mut stack)?.as_i32().map_err(WasmTrap::Fault)?;
                    let v = match op {
                        0x71 => a & b,
                        0x72 => a | b,
                        0x73 => a ^ b,
                        _ => unreachable!(),
                    };
                    stack.push(Val::I32(v));
                }
                0xa7 => {
                    let a = pop_val(&mut stack)?.as_i64().map_err(WasmTrap::Fault)?;
                    stack.push(Val::I32(a as i32));
                }
                0xac => {
                    let a = pop_val(&mut stack)?.as_i32().map_err(WasmTrap::Fault)?;
                    stack.push(Val::I64(i64::from(a)));
                }
                0xad => {
                    let a = pop_val(&mut stack)?.as_i32().map_err(WasmTrap::Fault)?;
                    stack.push(Val::I64(i64::from(a as u32)));
                }
                other => {
                    return Err(WasmTrap::Fault(format!(
                        "unsupported wasm opcode 0x{other:02x} at pc {op_pc}"
                    )));
                }
            }
        }

        if ft.results.is_empty() {
            Ok(None)
        } else {
            Ok(Some(pop_val(&mut stack)?))
        }
    }
}

fn pop_val(stack: &mut Vec<Val>) -> std::result::Result<Val, WasmTrap> {
    stack
        .pop()
        .ok_or_else(|| WasmTrap::Fault("stack underflow".into()))
}

struct ControlMap {
    end_of: BTreeMap<usize, usize>,
    else_of: BTreeMap<usize, usize>,
}

fn build_control_map(code: &[u8]) -> std::result::Result<ControlMap, String> {
    let mut end_of = BTreeMap::new();
    let mut else_of = BTreeMap::new();
    let mut open: Vec<usize> = Vec::new();
    let mut r = Reader::new(code);
    while r.remaining() > 0 {
        let pc = r.pos;
        let op = r.read_u8()?;
        match op {
            0x02 | 0x03 | 0x04 => {
                let _bt = r.read_u8()?;
                open.push(pc);
            }
            0x05 => {
                if let Some(&if_pc) = open.last() {
                    else_of.insert(if_pc, pc);
                } else {
                    return Err("else without matching if".into());
                }
            }
            0x0b => {
                if let Some(start_pc) = open.pop() {
                    end_of.insert(start_pc, pc);
                }
            }
            0x0c | 0x0d | 0x10 | 0x20 | 0x21 | 0x22 => {
                let _ = r.read_u32_leb()?;
            }
            0x28 | 0x29 | 0x36 | 0x37 => {
                let _ = r.read_u32_leb()?;
                let _ = r.read_u32_leb()?;
            }
            0x41 => {
                let _ = r.read_i32_leb()?;
            }
            0x42 => {
                let _ = r.read_i64_leb()?;
            }
            _ => {}
        }
    }
    if !open.is_empty() {
        return Err("unclosed control block".into());
    }
    Ok(ControlMap { end_of, else_of })
}

/// Reason a bounded WebAssembly execution stopped without a value.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum WasmTrap {
    FuelExhausted,
    MemoryLimit,
    Timeout,
    Cancelled,
    Fault(String),
}

/// Dynamically loaded, content-addressed WebAssembly Forge Primitive plugin.
#[derive(Debug, Clone)]
pub struct WasmPluginPrimitive {
    manifest: ForgePrimitiveManifest,
    module: WasmModule,
    export_name: String,
    arity: usize,
    artifact_digest: String,
    max_steps: u64,
    max_memory_bytes: u64,
}

impl WasmPluginPrimitive {
    /// Load and verify a dynamic WASM plugin against its `ForgePrimitiveManifest`.
    pub fn load(
        manifest: ForgePrimitiveManifest,
        wasm_bytes: &[u8],
        max_steps: u64,
        max_memory_bytes: u64,
    ) -> Result<Self> {
        const OP: &str = "primitive.wasm.load";
        manifest.check()?;
        let reference = manifest.reference_implementation().ok_or_else(|| {
            ForgeError::refused(OP, "reference_implementation_id", "missing reference implementation")
        })?;
        if reference.backend != Backend::Wasm {
            return Err(ForgeError::refused(
                OP,
                "backend",
                format!("expected wasm backend, found {}", reference.backend),
            ));
        }
        let actual = format!("sha256:{:x}", Sha256::digest(wasm_bytes));
        if actual != reference.artifact_digest {
            return Err(ForgeError::refused(
                OP,
                "artifact_digest",
                format!(
                    "manifest pins {}, wasm bytes digest to {actual}",
                    reference.artifact_digest
                ),
            ));
        }
        let module = WasmModule::parse(wasm_bytes)
            .map_err(|e| ForgeError::refused(OP, "wasm_bytes", e))?;
        let arity = module.i64_export_arity("run").ok_or_else(|| {
            ForgeError::refused(
                OP,
                "export",
                "wasm module must export `run(i64, ...) -> i64`",
            )
        })?;
        Ok(Self {
            manifest,
            module,
            export_name: "run".into(),
            arity,
            artifact_digest: actual,
            max_steps,
            max_memory_bytes,
        })
    }

    /// Number of `i64` arguments expected in `{"args": [...]}` (or `1 + extra` for array modules).
    pub fn arity(&self) -> usize {
        self.arity
    }

    /// Underlying validated WebAssembly module.
    pub fn module(&self) -> &WasmModule {
        &self.module
    }
}

fn parse_wasm_input(
    input: &TypedValue,
    expected_arity: usize,
    has_memory: bool,
) -> Option<(Vec<i64>, Option<Vec<i64>>)> {
    let TypedValue::Record(map) = input else {
        return None;
    };
    if let Some(arr_tv) = map.get("array") {
        if !has_memory {
            return None;
        }
        let TypedValue::List(arr_items) = arr_tv else {
            return None;
        };
        let mut arr = Vec::with_capacity(arr_items.len());
        for it in arr_items {
            let TypedValue::Integer(n) = it else {
                return None;
            };
            arr.push(*n);
        }
        let mut args = vec![arr.len() as i64];
        if let Some(extra_tv) = map.get("args") {
            if map.len() != 2 {
                return None;
            }
            let TypedValue::List(extra_items) = extra_tv else {
                return None;
            };
            for it in extra_items {
                let TypedValue::Integer(n) = it else {
                    return None;
                };
                args.push(*n);
            }
        } else if map.len() != 1 {
            return None;
        }
        if args.len() != expected_arity {
            return None;
        }
        return Some((args, Some(arr)));
    }
    if map.len() != 1 {
        return None;
    }
    let TypedValue::List(items) = map.get("args")? else {
        return None;
    };
    if items.len() != expected_arity {
        return None;
    }
    let mut args = Vec::with_capacity(expected_arity);
    for it in items {
        let TypedValue::Integer(n) = it else {
            return None;
        };
        args.push(*n);
    }
    Some((args, None))
}

impl ForgePrimitive for WasmPluginPrimitive {
    fn manifest(&self) -> &ForgePrimitiveManifest {
        &self.manifest
    }

    fn supports(&self, input: &TypedValue, _context: &Context) -> Applicability {
        if parse_wasm_input(input, self.arity, self.module.has_memory()).is_some() {
            Applicability::Applicable
        } else {
            Applicability::Unsupported
        }
    }

    fn estimate(&self, input: &TypedValue, context: &Context) -> ResourceEstimate {
        match self.supports(input, context) {
            Applicability::Applicable => ResourceEstimate {
                worst_case_steps: Bound::Declared(self.max_steps),
                worst_case_bytes: Bound::Declared(self.max_memory_bytes),
            },
            _ => ResourceEstimate::undeclared("input is outside the WASM plugin domain"),
        }
    }

    fn execute(
        &self,
        input: &TypedValue,
        context: &Context,
        cancellation: &CancelToken,
    ) -> ExecutionResult {
        let cap = self.manifest.capability_revision();
        let impl_id = context
            .implementation_id
            .clone()
            .unwrap_or_else(|| self.manifest.reference_implementation_id.clone());
        let fail = |status: ExecutionStatus, reason: String| ExecutionResult {
            status,
            output: None,
            capability: cap.clone(),
            implementation_id: impl_id.clone(),
            steps_used: 0,
            seed: None,
            execution_receipt_ref: None,
            witness: None,
            reason: Some(reason),
        };
        if cancellation.is_cancelled() {
            return fail(ExecutionStatus::Cancelled, "cancelled before wasm run".into());
        }
        let Some((args, initial_array)) =
            parse_wasm_input(input, self.arity, self.module.has_memory())
        else {
            return fail(ExecutionStatus::Unsupported, "the guard answered unsupported".into());
        };
        match self.module.exec_i64_with_array(
            &self.export_name,
            &args,
            initial_array.as_deref(),
            self.max_steps,
            self.max_memory_bytes,
            context.deadline,
            cancellation,
        ) {
            Ok((val, steps_used, mem_bytes)) => {
                let mut rec = BTreeMap::new();
                rec.insert("result".into(), TypedValue::Integer(val));
                rec.insert("steps_used".into(), TypedValue::Integer(steps_used as i64));
                rec.insert("memory_bytes".into(), TypedValue::Integer(mem_bytes as i64));
                let out_tv = TypedValue::Record(rec);
                let in_digest = format!(
                    "sha256:{:x}",
                    Sha256::digest(
                        axon_canonical::canonical_bytes(&input.to_json()).unwrap_or_default()
                    )
                );
                let out_digest = format!(
                    "sha256:{:x}",
                    Sha256::digest(
                        axon_canonical::canonical_bytes(&out_tv.to_json()).unwrap_or_default()
                    )
                );
                let witness = ProofWitness::build(
                    cap.to_string(),
                    "wasm_execution_certificate",
                    json!({
                        "artifact_digest": self.artifact_digest,
                        "input_digest": in_digest,
                        "output_digest": out_digest,
                        "steps_used": steps_used,
                        "max_steps": self.max_steps,
                        "memory_bytes": mem_bytes,
                        "max_memory_bytes": self.max_memory_bytes,
                    }),
                );
                ExecutionResult {
                    status: ExecutionStatus::Success,
                    output: Some(out_tv),
                    capability: cap,
                    implementation_id: impl_id,
                    steps_used,
                    seed: None,
                    execution_receipt_ref: None,
                    witness: Some(witness),
                    reason: None,
                }
            }
            Err(WasmTrap::FuelExhausted) => {
                fail(ExecutionStatus::Error, "budget_exhausted: wasm fuel exhausted".into())
            }
            Err(WasmTrap::MemoryLimit) => {
                fail(ExecutionStatus::Error, "budget_exhausted: wasm memory bound exceeded".into())
            }
            Err(WasmTrap::Timeout) => fail(ExecutionStatus::Timeout, "wasm deadline elapsed".into()),
            Err(WasmTrap::Cancelled) => {
                fail(ExecutionStatus::Cancelled, "wasm execution cancelled".into())
            }
            Err(WasmTrap::Fault(msg)) => fail(ExecutionStatus::Error, msg),
        }
    }
}

/// Typed specification for dynamically mounting a hardware-isolated
/// `linux-microvm-protected` Forge Primitive plugin over `axon-forge-fabric`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MicroVmPluginSpec {
    pub capability: String,
    pub manifest_ref: String,
    pub workspace_version_ref: String,
    pub check_id: String,
    pub max_wall_ms: u64,
    pub max_memory_bytes: u64,
}

impl MicroVmPluginSpec {
    /// Serialize the microVM plugin binding spec as canonical JSON.
    pub fn to_value(&self) -> serde_json::Value {
        json!({
            "schema": "forge.intel.microvm-plugin-spec/1",
            "capability": self.capability,
            "manifest_ref": self.manifest_ref,
            "workspace_version_ref": self.workspace_version_ref,
            "check_id": self.check_id,
            "isolation_profile": "linux-microvm-protected",
            "max_wall_ms": self.max_wall_ms,
            "max_memory_bytes": self.max_memory_bytes,
            "is_admission": false,
        })
    }
}
