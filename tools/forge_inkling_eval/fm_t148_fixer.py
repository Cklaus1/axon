#!/usr/bin/env python3
"""Surgical fixes for axon-polyglot ir.rs:

1. Fix `impl SourceLang` — it sits after `pub enum ...` at line 8. Move the enum
   declaration above the impl block so the Rust code parses cleanly.
2. Add `llvm_type_in_module` + `llvm_pointee_type` to `impl PolyType`.
   `llvm_pointee_type` returns `Some("<pointee>")` for `&T` / `ptr` types.
"""
from __future__ import annotations
import re
from pathlib import Path

ROOT = Path(__file__).parent.parent.parent
SRC = ROOT / "crates" / "axon-polyglot" / "src" / "ir.rs"

ORIG = SRC.read_text(encoding="utf-8")

# ── Fix #1: move enum SourceLang above its impl ──────────────────────────────────
enum_re = re.compile(r"pub enum SourceLang \{[\s\S]*?\n\}\n")
impl_re = re.compile(r"impl SourceLang \{[\s\S]*?\n\}\n")

def move_enum_before_impl(text: str) -> str:
    """Reorder so `pub enum ...` comes before `impl ...`."""
    m_enum = enum_re.search(text)
    m_impl = impl_re.search(text)
    if not (m_enum and m_impl):
        return text
    enum_block = m_enum.group(0)
    impl_block = m_impl.group(0)
    if text.find(enum_block) < text.find(impl_block):
        # already correct order
        return text
    # move enum to start of its impl
    impl_start = m_impl.start()
    text = text[:impl_start] + enum_block + text[impl_start:]
    # remove the old enum occurrence
    old_enum_start = text.find(enum_block, impl_start)
    if old_enum_start != impl_start:
        # was duplicated; remove the first one
        text = text.replace(enum_block, "", 1)
    return text

# ── Fix #2: add llvm_type_in_module & llvm_pointee_type ──────────────────────────
NEW_METHODS = '''
    /// Emit the LLVM type string, resolving named structs from `structs`.
    pub fn llvm_type_in_module(self, structs: &[StructDef]) -> String {
        let _ = structs; // no named-string variants to resolve
        self.llvm_type().to_string()
    }

    /// For `PtrI64`, `PtrF64`, `PtrU8`, `Slice*`, `StrSlice`, `PtrStruct` variants:
    /// return `Some(<pointee llvm type>)` as a static str; `None` for non-pointer types.
    pub fn llvm_pointee_type(self) -> Option<&'static str> {
        match self {
            PolyType::PtrI64    => Some("i64"),
            PolyType::PtrF64    => Some("f64"),
            PolyType::PtrU8     => Some("i8"),
            PolyType::PtrI32    => Some("i32"),
            PolyType::PtrF32    => Some("f32"),
            PolyType::PtrArena  => Some("i8"),
            PolyType::StrSlice  => Some("i8"),
            _ => None,
        }
    }
'''

def add_new_methods(text: str) -> str:
    # Skip if the functions already exist
    if "fn llvm_type_in_module(" in text and "fn llvm_pointee_type(" in text:
        return text
    # Insert before the `impl` closing brace of `impl PolyType`
    impl_start = text.find("impl PolyType {")
    if impl_start == -1:
        return text
    # find matching closing brace
    depth = 0
    end = impl_start
    for i, ch in enumerate(text[impl_start:], start=impl_start):
        if ch == '{':
            depth += 1
        elif ch == '}':
            depth -= 1
            if depth == 0:
                end = i
                break
    return text[:end] + NEW_METHODS + text[end:]

out = ORIG
out = move_enum_before_impl(out)
out = add_new_methods(out)
SRC.write_text(out, encoding="utf-8")

print(f"Changed: {out != ORIG}  lines: {len(out.splitlines())}")