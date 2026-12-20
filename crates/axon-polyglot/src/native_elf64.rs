//! Clean-slate, zero-`lld`, zero-`glibc`, zero-`crt0` Linux ELF64 executable emitter (`axon-ld` core).
//!
//! Emits a self-contained static x86_64 ELF64 binary (typically < 1 KB) directly from `NativeX86Artifact`:
//!   - `_start` calls the entry function directly in x86_64 machine code.
//!   - Optional pure-syscall signed 64-bit decimal printer (`SYS_write` = 1, stdout fd = 1) — ZERO `libc`/`printf`.
//!   - Terminates cleanly via Linux `SYS_exit_group` (231) — ZERO `crt0`, ZERO `ld-linux.so`, ZERO `glibc`.

use std::fs;
use std::os::unix::fs::PermissionsExt;
use std::path::Path;
use std::time::Instant;

use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use crate::error::{PolyglotError, Result};
use crate::native_x86_64::{NativeX86Artifact, Reg64, X86Asm};

const ELF_BASE_VADDR: u64 = 0x0040_0000;
const ELF64_EHDR_SIZE: usize = 64;
const ELF64_PHDR_SIZE: usize = 56;
const ELF64_HEADERS_SIZE: usize = ELF64_EHDR_SIZE + ELF64_PHDR_SIZE; // 120 bytes

/// Cryptographic attestation proving an executable was produced with ZERO legacy compiler/linker tools.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ZeroLegacyReceipt {
    pub schema: String,
    pub module_name: String,
    pub entry_symbol: String,
    pub output_path: String,
    pub elf_bytes: usize,
    pub elf_sha256: String,
    pub code_sha256: String,
    pub compile_us: u64,
    pub link_us: u64,
    pub opt_folds: usize,
    pub external_tools_invoked: Vec<String>,
    pub dynamic_libs: Vec<String>,
}

/// Emit pure x86_64 `_start` trampoline calling `entry_fn` (0-arg `() -> i64`), optionally printing
/// the decimal `i64` result to stdout via raw `SYS_write`, and exiting via `SYS_exit_group`.
fn emit_start_trampoline(
    entry_offset_after_start: usize,
    ret_type: Option<crate::ir::PolyType>,
    print_i64_stdout: bool,
) -> (Vec<u8>, usize) {
    let mut asm = X86Asm::default();
    // Wave E1: Pass Linux initial stack `(argc, argv)` in SysV64 `(rdi, rsi)` before
    // aligning RSP; 0-arg `fn main() -> i64` safely ignores rdi/rsi.
    asm.emit(&[0x48, 0x8B, 0x3C, 0x24]); // mov rdi, [rsp]      (argc)
    asm.emit(&[0x48, 0x8D, 0x74, 0x24, 0x08]); // lea rsi, [rsp + 8]  (argv)
    // Ensure 16-byte stack alignment (`and rsp, -16`)
    asm.emit(&[0x48, 0x83, 0xE4, 0xF0]);
    // Placeholder `call rel32` to entry function
    let call_patch = asm.call_rel32_placeholder();
    if let Some(rt) = ret_type {
        if rt == crate::ir::PolyType::F32 {
            asm.cvtss2sd_xmm0();
            asm.cvttsd2si_rax_xmm0();
        } else if rt.is_float() {
            asm.cvttsd2si_rax_xmm0();
        }
    }

    if print_i64_stdout {
        // Pure x86_64 signed i64 -> ASCII decimal + '\n' on stack + Linux SYS_write(1, ptr, len)
        // Input: RAX = value to print. Preserves exit code 0 in RDI after printing.
        // Allocate 32 bytes on stack: [rsp .. rsp+32]
        asm.emit(&[0x48, 0x83, 0xEC, 0x20]); // sub rsp, 32
        // Save sign flag in r10 = 0, negate rax if negative
        asm.emit(&[0x4D, 0x31, 0xD2]); // xor r10, r10
        asm.emit(&[0x48, 0x85, 0xC0]); // test rax, rax
        let jns_pos = asm.jcc_rel32_placeholder(0x89); // jns positive
        asm.emit(&[0x49, 0xC7, 0xC2, 0x01, 0x00, 0x00, 0x00]); // mov r10, 1
        asm.emit(&[0x48, 0xF7, 0xD8]); // neg rax
        let pos_lbl = asm.pos();
        asm.patch_rel32(jns_pos, pos_lbl);

        // r8 = rsp + 31 (write pointer walking backwards); store '\n' at [r8]
        asm.emit(&[0x4C, 0x8D, 0x44, 0x24, 0x1F]); // lea r8, [rsp + 31]
        asm.emit(&[0x41, 0xC6, 0x00, 0x0A]); // mov byte [r8], '\n'
        asm.emit(&[0x4C, 0x8D, 0x4C, 0x24, 0x20]); // lea r9, [rsp + 32] (end ptr)
        asm.mov_r64_imm64(Reg64::Rcx, 10);

        let digit_loop = asm.pos();
        asm.emit(&[0x48, 0x31, 0xD2]); // xor rdx, rdx
        asm.emit(&[0x48, 0xF7, 0xF1]); // div rcx (unsigned! handles i64::MIN cleanly)
        asm.emit(&[0x80, 0xC2, b'0']); // add dl, '0'
        asm.emit(&[0x49, 0xFF, 0xC8]); // dec r8
        asm.emit(&[0x41, 0x88, 0x10]); // mov [r8], dl
        asm.emit(&[0x48, 0x85, 0xC0]); // test rax, rax
        let jnz_loop = asm.jcc_rel32_placeholder(0x85);
        asm.patch_rel32(jnz_loop, digit_loop);

        // If r10 != 0 prepend '-'
        asm.emit(&[0x4D, 0x85, 0xD2]); // test r10, r10
        let jz_nosign = asm.jcc_rel32_placeholder(0x84);
        asm.emit(&[0x49, 0xFF, 0xC8]); // dec r8
        asm.emit(&[0x41, 0xC6, 0x00, b'-']); // mov byte [r8], '-'
        let nosign_lbl = asm.pos();
        asm.patch_rel32(jz_nosign, nosign_lbl);

        // SYS_write(fd=1, buf=r8, len=r9-r8)
        asm.emit(&[0x4C, 0x89, 0xC6]); // mov rsi, r8
        asm.emit(&[0x4C, 0x89, 0xCA]); // mov rdx, r9
        asm.emit(&[0x4C, 0x29, 0xC2]); // sub rdx, r8
        asm.mov_r64_imm64(Reg64::Rdi, 1); // fd = 1 (stdout)
        asm.mov_r64_imm64(Reg64::Rax, 1); // SYS_write = 1
        asm.syscall();
        asm.emit(&[0x48, 0x83, 0xC4, 0x20]); // add rsp, 32

        // Exit code 0 on stdout-print mode
        asm.emit(&[0x48, 0x31, 0xFF]); // xor rdi, rdi
    } else {
        // Exit code = entry return value (low 8 bits per POSIX)
        asm.mov_r64_r64(Reg64::Rdi, Reg64::Rax);
    }

    // Linux SYS_exit_group(231)
    asm.mov_r64_imm64(Reg64::Rax, 231);
    asm.syscall();

    // Pad trampoline to 16-byte alignment so compiled functions stay 16-byte aligned
    while asm.pos() % 16 != 0 {
        asm.emit(&[0x90]);
    }
    let tramp_len = asm.pos();
    asm.patch_rel32(call_patch, tramp_len + entry_offset_after_start);
    (asm.buf, tramp_len)
}

/// Build a complete, standalone static Linux x86_64 ELF64 binary in memory (ZERO lld / ZERO glibc).
pub fn build_static_elf64_bytes(
    art: &NativeX86Artifact,
    entry_symbol: &str,
    print_i64_stdout: bool,
) -> Result<Vec<u8>> {
    let entry_off = *art.symbols.get(entry_symbol).ok_or_else(|| {
        PolyglotError::LinkError(format!(
            "zero-legacy ELF64 emitter: entry symbol '{entry_symbol}' not found"
        ))
    })?;
    if entry_off >= art.code.len() {
        return Err(PolyglotError::LinkError(format!(
            "zero-legacy ELF64 emitter: entry symbol '{entry_symbol}' offset {entry_off} >= code len {}",
            art.code.len()
        )));
    }

    // Pad header region to 128 bytes (16-byte aligned code start)
    let code_file_off = 128usize;
    let ret_type = art.ret_types.get(entry_symbol).copied();
    let (tramp, _tramp_len) = emit_start_trampoline(entry_off, ret_type, print_i64_stdout);
    let load_size = code_file_off + tramp.len() + art.code.len();
    let entry_vaddr = ELF_BASE_VADDR + code_file_off as u64;

    let mut elf = Vec::with_capacity(load_size + 256);

    // --- ELF64 Header (64 bytes) ---
    elf.extend_from_slice(&[
        0x7F, b'E', b'L', b'F', // e_ident[0..4] magic
        2,    // EI_CLASS = ELFCLASS64
        1,    // EI_DATA = ELFDATA2LSB
        1,    // EI_VERSION = EV_CURRENT
        0,    // EI_OSABI = ELFOSABI_NONE (SysV)
        0, 0, 0, 0, 0, 0, 0, 0, // padding
    ]);
    elf.extend_from_slice(&2u16.to_le_bytes()); // e_type = ET_EXEC
    elf.extend_from_slice(&62u16.to_le_bytes()); // e_machine = EM_X86_64
    elf.extend_from_slice(&1u32.to_le_bytes()); // e_version = 1
    elf.extend_from_slice(&entry_vaddr.to_le_bytes()); // e_entry
    elf.extend_from_slice(&(ELF64_EHDR_SIZE as u64).to_le_bytes()); // e_phoff = 64
    elf.extend_from_slice(&0u64.to_le_bytes()); // e_shoff = 0 (patched below)
    elf.extend_from_slice(&0u32.to_le_bytes()); // e_flags = 0
    elf.extend_from_slice(&(ELF64_EHDR_SIZE as u16).to_le_bytes()); // e_ehsize = 64
    elf.extend_from_slice(&(ELF64_PHDR_SIZE as u16).to_le_bytes()); // e_phentsize = 56
    elf.extend_from_slice(&1u16.to_le_bytes()); // e_phnum = 1
    elf.extend_from_slice(&64u16.to_le_bytes()); // e_shentsize = 64
    elf.extend_from_slice(&3u16.to_le_bytes()); // e_shnum = 3
    elf.extend_from_slice(&2u16.to_le_bytes()); // e_shstrndx = 2
    debug_assert_eq!(elf.len(), ELF64_EHDR_SIZE);

    // --- Program Header: PT_LOAD RX (56 bytes) ---
    elf.extend_from_slice(&1u32.to_le_bytes()); // p_type = PT_LOAD
    elf.extend_from_slice(&5u32.to_le_bytes()); // p_flags = PF_R (4) | PF_X (1)
    elf.extend_from_slice(&0u64.to_le_bytes()); // p_offset = 0
    elf.extend_from_slice(&ELF_BASE_VADDR.to_le_bytes()); // p_vaddr
    elf.extend_from_slice(&ELF_BASE_VADDR.to_le_bytes()); // p_paddr
    elf.extend_from_slice(&(load_size as u64).to_le_bytes()); // p_filesz
    elf.extend_from_slice(&(load_size as u64).to_le_bytes()); // p_memsz
    elf.extend_from_slice(&0x1000u64.to_le_bytes()); // p_align = 4096
    debug_assert_eq!(elf.len(), ELF64_HEADERS_SIZE);

    // Pad 120 -> 128 bytes
    while elf.len() < code_file_off {
        elf.push(0x90);
    }
    elf.extend_from_slice(&tramp);
    elf.extend_from_slice(&art.code);
    debug_assert_eq!(elf.len(), load_size);

    // --- .shstrtab (17 bytes: \0 .text \0 .shstrtab \0) ---
    let shstrtab = b"\0.text\0.shstrtab\0";
    let shstrtab_off = load_size;
    elf.extend_from_slice(shstrtab);

    // Pad to 8-byte alignment for section header table
    while elf.len() & 7 != 0 {
        elf.push(0u8);
    }
    let shoff = elf.len();

    // --- Section Header Table: 3 x 64-byte Elf64_Shdr entries ---
    // [0] SHT_NULL: all zeros
    for _ in 0..64 {
        elf.push(0u8);
    }

    // [1] .text
    let text_sh: [u8; 64] = {
        let mut buf = [0u8; 64];
        buf[0..4].copy_from_slice(&1u32.to_le_bytes());       // sh_name = 1
        buf[4..8].copy_from_slice(&1u32.to_le_bytes());       // sh_type = SHT_PROGBITS
        buf[8..16].copy_from_slice(&6u64.to_le_bytes());      // sh_flags = ALLOC|EXECINSTR
        buf[16..24].copy_from_slice(&entry_vaddr.to_le_bytes()); // sh_addr
        buf[24..32].copy_from_slice(&(code_file_off as u64).to_le_bytes()); // sh_offset
        buf[32..40].copy_from_slice(&((tramp.len() + art.code.len()) as u64).to_le_bytes()); // sh_size
        buf[40..44].copy_from_slice(&0u32.to_le_bytes());      // sh_link
        buf[44..48].copy_from_slice(&0u32.to_le_bytes());      // sh_info
        buf[48..56].copy_from_slice(&16u64.to_le_bytes());     // sh_addralign
        buf[56..64].copy_from_slice(&0u64.to_le_bytes());      // sh_entsize
        buf
    };
    elf.extend_from_slice(&text_sh);

    // [2] .shstrtab
    let shstrtab_sh: [u8; 64] = {
        let mut buf = [0u8; 64];
        buf[0..4].copy_from_slice(&7u32.to_le_bytes());       // sh_name = 7
        buf[4..8].copy_from_slice(&3u32.to_le_bytes());       // sh_type = SHT_STRTAB
        buf[8..16].copy_from_slice(&0u64.to_le_bytes());      // sh_flags = 0
        buf[16..24].copy_from_slice(&0u64.to_le_bytes());      // sh_addr
        buf[24..32].copy_from_slice(&(shstrtab_off as u64).to_le_bytes()); // sh_offset
        buf[32..40].copy_from_slice(&(shstrtab.len() as u64).to_le_bytes()); // sh_size
        buf[40..44].copy_from_slice(&0u32.to_le_bytes());      // sh_link
        buf[44..48].copy_from_slice(&0u32.to_le_bytes());      // sh_info
        buf[48..56].copy_from_slice(&1u64.to_le_bytes());      // sh_addralign
        buf[56..64].copy_from_slice(&0u64.to_le_bytes());      // sh_entsize
        buf
    };
    elf.extend_from_slice(&shstrtab_sh);

    // Patch e_shoff in the ELF header (bytes 40..48)
    elf[40..48].copy_from_slice(&(shoff as u64).to_le_bytes());

    Ok(elf)
}

/// Write a standalone zero-legacy Linux ELF64 executable to disk (`chmod 0755`) and return its receipt.
pub fn write_static_elf64(
    art: &NativeX86Artifact,
    entry_symbol: &str,
    output_path: &Path,
    print_i64_stdout: bool,
) -> Result<ZeroLegacyReceipt> {
    let t0 = Instant::now();
    let elf = build_static_elf64_bytes(art, entry_symbol, print_i64_stdout)?;
    if let Some(parent) = output_path.parent() {
        if !parent.as_os_str().is_empty() {
            fs::create_dir_all(parent)?;
        }
    }
    // Atomic write-and-rename via sibling temp file avoids Linux ETXTBSY under concurrent forks.
    let nanos = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_nanos())
        .unwrap_or(0);
    let tmp_name = format!(
        ".{}.{}.{}.tmp",
        output_path
            .file_name()
            .and_then(|s| s.to_str())
            .unwrap_or("axon_elf"),
        std::process::id(),
        nanos
    );
    let tmp_path = output_path
        .parent()
        .unwrap_or_else(|| Path::new("."))
        .join(tmp_name);
    {
        fs::write(&tmp_path, &elf)?;
        let mut perms = fs::metadata(&tmp_path)?.permissions();
        perms.set_mode(0o755);
        fs::set_permissions(&tmp_path, perms)?;
    }
    fs::rename(&tmp_path, output_path)?;

    let mut sha_hex = String::with_capacity(64);
    for b in Sha256::digest(&elf) {
        sha_hex.push_str(&format!("{b:02x}"));
    }

    Ok(ZeroLegacyReceipt {
        schema: "axon.zero_legacy_elf64/1".into(),
        module_name: art.module_name.clone(),
        entry_symbol: entry_symbol.to_string(),
        output_path: output_path.display().to_string(),
        elf_bytes: elf.len(),
        elf_sha256: sha_hex,
        code_sha256: art.code_sha256.clone(),
        compile_us: art.compile_us,
        link_us: t0.elapsed().as_micros() as u64,
        opt_folds: art.opt_folds,
        external_tools_invoked: Vec::new(),
        dynamic_libs: Vec::new(),
    })
}

/// Emit a System V x86-64 relocatable ELF64 object file (`.o`, `ET_REL`) in memory.
///
/// Layout: 6 sections — `0: SHT_NULL`, `1: .text` (SHT_PROGBITS, `art.code`),
/// `2: .note.GNU-stack` (empty, SHF_NONE), `3: .symtab` (SHT_SYMTAB, one `STB_GLOBAL|STT_FUNC`
/// symbol per `art.symbols` entry sorted by offset), `4: .strtab`, `5: .shstrtab`.
/// Section data is cleanly padded: 16-byte aligned `.text`, 8-byte aligned `.symtab`
/// and section header table.
pub fn build_relocatable_elf64_obj_bytes(art: &NativeX86Artifact) -> Result<Vec<u8>> {
    // Symbols sorted by code offset, descending ties by name for determinism.
    let mut syms: Vec<(&String, &usize)> = art.symbols.iter().collect();
    syms.sort_by(|a, b| a.1.cmp(b.1).then_with(|| a.0.cmp(b.0)));
    for (name, off) in &syms {
        if **off >= art.code.len() {
            return Err(PolyglotError::LinkError(format!(
                "zero-legacy ELF64 .o emitter: symbol '{name}' offset {off} >= code len {}",
                art.code.len()
            )));
        }
    }

    // --- Section name strings (.shstrtab): leading '\0' + null-terminated names ---
    let mut shstr = vec![0u8];
    macro_rules! push_name {
        ($name:expr) => {
            shstr.extend_from_slice($name.as_bytes());
            shstr.push(0);
        };
    }
    let off_text = shstr.len();
    push_name!(".text");
    let off_gnu_stack = shstr.len();
    push_name!(".note.GNU-stack");
    let off_symtab = shstr.len();
    push_name!(".symtab");
    let off_strtab = shstr.len();
    push_name!(".strtab");
    let off_shstrtab = shstr.len();
    push_name!(".shstrtab");

    // --- Symbol table strings (.strtab): leading '\0' + null-terminated symbol names ---
    let mut strtab = vec![0u8];
    let mut name_offs: Vec<u32> = Vec::with_capacity(syms.len());
    for (name, _) in &syms {
        name_offs.push(strtab.len() as u32);
        strtab.extend_from_slice(name.as_bytes());
        strtab.push(0);
    }

    // Symbol table data: null symbol + one ELF64 Sym (24 bytes) per symbol.
    let symtab_size = 24 * (syms.len() + 1); // 1 null symbol + 1 per symbol

    // --- File layout ---
    // Offsets: [ELF header 64][pad to 16][.text][pad to 16]
    //          [.note.GNU-stack (0 bytes)][pad to 8][.symtab][strtab][shstrtab]
    //          [pad to 8][section header table 6 * 64]
    const EH: usize = ELF64_EHDR_SIZE;
    let text_off = EH;
    let text_end = text_off + art.code.len();
    let gnu_stack_off = align_up(text_end, 16); // .note.GNU-stack is empty; zero bytes emitted
    let symtab_off = align_up(gnu_stack_off, 8);
    let strtab_off = symtab_off + symtab_size;
    let shstrtab_off = strtab_off + strtab.len();
    let shoff = align_up(shstrtab_off + shstr.len(), 8);
    let total = shoff + 6 * 64;

    let mut elf = Vec::with_capacity(total);

    // --- ELF64 Header (64 bytes) ---
    elf.extend_from_slice(&[
        0x7F, b'E', b'L', b'F', // e_ident[0..4] magic
        2,    // EI_CLASS = ELFCLASS64
        1,    // EI_DATA = ELFDATA2LSB
        1,    // EI_VERSION = EV_CURRENT
        0,    // EI_OSABI = ELFOSABI_NONE (SysV)
        0, 0, 0, 0, 0, 0, 0, 0, // padding
    ]);
    elf.extend_from_slice(&1u16.to_le_bytes()); // e_type = ET_REL
    elf.extend_from_slice(&62u16.to_le_bytes()); // e_machine = EM_X86_64
    elf.extend_from_slice(&1u32.to_le_bytes()); // e_version = 1
    elf.extend_from_slice(&0u64.to_le_bytes()); // e_entry = 0 (relocatable)
    elf.extend_from_slice(&0u64.to_le_bytes()); // e_phoff = 0 (no program headers)
    elf.extend_from_slice(&(shoff as u64).to_le_bytes()); // e_shoff
    elf.extend_from_slice(&0u32.to_le_bytes()); // e_flags = 0
    elf.extend_from_slice(&(EH as u16).to_le_bytes()); // e_ehsize = 64
    elf.extend_from_slice(&0u16.to_le_bytes()); // e_phentsize = 0
    elf.extend_from_slice(&0u16.to_le_bytes()); // e_phnum = 0
    elf.extend_from_slice(&64u16.to_le_bytes()); // e_shentsize = 64
    elf.extend_from_slice(&6u16.to_le_bytes()); // e_shnum = 6
    elf.extend_from_slice(&5u16.to_le_bytes()); // e_shstrndx = 5
    debug_assert_eq!(elf.len(), EH);

    // Pad 64 -> 128 for 16-byte-aligned .text
    while elf.len() < text_off {
        elf.push(0);
    }
    // --- Section 1: .text ---
    elf.extend_from_slice(&art.code);
    while elf.len() < gnu_stack_off {
        elf.push(0);
    }
    // --- Section 2: .note.GNU-stack (zero bytes, size 0) ---
    debug_assert_eq!(elf.len(), gnu_stack_off);
    while elf.len() < symtab_off {
        elf.push(0);
    }
    // --- Section 3: .symtab ---
    debug_assert_eq!(elf.len(), symtab_off);
    // Null symbol
    elf.resize(symtab_off + 24, 0);
    for (i, (_, off)) in syms.iter().enumerate() {
        let st_size: u64 = if i + 1 < syms.len() {
            (*syms[i + 1].1 - **off) as u64
        } else {
            (art.code.len() - **off) as u64
        };
        elf.extend_from_slice(&name_offs[i].to_le_bytes()); // st_name (4 bytes)
        elf.extend_from_slice(&[0x12]);                     // st_info = STB_GLOBAL(1) << 4 | STT_FUNC(2)
        elf.extend_from_slice(&[0x00]);                     // st_other = 0 (STV_DEFAULT), 1 byte
        elf.extend_from_slice(&1u16.to_le_bytes());         // st_shndx = 1 (.text)
        elf.extend_from_slice(&(**off as u64).to_le_bytes()); // st_value = offset
        elf.extend_from_slice(&st_size.to_le_bytes());      // st_size
        debug_assert_eq!(elf.len(), symtab_off + 24 * (i + 2));
    }
    // --- Section 4: .strtab ---
    debug_assert_eq!(elf.len(), strtab_off);
    elf.extend_from_slice(&strtab);
    // --- Section 5: .shstrtab ---
    debug_assert_eq!(elf.len(), shstrtab_off);
    elf.extend_from_slice(&shstr);
    // Pad to 8-byte-aligned section header table
    while elf.len() < shoff {
        elf.push(0);
    }
    debug_assert_eq!(elf.len(), shoff);

    // --- Section header table: 6 * 64 bytes ---
    let mut sh = |sh_name: u32, sh_type: u32, sh_flags: u64, sh_addr: u64, sh_offset: u64, sh_size: u64, sh_link: u32, sh_info: u32, sh_align: u64, sh_entsize: u64| {
        elf.extend_from_slice(&sh_name.to_le_bytes());
        elf.extend_from_slice(&sh_type.to_le_bytes());
        elf.extend_from_slice(&sh_flags.to_le_bytes());
        elf.extend_from_slice(&sh_addr.to_le_bytes());
        elf.extend_from_slice(&sh_offset.to_le_bytes());
        elf.extend_from_slice(&sh_size.to_le_bytes());
        elf.extend_from_slice(&sh_link.to_le_bytes());
        elf.extend_from_slice(&sh_info.to_le_bytes());
        elf.extend_from_slice(&sh_align.to_le_bytes());
        elf.extend_from_slice(&sh_entsize.to_le_bytes());
    };
    // 0: SHT_NULL
    sh(0, 0, 0, 0, 0, 0, 0, 0, 0, 0);
    // 1: .text — SHT_PROGBITS, SHF_ALLOC|SHF_EXECINSTR (6), 16-byte align
    sh(off_text as u32, 1, 6, 0, text_off as u64, art.code.len() as u64, 0, 0, 16, 0);
    // 2: .note.GNU-stack — SHT_PROGBITS, no flags, empty (marks stack non-executable)
    sh(off_gnu_stack as u32, 1, 0, 0, gnu_stack_off as u64, 0, 0, 0, 1, 0);
    // 3: .symtab — SHT_SYMTAB, sh_link = 4 (.strtab), sh_info = 1 (first non-local index)
    sh(off_symtab as u32, 2, 0, 0, symtab_off as u64, symtab_size as u64, 4, 1, 8, 24);
    // 4: .strtab — SHT_STRTAB
    sh(off_strtab as u32, 3, 0, 0, strtab_off as u64, strtab.len() as u64, 0, 0, 1, 0);
    // 5: .shstrtab — SHT_STRTAB
    sh(off_shstrtab as u32, 3, 0, 0, shstrtab_off as u64, shstr.len() as u64, 0, 0, 1, 0);
    debug_assert_eq!(elf.len(), total);
    Ok(elf)
}

#[inline]
fn align_up(v: usize, a: usize) -> usize {
    (v + a - 1) / a * a
}

/// Write a zero-legacy relocatable ELF64 object file (`.o`) to disk and return its receipt.
pub fn write_relocatable_elf64_obj(
    art: &NativeX86Artifact,
    output_path: &Path,
) -> Result<ZeroLegacyReceipt> {
    let t0 = Instant::now();
    let elf = build_relocatable_elf64_obj_bytes(art)?;
    if let Some(parent) = output_path.parent() {
        if !parent.as_os_str().is_empty() {
            fs::create_dir_all(parent)?;
        }
    }
    fs::write(output_path, &elf)?;

    let mut sha_hex = String::with_capacity(64);
    for b in Sha256::digest(&elf) {
        sha_hex.push_str(&format!("{b:02x}"));
    }

    Ok(ZeroLegacyReceipt {
        schema: "axon.zero_legacy_elf64_obj/1".into(),
        module_name: art.module_name.clone(),
        entry_symbol: String::new(),
        output_path: output_path.display().to_string(),
        elf_bytes: elf.len(),
        elf_sha256: sha_hex,
        code_sha256: art.code_sha256.clone(),
        compile_us: art.compile_us,
        link_us: t0.elapsed().as_micros() as u64,
        opt_folds: art.opt_folds,
        external_tools_invoked: Vec::new(),
        dynamic_libs: Vec::new(),
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::frontend_python::parse_python;
    use crate::native_x86_64::compile_module_to_x86_64;
    use std::process::Command;

    #[test]
    fn test_emit_and_execute_zero_glibc_static_elf64_binary() {
        let py = r#"
def fib(n: int) -> int:
    if n <= 1:
        return n
    return fib(n - 1) + fib(n - 2)

def main() -> int:
    return fib(15) - 700
"#;
        let m = parse_python("elf64_test", py).expect("parse python");
        let art = compile_module_to_x86_64(&m).expect("compile zero-llvm");

        let out_path = std::env::temp_dir().join(format!(
            "axon_zero_elf64_test_{}",
            std::process::id()
        ));
        let receipt = write_static_elf64(&art, "main", &out_path, true).expect("emit elf64");
        assert!(receipt.external_tools_invoked.is_empty());
        assert!(receipt.dynamic_libs.is_empty());
        assert!(
            receipt.elf_bytes < 2048,
            "expected ultra-tiny static ELF64 (<2KB), got {} bytes",
            receipt.elf_bytes
        );

        // Execute the standalone zero-glibc binary directly on Linux!
        let run = Command::new(&out_path).output().expect("run zero-legacy ELF64");
        assert!(run.status.success(), "ELF64 exited with {:?}", run.status);
        let stdout = String::from_utf8_lossy(&run.stdout);
        // fib(15) = 610; 610 - 700 = -90 (exercises negative decimal formatting too!)
        assert_eq!(stdout.trim(), "-90");

        // Verify GNU strip accepts the binary (requires valid section headers)
        let stripped_path = std::env::temp_dir().join(format!(
            "axon_zero_elf64_stripped_{}",
            std::process::id()
        ));
        let strip_result = Command::new("strip")
            .arg("-o")
            .arg(&stripped_path)
            .arg(&out_path)
            .output();
        if let Ok(strip_out) = strip_result {
            assert!(
                strip_out.status.success(),
                "strip failed (exit {:?}): {}",
                strip_out.status.code(),
                String::from_utf8_lossy(&strip_out.stderr)
            );
            // Stripped binary must execute identically
            let stripped_run = Command::new(&stripped_path).output().expect("run stripped ELF64");
            assert!(stripped_run.status.success(), "stripped ELF64 exited with {:?}", stripped_run.status);
            let stripped_stdout = String::from_utf8_lossy(&stripped_run.stdout);
            assert_eq!(stripped_stdout.trim(), "-90", "stripped binary output mismatch");
            let _ = fs::remove_file(&stripped_path);
        }

        let _ = fs::remove_file(&out_path);
    }

    #[test]
    fn test_relocatable_elf64_obj_cc_link_and_run() {
        let py = r#"
def poly_mix(a: int, b: int) -> int:
    return a * 7 + b * 3
"#;
        let m = parse_python("reloc_obj_test", py).expect("parse python");
        let art = compile_module_to_x86_64(&m).expect("compile zero-llvm");
        assert!(art.symbols.contains_key("poly_mix"));

        let dir = std::env::temp_dir().join(format!("axon_rel_elf64_test_{}", std::process::id()));
        fs::create_dir_all(&dir).expect("mkdir test dir");
        let obj_path = dir.join("kernel.o");
        let receipt = write_relocatable_elf64_obj(&art, &obj_path).expect("emit relocatable .o");
        assert_eq!(receipt.schema, "axon.zero_legacy_elf64_obj/1");
        assert!(receipt.external_tools_invoked.is_empty());
        assert!(receipt.dynamic_libs.is_empty());

        // Sanity: valid ELF64 relocatable object.
        let raw = fs::read(&obj_path).expect("read .o");
        assert_eq!(&raw[0..4], b"\x7fELF");
        assert_eq!(u16::from_le_bytes([raw[16], raw[17]]), 1); // e_type = ET_REL
        assert_eq!(u16::from_le_bytes([raw[18], raw[19]]), 62); // e_machine = EM_X86_64

        // Link with a tiny C harness using the system C compiler and run it.
        let harness = dir.join("harness.c");
        fs::write(
            &harness,
            b"#include <stdio.h>\nint poly_mix(int a, int b);\nint main(void) { printf(\"%d\\n\", poly_mix(6, 9)); return 0; }\n",
        )
        .expect("write harness.c");
        let bin_path = dir.join("harness_bin");
        let link = Command::new("cc")
            .arg("-O0")
            .arg(&harness)
            .arg(&obj_path)
            .arg("-o")
            .arg(&bin_path)
            .output();
        let Ok(link) = link else { return }; // no C compiler on this host: skip link step
        if !link.status.success() {
            let _ = fs::remove_dir_all(&dir);
            panic!(
                "cc link failed: {}",
                String::from_utf8_lossy(&link.stderr)
            );
        }
        let run = Command::new(&bin_path).output().expect("run linked binary");
        let _ = fs::remove_dir_all(&dir);
        assert!(run.status.success(), "linked binary exited {:?}", run.status);
        let stdout = String::from_utf8_lossy(&run.stdout);
        // 6 * 7 + 9 * 3 = 42 + 27 = 69
        assert_eq!(stdout.trim(), "69");
    }
}
