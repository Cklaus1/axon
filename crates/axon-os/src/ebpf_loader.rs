//! Wave U4 (Option B Pt 2): Userspace ELF64 CO-RE eBPF Verifier & `axon_lsm_event`
//! Ring-Buffer Event Consumer (`axonctl verify-bpf`).
//!
//! Strictly read-only on the host: parses ELF64 little-endian `EM_BPF` relocatable objects
//! (verifying `.BTF`, `.BTF.ext`, `.maps`, `license`, and all 3 Axon Shield LSM hooks)
//! and decodes the 96-byte binary `axon_lsm_event` ring-buffer records into Mission Control
//! telemetry — NEVER invokes the `bpf()` syscall against the live host kernel.

use std::collections::VecDeque;
use std::fs;
use std::path::Path;

use serde::{Deserialize, Serialize};

use crate::ecosystem::sha256_hex;

pub const EBPF_VERIFY_SCHEMA: &str = "axon.os.ebpf_verify/1";
pub const EBPF_EVENT_SIZE: usize = 96;
pub const EM_BPF: u16 = 247;
const ET_REL: u16 = 1;
const RINGBUF_CAP: usize = 256;

const REQUIRED_SECTIONS: [&str; 7] = [
    ".BTF",
    ".BTF.ext",
    ".maps",
    "license",
    "lsm/bprm_check_security",
    "lsm/ptrace_access_check",
    "lsm/file_open",
];

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct EbpfObjectReport {
    pub schema: String,
    pub path: String,
    pub sha256: String,
    pub size_bytes: usize,
    pub machine: u16,
    pub sections: Vec<String>,
    pub missing_sections: Vec<String>,
    pub required_hooks_present: bool,
    pub btf_core_ready: bool,
    pub host_kernel_untouched: bool,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct DecodedLsmEvent {
    pub pid: u32,
    pub uid: u32,
    pub hook_id: u32,
    pub hook_name: String,
    pub action: u32,
    pub action_name: String,
    pub comm: String,
    pub target: String,
    pub severity: String,
}

fn read_u16_le(buf: &[u8], off: usize) -> Result<u16, String> {
    let end = off.checked_add(2).ok_or("ELF offset overflow")?;
    let s = buf.get(off..end).ok_or("ELF truncated reading u16")?;
    Ok(u16::from_le_bytes([s[0], s[1]]))
}

fn read_u32_le(buf: &[u8], off: usize) -> Result<u32, String> {
    let end = off.checked_add(4).ok_or("ELF offset overflow")?;
    let s = buf.get(off..end).ok_or("ELF truncated reading u32")?;
    Ok(u32::from_le_bytes([s[0], s[1], s[2], s[3]]))
}

fn read_u64_le(buf: &[u8], off: usize) -> Result<u64, String> {
    let end = off.checked_add(8).ok_or("ELF offset overflow")?;
    let s = buf.get(off..end).ok_or("ELF truncated reading u64")?;
    Ok(u64::from_le_bytes([
        s[0], s[1], s[2], s[3], s[4], s[5], s[6], s[7],
    ]))
}

fn read_cstr(table: &[u8], off: usize) -> Result<String, String> {
    let tail = table.get(off..).ok_or("ELF shstrtab offset out of range")?;
    let end = tail.iter().position(|&b| b == 0).unwrap_or(tail.len());
    Ok(String::from_utf8_lossy(&tail[..end]).into_owned())
}

pub fn inspect_ebpf_bytes(path_label: &str, bytes: &[u8]) -> Result<EbpfObjectReport, String> {
    if bytes.len() < 64 {
        return Err("EbpfVerifyDenied: file smaller than 64-byte ELF64 header".into());
    }
    if &bytes[0..4] != b"\x7fELF" {
        return Err("EbpfVerifyDenied: invalid ELF magic".into());
    }
    if bytes[4] != 2 || bytes[5] != 1 {
        return Err("EbpfVerifyDenied: expected ELF64 little-endian object".into());
    }
    let e_type = read_u16_le(bytes, 16)?;
    let e_machine = read_u16_le(bytes, 18)?;
    if e_type != ET_REL {
        return Err(format!(
            "EbpfVerifyDenied: expected ET_REL (1), got {e_type}"
        ));
    }
    if e_machine != EM_BPF {
        return Err(format!(
            "EbpfVerifyDenied: expected EM_BPF ({EM_BPF}), got {e_machine}"
        ));
    }

    let e_shoff = usize::try_from(read_u64_le(bytes, 40)?)
        .map_err(|_| "EbpfVerifyDenied: e_shoff overflow".to_string())?;
    let e_shentsize = usize::from(read_u16_le(bytes, 58)?);
    let e_shnum = usize::from(read_u16_le(bytes, 60)?);
    let e_shstrndx = usize::from(read_u16_le(bytes, 62)?);

    if e_shentsize < 64 || e_shnum == 0 || e_shstrndx >= e_shnum {
        return Err("EbpfVerifyDenied: invalid ELF section header table".into());
    }
    let table_len = e_shentsize
        .checked_mul(e_shnum)
        .ok_or("EbpfVerifyDenied: section table size overflow")?;
    let table_end = e_shoff
        .checked_add(table_len)
        .ok_or("EbpfVerifyDenied: section table end overflow")?;
    if table_end > bytes.len() {
        return Err("EbpfVerifyDenied: section header table truncated".into());
    }

    // Read .shstrtab section header
    let shstr_hdr_off = e_shoff + e_shstrndx * e_shentsize;
    let shstr_off = usize::try_from(read_u64_le(bytes, shstr_hdr_off + 24)?)
        .map_err(|_| "shstrtab offset overflow".to_string())?;
    let shstr_size = usize::try_from(read_u64_le(bytes, shstr_hdr_off + 32)?)
        .map_err(|_| "shstrtab size overflow".to_string())?;
    let shstr_end = shstr_off
        .checked_add(shstr_size)
        .ok_or("shstrtab end overflow")?;
    let shstrtab = bytes
        .get(shstr_off..shstr_end)
        .ok_or("EbpfVerifyDenied: shstrtab out of bounds")?;

    let mut sections = Vec::with_capacity(e_shnum);
    for idx in 0..e_shnum {
        let hdr_off = e_shoff + idx * e_shentsize;
        let name_off = usize::try_from(read_u32_le(bytes, hdr_off)?)
            .map_err(|_| "sh_name overflow".to_string())?;
        let name = read_cstr(shstrtab, name_off)?;
        if !name.is_empty() {
            sections.push(name);
        }
    }

    let missing_sections: Vec<String> = REQUIRED_SECTIONS
        .iter()
        .filter(|req| !sections.iter().any(|s| s == **req))
        .map(|s| (*s).to_string())
        .collect();
    let required_hooks_present = missing_sections.is_empty();
    let btf_core_ready =
        sections.iter().any(|s| s == ".BTF") && sections.iter().any(|s| s == ".BTF.ext");

    Ok(EbpfObjectReport {
        schema: EBPF_VERIFY_SCHEMA.into(),
        path: path_label.to_string(),
        sha256: sha256_hex(bytes),
        size_bytes: bytes.len(),
        machine: e_machine,
        sections,
        missing_sections,
        required_hooks_present,
        btf_core_ready,
        host_kernel_untouched: true,
    })
}

pub fn inspect_ebpf_object(path: &Path) -> Result<EbpfObjectReport, String> {
    let bytes = fs::read(path).map_err(|e| format!("read {}: {e}", path.display()))?;
    inspect_ebpf_bytes(&path.display().to_string(), &bytes)
}

fn decode_c_fixed(slice: &[u8]) -> String {
    let end = slice.iter().position(|&b| b == 0).unwrap_or(slice.len());
    String::from_utf8_lossy(&slice[..end]).into_owned()
}

pub fn decode_lsm_ringbuf_event(raw: &[u8]) -> Result<DecodedLsmEvent, String> {
    if raw.len() != EBPF_EVENT_SIZE {
        return Err(format!(
            "EbpfEventDenied: expected {EBPF_EVENT_SIZE} bytes, got {}",
            raw.len()
        ));
    }
    let pid = read_u32_le(raw, 0)?;
    let uid = read_u32_le(raw, 4)?;
    let hook_id = read_u32_le(raw, 8)?;
    let action = read_u32_le(raw, 12)?;
    let comm = decode_c_fixed(&raw[16..32]);
    let target = decode_c_fixed(&raw[32..96]);

    let hook_name = match hook_id {
        1 => "lsm/bprm_check_security",
        2 => "lsm/ptrace_access_check",
        3 => "lsm/file_open",
        _ => return Err(format!("EbpfEventDenied: unknown hook_id {hook_id}")),
    };
    let (action_name, severity) = match action {
        0 => ("allow", "info"),
        1 => ("deny", "critical"),
        _ => return Err(format!("EbpfEventDenied: unknown action {action}")),
    };

    Ok(DecodedLsmEvent {
        pid,
        uid,
        hook_id,
        hook_name: hook_name.into(),
        action,
        action_name: action_name.into(),
        comm,
        target,
        severity: severity.into(),
    })
}

#[derive(Debug, Default)]
pub struct RingBufConsumer {
    events: VecDeque<DecodedLsmEvent>,
}

impl RingBufConsumer {
    pub fn new() -> Self {
        Self {
            events: VecDeque::with_capacity(RINGBUF_CAP),
        }
    }

    pub fn ingest_raw(&mut self, raw: &[u8]) -> Result<DecodedLsmEvent, String> {
        let ev = decode_lsm_ringbuf_event(raw)?;
        if self.events.len() >= RINGBUF_CAP {
            self.events.pop_front();
        }
        self.events.push_back(ev.clone());
        Ok(ev)
    }

    pub fn len(&self) -> usize {
        self.events.len()
    }

    pub fn is_empty(&self) -> bool {
        self.events.is_empty()
    }

    pub fn denied_events(&self) -> Vec<DecodedLsmEvent> {
        self.events
            .iter()
            .filter(|e| e.action == 1)
            .cloned()
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn make_raw_event(pid: u32, uid: u32, hook_id: u32, action: u32, comm: &str, target: &str) -> [u8; EBPF_EVENT_SIZE] {
        let mut buf = [0u8; EBPF_EVENT_SIZE];
        buf[0..4].copy_from_slice(&pid.to_le_bytes());
        buf[4..8].copy_from_slice(&uid.to_le_bytes());
        buf[8..12].copy_from_slice(&hook_id.to_le_bytes());
        buf[12..16].copy_from_slice(&action.to_le_bytes());
        let cb = comm.as_bytes();
        let clen = cb.len().min(15);
        buf[16..16 + clen].copy_from_slice(&cb[..clen]);
        let tb = target.as_bytes();
        let tlen = tb.len().min(63);
        buf[32..32 + tlen].copy_from_slice(&tb[..tlen]);
        buf
    }

    #[test]
    fn test_rejects_truncated_and_non_bpf_elf() {
        assert!(inspect_ebpf_bytes("tiny.o", b"not elf").is_err());
        let mut fake = vec![0u8; 64];
        fake[0..4].copy_from_slice(b"\x7fELF");
        fake[4] = 2;
        fake[5] = 1;
        fake[16..18].copy_from_slice(&1u16.to_le_bytes());
        fake[18..20].copy_from_slice(&62u16.to_le_bytes()); // x86_64, not EM_BPF
        assert!(inspect_ebpf_bytes("x86.o", &fake).is_err());
    }

    #[test]
    fn test_decode_ringbuf_events_and_bounding() {
        let mut cons = RingBufConsumer::new();
        let raw_bprm = make_raw_event(4242, 1000, 1, 1, "evil_loader", "memfd:payload");
        let ev = cons.ingest_raw(&raw_bprm).unwrap();
        assert_eq!(ev.pid, 4242);
        assert_eq!(ev.hook_name, "lsm/bprm_check_security");
        assert_eq!(ev.action_name, "deny");
        assert_eq!(ev.comm, "evil_loader");
        assert_eq!(ev.target, "memfd:payload");

        let raw_open = make_raw_event(5001, 1000, 3, 1, "cat", "/etc/shadow");
        cons.ingest_raw(&raw_open).unwrap();
        assert_eq!(cons.denied_events().len(), 2);

        // Bad length & bad hook_id rejected fail-closed
        assert!(decode_lsm_ringbuf_event(&[0u8; 12]).is_err());
        let bad_hook = make_raw_event(1, 0, 99, 1, "x", "y");
        assert!(decode_lsm_ringbuf_event(&bad_hook).is_err());

        // Bounding to RINGBUF_CAP
        for i in 0..300u32 {
            let r = make_raw_event(i, 1000, 2, 0, "ok", "ptrace");
            cons.ingest_raw(&r).unwrap();
        }
        assert_eq!(cons.len(), RINGBUF_CAP);
    }

    #[test]
    fn test_inspect_real_compiled_core_bpf_artifact_if_present() {
        let p = Path::new("/home/cklaus/projects/axon/dist/v0.3.0/axon_shield_lsm.bpf.o");
        if p.is_file() {
            let rep = inspect_ebpf_object(p).unwrap();
            assert_eq!(rep.machine, EM_BPF);
            assert!(rep.btf_core_ready, "missing .BTF/.BTF.ext: {:?}", rep.sections);
            assert!(
                rep.required_hooks_present,
                "missing hooks: {:?}",
                rep.missing_sections
            );
            assert!(rep.host_kernel_untouched);
        }
    }
}
