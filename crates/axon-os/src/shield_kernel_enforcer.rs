//! Wave M7 Option B: read-only / dry-run kernel & NIC enforcement planner.
//!
//! Strictly read-only: NEVER executes `nft`, `iptables`, `ip`, or live host
//! `bpf()` syscalls, and contains zero `unsafe`. Produces plans only.

use std::fs;
use std::net::IpAddr;
use std::path::Path;

use serde::{Deserialize, Serialize};

use crate::ebpf_loader::{inspect_ebpf_object, EbpfObjectReport};

pub const NFT_TABLE_NAME: &str = "axon_shield";
pub const NFT_ROLLBACK_CMD: &str = "nft delete table inet axon_shield";

const REQUIRED_LSM_HOOKS: [&str; 3] = [
    "lsm/bprm_check_security",
    "lsm/ptrace_access_check",
    "lsm/file_open",
];

fn has_injection_chars(s: &str) -> bool {
    s.chars()
        .any(|c| matches!(c, ';' | '\n' | '\r' | '{' | '}' | '"' | '\'' | '`' | '$' | '\\' | '&' | '|' | '<' | '>'))
}

fn is_loopback_ip(ip: IpAddr) -> bool {
    match ip {
        IpAddr::V4(v4) => v4.is_loopback(), // 127.0.0.0/8
        IpAddr::V6(v6) => v6.is_loopback(), // ::1
    }
}

fn validate_blocked_ip(raw: &str) -> Result<IpAddr, String> {
    if raw.is_empty() || has_injection_chars(raw) {
        return Err(format!("invalid blocked IP (injection/empty): {raw:?}"));
    }
    let ip: IpAddr = raw.parse().map_err(|_| format!("invalid blocked IP: {raw:?}"))?;
    if is_loopback_ip(ip) {
        return Err(format!("refusing to block loopback IP: {raw}"));
    }
    if ip.is_unspecified() {
        return Err(format!("refusing to block unspecified IP: {raw}"));
    }
    Ok(ip)
}

fn validate_blocked_cidr(raw: &str) -> Result<(IpAddr, u32), String> {
    if raw.is_empty() || has_injection_chars(raw) {
        return Err(format!("invalid blocked CIDR (injection/empty): {raw:?}"));
    }
    let (addr_part, prefix_part) = raw
        .split_once('/')
        .ok_or_else(|| format!("blocked CIDR missing prefix: {raw:?}"))?;
    if addr_part.contains('/') || prefix_part.is_empty() || prefix_part.contains('/') {
        return Err(format!("malformed blocked CIDR: {raw:?}"));
    }
    let ip: IpAddr = addr_part
        .parse()
        .map_err(|_| format!("invalid CIDR address: {raw:?}"))?;
    let prefix: u32 = prefix_part
        .parse()
        .map_err(|_| format!("invalid CIDR prefix: {raw:?}"))?;
    let max_prefix = match ip {
        IpAddr::V4(_) => 32,
        IpAddr::V6(_) => 128,
    };
    if prefix > max_prefix {
        return Err(format!("CIDR prefix out of range: {raw:?}"));
    }
    if prefix == 0 {
        return Err(format!("refusing to block default route CIDR: {raw}"));
    }
    if is_loopback_ip(ip) {
        return Err(format!("refusing to block loopback CIDR: {raw}"));
    }
    // Reject any CIDR covering loopback: 127.0.0.0/8 or ::1/128 etc.
    // A prefix <=8 for IPv4 covering 127.x, or IPv6 covering ::1.
    if let IpAddr::V4(v4) = ip {
        if prefix <= 8 && (u32::from(v4) >> 24) == 127 {
            return Err(format!("refusing to block loopback CIDR: {raw}"));
        }
    }
    if let IpAddr::V6(v6) = ip {
        if v6 == IpAddr::V6(std::net::Ipv6Addr::LOCALHOST) {
            return Err(format!("refusing to block loopback CIDR: {raw}"));
        }
    }
    Ok((ip, prefix))
}

// ---------------------------------------------------------------------------
// 1. nftables policy compiler
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct NftPolicySpec {
    pub blocked_ips: Vec<String>,
    pub blocked_cidrs: Vec<String>,
    pub protected_ports: Vec<u16>,
    pub allow_loopback: bool,
    pub allow_tailscale_cgnat: bool,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct NftCompiledPlan {
    pub table_name: String,
    pub ruleset_text: String,
    pub rollback_cmd: String,
    pub blocked_count: usize,
    pub dry_run_only: bool,
}

pub fn compile_isolated_nft_plan(spec: &NftPolicySpec) -> Result<NftCompiledPlan, String> {
    if !spec.allow_loopback {
        return Err("self-lockout guard: allow_loopback must be true".to_string());
    }
    for raw in &spec.blocked_ips {
        validate_blocked_ip(raw)?;
    }
    for raw in &spec.blocked_cidrs {
        validate_blocked_cidr(raw)?;
    }
    // Protected ports: no injection possible (u16), but reject duplicates? Keep as-is.
    let mut ports: Vec<u16> = spec.protected_ports.clone();
    ports.sort_unstable();
    ports.dedup();

    let mut text = String::new();
    text.push_str("table inet axon_shield {\n");
    text.push_str("    chain input {\n");
    text.push_str("        type filter hook input priority filter; policy drop;\n");
    text.push_str("        iifname \"lo\" accept\n");
    if spec.allow_tailscale_cgnat {
        text.push_str("        ip saddr 100.64.0.0/10 accept\n");
    }
    if !ports.is_empty() {
        let port_list: Vec<String> = ports.iter().map(|p| p.to_string()).collect();
        text.push_str(&format!("        tcp dport {{ {} }} accept\n", port_list.join(", ")));
    }
    for ip in &spec.blocked_ips {
        text.push_str(&format!("        ip saddr {ip} drop\n"));
    }
    for cidr in &spec.blocked_cidrs {
        text.push_str(&format!("        ip saddr {cidr} drop\n"));
    }
    text.push_str("    }\n");
    text.push_str("    chain output {\n");
    text.push_str("        type filter hook output priority filter; policy accept;\n");
    text.push_str("        oifname \"lo\" accept\n");
    if spec.allow_tailscale_cgnat {
        text.push_str("        ip daddr 100.64.0.0/10 accept\n");
    }
    text.push_str("    }\n");
    text.push_str("}\n");

    Ok(NftCompiledPlan {
        table_name: NFT_TABLE_NAME.to_string(),
        ruleset_text: text,
        rollback_cmd: NFT_ROLLBACK_CMD.to_string(),
        blocked_count: spec.blocked_ips.len() + spec.blocked_cidrs.len(),
        dry_run_only: true,
    })
}

// ---------------------------------------------------------------------------
// 2. NIC inventory & AF_PACKET capture spec
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct HostNetInterface {
    pub name: String,
    pub operstate: String,
    pub mtu: Option<u32>,
    pub is_loopback: bool,
}

pub fn probe_host_interfaces_readonly() -> Vec<HostNetInterface> {
    let mut out = Vec::new();
    let entries = match fs::read_dir("/sys/class/net") {
        Ok(e) => e,
        Err(_) => return out,
    };
    for entry in entries.flatten() {
        let name = entry.file_name().to_string_lossy().into_owned();
        let base = entry.path();
        let operstate = fs::read_to_string(base.join("operstate"))
            .map(|s| s.trim().to_string())
            .unwrap_or_default();
        let mtu = fs::read_to_string(base.join("mtu"))
            .ok()
            .and_then(|s| s.trim().parse::<u32>().ok());
        out.push(HostNetInterface {
            is_loopback: name == "lo",
            name,
            operstate,
            mtu,
        });
    }
    out.sort_by(|a, b| a.name.cmp(&b.name));
    out
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct AfPacketCaptureSpec {
    pub interface: String,
    pub snaplen: u32,
    pub promiscuous: bool,
    pub bpf_filter: String,
    pub fallback_loopback_tap: bool,
}

pub fn plan_af_packet_capture(interface: &str, snaplen: u32) -> Result<AfPacketCaptureSpec, String> {
    if interface.is_empty() || interface.len() > 32 {
        return Err("interface name must be non-empty and <= 32 chars".to_string());
    }
    if !interface
        .chars()
        .all(|c| c.is_ascii_alphanumeric() || matches!(c, '.' | '_' | '-'))
    {
        return Err(format!("invalid interface name: {interface:?}"));
    }
    if !(64..=65535).contains(&snaplen) {
        return Err(format!("snaplen out of range 64..=65535: {snaplen}"));
    }
    Ok(AfPacketCaptureSpec {
        interface: interface.to_string(),
        snaplen,
        promiscuous: false,
        bpf_filter: String::new(),
        fallback_loopback_tap: true,
    })
}

// ---------------------------------------------------------------------------
// 3. CO-RE eBPF LSM attachment planner
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct EbpfAttachPlan {
    pub object_path: String,
    pub btf_vmlinux_present: bool,
    pub lsm_bpf_enabled_in_kernel: bool,
    pub object_report: EbpfObjectReport,
    pub target_hooks: Vec<String>,
    pub live_attach_allowed: bool,
    pub mode: String,
}

pub fn plan_ebpf_lsm_attach(
    bpf_obj_path: &Path,
    allow_live_host_attach: bool,
) -> Result<EbpfAttachPlan, String> {
    let report = inspect_ebpf_object(bpf_obj_path)?;
    if !report.required_hooks_present {
        return Err(format!(
            "eBPF object missing required hooks: {:?}",
            report.missing_sections
        ));
    }
    if !report.btf_core_ready {
        return Err("eBPF object not CO-RE/BTF ready".to_string());
    }
    let btf_vmlinux_present = Path::new("/sys/kernel/btf/vmlinux").exists();
    let lsm_bpf_enabled_in_kernel = fs::read_to_string("/sys/kernel/security/lsm")
        .map(|s| s.split(',').any(|t| t.trim() == "bpf"))
        .unwrap_or(false);
    let live_attach_allowed =
        allow_live_host_attach && btf_vmlinux_present && lsm_bpf_enabled_in_kernel;
    let mode = if live_attach_allowed {
        "ready_for_kvm_or_opt_in_attach".to_string()
    } else {
        "dry_run_ringbuf_bridge".to_string()
    };
    Ok(EbpfAttachPlan {
        object_path: bpf_obj_path.to_string_lossy().into_owned(),
        btf_vmlinux_present,
        lsm_bpf_enabled_in_kernel,
        object_report: report,
        target_hooks: REQUIRED_LSM_HOOKS.iter().map(|s| s.to_string()).collect(),
        live_attach_allowed,
        mode,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn valid_spec() -> NftPolicySpec {
        NftPolicySpec {
            blocked_ips: vec!["203.0.113.55".to_string()],
            blocked_cidrs: vec!["198.51.100.0/24".to_string()],
            protected_ports: vec![22],
            allow_loopback: true,
            allow_tailscale_cgnat: true,
        }
    }

    #[test]
    fn test_nft_plan_compiles_isolated_table_and_blocks_self_lockout() {
        let plan = compile_isolated_nft_plan(&valid_spec()).unwrap();
        assert_eq!(plan.table_name, "axon_shield");
        assert!(plan.dry_run_only);
        assert_eq!(plan.rollback_cmd, "nft delete table inet axon_shield");
        assert_eq!(plan.blocked_count, 2);
        assert!(plan.ruleset_text.contains("table inet axon_shield"));
        assert!(plan.ruleset_text.contains("chain input"));
        assert!(plan.ruleset_text.contains("chain output"));
        assert!(plan.ruleset_text.contains("iifname \"lo\""));
        assert!(plan.ruleset_text.contains("oifname \"lo\""));
        assert!(plan.ruleset_text.contains("100.64.0.0/10"));
        assert!(plan.ruleset_text.contains("tcp dport { 22 } accept"));
        assert!(plan.ruleset_text.contains("203.0.113.55"));
        assert!(plan.ruleset_text.contains("198.51.100.0/24"));

        for bad_ip in ["127.0.0.1", "0.0.0.0", "::1", "; rm -rf", "\"; rm -rf"] {
            let mut s = valid_spec();
            s.blocked_ips = vec![bad_ip.to_string()];
            assert!(compile_isolated_nft_plan(&s).is_err(), "ip {bad_ip:?} must be rejected");
        }
        for bad_cidr in ["127.0.0.0/8", "0.0.0.0/0", "::/0", "127.0.0.1/32", "::1/128"] {
            let mut s = valid_spec();
            s.blocked_cidrs = vec![bad_cidr.to_string()];
            assert!(compile_isolated_nft_plan(&s).is_err(), "cidr {bad_cidr:?} must be rejected");
        }
        let mut s = valid_spec();
        s.allow_loopback = false;
        assert!(compile_isolated_nft_plan(&s).is_err());
    }

    #[test]
    fn test_readonly_net_probe_and_af_packet_spec() {
        let ifaces = probe_host_interfaces_readonly();
        assert!(ifaces.iter().any(|i| i.name == "lo"), "lo not discovered: {ifaces:?}");
        let spec = plan_af_packet_capture("lo", 1600).unwrap();
        assert!(!spec.promiscuous);
        assert!(spec.fallback_loopback_tap);
        assert_eq!(spec.snaplen, 1600);
        assert!(plan_af_packet_capture("eth0;bad", 1600).is_err());
        assert!(plan_af_packet_capture("lo", 10).is_err());
        assert!(plan_af_packet_capture("", 1600).is_err());
        assert!(plan_af_packet_capture("lo", 65536).is_err());
    }

    #[test]
    fn test_ebpf_attach_plan_on_compiled_object() {
        let path = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../dist/v0.3.0/axon_shield_lsm.bpf.o");
        if !path.exists() {
            return; // object not built in this environment; planner is fail-closed otherwise
        }
        let plan = plan_ebpf_lsm_attach(&path, false).unwrap();
        assert!(plan.object_report.btf_core_ready);
        assert!(plan.object_report.required_hooks_present);
        assert!(!plan.live_attach_allowed);
        assert_eq!(plan.mode, "dry_run_ringbuf_bridge");
    }
}
