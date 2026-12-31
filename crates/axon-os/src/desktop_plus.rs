//! Wave L4: Live Local P0 Voice/Vision, Hw Ergonomics, Proton GPU-0 compat.
//! Strictly non-destructive, zero host mutations, zero cloud egress.
use serde::{Deserialize, Serialize};
use std::path::Path;

pub const VOICE_SCHEMA: &str = "axon.os.voice_live/1";
pub const ERGO_SCHEMA: &str = "axon.os.hw_ergonomics/1";
pub const PROTON_SCHEMA: &str = "axon.os.proton_compat/1";

fn on_path(name: &str) -> bool {
    std::env::var_os("PATH").map(|p| std::env::split_paths(&p).any(|d| d.join(name).is_file() || d.join(name).exists())).unwrap_or(false)
}
fn any_on_path(names: &[&str]) -> bool { names.iter().any(|n| on_path(n)) }

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct BackendProbe { pub schema: String, pub pipewire: bool, pub asr: bool, pub tts: bool, pub screen_capture: bool, pub cloud_egress: bool }
pub fn probe_local_backends() -> BackendProbe {
    BackendProbe { schema: VOICE_SCHEMA.into(), pipewire: any_on_path(&["pw-record","wpctl"]), asr: any_on_path(&["whisper-cli","whisper"]), tts: any_on_path(&["piper","espeak-ng"]), screen_capture: any_on_path(&["grim","wl-copy"]), cloud_egress: false }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct WavInfo { pub sample_rate: u32, pub channels: u16, pub bits_per_sample: u16, pub duration_ms: u64 }
pub fn parse_pcm16_wav_header(bytes: &[u8]) -> Result<WavInfo, String> {
    if bytes.len() < 44 { return Err("wav too short".into()); }
    if &bytes[0..4] != b"RIFF" || &bytes[8..12] != b"WAVE" { return Err("not RIFF/WAVE".into()); }
    // Find fmt chunk
    let mut pos = 12usize; let mut fmt: Option<(u16,u16,u32,u16)> = None; let mut data_len: Option<u32> = None;
    while pos + 8 <= bytes.len() {
        let id = &bytes[pos..pos+4]; let sz = u32::from_le_bytes(bytes[pos+4..pos+8].try_into().unwrap()) as usize;
        if id == b"fmt " && sz >= 16 && pos+24 <= bytes.len() {
            let audio = u16::from_le_bytes(bytes[pos+8..pos+10].try_into().unwrap());
            let ch = u16::from_le_bytes(bytes[pos+10..pos+12].try_into().unwrap());
            let sr = u32::from_le_bytes(bytes[pos+12..pos+16].try_into().unwrap());
            let bits = u16::from_le_bytes(bytes[pos+22..pos+24].try_into().unwrap());
            fmt = Some((audio,ch,sr,bits));
        } else if id == b"data" { data_len = Some(sz as u32); break; }
        pos = pos
            .checked_add(8)
            .and_then(|p| p.checked_add(sz))
            .and_then(|p| p.checked_add(sz % 2))
            .ok_or_else(|| "wav chunk size overflow".to_string())?;
    }
    let (audio,ch,sr,bits) = fmt.ok_or("missing fmt chunk")?;
    if audio != 1 { return Err("not PCM".into()); }
    if bits != 16 { return Err("not 16-bit PCM".into()); }
    if sr == 0 || ch == 0 { return Err("invalid rate/channels".into()); }
    let dl = data_len.ok_or("missing data chunk")? as u64;
    let frame = (ch as u64) * 2;
    let duration_ms = if frame>0 && sr>0 { dl / frame * 1000 / sr as u64 } else { 0 };
    Ok(WavInfo{ sample_rate: sr, channels: ch, bits_per_sample: bits, duration_ms })
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DispatchResult { pub schema: String, pub accepted: bool, pub redacted: bool, pub cloud_egress: bool, pub reason: String, pub info: Option<WavInfo> }
pub fn capture_and_dispatch(hw_led: bool, active_window: &str, wav: &[u8]) -> DispatchResult {
    if !hw_led { return DispatchResult{ schema: VOICE_SCHEMA.into(), accepted:false, redacted:false, cloud_egress:false, reason:"hw_led off".into(), info:None }; }
    if crate::desktop_rsi::is_excluded_privacy_app(active_window) {
        return DispatchResult{ schema: VOICE_SCHEMA.into(), accepted:false, redacted:true, cloud_egress:false, reason:"privacy app excluded".into(), info:None };
    }
    match parse_pcm16_wav_header(wav) {
        Ok(info) => DispatchResult{ schema: VOICE_SCHEMA.into(), accepted:true, redacted:false, cloud_egress:false, reason:"ok".into(), info:Some(info) },
        Err(e) => DispatchResult{ schema: VOICE_SCHEMA.into(), accepted:false, redacted:false, cloud_egress:false, reason:e, info:None },
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CaptivePortalStatus { pub schema: String, pub captive: bool, pub taint: String, pub location: Option<String> }
pub fn detect_captive_portal(http_status: u16, location_header: Option<&str>, body: &str) -> CaptivePortalStatus {
    let loc = location_header.map(|s| s.to_string());
    let captive = matches!(http_status, 302|307|308|401|403) && (loc.is_some() || body.to_lowercase().contains("captive") || body.to_lowercase().contains("sign in to network") || body.to_lowercase().contains("login"));
    // 302 alone with location is classic captive redirect
    let captive = captive || (http_status==302 && loc.is_some());
    CaptivePortalStatus{ schema: ERGO_SCHEMA.into(), captive, taint: if captive {"UntrustedExternal".into()} else {"Trusted".into()}, location: loc }
}

pub fn render_wayland_hidpi_config(output_name: &str, scale_pct: u32) -> Result<String, String> {
    if output_name.is_empty()
        || !output_name
            .chars()
            .all(|c| c.is_ascii_alphanumeric() || matches!(c, '.' | '_' | '-'))
    {
        return Err("bad output_name (allowed: [A-Za-z0-9._-])".into());
    }
    if !(100..=300).contains(&scale_pct) { return Err("scale_pct must be 100..=300".into()); }
    let scale_factor = format!("{:.2}", (scale_pct as f64) / 100.0);
    Ok(format!("# axon.os.hw_ergonomics/1\noutput \"{output_name}\" scale {scale_factor}\n# fractional scaling crisp: {scale_pct}%\nxwayland force_zero_scaling true\n"))
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct HibernateSafety { pub schema: String, pub safe: bool, pub reasons: Vec<String> }
pub fn evaluate_hibernate_safety(swap_encrypted: bool, active_kvm_slots: usize) -> HibernateSafety {
    let mut reasons = Vec::new();
    if !swap_encrypted { reasons.push("swap unencrypted".into()); }
    if active_kvm_slots > 0 { reasons.push(format!("{active_kvm_slots} active KVM slots not drained")); }
    HibernateSafety{ schema: ERGO_SCHEMA.into(), safe: reasons.is_empty(), reasons }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PeerDropPlan { pub schema: String, pub peer_ip: String, pub filename: String, pub sha256: String, pub accepted: bool }
pub fn plan_peer_drop(peer_ip: &str, filename: &str, sha256: &str, user_accepted: bool) -> Result<PeerDropPlan, String> {
    let ip = crate::appliance::validate_appliance_bind_address(peer_ip)?;
    if !user_accepted { return Err("user_accepted required".into()); }
    if filename.is_empty() || filename == "." || filename == ".." || filename.contains('/') || filename.contains('\\') || sha256.len()!=64 || !sha256.chars().all(|c| c.is_ascii_hexdigit()) { return Err("bad filename/sha256".into()); }
    Ok(PeerDropPlan{ schema: ERGO_SCHEMA.into(), peer_ip: ip, filename: filename.into(), sha256: sha256.into(), accepted: true })
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ProtonPlan { pub schema: String, pub app_name: String, pub exe_path: String, pub render_node: String, pub wineprefix: String, pub dxvk_filter_device_name: String, pub env: std::collections::BTreeMap<String,String> }
pub fn build_proton_launch_plan(app_name: &str, exe_path: &str, render_node: &str, world_prefix: &str) -> Result<ProtonPlan, String> {
    if app_name.is_empty() || exe_path.is_empty() || world_prefix.is_empty() { return Err("empty field".into()); }
    // Host render node topology: renderD128 = primary GPU-0, renderD129 = AMD iGPU,
    // renderD130 = isolated secondary prod GPU (hard-denied).
    let (device_name, allowed) = match render_node {
        "/dev/dri/renderD128" => ("GPU-0".to_string(), true),
        "/dev/dri/renderD129" => ("iGPU-AMD".to_string(), true),
        "cpu_lavapipe" => ("lavapipe".to_string(), true),
        _ => (String::new(), false),
    };
    if !allowed { return Err(format!("render node not allowed (primary GPU-0 / iGPU / lavapipe only): {render_node}")); }
    let wineprefix = Path::new(world_prefix).join("wineprefix").to_string_lossy().into_owned();
    let mut env = std::collections::BTreeMap::new();
    env.insert("WINEPREFIX".into(), wineprefix.clone());
    env.insert("DXVK_FILTER_DEVICE_NAME".into(), device_name.clone());
    match render_node {
        "/dev/dri/renderD128" => {
            env.insert("DXVK_FILTER_DEVICE_UUID".into(), "gpu0".into());
            env.insert("DRI_PRIME".into(), "0".into());
            env.insert("__GLX_VENDOR_LIBRARY_NAME".into(), "nvidia".into());
        }
        "/dev/dri/renderD129" => {
            env.insert("DRI_PRIME".into(), "1".into());
            env.insert("__GLX_VENDOR_LIBRARY_NAME".into(), "mesa".into());
        }
        _ => {}
    }
    Ok(ProtonPlan{ schema: PROTON_SCHEMA.into(), app_name: app_name.into(), exe_path: exe_path.into(), render_node: render_node.into(), wineprefix, dxvk_filter_device_name: device_name, env })
}

#[cfg(test)]
mod tests {
    use super::*;
    fn wav() -> Vec<u8> {
        let mut v = Vec::new(); v.extend_from_slice(b"RIFF"); v.extend_from_slice(&36u32.to_le_bytes()); v.extend_from_slice(b"WAVEfmt "); v.extend_from_slice(&16u32.to_le_bytes());
        v.extend_from_slice(&1u16.to_le_bytes()); v.extend_from_slice(&1u16.to_le_bytes()); v.extend_from_slice(&8000u32.to_le_bytes()); v.extend_from_slice(&16000u32.to_le_bytes()); v.extend_from_slice(&2u16.to_le_bytes()); v.extend_from_slice(&16u16.to_le_bytes());
        v.extend_from_slice(b"data"); v.extend_from_slice(&16000u32.to_le_bytes()); v.extend_from_slice(&vec![0u8;16000]); v
    }
    #[test] fn wav_ok_and_bad() { assert_eq!(parse_pcm16_wav_header(&wav()).unwrap().duration_ms, 1000); assert!(parse_pcm16_wav_header(&[0u8;10]).is_err()); assert!(parse_pcm16_wav_header(b"NOPE").is_err()); }
    #[test] fn led_and_privacy_gate() { assert!(!capture_and_dispatch(false,"Firefox",&wav()).accepted); let r=capture_and_dispatch(true,"KeePassXC",&wav()); assert!(r.redacted && !r.accepted); assert!(capture_and_dispatch(true,"Firefox",&wav()).accepted); }
    #[test] fn captive() { let s=detect_captive_portal(302,Some("http://captive/login"),""); assert!(s.captive && s.taint=="UntrustedExternal"); assert!(!detect_captive_portal(200,None,"hello").captive); }
    #[test] fn hidpi() { let c = render_wayland_hidpi_config("eDP-1",150).unwrap(); assert!(c.contains("scale 1.50") && c.contains("force_zero_scaling")); assert!(render_wayland_hidpi_config("eDP-1\"evil",150).is_err()); assert!(render_wayland_hidpi_config("eDP-1",99).is_err()); assert!(render_wayland_hidpi_config("eDP-1",301).is_err()); }
    #[test] fn hibernate() { assert!(!evaluate_hibernate_safety(false,0).safe); assert!(!evaluate_hibernate_safety(true,2).safe); assert!(evaluate_hibernate_safety(true,0).safe); }
    #[test] fn peer_drop() { let sha="a".repeat(64); assert!(plan_peer_drop("100.64.0.1","f.bin",&sha,true).is_ok()); assert!(plan_peer_drop("100.64.0.1","..",&sha,true).is_err()); assert!(plan_peer_drop("8.8.8.8","f.bin",&sha,true).is_err()); assert!(plan_peer_drop("100.64.0.1","f.bin",&sha,false).is_err()); }
    #[test] fn proton_gpu0_only() { let p=build_proton_launch_plan("App","/x.exe","/dev/dri/renderD128","/world").unwrap(); assert_eq!(p.env["WINEPREFIX"],"/world/wineprefix"); assert!(build_proton_launch_plan("App","/x.exe","/dev/dri/renderD130","/world").is_err()); assert!(build_proton_launch_plan("App","/x.exe","/dev/dri/renderD999","/world").is_err()); let cpu=build_proton_launch_plan("App","/x.exe","cpu_lavapipe","/world").unwrap(); assert!(!cpu.env.contains_key("DXVK_FILTER_DEVICE_UUID")); }
}
