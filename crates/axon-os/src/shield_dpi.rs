//! Wave N1: pure-Rust PCAP-NG, L2-L7 dissector, Wireshark display filters,
//! and Suricata-style rule engine. No I/O except the scrubbed freeze helper.

use std::collections::VecDeque;
use std::net::IpAddr;
use std::path::Path;

fn be16(b: &[u8], o: usize) -> Result<u16, String> {
    b.get(o..o + 2).map(|s| u16::from_be_bytes([s[0], s[1]])).ok_or_else(|| "truncated".into())
}
fn be32(b: &[u8], o: usize) -> Result<u32, String> {
    b.get(o..o + 4).map(|s| u32::from_be_bytes([s[0], s[1], s[2], s[3]])).ok_or_else(|| "truncated".into())
}
fn push_be64(v: &mut Vec<u8>, x: u64) { v.extend_from_slice(&x.to_be_bytes()); }
fn push_be32(v: &mut Vec<u8>, x: u32) { v.extend_from_slice(&x.to_be_bytes()); }
fn push_be16(v: &mut Vec<u8>, x: u16) { v.extend_from_slice(&x.to_be_bytes()); }
fn pad4(v: &mut Vec<u8>) { while v.len() % 4 != 0 { v.push(0); } }

// ---------- PCAP-NG ----------
pub fn write_pcapng(packets: &[(u64, &[u8])]) -> Vec<u8> {
    let mut out = Vec::new();
    // Section Header Block
    let mut shb = Vec::new();
    push_be32(&mut shb, 0x0A0D0D0A);
    push_be32(&mut shb, 0); // placeholder total length
    push_be32(&mut shb, 0x1A2B3C4D);
    push_be16(&mut shb, 1); push_be16(&mut shb, 0);
    push_be64(&mut shb, u64::MAX);
    pad4(&mut shb);
    let total = (shb.len() + 4) as u32;
    shb[4..8].copy_from_slice(&total.to_be_bytes());
    push_be32(&mut shb, total);
    out.extend_from_slice(&shb);
    // Interface Description Block (Ethernet, linktype 1)
    let mut idb = Vec::new();
    push_be32(&mut idb, 1); push_be32(&mut idb, 0);
    push_be16(&mut idb, 1); push_be16(&mut idb, 0); push_be32(&mut idb, 0);
    let total = (idb.len() + 4) as u32;
    idb[4..8].copy_from_slice(&total.to_be_bytes());
    push_be32(&mut idb, total);
    out.extend_from_slice(&idb);
    // Enhanced Packet Blocks
    for (ts, data) in packets {
        let mut epb = Vec::new();
        push_be32(&mut epb, 6); push_be32(&mut epb, 0);
        push_be32(&mut epb, 0); // interface id
        push_be32(&mut epb, (*ts >> 32) as u32); push_be32(&mut epb, *ts as u32);
        push_be32(&mut epb, data.len() as u32); push_be32(&mut epb, data.len() as u32);
        epb.extend_from_slice(data);
        pad4(&mut epb);
        let total = (epb.len() + 4) as u32;
        epb[4..8].copy_from_slice(&total.to_be_bytes());
        push_be32(&mut epb, total);
        out.extend_from_slice(&epb);
    }
    out
}

pub fn read_pcapng(bytes: &[u8]) -> Result<Vec<(u64, Vec<u8>)>, String> {
    let mut out = Vec::new();
    let mut off = 0usize;
    if bytes.len() < 12 { return Err("pcapng: truncated header".into()); }
    while off < bytes.len() {
        if bytes.len() - off < 12 { return Err("pcapng: truncated block header".into()); }
        let btype = be32(bytes, off)?;
        let total = be32(bytes, off + 4)? as usize;
        if total < 12 || total % 4 != 0 || off + total > bytes.len() {
            return Err("pcapng: malformed/truncated block length".into());
        }
        if be32(bytes, off + total - 4)? as usize != total {
            return Err("pcapng: block trailing length mismatch".into());
        }
        if btype == 6 {
            // EPB body: interface(4) ts_hi(4) ts_lo(4) caplen(4) pktlen(4) data
            if total < 32 { return Err("pcapng: truncated EPB".into()); }
            let ts = ((be32(bytes, off + 12)? as u64) << 32) | be32(bytes, off + 16)? as u64;
            let caplen = be32(bytes, off + 20)? as usize;
            if 28usize.checked_add(caplen).and_then(|v| v.checked_add(4)).map_or(true, |need| need > total) {
                return Err("pcapng: EPB caplen exceeds block".into());
            }
            out.push((ts, bytes[off + 28..off + 28 + caplen].to_vec()));
        }
        off += total;
    }
    Ok(out)
}

fn scrub_bytes(data: &[u8]) -> Vec<u8> {
    let s = String::from_utf8_lossy(data);
    let mut out = String::new();
    let mut rest: &str = &s;
    loop {
        if let Some(idx) = find_ci(rest, "bearer ") {
            out.push_str(&rest[..idx + 7]);
            let after = &rest[idx + 7..];
            let end = after.find(|c: char| c.is_whitespace()).unwrap_or(after.len());
            out.push_str("[REDACTED]");
            rest = &after[end..];
        } else { break; }
    }
    out.push_str(rest);
    // Redact key=value secrets (password=, secret=, api_key=, token=)
    for key in ["password=", "secret=", "api_key=", "apikey=", "token="] {
        let mut res = String::new();
        let mut r = out.clone();
        while let Some(idx) = find_ci(&r, key) {
            res.push_str(&r[..idx + key.len()]);
            let after = &r[idx + key.len()..];
            let end = after.find(|c: char| c.is_whitespace() || c == '&').unwrap_or(after.len());
            res.push_str("[REDACTED]");
            r = after[end..].to_string();
        }
        res.push_str(&r);
        out = res;
    }
    out.into_bytes()
}
fn find_ci(hay: &str, needle: &str) -> Option<usize> {
    hay.to_ascii_lowercase().find(&needle.to_ascii_lowercase())
}

pub struct PcapRingRecorder { pub capacity: usize, frames: VecDeque<(u64, Vec<u8>)> }
impl PcapRingRecorder {
    pub fn new(capacity: usize) -> Self { Self { capacity: capacity.max(1), frames: VecDeque::new() } }
    pub fn record(&mut self, ts: u64, frame: &[u8]) {
        if self.frames.len() >= self.capacity { self.frames.pop_front(); }
        self.frames.push_back((ts, frame.to_vec()));
    }
    pub fn freeze_pcapng_scrubbed(&self, out_path: &Path) -> Result<(), String> {
        let mut owned: Vec<(u64, Vec<u8>)> = Vec::with_capacity(self.frames.len());
        for (t, f) in &self.frames { owned.push((*t, scrub_bytes(f))); }
        let bytes = write_pcapng(&owned.iter().map(|(t, f)| (*t, f.as_slice())).collect::<Vec<_>>());
        use std::io::Write;
        let mut opts = std::fs::OpenOptions::new();
        opts.write(true).create(true).truncate(true);
        #[cfg(unix)] { use std::os::unix::fs::OpenOptionsExt; opts.mode(0o600); }
        let mut file = opts.open(out_path).map_err(|e| e.to_string())?;
        file.write_all(&bytes).map_err(|e| e.to_string())
    }
}

// ---------- Dissector ----------
#[derive(Debug, Clone, Default, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct DissectedPacket {
    pub src_ip: Option<IpAddr>, pub dst_ip: Option<IpAddr>,
    pub proto: String, pub src_port: Option<u16>, pub dst_port: Option<u16>,
    pub tcp_flags: u8, pub seq: u32, pub ack: u32, pub payload: Vec<u8>,
    pub dns_qname: Option<String>, pub dns_qtype: Option<u16>,
    pub tls_sni: Option<String>, pub tls_alpn: Option<String>, pub tls_cipher_count: usize, pub tls_ja4: Option<String>,
    pub http_method: Option<String>, pub http_path: Option<String>, pub http_host: Option<String>, pub http_user_agent: Option<String>,
    pub ssh_banner: Option<String>, pub wireguard: bool,
    #[serde(default)] pub quic_initial: bool,
    #[serde(default)] pub quic_version: Option<u32>,
    #[serde(default)] pub doh_suspected: bool,
}

fn parse_ipv4(b: &[u8]) -> Result<(IpAddr, IpAddr, u8, usize), String> {
    if b.len() < 20 { return Err("truncated IPv4".into()); }
    let ihl = ((b[0] & 0x0f) as usize) * 4;
    if ihl < 20 || b.len() < ihl { return Err("bad IPv4 IHL".into()); }
    let total = be16(b, 2)? as usize;
    if total < ihl || total > b.len() { return Err("bad IPv4 total length".into()); }
    Ok((IpAddr::V4(std::net::Ipv4Addr::new(b[12], b[13], b[14], b[15])),
        IpAddr::V4(std::net::Ipv4Addr::new(b[16], b[17], b[18], b[19])), b[9], ihl))
}
fn parse_ipv6(b: &[u8]) -> Result<(IpAddr, IpAddr, u8, usize), String> {
    if b.len() < 40 { return Err("truncated IPv6".into()); }
    let mut s = [0u8; 16]; s.copy_from_slice(&b[8..24]);
    let mut d = [0u8; 16]; d.copy_from_slice(&b[24..40]);
    Ok((IpAddr::V6(std::net::Ipv6Addr::from(s)), IpAddr::V6(std::net::Ipv6Addr::from(d)), b[6], 40))
}
fn parse_dns(payload: &[u8], pkt: &mut DissectedPacket) {
    if payload.len() < 12 { return; }
    let mut off = 12usize; let mut name = String::new();
    loop {
        if off >= payload.len() { break; }
        let len = payload[off] as usize;
        if len == 0 { off += 1; break; }
        if len & 0xC0 != 0 { break; } // compression pointer: stop
        off += 1;
        if off + len > payload.len() { break; }
        if !name.is_empty() { name.push('.'); }
        name.push_str(&String::from_utf8_lossy(&payload[off..off + len]));
        off += len;
    }
    if !name.is_empty() { pkt.dns_qname = Some(name); }
    if off + 4 <= payload.len() { pkt.dns_qtype = Some(be16(payload, off).unwrap_or(0)); }
}
fn parse_tls(payload: &[u8], pkt: &mut DissectedPacket) {
    // ClientHello: record(5) + handshake_hdr(4) + version(2) + random(32) = 43 bytes before session_id_len
    if payload.len() < 44 || payload[0] != 0x16 || payload[5] != 0x01 { return; }
    let mut off = 5 + 4 + 2 + 32;
    if off + 1 > payload.len() { return; }
    let sess_len = payload[off] as usize; off += 1 + sess_len;
    if off + 2 > payload.len() { return; }
    let cs_len = be16(payload, off).unwrap_or(0) as usize; off += 2;
    let cipher_count = cs_len / 2;
    pkt.tls_cipher_count = cipher_count;
    let mut ciphers = Vec::new();
    for i in 0..cipher_count { if off + 2 * i + 2 <= payload.len() { ciphers.push(be16(payload, off + 2 * i).unwrap_or(0)); } }
    off += cs_len;
    if off + 1 > payload.len() { return; }
    let comp_len = payload[off] as usize; off += 1 + comp_len;
    if off + 2 > payload.len() { return; }
    let ext_total = be16(payload, off).unwrap_or(0) as usize; off += 2;
    let ext_end = (off + ext_total).min(payload.len());
    let mut exts = Vec::new(); let mut alpn = String::new();
    while off + 4 <= ext_end {
        let et = be16(payload, off).unwrap_or(0); let el = be16(payload, off + 2).unwrap_or(0) as usize;
        exts.push(et);
        let body_start = off + 4;
        if body_start + el > ext_end { break; }
        let body = &payload[body_start..body_start + el];
        if et == 0 && body.len() >= 5 { // RFC 6066 server_name: list_len(2) + type(1) + name_len(2) + name
            let nlen = be16(body, 3).unwrap_or(0) as usize;
            if 5 + nlen <= body.len() { pkt.tls_sni = Some(String::from_utf8_lossy(&body[5..5 + nlen]).into_owned()); }
        } else if et == 16 && body.len() >= 3 { // RFC 7301 ALPN: list_len(2) + proto_len(1) + proto
            let l = body[2] as usize;
            if 3 + l <= body.len() { alpn = String::from_utf8_lossy(&body[3..3 + l]).into_owned(); }
        }
        off = body_start + el;
    }
    if !alpn.is_empty() { pkt.tls_alpn = Some(alpn.clone()); }
    let ver = if payload.len() >= 11 { format!("0x{:02x}{:02x}", payload[9], payload[10]) } else { "0x0303".into() };
    pkt.tls_ja4 = Some(crate::shield::compute_ja4_fingerprint(&ver, pkt.tls_sni.is_some(), &ciphers, &exts, &alpn));
}
fn parse_http(payload: &[u8], pkt: &mut DissectedPacket) {
    let text = String::from_utf8_lossy(payload);
    let mut lines = text.lines();
    if let Some(first) = lines.next() {
        let parts: Vec<&str> = first.split_whitespace().collect();
        if parts.len() >= 2 && matches!(parts[0], "GET" | "POST" | "PUT" | "DELETE" | "HEAD" | "PATCH" | "OPTIONS") {
            pkt.http_method = Some(parts[0].into()); pkt.http_path = Some(parts[1].into());
        }
    }
    for line in lines {
        if let Some((k, v)) = line.split_once(':') {
            match k.trim().to_ascii_lowercase().as_str() {
                "host" => pkt.http_host = Some(v.trim().into()),
                "user-agent" => pkt.http_user_agent = Some(v.trim().into()),
                _ => {}
            }
        }
    }
}

pub fn dissect_packet(raw: &[u8]) -> Result<DissectedPacket, String> {
    if raw.len() < 14 { return Err("truncated Ethernet frame".into()); }
    let ethertype = be16(raw, 12)?;
    let mut pkt = DissectedPacket::default();
    let (src, dst, proto_num, hdr_len) = match ethertype {
        0x0800 => parse_ipv4(&raw[14..])?,
        0x86DD => parse_ipv6(&raw[14..])?,
        _ => return Err(format!("unsupported EtherType 0x{ethertype:04x}")),
    };
    pkt.src_ip = Some(src); pkt.dst_ip = Some(dst);
    let l4 = &raw[14 + hdr_len..];
    match proto_num {
        6 => {
            pkt.proto = "tcp".into();
            if l4.len() < 20 { return Err("truncated TCP".into()); }
            pkt.src_port = Some(be16(l4, 0)?); pkt.dst_port = Some(be16(l4, 2)?);
            pkt.seq = be32(l4, 4)?; pkt.ack = be32(l4, 8)?;
            pkt.tcp_flags = l4[13];
            let data_off = ((l4[12] >> 4) as usize) * 4;
            if data_off < 20 || data_off > l4.len() { return Err("bad TCP data offset".into()); }
            let payload = &l4[data_off..];
            if pkt.dst_port == Some(53) || pkt.src_port == Some(53) { parse_dns(payload, &mut pkt); }
            if payload.len() >= 3 && payload[0] == 0x16 && payload[1] == 0x03 { parse_tls(payload, &mut pkt); }
            if payload.starts_with(b"SSH-") { pkt.ssh_banner = Some(String::from_utf8_lossy(payload).lines().next().unwrap_or("").to_owned()); }
            if payload.first() == Some(&1) && payload.len() >= 148 { pkt.wireguard = true; }
            if payload.first().is_some_and(|c| c.is_ascii_uppercase()) && payload.windows(4).any(|w| w == b"HTTP") || payload.starts_with(b"GET ") || payload.starts_with(b"POST ") || payload.starts_with(b"PUT ") || payload.starts_with(b"DELETE ") || payload.starts_with(b"HEAD ") { parse_http(payload, &mut pkt); }
            pkt.payload = payload.to_vec();
        }
        17 => {
            pkt.proto = "udp".into();
            if l4.len() < 8 { return Err("truncated UDP".into()); }
            pkt.src_port = Some(be16(l4, 0)?); pkt.dst_port = Some(be16(l4, 2)?);
            let len = be16(l4, 4)? as usize;
            if len < 8 || len > l4.len() { return Err("bad UDP length".into()); }
            let payload = &l4[8..len];
            if pkt.dst_port == Some(53) || pkt.src_port == Some(53) { parse_dns(payload, &mut pkt); }
            if payload.first() == Some(&1) && payload.len() >= 148 { pkt.wireguard = true; }
            if (pkt.dst_port == Some(443) || pkt.src_port == Some(443)) && payload.len() >= 6 && (payload[0] & 0x80) != 0 && ((payload[0] & 0x30) >> 4) == 0 {
                pkt.quic_initial = true; pkt.quic_version = Some(be32(payload, 1).unwrap_or(0));
            }
            pkt.payload = payload.to_vec();
        }
        1 => { pkt.proto = "icmp".into(); pkt.payload = l4.to_vec(); }
        _ => { pkt.proto = format!("ip-{proto_num}"); pkt.payload = l4.to_vec(); }
    }
    pkt.doh_suspected = pkt.http_path.as_deref().is_some_and(|p| p.contains("/dns-query"))
        || pkt.tls_sni.as_deref().is_some_and(|s| matches!(s, "dns.google" | "cloudflare-dns.com" | "mozilla.cloudflare-dns.com" | "dns.quad9.net"));
    Ok(pkt)
}

// ---------- Display filters ----------
fn eval_pred(pkt: &DissectedPacket, pred: &str) -> Result<bool, String> {
    let pred = pred.trim();
    let (lhs, op, rhs) = if let Some((l, r)) = pred.split_once("==") {
        (l.trim(), "==", r.trim().trim_matches('"'))
    } else if let Some((l, r)) = pred.split_once("!=") {
        (l.trim(), "!=", r.trim().trim_matches('"'))
    } else if let Some((l, r)) = pred.split_once(" contains ") {
        (l.trim(), "contains", r.trim().trim_matches('"'))
    } else {
        return Err(format!("bad predicate: {pred}"));
    };
    let cmp_str = |hay: &Option<String>, needle: &str| match op {
        "contains" => hay.as_deref().map(|h| h.to_ascii_lowercase().contains(&needle.to_ascii_lowercase())).unwrap_or(false),
        "!=" => hay.as_deref().map(|h| !h.eq_ignore_ascii_case(needle)).unwrap_or(true),
        _ => hay.as_deref().map(|h| h.eq_ignore_ascii_case(needle)).unwrap_or(false),
    };
    match lhs {
        "ip.src" => {
            let eq = pkt.src_ip.map(|i| i.to_string() == rhs).unwrap_or(false);
            Ok(if op == "!=" { !eq } else { eq })
        }
        "ip.dst" => {
            let eq = pkt.dst_ip.map(|i| i.to_string() == rhs).unwrap_or(false);
            Ok(if op == "!=" { !eq } else { eq })
        }
        "tcp.port" => {
            let port = rhs.parse::<u16>().map_err(|_| "bad port")?;
            let eq = pkt.proto == "tcp" && (pkt.src_port == Some(port) || pkt.dst_port == Some(port));
            Ok(if op == "!=" { !eq } else { eq })
        }
        "udp.port" => {
            let port = rhs.parse::<u16>().map_err(|_| "bad port")?;
            let eq = pkt.proto == "udp" && (pkt.src_port == Some(port) || pkt.dst_port == Some(port));
            Ok(if op == "!=" { !eq } else { eq })
        }
        "proto" => {
            let eq = pkt.proto.eq_ignore_ascii_case(rhs);
            Ok(if op == "!=" { !eq } else { eq })
        }
        "tls.sni" => Ok(cmp_str(&pkt.tls_sni, rhs)),
        "dns.qname" => Ok(cmp_str(&pkt.dns_qname, rhs)),
        "http.host" => Ok(cmp_str(&pkt.http_host, rhs)),
        _ => Err(format!("unsupported predicate: {lhs}")),
    }
}
pub fn matches_display_filter(pkt: &DissectedPacket, filter: &str) -> Result<bool, String> {
    // Split on || first, then && (&& binds tighter).
    for or_part in filter.split("||") {
        let mut ok = true;
        for and_part in or_part.split("&&") {
            if !eval_pred(pkt, and_part)? { ok = false; break; }
        }
        if ok { return Ok(true); }
    }
    Ok(false)
}

// ---------- Suricata rules ----------
#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct SuricataRule {
    pub action: String, pub proto: String, pub src_net: String, pub src_port: String,
    pub dst_net: String, pub dst_port: String, pub msg: String,
    pub contents: Vec<(String, bool)>, // (pattern, nocase)
    pub sid: u32, pub rev: u32, pub classtype: Option<String>,
    #[serde(default)] pub sticky_buffer: Option<String>,
    #[serde(default)] pub flow_dir: Option<String>,
}
#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct SuricataMatch { pub sid: u32, pub msg: String, pub action: String }

fn parse_port(s: &str) -> Result<String, String> {
    if s == "any" || s.parse::<u16>().is_ok() || s.contains(':') || s.contains('-') { Ok(s.into()) } else { Err(format!("bad port {s}")) }
}
fn port_matches(rule_port: &str, port: Option<u16>) -> bool {
    if rule_port == "any" { return true; }
    let Some(p) = port else { return false };
    if let Ok(n) = rule_port.parse::<u16>() { return p == n; }
    if let Some((a, b)) = rule_port.split_once(':') {
        let lo = a.parse::<u16>().unwrap_or(0); let hi = b.parse::<u16>().unwrap_or(65535);
        return p >= lo && p <= hi;
    }
    if let Some((a, b)) = rule_port.split_once('-') {
        if let (Ok(lo), Ok(hi)) = (a.parse::<u16>(), b.parse::<u16>()) { return p >= lo && p <= hi; }
    }
    false
}
fn net_matches(net: &str, ip: Option<IpAddr>) -> bool {
    if net == "any" { return true; }
    let Some(ip) = ip else { return false };
    if let Some((addr, prefix)) = net.split_once('/') {
        let Ok(prefix) = prefix.parse::<u32>() else { return false };
        let Ok(a) = addr.parse::<IpAddr>() else { return false };
        match (a, ip) {
            (IpAddr::V4(x), IpAddr::V4(y)) => {
                if prefix > 32 { return false; }
                let mask = if prefix == 0 { 0 } else { u32::MAX << (32 - prefix) };
                u32::from(x) & mask == u32::from(y) & mask
            }
            (IpAddr::V6(x), IpAddr::V6(y)) => {
                if prefix > 128 { return false; }
                let mut xb = x.octets(); let mut yb = y.octets();
                let full = (prefix / 8) as usize; let rem = prefix % 8;
                let zero_from = if rem > 0 && full < 16 {
                    let m = 0xFFu8 << (8 - rem);
                    xb[full] &= m; yb[full] &= m;
                    full + 1
                } else {
                    full
                };
                for i in zero_from..16 { xb[i] = 0; yb[i] = 0; }
                xb == yb
            }
            _ => false,
        }
    } else { net.parse::<IpAddr>().map(|a| a == ip).unwrap_or(false) }
}

pub fn decode_suricata_content(raw: &str) -> Vec<u8> {
    let mut out = Vec::new(); let mut chars = raw.chars().peekable();
    while let Some(c) = chars.next() {
        if c == '|' {
            let mut hex = String::new();
            for c2 in chars.by_ref() { if c2 == '|' { break; } hex.push(c2); }
            for tok in hex.split_whitespace() {
                if let Ok(b) = u8::from_str_radix(tok, 16) { out.push(b); }
            }
        } else { let mut buf = [0u8; 4]; out.extend_from_slice(c.encode_utf8(&mut buf).as_bytes()); }
    }
    out
}
fn bytes_contains_ci(hay: &[u8], needle: &[u8]) -> bool {
    if needle.is_empty() { return true; }
    if needle.len() > hay.len() { return false; }
    hay.windows(needle.len()).any(|w| w.iter().zip(needle).all(|(a, b)| a.eq_ignore_ascii_case(b)))
}
pub fn parse_suricata_rule(line: &str) -> Result<SuricataRule, String> {
    let line = line.trim();
    if line.is_empty() || line.starts_with('#') { return Err("empty/comment rule".into()); }
    let open = line.find('(').ok_or("missing options '('")?;
    let close = line.rfind(')').ok_or("missing options ')'")?;
    if close < open { return Err("bad options parens".into()); }
    let head: Vec<&str> = line[..open].split_whitespace().collect();
    if head.len() != 7 || (head[4] != "->" && head[4] != "<>") { return Err(format!("bad rule header: {}", &line[..open])); }
    let mut rule = SuricataRule {
        action: head[0].into(), proto: head[1].to_ascii_lowercase(), src_net: head[2].into(),
        src_port: parse_port(head[3])?, dst_net: head[5].into(), dst_port: parse_port(head[6])?,
        msg: String::new(), contents: Vec::new(), sid: 0, rev: 0, classtype: None, sticky_buffer: None, flow_dir: None,
    };
    // Split options on ';' respecting quotes.
    let opts = &line[open + 1..close];
    let mut cur = String::new(); let mut in_q = false;
    let mut parts = Vec::new();
    for c in opts.chars() {
        match c { '"' => { in_q = !in_q; cur.push(c); } ';' if !in_q => { parts.push(cur.clone()); cur.clear(); } _ => cur.push(c) }
    }
    if !cur.trim().is_empty() { parts.push(cur); }
    let mut pending_content: Option<String> = None;
    for part in parts {
        let p = part.trim(); if p.is_empty() { continue; }
        if let Some(v) = p.strip_prefix("msg:") { rule.msg = v.trim().trim_matches('"').into(); }
        else if let Some(v) = p.strip_prefix("content:") {
            if let Some(prev) = pending_content.take() { rule.contents.push((prev, false)); }
            let val = v.trim().trim_matches('"').into();
            pending_content = Some(val);
        } else if p == "nocase" {
            if let Some(c) = pending_content.take() { rule.contents.push((c, true)); }
        } else if let Some(v) = p.strip_prefix("sid:") { rule.sid = v.trim().parse().map_err(|_| "bad sid")?; }
        else if let Some(v) = p.strip_prefix("rev:") { rule.rev = v.trim().parse().unwrap_or(1); }
        else if let Some(v) = p.strip_prefix("classtype:") { rule.classtype = Some(v.trim().trim_matches('"').into()); }
        else if matches!(p, "http.uri" | "http.host" | "http.user_agent" | "tls.sni" | "dns.query") { rule.sticky_buffer = Some(p.into()); }
        else if let Some(v) = p.strip_prefix("flow:") {
            if v.contains("to_server") { rule.flow_dir = Some("to_server".into()); }
            else if v.contains("to_client") { rule.flow_dir = Some("to_client".into()); }
        }
        else if let Some(c) = pending_content.take() { rule.contents.push((c, false)); }
    }
    if let Some(c) = pending_content.take() { rule.contents.push((c, false)); }
    if rule.sid == 0 { return Err("rule missing sid".into()); }
    Ok(rule)
}

pub struct SuricataRuleEngine { rules: Vec<SuricataRule> }
impl SuricataRuleEngine {
    pub fn new() -> Self { Self { rules: Vec::new() } }
    pub fn with_builtin_rules() -> Self {
        let mut e = Self::new();
        let builtins = [
            r#"alert tcp any any -> any any (msg:"Reverse shell /bin/sh -i"; content:"/bin/sh -i"; nocase; sid:1000001; rev:1; classtype:trojan-activity;)"#,
            r#"alert tcp any any -> any any (msg:"Log4Shell JNDI LDAP"; content:"jndi:ldap"; nocase; sid:1000002; rev:1; classtype:attempted-admin;)"#,
            r#"alert tcp any any -> any any (msg:"SQL injection UNION SELECT"; content:"UNION SELECT"; nocase; sid:1000003; rev:1; classtype:attempted-sql-injection;)"#,
            r#"alert tcp any any -> any any (msg:"Cobalt Strike pixel.gif beacon"; content:"/pixel.gif"; nocase; sid:1000004; rev:1; classtype:trojan-activity;)"#,
            r#"alert tcp any any -> any any (msg:"Cleartext Authorization Bearer"; content:"Authorization: Bearer"; nocase; sid:1000005; rev:1; classtype:policy-violation;)"#,
            r#"alert tcp any any -> any any (msg:"AWS access key prefix"; content:"AKIA"; sid:1000006; rev:1; classtype:policy-violation;)"#,
            concat!(r#"alert tcp any any -> any any (msg:"PEM private key header"; content:"-----BEGIN "#, r#"PRIVATE KEY-----"; sid:1000007; rev:1; classtype:policy-violation;)"#),
            r#"alert tcp any any -> any any (msg:"Suspicious /etc/shadow access"; content:"/etc/shadow"; nocase; sid:1000008; rev:1; classtype:attempted-admin;)"#,
        ];
        for b in builtins { if let Ok(r) = parse_suricata_rule(b) { e.rules.push(r); } }
        e
    }
    pub fn load_rules_str(&mut self, text: &str) -> Result<usize, String> {
        let mut n = 0;
        for line in text.lines() {
            let t = line.trim();
            if t.is_empty() || t.starts_with('#') { continue; }
            self.rules.push(parse_suricata_rule(t)?); n += 1;
        }
        Ok(n)
    }
    pub fn rules(&self) -> &[SuricataRule] { &self.rules }
    pub fn evaluate_packet(&self, pkt: &DissectedPacket) -> Vec<SuricataMatch> {
        let mut hits = Vec::new();
        for r in &self.rules {
            if r.proto != "any" && r.proto != pkt.proto { continue; }
            if !net_matches(&r.src_net, pkt.src_ip) || !net_matches(&r.dst_net, pkt.dst_ip) { continue; }
            if !port_matches(&r.src_port, pkt.src_port) || !port_matches(&r.dst_port, pkt.dst_port) { continue; }
            let buffer: &[u8] = match r.sticky_buffer.as_deref() {
                Some("http.uri") => pkt.http_path.as_deref().unwrap_or("").as_bytes(),
                Some("http.host") => pkt.http_host.as_deref().unwrap_or("").as_bytes(),
                Some("http.user_agent") => pkt.http_user_agent.as_deref().unwrap_or("").as_bytes(),
                Some("tls.sni") => pkt.tls_sni.as_deref().unwrap_or("").as_bytes(),
                Some("dns.query") => pkt.dns_qname.as_deref().unwrap_or("").as_bytes(),
                _ => &pkt.payload,
            };
            let mut ok = true;
            for (pat, nocase) in &r.contents {
                let needle = decode_suricata_content(pat);
                let found = if *nocase { bytes_contains_ci(buffer, &needle) } else { buffer.windows(needle.len().max(1)).any(|w| w == needle.as_slice()) && !needle.is_empty() || needle.is_empty() };
                if !found { ok = false; break; }
            }
            if ok { hits.push(SuricataMatch { sid: r.sid, msg: r.msg.clone(), action: r.action.clone() }); }
        }
        hits
    }
}
impl Default for SuricataRuleEngine { fn default() -> Self { Self::new() } }

#[cfg(test)]
mod tests {
    use super::*;

    fn build_eth_ipv4_tcp(src: [u8; 4], dst: [u8; 4], sport: u16, dport: u16, flags: u8, payload: &[u8]) -> Vec<u8> {
        let mut f = vec![0u8; 14];
        f[12] = 0x08; f[13] = 0x00; // IPv4
        let ip_total = (20 + 20 + payload.len()) as u16;
        let mut ip = vec![0u8; 20];
        ip[0] = 0x45;
        ip[2..4].copy_from_slice(&ip_total.to_be_bytes());
        ip[8] = 64;
        ip[9] = 6; // TCP
        ip[12..16].copy_from_slice(&src);
        ip[16..20].copy_from_slice(&dst);
        let mut tcp = vec![0u8; 20];
        tcp[0..2].copy_from_slice(&sport.to_be_bytes());
        tcp[2..4].copy_from_slice(&dport.to_be_bytes());
        tcp[12] = 0x50; // 20B header
        tcp[13] = flags;
        f.extend_from_slice(&ip);
        f.extend_from_slice(&tcp);
        f.extend_from_slice(payload);
        f
    }

    fn build_eth_ipv4_udp(src: [u8; 4], dst: [u8; 4], sport: u16, dport: u16, payload: &[u8]) -> Vec<u8> {
        let mut f = vec![0u8; 14];
        f[12] = 0x08; f[13] = 0x00;
        let ip_total = (20 + 8 + payload.len()) as u16;
        let mut ip = vec![0u8; 20];
        ip[0] = 0x45;
        ip[2..4].copy_from_slice(&ip_total.to_be_bytes());
        ip[8] = 64;
        ip[9] = 17; // UDP
        ip[12..16].copy_from_slice(&src);
        ip[16..20].copy_from_slice(&dst);
        let mut udp = vec![0u8; 8];
        udp[0..2].copy_from_slice(&sport.to_be_bytes());
        udp[2..4].copy_from_slice(&dport.to_be_bytes());
        let ulen = (8 + payload.len()) as u16;
        udp[4..6].copy_from_slice(&ulen.to_be_bytes());
        f.extend_from_slice(&ip);
        f.extend_from_slice(&udp);
        f.extend_from_slice(payload);
        f
    }

    fn build_tls_client_hello(sni: &str, alpn: &str) -> Vec<u8> {
        let mut exts = Vec::new();
        // SNI extension (0x0000)
        let sni_b = sni.as_bytes();
        let sni_list_len = (1 + 2 + sni_b.len()) as u16;
        let sni_ext_len = (2 + sni_list_len) as u16;
        exts.extend_from_slice(&0u16.to_be_bytes());
        exts.extend_from_slice(&sni_ext_len.to_be_bytes());
        exts.extend_from_slice(&sni_list_len.to_be_bytes());
        exts.push(0); // host_name
        exts.extend_from_slice(&(sni_b.len() as u16).to_be_bytes());
        exts.extend_from_slice(sni_b);
        // ALPN extension (0x0010)
        let alpn_b = alpn.as_bytes();
        let alpn_list_len = (1 + alpn_b.len()) as u16;
        let alpn_ext_len = (2 + alpn_list_len) as u16;
        exts.extend_from_slice(&16u16.to_be_bytes());
        exts.extend_from_slice(&alpn_ext_len.to_be_bytes());
        exts.extend_from_slice(&alpn_list_len.to_be_bytes());
        exts.push(alpn_b.len() as u8);
        exts.extend_from_slice(alpn_b);

        let mut body = Vec::new();
        body.extend_from_slice(&[0x03, 0x03]); // TLS 1.2
        body.extend_from_slice(&[0x11; 32]); // random
        body.push(0); // session_id len
        body.extend_from_slice(&4u16.to_be_bytes()); // 2 ciphers
        body.extend_from_slice(&[0x13, 0x01, 0x13, 0x02]);
        body.extend_from_slice(&[1, 0]); // compression
        body.extend_from_slice(&(exts.len() as u16).to_be_bytes());
        body.extend_from_slice(&exts);

        let mut rec = vec![0x16, 0x03, 0x01];
        let hs_len = body.len() as u32;
        rec.extend_from_slice(&((4 + hs_len) as u16).to_be_bytes());
        rec.push(0x01); // ClientHello
        rec.extend_from_slice(&[(hs_len >> 16) as u8, (hs_len >> 8) as u8, hs_len as u8]);
        rec.extend_from_slice(&body);
        rec
    }

    #[test]
    fn test_pcapng_roundtrip_malformed_and_scrubbed_ring() {
        let f1 = build_eth_ipv4_tcp([100, 64, 0, 1], [100, 64, 0, 5], 50000, 80, 0x18, b"GET / HTTP/1.1\r\nAuthorization: Bearer supersecret999\r\nHost: api.axon.local\r\n\r\n");
        let raw_pcap = write_pcapng(&[(123456, &f1)]);
        let parsed = read_pcapng(&raw_pcap).unwrap();
        assert_eq!(parsed.len(), 1);
        assert_eq!(parsed[0].0, 123456);
        assert_eq!(parsed[0].1, f1);
        assert!(read_pcapng(&raw_pcap[..10]).is_err());

        let mut ring = PcapRingRecorder::new(4);
        ring.record(999, &f1);
        let out_p = std::env::temp_dir().join(format!("axon-shark-{}.pcapng", std::process::id()));
        ring.freeze_pcapng_scrubbed(&out_p).unwrap();
        let disk = std::fs::read(&out_p).unwrap();
        assert!(!String::from_utf8_lossy(&disk).contains("supersecret999"));
        let _ = std::fs::remove_file(&out_p);
    }

    #[test]
    fn test_l2_l7_dissectors_display_filters_and_suricata_engine() {
        // HTTP + Suricata reverse-shell & ET-Open rule
        let http_f = build_eth_ipv4_tcp([100, 64, 0, 2], [100, 64, 0, 9], 44100, 8080, 0x18, b"POST /cmd HTTP/1.1\r\nHost: svc.axon.local\r\nUser-Agent: curl/8\r\n\r\n/bin/sh -i");
        let p_http = dissect_packet(&http_f).unwrap();
        assert_eq!(p_http.http_method.as_deref(), Some("POST"));
        assert_eq!(p_http.http_host.as_deref(), Some("svc.axon.local"));
        assert!(matches_display_filter(&p_http, "ip.dst == 100.64.0.9 && http.host contains axon").unwrap());
        assert!(!matches_display_filter(&p_http, "tcp.port == 443").unwrap());

        let mut eng = SuricataRuleEngine::with_builtin_rules();
        assert!(eng.rules().len() >= 8);
        let hits = eng.evaluate_packet(&p_http);
        assert!(hits.iter().any(|h| h.sid == 1000001));
        let loaded = eng.load_rules_str(r#"drop tcp any any -> any 8080 (msg:"ET Custom Probe"; content:"/cmd"; sid:2000001; rev:1;)"#).unwrap();
        assert_eq!(loaded, 1);
        assert!(eng.evaluate_packet(&p_http).iter().any(|h| h.sid == 2000001 && h.action == "drop"));

        // TLS ClientHello SNI + ALPN + JA4
        let tls_f = build_eth_ipv4_tcp([10, 0, 0, 1], [1, 1, 1, 1], 51000, 443, 0x18, &build_tls_client_hello("api.github.com", "h2"));
        let p_tls = dissect_packet(&tls_f).unwrap();
        assert_eq!(p_tls.tls_sni.as_deref(), Some("api.github.com"));
        assert_eq!(p_tls.tls_alpn.as_deref(), Some("h2"));
        assert!(p_tls.tls_ja4.is_some());
        assert!(matches_display_filter(&p_tls, "tcp.port == 443 && tls.sni contains github").unwrap());

        // DNS + SSH
        let dns_q = crate::shield_live::build_dns_query(0x1234, "evil.c2.example");
        let dns_f = build_eth_ipv4_udp([10, 0, 0, 2], [8, 8, 8, 8], 53000, 53, &dns_q);
        let p_dns = dissect_packet(&dns_f).unwrap();
        assert_eq!(p_dns.dns_qname.as_deref(), Some("evil.c2.example"));
        assert!(matches_display_filter(&p_dns, "udp.port == 53 && dns.qname contains c2").unwrap());

        let ssh_f = build_eth_ipv4_tcp([10, 0, 0, 3], [10, 0, 0, 4], 40000, 22, 0x18, b"SSH-2.0-OpenSSH_9.6\r\n");
        let p_ssh = dissect_packet(&ssh_f).unwrap();
        assert_eq!(p_ssh.ssh_banner.as_deref(), Some("SSH-2.0-OpenSSH_9.6"));
    }

    #[test]
    fn test_suricata_et_open_hex_patterns_and_sticky_buffers() {
        let mut eng = SuricataRuleEngine::new();
        eng.load_rules_str(concat!(
            r#"alert tcp any any -> any any (msg:"bin"; content:"|de ad be ef|"; sid:3000001; rev:1;)"#,
            "\n",
            r#"alert tcp any any -> any 443 (msg:"sni"; tls.sni; content:"evil-c2"; sid:3000002; rev:1;)"#,
            "\n",
            r#"alert tcp any any -> any any (msg:"uri"; http.uri; content:"/dns-query"; sid:3000003; rev:1;)"#,
            "\n",
            r#"alert udp any any -> any 53 (msg:"dns"; dns.query; content:"tunnel"; sid:3000004; rev:1;)"#,
        )).unwrap();
        let bin = dissect_packet(&build_eth_ipv4_tcp([10,0,0,1],[10,0,0,2],40000,80,0x18,&[0xde,0xad,0xbe,0xef])).unwrap();
        assert!(eng.evaluate_packet(&bin).iter().any(|h| h.sid==3000001));
        let tls = dissect_packet(&build_eth_ipv4_tcp([10,0,0,1],[1,1,1,1],51000,443,0x18,&build_tls_client_hello("evil-c2.example","h2"))).unwrap();
        assert!(eng.evaluate_packet(&tls).iter().any(|h| h.sid==3000002));
        let http = dissect_packet(&build_eth_ipv4_tcp([10,0,0,1],[10,0,0,2],40000,443,0x18,b"GET /dns-query HTTP/1.1\r\nHost: x\r\n\r\n")).unwrap();
        assert!(eng.evaluate_packet(&http).iter().any(|h| h.sid==3000003));
        let dns_q = crate::shield_live::build_dns_query(0x1234, "tunnel.example");
        let dns = dissect_packet(&build_eth_ipv4_udp([10,0,0,1],[8,8,8,8],53000,53,&dns_q)).unwrap();
        assert!(eng.evaluate_packet(&dns).iter().any(|h| h.sid==3000004));
    }
    #[test]
    fn test_quic_initial_and_doh_detection() {
        let mut quic = vec![0xc0, 0x00, 0x00, 0x00, 0x01, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00];
        quic.extend_from_slice(&[0u8; 32]);
        let p = dissect_packet(&build_eth_ipv4_udp([10,0,0,1],[1,1,1,1],50000,443,&quic)).unwrap();
        assert!(p.quic_initial); assert_eq!(p.quic_version, Some(1));
        let tls = dissect_packet(&build_eth_ipv4_tcp([10,0,0,1],[1,1,1,1],51000,443,0x18,&build_tls_client_hello("dns.google","h2"))).unwrap();
        assert!(tls.doh_suspected);
    }
}
