//! Wave M1: read-only host activity monitor, crash tickets, app store.
pub const ACTIVITY_MONITOR_SCHEMA: &str = "axon.os.activity_monitor/1";

#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct HostActivity {
    pub schema: String,
    pub mem_used_mb: u64,
    pub mem_total_mb: u64,
    pub mem_available_mb: u64,
    pub load_1m: f64,
    pub load_5m: f64,
    pub load_15m: f64,
    pub uptime_secs: u64,
    pub rpc_p50_us: u64,
    pub rpc_p99_us: u64,
    pub rpc_samples: usize,
    pub active_rooms: usize,
    pub active_worlds: usize,
}

fn percentile(sorted: &[u64], pct: f64) -> u64 {
    if sorted.is_empty() { return 0; }
    if sorted.len() == 1 { return sorted[0]; }
    let pos = (pct / 100.0) * (sorted.len() as f64 - 1.0);
    let lo = pos.floor() as usize;
    let hi = pos.ceil().min((sorted.len() - 1) as f64) as usize;
    let frac = pos - (lo as f64);
    ((sorted[lo] as f64) * (1.0 - frac) + (sorted[hi] as f64) * frac).round() as u64
}
pub fn rpc_percentiles_us(latencies: &[u64]) -> (u64, u64) {
    let mut s: Vec<u64> = latencies.to_vec(); s.sort_unstable();
    (percentile(&s, 50.0), percentile(&s, 99.0))
}
fn parse_kb(line: &str) -> Option<u64> {
    line.split_whitespace().nth(1)?.parse().ok()
}
pub fn collect_host_activity(rpc_latencies_us: &[u64], active_rooms: usize, active_worlds: usize) -> HostActivity {
    let (mut total_kb, mut avail_kb, mut free_kb) = (0u64, 0u64, 0u64);
    if let Ok(mem) = std::fs::read_to_string("/proc/meminfo") {
        for l in mem.lines() {
            if l.starts_with("MemTotal:") { total_kb = parse_kb(l).unwrap_or(0); }
            else if l.starts_with("MemAvailable:") { avail_kb = parse_kb(l).unwrap_or(0); }
            else if l.starts_with("MemFree:") { free_kb = parse_kb(l).unwrap_or(0); }
        }
    }
    let mem_total_mb = total_kb / 1024;
    let mem_used_mb = if total_kb > avail_kb { (total_kb - avail_kb) / 1024 } else if total_kb > free_kb { (total_kb - free_kb) / 1024 } else { 0 };
    let (mut l1, mut l5, mut l15) = (0.0, 0.0, 0.0);
    if let Ok(s) = std::fs::read_to_string("/proc/loadavg") {
        let p: Vec<&str> = s.split_whitespace().collect();
        if p.len() >= 3 { l1 = p[0].parse().unwrap_or(0.0); l5 = p[1].parse().unwrap_or(0.0); l15 = p[2].parse().unwrap_or(0.0); }
    }
    let uptime_secs = std::fs::read_to_string("/proc/uptime").ok().and_then(|s| s.split_whitespace().next()?.parse::<f64>().ok()).map(|v| v as u64).unwrap_or(0);
    let (rpc_p50_us, rpc_p99_us) = rpc_percentiles_us(rpc_latencies_us);
    HostActivity { schema: ACTIVITY_MONITOR_SCHEMA.into(), mem_used_mb, mem_total_mb, mem_available_mb: avail_kb / 1024, load_1m: l1, load_5m: l5, load_15m: l15, uptime_secs, rpc_p50_us, rpc_p99_us, rpc_samples: rpc_latencies_us.len(), active_rooms, active_worlds }
}
impl HostActivity { pub fn to_json(&self) -> serde_json::Value { serde_json::to_value(self).unwrap_or_default() } }

#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct CrashTicket {
    pub schema: String, pub component: String, pub error: String, pub scrubbed: bool, pub ready_for_rsi_inbox: bool,
}
pub fn record_crash_ticket(component: &str, raw_error: &str) -> CrashTicket {
    let scrubbed = crate::shell::scrub_secrets(raw_error);
    CrashTicket { schema: ACTIVITY_MONITOR_SCHEMA.into(), component: component.to_string(), error: scrubbed, scrubbed: true, ready_for_rsi_inbox: true }
}

#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct AppEntry { pub id: String, pub name: String, pub description: String, pub verified: bool, pub category: String }
#[derive(Debug, Clone)]
pub struct AppStoreCatalog { entries: Vec<AppEntry> }
impl Default for AppStoreCatalog {
    fn default() -> Self { Self { entries: vec![
        AppEntry{id:"axon-browser".into(), name:"Axon Browser".into(), description:"Verified Axon web browser".into(), verified:true, category:"browser".into()},
        AppEntry{id:"axon-sh".into(), name:"Axon Shell".into(), description:"Verified Axon shell".into(), verified:true, category:"shell".into()},
        AppEntry{id:"axon-shield".into(), name:"Axon Shield".into(), description:"Verified security shield".into(), verified:true, category:"security".into()},
        AppEntry{id:"mesa-vulkan".into(), name:"Mesa Vulkan".into(), description:"Vulkan graphics driver pack".into(), verified:true, category:"gpu".into()},
        AppEntry{id:"proton-gpu0-compat".into(), name:"Proton GPU0 Compat".into(), description:"Proton compatibility pack for GPU0".into(), verified:true, category:"compat".into()},
        AppEntry{id:"axon.notes".into(), name:"Axon Notes".into(), description:"Verified Axon notes app".into(), verified:true, category:"notes".into()},
        AppEntry{id:"axon.files".into(), name:"Axon Files".into(), description:"Verified Axon files app".into(), verified:true, category:"files".into()},
        AppEntry{id:"axon.edit".into(), name:"Axon Edit".into(), description:"Verified Axon editor app".into(), verified:true, category:"editor".into()},
        AppEntry{id:"axon.vault".into(), name:"Axon Vault".into(), description:"Verified Axon vault app".into(), verified:true, category:"security".into()},
        AppEntry{id:"axon.capture".into(), name:"Axon Capture".into(), description:"Verified Axon capture app".into(), verified:true, category:"capture".into()},
        AppEntry{id:"axon.preview".into(), name:"Axon Preview".into(), description:"Verified Axon preview app".into(), verified:true, category:"preview".into()},
        AppEntry{id:"axon.pim".into(), name:"Axon PIM".into(), description:"Unified Mail, Calendar, Contacts & 10-provider 2-way sync".into(), verified:true, category:"pim".into()},
        AppEntry{id:"axon.companion".into(), name:"Axon Companion".into(), description:"Offline-first Z Fold7 & mobile Tailscale companion PWA".into(), verified:true, category:"mobile".into()},
    ]} }
}
impl AppStoreCatalog {
    pub fn new() -> Self { Self::default() }
    pub fn all(&self) -> &[AppEntry] { &self.entries }
    pub fn search(&self, query: &str) -> Vec<AppEntry> {
        let q = query.trim().to_lowercase();
        if q.is_empty() { return self.entries.clone(); }
        self.entries.iter().filter(|e| e.id.to_lowercase().contains(&q) || e.name.to_lowercase().contains(&q) || e.description.to_lowercase().contains(&q) || e.category.to_lowercase().contains(&q)).cloned().collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test] fn host_activity_probe_graceful() { let a = collect_host_activity(&[10,20], 1, 2); assert_eq!(a.schema, ACTIVITY_MONITOR_SCHEMA); assert_eq!(a.active_rooms,1); assert_eq!(a.active_worlds,2); }
    #[test] fn p50_p99() { let (p50,p99)=rpc_percentiles_us(&[100,200,300,400]); assert_eq!(p50,250); assert_eq!(p99,397); assert_eq!(rpc_percentiles_us(&[]),(0,0)); }
    #[test] fn crash_ticket_scrubs() { let t=record_crash_ticket("test","token=supersecret123 failed"); assert!(t.scrubbed && t.ready_for_rsi_inbox); assert!(!t.error.contains("supersecret123"), "{}", t.error); }
    #[test] fn app_store_search() { let c=AppStoreCatalog::new(); assert_eq!(c.search("").len(),13); assert!(c.search("pim").iter().any(|e| e.id=="axon.pim")); assert!(c.search("companion").iter().any(|e| e.id=="axon.companion")); assert!(c.search("notes").iter().any(|e|e.id=="axon.notes")); assert!(c.search("vault").iter().any(|e|e.id=="axon.vault")); assert!(c.search("browser").iter().any(|e|e.id=="axon-browser")); assert!(c.search("gpu").iter().any(|e|e.id=="mesa-vulkan")); assert!(c.search("zzz").is_empty()); }
}
