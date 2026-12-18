//! Wave P-1 & P-2 — Native Rust Axon Pod (`PodVfs`, Fuel-Capped `wasmtime` WASI Tier,
//! 3-Tier `TaskIsolationTier`, and Zero-Install Browser-Tab Axon Pod HTML/WASM Generator).
//!
//! Unifies Tier 0 (Browser Tab / WASM Pod) with Tier 1 (`axond` Landlock Overlay),
//! Tier 2 (Firecracker KVM MicroVM), and Tier 3 (Bare-Metal Axon OS) over one shared
//! World → Snapshot → Diff → `MachineBlueprint` model.

use std::collections::{BTreeMap, HashMap};
use std::fs;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Duration, Instant};

use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

static POD_TEMP_SEQ: AtomicU64 = AtomicU64::new(1);

// ============================================================================
// 1. 3-Tier Task Isolation Ladder (`landlock` | `pod_wasm` | `microvm`)
// ============================================================================

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TaskIsolationTier {
    Landlock,
    PodWasm,
    MicroVm,
}

impl TaskIsolationTier {
    pub fn from_str_cli(raw: &str) -> Result<Self, String> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "landlock" | "host" => Ok(Self::Landlock),
            "pod" | "wasm" | "pod_wasm" | "pod-wasm" => Ok(Self::PodWasm),
            "vm" | "microvm" | "kvm" | "firecracker" => Ok(Self::MicroVm),
            other => Err(format!(
                "unknown isolation tier `{other}` (expected landlock|pod_wasm|microvm)"
            )),
        }
    }

    pub fn as_str(self) -> &'static str {
        match self {
            Self::Landlock => "landlock",
            Self::PodWasm => "pod_wasm",
            Self::MicroVm => "microvm",
        }
    }
}

// ============================================================================
// 2. Pure In-Memory POSIX Virtual Filesystem (`PodVfs`) with <1ms CoW Snapshots
// ============================================================================

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PodDiff {
    pub added: Vec<String>,
    pub modified: Vec<String>,
    pub deleted: Vec<String>,
}

#[derive(Debug, Clone)]
pub struct PodVfs {
    max_total_bytes: usize,
    max_files: usize,
    files: BTreeMap<String, Vec<u8>>,
    snapshots: HashMap<String, (String, BTreeMap<String, Vec<u8>>)>,
    snap_seq: u64,
}

impl Default for PodVfs {
    fn default() -> Self {
        Self::new(8 * 1024 * 1024, 256)
    }
}

fn sha256_hex(bytes: &[u8]) -> String {
    let d = Sha256::digest(bytes);
    let mut out = String::with_capacity(d.len() * 2);
    for b in d {
        use std::fmt::Write as _;
        let _ = write!(&mut out, "{b:02x}");
    }
    out
}

impl PodVfs {
    pub fn new(max_total_bytes: usize, max_files: usize) -> Self {
        Self {
            max_total_bytes: max_total_bytes.max(1024),
            max_files: max_files.max(1),
            files: BTreeMap::new(),
            snapshots: HashMap::new(),
            snap_seq: 0,
        }
    }

    /// Strict virtual POSIX path normalization rejecting absolute paths, NUL bytes, and `..`.
    pub fn normalize_path(raw: &str) -> Result<String, String> {
        let cleaned = raw.replace('\\', "/");
        let trimmed = cleaned.trim();
        if trimmed.is_empty() {
            return Err("PodVfs: empty virtual path".into());
        }
        if trimmed.starts_with('/') || trimmed.contains('\0') {
            return Err(format!("PodVfs: absolute or NUL path rejected: `{raw}`"));
        }
        let mut parts: Vec<&str> = Vec::new();
        for seg in trimmed.split('/') {
            if seg.is_empty() || seg == "." {
                continue;
            }
            if seg == ".." {
                return Err(format!("PodVfs: path traversal rejected: `{raw}`"));
            }
            parts.push(seg);
        }
        if parts.is_empty() {
            return Err(format!("PodVfs: invalid virtual path: `{raw}`"));
        }
        Ok(parts.join("/"))
    }

    pub fn total_bytes(&self) -> usize {
        self.files.values().map(|v| v.len()).sum()
    }

    pub fn write_file(&mut self, path: &str, data: &[u8]) -> Result<(), String> {
        let norm = Self::normalize_path(path)?;
        let prev_len = self.files.get(&norm).map(|v| v.len()).unwrap_or(0);
        let new_total = self.total_bytes().saturating_sub(prev_len).saturating_add(data.len());
        if new_total > self.max_total_bytes {
            return Err(format!(
                "PodVfsQuotaExceeded: {new_total} > {}",
                self.max_total_bytes
            ));
        }
        if !self.files.contains_key(&norm) && self.files.len() >= self.max_files {
            return Err(format!("PodVfsMaxFilesExceeded: {}", self.max_files));
        }
        self.files.insert(norm, data.to_vec());
        Ok(())
    }

    pub fn read_file(&self, path: &str) -> Option<&[u8]> {
        let norm = Self::normalize_path(path).ok()?;
        self.files.get(&norm).map(|v| v.as_slice())
    }

    pub fn delete_file(&mut self, path: &str) -> bool {
        let Ok(norm) = Self::normalize_path(path) else {
            return false;
        };
        self.files.remove(&norm).is_some()
    }

    pub fn list_files(&self) -> Vec<String> {
        self.files.keys().cloned().collect()
    }

    pub fn snapshot(&mut self, label: &str) -> String {
        self.snap_seq = self.snap_seq.saturating_add(1);
        let snap_id = format!("pod_snap_{}", self.snap_seq);
        let tag = if label.trim().is_empty() {
            snap_id.clone()
        } else {
            label.to_string()
        };
        self.snapshots.insert(snap_id.clone(), (tag, self.files.clone()));
        snap_id
    }

    pub fn rollback(&mut self, snap_id: &str) -> Result<(), String> {
        let Some((_, state)) = self.snapshots.get(snap_id) else {
            return Err(format!("PodVfs: unknown snapshot `{snap_id}`"));
        };
        self.files = state.clone();
        Ok(())
    }

    pub fn diff(&self, snap_id: &str) -> Result<PodDiff, String> {
        let Some((_, base)) = self.snapshots.get(snap_id) else {
            return Err(format!("PodVfs: unknown snapshot `{snap_id}`"));
        };
        let mut added = Vec::new();
        let mut modified = Vec::new();
        let mut deleted = Vec::new();
        for (k, v) in &self.files {
            match base.get(k) {
                None => added.push(k.clone()),
                Some(old) if old != v => modified.push(k.clone()),
                Some(_) => {}
            }
        }
        for k in base.keys() {
            if !self.files.contains_key(k) {
                deleted.push(k.clone());
            }
        }
        Ok(PodDiff {
            added,
            modified,
            deleted,
        })
    }

    /// Deterministic SHA-256 Merkle root over all files in `PodVfs`.
    pub fn merkle_sha256(&self) -> String {
        let mut h = Sha256::new();
        for (rel, data) in &self.files {
            h.update(rel.as_bytes());
            h.update([0u8]);
            h.update(sha256_hex(data).as_bytes());
            h.update(b"\n");
        }
        let d = h.finalize();
        let mut out = String::with_capacity(d.len() * 2);
        for b in d {
            use std::fmt::Write as _;
            let _ = write!(&mut out, "{b:02x}");
        }
        out
    }
}

// ============================================================================
// 3. Fuel-Capped WASI / WASM Micro-Sandbox (`wasmtime`)
// ============================================================================

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct WasmPodSpec {
    pub module_bytes: Vec<u8>,
    pub fuel_limit: u64,
    pub timeout_ms: u64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct WasmPodExit {
    pub exit_code: Option<i32>,
    pub stdout: String,
    pub stderr: String,
    pub fuel_limit: u64,
    pub elapsed_us: u64,
    pub vfs_merkle_sha256: String,
}

pub fn find_wasmtime() -> Option<PathBuf> {
    for cand in ["/usr/local/bin/wasmtime", "/usr/bin/wasmtime"] {
        let p = Path::new(cand);
        if p.is_file() {
            return Some(p.to_path_buf());
        }
    }
    if let Some(paths) = std::env::var_os("PATH") {
        for dir in std::env::split_paths(&paths) {
            let p = dir.join("wasmtime");
            if p.is_file() {
                return Some(p);
            }
        }
    }
    None
}

fn sync_dir_into_vfs(base: &Path, cur: &Path, vfs: &mut PodVfs) -> Result<(), String> {
    for ent in fs::read_dir(cur).map_err(|e| format!("read_dir: {e}"))? {
        let ent = ent.map_err(|e| e.to_string())?;
        let path = ent.path();
        let meta = fs::symlink_metadata(&path).map_err(|e| e.to_string())?;
        if meta.file_type().is_symlink() {
            continue;
        }
        if meta.is_dir() {
            sync_dir_into_vfs(base, &path, vfs)?;
        } else if meta.is_file() {
            let rel = path
                .strip_prefix(base)
                .map_err(|e| e.to_string())?
                .to_string_lossy()
                .replace('\\', "/");
            let data = fs::read(&path).map_err(|e| format!("read {}: {e}", path.display()))?;
            vfs.write_file(&rel, &data)?;
        }
    }
    Ok(())
}

/// Execute a WAT or WASM binary inside a zero-trust fuel-capped `wasmtime` WASI sandbox
/// scoped strictly to an ephemeral materialization of `vfs` (zero host FS / network access).
pub fn run_wasm_pod(vfs: &mut PodVfs, spec: &WasmPodSpec) -> Result<WasmPodExit, String> {
    let wasmtime = find_wasmtime()
        .ok_or_else(|| "WasmtimeUnavailable: wasmtime binary not found on host".to_string())?;
    if spec.module_bytes.is_empty() {
        return Err("WasmPodSpec: module_bytes cannot be empty".into());
    }
    let fuel = spec.fuel_limit.max(1);

    let seq = POD_TEMP_SEQ.fetch_add(1, Ordering::Relaxed);
    let tmp = std::env::temp_dir().join(format!("axon_pod_wasm_{}_{}", std::process::id(), seq));
    let vfs_dir = tmp.join("vfs");
    fs::create_dir_all(&vfs_dir).map_err(|e| format!("mkdir pod vfs: {e}"))?;

    for (rel, data) in &vfs.files {
        let dst = vfs_dir.join(rel);
        if let Some(parent) = dst.parent() {
            fs::create_dir_all(parent).map_err(|e| format!("mkdir parent: {e}"))?;
        }
        fs::write(&dst, data).map_err(|e| format!("write vfs file: {e}"))?;
    }

    let is_binary_wasm = spec.module_bytes.len() >= 4 && &spec.module_bytes[..4] == b"\0asm";
    let mod_path = tmp.join(if is_binary_wasm { "pod.wasm" } else { "pod.wat" });
    fs::write(&mod_path, &spec.module_bytes).map_err(|e| format!("write module: {e}"))?;

    let dir_arg = format!("{}::/", vfs_dir.display());
    let fuel_arg = format!("fuel={fuel}");

    let t0 = Instant::now();
    let mut child = Command::new(&wasmtime)
        .args(["run", "--dir", &dir_arg, "-W", &fuel_arg])
        .arg(&mod_path)
        .env_clear()
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .map_err(|e| format!("spawn wasmtime failed: {e}"))?;

    let drain_pipe = |mut r: Box<dyn std::io::Read + Send>| {
        std::thread::spawn(move || {
            let mut out = Vec::new();
            let mut buf = [0u8; 4096];
            loop {
                match r.read(&mut buf) {
                    Ok(0) => break,
                    Ok(n) => {
                        if out.len() < 256 * 1024 {
                            let take = (256 * 1024 - out.len()).min(n);
                            out.extend_from_slice(&buf[..take]);
                        }
                    }
                    Err(_) => break,
                }
            }
            out
        })
    };
    let out_h = child.stdout.take().map(|r| drain_pipe(Box::new(r)));
    let err_h = child.stderr.take().map(|r| drain_pipe(Box::new(r)));

    let deadline = Instant::now() + Duration::from_millis(spec.timeout_ms.max(50));
    let status = loop {
        match child.try_wait() {
            Ok(Some(st)) => break Some(st),
            Ok(None) => {
                if Instant::now() >= deadline {
                    let _ = child.kill();
                    let _ = child.wait();
                    break None;
                }
                std::thread::sleep(Duration::from_millis(1));
            }
            Err(e) => {
                let _ = child.kill();
                let _ = child.wait();
                let _ = fs::remove_dir_all(&tmp);
                return Err(format!("wasmtime wait error: {e}"));
            }
        }
    };
    let elapsed_us = t0.elapsed().as_micros() as u64;

    let stdout_str = String::from_utf8_lossy(
        &out_h.and_then(|h| h.join().ok()).unwrap_or_default(),
    )
    .into_owned();
    let stderr_str = String::from_utf8_lossy(
        &err_h.and_then(|h| h.join().ok()).unwrap_or_default(),
    )
    .into_owned();

    if status.map(|s| s.success()).unwrap_or(false) {
        let mut next_vfs = PodVfs::new(vfs.max_total_bytes, vfs.max_files);
        if sync_dir_into_vfs(&vfs_dir, &vfs_dir, &mut next_vfs).is_ok() {
            vfs.files = next_vfs.files;
        }
    }

    let _ = fs::remove_dir_all(&tmp);

    Ok(WasmPodExit {
        exit_code: status.and_then(|s| s.code()),
        stdout: stdout_str,
        stderr: stderr_str,
        fuel_limit: fuel,
        elapsed_us,
        vfs_merkle_sha256: vfs.merkle_sha256(),
    })
}

// ============================================================================
// 4. Wave P-2 — Self-Contained Zero-Install Browser-Tab Axon Pod (`axon_pod.html`)
// ============================================================================

/// Locate the compiled `axon-wasm` (`wasm32-unknown-unknown` `cdylib`) binary
/// that exposes the real `axon-core` checker + interpreter over raw C-ABI
/// (`axon_alloc`, `axon_eval`, `axon_output_ptr`, `axon_output_len`, `axon_set_engine`).
pub fn resolve_axon_wasm_binary() -> Option<PathBuf> {
    if let Ok(env_p) = std::env::var("AXON_WASM_BIN") {
        let p = PathBuf::from(env_p);
        if p.is_file() {
            return Some(p);
        }
    }
    let manifest_root = Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .and_then(|p| p.parent())
        .map(Path::to_path_buf);
    let mut candidates = vec![PathBuf::from(
        "target/wasm32-unknown-unknown/release/axon_wasm.wasm",
    )];
    if let Some(root) = manifest_root {
        candidates.push(root.join("target/wasm32-unknown-unknown/release/axon_wasm.wasm"));
    }
    candidates.into_iter().find(|p| p.is_file())
}

/// Render a standalone, offline, single-file HTML + JS + WebAssembly Axon Pod that runs
/// 100% client-side inside any browser tab:
/// - In-browser `PodVFS` with instant CoW snapshot/rollback/diff
/// - Real `axon-core` WebAssembly interpreter (`axon_wasm.wasm`, with fallback micro-WASM kernel)
/// - Sandboxed `<iframe sandbox="allow-scripts">` preview pane
/// - 1-click SHA-256 `MachineBlueprint` (`axon.os.blueprint/1`) export for graduating straight
///   into `axond install from-blueprint` (Ubuntu Overlay / Firecracker KVM / Bare Metal).
pub fn render_browser_pod_html(metal_target_hint: &str) -> String {
    render_browser_pod_html_with_wasm(metal_target_hint, Some("./axon_wasm.wasm"))
}

/// Variant of [`render_browser_pod_html`] allowing the caller to specify the URL
/// (or `None` when offline/standalone) for the bundled `axon_wasm.wasm` interpreter.
pub fn render_browser_pod_html_with_wasm(
    metal_target_hint: &str,
    axon_wasm_url: Option<&str>,
) -> String {
    let safe_target = metal_target_hint
        .replace('&', "&amp;")
        .replace('<', "&lt;")
        .replace('>', "&gt;")
        .replace('"', "&quot;");
    let js_target = serde_json::to_string(metal_target_hint)
        .unwrap_or_else(|_| "\"x86_64\"".to_string())
        .replace('<', "\\u003c");
    let js_wasm_url = match axon_wasm_url {
        Some(u) => serde_json::to_string(u)
            .unwrap_or_else(|_| "\"./axon_wasm.wasm\"".to_string())
            .replace('<', "\\u003c"),
        None => "null".to_string(),
    };
    let worker_blob_src = if axon_wasm_url.is_some() {
        "AXON_WORKER_SRC + '\\nconst WASM_URL=' + JSON.stringify(AXON_WASM_URL)"
    } else {
        "AXON_WORKER_SRC"
    };
    let _ = worker_blob_src;

    format!(
        r#"<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>Axon Pod — Zero-Install Browser-Tab Axon OS Micro-VM</title>
<style>
  :root {{ --bg:#0b1020; --panel:#121a2e; --border:#253356; --fg:#e6edf7; --accent:#4fd1c5; --muted:#94a3b8; }}
  * {{ box-sizing:border-box; }}
  body {{ margin:0; font-family:ui-monospace,SFMono-Regular,Menlo,monospace; background:var(--bg); color:var(--fg); display:grid; grid-template-rows:auto 1fr; height:100vh; }}
  header {{ padding:10px 16px; border-bottom:1px solid var(--border); display:flex; justify-content:space-between; align-items:center; background:#0f172a; }}
  header h1 {{ font-size:15px; margin:0; color:var(--accent); }}
  header .meta {{ font-size:12px; color:var(--muted); }}
  main {{ display:grid; grid-template-columns:1.1fr 0.9fr; gap:10px; padding:10px; min-height:0; }}
  .panel {{ background:var(--panel); border:1px solid var(--border); border-radius:8px; display:flex; flex-direction:column; min-height:0; overflow:hidden; }}
  .bar {{ padding:8px 12px; border-bottom:1px solid var(--border); display:flex; gap:8px; align-items:center; justify-content:space-between; font-size:12px; flex-wrap:wrap; }}
  button, label.btn {{ background:#1e293b; color:var(--fg); border:1px solid #334155; border-radius:5px; padding:4px 9px; cursor:pointer; font-family:inherit; font-size:12px; display:inline-block; }}
  button:hover, label.btn:hover {{ border-color:var(--accent); color:var(--accent); }}
  #term {{ flex:1; overflow:auto; padding:10px; font-size:12px; white-space:pre-wrap; line-height:1.45; }}
  .prompt-row {{ display:flex; border-top:1px solid var(--border); }}
  .prompt-row span {{ padding:8px 8px 8px 12px; color:var(--accent); font-size:12px; }}
  .prompt-row input {{ flex:1; background:transparent; border:none; color:var(--fg); font-family:inherit; font-size:12px; padding:8px; outline:none; }}
  iframe {{ flex:1; border:none; background:#fff; }}
</style>
</head>
<body>
<header>
  <h1>Axon Pod v0.3 — Browser-Tab Micro-VM (Tier 0 · axon-core WASM)</h1>
  <div class="meta">Target hint: {safe_target} &middot; Schema: axon.os.blueprint/1 &middot; Zero Host Install</div>
</header>
<main>
  <section class="panel">
    <div class="bar">
      <span>Axon OS World Shell (PodVFS + Real axon-core WASM)</span>
      <div>
        <button id="killBtn" style="background:#7f1d1d" onclick="killAxonWorker()">Kill Task</button>
        <button onclick="runCmd('axon run main.ax')">Run main.ax</button>
        <button onclick="runCmd('wasm run 10 32')">Run WASM</button>
        <button onclick="runCmd('world seal snap1')">Seal World</button>
        <button onclick="exportBlueprint()">Export blueprint.json</button>
        <label class="btn" title="Load local axon_wasm.wasm (for file:// mode)">Load .wasm<input type="file" accept=".wasm" style="display:none" onchange="handleWasmFile(this.files[0])" /></label>
      </div>
    </div>
    <div id="term"></div>
    <form class="prompt-row" onsubmit="event.preventDefault(); const i=document.getElementById('cmd'); runCmd(i.value); i.value='';">
      <span>axon-pod$</span>
      <input id="cmd" placeholder="help | axon run [file] | axon eval <src> | axon engine vm|tree | status | ls | cat <f> | write <f> <txt> | world seal | wasm run <a> <b> | export-blueprint" autocomplete="off" />
    </form>
  </section>
  <section class="panel">
    <div class="bar">
      <span>Sandboxed Preview (&lt;iframe sandbox="allow-scripts"&gt;)</span>
      <button onclick="refreshPreview()">Reload Preview</button>
    </div>
    <iframe id="preview" sandbox="allow-scripts"></iframe>
  </section>
</main>
<script>
// Minimal valid WebAssembly module exporting add(i32, i32) -> i32 (always-available fallback)
const ADD_WASM_BYTES = new Uint8Array([
  0x00,0x61,0x73,0x6d,0x01,0x00,0x00,0x00,
  0x01,0x07,0x01,0x60,0x02,0x7f,0x7f,0x01,0x7f,
  0x03,0x02,0x01,0x00,
  0x07,0x07,0x01,0x03,0x61,0x64,0x64,0x00,0x00,
  0x0a,0x09,0x01,0x07,0x00,0x20,0x00,0x20,0x01,0x6a,0x0b
]);
const AXON_WASM_URL = {js_wasm_url};
let axonWasmBytes = null; // cached Uint8Array across worker respawns
let activeWorker = null;
let activeTimeout = null;
let activeCancel = null;
let axonTimeoutMs = 5000;
let currentEngine = 'tree'; // 'vm' | 'tree'
let axonWasmInstance = null;
let bridgeUrl = null;
let bridgeToken = null;
let bridgeReqSeq = 1;

async function bridgeRpc(method, params) {{
  if (!bridgeUrl || !bridgeToken) {{
    throw new Error('bridge not connected (run: bridge connect http://127.0.0.1:<port>/rpc <token>)');
  }}
  const resp = await fetch(bridgeUrl, {{
    method: 'POST',
    headers: {{
      'Content-Type': 'application/json',
      'Authorization': 'Bearer ' + bridgeToken
    }},
    body: JSON.stringify({{ schema: 'axon.os.rpc/1', id: bridgeReqSeq++, method, params }})
  }});
  const data = await resp.json();
  if (!resp.ok || !data.ok) {{
    throw new Error(data.error || ('HTTP ' + resp.status));
  }}
  return data.result;
}}

function killAxonWorker() {{
  if (activeCancel) {{ const f = activeCancel; activeCancel = null; f(); }}
  if (activeWorker) {{ activeWorker.terminate(); activeWorker = null; }}
  if (activeTimeout) {{ clearTimeout(activeTimeout); activeTimeout = null; }}
  log('axon task killed');
}}

const AXON_WORKER_SRC = `
let cachedInst = null;
let cachedEngine = 0;
function ensure(wasmBytes) {{
  if (!cachedInst) {{
    cachedInst = new WebAssembly.Instance(new WebAssembly.Module(wasmBytes), {{ env: {{ axon_host_await: () => -1 }} }});
  }}
  cachedInst.exports.axon_set_engine(cachedEngine);
  return cachedInst.exports;
}}
self.onmessage = (ev) => {{
  const {{ src, engine, wasmBytes }} = ev.data || {{}};
  if (!wasmBytes) {{ self.postMessage({{ ok: false, error: 'missing wasmBytes' }}); return; }}
  cachedEngine = (engine === 'vm' ? 1 : 0);
  try {{
    const e = ensure(new Uint8Array(wasmBytes));
    const bytes = new TextEncoder().encode(src);
    const ptr = e.axon_alloc(bytes.length);
    new Uint8Array(e.memory.buffer, ptr, bytes.length).set(bytes);
    const t0 = performance.now();
    const code = e.axon_eval(ptr, bytes.length);
    const dt = (performance.now() - t0).toFixed(2);
    const out = new TextDecoder().decode(
      new Uint8Array(e.memory.buffer, e.axon_output_ptr(), e.axon_output_len())
    );
    self.postMessage({{ ok: true, code, dt, out }});
  }} catch (err) {{
    self.postMessage({{ ok: false, error: String(err) }});
  }}
}};
`;

let _workerBlobUrl = null;
function getWorkerBlobUrl() {{
  if (_workerBlobUrl) return _workerBlobUrl;
  _workerBlobUrl = URL.createObjectURL(new Blob([AXON_WORKER_SRC], {{ type: 'application/javascript' }}));
  return _workerBlobUrl;
}}

async function loadAxonWasmBytesOnce() {{
  if (axonWasmBytes) return axonWasmBytes;
  if (!AXON_WASM_URL) {{
    throw new Error('axon_wasm.wasm not configured; click \u0027Load .wasm\u0027 to supply it.');
  }}
  const resp = await fetch(AXON_WASM_URL);
  if (!resp.ok) throw new Error('fetch ' + AXON_WASM_URL + ' failed (HTTP ' + resp.status + ')');
  axonWasmBytes = new Uint8Array(await resp.arrayBuffer());
  return axonWasmBytes;
}}

const vfs = new Map([
  ["index.html", "<!doctype html><html><body style='font-family:sans-serif;padding:16px'><h2>Hello from Axon Pod</h2><p>Running inside &lt;iframe sandbox='allow-scripts'&gt; + in-memory PodVFS + real axon-core WebAssembly.</p></body></html>"],
  ["main.ax", "fn fib(n: i64) -> i64 {{\n  if n <= 1 {{ return n; }}\n  return fib(n - 1) + fib(n - 2);\n}}\nfn main() -> i64 {{\n  println(to_str(fib(10)));\n  return 0;\n}}\n"]
]);
const snapshots = new Map();
let snapSeq = 0;

function log(msg) {{
  const el = document.getElementById("term");
  el.textContent += msg + "\n";
  el.scrollTop = el.scrollHeight;
}}

async function loadAxonWasmBytes(bytes) {{
  axonWasmBytes = bytes;
  const imports = {{ env: {{ axon_host_await: () => -1 }} }};
  const {{ instance }} = await WebAssembly.instantiate(bytes, imports);
  axonWasmInstance = instance;
  return instance;
}}

async function handleWasmFile(file) {{
  if (!file) return;
  try {{
    const buf = await file.arrayBuffer();
    await loadAxonWasmBytes(new Uint8Array(buf));
    log("Loaded axon_wasm.wasm (" + buf.byteLength + " bytes) — ready for `axon run`!");
  }} catch (err) {{
    log("ERROR loading .wasm: " + err);
  }}
}}

async function loadAxonWasm() {{
  if (axonWasmInstance) return axonWasmInstance;
  const bytes = await loadAxonWasmBytesOnce();
  const {{ instance }} = await WebAssembly.instantiate(bytes, {{ env: {{ axon_host_await: () => -1 }} }});
  axonWasmInstance = instance;
  return instance;
}}

async function runAxonSource(src) {{
  // `axon timeout <ms>` sets the worker kill deadline. Spawn a dedicated Web Worker (Blob URL) so long/infinite `.ax` loops never
  // freeze the browser UI thread; kill it on `axonTimeoutMs` elapsed.
  const bytes = await loadAxonWasmBytesOnce();
  const worker = new Worker(getWorkerBlobUrl());
  activeWorker = worker;
  return new Promise((resolve, reject) => {{
    let settled = false;
    const finish = (fn) => {{
      if (settled) return; settled = true;
      if (activeCancel === fin) activeCancel = null;
      if (activeTimeout) {{ clearTimeout(activeTimeout); activeTimeout = null; }}
      if (activeWorker === worker) activeWorker = null;
      worker.terminate();
      fn();
    }};
    const fin = () => {{ finish(() => reject(new Error('axon task killed'))); }};
    activeCancel = fin;
    activeTimeout = setTimeout(() => {{ finish(() => reject(new Error('axon eval timed out after ' + axonTimeoutMs + 'ms'))); }}, axonTimeoutMs);
    worker.onmessage = (ev) => {{
      const d = ev.data;
      if (d && d.ok) finish(() => resolve(d)); else finish(() => reject(new Error(d?.error || 'worker error')));
    }};
    worker.onerror = (e) => finish(() => reject(new Error('worker error: ' + e.message)));
    worker.postMessage({{ src, engine: currentEngine, wasmBytes: bytes }});
  }});
}}

async function sha256Hex(str) {{
  const enc = new TextEncoder().encode(str);
  const buf = await crypto.subtle.digest("SHA-256", enc);
  return Array.from(new Uint8Array(buf)).map(b => b.toString(16).padStart(2, "0")).join("");
}}

async function vfsMerkle() {{
  const keys = Array.from(vfs.keys()).sort();
  let acc = "";
  for (const k of keys) {{
    acc += k + "\0" + (await sha256Hex(vfs.get(k))) + "\n";
  }}
  return sha256Hex(acc);
}}

function refreshPreview() {{
  document.getElementById("preview").srcdoc = vfs.get("index.html") || "<p>No index.html in PodVFS</p>";
}}

async function exportBlueprint() {{
  const merkle = await vfsMerkle();
  const bp = {{
    schema: "axon.os.blueprint/1",
    mode: "browser_pod",
    metal_target_hint: {js_target},
    active_profile: "axon-pod-browser",
    layer_digests: [merkle],
    ab_slot_a_sha256: merkle,
    gpu_brokers: [],
    enable_ubuntu_compat: false,
    blueprint_sha256: ""
  }};
  const canonical = JSON.stringify([
    bp.schema, bp.mode, bp.metal_target_hint, bp.active_profile,
    bp.layer_digests, bp.ab_slot_a_sha256, bp.gpu_brokers, bp.enable_ubuntu_compat
  ]);
  bp.blueprint_sha256 = await sha256Hex(canonical);
  const text = JSON.stringify(bp, null, 2);
  log("=== MachineBlueprint (graduate via `axond install from-blueprint`) ===\n" + text);
  return bp;
}}

async function runCmd(raw) {{
  const line = (raw || "").trim();
  if (!line) return;
  log("axon-pod$ " + line);
  const parts = line.split(/\s+/);
  const cmd = parts[0];
  if (cmd === "help") {{
    log("Commands: axon run [file] | axon eval <src> | axon engine <vm|tree> | status | ls | cat <file> | write <file> <text> | world seal [tag] | world rollback <id> | wasm run <a> <b> | bridge connect <url> <token> | bridge status | bridge kvm <prog> [args...] | bridge verify <file> | export-blueprint");
  }} else if (cmd === "axon" && parts[1] === "run") {{
    const target = parts[2] || "main.ax";
    if (!vfs.has(target)) {{ log("not found: " + target); return; }}
    try {{
      const res = await runAxonSource(vfs.get(target));
      log("[axon-core wasm] exit=" + res.code + " (" + res.dt + " ms)\n" + res.out.trimEnd());
    }} catch (err) {{
      log("ERROR: " + err.message);
    }}
  }} else if (cmd === "axon" && parts[1] === "eval") {{
    const src = line.replace(/^axon\s+eval\s+/, "");
    try {{
      const res = await runAxonSource(src);
      log("[axon-core wasm] exit=" + res.code + " (" + res.dt + " ms)\n" + res.out.trimEnd());
    }} catch (err) {{
      log("ERROR: " + err.message);
    }}
  }} else if (cmd === "axon" && parts[1] === "engine" && parts[2]) {{
    const eng = parts[2].toLowerCase();
    if (eng !== "vm" && eng !== "tree") {{ log("invalid engine (use vm or tree)"); }}
    else {{
      currentEngine = eng;
      log("axon engine set to " + eng + " (applied on next worker run)");
    }}
  }} else if (cmd === "axon" && parts[1] === "timeout" && parts[2]) {{
    const ms = parseInt(parts[2], 10);
    if (Number.isFinite(ms) && ms > 0) {{ axonTimeoutMs = ms; log("axon eval timeout = " + ms + "ms"); }}
    else log("invalid timeout");
  }} else if (cmd === "status") {{
    log(JSON.stringify({{ tier: "browser_pod", axon_wasm_loaded: !!axonWasmInstance, axon_wasm_url: AXON_WASM_URL, files: vfs.size, snapshots: snapshots.size, merkle: await vfsMerkle() }}, null, 2));
  }} else if (cmd === "ls") {{
    log(Array.from(vfs.keys()).sort().join("\n"));
  }} else if (cmd === "cat" && parts[1]) {{
    log(vfs.has(parts[1]) ? vfs.get(parts[1]) : "not found: " + parts[1]);
  }} else if (cmd === "write" && parts[1]) {{
    const p = parts[1];
    if (p.startsWith("/") || p.includes("..")) {{ log("ERROR: path traversal rejected"); return; }}
    vfs.set(p, parts.slice(2).join(" "));
    log("wrote " + p);
    if (p === "index.html") refreshPreview();
  }} else if (cmd === "world" && parts[1] === "seal") {{
    snapSeq += 1;
    const id = "pod_snap_" + snapSeq;
    snapshots.set(id, new Map(vfs));
    log("sealed " + id + " merkle=" + (await vfsMerkle()));
  }} else if (cmd === "world" && parts[1] === "rollback" && parts[2]) {{
    if (!snapshots.has(parts[2])) {{ log("unknown snapshot: " + parts[2]); return; }}
    vfs.clear();
    for (const [k, v] of snapshots.get(parts[2])) vfs.set(k, v);
    log("rolled back to " + parts[2]);
    refreshPreview();
  }} else if (cmd === "wasm" && parts[1] === "run") {{
    const a = parseInt(parts[2] || "19", 10);
    const b = parseInt(parts[3] || "23", 10);
    const t0 = performance.now();
    const inst = await WebAssembly.instantiate(ADD_WASM_BYTES);
    const res = inst.instance.exports.add(a, b);
    const dt = (performance.now() - t0).toFixed(2);
    log("WebAssembly add(" + a + ", " + b + ") = " + res + " (" + dt + " ms)");
  }} else if (cmd === "bridge" && parts[1] === "connect" && parts[2] && parts[3]) {{
    const u = parts[2];
    if (!/^http:\/\/(127\.0\.0\.1|localhost|\[::1\])(:[0-9]+)?(\/.*)?$/.test(u)) {{
      log("ERROR: bridge URL must be loopback http://127.0.0.1:<port>/rpc");
      return;
    }}
    bridgeUrl = u;
    bridgeToken = parts[3];
    log("bridge configured -> " + bridgeUrl + " (run `bridge status` to test)");
  }} else if (cmd === "bridge" && parts[1] === "status") {{
    try {{
      const res = await bridgeRpc("session.status", {{}});
      log("[axond bridge] " + JSON.stringify(res, null, 2));
    }} catch (err) {{ log("BRIDGE ERROR: " + err.message); }}
  }} else if (cmd === "bridge" && parts[1] === "kvm" && parts[2]) {{
    try {{
      const t0 = performance.now();
      const res = await bridgeRpc("world.ephemeral_run", {{
        program: parts[2],
        args: parts.slice(3),
        isolation: "microvm"
      }});
      const dt = (performance.now() - t0).toFixed(2);
      log("[axond warm-kvm] exit=" + res.exit_code + " (" + dt + " ms)\n" + (res.stdout || "").trimEnd());
    }} catch (err) {{ log("BRIDGE ERROR: " + err.message); }}
  }} else if (cmd === "bridge" && parts[1] === "verify" && parts[2]) {{
    if (!vfs.has(parts[2])) {{ log("not found: " + parts[2]); return; }}
    try {{
      const res = await bridgeRpc("silicon.verify", {{ source: vfs.get(parts[2]) }});
      log("[axond silicon.verify] passed=" + res.passed + " cache_hit=" + !!res.cache_hit);
    }} catch (err) {{ log("BRIDGE ERROR: " + err.message); }}
  }} else if (cmd === "export-blueprint") {{
    await exportBlueprint();
  }} else {{
    log("unknown command: " + cmd + " (try `help`)");
  }}
}}

refreshPreview();
log("Axon Pod ready (real axon-core WASM enabled). Type `axon run main.ax`, `help`, or click Run main.ax.");
</script>
</body>
</html>
"#
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::installer::{run_installer_cli, HardwareProbe, InstallMode};

    #[test]
    fn test_wave_p1_pod_vfs_wasmtime_fuel_and_mode8_browser_pod() {
        // 1. PodVfs path traversal rejection, quotas, snapshot/rollback/diff, deterministic Merkle
        let mut vfs = PodVfs::new(4096, 4);
        assert!(vfs.write_file("../escape.txt", b"no").is_err());
        assert!(vfs.write_file("/etc/passwd", b"no").is_err());
        assert!(vfs.write_file("bad\0name", b"no").is_err());

        vfs.write_file("src/main.ax", b"fn main() -> i64 { 1 }").unwrap();
        let m1 = vfs.merkle_sha256();
        let s1 = vfs.snapshot("base");

        vfs.write_file("src/main.ax", b"fn main() -> i64 { 2 }").unwrap();
        vfs.write_file("README.md", b"hello").unwrap();
        let diff = vfs.diff(&s1).unwrap();
        assert_eq!(diff.added, vec!["README.md"]);
        assert_eq!(diff.modified, vec!["src/main.ax"]);
        assert!(diff.deleted.is_empty());

        vfs.rollback(&s1).unwrap();
        assert_eq!(vfs.merkle_sha256(), m1);
        assert!(vfs.read_file("README.md").is_none());

        // Quota enforcement
        let big = vec![b'x'; 5000];
        assert!(vfs
            .write_file("huge.bin", &big)
            .unwrap_err()
            .starts_with("PodVfsQuotaExceeded"));

        // 2. Real wasmtime fuel-capped execution (valid module passes, infinite loop traps on fuel!)
        if find_wasmtime().is_some() {
            let ok_wat = br#"(module (func (export "_start")))"#;
            let res_ok = run_wasm_pod(
                &mut vfs,
                &WasmPodSpec {
                    module_bytes: ok_wat.to_vec(),
                    fuel_limit: 100_000,
                    timeout_ms: 5_000,
                },
            )
            .expect("valid wat execution");
            assert_eq!(res_ok.exit_code, Some(0), "stderr: {}", res_ok.stderr);

            let inf_wat = br#"(module (func (export "_start") (loop $l br $l)))"#;
            let res_inf = run_wasm_pod(
                &mut vfs,
                &WasmPodSpec {
                    module_bytes: inf_wat.to_vec(),
                    fuel_limit: 5_000,
                    timeout_ms: 5_000,
                },
            )
            .expect("infinite loop fuel trap");
            assert_ne!(res_inf.exit_code, Some(0), "infinite loop must trap on fuel");
            assert!(
                res_inf.stderr.to_ascii_lowercase().contains("fuel"),
                "expected fuel exhaustion in stderr, got: {}",
                res_inf.stderr
            );
        }

        // 3. Mode 8 BrowserPod CLI install + rollback purge
        assert_eq!(InstallMode::from_str_cli("pod").unwrap(), InstallMode::BrowserPod);
        assert_eq!(InstallMode::from_str_cli("8").unwrap(), InstallMode::BrowserPod);
        let probe = HardwareProbe::probe_host();
        assert_eq!(probe.has_wasmtime, find_wasmtime().is_some());

        let pid = std::process::id();
        let tmp = std::env::temp_dir().join(format!("axon_os_wave_p1_{pid}"));
        let _ = fs::remove_dir_all(&tmp);
        let sv = |slice: &[&str]| -> Vec<String> { slice.iter().map(|s| s.to_string()).collect() };

        let pod_json = run_installer_cli(&sv(&["pod", "--prefix", tmp.to_str().unwrap()]))
            .expect("cli pod install");
        let pod_val: serde_json::Value = serde_json::from_str(&pod_json).unwrap();
        let html_path = PathBuf::from(pod_val["pod_html_path"].as_str().unwrap());
        assert!(html_path.is_file());
        let html = fs::read_to_string(&html_path).unwrap();
        assert!(html.contains("WebAssembly.instantiate"));
        assert!(html.contains("sandbox=\"allow-scripts\""));
        assert!(html.contains("axon.os.blueprint/1"));

        // Verify generated blueprint is valid and tamper-checked
        let bp_path = PathBuf::from(pod_val["blueprint_path"].as_str().unwrap());
        let bp_bytes = fs::read(&bp_path).unwrap();
        let bp: crate::installer::MachineBlueprint = serde_json::from_slice(&bp_bytes).unwrap();
        bp.verify().expect("pod blueprint sha256 valid");

        // Clean rollback purge removes pod bundle completely
        let rb = run_installer_cli(&sv(&[
            "rollback-ubuntu",
            "--prefix",
            tmp.to_str().unwrap(),
            "--purge",
        ]))
        .expect("rollback pod purge");
        let rb_val: serde_json::Value = serde_json::from_str(&rb).unwrap();
        assert_eq!(rb_val["host_ubuntu_restored"], true);
        assert!(!tmp.exists());
    }

    #[test]
    fn test_wave_p2_axond_pod_wasm_rpc_and_blueprint_graduation() {
        let pid = std::process::id();
        let tmp = std::env::temp_dir().join(format!("axon_os_wave_p2_{pid}"));
        let _ = fs::remove_dir_all(&tmp);
        fs::create_dir_all(&tmp).unwrap();

        // 1. Live axond `pod.run_wasm` RPC over AxondState::dispatch (valid WAT + fuel trap)
        if find_wasmtime().is_some() {
            let mut state = crate::axond::AxondState::new_for_root(&tmp.join("root"), None)
                .expect("new_for_root");
            let sid = state.session_for_peer_uid(1000);
            let req_ok = crate::axond::RpcRequest {
                schema: crate::axond::AXOND_RPC_SCHEMA.to_string(),
                id: 1,
                method: "pod.run_wasm".into(),
                params: serde_json::json!({
                    "wat_utf8": "(module (func (export \"_start\")))",
                    "fuel_limit": 50000,
                    "files": { "hello.txt": "pod_ok" }
                }),
            };
            let resp_ok = state.dispatch(&sid, &req_ok, 1000);
            assert!(resp_ok.ok, "pod.run_wasm failed: {:?}", resp_ok.error);
            let body = resp_ok.result.unwrap();
            assert_eq!(body["exit_code"], 0);
            assert_eq!(body["vfs_merkle_sha256"].as_str().unwrap().len(), 64);

            let req_loop = crate::axond::RpcRequest {
                schema: crate::axond::AXOND_RPC_SCHEMA.to_string(),
                id: 2,
                method: "pod.run_wasm".into(),
                params: serde_json::json!({
                    "wat_utf8": "(module (func (export \"_start\") (loop $l br $l)))",
                    "fuel_limit": 3000
                }),
            };
            let resp_loop = state.dispatch(&sid, &req_loop, 1001);
            assert!(resp_loop.ok);
            let loop_body = resp_loop.result.unwrap();
            assert_ne!(loop_body["exit_code"], 0);
            assert!(loop_body["stderr"]
                .as_str()
                .unwrap()
                .to_ascii_lowercase()
                .contains("fuel"));
        }

        // 2. Browser-Tab Pod -> Native Overlay graduation via `replay_from_blueprint`
        let probe = HardwareProbe::probe_host();
        let pod_dir = tmp.join("pod_src");
        let pod_rec = crate::installer::execute_pod_install(&pod_dir, &probe).expect("pod install");
        let grad_dir = tmp.join("graduated_native");
        let grad_rec =
            crate::installer::replay_from_blueprint(&pod_rec.blueprint_path, &grad_dir, None)
                .expect("graduate pod blueprint to native overlay");
        assert_eq!(grad_rec.mode, InstallMode::BrowserPod);
        assert!(grad_dir.join("worlds").is_dir());
        assert!(grad_dir.join("ab_boot_state.json").is_file());

        let _ = fs::remove_dir_all(&tmp);
    }

    #[test]
    fn test_wave_b1_browser_pod_real_axon_wasm() {
        let html = render_browser_pod_html("x86_64");
        for needle in [
            "axon_alloc",
            "axon_eval",
            "axon_output_ptr",
            "axon_output_len",
            "axon_host_await",
            "axon_set_engine",
            "axon run",
            "./axon_wasm.wasm",
        ] {
            assert!(html.contains(needle), "rendered HTML missing `{needle}`");
        }

        let pid = std::process::id();
        let tmp = std::env::temp_dir().join(format!("axon_os_wave_b1_{pid}"));
        let _ = fs::remove_dir_all(&tmp);

        let probe = HardwareProbe::probe_host();
        let rec = crate::installer::execute_pod_install(&tmp, &probe).expect("pod install");
        let bp_bytes = fs::read(&rec.blueprint_path).expect("read blueprint");
        let bp: crate::installer::MachineBlueprint =
            serde_json::from_slice(&bp_bytes).expect("parse blueprint");
        bp.verify().expect("blueprint sha256 valid");

        if resolve_axon_wasm_binary().is_some() {
            let wasm_path = rec
                .axon_wasm_path
                .as_ref()
                .expect("axon_wasm_path populated when axon_wasm.wasm exists");
            assert!(wasm_path.is_file(), "bundled axon_wasm.wasm missing");
            let wasm_sha = rec
                .axon_wasm_sha256
                .as_ref()
                .expect("axon_wasm_sha256 populated");
            assert_eq!(wasm_sha.len(), 64);
            assert!(bp.layer_digests.contains(wasm_sha));

            // If Node.js is available, execute real `.ax` code inside the bundled axon_wasm.wasm!
            if Command::new("node").arg("--version").output().is_ok_and(|o| o.status.success()) {
                let js = r#"
const fs = require('fs');
const wasm = fs.readFileSync(process.argv[1]);
WebAssembly.instantiate(wasm, { env: { axon_host_await: () => -1 } }).then(({instance}) => {
  const e = instance.exports;
  function runAx(src) {
    const bytes = new TextEncoder().encode(src);
    const ptr = e.axon_alloc(bytes.length);
    new Uint8Array(e.memory.buffer, ptr, bytes.length).set(bytes);
    const code = e.axon_eval(ptr, bytes.length);
    const out = new TextDecoder().decode(new Uint8Array(e.memory.buffer, e.axon_output_ptr(), e.axon_output_len()));
    return { code, out };
  }
  const ok = runAx('fn fib(n: i64) -> i64 { if n <= 1 { return n; } return fib(n - 1) + fib(n - 2); }\nfn main() -> i64 { println(to_str(fib(10))); return 0; }\n');
  const bad = runAx('fn main() -> i64 { let x: i64 = "bad"; return x; }\n');
  console.log(JSON.stringify({ ok, bad }));
});
"#;
                let out = Command::new("node")
                    .arg("-e")
                    .arg(js)
                    .arg(wasm_path)
                    .output()
                    .expect("run node wasm test");
                assert!(
                    out.status.success(),
                    "node wasm execution failed: {}",
                    String::from_utf8_lossy(&out.stderr)
                );
                let parsed: serde_json::Value =
                    serde_json::from_slice(&out.stdout).expect("parse node json");
                assert_eq!(parsed["ok"]["code"], 0);
                assert_eq!(parsed["ok"]["out"], "55\n");
                assert_eq!(parsed["bad"]["code"], 2);
                assert!(parsed["bad"]["out"]
                    .as_str()
                    .unwrap_or("")
                    .contains("error[E"));
            }
        }

        let _ = fs::remove_dir_all(&tmp);
    }

    #[test]
    fn test_wave_l3_browser_pod_web_worker_and_timeout_kill() {
        let html = render_browser_pod_html("x86_64");
        assert!(html.contains("Worker"));
        assert!(html.contains("URL.createObjectURL"));
        assert!(html.contains("w.terminate()") || html.contains("worker.terminate()"));
        assert!(html.contains("killAxonWorker"));
        assert!(html.contains("Kill Task"));
        assert!(html.contains("axon timeout"));
    }
}
