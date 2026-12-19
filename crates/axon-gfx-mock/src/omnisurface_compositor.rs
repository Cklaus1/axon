//! Stage 2 Native AI-OS Wayland/DRM-KMS + Merkle Scene Graph Compositor.
//!
//! Pure-`std` Rust compositor core aligned with `axon-gfx` (`wgpu`) and `axon-os`
//! capability grants:
//! - Forge-safe slab-indexed `SurfaceNode` handles (stale/out-of-range handles
//!   always return `CompositorError::StaleHandle`, never panic or dereference).
//! - Explicit per-surface `CapabilityGrant` enforcement (`ReadScene`, `WriteLayout`,
//!   `InjectInput`, `AudioRoute`, `DrmScanout`, `AgentControl`).
//! - Hard fail-closed host safety policy denying GPU-1 (`cuda:1`, `gpu1`, `cere-t4`,
//!   `:18307`, `:18308`, `prod-t4`), frozen baselines, and Holdout-B tokens.
//! - Deterministic FIPS 180-4 SHA-256 Merkle Scene Graph root (`merkle_root()`)
//!   + Z-order hit-testing + damage rect tracking + DRM-KMS scanout plane binding
//!   + compact JSON IPC export directly readable/editable by Qwen4 & CereWorld.

use std::collections::BTreeMap;
use std::fmt;

const FORBIDDEN_GPU1_TOKENS: &[&str] = &[
    "cuda:1",
    "gpu1",
    "gpu-1",
    "cere-t4",
    ":18307",
    ":18308",
    "prod-t4",
    "cuda1",
];

const FROZEN_BASELINES: &[&str] = &[
    "trainbench_baseline.json",
    "trainbench_track_b_baseline.json",
    "axon_tools_perf_baseline.json",
];

/// Surface node archetype inside the native AI-OS scene graph.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SurfaceKind {
    WaylandClient,
    Terminal,
    Scene3DGS,
    MediaPlayer,
    SystemTray,
    AgentHud,
    RemoteStream,
    KvmTile,
}

impl SurfaceKind {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::WaylandClient => "wayland_client",
            Self::Terminal => "terminal",
            Self::Scene3DGS => "scene_3dgs",
            Self::MediaPlayer => "media_player",
            Self::SystemTray => "system_tray",
            Self::AgentHud => "agent_hud",
            Self::RemoteStream => "remote_stream",
            Self::KvmTile => "kvm_tile",
        }
    }
}

/// Multiplayer cursor owner (Human Teal vs. AI Agent Amber).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CursorOwner {
    Human,
    Agent,
}

/// Tracked cursor coordinates for multiplayer Human + Agent remote control.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CursorState {
    pub owner: CursorOwner,
    pub x: i32,
    pub y: i32,
}

/// Capability grants enforced on every compositor mutation.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub enum CapabilityGrant {
    ReadScene,
    WriteLayout,
    InjectInput,
    AudioRoute,
    DrmScanout,
    AgentControl,
}

impl CapabilityGrant {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::ReadScene => "ReadScene",
            Self::WriteLayout => "WriteLayout",
            Self::InjectInput => "InjectInput",
            Self::AudioRoute => "AudioRoute",
            Self::DrmScanout => "DrmScanout",
            Self::AgentControl => "AgentControl",
        }
    }
}

/// 2D integer compositor rectangle (logical pixels).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Rect {
    pub x: i32,
    pub y: i32,
    pub w: u32,
    pub h: u32,
}

impl Rect {
    pub fn new(x: i32, y: i32, w: u32, h: u32) -> Self {
        Self { x, y, w, h }
    }

    pub fn is_valid(self) -> bool {
        self.w > 0 && self.h > 0
    }

    pub fn contains(self, px: i32, py: i32) -> bool {
        if !self.is_valid() {
            return false;
        }
        let x2 = (self.x as i64) + (self.w as i64);
        let y2 = (self.y as i64) + (self.h as i64);
        let pxi = px as i64;
        let pyi = py as i64;
        pxi >= (self.x as i64) && pxi < x2 && pyi >= (self.y as i64) && pyi < y2
    }

    pub fn union(self, other: Self) -> Self {
        let min_x = self.x.min(other.x);
        let min_y = self.y.min(other.y);
        let max_x = ((self.x as i64) + (self.w as i64)).max((other.x as i64) + (other.w as i64));
        let max_y = ((self.y as i64) + (self.h as i64)).max((other.y as i64) + (other.h as i64));
        Self {
            x: min_x,
            y: min_y,
            w: (max_x - (min_x as i64)).max(0) as u32,
            h: (max_y - (min_y as i64)).max(0) as u32,
        }
    }
}

/// Hardware DRM-KMS scanout plane representation.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DrmKmsPlane {
    pub plane_id: u32,
    pub width: u32,
    pub height: u32,
    pub refresh_hz: u32,
    pub format: &'static str,
    pub active_surface: Option<usize>,
}

/// Typed, capability-scoped node in the native OmniSurface Merkle Scene Graph.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SurfaceNode {
    pub id: usize,
    pub live: bool,
    pub generation: u64,
    pub kind: SurfaceKind,
    pub title: String,
    pub bounds: Rect,
    pub z_index: i32,
    pub grants: Vec<CapabilityGrant>,
    pub dirty_damage: Option<Rect>,
    pub metadata: BTreeMap<String, String>,
}

/// Compositor error taxonomy (never panics on bad handles or denied capabilities).
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum CompositorError {
    PolicyDenied(String),
    StaleHandle(usize),
    MissingGrant(CapabilityGrant),
    InvalidBounds,
    UnknownPlane(u32),
    HumanTakeoverPreempted,
}

impl fmt::Display for CompositorError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::PolicyDenied(msg) => write!(f, "policy denied: {msg}"),
            Self::StaleHandle(id) => write!(f, "stale or invalid surface handle: {id}"),
            Self::MissingGrant(g) => write!(f, "missing required capability grant: {}", g.as_str()),
            Self::InvalidBounds => write!(f, "invalid surface bounds (width/height must be > 0)"),
            Self::UnknownPlane(pid) => write!(f, "unknown DRM-KMS plane: {pid}"),
            Self::HumanTakeoverPreempted => {
                write!(f, "agent InjectInput preempted by active Human Takeover")
            }
        }
    }
}

impl std::error::Error for CompositorError {}

/// Validate any string against hard GPU-1 / frozen-baseline / Holdout-B isolation rules.
pub fn validate_policy_text(text: &str) -> Result<(), CompositorError> {
    let low = text.to_ascii_lowercase();
    for tok in FORBIDDEN_GPU1_TOKENS {
        if low.contains(tok) {
            return Err(CompositorError::PolicyDenied(format!(
                "forbidden GPU-1/prod-t4 token '{tok}'"
            )));
        }
    }
    for base in FROZEN_BASELINES {
        if low.contains(base) {
            return Err(CompositorError::PolicyDenied(format!(
                "forbidden frozen baseline '{base}'"
            )));
        }
    }
    if low.contains("holdout-b") || low.contains("holdout_b") || low.contains("holdout b") {
        return Err(CompositorError::PolicyDenied(
            "forbidden Holdout-B reference".to_string(),
        ));
    }
    Ok(())
}

/// Deterministic FIPS 180-4 SHA-256 hex digest (pure `std` Rust, zero external crates).
pub fn sha256_hex(data: &[u8]) -> String {
    const K: [u32; 64] = [
        0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4,
        0xab1c5ed5, 0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe,
        0x9bdc06a7, 0xc19bf174, 0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f,
        0x4a7484aa, 0x5cb0a9dc, 0x76f988da, 0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7,
        0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967, 0x27b70a85, 0x2e1b2138, 0x4d2c6dfc,
        0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85, 0xa2bfe8a1, 0xa81a664b,
        0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070, 0x19a4c116,
        0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
        0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7,
        0xc67178f2,
    ];
    let mut h: [u32; 8] = [
        0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a, 0x510e527f, 0x9b05688c, 0x1f83d9ab,
        0x5be0cd19,
    ];

    let bit_len = (data.len() as u64).wrapping_mul(8);
    let mut msg = Vec::with_capacity(((data.len() + 9 + 63) / 64) * 64);
    msg.extend_from_slice(data);
    msg.push(0x80);
    while (msg.len() % 64) != 56 {
        msg.push(0);
    }
    msg.extend_from_slice(&bit_len.to_be_bytes());

    for chunk in msg.chunks_exact(64) {
        let mut w = [0u32; 64];
        for i in 0..16 {
            w[i] = u32::from_be_bytes([
                chunk[i * 4],
                chunk[i * 4 + 1],
                chunk[i * 4 + 2],
                chunk[i * 4 + 3],
            ]);
        }
        for i in 16..64 {
            let s0 = w[i - 15].rotate_right(7) ^ w[i - 15].rotate_right(18) ^ (w[i - 15] >> 3);
            let s1 = w[i - 2].rotate_right(17) ^ w[i - 2].rotate_right(19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16]
                .wrapping_add(s0)
                .wrapping_add(w[i - 7])
                .wrapping_add(s1);
        }

        let [mut a, mut b, mut c, mut d, mut e, mut f, mut g, mut hh] = h;
        for i in 0..64 {
            let s1 = e.rotate_right(6) ^ e.rotate_right(11) ^ e.rotate_right(25);
            let ch = (e & f) ^ ((!e) & g);
            let temp1 = hh
                .wrapping_add(s1)
                .wrapping_add(ch)
                .wrapping_add(K[i])
                .wrapping_add(w[i]);
            let s0 = a.rotate_right(2) ^ a.rotate_right(13) ^ a.rotate_right(22);
            let maj = (a & b) ^ (a & c) ^ (b & c);
            let temp2 = s0.wrapping_add(maj);

            hh = g;
            g = f;
            f = e;
            e = d.wrapping_add(temp1);
            d = c;
            c = b;
            b = a;
            a = temp1.wrapping_add(temp2);
        }
        h[0] = h[0].wrapping_add(a);
        h[1] = h[1].wrapping_add(b);
        h[2] = h[2].wrapping_add(c);
        h[3] = h[3].wrapping_add(d);
        h[4] = h[4].wrapping_add(e);
        h[5] = h[5].wrapping_add(f);
        h[6] = h[6].wrapping_add(g);
        h[7] = h[7].wrapping_add(hh);
    }

    let mut out = String::with_capacity(64);
    for word in h {
        use std::fmt::Write;
        let _ = write!(&mut out, "{word:08x}");
    }
    out
}

fn json_escape(s: &str) -> String {
    let mut out = String::with_capacity(s.len() + 2);
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => {
                use std::fmt::Write;
                let _ = write!(&mut out, "\\u{:04x}", c as u32);
            }
            c => out.push(c),
        }
    }
    out
}

/// Top-level Native AI-OS Wayland/DRM-KMS + Merkle Scene Graph Compositor.
pub struct OmniSurfaceCompositor {
    surfaces: Vec<SurfaceNode>,
    planes: Vec<DrmKmsPlane>,
    rev: u64,
    human_cursor: CursorState,
    agent_cursor: CursorState,
    human_takeover_active: bool,
}

impl OmniSurfaceCompositor {
    /// Create a new native compositor with a primary DRM-KMS scanout plane (`XRGB8888`).
    pub fn new(width: u32, height: u32, refresh_hz: u32) -> Self {
        let primary = DrmKmsPlane {
            plane_id: 0,
            width: width.max(1),
            height: height.max(1),
            refresh_hz: refresh_hz.max(1),
            format: "XRGB8888",
            active_surface: None,
        };
        Self {
            surfaces: Vec::new(),
            planes: vec![primary],
            rev: 0,
            human_cursor: CursorState {
                owner: CursorOwner::Human,
                x: 0,
                y: 0,
            },
            agent_cursor: CursorState {
                owner: CursorOwner::Agent,
                x: 0,
                y: 0,
            },
            human_takeover_active: false,
        }
    }

    pub fn human_takeover_active(&self) -> bool {
        self.human_takeover_active
    }

    pub fn cursors(&self) -> (CursorState, CursorState) {
        (self.human_cursor, self.agent_cursor)
    }

    /// Move multiplayer Human or Agent cursor. Any Human input event immediately trips
    /// `human_takeover_active`, preempting Agent `CapabilityGrant::InjectInput` until released.
    pub fn move_cursor(
        &mut self,
        owner: CursorOwner,
        x: i32,
        y: i32,
        is_input_event: bool,
        grants: &[CapabilityGrant],
    ) -> Result<(), CompositorError> {
        match owner {
            CursorOwner::Human => {
                if is_input_event {
                    self.human_takeover_active = true;
                }
                self.human_cursor = CursorState { owner, x, y };
                self.rev += 1;
                Ok(())
            }
            CursorOwner::Agent => {
                if is_input_event {
                    if !grants.contains(&CapabilityGrant::InjectInput) {
                        return Err(CompositorError::MissingGrant(CapabilityGrant::InjectInput));
                    }
                    if self.human_takeover_active {
                        return Err(CompositorError::HumanTakeoverPreempted);
                    }
                }
                self.agent_cursor = CursorState { owner, x, y };
                self.rev += 1;
                Ok(())
            }
        }
    }

    /// Explicitly yield Human Takeover back to allow capability-gated Agent input injection.
    pub fn release_human_takeover(&mut self) {
        self.human_takeover_active = false;
        self.rev += 1;
    }

    pub fn revision(&self) -> u64 {
        self.rev
    }

    pub fn live_surface_count(&self) -> usize {
        self.surfaces.iter().filter(|s| s.live).count()
    }

    pub fn planes(&self) -> &[DrmKmsPlane] {
        &self.planes
    }

    pub fn get_surface(&self, id: usize) -> Option<&SurfaceNode> {
        self.surfaces.get(id).filter(|s| s.live)
    }

    /// Create a new forge-safe slab-indexed surface node.
    pub fn create_surface(
        &mut self,
        kind: SurfaceKind,
        title: impl Into<String>,
        bounds: Rect,
        z_index: i32,
        mut grants: Vec<CapabilityGrant>,
    ) -> Result<usize, CompositorError> {
        if !bounds.is_valid() {
            return Err(CompositorError::InvalidBounds);
        }
        let title_str = title.into();
        validate_policy_text(&title_str)?;
        grants.sort();
        grants.dedup();
        let id = self.surfaces.len();
        self.rev += 1;
        self.surfaces.push(SurfaceNode {
            id,
            live: true,
            generation: self.rev,
            kind,
            title: title_str,
            bounds,
            z_index,
            grants,
            dirty_damage: Some(bounds),
            metadata: BTreeMap::new(),
        });
        Ok(id)
    }

    /// Destroy a surface node (marks slab slot `live = false` so stale handles fail safely).
    pub fn destroy_surface(&mut self, id: usize) -> Result<String, CompositorError> {
        let slot = self
            .surfaces
            .get_mut(id)
            .ok_or(CompositorError::StaleHandle(id))?;
        if !slot.live {
            return Err(CompositorError::StaleHandle(id));
        }
        slot.live = false;
        slot.dirty_damage = None;
        for plane in &mut self.planes {
            if plane.active_surface == Some(id) {
                plane.active_surface = None;
            }
        }
        self.rev += 1;
        Ok(self.merkle_root())
    }

    /// Update layout & Z-order with capability check, returning `(before_merkle, after_merkle)`.
    pub fn update_surface_layout(
        &mut self,
        id: usize,
        bounds: Rect,
        z_index: i32,
        caller_grants: &[CapabilityGrant],
    ) -> Result<(String, String), CompositorError> {
        if !bounds.is_valid() {
            return Err(CompositorError::InvalidBounds);
        }
        if !caller_grants.contains(&CapabilityGrant::WriteLayout) {
            return Err(CompositorError::MissingGrant(CapabilityGrant::WriteLayout));
        }
        let before = self.merkle_root();
        let slot = self
            .surfaces
            .get_mut(id)
            .ok_or(CompositorError::StaleHandle(id))?;
        if !slot.live {
            return Err(CompositorError::StaleHandle(id));
        }
        if !slot.grants.contains(&CapabilityGrant::WriteLayout) {
            return Err(CompositorError::MissingGrant(CapabilityGrant::WriteLayout));
        }
        let dmg = slot.bounds.union(bounds);
        slot.bounds = bounds;
        slot.z_index = z_index;
        slot.dirty_damage = Some(match slot.dirty_damage {
            Some(prev) => prev.union(dmg),
            None => dmg,
        });
        self.rev += 1;
        slot.generation = self.rev;
        let after = self.merkle_root();
        Ok((before, after))
    }

    /// Attach typed metadata (e.g., Qwen4 / CereWorld entity link) with policy & `AgentControl` gate.
    pub fn set_metadata(
        &mut self,
        id: usize,
        key: impl Into<String>,
        val: impl Into<String>,
        caller_grants: &[CapabilityGrant],
    ) -> Result<(String, String), CompositorError> {
        if !caller_grants.contains(&CapabilityGrant::AgentControl) {
            return Err(CompositorError::MissingGrant(CapabilityGrant::AgentControl));
        }
        let k = key.into();
        let v = val.into();
        validate_policy_text(&k)?;
        validate_policy_text(&v)?;
        let before = self.merkle_root();
        let slot = self
            .surfaces
            .get_mut(id)
            .ok_or(CompositorError::StaleHandle(id))?;
        if !slot.live {
            return Err(CompositorError::StaleHandle(id));
        }
        if !slot.grants.contains(&CapabilityGrant::AgentControl) {
            return Err(CompositorError::MissingGrant(CapabilityGrant::AgentControl));
        }
        slot.metadata.insert(k, v);
        self.rev += 1;
        slot.generation = self.rev;
        let after = self.merkle_root();
        Ok((before, after))
    }

    /// Z-order hit test returning the highest-`z_index` live surface containing `(px, py)`.
    pub fn hit_test(&self, px: i32, py: i32) -> Option<usize> {
        self.surfaces
            .iter()
            .filter(|s| s.live && s.bounds.contains(px, py))
            .max_by_key(|s| (s.z_index, s.id))
            .map(|s| s.id)
    }

    /// Bind a live surface to a hardware DRM-KMS scanout plane (requires `DrmScanout` grant).
    pub fn assign_drm_plane(
        &mut self,
        plane_id: u32,
        surface_id: usize,
        caller_grants: &[CapabilityGrant],
    ) -> Result<String, CompositorError> {
        if !caller_grants.contains(&CapabilityGrant::DrmScanout) {
            return Err(CompositorError::MissingGrant(CapabilityGrant::DrmScanout));
        }
        let surf = self
            .surfaces
            .get(surface_id)
            .ok_or(CompositorError::StaleHandle(surface_id))?;
        if !surf.live {
            return Err(CompositorError::StaleHandle(surface_id));
        }
        if !surf.grants.contains(&CapabilityGrant::DrmScanout) {
            return Err(CompositorError::MissingGrant(CapabilityGrant::DrmScanout));
        }
        let plane = self
            .planes
            .iter_mut()
            .find(|p| p.plane_id == plane_id)
            .ok_or(CompositorError::UnknownPlane(plane_id))?;
        plane.active_surface = Some(surface_id);
        self.rev += 1;
        Ok(self.merkle_root())
    }

    /// Deterministic SHA-256 Merkle root over all live surfaces & DRM planes.
    pub fn merkle_root(&self) -> String {
        let mut leaves = String::new();
        use std::fmt::Write;
        let _ = write!(&mut leaves, "rev={}|", self.rev);
        for s in &self.surfaces {
            if !s.live {
                continue;
            }
            let mut node_str = format!(
                "id={};kind={};title={};b={},{},{},{};z={};",
                s.id,
                s.kind.as_str(),
                s.title,
                s.bounds.x,
                s.bounds.y,
                s.bounds.w,
                s.bounds.h,
                s.z_index
            );
            for (k, v) in &s.metadata {
                let _ = write!(&mut node_str, "{k}={v};");
            }
            let leaf = sha256_hex(node_str.as_bytes());
            let _ = write!(&mut leaves, "{leaf},");
        }
        for p in &self.planes {
            let _ = write!(
                &mut leaves,
                "plane={}:{:?}:{}x{}@{};",
                p.plane_id, p.active_surface, p.width, p.height, p.refresh_hz
            );
        }
        sha256_hex(leaves.as_bytes())
    }

    /// Serialize compact JSON scene graph directly readable by Qwen4 & CereWorld.
    pub fn to_json(&self) -> String {
        use std::fmt::Write;
        let mut out = String::new();
        let root = self.merkle_root();
        let _ = write!(
            &mut out,
            "{{\"schema\":\"axon.omnisurface.compositor/1\",\"rev\":{},\"merkle_root\":\"{}\",\"planes\":[",
            self.rev, root
        );
        for (i, p) in self.planes.iter().enumerate() {
            if i > 0 {
                out.push(',');
            }
            let active = match p.active_surface {
                Some(id) => id.to_string(),
                None => "null".to_string(),
            };
            let _ = write!(
                &mut out,
                "{{\"plane_id\":{},\"width\":{},\"height\":{},\"refresh_hz\":{},\"format\":\"{}\",\"active_surface\":{}}}",
                p.plane_id, p.width, p.height, p.refresh_hz, p.format, active
            );
        }
        out.push_str("],\"surfaces\":[");
        let mut first = true;
        for s in &self.surfaces {
            if !s.live {
                continue;
            }
            if !first {
                out.push(',');
            }
            first = false;
            let _ = write!(
                &mut out,
                "{{\"id\":{},\"kind\":\"{}\",\"title\":\"{}\",\"bounds\":[{},{},{},{}],\"z_index\":{},\"metadata\":{{",
                s.id,
                s.kind.as_str(),
                json_escape(&s.title),
                s.bounds.x,
                s.bounds.y,
                s.bounds.w,
                s.bounds.h,
                s.z_index
            );
            for (mi, (k, v)) in s.metadata.iter().enumerate() {
                if mi > 0 {
                    out.push(',');
                }
                let _ = write!(
                    &mut out,
                    "\"{}\":\"{}\"",
                    json_escape(k),
                    json_escape(v)
                );
            }
            out.push_str("}}");
        }
        out.push_str("]}");
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sha256_matches_fips_vector() {
        assert_eq!(
            sha256_hex(b"abc"),
            "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
        );
    }

    #[test]
    fn policy_denies_gpu1_and_frozen_baselines() {
        let mut comp = OmniSurfaceCompositor::new(1920, 1080, 60);
        let grants = vec![CapabilityGrant::AgentControl, CapabilityGrant::WriteLayout];
        assert!(matches!(
            comp.create_surface(
                SurfaceKind::Terminal,
                "cere-t4 monitor",
                Rect::new(0, 0, 400, 300),
                1,
                grants.clone()
            ),
            Err(CompositorError::PolicyDenied(_))
        ));
        let id = comp
            .create_surface(
                SurfaceKind::Scene3DGS,
                "CereWorld Viewport",
                Rect::new(0, 0, 1280, 720),
                0,
                grants.clone(),
            )
            .expect("safe surface creation should succeed");
        assert!(matches!(
            comp.set_metadata(id, "target", "cuda:1", &grants),
            Err(CompositorError::PolicyDenied(_))
        ));
        assert!(matches!(
            comp.set_metadata(id, "file", "trainbench_baseline.json", &grants),
            Err(CompositorError::PolicyDenied(_))
        ));
    }

    #[test]
    fn stale_handles_and_missing_grants_fail_safely() {
        let mut comp = OmniSurfaceCompositor::new(1920, 1080, 120);
        let id = comp
            .create_surface(
                SurfaceKind::AgentHud,
                "HUD",
                Rect::new(10, 10, 300, 200),
                5,
                vec![CapabilityGrant::ReadScene],
            )
            .unwrap();
        // Caller lacks WriteLayout
        assert_eq!(
            comp.update_surface_layout(
                id,
                Rect::new(20, 20, 320, 220),
                6,
                &[CapabilityGrant::ReadScene]
            ),
            Err(CompositorError::MissingGrant(CapabilityGrant::WriteLayout))
        );
        // Forged out-of-range handle
        assert_eq!(comp.destroy_surface(9999), Err(CompositorError::StaleHandle(9999)));
        // Destroy then reuse stale handle
        comp.destroy_surface(id).unwrap();
        assert_eq!(comp.destroy_surface(id), Err(CompositorError::StaleHandle(id)));
    }

    #[test]
    fn merkle_determinism_hit_test_drm_scanout_and_json() {
        let all_grants = vec![
            CapabilityGrant::ReadScene,
            CapabilityGrant::WriteLayout,
            CapabilityGrant::DrmScanout,
            CapabilityGrant::AgentControl,
        ];
        let mut c1 = OmniSurfaceCompositor::new(1920, 1080, 60);
        let mut c2 = OmniSurfaceCompositor::new(1920, 1080, 60);

        let bg1 = c1
            .create_surface(
                SurfaceKind::Scene3DGS,
                "3D World",
                Rect::new(0, 0, 1920, 1080),
                0,
                all_grants.clone(),
            )
            .unwrap();
        let hud1 = c1
            .create_surface(
                SurfaceKind::AgentHud,
                "Co-Pilot",
                Rect::new(100, 100, 400, 300),
                10,
                all_grants.clone(),
            )
            .unwrap();
        let _bg2 = c2
            .create_surface(
                SurfaceKind::Scene3DGS,
                "3D World",
                Rect::new(0, 0, 1920, 1080),
                0,
                all_grants.clone(),
            )
            .unwrap();
        let _hud2 = c2
            .create_surface(
                SurfaceKind::AgentHud,
                "Co-Pilot",
                Rect::new(100, 100, 400, 300),
                10,
                all_grants.clone(),
            )
            .unwrap();

        // Identical creation sequence yields identical SHA-256 Merkle root
        assert_eq!(c1.merkle_root(), c2.merkle_root());

        // Hit-test respects Z-order
        assert_eq!(c1.hit_test(150, 150), Some(hud1));
        assert_eq!(c1.hit_test(1200, 800), Some(bg1));

        // Layout mutation changes Merkle root & updates damage rect
        let (before, after) = c1
            .update_surface_layout(hud1, Rect::new(200, 150, 420, 320), 12, &all_grants)
            .unwrap();
        assert_ne!(before, after);
        assert!(c1.get_surface(hud1).unwrap().dirty_damage.is_some());

        // DRM-KMS plane scanout binding
        let after_drm = c1.assign_drm_plane(0, bg1, &all_grants).unwrap();
        assert_ne!(after, after_drm);
        assert_eq!(c1.planes()[0].active_surface, Some(bg1));

        // JSON IPC output contains schema, root, planes, and live surfaces
        let js = c1.to_json();
        assert!(js.contains("axon.omnisurface.compositor/1"));
        assert!(js.contains(&after_drm));
        assert!(js.contains("3D World"));
        assert!(js.contains("Co-Pilot"));
    }

    #[test]
    fn test_wave_o2_remote_stream_kvm_tile_and_human_takeover_preemption() {
        let mut comp = OmniSurfaceCompositor::new(2560, 1440, 120);
        let grants = vec![
            CapabilityGrant::ReadScene,
            CapabilityGrant::WriteLayout,
            CapabilityGrant::InjectInput,
        ];
        let remote = comp
            .create_surface(
                SurfaceKind::RemoteStream,
                "megapc (60fps WebRTC)",
                Rect::new(0, 0, 1280, 720),
                5,
                grants.clone(),
            )
            .unwrap();
        let kvm = comp
            .create_surface(
                SurfaceKind::KvmTile,
                "axon-kvm-warm (<16ms)",
                Rect::new(1280, 0, 1280, 720),
                6,
                grants.clone(),
            )
            .unwrap();
        assert_eq!(comp.get_surface(remote).unwrap().kind.as_str(), "remote_stream");
        assert_eq!(comp.get_surface(kvm).unwrap().kind.as_str(), "kvm_tile");

        // Agent injection allowed before human takeover (requires InjectInput grant)
        assert_eq!(
            comp.move_cursor(CursorOwner::Agent, 100, 100, true, &[]),
            Err(CompositorError::MissingGrant(CapabilityGrant::InjectInput))
        );
        assert!(comp.move_cursor(CursorOwner::Agent, 100, 100, true, &grants).is_ok());

        // Human input immediately preempts agent InjectInput!
        assert!(comp.move_cursor(CursorOwner::Human, 320, 240, true, &[]).is_ok());
        assert!(comp.human_takeover_active());
        assert_eq!(
            comp.move_cursor(CursorOwner::Agent, 150, 150, true, &grants),
            Err(CompositorError::HumanTakeoverPreempted)
        );

        // Explicit release restores agent InjectInput
        comp.release_human_takeover();
        assert!(!comp.human_takeover_active());
        assert!(comp.move_cursor(CursorOwner::Agent, 150, 150, true, &grants).is_ok());
    }
}
