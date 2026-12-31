//! Spec 3 Phase 2: Axon-GFX-Metal Native `wgpu 22` 3D PBR + Multi-Target G-Buffer Renderer.
//!
//! Renders indexed 3D triangle meshes (`Vertex3D`: position, normal, color, uv2) headlessly
//! into four synchronized offscreen GPU targets in a single render pass:
//!   - Attachment 0 (`albedo_lit`): Dual-basis Day/Night GI lit PBR color (`Rgba8Unorm`)
//!   - Attachment 1 (`world_normal`): Encoded world-space normals (`n * 0.5 + 0.5`, `Rgba8Unorm`)
//!   - Attachment 2 (`depth_motion`): Normalized linear depth + screen-space motion vector (`Rgba8Unorm`)
//!   - Attachment 3 (`material_id`): Semantic surface class id encoded from base color & upward normal
//!   - Depth buffer (`Depth32Float`) for hardware Z-testing
//!
//! Zero external dependencies beyond `wgpu 22`, `bytemuck`, and `pollster`. Runs identically
//! on RTX PRO 6000 Blackwell hardware Vulkan and Mesa Lavapipe headless CI.

use bytemuck::{Pod, Zeroable};

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct Vertex3D {
    pub position: [f32; 3],
    pub normal: [f32; 3],
    pub color: [f32; 3],
    pub uv2: [f32; 2],
}

/// Decoded RGBA8 image extracted from an embedded glTF/GLB texture.
#[derive(Clone, Debug)]
pub struct DecodedTexture {
    pub width: u32,
    pub height: u32,
    pub rgba: Vec<u8>,
}

/// Binary glTF mesh plus optional decoded embedded `baseColorTexture`.
#[derive(Clone, Debug)]
pub struct TexturedGlbMesh {
    pub vertices: Vec<Vertex3D>,
    pub indices: Vec<u32>,
    pub base_color_tex: Option<DecodedTexture>,
}

/// Retained GPU `wgpu::Texture` 2D PBR albedo atlas + linear sampler.
pub struct GpuTextureAtlas {
    pub texture: wgpu::Texture,
    pub view: wgpu::TextureView,
    pub sampler: wgpu::Sampler,
    pub width: u32,
    pub height: u32,
}

fn fnv1a64(bytes: &[u8]) -> u64 {
    let mut h: u64 = 0xcbf29ce484222325;
    for &b in bytes {
        h ^= b as u64;
        h = h.wrapping_mul(0x100000001b3);
    }
    h
}

/// Decode embedded PNG/JPEG/WebP bytes to 512x512 RGBA8 with atomic on-disk `.tex_cache`.
fn decode_glb_image_rgba512(bytes: &[u8]) -> Option<DecodedTexture> {
    if bytes.len() < 16 {
        return None;
    }
    const TW: u32 = 512;
    const TH: u32 = 512;
    const EXPECTED: usize = (TW as usize) * (TH as usize) * 4;
    let hash = fnv1a64(bytes);
    let cache_dir = std::path::Path::new("/var/lib/axon-forge/media/.tex_cache");
    let cache_path = cache_dir.join(format!("{hash:016x}.raw"));
    if let Ok(raw) = std::fs::read(&cache_path) {
        if raw.len() == 8 + EXPECTED {
            let w = u32::from_le_bytes(raw[0..4].try_into().ok()?);
            let h = u32::from_le_bytes(raw[4..8].try_into().ok()?);
            if w == TW && h == TH {
                return Some(DecodedTexture {
                    width: w,
                    height: h,
                    rgba: raw[8..].to_vec(),
                });
            }
        }
    }
    let mut child = std::process::Command::new("ffmpeg")
        .args([
            "-hide_banner",
            "-loglevel",
            "error",
            "-i",
            "pipe:0",
            "-vf",
            "scale=512:512:flags=bilinear",
            "-frames:v",
            "1",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "rgba",
            "pipe:1",
        ])
        .stdin(std::process::Stdio::piped())
        .stdout(std::process::Stdio::piped())
        .stderr(std::process::Stdio::null())
        .spawn()
        .ok()?;
    let payload = bytes.to_vec();
    if let Some(mut stdin) = child.stdin.take() {
        std::thread::spawn(move || {
            use std::io::Write;
            let _ = stdin.write_all(&payload);
        });
    }
    let out = child.wait_with_output().ok()?;
    if !out.status.success() || out.stdout.len() != EXPECTED {
        return None;
    }
    if std::fs::create_dir_all(cache_dir).is_ok() {
        let mut disk = Vec::with_capacity(8 + EXPECTED);
        disk.extend_from_slice(&TW.to_le_bytes());
        disk.extend_from_slice(&TH.to_le_bytes());
        disk.extend_from_slice(&out.stdout);
        let tmp = cache_dir.join(format!(".tmp_{hash:016x}_{}.raw", std::process::id()));
        if std::fs::write(&tmp, &disk).is_ok() {
            let _ = std::fs::rename(&tmp, &cache_path);
        }
    }
    Some(DecodedTexture {
        width: TW,
        height: TH,
        rgba: out.stdout,
    })
}

// ─── Zero-dependency binary glTF 2.0 (.glb) loader ───────────────────────────

#[derive(Debug, Clone, PartialEq)]
pub enum JsonVal {
    Null,
    Bool(bool),
    Num(f64),
    Str(String),
    Arr(Vec<JsonVal>),
    Obj(Vec<(String, JsonVal)>),
}

impl JsonVal {
    pub fn get(&self, key: &str) -> Option<&JsonVal> {
        if let JsonVal::Obj(entries) = self {
            entries.iter().find(|(k, _)| k == key).map(|(_, v)| v)
        } else {
            None
        }
    }

    pub fn as_f64(&self) -> Option<f64> {
        match self {
            JsonVal::Num(n) => Some(*n),
            _ => None,
        }
    }

    pub fn as_str(&self) -> Option<&str> {
        match self {
            JsonVal::Str(s) => Some(s.as_str()),
            _ => None,
        }
    }

    pub fn as_arr(&self) -> Option<&Vec<JsonVal>> {
        match self {
            JsonVal::Arr(a) => Some(a),
            _ => None,
        }
    }

    pub fn as_bool(&self) -> Option<bool> {
        match self {
            JsonVal::Bool(b) => Some(*b),
            _ => None,
        }
    }
}

struct JsonParser<'a> {
    s: &'a [u8],
    p: usize,
}

impl<'a> JsonParser<'a> {
    fn new(s: &'a [u8]) -> Self {
        Self { s, p: 0 }
    }

    fn ws(&mut self) {
        while self.p < self.s.len() && matches!(self.s[self.p], b' ' | b'\n' | b'\r' | b'\t') {
            self.p += 1;
        }
    }

    fn parse(&mut self) -> Result<JsonVal, String> {
        self.ws();
        if self.p >= self.s.len() {
            return Err("unexpected EOF".into());
        }
        match self.s[self.p] {
            b'{' => self.parse_obj(),
            b'[' => self.parse_arr(),
            b'"' => self.parse_str().map(JsonVal::Str),
            b't' | b'f' => {
                let lit = str::from_utf8(&self.s[self.p..]).map_err(|_| "bad utf8")?;
                if lit.starts_with("true") {
                    self.p += 4;
                    Ok(JsonVal::Bool(true))
                } else if lit.starts_with("false") {
                    self.p += 5;
                    Ok(JsonVal::Bool(false))
                } else {
                    Err("invalid bool".into())
                }
            }
            b'n' => {
                let lit = str::from_utf8(&self.s[self.p..]).map_err(|_| "bad utf8")?;
                if lit.starts_with("null") {
                    self.p += 4;
                    Ok(JsonVal::Null)
                } else {
                    Err("invalid null".into())
                }
            }
            _ => self.parse_num().map(JsonVal::Num),
        }
    }

    fn parse_obj(&mut self) -> Result<JsonVal, String> {
        self.p += 1;
        let mut entries = Vec::new();
        loop {
            self.ws();
            if self.p >= self.s.len() {
                return Err("EOF in object".into());
            }
            if self.s[self.p] == b'}' {
                self.p += 1;
                break;
            }
            if !entries.is_empty() && self.s[self.p] == b',' {
                self.p += 1;
                self.ws();
            }
            if self.p >= self.s.len() || self.s[self.p] != b'"' {
                return Err("expected key".into());
            }
            let k = self.parse_str()?;
            self.ws();
            if self.p >= self.s.len() || self.s[self.p] != b':' {
                return Err("expected ':'".into());
            }
            self.p += 1;
            let v = self.parse()?;
            entries.push((k, v));
        }
        Ok(JsonVal::Obj(entries))
    }

    fn parse_arr(&mut self) -> Result<JsonVal, String> {
        self.p += 1;
        let mut items = Vec::new();
        loop {
            self.ws();
            if self.p >= self.s.len() {
                return Err("EOF in array".into());
            }
            if self.s[self.p] == b']' {
                self.p += 1;
                break;
            }
            if !items.is_empty() && self.s[self.p] == b',' {
                self.p += 1;
            }
            let v = self.parse()?;
            items.push(v);
        }
        Ok(JsonVal::Arr(items))
    }

    fn parse_str(&mut self) -> Result<String, String> {
        self.p += 1;
        let mut s = String::new();
        loop {
            if self.p >= self.s.len() {
                return Err("EOF in string".into());
            }
            let ch = self.s[self.p];
            if ch == b'\\' && self.p + 1 < self.s.len() {
                let esc = self.s[self.p + 1];
                match esc {
                    b'"' => s.push('"'),
                    b'\\' => s.push('\\'),
                    b'/' => s.push('/'),
                    b'n' => s.push('\n'),
                    b'r' => s.push('\r'),
                    b't' => s.push('\t'),
                    b'u' => {
                        let end = std::cmp::min(self.p + 6, self.s.len());
                        let hex = str::from_utf8(&self.s[self.p + 2..end])
                            .map_err(|_| "bad hex")?;
                        let cp = u32::from_str_radix(hex, 16).map_err(|_| "bad unicode")?;
                        s.push(char::from_u32(cp).unwrap_or('?'));
                        self.p = end;
                        continue;
                    }
                    _ => return Err("bad escape".into()),
                }
                self.p += 2;
            } else if ch == b'"' {
                self.p += 1;
                break;
            } else {
                s.push(ch as char);
                self.p += 1;
            }
        }
        Ok(s)
    }

    fn parse_num(&mut self) -> Result<f64, String> {
        let start = self.p;
        while self.p < self.s.len() && matches!(self.s[self.p], b'0'..=b'9' | b'.' | b'-' | b'+' | b'e' | b'E') {
            self.p += 1;
        }
        let txt = str::from_utf8(&self.s[start..self.p]).map_err(|_| "bad number")?;
        txt.parse::<f64>().map_err(|e| format!("parse number: {e}"))
    }
}

fn parse_json(s: &[u8]) -> Result<JsonVal, String> {
    JsonParser::new(s).parse()
}

fn u32_le(bytes: &[u8], off: usize) -> Result<u32, String> {
    if off + 4 > bytes.len() {
        return Err("out of bounds u32".into());
    }
    Ok(u32::from_le_bytes(bytes[off..off + 4].try_into().unwrap()))
}

fn u16_le(bytes: &[u8], off: usize) -> Result<u16, String> {
    if off + 2 > bytes.len() {
        return Err("out of bounds u16".into());
    }
    Ok(u16::from_le_bytes(bytes[off..off + 2].try_into().unwrap()))
}

fn f32_le(bytes: &[u8], off: usize) -> Result<f32, String> {
    if off + 4 > bytes.len() {
        return Err("out of bounds f32".into());
    }
    Ok(f32::from_le_bytes(bytes[off..off + 4].try_into().unwrap()))
}


pub fn load_glb_mesh(path: &std::path::Path) -> Result<(Vec<Vertex3D>, Vec<u32>), String> {
    let tm = load_glb_textured(path)?;
    Ok((tm.vertices, tm.indices))
}

pub fn load_glb_textured(path: &std::path::Path) -> Result<TexturedGlbMesh, String> {
    let raw = std::fs::read(path).map_err(|e| format!("read glb: {e}"))?;
    if raw.len() < 12 {
        return Err("glb too small".into());
    }
    if &raw[0..4] != b"glTF" {
        return Err("bad magic".into());
    }
    let version = u32_le(&raw, 4)?;
    if version != 2 {
        return Err(format!("unsupported glb version {version}"));
    }

    // Find JSON and BIN chunks
    let mut json_bytes: &[u8] = &[];
    let mut bin_bytes: &[u8] = &[];
    let mut pos = 12;
    while pos + 8 <= raw.len() {
        let chunk_len = u32_le(&raw, pos)? as usize;
        let chunk_type = u32_le(&raw, pos + 4)?;
        let data_start = pos.checked_add(8).ok_or_else(|| "glb chunk offset overflow".to_string())?;
        let data_end = data_start.checked_add(chunk_len).ok_or_else(|| "glb chunk length overflow".to_string())?;
        if data_end > raw.len() {
            return Err(format!("glb chunk out of bounds: {data_end} > {}", raw.len()));
        }
        let data = &raw[data_start..data_end];
        if chunk_type == 0x4E4F534A {
            json_bytes = data;
        } else if chunk_type == 0x004E4942 {
            bin_bytes = data;
        }
        pos = data_end;
    }
    if json_bytes.is_empty() {
        return Err("no JSON chunk".into());
    }

    let doc = parse_json(json_bytes)?;
    let buffers = doc.get("buffers").ok_or("no buffers")?;
    let _ = buffers;

    let buffer_views = doc.get("bufferViews").and_then(|v| v.as_arr()).cloned().unwrap_or_default();
    let accessors = doc.get("accessors").and_then(|v| v.as_arr()).cloned().unwrap_or_default();
    let materials = doc.get("materials").and_then(|v| v.as_arr()).cloned().unwrap_or_default();

    // Helper to read accessor data from a specific buffer view
    let read_acc_data = |acc_idx: usize| -> Result<Vec<f32>, String> {
        let acc = accessors.get(acc_idx).ok_or_else(|| format!("accessor {acc_idx} missing"))?;
        let bv_idx = acc.get("bufferView").and_then(|v| v.as_f64()).unwrap_or(0.0) as usize;
        let off = acc.get("byteOffset").and_then(|v| v.as_f64()).unwrap_or(0.0) as usize;
        let count = acc.get("count").and_then(|v| v.as_f64()).unwrap_or(0.0) as usize;
        let comp = acc.get("componentType").and_then(|v| v.as_f64()).unwrap_or(0.0) as u32;
        let dims = match acc.get("type").and_then(|v| v.as_str()) {
            Some("SCALAR") => 1,
            Some("VEC2") => 2,
            Some("VEC3") => 3,
            Some("VEC4") => 4,
            _ => 1,
        };
        let elem_sz = match comp {
            5120 | 5121 => 1,
            5122 | 5123 => 2,
            5124 | 5125 | 5126 => 4,
            _ => 4,
        };
        let min_stride = dims * elem_sz;
        let bv = buffer_views.get(bv_idx).ok_or_else(|| format!("bufferView {bv_idx} missing"))?;
        let stride = bv.get("byteStride").and_then(|v| v.as_f64()).unwrap_or(0.0) as usize;
        let eff_stride = if stride > 0 {
            if stride < min_stride {
                return Err(format!("bufferView {bv_idx} byteStride {stride} < {min_stride}"));
            }
            stride
        } else {
            min_stride
        };

        let base = bv.get("byteOffset").and_then(|v| v.as_f64()).unwrap_or(0.0) as usize;
        let abs = base.checked_add(off).ok_or_else(|| format!("accessor {acc_idx} offset overflow"))?;
        let byte_span = if count == 0 {
            0
        } else {
            (count - 1)
                .checked_mul(eff_stride)
                .and_then(|s| s.checked_add(min_stride))
                .ok_or_else(|| format!("accessor {acc_idx} size overflow"))?
        };
        let end = abs.checked_add(byte_span).ok_or_else(|| format!("accessor {acc_idx} end overflow"))?;
        if end > bin_bytes.len() {
            return Err(format!("accessor {acc_idx} out of bounds"));
        }
        let mut out = Vec::with_capacity(count * dims);
        for i in 0..count {
            let row = abs + i * eff_stride;
            for d in 0..dims {
                let o = row + d * elem_sz;
                let v = match comp {
                    5120 => bin_bytes[o] as i8 as f32,
                    5121 => bin_bytes[o] as u8 as f32,
                    5122 => i16::from_le_bytes([bin_bytes[o], bin_bytes[o + 1]]) as f32,
                    5123 => u16_le(bin_bytes, o)? as f32,
                    5124 => i32::from_le_bytes([bin_bytes[o], bin_bytes[o + 1], bin_bytes[o + 2], bin_bytes[o + 3]]) as f32,
                    5125 => u32_le(bin_bytes, o)? as f32,
                    _ => f32_le(bin_bytes, o)?,
                };
                out.push(v);
            }
        }
        Ok(out)
    };

    // Traverse ALL scene nodes/meshes with TRS transforms (fallback to all meshes if no nodes reference meshes).
    let meshes = doc.get("meshes").and_then(|v| v.as_arr()).ok_or("no meshes")?;
    let nodes = doc.get("nodes").and_then(|v| v.as_arr()).cloned().unwrap_or_default();

    #[derive(Clone, Copy)]
    struct Mat4([[f32; 4]; 4]);
    fn mat4_identity() -> Mat4 {
        Mat4([
            [1.0, 0.0, 0.0, 0.0],
            [0.0, 1.0, 0.0, 0.0],
            [0.0, 0.0, 1.0, 0.0],
            [0.0, 0.0, 0.0, 1.0],
        ])
    }
    fn mat4_mul(a: Mat4, b: Mat4) -> Mat4 {
        let mut r = [[0.0f32; 4]; 4];
        for col in 0..4 {
            for row in 0..4 {
                r[col][row] = a.0[0][row] * b.0[col][0]
                    + a.0[1][row] * b.0[col][1]
                    + a.0[2][row] * b.0[col][2]
                    + a.0[3][row] * b.0[col][3];
            }
        }
        Mat4(r)
    }
    fn node_local_mat(node: &JsonVal) -> Mat4 {
        if let Some(m) = node.get("matrix").and_then(|v| v.as_arr()) {
            if m.len() == 16 {
                let mut cols = [[0.0f32; 4]; 4];
                for c in 0..4 {
                    for r in 0..4 {
                        cols[c][r] = m[c * 4 + r].as_f64().unwrap_or(if c == r { 1.0 } else { 0.0 }) as f32;
                    }
                }
                return Mat4(cols);
            }
        }
        let t = node.get("translation").and_then(|v| v.as_arr()).map(|a| {
            [
                a.first().and_then(|x| x.as_f64()).unwrap_or(0.0) as f32,
                a.get(1).and_then(|x| x.as_f64()).unwrap_or(0.0) as f32,
                a.get(2).and_then(|x| x.as_f64()).unwrap_or(0.0) as f32,
            ]
        }).unwrap_or([0.0, 0.0, 0.0]);
        let s = node.get("scale").and_then(|v| v.as_arr()).map(|a| {
            [
                a.first().and_then(|x| x.as_f64()).unwrap_or(1.0) as f32,
                a.get(1).and_then(|x| x.as_f64()).unwrap_or(1.0) as f32,
                a.get(2).and_then(|x| x.as_f64()).unwrap_or(1.0) as f32,
            ]
        }).unwrap_or([1.0, 1.0, 1.0]);
        let q = node.get("rotation").and_then(|v| v.as_arr()).map(|a| {
            [
                a.first().and_then(|x| x.as_f64()).unwrap_or(0.0) as f32,
                a.get(1).and_then(|x| x.as_f64()).unwrap_or(0.0) as f32,
                a.get(2).and_then(|x| x.as_f64()).unwrap_or(0.0) as f32,
                a.get(3).and_then(|x| x.as_f64()).unwrap_or(1.0) as f32,
            ]
        }).unwrap_or([0.0, 0.0, 0.0, 1.0]);
        let (x, y, z, w) = (q[0], q[1], q[2], q[3]);
        let (xx, yy, zz) = (x * x, y * y, z * z);
        let (xy, xz, yz) = (x * y, x * z, y * z);
        let (wx, wy, wz) = (w * x, w * y, w * z);
        Mat4([
            [(1.0 - 2.0 * (yy + zz)) * s[0], (2.0 * (xy + wz)) * s[0], (2.0 * (xz - wy)) * s[0], 0.0],
            [(2.0 * (xy - wz)) * s[1], (1.0 - 2.0 * (xx + zz)) * s[1], (2.0 * (yz + wx)) * s[1], 0.0],
            [(2.0 * (xz + wy)) * s[2], (2.0 * (yz - wx)) * s[2], (1.0 - 2.0 * (xx + yy)) * s[2], 0.0],
            [t[0], t[1], t[2], 1.0],
        ])
    }
    fn xform_pos(m: Mat4, p: [f32; 3]) -> [f32; 3] {
        [
            m.0[0][0] * p[0] + m.0[1][0] * p[1] + m.0[2][0] * p[2] + m.0[3][0],
            m.0[0][1] * p[0] + m.0[1][1] * p[1] + m.0[2][1] * p[2] + m.0[3][1],
            m.0[0][2] * p[0] + m.0[1][2] * p[1] + m.0[2][2] * p[2] + m.0[3][2],
        ]
    }
    fn xform_nrm(m: Mat4, n: [f32; 3]) -> [f32; 3] {
        let rx = m.0[0][0] * n[0] + m.0[1][0] * n[1] + m.0[2][0] * n[2];
        let ry = m.0[0][1] * n[0] + m.0[1][1] * n[1] + m.0[2][1] * n[2];
        let rz = m.0[0][2] * n[0] + m.0[1][2] * n[1] + m.0[2][2] * n[2];
        let len = (rx * rx + ry * ry + rz * rz).sqrt().max(1e-6);
        [rx / len, ry / len, rz / len]
    }

    // Collect (mesh_idx, world_mat) pairs from node graph
    let mut mesh_instances: Vec<(usize, Mat4)> = Vec::new();
    if !nodes.is_empty() {
        let mut is_child = vec![false; nodes.len()];
        for n in &nodes {
            if let Some(ch) = n.get("children").and_then(|v| v.as_arr()) {
                for c in ch {
                    if let Some(ci) = c.as_f64() {
                        let idx = ci as usize;
                        if idx < is_child.len() {
                            is_child[idx] = true;
                        }
                    }
                }
            }
        }
        let mut stack: Vec<(usize, Mat4)> = Vec::new();
        for i in 0..nodes.len() {
            if !is_child[i] {
                stack.push((i, mat4_identity()));
            }
        }
        let mut visited = 0usize;
        while let Some((ni, parent_m)) = stack.pop() {
            if ni >= nodes.len() || visited > 4096 {
                continue;
            }
            visited += 1;
            let node = &nodes[ni];
            let world_m = mat4_mul(parent_m, node_local_mat(node));
            if let Some(mi) = node.get("mesh").and_then(|v| v.as_f64()) {
                let midx = mi as usize;
                if midx < meshes.len() {
                    mesh_instances.push((midx, world_m));
                }
            }
            if let Some(ch) = node.get("children").and_then(|v| v.as_arr()) {
                for c in ch {
                    if let Some(ci) = c.as_f64() {
                        stack.push((ci as usize, world_m));
                    }
                }
            }
        }
    }
    if mesh_instances.is_empty() {
        for midx in 0..meshes.len() {
            mesh_instances.push((midx, mat4_identity()));
        }
    }

    let mut all_verts: Vec<Vertex3D> = Vec::new();
    let mut all_idx: Vec<u32> = Vec::new();

    for (mesh_idx, world_m) in mesh_instances {
        let mesh = &meshes[mesh_idx];
        let prims = match mesh.get("primitives").and_then(|v| v.as_arr()) {
            Some(p) => p,
            None => continue,
        };
        for prim in prims {
            let attrs = match prim.get("attributes") {
                Some(a) => a,
                None => continue,
            };

            let pos_acc = attrs.get("POSITION").and_then(|v| v.as_f64()).unwrap_or(0.0) as usize;
            let pos_data = read_acc_data(pos_acc)?;

            let has_normal = attrs.get("NORMAL").is_some();
            let nrm_acc = attrs.get("NORMAL").and_then(|v| v.as_f64()).unwrap_or(0.0) as usize;
            let nrm_data = if has_normal { read_acc_data(nrm_acc)? } else { vec![] };

            let uv_acc_opt = attrs.get("TEXCOORD_0").or_else(|| attrs.get("TEXCOORD_1")).and_then(|v| v.as_f64());
            let has_uv = uv_acc_opt.is_some();
            let uv_data = if let Some(uv_acc) = uv_acc_opt { read_acc_data(uv_acc as usize)? } else { vec![] };

            let col_acc_opt = attrs.get("COLOR_0").and_then(|v| v.as_f64());
            let col_stride = col_acc_opt
                .and_then(|ci| accessors.get(ci as usize))
                .and_then(|a| a.get("type"))
                .and_then(|v| v.as_str())
                .map(|t| if t == "VEC4" { 4usize } else { 3usize })
                .unwrap_or(3);
            let col_comp = col_acc_opt
                .and_then(|ci| accessors.get(ci as usize))
                .and_then(|a| a.get("componentType"))
                .and_then(|v| v.as_f64())
                .unwrap_or(5126.0) as u32;
            let col_data = if let Some(ci) = col_acc_opt {
                read_acc_data(ci as usize).unwrap_or_default()
            } else {
                vec![]
            };

            let mat_opt = prim
                .get("material")
                .and_then(|m| m.as_f64())
                .and_then(|idx| materials.get(idx as usize));

            let has_base_tex = mat_opt
                .and_then(|mat| mat.get("pbrMetallicRoughness"))
                .and_then(|p| p.get("baseColorTexture"))
                .is_some();

            let mut base_color: [f32; 3] = mat_opt
                .and_then(|mat| mat.get("pbrMetallicRoughness"))
                .and_then(|p| p.get("baseColorFactor"))
                .and_then(|f| f.as_arr())
                .and_then(|arr| {
                    if arr.len() >= 3 {
                        Some([
                            arr[0].as_f64().unwrap_or(1.0) as f32,
                            arr[1].as_f64().unwrap_or(1.0) as f32,
                            arr[2].as_f64().unwrap_or(1.0) as f32,
                        ])
                    } else {
                        None
                    }
                })
                .unwrap_or(if has_base_tex { [1.0, 1.0, 1.0] } else { [0.72, 0.72, 0.72] });

            // Add emissive glow (headlights, neon signage, braziers)
            if let Some(em) = mat_opt.and_then(|m| m.get("emissiveFactor")).and_then(|v| v.as_arr()) {
                if em.len() >= 3 {
                    for c in 0..3 {
                        base_color[c] = (base_color[c] + (em[c].as_f64().unwrap_or(0.0) as f32) * 0.65).clamp(0.0, 1.0);
                    }
                }
            }

            let vert_base = all_verts.len() as u32;
            let nv = pos_data.len() / 3;
            let col_norm = match col_comp {
                5121 => 255.0f32,
                5123 => 65535.0f32,
                _ => 1.0f32,
            };
            for i in 0..nv {
                let p = xform_pos(world_m, [pos_data[i * 3], pos_data[i * 3 + 1], pos_data[i * 3 + 2]]);
                let has_n = has_normal && (i * 3 + 2) < nrm_data.len();
                let n = if has_n {
                    xform_nrm(world_m, [nrm_data[i * 3], nrm_data[i * 3 + 1], nrm_data[i * 3 + 2]])
                } else {
                    [0.0, 1.0, 0.0]
                };
                let u = if has_uv && uv_data.len() > i * 2 { uv_data[i * 2] } else { 0.0 };
                let v = if has_uv && uv_data.len() > i * 2 + 1 { uv_data[i * 2 + 1] } else { 0.0 };
                let mut vc = base_color;
                if col_data.len() >= (i + 1) * col_stride {
                    let vr = (col_data[i * col_stride] / col_norm).clamp(0.0, 1.0);
                    let vg = (col_data[i * col_stride + 1] / col_norm).clamp(0.0, 1.0);
                    let vb = (col_data[i * col_stride + 2] / col_norm).clamp(0.0, 1.0);
                    vc = [
                        (vc[0] * (0.45 + 0.55 * vr)).clamp(0.0, 1.0),
                        (vc[1] * (0.45 + 0.55 * vg)).clamp(0.0, 1.0),
                        (vc[2] * (0.45 + 0.55 * vb)).clamp(0.0, 1.0),
                    ];
                }
                all_verts.push(Vertex3D {
                    position: p,
                    normal: n,
                    color: vc,
                    uv2: [u, v],
                });
            }

            if let Some(id) = prim.get("indices") {
                let idx_acc = id.as_f64().unwrap_or(0.0) as usize;
                let idx_data = read_acc_data(idx_acc)?;
                for &vi in &idx_data {
                    all_idx.push(vert_base + vi as u32);
                }
            } else {
                for i in 0..nv as u32 {
                    all_idx.push(vert_base + i);
                }
            }
        }
    }

    // Extract first embedded `baseColorTexture` from glTF materials -> textures -> images -> bufferViews
    let mut base_color_tex: Option<DecodedTexture> = None;
    let textures_arr = doc.get("textures").and_then(|v| v.as_arr()).cloned().unwrap_or_default();
    let images_arr = doc.get("images").and_then(|v| v.as_arr()).cloned().unwrap_or_default();
    let mut img_idx_opt: Option<usize> = None;
    for mat in &materials {
        if let Some(ti) = mat
            .get("pbrMetallicRoughness")
            .and_then(|p| p.get("baseColorTexture"))
            .and_then(|t| t.get("index"))
            .and_then(|v| v.as_f64())
        {
            if let Some(tex_obj) = textures_arr.get(ti as usize) {
                let src_opt = tex_obj
                    .get("source")
                    .or_else(|| {
                        tex_obj
                            .get("extensions")
                            .and_then(|e| e.get("EXT_texture_webp"))
                            .and_then(|w| w.get("source"))
                    })
                    .and_then(|v| v.as_f64());
                if let Some(src) = src_opt {
                    img_idx_opt = Some(src as usize);
                    break;
                }
            }
        }
    }
    if img_idx_opt.is_none() && !images_arr.is_empty() {
        img_idx_opt = Some(0);
    }
    if let Some(ii) = img_idx_opt {
        if let Some(bv_idx) = images_arr
            .get(ii)
            .and_then(|im| im.get("bufferView"))
            .and_then(|v| v.as_f64())
        {
            if let Some(bv) = buffer_views.get(bv_idx as usize) {
                let off = bv.get("byteOffset").and_then(|v| v.as_f64()).unwrap_or(0.0) as usize;
                let len = bv.get("byteLength").and_then(|v| v.as_f64()).unwrap_or(0.0) as usize;
                if off + len <= bin_bytes.len() && len > 16 {
                    base_color_tex = decode_glb_image_rgba512(&bin_bytes[off..off + len]);
                }
            }
        }
    }

    Ok(TexturedGlbMesh {
        vertices: all_verts,
        indices: all_idx,
        base_color_tex,
    })
}
// SAFETY: repr(C) packed float arrays with zero padding bytes.
unsafe impl Zeroable for Vertex3D {}
unsafe impl Pod for Vertex3D {}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct GaussianSplat3D {
    pub center: [f32; 3],
    pub radius: f32,
    pub normal: [f32; 3],
    pub opacity: f32,
    pub color: [f32; 3],
    pub _pad: f32,
}
// SAFETY: repr(C) packed float arrays/scalars with zero uninitialized padding bytes.
unsafe impl Zeroable for GaussianSplat3D {}
unsafe impl Pod for GaussianSplat3D {}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
struct SplatVertex3D {
    position: [f32; 3],
    normal: [f32; 3],
    color: [f32; 3],
    uv_opacity: [f32; 3], // xy = local quad [-1, 1]^2, z = opacity
}
// SAFETY: repr(C) packed float arrays with zero padding bytes.
unsafe impl Zeroable for SplatVertex3D {}
unsafe impl Pod for SplatVertex3D {}

pub fn sort_splats_back_to_front(splats: &[GaussianSplat3D], cam_pos: [f32; 3]) -> Vec<GaussianSplat3D> {
    let mut out = splats.to_vec();
    out.sort_by(|a, b| {
        let da = (a.center[0] - cam_pos[0]).powi(2)
            + (a.center[1] - cam_pos[1]).powi(2)
            + (a.center[2] - cam_pos[2]).powi(2);
        let db = (b.center[0] - cam_pos[0]).powi(2)
            + (b.center[1] - cam_pos[1]).powi(2)
            + (b.center[2] - cam_pos[2]).powi(2);
        db.total_cmp(&da)
    });
    out
}

fn expand_splats_to_billboards(
    splats: &[GaussianSplat3D],
    cam_pos: [f32; 3],
) -> (Vec<SplatVertex3D>, Vec<u32>) {
    let sorted = sort_splats_back_to_front(splats, cam_pos);
    let mut verts = Vec::with_capacity(sorted.len() * 4);
    let mut indices = Vec::with_capacity(sorted.len() * 6);
    for s in &sorted {
        let r = s.radius.max(1e-4);
        let vx = cam_pos[0] - s.center[0];
        let vy = cam_pos[1] - s.center[1];
        let vz = cam_pos[2] - s.center[2];
        let vlen = (vx * vx + vy * vy + vz * vz).sqrt();
        let fwd = if vlen > 1e-5 { [vx / vlen, vy / vlen, vz / vlen] } else { [0.0, 0.0, 1.0] };
        let up_ref = if fwd[1].abs() > 0.95 { [1.0, 0.0, 0.0] } else { [0.0, 1.0, 0.0] };
        // right = normalize(cross(up_ref, fwd))
        let rx = up_ref[1] * fwd[2] - up_ref[2] * fwd[1];
        let ry = up_ref[2] * fwd[0] - up_ref[0] * fwd[2];
        let rz = up_ref[0] * fwd[1] - up_ref[1] * fwd[0];
        let rlen = (rx * rx + ry * ry + rz * rz).sqrt().max(1e-5);
        let right = [rx / rlen, ry / rlen, rz / rlen];
        // up = cross(fwd, right)
        let up = [
            fwd[1] * right[2] - fwd[2] * right[1],
            fwd[2] * right[0] - fwd[0] * right[2],
            fwd[0] * right[1] - fwd[1] * right[0],
        ];
        let nlen = (s.normal[0] * s.normal[0] + s.normal[1] * s.normal[1] + s.normal[2] * s.normal[2]).sqrt();
        let nrm = if nlen > 1e-5 {
            [s.normal[0] / nlen, s.normal[1] / nlen, s.normal[2] / nlen]
        } else {
            [0.0, 1.0, 0.0]
        };
        let op = s.opacity.clamp(0.0, 1.0);
        let base = verts.len() as u32;
        let corners: [(f32, f32); 4] = [(-1.0, -1.0), (1.0, -1.0), (1.0, 1.0), (-1.0, 1.0)];
        for (lx, ly) in corners {
            let pos = [
                s.center[0] + (right[0] * lx + up[0] * ly) * r,
                s.center[1] + (right[1] * lx + up[1] * ly) * r,
                s.center[2] + (right[2] * lx + up[2] * ly) * r,
            ];
            verts.push(SplatVertex3D {
                position: pos,
                normal: nrm,
                color: s.color,
                uv_opacity: [lx, ly, op],
            });
        }
        indices.extend_from_slice(&[base, base + 1, base + 2, base, base + 2, base + 3]);
    }
    (verts, indices)
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct FrameUniforms {
    pub view_proj: [[f32; 4]; 4],
    pub prev_view_proj: [[f32; 4]; 4],
    pub sun_dir_tod: [f32; 4], // xyz = sun dir, w = night_blend [0.0=day .. 1.0=yozakura]
    pub cam_pos_far: [f32; 4], // xyz = camera pos, w = far plane
}
// SAFETY: repr(C) packed float arrays with zero padding bytes.
unsafe impl Zeroable for FrameUniforms {}
unsafe impl Pod for FrameUniforms {}

/// Separate shadow-pass uniform (FrameUniforms ABI unchanged).
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct ShadowUniforms {
    pub light_view_proj: [[f32; 4]; 4],
    /// Live motion: [time_s, wind_amp, breath_amp, scar_active]
    pub anim_params: [f32; 4],
}
// SAFETY: repr(C) packed float arrays.
unsafe impl Zeroable for ShadowUniforms {}
unsafe impl Pod for ShadowUniforms {}

/// Orthographic light view-proj covering world bounds [-28..28, -28..28, -20..70]
/// for a directional light whose direction *to* the sun is `sun_dir`.
/// `fwd` points FROM the sun TOWARD the scene (`-normalize(sun_dir)`), placing `eye` above the scene looking down.
pub fn compute_shadow_light_view_proj(sun_dir: [f32; 3]) -> [[f32; 4]; 4] {
    let len = (sun_dir[0] * sun_dir[0] + sun_dir[1] * sun_dir[1] + sun_dir[2] * sun_dir[2]).sqrt();
    let fwd = if len > 1e-6 {
        [-sun_dir[0] / len, -sun_dir[1] / len, -sun_dir[2] / len]
    } else {
        [0.0, -1.0, 0.0]
    };
    let up_hint = if fwd[1].abs() > 0.9 { [1.0, 0.0, 0.0] } else { [0.0, 1.0, 0.0] };
    let mut right = [
        fwd[1] * up_hint[2] - fwd[2] * up_hint[1],
        fwd[2] * up_hint[0] - fwd[0] * up_hint[2],
        fwd[0] * up_hint[1] - fwd[1] * up_hint[0],
    ];
    let rl = (right[0] * right[0] + right[1] * right[1] + right[2] * right[2]).sqrt().max(1e-6);
    right = [right[0] / rl, right[1] / rl, right[2] / rl];
    let up = [
        right[1] * fwd[2] - right[2] * fwd[1],
        right[2] * fwd[0] - right[0] * fwd[2],
        right[0] * fwd[1] - right[1] * fwd[0],
    ];
    // Light eye far enough that the whole box is in front of it.
    let eye = [-fwd[0] * 200.0, -fwd[1] * 200.0, -fwd[2] * 200.0];
    let mut mins = [f32::MAX; 3];
    let mut maxs = [f32::MIN; 3];
    for &x in &[-28.0f32, 28.0] {
        for &y in &[-28.0f32, 28.0] {
            for &z in &[-20.0f32, 70.0] {
                let p = [x, y, z];
                let d = [p[0] - eye[0], p[1] - eye[1], p[2] - eye[2]];
                let v = [
                    d[0] * right[0] + d[1] * right[1] + d[2] * right[2],
                    d[0] * up[0] + d[1] * up[1] + d[2] * up[2],
                    d[0] * fwd[0] + d[1] * fwd[1] + d[2] * fwd[2],
                ];
                for i in 0..3 { mins[i] = mins[i].min(v[i]); maxs[i] = maxs[i].max(v[i]); }
            }
        }
    }
    // Column-major 4x4 orthographic matrix for WGSL mat4x4<f32> (m[col][row]):
    // Maps x,y to [-1,1] and z to [0,1] (wgpu NDC depth convention).
    let mut m = [[0.0f32; 4]; 4];
    for (row, basis) in [(0usize, right), (1, up), (2, fwd)] {
        let (lo, hi) = (mins[row], maxs[row].max(mins[row] + 1e-4));
        let (scale, shift) = if row == 2 {
            let s = 1.0 / (hi - lo);
            (s, -lo * s)
        } else {
            let s = 2.0 / (hi - lo);
            (s, -(lo + hi) * s * 0.5)
        };
        for c in 0..3 {
            m[c][row] = basis[c] * scale;
        }
        m[3][row] = -(eye[0] * basis[0] + eye[1] * basis[1] + eye[2] * basis[2]) * scale + shift;
    }
    m[3][3] = 1.0;
    m
}

const SHADOW_PASS_WGSL: &str = r#"
struct ShadowUniforms { light_view_proj: mat4x4<f32>, anim_params: vec4<f32>, };
@group(0) @binding(0) var<uniform> shadow_u: ShadowUniforms;
struct VsIn { @location(0) pos: vec3<f32>, @location(1) nrm: vec3<f32>, @location(2) col: vec3<f32>, @location(3) uv2: vec2<f32>, };
@vertex
fn vs_main(v: VsIn) -> @builtin(position) vec4<f32> {
    var pos = v.pos;
    let t = shadow_u.anim_params.x;
    let wind_amp = shadow_u.anim_params.y;
    let breath_amp = shadow_u.anim_params.z;
    let scar_active = shadow_u.anim_params.w;
    if pos.y > 2.0 && (v.col.g > v.col.r * 1.05 || (v.col.r > 0.55 && v.col.b > 0.25 && pos.y > 2.4)) {
        let hw = clamp((pos.y - 2.0) / 4.5, 0.0, 1.0);
        pos.x = pos.x + sin(t * 1.85 + pos.x * 0.45 + pos.z * 0.35) * wind_amp * hw;
        pos.z = pos.z + cos(t * 1.45 + pos.z * 0.50) * (wind_amp * 0.65) * hw;
    } else if pos.y > 0.35 && pos.y < 2.25 && abs(pos.x) < 16.0 && abs(pos.z) < 16.0 && (v.col.r > 0.55 || v.col.b > 0.55) {
        pos.y = pos.y + sin(t * 2.4 + pos.x * 1.3) * breath_amp * clamp(pos.y / 1.6, 0.0, 1.0);
        if scar_active > 0.5 && v.col.r > 0.3 && v.col.g < 0.45 && v.col.b < 0.45 {
            pos.y = pos.y + sin(t * 4.2) * 0.035;
        }
    }
    return shadow_u.light_view_proj * vec4<f32>(pos, 1.0);
}
"#;

pub struct GBufferFrame {
    pub width: u32,
    pub height: u32,
    pub albedo_rgba: Vec<u8>,
    pub normal_rgba: Vec<u8>,
    pub depth_motion_rgba: Vec<u8>,
    pub material_id_rgba: Vec<u8>,
}

const GBUFFER_WGSL: &str = r#"
struct Uniforms {
    view_proj: mat4x4<f32>,
    prev_view_proj: mat4x4<f32>,
    sun_dir_tod: vec4<f32>,
    cam_pos_far: vec4<f32>,
};

@group(0) @binding(0)
var<uniform> u: Uniforms;

struct VsIn {
    @location(0) pos: vec3<f32>,
    @location(1) nrm: vec3<f32>,
    @location(2) col: vec3<f32>,
    @location(3) uv2: vec2<f32>,
};

struct VsOut {
    @builtin(position) clip_pos: vec4<f32>,
    @location(0) world_pos: vec3<f32>,
    @location(1) world_nrm: vec3<f32>,
    @location(2) base_col: vec3<f32>,
    @location(3) cur_clip: vec4<f32>,
    @location(4) prev_clip: vec4<f32>,
};

@vertex
fn vs_main(v: VsIn) -> VsOut {
    var out: VsOut;
    let wp = vec4<f32>(v.pos, 1.0);
    let cp = u.view_proj * wp;
    let pp = u.prev_view_proj * wp;
    out.clip_pos = cp;
    out.world_pos = v.pos;
    out.world_nrm = normalize(v.nrm);
    out.base_col = v.col;
    out.cur_clip = cp;
    out.prev_clip = pp;
    return out;
}

struct FsOut {
    @location(0) albedo_lit: vec4<f32>,
    @location(1) world_normal: vec4<f32>,
    @location(2) depth_motion: vec4<f32>,
    @location(3) material_id: vec4<f32>,
};

@fragment
fn fs_main(in: VsOut) -> FsOut {
    var out: FsOut;
    let n = normalize(in.world_nrm);
    let sun = normalize(u.sun_dir_tod.xyz);
    let night = clamp(u.sun_dir_tod.w, 0.0, 1.0);

    // Dual-basis analytical Golden Hour <-> Yozakura Night GI shading
    let ndotl = max(dot(n, sun), 0.0);
    let hemi = clamp(n.y * 0.5 + 0.5, 0.12, 1.0);
    let day_light = vec3<f32>(0.34, 0.42, 0.56) * hemi + vec3<f32>(1.08, 0.86, 0.58) * ndotl * 0.92;
    let night_light = vec3<f32>(0.09, 0.07, 0.22) * hemi + vec3<f32>(0.42, 0.34, 0.72) * ndotl * 0.45;
    let gi = mix(day_light, night_light, night);
    let lit = clamp(in.base_col * gi, vec3<f32>(0.0), vec3<f32>(1.0));

    // Normalized linear distance to camera + 2D screen-space motion vector (packed in RG)
    let dist = length(in.world_pos - u.cam_pos_far.xyz);
    let lin_depth = clamp(dist / max(u.cam_pos_far.w, 1.0), 0.0, 1.0);
    let cur_ndc = in.cur_clip.xy / max(abs(in.cur_clip.w), 1e-4);
    let prev_ndc = in.prev_clip.xy / max(abs(in.prev_clip.w), 1e-4);
    let mv = clamp((cur_ndc - prev_ndc) * 0.5 + vec2<f32>(0.5, 0.5), vec2<f32>(0.0), vec2<f32>(1.0));

    out.albedo_lit = vec4<f32>(lit, 1.0);
    out.world_normal = vec4<f32>(n * 0.5 + vec3<f32>(0.5), 1.0);
    out.depth_motion = vec4<f32>(lin_depth, mv.x, mv.y, 1.0);

    // Semantic surface class id (Neural Sensory Engine): sky = black clear;
    // otherwise classified from base color and upward-facing normal
    let is_up = n.y > 0.15;
    let id_sky = vec4<f32>(0.0, 0.0, 0.0, 1.0);
    let id_stone = vec4<f32>(0.65, 0.65, 0.65, 1.0);
    let id_water = vec4<f32>(0.10, 0.45, 0.95, 1.0);
    let id_grass = vec4<f32>(0.15, 0.85, 0.20, 1.0);
    let id_wood = vec4<f32>(0.90, 0.25, 0.15, 1.0);
    let id_signage = vec4<f32>(0.98, 0.85, 0.12, 1.0);
    let id_mirror_water = vec4<f32>(0.05, 0.72, 0.98, 1.0);
    let id_glass = vec4<f32>(0.65, 0.95, 0.98, 1.0);
    let base = in.base_col;
    let is_water = base.b > base.r * 1.25 && base.b > base.g * 1.05;
    let is_mirror_water = base.b > 0.85 && base.g > 0.65 && base.r < 0.25;
    let is_glass = base.b > 0.85 && base.g > 0.85 && base.r > 0.55;
    let is_grass = base.g > base.r * 1.15 && base.g > base.b * 1.05;
    let is_wood = base.r > base.g * 1.35 && base.r > base.b * 1.35;
    let is_signage = base.r > 0.90 && base.g > 0.78 && base.b < 0.25;
    var id: vec4<f32> = id_stone;
    if is_wood { id = id_wood; }
    else if is_grass { id = id_grass; }
    else if is_mirror_water { id = id_mirror_water; }
    else if is_water { id = id_water; }
    // Priority: signage > glass (any orientation) > up-facing id (mirror_water before water).
    out.material_id = select(select(select(id_sky, id, is_up), id_glass, is_glass), id_signage, is_signage);
    return out;
}
"#;

const SPLAT_GBUFFER_WGSL: &str = r#"
struct Uniforms {
    view_proj: mat4x4<f32>,
    prev_view_proj: mat4x4<f32>,
    sun_dir_tod: vec4<f32>,
    cam_pos_far: vec4<f32>,
};

@group(0) @binding(0)
var<uniform> u: Uniforms;

struct VsIn {
    @location(0) pos: vec3<f32>,
    @location(1) nrm: vec3<f32>,
    @location(2) col: vec3<f32>,
    @location(3) uv_opacity: vec3<f32>,
};

struct VsOut {
    @builtin(position) clip_pos: vec4<f32>,
    @location(0) world_pos: vec3<f32>,
    @location(1) world_nrm: vec3<f32>,
    @location(2) base_col: vec3<f32>,
    @location(3) cur_clip: vec4<f32>,
    @location(4) prev_clip: vec4<f32>,
    @location(5) uv_opacity: vec3<f32>,
};

@vertex
fn vs_main(v: VsIn) -> VsOut {
    var out: VsOut;
    let wp = vec4<f32>(v.pos, 1.0);
    let cp = u.view_proj * wp;
    let pp = u.prev_view_proj * wp;
    out.clip_pos = cp;
    out.world_pos = v.pos;
    out.world_nrm = normalize(v.nrm);
    out.base_col = v.col;
    out.cur_clip = cp;
    out.prev_clip = pp;
    out.uv_opacity = v.uv_opacity;
    return out;
}

struct FsOut {
    @location(0) albedo_lit: vec4<f32>,
    @location(1) world_normal: vec4<f32>,
    @location(2) depth_motion: vec4<f32>,
    @location(3) material_id: vec4<f32>,
};

@fragment
fn fs_main(in: VsOut) -> FsOut {
    let uv = in.uv_opacity.xy;
    let opacity = clamp(in.uv_opacity.z, 0.0, 1.0);
    let g = exp(-2.5 * dot(uv, uv)) * opacity;
    if g < 0.08 {
        discard;
    }

    var out: FsOut;
    let n = normalize(in.world_nrm);
    let sun = normalize(u.sun_dir_tod.xyz);
    let night = clamp(u.sun_dir_tod.w, 0.0, 1.0);

    // Dual-basis Day/Night dynamic relighting for 3DGS / 2DGS vista Gaussians
    let ndotl = max(dot(n, sun), 0.0);
    let hemi = clamp(n.y * 0.5 + 0.5, 0.14, 1.0);
    let day_light = vec3<f32>(0.34, 0.42, 0.56) * hemi + vec3<f32>(1.08, 0.86, 0.58) * ndotl * 0.92;
    let night_light = vec3<f32>(0.09, 0.07, 0.22) * hemi + vec3<f32>(0.42, 0.34, 0.72) * ndotl * 0.45;
    let gi = mix(day_light, night_light, night);
    let lit = clamp(in.base_col * gi * (0.78 + 0.22 * g), vec3<f32>(0.0), vec3<f32>(1.0));

    let dist = length(in.world_pos - u.cam_pos_far.xyz);
    let lin_depth = clamp(dist / max(u.cam_pos_far.w, 1.0), 0.0, 1.0);
    let cur_ndc = in.cur_clip.xy / max(abs(in.cur_clip.w), 1e-4);
    let prev_ndc = in.prev_clip.xy / max(abs(in.prev_clip.w), 1e-4);
    let mv = clamp((cur_ndc - prev_ndc) * 0.5 + vec2<f32>(0.5, 0.5), vec2<f32>(0.0), vec2<f32>(1.0));

    out.albedo_lit = vec4<f32>(lit, 1.0);
    out.world_normal = vec4<f32>(n * 0.5 + vec3<f32>(0.5), 1.0);
    out.depth_motion = vec4<f32>(lin_depth, mv.x, mv.y, 1.0);
    // Dedicated violet semantic class: `3dgs_vista`
    out.material_id = vec4<f32>(0.55, 0.20, 0.90, 1.0);
    return out;
}
"#;

const COMPUTE_OPTICS_WGSL: &str = r#"
struct OpticsParams {
    width: u32,
    height: u32,
    crt_scanlines: u32,
    _pad: u32,
};

@group(0) @binding(0) var<uniform> params: OpticsParams;
@group(0) @binding(1) var<storage, read> sensory_in: array<u32>;
@group(0) @binding(2) var<storage, read> raw_in: array<u32>;
@group(0) @binding(3) var<storage, read> mat_in: array<u32>;
@group(0) @binding(4) var<storage, read_write> out_rgba: array<u32>;

fn unpack_u8x4(v: u32) -> vec4<f32> {
    return vec4<f32>(
        f32(v & 255u),
        f32((v >> 8u) & 255u),
        f32((v >> 16u) & 255u),
        f32((v >> 24u) & 255u),
    );
}

fn pack_u8x4(c: vec4<f32>) -> u32 {
    let r = u32(clamp(round(c.x), 0.0, 255.0));
    let g = u32(clamp(round(c.y), 0.0, 255.0));
    let b = u32(clamp(round(c.z), 0.0, 255.0));
    let a = u32(clamp(round(c.w), 0.0, 255.0));
    return r | (g << 8u) | (b << 16u) | (a << 24u);
}

fn aces_filmic(x: vec3<f32>) -> vec3<f32> {
    return clamp((x * (2.51 * x + vec3<f32>(0.03))) / (x * (2.43 * x + vec3<f32>(0.59)) + vec3<f32>(0.14)), vec3<f32>(0.0), vec3<f32>(1.0));
}

@compute @workgroup_size(8, 8, 1)
fn cs_optics(@builtin(global_invocation_id) gid: vec3<u32>) {
    if gid.x >= params.width || gid.y >= params.height {
        return;
    }
    let idx = gid.y * params.width + gid.x;
    let s = unpack_u8x4(sensory_in[idx]);
    let r = unpack_u8x4(raw_in[idx]);
    let m = unpack_u8x4(mat_in[idx]);

    var rgb = s.xyz / 255.0;
    let raw_rgb = r.xyz / 255.0;
    let is_glass = m.x >= 140.0 && m.y >= 215.0 && m.z >= 220.0;
    let is_mirror = m.x <= 45.0 && m.y >= 160.0 && m.z >= 220.0;
    if is_glass {
        rgb = mix(rgb, raw_rgb, 0.50);
    } else if is_mirror {
        rgb = mix(rgb, raw_rgb, 0.38);
    }
    var mapped = aces_filmic(rgb * 1.08);
    if params.crt_scanlines != 0u && ((gid.y & 1u) == 1u) {
        mapped = mapped * 0.82;
    }
    out_rgba[idx] = pack_u8x4(vec4<f32>(mapped * 255.0, s.w));
}
"#;

#[repr(C)]
#[derive(Clone, Copy, Debug)]
struct OpticsParamsUniform {
    width: u32,
    height: u32,
    crt_scanlines: u32,
    _pad: u32,
}
// SAFETY: repr(C) packed u32 scalars with zero padding bytes.
unsafe impl Zeroable for OpticsParamsUniform {}
unsafe impl Pod for OpticsParamsUniform {}

/// Retained GPU-resident triangle mesh uploaded once to Blackwell VRAM.
pub struct GpuMeshHandle {
    vbuf: wgpu::Buffer,
    ibuf: wgpu::Buffer,
    index_count: u32,
}

/// Reusable offscreen G-Buffer MRT textures, uniform buffer, and readback staging buffers.
pub struct FrameSurfacePool {
    width: u32,
    height: u32,
    padded_bpr: u32,
    tex_alb: wgpu::Texture,
    tex_nrm: wgpu::Texture,
    tex_dep: wgpu::Texture,
    tex_mat: wgpu::Texture,
    v_alb: wgpu::TextureView,
    v_nrm: wgpu::TextureView,
    v_dep: wgpu::TextureView,
    v_mat: wgpu::TextureView,
    v_z: wgpu::TextureView,
    ubuf: wgpu::Buffer,
    bg: wgpu::BindGroup,
    rb_alb: wgpu::Buffer,
    rb_nrm: wgpu::Buffer,
    rb_dep: wgpu::Buffer,
    rb_mat: wgpu::Buffer,
    b_packed_out: wgpu::Buffer,
    rb_packed: wgpu::Buffer,
    b_sky_ubuf: wgpu::Buffer,
    b_sao_buf: wgpu::Buffer,
    sao_cap_bytes: usize,
}

/// Per-instance GPU transform & tint (`VertexStepMode::Instance`) for 1-draw-call world instancing.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct InstanceTransform3D {
    pub offset_scale: [f32; 4], // xyz = world translation, w = uniform scale
    pub color_tint: [f32; 4],   // rgb = albedo tint, w = bounding sphere radius for frustum culling
}
// SAFETY: repr(C) packed float arrays with zero padding bytes.
unsafe impl Zeroable for InstanceTransform3D {}
unsafe impl Pod for InstanceTransform3D {}

/// Fast distance/frustum cull keeping only instances within `max_dist + bounding_radius` of `cam_pos`.
pub fn cull_instances_frustum(
    instances: &[InstanceTransform3D],
    cam_pos: [f32; 3],
    max_dist: f32,
) -> Vec<InstanceTransform3D> {
    let md = max_dist.max(0.0);
    instances
        .iter()
        .copied()
        .filter(|inst| {
            let dx = inst.offset_scale[0] - cam_pos[0];
            let dy = inst.offset_scale[1] - cam_pos[1];
            let dz = inst.offset_scale[2] - cam_pos[2];
            let dist = (dx * dx + dy * dy + dz * dz).sqrt();
            dist <= md + inst.color_tint[3].max(0.0)
        })
        .collect()
}

const INSTANCED_GBUFFER_WGSL: &str = r#"
struct Uniforms {
    view_proj: mat4x4<f32>,
    prev_view_proj: mat4x4<f32>,
    sun_dir_tod: vec4<f32>,
    cam_pos_far: vec4<f32>,
};

@group(0) @binding(0)
var<uniform> u: Uniforms;

struct VsIn {
    @location(0) pos: vec3<f32>,
    @location(1) nrm: vec3<f32>,
    @location(2) col: vec3<f32>,
    @location(3) uv2: vec2<f32>,
    @location(4) inst_offset_scale: vec4<f32>,
    @location(5) inst_color_tint: vec4<f32>,
};

struct VsOut {
    @builtin(position) clip_pos: vec4<f32>,
    @location(0) world_pos: vec3<f32>,
    @location(1) world_nrm: vec3<f32>,
    @location(2) base_col: vec3<f32>,
    @location(3) cur_clip: vec4<f32>,
    @location(4) prev_clip: vec4<f32>,
};

@vertex
fn vs_main(v: VsIn) -> VsOut {
    var out: VsOut;
    let wpos = v.pos * v.inst_offset_scale.w + v.inst_offset_scale.xyz;
    let wp = vec4<f32>(wpos, 1.0);
    let cp = u.view_proj * wp;
    let pp = u.prev_view_proj * wp;
    out.clip_pos = cp;
    out.world_pos = wpos;
    out.world_nrm = normalize(v.nrm);
    out.base_col = clamp(v.col * v.inst_color_tint.rgb, vec3<f32>(0.0), vec3<f32>(1.0));
    out.cur_clip = cp;
    out.prev_clip = pp;
    return out;
}

struct FsOut {
    @location(0) albedo_lit: vec4<f32>,
    @location(1) world_normal: vec4<f32>,
    @location(2) depth_motion: vec4<f32>,
    @location(3) material_id: vec4<f32>,
};

@fragment
fn fs_main(in: VsOut) -> FsOut {
    var out: FsOut;
    let n = normalize(in.world_nrm);
    let sun = normalize(u.sun_dir_tod.xyz);
    let night = clamp(u.sun_dir_tod.w, 0.0, 1.0);
    let ndotl = max(dot(n, sun), 0.0);
    let hemi = clamp(n.y * 0.5 + 0.5, 0.12, 1.0);
    let day_light = vec3<f32>(0.34, 0.42, 0.56) * hemi + vec3<f32>(1.08, 0.86, 0.58) * ndotl * 0.92;
    let night_light = vec3<f32>(0.09, 0.07, 0.22) * hemi + vec3<f32>(0.42, 0.34, 0.72) * ndotl * 0.45;
    let gi = mix(day_light, night_light, night);
    let lit = clamp(in.base_col * gi, vec3<f32>(0.0), vec3<f32>(1.0));

    let dist = length(in.world_pos - u.cam_pos_far.xyz);
    let lin_depth = clamp(dist / max(u.cam_pos_far.w, 1.0), 0.0, 1.0);
    let cur_ndc = in.cur_clip.xy / max(abs(in.cur_clip.w), 1e-4);
    let prev_ndc = in.prev_clip.xy / max(abs(in.prev_clip.w), 1e-4);
    let mv = clamp((cur_ndc - prev_ndc) * 0.5 + vec2<f32>(0.5, 0.5), vec2<f32>(0.0), vec2<f32>(1.0));

    out.albedo_lit = vec4<f32>(lit, 1.0);
    out.world_normal = vec4<f32>(n * 0.5 + vec3<f32>(0.5), 1.0);
    out.depth_motion = vec4<f32>(lin_depth, mv.x, mv.y, 1.0);

    let is_up = n.y > 0.15;
    let id_sky = vec4<f32>(0.0, 0.0, 0.0, 1.0);
    let id_stone = vec4<f32>(0.65, 0.65, 0.65, 1.0);
    let id_water = vec4<f32>(0.10, 0.45, 0.95, 1.0);
    let id_mirror_water = vec4<f32>(0.05, 0.72, 0.98, 1.0);
    let id_glass = vec4<f32>(0.65, 0.95, 0.98, 1.0);
    let id_grass = vec4<f32>(0.15, 0.85, 0.20, 1.0);
    let id_wood = vec4<f32>(0.90, 0.25, 0.15, 1.0);
    let id_signage = vec4<f32>(0.98, 0.85, 0.12, 1.0);
    let base = in.base_col;
    let is_signage = base.r > 0.90 && base.g > 0.78 && base.b < 0.25;
    let is_glass = base.b > 0.85 && base.g > 0.85 && base.r > 0.55;
    let is_mirror_water = base.b > 0.85 && base.g > 0.65 && base.r < 0.25;
    let is_water = base.b > base.r * 1.25 && base.b > base.g * 1.05;
    let is_grass = base.g > base.r * 1.15 && base.g > base.b * 1.05;
    let is_wood = base.r > base.g * 1.35 && base.r > base.b * 1.35;
    var id: vec4<f32> = id_stone;
    if is_wood { id = id_wood; }
    else if is_grass { id = id_grass; }
    else if is_mirror_water { id = id_mirror_water; }
    else if is_water { id = id_water; }
    out.material_id = select(select(select(id_sky, id, is_up), id_glass, is_glass), id_signage, is_signage);
    return out;
}
"#;

const RETAINED_PBR_GBUFFER_WGSL: &str = r#"
struct Uniforms {
    view_proj: mat4x4<f32>,
    prev_view_proj: mat4x4<f32>,
    sun_dir_tod: vec4<f32>,
    cam_pos_far: vec4<f32>,
};

@group(0) @binding(0)
var<uniform> u: Uniforms;
@group(0) @binding(1)
var albedo_atlas: texture_2d<f32>;
@group(0) @binding(2)
var atlas_sampler: sampler;
struct ShadowUniforms { light_view_proj: mat4x4<f32>, anim_params: vec4<f32> };
@group(0) @binding(3)
var<uniform> shadow_u: ShadowUniforms;
@group(0) @binding(4)
var shadow_map: texture_depth_2d;
@group(0) @binding(5)
var shadow_sampler: sampler_comparison;

struct VsIn {
    @location(0) pos: vec3<f32>,
    @location(1) nrm: vec3<f32>,
    @location(2) col: vec3<f32>,
    @location(3) uv2: vec2<f32>,
};

struct VsOut {
    @builtin(position) clip_pos: vec4<f32>,
    @location(0) world_pos: vec3<f32>,
    @location(1) world_nrm: vec3<f32>,
    @location(2) base_col: vec3<f32>,
    @location(3) cur_clip: vec4<f32>,
    @location(4) prev_clip: vec4<f32>,
    @location(5) uv: vec2<f32>,
    @location(6) light_clip: vec4<f32>,
};

@vertex
fn vs_main(v: VsIn) -> VsOut {
    var out: VsOut;
    var pos = v.pos;
    let t = shadow_u.anim_params.x;
    let wind_amp = shadow_u.anim_params.y;
    let breath_amp = shadow_u.anim_params.z;
    let scar_active = shadow_u.anim_params.w;
    if pos.y > 2.0 && (v.col.g > v.col.r * 1.05 || (v.col.r > 0.55 && v.col.b > 0.25 && pos.y > 2.4)) {
        let hw = clamp((pos.y - 2.0) / 4.5, 0.0, 1.0);
        pos.x = pos.x + sin(t * 1.85 + pos.x * 0.45 + pos.z * 0.35) * wind_amp * hw;
        pos.z = pos.z + cos(t * 1.45 + pos.z * 0.50) * (wind_amp * 0.65) * hw;
    } else if pos.y > 0.35 && pos.y < 2.25 && abs(pos.x) < 16.0 && abs(pos.z) < 16.0 && (v.col.r > 0.55 || v.col.b > 0.55) {
        pos.y = pos.y + sin(t * 2.4 + pos.x * 1.3) * breath_amp * clamp(pos.y / 1.6, 0.0, 1.0);
        if scar_active > 0.5 && v.col.r > 0.3 && v.col.g < 0.45 && v.col.b < 0.45 {
            pos.y = pos.y + sin(t * 4.2) * 0.035;
        }
    }
    let wp = vec4<f32>(pos, 1.0);
    let cp = u.view_proj * wp;
    let pp = u.prev_view_proj * wp;
    out.clip_pos = cp;
    out.world_pos = pos;
    out.world_nrm = normalize(v.nrm);
    out.base_col = v.col;
    out.cur_clip = cp;
    out.prev_clip = pp;
    out.uv = v.uv2;
    out.light_clip = shadow_u.light_view_proj * wp;
    return out;
}

struct FsOut {
    @location(0) albedo_lit: vec4<f32>,
    @location(1) world_normal: vec4<f32>,
    @location(2) depth_motion: vec4<f32>,
    @location(3) material_id: vec4<f32>,
};

fn pcf_shadow(light_clip: vec4<f32>, bias: f32) -> f32 {
    let ndc = light_clip.xy / max(abs(light_clip.w), 1e-4);
    let uv = ndc * vec2<f32>(0.5, -0.5) + vec2<f32>(0.5);
    let depth = light_clip.z / max(abs(light_clip.w), 1e-4);
    let texel = 1.0 / 1024.0;
    let in_bounds = uv.x >= 0.01 && uv.x <= 0.99 && uv.y >= 0.01 && uv.y <= 0.99 && depth > 0.001 && depth < 0.999;
    let clamped_uv = clamp(uv, vec2<f32>(0.002), vec2<f32>(0.998));
    let cmp_d = clamp(depth - bias, 0.0, 1.0);
    var acc: f32 = 0.0;
    for (var dx: i32 = -1; dx <= 1; dx = dx + 1) {
        for (var dy: i32 = -1; dy <= 1; dy = dy + 1) {
            acc = acc + textureSampleCompare(shadow_map, shadow_sampler, clamped_uv + vec2<f32>(f32(dx), f32(dy)) * texel, cmp_d);
        }
    }
    return select(1.0, acc / 9.0, in_bounds);
}

fn hash21(p: vec2<f32>) -> f32 {
    let q = fract(p * vec2<f32>(123.34, 456.21));
    let r = q + dot(q, q + 45.32);
    return fract(r.x * r.y);
}

fn value_noise(p: vec2<f32>) -> f32 {
    let i = floor(p);
    let f = fract(p);
    let u2 = f * f * (3.0 - 2.0 * f);
    let a = hash21(i);
    let b = hash21(i + vec2<f32>(1.0, 0.0));
    let c = hash21(i + vec2<f32>(0.0, 1.0));
    let d = hash21(i + vec2<f32>(1.0, 1.0));
    return mix(mix(a, b, u2.x), mix(c, d, u2.x), u2.y);
}

fn aces_filmic(x: vec3<f32>) -> vec3<f32> {
    let v = max(x, vec3<f32>(0.0));
    return clamp((v * (2.51 * v + 0.03)) / (v * (2.43 * v + 0.59) + 0.14), vec3<f32>(0.0), vec3<f32>(1.0));
}

@fragment
fn fs_main(in: VsOut) -> FsOut {
    var out: FsOut;
    var n = normalize(in.world_nrm);
    let tex_rgb = textureSample(albedo_atlas, atlas_sampler, in.uv).rgb;
    let is_textured_tile = (in.uv.x >= 0.25) || (in.uv.y >= 0.25);

    let base_raw = in.base_col;
    let is_signage = base_raw.r > 0.90 && base_raw.g > 0.78 && base_raw.b < 0.25;
    let is_glass = base_raw.b > 0.85 && base_raw.g > 0.85 && base_raw.r > 0.55;
    let is_mirror_water = base_raw.b > 0.85 && base_raw.g > 0.65 && base_raw.r < 0.25;
    let is_water = base_raw.b > base_raw.r * 1.25 && base_raw.b > base_raw.g * 1.05;
    let is_grass = base_raw.g > base_raw.r * 1.15 && base_raw.g > base_raw.b * 1.05;
    let is_wood = base_raw.r > base_raw.g * 1.35 && base_raw.r > base_raw.b * 1.35;

    var albedo = clamp(base_raw * tex_rgb, vec3<f32>(0.0), vec3<f32>(1.0));

    // World-space triplanar procedural PBR micro-detail & bump for untextured architectural/ground surfaces
    if !is_textured_tile && !is_signage && !is_water && !is_mirror_water {
        let wp = in.world_pos;
        let tri_xz = value_noise(wp.xz * 3.8) * 0.65 + value_noise(wp.xz * 14.5) * 0.35;
        let tri_xy = value_noise(wp.xy * 4.5) * 0.65 + value_noise(wp.xy * 16.0) * 0.35;
        let tri_zy = value_noise(wp.zy * 4.5) * 0.65 + value_noise(wp.zy * 16.0) * 0.35;
        let w = abs(n);
        let wsum = max(w.x + w.y + w.z, 1e-4);
        let micro = (tri_zy * w.x + tri_xz * w.y + tri_xy * w.z) / wsum;
        let detail_amp = select(0.24, 0.34, is_grass || is_wood);
        albedo = clamp(albedo * (1.0 - detail_amp * 0.5 + detail_amp * micro), vec3<f32>(0.0), vec3<f32>(1.0));
        // Multi-scale ground cobblestone/flagstone joints + weathered stone/asphalt grain + moss/grass richness
        if n.y > 0.85 && wp.y < 0.35 {
            let tile_uv = fract(wp.xz * 1.15);
            let gx = smoothstep(0.0, 0.055, tile_uv.x) * smoothstep(0.0, 0.055, 1.0 - tile_uv.x);
            let gz = smoothstep(0.0, 0.055, tile_uv.y) * smoothstep(0.0, 0.055, 1.0 - tile_uv.y);
            let mortar = gx * gz;
            let macro_patch = value_noise(wp.xz * 0.32);
            let cell_tint = hash21(floor(wp.xz * 1.15));
            let is_dark_asphalt = (base_raw.r + base_raw.g + base_raw.b) < 0.72;
            if is_grass {
                let blade = value_noise(wp.xz * 9.5) * 0.6 + value_noise(wp.xz * 26.0) * 0.4;
                albedo = clamp(albedo * (0.80 + 0.36 * blade) * (0.88 + 0.24 * macro_patch), vec3<f32>(0.0), vec3<f32>(1.0));
            } else if is_dark_asphalt {
                let grain = value_noise(wp.xz * 22.0) * 0.55 + value_noise(wp.xz * 7.5) * 0.45;
                albedo = clamp(albedo * (0.82 + 0.34 * grain) * (0.90 + 0.20 * macro_patch), vec3<f32>(0.0), vec3<f32>(1.0));
            } else {
                // Cobblestone / travertine / courtyard flagstone joints
                let joint_shade = mix(0.68, 1.0, mortar);
                albedo = clamp(albedo * joint_shade * (0.90 + 0.18 * cell_tint) * (0.90 + 0.20 * macro_patch), vec3<f32>(0.0), vec3<f32>(1.0));
            }
        }
        // Subtle cobblestone / ashlar mortar or asphalt grain normal perturbation
        let bump_x = (value_noise((wp.xz + vec2<f32>(0.07, 0.0)) * 6.0) - micro) * 0.32;
        let bump_z = (value_noise((wp.xz + vec2<f32>(0.0, 0.07)) * 6.0) - micro) * 0.32;
        n = normalize(n + vec3<f32>(bump_x, 0.0, bump_z));
    }
    // Gentle ground-contact AO darkening on prop/hero bases (y in [0.0, 0.40])
    let base_ao = select(1.0, 0.78 + 0.22 * smoothstep(0.0, 0.42, in.world_pos.y), !is_signage && !is_water && !is_mirror_water && n.y < 0.85);
    albedo = albedo * base_ao;

    let sun = normalize(u.sun_dir_tod.xyz);
    let view_dir = normalize(u.cam_pos_far.xyz - in.world_pos);
    let half_vec = normalize(sun + view_dir);
    let night = clamp(u.sun_dir_tod.w, 0.0, 1.0);
    let ndotl = max(dot(n, sun), 0.0);
    let ndoth = max(dot(n, half_vec), 0.0);
    let ndotv = max(dot(n, view_dir), 0.0);
    let hemi = clamp(n.y * 0.5 + 0.5, 0.14, 1.0);

    // PBR roughness & GGX-style specular + Fresnel sky-bounce rim
    let roughness = select(select(0.55, 0.22, is_glass || is_water || is_mirror_water), 0.36, is_textured_tile);
    let spec_pow = mix(96.0, 12.0, roughness);
    let fresnel = 0.04 + 0.96 * pow(1.0 - ndotv, 4.0);
    let spec_col = mix(vec3<f32>(1.0, 0.94, 0.84), vec3<f32>(0.45, 0.58, 0.95), night);
    let spec = spec_col * pow(ndoth, spec_pow) * (0.28 + 0.52 * (1.0 - roughness)) * ndotl;
    let rim = mix(vec3<f32>(0.36, 0.52, 0.78), vec3<f32>(0.18, 0.30, 0.62), night) * fresnel * 0.24 * hemi;

    // 3x3 PCF shadow: modulate only direct sun diffuse+specular; hemisphere (hemi) & rim untouched.
    let shadow_bias = 0.002 + 0.004 * (1.0 - ndotl);
    let pcf_vis = pcf_shadow(in.light_clip, shadow_bias);
    let sun_atten = 0.38 + 0.62 * pcf_vis;

    // Linearize albedo slightly before physically-motivated lighting, then ACES + sRGB encode
    let lin_albedo = pow(albedo, vec3<f32>(1.6));
    let day_light = vec3<f32>(0.32, 0.40, 0.54) * hemi + vec3<f32>(1.38, 1.16, 0.88) * ndotl * sun_atten;
    let night_light = vec3<f32>(0.10, 0.10, 0.26) * hemi + vec3<f32>(0.46, 0.42, 0.85) * ndotl * 0.55 * sun_atten;
    let gi = mix(day_light, night_light, night);
    let hdr_lit = lin_albedo * gi + spec * sun_atten + rim;
    let graded = pow(aces_filmic(hdr_lit * 1.15), vec3<f32>(1.0 / 1.95));
    let lit = select(graded, albedo, is_signage);

    let dist = length(in.world_pos - u.cam_pos_far.xyz);
    let lin_depth = clamp(dist / max(u.cam_pos_far.w, 1.0), 0.0, 1.0);
    let cur_ndc = in.cur_clip.xy / max(abs(in.cur_clip.w), 1e-4);
    let prev_ndc = in.prev_clip.xy / max(abs(in.prev_clip.w), 1e-4);
    let mv = clamp((cur_ndc - prev_ndc) * 0.5 + vec2<f32>(0.5, 0.5), vec2<f32>(0.0), vec2<f32>(1.0));

    out.albedo_lit = vec4<f32>(lit, 1.0);
    out.world_normal = vec4<f32>(n * 0.5 + vec3<f32>(0.5), 1.0);
    out.depth_motion = vec4<f32>(lin_depth, mv.x, mv.y, 1.0);

    let is_up = n.y > 0.15;
    let id_sky = vec4<f32>(0.0, 0.0, 0.0, 1.0);
    let id_stone = vec4<f32>(0.65, 0.65, 0.65, 1.0);
    let id_water = vec4<f32>(0.10, 0.45, 0.95, 1.0);
    let id_mirror_water = vec4<f32>(0.05, 0.72, 0.98, 1.0);
    let id_glass = vec4<f32>(0.65, 0.95, 0.98, 1.0);
    let id_grass = vec4<f32>(0.15, 0.85, 0.20, 1.0);
    let id_wood = vec4<f32>(0.90, 0.25, 0.15, 1.0);
    let id_signage = vec4<f32>(0.98, 0.85, 0.12, 1.0);
    var id: vec4<f32> = id_stone;
    if is_wood { id = id_wood; }
    else if is_grass { id = id_grass; }
    else if is_mirror_water { id = id_mirror_water; }
    else if is_water { id = id_water; }
    out.material_id = select(select(select(id_sky, id, is_up), id_glass, is_glass), id_signage, is_signage);
    return out;
}
"#;

#[repr(C)]
#[derive(Clone, Copy)]
struct SkyCompUniforms {
    width: u32,
    height: u32,
    sw_w: u32,
    sw_h: u32,
    yaw: f32,
    pitch: f32,
    season_code: u32,
    has_shadow_ao: u32,
}
// SAFETY: repr(C) packed 32-byte struct of u32/f32 with zero padding.
unsafe impl Zeroable for SkyCompUniforms {}
unsafe impl Pod for SkyCompUniforms {}

/// GPU-resident 360-degree equirectangular panorama skybox texture (cached per world & season).
pub struct GpuPanoTexture {
    pub width: u32,
    pub height: u32,
    #[allow(dead_code)]
    pub tex: wgpu::Texture,
    pub view: wgpu::TextureView,
}

const SKY_COMPOSITE_WGSL: &str = r#"
struct SkyCompUniforms {
    width: u32,
    height: u32,
    sw_w: u32,
    sw_h: u32,
    yaw: f32,
    pitch: f32,
    season_code: u32,
    has_shadow_ao: u32,
};

@group(0) @binding(0) var<uniform> u: SkyCompUniforms;
@group(0) @binding(1) var<storage, read_write> alb_buf: array<u32>;
@group(0) @binding(2) var<storage, read> dep_buf: array<u32>;
@group(0) @binding(3) var<storage, read> mat_buf: array<u32>;
@group(0) @binding(4) var<storage, read> sao_buf: array<u32>;
@group(0) @binding(5) var pano_tex: texture_2d<f32>;
@group(0) @binding(6) var pano_samp: sampler;

fn unpack_rgb(p: u32) -> vec3<f32> {
    return vec3<f32>(
        f32(p & 255u) / 255.0,
        f32((p >> 8u) & 255u) / 255.0,
        f32((p >> 16u) & 255u) / 255.0
    );
}

fn pack_rgba(c: vec3<f32>) -> u32 {
    let r = u32(clamp(c.x, 0.0, 1.0) * 255.0 + 0.5);
    let g = u32(clamp(c.y, 0.0, 1.0) * 255.0 + 0.5);
    let b = u32(clamp(c.z, 0.0, 1.0) * 255.0 + 0.5);
    return r | (g << 8u) | (b << 16u) | (255u << 24u);
}

fn sample_pano(dir: vec3<f32>) -> vec3<f32> {
    let u_coord = fract(atan2(dir.z, dir.x) / 6.28318530718 + 0.5);
    let v_coord = clamp(0.68 - dir.y * 1.15, 0.0, 0.99);
    return textureSampleLevel(pano_tex, pano_samp, vec2<f32>(u_coord, v_coord), 0.0).rgb;
}

@compute @workgroup_size(16, 16)
fn cs_main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let x = gid.x;
    let y = gid.y;
    if x >= u.width || y >= u.height {
        return;
    }
    let idx = y * u.width + x;
    let dp = dep_buf[idx];
    let mp = mat_buf[idx];
    let dep_r = dp & 255u;
    let mr = mp & 255u;
    let mg = (mp >> 8u) & 255u;
    let mb = (mp >> 16u) & 255u;

    let is_sky = (dep_r >= 254u || dep_r == 0u) && mr == 0u && mg == 0u && mb == 0u;
    let is_signage = mr >= 238u && mg >= 205u && mg <= 229u && mb >= 19u && mb <= 43u;
    let is_water = !is_sky && mr <= 38u && mg >= 105u && mg <= 196u && mb >= 230u;

    let wf = max(1.0, f32(u.width));
    let hf = max(1.0, f32(u.height));
    let aspect = wf / hf;
    let tan_half_fov = tan(0.425);
    let cy = cos(u.yaw);
    let sy = sin(u.yaw);
    let cp = cos(u.pitch);
    let sp = sin(u.pitch);
    let fwd = vec3<f32>(sy * cp, sp, -cy * cp);
    let right = vec3<f32>(cy, 0.0, sy);
    let up = cross(right, fwd);
    let ndc_x = 2.0 * ((f32(x) + 0.5) / wf) - 1.0;
    let ndc_y = 1.0 - 2.0 * ((f32(y) + 0.5) / hf);
    let dir = normalize(fwd + right * (ndc_x * aspect * tan_half_fov) + up * (ndc_y * tan_half_fov));

    if is_sky {
        let sky = sample_pano(dir);
        alb_buf[idx] = pack_rgba(sky);
        return;
    }

    var col = unpack_rgb(alb_buf[idx]);
    if is_water {
        let refl_dir = normalize(vec3<f32>(dir.x, abs(dir.y) + 0.08, dir.z));
        let sky_refl = sample_pano(refl_dir);
        let fresnel = clamp(0.22 + 0.65 * pow(1.0 - max(0.0, -dir.y), 3.0), 0.18, 0.85);
        col = mix(col, sky_refl, fresnel);
    } else if !is_signage && u.has_shadow_ao != 0u && u.sw_w > 0u && u.sw_h > 0u {
        let sx = min(u.sw_w - 1u, (x * u.sw_w) / u.width);
        let sy_q = min(u.sw_h - 1u, (y * u.sw_h) / u.height);
        let sao = sao_buf[sy_q * u.sw_w + sx];
        let sh = f32(sao & 255u) / 255.0;
        let ao = f32((sao >> 8u) & 255u) / 255.0;
        let factor = 0.84 + 0.16 * (sh * 0.55 + ao * 0.45);
        col = col * factor;
    }
    if !is_signage && !is_sky && !is_water {
        let depth_norm = f32(dep_r) / 255.0;
        if depth_norm > 0.105 {
            let pano_h = sample_pano(normalize(vec3<f32>(dir.x, max(dir.y, -0.02), dir.z)));
            let fog_t = smoothstep(0.105, 0.215, depth_norm);
            let horiz_boost = 1.0 - smoothstep(0.02, 0.25, abs(dir.y));
            let fog_w = clamp(fog_t * (0.78 + 0.22 * horiz_boost), 0.0, 0.99);
            col = mix(col, pano_h, fog_w);
        }
    }
    alb_buf[idx] = pack_rgba(col);
}
"#;

const SKY_PACK_WGSL: &str = r#"
struct SkyCompUniforms {
    width: u32,
    height: u32,
    sw_w: u32,
    sw_h: u32,
    yaw: f32,
    pitch: f32,
    season_code: u32,
    has_shadow_ao: u32,
};

@group(0) @binding(0) var<uniform> u: SkyCompUniforms;
@group(0) @binding(1) var t_alb: texture_2d<f32>;
@group(0) @binding(2) var t_nrm: texture_2d<f32>;
@group(0) @binding(3) var t_dep: texture_2d<f32>;
@group(0) @binding(4) var t_mat: texture_2d<f32>;
@group(0) @binding(5) var pano_tex: texture_2d<f32>;
@group(0) @binding(6) var pano_samp: sampler;
@group(0) @binding(7) var<storage, read> sao_buf: array<u32>;
@group(0) @binding(8) var<storage, read_write> packed_out: array<u32>;

fn to_u8(v: f32) -> u32 {
    return u32(clamp(v, 0.0, 1.0) * 255.0 + 0.5);
}

fn sample_pano(dir: vec3<f32>) -> vec3<f32> {
    let u_coord = fract(atan2(dir.z, dir.x) / 6.28318530718 + 0.5);
    let v_coord = clamp(0.68 - dir.y * 1.15, 0.0, 0.99);
    return textureSampleLevel(pano_tex, pano_samp, vec2<f32>(u_coord, v_coord), 0.0).rgb;
}

@compute @workgroup_size(16, 16)
fn cs_main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let x = gid.x;
    let y = gid.y;
    if x >= u.width || y >= u.height {
        return;
    }
    let coord = vec2<i32>(i32(x), i32(y));
    var col = textureLoad(t_alb, coord, 0).rgb;
    let nrm = textureLoad(t_nrm, coord, 0).rgb;
    let dep = textureLoad(t_dep, coord, 0).rgb;
    let mat = textureLoad(t_mat, coord, 0).rgb;

    let dr = to_u8(dep.x);
    let dg = to_u8(dep.y);
    let db = to_u8(dep.z);
    let mr = to_u8(mat.x);
    let mg = to_u8(mat.y);
    let mb = to_u8(mat.z);

    let is_sky = (dr >= 254u || dr == 0u) && mr == 0u && mg == 0u && mb == 0u;
    let is_signage = mr >= 238u && mg >= 205u && mg <= 229u && mb >= 19u && mb <= 43u;
    let is_water = !is_sky && mr <= 38u && mg >= 105u && mg <= 196u && mb >= 230u;

    if !is_sky && !is_water && !is_signage && u.has_shadow_ao != 0u && u.sw_w > 0u && u.sw_h > 0u {
        let sx = min(u.sw_w - 1u, (x * u.sw_w) / u.width);
        let sy_q = min(u.sw_h - 1u, (y * u.sw_h) / u.height);
        let sao = sao_buf[sy_q * u.sw_w + sx];
        let sh = f32(sao & 255u) / 255.0;
        let ao = f32((sao >> 8u) & 255u) / 255.0;
        let factor = 0.84 + 0.16 * (sh * 0.55 + ao * 0.45);
        col = col * factor;
    }

    if is_sky || is_water || (!is_signage && dr > 52u) {
        let wf = max(1.0, f32(u.width));
        let hf = max(1.0, f32(u.height));
        let aspect = wf / hf;
        let tan_half_fov = tan(0.425);
        let cy = cos(u.yaw);
        let sy = sin(u.yaw);
        let cp = cos(u.pitch);
        let sp = sin(u.pitch);
        let fwd = vec3<f32>(sy * cp, sp, -cy * cp);
        let right = vec3<f32>(cy, 0.0, sy);
        let up = cross(right, fwd);
        let ndc_x = 2.0 * ((f32(x) + 0.5) / wf) - 1.0;
        let ndc_y = 1.0 - 2.0 * ((f32(y) + 0.5) / hf);
        let dir = normalize(fwd + right * (ndc_x * aspect * tan_half_fov) + up * (ndc_y * tan_half_fov));
        if is_sky {
            col = sample_pano(dir);
        } else if is_water {
            let refl_dir = normalize(vec3<f32>(dir.x, abs(dir.y) + 0.08, dir.z));
            let sky_refl = sample_pano(refl_dir);
            let fresnel = clamp(0.22 + 0.65 * pow(1.0 - max(0.0, -dir.y), 3.0), 0.18, 0.85);
            col = mix(col, sky_refl, fresnel);
        } else {
            let depth_norm = f32(dr) / 255.0;
            if depth_norm > 0.215 {
                let pano_h = sample_pano(dir);
                let fog_t = smoothstep(0.215, 0.355, depth_norm);
                let horiz_boost = 1.0 - smoothstep(0.02, 0.25, abs(dir.y));
                let fog_w = clamp(fog_t * (0.78 + 0.22 * horiz_boost), 0.0, 0.99);
                col = mix(col, pano_h, fog_w);
            }
        }
    }

    let ar = to_u8(col.x);
    let ag = to_u8(col.y);
    let ab = to_u8(col.z);
    let nr = to_u8(nrm.x);
    let ng = to_u8(nrm.y);
    let nb = to_u8(nrm.z);

    let base = (y * u.width + x) * 3u;
    packed_out[base] = ar | (ag << 8u) | (ab << 16u) | (nr << 24u);
    packed_out[base + 1u] = ng | (nb << 8u) | (dr << 16u) | (dg << 24u);
    packed_out[base + 2u] = db | (mr << 8u) | (mg << 16u) | (mb << 24u);
}
"#;

pub struct GBufferRenderer3D {
    device: wgpu::Device,
    queue: wgpu::Queue,
    pipeline: wgpu::RenderPipeline,
    pbr_pipeline: wgpu::RenderPipeline,
    pbr_bgl: wgpu::BindGroupLayout,
    splat_pipeline: wgpu::RenderPipeline,
    instanced_pipeline: wgpu::RenderPipeline,
    bgl: wgpu::BindGroupLayout,
    optics_compute_pipeline: wgpu::ComputePipeline,
    optics_bgl: wgpu::BindGroupLayout,
    sky_comp_pipeline: wgpu::ComputePipeline,
    sky_comp_bgl: wgpu::BindGroupLayout,
    sky_pack_pipeline: wgpu::ComputePipeline,
    sky_pack_bgl: wgpu::BindGroupLayout,
    pano_sampler: wgpu::Sampler,
    shadow_pipeline: wgpu::RenderPipeline,
    shadow_bgl: wgpu::BindGroupLayout,
    #[allow(dead_code)]
    shadow_tex: wgpu::Texture,
    shadow_view: wgpu::TextureView,
    shadow_sampler: wgpu::Sampler,
    shadow_ubuf: wgpu::Buffer,
    shadow_bg: wgpu::BindGroup,
    shadow_cache_key: std::sync::Mutex<Option<(usize, [u32; 3])>>,
    sao_cache_key: std::sync::Mutex<Option<(usize, usize, usize, u32, u32)>>,
    anim_params: std::sync::Mutex<[f32; 4]>,
}

impl GBufferRenderer3D {
    pub fn new() -> Result<Self, String> {
        let instance = wgpu::Instance::new(wgpu::InstanceDescriptor::default());
        let adapter = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
            power_preference: wgpu::PowerPreference::HighPerformance,
            compatible_surface: None,
            force_fallback_adapter: false,
        }))
        .or_else(|| {
            pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
                power_preference: wgpu::PowerPreference::LowPower,
                compatible_surface: None,
                force_fallback_adapter: true,
            }))
        })
        .ok_or_else(|| "no wgpu adapter available (neither Vulkan GPU nor lavapipe)".to_string())?;

        let mut req_limits = wgpu::Limits::downlevel_defaults();
        let adap_limits = adapter.limits();
        req_limits.max_texture_dimension_2d = adap_limits.max_texture_dimension_2d.min(4096);
        let (device, queue) = pollster::block_on(adapter.request_device(
            &wgpu::DeviceDescriptor {
                label: Some("axon-gfx-gbuffer3d"),
                required_features: wgpu::Features::empty(),
                required_limits: req_limits,
                memory_hints: wgpu::MemoryHints::Performance,
            },
            None,
        ))
        .map_err(|e| format!("request_device failed: {e}"))?;

        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("gbuffer3d-wgsl"),
            source: wgpu::ShaderSource::Wgsl(GBUFFER_WGSL.into()),
        });

        let bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("gbuffer3d-bgl"),
            entries: &[wgpu::BindGroupLayoutEntry {
                binding: 0,
                visibility: wgpu::ShaderStages::VERTEX_FRAGMENT,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Uniform,
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            }],
        });

        let pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("gbuffer3d-pl"),
            bind_group_layouts: &[&bgl],
            push_constant_ranges: &[],
        });

        let vbuf_layout = wgpu::VertexBufferLayout {
            array_stride: std::mem::size_of::<Vertex3D>() as u64,
            step_mode: wgpu::VertexStepMode::Vertex,
            attributes: &[
                wgpu::VertexAttribute { offset: 0, shader_location: 0, format: wgpu::VertexFormat::Float32x3 },
                wgpu::VertexAttribute { offset: 12, shader_location: 1, format: wgpu::VertexFormat::Float32x3 },
                wgpu::VertexAttribute { offset: 24, shader_location: 2, format: wgpu::VertexFormat::Float32x3 },
                wgpu::VertexAttribute { offset: 36, shader_location: 3, format: wgpu::VertexFormat::Float32x2 },
            ],
        };

        let target = Some(wgpu::ColorTargetState {
            format: wgpu::TextureFormat::Rgba8Unorm,
            blend: None,
            write_mask: wgpu::ColorWrites::ALL,
        });

        let pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("gbuffer3d-pipeline"),
            layout: Some(&pl),
            vertex: wgpu::VertexState {
                module: &shader,
                entry_point: "vs_main",
                buffers: &[vbuf_layout],
                compilation_options: wgpu::PipelineCompilationOptions::default(),
            },
            fragment: Some(wgpu::FragmentState {
                module: &shader,
                entry_point: "fs_main",
                targets: &[target.clone(), target.clone(), target.clone(), target.clone()],
                compilation_options: wgpu::PipelineCompilationOptions::default(),
            }),
            primitive: wgpu::PrimitiveState {
                topology: wgpu::PrimitiveTopology::TriangleList,
                cull_mode: None,
                ..Default::default()
            },
            depth_stencil: Some(wgpu::DepthStencilState {
                format: wgpu::TextureFormat::Depth32Float,
                depth_write_enabled: true,
                depth_compare: wgpu::CompareFunction::Less,
                stencil: wgpu::StencilState::default(),
                bias: wgpu::DepthBiasState::default(),
            }),
            multisample: wgpu::MultisampleState::default(),
            multiview: None,
            cache: None,
        });

        let splat_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("gbuffer3d-splat-wgsl"),
            source: wgpu::ShaderSource::Wgsl(SPLAT_GBUFFER_WGSL.into()),
        });
        let splat_vbuf_layout = wgpu::VertexBufferLayout {
            array_stride: std::mem::size_of::<SplatVertex3D>() as u64,
            step_mode: wgpu::VertexStepMode::Vertex,
            attributes: &[
                wgpu::VertexAttribute { offset: 0, shader_location: 0, format: wgpu::VertexFormat::Float32x3 },
                wgpu::VertexAttribute { offset: 12, shader_location: 1, format: wgpu::VertexFormat::Float32x3 },
                wgpu::VertexAttribute { offset: 24, shader_location: 2, format: wgpu::VertexFormat::Float32x3 },
                wgpu::VertexAttribute { offset: 36, shader_location: 3, format: wgpu::VertexFormat::Float32x3 },
            ],
        };
        let splat_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("gbuffer3d-splat-pipeline"),
            layout: Some(&pl),
            vertex: wgpu::VertexState {
                module: &splat_shader,
                entry_point: "vs_main",
                buffers: &[splat_vbuf_layout],
                compilation_options: wgpu::PipelineCompilationOptions::default(),
            },
            fragment: Some(wgpu::FragmentState {
                module: &splat_shader,
                entry_point: "fs_main",
                targets: &[target.clone(), target.clone(), target.clone(), target],
                compilation_options: wgpu::PipelineCompilationOptions::default(),
            }),
            primitive: wgpu::PrimitiveState {
                topology: wgpu::PrimitiveTopology::TriangleList,
                cull_mode: None,
                ..Default::default()
            },
            depth_stencil: Some(wgpu::DepthStencilState {
                format: wgpu::TextureFormat::Depth32Float,
                depth_write_enabled: true,
                depth_compare: wgpu::CompareFunction::Less,
                stencil: wgpu::StencilState::default(),
                bias: wgpu::DepthBiasState::default(),
            }),
            multisample: wgpu::MultisampleState::default(),
            multiview: None,
            cache: None,
        });

        let optics_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("gbuffer3d-optics-compute-wgsl"),
            source: wgpu::ShaderSource::Wgsl(COMPUTE_OPTICS_WGSL.into()),
        });
        let optics_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("gbuffer3d-optics-bgl"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer { ty: wgpu::BufferBindingType::Uniform, has_dynamic_offset: false, min_binding_size: None },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer { ty: wgpu::BufferBindingType::Storage { read_only: true }, has_dynamic_offset: false, min_binding_size: None },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 2,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer { ty: wgpu::BufferBindingType::Storage { read_only: true }, has_dynamic_offset: false, min_binding_size: None },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 3,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer { ty: wgpu::BufferBindingType::Storage { read_only: true }, has_dynamic_offset: false, min_binding_size: None },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 4,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer { ty: wgpu::BufferBindingType::Storage { read_only: false }, has_dynamic_offset: false, min_binding_size: None },
                    count: None,
                },
            ],
        });
        let optics_pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("gbuffer3d-optics-pl"),
            bind_group_layouts: &[&optics_bgl],
            push_constant_ranges: &[],
        });
        let optics_compute_pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("gbuffer3d-optics-compute"),
            layout: Some(&optics_pl),
            module: &optics_shader,
            entry_point: "cs_optics",
            compilation_options: wgpu::PipelineCompilationOptions::default(),
            cache: None,
        });

        let inst_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("gbuffer3d-instanced-wgsl"),
            source: wgpu::ShaderSource::Wgsl(INSTANCED_GBUFFER_WGSL.into()),
        });
        let inst_vbuf_layout = wgpu::VertexBufferLayout {
            array_stride: std::mem::size_of::<Vertex3D>() as u64,
            step_mode: wgpu::VertexStepMode::Vertex,
            attributes: &[
                wgpu::VertexAttribute { offset: 0, shader_location: 0, format: wgpu::VertexFormat::Float32x3 },
                wgpu::VertexAttribute { offset: 12, shader_location: 1, format: wgpu::VertexFormat::Float32x3 },
                wgpu::VertexAttribute { offset: 24, shader_location: 2, format: wgpu::VertexFormat::Float32x3 },
                wgpu::VertexAttribute { offset: 36, shader_location: 3, format: wgpu::VertexFormat::Float32x2 },
            ],
        };
        let inst_slot_layout = wgpu::VertexBufferLayout {
            array_stride: std::mem::size_of::<InstanceTransform3D>() as u64,
            step_mode: wgpu::VertexStepMode::Instance,
            attributes: &[
                wgpu::VertexAttribute { offset: 0, shader_location: 4, format: wgpu::VertexFormat::Float32x4 },
                wgpu::VertexAttribute { offset: 16, shader_location: 5, format: wgpu::VertexFormat::Float32x4 },
            ],
        };
        let inst_target = Some(wgpu::ColorTargetState {
            format: wgpu::TextureFormat::Rgba8Unorm,
            blend: None,
            write_mask: wgpu::ColorWrites::ALL,
        });
        let instanced_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("gbuffer3d-instanced-pipeline"),
            layout: Some(&pl),
            vertex: wgpu::VertexState {
                module: &inst_shader,
                entry_point: "vs_main",
                buffers: &[inst_vbuf_layout, inst_slot_layout],
                compilation_options: wgpu::PipelineCompilationOptions::default(),
            },
            fragment: Some(wgpu::FragmentState {
                module: &inst_shader,
                entry_point: "fs_main",
                targets: &[inst_target.clone(), inst_target.clone(), inst_target.clone(), inst_target],
                compilation_options: wgpu::PipelineCompilationOptions::default(),
            }),
            primitive: wgpu::PrimitiveState {
                topology: wgpu::PrimitiveTopology::TriangleList,
                cull_mode: None,
                ..Default::default()
            },
            depth_stencil: Some(wgpu::DepthStencilState {
                format: wgpu::TextureFormat::Depth32Float,
                depth_write_enabled: true,
                depth_compare: wgpu::CompareFunction::Less,
                stencil: wgpu::StencilState::default(),
                bias: wgpu::DepthBiasState::default(),
            }),
            multisample: wgpu::MultisampleState::default(),
            multiview: None,
            cache: None,
        });

        let pbr_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("gbuffer3d-pbr-wgsl"),
            source: wgpu::ShaderSource::Wgsl(RETAINED_PBR_GBUFFER_WGSL.into()),
        });
        let pbr_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("gbuffer3d-pbr-bgl"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::VERTEX_FRAGMENT,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        multisampled: false,
                        view_dimension: wgpu::TextureViewDimension::D2,
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 2,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 3,
                    visibility: wgpu::ShaderStages::VERTEX_FRAGMENT,
                    ty: wgpu::BindingType::Buffer { ty: wgpu::BufferBindingType::Uniform, has_dynamic_offset: false, min_binding_size: None },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 4,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture { multisampled: false, view_dimension: wgpu::TextureViewDimension::D2, sample_type: wgpu::TextureSampleType::Depth },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 5,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Comparison),
                    count: None,
                },
            ],
        });
        let pbr_pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("gbuffer3d-pbr-pl"),
            bind_group_layouts: &[&pbr_bgl],
            push_constant_ranges: &[],
        });
        let pbr_vbuf_layout = wgpu::VertexBufferLayout {
            array_stride: std::mem::size_of::<Vertex3D>() as u64,
            step_mode: wgpu::VertexStepMode::Vertex,
            attributes: &[
                wgpu::VertexAttribute { offset: 0, shader_location: 0, format: wgpu::VertexFormat::Float32x3 },
                wgpu::VertexAttribute { offset: 12, shader_location: 1, format: wgpu::VertexFormat::Float32x3 },
                wgpu::VertexAttribute { offset: 24, shader_location: 2, format: wgpu::VertexFormat::Float32x3 },
                wgpu::VertexAttribute { offset: 36, shader_location: 3, format: wgpu::VertexFormat::Float32x2 },
            ],
        };
        let pbr_target = Some(wgpu::ColorTargetState {
            format: wgpu::TextureFormat::Rgba8Unorm,
            blend: None,
            write_mask: wgpu::ColorWrites::ALL,
        });
        let pbr_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("gbuffer3d-pbr-pipeline"),
            layout: Some(&pbr_pl),
            vertex: wgpu::VertexState {
                module: &pbr_shader,
                entry_point: "vs_main",
                buffers: &[pbr_vbuf_layout.clone()],
                compilation_options: wgpu::PipelineCompilationOptions::default(),
            },
            fragment: Some(wgpu::FragmentState {
                module: &pbr_shader,
                entry_point: "fs_main",
                targets: &[pbr_target.clone(), pbr_target.clone(), pbr_target.clone(), pbr_target],
                compilation_options: wgpu::PipelineCompilationOptions::default(),
            }),
            primitive: wgpu::PrimitiveState {
                topology: wgpu::PrimitiveTopology::TriangleList,
                cull_mode: None,
                ..Default::default()
            },
            depth_stencil: Some(wgpu::DepthStencilState {
                format: wgpu::TextureFormat::Depth32Float,
                depth_write_enabled: true,
                depth_compare: wgpu::CompareFunction::Less,
                stencil: wgpu::StencilState::default(),
                bias: wgpu::DepthBiasState::default(),
            }),
            multisample: wgpu::MultisampleState::default(),
            multiview: None,
            cache: None,
        });

        // --- Persistent 1024x1024 shadow map + depth-only pipeline (allocated once) ---
        let shadow_tex = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("shadow-map"),
            size: wgpu::Extent3d { width: 1024, height: 1024, depth_or_array_layers: 1 },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Depth32Float,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
            view_formats: &[],
        });
        let shadow_view = shadow_tex.create_view(&wgpu::TextureViewDescriptor {
            label: Some("shadow-map-view"),
            format: Some(wgpu::TextureFormat::Depth32Float),
            dimension: Some(wgpu::TextureViewDimension::D2),
            ..Default::default()
        });
        let shadow_sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("shadow-comparison-sampler"),
            address_mode_u: wgpu::AddressMode::ClampToEdge,
            address_mode_v: wgpu::AddressMode::ClampToEdge,
            address_mode_w: wgpu::AddressMode::ClampToEdge,
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            mipmap_filter: wgpu::FilterMode::Nearest,
            compare: Some(wgpu::CompareFunction::LessEqual),
            ..Default::default()
        });
        let shadow_ubuf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("shadow-uniforms"),
            size: std::mem::size_of::<ShadowUniforms>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let shadow_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("gbuffer3d-shadow-wgsl"),
            source: wgpu::ShaderSource::Wgsl(SHADOW_PASS_WGSL.into()),
        });
        let shadow_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("gbuffer3d-shadow-bgl"),
            entries: &[wgpu::BindGroupLayoutEntry {
                binding: 0,
                visibility: wgpu::ShaderStages::VERTEX,
                ty: wgpu::BindingType::Buffer { ty: wgpu::BufferBindingType::Uniform, has_dynamic_offset: false, min_binding_size: None },
                count: None,
            }],
        });
        let shadow_pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("gbuffer3d-shadow-pl"),
            bind_group_layouts: &[&shadow_bgl],
            push_constant_ranges: &[],
        });
        let shadow_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("gbuffer3d-shadow-pipeline"),
            layout: Some(&shadow_pl),
            vertex: wgpu::VertexState {
                module: &shadow_shader,
                entry_point: "vs_main",
                buffers: &[pbr_vbuf_layout.clone()],
                compilation_options: wgpu::PipelineCompilationOptions::default(),
            },
            fragment: None,
            primitive: wgpu::PrimitiveState { topology: wgpu::PrimitiveTopology::TriangleList, cull_mode: None, ..Default::default() },
            depth_stencil: Some(wgpu::DepthStencilState {
                format: wgpu::TextureFormat::Depth32Float,
                depth_write_enabled: true,
                depth_compare: wgpu::CompareFunction::Less,
                stencil: wgpu::StencilState::default(),
                bias: wgpu::DepthBiasState::default(),
            }),
            multisample: wgpu::MultisampleState::default(),
            multiview: None,
            cache: None,
        });

        let sky_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("gbuffer3d-sky-comp-wgsl"),
            source: wgpu::ShaderSource::Wgsl(SKY_COMPOSITE_WGSL.into()),
        });
        let sky_comp_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("gbuffer3d-sky-comp-bgl"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer { ty: wgpu::BufferBindingType::Uniform, has_dynamic_offset: false, min_binding_size: None },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer { ty: wgpu::BufferBindingType::Storage { read_only: false }, has_dynamic_offset: false, min_binding_size: None },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 2,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer { ty: wgpu::BufferBindingType::Storage { read_only: true }, has_dynamic_offset: false, min_binding_size: None },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 3,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer { ty: wgpu::BufferBindingType::Storage { read_only: true }, has_dynamic_offset: false, min_binding_size: None },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 4,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer { ty: wgpu::BufferBindingType::Storage { read_only: true }, has_dynamic_offset: false, min_binding_size: None },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 5,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 6,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                    count: None,
                },
            ],
        });
        let sky_comp_pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("gbuffer3d-sky-comp-pl"),
            bind_group_layouts: &[&sky_comp_bgl],
            push_constant_ranges: &[],
        });
        let sky_comp_pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("gbuffer3d-sky-comp-pipeline"),
            layout: Some(&sky_comp_pl),
            module: &sky_shader,
            entry_point: "cs_main",
            compilation_options: wgpu::PipelineCompilationOptions::default(),
            cache: None,
        });
        let pano_sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("pano-sky-sampler"),
            address_mode_u: wgpu::AddressMode::Repeat,
            address_mode_v: wgpu::AddressMode::ClampToEdge,
            address_mode_w: wgpu::AddressMode::ClampToEdge,
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            mipmap_filter: wgpu::FilterMode::Nearest,
            ..Default::default()
        });

        let sky_pack_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("gbuffer3d-sky-pack-wgsl"),
            source: wgpu::ShaderSource::Wgsl(SKY_PACK_WGSL.into()),
        });
        let tex_ro_entry = |binding: u32| wgpu::BindGroupLayoutEntry {
            binding,
            visibility: wgpu::ShaderStages::COMPUTE,
            ty: wgpu::BindingType::Texture {
                sample_type: wgpu::TextureSampleType::Float { filterable: true },
                view_dimension: wgpu::TextureViewDimension::D2,
                multisampled: false,
            },
            count: None,
        };
        let sky_pack_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("gbuffer3d-sky-pack-bgl"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer { ty: wgpu::BufferBindingType::Uniform, has_dynamic_offset: false, min_binding_size: None },
                    count: None,
                },
                tex_ro_entry(1),
                tex_ro_entry(2),
                tex_ro_entry(3),
                tex_ro_entry(4),
                tex_ro_entry(5),
                wgpu::BindGroupLayoutEntry {
                    binding: 6,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 7,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer { ty: wgpu::BufferBindingType::Storage { read_only: true }, has_dynamic_offset: false, min_binding_size: None },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 8,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer { ty: wgpu::BufferBindingType::Storage { read_only: false }, has_dynamic_offset: false, min_binding_size: None },
                    count: None,
                },
            ],
        });
        let sky_pack_pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("gbuffer3d-sky-pack-pl"),
            bind_group_layouts: &[&sky_pack_bgl],
            push_constant_ranges: &[],
        });
        let sky_pack_pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("gbuffer3d-sky-pack-pipeline"),
            layout: Some(&sky_pack_pl),
            module: &sky_pack_shader,
            entry_point: "cs_main",
            compilation_options: wgpu::PipelineCompilationOptions::default(),
            cache: None,
        });

        let shadow_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("persistent_shadow_bg"),
            layout: &shadow_bgl,
            entries: &[wgpu::BindGroupEntry { binding: 0, resource: shadow_ubuf.as_entire_binding() }],
        });

        Ok(Self {
            device,
            queue,
            pipeline,
            pbr_pipeline,
            pbr_bgl,
            splat_pipeline,
            instanced_pipeline,
            bgl,
            optics_compute_pipeline,
            optics_bgl,
            sky_comp_pipeline,
            sky_comp_bgl,
            sky_pack_pipeline,
            sky_pack_bgl,
            pano_sampler,
            shadow_pipeline,
            shadow_bgl,
            shadow_tex,
            shadow_view,
            shadow_sampler,
            shadow_ubuf,
            shadow_bg,
            shadow_cache_key: std::sync::Mutex::new(None),
            sao_cache_key: std::sync::Mutex::new(None),
            anim_params: std::sync::Mutex::new([0.0, 0.08, 0.025, 0.0]),
        })
    }

    /// Expose the underlying wgpu device (for Tier-2 compute passes).
    pub fn device(&self) -> &wgpu::Device {
        &self.device
    }

    /// Expose the underlying wgpu queue (for Tier-2 compute passes).
    pub fn queue(&self) -> &wgpu::Queue {
        &self.queue
    }

    /// Render thousands of culled `InstanceTransform3D` objects from one retained `GpuMeshHandle` in a single GPU draw call.
    pub fn render_instanced_mesh(
        &self,
        pool: &FrameSurfacePool,
        mesh: &GpuMeshHandle,
        instances: &[InstanceTransform3D],
        uniforms: &FrameUniforms,
    ) -> Result<GBufferFrame, String> {
        let cam_pos = [uniforms.cam_pos_far[0], uniforms.cam_pos_far[1], uniforms.cam_pos_far[2]];
        let visible = cull_instances_frustum(instances, cam_pos, uniforms.cam_pos_far[3]);
        if visible.is_empty() {
            return Err("render_instanced_mesh: zero visible instances after frustum cull".into());
        }
        let ibuf_inst = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("inst_xform_buf"),
            size: std::mem::size_of_val(visible.as_slice()) as u64,
            usage: wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        self.queue.write_buffer(&ibuf_inst, 0, bytemuck::cast_slice(&visible));
        self.queue.write_buffer(&pool.ubuf, 0, bytemuck::bytes_of(uniforms));

        let mut enc = self.device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("inst_enc"),
        });
        {
            let mut rp = enc.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("inst_pass"),
                color_attachments: &[
                    Some(wgpu::RenderPassColorAttachment {
                        view: &pool.v_alb,
                        resolve_target: None,
                        ops: wgpu::Operations { load: wgpu::LoadOp::Clear(wgpu::Color { r: 0.11, g: 0.30, b: 0.54, a: 1.0 }), store: wgpu::StoreOp::Store },
                    }),
                    Some(wgpu::RenderPassColorAttachment {
                        view: &pool.v_nrm,
                        resolve_target: None,
                        ops: wgpu::Operations { load: wgpu::LoadOp::Clear(wgpu::Color { r: 0.5, g: 0.5, b: 1.0, a: 1.0 }), store: wgpu::StoreOp::Store },
                    }),
                    Some(wgpu::RenderPassColorAttachment {
                        view: &pool.v_dep,
                        resolve_target: None,
                        ops: wgpu::Operations { load: wgpu::LoadOp::Clear(wgpu::Color { r: 1.0, g: 0.5, b: 0.5, a: 1.0 }), store: wgpu::StoreOp::Store },
                    }),
                    Some(wgpu::RenderPassColorAttachment {
                        view: &pool.v_mat,
                        resolve_target: None,
                        ops: wgpu::Operations { load: wgpu::LoadOp::Clear(wgpu::Color { r: 0.0, g: 0.0, b: 0.0, a: 1.0 }), store: wgpu::StoreOp::Store },
                    }),
                ],
                depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                    view: &pool.v_z,
                    depth_ops: Some(wgpu::Operations { load: wgpu::LoadOp::Clear(1.0), store: wgpu::StoreOp::Store }),
                    stencil_ops: None,
                }),
                timestamp_writes: None,
                occlusion_query_set: None,
            });
            rp.set_pipeline(&self.instanced_pipeline);
            rp.set_bind_group(0, &pool.bg, &[]);
            rp.set_vertex_buffer(0, mesh.vbuf.slice(..));
            rp.set_vertex_buffer(1, ibuf_inst.slice(..));
            rp.set_index_buffer(mesh.ibuf.slice(..), wgpu::IndexFormat::Uint32);
            rp.draw_indexed(0..mesh.index_count, 0, 0..visible.len() as u32);
        }
        let ext = wgpu::Extent3d { width: pool.width, height: pool.height, depth_or_array_layers: 1 };
        let layout = wgpu::ImageDataLayout { offset: 0, bytes_per_row: Some(pool.padded_bpr), rows_per_image: Some(pool.height) };
        for (tex, rb) in [
            (&pool.tex_alb, &pool.rb_alb),
            (&pool.tex_nrm, &pool.rb_nrm),
            (&pool.tex_dep, &pool.rb_dep),
            (&pool.tex_mat, &pool.rb_mat),
        ] {
            enc.copy_texture_to_buffer(
                wgpu::ImageCopyTexture { texture: tex, mip_level: 0, origin: wgpu::Origin3d::ZERO, aspect: wgpu::TextureAspect::All },
                wgpu::ImageCopyBuffer { buffer: rb, layout },
                ext,
            );
        }
        self.queue.submit(Some(enc.finish()));
        let unpadded_bpr = (pool.width * 4) as usize;
        let read_rb = |rb: &wgpu::Buffer| -> Result<Vec<u8>, String> {
            let slice = rb.slice(..);
            let (tx, rx) = std::sync::mpsc::channel();
            slice.map_async(wgpu::MapMode::Read, move |r| { let _ = tx.send(r); });
            self.device.poll(wgpu::Maintain::Wait);
            rx.recv().map_err(|e| e.to_string())?.map_err(|e| format!("{e:?}"))?;
            let data = slice.get_mapped_range();
            let mut out = Vec::with_capacity(unpadded_bpr * pool.height as usize);
            for row in 0..pool.height as usize {
                let start = row * pool.padded_bpr as usize;
                out.extend_from_slice(&data[start..start + unpadded_bpr]);
            }
            drop(data);
            rb.unmap();
            Ok(out)
        };
        Ok(GBufferFrame {
            width: pool.width,
            height: pool.height,
            albedo_rgba: read_rb(&pool.rb_alb)?,
            normal_rgba: read_rb(&pool.rb_nrm)?,
            depth_motion_rgba: read_rb(&pool.rb_dep)?,
            material_id_rgba: read_rb(&pool.rb_mat)?,
        })
    }

    /// Upload a triangle mesh once into retained VRAM for zero-allocation multi-frame rendering.
    pub fn set_anim_params(&self, time_s: f32, wind_amp: f32, breath_amp: f32, scar_active: f32) {
        if let Ok(mut p) = self.anim_params.lock() {
            p[0] = time_s;
            p[1] = wind_amp;
            p[2] = breath_amp;
            p[3] = scar_active;
        }
    }
    pub fn upload_mesh(&self, vertices: &[Vertex3D], indices: &[u32]) -> Result<GpuMeshHandle, String> {
        if vertices.is_empty() || indices.is_empty() {
            return Err("upload_mesh requires non-empty vertices and indices".into());
        }
        let vbuf = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("retained_vbuf"),
            size: std::mem::size_of_val(vertices) as u64,
            usage: wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        self.queue.write_buffer(&vbuf, 0, bytemuck::cast_slice(vertices));
        let ibuf = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("retained_ibuf"),
            size: std::mem::size_of_val(indices) as u64,
            usage: wgpu::BufferUsages::INDEX | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        self.queue.write_buffer(&ibuf, 0, bytemuck::cast_slice(indices));
        Ok(GpuMeshHandle { vbuf, ibuf, index_count: indices.len() as u32 })
    }

    /// Allocate a persistent offscreen G-Buffer MRT & staging pool for `(width, height)`.
    pub fn create_surface_pool(&self, width: u32, height: u32) -> Result<FrameSurfacePool, String> {
        if width == 0 || height == 0 {
            return Err("create_surface_pool requires non-zero width and height".into());
        }
        let make_color_tex = |label: &str| {
            self.device.create_texture(&wgpu::TextureDescriptor {
                label: Some(label),
                size: wgpu::Extent3d { width, height, depth_or_array_layers: 1 },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: wgpu::TextureFormat::Rgba8Unorm,
                usage: wgpu::TextureUsages::RENDER_ATTACHMENT
                    | wgpu::TextureUsages::COPY_SRC
                    | wgpu::TextureUsages::TEXTURE_BINDING,
                view_formats: &[],
            })
        };
        let tex_alb = make_color_tex("pool_albedo");
        let tex_nrm = make_color_tex("pool_normal");
        let tex_dep = make_color_tex("pool_depth_motion");
        let tex_mat = make_color_tex("pool_material_id");
        let tex_z = self.device.create_texture(&wgpu::TextureDescriptor {
            label: Some("pool_z"),
            size: wgpu::Extent3d { width, height, depth_or_array_layers: 1 },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Depth32Float,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
            view_formats: &[],
        });
        let v_alb = tex_alb.create_view(&wgpu::TextureViewDescriptor::default());
        let v_nrm = tex_nrm.create_view(&wgpu::TextureViewDescriptor::default());
        let v_dep = tex_dep.create_view(&wgpu::TextureViewDescriptor::default());
        let v_mat = tex_mat.create_view(&wgpu::TextureViewDescriptor::default());
        let v_z = tex_z.create_view(&wgpu::TextureViewDescriptor::default());

        let ubuf = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("pool_ubuf"),
            size: std::mem::size_of::<FrameUniforms>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let bg = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("pool_bg"),
            layout: &self.bgl,
            entries: &[wgpu::BindGroupEntry { binding: 0, resource: ubuf.as_entire_binding() }],
        });
        let unpadded_bpr = width.checked_mul(4).ok_or("surface pool width overflow")?;
        let align = wgpu::COPY_BYTES_PER_ROW_ALIGNMENT;
        let padded_bpr = unpadded_bpr.div_ceil(align) * align;
        let copy_size = (padded_bpr as u64).checked_mul(height as u64).ok_or("surface pool size overflow")?;
        let make_rb = |label: &str| {
            self.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some(label),
                size: copy_size,
                usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
                mapped_at_creation: false,
            })
        };
        let packed_bytes = (width as u64)
            .checked_mul(height as u64)
            .and_then(|v| v.checked_mul(12))
            .ok_or("surface pool packed size overflow")?;
        let sao_cap_bytes = ((width / 4).max(32) as usize)
            .checked_mul((height / 4).max(18) as usize)
            .and_then(|v| v.checked_mul(4))
            .ok_or("surface pool sao size overflow")?
            .max(4);
        let b_packed_out = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("pool_packed_out"),
            size: packed_bytes,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let rb_packed = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("pool_rb_packed"),
            size: packed_bytes,
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });
        let b_sky_ubuf = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("pool_sky_ubuf"),
            size: std::mem::size_of::<SkyCompUniforms>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let b_sao_buf = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("pool_sao_buf"),
            size: sao_cap_bytes as u64,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        Ok(FrameSurfacePool {
            width,
            height,
            padded_bpr,
            tex_alb,
            tex_nrm,
            tex_dep,
            tex_mat,
            v_alb,
            v_nrm,
            v_dep,
            v_mat,
            v_z,
            ubuf,
            bg,
            rb_alb: make_rb("pool_rb_alb"),
            rb_nrm: make_rb("pool_rb_nrm"),
            rb_dep: make_rb("pool_rb_dep"),
            rb_mat: make_rb("pool_rb_mat"),
            b_packed_out,
            rb_packed,
            b_sky_ubuf,
            b_sao_buf,
            sao_cap_bytes,
        })
    }

    /// Render a retained `GpuMeshHandle` into a persistent `FrameSurfacePool` with ZERO per-frame VRAM allocations.
    pub fn render_retained_mesh(
        &self,
        pool: &FrameSurfacePool,
        mesh: &GpuMeshHandle,
        uniforms: &FrameUniforms,
    ) -> Result<GBufferFrame, String> {
        self.queue.write_buffer(&pool.ubuf, 0, bytemuck::bytes_of(uniforms));
        let mut enc = self.device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("pool_enc"),
        });
        {
            let mut rp = enc.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("pool_pass"),
                color_attachments: &[
                    Some(wgpu::RenderPassColorAttachment {
                        view: &pool.v_alb,
                        resolve_target: None,
                        ops: wgpu::Operations { load: wgpu::LoadOp::Clear(wgpu::Color { r: 0.11, g: 0.30, b: 0.54, a: 1.0 }), store: wgpu::StoreOp::Store },
                    }),
                    Some(wgpu::RenderPassColorAttachment {
                        view: &pool.v_nrm,
                        resolve_target: None,
                        ops: wgpu::Operations { load: wgpu::LoadOp::Clear(wgpu::Color { r: 0.5, g: 0.5, b: 1.0, a: 1.0 }), store: wgpu::StoreOp::Store },
                    }),
                    Some(wgpu::RenderPassColorAttachment {
                        view: &pool.v_dep,
                        resolve_target: None,
                        ops: wgpu::Operations { load: wgpu::LoadOp::Clear(wgpu::Color { r: 1.0, g: 0.5, b: 0.5, a: 1.0 }), store: wgpu::StoreOp::Store },
                    }),
                    Some(wgpu::RenderPassColorAttachment {
                        view: &pool.v_mat,
                        resolve_target: None,
                        ops: wgpu::Operations { load: wgpu::LoadOp::Clear(wgpu::Color { r: 0.0, g: 0.0, b: 0.0, a: 1.0 }), store: wgpu::StoreOp::Store },
                    }),
                ],
                depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                    view: &pool.v_z,
                    depth_ops: Some(wgpu::Operations { load: wgpu::LoadOp::Clear(1.0), store: wgpu::StoreOp::Store }),
                    stencil_ops: None,
                }),
                timestamp_writes: None,
                occlusion_query_set: None,
            });
            rp.set_pipeline(&self.pipeline);
            rp.set_bind_group(0, &pool.bg, &[]);
            rp.set_vertex_buffer(0, mesh.vbuf.slice(..));
            rp.set_index_buffer(mesh.ibuf.slice(..), wgpu::IndexFormat::Uint32);
            rp.draw_indexed(0..mesh.index_count, 0, 0..1);
        }
        let ext = wgpu::Extent3d { width: pool.width, height: pool.height, depth_or_array_layers: 1 };
        let layout = wgpu::ImageDataLayout { offset: 0, bytes_per_row: Some(pool.padded_bpr), rows_per_image: Some(pool.height) };
        for (tex, rb) in [
            (&pool.tex_alb, &pool.rb_alb),
            (&pool.tex_nrm, &pool.rb_nrm),
            (&pool.tex_dep, &pool.rb_dep),
            (&pool.tex_mat, &pool.rb_mat),
        ] {
            enc.copy_texture_to_buffer(
                wgpu::ImageCopyTexture { texture: tex, mip_level: 0, origin: wgpu::Origin3d::ZERO, aspect: wgpu::TextureAspect::All },
                wgpu::ImageCopyBuffer { buffer: rb, layout },
                ext,
            );
        }
        self.queue.submit(Some(enc.finish()));
        let unpadded_bpr = (pool.width * 4) as usize;
        let read_rb = |rb: &wgpu::Buffer| -> Result<Vec<u8>, String> {
            let slice = rb.slice(..);
            let (tx, rx) = std::sync::mpsc::channel();
            slice.map_async(wgpu::MapMode::Read, move |r| { let _ = tx.send(r); });
            self.device.poll(wgpu::Maintain::Wait);
            rx.recv().map_err(|e| e.to_string())?.map_err(|e| format!("{e:?}"))?;
            let data = slice.get_mapped_range();
            let mut out = Vec::with_capacity(unpadded_bpr * pool.height as usize);
            for row in 0..pool.height as usize {
                let start = row * pool.padded_bpr as usize;
                out.extend_from_slice(&data[start..start + unpadded_bpr]);
            }
            drop(data);
            rb.unmap();
            Ok(out)
        };
        Ok(GBufferFrame {
            width: pool.width,
            height: pool.height,
            albedo_rgba: read_rb(&pool.rb_alb)?,
            normal_rgba: read_rb(&pool.rb_nrm)?,
            depth_motion_rgba: read_rb(&pool.rb_dep)?,
            material_id_rgba: read_rb(&pool.rb_mat)?,
        })
    }

    /// Upload an RGBA8 PBR texture atlas once into retained GPU VRAM.
    pub fn upload_rgba_atlas(&self, width: u32, height: u32, rgba: &[u8]) -> Result<GpuTextureAtlas, String> {
        if width == 0 || height == 0 {
            return Err("upload_rgba_atlas requires non-zero dimensions".into());
        }
        let expected = (width as usize).checked_mul(height as usize).and_then(|n| n.checked_mul(4)).ok_or("atlas size overflow")?;
        if rgba.len() != expected {
            return Err(format!("upload_rgba_atlas byte len {} != expected {}", rgba.len(), expected));
        }
        let texture = self.device.create_texture(&wgpu::TextureDescriptor {
            label: Some("pbr_albedo_atlas"),
            size: wgpu::Extent3d { width, height, depth_or_array_layers: 1 },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba8Unorm,
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
            view_formats: &[],
        });
        self.queue.write_texture(
            wgpu::ImageCopyTexture {
                texture: &texture,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            rgba,
            wgpu::ImageDataLayout {
                offset: 0,
                bytes_per_row: Some(width * 4),
                rows_per_image: Some(height),
            },
            wgpu::Extent3d { width, height, depth_or_array_layers: 1 },
        );
        let view = texture.create_view(&wgpu::TextureViewDescriptor::default());
        let sampler = self.device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("pbr_atlas_sampler"),
            address_mode_u: wgpu::AddressMode::ClampToEdge,
            address_mode_v: wgpu::AddressMode::ClampToEdge,
            address_mode_w: wgpu::AddressMode::ClampToEdge,
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            mipmap_filter: wgpu::FilterMode::Nearest,
            ..Default::default()
        });
        Ok(GpuTextureAtlas { texture, view, sampler, width, height })
    }

    /// Render a retained `GpuMeshHandle` with hardware-sampled PBR `GpuTextureAtlas`, GGX specular, and triplanar micro-detail.
    pub fn render_retained_pbr_mesh(
        &self,
        pool: &FrameSurfacePool,
        mesh: &GpuMeshHandle,
        atlas: &GpuTextureAtlas,
        uniforms: &FrameUniforms,
    ) -> Result<GBufferFrame, String> {
        self.queue.write_buffer(&pool.ubuf, 0, bytemuck::bytes_of(uniforms));
        let shadow_uniforms = ShadowUniforms {
            light_view_proj: compute_shadow_light_view_proj(uniforms.sun_dir_tod[..3].try_into().unwrap_or([0.0, 1.0, 0.0])),
            anim_params: *self.anim_params.lock().unwrap_or_else(|e| e.into_inner()),
        };
        self.queue.write_buffer(&self.shadow_ubuf, 0, bytemuck::bytes_of(&shadow_uniforms));
        let shadow_bg = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("shadow_bg"),
            layout: &self.shadow_bgl,
            entries: &[wgpu::BindGroupEntry { binding: 0, resource: self.shadow_ubuf.as_entire_binding() }],
        });
        let pbr_bg = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("pool_pbr_bg"),
            layout: &self.pbr_bgl,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: pool.ubuf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: wgpu::BindingResource::TextureView(&atlas.view) },
                wgpu::BindGroupEntry { binding: 2, resource: wgpu::BindingResource::Sampler(&atlas.sampler) },
                wgpu::BindGroupEntry { binding: 3, resource: self.shadow_ubuf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 4, resource: wgpu::BindingResource::TextureView(&self.shadow_view) },
                wgpu::BindGroupEntry { binding: 5, resource: wgpu::BindingResource::Sampler(&self.shadow_sampler) },
            ],
        });
        let mut enc = self.device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("pool_pbr_enc"),
        });
        // Shadow depth pass FIRST (1024x1024), same encoder.
        {
            let mut sp = enc.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("shadow_depth_pass"),
                color_attachments: &[],
                depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                    view: &self.shadow_view,
                    depth_ops: Some(wgpu::Operations { load: wgpu::LoadOp::Clear(1.0), store: wgpu::StoreOp::Store }),
                    stencil_ops: None,
                }),
                timestamp_writes: None,
                occlusion_query_set: None,
            });
            sp.set_pipeline(&self.shadow_pipeline);
            sp.set_bind_group(0, &shadow_bg, &[]);
            sp.set_vertex_buffer(0, mesh.vbuf.slice(..));
            sp.set_index_buffer(mesh.ibuf.slice(..), wgpu::IndexFormat::Uint32);
            sp.draw_indexed(0..mesh.index_count, 0, 0..1);
        }
        {
            let mut rp = enc.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("pool_pbr_pass"),
                color_attachments: &[
                    Some(wgpu::RenderPassColorAttachment {
                        view: &pool.v_alb,
                        resolve_target: None,
                        ops: wgpu::Operations { load: wgpu::LoadOp::Clear(wgpu::Color { r: 0.11, g: 0.30, b: 0.54, a: 1.0 }), store: wgpu::StoreOp::Store },
                    }),
                    Some(wgpu::RenderPassColorAttachment {
                        view: &pool.v_nrm,
                        resolve_target: None,
                        ops: wgpu::Operations { load: wgpu::LoadOp::Clear(wgpu::Color { r: 0.5, g: 0.5, b: 1.0, a: 1.0 }), store: wgpu::StoreOp::Store },
                    }),
                    Some(wgpu::RenderPassColorAttachment {
                        view: &pool.v_dep,
                        resolve_target: None,
                        ops: wgpu::Operations { load: wgpu::LoadOp::Clear(wgpu::Color { r: 1.0, g: 0.5, b: 0.5, a: 1.0 }), store: wgpu::StoreOp::Store },
                    }),
                    Some(wgpu::RenderPassColorAttachment {
                        view: &pool.v_mat,
                        resolve_target: None,
                        ops: wgpu::Operations { load: wgpu::LoadOp::Clear(wgpu::Color { r: 0.0, g: 0.0, b: 0.0, a: 1.0 }), store: wgpu::StoreOp::Store },
                    }),
                ],
                depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                    view: &pool.v_z,
                    depth_ops: Some(wgpu::Operations { load: wgpu::LoadOp::Clear(1.0), store: wgpu::StoreOp::Store }),
                    stencil_ops: None,
                }),
                timestamp_writes: None,
                occlusion_query_set: None,
            });
            rp.set_pipeline(&self.pbr_pipeline);
            rp.set_bind_group(0, &pbr_bg, &[]);
            rp.set_vertex_buffer(0, mesh.vbuf.slice(..));
            rp.set_index_buffer(mesh.ibuf.slice(..), wgpu::IndexFormat::Uint32);
            rp.draw_indexed(0..mesh.index_count, 0, 0..1);
        }
        let ext = wgpu::Extent3d { width: pool.width, height: pool.height, depth_or_array_layers: 1 };
        let layout = wgpu::ImageDataLayout { offset: 0, bytes_per_row: Some(pool.padded_bpr), rows_per_image: Some(pool.height) };
        for (tex, rb) in [
            (&pool.tex_alb, &pool.rb_alb),
            (&pool.tex_nrm, &pool.rb_nrm),
            (&pool.tex_dep, &pool.rb_dep),
            (&pool.tex_mat, &pool.rb_mat),
        ] {
            enc.copy_texture_to_buffer(
                wgpu::ImageCopyTexture { texture: tex, mip_level: 0, origin: wgpu::Origin3d::ZERO, aspect: wgpu::TextureAspect::All },
                wgpu::ImageCopyBuffer { buffer: rb, layout },
                ext,
            );
        }
        self.queue.submit(Some(enc.finish()));
        let unpadded_bpr = (pool.width * 4) as usize;
        let read_rb = |rb: &wgpu::Buffer| -> Result<Vec<u8>, String> {
            let slice = rb.slice(..);
            let (tx, rx) = std::sync::mpsc::channel();
            slice.map_async(wgpu::MapMode::Read, move |r| { let _ = tx.send(r); });
            self.device.poll(wgpu::Maintain::Wait);
            rx.recv().map_err(|e| e.to_string())?.map_err(|e| format!("{e:?}"))?;
            let data = slice.get_mapped_range();
            let mut out = Vec::with_capacity(unpadded_bpr * pool.height as usize);
            for row in 0..pool.height as usize {
                let start = row * pool.padded_bpr as usize;
                out.extend_from_slice(&data[start..start + unpadded_bpr]);
            }
            drop(data);
            rb.unmap();
            Ok(out)
        };
        Ok(GBufferFrame {
            width: pool.width,
            height: pool.height,
            albedo_rgba: read_rb(&pool.rb_alb)?,
            normal_rgba: read_rb(&pool.rb_nrm)?,
            depth_motion_rgba: read_rb(&pool.rb_dep)?,
            material_id_rgba: read_rb(&pool.rb_mat)?,
        })
    }

    /// Single-encoder zero-allocation GPU path writing directly into caller-provided `dst`
    /// (e.g. a pre-faulted `/dev/shm` mmap ring slot). Caches the 1024x1024 shadow depth map
    /// across frames whenever `(mesh, sun_dir)` is unchanged. Returns `Ok(shadow_cached)`.
    #[allow(clippy::too_many_arguments)]
    pub fn render_retained_pbr_mesh_packed_gpu_into(
        &self,
        pool: &FrameSurfacePool,
        mesh: &GpuMeshHandle,
        atlas: &GpuTextureAtlas,
        uniforms: &FrameUniforms,
        yaw: f32,
        pitch: f32,
        pano: &GpuPanoTexture,
        shadow_ao_qtr: Option<(&[u8], u32, u32)>,
        season_code: u32,
        dst: &mut [u8],
    ) -> Result<bool, String> {
        let packed_bytes = (pool.width as usize)
            .checked_mul(pool.height as usize)
            .and_then(|v| v.checked_mul(12))
            .ok_or("packed_gpu size overflow")?;
        if dst.len() < packed_bytes {
            return Err(format!("packed_gpu dst too small: {} < {}", dst.len(), packed_bytes));
        }
        let sun = [uniforms.sun_dir_tod[0], uniforms.sun_dir_tod[1], uniforms.sun_dir_tod[2]];
        let shadow_key = (
            mesh as *const GpuMeshHandle as usize,
            [sun[0].to_bits(), sun[1].to_bits(), sun[2].to_bits()],
        );
        let shadow_cached = self
            .shadow_cache_key
            .lock()
            .map(|g| *g == Some(shadow_key))
            .unwrap_or(false);
        let shadow_u = ShadowUniforms {
            light_view_proj: compute_shadow_light_view_proj(sun),
            anim_params: *self.anim_params.lock().unwrap_or_else(|e| e.into_inner()),
        };
        self.queue.write_buffer(&self.shadow_ubuf, 0, bytemuck::bytes_of(&shadow_u));

        let pool_ptr = pool as *const FrameSurfacePool as usize;
        let (sw_w, sw_h, has_sao): (u32, u32, u32) = match shadow_ao_qtr {
            Some((b, sw, sh))
                if sw > 0
                    && sh > 0
                    && (sw as usize) * (sh as usize) * 4 <= pool.sao_cap_bytes
                    && b.len() >= (sw as usize) * (sh as usize) * 4 =>
            {
                let nbytes = (sw as usize) * (sh as usize) * 4;
                let sk = (pool_ptr, b.as_ptr() as usize, nbytes, sw, sh);
                let sao_hit = self
                    .sao_cache_key
                    .lock()
                    .map(|g| *g == Some(sk))
                    .unwrap_or(false);
                if !sao_hit {
                    self.queue.write_buffer(&pool.b_sao_buf, 0, &b[..nbytes]);
                    if let Ok(mut g) = self.sao_cache_key.lock() {
                        *g = Some(sk);
                    }
                }
                (sw, sh, 1u32)
            }
            _ => (1u32, 1u32, 0u32),
        };
        let sky_u = SkyCompUniforms {
            width: pool.width,
            height: pool.height,
            sw_w,
            sw_h,
            yaw,
            pitch,
            season_code,
            has_shadow_ao: has_sao,
        };
        self.queue.write_buffer(&pool.ubuf, 0, bytemuck::bytes_of(uniforms));
        self.queue.write_buffer(&pool.b_sky_ubuf, 0, bytemuck::bytes_of(&sky_u));

        let pbr_bg = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("pool_pbr_bg_packed"),
            layout: &self.pbr_bgl,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: pool.ubuf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: wgpu::BindingResource::TextureView(&atlas.view) },
                wgpu::BindGroupEntry { binding: 2, resource: wgpu::BindingResource::Sampler(&atlas.sampler) },
                wgpu::BindGroupEntry { binding: 3, resource: self.shadow_ubuf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 4, resource: wgpu::BindingResource::TextureView(&self.shadow_view) },
                wgpu::BindGroupEntry { binding: 5, resource: wgpu::BindingResource::Sampler(&self.shadow_sampler) },
            ],
        });
        let pack_bg = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("pool_sky_pack_bg"),
            layout: &self.sky_pack_bgl,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: pool.b_sky_ubuf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: wgpu::BindingResource::TextureView(&pool.v_alb) },
                wgpu::BindGroupEntry { binding: 2, resource: wgpu::BindingResource::TextureView(&pool.v_nrm) },
                wgpu::BindGroupEntry { binding: 3, resource: wgpu::BindingResource::TextureView(&pool.v_dep) },
                wgpu::BindGroupEntry { binding: 4, resource: wgpu::BindingResource::TextureView(&pool.v_mat) },
                wgpu::BindGroupEntry { binding: 5, resource: wgpu::BindingResource::TextureView(&pano.view) },
                wgpu::BindGroupEntry { binding: 6, resource: wgpu::BindingResource::Sampler(&self.pano_sampler) },
                wgpu::BindGroupEntry { binding: 7, resource: pool.b_sao_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 8, resource: pool.b_packed_out.as_entire_binding() },
            ],
        });

        let mut enc = self.device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("pool_single_enc_packed"),
        });
        if !shadow_cached {
            let mut sp = enc.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("pool_shadow_pass_packed"),
                color_attachments: &[],
                depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                    view: &self.shadow_view,
                    depth_ops: Some(wgpu::Operations { load: wgpu::LoadOp::Clear(1.0), store: wgpu::StoreOp::Store }),
                    stencil_ops: None,
                }),
                timestamp_writes: None,
                occlusion_query_set: None,
            });
            sp.set_pipeline(&self.shadow_pipeline);
            sp.set_bind_group(0, &self.shadow_bg, &[]);
            sp.set_vertex_buffer(0, mesh.vbuf.slice(..));
            sp.set_index_buffer(mesh.ibuf.slice(..), wgpu::IndexFormat::Uint32);
            sp.draw_indexed(0..mesh.index_count, 0, 0..1);
        }
        {
            let mut rp = enc.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("pool_pbr_pass_packed"),
                color_attachments: &[
                    Some(wgpu::RenderPassColorAttachment {
                        view: &pool.v_alb,
                        resolve_target: None,
                        ops: wgpu::Operations { load: wgpu::LoadOp::Clear(wgpu::Color { r: 0.11, g: 0.30, b: 0.54, a: 1.0 }), store: wgpu::StoreOp::Store },
                    }),
                    Some(wgpu::RenderPassColorAttachment {
                        view: &pool.v_nrm,
                        resolve_target: None,
                        ops: wgpu::Operations { load: wgpu::LoadOp::Clear(wgpu::Color { r: 0.5, g: 0.5, b: 1.0, a: 1.0 }), store: wgpu::StoreOp::Store },
                    }),
                    Some(wgpu::RenderPassColorAttachment {
                        view: &pool.v_dep,
                        resolve_target: None,
                        ops: wgpu::Operations { load: wgpu::LoadOp::Clear(wgpu::Color { r: 1.0, g: 0.5, b: 0.5, a: 1.0 }), store: wgpu::StoreOp::Store },
                    }),
                    Some(wgpu::RenderPassColorAttachment {
                        view: &pool.v_mat,
                        resolve_target: None,
                        ops: wgpu::Operations { load: wgpu::LoadOp::Clear(wgpu::Color { r: 0.0, g: 0.0, b: 0.0, a: 1.0 }), store: wgpu::StoreOp::Store },
                    }),
                ],
                depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                    view: &pool.v_z,
                    depth_ops: Some(wgpu::Operations { load: wgpu::LoadOp::Clear(1.0), store: wgpu::StoreOp::Store }),
                    stencil_ops: None,
                }),
                timestamp_writes: None,
                occlusion_query_set: None,
            });
            rp.set_pipeline(&self.pbr_pipeline);
            rp.set_bind_group(0, &pbr_bg, &[]);
            rp.set_vertex_buffer(0, mesh.vbuf.slice(..));
            rp.set_index_buffer(mesh.ibuf.slice(..), wgpu::IndexFormat::Uint32);
            rp.draw_indexed(0..mesh.index_count, 0, 0..1);
        }
        {
            let mut cp = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("pool_sky_pack_pass"),
                timestamp_writes: None,
            });
            cp.set_pipeline(&self.sky_pack_pipeline);
            cp.set_bind_group(0, &pack_bg, &[]);
            cp.dispatch_workgroups(pool.width.div_ceil(16), pool.height.div_ceil(16), 1);
        }
        enc.copy_buffer_to_buffer(&pool.b_packed_out, 0, &pool.rb_packed, 0, packed_bytes as u64);
        self.queue.submit(Some(enc.finish()));
        if !shadow_cached {
            if let Ok(mut g) = self.shadow_cache_key.lock() {
                *g = Some(shadow_key);
            }
        }

        let slice = pool.rb_packed.slice(..packed_bytes as u64);
        let (tx, rx) = std::sync::mpsc::channel();
        slice.map_async(wgpu::MapMode::Read, move |r| { let _ = tx.send(r); });
        self.device.poll(wgpu::Maintain::Wait);
        rx.recv().map_err(|e| e.to_string())?.map_err(|e| format!("{e:?}"))?;
        let data = slice.get_mapped_range();
        dst[..packed_bytes].copy_from_slice(&data[..packed_bytes]);
        drop(data);
        pool.rb_packed.unmap();
        Ok(shadow_cached)
    }

    /// Single-encoder zero-allocation GPU path returning an owned `Vec<u8>` (`width * height * 12` bytes).
    #[allow(clippy::too_many_arguments)]
    pub fn render_retained_pbr_mesh_packed_gpu(
        &self,
        pool: &FrameSurfacePool,
        mesh: &GpuMeshHandle,
        atlas: &GpuTextureAtlas,
        uniforms: &FrameUniforms,
        yaw: f32,
        pitch: f32,
        pano: &GpuPanoTexture,
        shadow_ao_qtr: Option<(&[u8], u32, u32)>,
        season_code: u32,
    ) -> Result<Vec<u8>, String> {
        let packed_bytes = (pool.width as usize)
            .checked_mul(pool.height as usize)
            .and_then(|v| v.checked_mul(12))
            .ok_or("packed_gpu size overflow")?;
        let mut out = vec![0u8; packed_bytes];
        self.render_retained_pbr_mesh_packed_gpu_into(
            pool,
            mesh,
            atlas,
            uniforms,
            yaw,
            pitch,
            pano,
            shadow_ao_qtr,
            season_code,
            &mut out,
        )?;
        Ok(out)
    }

    /// Upload a 360-degree equirectangular RGB8 panorama to GPU memory once per (world, season).
    pub fn upload_pano_rgb(&self, width: u32, height: u32, rgb: &[u8]) -> Result<GpuPanoTexture, String> {
        if width == 0 || height == 0 || width > 2048 || height > 2048 {
            return Err(format!("invalid pano dimensions {width}x{height}"));
        }
        let npx = (width as usize).checked_mul(height as usize).ok_or("pano dim overflow")?;
        if rgb.len() < npx.checked_mul(3).ok_or("pano rgb overflow")? {
            return Err("pano rgb slice too short".into());
        }
        let mut rgba = Vec::with_capacity(npx * 4);
        for i in 0..npx {
            rgba.push(rgb[i * 3]);
            rgba.push(rgb[i * 3 + 1]);
            rgba.push(rgb[i * 3 + 2]);
            rgba.push(255u8);
        }
        let tex = self.device.create_texture(&wgpu::TextureDescriptor {
            label: Some("pano-skybox-tex"),
            size: wgpu::Extent3d { width, height, depth_or_array_layers: 1 },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba8Unorm,
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
            view_formats: &[],
        });
        self.queue.write_texture(
            wgpu::ImageCopyTexture {
                texture: &tex,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            &rgba,
            wgpu::ImageDataLayout {
                offset: 0,
                bytes_per_row: Some(width * 4),
                rows_per_image: Some(height),
            },
            wgpu::Extent3d { width, height, depth_or_array_layers: 1 },
        );
        let view = tex.create_view(&wgpu::TextureViewDescriptor::default());
        Ok(GpuPanoTexture { width, height, tex, view })
    }

    /// Composite 360-degree panorama skybox, Fresnel water reflections, and quarter-res ray shadow/AO
    /// directly on the GPU via `@compute @workgroup_size(16, 16)` in <0.3ms.
    #[allow(clippy::too_many_arguments)]
    pub fn composite_sky_gpu(
        &self,
        albedo_rgba: &mut [u8],
        depth_motion_rgba: &[u8],
        material_id_rgba: &[u8],
        width: u32,
        height: u32,
        yaw: f32,
        pitch: f32,
        pano: &GpuPanoTexture,
        shadow_ao_qtr: Option<(&[u8], u32, u32)>,
        season_code: u32,
    ) -> Result<(), String> {
        if width == 0 || height == 0 {
            return Err("composite_sky_gpu requires non-zero dimensions".into());
        }
        let n = (width as usize).checked_mul(height as usize).ok_or("sky comp dim overflow")?;
        let want = n.checked_mul(4).ok_or("sky comp byte overflow")?;
        if albedo_rgba.len() < want || depth_motion_rgba.len() < want || material_id_rgba.len() < want {
            return Err("composite_sky_gpu input buffer too small".into());
        }
        let (sao_bytes, sw_w, sw_h, has_sao): (&[u8], u32, u32, u32) = match shadow_ao_qtr {
            Some((b, sw, sh)) if sw > 0 && sh > 0 && b.len() >= (sw as usize) * (sh as usize) * 4 => (b, sw, sh, 1u32),
            _ => (&[255u8, 255u8, 255u8, 255u8], 1u32, 1u32, 0u32),
        };
        let params = SkyCompUniforms {
            width,
            height,
            sw_w,
            sw_h,
            yaw,
            pitch,
            season_code,
            has_shadow_ao: has_sao,
        };
        let ubuf = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("sky_comp_u"),
            size: std::mem::size_of::<SkyCompUniforms>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        self.queue.write_buffer(&ubuf, 0, bytemuck::bytes_of(&params));
        let b_alb = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("sky_comp_alb"),
            size: want as u64,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        self.queue.write_buffer(&b_alb, 0, &albedo_rgba[..want]);
        let make_ro = |label: &str, bytes: &[u8]| {
            let b = self.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some(label),
                size: bytes.len().max(4) as u64,
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            self.queue.write_buffer(&b, 0, bytes);
            b
        };
        let b_dep = make_ro("sky_comp_dep", &depth_motion_rgba[..want]);
        let b_mat = make_ro("sky_comp_mat", &material_id_rgba[..want]);
        let b_sao = make_ro("sky_comp_sao", &sao_bytes[..(sw_w as usize * sw_h as usize * 4)]);
        let b_rb = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("sky_comp_rb"),
            size: want as u64,
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });
        let bg = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("sky_comp_bg"),
            layout: &self.sky_comp_bgl,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: ubuf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: b_alb.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 2, resource: b_dep.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 3, resource: b_mat.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 4, resource: b_sao.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 5, resource: wgpu::BindingResource::TextureView(&pano.view) },
                wgpu::BindGroupEntry { binding: 6, resource: wgpu::BindingResource::Sampler(&self.pano_sampler) },
            ],
        });
        let mut enc = self.device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("sky_comp_enc"),
        });
        {
            let mut cp = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("sky_comp_pass"),
                timestamp_writes: None,
            });
            cp.set_pipeline(&self.sky_comp_pipeline);
            cp.set_bind_group(0, &bg, &[]);
            cp.dispatch_workgroups(width.div_ceil(16), height.div_ceil(16), 1);
        }
        enc.copy_buffer_to_buffer(&b_alb, 0, &b_rb, 0, want as u64);
        self.queue.submit(Some(enc.finish()));
        let slice = b_rb.slice(..);
        let (tx, rx) = std::sync::mpsc::channel();
        slice.map_async(wgpu::MapMode::Read, move |r| { let _ = tx.send(r); });
        self.device.poll(wgpu::Maintain::Wait);
        rx.recv().map_err(|e| e.to_string())?.map_err(|e| format!("{e:?}"))?;
        let data = slice.get_mapped_range();
        albedo_rgba[..want].copy_from_slice(&data[..want]);
        drop(data);
        b_rb.unmap();
        Ok(())
    }

    /// Execute hardware WGSL `@compute` ACES Filmic + Glass/Water Specular Optics pass on GPU.
    pub fn run_gpu_aces_optics_compute(
        &self,
        width: u32,
        height: u32,
        sensory_rgba: &[u8],
        raw_rgba: &[u8],
        material_id_rgba: &[u8],
        crt_scanlines: bool,
    ) -> Result<Vec<u8>, String> {
        if width == 0 || height == 0 {
            return Err("run_gpu_aces_optics_compute requires non-zero dimensions".into());
        }
        let n = (width as usize).checked_mul(height as usize).ok_or("optics compute dim overflow")?;
        let want = n.checked_mul(4).ok_or("optics compute byte size overflow")?;
        if sensory_rgba.len() < want || raw_rgba.len() < want || material_id_rgba.len() < want {
            return Err("run_gpu_aces_optics_compute input buffer too small".into());
        }
        let params = OpticsParamsUniform {
            width,
            height,
            crt_scanlines: if crt_scanlines { 1 } else { 0 },
            _pad: 0,
        };
        let pbuf = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("optics_params"),
            size: std::mem::size_of::<OpticsParamsUniform>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        self.queue.write_buffer(&pbuf, 0, bytemuck::bytes_of(&params));
        let make_ro = |label: &str, bytes: &[u8]| {
            let b = self.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some(label),
                size: want as u64,
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            self.queue.write_buffer(&b, 0, &bytes[..want]);
            b
        };
        let b_sens = make_ro("optics_sens", sensory_rgba);
        let b_raw = make_ro("optics_raw", raw_rgba);
        let b_mat = make_ro("optics_mat", material_id_rgba);
        let b_out = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("optics_out"),
            size: want as u64,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let b_rb = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("optics_rb"),
            size: want as u64,
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });
        let bg = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("optics_bg"),
            layout: &self.optics_bgl,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: pbuf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: b_sens.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 2, resource: b_raw.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 3, resource: b_mat.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 4, resource: b_out.as_entire_binding() },
            ],
        });
        let mut enc = self.device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("optics_enc"),
        });
        {
            let mut cp = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("optics_pass"),
                timestamp_writes: None,
            });
            cp.set_pipeline(&self.optics_compute_pipeline);
            cp.set_bind_group(0, &bg, &[]);
            cp.dispatch_workgroups(width.div_ceil(8), height.div_ceil(8), 1);
        }
        enc.copy_buffer_to_buffer(&b_out, 0, &b_rb, 0, want as u64);
        self.queue.submit(Some(enc.finish()));
        let slice = b_rb.slice(..);
        let (tx, rx) = std::sync::mpsc::channel();
        slice.map_async(wgpu::MapMode::Read, move |r| { let _ = tx.send(r); });
        self.device.poll(wgpu::Maintain::Wait);
        rx.recv().map_err(|e| e.to_string())?.map_err(|e| format!("{e:?}"))?;
        let data = slice.get_mapped_range();
        let out = data[..want].to_vec();
        drop(data);
        b_rb.unmap();
        Ok(out)
    }

    pub fn render_mesh(
        &self,
        width: u32,
        height: u32,
        vertices: &[Vertex3D],
        indices: &[u32],
        uniforms: &FrameUniforms,
    ) -> Result<GBufferFrame, String> {
        if vertices.is_empty() || indices.is_empty() {
            return Err("invalid render_mesh dimensions or empty geometry".into());
        }
        self.render_hybrid_mesh_and_splats(width, height, vertices, indices, &[], uniforms)
    }

    pub fn render_hybrid_mesh_and_splats(
        &self,
        width: u32,
        height: u32,
        vertices: &[Vertex3D],
        indices: &[u32],
        splats: &[GaussianSplat3D],
        uniforms: &FrameUniforms,
    ) -> Result<GBufferFrame, String> {
        let has_mesh = !vertices.is_empty() && !indices.is_empty();
        let has_splats = !splats.is_empty();
        if width == 0 || height == 0 || (!has_mesh && !has_splats) {
            return Err("invalid render_hybrid_mesh_and_splats dimensions or empty geometry".into());
        }

        let make_color_tex = |label: &str| {
            self.device.create_texture(&wgpu::TextureDescriptor {
                label: Some(label),
                size: wgpu::Extent3d { width, height, depth_or_array_layers: 1 },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: wgpu::TextureFormat::Rgba8Unorm,
                usage: wgpu::TextureUsages::RENDER_ATTACHMENT
                    | wgpu::TextureUsages::COPY_SRC
                    | wgpu::TextureUsages::TEXTURE_BINDING,
                view_formats: &[],
            })
        };
        let tex_alb = make_color_tex("gbuf_albedo");
        let tex_nrm = make_color_tex("gbuf_normal");
        let tex_dep = make_color_tex("gbuf_depth_motion");
        let tex_mat = make_color_tex("gbuf_material_id");
        let tex_z = self.device.create_texture(&wgpu::TextureDescriptor {
            label: Some("gbuf_z"),
            size: wgpu::Extent3d { width, height, depth_or_array_layers: 1 },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Depth32Float,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
            view_formats: &[],
        });

        let mesh_bufs = if has_mesh {
            let vbuf = self.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("gbuf_vbuf"),
                size: (std::mem::size_of_val(vertices)) as u64,
                usage: wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            self.queue.write_buffer(&vbuf, 0, bytemuck::cast_slice(vertices));
            let ibuf = self.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("gbuf_ibuf"),
                size: (std::mem::size_of_val(indices)) as u64,
                usage: wgpu::BufferUsages::INDEX | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            self.queue.write_buffer(&ibuf, 0, bytemuck::cast_slice(indices));
            Some((vbuf, ibuf, indices.len() as u32))
        } else {
            None
        };

        let splat_bufs = if has_splats {
            let cam_pos = [uniforms.cam_pos_far[0], uniforms.cam_pos_far[1], uniforms.cam_pos_far[2]];
            let (sverts, sidx) = expand_splats_to_billboards(splats, cam_pos);
            let svbuf = self.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("gbuf_splat_vbuf"),
                size: (std::mem::size_of_val(sverts.as_slice())) as u64,
                usage: wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            self.queue.write_buffer(&svbuf, 0, bytemuck::cast_slice(&sverts));
            let sibuf = self.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("gbuf_splat_ibuf"),
                size: (std::mem::size_of_val(sidx.as_slice())) as u64,
                usage: wgpu::BufferUsages::INDEX | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            self.queue.write_buffer(&sibuf, 0, bytemuck::cast_slice(&sidx));
            Some((svbuf, sibuf, sidx.len() as u32))
        } else {
            None
        };

        let ubuf = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("gbuf_ubuf"),
            size: std::mem::size_of::<FrameUniforms>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        self.queue.write_buffer(&ubuf, 0, bytemuck::bytes_of(uniforms));

        let bg = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("gbuf_bg"),
            layout: &self.bgl,
            entries: &[wgpu::BindGroupEntry { binding: 0, resource: ubuf.as_entire_binding() }],
        });

        let v_alb = tex_alb.create_view(&wgpu::TextureViewDescriptor::default());
        let v_nrm = tex_nrm.create_view(&wgpu::TextureViewDescriptor::default());
        let v_dep = tex_dep.create_view(&wgpu::TextureViewDescriptor::default());
        let v_mat = tex_mat.create_view(&wgpu::TextureViewDescriptor::default());
        let v_z = tex_z.create_view(&wgpu::TextureViewDescriptor::default());

        let mut enc = self.device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("gbuf_enc"),
        });
        {
            let mut rp = enc.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("gbuf_pass"),
                color_attachments: &[
                    Some(wgpu::RenderPassColorAttachment {
                        view: &v_alb,
                        resolve_target: None,
                        ops: wgpu::Operations { load: wgpu::LoadOp::Clear(wgpu::Color { r: 0.11, g: 0.30, b: 0.54, a: 1.0 }), store: wgpu::StoreOp::Store },
                    }),
                    Some(wgpu::RenderPassColorAttachment {
                        view: &v_nrm,
                        resolve_target: None,
                        ops: wgpu::Operations { load: wgpu::LoadOp::Clear(wgpu::Color { r: 0.5, g: 0.5, b: 1.0, a: 1.0 }), store: wgpu::StoreOp::Store },
                    }),
                    Some(wgpu::RenderPassColorAttachment {
                        view: &v_dep,
                        resolve_target: None,
                        ops: wgpu::Operations { load: wgpu::LoadOp::Clear(wgpu::Color { r: 1.0, g: 0.5, b: 0.5, a: 1.0 }), store: wgpu::StoreOp::Store },
                    }),
                    Some(wgpu::RenderPassColorAttachment {
                        view: &v_mat,
                        resolve_target: None,
                        ops: wgpu::Operations { load: wgpu::LoadOp::Clear(wgpu::Color { r: 0.0, g: 0.0, b: 0.0, a: 1.0 }), store: wgpu::StoreOp::Store },
                    }),
                ],
                depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                    view: &v_z,
                    depth_ops: Some(wgpu::Operations { load: wgpu::LoadOp::Clear(1.0), store: wgpu::StoreOp::Store }),
                    stencil_ops: None,
                }),
                timestamp_writes: None,
                occlusion_query_set: None,
            });
            if let Some((ref vbuf, ref ibuf, n_idx)) = mesh_bufs {
                rp.set_pipeline(&self.pipeline);
                rp.set_bind_group(0, &bg, &[]);
                rp.set_vertex_buffer(0, vbuf.slice(..));
                rp.set_index_buffer(ibuf.slice(..), wgpu::IndexFormat::Uint32);
                rp.draw_indexed(0..n_idx, 0, 0..1);
            }
            if let Some((ref svbuf, ref sibuf, n_sidx)) = splat_bufs {
                rp.set_pipeline(&self.splat_pipeline);
                rp.set_bind_group(0, &bg, &[]);
                rp.set_vertex_buffer(0, svbuf.slice(..));
                rp.set_index_buffer(sibuf.slice(..), wgpu::IndexFormat::Uint32);
                rp.draw_indexed(0..n_sidx, 0, 0..1);
            }
        }

        let unpadded_bpr = width * 4;
        let align = wgpu::COPY_BYTES_PER_ROW_ALIGNMENT;
        let padded_bpr = unpadded_bpr.div_ceil(align) * align;
        let copy_size = (padded_bpr * height) as u64;

        let make_readback = |label: &str| {
            self.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some(label),
                size: copy_size,
                usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
                mapped_at_creation: false,
            })
        };
        let rb_alb = make_readback("rb_alb");
        let rb_nrm = make_readback("rb_nrm");
        let rb_dep = make_readback("rb_dep");
        let rb_mat = make_readback("rb_mat");

        for (tex, rb) in [(&tex_alb, &rb_alb), (&tex_nrm, &rb_nrm), (&tex_dep, &rb_dep), (&tex_mat, &rb_mat)] {
            enc.copy_texture_to_buffer(
                wgpu::ImageCopyTexture { texture: tex, mip_level: 0, origin: wgpu::Origin3d::ZERO, aspect: wgpu::TextureAspect::All },
                wgpu::ImageCopyBuffer { buffer: rb, layout: wgpu::ImageDataLayout { offset: 0, bytes_per_row: Some(padded_bpr), rows_per_image: Some(height) } },
                wgpu::Extent3d { width, height, depth_or_array_layers: 1 },
            );
        }

        self.queue.submit(Some(enc.finish()));

        let read_buf = |rb: &wgpu::Buffer| -> Result<Vec<u8>, String> {
            let slice = rb.slice(..);
            let (tx, rx) = std::sync::mpsc::channel();
            slice.map_async(wgpu::MapMode::Read, move |r| { let _ = tx.send(r); });
            self.device.poll(wgpu::Maintain::Wait);
            rx.recv().map_err(|e| e.to_string())?.map_err(|e| format!("{e:?}"))?;
            let data = slice.get_mapped_range();
            let mut out = Vec::with_capacity((width * height * 4) as usize);
            for row in 0..height as usize {
                let start = row * padded_bpr as usize;
                out.extend_from_slice(&data[start..start + unpadded_bpr as usize]);
            }
            drop(data);
            rb.unmap();
            Ok(out)
        };

        Ok(GBufferFrame {
            width,
            height,
            albedo_rgba: read_buf(&rb_alb)?,
            normal_rgba: read_buf(&rb_nrm)?,
            depth_motion_rgba: read_buf(&rb_dep)?,
            material_id_rgba: read_buf(&rb_mat)?,
        })
    }
}

/// Deterministic ACES filmic optics pass with specular preservation.
/// Blends raw hardware speculars for mirror_water / transparent_glass
/// material_id pixels, then applies ACES tone mapping (and optional CRT
/// odd-row darkening) to the result. Alpha is preserved from sensory.
pub fn apply_aces_optics_rgba(
    sensory_rgba: &[u8],
    raw_rgba: &[u8],
    material_id_rgba: &[u8],
    crt_scanlines: bool,
    width: u32,
    height: u32,
) -> Result<Vec<u8>, String> {
    if width == 0 || height == 0 {
        return Err("apply_aces_optics_rgba: width and height must be > 0".to_string());
    }
    let pixel_count = (width as usize)
        .checked_mul(height as usize)
        .ok_or("apply_aces_optics_rgba: dimensions overflow")?;
    let byte_count = pixel_count
        .checked_mul(4)
        .ok_or("apply_aces_optics_rgba: dimensions overflow")?;
    if sensory_rgba.len() < byte_count || raw_rgba.len() < byte_count || material_id_rgba.len() < byte_count {
        return Err("apply_aces_optics_rgba: input buffers shorter than width*height*4".to_string());
    }
    let mut out = Vec::with_capacity(byte_count);
    for y in 0..height as usize {
        for x in 0..width as usize {
            let i = (y * width as usize + x) * 4;
            let (mr, mg, mb) = (material_id_rgba[i], material_id_rgba[i + 1], material_id_rgba[i + 2]);
            let is_mirror = mr <= 45 && mg >= 160 && mb >= 220;
            let is_glass = mr >= 140 && mg >= 215 && mb >= 220;
            let blend = if is_glass { 0.50 } else if is_mirror { 0.38 } else { 0.0 };
            for c in 0..3 {
                let s = sensory_rgba[i + c] as f32 / 255.0;
                let r = raw_rgba[i + c] as f32 / 255.0;
                let mut v = s * (1.0 - blend) + r * blend;
                // ACES filmic (Narkowicz approximation)
                v = (v * (2.51 * v + 0.03)) / (v * (2.43 * v + 0.59) + 0.14);
                if crt_scanlines && y % 2 == 1 {
                    v *= 0.82;
                }
                out.push((v.clamp(0.0, 1.0) * 255.0).round() as u8);
            }
            out.push(sensory_rgba[i + 3]);
        }
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn gbuffer3d_renders_synchronized_albedo_normal_depth_motion() {
        let renderer = match GBufferRenderer3D::new() {
            Ok(r) => r,
            Err(e) => {
                eprintln!("SKIP gbuffer3d test: {e}");
                return;
            }
        };
        let identity = [
            [1.0, 0.0, 0.0, 0.0],
            [0.0, 1.0, 0.0, 0.0],
            [0.0, 0.0, 1.0, 0.0],
            [0.0, 0.0, 0.0, 1.0],
        ];
        // Fullscreen-covering front-facing red lacquer quad at z = 0.5 with +Y upward normal
        let verts = [
            Vertex3D { position: [-0.8, -0.8, 0.5], normal: [0.0, 1.0, 0.0], color: [0.85, 0.15, 0.10], uv2: [0.0, 0.0] },
            Vertex3D { position: [ 0.8, -0.8, 0.5], normal: [0.0, 1.0, 0.0], color: [0.85, 0.15, 0.10], uv2: [1.0, 0.0] },
            Vertex3D { position: [ 0.8,  0.8, 0.5], normal: [0.0, 1.0, 0.0], color: [0.85, 0.15, 0.10], uv2: [1.0, 1.0] },
            Vertex3D { position: [-0.8,  0.8, 0.5], normal: [0.0, 1.0, 0.0], color: [0.85, 0.15, 0.10], uv2: [0.0, 1.0] },
        ];
        let idx = [0u32, 1, 2, 0, 2, 3];
        let u_day = FrameUniforms {
            view_proj: identity,
            prev_view_proj: identity,
            sun_dir_tod: [0.0, 1.0, 0.0, 0.0],
            cam_pos_far: [0.0, 0.0, 2.0, 10.0],
        };
        let u_night = FrameUniforms { sun_dir_tod: [0.0, 1.0, 0.0, 1.0], ..u_day };

        let f_day = renderer.render_mesh(64, 64, &verts, &idx, &u_day).unwrap();
        let f_night = renderer.render_mesh(64, 64, &verts, &idx, &u_night).unwrap();

        let center = ((32 * 64) + 32) * 4;
        // Center hits red quad: Day red > Night red (dual-basis lighting works!)
        assert!(f_day.albedo_rgba[center] > f_night.albedo_rgba[center] + 40);
        // World normal encoded +Y -> (128, 255, 128)
        assert!(f_day.normal_rgba[center + 1] >= 250);
        // Linear depth at dist=1.5 / far=10.0 -> ~38 (< 255 sky clear!)
        assert!(f_day.depth_motion_rgba[center] < 80);
        // Zero camera motion -> motion vector packed at center (127..128)
        assert!((f_day.depth_motion_rgba[center + 1] as i32 - 128).abs() <= 2);
        // 4th G-Buffer attachment: semantic material id (red lacquer quad -> wood_vermilion
        // = (0.90, 0.25, 0.15, 1.0), quantized to u8: 230, 64, 38)
        assert_eq!(f_day.material_id_rgba.len(), 64 * 64 * 4);
        assert_eq!(f_day.material_id_rgba.len(), f_day.albedo_rgba.len());
        assert!(f_day.material_id_rgba[center] >= 200);
        assert_eq!(f_day.material_id_rgba[center + 1], 64);
        assert_eq!(f_day.material_id_rgba[center + 2], 38);
    }

    #[test]
    fn test_load_and_render_cerebuild_glb() {
        let glb_path = std::path::PathBuf::from("/var/lib/axon-forge/media/zen_sanctuary_cerebuild_native.glb");

        let (verts, idx) = if glb_path.exists() {
            let (v, i) = load_glb_mesh(&glb_path).expect("load_glb_mesh must succeed on valid CereBuild GLB");
            assert!(v.len() > 1000, "expected rich CereBuild world mesh, got {} verts", v.len());
            assert!(i.len() >= 3000, "expected rich CereBuild indices, got {}", i.len());
            (v, i)
        } else {
            // Synthetic in-memory GLB fallback so loader is always exercised even without host files
            let tmp = std::env::temp_dir().join("axon_gfx_synthetic_test.glb");
            let mut bin: Vec<u8> = Vec::new();
            for f in [-0.5f32, -0.5, 0.5, 0.5, -0.5, 0.5, 0.0, 0.5, 0.5] {
                bin.extend_from_slice(&f.to_le_bytes());
            }
            for u in [0u16, 1, 2] {
                bin.extend_from_slice(&u.to_le_bytes());
            }
            while bin.len() % 4 != 0 { bin.push(0); }
            let json = format!(
                r#"{{"asset":{{"version":"2.0"}},"buffers":[{{"byteLength":{}}}],"bufferViews":[{{"buffer":0,"byteOffset":0,"byteLength":36}},{{"buffer":0,"byteOffset":36,"byteLength":6}}],"accessors":[{{"bufferView":0,"componentType":5126,"count":3,"type":"VEC3"}},{{"bufferView":1,"componentType":5123,"count":3,"type":"SCALAR"}}],"meshes":[{{"primitives":[{{"attributes":{{"POSITION":0}},"indices":1}}]}}]}}"#,
                bin.len()
            );
            let mut jb = json.into_bytes();
            while jb.len() % 4 != 0 { jb.push(b' '); }
            let total = (12 + 8 + jb.len() + 8 + bin.len()) as u32;
            let mut glb = Vec::with_capacity(total as usize);
            glb.extend_from_slice(b"glTF");
            glb.extend_from_slice(&2u32.to_le_bytes());
            glb.extend_from_slice(&total.to_le_bytes());
            glb.extend_from_slice(&(jb.len() as u32).to_le_bytes());
            glb.extend_from_slice(&0x4E4F534Au32.to_le_bytes());
            glb.extend_from_slice(&jb);
            glb.extend_from_slice(&(bin.len() as u32).to_le_bytes());
            glb.extend_from_slice(&0x004E4942u32.to_le_bytes());
            glb.extend_from_slice(&bin);
            std::fs::write(&tmp, &glb).unwrap();
            let loaded = load_glb_mesh(&tmp).expect("synthetic GLB must load cleanly");
            let _ = std::fs::remove_file(&tmp);
            loaded
        };

        let renderer = match GBufferRenderer3D::new() {
            Ok(r) => r,
            Err(e) => {
                eprintln!("SKIP gbuffer3d glb test: {e}");
                return;
            }
        };

        let identity = [
            [1.0, 0.0, 0.0, 0.0],
            [0.0, 1.0, 0.0, 0.0],
            [0.0, 0.0, 1.0, 0.0],
            [0.0, 0.0, 0.0, 1.0],
        ];
        let uniforms = FrameUniforms {
            view_proj: identity,
            prev_view_proj: identity,
            sun_dir_tod: [0.0, 1.0, 0.0, 0.0],
            cam_pos_far: [0.0, 0.0, 5.0, 100.0],
        };

        let frame = renderer.render_mesh(640, 360, &verts, &idx, &uniforms).unwrap();

        assert!(!frame.albedo_rgba.is_empty());
        assert_eq!(frame.albedo_rgba.len(), 640 * 360 * 4);
        assert!(!frame.normal_rgba.is_empty());
        assert!(!frame.depth_motion_rgba.is_empty());
        assert_eq!(frame.material_id_rgba.len(), 640 * 360 * 4);
    }

    #[test]
    fn test_hybrid_mesh_and_gaussian_splats_gbuffer() {
        let renderer = match GBufferRenderer3D::new() {
            Ok(r) => r,
            Err(e) => {
                eprintln!("SKIP hybrid 3dgs test: {e}");
                return;
            }
        };
        let identity = [
            [1.0, 0.0, 0.0, 0.0],
            [0.0, 1.0, 0.0, 0.0],
            [0.0, 0.0, 1.0, 0.0],
            [0.0, 0.0, 0.0, 1.0],
        ];
        // Foreground red lacquer quad covering center [-0.35..0.35] at z = 0.2
        let verts = [
            Vertex3D { position: [-0.35, -0.35, 0.2], normal: [0.0, 1.0, 0.0], color: [0.85, 0.15, 0.10], uv2: [0.0, 0.0] },
            Vertex3D { position: [ 0.35, -0.35, 0.2], normal: [0.0, 1.0, 0.0], color: [0.85, 0.15, 0.10], uv2: [1.0, 0.0] },
            Vertex3D { position: [ 0.35,  0.35, 0.2], normal: [0.0, 1.0, 0.0], color: [0.85, 0.15, 0.10], uv2: [1.0, 1.0] },
            Vertex3D { position: [-0.35,  0.35, 0.2], normal: [0.0, 1.0, 0.0], color: [0.85, 0.15, 0.10], uv2: [0.0, 1.0] },
        ];
        let idx = [0u32, 1, 2, 0, 2, 3];
        // Two 3DGS vista splats at z = 0.7: one behind foreground mesh (occluded) and one unoccluded at x = 0.65
        let splats = [
            GaussianSplat3D {
                center: [0.0, 0.0, 0.7],
                radius: 0.28,
                normal: [0.0, 1.0, 0.0],
                opacity: 0.95,
                color: [0.35, 0.72, 0.45],
                _pad: 0.0,
            },
            GaussianSplat3D {
                center: [0.65, 0.0, 0.7],
                radius: 0.24,
                normal: [0.0, 1.0, 0.0],
                opacity: 0.95,
                color: [0.75, 0.80, 0.65],
                _pad: 0.0,
            },
        ];
        // Verify deterministic back-to-front sorting
        let sorted = sort_splats_back_to_front(&splats, [0.0, 0.0, 2.0]);
        assert_eq!(sorted.len(), 2);
        assert!((sorted[0].center[0] - 0.65).abs() < 1e-5);

        let u_day = FrameUniforms {
            view_proj: identity,
            prev_view_proj: identity,
            sun_dir_tod: [0.0, 1.0, 0.0, 0.0],
            cam_pos_far: [0.0, 0.0, 2.0, 10.0],
        };
        let u_night = FrameUniforms { sun_dir_tod: [0.0, 1.0, 0.0, 1.0], ..u_day };

        let f_day = renderer.render_hybrid_mesh_and_splats(64, 64, &verts, &idx, &splats, &u_day).unwrap();
        let f_night = renderer.render_hybrid_mesh_and_splats(64, 64, &verts, &idx, &splats, &u_night).unwrap();

        // 1) Center pixel (x=0.0, y=0.0 -> px 32, py 32): foreground mesh occludes z=0.7 Gaussian!
        let center = ((32 * 64) + 32) * 4;
        assert!(f_day.material_id_rgba[center] >= 200, "center must be wood_vermilion, got {:?}", &f_day.material_id_rgba[center..center+4]);
        assert!(f_day.material_id_rgba[center + 2] < 80, "center must NOT be 3dgs_vista");

        // 2) Right unoccluded Gaussian splat (x=0.65, y=0.0 -> px ~53, py 32)
        let gx = ((0.65f32 * 0.5 + 0.5) * 64.0) as usize;
        let gpix = ((32 * 64) + gx) * 4;
        // Dedicated 3dgs_vista semantic ID: (0.55, 0.20, 0.90) -> (~140, ~51, ~230)
        assert!(f_day.material_id_rgba[gpix] >= 120, "3dgs_vista R >= 120, got {}", f_day.material_id_rgba[gpix]);
        assert!(f_day.material_id_rgba[gpix + 2] >= 200, "3dgs_vista B >= 200, got {}", f_day.material_id_rgba[gpix + 2]);
        // Valid 2DGS +Y normal encoded -> G >= 250
        assert!(f_day.normal_rgba[gpix + 1] >= 250);
        // Non-sky linear depth (< 250)
        assert!(f_day.depth_motion_rgba[gpix] < 250);
        // Dual-basis dynamic relighting on 3DGS splat: Day > Night!
        assert!(
            f_day.albedo_rgba[gpix] > f_night.albedo_rgba[gpix] + 30,
            "3DGS splat must relight Day ({}) > Night ({})",
            f_day.albedo_rgba[gpix],
            f_night.albedo_rgba[gpix]
        );
    }
}

// ─── Native Rust Motion-Vector Reprojection & Disocclusion Mask (Item 2) ───
/// Result of warp-and-composite: blended RGB image + per-pixel disocclusion mask
/// + the fraction of pixels reused from the previous frame's sensory buffer.
#[derive(Debug, Clone)]
pub struct ReprojectionResult {
    pub rgb_rgba: Vec<u8>,
    pub disoccluded: Vec<bool>,
    pub reuse_ratio: f32,
}

/// Backward-warp `prev_sensory_rgba` into current camera space using the current
/// frame's motion vectors (`cur_depth_motion_rgba`: `G = mv_x`, `B = mv_y`, `128 == 0`).
/// Out-of-bounds samples or `|cur_depth - warped_prev_depth| > depth_thresh` are
/// marked disoccluded and filled from `cur_raw_rgba`. Returns `reuse_ratio` =
/// fraction of pixels that were successfully reused (not disoccluded).
pub fn reproject_sensory_rgb(
    width: u32,
    height: u32,
    prev_sensory_rgba: &[u8],
    cur_raw_rgba: &[u8],
    cur_depth_motion_rgba: &[u8],
    prev_depth_motion_rgba: Option<&[u8]>,
    depth_thresh: u8,
) -> Result<ReprojectionResult, String> {
    if width == 0 || height == 0 {
        return Err("reproject_sensory_rgb requires non-zero width and height".into());
    }
    let n = (width as usize).checked_mul(height as usize).ok_or("reproject_sensory_rgb dimension overflow")?;
    let want = n.checked_mul(4).ok_or("reproject_sensory_rgb byte size overflow")?;
    if prev_sensory_rgba.len() < want { return Err(format!("prev_sensory_rgba len {} < {} bytes", prev_sensory_rgba.len(), want)); }
    if cur_raw_rgba.len() < want { return Err(format!("cur_raw_rgba len {} < {} bytes", cur_raw_rgba.len(), want)); }
    if cur_depth_motion_rgba.len() < want { return Err(format!("cur_depth_motion_rgba len {} < {} bytes", cur_depth_motion_rgba.len(), want)); }
    if let Some(prev) = prev_depth_motion_rgba {
        if prev.len() < want {
            return Err(format!("prev_depth_motion_rgba len {} < {} bytes", prev.len(), want));
        }
    }
    let w = width as f32;
    let h = height as f32;
    let wi = width as i32;
    let hi = height as i32;
    let mut out = vec![0u8; want];
    let mut disoccl = vec![false; n];
    let mut reused = 0usize;
    for py in 0..height as usize {
        for px in 0..width as usize {
            let d = (py * width as usize + px) * 4;
            let mv_x = cur_depth_motion_rgba[d + 1] as f32;
            let mv_y = cur_depth_motion_rgba[d + 2] as f32;
            let cur_depth = cur_depth_motion_rgba[d] as i16;
            let dx = ((mv_x - 128.0) / 127.5) * (w * 0.5);
            let dy = -((mv_y - 128.0) / 127.5) * (h * 0.5);
            let sx = (px as f32 - dx).round() as i32;
            let sy = (py as f32 - dy).round() as i32;
            let in_bounds = sx >= 0 && sx < wi && sy >= 0 && sy < hi;
            let depth_ok = if in_bounds {
                let si = (sy as usize) * (width as usize) + (sx as usize);
                match prev_depth_motion_rgba {
                    Some(prev) => (cur_depth - prev[si * 4] as i16).abs() <= depth_thresh as i16,
                    None => true,
                }
            } else {
                false
            };
            if in_bounds && depth_ok {
                let sd = ((sy as usize) * (width as usize) + (sx as usize)) * 4;
                out[d..d + 4].copy_from_slice(&prev_sensory_rgba[sd..sd + 4]);
                disoccl[py * width as usize + px] = false;
                reused += 1;
            } else {
                out[d..d + 4].copy_from_slice(&cur_raw_rgba[d..d + 4]);
                disoccl[py * width as usize + px] = true;
            }
        }
    }
    Ok(ReprojectionResult { rgb_rgba: out, disoccluded: disoccl, reuse_ratio: reused as f32 / n as f32 })
}

#[cfg(test)]
mod reprojection_tests {
    use super::*;

    #[test]
    fn test_signage_text_material_id_and_mv_reprojection() {
        // ── Part 1: GPU-verified vertical gold-yellow signage quad emits signage_text even with n.y == 0 ──
        if let Ok(renderer) = GBufferRenderer3D::new() {
            let identity = [
                [1.0, 0.0, 0.0, 0.0],
                [0.0, 1.0, 0.0, 0.0],
                [0.0, 0.0, 1.0, 0.0],
                [0.0, 0.0, 0.0, 1.0],
            ];
            let verts = [
                Vertex3D { position: [-0.6, -0.6, 0.5], normal: [0.0, 0.0, 1.0], color: [0.98, 0.86, 0.10], uv2: [0.0, 0.0] },
                Vertex3D { position: [ 0.6, -0.6, 0.5], normal: [0.0, 0.0, 1.0], color: [0.98, 0.86, 0.10], uv2: [1.0, 0.0] },
                Vertex3D { position: [ 0.6,  0.6, 0.5], normal: [0.0, 0.0, 1.0], color: [0.98, 0.86, 0.10], uv2: [1.0, 1.0] },
                Vertex3D { position: [-0.6,  0.6, 0.5], normal: [0.0, 0.0, 1.0], color: [0.98, 0.86, 0.10], uv2: [0.0, 1.0] },
            ];
            let idx = [0u32, 1, 2, 0, 2, 3];
            let u = FrameUniforms {
                view_proj: identity,
                prev_view_proj: identity,
                sun_dir_tod: [0.0, 1.0, 0.0, 0.0],
                cam_pos_far: [0.0, 0.0, 2.0, 10.0],
            };
            let frame = renderer.render_mesh(64, 64, &verts, &idx, &u).unwrap();
            let c = ((32 * 64) + 32) * 4;
            assert!(
                frame.material_id_rgba[c] >= 235 && frame.material_id_rgba[c + 1] >= 200 && frame.material_id_rgba[c + 2] <= 50,
                "vertical signage quad must emit signage_text (R>=235,G>=200,B<=50), got {:?}",
                &frame.material_id_rgba[c..c + 4]
            );
        }

        // ── Part 2: reproject_sensory_rgb reuses static pixels, rejects horizontal OOB wrap-around, and flags depth jumps ──
        let w = 8u32; let h = 8u32;
        let n = (w * h) as usize;
        let prev_rgb = vec![100u8; n * 4];
        let cur_raw = vec![255u8; n * 4];
        let zero_mv = vec![128u8; n * 4]; // mv_x = mv_y = 128 => dx = dy = 0 (static)
        let res = reproject_sensory_rgb(w, h, &prev_rgb, &cur_raw, &zero_mv, Some(&zero_mv), 16).unwrap();
        assert!(res.reuse_ratio > 0.75, "static camera must reuse > 0.75 of pixels, got {:.3}", res.reuse_ratio);
        assert_eq!(res.rgb_rgba[0], 100);
        assert_eq!(res.disoccluded.iter().filter(|&&x| x).count(), 0);

        // Foreground depth jump at top-left 4x4 block -> disoccluded and filled from cur_raw_rgba
        let mut cur_dm2 = zero_mv.clone();
        for y in 0..4 { for x in 0..4 { cur_dm2[(y * w as usize + x) * 4] = 200; } }
        let res2 = reproject_sensory_rgb(w, h, &prev_rgb, &cur_raw, &cur_dm2, Some(&zero_mv), 16).unwrap();
        assert!(res2.disoccluded[0] && res2.rgb_rgba[0] == 255);
        assert!(res2.disoccluded.iter().filter(|&&x| x).count() == 16 && res2.reuse_ratio == 0.75);

        // Horizontal OOB rightward shift (mv_x = 192 -> dx ~= +2px): leftmost columns must NOT wrap onto previous scanline!
        let mut cur_shift = zero_mv.clone();
        for i in 0..n { cur_shift[i * 4 + 1] = 192; }
        let res3 = reproject_sensory_rgb(w, h, &prev_rgb, &cur_raw, &cur_shift, None, 16).unwrap();
        assert!(res3.disoccluded[w as usize], "row 1 col 0 must be disoccluded (no horizontal wrap-around!)");
        assert!(!res3.disoccluded[w as usize + 4], "interior shifted pixel must reuse prev_sensory");
    }
}

#[cfg(test)]
mod glass_water_tests {
    use super::*;
    fn quad(normal: [f32; 3], color: [f32; 3]) -> ([Vertex3D; 4], [u32; 6]) {
        let verts = [
            Vertex3D { position: [-0.8, -0.8, 0.5], normal, color, uv2: [0.0, 0.0] },
            Vertex3D { position: [ 0.8, -0.8, 0.5], normal, color, uv2: [1.0, 0.0] },
            Vertex3D { position: [ 0.8,  0.8, 0.5], normal, color, uv2: [1.0, 1.0] },
            Vertex3D { position: [-0.8,  0.8, 0.5], normal, color, uv2: [0.0, 1.0] },
        ];
        ([verts[0], verts[1], verts[2], verts[3]], [0, 1, 2, 0, 2, 3])
    }
    #[test]
    fn test_glass_water_semantic_ids_and_aces_optics() {
        // Pure ACES / validation / CRT checks (no GPU needed)
        assert!(apply_aces_optics_rgba(&[], &[], &[], false, 0, 1).is_err());
        assert!(apply_aces_optics_rgba(&[0; 4], &[0; 4], &[0; 4], false, 1, 1).is_ok());
        // 2x2: sensory 128 grey, raw 255 white, material glass at (0,0), mirror at (1,0), stone elsewhere
        let sensory = vec![128u8; 16]; let raw = vec![255u8; 16];
        let mut mid = vec![166u8, 166, 166, 255, 166, 166, 166, 255, 166, 166, 166, 255, 166, 166, 166, 255];
        mid[0..4].copy_from_slice(&[166, 242, 250, 255]); // glass
        mid[4..8].copy_from_slice(&[13, 184, 250, 255]); // mirror_water
        let out = apply_aces_optics_rgba(&sensory, &raw, &mid, false, 2, 2).unwrap();
        // glass blends 50% raw -> brighter than stone pixel (ACES(0.5) vs ACES(128/255))
        assert!(out[0] > out[8], "glass specular blend: {} vs {}", out[0], out[8]);
        assert!(out[4] > out[8], "mirror specular blend");
        // CRT: odd row (y=1) darker than even row for identical stone pixels
        let out_crt = apply_aces_optics_rgba(&sensory, &raw, &mid, true, 2, 2).unwrap();
        assert_eq!(out_crt[0], out[0], "CRT even row unchanged");
        assert!(out_crt[8] < out[8], "CRT odd row darkening: {} vs {}", out_crt[8], out[8]);
        // GPU semantic ids
        let renderer = match GBufferRenderer3D::new() { Ok(r) => r, Err(e) => { eprintln!("SKIP: {e}"); return; } };
        let identity = [[1.0,0.0,0.0,0.0],[0.0,1.0,0.0,0.0],[0.0,0.0,1.0,0.0],[0.0,0.0,0.0,1.0]];
        let u = FrameUniforms { view_proj: identity, prev_view_proj: identity, sun_dir_tod: [0.0,1.0,0.0,0.0], cam_pos_far: [0.0,0.0,2.0,10.0] };
        let c = ((32*64)+32)*4;
        let (v, i) = quad([0.0, 0.0, 1.0], [0.70, 0.92, 0.96]);
        let f = renderer.render_mesh(64, 64, &v, &i, &u).unwrap();
        assert!(f.material_id_rgba[c] >= 140 && f.material_id_rgba[c+1] >= 215 && f.material_id_rgba[c+2] >= 220, "glass id: {:?}", &f.material_id_rgba[c..c+4]);
        let (v, i) = quad([0.0, 1.0, 0.0], [0.10, 0.78, 0.95]);
        let f = renderer.render_mesh(64, 64, &v, &i, &u).unwrap();
        assert!(f.material_id_rgba[c] <= 45 && f.material_id_rgba[c+1] >= 160 && f.material_id_rgba[c+2] >= 220, "mirror_water id: {:?}", &f.material_id_rgba[c..c+4]);
    }

    #[test]
    fn test_retained_vram_pool_and_gpu_compute_optics() {
        let renderer = match GBufferRenderer3D::new() {
            Ok(r) => r,
            Err(e) => {
                eprintln!("SKIP retained pool / compute optics test: {e}");
                return;
            }
        };
        let identity = [[1.0,0.0,0.0,0.0],[0.0,1.0,0.0,0.0],[0.0,0.0,1.0,0.0],[0.0,0.0,0.0,1.0]];
        let (verts, idx) = quad([0.0, 1.0, 0.0], [0.85, 0.15, 0.10]);
        let mesh = renderer.upload_mesh(&verts, &idx).unwrap();
        let pool = renderer.create_surface_pool(128, 128).unwrap();

        let mut day_r = 0u8;
        let mut night_r = 0u8;
        for step in 0..5 {
            let tod = (step as f32) / 4.0;
            let u = FrameUniforms {
                view_proj: identity,
                prev_view_proj: identity,
                sun_dir_tod: [0.0, 1.0, 0.0, tod],
                cam_pos_far: [0.0, 0.0, 2.0, 10.0],
            };
            let frame = renderer.render_retained_mesh(&pool, &mesh, &u).unwrap();
            assert_eq!(frame.albedo_rgba.len(), 128 * 128 * 4);
            let center = ((64 * 128) + 64) * 4;
            if step == 0 { day_r = frame.albedo_rgba[center]; }
            if step == 4 { night_r = frame.albedo_rgba[center]; }
        }
        assert!(day_r > night_r + 40, "retained pool Day ({day_r}) > Night ({night_r})");

        // GPU WGSL @compute ACES + Glass specular + CRT scanlines on 64x64
        let n = 64 * 64;
        let sensory = vec![128u8; n * 4];
        let raw = vec![255u8; n * 4];
        let mut mat = vec![166u8; n * 4];
        // Tag pixel (0, 0) as transparent_glass
        mat[0..4].copy_from_slice(&[166, 242, 250, 255]);
        let gpu_clean = renderer.run_gpu_aces_optics_compute(64, 64, &sensory, &raw, &mat, false).unwrap();
        let gpu_crt = renderer.run_gpu_aces_optics_compute(64, 64, &sensory, &raw, &mat, true).unwrap();
        assert_eq!(gpu_clean.len(), n * 4);
        let stone_even = 4; // pixel (1, 0)
        let stone_odd = (64 + 1) * 4; // pixel (1, 1)
        assert!(gpu_clean[0] > gpu_clean[stone_even] + 20, "GPU glass specular boost: {} vs {}", gpu_clean[0], gpu_clean[stone_even]);
        assert_eq!(gpu_crt[stone_even], gpu_clean[stone_even], "GPU CRT even row unchanged");
        assert!(gpu_crt[stone_odd] < gpu_clean[stone_odd], "GPU CRT odd row darkened: {} vs {}", gpu_crt[stone_odd], gpu_clean[stone_odd]);
    }

    #[test]
    fn test_hardware_instancing_and_frustum_culling() {
        let insts = [
            InstanceTransform3D { offset_scale: [-0.55, 0.0, 0.5, 0.35], color_tint: [0.20, 0.90, 0.20, 1.0] },
            InstanceTransform3D { offset_scale: [ 0.55, 0.0, 0.5, 0.35], color_tint: [0.95, 0.20, 0.15, 1.0] },
            InstanceTransform3D { offset_scale: [ 0.0,  0.0, 900.0, 1.0], color_tint: [0.5, 0.5, 0.5, 2.0] },
        ];
        let vis = cull_instances_frustum(&insts, [0.0, 0.0, 2.0], 200.0);
        assert_eq!(vis.len(), 2, "must cull far instance at z=900");

        let renderer = match GBufferRenderer3D::new() {
            Ok(r) => r,
            Err(e) => {
                eprintln!("SKIP instancing test: {e}");
                return;
            }
        };
        let identity = [[1.0,0.0,0.0,0.0],[0.0,1.0,0.0,0.0],[0.0,0.0,1.0,0.0],[0.0,0.0,0.0,1.0]];
        // Shared unit white quad centered at origin (z=0), instanced left (grass) & right (wood_vermilion) in 1 draw call!
        let unit_verts = [
            Vertex3D { position: [-1.0, -1.0, 0.0], normal: [0.0, 1.0, 0.0], color: [1.0, 1.0, 1.0], uv2: [0.0, 0.0] },
            Vertex3D { position: [ 1.0, -1.0, 0.0], normal: [0.0, 1.0, 0.0], color: [1.0, 1.0, 1.0], uv2: [1.0, 0.0] },
            Vertex3D { position: [ 1.0,  1.0, 0.0], normal: [0.0, 1.0, 0.0], color: [1.0, 1.0, 1.0], uv2: [1.0, 1.0] },
            Vertex3D { position: [-1.0,  1.0, 0.0], normal: [0.0, 1.0, 0.0], color: [1.0, 1.0, 1.0], uv2: [0.0, 1.0] },
        ];
        let idx = [0u32, 1, 2, 0, 2, 3];
        let mesh = renderer.upload_mesh(&unit_verts, &idx).unwrap();
        let pool = renderer.create_surface_pool(64, 64).unwrap();
        let u = FrameUniforms {
            view_proj: identity,
            prev_view_proj: identity,
            sun_dir_tod: [0.0, 1.0, 0.0, 0.0],
            cam_pos_far: [0.0, 0.0, 2.0, 200.0],
        };
        let frame = renderer.render_instanced_mesh(&pool, &mesh, &insts, &u).unwrap();
        // Left instance at x=-0.55 -> px = ((-0.55*0.5+0.5)*64) ~= 14
        let lp = ((32 * 64) + 14) * 4;
        // Right instance at x=+0.55 -> px = ((0.55*0.5+0.5)*64) ~= 50
        let rp = ((32 * 64) + 50) * 4;
        assert!(frame.material_id_rgba[lp + 1] >= 180, "left instance must be foliage_grass G>=180, got {:?}", &frame.material_id_rgba[lp..lp+4]);
        assert!(frame.material_id_rgba[rp] >= 200, "right instance must be wood_vermilion R>=200, got {:?}", &frame.material_id_rgba[rp..rp+4]);
    }
}
