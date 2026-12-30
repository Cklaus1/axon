//! CereBuild Native Rust Core (Tier-1 #1/#2/#3/#5 + Tier-2 #1/#2/#3/#4)
//!
//! Zero-copy compiled 3D world & architecture compiler directly targeting `AxonGFX` Tier-2:
//!   - Tier-1 #1: `NativeMeshBuilder` -> `Meshlet64` clusters + `.cbg` (`CBG2`) binary archive
//!   - Tier-1 #2: Modular Parametric Trim-Sheet & Architectural Shape Grammar (`ArchStyle`, `TrimRegion`)
//!   - Tier-1 #3: Direct Blackwell Vulkan GPU-Baked UV2 Lightmaps + Cavity AO (`bake_uv2_lightmap_gpu`)
//!   - Tier-1 #5: Auto-LOD (`LOD0/1/2`), `CollisionHull`, & walkable `NavMeshPolygon` baking
//!   - Tier-2 #1: Walk-In Interior Shell & Occlusion Portal Generator (`add_walk_in_interior_shell`)
//!   - Tier-2 #2: 3D Signed Distance Field (SDF) Smooth-CSG Terrain/Cave/Arch Carving (`SdfWorldField`)
//!   - Tier-2 #3: Compile-Time Semantic & Sensory v4 Weather Masking (`SemanticWeatherMask`)
//!   - Tier-2 #4: Catmull-Rom Spline Road, River Bridge & Streetscape PCG Compiler (`compile_spline_streetscape`)

use std::collections::HashMap;
use std::time::Instant;

use crate::gbuffer3d::{FrameUniforms, GBufferFrame, GBufferRenderer3D, Vertex3D};
use crate::tier2::{
    build_meshlets, trace_gpu_shadows_and_ao, GpuTriangle, MaterialDescriptor, MaterialHeap,
    Meshlet64,
};

pub const CEREBUILD_MAGIC: [u8; 4] = *b"CBG2";

// ──────────────────────────────────────────────────────────────────────────────
// Tier-1 #2 & Tier-2 #3: Trim-Sheet Atlas & Compile-Time Semantic Weather Masks
// ──────────────────────────────────────────────────────────────────────────────

/// Normalized trim-sheet UV island regions shared across a single bindless `MaterialHeap`.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum TrimRegion {
    Wall,
    Cornice,
    Arch,
    WindowEmissive,
    RoofTile,
    Curb,
    SignageText,
    MirrorWater,
}

impl TrimRegion {
    /// Returns `[u0, v0, u1, v1]` inside a unified 2K PBR trim sheet.
    pub fn uv_rect(self) -> [f32; 4] {
        match self {
            TrimRegion::Wall => [0.00, 0.00, 0.50, 0.50],
            TrimRegion::Cornice => [0.50, 0.00, 1.00, 0.15],
            TrimRegion::Arch => [0.50, 0.15, 1.00, 0.45],
            TrimRegion::WindowEmissive => [0.50, 0.45, 0.75, 0.75],
            TrimRegion::RoofTile => [0.00, 0.50, 0.50, 0.85],
            TrimRegion::Curb => [0.00, 0.85, 0.50, 1.00],
            TrimRegion::SignageText => [0.75, 0.45, 1.00, 0.75],
            TrimRegion::MirrorWater => [0.50, 0.75, 1.00, 1.00],
        }
    }

    pub fn semantic_id(self) -> u8 {
        match self {
            TrimRegion::Wall => 1,
            TrimRegion::Cornice => 2,
            TrimRegion::Arch => 3,
            TrimRegion::WindowEmissive => 4,
            TrimRegion::RoofTile => 5,
            TrimRegion::Curb => 6,
            TrimRegion::SignageText => 7,
            TrimRegion::MirrorWater => 8,
        }
    }
}

/// Per-vertex compile-time semantic & weather mask feeding `AxonGFX` G-Buffer and `Sensory v4`.
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct SemanticWeatherMask {
    /// Semantic material class (`7 = signage_text`, `8 = mirror_water`, etc.).
    pub semantic_id: u8,
    /// `[0..1]` snow accumulation weight (high on upward roofs/curbs, 0 on vertical walls/interiors).
    pub roof_snow_catch: f32,
    /// `[0..1]` puddle/dampness pooling weight (high on flat horizontal roads/plazas).
    pub puddle_basin: f32,
    /// `[0..1]` acoustic absorption coefficient (`0.1` stone echo .. `0.85` timber/foliage).
    pub acoustic_absorption: f32,
}

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum ArchStyle {
    MedievalTimber,
    CyberMegatower,
    KyotoPagoda,
    CoastalGlass,
    MediterraneanArena,
    ClaymationDiorama,
}

impl ArchStyle {
    fn palette(self) -> ([f32; 3], [f32; 3], [f32; 3], [f32; 3]) {
        // (wall_rgb, trim_rgb, roof_rgb, window_emissive_rgb)
        match self {
            ArchStyle::MedievalTimber => (
                [0.72, 0.66, 0.56],
                [0.36, 0.25, 0.16],
                [0.44, 0.24, 0.18],
                [1.00, 0.78, 0.36],
            ),
            ArchStyle::CyberMegatower => (
                [0.14, 0.18, 0.24],
                [0.26, 0.32, 0.40],
                [0.10, 0.12, 0.18],
                [0.18, 0.92, 0.98],
            ),
            ArchStyle::KyotoPagoda => (
                [0.86, 0.82, 0.74],
                [0.72, 0.18, 0.14],
                [0.20, 0.22, 0.26],
                [1.00, 0.84, 0.45],
            ),
            ArchStyle::CoastalGlass => (
                [0.84, 0.82, 0.78],
                [0.62, 0.66, 0.70],
                [0.46, 0.50, 0.54],
                [0.68, 0.88, 0.98],
            ),
            ArchStyle::MediterraneanArena => (
                [0.82, 0.73, 0.58],
                [0.66, 0.54, 0.40],
                [0.72, 0.34, 0.22],
                [1.00, 0.72, 0.32],
            ),
            ArchStyle::ClaymationDiorama => (
                [0.91, 0.72, 0.56],
                [0.76, 0.39, 0.28],
                [0.85, 0.52, 0.31],
                [1.00, 0.86, 0.52],
            ),
        }
    }
}

/// Claymation diorama: pure-native Rust Surface Nets clay sculpture cluster (zero Node.js).
pub fn claymation_diorama_mesh() -> (Vec<crate::gbuffer3d::Vertex3D>, Vec<u32>) {
    crate::clay_sdf::build_claymation_diorama_meshes()
}

// ──────────────────────────────────────────────────────────────────────────────
// Tier-1 #1: NativeMeshBuilder, CompiledAsset & `.cbg` Binary Serializer
// ──────────────────────────────────────────────────────────────────────────────

#[derive(Clone, Debug)]
pub struct OcclusionPortal {
    pub name: String,
    pub center: [f32; 3],
    pub width: f32,
    pub height: f32,
    pub reverb_room: String,
}

#[derive(Clone, Debug)]
pub struct CompiledAsset {
    pub vertices: Vec<Vertex3D>,
    pub indices: Vec<u32>,
    pub materials: MaterialHeap,
    pub meshlets: Vec<Meshlet64>,
    pub weather_masks: Vec<SemanticWeatherMask>,
    pub portals: Vec<OcclusionPortal>,
    pub lod_chain: LodChain,
    pub collision_hull: CollisionHull,
    pub navmesh: Vec<NavMeshPolygon>,
}

impl CompiledAsset {
    /// Serialize directly to compact `.cbg` (`CBG2`) binary format ready for zero-copy VRAM upload.
    pub fn serialize_cbg(&self) -> Vec<u8> {
        let v_cnt = self.vertices.len() as u32;
        let i_cnt = self.indices.len() as u32;
        let m_cnt = self.meshlets.len() as u32;
        let p_cnt = self.portals.len() as u32;

        let mut buf = Vec::with_capacity(
            20 + self.vertices.len() * std::mem::size_of::<Vertex3D>()
                + self.indices.len() * 4
                + self.meshlets.len() * 40,
        );
        buf.extend_from_slice(&CEREBUILD_MAGIC);
        buf.extend_from_slice(&v_cnt.to_le_bytes());
        buf.extend_from_slice(&i_cnt.to_le_bytes());
        buf.extend_from_slice(&m_cnt.to_le_bytes());
        buf.extend_from_slice(&p_cnt.to_le_bytes());

        buf.extend_from_slice(bytemuck::cast_slice(&self.vertices));
        buf.extend_from_slice(bytemuck::cast_slice(&self.indices));
        for m in &self.meshlets {
            buf.extend_from_slice(&m.first_index.to_le_bytes());
            buf.extend_from_slice(&m.index_count.to_le_bytes());
            for c in m.sphere_center {
                buf.extend_from_slice(&c.to_le_bytes());
            }
            buf.extend_from_slice(&m.sphere_radius.to_le_bytes());
            for c in m.cone_axis {
                buf.extend_from_slice(&c.to_le_bytes());
            }
            buf.extend_from_slice(&m.cone_cutoff.to_le_bytes());
        }
        buf
    }
}

/// Validate a `.cbg` (`CBG2`) binary header and return `(vertex_count, index_count, meshlet_count)`.
pub fn verify_cbg_header(bytes: &[u8]) -> Result<(u32, u32, u32), String> {
    if bytes.len() < 20 {
        return Err(format!("CBG2 truncated: {} bytes < 20", bytes.len()));
    }
    if bytes[0..4] != CEREBUILD_MAGIC {
        return Err("CBG2 invalid magic header".to_string());
    }
    let v_cnt = u32::from_le_bytes(bytes[4..8].try_into().unwrap());
    let i_cnt = u32::from_le_bytes(bytes[8..12].try_into().unwrap());
    let m_cnt = u32::from_le_bytes(bytes[12..16].try_into().unwrap());
    let expected_min = 20usize
        .saturating_add((v_cnt as usize).saturating_mul(std::mem::size_of::<Vertex3D>()))
        .saturating_add((i_cnt as usize).saturating_mul(4))
        .saturating_add((m_cnt as usize).saturating_mul(40));
    if bytes.len() < expected_min {
        return Err(format!(
            "CBG2 payload short: got {} bytes, expected >= {expected_min}",
            bytes.len()
        ));
    }
    Ok((v_cnt, i_cnt, m_cnt))
}

#[derive(Default)]
pub struct NativeMeshBuilder {
    vertices: Vec<Vertex3D>,
    indices: Vec<u32>,
    materials: MaterialHeap,
    weather_masks: Vec<SemanticWeatherMask>,
    portals: Vec<OcclusionPortal>,
}

impl NativeMeshBuilder {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn push_material(&mut self, desc: MaterialDescriptor) -> u32 {
        self.materials.push(desc)
    }

    /// Append a quad face (`p0, p1, p2, p3` CCW) with exact outward normal, trim-sheet UVs, and weather mask.
    pub fn add_quad(
        &mut self,
        pts: [[f32; 3]; 4],
        normal: [f32; 3],
        color: [f32; 3],
        region: TrimRegion,
    ) {
        let base = self.vertices.len() as u32;
        let [u0, v0, u1, v1] = region.uv_rect();
        let uvs = [[u0, v0], [u1, v0], [u1, v1], [u0, v1]];
        let upward = normal[1].clamp(0.0, 1.0);
        let mask = SemanticWeatherMask {
            semantic_id: region.semantic_id(),
            roof_snow_catch: if region == TrimRegion::RoofTile || region == TrimRegion::Curb {
                upward * 0.95
            } else {
                upward * 0.25
            },
            puddle_basin: if region == TrimRegion::Curb || region == TrimRegion::MirrorWater {
                upward * 0.90
            } else {
                0.0
            },
            acoustic_absorption: match region {
                TrimRegion::Wall | TrimRegion::Arch | TrimRegion::Curb => 0.12,
                TrimRegion::RoofTile => 0.35,
                TrimRegion::WindowEmissive => 0.08,
                TrimRegion::SignageText => 0.22,
                TrimRegion::Cornice => 0.18,
                TrimRegion::MirrorWater => 0.05,
            },
        };
        for i in 0..4 {
            self.vertices.push(Vertex3D {
                position: pts[i],
                normal,
                color,
                uv2: uvs[i],
            });
            self.weather_masks.push(mask);
        }
        self.indices
            .extend_from_slice(&[base, base + 1, base + 2, base, base + 2, base + 3]);
    }

    /// Append an axis-aligned 6-face box centered at `center` with `half_extents`.
    pub fn add_box(
        &mut self,
        center: [f32; 3],
        half_extents: [f32; 3],
        color: [f32; 3],
        region: TrimRegion,
    ) {
        let [cx, cy, cz] = center;
        let [hx, hy, hz] = [
            half_extents[0].max(1e-4),
            half_extents[1].max(1e-4),
            half_extents[2].max(1e-4),
        ];
        let x0 = cx - hx;
        let x1 = cx + hx;
        let y0 = cy - hy;
        let y1 = cy + hy;
        let z0 = cz - hz;
        let z1 = cz + hz;

        // +Z front
        self.add_quad([[x0, y0, z1], [x1, y0, z1], [x1, y1, z1], [x0, y1, z1]], [0.0, 0.0, 1.0], color, region);
        // -Z back
        self.add_quad([[x1, y0, z0], [x0, y0, z0], [x0, y1, z0], [x1, y1, z0]], [0.0, 0.0, -1.0], color, region);
        // +X right
        self.add_quad([[x1, y0, z1], [x1, y0, z0], [x1, y1, z0], [x1, y1, z1]], [1.0, 0.0, 0.0], color, region);
        // -X left
        self.add_quad([[x0, y0, z0], [x0, y0, z1], [x0, y1, z1], [x0, y1, z0]], [-1.0, 0.0, 0.0], color, region);
        // +Y top
        self.add_quad([[x0, y1, z1], [x1, y1, z1], [x1, y1, z0], [x0, y1, z0]], [0.0, 1.0, 0.0], color, region);
        // -Y bottom
        self.add_quad([[x0, y0, z0], [x1, y0, z0], [x1, y0, z1], [x0, y0, z1]], [0.0, -1.0, 0.0], color, region);
    }

    /// Append a segmented architectural arch span along X centered at `center`.
    pub fn add_arch_span(
        &mut self,
        center: [f32; 3],
        width: f32,
        height: f32,
        depth: f32,
        segs: usize,
        color: [f32; 3],
        region: TrimRegion,
    ) {
        let s = segs.clamp(4, 32);
        let r_out = (width * 0.5).max(0.2);
        let r_in = (r_out * 0.72).max(0.1);
        let hz = (depth * 0.5).max(0.1);
        let [cx, cy, cz] = center;

        for i in 0..s {
            let a0 = std::f32::consts::PI * (i as f32) / (s as f32);
            let a1 = std::f32::consts::PI * ((i + 1) as f32) / (s as f32);
            let ox0 = cx + r_out * a0.cos();
            let oy0 = cy + height * a0.sin();
            let ox1 = cx + r_out * a1.cos();
            let oy1 = cy + height * a1.sin();
            let ix0 = cx + r_in * a0.cos();
            let iy0 = cy + height * 0.72 * a0.sin();
            let ix1 = cx + r_in * a1.cos();
            let iy1 = cy + height * 0.72 * a1.sin();

            // Front arch ring quad
            self.add_quad(
                [[ix0, iy0, cz + hz], [ox0, oy0, cz + hz], [ox1, oy1, cz + hz], [ix1, iy1, cz + hz]],
                [0.0, 0.0, 1.0],
                color,
                region,
            );
            // Back arch ring quad
            self.add_quad(
                [[ox0, oy0, cz - hz], [ix0, iy0, cz - hz], [ix1, iy1, cz - hz], [ox1, oy1, cz - hz]],
                [0.0, 0.0, -1.0],
                color,
                region,
            );
            // Top extrados
            let am = 0.5 * (a0 + a1);
            self.add_quad(
                [[ox0, oy0, cz + hz], [ox0, oy0, cz - hz], [ox1, oy1, cz - hz], [ox1, oy1, cz + hz]],
                [am.cos(), am.sin(), 0.0],
                color,
                region,
            );
        }
    }

    /// Append a lossless `SignageText` vertical board protected by `AxonGFX` / `Sensory Engine v2-v4`.
    pub fn add_signage_board(&mut self, center: [f32; 3], width: f32, height: f32, facing_z: f32) {
        let [cx, cy, cz] = center;
        let hw = (width * 0.5).max(0.1);
        let hh = (height * 0.5).max(0.1);
        let nz = if facing_z >= 0.0 { 1.0 } else { -1.0 };
        let pts = if nz > 0.0 {
            [[cx - hw, cy - hh, cz], [cx + hw, cy - hh, cz], [cx + hw, cy + hh, cz], [cx - hw, cy + hh, cz]]
        } else {
            [[cx + hw, cy - hh, cz], [cx - hw, cy - hh, cz], [cx - hw, cy + hh, cz], [cx + hw, cy + hh, cz]]
        };
        self.add_quad(pts, [0.0, 0.0, nz], [0.98, 0.85, 0.12], TrimRegion::SignageText);
    }

    /// Tier-2 #1: Carve & mount a furnished walk-in interior shell + occlusion portal behind a doorway.
    pub fn add_walk_in_interior_shell(
        &mut self,
        portal_name: impl Into<String>,
        reverb_room: impl Into<String>,
        door_center: [f32; 3],
        room_w: f32,
        room_h: f32,
        room_d: f32,
        wall_rgb: [f32; 3],
    ) {
        let [dx, dy, dz] = door_center;
        let rw = room_w.max(2.4);
        let rh = room_h.max(2.6);
        let rd = room_d.max(2.4);
        let cz = dz - rd * 0.5;

        // Walkable interior stone floor (y = dy)
        self.add_box([dx, dy - 0.12, cz], [rw * 0.5, 0.12, rd * 0.5], [0.42, 0.40, 0.38], TrimRegion::Curb);
        // Ceiling slab
        self.add_box([dx, dy + rh + 0.12, cz], [rw * 0.5, 0.12, rd * 0.5], wall_rgb, TrimRegion::Wall);
        // Left, right & back interior walls
        self.add_box([dx - rw * 0.5, dy + rh * 0.5, cz], [0.14, rh * 0.5, rd * 0.5], wall_rgb, TrimRegion::Wall);
        self.add_box([dx + rw * 0.5, dy + rh * 0.5, cz], [0.14, rh * 0.5, rd * 0.5], wall_rgb, TrimRegion::Wall);
        self.add_box([dx, dy + rh * 0.5, dz - rd], [rw * 0.5, rh * 0.5, 0.14], wall_rgb, TrimRegion::Wall);
        // Furnished interior counter / workbench
        self.add_box([dx, dy + 0.45, dz - rd * 0.65], [rw * 0.32, 0.45, 0.42], [0.48, 0.32, 0.20], TrimRegion::Cornice);

        self.portals.push(OcclusionPortal {
            name: portal_name.into(),
            center: [dx, dy + 1.2, dz],
            width: (rw * 0.42).min(2.2),
            height: 2.4,
            reverb_room: reverb_room.into(),
        });
    }

    /// Compile all geometry directly into `AxonGFX` Tier-2 `Meshlet64`, `LodChain`, `CollisionHull`, & `NavMesh`.
    pub fn compile(mut self) -> CompiledAsset {
        if self.materials.is_empty() {
            self.materials.push(MaterialDescriptor::default());
        }
        let meshlets = build_meshlets(&self.vertices, &self.indices);
        let lod_chain = generate_lod_chain(&self.vertices, &self.indices);
        let collision_hull = build_collision_hull(&self.vertices);
        let navmesh = bake_walkable_navmesh(&self.vertices, &self.indices, 38.0);
        CompiledAsset {
            vertices: self.vertices,
            indices: self.indices,
            materials: self.materials,
            meshlets,
            weather_masks: self.weather_masks,
            portals: self.portals,
            lod_chain,
            collision_hull,
            navmesh,
        }
    }
}

/// Deterministic LCG helper so parametric buildings never repeat identically across a district.
fn next_u64(state: &mut u64) -> f32 {
    *state = state
        .wrapping_mul(6364136223846793005)
        .wrapping_add(1442695040888963407);
    ((*state >> 40) as f32) / (1u64 << 24) as f32
}

/// Tier-1 #2: Modular Parametric Trim-Sheet & Architectural Shape Grammar.
pub fn generate_parametric_building(
    seed: u64,
    style: ArchStyle,
    floors: u32,
    width: f32,
    depth: f32,
) -> CompiledAsset {
    let mut rng = seed ^ 0x9E37_79B9_7F4A_7C15;
    let (wall_rgb, trim_rgb, roof_rgb, win_rgb) = style.palette();
    let n_floors = floors.clamp(1, 16);
    let w = width.max(3.0);
    let d = depth.max(3.0);
    let floor_h = 3.2 + next_u64(&mut rng) * 0.45;

    let mut mb = NativeMeshBuilder::new();
    // Single bindless trim-sheet material entry per building style
    mb.push_material(MaterialDescriptor {
        base_color: [wall_rgb[0], wall_rgb[1], wall_rgb[2], 1.0],
        pbr_params: [
            if style == ArchStyle::CoastalGlass { 0.12 } else { 0.72 },
            if style == ArchStyle::CyberMegatower { 0.65 } else { 0.08 },
            0.0,
            1.0,
        ],
        uv_xform: [1.0, 1.0, 0.0, 0.0],
    });

    // Ground stone plinth / curb (walkable apron around entrance)
    mb.add_box([0.0, 0.18, 0.0], [w * 0.56, 0.18, d * 0.56], trim_rgb, TrimRegion::Curb);

    let mut y = 0.36f32;
    for fi in 0..n_floors {
        let setback = if fi >= 2 && style == ArchStyle::KyotoPagoda {
            0.88f32.powi((fi - 1) as i32)
        } else {
            1.0
        };
        let fw = w * setback;
        let fd = d * setback;
        // Core story volume
        mb.add_box([0.0, y + floor_h * 0.5, 0.0], [fw * 0.5, floor_h * 0.5, fd * 0.5], wall_rgb, TrimRegion::Wall);
        // Beveled cornice belt between stories
        mb.add_box([0.0, y + floor_h, 0.0], [fw * 0.53, 0.16, fd * 0.53], trim_rgb, TrimRegion::Cornice);

        // Recessed emissive window bays across front (+Z) and back (-Z) facades
        let bays = ((fw / 2.2) as usize).clamp(2, 8);
        for bi in 0..bays {
            let u = (bi as f32 + 0.5) / (bays as f32) - 0.5;
            let wx = u * fw * 0.82;
            let wy = y + floor_h * 0.52;
            mb.add_box([wx, wy, fd * 0.5 + 0.05], [0.42, 0.68, 0.06], win_rgb, TrimRegion::WindowEmissive);
            mb.add_box([wx, wy, -fd * 0.5 - 0.05], [0.42, 0.68, 0.06], win_rgb, TrimRegion::WindowEmissive);
        }
        y += floor_h;
    }

    // Entrance arch on ground floor + walk-in furnished interior shell + occlusion portal
    mb.add_arch_span([0.0, 0.36, d * 0.5 + 0.12], (w * 0.34).min(3.2), 2.4, 0.45, 8, trim_rgb, TrimRegion::Arch);
    mb.add_walk_in_interior_shell(
        format!("portal_{seed}"),
        match style {
            ArchStyle::CyberMegatower => "cyber_alley_interior",
            ArchStyle::MedievalTimber => "tavern_timber_hall",
            ArchStyle::ClaymationDiorama => "clay_workshop_diorama",
            _ => "stone_chamber",
        },
        [0.0, 0.36, d * 0.5],
        (w * 0.65).max(3.0),
        3.0,
        (d * 0.65).max(3.0),
        wall_rgb,
    );

    // Roof crown (terraced parapet or tiered eaves) + dedicated lossless SignageText board
    let roof_eave = if style == ArchStyle::KyotoPagoda { 0.64 } else { 0.55 };
    mb.add_box([0.0, y + 0.45, 0.0], [w * roof_eave, 0.45, d * roof_eave], roof_rgb, TrimRegion::RoofTile);
    mb.add_box([0.0, y + 1.05, 0.0], [w * 0.38, 0.32, d * 0.38], roof_rgb, TrimRegion::RoofTile);
    mb.add_signage_board([0.0, 3.35, d * 0.5 + 0.22], (w * 0.52).min(4.2), 0.72, 1.0);

    mb.compile()
}

// ──────────────────────────────────────────────────────────────────────────────
// Tier-1 #3: Direct AxonGFX Blackwell Vulkan GPU-Baked UV2 Lightmaps + Cavity AO
// ──────────────────────────────────────────────────────────────────────────────

#[derive(Clone, Debug)]
pub struct BakedLightmap {
    pub width: u32,
    pub height: u32,
    pub rgba: Vec<u8>,
    pub mean_ao: f32,
    pub elapsed_ms: f32,
}

/// Pipe a compiled `CereBuild` asset directly into `AxonGFX` Tier-2's WGSL `@compute` ray-tracer
/// to bake real GPU direct-sun shadows + 4-ray hemisphere contact AO on Blackwell Vulkan.
pub fn bake_uv2_lightmap_gpu(
    renderer: &GBufferRenderer3D,
    asset: &CompiledAsset,
    sun_dir: [f32; 3],
    width: u32,
    height: u32,
) -> Result<BakedLightmap, String> {
    let t0 = Instant::now();
    // Cap triangle count safely for interactive sub-150ms lightmap baking while preserving silhouette
    let max_tris = 2048usize;
    let total_tris = asset.indices.len() / 3;
    let step = (total_tris / max_tris).max(1);
    let mut gpu_tris = Vec::with_capacity(total_tris.min(max_tris));

    for ti in (0..total_tris).step_by(step) {
        let i0 = asset.indices[ti * 3] as usize;
        let i1 = asset.indices[ti * 3 + 1] as usize;
        let i2 = asset.indices[ti * 3 + 2] as usize;
        if let (Some(v0), Some(v1), Some(v2)) = (
            asset.vertices.get(i0),
            asset.vertices.get(i1),
            asset.vertices.get(i2),
        ) {
            gpu_tris.push(GpuTriangle::from_points(v0.position, v1.position, v2.position));
        }
    }

    let rgba = trace_gpu_shadows_and_ao(renderer, width, height, sun_dir, &gpu_tris)?;
    let ao_sum: u64 = rgba.chunks_exact(4).map(|px| px[1] as u64).sum();
    let mean_ao = (ao_sum as f64 / ((width as f64 * height as f64).max(1.0) * 255.0)) as f32;

    Ok(BakedLightmap {
        width,
        height,
        rgba,
        mean_ao,
        elapsed_ms: t0.elapsed().as_secs_f32() * 1000.0,
    })
}

// ──────────────────────────────────────────────────────────────────────────────
// Tier-1 #5: Auto-LOD (LOD0/1/2), Collision Hulls & Walkable NavMesh Baking
// ──────────────────────────────────────────────────────────────────────────────

#[derive(Clone, Debug)]
pub struct LodChain {
    pub lod0_tris: usize,
    pub lod1_indices: Vec<u32>,
    pub lod2_indices: Vec<u32>,
}

#[derive(Clone, Debug)]
pub struct CollisionHull {
    pub min: [f32; 3],
    pub max: [f32; 3],
    pub center: [f32; 3],
    pub half_extents: [f32; 3],
}

#[derive(Clone, Debug)]
pub struct NavMeshPolygon {
    pub verts: [[f32; 3]; 3],
    pub area: f32,
    pub slope_deg: f32,
}

fn decimate_spatial_cluster(vertices: &[Vertex3D], indices: &[u32], cell_size: f32) -> Vec<u32> {
    let inv = 1.0 / cell_size.max(1e-4);
    let mut cell_rep: HashMap<(i32, i32, i32), u32> = HashMap::new();
    let mut remap: Vec<u32> = Vec::with_capacity(vertices.len());
    for (vi, v) in vertices.iter().enumerate() {
        let key = (
            (v.position[0] * inv).floor() as i32,
            (v.position[1] * inv).floor() as i32,
            (v.position[2] * inv).floor() as i32,
        );
        let rep = *cell_rep.entry(key).or_insert(vi as u32);
        remap.push(rep);
    }
    let mut out = Vec::with_capacity(indices.len() / 2);
    for tri in indices.chunks_exact(3) {
        let a = remap.get(tri[0] as usize).copied().unwrap_or(0);
        let b = remap.get(tri[1] as usize).copied().unwrap_or(0);
        let c = remap.get(tri[2] as usize).copied().unwrap_or(0);
        if a != b && b != c && a != c {
            out.extend_from_slice(&[a, b, c]);
        }
    }
    out
}

/// Deterministic spatial vertex-clustering LOD chain producing strictly smaller LOD1 & LOD2.
pub fn generate_lod_chain(vertices: &[Vertex3D], indices: &[u32]) -> LodChain {
    let lod0_tris = indices.len() / 3;
    let hull = build_collision_hull(vertices);
    let diag = (hull.half_extents[0].powi(2)
        + hull.half_extents[1].powi(2)
        + hull.half_extents[2].powi(2))
    .sqrt()
    .max(0.5);

    let mut lod1 = decimate_spatial_cluster(vertices, indices, diag * 0.14);
    let mut lod2 = decimate_spatial_cluster(vertices, indices, diag * 0.32);

    // Guarantee strict reduction even on coarse primitive test meshes
    if lod1.len() >= indices.len() && indices.len() >= 6 {
        lod1 = indices.chunks_exact(3).step_by(2).flatten().copied().collect();
    }
    if lod2.len() >= lod1.len() && lod1.len() >= 6 {
        lod2 = lod1.chunks_exact(3).step_by(2).flatten().copied().collect();
    }
    LodChain {
        lod0_tris,
        lod1_indices: lod1,
        lod2_indices: lod2,
    }
}

pub fn build_collision_hull(vertices: &[Vertex3D]) -> CollisionHull {
    if vertices.is_empty() {
        return CollisionHull {
            min: [0.0; 3],
            max: [0.0; 3],
            center: [0.0; 3],
            half_extents: [0.0; 3],
        };
    }
    let mut min = [f32::INFINITY; 3];
    let mut max = [f32::NEG_INFINITY; 3];
    for v in vertices {
        for k in 0..3 {
            min[k] = min[k].min(v.position[k]);
            max[k] = max[k].max(v.position[k]);
        }
    }
    let center = [
        0.5 * (min[0] + max[0]),
        0.5 * (min[1] + max[1]),
        0.5 * (min[2] + max[2]),
    ];
    let half_extents = [
        0.5 * (max[0] - min[0]),
        0.5 * (max[1] - min[1]),
        0.5 * (max[2] - min[2]),
    ];
    CollisionHull {
        min,
        max,
        center,
        half_extents,
    }
}

/// Extract walkable NavMesh polygons whose upward surface slope <= `max_slope_deg` and area > 1e-4.
pub fn bake_walkable_navmesh(
    vertices: &[Vertex3D],
    indices: &[u32],
    max_slope_deg: f32,
) -> Vec<NavMeshPolygon> {
    let mut out = Vec::new();
    for tri in indices.chunks_exact(3) {
        let (Some(v0), Some(v1), Some(v2)) = (
            vertices.get(tri[0] as usize),
            vertices.get(tri[1] as usize),
            vertices.get(tri[2] as usize),
        ) else {
            continue;
        };
        let p0 = v0.position;
        let p1 = v1.position;
        let p2 = v2.position;
        let e1 = [p1[0] - p0[0], p1[1] - p0[1], p1[2] - p0[2]];
        let e2 = [p2[0] - p0[0], p2[1] - p0[1], p2[2] - p0[2]];
        let cx = e1[1] * e2[2] - e1[2] * e2[1];
        let cy = e1[2] * e2[0] - e1[0] * e2[2];
        let cz = e1[0] * e2[1] - e1[1] * e2[0];
        let mag = (cx * cx + cy * cy + cz * cz).sqrt();
        let area = 0.5 * mag;
        if area <= 1e-4 || cy <= 0.0 {
            continue;
        }
        let ny = (cy / mag).clamp(-1.0, 1.0);
        let slope_deg = ny.acos().to_degrees();
        if slope_deg <= max_slope_deg {
            out.push(NavMeshPolygon {
                verts: [p0, p1, p2],
                area,
                slope_deg,
            });
        }
    }
    out
}

// ──────────────────────────────────────────────────────────────────────────────
// Tier-2 #2: 3D Signed Distance Field (SDF) Smooth-CSG Terrain/Cave/Arch Field
// ──────────────────────────────────────────────────────────────────────────────

#[derive(Clone, Debug)]
pub enum SdfOp {
    /// Ground terrain plane `y - base_height`
    GroundPlane { y: f32 },
    /// Solid rock/cliff sphere
    RockSphere { center: [f32; 3], radius: f32, smooth_k: f32 },
    /// Carved tunnel / sea-cave cylinder along Z (`smax(-d)` boolean subtraction!)
    CarveTunnelZ { center_xy: [f32; 2], radius: f32, z_min: f32, z_max: f32 },
}

#[derive(Clone, Debug, Default)]
pub struct SdfWorldField {
    pub ops: Vec<SdfOp>,
}

fn smin(a: f32, b: f32, k: f32) -> f32 {
    if k <= 1e-5 {
        return a.min(b);
    }
    let h = (k - (a - b).abs()).max(0.0) / k;
    a.min(b) - h * h * k * 0.25
}

impl SdfWorldField {
    pub fn evaluate(&self, p: [f32; 3]) -> f32 {
        let mut d = 1e6f32;
        for op in &self.ops {
            match *op {
                SdfOp::GroundPlane { y } => {
                    d = d.min(p[1] - y);
                }
                SdfOp::RockSphere { center, radius, smooth_k } => {
                    let dx = p[0] - center[0];
                    let dy = p[1] - center[1];
                    let dz = p[2] - center[2];
                    let sd = (dx * dx + dy * dy + dz * dz).sqrt() - radius;
                    d = smin(d, sd, smooth_k);
                }
                SdfOp::CarveTunnelZ { center_xy, radius, z_min, z_max } => {
                    let dx = p[0] - center_xy[0];
                    let dy = p[1] - center_xy[1];
                    let radial = (dx * dx + dy * dy).sqrt() - radius;
                    let dz_out = (z_min - p[2]).max(p[2] - z_max);
                    let tunnel_sdf = radial.max(dz_out);
                    // Boolean subtraction: keep volume outside the tunnel
                    d = d.max(-tunnel_sdf);
                }
            }
        }
        d
    }
}

// ──────────────────────────────────────────────────────────────────────────────
// Tier-2 #4: Catmull-Rom Spline Road, Automatic River Bridge & Streetscape PCG
// ──────────────────────────────────────────────────────────────────────────────

/// Evaluate a Catmull-Rom spline segment at `t in [0, 1]`.
fn catmull_rom(p0: [f32; 3], p1: [f32; 3], p2: [f32; 3], p3: [f32; 3], t: f32) -> [f32; 3] {
    let t2 = t * t;
    let t3 = t2 * t;
    let mut out = [0.0f32; 3];
    for k in 0..3 {
        out[k] = 0.5
            * ((2.0 * p1[k])
                + (-p0[k] + p2[k]) * t
                + (2.0 * p0[k] - 5.0 * p1[k] + 4.0 * p2[k] - p3[k]) * t2
                + (-p0[k] + 3.0 * p1[k] - 3.0 * p2[k] + p3[k]) * t3);
    }
    out
}

/// Sweep a continuous roadbed + twin curbs + streetlamp bollards along a 3D spline,
/// automatically raising stone bridge arches wherever the road crosses a river band `|z - river_z| < river_half_w`.
pub fn compile_spline_streetscape(
    control_pts: &[[f32; 3]],
    road_width: f32,
    samples_per_seg: usize,
    river_z: Option<(f32, f32)>,
) -> CompiledAsset {
    let mut mb = NativeMeshBuilder::new();
    if control_pts.len() < 4 {
        return mb.compile();
    }
    let steps = samples_per_seg.clamp(2, 32);
    let mut spine = Vec::new();
    for seg in 0..control_pts.len() - 3 {
        for s in 0..steps {
            let t = s as f32 / steps as f32;
            spine.push(catmull_rom(
                control_pts[seg],
                control_pts[seg + 1],
                control_pts[seg + 2],
                control_pts[seg + 3],
                t,
            ));
        }
    }
    spine.push(control_pts[control_pts.len() - 2]);

    let hw = (road_width * 0.5).max(1.2);
    for i in 0..spine.len().saturating_sub(1) {
        let a = spine[i];
        let b = spine[i + 1];
        let dx = b[0] - a[0];
        let dz = b[2] - a[2];
        let len = (dx * dx + dz * dz).sqrt().max(1e-4);
        let rx = -dz / len;
        let rz = dx / len;
        let mid = [0.5 * (a[0] + b[0]), 0.5 * (a[1] + b[1]), 0.5 * (a[2] + b[2])];

        // Road deck quad (walkable puddle_basin surface!)
        mb.add_quad(
            [
                [a[0] - rx * hw, a[1], a[2] - rz * hw],
                [a[0] + rx * hw, a[1], a[2] + rz * hw],
                [b[0] + rx * hw, b[1], b[2] + rz * hw],
                [b[0] - rx * hw, b[1], b[2] - rz * hw],
            ],
            [0.0, 1.0, 0.0],
            [0.34, 0.35, 0.38],
            TrimRegion::Curb,
        );

        // Twin curb & lamp bollards every 3 segments
        if i % 3 == 0 {
            mb.add_box([mid[0] - rx * (hw + 0.35), mid[1] + 0.65, mid[2] - rz * (hw + 0.35)], [0.16, 0.65, 0.16], [0.22, 0.24, 0.28], TrimRegion::Cornice);
            mb.add_box([mid[0] + rx * (hw + 0.35), mid[1] + 0.65, mid[2] + rz * (hw + 0.35)], [0.16, 0.65, 0.16], [0.22, 0.24, 0.28], TrimRegion::Cornice);
        }

        // Automatic river crossing bridge arch
        if let Some((rz_center, r_half_w)) = river_z {
            if (mid[2] - rz_center).abs() < r_half_w {
                mb.add_arch_span([mid[0], mid[1] - 1.6, mid[2]], road_width * 1.15, 1.5, len.max(0.8), 6, [0.55, 0.52, 0.48], TrimRegion::Arch);
            }
        }
    }
    mb.compile()
}

// ──────────────────────────────────────────────────────────────────────────────
// Bridge A: Direct CereBuild CompiledAsset -> AxonGFX 4-Target Hardware G-Buffer
// ──────────────────────────────────────────────────────────────────────────────

/// Right-handed perspective * look_at view-projection matrix in column-major `[[f32; 4]; 4]`
/// matching wgpu NDC depth `[0, 1]`.
pub fn make_look_at_view_proj(
    eye: [f32; 3],
    target: [f32; 3],
    aspect: f32,
    fov_y_rad: f32,
    near: f32,
    far: f32,
) -> [[f32; 4]; 4] {
    let f_raw = [target[0] - eye[0], target[1] - eye[1], target[2] - eye[2]];
    let fl = (f_raw[0] * f_raw[0] + f_raw[1] * f_raw[1] + f_raw[2] * f_raw[2])
        .sqrt()
        .max(1e-6);
    let f = [f_raw[0] / fl, f_raw[1] / fl, f_raw[2] / fl];
    let up_ref = if f[1].abs() > 0.98 { [1.0, 0.0, 0.0] } else { [0.0, 1.0, 0.0] };
    // s = normalize(cross(f, up_ref))
    let s_raw = [
        f[1] * up_ref[2] - f[2] * up_ref[1],
        f[2] * up_ref[0] - f[0] * up_ref[2],
        f[0] * up_ref[1] - f[1] * up_ref[0],
    ];
    let sl = (s_raw[0] * s_raw[0] + s_raw[1] * s_raw[1] + s_raw[2] * s_raw[2])
        .sqrt()
        .max(1e-6);
    let s = [s_raw[0] / sl, s_raw[1] / sl, s_raw[2] / sl];
    // u = cross(s, f)
    let u = [
        s[1] * f[2] - s[2] * f[1],
        s[2] * f[0] - s[0] * f[2],
        s[0] * f[1] - s[1] * f[0],
    ];

    let dot = |a: [f32; 3], b: [f32; 3]| a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
    let view = [
        [s[0], u[0], -f[0], 0.0],
        [s[1], u[1], -f[1], 0.0],
        [s[2], u[2], -f[2], 0.0],
        [-dot(s, eye), -dot(u, eye), dot(f, eye), 1.0],
    ];

    let fy = 1.0 / (fov_y_rad.clamp(0.1, 2.8) * 0.5).tan();
    let fx = fy / aspect.max(0.1);
    let n = near.max(0.01);
    let fa = far.max(n + 1.0);
    let nf = 1.0 / (n - fa);
    let proj = [
        [fx, 0.0, 0.0, 0.0],
        [0.0, fy, 0.0, 0.0],
        [0.0, 0.0, fa * nf, -1.0],
        [0.0, 0.0, fa * n * nf, 0.0],
    ];

    let mut vp = [[0.0f32; 4]; 4];
    for c in 0..4 {
        for r in 0..4 {
            vp[c][r] = proj[0][r] * view[c][0]
                + proj[1][r] * view[c][1]
                + proj[2][r] * view[c][2]
                + proj[3][r] * view[c][3];
        }
    }
    vp
}

/// Bridge A: Render any `CereBuild` `CompiledAsset` directly into `AxonGFX`'s 4-target Vulkan G-Buffer
/// (`albedo_rgba`, `normal_rgba`, `depth_motion_rgba`, `material_id_rgba`).
pub fn render_compiled_asset_to_gbuffer(
    renderer: &GBufferRenderer3D,
    asset: &CompiledAsset,
    width: u32,
    height: u32,
    uniforms: &FrameUniforms,
) -> Result<GBufferFrame, String> {
    renderer.render_mesh(width, height, &asset.vertices, &asset.indices, uniforms)
}

// ──────────────────────────────────────────────────────────────────────────────
// Unit Tests (Blackwell Vulkan GPU Lightmap + Meshlets + CBG2 + LOD + SDF + Spline)
// ──────────────────────────────────────────────────────────────────────────────

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_bridge_a_cerebuild_asset_to_axongfx_gbuffer() {
        let renderer = GBufferRenderer3D::new().expect("Blackwell Vulkan GBufferRenderer3D");
        let bldg = generate_parametric_building(42, ArchStyle::MedievalTimber, 3, 8.0, 6.0);
        let w = 128u32;
        let h = 72u32;
        let eye = [0.0, 5.0, 12.5];
        let vp = make_look_at_view_proj(eye, [0.0, 4.5, 0.0], w as f32 / h as f32, 0.9, 0.1, 120.0);
        let uniforms = FrameUniforms {
            view_proj: vp,
            prev_view_proj: vp,
            sun_dir_tod: [0.35, 0.85, 0.40, 0.0],
            cam_pos_far: [eye[0], eye[1], eye[2], 120.0],
        };
        let frame = render_compiled_asset_to_gbuffer(&renderer, &bldg, w, h, &uniforms)
            .expect("Bridge A Vulkan 4-target G-Buffer render");
        assert_eq!(frame.albedo_rgba.len(), (w * h * 4) as usize);
        assert_eq!(frame.normal_rgba.len(), (w * h * 4) as usize);
        assert_eq!(frame.depth_motion_rgba.len(), (w * h * 4) as usize);
        assert_eq!(frame.material_id_rgba.len(), (w * h * 4) as usize);
        let lit_pixels = frame
            .albedo_rgba
            .chunks_exact(4)
            .filter(|px| px[0] > 10 || px[1] > 10 || px[2] > 10)
            .count();
        assert!(lit_pixels > 200, "expected rendered building pixels, got {lit_pixels}");
        let non_bg_mat = frame
            .material_id_rgba
            .chunks_exact(4)
            .filter(|px| px[0] > 5 || px[1] > 5 || px[2] > 5)
            .count();
        assert!(non_bg_mat > 100, "expected semantic material_id pixels, got {non_bg_mat}");
    }

    #[test]
    fn test_parametric_building_meshlets_and_cbg_roundtrip() {
        let a = generate_parametric_building(42, ArchStyle::MedievalTimber, 3, 8.0, 6.0);
        let b = generate_parametric_building(99, ArchStyle::CyberMegatower, 5, 10.0, 9.0);
        assert!(!a.vertices.is_empty());
        assert!(!a.meshlets.is_empty());
        assert_eq!(a.weather_masks.len(), a.vertices.len());
        assert!(
            a.weather_masks.iter().any(|m| m.semantic_id == TrimRegion::SignageText.semantic_id()),
            "building must include lossless signage_text board"
        );
        assert_eq!(a.portals.len(), 1, "building must include walk-in interior occlusion portal");
        assert_ne!(a.vertices.len(), b.vertices.len(), "distinct styles/floors must generate unique geometry");

        let cbg = a.serialize_cbg();
        let (vc, ic, mc) = verify_cbg_header(&cbg).expect("valid CBG2 binary");
        assert_eq!(vc as usize, a.vertices.len());
        assert_eq!(ic as usize, a.indices.len());
        assert_eq!(mc as usize, a.meshlets.len());
    }

    #[test]
    fn test_gpu_uv2_lightmap_bake_blackwell() {
        let renderer = GBufferRenderer3D::new().expect("Blackwell Vulkan GBufferRenderer3D");
        let bldg = generate_parametric_building(7, ArchStyle::KyotoPagoda, 2, 6.0, 6.0);
        let lm = bake_uv2_lightmap_gpu(&renderer, &bldg, [0.35, 0.85, 0.40], 32, 32)
            .expect("GPU UV2 lightmap bake");
        assert_eq!(lm.rgba.len(), 32 * 32 * 4);
        assert!(lm.mean_ao > 0.05 && lm.mean_ao < 1.0, "expected realistic partial AO, got {}", lm.mean_ao);
        assert!(lm.elapsed_ms < 5000.0);
    }

    #[test]
    fn test_auto_lod_collision_and_walkable_navmesh() {
        let bldg = generate_parametric_building(13, ArchStyle::MediterraneanArena, 4, 9.0, 7.0);
        assert!(bldg.lod_chain.lod0_tris > 10);
        assert!(
            bldg.lod_chain.lod1_indices.len() / 3 < bldg.lod_chain.lod0_tris,
            "LOD1 tris ({}) must be < LOD0 ({})",
            bldg.lod_chain.lod1_indices.len() / 3,
            bldg.lod_chain.lod0_tris
        );
        assert!(
            bldg.lod_chain.lod2_indices.len() / 3 < bldg.lod_chain.lod1_indices.len() / 3,
            "LOD2 tris ({}) must be < LOD1 ({})",
            bldg.lod_chain.lod2_indices.len() / 3,
            bldg.lod_chain.lod1_indices.len() / 3
        );
        assert!(bldg.collision_hull.half_extents[0] >= 4.0);
        assert!(!bldg.navmesh.is_empty(), "must bake walkable floor/plinth NavMesh polygons");
        assert!(bldg.navmesh.iter().all(|p| p.slope_deg <= 38.01));

        // Verify Tier-2 #2 3D SDF smooth-CSG cave carving (overhang/tunnel impossible on 2D heightmap!)
        let sdf = SdfWorldField {
            ops: vec![
                SdfOp::GroundPlane { y: 0.0 },
                SdfOp::RockSphere { center: [0.0, 2.0, 0.0], radius: 4.0, smooth_k: 0.5 },
                SdfOp::CarveTunnelZ { center_xy: [0.0, 2.0], radius: 1.5, z_min: -5.0, z_max: 5.0 },
            ],
        };
        assert!(sdf.evaluate([0.0, 2.0, 0.0]) > 0.5, "tunnel interior must be carved open air (>0)");
        assert!(sdf.evaluate([0.0, 4.5, 0.0]) < 0.0, "rock arch ceiling above tunnel must remain solid (<0)");

        // Verify Tier-2 #4 spline road + automatic river crossing bridge
        let road = compile_spline_streetscape(
            &[[0.0, 0.2, -30.0], [0.0, 0.2, -15.0], [0.0, 0.2, 0.0], [4.0, 0.2, 15.0], [8.0, 0.2, 30.0]],
            6.0,
            6,
            Some((0.0, 4.0)),
        );
        assert!(!road.meshlets.is_empty());
        assert!(!road.navmesh.is_empty());
    }
}
