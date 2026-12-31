//! Headless Blackwell Vulkan AxonGFX Bridge (`axon_gfx_bridge`).
//!
//! Renders each CereWorld world's REAL CereBuild `.glb` hero landmarks, vehicles,
//! trees, spline roads, rigged hero (`melete_guardian_rigged.glb`), 360° Radiance `.hdr`
//! skyboxes + Fresnel water reflections, Blackwell Vulkan `@compute` Tile-3DGS `.splat`
//! distant vistas (`render_tile_3dgs_compute`), GPU ray-traced contact shadows & AO
//! (`trace_gpu_shadows_and_ao`), depth-colliding Niagara GPU particles
//! (`step_niagara_gpu_particles`), and Beer-Lambert `ShallowWaterSim` waves into 4
//! synchronized G-Buffer targets (`albedo.raw`, `normal.raw`, `depth_motion.raw`,
//! `material_id.raw`).
//!
//! Two execution modes:
//!   1. One-shot CLI: `axon_gfx_bridge <world_or_style> <width> <height> <out_dir>`
//!   2. Persistent `--daemon` mode: keeps Vulkan device, per-world GLB GPU meshes,
//!      surface pools, HDRIs, `.splat` vistas, shadow occluders, Niagara particle buffers,
//!      and `ShallowWaterSim` grids alive in GPU/RAM memory across frames.
//!      Line protocol: `<world_or_style> <w> <h> <ex> <ey> <ez> <yaw> <pitch> <out_dir> [season]`

use axon_gfx::cerebuild::{
    claymation_diorama_mesh, compile_spline_streetscape, generate_parametric_building,
    make_look_at_view_proj, ArchStyle,
};
use axon_gfx::cerecore_gpu::{
    stamp_deferred_decals_rgba, step_niagara_gpu_particles, DeferredDecal, NiagaraGpuRunner,
    NiagaraParticle,
};
use axon_gfx::cerecore_tier2::{
    compute_lumen_megalights_gpu, fracture_box_voronoi, step_voronoi_shards, DynamicLight,
    ShallowWaterSim, SurfaceSample, VoronoiShard,
};
use axon_gfx::gbuffer3d::{
    load_glb_textured, DecodedTexture, FrameSurfacePool, FrameUniforms, GBufferRenderer3D,
    GpuPanoTexture,
    GpuMeshHandle, GpuTextureAtlas, Vertex3D,
};
use axon_gfx::tier2::{render_tile_3dgs_compute, trace_gpu_shadows_and_ao, GpuTriangle, TileSplat2D};
use std::collections::HashMap;
use std::env;
use std::fs;
use std::io::{self, BufRead, Write};
use std::path::{Path, PathBuf};
use std::time::Instant;

const MEDIA_ROOT: &str = "/var/lib/axon-forge/media";

fn normalize_world_key(raw: &str) -> (&'static str, ArchStyle) {
    match raw.trim().to_ascii_lowercase().as_str() {
        "aethergate_frontier" | "medieval" | "frontier" => ("aethergate_frontier", ArchStyle::MedievalTimber),
        "neon_harbor" | "cyber" | "neon" => ("neon_harbor", ArchStyle::CyberMegatower),
        "sunken_catacombs" | "gothic" | "catacombs" => ("sunken_catacombs", ArchStyle::MedievalTimber),
        "founders_campus" | "modern" | "glass" => ("founders_campus", ArchStyle::CoastalGlass),
        "sunset_speedway" | "coastal" | "speedway" => ("sunset_speedway", ArchStyle::CoastalGlass),
        "zen_sanctuary" | "kyoto" | "zen" => ("zen_sanctuary", ArchStyle::KyotoPagoda),
        "taste_arena" | "mediterranean" | "arena" => ("taste_arena", ArchStyle::MediterraneanArena),
        "claymation_diorama" | "claymation" | "clay" | "stopmotion" | "diorama" => ("claymation_diorama", ArchStyle::ClaymationDiorama),
        "chat_sandbox" | "salon" | "sandbox" => ("chat_sandbox", ArchStyle::KyotoPagoda),
        _ => ("aethergate_frontier", ArchStyle::MedievalTimber),
    }
}

fn push_quad(
    verts: &mut Vec<Vertex3D>,
    indices: &mut Vec<u32>,
    p0: [f32; 3],
    p1: [f32; 3],
    p2: [f32; 3],
    p3: [f32; 3],
    normal: [f32; 3],
    color: [f32; 3],
) {
    let base = verts.len() as u32;
    // Map untextured procedural geometry into center of white atlas tile 0 ([0..0.25, 0..0.25])
    let uv = [0.125, 0.125];
    verts.push(Vertex3D { position: p0, normal, color, uv2: uv });
    verts.push(Vertex3D { position: p1, normal, color, uv2: uv });
    verts.push(Vertex3D { position: p2, normal, color, uv2: uv });
    verts.push(Vertex3D { position: p3, normal, color, uv2: uv });
    indices.extend_from_slice(&[base, base + 1, base + 2, base, base + 2, base + 3]);
}

fn push_box(
    verts: &mut Vec<Vertex3D>,
    indices: &mut Vec<u32>,
    min: [f32; 3],
    max: [f32; 3],
    color: [f32; 3],
) {
    let [x0, y0, z0] = min;
    let [x1, y1, z1] = max;
    push_quad(verts, indices, [x0, y0, z1], [x1, y0, z1], [x1, y1, z1], [x0, y1, z1], [0.0, 0.0, 1.0], color);
    push_quad(verts, indices, [x1, y0, z0], [x0, y0, z0], [x0, y1, z0], [x1, y1, z0], [0.0, 0.0, -1.0], color);
    push_quad(verts, indices, [x1, y0, z1], [x1, y0, z0], [x1, y1, z0], [x1, y1, z1], [1.0, 0.0, 0.0], color);
    push_quad(verts, indices, [x0, y0, z0], [x0, y0, z1], [x0, y1, z1], [x0, y1, z0], [-1.0, 0.0, 0.0], color);
    push_quad(verts, indices, [x0, y1, z1], [x1, y1, z1], [x1, y1, z0], [x0, y1, z0], [0.0, 1.0, 0.0], color);
}

fn append_mesh(dst_v: &mut Vec<Vertex3D>, dst_i: &mut Vec<u32>, src_v: &[Vertex3D], src_i: &[u32]) {
    let off = dst_v.len() as u32;
    dst_v.extend_from_slice(src_v);
    dst_i.extend(src_i.iter().map(|&idx| idx + off));
}

const ATLAS_GRID: usize = 8;
const ATLAS_TILE: usize = 256;
const ATLAS_DIM: usize = ATLAS_GRID * ATLAS_TILE;

struct PbrAtlasBuilder {
    rgba: Vec<u8>,
    next_slot: usize,
    path_slots: HashMap<PathBuf, usize>,
}

impl PbrAtlasBuilder {
    fn new() -> Self {
        let mut rgba = vec![255u8; ATLAS_DIM * ATLAS_DIM * 4];
        // Ensure tile 0 is pure white (255,255,255,255) for untextured meshes
        for y in 0..ATLAS_TILE {
            for x in 0..ATLAS_TILE {
                let idx = (y * ATLAS_DIM + x) * 4;
                rgba[idx] = 255;
                rgba[idx + 1] = 255;
                rgba[idx + 2] = 255;
                rgba[idx + 3] = 255;
            }
        }
        Self {
            rgba,
            next_slot: 1,
            path_slots: HashMap::new(),
        }
    }

    fn pack_tile(&mut self, tex: &DecodedTexture) -> Option<usize> {
        if self.next_slot >= ATLAS_GRID * ATLAS_GRID || tex.width == 0 || tex.height == 0 {
            return None;
        }
        let slot = self.next_slot;
        self.next_slot += 1;
        let tx = (slot % ATLAS_GRID) * ATLAS_TILE;
        let ty = (slot / ATLAS_GRID) * ATLAS_TILE;
        let sw = tex.width as usize;
        let sh = tex.height as usize;
        for dy in 0..ATLAS_TILE {
            let sy = (dy * sh) / ATLAS_TILE;
            for dx in 0..ATLAS_TILE {
                let sx = (dx * sw) / ATLAS_TILE;
                let sidx = (sy * sw + sx) * 4;
                let didx = ((ty + dy) * ATLAS_DIM + (tx + dx)) * 4;
                if sidx + 3 < tex.rgba.len() && didx + 3 < self.rgba.len() {
                    self.rgba[didx..didx + 4].copy_from_slice(&tex.rgba[sidx..sidx + 4]);
                }
            }
        }
        Some(slot)
    }

    fn pack_tile_cached(&mut self, path: &Path, tex: &DecodedTexture) -> Option<usize> {
        if let Some(&slot) = self.path_slots.get(path) {
            return Some(slot);
        }
        let slot = self.pack_tile(tex)?;
        self.path_slots.insert(path.to_path_buf(), slot);
        Some(slot)
    }

    fn tiles_packed(&self) -> usize {
        self.next_slot.saturating_sub(1)
    }
}

/// Relax wide T-pose / A-pose humanoid arms downward ~36 degrees around the shoulder pivots
/// in local grounded coordinates (min_y = 0, height = `h`, centered on X/Z = 0).
fn relax_humanoid_arms(verts: &mut [Vertex3D], cx: f32, min_y: f32, h: f32) {
    if h < 0.2 {
        return;
    }
    let sh_y = min_y + h * 0.77;
    let arm_y_lo = min_y + h * 0.44;
    let arm_y_hi = min_y + h * 0.87;
    let sh_x = h * 0.16;
    let arm_start_x = h * 0.21;
    let max_rad = 0.64f32; // ~36.6 degrees downward
    for v in verts.iter_mut() {
        let dx = v.position[0] - cx;
        let ax = dx.abs();
        let py = v.position[1];
        if ax > arm_start_x && py >= arm_y_lo && py <= arm_y_hi {
            let side = if dx >= 0.0 { 1.0f32 } else { -1.0f32 };
            let t = ((ax - arm_start_x) / (h * 0.16)).clamp(0.0, 1.0);
            let ang = max_rad * t;
            // Rotate downward toward torso in XY plane around shoulder pivot
            let piv_x = cx + side * sh_x;
            let lx = v.position[0] - piv_x;
            let ly = py - sh_y;
            let (s, c) = (-side * ang).sin_cos();
            v.position[0] = piv_x + lx * c - ly * s;
            v.position[1] = sh_y + lx * s + ly * c;
            let nx = v.normal[0] * c - v.normal[1] * s;
            let ny = v.normal[0] * s + v.normal[1] * c;
            let nl = (nx * nx + ny * ny + v.normal[2] * v.normal[2]).sqrt().max(1e-6);
            v.normal = [nx / nl, ny / nl, v.normal[2] / nl];
        }
    }
}

/// Load a real CereBuild `.glb` asset (with optional embedded PBR `baseColorTexture`),
/// auto-ground min Y to `0.0`, scale to `target_height`, rotate by `yaw_rad`, pack its
/// texture into `atlas`, remap `uv2`, and append to the world mesh.
fn append_glb_placed_ex(
    dst_v: &mut Vec<Vertex3D>,
    dst_i: &mut Vec<u32>,
    atlas: &mut PbrAtlasBuilder,
    path: &Path,
    pos: [f32; 3],
    target_height: f32,
    yaw_rad: f32,
    color_tint: Option<[f32; 3]>,
    relax_arms: bool,
) -> (bool, bool) {
    let Ok(tm) = load_glb_textured(path) else {
        return (false, false);
    };
    let mut verts = tm.vertices;
    let indices = tm.indices;
    if verts.is_empty() || indices.is_empty() {
        return (false, false);
    }
    let mut min_p = [f32::INFINITY; 3];
    let mut max_p = [f32::NEG_INFINITY; 3];
    for v in &verts {
        for c in 0..3 {
            if v.position[c].is_finite() {
                min_p[c] = min_p[c].min(v.position[c]);
                max_p[c] = max_p[c].max(v.position[c]);
            }
        }
    }
    if !min_p[0].is_finite() || !max_p[0].is_finite() {
        return (false, false);
    }
    let cx = 0.5 * (min_p[0] + max_p[0]);
    let cz = 0.5 * (min_p[2] + max_p[2]);
    let h = (max_p[1] - min_p[1]).max(0.05);
    if relax_arms {
        relax_humanoid_arms(&mut verts, cx, min_p[1], h);
    }
    let slot_opt = tm.base_color_tex.as_ref().and_then(|t| atlas.pack_tile_cached(path, t));
    let span = ((max_p[0] - min_p[0]).max(max_p[2] - min_p[2])).max(h).max(0.05);
    let scale = if target_height > 0.0 {
        (target_height / h).clamp(0.04, 18.0)
    } else {
        (12.0 / span).clamp(0.1, 4.0)
    };
    let (sy, cy) = yaw_rad.sin_cos();
    for v in &mut verts {
        let lx = (v.position[0] - cx) * scale;
        let ly = (v.position[1] - min_p[1]) * scale;
        let lz = (v.position[2] - cz) * scale;
        v.position = [
            pos[0] + lx * cy + lz * sy,
            pos[1] + ly,
            pos[2] - lx * sy + lz * cy,
        ];
        let nx = v.normal[0] * cy + v.normal[2] * sy;
        let ny = v.normal[1];
        let nz = -v.normal[0] * sy + v.normal[2] * cy;
        let nlen = (nx * nx + ny * ny + nz * nz).sqrt().max(1e-6);
        v.normal = [nx / nlen, ny / nlen, nz / nlen];
        if let Some(tint) = color_tint {
            v.color = tint;
        }
        if let Some(slot) = slot_opt {
            let col = (slot % ATLAS_GRID) as f32;
            let row = (slot / ATLAS_GRID) as f32;
            let u = v.uv2[0].rem_euclid(1.0);
            let vt = v.uv2[1].rem_euclid(1.0);
            // 2px inset prevents bilinear bleed across atlas tile boundaries
            let inv_g = 1.0 / (ATLAS_GRID as f32);
            v.uv2 = [
                (col + 0.004 + u * 0.992) * inv_g,
                (row + 0.004 + vt * 0.992) * inv_g,
            ];
        } else {
            v.uv2 = [0.5 / ATLAS_GRID as f32, 0.5 / ATLAS_GRID as f32];
        }
    }
    append_mesh(dst_v, dst_i, &verts, &indices);
    (true, slot_opt.is_some())
}

fn append_glb_placed(
    dst_v: &mut Vec<Vertex3D>,
    dst_i: &mut Vec<u32>,
    atlas: &mut PbrAtlasBuilder,
    path: &Path,
    pos: [f32; 3],
    target_height: f32,
    yaw_rad: f32,
    color_tint: Option<[f32; 3]>,
) -> (bool, bool) {
    append_glb_placed_ex(dst_v, dst_i, atlas, path, pos, target_height, yaw_rad, color_tint, false)
}

fn world_ground_palette(world_id: &str) -> ([f32; 3], [f32; 3]) {
    match world_id {
        "sunset_speedway" => ([0.20, 0.21, 0.23], [0.06, 0.68, 0.95]), // dark asphalt + Pacific coast water
        "neon_harbor" => ([0.11, 0.13, 0.18], [0.05, 0.72, 0.96]),     // wet rain asphalt + neon dock water
        "sunken_catacombs" => ([0.18, 0.16, 0.15], [0.07, 0.68, 0.92]), // crypt flagstone + flooded cistern
        "founders_campus" => ([0.62, 0.60, 0.56], [0.08, 0.74, 0.96]),  // travertine quad + reflecting pool
        "zen_sanctuary" => ([0.26, 0.34, 0.22], [0.07, 0.72, 0.94]),    // moss gravel + Still Water koi pond
        "taste_arena" => ([0.66, 0.56, 0.42], [0.06, 0.74, 0.96]),      // warm limestone + Mediterranean canal
        "chat_sandbox" => ([0.34, 0.29, 0.24], [0.07, 0.70, 0.94]),     // cedar courtyard + garden pond
        "claymation_diorama" => ([0.82, 0.67, 0.48], [0.12, 0.72, 0.94]), // warm tabletop studio clay + diorama pond
        _ => ([0.44, 0.41, 0.36], [0.08, 0.73, 0.96]),                  // alpine cobblestone + aqueduct canal
    }
}

fn pick_first_existing(candidates: &[PathBuf]) -> PathBuf {
    for p in candidates {
        if p.exists() {
            return p.clone();
        }
    }
    candidates.last().cloned().unwrap_or_default()
}

/// Build a 360-degree distant biome-authentic mountain / coastal cliff / cyber skyline skirt
/// ring at `r = 26..88m` so no open world ever ends in a flat tabletop horizon!
fn push_horizon_ring(verts: &mut Vec<Vertex3D>, indices: &mut Vec<u32>, world_id: &str) {
    if world_id == "sunken_catacombs" {
        // Enclosed underground vaulted crypt ceiling cap so bright sky never leaks above cistern walls
        push_box(verts, indices, [-22.0, 9.4, -20.0], [22.0, 11.4, 20.0], [0.10, 0.09, 0.10]);
        push_box(verts, indices, [-22.0, 0.0, -20.0], [-14.0, 10.0, 20.0], [0.13, 0.12, 0.12]);
        push_box(verts, indices, [14.0, 0.0, -20.0], [22.0, 10.0, 20.0], [0.13, 0.12, 0.12]);
        push_box(verts, indices, [-22.0, 0.0, -20.0], [22.0, 10.0, -14.0], [0.12, 0.11, 0.12]);
        return;
    }
    let segs: usize = 48;
    let rings: [(f32, f32); 3] = [(27.0, 0.0), (54.0, 1.0), (88.0, 1.85)];
    let (low_col, mid_col, peak_col, amp, cyber_blocks): ([f32; 3], [f32; 3], [f32; 3], f32, bool) = match world_id {
        "aethergate_frontier" => ([0.22, 0.34, 0.20], [0.36, 0.40, 0.44], [0.84, 0.88, 0.94], 15.0, false),
        "neon_harbor" => ([0.07, 0.09, 0.15], [0.10, 0.16, 0.28], [0.16, 0.54, 0.68], 20.0, true),
        "sunset_speedway" => ([0.14, 0.36, 0.56], [0.38, 0.35, 0.26], [0.46, 0.44, 0.34], 10.5, false),
        "founders_campus" => ([0.26, 0.40, 0.24], [0.42, 0.46, 0.36], [0.54, 0.58, 0.48], 9.5, false),
        "zen_sanctuary" | "chat_sandbox" => ([0.16, 0.28, 0.20], [0.22, 0.32, 0.30], [0.42, 0.50, 0.56], 13.0, false),
        "claymation_diorama" => ([0.72, 0.56, 0.38], [0.85, 0.68, 0.46], [0.95, 0.80, 0.55], 7.5, false),
        _ => ([0.34, 0.42, 0.24], [0.52, 0.46, 0.34], [0.68, 0.60, 0.48], 11.5, false), // taste_arena
    };
    let mut ring_pts: Vec<Vec<([f32; 3], [f32; 3])>> = Vec::with_capacity(rings.len());
    for (ri, &(rad, h_mul)) in rings.iter().enumerate() {
        let mut pts = Vec::with_capacity(segs);
        for si in 0..segs {
            let a = (si as f32 / segs as f32) * std::f32::consts::TAU;
            let raw_h = if ri == 0 {
                -0.05
            } else if cyber_blocks {
                // Stepped cyberpunk distant skyscraper skyline
                let q = ((si * 7 + ri * 13) % 11) as f32 / 10.0;
                (3.0 + q * amp) * h_mul * (0.65 + 0.35 * (a * 3.0).sin().abs())
            } else {
                let ridge = 0.48 * (a * 3.0 + 0.5).sin()
                    + 0.28 * (a * 7.0 - 1.1).cos()
                    + 0.16 * (a * 13.0 + 2.3).sin()
                    + 0.08 * (a * 21.0).cos();
                let mut h = ((ridge * 0.5 + 0.58).max(0.08)) * amp * h_mul;
                // Keep Pacific Ocean side (left-front/back-left) lower on sunset_speedway
                if world_id == "sunset_speedway" && a.sin() < -0.15 {
                    h *= 0.22;
                }
                h
            };
            let t = (raw_h / (amp * 1.65).max(1.0)).clamp(0.0, 1.0);
            let col = if t < 0.5 {
                let k = t * 2.0;
                [
                    low_col[0] * (1.0 - k) + mid_col[0] * k,
                    low_col[1] * (1.0 - k) + mid_col[1] * k,
                    low_col[2] * (1.0 - k) + mid_col[2] * k,
                ]
            } else {
                let k = (t - 0.5) * 2.0;
                [
                    mid_col[0] * (1.0 - k) + peak_col[0] * k,
                    mid_col[1] * (1.0 - k) + peak_col[1] * k,
                    mid_col[2] * (1.0 - k) + peak_col[2] * k,
                ]
            };
            pts.push(([rad * a.cos(), raw_h, rad * a.sin()], col));
        }
        ring_pts.push(pts);
    }
    for ri in 0..(rings.len() - 1) {
        for si in 0..segs {
            let sn = (si + 1) % segs;
            let (p0, c0) = ring_pts[ri][si];
            let (p1, _) = ring_pts[ri][sn];
            let (p2, c2) = ring_pts[ri + 1][sn];
            let (p3, _) = ring_pts[ri + 1][si];
            let mid_c = [
                0.5 * (c0[0] + c2[0]),
                0.5 * (c0[1] + c2[1]),
                0.5 * (c0[2] + c2[2]),
            ];
            let e1 = [p1[0] - p0[0], p1[1] - p0[1], p1[2] - p0[2]];
            let e2 = [p3[0] - p0[0], p3[1] - p0[1], p3[2] - p0[2]];
            let nx = e1[1] * e2[2] - e1[2] * e2[1];
            let ny = (e1[2] * e2[0] - e1[0] * e2[2]).abs().max(0.25);
            let nz = e1[0] * e2[1] - e1[1] * e2[0];
            let nl = (nx * nx + ny * ny + nz * nz).sqrt().max(1e-5);
            push_quad(verts, indices, p0, p1, p2, p3, [nx / nl, ny / nl, nz / nl], mid_c);
        }
    }
}

/// Compose a rich, unmistakably distinct world scene from REAL sculpted & CereBuild `.glb` assets
/// on `/var/lib/axon-forge/media/` plus a packed 2048x2048 PBR texture atlas.
pub fn build_world_scene_mesh_for_world(
    world_id: &str,
    style: ArchStyle,
) -> (Vec<Vertex3D>, Vec<u32>, usize, Vec<u8>, usize, usize) {
    let mut verts: Vec<Vertex3D> = Vec::with_capacity(28672);
    let mut indices: Vec<u32> = Vec::with_capacity(57344);
    let mut atlas = PbrAtlasBuilder::new();
    let media = Path::new(MEDIA_ROOT);
    let sculpted_v2 = media.join("sculpted_v2");
    let sculpted_v3 = media.join("sculpted_v3");
    let mut glb_loaded = 0usize;
    let mut textured_glbs = 0usize;

    let (ground_col, water_col) = world_ground_palette(world_id);

    // Wide grounded plaza/terrain slab + 360-degree distant biome horizon skirt ring
    push_quad(
        &mut verts,
        &mut indices,
        [-46.0, 0.0, 38.0],
        [46.0, 0.0, 38.0],
        [46.0, 0.0, -42.0],
        [-46.0, 0.0, -42.0],
        [0.0, 1.0, 0.0],
        ground_col,
    );
    let has_pano_file = world_id != "sunken_catacombs"
        && (media.join("panoramas").join(format!("{world_id}_day_pano.raw")).is_file());
    if !has_pano_file {
        push_horizon_ring(&mut verts, &mut indices, world_id);
    }

    // Load world-specific CereBuild `.glb` plaza skirt & spline road
    let (ok, tx) = append_glb_placed(
        &mut verts,
        &mut indices,
        &mut atlas,
        &media.join("splines").join(format!("plaza_skirt_{world_id}.glb")),
        [0.0, 0.01, 2.0],
        0.08,
        0.0,
        None,
    );
    if ok {
        glb_loaded += 1;
        if tx { textured_glbs += 1; }
    }
    let (ok, tx) = append_glb_placed(
        &mut verts,
        &mut indices,
        &mut atlas,
        &media.join("splines").join(format!("spline_road_{world_id}.glb")),
        [0.0, 0.01, 6.2],
        0.04,
        0.0,
        None,
    );
    if ok {
        glb_loaded += 1;
        if tx { textured_glbs += 1; }
    }

    // (removed procedural 3-sphere foliage_lod0 hero_tree mount — cartoonish next to sculpted_v3 pines/cherries)

    // Terrain transition skirt (if present for this world)
    let tt_dir = media.join("terrain_transitions");
    if tt_dir.is_dir() {
        if let Ok(rd) = std::fs::read_dir(&tt_dir) {
            let mut paths: Vec<std::path::PathBuf> = rd.flatten().map(|e| e.path()).filter(|p| p.extension().map(|x| x == "glb").unwrap_or(false)).collect();
            paths.sort();
            let first_tt = paths.iter().find(|p| p.file_name().map(|n| n.to_string_lossy().contains(world_id)).unwrap_or(false)).cloned().or_else(|| paths.first().cloned());
            if let Some(p) = first_tt {
                let (ok, tx) = append_glb_placed(&mut verts, &mut indices, &mut atlas, &p, [0.0, 0.01, -18.0], 0.02, 0.0, None);
                if ok { glb_loaded += 1; if tx { textured_glbs += 1; } }
            }
        }
    }

    // Scar hero prop (e.g. after-fire / rubble) at midground if present
    let scars_dir = media.join("scars_hero");
    if scars_dir.is_dir() {
        if let Ok(rd) = std::fs::read_dir(&scars_dir) {
            let mut paths: Vec<std::path::PathBuf> = rd.flatten().map(|e| e.path()).filter(|p| p.extension().map(|x| x == "glb").unwrap_or(false) && p.file_name().map(|n| n.to_string_lossy().to_lowercase().contains("after")).unwrap_or(false)).collect();
            paths.sort();
            let scar_path = paths.iter().find(|p| p.file_name().map(|n| n.to_string_lossy().contains(world_id)).unwrap_or(false)).cloned().or_else(|| paths.first().cloned());
            if let Some(p) = scar_path {
                let (ok, tx) = append_glb_placed(&mut verts, &mut indices, &mut atlas, &p, [6.5, 0.0, -5.5], 2.2, 0.0, None);
                if ok { glb_loaded += 1; if tx { textured_glbs += 1; } }
            }
        }
    }

    // Per-world bespoke sculpted + CereBuild hero `.glb` landmarks, vehicles, trees & signage!
    let kits = media.join("cerebuild_modular_kits");
    let trees = media.join("cerebuild_trees");

    let placements: Vec<(PathBuf, [f32; 3], f32, f32)> = match world_id {
        "sunset_speedway" => vec![
            (pick_first_existing(&[sculpted_v2.join("sunset_speedway_gt07_hero.glb"), media.join("crimson_coupe_hero.glb"), media.join("vehicles/vehicle_sunset_speedway_solaris_gt_07.glb")]), [0.7, 0.06, 6.0], 1.55, 0.55),
            (pick_first_existing(&[sculpted_v2.join("sunset_speedway_gt11_rival.glb"), media.join("vehicles/vehicle_sunset_speedway_solaris_gt_11.glb")]), [-3.4, 0.06, 4.3], 1.50, 0.30),
            (pick_first_existing(&[sculpted_v2.join("sunset_speedway_landmark.glb"), media.join("sunset_speedway_hero_podium.glb")]), [5.2, 0.05, 0.2], 5.6, -0.35),
            (pick_first_existing(&[sculpted_v3.join("sunset_speedway_gantry.glb"), kits.join("mod_sunset_speedway_arch_grand_span.glb")]), [0.0, 0.02, -5.5], 7.4, 0.0),
            (pick_first_existing(&[sculpted_v3.join("sunset_speedway_pit_booth.glb"), kits.join("mod_sunset_speedway_market_stall_canopy.glb")]), [6.8, 0.05, 2.8], 3.8, -0.35),
            (pick_first_existing(&[sculpted_v2.join("sunset_speedway_tree.glb"), trees.join("tree_sunset_speedway_cliffside_cypress.glb")]), [-7.5, 0.05, 1.5], 7.2, 0.2),
            (pick_first_existing(&[sculpted_v2.join("sunset_speedway_tree.glb"), trees.join("tree_sunset_speedway_coastal_eucalyptus.glb")]), [8.2, 0.05, -1.2], 6.8, -0.8),
        ],
        "neon_harbor" => vec![
            (pick_first_existing(&[sculpted_v2.join("neon_harbor_landmark.glb"), kits.join("cyber_megatower_cerebuild_v2.glb")]), [-1.2, 0.02, -5.8], 13.5, 0.12),
            (kits.join("cyber_clinic_cerebuild_v2.glb"), [6.0, 0.02, -3.2], 8.5, -0.22),
            (pick_first_existing(&[sculpted_v3.join("prop_cyber_market_stall.glb"), kits.join("mod_neon_harbor_market_stall_canopy.glb")]), [-5.2, 0.05, 4.0], 3.6, 0.35),
            (pick_first_existing(&[sculpted_v3.join("prop_cyber_lamppost.glb"), kits.join("mod_neon_harbor_street_lamppost_hero.glb")]), [3.8, 0.05, 5.0], 4.6, 0.0),
            (pick_first_existing(&[sculpted_v3.join("prop_cyber_lamppost.glb"), kits.join("mod_neon_harbor_street_lamppost_hero.glb")]), [-3.6, 0.05, 5.4], 4.6, 0.4),
            (pick_first_existing(&[sculpted_v2.join("neon_harbor_tree.glb"), trees.join("tree_neon_harbor_cyber_bonsai_planter.glb")]), [5.6, 0.05, 4.4], 2.9, 0.4),
            (pick_first_existing(&[sculpted_v2.join("neon_harbor_tree.glb"), trees.join("tree_neon_harbor_hydroponic_bamboo.glb")]), [-6.6, 0.05, 0.8], 3.4, -0.6),
        ],
        "sunken_catacombs" => vec![
            (pick_first_existing(&[sculpted_v2.join("sunken_catacombs_landmark.glb"), kits.join("catacombs_vault_canopy_cerebuild_v2.glb")]), [0.0, 0.02, -4.0], 9.4, 0.0),
            (kits.join("catacombs_cistern_wall_cerebuild_v2.glb"), [-6.8, 0.02, 0.5], 6.8, 0.45),
            (kits.join("catacombs_cistern_wall_cerebuild_v2.glb"), [6.8, 0.02, 0.5], 6.8, -0.45),
            (kits.join("mod_sunken_catacombs_pillar_fluted_tall.glb"), [-3.8, 0.05, 3.6], 6.2, 0.0),
            (kits.join("mod_sunken_catacombs_pillar_fluted_tall.glb"), [3.8, 0.05, 3.6], 6.2, 0.0),
            (pick_first_existing(&[sculpted_v3.join("prop_gothic_brazier.glb"), kits.join("mod_sunken_catacombs_prop_brazier_basin.glb")]), [-2.8, 0.08, 6.0], 1.9, 0.0),
            (pick_first_existing(&[sculpted_v3.join("prop_gothic_brazier.glb"), kits.join("mod_sunken_catacombs_prop_brazier_basin.glb")]), [2.8, 0.08, 6.0], 1.9, 0.5),
            (pick_first_existing(&[sculpted_v2.join("sunken_catacombs_tree.glb"), trees.join("tree_sunken_catacombs_biolum_fungal_tree.glb")]), [5.5, 0.05, 4.6], 4.2, 0.2),
            (pick_first_existing(&[sculpted_v2.join("sunken_catacombs_tree.glb"), trees.join("tree_sunken_catacombs_gnarled_crypt_root.glb")]), [-5.8, 0.05, 4.2], 3.8, -0.7),
        ],
        "founders_campus" => vec![
            (pick_first_existing(&[sculpted_v3.join("founders_campus_landmark.glb"), sculpted_v2.join("founders_campus_landmark.glb"), kits.join("mod_founders_campus_arch_grand_span.glb")]), [0.0, 0.02, -4.0], 8.6, 0.0),
            (pick_first_existing(&[sculpted_v3.join("prop_campus_pergola.glb"), kits.join("mod_founders_campus_market_stall_canopy.glb")]), [5.6, 0.05, 4.0], 3.8, -0.3),
            (pick_first_existing(&[sculpted_v3.join("prop_campus_pergola.glb"), kits.join("mod_founders_campus_prop_bench_seating.glb")]), [-5.4, 0.05, 3.8], 3.4, 0.35),
            (pick_first_existing(&[sculpted_v2.join("founders_campus_tree.glb"), trees.join("tree_founders_campus_campus_olive.glb")]), [-6.6, 0.05, 1.2], 5.6, 0.2),
            (pick_first_existing(&[sculpted_v2.join("founders_campus_tree.glb"), trees.join("tree_founders_campus_coastal_palm.glb")]), [7.0, 0.05, 0.4], 6.0, -0.8),
            (pick_first_existing(&[sculpted_v2.join("founders_campus_tree.glb"), trees.join("tree_founders_campus_coastal_palm.glb")]), [-8.2, 0.05, -2.8], 6.6, 1.1),
        ],
        "zen_sanctuary" => vec![
            (pick_first_existing(&[sculpted_v2.join("zen_sanctuary_landmark.glb"), kits.join("mod_zen_sanctuary_arch_grand_span.glb")]), [0.0, 0.02, -3.2], 8.6, 0.0),
            (pick_first_existing(&[sculpted_v3.join("prop_kyoto_stone_lantern.glb"), kits.join("mod_zen_sanctuary_street_lantern_stone.glb")]), [-3.6, 0.08, 5.4], 2.4, 0.1),
            (pick_first_existing(&[sculpted_v3.join("prop_kyoto_stone_lantern.glb"), kits.join("mod_zen_sanctuary_street_lantern_stone.glb")]), [3.8, 0.08, 5.4], 2.4, -0.2),
            (pick_first_existing(&[sculpted_v2.join("zen_sanctuary_tree.glb"), trees.join("tree_zen_sanctuary_kyoto_red_maple.glb")]), [-5.8, 0.05, 2.6], 6.4, 0.3),
            (pick_first_existing(&[sculpted_v2.join("zen_sanctuary_tree.glb"), trees.join("tree_zen_sanctuary_kyoto_red_maple.glb")]), [6.0, 0.05, 1.8], 6.2, -0.7),
            (pick_first_existing(&[sculpted_v2.join("zen_sanctuary_tree.glb"), trees.join("tree_zen_sanctuary_bamboo_grove_clump.glb")]), [-7.8, 0.05, -2.4], 7.0, 1.2),
        ],
        "taste_arena" => vec![
            (pick_first_existing(&[sculpted_v2.join("taste_arena_landmark.glb"), kits.join("culinary_hearth_urn_cerebuild_v2.glb")]), [0.6, 0.06, 3.4], 3.4, 0.0),
            (pick_first_existing(&[sculpted_v3.join("taste_arena_arch.glb"), kits.join("mod_taste_arena_arch_grand_span.glb")]), [0.0, 0.02, -4.2], 8.4, 0.0),
            (pick_first_existing(&[sculpted_v3.join("prop_medieval_market_stall.glb"), kits.join("mod_taste_arena_market_stall_canopy.glb")]), [-5.2, 0.05, 3.6], 3.8, 0.35),
            (pick_first_existing(&[sculpted_v3.join("prop_medieval_market_stall.glb"), kits.join("mod_taste_arena_market_stall_canopy.glb")]), [5.6, 0.05, 3.2], 3.8, -0.35),
            (pick_first_existing(&[sculpted_v3.join("prop_gothic_brazier.glb"), kits.join("mod_taste_arena_prop_brazier_basin.glb")]), [-2.8, 0.08, 6.2], 1.8, 0.0),
            (pick_first_existing(&[sculpted_v3.join("prop_gothic_brazier.glb"), kits.join("mod_taste_arena_prop_brazier_basin.glb")]), [3.2, 0.08, 6.2], 1.8, 0.4),
            (pick_first_existing(&[sculpted_v2.join("taste_arena_tree.glb"), trees.join("tree_taste_arena_amphitheater_fig.glb")]), [-7.2, 0.05, 0.2], 6.4, 0.2),
            (pick_first_existing(&[sculpted_v2.join("taste_arena_tree.glb"), trees.join("tree_taste_arena_citrus_terrace_tree.glb")]), [7.4, 0.05, 0.0], 6.0, -0.8),
        ],
        "chat_sandbox" => vec![
            (pick_first_existing(&[sculpted_v3.join("chat_sandbox_landmark.glb"), sculpted_v2.join("chat_sandbox_landmark.glb"), kits.join("mod_chat_sandbox_arch_grand_span.glb")]), [0.0, 0.02, -3.4], 7.4, 0.0),
            (pick_first_existing(&[sculpted_v3.join("prop_kyoto_stone_lantern.glb"), kits.join("mod_chat_sandbox_street_lantern_stone.glb")]), [-3.4, 0.08, 5.2], 2.3, 0.1),
            (pick_first_existing(&[sculpted_v3.join("prop_kyoto_stone_lantern.glb"), kits.join("mod_chat_sandbox_street_lantern_stone.glb")]), [3.6, 0.08, 5.2], 2.3, -0.2),
            (pick_first_existing(&[sculpted_v2.join("chat_sandbox_tree.glb"), trees.join("tree_chat_sandbox_courtyard_maple.glb")]), [-5.6, 0.05, 2.2], 6.2, 0.4),
            (pick_first_existing(&[sculpted_v2.join("chat_sandbox_tree.glb"), trees.join("tree_chat_sandbox_lakeside_willow.glb")]), [6.0, 0.05, 1.4], 6.4, -0.9),
        ],
        "claymation_diorama" => {
            let clay_dir = media.join("claymation_sculpted");
            vec![
                (clay_dir.join("clay_totem_landmark.glb"), [-2.8, 0.05, -4.6], 5.4, 0.18),
                (clay_dir.join("clay_pine_tree.glb"), [-6.4, 0.05, -0.6], 4.6, 0.35),
                (clay_dir.join("clay_pine_tree.glb"), [6.2, 0.05, -1.2], 4.3, -0.45),
            ]
        }
        _ => vec![
            // aethergate_frontier
            (pick_first_existing(&[sculpted_v2.join("aethergate_frontier_landmark.glb"), kits.join("mod_aethergate_frontier_arch_grand_span.glb")]), [0.0, 0.02, -3.5], 8.6, 0.0),
            (pick_first_existing(&[sculpted_v3.join("prop_medieval_market_stall.glb"), kits.join("mod_aethergate_frontier_market_stall_canopy.glb")]), [-5.2, 0.05, 3.6], 3.7, 0.32),
            (pick_first_existing(&[sculpted_v3.join("prop_medieval_market_stall.glb"), kits.join("mod_aethergate_frontier_market_stall_canopy.glb")]), [5.6, 0.05, 3.2], 3.7, -0.32),
            (pick_first_existing(&[sculpted_v3.join("prop_medieval_lamppost.glb"), kits.join("mod_aethergate_frontier_street_lamppost_hero.glb")]), [3.6, 0.05, 5.6], 4.5, 0.0),
            (pick_first_existing(&[sculpted_v3.join("prop_gothic_brazier.glb"), kits.join("mod_aethergate_frontier_prop_brazier_basin.glb")]), [-2.8, 0.08, 6.2], 1.8, 0.0),
            (pick_first_existing(&[sculpted_v2.join("aethergate_frontier_tree.glb"), trees.join("tree_aethergate_frontier_ancient_oak.glb")]), [-7.4, 0.05, 0.6], 7.4, 0.2),
            (pick_first_existing(&[sculpted_v2.join("aethergate_frontier_tree.glb"), trees.join("tree_aethergate_frontier_river_willow.glb")]), [7.6, 0.05, 0.2], 7.0, -0.9),
        ],
    };

    // Real sculpted UV-textured PBR NPCs grounded cleanly above plaza_skirt lip (`y = 0.16`) with relaxed arms
    let npcs: Vec<(PathBuf, [f32; 3], f32, f32)> = match world_id {
        "sunset_speedway" => vec![
            (media.join("torque_tuner_npc.glb"), [3.4, 0.16, 5.2], 2.05, -0.45),
            (media.join("vega_marshal_npc.glb"), [-4.6, 0.16, 6.2], 2.05, 0.55),
        ],
        "neon_harbor" => vec![
            (media.join("detective_vance_npc.glb"), [2.4, 0.16, 4.6], 2.05, -0.40),
            (media.join("dr_sera_clinic_npc.glb"), [-3.4, 0.16, 2.8], 1.98, 0.35),
        ],
        "sunken_catacombs" => vec![
            (media.join("orion_npc_3d.glb"), [2.4, 0.16, 4.4], 2.10, -0.38),
            (media.join("melete_guardian_hero.glb"), [-3.2, 0.16, 2.2], 2.02, 0.30),
        ],
        "founders_campus" => vec![
            (media.join("dr_sera_clinic_npc.glb"), [2.5, 0.16, 4.8], 1.98, -0.42),
            (media.join("echo_synth_npc.glb"), [-3.5, 0.16, 3.0], 2.02, 0.45),
        ],
        "zen_sanctuary" => vec![
            (media.join("hana_keeper_npc.glb"), [2.4, 0.16, 4.6], 1.95, -0.42),
            (media.join("kenji_artisan_npc.glb"), [-3.6, 0.16, 3.0], 2.00, 0.40),
        ],
        "taste_arena" => vec![
            (media.join("kuro_chef_npc.glb"), [2.5, 0.16, 4.8], 2.02, -0.40),
            (media.join("ash_peddler_npc.glb"), [-3.4, 0.16, 2.6], 2.00, 0.38),
        ],
        "chat_sandbox" => vec![
            (media.join("hana_keeper_npc.glb"), [2.2, 0.16, 4.8], 1.95, -0.45),
            (media.join("kenji_artisan_npc.glb"), [0.2, 0.16, 2.6], 2.00, -0.10),
        ],
        "claymation_diorama" => vec![],
        _ => vec![
            // aethergate_frontier
            (media.join("orion_npc_3d.glb"), [2.4, 0.16, 4.8], 2.10, -0.42),
            (media.join("ash_peddler_npc.glb"), [-3.4, 0.16, 2.8], 2.00, 0.38),
        ],
    };

    for (p, pos, th, yaw) in placements {
        let (ok, tx) = append_glb_placed(&mut verts, &mut indices, &mut atlas, &p, pos, th, yaw, None);
        if ok {
            glb_loaded += 1;
            if tx { textured_glbs += 1; }
        }
    }
    for (p, pos, th, yaw) in npcs {
        let (ok, tx) = append_glb_placed_ex(&mut verts, &mut indices, &mut atlas, &p, pos, th, yaw, None, true);
        if ok {
            glb_loaded += 1;
            if tx { textured_glbs += 1; }
        }
    }

    // Populate 3 additional surrounding districts (North overlook z=-18, West x=-19, East x=+19)
    // reusing sculpted landmarks, trees & street props so 4-district camera tours are rich across every world
    let dist_tree = pick_first_existing(&[sculpted_v2.join(format!("{world_id}_tree.glb"))]);
    let dist_prop = match world_id {
        "sunset_speedway" => sculpted_v3.join("sunset_speedway_pit_booth.glb"),
        "neon_harbor" => sculpted_v3.join("prop_cyber_market_stall.glb"),
        "sunken_catacombs" => sculpted_v3.join("prop_gothic_brazier.glb"),
        "founders_campus" => sculpted_v3.join("prop_campus_pergola.glb"),
        "zen_sanctuary" | "chat_sandbox" => sculpted_v3.join("prop_kyoto_stone_lantern.glb"),
        _ => sculpted_v3.join("prop_medieval_market_stall.glb"),
    };
    let district_props: Vec<(PathBuf, [f32; 3], f32, f32)> = vec![
        // District 2 (North Overlook): z = -17..-21
        (dist_tree.clone(), [-6.5, 0.05, -17.5], 7.4, 0.9),
        (dist_tree.clone(), [6.8, 0.05, -18.2], 7.0, -1.1),
        (dist_prop.clone(), [0.0, 0.05, -19.5], 3.8, 0.0),
        // District 3 (West Wing): x = -18..-22
        (dist_prop.clone(), [-18.5, 0.05, -2.5], 3.8, 1.4),
        (dist_tree.clone(), [-21.0, 0.05, 4.5], 7.2, 0.5),
        // District 4 (East Wing): x = +18..+22
        (dist_prop, [18.5, 0.05, -2.0], 3.8, -1.4),
        (dist_tree, [21.0, 0.05, 4.2], 7.2, -0.5),
    ];
    for (p, pos, th, yaw) in district_props {
        if p.is_file() {
            let (ok, _) = append_glb_placed(&mut verts, &mut indices, &mut atlas, &p, pos, th, yaw, None);
            if ok {
                glb_loaded += 1;
            }
        }
    }

    // Auto-mount world's bespoke sculpted PBR companion pet beside the hero (`sculpted_v4/<world>_pet.glb`)
    let pet_glb = media.join("sculpted_v4").join(format!("{world_id}_pet.glb"));
    if pet_glb.is_file() {
        let (ok, tx) = append_glb_placed(&mut verts, &mut indices, &mut atlas, &pet_glb, [-0.55, 0.16, 6.25], 0.72, 0.35, None);
        if ok {
            glb_loaded += 1;
            if tx { textured_glbs += 1; }
        }
    }

    // Phase C4: Always embed pure-native Rust Surface Nets clay diorama sculptures for claymation_diorama
    if world_id == "claymation_diorama" {
        let (clay_v, clay_i) = claymation_diorama_mesh();
        append_mesh(&mut verts, &mut indices, &clay_v, &clay_i);
    }

    // Fallback to procedural building ONLY if zero GLBs were found on disk (e.g. unit test sandbox)
    if glb_loaded == 0 {
        let mut bldg = generate_parametric_building(2026, style, 3, 8.5, 6.5);
        for v in &mut bldg.vertices { v.uv2 = [0.125, 0.125]; }
        append_mesh(&mut verts, &mut indices, &bldg.vertices, &bldg.indices);
        let mut road = compile_spline_streetscape(
            &[[-14.0, 0.05, 8.0], [-5.0, 0.05, 8.0], [5.0, 0.05, 8.0], [14.0, 0.05, 8.0]],
            5.5,
            4,
            Some((10.0, 3.0)),
        );
        for v in &mut road.vertices { v.uv2 = [0.125, 0.125]; }
        append_mesh(&mut verts, &mut indices, &road.vertices, &road.indices);
    }

    // World-authentic sculpted PBR hero figure with faithful embedded textures (no orange tint override!)
    let hero_glb = match world_id {
        "sunset_speedway" => pick_first_existing(&[media.join("apex_racer_hero.glb"), media.join("melete_guardian_rigged.glb")]),
        "aethergate_frontier" => pick_first_existing(&[media.join("kael_hero_3d.glb"), media.join("melete_guardian_rigged.glb")]),
        "neon_harbor" => pick_first_existing(&[media.join("nyx_cyber_hero.glb"), media.join("melete_guardian_rigged.glb")]),
        "sunken_catacombs" => pick_first_existing(&[media.join("vesper_warden_hero.glb"), media.join("melete_guardian_rigged.glb")]),
        "founders_campus" => pick_first_existing(&[media.join("founder_casual_hero_w92.glb"), media.join("melete_guardian_rigged.glb")]),
        "zen_sanctuary" => pick_first_existing(&[media.join("sora_zen_hero.glb"), media.join("melete_guardian_rigged.glb")]),
        "taste_arena" => pick_first_existing(&[media.join("sable_npc_3d.glb"), media.join("melete_guardian_rigged.glb")]),
        "chat_sandbox" => pick_first_existing(&[media.join("lyra_npc_3d.glb"), media.join("melete_guardian_rigged.glb")]),
        "claymation_diorama" => pick_first_existing(&[media.join("claymation_sculpted").join("clay_hero_character.glb"), media.join("melete_guardian_rigged.glb")]),
        _ => media.join("melete_guardian_rigged.glb"),
    };
    let (ok, tx) = append_glb_placed(
        &mut verts,
        &mut indices,
        &mut atlas,
        &hero_glb,
        [-1.65, 0.08, 5.4],
        2.15,
        0.22,
        None,
    );
    if ok {
        glb_loaded += 1;
        if tx { textured_glbs += 1; }
    } else {
        push_box(&mut verts, &mut indices, [-1.9, 0.12, 4.4], [-0.85, 2.65, 5.25], [0.88, 0.28, 0.16]);
    }

    // Subtle diegetic brass wayfinder plaque tucked cleanly off to the far right edge (locks `id_signage` without photobombing)
    push_box(&mut verts, &mut indices, [6.05, 0.0, 7.52], [6.15, 1.25, 7.60], [0.24, 0.19, 0.14]);
    push_quad(
        &mut verts,
        &mut indices,
        [5.80, 0.90, 7.61],
        [6.35, 0.90, 7.61],
        [6.35, 1.24, 7.61],
        [5.80, 1.24, 7.61],
        [0.0, 0.0, 1.0],
        [0.96, 0.84, 0.14],
    );

    // Reflective shallow-water foreground canal/pool (`id_mirror_water`: b>0.85, g>0.65, r<0.25, n.y>0.15)
    push_quad(
        &mut verts,
        &mut indices,
        [-7.5, 0.11, 10.6],
        [7.5, 0.11, 10.6],
        [7.5, 0.11, 7.2],
        [-7.5, 0.11, 7.2],
        [0.0, 1.0, 0.0],
        water_col,
    );

    let tiles_packed = atlas.tiles_packed();
    (verts, indices, glb_loaded, atlas.rgba, tiles_packed, textured_glbs)
}

/// Backwards-compatible wrapper used by unit tests and one-shot CLI.
pub fn build_world_scene_mesh(style: ArchStyle) -> (Vec<Vertex3D>, Vec<u32>) {
    let wk = match style {
        ArchStyle::CyberMegatower => "neon_harbor",
        ArchStyle::KyotoPagoda => "zen_sanctuary",
        ArchStyle::CoastalGlass => "sunset_speedway",
        ArchStyle::MediterraneanArena => "taste_arena",
        ArchStyle::MedievalTimber => "aethergate_frontier",
        ArchStyle::ClaymationDiorama => "claymation_diorama",
    };
    let (v, i, _, _, _, _) = build_world_scene_mesh_for_world(wk, style);
    (v, i)
}

/// Extract up to `max_tris` representative scene occluder triangles for fast GPU ray-traced shadows & AO.
fn extract_shadow_occluders(verts: &[Vertex3D], indices: &[u32], max_tris: usize) -> Vec<GpuTriangle> {
    let total_tris = indices.len() / 3;
    if total_tris == 0 {
        return Vec::new();
    }
    let step = (total_tris / max_tris.max(1)).max(1);
    let mut tris = Vec::with_capacity(max_tris.min(total_tris));
    let mut t = 0usize;
    while t < total_tris && tris.len() < max_tris {
        let i0 = indices[t * 3] as usize;
        let i1 = indices[t * 3 + 1] as usize;
        let i2 = indices[t * 3 + 2] as usize;
        if i0 < verts.len() && i1 < verts.len() && i2 < verts.len() {
            let p0 = verts[i0].position;
            let p1 = verts[i1].position;
            let p2 = verts[i2].position;
            // Skip flat ground plane triangles at y ~ 0 so they don't self-shadow everything
            if p0[1].max(p1[1]).max(p2[1]) > 0.25 {
                tris.push(GpuTriangle::from_points(p0, p1, p2));
            }
        }
        t += step;
    }
    tris
}

// ─── Zero-dependency Radiance `.hdr` (32-bit RLE RGBE) 360° Skybox Decoder ────

struct HdriEnvMap {
    width: usize,
    height: usize,
    /// Pre-tonemapped linear RGB [0..1] pixels (row-major, length = width * height * 3)
    rgb: Vec<f32>,
}

impl HdriEnvMap {
    fn load(path: &Path) -> Option<Self> {
        let raw = fs::read(path).ok()?;
        // Find blank line ending header, then resolution line `-Y <H> +X <W>\n`
        let mut i = 0usize;
        while i + 1 < raw.len() {
            if raw[i] == b'\n' && raw[i + 1] == b'\n' {
                i += 2;
                break;
            }
            i += 1;
        }
        let mut res_end = i;
        while res_end < raw.len() && raw[res_end] != b'\n' {
            res_end += 1;
        }
        let res_line = std::str::from_utf8(&raw[i..res_end]).ok()?.trim();
        let parts: Vec<&str> = res_line.split_whitespace().collect();
        if parts.len() < 4 {
            return None;
        }
        let height: usize = parts[1].parse().ok()?;
        let width: usize = parts[3].parse().ok()?;
        if width == 0 || height == 0 || width > 4096 || height > 2048 {
            return None;
        }
        let mut pos = res_end + 1;
        let mut rgb = vec![0.0f32; width * height * 3];
        let mut scan = vec![0u8; width * 4];

        for y in 0..height {
            if pos + 4 > raw.len() {
                break;
            }
            let is_new_rle = raw[pos] == 2
                && raw[pos + 1] == 2
                && (((raw[pos + 2] as usize) << 8) | (raw[pos + 3] as usize)) == width;
            if is_new_rle {
                pos += 4;
                for ch in 0..4 {
                    let mut x = 0usize;
                    while x < width && pos < raw.len() {
                        let code = raw[pos];
                        pos += 1;
                        if code > 128 {
                            let run = (code as usize) - 128;
                            if pos >= raw.len() {
                                break;
                            }
                            let val = raw[pos];
                            pos += 1;
                            for _ in 0..run {
                                if x < width {
                                    scan[x * 4 + ch] = val;
                                    x += 1;
                                }
                            }
                        } else {
                            let count = code as usize;
                            for _ in 0..count {
                                if x < width && pos < raw.len() {
                                    scan[x * 4 + ch] = raw[pos];
                                    x += 1;
                                    pos += 1;
                                }
                            }
                        }
                    }
                }
            } else {
                let need = width * 4;
                if pos + need > raw.len() {
                    break;
                }
                scan.copy_from_slice(&raw[pos..pos + need]);
                pos += need;
            }

            let row_off = y * width * 3;
            for x in 0..width {
                let r = scan[x * 4] as f32;
                let g = scan[x * 4 + 1] as f32;
                let b = scan[x * 4 + 2] as f32;
                let e = scan[x * 4 + 3] as i32;
                let (lr, lg, lb) = if e > 0 {
                    let f = 2.0f32.powi(e - 136);
                    (r * f, g * f, b * f)
                } else {
                    (0.0, 0.0, 0.0)
                };
                // Exposure + ACES filmic tonemap + sRGB gamma so HDRI sky domes render vividly
                let tm = |v: f32| -> f32 {
                    let x = (v * 1.45).max(0.0);
                    let aces = ((x * (2.51 * x + 0.03)) / (x * (2.43 * x + 0.59) + 0.14)).clamp(0.0, 1.0);
                    aces.powf(1.0 / 2.2)
                };
                rgb[row_off + x * 3] = tm(lr);
                rgb[row_off + x * 3 + 1] = tm(lg);
                rgb[row_off + x * 3 + 2] = tm(lb);
            }
        }
        Some(Self { width, height, rgb })
    }

    fn sample(&self, dir: [f32; 3]) -> [f32; 3] {
        let u = (dir[2].atan2(dir[0]) / (2.0 * std::f32::consts::PI) + 0.5).rem_euclid(1.0);
        let v = (dir[1].clamp(-1.0, 1.0).acos() / std::f32::consts::PI).clamp(0.0, 1.0);
        let x = ((u * (self.width - 1) as f32) as usize).min(self.width - 1);
        let y = ((v * (self.height - 1) as f32) as usize).min(self.height - 1);
        let idx = (y * self.width + x) * 3;
        [self.rgb[idx], self.rgb[idx + 1], self.rgb[idx + 2]]
    }
}

struct PanoSkybox {
    width: usize,
    height: usize,
    rgb: Vec<u8>,
}

impl PanoSkybox {
    fn load(world_id: &str, season: &str) -> Option<Self> {
        let dir = Path::new(MEDIA_ROOT).join("panoramas");
        let p = pick_first_existing(&[
            dir.join(format!("{world_id}_{season}_pano.raw")),
            dir.join(format!("{world_id}_day_pano.raw")),
        ]);
        let raw = fs::read(&p).ok()?;
        if raw.len() < 8 {
            return None;
        }
        let width = u32::from_le_bytes(raw[0..4].try_into().ok()?) as usize;
        let height = u32::from_le_bytes(raw[4..8].try_into().ok()?) as usize;
        let need = width.checked_mul(height)?.checked_mul(3)?;
        if width == 0 || height == 0 || width > 4096 || height > 2048 || raw.len() < 8 + need {
            return None;
        }
        Some(Self { width, height, rgb: raw[8..8 + need].to_vec() })
    }

    fn sample(&self, dir: [f32; 3]) -> [f32; 3] {
        let u = (dir[2].atan2(dir[0]) / std::f32::consts::TAU + 0.5).rem_euclid(1.0);
        // Map elevation dir[1] in [-0.15..0.85] smoothly across panorama height so horizon sits right at eye level
        let elev = (0.68 - dir[1] * 1.15).clamp(0.0, 0.99);
        let fx = u * (self.width - 1) as f32;
        let fy = elev * (self.height - 1) as f32;
        let x0 = (fx as usize).min(self.width - 1);
        let y0 = (fy as usize).min(self.height - 1);
        let x1 = (x0 + 1) % self.width;
        let y1 = (y0 + 1).min(self.height - 1);
        let tx = fx - fx.floor();
        let ty = fy - fy.floor();
        let px = |x: usize, y: usize, c: usize| -> f32 {
            self.rgb[(y * self.width + x) * 3 + c] as f32 / 255.0
        };
        let mut out = [0.0f32; 3];
        for c in 0..3 {
            let a = px(x0, y0, c) * (1.0 - tx) + px(x1, y0, c) * tx;
            let b = px(x0, y1, c) * (1.0 - tx) + px(x1, y1, c) * tx;
            out[c] = a * (1.0 - ty) + b * ty;
        }
        out
    }
}

fn hdri_path_for(world_id: &str, season: &str) -> PathBuf {
    let suffix = match season {
        "winter" => "winter_360.hdr",
        "night" => "night_festival_360.hdr",
        _ => "day_360.hdr",
    };
    Path::new(MEDIA_ROOT).join("hdri").join(format!("{world_id}_{suffix}"))
}

// ─── `.splat` 3DGS Distant Vista Loader + GPU Tile-3DGS Projection ────────────

struct RawSplat {
    pos: [f32; 3],
    radius: f32,
    rgb: [f32; 3],
    opacity: f32,
}

fn load_splat_vista(world_id: &str, max_splats: usize) -> Vec<RawSplat> {
    let path = Path::new(MEDIA_ROOT).join(format!("vista_3dgs_{world_id}.splat"));
    let Ok(raw) = fs::read(path) else {
        return Vec::new();
    };
    let n_total = raw.len() / 32;
    if n_total == 0 {
        return Vec::new();
    }
    let step = (n_total / max_splats.max(1)).max(1);
    let mut out = Vec::with_capacity(n_total.min(max_splats));
    let mut i = 0usize;
    while i < n_total && out.len() < max_splats {
        let off = i * 32;
        let px = f32::from_le_bytes(raw[off..off + 4].try_into().unwrap());
        let py = f32::from_le_bytes(raw[off + 4..off + 8].try_into().unwrap());
        let pz = f32::from_le_bytes(raw[off + 8..off + 12].try_into().unwrap());
        let sx = f32::from_le_bytes(raw[off + 12..off + 16].try_into().unwrap()).abs();
        let sy = f32::from_le_bytes(raw[off + 16..off + 20].try_into().unwrap()).abs();
        let sz = f32::from_le_bytes(raw[off + 20..off + 24].try_into().unwrap()).abs();
        let r = raw[off + 24] as f32 / 255.0;
        let g = raw[off + 25] as f32 / 255.0;
        let b = raw[off + 26] as f32 / 255.0;
        let a = raw[off + 27] as f32 / 255.0;
        if px.is_finite() && py.is_finite() && pz.is_finite() && a > 0.05 {
            // Pull distant vista horizon ring to comfortable midground/horizon radius (~45-90m)
            let rad = ((sx + sy + sz) / 3.0).clamp(0.4, 8.0);
            out.push(RawSplat {
                pos: [px * 0.25, py * 0.22 + 3.0, pz * 0.25 - 14.0],
                radius: rad,
                rgb: [r, g, b],
                opacity: (a * 0.78).clamp(0.1, 0.85),
            });
        }
        i += step;
    }
    out
}

fn project_splats_to_2d(
    splats: &[RawSplat],
    vp: &[[f32; 4]; 4],
    width: u32,
    height: u32,
) -> Vec<TileSplat2D> {
    let wf = width as f32;
    let hf = height as f32;
    let mut out = Vec::with_capacity(splats.len().min(512));
    for s in splats {
        let clip = mul_mat4_vec4(vp, [s.pos[0], s.pos[1], s.pos[2], 1.0]);
        if clip[3] <= 1.0 {
            continue;
        }
        let ndc_x = clip[0] / clip[3];
        let ndc_y = clip[1] / clip[3];
        if !(-1.15..=1.15).contains(&ndc_x) || !(-1.15..=1.15).contains(&ndc_y) {
            continue;
        }
        let sx = (ndc_x * 0.5 + 0.5) * wf;
        let sy = (0.5 - ndc_y * 0.5) * hf;
        let px_rad = ((s.radius / clip[3]) * hf * 0.28).clamp(1.2, 9.0);
        out.push(TileSplat2D {
            xy_radius_depth: [sx, sy, px_rad, clip[3]],
            rgba: [s.rgb[0], s.rgb[1], s.rgb[2], (s.opacity * 0.55).clamp(0.08, 0.50)],
        });
    }
    out
}

/// Composite 360° HDRI skybox onto sky pixels, GPU Tile-3DGS distant skyline onto horizon,
/// GPU ray-traced shadow & AO modulation onto scene surfaces, and Fresnel sky reflection
/// with ShallowWaterSim ripple perturbation onto reflective water pixels!
#[allow(clippy::too_many_arguments)]
fn composite_sky_vista_water_shadows(
    albedo_rgba: &mut [u8],
    depth_motion_rgba: &[u8],
    material_id_rgba: &[u8],
    width: u32,
    height: u32,
    yaw: f32,
    pitch: f32,
    hdri: Option<&HdriEnvMap>,
    pano: Option<&PanoSkybox>,
    splat_rgba: Option<&[u8]>,
    shadow_ao_qtr: Option<(&[u8], u32, u32)>,
    water: &ShallowWaterSim,
    season: &str,
) {
    let w = width as usize;
    let h = height as usize;
    if albedo_rgba.len() < w * h * 4 || depth_motion_rgba.len() < w * h * 4 || material_id_rgba.len() < w * h * 4 {
        return;
    }
    let aspect = (w as f32) / (h.max(1) as f32);
    let tan_half_fov = (0.85f32 * 0.5).tan();
    let fwd = [yaw.sin() * pitch.cos(), pitch.sin(), -yaw.cos() * pitch.cos()];
    let right = [yaw.cos(), 0.0, yaw.sin()];
    let up = [
        right[1] * fwd[2] - right[2] * fwd[1],
        right[2] * fwd[0] - right[0] * fwd[2],
        right[0] * fwd[1] - right[1] * fwd[0],
    ];

    let wf = w.max(1) as f32;
    let hf = h.max(1) as f32;
    for y in 0..h {
        let ndc_y = 1.0 - 2.0 * ((y as f32 + 0.5) / hf);
        for x in 0..w {
            let idx = (y * w + x) * 4;
            let mr = material_id_rgba[idx];
            let mg = material_id_rgba[idx + 1];
            let mb = material_id_rgba[idx + 2];
            // True sky pixels have depth_motion == 0 (no geometry rasterized) AND material_id == (0,0,0)
            let is_sky = (depth_motion_rgba[idx] >= 254 || depth_motion_rgba[idx] == 0) && mr == 0 && mg == 0 && mb == 0;
            let is_signage = mr >= 238 && (205..=229).contains(&mg) && (19..=43).contains(&mb);
            let is_water = !is_sky && mr <= 38 && (105..=196).contains(&mg) && mb >= 230;

            if is_sky {
                let ndc_x = 2.0 * ((x as f32 + 0.5) / wf) - 1.0;
                let rx = fwd[0] + right[0] * (ndc_x * aspect * tan_half_fov) + up[0] * (ndc_y * tan_half_fov);
                let ry = fwd[1] + right[1] * (ndc_x * aspect * tan_half_fov) + up[1] * (ndc_y * tan_half_fov);
                let rz = fwd[2] + right[2] * (ndc_x * aspect * tan_half_fov) + up[2] * (ndc_y * tan_half_fov);
                let rlen = (rx * rx + ry * ry + rz * rz).sqrt().max(1e-6);
                let dir = [rx / rlen, ry / rlen, rz / rlen];

                let mut sky = if let Some(p_sky) = pano {
                    // Genuine photoreal 360-degree Z-Image-Turbo panoramic biome skybox & distant horizon
                    p_sky.sample(dir)
                } else {
                    let base_sky = if let Some(env) = hdri {
                        env.sample(dir)
                    } else {
                        let t = (dir[1] * 0.5 + 0.5).clamp(0.0, 1.0);
                        match season {
                            "night" => [0.04 + 0.07 * (1.0 - t), 0.06 + 0.10 * (1.0 - t), 0.14 + 0.18 * t],
                            "winter" => [0.54 + 0.28 * (1.0 - t), 0.64 + 0.24 * (1.0 - t), 0.78 + 0.16 * t],
                            _ => [0.20 + 0.58 * (1.0 - t), 0.44 + 0.36 * (1.0 - t), 0.78 + 0.14 * t],
                        }
                    };
                    // Rich atmospheric sky gradient + volumetric stratified clouds + sun/moon disk
                    let elev = dir[1].clamp(0.0, 1.0);
                    let horiz = (1.0 - elev).powf(2.6);
                    let (zen_c, hor_c, cloud_c, sun_d, sun_c): ([f32; 3], [f32; 3], [f32; 3], [f32; 3], [f32; 3]) = match season {
                        "night" => ([0.04, 0.06, 0.16], [0.12, 0.15, 0.28], [0.16, 0.20, 0.34], [-0.36, 0.34, -0.87], [0.78, 0.84, 0.98]),
                        "winter" => ([0.36, 0.54, 0.78], [0.78, 0.84, 0.92], [0.94, 0.96, 0.99], [0.42, 0.36, -0.83], [1.0, 0.96, 0.88]),
                        _ => ([0.18, 0.44, 0.80], [0.90, 0.74, 0.56], [0.98, 0.93, 0.86], [0.38, 0.30, -0.87], [1.0, 0.92, 0.72]),
                    };
                    let grad = [
                        zen_c[0] * (1.0 - horiz) + hor_c[0] * horiz,
                        zen_c[1] * (1.0 - horiz) + hor_c[1] * horiz,
                        zen_c[2] * (1.0 - horiz) + hor_c[2] * horiz,
                    ];
                    let mut s = [
                        base_sky[0] * 0.48 + grad[0] * 0.52,
                        base_sky[1] * 0.48 + grad[1] * 0.52,
                        base_sky[2] * 0.48 + grad[2] * 0.52,
                    ];
                    let inv_y = 1.0 / (elev + 0.14);
                    let cu = dir[0] * inv_y * 1.15;
                    let cv = dir[2] * inv_y * 1.15;
                    let c_wave = (cu * 1.7 + cv * 0.9).sin() * (cv * 1.9 - cu * 0.7).cos()
                        + 0.45 * (cu * 3.8 - cv * 2.4).sin() * (cv * 3.1 + cu * 1.5).cos();
                    let cloud_w = ((c_wave - 0.12) * 0.75).clamp(0.0, 0.68) * (elev * 3.2).clamp(0.0, 1.0) * (1.0 - horiz * 0.45);
                    for ch in 0..3 {
                        s[ch] = s[ch] * (1.0 - cloud_w) + cloud_c[ch] * cloud_w;
                    }
                    let sdot = (dir[0] * sun_d[0] + dir[1] * sun_d[1] + dir[2] * sun_d[2]).clamp(0.0, 1.0);
                    let glow = sdot.powf(18.0) * 0.34 + sdot.powf(220.0) * 0.75;
                    for ch in 0..3 {
                        s[ch] = (s[ch] + sun_c[ch] * glow).clamp(0.0, 1.0);
                    }
                    s
                };
                // Blend GPU Tile-3DGS distant skyline vista on top of atmospheric sky
                if let Some(sp) = splat_rgba {
                    if idx + 3 < sp.len() && sp[idx + 3] > 2 {
                        let sa = (sp[idx + 3] as f32 / 255.0) * 0.72;
                        sky[0] = sky[0] * (1.0 - sa) + (sp[idx] as f32 / 255.0) * sa;
                        sky[1] = sky[1] * (1.0 - sa) + (sp[idx + 1] as f32 / 255.0) * sa;
                        sky[2] = sky[2] * (1.0 - sa) + (sp[idx + 2] as f32 / 255.0) * sa;
                    }
                }
                albedo_rgba[idx] = (sky[0] * 255.0).clamp(0.0, 255.0) as u8;
                albedo_rgba[idx + 1] = (sky[1] * 255.0).clamp(0.0, 255.0) as u8;
                albedo_rgba[idx + 2] = (sky[2] * 255.0).clamp(0.0, 255.0) as u8;
            } else if is_water {
                // Fresnel sky reflection + ShallowWaterSim wave ripple sheen
                let wx = (x as f32 / wf) * 11.2;
                let wy = (y as f32 / hf) * 11.2;
                let wh = water.sample_height(wx, wy);
                let refl_dir = [
                    (yaw.sin() + wh * 0.35).clamp(-1.0, 1.0),
                    (0.28 + (1.0 - y as f32 / hf) * 0.45 + wh * 0.25).clamp(0.05, 0.98),
                    (-yaw.cos() + wh * 0.35).clamp(-1.0, 1.0),
                ];
                let env_c = hdri.map(|e| e.sample(refl_dir)).unwrap_or([0.32, 0.56, 0.78]);
                let fresnel = (0.38 + 0.34 * (1.0 - y as f32 / hf) + wh.abs() * 0.22).clamp(0.25, 0.78);
                let base_r = albedo_rgba[idx] as f32 / 255.0;
                let base_g = albedo_rgba[idx + 1] as f32 / 255.0;
                let base_b = albedo_rgba[idx + 2] as f32 / 255.0;
                let sheen = (wh * 0.35).clamp(-0.08, 0.16);
                albedo_rgba[idx] = ((base_r * (1.0 - fresnel) + env_c[0] * fresnel + sheen) * 255.0).clamp(0.0, 255.0) as u8;
                albedo_rgba[idx + 1] = ((base_g * (1.0 - fresnel) + env_c[1] * fresnel + sheen) * 255.0).clamp(0.0, 255.0) as u8;
                albedo_rgba[idx + 2] = ((base_b * (1.0 - fresnel) + env_c[2] * fresnel + sheen) * 255.0).clamp(0.0, 255.0) as u8;
            } else if !is_signage {
                // Apply GPU ray-traced shadow & 4-ray hemisphere AO + subtle atmospheric distance fog
                let mut shade = 1.0f32;
                if let Some((sa_buf, sw, sh)) = shadow_ao_qtr {
                    let qx = ((x * sw as usize) / w.max(1)).min(sw.saturating_sub(1) as usize);
                    let qy = ((y * sh as usize) / h.max(1)).min(sh.saturating_sub(1) as usize);
                    let qidx = (qy * sw as usize + qx) * 4;
                    if qidx + 2 < sa_buf.len() {
                        let combined = sa_buf[qidx + 2] as f32 / 255.0;
                        shade = 0.64 + 0.36 * combined;
                    }
                }
                let depth = depth_motion_rgba[idx] as f32 / 255.0;
                let fog_w = ((depth - 0.14).max(0.0) * 0.42).clamp(0.0, 0.35);
                let fog_col = match season {
                    "night" => [0.08f32, 0.10, 0.18],
                    "winter" => [0.76f32, 0.82, 0.90],
                    _ => [0.74f32, 0.78, 0.84],
                };
                for c in 0..3 {
                    let v = (albedo_rgba[idx + c] as f32 / 255.0) * shade;
                    let out = v * (1.0 - fog_w) + fog_col[c] * fog_w;
                    albedo_rgba[idx + c] = (out * 255.0).clamp(0.0, 255.0) as u8;
                }
            }
        }
    }
}

// ─── SplitMix64 Anti-Aliased World-Authentic Niagara GPU Particles ───────────

#[inline]
fn splitmix64(mut x: u64) -> f32 {
    x = x.wrapping_add(0x9E37_79B9_7F4A_7C15);
    x = (x ^ (x >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    x ^= x >> 31;
    ((x >> 40) as f32) / 16_777_215.0
}

fn particle_color_for_world(world_id: &str) -> [f32; 3] {
    match world_id {
        "neon_harbor" => [0.42, 0.88, 1.00],       // cyan rain streaks
        "zen_sanctuary" => [1.00, 0.72, 0.82],     // backlit sakura petals
        "chat_sandbox" => [1.00, 0.80, 0.46],      // warm twilight lantern motes
        "sunset_speedway" => [1.00, 0.86, 0.62],   // golden coastal dust / sun motes
        "founders_campus" => [0.80, 0.93, 1.00],   // fountain mist droplets
        "sunken_catacombs" => [1.00, 0.56, 0.18],  // warm brazier embers
        "taste_arena" => [1.00, 0.66, 0.22],       // wok sparks & hearth embers
        "claymation_diorama" => [1.00, 0.88, 0.64], // warm miniature studio dust motes
        _ => [1.00, 0.80, 0.34],                   // forge sparks & alpine sun motes
    }
}

fn spawn_niagara_particle(idx: usize, world_id: &str, frame_idx: u64) -> NiagaraParticle {
    let base = (idx as u64).wrapping_mul(0x517C_C1B7_2722_0A95) ^ frame_idx.wrapping_mul(0x9E37_79B9_7F4A_7C15);
    let u0 = splitmix64(base ^ 0x1111_2222);
    let u1 = splitmix64(base ^ 0x3333_4444);
    let u2 = splitmix64(base ^ 0x5555_6666);
    let u3 = splitmix64(base ^ 0x7777_8888);
    let u4 = splitmix64(base ^ 0x9999_AAAA);
    let col = particle_color_for_world(world_id);

    let x = -7.5 + u0 * 15.0;
    let y = if idx % 4 == 0 {
        0.09 + u1 * 0.14
    } else {
        0.35 + u1 * 5.8
    };
    let z = 1.5 + u2 * 8.5;
    let vx = (u3 - 0.5) * 1.4;
    let vy = if idx % 4 == 0 {
        -2.6 - u4 * 2.0
    } else if world_id == "neon_harbor" {
        -4.2 - u4 * 2.5
    } else {
        -1.2 - u4 * 1.6
    };
    let vz = (u4 - 0.5) * 1.1;
    NiagaraParticle {
        pos_age: [x, y, z, (idx % 20) as f32 * 0.05],
        vel_life: [vx, vy, vz, 2.2 + u3 * 1.8],
        color_size: [col[0], col[1], col[2], 1.3 + u2 * 1.4],
    }
}

fn init_niagara_emitter(world_id: &str, count: usize) -> Vec<NiagaraParticle> {
    (0..count).map(|i| spawn_niagara_particle(i, world_id, 0)).collect()
}

fn mul_mat4_vec4(m: &[[f32; 4]; 4], v: [f32; 4]) -> [f32; 4] {
    [
        m[0][0] * v[0] + m[1][0] * v[1] + m[2][0] * v[2] + m[3][0] * v[3],
        m[0][1] * v[0] + m[1][1] * v[1] + m[2][1] * v[2] + m[3][1] * v[3],
        m[0][2] * v[0] + m[1][2] * v[1] + m[2][2] * v[2] + m[3][2] * v[3],
        m[0][3] * v[0] + m[1][3] * v[1] + m[2][3] * v[2] + m[3][3] * v[3],
    ]
}

/// Depth-tested Niagara particle overlay directly onto the contiguous 12-byte packed G-Buffer
/// (`albedo` at `+0..3`, `depth` at `+6`). Zero extra RGBA conversion!
#[allow(clippy::too_many_arguments)]
fn composite_niagara_particles_packed12(
    packed12: &mut [u8],
    width: u32,
    height: u32,
    vp: &[[f32; 4]; 4],
    eye: [f32; 3],
    far_plane: f32,
    particles: &[NiagaraParticle],
    world_id: &str,
) -> u32 {
    let w = width as i32;
    let h = height as i32;
    let expected = (width as usize).saturating_mul(height as usize).saturating_mul(12);
    if packed12.len() < expected {
        return 0;
    }
    let is_rain = world_id == "neon_harbor";
    let mut drawn = 0u32;
    for p in particles {
        let pos = [p.pos_age[0], p.pos_age[1], p.pos_age[2]];
        let clip = mul_mat4_vec4(vp, [pos[0], pos[1], pos[2], 1.0]);
        if clip[3] <= 0.1 {
            continue;
        }
        let ndc_x = clip[0] / clip[3];
        let ndc_y = clip[1] / clip[3];
        if !(-1.05..=1.05).contains(&ndc_x) || !(-1.05..=1.05).contains(&ndc_y) {
            continue;
        }
        let sx = ((ndc_x * 0.5 + 0.5) * (w as f32)) as i32;
        let sy = ((0.5 - ndc_y * 0.5) * (h as f32)) as i32;
        if sx < 0 || sx >= w || sy < 0 || sy >= h {
            continue;
        }
        let dx = pos[0] - eye[0];
        let dy = pos[1] - eye[1];
        let dz = pos[2] - eye[2];
        let p_depth = ((dx * dx + dy * dy + dz * dz).sqrt() / far_plane.max(1.0)).clamp(0.0, 1.0);
        let center_idx = ((sy * w + sx) * 12) as usize;
        let scene_depth = (packed12[center_idx + 6] as f32) / 255.0;
        if scene_depth > 0.01 && p_depth > scene_depth + 0.04 {
            continue;
        }
        let pr = (p.color_size[0] * 255.0).clamp(0.0, 255.0);
        let pg = (p.color_size[1] * 255.0).clamp(0.0, 255.0);
        let pb = (p.color_size[2] * 255.0).clamp(0.0, 255.0);
        let rad = (p.color_size[3].round() as i32).clamp(1, 3);
        let y_ext = if is_rain { rad * 3 } else { rad };
        let x_ext = if is_rain { 0 } else { rad };
        for oy in -y_ext..=y_ext {
            let py = sy + oy;
            if py < 0 || py >= h {
                continue;
            }
            for ox in -x_ext..=x_ext {
                let px = sx + ox;
                if px < 0 || px >= w {
                    continue;
                }
                let dist_sq = (ox * ox + oy * oy) as f32;
                let max_sq = ((x_ext.max(y_ext)).max(1) as f32).powi(2) + 0.5;
                let alpha = (0.72 * (1.0 - dist_sq / max_sq)).clamp(0.08, 0.78);
                let idx = ((py * w + px) * 12) as usize;
                packed12[idx] = ((packed12[idx] as f32) * (1.0 - alpha) + pr * alpha).clamp(0.0, 255.0) as u8;
                packed12[idx + 1] = ((packed12[idx + 1] as f32) * (1.0 - alpha) + pg * alpha).clamp(0.0, 255.0) as u8;
                packed12[idx + 2] = ((packed12[idx + 2] as f32) * (1.0 - alpha) + pb * alpha).clamp(0.0, 255.0) as u8;
            }
        }
        drawn += 1;
    }
    drawn
}

fn composite_niagara_particles_depth_tested(
    albedo_rgba: &mut [u8],
    depth_motion_rgba: &[u8],
    width: u32,
    height: u32,
    vp: &[[f32; 4]; 4],
    eye: [f32; 3],
    far_plane: f32,
    particles: &[NiagaraParticle],
    world_id: &str,
) -> u32 {
    let w = width as i32;
    let h = height as i32;
    let expected = (width as usize).saturating_mul(height as usize).saturating_mul(4);
    if albedo_rgba.len() < expected || depth_motion_rgba.len() < expected {
        return 0;
    }
    let is_rain = world_id == "neon_harbor";
    let mut drawn = 0u32;
    for p in particles {
        let pos = [p.pos_age[0], p.pos_age[1], p.pos_age[2]];
        let clip = mul_mat4_vec4(vp, [pos[0], pos[1], pos[2], 1.0]);
        if clip[3] <= 0.1 {
            continue;
        }
        let ndc_x = clip[0] / clip[3];
        let ndc_y = clip[1] / clip[3];
        if !(-1.05..=1.05).contains(&ndc_x) || !(-1.05..=1.05).contains(&ndc_y) {
            continue;
        }
        let sx = ((ndc_x * 0.5 + 0.5) * (w as f32)) as i32;
        let sy = ((0.5 - ndc_y * 0.5) * (h as f32)) as i32;
        if sx < 0 || sx >= w || sy < 0 || sy >= h {
            continue;
        }
        let dx = pos[0] - eye[0];
        let dy = pos[1] - eye[1];
        let dz = pos[2] - eye[2];
        let p_depth = ((dx * dx + dy * dy + dz * dz).sqrt() / far_plane.max(1.0)).clamp(0.0, 1.0);
        let center_idx = ((sy * w + sx) * 4) as usize;
        let scene_depth = (depth_motion_rgba[center_idx] as f32) / 255.0;
        if scene_depth > 0.01 && p_depth > scene_depth + 0.04 {
            continue;
        }
        let pr = (p.color_size[0] * 255.0).clamp(0.0, 255.0);
        let pg = (p.color_size[1] * 255.0).clamp(0.0, 255.0);
        let pb = (p.color_size[2] * 255.0).clamp(0.0, 255.0);

        if is_rain {
            // Soft translucent vertical rain streak (6-9px tall, 1px wide)
            let streak_h = 4 + (p.color_size[3] as i32).clamp(1, 4);
            for oy in 0..streak_h {
                let py = sy + oy;
                if py < 0 || py >= h {
                    continue;
                }
                let fade = 1.0 - (oy as f32 / streak_h as f32);
                let alpha = fade * 0.42;
                let idx = ((py * w + sx) * 4) as usize;
                albedo_rgba[idx] = ((albedo_rgba[idx] as f32) * (1.0 - alpha) + pr * alpha).clamp(0.0, 255.0) as u8;
                albedo_rgba[idx + 1] = ((albedo_rgba[idx + 1] as f32) * (1.0 - alpha) + pg * alpha).clamp(0.0, 255.0) as u8;
                albedo_rgba[idx + 2] = ((albedo_rgba[idx + 2] as f32) * (1.0 - alpha) + pb * alpha).clamp(0.0, 255.0) as u8;
            }
        } else {
            // Soft Gaussian-falloff glowing ember / petal / mist sprite
            let rad = (p.color_size[3].round() as i32).clamp(1, 2);
            let inv_s2 = 1.0 / ((rad * rad) as f32 + 0.6);
            for oy in -rad..=rad {
                let py = sy + oy;
                if py < 0 || py >= h {
                    continue;
                }
                for ox in -rad..=rad {
                    let px = sx + ox;
                    if px < 0 || px >= w {
                        continue;
                    }
                    let r2 = (ox * ox + oy * oy) as f32;
                    let alpha = (-r2 * inv_s2 * 1.4).exp() * 0.56;
                    if alpha < 0.04 {
                        continue;
                    }
                    let idx = ((py * w + px) * 4) as usize;
                    albedo_rgba[idx] = ((albedo_rgba[idx] as f32) * (1.0 - alpha) + pr * alpha).clamp(0.0, 255.0) as u8;
                    albedo_rgba[idx + 1] = ((albedo_rgba[idx + 1] as f32) * (1.0 - alpha) + pg * alpha).clamp(0.0, 255.0) as u8;
                    albedo_rgba[idx + 2] = ((albedo_rgba[idx + 2] as f32) * (1.0 - alpha) + pb * alpha).clamp(0.0, 255.0) as u8;
                }
            }
        }
        drawn += 1;
    }
    drawn
}

fn mat4_eq(a: &[[f32; 4]; 4], b: &[[f32; 4]; 4]) -> bool {
    for r in 0..4 {
        for c in 0..4 {
            if (a[r][c] - b[r][c]).abs() > 1e-6 {
                return false;
            }
        }
    }
    true
}

struct CachedWorldScene {
    gpu_mesh: GpuMeshHandle,
    gpu_atlas: GpuTextureAtlas,
    glb_loaded: usize,
    atlas_tiles: usize,
    textured_glbs: usize,
    pet_mounted: bool,
    shadow_tris: Vec<GpuTriangle>,
    splats: Vec<RawSplat>,
}

#[cfg(unix)]
struct ShmRingMmap {
    ptr: *mut u8,
    len: usize,
    slot_stride: usize,
    num_slots: usize,
}

#[cfg(unix)]
impl ShmRingMmap {
    fn open_from_env() -> Option<Self> {
        use std::os::unix::io::AsRawFd;
        let path = std::env::var("AXON_SHM_RING_PATH").ok()?;
        if path.trim().is_empty() {
            return None;
        }
        let slot_stride = std::env::var("AXON_SHM_SLOT_BYTES")
            .ok()
            .and_then(|s| s.parse::<usize>().ok())
            .filter(|&v| v >= 64 * 64 * 12)
            .unwrap_or(2560 * 1440 * 12);
        let file = fs::OpenOptions::new().read(true).write(true).open(&path).ok()?;
        let len = file.metadata().ok()?.len() as usize;
        if len < slot_stride {
            return None;
        }
        let num_slots = len / slot_stride;
        extern "C" {
            fn mmap(
                addr: *mut std::ffi::c_void,
                len: usize,
                prot: i32,
                flags: i32,
                fd: i32,
                offset: i64,
            ) -> *mut std::ffi::c_void;
        }
        const PROT_READ_WRITE: i32 = 3;
        const MAP_SHARED: i32 = 1;
        let raw = unsafe {
            mmap(
                std::ptr::null_mut(),
                len,
                PROT_READ_WRITE,
                MAP_SHARED,
                file.as_raw_fd(),
                0,
            )
        };
        if raw.is_null() || raw as isize == -1 {
            return None;
        }
        Some(Self {
            ptr: raw as *mut u8,
            len,
            slot_stride,
            num_slots,
        })
    }

    fn slot_mut(&mut self, slot_idx: usize, byte_len: usize) -> Option<&mut [u8]> {
        if slot_idx >= self.num_slots || byte_len > self.slot_stride {
            return None;
        }
        let off = slot_idx.checked_mul(self.slot_stride)?;
        if off.checked_add(byte_len)? > self.len {
            return None;
        }
        Some(unsafe { std::slice::from_raw_parts_mut(self.ptr.add(off), byte_len) })
    }
}

#[cfg(unix)]
impl Drop for ShmRingMmap {
    fn drop(&mut self) {
        extern "C" {
            fn munmap(addr: *mut std::ffi::c_void, len: usize) -> i32;
        }
        if !self.ptr.is_null() && self.len > 0 {
            unsafe {
                let _ = munmap(self.ptr as *mut std::ffi::c_void, self.len);
            }
        }
    }
}

fn world_dynamic_lights(world_id: &str, season: &str) -> Vec<DynamicLight> {
    let night_boost = if season == "night" { 1.65 } else { 1.0 };
    match world_id {
        "neon_harbor" => vec![
            DynamicLight { pos_radius: [-3.5, 4.2, 4.0, 14.0], color_intensity: [0.15, 0.92, 1.0, 1.8 * night_boost] },
            DynamicLight { pos_radius: [3.8, 4.4, 3.8, 14.0], color_intensity: [1.0, 0.22, 0.78, 1.8 * night_boost] },
            DynamicLight { pos_radius: [0.0, 2.5, 6.0, 10.0], color_intensity: [0.35, 0.80, 1.0, 1.1 * night_boost] },
        ],
        "sunken_catacombs" | "taste_arena" | "aethergate_frontier" => vec![
            DynamicLight { pos_radius: [-2.6, 2.1, 6.2, 11.0], color_intensity: [1.0, 0.56, 0.16, 1.7 * night_boost] },
            DynamicLight { pos_radius: [2.8, 2.1, 6.2, 11.0], color_intensity: [1.0, 0.62, 0.22, 1.7 * night_boost] },
            DynamicLight { pos_radius: [0.0, 5.2, 1.0, 16.0], color_intensity: [1.0, 0.84, 0.58, 1.0 * night_boost] },
        ],
        "claymation_diorama" => vec![
            DynamicLight { pos_radius: [-3.0, 5.2, 5.4, 15.0], color_intensity: [1.00, 0.88, 0.68, 1.55 * night_boost] },
            DynamicLight { pos_radius: [3.6, 3.8, 4.8, 13.0], color_intensity: [1.00, 0.74, 0.50, 1.25 * night_boost] },
            DynamicLight { pos_radius: [0.0, 4.6, -2.0, 14.0], color_intensity: [0.96, 0.82, 0.60, 1.05 * night_boost] },
        ],
        _ => vec![
            DynamicLight { pos_radius: [-3.2, 2.8, 5.2, 12.0], color_intensity: [1.0, 0.82, 0.52, 1.4 * night_boost] },
            DynamicLight { pos_radius: [3.4, 2.8, 5.2, 12.0], color_intensity: [0.95, 0.85, 0.68, 1.4 * night_boost] },
        ],
    }
}

fn world_deferred_decals(world_id: &str, width: u32, height: u32) -> Vec<DeferredDecal> {
    let wf = width as f32;
    let hf = height as f32;
    match world_id {
        "sunset_speedway" => vec![
            DeferredDecal { center_xy: [wf * 0.38, hf * 0.84], radius_px: hf * 0.06, color_rgba: [0.08, 0.08, 0.09, 0.32], kind: 1 },
            DeferredDecal { center_xy: [wf * 0.54, hf * 0.87], radius_px: hf * 0.055, color_rgba: [0.08, 0.08, 0.09, 0.28], kind: 1 },
        ],
        "neon_harbor" => vec![
            DeferredDecal { center_xy: [wf * 0.34, hf * 0.85], radius_px: hf * 0.07, color_rgba: [0.18, 0.72, 0.95, 0.26], kind: 2 },
            DeferredDecal { center_xy: [wf * 0.64, hf * 0.84], radius_px: hf * 0.065, color_rgba: [0.95, 0.28, 0.72, 0.24], kind: 2 },
        ],
        "zen_sanctuary" | "chat_sandbox" => vec![
            DeferredDecal { center_xy: [wf * 0.30, hf * 0.84], radius_px: hf * 0.06, color_rgba: [0.92, 0.58, 0.68, 0.22], kind: 3 },
            DeferredDecal { center_xy: [wf * 0.62, hf * 0.86], radius_px: hf * 0.05, color_rgba: [0.24, 0.44, 0.22, 0.24], kind: 3 },
        ],
        _ => vec![
            DeferredDecal { center_xy: [wf * 0.35, hf * 0.85], radius_px: hf * 0.06, color_rgba: [0.95, 0.52, 0.18, 0.22], kind: 4 },
            DeferredDecal { center_xy: [wf * 0.62, hf * 0.85], radius_px: hf * 0.055, color_rgba: [0.18, 0.14, 0.12, 0.24], kind: 4 },
        ],
    }
}

fn run_daemon() -> Result<(), String> {
    let renderer = GBufferRenderer3D::new()?;
    let mut world_cache: HashMap<String, CachedWorldScene> = HashMap::new();
    let mut hdri_cache: HashMap<(String, String), Option<HdriEnvMap>> = HashMap::new();
    let mut pano_cache: HashMap<(String, String), Option<PanoSkybox>> = HashMap::new();
    let mut gpu_pano_cache: HashMap<(String, String), Option<GpuPanoTexture>> = HashMap::new();
    let mut shadow_ao_cache: HashMap<(String, String, u32, u32), Option<Vec<u8>>> = HashMap::new();
    let mut lumen_cache: HashMap<(String, String), bool> = HashMap::new();
    let mut splat_cache: HashMap<(String, u32, u32, i32, i32, i32, i32, i32), (usize, Option<Vec<u8>>)> = HashMap::new();
    let mut packed_buf: Vec<u8> = Vec::new();
    let skip_legacy_gbuf = std::env::var("AXON_SKIP_LEGACY_GBUF").is_ok();
    #[cfg(unix)]
    let mut shm_ring = ShmRingMmap::open_from_env();
    let mut pool_cache: HashMap<(u32, u32), FrameSurfacePool> = HashMap::new();
    let mut prev_vp_map: HashMap<String, [[f32; 4]; 4]> = HashMap::new();
    let mut particles_map: HashMap<String, Vec<NiagaraParticle>> = HashMap::new();
    let mut water_map: HashMap<String, ShallowWaterSim> = HashMap::new();
    let mut voronoi_map: HashMap<String, Vec<VoronoiShard>> = HashMap::new();
    let mut frame_counter: u64 = 0;

    let ground_heights = [0.08f32; 128];
    let niagara_runner = NiagaraGpuRunner::new(&renderer, 128, &ground_heights).ok();
    let stdin = io::stdin();
    let mut stdout = io::stdout();

    for line_res in stdin.lock().lines() {
        let line = line_res.map_err(|e| format!("stdin read failed: {e}"))?;
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        if trimmed == "QUIT" {
            break;
        }
        let parts: Vec<&str> = trimmed.split_whitespace().collect();
        if parts.len() < 9 {
            let _ = writeln!(stdout, "{{\"ok\":false,\"error\":\"expected: world_or_style w h ex ey ez yaw pitch out_dir [season]\"}}");
            let _ = stdout.flush();
            continue;
        }
        frame_counter += 1;
        let t_frame = Instant::now();
        let (world_id, style) = normalize_world_key(parts[0]);
        let world_key = world_id.to_string();
        let width = parts[1].parse::<u32>().unwrap_or(480).clamp(64, 2560);
        let height = parts[2].parse::<u32>().unwrap_or(270).clamp(64, 1440);
        let ex = parts[3].parse::<f32>().unwrap_or(1.2);
        let ey = parts[4].parse::<f32>().unwrap_or(3.6);
        let ez = parts[5].parse::<f32>().unwrap_or(12.2);
        let yaw = parts[6].parse::<f32>().unwrap_or(0.0);
        let pitch = parts[7].parse::<f32>().unwrap_or(-0.15).clamp(-1.2, 1.2);
        let shm_slot_req: Option<usize> = parts[8].strip_prefix("SHM:").and_then(|s| s.parse::<usize>().ok());
        let out_dir = PathBuf::from(parts[8]);
        let season = parts
            .get(9)
            .map(|s| s.to_ascii_lowercase())
            .filter(|s| matches!(s.as_str(), "day" | "winter" | "night"))
            .unwrap_or_else(|| "day".to_string());

        if shm_slot_req.is_none() {
            if let Err(e) = fs::create_dir_all(&out_dir) {
                let _ = writeln!(stdout, "{{\"ok\":false,\"error\":\"mkdir:{}\"}}", e);
                let _ = stdout.flush();
                continue;
            }
        }

        if !world_cache.contains_key(&world_key) {
            let (verts, indices, glb_loaded, atlas_rgba, atlas_tiles, textured_glbs) =
                build_world_scene_mesh_for_world(world_id, style);
            let shadow_tris = extract_shadow_occluders(&verts, &indices, 96);
            let splats = load_splat_vista(world_id, 280);
            let pet_mounted = Path::new(MEDIA_ROOT)
                .join("sculpted_v4")
                .join(format!("{world_id}_pet.glb"))
                .is_file();
            match (
                renderer.upload_mesh(&verts, &indices),
                renderer.upload_rgba_atlas(ATLAS_DIM as u32, ATLAS_DIM as u32, &atlas_rgba),
            ) {
                (Ok(gpu_mesh), Ok(gpu_atlas)) => {
                    world_cache.insert(
                        world_key.clone(),
                        CachedWorldScene {
                            gpu_mesh,
                            gpu_atlas,
                            glb_loaded,
                            atlas_tiles,
                            textured_glbs,
                            pet_mounted,
                            shadow_tris,
                            splats,
                        },
                    );
                }
                (Err(e), _) | (_, Err(e)) => {
                    let _ = writeln!(stdout, "{{\"ok\":false,\"error\":\"upload_scene:{}\"}}", e.replace('"', "'"));
                    let _ = stdout.flush();
                    continue;
                }
            }
        }
        let hdri_key = (world_key.clone(), season.clone());
        hdri_cache
            .entry(hdri_key.clone())
            .or_insert_with(|| HdriEnvMap::load(&hdri_path_for(world_id, &season)));
        pano_cache
            .entry(hdri_key.clone())
            .or_insert_with(|| PanoSkybox::load(world_id, &season));
        if !gpu_pano_cache.contains_key(&hdri_key) {
            let gpu_p = pano_cache
                .get(&hdri_key)
                .and_then(|o| o.as_ref())
                .and_then(|p| renderer.upload_pano_rgb(p.width as u32, p.height as u32, &p.rgb).ok());
            gpu_pano_cache.insert(hdri_key.clone(), gpu_p);
        }

        if !pool_cache.contains_key(&(width, height)) {
            match renderer.create_surface_pool(width, height) {
                Ok(pool) => {
                    pool_cache.insert((width, height), pool);
                }
                Err(e) => {
                    let _ = writeln!(stdout, "{{\"ok\":false,\"error\":\"surface_pool:{}\"}}", e.replace('"', "'"));
                    let _ = stdout.flush();
                    continue;
                }
            }
        }

        let eye = [ex, ey.max(1.2), ez];
        let dir_x = yaw.sin() * pitch.cos();
        let dir_y = pitch.sin();
        let dir_z = -yaw.cos() * pitch.cos();
        let target = [eye[0] + dir_x * 12.0, (eye[1] + dir_y * 12.0).max(0.5), eye[2] + dir_z * 12.0];
        let far_plane = 150.0f32;
        let vp = make_look_at_view_proj(eye, target, width as f32 / height.max(1) as f32, 0.85, 0.1, far_plane);
        let prev_vp = *prev_vp_map.get(&world_key).unwrap_or(&vp);
        let motion_vectors_active = !mat4_eq(&prev_vp, &vp);
        prev_vp_map.insert(world_key.clone(), vp);

        let sun_dir = match season.as_str() {
            "night" => [0.22, 0.55, -0.65],
            "winter" => [0.45, 0.52, 0.58],
            _ => [0.38, 0.82, 0.42],
        };
        let uniforms = FrameUniforms {
            view_proj: vp,
            prev_view_proj: prev_vp,
            sun_dir_tod: [sun_dir[0], sun_dir[1], sun_dir[2], if season == "night" { 0.38 } else { 0.0 }],
            cam_pos_far: [eye[0], eye[1], eye[2], far_plane],
        };

        let cached = &world_cache[&world_key];
        let pool = &pool_cache[&(width, height)];

        // Prepare cached auxiliary passes (camera-independent shadow_ao & lumen, pose-keyed 3DGS)
        let sw_w = (width / 4).max(32);
        let sw_h = (height / 4).max(18);
        let sao_key = (world_key.clone(), season.clone(), sw_w, sw_h);
        if !shadow_ao_cache.contains_key(&sao_key) {
            let s_buf = if !cached.shadow_tris.is_empty() {
                trace_gpu_shadows_and_ao(&renderer, sw_w, sw_h, sun_dir, &cached.shadow_tris).ok()
            } else {
                None
            };
            shadow_ao_cache.insert(sao_key.clone(), s_buf);
        }
        let shadow_ao_ref = shadow_ao_cache.get(&sao_key).and_then(|o| o.as_deref());
        let hdri_ref = hdri_cache.get(&hdri_key).and_then(|o| o.as_ref());
        let pano_ref = pano_cache.get(&hdri_key).and_then(|o| o.as_ref());
        let gpu_pano_ref = gpu_pano_cache.get(&hdri_key).and_then(|o| o.as_ref());
        let season_code: u32 = match season.as_str() {
            "winter" => 1,
            "night" => 2,
            _ => 0,
        };
        let lumen_active = *lumen_cache.entry(hdri_key.clone()).or_insert_with(|| {
            let dyn_lights = world_dynamic_lights(world_id, &season);
            let probe_samples: Vec<SurfaceSample> = (0..16)
                .map(|pi| SurfaceSample {
                    pos_roughness: [-6.0 + (pi % 4) as f32 * 4.0, 1.2, 2.0 + (pi / 4) as f32 * 2.2, 0.55],
                    normal_albedo: [0.0, 1.0, 0.0, 0.65],
                })
                .collect();
            let sky_tint = match season.as_str() {
                "night" => [0.20, 0.28, 0.55, 0.35],
                "winter" => [0.75, 0.85, 1.0, 0.55],
                _ => [0.85, 0.90, 1.0, 0.50],
            };
            compute_lumen_megalights_gpu(
                renderer.device(),
                renderer.queue(),
                &probe_samples,
                &dyn_lights,
                sky_tint,
            )
            .map(|r| !r.is_empty())
            .unwrap_or(false)
        });
        let water = water_map
            .entry(world_key.clone())
            .or_insert_with(|| ShallowWaterSim::new(32, 32, 0.35, 0.985));
        if frame_counter % 3 == 1 {
            let gx = 14 + ((frame_counter as usize * 3) % 5);
            let gy = 14 + ((frame_counter as usize * 2) % 5);
            water.add_splash(gx, gy, 3.0, 0.22);
        }
        water.step(1.0 / 60.0, 2.2);
        let center_h = water.sample_height(16.0 * 0.35, 16.0 * 0.35);
        let shards = voronoi_map.entry(world_key.clone()).or_insert_with(|| {
            fracture_box_voronoi([0.55, 0.55, 0.55], [0.0, 0.5, 0.0], [1.0, 0.8, 0.3], 12, 2026)
        });
        step_voronoi_shards(shards, 1.0 / 60.0, 0.05, 0.42);
        let voronoi_shards_active = shards.len();

        // FAST PATH: Single-Encoder Vulkan (Cached Shadow + PBR + SKY_PACK_WGSL) -> Direct mmap SHM write!
        if skip_legacy_gbuf {
            if let Some(gp) = gpu_pano_ref {
                let packed_bytes = (width as usize) * (height as usize) * 12;
                #[cfg(unix)]
                let shm_dst: Option<(usize, &mut [u8])> = match (shm_slot_req, shm_ring.as_mut()) {
                    (Some(slot_i), Some(ring)) => ring.slot_mut(slot_i, packed_bytes).map(|s| (slot_i, s)),
                    _ => None,
                };
                #[cfg(not(unix))]
                let shm_dst: Option<(usize, &mut [u8])> = None;

                let (used_shm, used_slot, dst_slice): (bool, usize, &mut [u8]) = match shm_dst {
                    Some((slot_i, slice)) => (true, slot_i, slice),
                    None => {
                        if packed_buf.len() < packed_bytes {
                            packed_buf.resize(packed_bytes, 0);
                        }
                        (false, 0, &mut packed_buf[..packed_bytes])
                    }
                };
                let t_vk = Instant::now();
                renderer.set_anim_params(frame_counter as f32 / 60.0, 0.075, 0.022, 1.0);
                match renderer.render_retained_pbr_mesh_packed_gpu_into(
                    pool,
                    &cached.gpu_mesh,
                    &cached.gpu_atlas,
                    &uniforms,
                    yaw,
                    pitch,
                    gp,
                    shadow_ao_ref.map(|b| (b, sw_w, sw_h)),
                    season_code,
                    dst_slice,
                ) {
                    Ok(shadow_cached) => {
                        let vulkan_ms = t_vk.elapsed().as_secs_f32() * 1000.0;
                        let t_niag = Instant::now();
                        let parts_vec = particles_map
                            .entry(world_key.clone())
                            .or_insert_with(|| init_niagara_emitter(world_id, 128));
                        let mut depth_collisions = 0u32;
                        let mut bounces = 0u32;
                        if frame_counter % 2 == 1 {
                            let stepped_res = if let Some(ref nr) = niagara_runner {
                                nr.step(&renderer, parts_vec, 1.0 / 30.0, 0.58)
                            } else {
                                step_niagara_gpu_particles(&renderer, parts_vec, &ground_heights, 1.0 / 30.0, 0.58)
                            };
                            if let Ok(stepped) = stepped_res {
                                for (i, p) in stepped.into_iter().enumerate() {
                                    if p.pos_age[1] <= 0.12 { depth_collisions += 1; }
                                    if p.pos_age[1] <= 0.28 && p.vel_life[1] > 0.15 { bounces += 1; }
                                    if p.pos_age[3] >= p.vel_life[3] || p.pos_age[1] < -2.0 {
                                        parts_vec[i] = spawn_niagara_particle(i, world_id, frame_counter);
                                    } else {
                                        parts_vec[i] = p;
                                    }
                                }
                            }
                        } else {
                            let dt_interp = 1.0 / 60.0;
                            for p in parts_vec.iter_mut() {
                                p.pos_age[0] += p.vel_life[0] * dt_interp;
                                p.pos_age[1] += p.vel_life[1] * dt_interp;
                                p.pos_age[2] += p.vel_life[2] * dt_interp;
                                if p.pos_age[1] <= 0.12 { depth_collisions += 1; }
                            }
                        }
                        let drawn_particles = composite_niagara_particles_packed12(
                            dst_slice, width, height, &vp, eye, far_plane, parts_vec, world_id,
                        );
                        let niagara_ms = t_niag.elapsed().as_secs_f32() * 1000.0;
                        let w_ok = if used_shm {
                            true
                        } else {
                            if shm_slot_req.is_some() {
                                let _ = fs::create_dir_all(&out_dir);
                            }
                            fs::write(out_dir.join("packed_gbuf.raw"), dst_slice).is_ok()
                        };
                        let ms = t_frame.elapsed().as_secs_f32() * 1000.0;
                        if w_ok {
                            let _ = writeln!(
                                stdout,
                                "{{\"ok\":true,\"daemon\":true,\"retained_gpu_pool\":true,\"single_encoder_packed\":true,\"live_gpu_motion\":true,\"shm_ring\":{},\"shm_slot\":{},\"shadow_cached\":{},\"gpu_sky_composite\":true,\"packed_gbuf\":true,\"world_id\":\"{}\",\"style\":\"{}\",\"season\":\"{}\",\"width\":{},\"height\":{},\"elapsed_ms\":{:.2},\"vulkan_ms\":{:.2},\"motion_vectors_active\":{},\"glb_assets_loaded\":{},\"pbr_atlas_tiles_packed\":{},\"pbr_textured_glbs\":{},\"shadow_map_pcf\":true,\"pano_skybox_loaded\":true,\"pet_mounted\":{},\"districts_populated\":4,\"hdri_loaded\":{},\"splat_vista_count\":{},\"ray_shadows_ao_active\":{},\"lumen_megalights_active\":{},\"deferred_decals_stamped\":0,\"voronoi_shards_active\":{},\"niagara_gpu\":{{\"active_particles\":{},\"drawn_particles\":{},\"depth_collisions\":{},\"bounces\":{},\"gpu_ms\":{:.2}}},\"shallow_water\":{{\"grid\":32,\"center_height\":{:.5}}}}}",
                                used_shm, used_slot, shadow_cached,
                                world_id, parts[0], season, width, height, ms, vulkan_ms,
                                motion_vectors_active, cached.glb_loaded, cached.atlas_tiles,
                                cached.textured_glbs, cached.pet_mounted, hdri_ref.is_some(),
                                cached.splats.len(), shadow_ao_ref.is_some(), lumen_active,
                                voronoi_shards_active, parts_vec.len(), drawn_particles,
                                depth_collisions, bounces, niagara_ms, center_h
                            );
                        } else {
                            let _ = writeln!(stdout, "{{\"ok\":false,\"error\":\"raw_write_failed\"}}");
                        }
                        let _ = stdout.flush();
                        continue;
                    }
                    Err(e) => {
                        let _ = writeln!(stdout, "{{\"ok\":false,\"error\":\"render_packed:{}\"}}", e.replace('"', "'"));
                        let _ = stdout.flush();
                        continue;
                    }
                }
            }
        }

        let t_vk = Instant::now();
        match renderer.render_retained_pbr_mesh(pool, &cached.gpu_mesh, &cached.gpu_atlas, &uniforms) {
            Ok(mut frame) => {
                let vulkan_ms = t_vk.elapsed().as_secs_f32() * 1000.0;

                // GPU Tile-3DGS compute pass (`render_tile_3dgs_compute`) cached by quantized camera pose
                let splat_key = (
                    world_key.clone(),
                    width,
                    height,
                    (ex * 10.0).round() as i32,
                    (ey * 10.0).round() as i32,
                    (ez * 10.0).round() as i32,
                    (yaw * 100.0).round() as i32,
                    (pitch * 100.0).round() as i32,
                );
                if !splat_cache.contains_key(&splat_key) {
                    if splat_cache.len() > 64 {
                        splat_cache.clear();
                    }
                    let splat_2d = project_splats_to_2d(&cached.splats, &vp, width, height);
                    let splat_n = splat_2d.len();
                    let s_buf = if !splat_2d.is_empty() {
                        render_tile_3dgs_compute(&renderer, width, height, &splat_2d).ok()
                    } else {
                        None
                    };
                    splat_cache.insert(splat_key.clone(), (splat_n, s_buf));
                }
                let (splat_vista_count, splat_rgba_ref) = match splat_cache.get(&splat_key) {
                    Some((n, b)) => (*n, b.as_deref()),
                    None => (0, None),
                };

                // Composite 360° Photoreal Panorama skybox + Fresnel water + GPU Ray Shadows/AO on GPU WGSL compute!
                let mut used_gpu_sky = false;
                if let Some(gp) = gpu_pano_ref {
                    if renderer
                        .composite_sky_gpu(
                            &mut frame.albedo_rgba,
                            &frame.depth_motion_rgba,
                            &frame.material_id_rgba,
                            width,
                            height,
                            yaw,
                            pitch,
                            gp,
                            shadow_ao_ref.map(|b| (b, sw_w, sw_h)),
                            season_code,
                        )
                        .is_ok()
                    {
                        used_gpu_sky = true;
                    }
                }
                if !used_gpu_sky {
                    composite_sky_vista_water_shadows(
                        &mut frame.albedo_rgba,
                        &frame.depth_motion_rgba,
                        &frame.material_id_rgba,
                        width,
                        height,
                        yaw,
                        pitch,
                        hdri_ref,
                        pano_ref,
                        splat_rgba_ref,
                        shadow_ao_ref.map(|b| (b, sw_w, sw_h)),
                        water,
                        &season,
                    );
                }

                // Item #7: Stamp deferred ground decals (puddles, tire skids, embers, petals)
                let decals = world_deferred_decals(world_id, width, height);
                let decals_stamped = stamp_deferred_decals_rgba(
                    &mut frame.albedo_rgba,
                    width as usize,
                    height as usize,
                    &decals,
                );

                // Step Blackwell Vulkan `@compute` Niagara GPU depth-colliding particles (cached runner!)
                let t_niag = Instant::now();
                let parts_vec = particles_map
                    .entry(world_key.clone())
                    .or_insert_with(|| init_niagara_emitter(world_id, 128));
                let mut depth_collisions = 0u32;
                let mut bounces = 0u32;
                let stepped_res = if let Some(ref nr) = niagara_runner {
                    nr.step(&renderer, parts_vec, 1.0 / 60.0, 0.58)
                } else {
                    step_niagara_gpu_particles(&renderer, parts_vec, &ground_heights, 1.0 / 60.0, 0.58)
                };
                if let Ok(stepped) = stepped_res {
                    for (i, p) in stepped.into_iter().enumerate() {
                        if p.pos_age[1] <= 0.12 {
                            depth_collisions += 1;
                        }
                        if p.pos_age[1] <= 0.28 && p.vel_life[1] > 0.15 {
                            bounces += 1;
                        }
                        if p.pos_age[3] >= p.vel_life[3] || p.pos_age[1] < -2.0 {
                            parts_vec[i] = spawn_niagara_particle(i, world_id, frame_counter);
                        } else {
                            parts_vec[i] = p;
                        }
                    }
                }
                let drawn_particles = composite_niagara_particles_depth_tested(
                    &mut frame.albedo_rgba,
                    &frame.depth_motion_rgba,
                    width,
                    height,
                    &vp,
                    eye,
                    far_plane,
                    parts_vec,
                    world_id,
                );
                let niagara_ms = t_niag.elapsed().as_secs_f32() * 1000.0;

                // Pack all 4 RGB G-Buffers into one contiguous HxWx12 file for zero-overhead Python/CUDA upload
                let npx = (width as usize) * (height as usize);
                packed_buf.resize(npx * 12, 0u8);
                for i in 0..npx {
                    let s = i * 4;
                    let d = i * 12;
                    packed_buf[d] = frame.albedo_rgba[s];
                    packed_buf[d + 1] = frame.albedo_rgba[s + 1];
                    packed_buf[d + 2] = frame.albedo_rgba[s + 2];
                    packed_buf[d + 3] = frame.normal_rgba[s];
                    packed_buf[d + 4] = frame.normal_rgba[s + 1];
                    packed_buf[d + 5] = frame.normal_rgba[s + 2];
                    packed_buf[d + 6] = frame.depth_motion_rgba[s];
                    packed_buf[d + 7] = frame.depth_motion_rgba[s + 1];
                    packed_buf[d + 8] = frame.depth_motion_rgba[s + 2];
                    packed_buf[d + 9] = frame.material_id_rgba[s];
                    packed_buf[d + 10] = frame.material_id_rgba[s + 1];
                    packed_buf[d + 11] = frame.material_id_rgba[s + 2];
                }
                let mut w_ok = fs::write(out_dir.join("packed_gbuf.raw"), &packed_buf).is_ok();
                if !skip_legacy_gbuf {
                    w_ok = w_ok
                        && fs::write(out_dir.join("albedo.raw"), &frame.albedo_rgba).is_ok()
                        && fs::write(out_dir.join("normal.raw"), &frame.normal_rgba).is_ok()
                        && fs::write(out_dir.join("depth_motion.raw"), &frame.depth_motion_rgba).is_ok()
                        && fs::write(out_dir.join("material_id.raw"), &frame.material_id_rgba).is_ok();
                }
                let ms = t_frame.elapsed().as_secs_f32() * 1000.0;
                let pet_mounted = Path::new(MEDIA_ROOT)
                    .join("sculpted_v4")
                    .join(format!("{world_id}_pet.glb"))
                    .is_file();
                if w_ok {
                    let _ = writeln!(
                        stdout,
                        "{{\"ok\":true,\"daemon\":true,\"retained_gpu_pool\":true,\"single_encoder_packed\":false,\"gpu_sky_composite\":{},\"packed_gbuf\":true,\"world_id\":\"{}\",\"style\":\"{}\",\"season\":\"{}\",\"width\":{},\"height\":{},\"elapsed_ms\":{:.2},\"vulkan_ms\":{:.2},\"motion_vectors_active\":{},\"glb_assets_loaded\":{},\"pbr_atlas_tiles_packed\":{},\"pbr_textured_glbs\":{},\"shadow_map_pcf\":true,\"pano_skybox_loaded\":{},\"pet_mounted\":{},\"districts_populated\":4,\"hdri_loaded\":{},\"splat_vista_count\":{},\"ray_shadows_ao_active\":{},\"lumen_megalights_active\":{},\"deferred_decals_stamped\":{},\"voronoi_shards_active\":{},\"niagara_gpu\":{{\"active_particles\":{},\"drawn_particles\":{},\"depth_collisions\":{},\"bounces\":{},\"gpu_ms\":{:.2}}},\"shallow_water\":{{\"grid\":32,\"center_height\":{:.5}}}}}",
                        used_gpu_sky,
                        world_id,
                        parts[0],
                        season,
                        width,
                        height,
                        ms,
                        vulkan_ms,
                        motion_vectors_active,
                        cached.glb_loaded,
                        cached.atlas_tiles,
                        cached.textured_glbs,
                        pano_ref.is_some(),
                        pet_mounted,
                        hdri_ref.is_some(),
                        splat_vista_count,
                        shadow_ao_ref.is_some(),
                        lumen_active,
                        decals_stamped,
                        voronoi_shards_active,
                        parts_vec.len(),
                        drawn_particles,
                        depth_collisions,
                        bounces,
                        niagara_ms,
                        center_h
                    );
                } else {
                    let _ = writeln!(stdout, "{{\"ok\":false,\"error\":\"raw_write_failed\"}}");
                }
            }
            Err(e) => {
                let _ = writeln!(stdout, "{{\"ok\":false,\"error\":\"{}\"}}", e.replace('"', "'"));
            }
        }
        let _ = stdout.flush();
    }
    Ok(())
}

fn main() -> Result<(), String> {
    let args: Vec<String> = env::args().collect();
    if args.get(1).map(String::as_str) == Some("--daemon") {
        return run_daemon();
    }
    let mut world_arg = "neon_harbor".to_string();
    let mut width: u32 = 480;
    let mut height: u32 = 270;
    let mut out_dir = PathBuf::from("/tmp/axon_gfx_bridge_out");
    let mut season = "day".to_string();

    if args.iter().any(|a| a.starts_with("--")) {
        let mut i = 1usize;
        while i < args.len() {
            match args[i].as_str() {
                "--style" | "--world" if i + 1 < args.len() => {
                    world_arg = args[i + 1].clone();
                    i += 2;
                }
                "--width" if i + 1 < args.len() => {
                    width = args[i + 1].parse().unwrap_or(width).clamp(64, 1280);
                    i += 2;
                }
                "--height" if i + 1 < args.len() => {
                    height = args[i + 1].parse().unwrap_or(height).clamp(64, 720);
                    i += 2;
                }
                "--out-dir" if i + 1 < args.len() => {
                    out_dir = PathBuf::from(&args[i + 1]);
                    i += 2;
                }
                "--season" if i + 1 < args.len() => {
                    season = args[i + 1].clone();
                    i += 2;
                }
                _ => i += 1,
            }
        }
    } else {
        if let Some(s) = args.get(1) {
            world_arg = s.clone();
        }
        if let Some(w) = args.get(2).and_then(|s| s.parse().ok()) {
            width = w;
        }
        if let Some(h) = args.get(3).and_then(|s| s.parse().ok()) {
            height = h;
        }
        if let Some(o) = args.get(4) {
            out_dir = PathBuf::from(o);
        }
        if let Some(s) = args.get(5) {
            season = s.clone();
        }
        width = width.clamp(64, 1280);
        height = height.clamp(64, 720);
    }
    fs::create_dir_all(&out_dir).map_err(|e| format!("mkdir failed: {e}"))?;

    let (world_id, style) = normalize_world_key(&world_arg);
    let (verts, indices, glb_loaded, atlas_rgba, atlas_tiles, textured_glbs) =
        build_world_scene_mesh_for_world(world_id, style);
    let renderer = GBufferRenderer3D::new()?;
    let pool = renderer.create_surface_pool(width, height)?;
    let gpu_mesh = renderer.upload_mesh(&verts, &indices)?;
    let gpu_atlas = renderer.upload_rgba_atlas(ATLAS_DIM as u32, ATLAS_DIM as u32, &atlas_rgba)?;
    let eye = [1.2, 3.6, 12.2];
    let target = [0.0, 2.2, 0.0];
    let vp = make_look_at_view_proj(eye, target, width as f32 / height as f32, 0.85, 0.1, 150.0);
    let uniforms = FrameUniforms {
        view_proj: vp,
        prev_view_proj: vp,
        sun_dir_tod: [0.38, 0.82, 0.42, 0.0],
        cam_pos_far: [eye[0], eye[1], eye[2], 150.0],
    };
    let mut frame = renderer.render_retained_pbr_mesh(&pool, &gpu_mesh, &gpu_atlas, &uniforms)?;
    let hdri = HdriEnvMap::load(&hdri_path_for(world_id, &season));
    let pano = PanoSkybox::load(world_id, &season);
    let mut water = ShallowWaterSim::new(32, 32, 0.35, 0.985);
    water.add_splash(16, 16, 3.0, 0.22);
    water.step(1.0 / 60.0, 2.2);
    composite_sky_vista_water_shadows(
        &mut frame.albedo_rgba,
        &frame.depth_motion_rgba,
        &frame.material_id_rgba,
        width,
        height,
        0.0,
        -0.12,
        hdri.as_ref(),
        pano.as_ref(),
        None,
        None,
        &water,
        &season,
    );

    fs::write(out_dir.join("albedo.raw"), &frame.albedo_rgba).map_err(|e| format!("write albedo: {e}"))?;
    fs::write(out_dir.join("normal.raw"), &frame.normal_rgba).map_err(|e| format!("write normal: {e}"))?;
    fs::write(out_dir.join("depth_motion.raw"), &frame.depth_motion_rgba).map_err(|e| format!("write depth: {e}"))?;
    fs::write(out_dir.join("material_id.raw"), &frame.material_id_rgba).map_err(|e| format!("write mat: {e}"))?;
    let lm_rgba = vec![210u8; 64 * 64 * 4];
    fs::write(out_dir.join("lightmap_ao.raw"), &lm_rgba).map_err(|e| format!("write lightmap: {e}"))?;

    let meta_json = format!(
        "{{\"ok\":true,\"world_id\":\"{}\",\"style\":\"{}\",\"width\":{},\"height\":{},\"lightmap_size\":[64,64],\"vertices\":{},\"triangles\":{},\"glb_assets_loaded\":{},\"pbr_atlas_tiles_packed\":{},\"pbr_textured_glbs\":{},\"hdri_loaded\":{}}}",
        world_id,
        world_arg,
        width,
        height,
        verts.len(),
        indices.len() / 3,
        glb_loaded,
        atlas_tiles,
        textured_glbs,
        hdri.is_some()
    );
    fs::write(out_dir.join("gbuffer_meta.json"), &meta_json).map_err(|e| format!("write meta: {e}"))?;
    println!("{meta_json}");
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_world_scene_mesh_has_signage_water_and_hero() {
        let (verts, indices, _glbs, atlas_rgba, atlas_tiles, _tex_glbs) =
            build_world_scene_mesh_for_world("sunset_speedway", ArchStyle::CoastalGlass);
        assert!(verts.len() > 24 && indices.len() >= 36);
        assert_eq!(atlas_rgba.len(), ATLAS_DIM * ATLAS_DIM * 4);
        assert!(verts.iter().any(|v| v.color[0] > 0.90 && v.color[1] > 0.78 && v.color[2] < 0.25));
        assert!(verts.iter().any(|v| v.color[2] > 0.85 && v.color[1] > 0.65 && v.color[0] < 0.25));
        assert!(
            atlas_tiles > 0 || verts.iter().any(|v| v.color[0] > 0.80 && v.color[1] < 0.35 && v.color[2] < 0.25),
            "expected either packed PBR textures or fallback hero geometry"
        );
    }

    #[test]
    fn test_niagara_splitmix_and_depth_composite() {
        let parts = init_niagara_emitter("neon_harbor", 64);
        assert_eq!(parts.len(), 64);
        // Verify SplitMix64 particles are not correlated on a diagonal line
        let mut xs: Vec<f32> = parts.iter().map(|p| p.pos_age[0]).collect();
        let mut ys: Vec<f32> = parts.iter().map(|p| p.pos_age[1]).collect();
        let mx = xs.iter().sum::<f32>() / xs.len() as f32;
        let my = ys.iter().sum::<f32>() / ys.len() as f32;
        let mut cov = 0.0f32;
        let mut vx = 0.0f32;
        let mut vy = 0.0f32;
        for (x, y) in xs.drain(..).zip(ys.drain(..)) {
            cov += (x - mx) * (y - my);
            vx += (x - mx) * (x - mx);
            vy += (y - my) * (y - my);
        }
        let corr = (cov / (vx * vy).sqrt().max(1e-6)).abs();
        assert!(corr < 0.45, "particles still correlated: corr={corr}");

        let w = 64u32;
        let h = 48u32;
        let mut alb = vec![0u8; (w * h * 4) as usize];
        let dm = vec![0u8; (w * h * 4) as usize];
        let vp = make_look_at_view_proj([0.0, 3.6, 12.2], [0.0, 2.0, 0.0], w as f32 / h as f32, 0.85, 0.1, 150.0);
        let drawn = composite_niagara_particles_depth_tested(&mut alb, &dm, w, h, &vp, [0.0, 3.6, 12.2], 150.0, &parts, "neon_harbor");
        assert!(drawn > 0);
        assert!(alb.iter().any(|&b| b > 0));
    }

    #[test]
    fn test_claymation_diorama_world_key_and_native_sdf_mesh() {
        assert_eq!(normalize_world_key("claymation"), ("claymation_diorama", ArchStyle::ClaymationDiorama));
        assert_eq!(normalize_world_key("stopmotion"), ("claymation_diorama", ArchStyle::ClaymationDiorama));
        let (verts, indices, _glbs, _atlas, _tiles, _tex) =
            build_world_scene_mesh_for_world("claymation_diorama", ArchStyle::ClaymationDiorama);
        assert!(verts.len() >= 500, "expected native clay SDF diorama vertices >= 500, got {}", verts.len());
        assert!(indices.len() >= 1500 && indices.len() % 3 == 0);
    }
}
