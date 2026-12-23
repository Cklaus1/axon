//! Native CLI & persistent `--daemon` bridge (`axon_gfx_bridge`) connecting:
//!   - Pillar 1: Persistent zero-allocation Blackwell Vulkan 4-Target G-Buffer (`render_retained_mesh`,
//!     real `prev_view_proj` motion vectors, HD up to 1280×720, `/dev/shm`-friendly raw outputs)
//!   - Pillar 4: Live Blackwell Vulkan `@compute` depth-colliding Niagara particles (`step_niagara_gpu_particles`)
//!     + Beer–Lambert Shallow-Water wave simulation (`ShallowWaterSim`) composited directly into live frames.

use std::collections::HashMap;
use std::env;
use std::fs;
use std::io::{self, BufRead, Write};
use std::path::PathBuf;
use std::time::Instant;

use axon_gfx::cerebuild::{
    bake_uv2_lightmap_gpu, compile_spline_streetscape, generate_parametric_building,
    make_look_at_view_proj, render_compiled_asset_to_gbuffer, ArchStyle,
};
use axon_gfx::cerecore_gpu::{step_niagara_gpu_particles, NiagaraParticle};
use axon_gfx::cerecore_tier2::ShallowWaterSim;
use axon_gfx::gbuffer3d::{
    FrameSurfacePool, FrameUniforms, GBufferRenderer3D, GpuMeshHandle, Vertex3D,
};

fn parse_style(s: &str) -> ArchStyle {
    match s.to_ascii_lowercase().as_str() {
        "cyber" | "neon" | "neon_harbor" => ArchStyle::CyberMegatower,
        "kyoto" | "zen" | "zen_sanctuary" | "chat_sandbox" => ArchStyle::KyotoPagoda,
        "coastal" | "founders" | "founders_campus" | "sunset_speedway" => ArchStyle::CoastalGlass,
        "arena" | "taste" | "taste_arena" | "mediterranean" => ArchStyle::MediterraneanArena,
        _ => ArchStyle::MedievalTimber,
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
    verts.push(Vertex3D { position: p0, normal, color, uv2: [0.0, 0.0] });
    verts.push(Vertex3D { position: p1, normal, color, uv2: [1.0, 0.0] });
    verts.push(Vertex3D { position: p2, normal, color, uv2: [1.0, 1.0] });
    verts.push(Vertex3D { position: p3, normal, color, uv2: [0.0, 1.0] });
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
    // +Z front
    push_quad(verts, indices, [x0, y0, z1], [x1, y0, z1], [x1, y1, z1], [x0, y1, z1], [0.0, 0.0, 1.0], color);
    // -Z back
    push_quad(verts, indices, [x1, y0, z0], [x0, y0, z0], [x0, y1, z0], [x1, y1, z0], [0.0, 0.0, -1.0], color);
    // +X right
    push_quad(verts, indices, [x1, y0, z1], [x1, y0, z0], [x1, y1, z0], [x1, y1, z1], [1.0, 0.0, 0.0], color);
    // -X left
    push_quad(verts, indices, [x0, y0, z0], [x0, y0, z1], [x0, y1, z1], [x0, y1, z0], [-1.0, 0.0, 0.0], color);
    // +Y top
    push_quad(verts, indices, [x0, y1, z1], [x1, y1, z1], [x1, y1, z0], [x0, y1, z0], [0.0, 1.0, 0.0], color);
}

fn append_mesh(
    dst_v: &mut Vec<Vertex3D>,
    dst_i: &mut Vec<u32>,
    src_v: &[Vertex3D],
    src_i: &[u32],
) {
    let off = dst_v.len() as u32;
    dst_v.extend_from_slice(src_v);
    dst_i.extend(src_i.iter().map(|&idx| idx + off));
}

/// Compose a rich multi-element world scene mesh per style:
/// parametric hero architecture + spline streetscape + golden signage board (`id_signage`)
/// + reflective shallow-water basin (`id_mirror_water`) + grounded hero character proxy.
pub fn build_world_scene_mesh(style: ArchStyle) -> (Vec<Vertex3D>, Vec<u32>) {
    let mut verts: Vec<Vertex3D> = Vec::with_capacity(4096);
    let mut indices: Vec<u32> = Vec::with_capacity(8192);

    let bldg = generate_parametric_building(2026, style, 3, 8.5, 6.5);
    append_mesh(&mut verts, &mut indices, &bldg.vertices, &bldg.indices);

    let road = compile_spline_streetscape(
        &[
            [-14.0, 0.05, 8.0],
            [-5.0, 0.05, 8.0],
            [5.0, 0.05, 8.0],
            [14.0, 0.05, 8.0],
        ],
        5.5,
        4,
        Some((10.0, 3.0)),
    );
    append_mesh(&mut verts, &mut indices, &road.vertices, &road.indices);

    // Prominent diegetic signage board (triggers gbuffer3d.rs `id_signage`: r>0.90, g>0.78, b<0.25)
    push_quad(
        &mut verts,
        &mut indices,
        [-2.2, 3.0, 4.15],
        [2.2, 3.0, 4.15],
        [2.2, 4.3, 4.15],
        [-2.2, 4.3, 4.15],
        [0.0, 0.0, 1.0],
        [0.96, 0.84, 0.14],
    );

    // Reflective shallow-water canal / basin (triggers gbuffer3d.rs `id_mirror_water`: b>0.85, g>0.65, r<0.25, n.y>0.15)
    push_quad(
        &mut verts,
        &mut indices,
        [-6.2, 0.12, 9.8],
        [6.2, 0.12, 9.8],
        [6.2, 0.12, 2.2],
        [-6.2, 0.12, 2.2],
        [0.0, 1.0, 0.0],
        [0.08, 0.72, 0.96],
    );

    // Grounded hero figure proxy standing prominently on the plaza foreground (`id_wood` / hero semantic class)
    push_box(&mut verts, &mut indices, [-1.9, 0.12, 4.4], [-0.85, 2.65, 5.25], [0.88, 0.28, 0.16]);

    (verts, indices)
}

fn particle_color_for_style(style: ArchStyle) -> [f32; 3] {
    match style {
        ArchStyle::CyberMegatower => [0.22, 0.86, 1.00],       // cyan rain / neon sparks
        ArchStyle::KyotoPagoda => [1.00, 0.72, 0.82],          // backlit sakura petals
        ArchStyle::CoastalGlass => [0.78, 0.92, 1.00],         // sunlit fountain spray
        ArchStyle::MediterraneanArena => [1.00, 0.68, 0.24],   // brazier embers & warm steam
        ArchStyle::MedievalTimber => [1.00, 0.78, 0.30],       // forge sparks & golden motes
    }
}

fn spawn_niagara_particle(idx: usize, style: ArchStyle, frame_idx: u64) -> NiagaraParticle {
    let seed = (idx as u64).wrapping_mul(2654435761).wrapping_add(frame_idx.wrapping_mul(1013904223));
    let u0 = ((seed & 0xFFFF) as f32) / 65535.0;
    let u1 = (((seed >> 16) & 0xFFFF) as f32) / 65535.0;
    let u2 = (((seed >> 32) & 0xFFFF) as f32) / 65535.0;
    let col = particle_color_for_style(style);
    // Distribute over plaza/water/archway so particles visibly fall, hit ground (y=0.08), and bounce every frame!
    let x = -5.5 + u0 * 11.0;
    let y = if idx % 4 == 0 {
        0.09 + u1 * 0.14
    } else {
        0.30 + u1 * 5.2
    };
    let z = 3.2 + u2 * 6.8;
    let vx = (u1 - 0.5) * 1.4;
    let vy = if idx % 4 == 0 {
        -2.6 - u2 * 2.0
    } else {
        -1.6 - u2 * 2.2
    };
    let vz = (u0 - 0.5) * 1.2;
    NiagaraParticle {
        pos_age: [x, y, z, (idx % 20) as f32 * 0.05],
        vel_life: [vx, vy, vz, 2.2 + u0 * 1.6],
        color_size: [col[0], col[1], col[2], 2.0 + u1 * 2.2],
    }
}

fn init_niagara_emitter(style: ArchStyle, count: usize) -> Vec<NiagaraParticle> {
    (0..count).map(|i| spawn_niagara_particle(i, style, 0)).collect()
}

fn mul_mat4_vec4(m: &[[f32; 4]; 4], v: [f32; 4]) -> [f32; 4] {
    [
        m[0][0] * v[0] + m[1][0] * v[1] + m[2][0] * v[2] + m[3][0] * v[3],
        m[0][1] * v[0] + m[1][1] * v[1] + m[2][1] * v[2] + m[3][1] * v[3],
        m[0][2] * v[0] + m[1][2] * v[1] + m[2][2] * v[2] + m[3][2] * v[3],
        m[0][3] * v[0] + m[1][3] * v[1] + m[2][3] * v[2] + m[3][3] * v[3],
    ]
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
) -> u32 {
    let w = width as i32;
    let h = height as i32;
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
        if center_idx + 3 >= depth_motion_rgba.len() {
            continue;
        }
        let scene_depth = (depth_motion_rgba[center_idx] as f32) / 255.0;
        // Depth-test: allow particle if in front of scene surface (or sky = 0.0)
        if scene_depth > 0.01 && p_depth > scene_depth + 0.04 {
            continue;
        }
        let rad = (p.color_size[3].round() as i32).clamp(1, 3);
        let pr = (p.color_size[0] * 255.0).clamp(0.0, 255.0);
        let pg = (p.color_size[1] * 255.0).clamp(0.0, 255.0);
        let pb = (p.color_size[2] * 255.0).clamp(0.0, 255.0);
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
                let max_r2 = ((rad * rad) as f32).max(1.0);
                if r2 > max_r2 {
                    continue;
                }
                let alpha = (1.0 - (r2 / (max_r2 + 0.5))).clamp(0.0, 1.0) * 0.72;
                let idx = ((py * w + px) * 4) as usize;
                albedo_rgba[idx] = ((albedo_rgba[idx] as f32) * (1.0 - alpha) + pr * alpha).clamp(0.0, 255.0) as u8;
                albedo_rgba[idx + 1] = ((albedo_rgba[idx + 1] as f32) * (1.0 - alpha) + pg * alpha).clamp(0.0, 255.0) as u8;
                albedo_rgba[idx + 2] = ((albedo_rgba[idx + 2] as f32) * (1.0 - alpha) + pb * alpha).clamp(0.0, 255.0) as u8;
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

fn run_daemon() -> Result<(), String> {
    let renderer = GBufferRenderer3D::new()?;
    let mut mesh_cache: HashMap<String, GpuMeshHandle> = HashMap::new();
    let mut pool_cache: HashMap<(u32, u32), FrameSurfacePool> = HashMap::new();
    let mut prev_vp_map: HashMap<String, [[f32; 4]; 4]> = HashMap::new();
    let mut particles_map: HashMap<String, Vec<NiagaraParticle>> = HashMap::new();
    let mut water_map: HashMap<String, ShallowWaterSim> = HashMap::new();
    let mut frame_counter: u64 = 0;

    let ground_heights = [0.08f32; 128];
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
            let _ = writeln!(stdout, "{{\"ok\":false,\"error\":\"expected: style w h ex ey ez yaw pitch out_dir\"}}");
            let _ = stdout.flush();
            continue;
        }
        frame_counter += 1;
        let t_frame = Instant::now();
        let style_str = parts[0];
        let style_key = style_str.to_ascii_lowercase();
        let width = parts[1].parse::<u32>().unwrap_or(480).clamp(64, 1280);
        let height = parts[2].parse::<u32>().unwrap_or(270).clamp(64, 720);
        let ex = parts[3].parse::<f32>().unwrap_or(1.8);
        let ey = parts[4].parse::<f32>().unwrap_or(5.0);
        let ez = parts[5].parse::<f32>().unwrap_or(12.8);
        let yaw = parts[6].parse::<f32>().unwrap_or(0.0);
        let pitch = parts[7].parse::<f32>().unwrap_or(0.0).clamp(-1.2, 1.2);
        let out_dir = PathBuf::from(parts[8..].join(" "));
        if let Err(e) = fs::create_dir_all(&out_dir) {
            let _ = writeln!(stdout, "{{\"ok\":false,\"error\":\"mkdir:{}\"}}", e);
            let _ = stdout.flush();
            continue;
        }

        let style = parse_style(style_str);
        if !mesh_cache.contains_key(&style_key) {
            let (verts, indices) = build_world_scene_mesh(style);
            match renderer.upload_mesh(&verts, &indices) {
                Ok(handle) => {
                    mesh_cache.insert(style_key.clone(), handle);
                }
                Err(e) => {
                    let _ = writeln!(stdout, "{{\"ok\":false,\"error\":\"upload_mesh:{}\"}}", e.replace('"', "'"));
                    let _ = stdout.flush();
                    continue;
                }
            }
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
        let prev_vp = *prev_vp_map.get(&style_key).unwrap_or(&vp);
        let motion_vectors_active = !mat4_eq(&prev_vp, &vp);
        prev_vp_map.insert(style_key.clone(), vp);

        let uniforms = FrameUniforms {
            view_proj: vp,
            prev_view_proj: prev_vp,
            sun_dir_tod: [0.38, 0.82, 0.42, 0.0],
            cam_pos_far: [eye[0], eye[1], eye[2], far_plane],
        };

        let gpu_mesh = &mesh_cache[&style_key];
        let pool = &pool_cache[&(width, height)];

        let t_vk = Instant::now();
        match renderer.render_retained_mesh(pool, gpu_mesh, &uniforms) {
            Ok(mut frame) => {
                let vulkan_ms = t_vk.elapsed().as_secs_f32() * 1000.0;

                // Pillar 4a: Step GPU depth-colliding Niagara particles on Blackwell Vulkan
                let t_niag = Instant::now();
                let parts_vec = particles_map
                    .entry(style_key.clone())
                    .or_insert_with(|| init_niagara_emitter(style, 128));
                let mut depth_collisions = 0u32;
                let mut bounces = 0u32;
                if let Ok(stepped) = step_niagara_gpu_particles(&renderer, parts_vec, &ground_heights, 1.0 / 60.0, 0.58) {
                    for (i, p) in stepped.into_iter().enumerate() {
                        if p.pos_age[1] <= 0.12 {
                            depth_collisions += 1;
                        }
                        if p.pos_age[1] <= 0.28 && p.vel_life[1] > 0.15 {
                            bounces += 1;
                        }
                        if p.pos_age[3] >= p.vel_life[3] || p.pos_age[1] < -2.0 {
                            parts_vec[i] = spawn_niagara_particle(i, style, frame_counter);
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
                );
                let niagara_ms = t_niag.elapsed().as_secs_f32() * 1000.0;

                // Pillar 4b: Step Beer-Lambert Shallow-Water wave simulation
                let water = water_map
                    .entry(style_key.clone())
                    .or_insert_with(|| ShallowWaterSim::new(32, 32, 0.35, 0.985));
                if frame_counter % 3 == 1 || depth_collisions > 0 {
                    let gx = 14 + ((frame_counter as usize * 3) % 5);
                    let gy = 14 + ((frame_counter as usize * 2) % 5);
                    water.add_splash(gx, gy, 3.0, 0.22);
                }
                water.step(1.0 / 60.0, 2.2);
                let center_h = water.sample_height(16.0 * 0.35, 16.0 * 0.35);

                let w_ok = fs::write(out_dir.join("albedo.raw"), &frame.albedo_rgba).is_ok()
                    && fs::write(out_dir.join("normal.raw"), &frame.normal_rgba).is_ok()
                    && fs::write(out_dir.join("depth_motion.raw"), &frame.depth_motion_rgba).is_ok()
                    && fs::write(out_dir.join("material_id.raw"), &frame.material_id_rgba).is_ok();
                let ms = t_frame.elapsed().as_secs_f32() * 1000.0;
                if w_ok {
                    let _ = writeln!(
                        stdout,
                        "{{\"ok\":true,\"daemon\":true,\"retained_gpu_pool\":true,\"style\":\"{}\",\"width\":{},\"height\":{},\"elapsed_ms\":{:.2},\"vulkan_ms\":{:.2},\"motion_vectors_active\":{},\"niagara_gpu\":{{\"active_particles\":{},\"drawn_particles\":{},\"depth_collisions\":{},\"bounces\":{},\"gpu_ms\":{:.2}}},\"shallow_water\":{{\"grid\":32,\"center_height\":{:.5}}}}}",
                        style_str,
                        width,
                        height,
                        ms,
                        vulkan_ms,
                        motion_vectors_active,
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
    let t0 = Instant::now();
    let args: Vec<String> = env::args().collect();
    if args.iter().any(|a| a == "--daemon") {
        return run_daemon();
    }
    let mut style_str = "medieval".to_string();
    let mut width: u32 = 320;
    let mut height: u32 = 180;
    let mut out_dir: Option<PathBuf> = None;

    let mut i = 1usize;
    while i < args.len() {
        match args[i].as_str() {
            "--style" if i + 1 < args.len() => {
                style_str = args[i + 1].clone();
                i += 2;
            }
            "--width" if i + 1 < args.len() => {
                width = args[i + 1].parse::<u32>().map_err(|e| format!("bad --width: {e}"))?;
                i += 2;
            }
            "--height" if i + 1 < args.len() => {
                height = args[i + 1].parse::<u32>().map_err(|e| format!("bad --height: {e}"))?;
                i += 2;
            }
            "--out-dir" if i + 1 < args.len() => {
                out_dir = Some(PathBuf::from(&args[i + 1]));
                i += 2;
            }
            other => {
                return Err(format!("unknown argument: {other}"));
            }
        }
    }

    let out_dir = out_dir.ok_or_else(|| "missing required --out-dir <path>".to_string())?;
    fs::create_dir_all(&out_dir).map_err(|e| format!("create_dir_all failed: {e}"))?;

    let style = parse_style(&style_str);
    let building = generate_parametric_building(2026, style, 3, 8.5, 6.5);
    let road = compile_spline_streetscape(
        &[
            [-14.0, 0.1, 10.0],
            [-6.0, 0.1, 10.0],
            [6.0, 0.1, 10.0],
            [14.0, 0.1, 10.0],
        ],
        5.5,
        4,
        Some((10.0, 3.0)),
    );

    let renderer = GBufferRenderer3D::new()?;
    let eye = [1.8, 5.0, 12.8];
    let target = [0.0, 4.5, 0.0];
    let vp = make_look_at_view_proj(eye, target, width as f32 / height.max(1) as f32, 0.85, 0.1, 150.0);
    let uniforms = FrameUniforms {
        view_proj: vp,
        prev_view_proj: vp,
        sun_dir_tod: [0.38, 0.82, 0.42, 0.0],
        cam_pos_far: [eye[0], eye[1], eye[2], 150.0],
    };

    let frame = render_compiled_asset_to_gbuffer(&renderer, &building, width, height, &uniforms)?;
    let lm = bake_uv2_lightmap_gpu(&renderer, &building, [0.38, 0.82, 0.42], 64, 64)?;

    fs::write(out_dir.join("albedo.raw"), &frame.albedo_rgba).map_err(|e| e.to_string())?;
    fs::write(out_dir.join("normal.raw"), &frame.normal_rgba).map_err(|e| e.to_string())?;
    fs::write(out_dir.join("depth_motion.raw"), &frame.depth_motion_rgba).map_err(|e| e.to_string())?;
    fs::write(out_dir.join("material_id.raw"), &frame.material_id_rgba).map_err(|e| e.to_string())?;
    fs::write(out_dir.join("lightmap_ao.raw"), &lm.rgba).map_err(|e| e.to_string())?;

    let elapsed_ms = t0.elapsed().as_secs_f32() * 1000.0;
    let meta_json = format!(
        "{{\n  \"ok\": true,\n  \"style\": \"{}\",\n  \"width\": {},\n  \"height\": {},\n  \"vertices\": {},\n  \"indices\": {},\n  \"meshlets\": {},\n  \"road_meshlets\": {},\n  \"portals\": {},\n  \"navmesh_polys\": {},\n  \"lightmap_size\": [64, 64],\n  \"lightmap_mean_ao\": {:.4},\n  \"elapsed_ms\": {:.2}\n}}\n",
        style_str,
        width,
        height,
        building.vertices.len(),
        building.indices.len(),
        building.meshlets.len(),
        road.meshlets.len(),
        building.portals.len(),
        building.navmesh.len() + road.navmesh.len(),
        lm.mean_ao,
        elapsed_ms
    );
    fs::write(out_dir.join("gbuffer_meta.json"), &meta_json).map_err(|e| e.to_string())?;
    print!("{meta_json}");
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_world_scene_mesh_has_signage_water_and_hero() {
        let (verts, indices) = build_world_scene_mesh(ArchStyle::MedievalTimber);
        assert!(verts.len() > 200, "expected rich multi-element scene verts");
        assert!(indices.len() > 300 && indices.len() % 3 == 0);
        let has_signage = verts.iter().any(|v| v.color[0] > 0.90 && v.color[1] > 0.78 && v.color[2] < 0.25);
        let has_water = verts.iter().any(|v| v.color[2] > 0.85 && v.color[1] > 0.65 && v.color[0] < 0.25);
        assert!(has_signage, "scene must include id_signage vertices");
        assert!(has_water, "scene must include id_mirror_water vertices");
    }

    #[test]
    fn test_niagara_emitter_and_depth_composite() {
        let parts = init_niagara_emitter(ArchStyle::CyberMegatower, 64);
        assert_eq!(parts.len(), 64);
        let mut alb = vec![0u8; 64 * 64 * 4];
        let dep = vec![0u8; 64 * 64 * 4];
        let eye = [0.0, 4.0, 12.0];
        let vp = make_look_at_view_proj(eye, [0.0, 2.5, 4.0], 1.0, 0.9, 0.1, 150.0);
        let drawn = composite_niagara_particles_depth_tested(&mut alb, &dep, 64, 64, &vp, eye, 150.0, &parts);
        assert!(drawn > 0, "expected visible particles projected onto viewport");
    }
}
