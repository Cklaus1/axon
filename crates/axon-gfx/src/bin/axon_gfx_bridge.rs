//! Native CLI & persistent `--daemon` bridge (`axon_gfx_bridge`) connecting CereBuild -> AxonGFX Blackwell Vulkan 4-Target G-Buffer -> Sensory Engine v4.

use std::collections::HashMap;
use std::env;
use std::fs;
use std::io::{self, BufRead, Write};
use std::path::PathBuf;
use std::time::Instant;

use axon_gfx::cerebuild::{
    bake_uv2_lightmap_gpu, compile_spline_streetscape, generate_parametric_building,
    make_look_at_view_proj, render_compiled_asset_to_gbuffer, ArchStyle, CompiledAsset,
};
use axon_gfx::gbuffer3d::{FrameUniforms, GBufferRenderer3D};

fn parse_style(s: &str) -> ArchStyle {
    match s.to_ascii_lowercase().as_str() {
        "cyber" | "neon" | "neon_harbor" => ArchStyle::CyberMegatower,
        "kyoto" | "zen" | "zen_sanctuary" => ArchStyle::KyotoPagoda,
        "coastal" | "founders" | "founders_campus" => ArchStyle::CoastalGlass,
        "arena" | "taste" | "taste_arena" | "mediterranean" => ArchStyle::MediterraneanArena,
        _ => ArchStyle::MedievalTimber,
    }
}

fn run_daemon() -> Result<(), String> {
    let renderer = GBufferRenderer3D::new()?;
    let mut cache: HashMap<String, CompiledAsset> = HashMap::new();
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
        let t_frame = Instant::now();
        let style_str = parts[0];
        let width = parts[1].parse::<u32>().unwrap_or(320).clamp(64, 768);
        let height = parts[2].parse::<u32>().unwrap_or(180).clamp(64, 512);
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
        let asset = cache
            .entry(style_str.to_ascii_lowercase())
            .or_insert_with(|| generate_parametric_building(2026, style, 3, 8.5, 6.5));

        let eye = [ex, ey.max(1.2), ez];
        let dir_x = yaw.sin() * pitch.cos();
        let dir_y = pitch.sin();
        let dir_z = -yaw.cos() * pitch.cos();
        let target = [eye[0] + dir_x * 12.0, (eye[1] + dir_y * 12.0).max(0.5), eye[2] + dir_z * 12.0];
        let vp = make_look_at_view_proj(eye, target, width as f32 / height.max(1) as f32, 0.85, 0.1, 150.0);
        let uniforms = FrameUniforms {
            view_proj: vp,
            prev_view_proj: vp,
            sun_dir_tod: [0.38, 0.82, 0.42, 0.0],
            cam_pos_far: [eye[0], eye[1], eye[2], 150.0],
        };

        match render_compiled_asset_to_gbuffer(&renderer, asset, width, height, &uniforms) {
            Ok(frame) => {
                let w_ok = fs::write(out_dir.join("albedo.raw"), &frame.albedo_rgba).is_ok()
                    && fs::write(out_dir.join("normal.raw"), &frame.normal_rgba).is_ok()
                    && fs::write(out_dir.join("depth_motion.raw"), &frame.depth_motion_rgba).is_ok()
                    && fs::write(out_dir.join("material_id.raw"), &frame.material_id_rgba).is_ok();
                let ms = t_frame.elapsed().as_secs_f32() * 1000.0;
                if w_ok {
                    let _ = writeln!(
                        stdout,
                        "{{\"ok\":true,\"daemon\":true,\"style\":\"{}\",\"width\":{},\"height\":{},\"elapsed_ms\":{:.2}}}",
                        style_str, width, height, ms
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
