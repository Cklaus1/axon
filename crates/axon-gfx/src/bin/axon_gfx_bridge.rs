//! Native CLI bridge (`axon_gfx_bridge`) connecting CereBuild -> AxonGFX Blackwell Vulkan 4-Target G-Buffer -> Sensory Engine v4.

use std::env;
use std::fs;
use std::path::PathBuf;
use std::time::Instant;

use axon_gfx::cerebuild::{
    bake_uv2_lightmap_gpu, compile_spline_streetscape, generate_parametric_building,
    make_look_at_view_proj, render_compiled_asset_to_gbuffer, ArchStyle,
};
use axon_gfx::gbuffer3d::{FrameUniforms, GBufferRenderer3D};

fn parse_style(s: &str) -> ArchStyle {
    match s.to_ascii_lowercase().as_str() {
        "cyber" | "neon" | "neon_harbor" => ArchStyle::CyberMegatower,
        "kyoto" | "zen" | "zen_sanctuary" => ArchStyle::KyotoPagoda,
        "coastal" | "founders" | "founders_campus" => ArchStyle::CoastalGlass,
        "arena" | "taste" | "taste_arena" => ArchStyle::MediterraneanArena,
        _ => ArchStyle::MedievalTimber,
    }
}

fn main() -> Result<(), String> {
    let t0 = Instant::now();
    let args: Vec<String> = env::args().collect();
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
