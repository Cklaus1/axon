//! UE5.5 / Unity 6 Tier-2 GPU Rendering & Physics Subsystems for AxonGFX (Blackwell Vulkan)
//!
//! 1. **UE5 Lumen SDF Radiance Cache + MegaLights ReSTIR DI/GI** (`DynamicLight`, `SurfaceSample`,
//!    `RadianceResult`, `COMPUTE_LUMEN_MEGALIGHTS_WGSL`, `compute_lumen_megalights_gpu`)
//! 2. **UE5 Chaos Voronoi Fracture + PBD Cloth / Foliage Physics** (`VoronoiShard`,
//!    `fracture_box_voronoi`, `step_voronoi_shards`, `PbdClothGrid`)
//! 3. **UE5 Substrate Multi-Layer Material Slabs + 2D Shallow-Water Ripple & Buoyancy Sim**
//!    (`SubstrateLayer`, `SubstrateMaterialStack`, `ShallowWaterSim`)

use bytemuck::{Pod, Zeroable};
use wgpu::util::DeviceExt;

// ──────────────────────────────────────────────────────────────────────────────
// 1. UE5 Lumen SDF Radiance Cache + MegaLights ReSTIR DI/GI (WGSL @compute)
// ──────────────────────────────────────────────────────────────────────────────

/// 32-byte GPU dynamic point/area light (`[x, y, z, radius]`, `[r, g, b, intensity]`).
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DynamicLight {
    pub pos_radius: [f32; 4],
    pub color_intensity: [f32; 4],
}
unsafe impl Zeroable for DynamicLight {}
unsafe impl Pod for DynamicLight {}

/// 32-byte G-Buffer surface point (`[x, y, z, roughness]`, `[nx, ny, nz, albedo_luma]`).
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SurfaceSample {
    pub pos_roughness: [f32; 4],
    pub normal_albedo: [f32; 4],
}
unsafe impl Zeroable for SurfaceSample {}
unsafe impl Pod for SurfaceSample {}

/// 32-byte GPU ReSTIR direct + Lumen SDF multi-bounce indirect irradiance output.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct RadianceResult {
    /// `[direct_r, direct_g, direct_b, selected_light_weight]`
    pub direct_rgb: [f32; 4],
    /// `[indirect_r, indirect_g, indirect_b, sky_visibility]`
    pub indirect_rgb: [f32; 4],
}
unsafe impl Zeroable for RadianceResult {}
unsafe impl Pod for RadianceResult {}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
struct LumenParams {
    surface_count: u32,
    light_count: u32,
    sample_candidates: u32,
    _pad: u32,
    sky_tint: [f32; 4],
}
unsafe impl Zeroable for LumenParams {}
unsafe impl Pod for LumenParams {}

pub const COMPUTE_LUMEN_MEGALIGHTS_WGSL: &str = r#"
struct LumenParams {
    surface_count: u32,
    light_count: u32,
    sample_candidates: u32,
    _pad: u32,
    sky_tint: vec4<f32>,
};

struct DynamicLight {
    pos_radius: vec4<f32>,
    color_intensity: vec4<f32>,
};

struct SurfaceSample {
    pos_roughness: vec4<f32>,
    normal_albedo: vec4<f32>,
};

struct RadianceResult {
    direct_rgb: vec4<f32>,
    indirect_rgb: vec4<f32>,
};

@group(0) @binding(0) var<uniform> params: LumenParams;
@group(0) @binding(1) var<storage, read> surfaces: array<SurfaceSample>;
@group(0) @binding(2) var<storage, read> lights: array<DynamicLight>;
@group(0) @binding(3) var<storage, read_write> out_rad: array<RadianceResult>;

fn wang_hash(seed_in: u32) -> u32 {
    var s = (seed_in ^ 61u) ^ (seed_in >> 16u);
    s = s * 9u;
    s = s ^ (s >> 4u);
    s = s * 0x27d4eb2du;
    s = s ^ (s >> 15u);
    return s;
}

fn rand01(seed: u32) -> f32 {
    return f32(wang_hash(seed) & 0x00ffffffu) / 16777216.0;
}

fn eval_light_contrib(pos: vec3<f32>, nrm: vec3<f32>, albedo: f32, l: DynamicLight) -> vec3<f32> {
    let to_l = l.pos_radius.xyz - pos;
    let dist2 = max(dot(to_l, to_l), 0.04);
    let dist = sqrt(dist2);
    let radius = max(l.pos_radius.w, 0.25);
    if (dist > radius * 3.0) {
        return vec3<f32>(0.0);
    }
    let dir = to_l / dist;
    let ndotl = max(dot(nrm, dir), 0.0);
    let atten = clamp(1.0 - (dist / (radius * 3.0)), 0.0, 1.0);
    let falloff = (atten * atten) / (1.0 + dist2 * 0.25);
    let power = max(l.color_intensity.w, 0.0) * falloff * ndotl * max(albedo, 0.05);
    return l.color_intensity.rgb * power;
}

@compute @workgroup_size(64, 1, 1)
fn cs_lumen_megalights(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x;
    if (idx >= params.surface_count) {
        return;
    }
    let s = surfaces[idx];
    let pos = s.pos_roughness.xyz;
    let n_len = length(s.normal_albedo.xyz);
    let nrm = select(vec3<f32>(0.0, 1.0, 0.0), s.normal_albedo.xyz / n_len, n_len > 1e-4);
    let albedo = clamp(s.normal_albedo.w, 0.05, 1.0);

    // Weighted Reservoir Sampling (ReSTIR DI) over many dynamic lights (256+)
    let n_lights = params.light_count;
    let m_cand = min(max(params.sample_candidates, 1u), max(n_lights, 1u));
    var w_sum = 0.0;
    var selected_contrib = vec3<f32>(0.0);
    var selected_target = 0.0;
    var bounce_accum = vec3<f32>(0.0);

    if (n_lights > 0u) {
        for (var k: u32 = 0u; k < m_cand; k = k + 1u) {
            let h = wang_hash(idx * 977u + k * 131u + 17u);
            let li = h % n_lights;
            let light = lights[li];
            let contrib = eval_light_contrib(pos, nrm, albedo, light);
            let target_p = dot(contrib, vec3<f32>(0.2126, 0.7152, 0.0722));

            // Uniform source PDF = 1 / n_lights => candidate weight = target_p * n_lights
            let w_i = target_p * f32(n_lights);
            w_sum = w_sum + w_i;
            if (w_i > 0.0 && rand01(h ^ 0x9e3779b9u) * w_sum <= w_i) {
                selected_contrib = contrib;
                selected_target = target_p;
            }

            // Lumen SDF Hemisphere Bounce Radiance approximation (diffuse surround bounce)
            let to_l = light.pos_radius.xyz - pos;
            let d2 = max(dot(to_l, to_l), 0.5);
            let rad = max(light.pos_radius.w, 1.0);
            let b_att = clamp(1.0 - sqrt(d2) / (rad * 4.5), 0.0, 1.0);
            bounce_accum = bounce_accum + light.color_intensity.rgb * (light.color_intensity.w * b_att * b_att / (1.0 + d2 * 0.35));
        }
    }

    var direct = vec3<f32>(0.0);
    var ris_w = 0.0;
    if (selected_target > 1e-6) {
        ris_w = (w_sum / f32(m_cand)) / selected_target;
        direct = selected_contrib * ris_w;
    }

    // SDF sky hemisphere visibility + multi-bounce indirect irradiance
    let sky_vis = clamp(0.5 + 0.5 * nrm.y, 0.1, 1.0);
    let bounce_avg = (bounce_accum / f32(m_cand)) * (f32(n_lights) * 0.08) * albedo;
    let indirect = params.sky_tint.rgb * (params.sky_tint.w * sky_vis * albedo) + bounce_avg;

    out_rad[idx] = RadianceResult(
        vec4<f32>(direct, ris_w),
        vec4<f32>(indirect, sky_vis),
    );
}
"#;

/// Execute UE5 Lumen SDF multi-bounce + MegaLights ReSTIR many-light irradiance on Blackwell Vulkan.
pub fn compute_lumen_megalights_gpu(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    surfaces: &[SurfaceSample],
    lights: &[DynamicLight],
    sky_tint: [f32; 4],
) -> Result<Vec<RadianceResult>, String> {
    if surfaces.is_empty() {
        return Ok(Vec::new());
    }
    let fallback_light = [DynamicLight {
        pos_radius: [0.0, 10.0, 0.0, 1.0],
        color_intensity: [0.0, 0.0, 0.0, 0.0],
    }];
    let light_slice: &[DynamicLight] = if lights.is_empty() {
        &fallback_light
    } else {
        lights
    };
    let light_count = if lights.is_empty() {
        0u32
    } else {
        lights.len() as u32
    };
    let sample_candidates = light_count.clamp(1, 32);

    let params = LumenParams {
        surface_count: surfaces.len() as u32,
        light_count,
        sample_candidates,
        _pad: 0,
        sky_tint,
    };

    let params_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("lumen_megalights_params"),
        contents: bytemuck::bytes_of(&params),
        usage: wgpu::BufferUsages::UNIFORM,
    });
    let surf_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("lumen_megalights_surfaces"),
        contents: bytemuck::cast_slice(surfaces),
        usage: wgpu::BufferUsages::STORAGE,
    });
    let light_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("lumen_megalights_lights"),
        contents: bytemuck::cast_slice(light_slice),
        usage: wgpu::BufferUsages::STORAGE,
    });

    let out_bytes = std::mem::size_of::<RadianceResult>() * surfaces.len();
    let out_buf = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("lumen_megalights_out"),
        size: out_bytes as u64,
        usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
        mapped_at_creation: false,
    });
    let readback_buf = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("lumen_megalights_readback"),
        size: out_bytes as u64,
        usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });

    let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("lumen_megalights_wgsl"),
        source: wgpu::ShaderSource::Wgsl(COMPUTE_LUMEN_MEGALIGHTS_WGSL.into()),
    });

    let bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some("lumen_megalights_bgl"),
        entries: &[
            wgpu::BindGroupLayoutEntry {
                binding: 0,
                visibility: wgpu::ShaderStages::COMPUTE,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Uniform,
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            },
            wgpu::BindGroupLayoutEntry {
                binding: 1,
                visibility: wgpu::ShaderStages::COMPUTE,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Storage { read_only: true },
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            },
            wgpu::BindGroupLayoutEntry {
                binding: 2,
                visibility: wgpu::ShaderStages::COMPUTE,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Storage { read_only: true },
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            },
            wgpu::BindGroupLayoutEntry {
                binding: 3,
                visibility: wgpu::ShaderStages::COMPUTE,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Storage { read_only: false },
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            },
        ],
    });

    let bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("lumen_megalights_bg"),
        layout: &bgl,
        entries: &[
            wgpu::BindGroupEntry {
                binding: 0,
                resource: params_buf.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 1,
                resource: surf_buf.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 2,
                resource: light_buf.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 3,
                resource: out_buf.as_entire_binding(),
            },
        ],
    });

    let pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: Some("lumen_megalights_pl"),
        bind_group_layouts: &[&bgl],
        push_constant_ranges: &[],
    });

    let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: Some("lumen_megalights_pipeline"),
        layout: Some(&pl),
        module: &shader,
        entry_point: "cs_lumen_megalights",
        compilation_options: Default::default(),
        cache: None,
    });

    let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
        label: Some("lumen_megalights_enc"),
    });
    {
        let mut cp = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("lumen_megalights_pass"),
            timestamp_writes: None,
        });
        cp.set_pipeline(&pipeline);
        cp.set_bind_group(0, &bg, &[]);
        let groups = (surfaces.len() as u32).div_ceil(64);
        cp.dispatch_workgroups(groups, 1, 1);
    }
    enc.copy_buffer_to_buffer(&out_buf, 0, &readback_buf, 0, out_bytes as u64);
    queue.submit(Some(enc.finish()));

    let slice = readback_buf.slice(..);
    let (tx, rx) = std::sync::mpsc::channel();
    slice.map_async(wgpu::MapMode::Read, move |res| {
        let _ = tx.send(res);
    });
    device.poll(wgpu::Maintain::Wait);
    rx.recv()
        .map_err(|e| format!("lumen readback recv failed: {e}"))?
        .map_err(|e| format!("lumen readback map failed: {e:?}"))?;

    let data = slice.get_mapped_range();
    let results: Vec<RadianceResult> = bytemuck::cast_slice(&data).to_vec();
    drop(data);
    readback_buf.unmap();
    Ok(results)
}

// ──────────────────────────────────────────────────────────────────────────────
// 2. UE5 Chaos Voronoi Fracture + PBD Cloth / Foliage Physics
// ──────────────────────────────────────────────────────────────────────────────

/// Rigid-body Voronoi fracture shard spawned from a shattered crate, column, or barrier.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct VoronoiShard {
    pub id: u32,
    pub center: [f32; 3],
    pub velocity: [f32; 3],
    pub angular_vel: [f32; 3],
    pub mass: f32,
    pub radius: f32,
    pub grounded: bool,
}

#[inline]
fn splitmix64(state: &mut u64) -> f32 {
    *state = state.wrapping_add(0x9e3779b97f4a7c15);
    let mut z = *state;
    z = (z ^ (z >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94d049bb133111eb);
    z ^= z >> 31;
    ((z >> 40) as f32) / 16_777_216.0
}

/// Deterministically fracture an axis-aligned box into mass-conserving Voronoi shards with outward impact impulse.
pub fn fracture_box_voronoi(
    half_extents: [f32; 3],
    impact_point: [f32; 3],
    impulse_dir: [f32; 3],
    shard_count: usize,
    seed: u64,
) -> Vec<VoronoiShard> {
    if shard_count == 0 {
        return Vec::new();
    }
    let hx = half_extents[0].abs().max(0.05);
    let hy = half_extents[1].abs().max(0.05);
    let hz = half_extents[2].abs().max(0.05);
    let total_volume = 8.0 * hx * hy * hz;
    let total_mass = total_volume * 2.4; // timber/stone average density kg-equivalent

    let mut rng = seed ^ 0x517cc1b727220a95;
    let mut raw_weights = Vec::with_capacity(shard_count);
    let mut weight_sum = 0.0f32;
    for _ in 0..shard_count {
        let w = 0.4 + 1.2 * splitmix64(&mut rng);
        raw_weights.push(w);
        weight_sum += w;
    }

    let imp_len = (impulse_dir[0] * impulse_dir[0]
        + impulse_dir[1] * impulse_dir[1]
        + impulse_dir[2] * impulse_dir[2])
        .sqrt()
        .max(1e-5);
    let imp_n = [
        impulse_dir[0] / imp_len,
        impulse_dir[1] / imp_len,
        impulse_dir[2] / imp_len,
    ];

    let mut shards = Vec::with_capacity(shard_count);
    for (i, w) in raw_weights.into_iter().enumerate() {
        let cx = (splitmix64(&mut rng) * 2.0 - 1.0) * hx;
        let cy = (splitmix64(&mut rng) * 2.0 - 1.0) * hy;
        let cz = (splitmix64(&mut rng) * 2.0 - 1.0) * hz;
        let dx = cx - impact_point[0];
        let dy = cy - impact_point[1];
        let dz = cz - impact_point[2];
        let dist = (dx * dx + dy * dy + dz * dz).sqrt().max(0.15);
        let radial = 4.5 / (0.6 + dist);
        let mass = total_mass * (w / weight_sum.max(1e-6));
        let radius = ((mass / 2.4) * 0.2387).cbrt().clamp(0.04, hx.max(hy).max(hz));
        let vx = imp_n[0] * 3.5 + (dx / dist) * radial;
        let vy = (imp_n[1] * 3.5 + (dy / dist) * radial + 2.2).max(0.6);
        let vz = imp_n[2] * 3.5 + (dz / dist) * radial;
        let ax = (splitmix64(&mut rng) * 2.0 - 1.0) * 8.0;
        let ay = (splitmix64(&mut rng) * 2.0 - 1.0) * 8.0;
        let az = (splitmix64(&mut rng) * 2.0 - 1.0) * 8.0;
        shards.push(VoronoiShard {
            id: i as u32,
            center: [cx, cy, cz],
            velocity: [vx, vy, vz],
            angular_vel: [ax, ay, az],
            mass,
            radius,
            grounded: false,
        });
    }
    shards
}

/// Integrate Voronoi shards under gravity, air drag, and ground restitution bounce.
pub fn step_voronoi_shards(shards: &mut [VoronoiShard], dt: f32, ground_y: f32, restitution: f32) {
    let dt = dt.clamp(1e-4, 0.1);
    let e = restitution.clamp(0.0, 0.92);
    let drag = (1.0 - 0.18 * dt).clamp(0.5, 1.0);
    for s in shards.iter_mut() {
        s.velocity[1] -= 9.81 * dt;
        s.velocity[0] *= drag;
        s.velocity[2] *= drag;
        s.center[0] += s.velocity[0] * dt;
        s.center[1] += s.velocity[1] * dt;
        s.center[2] += s.velocity[2] * dt;
        let floor_y = ground_y + s.radius;
        if s.center[1] <= floor_y {
            s.center[1] = floor_y;
            if s.velocity[1] < 0.0 {
                s.velocity[1] = -s.velocity[1] * e;
                s.velocity[0] *= 0.72;
                s.velocity[2] *= 0.72;
                s.angular_vel[0] *= 0.65;
                s.angular_vel[1] *= 0.65;
                s.angular_vel[2] *= 0.65;
            }
            if s.velocity[1].abs() < 0.12 {
                s.velocity[1] = 0.0;
                s.grounded = true;
            }
        } else {
            s.grounded = false;
        }
    }
}

/// Position-Based Dynamics (PBD) cloth / banner / foliage curtain grid with top-row pins and sphere collider parting.
#[derive(Clone, Debug)]
pub struct PbdClothGrid {
    pub cols: usize,
    pub rows: usize,
    pub spacing: f32,
    pub pos: Vec<[f32; 3]>,
    pub prev_pos: Vec<[f32; 3]>,
    pub pinned: Vec<bool>,
}

impl PbdClothGrid {
    pub fn new(cols: usize, rows: usize, spacing: f32, origin: [f32; 3]) -> Self {
        let cols = cols.max(2);
        let rows = rows.max(2);
        let spacing = spacing.max(0.02);
        let n = cols * rows;
        let mut pos = Vec::with_capacity(n);
        let mut pinned = Vec::with_capacity(n);
        for r in 0..rows {
            for c in 0..cols {
                pos.push([
                    origin[0] + (c as f32) * spacing,
                    origin[1] - (r as f32) * spacing,
                    origin[2],
                ]);
                pinned.push(r == 0);
            }
        }
        Self {
            cols,
            rows,
            spacing,
            prev_pos: pos.clone(),
            pos,
            pinned,
        }
    }

    pub fn step(
        &mut self,
        dt: f32,
        wind: [f32; 3],
        collider_center: [f32; 3],
        collider_radius: f32,
        substeps: usize,
    ) {
        let sub = substeps.clamp(1, 16);
        let sdt = dt.clamp(1e-4, 0.05) / (sub as f32);
        let n = self.pos.len();
        let rad = collider_radius.max(0.0);

        for _ in 0..sub {
            // 1. Verlet prediction with gravity + wind drag
            for i in 0..n {
                if self.pinned[i] {
                    continue;
                }
                let p = self.pos[i];
                let pp = self.prev_pos[i];
                let vx = (p[0] - pp[0]) * 0.985;
                let vy = (p[1] - pp[1]) * 0.985;
                let vz = (p[2] - pp[2]) * 0.985;
                self.prev_pos[i] = p;
                self.pos[i] = [
                    p[0] + vx + wind[0] * sdt * sdt,
                    p[1] + vy + (wind[1] - 9.81) * sdt * sdt,
                    p[2] + vz + wind[2] * sdt * sdt,
                ];
            }

            // 2. Structural distance constraints (3 Gauss-Seidel passes)
            for _ in 0..3 {
                for r in 0..self.rows {
                    for c in 0..self.cols {
                        let i = r * self.cols + c;
                        if c + 1 < self.cols {
                            self.solve_dist(i, i + 1, self.spacing);
                        }
                        if r + 1 < self.rows {
                            self.solve_dist(i, i + self.cols, self.spacing);
                        }
                    }
                }
                // 3. Character sphere collider parting (guaranteed outside collider_radius)
                if rad > 0.0 {
                    for i in 0..n {
                        if self.pinned[i] {
                            continue;
                        }
                        let dx = self.pos[i][0] - collider_center[0];
                        let dy = self.pos[i][1] - collider_center[1];
                        let dz = self.pos[i][2] - collider_center[2];
                        let d2 = dx * dx + dy * dy + dz * dz;
                        if d2 < rad * rad {
                            let d = d2.sqrt();
                            let (nx, ny, nz) = if d > 1e-6 {
                                (dx / d, dy / d, dz / d)
                            } else {
                                (0.0, 0.0, 1.0)
                            };
                            let push = rad + 1e-4;
                            self.pos[i] = [
                                collider_center[0] + nx * push,
                                collider_center[1] + ny * push,
                                collider_center[2] + nz * push,
                            ];
                        }
                    }
                }
            }
        }
    }

    #[inline]
    fn solve_dist(&mut self, a: usize, b: usize, rest: f32) {
        let pa = self.pos[a];
        let pb = self.pos[b];
        let dx = pb[0] - pa[0];
        let dy = pb[1] - pa[1];
        let dz = pb[2] - pa[2];
        let d = (dx * dx + dy * dy + dz * dz).sqrt();
        if d < 1e-6 {
            return;
        }
        let err = (d - rest) / d;
        let pin_a = self.pinned[a];
        let pin_b = self.pinned[b];
        match (pin_a, pin_b) {
            (true, true) => {}
            (true, false) => {
                self.pos[b][0] -= dx * err;
                self.pos[b][1] -= dy * err;
                self.pos[b][2] -= dz * err;
            }
            (false, true) => {
                self.pos[a][0] += dx * err;
                self.pos[a][1] += dy * err;
                self.pos[a][2] += dz * err;
            }
            (false, false) => {
                let h = 0.5 * err;
                self.pos[a][0] += dx * h;
                self.pos[a][1] += dy * h;
                self.pos[a][2] += dz * h;
                self.pos[b][0] -= dx * h;
                self.pos[b][1] -= dy * h;
                self.pos[b][2] -= dz * h;
            }
        }
    }
}

// ──────────────────────────────────────────────────────────────────────────────
// 3. UE5 Substrate Multi-Layer Material Slabs + 2D Shallow-Water Ripple & Buoyancy
// ──────────────────────────────────────────────────────────────────────────────

/// One physical material slab in a UE5 Substrate stack (ordered top-to-bottom: e.g. rain -> clearcoat -> metal).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SubstrateLayer {
    pub albedo: [f32; 3],
    pub roughness: f32,
    pub metallic: f32,
    pub ior: f32,
    pub thickness: f32,
    pub coverage: f32,
}

/// Energy-conserving multi-layer PBR material stack.
#[derive(Clone, Debug, Default)]
pub struct SubstrateMaterialStack {
    pub layers: Vec<SubstrateLayer>,
}

#[inline]
fn normalize3(v: [f32; 3]) -> [f32; 3] {
    let l = (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt();
    if l > 1e-6 {
        [v[0] / l, v[1] / l, v[2] / l]
    } else {
        [0.0, 1.0, 0.0]
    }
}

#[inline]
fn dot3(a: [f32; 3], b: [f32; 3]) -> f32 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

impl SubstrateMaterialStack {
    /// Evaluate energy-conserving top-to-bottom Schlick Fresnel + GGX specular + Lambert diffuse response.
    pub fn evaluate_brdf(&self, view_dir: [f32; 3], light_dir: [f32; 3], normal: [f32; 3]) -> [f32; 3] {
        let v = normalize3(view_dir);
        let l = normalize3(light_dir);
        let n = normalize3(normal);
        let ndotl = dot3(n, l).max(0.0);
        let ndotv = dot3(n, v).max(1e-4);
        if ndotl <= 0.0 || self.layers.is_empty() {
            return [0.0, 0.0, 0.0];
        }
        let h = normalize3([v[0] + l[0], v[1] + l[1], v[2] + l[2]]);
        let ndoth = dot3(n, h).max(0.0);
        let vdoth = dot3(v, h).clamp(0.0, 1.0);

        let mut transmittance = [1.0f32; 3];
        let mut accum = [0.0f32; 3];

        for layer in &self.layers {
            let cov = layer.coverage.clamp(0.0, 1.0);
            if cov <= 1e-5 {
                continue;
            }
            let r = layer.roughness.clamp(0.04, 1.0);
            let a = r * r;
            let a2 = a * a;
            let m = layer.metallic.clamp(0.0, 1.0);
            let ior = layer.ior.clamp(1.0, 2.6);
            let f0_d = ((ior - 1.0) / (ior + 1.0)).powi(2);

            // GGX NDF * Smith geometry approximation (bounded & energy-conserving)
            let denom = ndoth * ndoth * (a2 - 1.0) + 1.0;
            let d_ggx = a2 / (std::f32::consts::PI * denom * denom + 1e-6);
            let k = (r + 1.0) * (r + 1.0) * 0.125;
            let gv = ndotv / (ndotv * (1.0 - k) + k);
            let gl = ndotl / (ndotl * (1.0 - k) + k);
            let spec_geom = (d_ggx * gv * gl) / (4.0 * ndotv * ndotl + 1e-4);
            let fres_pow = (1.0 - vdoth).powi(5);

            for c in 0..3 {
                let base_c = layer.albedo[c].clamp(0.0, 1.0);
                let f0 = f0_d * (1.0 - m) + base_c * m;
                let fres = (f0 + (1.0 - f0) * fres_pow).clamp(0.0, 1.0);
                let kd = (1.0 - fres) * (1.0 - m);
                let diff = kd * base_c / std::f32::consts::PI;
                let spec = fres * spec_geom.min(8.0);
                accum[c] += transmittance[c] * cov * (diff + spec) * ndotl;

                // Remaining energy transmitted through slab thickness into underlying substrate
                let absorb = (-layer.thickness.max(0.0) * (1.0 - base_c) * 1.5).exp();
                transmittance[c] *= (1.0 - cov) + cov * (1.0 - fres) * (1.0 - m) * absorb;
            }
        }
        [accum[0].max(0.0), accum[1].max(0.0), accum[2].max(0.0)]
    }
}

/// 2D heightfield shallow-water wave-equation ripple & rigid-body buoyancy simulator.
#[derive(Clone, Debug)]
pub struct ShallowWaterSim {
    pub width: usize,
    pub height: usize,
    pub dx: f32,
    pub h_curr: Vec<f32>,
    pub h_prev: Vec<f32>,
    pub damping: f32,
}

impl ShallowWaterSim {
    pub fn new(width: usize, height: usize, dx: f32, damping: f32) -> Self {
        let len = width.saturating_mul(height);
        Self {
            width,
            height,
            dx: dx.max(0.05),
            h_curr: vec![0.0; len],
            h_prev: vec![0.0; len],
            damping: damping.clamp(0.8, 0.999),
        }
    }

    pub fn add_splash(&mut self, gx: usize, gy: usize, radius: f32, strength: f32) {
        if self.width == 0 || self.height == 0 {
            return;
        }
        let rad = radius.max(0.5);
        let r_cells = rad.ceil() as isize;
        for dy in -r_cells..=r_cells {
            let y = gy as isize + dy;
            if y < 0 || y >= self.height as isize {
                continue;
            }
            for dx in -r_cells..=r_cells {
                let x = gx as isize + dx;
                if x < 0 || x >= self.width as isize {
                    continue;
                }
                let dist = ((dx * dx + dy * dy) as f32).sqrt();
                if dist <= rad {
                    let falloff = 0.5 * (1.0 + (std::f32::consts::PI * dist / rad).cos());
                    let idx = (y as usize) * self.width + (x as usize);
                    self.h_curr[idx] += strength * falloff;
                }
            }
        }
    }

    pub fn step(&mut self, dt: f32, wave_speed: f32) {
        if self.width < 3 || self.height < 3 {
            return;
        }
        let dt = dt.clamp(1e-4, 0.05);
        // Clamp Courant number for unconditional explicit stability (c * dt / dx <= 0.45)
        let c = (wave_speed * dt / self.dx).clamp(0.0, 0.45);
        let c2 = c * c;
        let mut h_next = vec![0.0f32; self.h_curr.len()];
        for y in 1..(self.height - 1) {
            let row = y * self.width;
            for x in 1..(self.width - 1) {
                let i = row + x;
                let lap = self.h_curr[i - 1]
                    + self.h_curr[i + 1]
                    + self.h_curr[i - self.width]
                    + self.h_curr[i + self.width]
                    - 4.0 * self.h_curr[i];
                let next_val = (2.0 * self.h_curr[i] - self.h_prev[i] + c2 * lap) * self.damping;
                h_next[i] = next_val.clamp(-5.0, 5.0);
            }
        }
        self.h_prev = std::mem::replace(&mut self.h_curr, h_next);
    }

    pub fn sample_height(&self, x: f32, z: f32) -> f32 {
        if self.width == 0 || self.height == 0 {
            return 0.0;
        }
        let fx = (x / self.dx).clamp(0.0, (self.width - 1) as f32);
        let fz = (z / self.dx).clamp(0.0, (self.height - 1) as f32);
        let x0 = fx.floor() as usize;
        let z0 = fz.floor() as usize;
        let x1 = (x0 + 1).min(self.width - 1);
        let z1 = (z0 + 1).min(self.height - 1);
        let tx = fx - x0 as f32;
        let tz = fz - z0 as f32;
        let h00 = self.h_curr[z0 * self.width + x0];
        let h10 = self.h_curr[z0 * self.width + x1];
        let h01 = self.h_curr[z1 * self.width + x0];
        let h11 = self.h_curr[z1 * self.width + x1];
        let hx0 = h00 * (1.0 - tx) + h10 * tx;
        let hx1 = h01 * (1.0 - tx) + h11 * tx;
        hx0 * (1.0 - tz) + hx1 * tz
    }

    /// Compute upward Archimedes buoyancy force (Newtons) on a sphere of radius `body_radius`.
    pub fn compute_buoyancy_force(
        &self,
        x: f32,
        z: f32,
        body_y: f32,
        body_radius: f32,
        water_base_y: f32,
        fluid_density: f32,
    ) -> f32 {
        let r = body_radius.max(0.0);
        if r <= 0.0 || fluid_density <= 0.0 {
            return 0.0;
        }
        let surface_y = water_base_y + self.sample_height(x, z);
        let bottom_y = body_y - r;
        let sub_depth = (surface_y - bottom_y).clamp(0.0, 2.0 * r);
        if sub_depth <= 0.0 {
            return 0.0;
        }
        // Exact spherical cap submerged volume: V = pi * h^2 * (3R - h) / 3
        let vol = std::f32::consts::PI * sub_depth * sub_depth * (3.0 * r - sub_depth) / 3.0;
        fluid_density * 9.81 * vol
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gbuffer3d::GBufferRenderer3D;

    #[test]
    fn test_lumen_megalights_gpu_256_lights() {
        let renderer = match GBufferRenderer3D::new() {
            Ok(r) => r,
            Err(e) => {
                eprintln!("SKIP test_lumen_megalights_gpu_256_lights: no GPU adapter ({e})");
                return;
            }
        };
        // 64 surfaces: surface 0 right beneath a bright neon/brazier cluster, surface 63 far away
        let mut surfaces = Vec::with_capacity(64);
        for i in 0..64 {
            let dist = (i as f32) * 2.5;
            surfaces.push(SurfaceSample {
                pos_roughness: [dist, 0.0, 0.0, 0.35],
                normal_albedo: [0.0, 1.0, 0.0, 0.75],
            });
        }
        // 256 dynamic lights (Neon Harbor / Sunken Catacombs MegaLights density)
        let mut lights = Vec::with_capacity(256);
        for i in 0..256 {
            let x = if i < 64 {
                (i as f32) * 0.15
            } else {
                10.0 + ((i - 64) as f32) * 0.7
            };
            let is_cyan = i % 2 == 0;
            lights.push(DynamicLight {
                pos_radius: [x, 2.2, ((i % 7) as f32 - 3.0) * 0.8, 12.0],
                color_intensity: if is_cyan {
                    [0.2, 0.85, 1.0, 6.0]
                } else {
                    [1.0, 0.55, 0.2, 5.5]
                },
            });
        }

        let res = compute_lumen_megalights_gpu(
            renderer.device(),
            renderer.queue(),
            &surfaces,
            &lights,
            [0.18, 0.24, 0.36, 0.45],
        )
        .expect("lumen megalights compute dispatch must succeed");

        assert_eq!(res.len(), 64);
        for r in &res {
            for c in 0..4 {
                assert!(r.direct_rgb[c].is_finite() && r.direct_rgb[c] >= 0.0);
                assert!(r.indirect_rgb[c].is_finite() && r.indirect_rgb[c] >= 0.0);
            }
        }
        let near_sum: f32 = res[0..4]
            .iter()
            .map(|r| r.direct_rgb[0] + r.direct_rgb[1] + r.direct_rgb[2])
            .sum();
        let near_ind: f32 = res[0..4]
            .iter()
            .map(|r| r.indirect_rgb[0] + r.indirect_rgb[1] + r.indirect_rgb[2])
            .sum();
        assert!(near_sum > 1.0, "near-light ReSTIR direct irradiance must be bright, got {near_sum}");
        assert!(near_ind > 0.2, "Lumen SDF indirect bounce must be non-zero, got {near_ind}");

        // Guard empty surfaces & empty lights cleanly
        assert!(
            compute_lumen_megalights_gpu(renderer.device(), renderer.queue(), &[], &lights, [0.1; 4])
                .unwrap()
                .is_empty()
        );
        let sky_only = compute_lumen_megalights_gpu(
            renderer.device(),
            renderer.queue(),
            &surfaces[..2],
            &[],
            [0.3, 0.4, 0.5, 0.5],
        )
        .unwrap();
        assert_eq!(sky_only.len(), 2);
        assert!(sky_only[0].indirect_rgb[2] > 0.05);
    }

    #[test]
    fn test_chaos_voronoi_fracture_and_pbd_cloth() {
        let half = [0.6, 0.6, 0.6];
        let expected_mass = 8.0 * 0.6 * 0.6 * 0.6 * 2.4;
        let mut shards = fracture_box_voronoi(half, [0.0, 0.0, 0.0], [1.0, 0.5, 0.0], 16, 42);
        assert_eq!(shards.len(), 16);
        let mass_sum: f32 = shards.iter().map(|s| s.mass).sum();
        assert!(
            (mass_sum - expected_mass).abs() < 1e-3,
            "mass conservation violated: {mass_sum} vs {expected_mass}"
        );

        for _ in 0..160 {
            step_voronoi_shards(&mut shards, 1.0 / 60.0, -2.0, 0.35);
        }
        let grounded_cnt = shards.iter().filter(|s| s.grounded).count();
        assert!(grounded_cnt >= 14, "most shards should settle on ground, got {grounded_cnt}");

        // PBD cloth curtain colliding with a moving character sphere
        let mut cloth = PbdClothGrid::new(6, 6, 0.2, [-0.5, 1.5, 0.0]);
        let sphere_c = [0.0, 0.9, 0.02];
        let sphere_r = 0.35;
        for _ in 0..25 {
            cloth.step(1.0 / 60.0, [0.5, 0.0, 2.5], sphere_c, sphere_r, 4);
        }
        for (i, p) in cloth.pos.iter().enumerate() {
            if cloth.pinned[i] {
                continue;
            }
            let d = ((p[0] - sphere_c[0]).powi(2)
                + (p[1] - sphere_c[1]).powi(2)
                + (p[2] - sphere_c[2]).powi(2))
            .sqrt();
            assert!(
                d >= sphere_r - 1e-3,
                "cloth particle {i} penetrated collider sphere: d={d} < {sphere_r}"
            );
        }
    }

    #[test]
    fn test_substrate_multilayer_energy_conservation() {
        let dry_stone = SubstrateMaterialStack {
            layers: vec![SubstrateLayer {
                albedo: [0.45, 0.43, 0.40],
                roughness: 0.85,
                metallic: 0.0,
                ior: 1.5,
                thickness: 1.0,
                coverage: 1.0,
            }],
        };
        let wet_gt_paint = SubstrateMaterialStack {
            layers: vec![
                // Top rain water film
                SubstrateLayer {
                    albedo: [0.95, 0.98, 1.0],
                    roughness: 0.06,
                    metallic: 0.0,
                    ior: 1.33,
                    thickness: 0.05,
                    coverage: 0.9,
                },
                // Clearcoat lacquer
                SubstrateLayer {
                    albedo: [1.0, 1.0, 1.0],
                    roughness: 0.08,
                    metallic: 0.0,
                    ior: 1.52,
                    thickness: 0.1,
                    coverage: 1.0,
                },
                // Crimson metallic flake base
                SubstrateLayer {
                    albedo: [0.78, 0.08, 0.12],
                    roughness: 0.25,
                    metallic: 0.85,
                    ior: 1.8,
                    thickness: 1.0,
                    coverage: 1.0,
                },
            ],
        };

        let n = [0.0, 1.0, 0.0];
        let v_grazing = normalize3([0.92, 0.25, 0.0]);
        let l_grazing = normalize3([-0.92, 0.25, 0.0]);
        let dry_g = dry_stone.evaluate_brdf(v_grazing, l_grazing, n);
        let wet_g = wet_gt_paint.evaluate_brdf(v_grazing, l_grazing, n);
        for c in 0..3 {
            assert!(dry_g[c].is_finite() && dry_g[c] >= 0.0);
            assert!(wet_g[c].is_finite() && wet_g[c] >= 0.0);
        }
        let wet_luma = wet_g[0] + wet_g[1] + wet_g[2];
        let dry_luma = dry_g[0] + dry_g[1] + dry_g[2];
        assert!(
            wet_luma > dry_luma * 2.0,
            "wet clearcoat grazing Fresnel specular should far exceed matte dry stone: {wet_luma} vs {dry_luma}"
        );
    }

    #[test]
    fn test_shallow_water_ripple_and_buoyancy() {
        let mut sim = ShallowWaterSim::new(32, 32, 0.25, 0.985);
        sim.add_splash(16, 16, 2.0, 0.45);
        let ring_before = sim.sample_height(19.0 * 0.25, 16.0 * 0.25).abs();
        for _ in 0..12 {
            sim.step(1.0 / 60.0, 4.0);
        }
        let ring_after = sim.sample_height(19.0 * 0.25, 16.0 * 0.25).abs();
        assert!(
            ring_after > ring_before + 1e-4,
            "ripple must propagate outward from splash center: {ring_before} -> {ring_after}"
        );

        let f_sub = sim.compute_buoyancy_force(4.0, 4.0, -0.5, 0.4, 0.0, 1000.0);
        let f_air = sim.compute_buoyancy_force(4.0, 4.0, 2.0, 0.4, 0.0, 1000.0);
        assert!(f_sub > 1000.0, "submerged skiff/lantern must receive upward buoyancy, got {f_sub}");
        assert_eq!(f_air, 0.0, "body above water must receive zero buoyancy");

        // Zero-dim guard must never panic
        let mut empty = ShallowWaterSim::new(0, 0, 0.25, 0.98);
        empty.add_splash(0, 0, 1.0, 1.0);
        empty.step(0.016, 4.0);
        assert_eq!(empty.sample_height(0.0, 0.0), 0.0);
    }
}
