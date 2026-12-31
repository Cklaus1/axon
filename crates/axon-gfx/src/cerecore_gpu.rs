//! UE5 / Unity 6 GPU Rendering Subsystems for AxonGFX (Blackwell Vulkan / WebGPU Compute)
//!
//! 1. UE5 Niagara GPU Depth-Colliding Particles (`NiagaraParticle`, `COMPUTE_NIAGARA_COLLIDE_WGSL`, `step_niagara_gpu_particles`)
//! 2. UE5 Nanite Hi-Z Depth Pyramid + GPU Occlusion Culling (`HiZPyramid`, `build_hiz_pyramid`, `cull_aabb_hiz`)
//! 3. UE5 Nanite 64-Bit Compact Visibility Buffer (`pack_vis_id`, `unpack_vis_id`, `encode_visibility_buffer`)
//! 4. UE5 Runtime Virtual Texturing (RVT) Page Cache + Deferred Projected Decals (`RvtPageCache`, `DeferredDecal`, `stamp_deferred_decals_rgba`)

use std::collections::HashMap;

use bytemuck::{Pod, Zeroable};
use wgpu::util::DeviceExt;

use crate::gbuffer3d::GBufferRenderer3D;

// ──────────────────────────────────────────────────────────────────────────────
// 1. UE5 Niagara GPU Depth-Colliding Particles (WGSL @compute on Blackwell Vulkan)
// ──────────────────────────────────────────────────────────────────────────────

/// 48-byte GPU particle state (`pos_age`, `vel_life`, `color_size`).
#[repr(C)]
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct NiagaraParticle {
    /// `[x, y, z, age_sec]`
    pub pos_age: [f32; 4],
    /// `[vx, vy, vz, max_life_sec]`
    pub vel_life: [f32; 4],
    /// `[r, g, b, size_px]`
    pub color_size: [f32; 4],
}
unsafe impl Zeroable for NiagaraParticle {}
unsafe impl Pod for NiagaraParticle {}

#[repr(C)]
#[derive(Copy, Clone, Debug)]
struct NiagaraParams {
    count: u32,
    ground_len: u32,
    dt: f32,
    restitution: f32,
}
unsafe impl Zeroable for NiagaraParams {}
unsafe impl Pod for NiagaraParams {}

pub const COMPUTE_NIAGARA_COLLIDE_WGSL: &str = r#"
struct NiagaraParams {
    count: u32,
    ground_len: u32,
    dt: f32,
    restitution: f32,
};

struct NiagaraParticle {
    pos_age: vec4<f32>,
    vel_life: vec4<f32>,
    color_size: vec4<f32>,
};

@group(0) @binding(0) var<uniform> params: NiagaraParams;
@group(0) @binding(1) var<storage, read> ground_y: array<f32>;
@group(0) @binding(2) var<storage, read_write> particles: array<NiagaraParticle>;

@compute @workgroup_size(64, 1, 1)
fn cs_niagara_step(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x;
    if (idx >= params.count) {
        return;
    }
    var p = particles[idx];
    let dt = params.dt;
    let grav = -9.81;

    // Semi-implicit Euler integration
    var vel = p.vel_life.xyz;
    vel.y = vel.y + grav * dt;
    var pos = p.pos_age.xyz + vel * dt;

    // Sample scene ground/depth height buffer safely
    let g_idx = min(idx % max(params.ground_len, 1u), max(params.ground_len, 1u) - 1u);
    let gy = ground_y[g_idx];
    if (pos.y <= gy) {
        pos.y = gy;
        if (vel.y < 0.0) {
            vel.y = -vel.y * clamp(params.restitution, 0.0, 0.98);
            vel.x = vel.x * 0.82;
            vel.z = vel.z * 0.82;
        }
    }

    p.pos_age = vec4<f32>(pos, p.pos_age.w + dt);
    p.vel_life = vec4<f32>(vel, p.vel_life.w);
    particles[idx] = p;
}
"#;

/// Retained GPU Niagara compute runner (compiles WGSL pipeline and allocates GPU buffers ONCE).
pub struct NiagaraGpuRunner {
    pipeline: wgpu::ComputePipeline,
    ubuf: wgpu::Buffer,
    #[allow(dead_code)]
    gbuf: wgpu::Buffer,
    pbuf: wgpu::Buffer,
    readback: wgpu::Buffer,
    bg: wgpu::BindGroup,
    capacity: usize,
    ground_len: u32,
}

impl NiagaraGpuRunner {
    pub fn new(
        renderer: &GBufferRenderer3D,
        max_particles: usize,
        ground_heights: &[f32],
    ) -> Result<Self, String> {
        let cap = max_particles.max(1);
        let byte_len = cap
            .checked_mul(std::mem::size_of::<NiagaraParticle>())
            .ok_or("niagara capacity overflow")?;
        let device = renderer.device();
        let fallback_ground = [0.0f32];
        let g_slice: &[f32] = if ground_heights.is_empty() {
            &fallback_ground
        } else {
            ground_heights
        };
        let ubuf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("axon_gfx_niagara_cached_params"),
            size: std::mem::size_of::<NiagaraParams>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let gbuf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("axon_gfx_niagara_cached_ground"),
            contents: bytemuck::cast_slice(g_slice),
            usage: wgpu::BufferUsages::STORAGE,
        });
        let pbuf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("axon_gfx_niagara_cached_particles"),
            size: byte_len as u64,
            usage: wgpu::BufferUsages::STORAGE
                | wgpu::BufferUsages::COPY_DST
                | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let readback = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("axon_gfx_niagara_cached_readback"),
            size: byte_len as u64,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("axon_gfx_niagara_cached_shader"),
            source: wgpu::ShaderSource::Wgsl(COMPUTE_NIAGARA_COLLIDE_WGSL.into()),
        });
        let bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("axon_gfx_niagara_cached_bgl"),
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
                        ty: wgpu::BufferBindingType::Storage { read_only: false },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
            ],
        });
        let pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("axon_gfx_niagara_cached_pl"),
            bind_group_layouts: &[&bgl],
            push_constant_ranges: &[],
        });
        let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("axon_gfx_niagara_cached_pipeline"),
            layout: Some(&pl),
            module: &shader,
            entry_point: "cs_niagara_step",
            compilation_options: wgpu::PipelineCompilationOptions::default(),
            cache: None,
        });
        let bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("axon_gfx_niagara_cached_bg"),
            layout: &bgl,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: ubuf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: gbuf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 2, resource: pbuf.as_entire_binding() },
            ],
        });
        Ok(Self {
            pipeline,
            ubuf,
            gbuf,
            pbuf,
            readback,
            bg,
            capacity: cap,
            ground_len: g_slice.len() as u32,
        })
    }

    pub fn step(
        &self,
        renderer: &GBufferRenderer3D,
        particles: &[NiagaraParticle],
        dt: f32,
        restitution: f32,
    ) -> Result<Vec<NiagaraParticle>, String> {
        if particles.is_empty() {
            return Ok(Vec::new());
        }
        let n = particles.len().min(self.capacity);
        let active = &particles[..n];
        let byte_len = std::mem::size_of_val(active);
        let params = NiagaraParams {
            count: n as u32,
            ground_len: self.ground_len,
            dt: dt.clamp(1e-4, 0.25),
            restitution: restitution.clamp(0.0, 0.98),
        };
        let device = renderer.device();
        let queue = renderer.queue();
        queue.write_buffer(&self.ubuf, 0, bytemuck::bytes_of(&params));
        queue.write_buffer(&self.pbuf, 0, bytemuck::cast_slice(active));

        let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("axon_gfx_niagara_cached_enc"),
        });
        {
            let mut cpass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("axon_gfx_niagara_cached_pass"),
                timestamp_writes: None,
            });
            cpass.set_pipeline(&self.pipeline);
            cpass.set_bind_group(0, &self.bg, &[]);
            cpass.dispatch_workgroups((n as u32).div_ceil(64), 1, 1);
        }
        enc.copy_buffer_to_buffer(&self.pbuf, 0, &self.readback, 0, byte_len as u64);
        queue.submit(Some(enc.finish()));

        let slice = self.readback.slice(..byte_len as u64);
        let (tx, rx) = std::sync::mpsc::channel();
        slice.map_async(wgpu::MapMode::Read, move |res| {
            let _ = tx.send(res);
        });
        device.poll(wgpu::Maintain::Wait);
        match rx.recv() {
            Ok(Ok(())) => {
                let mapped = slice.get_mapped_range();
                let out: Vec<NiagaraParticle> = bytemuck::cast_slice(&mapped).to_vec();
                drop(mapped);
                self.readback.unmap();
                Ok(out)
            }
            Ok(Err(e)) => Err(format!("niagara cached readback failed: {e:?}")),
            Err(e) => Err(format!("niagara cached channel failed: {e}")),
        }
    }
}

/// Step a GPU buffer of Niagara particles on Blackwell Vulkan with gravity & scene depth/height collision bounce.
pub fn step_niagara_gpu_particles(
    renderer: &GBufferRenderer3D,
    particles: &[NiagaraParticle],
    ground_heights: &[f32],
    dt: f32,
    restitution: f32,
) -> Result<Vec<NiagaraParticle>, String> {
    if particles.is_empty() {
        return Ok(Vec::new());
    }
    let byte_len = std::mem::size_of_val(particles);
    let device = renderer.device();
    let queue = renderer.queue();

    let fallback_ground = [0.0f32];
    let g_slice: &[f32] = if ground_heights.is_empty() {
        &fallback_ground
    } else {
        ground_heights
    };
    let params = NiagaraParams {
        count: particles.len() as u32,
        ground_len: g_slice.len() as u32,
        dt: dt.clamp(1e-4, 0.25),
        restitution: restitution.clamp(0.0, 0.98),
    };

    let ubuf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("axon_gfx_niagara_params"),
        contents: bytemuck::bytes_of(&params),
        usage: wgpu::BufferUsages::UNIFORM,
    });
    let gbuf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("axon_gfx_niagara_ground"),
        contents: bytemuck::cast_slice(g_slice),
        usage: wgpu::BufferUsages::STORAGE,
    });
    let pbuf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("axon_gfx_niagara_particles"),
        contents: bytemuck::cast_slice(particles),
        usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
    });
    let readback = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("axon_gfx_niagara_readback"),
        size: byte_len as u64,
        usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });

    let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("axon_gfx_niagara_shader"),
        source: wgpu::ShaderSource::Wgsl(COMPUTE_NIAGARA_COLLIDE_WGSL.into()),
    });
    let bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some("axon_gfx_niagara_bgl"),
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
                    ty: wgpu::BufferBindingType::Storage { read_only: false },
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            },
        ],
    });
    let pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: Some("axon_gfx_niagara_pl"),
        bind_group_layouts: &[&bgl],
        push_constant_ranges: &[],
    });
    let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: Some("axon_gfx_niagara_pipeline"),
        layout: Some(&pl),
        module: &shader,
        entry_point: "cs_niagara_step",
        compilation_options: wgpu::PipelineCompilationOptions::default(),
        cache: None,
    });
    let bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("axon_gfx_niagara_bg"),
        layout: &bgl,
        entries: &[
            wgpu::BindGroupEntry { binding: 0, resource: ubuf.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 1, resource: gbuf.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 2, resource: pbuf.as_entire_binding() },
        ],
    });

    let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
        label: Some("axon_gfx_niagara_enc"),
    });
    {
        let mut cpass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("axon_gfx_niagara_pass"),
            timestamp_writes: None,
        });
        cpass.set_pipeline(&pipeline);
        cpass.set_bind_group(0, &bg, &[]);
        cpass.dispatch_workgroups((particles.len() as u32).div_ceil(64), 1, 1);
    }
    enc.copy_buffer_to_buffer(&pbuf, 0, &readback, 0, byte_len as u64);
    queue.submit(Some(enc.finish()));

    let slice = readback.slice(..);
    let (tx, rx) = std::sync::mpsc::channel();
    slice.map_async(wgpu::MapMode::Read, move |res| {
        let _ = tx.send(res);
    });
    device.poll(wgpu::Maintain::Wait);
    match rx.recv() {
        Ok(Ok(())) => {
            let mapped = slice.get_mapped_range();
            let out: Vec<NiagaraParticle> = bytemuck::cast_slice(&mapped[..byte_len]).to_vec();
            drop(mapped);
            readback.unmap();
            Ok(out)
        }
        Ok(Err(e)) => Err(format!("niagara map_async failed: {e:?}")),
        Err(e) => Err(format!("niagara channel failed: {e:?}")),
    }
}

// ──────────────────────────────────────────────────────────────────────────────
// 2. UE5 Nanite Hi-Z Depth Pyramid + Conservative Occlusion Culling
// ──────────────────────────────────────────────────────────────────────────────

#[derive(Clone, Debug)]
pub struct HiZLevel {
    pub width: usize,
    pub height: usize,
    pub depths: Vec<f32>,
}

#[derive(Clone, Debug)]
pub struct HiZPyramid {
    pub levels: Vec<HiZLevel>,
}

/// Build a conservative max-depth mip pyramid (`0.0 = near .. 1.0 = far`) from a depth buffer.
pub fn build_hiz_pyramid(width: usize, height: usize, depth_mip0: &[f32]) -> Result<HiZPyramid, String> {
    if width == 0 || height == 0 || depth_mip0.len() != width.saturating_mul(height) {
        return Err("build_hiz_pyramid: invalid dimensions or buffer length".to_string());
    }
    let mut levels = vec![HiZLevel {
        width,
        height,
        depths: depth_mip0.to_vec(),
    }];
    let mut cur_w = width;
    let mut cur_h = height;
    while cur_w > 1 || cur_h > 1 {
        let next_w = (cur_w / 2).max(1);
        let next_h = (cur_h / 2).max(1);
        let prev = levels.last().unwrap();
        let mut next = vec![0.0f32; next_w * next_h];
        for y in 0..next_h {
            for x in 0..next_w {
                let mut max_d = 0.0f32;
                for dy in 0..2 {
                    for dx in 0..2 {
                        let px = (x * 2 + dx).min(prev.width - 1);
                        let py = (y * 2 + dy).min(prev.height - 1);
                        max_d = max_d.max(prev.depths[py * prev.width + px]);
                    }
                }
                next[y * next_w + x] = max_d;
            }
        }
        levels.push(HiZLevel {
            width: next_w,
            height: next_h,
            depths: next,
        });
        cur_w = next_w;
        cur_h = next_h;
    }
    Ok(HiZPyramid { levels })
}

/// Returns `true` if the screen-space AABB `[min_x, min_y, max_x, max_y]` (pixels at mip0)
/// with nearest depth `min_z` is **occluded** (strictly behind the Hi-Z conservative max depth).
pub fn cull_aabb_hiz(
    pyramid: &HiZPyramid,
    min_x: f32,
    min_y: f32,
    max_x: f32,
    max_y: f32,
    min_z: f32,
) -> bool {
    if pyramid.levels.is_empty() {
        return false;
    }
    let span = (max_x - min_x).max(max_y - min_y).max(1.0);
    let desired_mip = (span.log2().floor().max(0.0) as usize).min(pyramid.levels.len() - 1);
    let lvl = &pyramid.levels[desired_mip];
    let scale = (1usize << desired_mip) as f32;
    let x0 = ((min_x / scale).floor() as isize).clamp(0, lvl.width as isize - 1) as usize;
    let x1 = ((max_x / scale).floor() as isize).clamp(0, lvl.width as isize - 1) as usize;
    let y0 = ((min_y / scale).floor() as isize).clamp(0, lvl.height as isize - 1) as usize;
    let y1 = ((max_y / scale).floor() as isize).clamp(0, lvl.height as isize - 1) as usize;

    let mut conservative_max_z = 0.0f32;
    for y in y0..=y1 {
        for x in x0..=x1 {
            conservative_max_z = conservative_max_z.max(lvl.depths[y * lvl.width + x]);
        }
    }
    // Strictly behind occluder -> safely culled!
    min_z > conservative_max_z + 1e-4
}

// ──────────────────────────────────────────────────────────────────────────────
// 3. UE5 Nanite 64-Bit Compact Visibility Buffer
// ──────────────────────────────────────────────────────────────────────────────

/// Pack `(depth_u32, meshlet_id_24bit, tri_id_8bit)` into one 64-bit Visibility Buffer token.
/// Upper 32 bits hold depth so `atomicMin` resolves nearest triangle + IDs in a single atomic op!
#[inline]
pub fn pack_vis_id(meshlet_id: u32, tri_id: u32, depth_u32: u32) -> u64 {
    let payload = ((meshlet_id & 0x00FF_FFFF) << 8) | (tri_id & 0xFF);
    ((depth_u32 as u64) << 32) | (payload as u64)
}

/// Unpack a 64-bit Visibility Buffer token into `(meshlet_id, tri_id, depth_u32)`.
#[inline]
pub fn unpack_vis_id(token: u64) -> (u32, u32, u32) {
    let depth_u32 = (token >> 32) as u32;
    let payload = (token & 0xFFFF_FFFF) as u32;
    let meshlet_id = (payload >> 8) & 0x00FF_FFFF;
    let tri_id = payload & 0xFF;
    (meshlet_id, tri_id, depth_u32)
}

/// Resolve an array of candidate `(pixel_idx, meshlet_id, tri_id, depth_f32)` samples into a
/// compact 64-bit Visibility Buffer using nearest-depth `min` competition.
pub fn encode_visibility_buffer(
    pixel_count: usize,
    samples: &[(usize, u32, u32, f32)],
) -> Vec<u64> {
    let mut vis = vec![u64::MAX; pixel_count];
    for &(px, mid, tid, depth_f) in samples {
        if px < pixel_count {
            let d_u32 = (depth_f.clamp(0.0, 1.0) * (u32::MAX as f32)) as u32;
            let tok = pack_vis_id(mid, tid, d_u32);
            if tok < vis[px] {
                vis[px] = tok;
            }
        }
    }
    vis
}

// ──────────────────────────────────────────────────────────────────────────────
// 4. UE5 Runtime Virtual Texturing (RVT) Page Cache + Deferred Projected Decals
// ──────────────────────────────────────────────────────────────────────────────

/// LRU Runtime Virtual Texturing (RVT) page table mapping `(tile_x, tile_z, mip) -> physical_slot`.
#[derive(Clone, Debug)]
pub struct RvtPageCache {
    capacity: usize,
    tick: u64,
    hits: u64,
    misses: u64,
    /// `(tile_x, tile_z, mip) -> (physical_slot, last_used_tick)`
    table: HashMap<(i32, i32, u8), (usize, u64)>,
}

impl RvtPageCache {
    pub fn new(capacity: usize) -> Self {
        Self {
            capacity: capacity.max(1),
            tick: 0,
            hits: 0,
            misses: 0,
            table: HashMap::new(),
        }
    }

    pub fn request_page(&mut self, tile_x: i32, tile_z: i32, mip: u8) -> (usize, bool) {
        self.tick = self.tick.wrapping_add(1);
        let key = (tile_x, tile_z, mip);
        if let Some(entry) = self.table.get_mut(&key) {
            entry.1 = self.tick;
            self.hits += 1;
            return (entry.0, true);
        }
        self.misses += 1;
        let slot = if self.table.len() < self.capacity {
            self.table.len()
        } else {
            // Evict LRU physical page slot
            let (&evict_key, &(evict_slot, _)) = self
                .table
                .iter()
                .min_by_key(|(_, (_, last_t))| *last_t)
                .unwrap();
            self.table.remove(&evict_key);
            evict_slot
        };
        self.table.insert(key, (slot, self.tick));
        (slot, false)
    }

    pub fn hit_rate(&self) -> f32 {
        let tot = self.hits + self.misses;
        if tot == 0 {
            0.0
        } else {
            self.hits as f32 / tot as f32
        }
    }
}

/// Deferred screen-space projected decal (tire skidmarks, scorch scars, wet puddles, evidence runes).
#[derive(Copy, Clone, Debug)]
pub struct DeferredDecal {
    pub center_xy: [f32; 2],
    pub radius_px: f32,
    pub color_rgba: [f32; 4],
    pub kind: u32,
}

/// Project an array of `DeferredDecal`s onto an RGBA8 G-Buffer albedo image with smooth radial falloff.
pub fn stamp_deferred_decals_rgba(
    rgba: &mut [u8],
    width: usize,
    height: usize,
    decals: &[DeferredDecal],
) -> usize {
    if rgba.len() < width.saturating_mul(height).saturating_mul(4) {
        return 0;
    }
    let mut stamped_pixels = 0usize;
    for d in decals {
        let r = d.radius_px.max(0.5);
        let r2 = r * r;
        let x0 = ((d.center_xy[0] - r).floor() as isize).max(0) as usize;
        let x1 = ((d.center_xy[0] + r).ceil() as isize).min(width as isize - 1) as usize;
        let y0 = ((d.center_xy[1] - r).floor() as isize).max(0) as usize;
        let y1 = ((d.center_xy[1] + r).ceil() as isize).min(height as isize - 1) as usize;
        for y in y0..=y1 {
            for x in x0..=x1 {
                let dx = x as f32 + 0.5 - d.center_xy[0];
                let dy = y as f32 + 0.5 - d.center_xy[1];
                let dist2 = dx * dx + dy * dy;
                if dist2 > r2 {
                    continue;
                }
                let falloff = (1.0 - dist2 / r2).clamp(0.0, 1.0);
                let a = (d.color_rgba[3] * falloff).clamp(0.0, 1.0);
                let off = (y * width + x) * 4;
                for c in 0..3 {
                    let dst = rgba[off + c] as f32 / 255.0;
                    let out = dst * (1.0 - a) + d.color_rgba[c].clamp(0.0, 1.0) * a;
                    rgba[off + c] = (out * 255.0 + 0.5).clamp(0.0, 255.0) as u8;
                }
                stamped_pixels += 1;
            }
        }
    }
    stamped_pixels
}

// ──────────────────────────────────────────────────────────────────────────────
// Unit Tests (Blackwell Vulkan Niagara GPU Collision + Hi-Z + VisBuf + RVT/Decals)
// ──────────────────────────────────────────────────────────────────────────────

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_niagara_gpu_depth_colliding_particles_blackwell() {
        let renderer = GBufferRenderer3D::new().expect("Blackwell Vulkan GBufferRenderer3D");
        // Falling sparks just above y = 0.05 ground -> must collide and bounce upward (vy > 0)!
        let init = vec![
            NiagaraParticle {
                pos_age: [0.0, 0.04, 0.0, 0.0],
                vel_life: [1.0, -4.0, 0.5, 2.0],
                color_size: [1.0, 0.72, 0.18, 3.0],
            },
            NiagaraParticle {
                pos_age: [2.0, 5.0, 0.0, 0.0],
                vel_life: [0.0, 0.0, 0.0, 2.0],
                color_size: [0.2, 0.8, 1.0, 2.0],
            },
        ];
        let ground = vec![0.0f32, 0.0f32];
        let stepped = step_niagara_gpu_particles(&renderer, &init, &ground, 0.05, 0.75)
            .expect("Blackwell Vulkan Niagara compute pass");
        assert_eq!(stepped.len(), 2);
        // Particle 0 hit y=0 and reflected upward with positive velocity + horizontal friction
        assert!(
            stepped[0].pos_age[1] >= 0.0 && stepped[0].vel_life[1] > 2.0,
            "spark should bounce upward off ground: {:?}",
            stepped[0]
        );
        assert!(stepped[0].vel_life[0] < 1.0, "horizontal friction must dampen vx");
        // Particle 1 fell freely under gravity without bouncing
        assert!(stepped[1].vel_life[1] < -0.4 && stepped[1].pos_age[1] < 5.0);
    }

    #[test]
    fn test_hiz_pyramid_occlusion_and_visbuffer_64bit() {
        // Wall across entire 16x16 viewport at depth 0.25
        let depth = vec![0.25f32; 16 * 16];
        let pyr = build_hiz_pyramid(16, 16, &depth).expect("valid Hi-Z pyramid");
        assert_eq!(pyr.levels.len(), 5); // 16, 8, 4, 2, 1
        // Building behind wall (min_z = 0.60) is occluded -> true
        assert!(cull_aabb_hiz(&pyr, 2.0, 2.0, 10.0, 10.0, 0.60));
        // Hero in front of wall (min_z = 0.12) is visible -> false
        assert!(!cull_aabb_hiz(&pyr, 2.0, 2.0, 10.0, 10.0, 0.12));

        // 64-bit visibility buffer exact roundtrip & nearest-depth resolution
        let tok = pack_vis_id(12345, 63, 0x0010_0000);
        assert_eq!(unpack_vis_id(tok), (12345, 63, 0x0010_0000));
        let vis = encode_visibility_buffer(4, &[(1, 7, 12, 0.8), (1, 42, 5, 0.2)]);
        let (mid, tid, _) = unpack_vis_id(vis[1]);
        assert_eq!((mid, tid), (42, 5), "closer triangle must win visibility buffer");
    }

    #[test]
    fn test_rvt_page_cache_and_deferred_decals() {
        let mut rvt = RvtPageCache::new(4);
        let (s0, h0) = rvt.request_page(0, 0, 0);
        let (s1, h1) = rvt.request_page(0, 0, 0);
        assert!(!h0 && h1 && s0 == s1);
        for i in 1..=5 {
            rvt.request_page(i, 0, 0);
        }
        assert!(rvt.hit_rate() > 0.0);

        let mut img = vec![200u8; 32 * 32 * 4];
        let decals = [DeferredDecal {
            center_xy: [16.0, 16.0],
            radius_px: 6.0,
            color_rgba: [0.05, 0.05, 0.08, 0.9],
            kind: 1,
        }];
        let n = stamp_deferred_decals_rgba(&mut img, 32, 32, &decals);
        assert!(n > 60);
        let center_r = img[(16 * 32 + 16) * 4];
        let corner_r = img[0];
        assert!(center_r < 80 && corner_r == 200, "decal must darken center ({center_r}) leaving corner ({corner_r}) untouched");
    }
}
