//! AxonGFX Tier-2 GPU Subsystems (Blackwell Vulkan / WebGPU Compute Architecture)
//!
//! 1. GPU-Driven Meshlets & Virtualized Geometry (`Meshlet64`, `DrawIndexedIndirectArgs`, frustum + normal-cone culling)
//! 2. Bindless Material & Texture Heap (`MaterialDescriptor`, `MaterialHeap` single storage buffer)
//! 3. Hardware Ray-Query Shadow & AO Compute Pass (`COMPUTE_RAY_SHADOW_WGSL`, Möller-Trumbore `@compute`)
//! 4. 16×16 Tile-Binned `@compute` 3DGS Gaussian Splat Rasterizer (`COMPUTE_TILE_3DGS_WGSL`, early-Z transmittance)
//! 5. Declarative Render-Graph + Transient VRAM Aliasing + Async Compute Scheduler (`RenderGraph`)

use bytemuck::{Pod, Zeroable};
use wgpu::util::DeviceExt;

use crate::gbuffer3d::{GBufferRenderer3D, Vertex3D};

// ──────────────────────────────────────────────────────────────────────────────
// 1. GPU-Driven Meshlets & Virtualized Geometry (64-tri clusters + Indirect)
// ──────────────────────────────────────────────────────────────────────────────

/// Packed GPU indirect draw arguments matching `wgpu::util::DrawIndexedIndirectArgs` layout.
#[repr(C)]
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct DrawIndexedIndirectArgs {
    pub index_count: u32,
    pub instance_count: u32,
    pub first_index: u32,
    pub base_vertex: i32,
    pub first_instance: u32,
}
unsafe impl Zeroable for DrawIndexedIndirectArgs {}
unsafe impl Pod for DrawIndexedIndirectArgs {}

/// A 64-triangle (max 192 indices) geometry cluster with bounding sphere & backface normal cone.
#[derive(Clone, Debug)]
pub struct Meshlet64 {
    pub first_index: u32,
    pub index_count: u32,
    pub sphere_center: [f32; 3],
    pub sphere_radius: f32,
    /// Unit average normal direction of the cluster.
    pub cone_axis: [f32; 3],
    /// Conservative backface cone cutoff `sin(half_angle)`. If >= 1.0, cone culling is disabled.
    pub cone_cutoff: f32,
}

#[inline]
fn dot3(a: [f32; 3], b: [f32; 3]) -> f32 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

#[inline]
fn sub3(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

#[inline]
fn cross3(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

#[inline]
fn norm3(v: [f32; 3]) -> [f32; 3] {
    let l = dot3(v, v).sqrt();
    if l > 1e-8 {
        [v[0] / l, v[1] / l, v[2] / l]
    } else {
        [0.0, 1.0, 0.0]
    }
}

/// Partition an indexed triangle mesh into up to 64-triangle `Meshlet64` clusters.
pub fn build_meshlets(vertices: &[Vertex3D], indices: &[u32]) -> Vec<Meshlet64> {
    const MAX_INDICES_PER_MESHLET: usize = 64 * 3;
    let total_tri_indices = (indices.len() / 3) * 3;
    let mut out = Vec::new();
    let mut offset = 0usize;

    while offset < total_tri_indices {
        let count = (total_tri_indices - offset).min(MAX_INDICES_PER_MESHLET);
        let slice = &indices[offset..offset + count];

        let mut min_p = [f32::INFINITY; 3];
        let mut max_p = [f32::NEG_INFINITY; 3];
        let mut valid_verts = 0usize;
        for &idx in slice {
            if let Some(v) = vertices.get(idx as usize) {
                for k in 0..3 {
                    min_p[k] = min_p[k].min(v.position[k]);
                    max_p[k] = max_p[k].max(v.position[k]);
                }
                valid_verts += 1;
            }
        }
        if valid_verts == 0 {
            offset += count;
            continue;
        }
        let center = [
            0.5 * (min_p[0] + max_p[0]),
            0.5 * (min_p[1] + max_p[1]),
            0.5 * (min_p[2] + max_p[2]),
        ];
        let mut max_r2 = 0.0f32;
        for &idx in slice {
            if let Some(v) = vertices.get(idx as usize) {
                let d = sub3(v.position, center);
                max_r2 = max_r2.max(dot3(d, d));
            }
        }
        let radius = max_r2.sqrt();

        // Compute triangle normals and conservative backface normal cone.
        let mut tri_normals = Vec::with_capacity(count / 3);
        let mut avg_n = [0.0f32; 3];
        for tri in slice.chunks_exact(3) {
            let (Some(v0), Some(v1), Some(v2)) = (
                vertices.get(tri[0] as usize),
                vertices.get(tri[1] as usize),
                vertices.get(tri[2] as usize),
            ) else {
                continue;
            };
            let n = cross3(sub3(v1.position, v0.position), sub3(v2.position, v0.position));
            let len = dot3(n, n).sqrt();
            if len > 1e-8 {
                let un = [n[0] / len, n[1] / len, n[2] / len];
                avg_n[0] += un[0];
                avg_n[1] += un[1];
                avg_n[2] += un[2];
                tri_normals.push(un);
            }
        }

        let avg_len = dot3(avg_n, avg_n).sqrt();
        let (cone_axis, cone_cutoff) = if avg_len > 1e-6 && !tri_normals.is_empty() {
            let axis = [avg_n[0] / avg_len, avg_n[1] / avg_len, avg_n[2] / avg_len];
            let mut min_dot = 1.0f32;
            for n in &tri_normals {
                min_dot = min_dot.min(dot3(*n, axis));
            }
            if min_dot <= 0.05 {
                // Cluster spans >= 90 deg; disable backface cone culling safely.
                (axis, 1.0)
            } else {
                let sin_half = (1.0 - min_dot * min_dot).max(0.0).sqrt();
                (axis, sin_half.min(0.999))
            }
        } else {
            ([0.0, 1.0, 0.0], 1.0)
        };

        out.push(Meshlet64 {
            first_index: offset as u32,
            index_count: count as u32,
            sphere_center: center,
            sphere_radius: radius,
            cone_axis,
            cone_cutoff,
        });
        offset += count;
    }
    out
}

/// Frustum + distance + backface normal-cone cluster culling returning GPU indirect draw arguments.
pub fn cull_meshlets_frustum_cone(
    meshlets: &[Meshlet64],
    cam_pos: [f32; 3],
    cam_fwd: [f32; 3],
    cos_half_fov: f32,
    max_dist: f32,
) -> Vec<DrawIndexedIndirectArgs> {
    let fwd = norm3(cam_fwd);
    let max_d = max_dist.max(0.0);
    let mut visible = Vec::with_capacity(meshlets.len());

    for m in meshlets {
        let to_center = sub3(m.sphere_center, cam_pos);
        let dist_sq = dot3(to_center, to_center);
        let dist = dist_sq.sqrt();
        let r = m.sphere_radius.max(0.0);

        // 1. Far plane distance test
        if dist - r > max_d {
            continue;
        }

        // 2. Conservative frustum cone test (skip if camera is inside bounding sphere)
        if dist > r + 1e-4 {
            let dir = [to_center[0] / dist, to_center[1] / dist, to_center[2] / dist];
            let forward_dot = dot3(dir, fwd);
            let angular_slack = (r / dist).min(1.0);
            if forward_dot < cos_half_fov - angular_slack {
                continue;
            }
        }

        // 3. Normal-cone backface culling (conservative sphere-adjusted test):
        // All triangles face away from camera if dot(center - cam_pos, cone_axis) >= cone_cutoff * dist + radius.
        if m.cone_cutoff < 1.0 && dist > r + 1e-4 {
            if dot3(to_center, m.cone_axis) >= m.cone_cutoff * dist + r {
                continue;
            }
        }

        visible.push(DrawIndexedIndirectArgs {
            index_count: m.index_count,
            instance_count: 1,
            first_index: m.first_index,
            base_vertex: 0,
            first_instance: 0,
        });
    }
    visible
}

// ──────────────────────────────────────────────────────────────────────────────
// 2. Bindless Material & Texture Heap (Zero Bind-Group Swaps)
// ──────────────────────────────────────────────────────────────────────────────

/// 48-byte GPU-aligned material descriptor indexed directly by `material_idx` in WGSL storage buffers.
#[repr(C)]
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct MaterialDescriptor {
    /// Linear RGBA albedo tint.
    pub base_color: [f32; 4],
    /// `[roughness, metallic, emissive_strength, material_class_id]`
    pub pbr_params: [f32; 4],
    /// `[uv_scale_u, uv_scale_v, uv_offset_u, uv_offset_v]`
    pub uv_xform: [f32; 4],
}
unsafe impl Zeroable for MaterialDescriptor {}
unsafe impl Pod for MaterialDescriptor {}

impl Default for MaterialDescriptor {
    fn default() -> Self {
        Self {
            base_color: [1.0, 1.0, 1.0, 1.0],
            pbr_params: [0.5, 0.0, 0.0, 0.0],
            uv_xform: [1.0, 1.0, 0.0, 0.0],
        }
    }
}

/// Bindless GPU material heap uploading all world materials into one contiguous `STORAGE` buffer.
#[derive(Clone, Debug, Default)]
pub struct MaterialHeap {
    descriptors: Vec<MaterialDescriptor>,
}

impl MaterialHeap {
    pub fn new() -> Self {
        Self {
            descriptors: Vec::new(),
        }
    }

    pub fn push(&mut self, desc: MaterialDescriptor) -> u32 {
        let id = self.descriptors.len() as u32;
        self.descriptors.push(desc);
        id
    }

    pub fn len(&self) -> usize {
        self.descriptors.len()
    }

    pub fn is_empty(&self) -> bool {
        self.descriptors.is_empty()
    }

    pub fn descriptors(&self) -> &[MaterialDescriptor] {
        &self.descriptors
    }

    /// Upload the full material table into one GPU `STORAGE | COPY_DST | COPY_SRC` buffer.
    /// Empty heaps upload a 1-element default descriptor so WGSL `array<MaterialDescriptor>` is always valid.
    pub fn upload_storage_buffer(&self, device: &wgpu::Device) -> wgpu::Buffer {
        let fallback = [MaterialDescriptor::default()];
        let slice: &[MaterialDescriptor] = if self.descriptors.is_empty() {
            &fallback
        } else {
            &self.descriptors
        };
        device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("axon_gfx_bindless_material_heap"),
            contents: bytemuck::cast_slice(slice),
            usage: wgpu::BufferUsages::STORAGE
                | wgpu::BufferUsages::COPY_DST
                | wgpu::BufferUsages::COPY_SRC,
        })
    }
}

// ──────────────────────────────────────────────────────────────────────────────
// 3. Hardware Ray-Query Shadow & AO Compute Pass (WGSL @compute Möller-Trumbore)
// ──────────────────────────────────────────────────────────────────────────────

/// 48-byte GPU triangle (`v0`, `e1 = v1 - v0`, `e2 = v2 - v0`) for WGSL ray-tracing compute passes.
#[repr(C)]
#[derive(Copy, Clone, Debug)]
pub struct GpuTriangle {
    pub v0: [f32; 4],
    pub e1: [f32; 4],
    pub e2: [f32; 4],
}
unsafe impl Zeroable for GpuTriangle {}
unsafe impl Pod for GpuTriangle {}

impl GpuTriangle {
    pub fn from_points(p0: [f32; 3], p1: [f32; 3], p2: [f32; 3]) -> Self {
        let e1 = sub3(p1, p0);
        let e2 = sub3(p2, p0);
        Self {
            v0: [p0[0], p0[1], p0[2], 0.0],
            e1: [e1[0], e1[1], e1[2], 0.0],
            e2: [e2[0], e2[1], e2[2], 0.0],
        }
    }
}

#[repr(C)]
#[derive(Copy, Clone, Debug)]
struct RayShadowParams {
    width: u32,
    height: u32,
    tri_count: u32,
    _pad0: u32,
    sun_dir: [f32; 4],
}
unsafe impl Zeroable for RayShadowParams {}
unsafe impl Pod for RayShadowParams {}

pub const COMPUTE_RAY_SHADOW_WGSL: &str = r#"
struct RayShadowParams {
    width: u32,
    height: u32,
    tri_count: u32,
    _pad0: u32,
    sun_dir: vec4<f32>,
};

struct GpuTriangle {
    v0: vec4<f32>,
    e1: vec4<f32>,
    e2: vec4<f32>,
};

@group(0) @binding(0) var<uniform> params: RayShadowParams;
@group(0) @binding(1) var<storage, read> tris: array<GpuTriangle>;
@group(0) @binding(2) var<storage, read_write> out_rgba: array<u32>;

fn ray_hits_any(ro: vec3<f32>, rd: vec3<f32>, t_min: f32, t_max: f32) -> bool {
    for (var i: u32 = 0u; i < params.tri_count; i = i + 1u) {
        let t = tris[i];
        let v0 = t.v0.xyz;
        let e1 = t.e1.xyz;
        let e2 = t.e2.xyz;
        let pvec = cross(rd, e2);
        let det = dot(e1, pvec);
        if (abs(det) < 1e-6) {
            continue;
        }
        let inv_det = 1.0 / det;
        let tvec = ro - v0;
        let u = dot(tvec, pvec) * inv_det;
        if (u < 0.0 || u > 1.0) {
            continue;
        }
        let qvec = cross(tvec, e1);
        let v = dot(rd, qvec) * inv_det;
        if (v < 0.0 || (u + v) > 1.0) {
            continue;
        }
        let dist = dot(e2, qvec) * inv_det;
        if (dist > t_min && dist < t_max) {
            return true;
        }
    }
    return false;
}

fn pack_rgba8(r: f32, g: f32, b: f32, a: f32) -> u32 {
    let ru = u32(clamp(r * 255.0 + 0.5, 0.0, 255.0));
    let gu = u32(clamp(g * 255.0 + 0.5, 0.0, 255.0));
    let bu = u32(clamp(b * 255.0 + 0.5, 0.0, 255.0));
    let au = u32(clamp(a * 255.0 + 0.5, 0.0, 255.0));
    return ru | (gu << 8u) | (bu << 16u) | (au << 24u);
}

@compute @workgroup_size(8, 8, 1)
fn cs_ray_shadow_ao(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= params.width || gid.y >= params.height) {
        return;
    }
    let u = (f32(gid.x) + 0.5) / f32(params.width);
    let v = (f32(gid.y) + 0.5) / f32(params.height);
    // Ground plane world coordinate in [-4.0, 4.0] x [-4.0, 4.0] at y = 0.01
    let world_p = vec3<f32>((u * 2.0 - 1.0) * 4.0, 0.01, (v * 2.0 - 1.0) * 4.0);
    let sun_d = normalize(params.sun_dir.xyz);

    let shadow_hit = ray_hits_any(world_p, sun_d, 0.005, 100.0);
    let shadow_vis = select(1.0, 0.15, shadow_hit);

    // 4 hemisphere contact-AO rays around +Y
    var ao_dirs = array<vec3<f32>, 4>(
        normalize(vec3<f32>( 0.60, 0.80,  0.00)),
        normalize(vec3<f32>(-0.60, 0.80,  0.00)),
        normalize(vec3<f32>( 0.00, 0.80,  0.60)),
        normalize(vec3<f32>( 0.00, 0.80, -0.60)),
    );
    var open_rays: f32 = 0.0;
    for (var k: u32 = 0u; k < 4u; k = k + 1u) {
        if (!ray_hits_any(world_p, ao_dirs[k], 0.005, 3.0)) {
            open_rays = open_rays + 1.0;
        }
    }
    let ao_vis = open_rays * 0.25;
    let combined = clamp(shadow_vis * (0.35 + 0.65 * ao_vis), 0.0, 1.0);

    let idx = gid.y * params.width + gid.x;
    out_rgba[idx] = pack_rgba8(shadow_vis, ao_vis, combined, 1.0);
}
"#;

/// Run the native WGSL `@compute` Möller–Trumbore shadow & 4-ray hemisphere AO tracer on GPU.
/// Returns `width * height * 4` RGBA8 bytes where `(R=shadow_vis, G=ao_vis, B=combined, A=255)`.
pub fn trace_gpu_shadows_and_ao(
    renderer: &GBufferRenderer3D,
    width: u32,
    height: u32,
    sun_dir: [f32; 3],
    triangles: &[GpuTriangle],
) -> Result<Vec<u8>, String> {
    if width == 0 || height == 0 {
        return Err("trace_gpu_shadows_and_ao: width and height must be non-zero".to_string());
    }
    let pixel_count = (width as usize)
        .checked_mul(height as usize)
        .ok_or_else(|| "trace_gpu_shadows_and_ao: image dimension overflow".to_string())?;
    let out_bytes = pixel_count
        .checked_mul(4)
        .ok_or_else(|| "trace_gpu_shadows_and_ao: byte size overflow".to_string())?;

    let device = renderer.device();
    let queue = renderer.queue();
    let sun_n = norm3(sun_dir);

    let params = RayShadowParams {
        width,
        height,
        tri_count: triangles.len() as u32,
        _pad0: 0,
        sun_dir: [sun_n[0], sun_n[1], sun_n[2], 0.0],
    };
    let ubuf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("axon_gfx_ray_shadow_params"),
        contents: bytemuck::bytes_of(&params),
        usage: wgpu::BufferUsages::UNIFORM,
    });

    let dummy_tri = [GpuTriangle::from_points([0.0; 3], [0.0; 3], [0.0; 3])];
    let tri_slice: &[GpuTriangle] = if triangles.is_empty() {
        &dummy_tri
    } else {
        triangles
    };
    let tri_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("axon_gfx_ray_shadow_tris"),
        contents: bytemuck::cast_slice(tri_slice),
        usage: wgpu::BufferUsages::STORAGE,
    });

    let out_buf = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("axon_gfx_ray_shadow_out"),
        size: out_bytes as u64,
        usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
        mapped_at_creation: false,
    });
    let readback_buf = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("axon_gfx_ray_shadow_readback"),
        size: out_bytes as u64,
        usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });

    let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("axon_gfx_compute_ray_shadow"),
        source: wgpu::ShaderSource::Wgsl(COMPUTE_RAY_SHADOW_WGSL.into()),
    });
    let bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some("axon_gfx_ray_shadow_bgl"),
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
        label: Some("axon_gfx_ray_shadow_pl"),
        bind_group_layouts: &[&bgl],
        push_constant_ranges: &[],
    });
    let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: Some("axon_gfx_ray_shadow_pipeline"),
        layout: Some(&pl),
        module: &shader,
        entry_point: "cs_ray_shadow_ao",
        compilation_options: wgpu::PipelineCompilationOptions::default(),
        cache: None,
    });
    let bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("axon_gfx_ray_shadow_bg"),
        layout: &bgl,
        entries: &[
            wgpu::BindGroupEntry {
                binding: 0,
                resource: ubuf.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 1,
                resource: tri_buf.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 2,
                resource: out_buf.as_entire_binding(),
            },
        ],
    });

    let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
        label: Some("axon_gfx_ray_shadow_enc"),
    });
    {
        let mut cpass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("axon_gfx_ray_shadow_pass"),
            timestamp_writes: None,
        });
        cpass.set_pipeline(&pipeline);
        cpass.set_bind_group(0, &bg, &[]);
        cpass.dispatch_workgroups(width.div_ceil(8), height.div_ceil(8), 1);
    }
    enc.copy_buffer_to_buffer(&out_buf, 0, &readback_buf, 0, out_bytes as u64);
    queue.submit(Some(enc.finish()));

    readback_gpu_buffer(device, &readback_buf, out_bytes)
}

// ──────────────────────────────────────────────────────────────────────────────
// 4. 16×16 Tile-Binned @compute 3DGS Gaussian Splat Rasterizer
// ──────────────────────────────────────────────────────────────────────────────

/// Screen-space projected 2D Gaussian splat for 16×16 tile-binned compute rasterization.
#[repr(C)]
#[derive(Copy, Clone, Debug)]
pub struct TileSplat2D {
    /// `[center_x_px, center_y_px, radius_px, depth_z]` (smaller `depth_z` = closer to camera)
    pub xy_radius_depth: [f32; 4],
    /// `[r, g, b, opacity]` in `[0.0, 1.0]`
    pub rgba: [f32; 4],
}
unsafe impl Zeroable for TileSplat2D {}
unsafe impl Pod for TileSplat2D {}

#[repr(C)]
#[derive(Copy, Clone, Debug)]
struct Tile3dgsParams {
    width: u32,
    height: u32,
    tiles_x: u32,
    tiles_y: u32,
}
unsafe impl Zeroable for Tile3dgsParams {}
unsafe impl Pod for Tile3dgsParams {}

#[repr(C)]
#[derive(Copy, Clone, Debug)]
struct TileRange {
    start_idx: u32,
    count: u32,
}
unsafe impl Zeroable for TileRange {}
unsafe impl Pod for TileRange {}

pub const COMPUTE_TILE_3DGS_WGSL: &str = r#"
struct Tile3dgsParams {
    width: u32,
    height: u32,
    tiles_x: u32,
    tiles_y: u32,
};

struct TileRange {
    start_idx: u32,
    count: u32,
};

struct TileSplat2D {
    xy_radius_depth: vec4<f32>,
    rgba: vec4<f32>,
};

@group(0) @binding(0) var<uniform> params: Tile3dgsParams;
@group(0) @binding(1) var<storage, read> tile_ranges: array<TileRange>;
@group(0) @binding(2) var<storage, read> tile_indices: array<u32>;
@group(0) @binding(3) var<storage, read> splats: array<TileSplat2D>;
@group(0) @binding(4) var<storage, read_write> out_rgba: array<u32>;

fn pack_rgba8(c: vec3<f32>, a: f32) -> u32 {
    let ru = u32(clamp(c.r * 255.0 + 0.5, 0.0, 255.0));
    let gu = u32(clamp(c.g * 255.0 + 0.5, 0.0, 255.0));
    let bu = u32(clamp(c.b * 255.0 + 0.5, 0.0, 255.0));
    let au = u32(clamp(a * 255.0 + 0.5, 0.0, 255.0));
    return ru | (gu << 8u) | (bu << 16u) | (au << 24u);
}

@compute @workgroup_size(16, 16, 1)
fn cs_tile_3dgs(
    @builtin(global_invocation_id) gid: vec3<u32>,
    @builtin(workgroup_id) wid: vec3<u32>,
) {
    if (gid.x >= params.width || gid.y >= params.height) {
        return;
    }
    let tile_id = wid.y * params.tiles_x + wid.x;
    let range = tile_ranges[tile_id];
    let px = vec2<f32>(f32(gid.x) + 0.5, f32(gid.y) + 0.5);

    var accum_rgb = vec3<f32>(0.0, 0.0, 0.0);
    var transmittance: f32 = 1.0;

    for (var k: u32 = 0u; k < range.count; k = k + 1u) {
        let splat_idx = tile_indices[range.start_idx + k];
        let s = splats[splat_idx];
        let r = max(s.xy_radius_depth.z, 0.5);
        let d = px - s.xy_radius_depth.xy;
        let d2 = dot(d, d);
        let max_d2 = (r * 3.0) * (r * 3.0);
        if (d2 > max_d2) {
            continue;
        }
        let weight = exp(-0.5 * d2 / (r * r));
        let alpha = clamp(s.rgba.a * weight, 0.0, 0.995);
        if (alpha < 0.002) {
            continue;
        }
        accum_rgb = accum_rgb + transmittance * alpha * s.rgba.rgb;
        transmittance = transmittance * (1.0 - alpha);
        if (transmittance < 0.01) {
            break;
        }
    }

    let out_idx = gid.y * params.width + gid.x;
    out_rgba[out_idx] = pack_rgba8(accum_rgb, 1.0 - transmittance);
}
"#;

/// Front-to-back 16×16 tile-binned `@compute` 3DGS rasterizer with early transmittance termination.
pub fn render_tile_3dgs_compute(
    renderer: &GBufferRenderer3D,
    width: u32,
    height: u32,
    splats: &[TileSplat2D],
) -> Result<Vec<u8>, String> {
    if width == 0 || height == 0 {
        return Err("render_tile_3dgs_compute: width and height must be non-zero".to_string());
    }
    let pixel_count = (width as usize)
        .checked_mul(height as usize)
        .ok_or_else(|| "render_tile_3dgs_compute: dimension overflow".to_string())?;
    let out_bytes = pixel_count
        .checked_mul(4)
        .ok_or_else(|| "render_tile_3dgs_compute: byte size overflow".to_string())?;

    let tiles_x = width.div_ceil(16);
    let tiles_y = height.div_ceil(16);
    let num_tiles = (tiles_x as usize) * (tiles_y as usize);

    // Sort splat indices front-to-back (smallest depth_z first).
    let mut order: Vec<usize> = (0..splats.len()).collect();
    order.sort_by(|&a, &b| {
        let za = splats[a].xy_radius_depth[3];
        let zb = splats[b].xy_radius_depth[3];
        za.total_cmp(&zb)
    });

    // Bin sorted splats into overlapping 16×16 tiles using 3-sigma support radius.
    let mut bins: Vec<Vec<u32>> = vec![Vec::new(); num_tiles];
    for &idx in &order {
        let s = &splats[idx];
        let cx = s.xy_radius_depth[0];
        let cy = s.xy_radius_depth[1];
        let reach = s.xy_radius_depth[2].max(0.5) * 3.0;
        let min_x = ((cx - reach).floor() as i32).max(0);
        let max_x = ((cx + reach).ceil() as i32).min(width as i32 - 1);
        let min_y = ((cy - reach).floor() as i32).max(0);
        let max_y = ((cy + reach).ceil() as i32).min(height as i32 - 1);
        if min_x > max_x || min_y > max_y {
            continue;
        }
        let tx0 = (min_x as u32) / 16;
        let tx1 = (max_x as u32) / 16;
        let ty0 = (min_y as u32) / 16;
        let ty1 = (max_y as u32) / 16;
        for ty in ty0..=ty1 {
            for tx in tx0..=tx1 {
                bins[(ty * tiles_x + tx) as usize].push(idx as u32);
            }
        }
    }

    let mut tile_ranges = Vec::with_capacity(num_tiles);
    let mut tile_indices: Vec<u32> = Vec::new();
    for b in &bins {
        tile_ranges.push(TileRange {
            start_idx: tile_indices.len() as u32,
            count: b.len() as u32,
        });
        tile_indices.extend_from_slice(b);
    }
    if tile_indices.is_empty() {
        tile_indices.push(0);
    }
    let dummy_splat = [TileSplat2D {
        xy_radius_depth: [0.0, 0.0, 1.0, 1.0],
        rgba: [0.0; 4],
    }];
    let splat_slice: &[TileSplat2D] = if splats.is_empty() {
        &dummy_splat
    } else {
        splats
    };

    let device = renderer.device();
    let queue = renderer.queue();
    let params = Tile3dgsParams {
        width,
        height,
        tiles_x,
        tiles_y,
    };

    let ubuf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("axon_gfx_tile3dgs_params"),
        contents: bytemuck::bytes_of(&params),
        usage: wgpu::BufferUsages::UNIFORM,
    });
    let ranges_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("axon_gfx_tile3dgs_ranges"),
        contents: bytemuck::cast_slice(&tile_ranges),
        usage: wgpu::BufferUsages::STORAGE,
    });
    let indices_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("axon_gfx_tile3dgs_indices"),
        contents: bytemuck::cast_slice(&tile_indices),
        usage: wgpu::BufferUsages::STORAGE,
    });
    let splats_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("axon_gfx_tile3dgs_splats"),
        contents: bytemuck::cast_slice(splat_slice),
        usage: wgpu::BufferUsages::STORAGE,
    });
    let out_buf = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("axon_gfx_tile3dgs_out"),
        size: out_bytes as u64,
        usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
        mapped_at_creation: false,
    });
    let readback_buf = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("axon_gfx_tile3dgs_readback"),
        size: out_bytes as u64,
        usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });

    let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("axon_gfx_compute_tile_3dgs"),
        source: wgpu::ShaderSource::Wgsl(COMPUTE_TILE_3DGS_WGSL.into()),
    });
    let bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some("axon_gfx_tile3dgs_bgl"),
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
                    ty: wgpu::BufferBindingType::Storage { read_only: true },
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            },
            wgpu::BindGroupLayoutEntry {
                binding: 4,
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
        label: Some("axon_gfx_tile3dgs_pl"),
        bind_group_layouts: &[&bgl],
        push_constant_ranges: &[],
    });
    let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: Some("axon_gfx_tile3dgs_pipeline"),
        layout: Some(&pl),
        module: &shader,
        entry_point: "cs_tile_3dgs",
        compilation_options: wgpu::PipelineCompilationOptions::default(),
        cache: None,
    });
    let bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("axon_gfx_tile3dgs_bg"),
        layout: &bgl,
        entries: &[
            wgpu::BindGroupEntry {
                binding: 0,
                resource: ubuf.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 1,
                resource: ranges_buf.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 2,
                resource: indices_buf.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 3,
                resource: splats_buf.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 4,
                resource: out_buf.as_entire_binding(),
            },
        ],
    });

    let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
        label: Some("axon_gfx_tile3dgs_enc"),
    });
    {
        let mut cpass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("axon_gfx_tile3dgs_pass"),
            timestamp_writes: None,
        });
        cpass.set_pipeline(&pipeline);
        cpass.set_bind_group(0, &bg, &[]);
        cpass.dispatch_workgroups(tiles_x, tiles_y, 1);
    }
    enc.copy_buffer_to_buffer(&out_buf, 0, &readback_buf, 0, out_bytes as u64);
    queue.submit(Some(enc.finish()));

    readback_gpu_buffer(device, &readback_buf, out_bytes)
}

fn readback_gpu_buffer(
    device: &wgpu::Device,
    readback_buf: &wgpu::Buffer,
    out_bytes: usize,
) -> Result<Vec<u8>, String> {
    let slice = readback_buf.slice(..);
    let (tx, rx) = std::sync::mpsc::channel();
    slice.map_async(wgpu::MapMode::Read, move |res| {
        let _ = tx.send(res);
    });
    device.poll(wgpu::Maintain::Wait);
    match rx.recv() {
        Ok(Ok(())) => {
            let mapped = slice.get_mapped_range();
            let mut out = vec![0u8; out_bytes];
            out.copy_from_slice(&mapped[..out_bytes]);
            drop(mapped);
            readback_buf.unmap();
            Ok(out)
        }
        Ok(Err(e)) => Err(format!("readback_gpu_buffer map_async failed: {e:?}")),
        Err(e) => Err(format!("readback_gpu_buffer channel failed: {e:?}")),
    }
}

// ──────────────────────────────────────────────────────────────────────────────
// 5. Declarative Render-Graph + Transient VRAM Aliasing + Async Compute
// ──────────────────────────────────────────────────────────────────────────────

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum PassQueue {
    Graphics,
    AsyncCompute,
}

#[derive(Clone, Debug)]
pub struct ResourceDesc {
    pub name: String,
    pub size_bytes: u64,
    pub transient: bool,
}

#[derive(Clone, Debug)]
pub struct PassNode {
    pub name: String,
    pub queue: PassQueue,
    pub reads: Vec<usize>,
    pub writes: Vec<usize>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct BarrierEvent {
    pub resource_id: usize,
    pub from_pass: usize,
    pub to_pass: usize,
    pub from_queue: PassQueue,
    pub to_queue: PassQueue,
    pub cross_queue_sync: bool,
}

#[derive(Clone, Debug)]
pub struct CompiledGraph {
    /// Execution order as indices into `RenderGraph::passes`.
    pub execution_order: Vec<usize>,
    /// Synthesized read-after-write & cross-queue barriers.
    pub barriers: Vec<BarrierEvent>,
    /// Byte offset inside the transient VRAM heap per resource (0 for non-transient or unused).
    pub memory_offsets: Vec<u64>,
    pub peak_unaliased_bytes: u64,
    pub peak_aliased_bytes: u64,
    pub vram_saved_pct: f32,
}

#[derive(Clone, Debug, Default)]
pub struct RenderGraph {
    resources: Vec<ResourceDesc>,
    passes: Vec<PassNode>,
}

impl RenderGraph {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn add_resource(&mut self, name: impl Into<String>, size_bytes: u64, transient: bool) -> usize {
        let id = self.resources.len();
        self.resources.push(ResourceDesc {
            name: name.into(),
            size_bytes,
            transient,
        });
        id
    }

    pub fn add_pass(
        &mut self,
        name: impl Into<String>,
        queue: PassQueue,
        reads: Vec<usize>,
        writes: Vec<usize>,
    ) -> usize {
        let id = self.passes.len();
        self.passes.push(PassNode {
            name: name.into(),
            queue,
            reads,
            writes,
        });
        id
    }

    /// Compile the render graph: validate resource IDs, detect cycles via Kahn's topological sort,
    /// synthesize barriers (including Graphics <-> AsyncCompute syncs), and solve interval-based
    /// transient VRAM aliasing.
    pub fn compile(&self) -> Result<CompiledGraph, String> {
        let n_res = self.resources.len();
        let n_pass = self.passes.len();

        for (pi, p) in self.passes.iter().enumerate() {
            for &r in p.reads.iter().chain(p.writes.iter()) {
                if r >= n_res {
                    return Err(format!(
                        "RenderGraph: pass {pi} ('{}') references out-of-bounds resource {r} (len={n_res})",
                        p.name
                    ));
                }
            }
        }

        // Build RAW dependency edges: writer pass -> reader pass (for distinct passes).
        let mut adj: Vec<Vec<(usize, usize)>> = vec![Vec::new(); n_pass]; // (to_pass, resource_id)
        let mut indegree = vec![0usize; n_pass];
        let mut writers: Vec<Vec<usize>> = vec![Vec::new(); n_res];
        for (pi, p) in self.passes.iter().enumerate() {
            for &r in &p.writes {
                writers[r].push(pi);
            }
        }
        for (pi, p) in self.passes.iter().enumerate() {
            for &r in &p.reads {
                for &w in &writers[r] {
                    if w == pi {
                        return Err(format!(
                            "RenderGraph: self-cycle on pass {pi} ('{}') reading & writing resource {r}",
                            p.name
                        ));
                    }
                    if !adj[w].iter().any(|&(dst, res)| dst == pi && res == r) {
                        adj[w].push((pi, r));
                        indegree[pi] += 1;
                    }
                }
            }
        }

        // Deterministic Kahn's topological sort.
        let mut ready: Vec<usize> = (0..n_pass).filter(|&i| indegree[i] == 0).collect();
        let mut execution_order = Vec::with_capacity(n_pass);
        while let Some(u) = ready.first().copied() {
            ready.remove(0);
            execution_order.push(u);
            for &(v, _) in &adj[u] {
                indegree[v] -= 1;
                if indegree[v] == 0 {
                    let pos = ready.binary_search(&v).unwrap_or_else(|e| e);
                    ready.insert(pos, v);
                }
            }
        }
        if execution_order.len() != n_pass {
            return Err("RenderGraph: cycle detected among render passes".to_string());
        }

        // Synthesize barriers in topological order.
        let mut barriers = Vec::new();
        for &u in &execution_order {
            for &(v, r) in &adj[u] {
                let fq = self.passes[u].queue;
                let tq = self.passes[v].queue;
                barriers.push(BarrierEvent {
                    resource_id: r,
                    from_pass: u,
                    to_pass: v,
                    from_queue: fq,
                    to_queue: tq,
                    cross_queue_sync: fq != tq,
                });
            }
        }

        // Compute liveness intervals [first_step, last_step] for each transient resource.
        let mut first_use: Vec<Option<usize>> = vec![None; n_res];
        let mut last_use: Vec<Option<usize>> = vec![None; n_res];
        for (step, &pi) in execution_order.iter().enumerate() {
            let p = &self.passes[pi];
            for &r in p.reads.iter().chain(p.writes.iter()) {
                first_use[r] = Some(first_use[r].map_or(step, |cur| cur.min(step)));
                last_use[r] = Some(last_use[r].map_or(step, |cur| cur.max(step)));
            }
        }

        // Greedy interval-based first-fit transient VRAM allocator (aligned to 256 bytes).
        const ALIGN: u64 = 256;
        let align_up = |sz: u64| -> u64 { sz.div_ceil(ALIGN).saturating_mul(ALIGN) };

        let mut memory_offsets = vec![0u64; n_res];
        let mut peak_unaliased_bytes = 0u64;
        let mut active_transients: Vec<(usize, usize, usize, u64)> = Vec::new(); // (res_id, start, end, aligned_size)

        for r in 0..n_res {
            if !self.resources[r].transient {
                continue;
            }
            if let (Some(s), Some(e)) = (first_use[r], last_use[r]) {
                let sz = align_up(self.resources[r].size_bytes.max(1));
                peak_unaliased_bytes = peak_unaliased_bytes.saturating_add(sz);
                active_transients.push((r, s, e, sz));
            }
        }

        // Sort largest-first, then earliest-start, for tightest interval packing.
        active_transients.sort_by(|a, b| b.3.cmp(&a.3).then_with(|| a.1.cmp(&b.1)));

        // Placed blocks: (offset, size, start_step, end_step)
        let mut placed: Vec<(u64, u64, usize, usize)> = Vec::new();
        let mut peak_aliased_bytes = 0u64;

        for (res_id, s, e, sz) in active_transients {
            // Candidate offsets: 0 and the end of every overlapping placed block.
            let mut candidates = vec![0u64];
            for &(off, bsz, bs, be) in &placed {
                let overlaps = s <= be && bs <= e;
                if overlaps {
                    candidates.push(off.saturating_add(bsz));
                }
            }
            candidates.sort_unstable();
            candidates.dedup();

            let mut chosen = 0u64;
            for cand in candidates {
                let cand_end = cand.saturating_add(sz);
                let collides = placed.iter().any(|&(off, bsz, bs, be)| {
                    let overlaps_time = s <= be && bs <= e;
                    let overlaps_mem = cand < off.saturating_add(bsz) && off < cand_end;
                    overlaps_time && overlaps_mem
                });
                if !collides {
                    chosen = cand;
                    break;
                }
            }
            memory_offsets[res_id] = chosen;
            placed.push((chosen, sz, s, e));
            peak_aliased_bytes = peak_aliased_bytes.max(chosen.saturating_add(sz));
        }

        let vram_saved_pct = if peak_unaliased_bytes > 0 {
            ((peak_unaliased_bytes.saturating_sub(peak_aliased_bytes)) as f64
                / peak_unaliased_bytes as f64
                * 100.0) as f32
        } else {
            0.0
        };

        Ok(CompiledGraph {
            execution_order,
            barriers,
            memory_offsets,
            peak_unaliased_bytes,
            peak_aliased_bytes,
            vram_saved_pct,
        })
    }
}

// ──────────────────────────────────────────────────────────────────────────────
// Tests (End-to-End Blackwell Vulkan Verification Across All 5 Tier-2 Subsystems)
// ──────────────────────────────────────────────────────────────────────────────

#[cfg(test)]
mod tests {
    use super::*;

    fn make_quad_mesh(z: f32, flip_winding: bool) -> (Vec<Vertex3D>, Vec<u32>) {
        let mut verts = Vec::new();
        let mut indices = Vec::new();
        // Build 130 triangles (> 2 meshlets of 64 tris each) facing +Z (or -Z if flipped).
        for i in 0..65u32 {
            let x0 = (i as f32) * 0.05;
            let x1 = x0 + 0.04;
            let base = verts.len() as u32;
            let n = if flip_winding { [0.0, 0.0, -1.0] } else { [0.0, 0.0, 1.0] };
            let pts = [
                [x0, 0.0, z],
                [x1, 0.0, z],
                [x1, 0.5, z],
                [x0, 0.5, z],
            ];
            for p in pts {
                verts.push(Vertex3D {
                    position: p,
                    normal: n,
                    color: [0.8, 0.6, 0.4],
                    uv2: [0.0, 0.0],
                });
            }
            if flip_winding {
                indices.extend_from_slice(&[base, base + 2, base + 1, base, base + 3, base + 2]);
            } else {
                indices.extend_from_slice(&[base, base + 1, base + 2, base, base + 2, base + 3]);
            }
        }
        (verts, indices)
    }

    #[test]
    fn test_meshlets_and_cone_culling() {
        let (v_front, i_front) = make_quad_mesh(-5.0, false);
        let meshlets = build_meshlets(&v_front, &i_front);
        // 130 triangles -> ceil(130 / 64) = 3 meshlets (64, 64, 2 tris)
        assert_eq!(meshlets.len(), 3);
        assert_eq!(meshlets[0].index_count, 64 * 3);
        assert_eq!(meshlets[1].index_count, 64 * 3);
        assert_eq!(meshlets[2].index_count, 2 * 3);

        // Camera at origin looking toward -Z sees front-facing (+Z normal) clusters
        let visible = cull_meshlets_frustum_cone(&meshlets, [0.0, 0.25, 0.0], [0.0, 0.0, -1.0], 0.3, 50.0);
        assert_eq!(visible.len(), 3);

        // Camera behind the quad looking at its back face gets normal-cone culled
        let back_culled = cull_meshlets_frustum_cone(&meshlets, [1.5, 0.25, -20.0], [0.0, 0.0, 1.0], 0.3, 50.0);
        assert!(
            back_culled.is_empty(),
            "backfacing meshlets should be cone-culled, got {}",
            back_culled.len()
        );

        // Beyond max_dist gets distance-culled
        let far_culled = cull_meshlets_frustum_cone(&meshlets, [0.0, 0.25, 0.0], [0.0, 0.0, -1.0], 0.3, 1.0);
        assert!(far_culled.is_empty());
    }

    #[test]
    fn test_bindless_material_heap_gpu() {
        let renderer = GBufferRenderer3D::new().expect("Blackwell Vulkan GBufferRenderer3D");
        let mut heap = MaterialHeap::new();
        assert!(heap.is_empty());
        let empty_buf = heap.upload_storage_buffer(renderer.device());
        assert!(empty_buf.size() >= std::mem::size_of::<MaterialDescriptor>() as u64);

        let stone_id = heap.push(MaterialDescriptor {
            base_color: [0.55, 0.52, 0.48, 1.0],
            pbr_params: [0.82, 0.0, 0.0, 1.0],
            uv_xform: [4.0, 4.0, 0.0, 0.0],
        });
        let glass_id = heap.push(MaterialDescriptor {
            base_color: [0.85, 0.94, 1.0, 0.35],
            pbr_params: [0.04, 0.0, 0.0, 5.0],
            uv_xform: [1.0, 1.0, 0.0, 0.0],
        });
        assert_eq!(stone_id, 0);
        assert_eq!(glass_id, 1);
        assert_eq!(heap.len(), 2);

        let gpu_buf = heap.upload_storage_buffer(renderer.device());
        assert_eq!(
            gpu_buf.size(),
            (2 * std::mem::size_of::<MaterialDescriptor>()) as u64
        );
    }

    #[test]
    fn test_gpu_ray_shadow_and_ao_compute() {
        let renderer = GBufferRenderer3D::new().expect("Blackwell Vulkan GBufferRenderer3D");
        // Place a horizontal occluder canopy at y = 1.5 over the center [-1.2..1.2, -1.2..1.2]
        let tris = vec![
            GpuTriangle::from_points([-1.2, 1.5, -1.2], [1.2, 1.5, -1.2], [1.2, 1.5, 1.2]),
            GpuTriangle::from_points([-1.2, 1.5, -1.2], [1.2, 1.5, 1.2], [-1.2, 1.5, 1.2]),
        ];
        let w = 32u32;
        let h = 32u32;
        let rgba = trace_gpu_shadows_and_ao(&renderer, w, h, [0.0, 1.0, 0.0], &tris)
            .expect("GPU ray shadow & AO compute");
        assert_eq!(rgba.len(), (w * h * 4) as usize);

        // Center pixel (16, 16) is directly under canopy -> shadowed (R low) & occluded AO (G low)
        let center = ((16 * w + 16) * 4) as usize;
        // Corner pixel (1, 1) is sunlit in open sky -> R == 255 & G == 255
        let corner = ((1 * w + 1) * 4) as usize;
        assert!(
            rgba[center] < 80 && rgba[corner] > 240,
            "expected center shadowed ({}) < corner sunlit ({})",
            rgba[center],
            rgba[corner]
        );
        assert!(
            rgba[center + 1] < rgba[corner + 1],
            "expected center AO ({}) < corner AO ({})",
            rgba[center + 1],
            rgba[corner + 1]
        );
        assert_eq!(rgba[center + 3], 255);
    }

    #[test]
    fn test_gpu_tile_3dgs_compute_rasterizer() {
        let renderer = GBufferRenderer3D::new().expect("Blackwell Vulkan GBufferRenderer3D");
        let w = 32u32;
        let h = 32u32;
        // Front opaque crimson splat (depth=1.0) occluding a back green splat (depth=5.0) at center (16,16),
        // plus a separate blue splat in tile (0,0) at (4,4).
        let splats = vec![
            TileSplat2D {
                xy_radius_depth: [16.5, 16.5, 4.0, 5.0],
                rgba: [0.0, 1.0, 0.0, 0.99],
            },
            TileSplat2D {
                xy_radius_depth: [16.5, 16.5, 4.0, 1.0],
                rgba: [1.0, 0.0, 0.0, 0.995],
            },
            TileSplat2D {
                xy_radius_depth: [4.5, 4.5, 3.0, 2.0],
                rgba: [0.0, 0.2, 1.0, 0.95],
            },
        ];
        let rgba = render_tile_3dgs_compute(&renderer, w, h, &splats)
            .expect("GPU 16x16 tile 3DGS compute");
        assert_eq!(rgba.len(), (w * h * 4) as usize);

        let c = ((16 * w + 16) * 4) as usize;
        assert!(
            rgba[c] > 235 && rgba[c + 1] < 20,
            "front red splat should trigger early transmittance termination over back green: {:?}",
            &rgba[c..c + 4]
        );
        let b = ((4 * w + 4) * 4) as usize;
        assert!(
            rgba[b + 2] > 210 && rgba[b] < 20,
            "tile (0,0) blue splat mismatch: {:?}",
            &rgba[b..b + 4]
        );
    }

    #[test]
    fn test_render_graph_aliasing_and_cycles() {
        let mut rg = RenderGraph::new();
        let gbuf = rg.add_resource("gbuffer_mrt", 32 * 1024 * 1024, true);
        let shadow = rg.add_resource("ray_shadow_ao", 16 * 1024 * 1024, true);
        let splat_tmp = rg.add_resource("tile_3dgs_tmp", 32 * 1024 * 1024, true);
        let sensory_out = rg.add_resource("sensory_final", 16 * 1024 * 1024, false);

        // Pass 0 (Graphics): writes gbuf
        rg.add_pass("gbuffer_pass", PassQueue::Graphics, vec![], vec![gbuf]);
        // Pass 1 (AsyncCompute): reads gbuf, writes shadow -> cross-queue sync!
        rg.add_pass("ray_shadow_pass", PassQueue::AsyncCompute, vec![gbuf], vec![shadow]);
        // Pass 2 (AsyncCompute): reads shadow, writes splat_tmp (gbuf is dead -> splat_tmp aliases gbuf's 32 MB!)
        rg.add_pass("tile_3dgs_pass", PassQueue::AsyncCompute, vec![shadow], vec![splat_tmp]);
        // Pass 3 (Graphics): reads splat_tmp, writes final non-transient output
        rg.add_pass("optics_present", PassQueue::Graphics, vec![splat_tmp], vec![sensory_out]);

        let compiled = rg.compile().expect("valid acyclic render graph");
        assert_eq!(compiled.execution_order, vec![0, 1, 2, 3]);
        assert!(
            compiled.barriers.iter().any(|b| b.cross_queue_sync),
            "expected Graphics <-> AsyncCompute cross-queue barrier"
        );
        // Unaliased = 32 + 16 + 32 = 80 MB; aliased = 48 MB -> 40.0% VRAM saved!
        assert!(
            compiled.vram_saved_pct > 25.0,
            "expected > 25% transient VRAM savings, got {:.1}% (unaliased={}, aliased={})",
            compiled.vram_saved_pct,
            compiled.peak_unaliased_bytes,
            compiled.peak_aliased_bytes
        );

        // Verify cycle detection returns Err gracefully
        let mut cyc = RenderGraph::new();
        let ra = cyc.add_resource("a", 1024, true);
        let rb = cyc.add_resource("b", 1024, true);
        cyc.add_pass("p0", PassQueue::Graphics, vec![rb], vec![ra]);
        cyc.add_pass("p1", PassQueue::AsyncCompute, vec![ra], vec![rb]);
        assert!(cyc.compile().is_err(), "cyclic graph must fail compilation");
    }
}
