//! Spec 3 Phase 2: Axon-GFX-Metal Native `wgpu 22` 3D PBR + Multi-Target G-Buffer Renderer.
//!
//! Renders indexed 3D triangle meshes (`Vertex3D`: position, normal, color, uv2) headlessly
//! into three synchronized offscreen GPU targets in a single render pass:
//!   - Attachment 0 (`albedo_lit`): Dual-basis Day/Night GI lit PBR color (`Rgba8Unorm`)
//!   - Attachment 1 (`world_normal`): Encoded world-space normals (`n * 0.5 + 0.5`, `Rgba8Unorm`)
//!   - Attachment 2 (`linear_depth`): Normalized view-space depth & velocity hint (`Rgba8Unorm`)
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
// SAFETY: repr(C) packed float arrays with zero padding bytes.
unsafe impl Zeroable for Vertex3D {}
unsafe impl Pod for Vertex3D {}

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

pub struct GBufferFrame {
    pub width: u32,
    pub height: u32,
    pub albedo_rgba: Vec<u8>,
    pub normal_rgba: Vec<u8>,
    pub depth_motion_rgba: Vec<u8>,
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
    return out;
}
"#;

pub struct GBufferRenderer3D {
    device: wgpu::Device,
    queue: wgpu::Queue,
    pipeline: wgpu::RenderPipeline,
    bgl: wgpu::BindGroupLayout,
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

        let (device, queue) = pollster::block_on(adapter.request_device(
            &wgpu::DeviceDescriptor {
                label: Some("axon-gfx-gbuffer3d"),
                required_features: wgpu::Features::empty(),
                required_limits: wgpu::Limits::downlevel_defaults(),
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
                targets: &[target.clone(), target.clone(), target],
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

        Ok(Self { device, queue, pipeline, bgl })
    }

    pub fn render_mesh(
        &self,
        width: u32,
        height: u32,
        vertices: &[Vertex3D],
        indices: &[u32],
        uniforms: &FrameUniforms,
    ) -> Result<GBufferFrame, String> {
        if width == 0 || height == 0 || vertices.is_empty() || indices.is_empty() {
            return Err("invalid render_mesh dimensions or empty geometry".into());
        }

        let make_color_tex = |label: &str| {
            self.device.create_texture(&wgpu::TextureDescriptor {
                label: Some(label),
                size: wgpu::Extent3d { width, height, depth_or_array_layers: 1 },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: wgpu::TextureFormat::Rgba8Unorm,
                usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
                view_formats: &[],
            })
        };
        let tex_alb = make_color_tex("gbuf_albedo");
        let tex_nrm = make_color_tex("gbuf_normal");
        let tex_dep = make_color_tex("gbuf_depth_motion");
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
                ],
                depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                    view: &v_z,
                    depth_ops: Some(wgpu::Operations { load: wgpu::LoadOp::Clear(1.0), store: wgpu::StoreOp::Store }),
                    stencil_ops: None,
                }),
                timestamp_writes: None,
                occlusion_query_set: None,
            });
            rp.set_pipeline(&self.pipeline);
            rp.set_bind_group(0, &bg, &[]);
            rp.set_vertex_buffer(0, vbuf.slice(..));
            rp.set_index_buffer(ibuf.slice(..), wgpu::IndexFormat::Uint32);
            rp.draw_indexed(0..indices.len() as u32, 0, 0..1);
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

        for (tex, rb) in [(&tex_alb, &rb_alb), (&tex_nrm, &rb_nrm), (&tex_dep, &rb_dep)] {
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
        })
    }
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
    }
}
