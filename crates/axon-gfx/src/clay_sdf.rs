//! Phase C4: Pure-Native Rust Clay SDF Compiler + Surface Nets Mesher for CereBuild / AxonGFX.
//!
//! Zero Node.js runtime and zero external Cargo dependencies: lowers `ClaySdfNode`
//! (`Sphere`, `Ellipsoid`, `Capsule`, `RoundBox`, `Torus`, `Union`, `Blend`, `Carve`,
//! `Intersect`, `Translate`, `Scale`, `Squash`, `Handmade`) directly into outward-wound
//! Surface Nets meshes with Newton isosurface projection, 4-tap tetrahedral analytic
//! normals + procedural fingerprint-whorl normal perturbation (`sin(whorl * freq)`),
//! 5-tap directional SDF ambient occlusion, and full CereBuild `CompiledAsset` packaging
//! (`Meshlet64`, `LodChain`, `CollisionHull`, `NavMesh`, `CBG2`).

use crate::cerebuild::{
    bake_walkable_navmesh, build_collision_hull, generate_lod_chain, CompiledAsset,
    SemanticWeatherMask, TrimRegion,
};
use crate::gbuffer3d::Vertex3D;
use crate::tier2::{build_meshlets, MaterialDescriptor, MaterialHeap};

#[derive(Clone, Debug)]
pub enum ClaySdfNode {
    Sphere { center: [f32; 3], radius: f32 },
    Ellipsoid { center: [f32; 3], radii: [f32; 3] },
    Capsule { a: [f32; 3], b: [f32; 3], ra: f32, rb: f32 },
    RoundBox { center: [f32; 3], half_extents: [f32; 3], radius: f32 },
    Torus { center: [f32; 3], major_r: f32, minor_r: f32 },
    Union(Vec<ClaySdfNode>),
    Blend { k: f32, children: Vec<ClaySdfNode> },
    Carve { k: f32, a: Box<ClaySdfNode>, b: Box<ClaySdfNode> },
    Intersect { a: Box<ClaySdfNode>, b: Box<ClaySdfNode> },
    Translate { offset: [f32; 3], child: Box<ClaySdfNode> },
    Scale { factor: f32, child: Box<ClaySdfNode> },
    Squash { amount: f32, y0: f32, child: Box<ClaySdfNode> },
    Handmade { amp: f32, freq: f32, seed: u32, child: Box<ClaySdfNode> },
}

#[inline]
fn sub(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

#[inline]
fn dot(a: [f32; 3], b: [f32; 3]) -> f32 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

#[inline]
fn cross(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

#[inline]
fn len(a: [f32; 3]) -> f32 {
    dot(a, a).sqrt()
}

#[inline]
fn smin_poly(a: f32, b: f32, k: f32) -> f32 {
    if k <= 1e-5 {
        return a.min(b);
    }
    let h = (k - (a - b).abs()).max(0.0) / k;
    a.min(b) - h * h * k * 0.25
}

#[inline]
fn hash3(ix: i32, iy: i32, iz: i32, seed: u32) -> f32 {
    let mut h = (ix as u32).wrapping_mul(374_761_393)
        ^ (iy as u32).wrapping_mul(668_265_263)
        ^ (iz as u32).wrapping_mul(1_274_126_177)
        ^ seed.wrapping_mul(974_634_211);
    h ^= h >> 13;
    h = h.wrapping_mul(1_274_126_177);
    h ^= h >> 16;
    (h & 0xFFFF) as f32 / 65535.0
}

fn value_noise(p: [f32; 3], seed: u32) -> f32 {
    let x0 = p[0].floor() as i32;
    let y0 = p[1].floor() as i32;
    let z0 = p[2].floor() as i32;
    let fx = p[0] - x0 as f32;
    let fy = p[1] - y0 as f32;
    let fz = p[2] - z0 as f32;
    let sx = fx * fx * (3.0 - 2.0 * fx);
    let sy = fy * fy * (3.0 - 2.0 * fy);
    let sz = fz * fz * (3.0 - 2.0 * fz);
    let mut acc = 0.0f32;
    for (dx, dy, dz, wx, wy, wz) in [
        (0, 0, 0, 1.0 - sx, 1.0 - sy, 1.0 - sz),
        (1, 0, 0, sx, 1.0 - sy, 1.0 - sz),
        (0, 1, 0, 1.0 - sx, sy, 1.0 - sz),
        (0, 0, 1, 1.0 - sx, 1.0 - sy, sz),
        (1, 1, 0, sx, sy, 1.0 - sz),
        (1, 0, 1, sx, 1.0 - sy, sz),
        (0, 1, 1, 1.0 - sx, sy, sz),
        (1, 1, 1, sx, sy, sz),
    ] {
        acc += hash3(x0 + dx, y0 + dy, z0 + dz, seed) * wx * wy * wz;
    }
    acc
}

impl ClaySdfNode {
    pub fn eval(&self, p: [f32; 3]) -> f32 {
        match self {
            ClaySdfNode::Sphere { center, radius } => len(sub(p, *center)) - *radius,
            ClaySdfNode::Ellipsoid { center, radii } => {
                let rx = radii[0].abs().max(1e-5);
                let ry = radii[1].abs().max(1e-5);
                let rz = radii[2].abs().max(1e-5);
                let q = [(p[0] - center[0]) / rx, (p[1] - center[1]) / ry, (p[2] - center[2]) / rz];
                let k0 = len(q);
                if k0 <= 1e-6 {
                    return -rx.min(ry).min(rz);
                }
                let q2 = [q[0] / rx, q[1] / ry, q[2] / rz];
                let k1 = len(q2).max(1e-6);
                k0 * (k0 - 1.0) / k1
            }
            ClaySdfNode::Capsule { a, b, ra, rb } => {
                let pa = sub(p, *a);
                let ba = sub(*b, *a);
                let h = (dot(pa, ba) / dot(ba, ba).max(1e-12)).clamp(0.0, 1.0);
                let q = sub(pa, [ba[0] * h, ba[1] * h, ba[2] * h]);
                let r = ra + (rb - ra) * h;
                len(q) - r
            }
            ClaySdfNode::RoundBox { center, half_extents, radius } => {
                let q = [
                    (p[0] - center[0]).abs() - half_extents[0],
                    (p[1] - center[1]).abs() - half_extents[1],
                    (p[2] - center[2]).abs() - half_extents[2],
                ];
                let outside = len([q[0].max(0.0), q[1].max(0.0), q[2].max(0.0)]);
                let inside = q[0].max(q[1]).max(q[2]).min(0.0);
                outside + inside - *radius
            }
            ClaySdfNode::Torus { center, major_r, minor_r } => {
                let q = sub(p, *center);
                (q[0].hypot(q[2]) - *major_r).hypot(q[1]) - *minor_r
            }
            ClaySdfNode::Union(children) => {
                children.iter().map(|c| c.eval(p)).fold(f32::INFINITY, f32::min)
            }
            ClaySdfNode::Blend { k, children } => {
                let mut iter = children.iter();
                let Some(first) = iter.next() else {
                    return f32::INFINITY;
                };
                let mut acc = first.eval(p);
                for c in iter {
                    acc = smin_poly(acc, c.eval(p), *k);
                }
                acc
            }
            ClaySdfNode::Carve { k, a, b } => -smin_poly(-a.eval(p), b.eval(p), *k),
            ClaySdfNode::Intersect { a, b } => a.eval(p).max(b.eval(p)),
            ClaySdfNode::Translate { offset, child } => child.eval(sub(p, *offset)),
            ClaySdfNode::Scale { factor, child } => {
                let f = factor.abs().max(1e-5);
                child.eval([p[0] / f, p[1] / f, p[2] / f]) * f
            }
            ClaySdfNode::Squash { amount, y0, child } => {
                let sy = (1.0 + *amount).clamp(0.55, 1.65);
                let sxz = 1.0 / sy.sqrt();
                let q = [p[0] / sxz, y0 + (p[1] - y0) / sy, p[2] / sxz];
                child.eval(q) * sxz.min(sy)
            }
            ClaySdfNode::Handmade { amp, freq, seed, child } => {
                let n = value_noise([p[0] * freq, p[1] * freq, p[2] * freq], *seed) - 0.5;
                child.eval(p) + *amp * 2.0 * n
            }
        }
    }

    /// 4-tap tetrahedral analytic SDF normal without fingerprint perturbation.
    pub fn grad_normal(&self, p: [f32; 3], eps: f32) -> [f32; 3] {
        let e = if eps <= 0.0 { 1e-4 } else { eps };
        let k0 = [1.0f32, -1.0, -1.0];
        let k1 = [-1.0f32, -1.0, 1.0];
        let k2 = [-1.0f32, 1.0, -1.0];
        let k3 = [1.0f32, 1.0, 1.0];
        let d0 = self.eval([p[0] + k0[0] * e, p[1] + k0[1] * e, p[2] + k0[2] * e]);
        let d1 = self.eval([p[0] + k1[0] * e, p[1] + k1[1] * e, p[2] + k1[2] * e]);
        let d2 = self.eval([p[0] + k2[0] * e, p[1] + k2[1] * e, p[2] + k2[2] * e]);
        let d3 = self.eval([p[0] + k3[0] * e, p[1] + k3[1] * e, p[2] + k3[2] * e]);
        let g = [
            k0[0] * d0 + k1[0] * d1 + k2[0] * d2 + k3[0] * d3,
            k0[1] * d0 + k1[1] * d1 + k2[1] * d2 + k3[1] * d3,
            k0[2] * d0 + k1[2] * d1 + k2[2] * d2 + k3[2] * d3,
        ];
        let l = len(g);
        if l <= 1e-8 {
            [0.0, 1.0, 0.0]
        } else {
            [g[0] / l, g[1] / l, g[2] / l]
        }
    }

    /// 4-tap tetrahedral normal with subtle procedural plasticine fingerprint-whorl perturbation.
    pub fn normal_with_fingerprint(&self, p: [f32; 3], eps: f32, whorl_freq: f32) -> [f32; 3] {
        let mut n = self.grad_normal(p, eps);
        if whorl_freq.abs() > 1e-5 {
            let r_xz = (p[0] * 1.7 + 0.13).hypot(p[2] * 1.7 - 0.09);
            let whorl = r_xz + 0.35 * p[1];
            let pert = (whorl * whorl_freq).sin() * 0.04;
            let axis = if n[0].abs() < n[1].abs() && n[0].abs() < n[2].abs() {
                [1.0, 0.0, 0.0]
            } else if n[1].abs() < n[2].abs() {
                [0.0, 1.0, 0.0]
            } else {
                [0.0, 0.0, 1.0]
            };
            let proj = dot(axis, n);
            let tang = sub(axis, [n[0] * proj, n[1] * proj, n[2] * proj]);
            let tl = len(tang);
            if tl > 1e-6 {
                let t_unit = [tang[0] / tl, tang[1] / tl, tang[2] / tl];
                n = [
                    n[0] + t_unit[0] * pert,
                    n[1] + t_unit[1] * pert,
                    n[2] + t_unit[2] * pert,
                ];
                let nl = len(n);
                if nl > 1e-8 {
                    n = [n[0] / nl, n[1] / nl, n[2] / nl];
                }
            }
        }
        n
    }

    /// 5-tap directional SDF ambient occlusion in `[0, 1]`.
    pub fn ambient_occlusion(&self, p: [f32; 3], n: [f32; 3], reach: f32) -> f32 {
        if reach <= 0.0 {
            return 1.0;
        }
        let mut occ = 0.0f32;
        for i in 1..=5 {
            let t = reach * (i as f32 / 5.0);
            let d = self.eval([p[0] + n[0] * t, p[1] + n[1] * t, p[2] + n[2] * t]);
            occ += ((t - d) / t).clamp(0.0, 1.0) * (1.0 - i as f32 / 6.0);
        }
        (1.0 - occ * 0.55).clamp(0.25, 1.0)
    }
}

#[derive(Clone, Debug)]
pub struct ClaySdfSpec {
    pub root: ClaySdfNode,
    pub bounds_min: [f32; 3],
    pub bounds_max: [f32; 3],
    pub cell_size: f32,
    pub base_color: [f32; 3],
    pub fingerprint_whorl_freq: f32,
}

/// Pure-Rust Surface Nets isosurface mesher with Newton surface projection and guaranteed outward winding.
pub fn compile_clay_sdf_to_mesh(spec: &ClaySdfSpec) -> (Vec<Vertex3D>, Vec<u32>) {
    let cs = if spec.cell_size <= 1e-4 { 0.12 } else { spec.cell_size };
    let nx = (((spec.bounds_max[0] - spec.bounds_min[0]) / cs).ceil() as usize).clamp(2, 96);
    let ny = (((spec.bounds_max[1] - spec.bounds_min[1]) / cs).ceil() as usize).clamp(2, 96);
    let nz = (((spec.bounds_max[2] - spec.bounds_min[2]) / cs).ceil() as usize).clamp(2, 96);

    let gidx = |i: usize, j: usize, k: usize| (i * (ny + 1) + j) * (nz + 1) + k;
    let cidx = |i: usize, j: usize, k: usize| (i * ny + j) * nz + k;

    let mut field = vec![0.0f32; (nx + 1) * (ny + 1) * (nz + 1)];
    for i in 0..=nx {
        let x = spec.bounds_min[0] + i as f32 * cs;
        for j in 0..=ny {
            let y = spec.bounds_min[1] + j as f32 * cs;
            for k in 0..=nz {
                let z = spec.bounds_min[2] + k as f32 * cs;
                field[gidx(i, j, k)] = spec.root.eval([x, y, z]);
            }
        }
    }

    const CORNERS: [(usize, usize, usize); 8] = [
        (0, 0, 0),
        (1, 0, 0),
        (0, 1, 0),
        (1, 1, 0),
        (0, 0, 1),
        (1, 0, 1),
        (0, 1, 1),
        (1, 1, 1),
    ];
    const EDGES: [(usize, usize); 12] = [
        (0, 1),
        (0, 2),
        (0, 4),
        (1, 3),
        (1, 5),
        (2, 3),
        (2, 6),
        (3, 7),
        (4, 5),
        (4, 6),
        (5, 7),
        (6, 7),
    ];

    let mut dual: Vec<Option<u32>> = vec![None; nx * ny * nz];
    let mut verts: Vec<Vertex3D> = Vec::new();
    let eps = (cs * 0.25).max(1e-4);

    for ci in 0..nx {
        for cj in 0..ny {
            for ck in 0..nz {
                let mut sum = [0.0f32; 3];
                let mut cnt = 0u32;
                for &(a, b) in &EDGES {
                    let ca = CORNERS[a];
                    let cb = CORNERS[b];
                    let da = field[gidx(ci + ca.0, cj + ca.1, ck + ca.2)];
                    let db = field[gidx(ci + cb.0, cj + cb.1, ck + cb.2)];
                    if (da < 0.0) != (db < 0.0) {
                        let denom = da - db;
                        let t = if denom.abs() > 1e-8 { (da / denom).clamp(0.0, 1.0) } else { 0.5 };
                        let pa = [
                            spec.bounds_min[0] + (ci + ca.0) as f32 * cs,
                            spec.bounds_min[1] + (cj + ca.1) as f32 * cs,
                            spec.bounds_min[2] + (ck + ca.2) as f32 * cs,
                        ];
                        let pb = [
                            spec.bounds_min[0] + (ci + cb.0) as f32 * cs,
                            spec.bounds_min[1] + (cj + cb.1) as f32 * cs,
                            spec.bounds_min[2] + (ck + cb.2) as f32 * cs,
                        ];
                        sum[0] += pa[0] + (pb[0] - pa[0]) * t;
                        sum[1] += pa[1] + (pb[1] - pa[1]) * t;
                        sum[2] += pa[2] + (pb[2] - pa[2]) * t;
                        cnt += 1;
                    }
                }
                if cnt > 0 {
                    let inv = 1.0 / cnt as f32;
                    let mut pos = [sum[0] * inv, sum[1] * inv, sum[2] * inv];
                    // 1-step Newton projection onto exact SDF = 0 isosurface (clamped to cell radius)
                    let g_nrm = spec.root.grad_normal(pos, eps);
                    let d_cur = spec.root.eval(pos).clamp(-cs * 0.45, cs * 0.45);
                    pos = [
                        pos[0] - g_nrm[0] * d_cur,
                        pos[1] - g_nrm[1] * d_cur,
                        pos[2] - g_nrm[2] * d_cur,
                    ];
                    let n = spec
                        .root
                        .normal_with_fingerprint(pos, eps, spec.fingerprint_whorl_freq);
                    let ao = spec.root.ambient_occlusion(pos, n, cs * 3.0);
                    let shade = 0.58 + 0.42 * ao;
                    dual[cidx(ci, cj, ck)] = Some(verts.len() as u32);
                    verts.push(Vertex3D {
                        position: pos,
                        normal: n,
                        color: [
                            (spec.base_color[0] * shade).clamp(0.0, 1.0),
                            (spec.base_color[1] * shade).clamp(0.0, 1.0),
                            (spec.base_color[2] * shade).clamp(0.0, 1.0),
                        ],
                        // Map untextured procedural clay cleanly into white atlas tile 0
                        uv2: [0.125, 0.125],
                    });
                }
            }
        }
    }

    let mut indices: Vec<u32> = Vec::new();
    let emit_quad_oriented = |indices: &mut Vec<u32>, verts: &[Vertex3D], q: [u32; 4], outward_hint: [f32; 3]| {
        let p0 = verts[q[0] as usize].position;
        let p1 = verts[q[1] as usize].position;
        let p2 = verts[q[2] as usize].position;
        let fnrm = cross(sub(p1, p0), sub(p2, p0));
        if dot(fnrm, outward_hint) >= 0.0 {
            indices.extend_from_slice(&[q[0], q[1], q[2], q[0], q[2], q[3]]);
        } else {
            indices.extend_from_slice(&[q[0], q[2], q[1], q[0], q[3], q[2]]);
        }
    };

    // X-axis crossing edges: shared by 4 cells (i, j-1..j, k-1..k)
    for i in 0..nx {
        for j in 1..ny {
            for k in 1..nz {
                let d0 = field[gidx(i, j, k)];
                let d1 = field[gidx(i + 1, j, k)];
                if (d0 < 0.0) != (d1 < 0.0) {
                    if let (Some(v0), Some(v1), Some(v2), Some(v3)) = (
                        dual[cidx(i, j - 1, k - 1)],
                        dual[cidx(i, j, k - 1)],
                        dual[cidx(i, j, k)],
                        dual[cidx(i, j - 1, k)],
                    ) {
                        let hint = if d0 < 0.0 { [1.0, 0.0, 0.0] } else { [-1.0, 0.0, 0.0] };
                        emit_quad_oriented(&mut indices, &verts, [v0, v1, v2, v3], hint);
                    }
                }
            }
        }
    }

    // Y-axis crossing edges: shared by 4 cells (i-1..i, j, k-1..k)
    for i in 1..nx {
        for j in 0..ny {
            for k in 1..nz {
                let d0 = field[gidx(i, j, k)];
                let d1 = field[gidx(i, j + 1, k)];
                if (d0 < 0.0) != (d1 < 0.0) {
                    if let (Some(v0), Some(v1), Some(v2), Some(v3)) = (
                        dual[cidx(i - 1, j, k - 1)],
                        dual[cidx(i - 1, j, k)],
                        dual[cidx(i, j, k)],
                        dual[cidx(i, j, k - 1)],
                    ) {
                        let hint = if d0 < 0.0 { [0.0, 1.0, 0.0] } else { [0.0, -1.0, 0.0] };
                        emit_quad_oriented(&mut indices, &verts, [v0, v1, v2, v3], hint);
                    }
                }
            }
        }
    }

    // Z-axis crossing edges: shared by 4 cells (i-1..i, j-1..j, k)
    for i in 1..nx {
        for j in 1..ny {
            for k in 0..nz {
                let d0 = field[gidx(i, j, k)];
                let d1 = field[gidx(i, j, k + 1)];
                if (d0 < 0.0) != (d1 < 0.0) {
                    if let (Some(v0), Some(v1), Some(v2), Some(v3)) = (
                        dual[cidx(i - 1, j - 1, k)],
                        dual[cidx(i, j - 1, k)],
                        dual[cidx(i, j, k)],
                        dual[cidx(i - 1, j, k)],
                    ) {
                        let hint = if d0 < 0.0 { [0.0, 0.0, 1.0] } else { [0.0, 0.0, -1.0] };
                        emit_quad_oriented(&mut indices, &verts, [v0, v1, v2, v3], hint);
                    }
                }
            }
        }
    }

    (verts, indices)
}

/// Package a compiled Clay SDF mesh into a full CereBuild `CompiledAsset`
/// (`Meshlet64`, `LodChain`, `CollisionHull`, `NavMesh`, matte clay `MaterialDescriptor`, `CBG2`).
pub fn compile_clay_sdf_to_asset(spec: &ClaySdfSpec) -> CompiledAsset {
    let (vertices, indices) = compile_clay_sdf_to_mesh(spec);
    let mut materials = MaterialHeap::new();
    materials.push(MaterialDescriptor {
        base_color: [spec.base_color[0], spec.base_color[1], spec.base_color[2], 1.0],
        pbr_params: [0.82, 0.0, 0.0, 0.0],
        uv_xform: [1.0, 1.0, 0.0, 0.0],
    });
    let weather_masks = vertices
        .iter()
        .map(|v| SemanticWeatherMask {
            semantic_id: TrimRegion::Wall.semantic_id(),
            roof_snow_catch: v.normal[1].max(0.0) * 0.5,
            puddle_basin: 0.0,
            acoustic_absorption: 0.72,
        })
        .collect();
    let meshlets = build_meshlets(&vertices, &indices);
    let lod_chain = generate_lod_chain(&vertices, &indices);
    let collision_hull = build_collision_hull(&vertices);
    let navmesh = bake_walkable_navmesh(&vertices, &indices, 38.0);
    CompiledAsset {
        vertices,
        indices,
        materials,
        meshlets,
        weather_masks,
        portals: Vec::new(),
        lod_chain,
        collision_hull,
        navmesh,
    }
}

fn append_transformed_mesh(
    dst_v: &mut Vec<Vertex3D>,
    dst_i: &mut Vec<u32>,
    src_v: &[Vertex3D],
    src_i: &[u32],
    offset: [f32; 3],
    scale: f32,
) {
    let base = dst_v.len() as u32;
    for v in src_v {
        dst_v.push(Vertex3D {
            position: [
                v.position[0] * scale + offset[0],
                v.position[1] * scale + offset[1],
                v.position[2] * scale + offset[2],
            ],
            normal: v.normal,
            color: v.color,
            uv2: [0.125, 0.125],
        });
    }
    dst_i.extend(src_i.iter().map(|&idx| idx + base));
}

/// Build a native zero-Node.js multi-piece Claymation Diorama directly in Rust:
/// terracotta clay cottage/totem + stop-motion clay hero figurine + sculpted clay pine tree.
pub fn build_claymation_diorama_meshes() -> (Vec<Vertex3D>, Vec<u32>) {
    let mut verts = Vec::new();
    let mut indices = Vec::new();

    // 1. Warm terracotta clay cottage/totem landmark (center-back)
    let cottage_body = ClaySdfNode::Blend {
        k: 0.20,
        children: vec![
            ClaySdfNode::RoundBox {
                center: [0.0, 0.75, 0.0],
                half_extents: [0.58, 0.68, 0.50],
                radius: 0.15,
            },
            ClaySdfNode::Ellipsoid {
                center: [0.0, 1.58, 0.0],
                radii: [0.92, 0.48, 0.86],
            },
            ClaySdfNode::Capsule {
                a: [0.38, 1.66, -0.18],
                b: [0.42, 2.18, -0.18],
                ra: 0.14,
                rb: 0.11,
            },
            ClaySdfNode::Torus {
                center: [0.0, 0.08, 0.0],
                major_r: 0.64,
                minor_r: 0.12,
            },
        ],
    };
    let cottage = ClaySdfNode::Handmade {
        amp: 0.018,
        freq: 3.6,
        seed: 101,
        child: Box::new(ClaySdfNode::Carve {
            k: 0.06,
            a: Box::new(cottage_body),
            b: Box::new(ClaySdfNode::Capsule {
                a: [0.0, 0.28, 0.46],
                b: [0.0, 0.66, 0.46],
                ra: 0.22,
                rb: 0.20,
            }),
        }),
    };
    let (cv, ci) = compile_clay_sdf_to_mesh(&ClaySdfSpec {
        root: cottage,
        bounds_min: [-1.15, -0.12, -1.05],
        bounds_max: [1.15, 2.40, 1.05],
        cell_size: 0.14,
        base_color: [0.87, 0.52, 0.34],
        fingerprint_whorl_freq: 95.0,
    });
    append_transformed_mesh(&mut verts, &mut indices, &cv, &ci, [0.0, 0.08, -2.6], 2.2);

    // 2. Stop-motion clay hero figurine with subtle squash-and-stretch (foreground right)
    let hero_raw = ClaySdfNode::Blend {
        k: 0.12,
        children: vec![
            ClaySdfNode::Capsule { a: [0.0, 0.55, 0.0], b: [0.0, 1.08, 0.0], ra: 0.28, rb: 0.24 },
            ClaySdfNode::Ellipsoid { center: [0.0, 1.48, 0.02], radii: [0.28, 0.26, 0.26] },
            ClaySdfNode::Ellipsoid { center: [0.0, 1.72, -0.02], radii: [0.31, 0.11, 0.30] },
            ClaySdfNode::Capsule { a: [-0.14, 0.12, 0.0], b: [-0.13, 0.54, 0.0], ra: 0.11, rb: 0.12 },
            ClaySdfNode::Capsule { a: [0.14, 0.12, 0.0], b: [0.13, 0.54, 0.0], ra: 0.11, rb: 0.12 },
            ClaySdfNode::Capsule { a: [-0.26, 1.02, 0.0], b: [-0.42, 0.68, 0.08], ra: 0.095, rb: 0.085 },
            ClaySdfNode::Capsule { a: [0.26, 1.02, 0.0], b: [0.42, 0.68, 0.08], ra: 0.095, rb: 0.085 },
        ],
    };
    let hero = ClaySdfNode::Squash {
        amount: 0.08,
        y0: 0.0,
        child: Box::new(ClaySdfNode::Handmade {
            amp: 0.014,
            freq: 4.5,
            seed: 2026,
            child: Box::new(hero_raw),
        }),
    };
    let (hv, hi) = compile_clay_sdf_to_mesh(&ClaySdfSpec {
        root: hero,
        bounds_min: [-0.66, -0.08, -0.46],
        bounds_max: [0.66, 2.02, 0.46],
        cell_size: 0.11,
        base_color: [0.90, 0.64, 0.46],
        fingerprint_whorl_freq: 95.0,
    });
    append_transformed_mesh(&mut verts, &mut indices, &hv, &hi, [2.1, 0.12, 3.8], 1.15);

    // 3. Sculpted clay pine tree (midground left + right)
    let pine = ClaySdfNode::Handmade {
        amp: 0.018,
        freq: 3.9,
        seed: 77,
        child: Box::new(ClaySdfNode::Blend {
            k: 0.15,
            children: vec![
                ClaySdfNode::Capsule { a: [0.0, 0.10, 0.0], b: [0.0, 0.84, 0.0], ra: 0.17, rb: 0.13 },
                ClaySdfNode::Ellipsoid { center: [0.0, 0.96, 0.0], radii: [0.68, 0.34, 0.68] },
                ClaySdfNode::Ellipsoid { center: [0.0, 1.42, 0.0], radii: [0.52, 0.30, 0.52] },
                ClaySdfNode::Ellipsoid { center: [0.0, 1.82, 0.0], radii: [0.34, 0.28, 0.34] },
                ClaySdfNode::Sphere { center: [0.0, 2.12, 0.0], radius: 0.15 },
            ],
        }),
    };
    let (tv, ti) = compile_clay_sdf_to_mesh(&ClaySdfSpec {
        root: pine,
        bounds_min: [-0.88, -0.10, -0.88],
        bounds_max: [0.88, 2.38, 0.88],
        cell_size: 0.13,
        base_color: [0.36, 0.60, 0.38],
        fingerprint_whorl_freq: 95.0,
    });
    append_transformed_mesh(&mut verts, &mut indices, &tv, &ti, [-4.2, 0.08, 1.6], 1.8);
    append_transformed_mesh(&mut verts, &mut indices, &tv, &ti, [4.6, 0.08, 0.8], 1.65);

    (verts, indices)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cerebuild::{make_look_at_view_proj, render_compiled_asset_to_gbuffer, verify_cbg_header};
    use crate::gbuffer3d::{FrameUniforms, GBufferRenderer3D};

    #[test]
    fn test_clay_sdf_primitives_and_smooth_csg() {
        let s = ClaySdfNode::Sphere { center: [0.0, 0.0, 0.0], radius: 1.0 };
        assert!(s.eval([0.0, 0.0, 0.0]) < -0.99);
        assert!((s.eval([2.0, 0.0, 0.0]) - 1.0).abs() < 1e-5);

        let cap = ClaySdfNode::Capsule { a: [0.0, 0.0, 0.0], b: [0.0, 1.0, 0.0], ra: 0.3, rb: 0.2 };
        assert!(cap.eval([0.0, 0.5, 0.0]) < -0.2);

        let blended = ClaySdfNode::Blend {
            k: 0.3,
            children: vec![
                ClaySdfNode::Sphere { center: [-0.4, 0.0, 0.0], radius: 0.5 },
                ClaySdfNode::Sphere { center: [0.4, 0.0, 0.0], radius: 0.5 },
            ],
        };
        assert!(blended.eval([0.0, 0.0, 0.0]) < -0.15);

        let carved = ClaySdfNode::Carve {
            k: 0.05,
            a: Box::new(ClaySdfNode::Sphere { center: [0.0, 0.0, 0.0], radius: 1.0 }),
            b: Box::new(ClaySdfNode::Sphere { center: [0.0, 0.0, 0.0], radius: 0.4 }),
        };
        assert!(carved.eval([0.0, 0.0, 0.0]) > 0.35, "carved interior must be open air");

        let squashed = ClaySdfNode::Squash {
            amount: 5.0,
            y0: 0.0,
            child: Box::new(ClaySdfNode::Sphere { center: [0.0, 0.0, 0.0], radius: 1.0 }),
        };
        assert!(squashed.eval([0.0, 1.65, 0.0]).abs() < 0.05);

        let mk_hm = || ClaySdfNode::Handmade {
            amp: 0.05,
            freq: 3.0,
            seed: 42,
            child: Box::new(ClaySdfNode::Sphere { center: [0.0, 0.0, 0.0], radius: 1.0 }),
        };
        assert_eq!(mk_hm().eval([0.3, 0.2, 0.1]), mk_hm().eval([0.3, 0.2, 0.1]));
    }

    #[test]
    fn test_clay_sdf_surface_nets_to_compiled_asset_and_gbuffer() {
        let spec = ClaySdfSpec {
            root: ClaySdfNode::Handmade {
                amp: 0.015,
                freq: 4.0,
                seed: 2026,
                child: Box::new(ClaySdfNode::Blend {
                    k: 0.16,
                    children: vec![
                        ClaySdfNode::Capsule { a: [0.0, 0.3, 0.0], b: [0.0, 1.1, 0.0], ra: 0.34, rb: 0.28 },
                        ClaySdfNode::Ellipsoid { center: [0.0, 1.48, 0.0], radii: [0.32, 0.30, 0.30] },
                    ],
                }),
            },
            bounds_min: [-0.7, -0.1, -0.7],
            bounds_max: [0.7, 2.0, 0.7],
            cell_size: 0.10,
            base_color: [0.89, 0.62, 0.44],
            fingerprint_whorl_freq: 95.0,
        };
        let asset = compile_clay_sdf_to_asset(&spec);
        assert!(asset.vertices.len() >= 100, "vertices={}", asset.vertices.len());
        assert!(asset.indices.len() >= 300 && asset.indices.len() % 3 == 0);
        assert!(!asset.meshlets.is_empty());

        // Verify CBG2 binary serialization roundtrip
        let cbg = asset.serialize_cbg();
        let (vc, ic, mc) = verify_cbg_header(&cbg).expect("valid CBG2 header");
        assert_eq!(vc as usize, asset.vertices.len());
        assert_eq!(ic as usize, asset.indices.len());
        assert_eq!(mc as usize, asset.meshlets.len());

        // Verify direct Blackwell Vulkan 4-target G-Buffer rendering with zero Node.js
        let renderer = GBufferRenderer3D::new().expect("Blackwell Vulkan GBufferRenderer3D");
        let (w, h) = (128u32, 72u32);
        let eye = [0.0, 1.1, 3.2];
        let vp = make_look_at_view_proj(eye, [0.0, 0.9, 0.0], w as f32 / h as f32, 0.85, 0.1, 50.0);
        let uniforms = FrameUniforms {
            view_proj: vp,
            prev_view_proj: vp,
            sun_dir_tod: [0.40, 0.85, 0.35, 0.0],
            cam_pos_far: [eye[0], eye[1], eye[2], 50.0],
        };
        let frame = render_compiled_asset_to_gbuffer(&renderer, &asset, w, h, &uniforms)
            .expect("Vulkan GBuffer render of C4 native clay SDF asset");
        let lit_pixels = frame
            .albedo_rgba
            .chunks_exact(4)
            .filter(|px| px[0] > 10 || px[1] > 10 || px[2] > 10)
            .count();
        assert!(lit_pixels > 100, "expected rendered C4 clay pixels, got {lit_pixels}");

        let (dv, di) = build_claymation_diorama_meshes();
        assert!(dv.len() >= 400 && di.len() >= 1200 && di.len() % 3 == 0);
    }
}
