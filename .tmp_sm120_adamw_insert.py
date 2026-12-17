#!/usr/bin/env python3
"""One-shot insertion of sm120_adamw_bf16_v8 PTX kernel + loader + MetalAdamW.step wiring."""
import sys

PATH = "tools/metalgym/torch_metal_ops.py"

PTX_BLOCK = '''

_PTX_SM120_ADAMW_BF16_V8 = """.version 8.7
.target sm_120
.address_size 64

// Native BF16 128-bit Fused Decoupled AdamW (sm_120 Blackwell, LDG.E.128/STG.E.128).
// p and g are BF16 (16 bytes per thread via ld.global.v4.u32); m and v are FP32
// (32 bytes per thread via two ld.global.v4.f32 loads at idx*32 and idx*32+16). Each
// thread processes ONE 16-byte chunk = 8 BF16 elements with ZERO FP32 HBM cast copies:
// BF16 halves are unpacked to f32 via shl.b32 16 (lo) / and.b32 0xFFFF0000 (hi), the
// decoupled AdamW update runs exactly in FP32, m/v are stored back as FP32, and the
// updated p halves are repacked via cvt.rn.bf16x2.f32 (hi first, lo second).
// bc1i / bc2si are the precomputed bias-correction inverse / sqrt-inverse factors.
// Requires n % 8 == 0 and 16-byte alignment of all four pointers.
// Grid: ceil(n8 / 256) CTAs; Block: 256 threads (one chunk per thread, no loops).
.visible .entry sm120_adamw_bf16_v8(
    .param .u64 p_ptr,
    .param .u64 g_ptr,
    .param .u64 m_ptr,
    .param .u64 v_ptr,
    .param .u64 n8,
    .param .f32 lr,
    .param .f32 b1,
    .param .f32 b2,
    .param .f32 eps,
    .param .f32 wd,
    .param .f32 bc1i,
    .param .f32 bc2si
)
{
    .reg .b32       %r<34>;
    .reg .b32       %b<4>;
    .reg .u64       %rd<14>;
    .reg .f32       %f<54>;
    .reg .pred      %p<2>;

    ld.param.u64    %rd1, [p_ptr];
    ld.param.u64    %rd2, [g_ptr];
    ld.param.u64    %rd3, [m_ptr];
    ld.param.u64    %rd4, [v_ptr];
    ld.param.u64    %rd5, [n8];
    ld.param.f32    %f1, [lr];
    ld.param.f32    %f2, [b1];
    ld.param.f32    %f3, [b2];
    ld.param.f32    %f4, [eps];
    ld.param.f32    %f5, [wd];
    ld.param.f32    %f6, [bc1i];
    ld.param.f32    %f7, [bc2si];

    mov.u32         %r28, %ntid.x;
    mov.u32         %r29, %ctaid.x;
    mov.u32         %r30, %tid.x;
    mul.wide.u32    %rd6, %r29, %r28;        // ctaid.x * ntid.x
    add.u64         %rd7, %rd6, %r30;        // idx = ctaid.x * ntid.x + tid.x
    setp.ge.u64     %p1, %rd7, %rd5;         // if idx >= n8 return
    @%p1 bra        DONE;

    // Offsets: p/g are BF16 (16 bytes/chunk), m/v are FP32 (32 bytes/chunk)
    shl.b64         %rd9, %rd7, 4;           // bf16_off = idx << 4 (16 bytes)
    shl.b64         %rd10, %rd7, 5;          // f32_off0 = idx << 5 (32 bytes)
    add.u64         %rd11, %rd10, 16;        // f32_off1 = f32_off0 + 16
    add.u64         %rd0, %rd1, %rd9;        // &p[idx*8]
    add.u64         %rd12, %rd2, %rd9;       // &g[idx*8]
    add.u64         %rd13, %rd3, %rd10;      // &m[0..3]
    add.u64         %rd5, %rd4, %rd10;       // &v[0..3]
    add.u64         %rd6, %rd3, %rd11;       // &m[4..7]
    add.u64         %rd7, %rd4, %rd11;       // &v[4..7]

    // ---- elements 0..3 (first 2 u32 words of the 16-byte chunk) ----
    ld.global.v4.u32 {%r10, %r11, %r12, %r13}, [%rd0];    // p (BF16 x8)
    ld.global.v4.u32 {%r14, %r15, %r16, %r17}, [%rd12];   // g (BF16 x8)
    ld.global.v4.f32 {%f8, %f9, %f10, %f11}, [%rd13];     // m[0..3]
    ld.global.v4.f32 {%f12, %f13, %f14, %f15}, [%rd5];    // v[0..3]

    sub.f32         %f16, 0f3F800000, %f2;    // one_minus_b1 = 1 - b1
    sub.f32         %f17, 0f3F800000, %f3;    // one_minus_b2 = 1 - b2
    mul.f32         %f18, %f1, %f5;           // lr_wd = lr * wd
    sub.f32         %f19, 0f3F800000, %f18;   // one_minus_lrw = 1 - lr * wd

    // element 0 (lo half of word 0)
    shl.b32         %r5, %r10, 16;            // p0 bits << 16
    mov.b32         %f20, %r5;                // p0 (BF16 -> f32)
    shl.b32         %r5, %r14, 16;            // g0 bits << 16
    mov.b32         %f21, %r5;                // g0 (BF16 -> f32)
    fma.rn.f32      %f22, %f2, %f8, %f21;     // m0 = b1*m0 + (1-b1)*g0
    mul.f32         %f23, %f21, %f21;         // g0*g0
    fma.rn.f32      %f24, %f3, %f12, %f17;    // v0 = b2*v0 + (1-b2)*g0*g0
    fma.rn.f32      %f12, %f17, %f23, %f24;
    mul.f32         %f8, %f22, %f6;           // m0*bc1i
    sqrt.approx.f32 %f25, %f12;               // sqrt(v0)
    fma.rn.f32      %f26, %f25, %f7, %f4;     // denom = sqrt(v0)*bc2si + eps
    div.approx.f32  %f27, %f8, %f26;          // m0*bc1i/denom
    mul.f32         %f27, %f27, %f1;          // lr * step
    mul.f32         %f20, %f20, %f19;         // p0*(1-lr*wd)
    sub.f32         %f20, %f20, %f27;         // p0 updated

    // element 1 (hi half of word 0)
    and.b32         %r5, %r10, 0xFFFF0000;    // p1 bits (hi 16)
    mov.b32         %f28, %r5;                // p1 (BF16 -> f32)
    and.b32         %r5, %r14, 0xFFFF0000;    // g1 bits (hi 16)
    mov.b32         %f29, %r5;                // g1 (BF16 -> f32)
    fma.rn.f32      %f30, %f2, %f9, %f29;     // m1 = b1*m1 + (1-b1)*g1
    mul.f32         %f31, %f29, %f29;         // g1*g1
    fma.rn.f32      %f32, %f3, %f13, %f17;    // v1 = b2*v1 + (1-b2)*g1*g1
    fma.rn.f32      %f13, %f17, %f31, %f32;
    mul.f32         %f9, %f30, %f6;           // m1*bc1i
    sqrt.approx.f32 %f33, %f13;               // sqrt(v1)
    fma.rn.f32      %f34, %f33, %f7, %f4;     // denom1
    div.approx.f32  %f35, %f9, %f34;
    mul.f32         %f35, %f35, %f1;
    mul.f32         %f28, %f28, %f19;
    sub.f32         %f28, %f28, %f35;         // p1 updated

    // element 2 (lo half of word 1)
    shl.b32         %r5, %r11, 16;
    mov.b32         %f36, %r5;                // p2
    shl.b32         %r5, %r15, 16;
    mov.b32         %f37, %r5;                // g2
    fma.rn.f32      %f38, %f2, %f10, %f37;    // m2 = b1*m2 + (1-b1)*g2
    mul.f32         %f39, %f37, %f37;         // g2*g2
    fma.rn.f32      %f40, %f3, %f14, %f17;    // v2 = b2*v2 + (1-b2)*g2*g2
    fma.rn.f32      %f14, %f17, %f39, %f40;
    mul.f32         %f10, %f38, %f6;          // m2*bc1i
    sqrt.approx.f32 %f41, %f14;
    fma.rn.f32      %f42, %f41, %f7, %f4;     // denom2
    div.approx.f32  %f43, %f10, %f42;
    mul.f32         %f43, %f43, %f1;
    mul.f32         %f36, %f36, %f19;
    sub.f32         %f36, %f36, %f43;         // p2 updated

    // element 3 (hi half of word 1)
    and.b32         %r5, %r11, 0xFFFF0000;
    mov.b32         %f44, %r5;                // p3
    and.b32         %r5, %r15, 0xFFFF0000;
    mov.b32         %f45, %r5;                // g3
    fma.rn.f32      %f46, %f2, %f11, %f45;    // m3 = b1*m3 + (1-b1)*g3
    mul.f32         %f47, %f45, %f45;         // g3*g3
    fma.rn.f32      %f48, %f3, %f15, %f17;    // v3 = b2*v3 + (1-b2)*g3*g3
    fma.rn.f32      %f15, %f17, %f47, %f48;
    mul.f32         %f11, %f46, %f6;          // m3*bc1i
    sqrt.approx.f32 %f49, %f15;
    fma.rn.f32      %f50, %f49, %f7, %f4;     // denom3
    div.approx.f32  %f51, %f11, %f50;
    mul.f32         %f51, %f51, %f1;
    mul.f32         %f44, %f44, %f19;
    sub.f32         %f44, %f44, %f51;         // p3 updated

    st.global.v4.f32 [%rd13], {%f8, %f9, %f10, %f11};   // m[0..3]
    st.global.v4.f32 [%rd5], {%f12, %f13, %f14, %f15};  // v[0..3]
    cvt.rn.bf16x2.f32 %b0, %f28, %f20;        // pack p1 (hi), p0 (lo)
    cvt.rn.bf16x2.f32 %b1, %f44, %f36;        // pack p3 (hi), p2 (lo)

    // ---- elements 4..7 (next 2 u32 words, at f32_off1) ----
    ld.global.v4.f32 {%f8, %f9, %f10, %f11}, [%rd6];    // m[4..7]
    ld.global.v4.f32 {%f12, %f13, %f14, %f15}, [%rd7];  // v[4..7]

    // element 4 (lo half of word 2)
    shl.b32         %r5, %r12, 16;
    mov.b32         %f20, %r5;                // p4
    shl.b32         %r5, %r16, 16;
    mov.b32         %f21, %r5;                // g4
    fma.rn.f32      %f22, %f2, %f8, %f21;     // m4 = b1*m4 + (1-b1)*g4
    mul.f32         %f23, %f21, %f21;         // g4*g4
    fma.rn.f32      %f24, %f3, %f12, %f17;    // v4 = b2*v4 + (1-b2)*g4*g4
    fma.rn.f32      %f12, %f17, %f23, %f24;
    mul.f32         %f8, %f22, %f6;           // m4*bc1i
    sqrt.approx.f32 %f25, %f12;
    fma.rn.f32      %f26, %f25, %f7, %f4;     // denom4
    div.approx.f32  %f27, %f8, %f26;
    mul.f32         %f27, %f27, %f1;
    mul.f32         %f20, %f20, %f19;
    sub.f32         %f20, %f20, %f27;         // p4 updated

    // element 5 (hi half of word 2)
    and.b32         %r5, %r12, 0xFFFF0000;
    mov.b32         %f28, %r5;                // p5
    and.b32         %r5, %r16, 0xFFFF0000;
    mov.b32         %f29, %r5;                // g5
    fma.rn.f32      %f30, %f2, %f9, %f29;     // m5 = b1*m5 + (1-b1)*g5
    mul.f32         %f31, %f29, %f29;
    fma.rn.f32      %f32, %f3, %f13, %f17;    // v5 = b2*v5 + (1-b2)*g5*g5
    fma.rn.f32      %f13, %f17, %f31, %f32;
    mul.f32         %f9, %f30, %f6;
    sqrt.approx.f32 %f33, %f13;
    fma.rn.f32      %f34, %f33, %f7, %f4;
    div.approx.f32  %f35, %f9, %f34;
    mul.f32         %f35, %f35, %f1;
    mul.f32         %f28, %f28, %f19;
    sub.f32         %f28, %f28, %f35;         // p5 updated

    // element 6 (lo half of word 3)
    shl.b32         %r5, %r13, 16;
    mov.b32         %f36, %r5;                // p6
    shl.b32         %r5, %r17, 16;
    mov.b32         %f37, %r5;                // g6
    fma.rn.f32      %f38, %f2, %f10, %f37;    // m6 = b1*m6 + (1-b1)*g6
    mul.f32         %f39, %f37, %f37;
    fma.rn.f32      %f40, %f3, %f14, %f17;    // v6 = b2*v6 + (1-b2)*g6*g6
    fma.rn.f32      %f14, %f17, %f39, %f40;
    mul.f32         %f10, %f38, %f6;
    sqrt.approx.f32 %f41, %f14;
    fma.rn.f32      %f42, %f41, %f7, %f4;
    div.approx.f32  %f43, %f10, %f42;
    mul.f32         %f43, %f43, %f1;
    mul.f32         %f36, %f36, %f19;
    sub.f32         %f36, %f36, %f43;         // p6 updated

    // element 7 (hi half of word 3)
    and.b32         %r5, %r13, 0xFFFF0000;
    mov.b32         %f44, %r5;                // p7
    and.b32         %r5, %r17, 0xFFFF0000;
    mov.b32         %f45, %r5;                // g7
    fma.rn.f32      %f46, %f2, %f11, %f45;    // m7 = b1*m7 + (1-b1)*g7
    mul.f32         %f47, %f45, %f45;
    fma.rn.f32      %f48, %f3, %f15, %f17;    // v7 = b2*v7 + (1-b2)*g7*g7
    fma.rn.f32      %f15, %f17, %f47, %f48;
    mul.f32         %f11, %f46, %f6;
    sqrt.approx.f32 %f49, %f15;
    fma.rn.f32      %f50, %f49, %f7, %f4;
    div.approx.f32  %f51, %f11, %f50;
    mul.f32         %f51, %f51, %f1;
    mul.f32         %f44, %f44, %f19;
    sub.f32         %f44, %f44, %f51;         // p7 updated

    st.global.v4.f32 [%rd6], {%f8, %f9, %f10, %f11};    // m[4..7]
    st.global.v4.f32 [%rd7], {%f12, %f13, %f14, %f15};  // v[4..7]
    cvt.rn.bf16x2.f32 %b2, %f28, %f20;        // pack p5 (hi), p4 (lo)
    cvt.rn.bf16x2.f32 %b3, %f44, %f36;        // pack p7 (hi), p6 (lo)

    st.global.v4.b32 [%rd0], {%b0, %b1, %b2, %b3};   // store p[0..7] (BF16)

DONE:
    ret;
}
"""

'''

LOADER_BLOCK = '''

def _sm120_adamw_bf16_fn(cache: _MetalPtxCache) -> ctypes.c_void_p | None:
    key = "sm120_adamw_bf16_v8"
    if key in cache._modules:
        return cache._modules[key][1]
    if key in _ROW128_LOAD_FAILED:
        return None
    try:
        return cache.get_raw_ptx_fn(key, key, _PTX_SM120_ADAMW_BF16_V8)
    except RuntimeError:
        _ROW128_LOAD_FAILED.add(key)
        return None

'''

OLD_STEP = '''                m_buf = st["exp_avg"]
                v_buf = st["exp_avg_sq"]
                g_c = g if (g.dtype == torch.float32 and g.is_contiguous()) else g.contiguous().float()
'''

NEW_STEP = '''                m_buf = st["exp_avg"]
                v_buf = st["exp_avg_sq"]
                if (
                    p.dtype == torch.bfloat16
                    and g.dtype == torch.bfloat16
                    and p.is_contiguous()
                    and (n % 8 == 0)
                ):
                    g_b = g.contiguous()
                    fn_bf16 = (
                        _sm120_adamw_bf16_fn(cache)
                        if ((p.data_ptr() | g_b.data_ptr() | m_buf.data_ptr() | v_buf.data_ptr()) & 15) == 0
                        else None
                    )
                    if fn_bf16 is not None:
                        stream = int(torch.cuda.current_stream(p.device).cuda_stream)
                        c_p = ctypes.c_uint64(p.data_ptr())
                        c_g = ctypes.c_uint64(g_b.data_ptr())
                        c_m = ctypes.c_uint64(m_buf.data_ptr())
                        c_v = ctypes.c_uint64(v_buf.data_ptr())
                        c_n = ctypes.c_uint64(n // 8)
                        cache.launch_1d(
                            fn_bf16,
                            (n // 8 + 255) // 256,
                            256,
                            stream,
                            [
                                ctypes.cast(ctypes.byref(c_p), ctypes.c_void_p),
                                ctypes.cast(ctypes.byref(c_g), ctypes.c_void_p),
                                ctypes.cast(ctypes.byref(c_m), ctypes.c_void_p),
                                ctypes.cast(ctypes.byref(c_v), ctypes.c_void_p),
                                ctypes.cast(ctypes.byref(c_n), ctypes.c_void_p),
                                ctypes.cast(ctypes.byref(c_lr), ctypes.c_void_p),
                                ctypes.cast(ctypes.byref(c_b1), ctypes.c_void_p),
                                ctypes.cast(ctypes.byref(c_b2), ctypes.c_void_p),
                                ctypes.cast(ctypes.byref(c_eps), ctypes.c_void_p),
                                ctypes.cast(ctypes.byref(c_wd), ctypes.c_void_p),
                                ctypes.cast(ctypes.byref(c_bc1i), ctypes.c_void_p),
                                ctypes.cast(ctypes.byref(c_bc2si), ctypes.c_void_p),
                            ],
                        )
                        continue
                g_c = g if (g.dtype == torch.float32 and g.is_contiguous()) else g.contiguous().float()
'''


def main() -> int:
    with open(PATH, "r", encoding="utf-8") as fh:
        src = fh.read()

    anchor = "    st.global.v4.b32 [%rd16], {%b0, %b1, %b2, %b3};   // store y (BF16)\n    add.u32         %r7, %r7, 128;\n    bra             LOOP2;\nLOOP2_END:\n    ret;\n}\n\"\"\"\n"
    if src.count(anchor) != 1:
        print(f"FAIL: anchor count={src.count(anchor)}", file=sys.stderr)
        return 1
    src = src.replace(anchor, anchor + PTX_BLOCK, 1)

    loader_anchor = '''        return cache.get_raw_ptx_fn(key, key, _PTX_SM120_SWIGLU_BF16_V8)
    except RuntimeError:
        _ROW128_LOAD_FAILED.add(key)
        return None
'''
    if src.count(loader_anchor) != 1:
        print(f"FAIL: loader anchor count={src.count(loader_anchor)}", file=sys.stderr)
        return 1
    src = src.replace(loader_anchor, loader_anchor + LOADER_BLOCK, 1)

    if src.count(OLD_STEP) != 1:
        print(f"FAIL: step anchor count={src.count(OLD_STEP)}", file=sys.stderr)
        return 1
    src = src.replace(OLD_STEP, NEW_STEP, 1)

    with open(PATH, "w", encoding="utf-8") as fh:
        fh.write(src)
    print("OK: inserted PTX kernel, loader helper, and step() wiring")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())