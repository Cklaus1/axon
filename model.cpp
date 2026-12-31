// model.cpp — MTP NVFP4 expert weight layout (CerePack v5.2, Wave M4).
// Lines 299-305 (reference layout):
//   gate_up_proj        U8        [E, 2*I, H/2]
//   gate_up_proj_scale  F8_E4M3   [E, 2*I, H/16]
//   gate_up_proj_scale_2 F32      [E, 2]
//   down_proj           U8        [E, H, I/2]
//   down_proj_scale     F8_E4M3   [E, H, I/16]
//   down_proj_scale_2   F32       [E]
// Produced by tools/forge_inkling_eval/cerepack_v52_nvfp4_mtp_quantizer.py
// (quantize_mtp_experts_nvfp4). Dequant: BF16(RN(RN(e2m1*scale)*global)).
#include "ai-cere/executor/cuda/src/kernels/k13_moe_bf16.h"
