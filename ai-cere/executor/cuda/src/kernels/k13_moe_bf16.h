#pragma once
// k13_moe_bf16.h — NVFP4 W4A16 MoE kernel interface (Wave M4 / CerePack v5.2).
// Dequantization semantics (reference): BF16(RN(RN(e2m1 * block_scale) * global_scale))
// E2M1 positive table: {0, 0.5, 1, 1.5, 2, 3, 4, 6}; sign bit 0x8.
// Packed uint8: even column in low nibble (byte & 0x0F), odd in high nibble (byte >> 4).
// Block-16 scales are float8_e4m3fn; per-expert/per-half global scales are F32.
#include <cstdint>
namespace k13 {
struct MtpNvfp4Experts {
  const uint8_t* gate_up_proj;        // [E, 2*I, H/2]
  const uint8_t* gate_up_proj_scale;  // [E, 2*I, H/16] float8_e4m3fn
  const float*   gate_up_proj_scale_2; // [E, 2] F32 (gate half, up half)
  const uint8_t* down_proj;           // [E, H, I/2]
  const uint8_t* down_proj_scale;     // [E, H, I/16] float8_e4m3fn
  const float*   down_proj_scale_2;   // [E] F32
};
}  // namespace k13
