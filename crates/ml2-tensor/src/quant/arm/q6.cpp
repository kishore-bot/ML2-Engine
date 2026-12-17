// Single-token Q6_K projection. Process 128 columns per tile, sharing the
// same high bits across four 32-column groups. No unpacked weight buffer.
#include <arm_neon.h>
#include <stddef.h>

namespace {
using Byte = unsigned char;

// PackedK::Block is repr(C). Only read bytes or copy into aligned locals.
constexpr size_t block_bytes = 324;

template<int Tile, int Half>
inline int32x4_t accumulate(int32x4_t sum, const Byte *w, const Byte *activation) {
    constexpr int offset = 16 * Half;
    const auto lo0 = vld1q_u8(w + Tile * 64 + offset);
    const auto lo1 = vld1q_u8(w + Tile * 64 + 32 + offset);
    const auto hi = vld1q_u8(w + 128 + Tile * 32 + offset);
    const auto mask = vdupq_n_u8(48);
    const uint8x16_t q[4] = {
        vbslq_u8(mask, vshlq_n_u8(hi, 4), vandq_u8(lo0, vdupq_n_u8(15))),
        vbslq_u8(mask, vshlq_n_u8(hi, 2), vandq_u8(lo1, vdupq_n_u8(15))),
        vbslq_u8(mask, hi, vshrq_n_u8(lo0, 4)),
        vbslq_u8(mask, vshrq_n_u8(hi, 2), vshrq_n_u8(lo1, 4)),
    };
#pragma clang loop unroll(full)
    for (int g = 0; g < 4; ++g) {
        const auto x = vld1q_u8(activation + 128 * Tile + 32 * g + offset);
        const auto dot = vdotq_s32(vdupq_n_s32(0), vreinterpretq_s8_u8(q[g]), vreinterpretq_s8_u8(x));
        const int scale = static_cast<int8_t>(w[192 + 8 * Tile + 2 * g + Half]);
        sum = vmlaq_n_s32(sum, dot, scale);
    }
    return sum;
}

inline int32x4_t center(int32x4_t sum, int16x8_t scales, const Byte *halves) {
    int16x8_t h;
    __builtin_memcpy(&h, halves, sizeof(h));
    const auto pairs = vpaddq_s32(vmull_s16(vget_low_s16(scales), vget_low_s16(h)),
                                 vmull_high_s16(scales, h));
    return vmlsq_n_s32(sum, pairs, 32);
}
}

extern "C" float ml2_q6_dot(const Byte *w, const Byte *activation, size_t blocks) {
    float32x4_t low = vdupq_n_f32(0), high = low;
    for (size_t i = 0; i < blocks; ++i, w += 210, activation += block_bytes) {
        auto a = accumulate<0, 0>(vdupq_n_s32(0), w, activation);
        auto b = accumulate<0, 1>(vdupq_n_s32(0), w, activation);
        a = accumulate<1, 0>(a, w, activation);
        b = accumulate<1, 1>(b, w, activation);
        const auto scales = vreinterpretq_s8_u8(vld1q_u8(w + 192));
        a = center(a, vmovl_s8(vget_low_s8(scales)), activation + 292);
        b = center(b, vmovl_high_s8(scales), activation + 308);
        float input_scale;
        __fp16 weight_scale;
        __builtin_memcpy(&input_scale, activation + 256, sizeof(input_scale));
        __builtin_memcpy(&weight_scale, w + 208, sizeof(weight_scale));
        const float scale = static_cast<float>(weight_scale) * input_scale;
        low = vfmaq_n_f32(low, vcvtq_f32_s32(a), scale);
        high = vfmaq_n_f32(high, vcvtq_f32_s32(b), scale);
    }
    const auto v = vaddq_f32(low, high);
    return vaddv_f32(vadd_f32(vget_low_f32(v), vget_high_f32(v)));
}
