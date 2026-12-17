// Four prompt tokens share one Q4_K weight row. One vector per token
// through the integer dot, then one lane per token for both FP32 sums.
#include <arm_neon.h>
#include <stddef.h>

namespace {
using Byte = unsigned char;
constexpr size_t block_bytes = 324;

inline float32x4_t reduce(const int32x4_t (&v)[4]) {
    const auto a = vpaddq_s32(v[0], v[1]);
    const auto b = vpaddq_s32(v[2], v[3]);
    return vcvtq_f32_s32(vpaddq_s32(a, b));
}

template<int Group>
inline void group(const Byte *header, uint8x16_t a, uint8x16_t b,
                  const Byte *const *x, size_t offset, int32x4_t (&total)[4]) {
    const auto unpack = [](uint8x16_t v) {
        if constexpr (Group % 2) return vreinterpretq_s8_u8(vshrq_n_u8(v, 4));
        return vreinterpretq_s8_u8(vandq_u8(v, vdupq_n_u8(15)));
    };
    const auto lo = unpack(a), hi = unpack(b);
    const int scale = Group < 4 ? header[Group] & 63
        : (header[Group+4] & 15) | ((header[Group-4] >> 6) << 4);
#pragma clang loop unroll(full)
    for (int t = 0; t < 4; ++t) {
        const auto p = x[t] + offset + 32 * Group;
        auto dot = vdotq_s32(vdupq_n_s32(0), lo, vreinterpretq_s8_u8(vld1q_u8(p)));
        dot = vdotq_s32(dot, hi, vreinterpretq_s8_u8(vld1q_u8(p+16)));
        total[t] = vmlaq_n_s32(total[t], dot, scale);
    }
}

template<int Plane>
inline void plane(const Byte *w, const Byte *const *x, size_t offset, int32x4_t (&total)[4]) {
    const auto a = vld1q_u8(w + 16 + 32 * Plane);
    const auto b = vld1q_u8(w + 32 + 32 * Plane);
    group<2*Plane>(w+4, a, b, x, offset, total);
    group<2*Plane+1>(w+4, a, b, x, offset, total);
}
}

extern "C" void ml2_q4_prefill(const Byte *w, const Byte *const *x, size_t blocks, float *out) {
    float32x4_t sum = vdupq_n_f32(0), bias = sum;
    for (size_t i = 0; i < blocks; ++i, w += 144) {
        const size_t offset = i * block_bytes;
        int32x4_t total[4] = {}, minimum[4];
        plane<0>(w, x, offset, total);
        plane<1>(w, x, offset, total);
        plane<2>(w, x, offset, total);
        plane<3>(w, x, offset, total);
        int32_t m[8];
#pragma clang loop unroll(full)
        for (int j = 0; j < 4; ++j) {
            m[j] = w[8+j] & 63;
            m[4+j] = (w[12+j] >> 4) | ((w[8+j] >> 6) << 4);
        }
        float scale[4];
#pragma clang loop unroll(full)
        for (int t = 0; t < 4; ++t) {
            const auto p = x[t] + offset;
            int32x4_t a, b;
            __builtin_memcpy(scale+t, p+256, 4);
            __builtin_memcpy(&a, p+260, 16);
            __builtin_memcpy(&b, p+276, 16);
            minimum[t] = vmlaq_s32(vmulq_s32(a, vld1q_s32(m)), b, vld1q_s32(m+4));
        }
        __fp16 d[2];
        __builtin_memcpy(d, w, 4);
        const auto s = vld1q_f32(scale);
        sum = vfmaq_f32(sum, vmulq_n_f32(s, d[0]), reduce(total));
        bias = vfmaq_f32(bias, vmulq_n_f32(s, d[1]), reduce(minimum));
    }
    vst1q_f32(out, vsubq_f32(sum, bias));
}
