#include <stddef.h>
#ifdef __aarch64__
#include <arm_neon.h>
#endif

// Match the decoder's ordered double sum of rounded float squares.
// Input and output may be identical for head and final normalization.
void ml2_rms_f32(const float *x, const float *restrict weights, float *out,
                 size_t n, float eps) {
    double sum = 0.0;
    for (size_t i = 0; i < n; ++i)
        sum += (double)(x[i] * x[i]);
    const float scale = 1.0f / __builtin_sqrtf((float)(sum / (double)n) + eps);
    for (size_t i = 0; i < n; ++i)
        out[i] = (x[i] * scale) * weights[i];
}

// LFM's three-position causal window. Only two prior inputs survive.
// Load all three coefficients together and advance four channels at once.
void ml2_conv3_f32(const float *restrict abc, const float *restrict kernel,
                   float *restrict old, float *restrict last, float *restrict out, size_t n) {
    size_t i = 0;
#ifdef __aarch64__
    for (; i + 4 <= n; i += 4) {
        const float32x4x3_t w = vld3q_f32(kernel + 3*i);
        const float32x4_t prev = vld1q_f32(last + i);
        const float32x4_t bx = vmulq_f32(vld1q_f32(abc + i), vld1q_f32(abc + 2*n + i));
        float32x4_t y = vmulq_f32(vld1q_f32(old + i), w.val[0]);
        y = vfmaq_f32(y, prev, w.val[1]);
        y = vfmaq_f32(y, bx, w.val[2]);
        vst1q_f32(out + i, vmulq_f32(y, vld1q_f32(abc + n + i)));
        vst1q_f32(old + i, prev);
        vst1q_f32(last + i, bx);
    }
#endif
    for (; i < n; ++i) {
        const float bx = abc[i] * abc[i + 2*n];
        const float y = __builtin_fmaf(last[i], kernel[3*i + 1], old[i] * kernel[3*i]);
        out[i] = __builtin_fmaf(bx, kernel[3*i + 2], y) * abc[i + n];
        old[i] = last[i];
        last[i] = bx;
    }
}
