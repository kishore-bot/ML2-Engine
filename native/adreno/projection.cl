// ML2 decode projections. One 64-item work-group owns a row.
// All reductions in a block are integer. Only the ordered accumulation
// across blocks rounds to float, matching the ARM PackedK/Packed32 paths.
#pragma OPENCL FP_CONTRACT OFF

static inline int sum4(int4 v) {
    return (v.s0 + v.s2) + (v.s1 + v.s3);
}

static inline float scale32(__global const uchar *p) {
    const uchar4 b = vload4(0, p);
    const uint bits = (uint)b.x | ((uint)b.y << 8) | ((uint)b.z << 16) | ((uint)b.w << 24);
    return as_float(bits);
}

static inline int4 signed4(__global const uchar *p) {
    return convert_int4(as_char4(vload4(0, p)));
}

// GGUF and Q8_0 half scales lie at even byte offsets. vload_half converts
// storage to float without requiring any half arithmetic.
static inline float scale16(__global const uchar *p) {
    return vload_half(0, (__global const half *)p);
}

static inline int q5_lane(__global const uchar *w, __global const uchar *a, uint lane) {
    const uint j = 4 * lane;
    const int bits = (w[2 + j / 8] >> (j & 7)) & 15;
    const int4 low = (convert_int4(vload4(0, w + 6 + (j & 15))) >> (4 * (int)(j / 16))) & 15;
    const int4 high = ((int4)(bits) >> (int4)(0, 1, 2, 3)) & 1;
    return sum4((low + (high << 4) - 16) * signed4(a + 2 + j));
}

// One group of 32 activations contributes one dot and one bias sum.
static inline int2 q4_group(__global const uchar *w, __global const uchar *a, uint g) {
    __global const uchar *s = w + 4;
    const int sc = g < 4 ? s[g] & 63 : (s[g + 4] & 15) | ((s[g - 4] >> 6) << 4);
    const int mn = g < 4 ? s[g + 4] & 63 : (s[g + 4] >> 4) | ((s[g] >> 6) << 4);
    __global const uchar *plane = w + 16 + 32 * (g / 2);
    int4 dot4 = 0, bias4 = 0;
    for (uint j = 0; j < 32; j += 4) {
        const int4 values = signed4(a + 4 + 32 * g + j);
        const int4 q = (convert_int4(vload4(0, plane + j)) >> (4 * (int)(g & 1))) & 15;
        dot4 += q * values;
        bias4 += values;
    }
    return (int2)(sc * sum4(dot4), mn * sum4(bias4));
}

// For Q6_K, lane L owns the unsigned products at columns 4L..4L+3
// in every group, but the centering correction for all of group L.
// Combining q-32 before the dot would change the final FP32 bits.
static inline int q6_lane(__global const uchar *w, __global const uchar *a, uint lane) {
    const uint j = lane * 4;
    int total=0;
    for (uint s=0; s<8; ++s) {
        const int sc=as_char(w[192+2*s+lane/4]);
        const uint lo=64*(s/4)+32*(s&1)+j;
        const uint hi=128+32*(s/4)+j;
        int dot=0;
        for (uint i=0;i<4;++i) {
            const uint q=((w[lo+i] >> (4*((s>>1)&1)))&15)
                    | (((w[hi+i] >> (2*(s&3)))&3)<<4);
            dot+=(int)q*(int)as_char(a[4+32*s+j+i]);
        }
        total+=sc*dot;
    }
    for(uint t=0;t<2;++t) {
        const int sc=as_char(w[192+lane*2+t]);
        int sum=0;
        for(uint j=0;j<16;++j) sum+=as_char(a[4+32*lane+16*t+j]);
        total-=32*sc*sum;
    }
    return total;
}
__attribute__((reqd_work_group_size(64, 1, 1)))
__kernel void project(__global const uchar *weights, __global const uchar *x,
                      __global float *out, uint cols, uint rows, uint type_id
#ifdef ML2_GROUPED
                      , __global const uchar *second, uint paired
#endif
                      ) {
    const size_t row = get_group_id(0);
    const uint id = get_local_id(0);
    const uint lane = id % 8, block = id / 8;
    const uint n = type_id == 6 ? 32 : 256;
    if (row >= rows) return;
    if ((type_id != 6 && type_id != 12 && type_id != 14) || cols == 0 || cols % n != 0) {
        if (id == 0) out[row] = NAN;
        return;
    }
    const uint blocks = cols / n;
#ifdef ML2_GROUPED
    // Across Y, a launch uses either independent activation vectors
    // or two adjacent output planes for the same activation (gate/up).
    const size_t plane = get_group_id(1);
    out += plane * rows;
    if (paired) {
        if (plane != 0) weights = second;
    } else {
        x += plane * blocks * (type_id == 6 ? 34 : 260);
    }
#endif
    const uint stride = type_id == 6 ? 22 : (type_id == 12 ? 144 : 210);
    __global const uchar *base = weights + row * blocks * stride;
    __local int2 partial[64];
    __local float2 scales[8];
    __local float sums[8];
    float acc = 0.0f, bias = 0.0f;

    for (uint tile = 0; tile < blocks; tile += 8) {
        const uint count = min(8u, blocks - tile);
        if (block < count) {
            __global const uchar *w = base + (size_t)(tile + block) * stride;
            __global const uchar *a = x + (size_t)(tile + block) * (type_id == 6 ? 34 : 260);
            if (lane == 0) {
                const float xs = type_id == 6 ? scale16(a) : scale32(a);
                const float d = scale16(w + (type_id == 14 ? 208 : 0));
                const float m = type_id == 12 ? scale16(w + 2) : 0.0f;
                scales[block] = (float2)(d * xs, m * xs);
            }
            if (type_id == 12)
                partial[id] = q4_group(w, a, lane);
            else if (type_id == 14)
                partial[id] = (int2)(q6_lane(w, a, lane), 0);
            else
                partial[id] = (int2)(q5_lane(w, a, lane), 0);
        }
        barrier(CLK_LOCAL_MEM_FENCE);

        if (type_id == 12) {
            if (lane == 0 && block < count) {
                int2 total = partial[id];
                for (uint j = 1; j < 8; ++j) total += partial[id + j];
                partial[id] = total;
            }
            barrier(CLK_LOCAL_MEM_FENCE);
            if (id == 0) {
                for (uint b = 0; b < count; ++b) {
                    const float2 f = convert_float2_rte(partial[8 * b]);
                    acc = fma(scales[b].x, f.x, acc);
                    bias = fma(scales[b].y, f.y, bias);
                }
            }
        } else if (id < 8) {
            for (uint b = 0; b < count; ++b)
                acc = fma(scales[b].x, convert_float_rte(partial[8 * b + id].x), acc);
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }

    if (type_id == 12) {
        if (id == 0) out[row] = acc - bias;
    } else {
        if (id < 8) sums[id] = acc;
        barrier(CLK_LOCAL_MEM_FENCE);
        if (id == 0)
            out[row] = ((sums[0] + sums[4]) + (sums[2] + sums[6]))
                     + ((sums[1] + sums[5]) + (sums[3] + sums[7]));
    }
}


#ifdef ML2_RESIDENT_FFN
// Match profiles::gate_exp on its polynomial interval. Outside the
// interval invalidate this projection so the CPU handles its exp fallback.
static inline float gate_exp(float x) {
    if (!(fabs(x) <= 86.0f)) return NAN;
    const float n = rint(x * as_float(0x3fb8aa3bu));
    const float r = fma(-n, as_float(0x35bfbe8eu), fma(-n, as_float(0x3f317200u), x));
    const float power = as_float((uint)(127 + (int)n) << 23);
    const float square = r * r;
    const float high = fma(as_float(0x3c072010u), r, as_float(0x3d2b9f17u));
    const float middle = fma(as_float(0x3e2aaf33u), r, as_float(0x3efffedbu));
    const float poly = fma(fma(high, square, middle), square, r * as_float(0x3f7ffff6u));
    return fma(power, poly, power);
}

// One group consumes exactly 256 outputs. The host enables this kernel
// only with correctly rounded FP32 division. Match first signed peak on ties.
__attribute__((reqd_work_group_size(64, 1, 1)))
__kernel void activate_pack(__global const float *gate, __global const float *up,
                            __global uchar *packed) {
    const uint lane = get_local_id(0);
    const size_t block = get_group_id(0);
    const size_t base = block * 256 + lane * 4;
    __local float peaks[64];
    __local float inverse;
    float values[4];
    float peak = 0;
    for (uint j = 0; j < 4; ++j) {
        const float g = gate[base + j];
        const float y = (g / (1.0f + gate_exp(-g))) * up[base + j];
        values[j] = y;
        if (!isfinite(y)) peak = NAN;
        else if (fabs(y) > fabs(peak)) peak = y;
    }
    peaks[lane] = peak;
    barrier(CLK_LOCAL_MEM_FENCE);
    __global uchar *out = packed + 260 * block;
    if (lane == 0) {
        for (uint j = 1; j < 64; ++j) {
            const float candidate = peaks[j];
            if (!isfinite(candidate) || fabs(candidate) > fabs(peak)) peak = candidate;
        }
        const float inv = peak == 0.0f ? 0.0f : -127.0f / peak;
        const float d = inv == 0.0f ? 0.0f : 1.0f / inv;
        const int valid = isfinite(inv) && isfinite(d);
        inverse = valid ? inv : 0.0f;
        // A NaN scale propagates through down, causing CPU recovery before
        // the decoder updates its residual, including on warm requests.
        vstore4(as_uchar4(valid ? d : NAN), 0, out);
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    for (uint j = 0; j < 4; ++j)
        out[4 + lane * 4 + j] = as_uchar(convert_char_sat_rte(values[j] * inverse));
}
#endif
