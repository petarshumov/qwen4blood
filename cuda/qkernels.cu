#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <stdint.h>
#include <stddef.h>

#include "qkernels.h"
#include "qshim_internal.h"

#define QK_WARPS 8
#define QK_THREADS (QK_WARPS * 32)

#define T_F32 0
#define T_F16 1
#define T_Q8_0 8
#define T_Q4_K 12
#define T_Q5_K 13
#define T_Q6_K 14
#define T_IQ4_NL 20
#define T_IQ4_XS 23
#define T_BF16 30

struct block_q8_0 {
    uint16_t d;
    int8_t qs[32];
};
struct block_q4_K {
    uint16_t d;
    uint16_t dmin;
    uint8_t scales[12];
    uint8_t qs[128];
};
struct block_q5_K {
    uint16_t d;
    uint16_t dmin;
    uint8_t scales[12];
    uint8_t qh[32];
    uint8_t qs[128];
};
struct block_q6_K {
    uint8_t ql[128];
    uint8_t qh[64];
    int8_t scales[16];
    uint16_t d;
};
struct block_iq4_nl {
    uint16_t d;
    uint8_t qs[16];
};
struct block_iq4_xs {
    uint16_t d;
    uint16_t scales_h;
    uint8_t scales_l[4];
    uint8_t qs[128];
};

static_assert(sizeof(block_q8_0) == 34, "q8_0 block size");
static_assert(sizeof(block_q4_K) == 144, "q4_K block size");
static_assert(sizeof(block_q5_K) == 176, "q5_K block size");
static_assert(sizeof(block_q6_K) == 210, "q6_K block size");
static_assert(sizeof(block_iq4_nl) == 18, "iq4_nl block size");
static_assert(sizeof(block_iq4_xs) == 136, "iq4_xs block size");

__device__ static const float k_iq4nl_f[16] = {
    -127.f, -104.f, -83.f, -65.f, -49.f, -35.f, -22.f, -10.f,
    1.f, 13.f, 25.f, 38.f, 53.f, 69.f, 89.f, 113.f
};

__device__ __forceinline__ float ld_half(uint16_t bits) {
    return __half2float(__ushort_as_half(bits));
}

template <int B>
__device__ __forceinline__ void warp_reduce_b(float (&acc)[B]) {
#pragma unroll
    for (int c = 0; c < B; ++c) {
        float v = acc[c];
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            v += __shfl_down_sync(0xffffffffu, v, off);
        }
        acc[c] = v;
    }
}

template <int B>
__device__ __forceinline__ void dot_f32(const uint8_t* __restrict__ row, const float* __restrict__ x, int K,
                                        int lane, float (&acc)[B]) {
    const bool aligned = ((((uintptr_t)row) & 15u) == 0) && ((((uintptr_t)x) & 15u) == 0) && ((K & 3) == 0);
    if (aligned) {
        const float4* w4 = reinterpret_cast<const float4*>(row);
        const int n4 = K >> 2;
        for (int i = lane; i < n4; i += 32) {
            float4 wv = w4[i];
#pragma unroll
            for (int c = 0; c < B; ++c) {
                float4 xv = reinterpret_cast<const float4*>(x + (size_t)c * K)[i];
                acc[c] = fmaf(wv.x, xv.x, acc[c]);
                acc[c] = fmaf(wv.y, xv.y, acc[c]);
                acc[c] = fmaf(wv.z, xv.z, acc[c]);
                acc[c] = fmaf(wv.w, xv.w, acc[c]);
            }
        }
    } else {
        const float* w = reinterpret_cast<const float*>(row);
        for (int i = lane; i < K; i += 32) {
            float v = w[i];
#pragma unroll
            for (int c = 0; c < B; ++c) {
                acc[c] = fmaf(v, x[(size_t)c * K + i], acc[c]);
            }
        }
    }
}

template <int B>
__device__ __forceinline__ void dot_f16(const uint8_t* __restrict__ row, const float* __restrict__ x, int K,
                                        int lane, float (&acc)[B]) {
    const bool aligned = ((((uintptr_t)row) & 3u) == 0) && ((((uintptr_t)x) & 7u) == 0) && ((K & 1) == 0);
    if (aligned) {
        const __half2* w2 = reinterpret_cast<const __half2*>(row);
        const int n2 = K >> 1;
        for (int i = lane; i < n2; i += 32) {
            float2 f = __half22float2(w2[i]);
#pragma unroll
            for (int c = 0; c < B; ++c) {
                float2 xv = reinterpret_cast<const float2*>(x + (size_t)c * K)[i];
                acc[c] = fmaf(f.x, xv.x, acc[c]);
                acc[c] = fmaf(f.y, xv.y, acc[c]);
            }
        }
    } else {
        const __half* w = reinterpret_cast<const __half*>(row);
        for (int i = lane; i < K; i += 32) {
            float v = __half2float(w[i]);
#pragma unroll
            for (int c = 0; c < B; ++c) {
                acc[c] = fmaf(v, x[(size_t)c * K + i], acc[c]);
            }
        }
    }
}

template <int B>
__device__ __forceinline__ void dot_bf16(const uint8_t* __restrict__ row, const float* __restrict__ x, int K,
                                         int lane, float (&acc)[B]) {
    const bool aligned = ((((uintptr_t)row) & 3u) == 0) && ((((uintptr_t)x) & 7u) == 0) && ((K & 1) == 0);
    if (aligned) {
        const uint32_t* w2 = reinterpret_cast<const uint32_t*>(row);
        const int n2 = K >> 1;
        for (int i = lane; i < n2; i += 32) {
            uint32_t u = w2[i];
            float f0 = __uint_as_float((u & 0xFFFFu) << 16);
            float f1 = __uint_as_float(u & 0xFFFF0000u);
#pragma unroll
            for (int c = 0; c < B; ++c) {
                float2 xv = reinterpret_cast<const float2*>(x + (size_t)c * K)[i];
                acc[c] = fmaf(f0, xv.x, acc[c]);
                acc[c] = fmaf(f1, xv.y, acc[c]);
            }
        }
    } else {
        const uint16_t* w = reinterpret_cast<const uint16_t*>(row);
        for (int i = lane; i < K; i += 32) {
            float v = __uint_as_float((uint32_t)w[i] << 16);
#pragma unroll
            for (int c = 0; c < B; ++c) {
                acc[c] = fmaf(v, x[(size_t)c * K + i], acc[c]);
            }
        }
    }
}

__device__ __forceinline__ void stage_copy(uint8_t* dst, const uint8_t* src, int nwords,
                                           int lane) {
    const uint32_t* s = reinterpret_cast<const uint32_t*>(src);
    uint32_t* d = reinterpret_cast<uint32_t*>(dst);
    for (int i = lane; i < nwords; i += 32) d[i] = s[i];
    __syncwarp();
}

__device__ __forceinline__ void stage_copy_u16(uint8_t* dst, const uint8_t* src,
                                               int nwords16, int lane) {
    const uint16_t* s = reinterpret_cast<const uint16_t*>(src);
    uint16_t* d = reinterpret_cast<uint16_t*>(dst);
    for (int i = lane; i < nwords16; i += 32) d[i] = s[i];
    __syncwarp();
}

__device__ __forceinline__ void unpack_sub(const uint8_t* __restrict__ sc, int s, float d, float dmin,
                                           float& scf, float& mnf) {
    int sm4 = s < 4 ? 0 : s - 4;
    int scv1 = sc[s] & 63;
    int mv1 = sc[s + 4] & 63;
    int scv2 = (sc[s + 4] & 0xF) | ((sc[sm4] >> 6) << 4);
    int mv2 = (sc[s + 4] >> 4) | ((sc[s] >> 6) << 4);
    int scv = s < 4 ? scv1 : scv2;
    int mv = s < 4 ? mv1 : mv2;
    scf = d * (float)scv;
    mnf = dmin * (float)mv;
}

template <int B>
__device__ __forceinline__ void q80_comp4(const uint8_t* buf, int kbase, const float* __restrict__ x,
                                          int K, int lane, float (&acc)[B]) {
    const int b = lane >> 3;
    const int r0 = (lane & 7) << 2;
    const uint8_t* blk = buf + b * 34;
    const float d = ld_half(*reinterpret_cast<const uint16_t*>(blk));
    const uint16_t w0 = *reinterpret_cast<const uint16_t*>(blk + 2 + r0);
    const uint16_t w1 = *reinterpret_cast<const uint16_t*>(blk + 4 + r0);
    const int k = kbase + (b << 5) + r0;
    const float q0 = d * (float)(int)(int8_t)(w0 & 0xFF);
    const float q1 = d * (float)(int)(int8_t)(w0 >> 8);
    const float q2 = d * (float)(int)(int8_t)(w1 & 0xFF);
    const float q3 = d * (float)(int)(int8_t)(w1 >> 8);
#pragma unroll
    for (int c = 0; c < B; ++c) {
        float4 xv = *reinterpret_cast<const float4*>(x + (size_t)c * K + k);
        acc[c] = fmaf(q0, xv.x, acc[c]);
        acc[c] = fmaf(q1, xv.y, acc[c]);
        acc[c] = fmaf(q2, xv.z, acc[c]);
        acc[c] = fmaf(q3, xv.w, acc[c]);
    }
}

template <int B>
__device__ __forceinline__ void dot_q8_0(uint8_t* stage, const uint8_t* __restrict__ row,
                                         const float* __restrict__ x, int K, int lane, float (&acc)[B]) {
    const int nb = K >> 5;
    int bi = 0;
    for (; bi + 4 <= nb; bi += 4) {
        stage_copy(stage, row + (size_t)bi * 34, 34, lane);
        q80_comp4<B>(stage, bi << 5, x, K, lane, acc);
        __syncwarp();
    }
    for (; bi < nb; ++bi) {
        stage_copy_u16(stage, row + (size_t)bi * 34, 17, lane);
        const float d = ld_half(*reinterpret_cast<const uint16_t*>(stage));
        const int8_t* qs = reinterpret_cast<const int8_t*>(stage + 2);
        const float w = d * (float)qs[lane];
        const int k = (bi << 5) + lane;
#pragma unroll
        for (int c = 0; c < B; ++c) acc[c] = fmaf(w, x[(size_t)c * K + k], acc[c]);
        __syncwarp();
    }
}

template <int B>
__device__ __forceinline__ void q4k_comp(const uint8_t* blk, int kbase, const float* __restrict__ x,
                                         int K, int lane, float (&acc)[B]) {
    const float d = ld_half(*reinterpret_cast<const uint16_t*>(blk));
    const float dmin = ld_half(*reinterpret_cast<const uint16_t*>(blk + 2));
    const uint8_t* sc = blk + 4;
    const int g = lane >> 3;
    float scf0, mnf0, scf1, mnf1;
    unpack_sub(sc, 2 * g, d, dmin, scf0, mnf0);
    unpack_sub(sc, 2 * g + 1, d, dmin, scf1, mnf1);
    const uint32_t qw = *reinterpret_cast<const uint32_t*>(blk + 16 + 4 * lane);
    const int k = kbase + (g << 6) + ((lane & 7) << 2);
    float qlo[4], qhi[4];
#pragma unroll
    for (int r = 0; r < 4; ++r) {
        uint32_t b = (qw >> (8 * r)) & 0xFF;
        qlo[r] = fmaf(scf0, (float)(b & 0xF), -mnf0);
        qhi[r] = fmaf(scf1, (float)(b >> 4), -mnf1);
    }
#pragma unroll
    for (int c = 0; c < B; ++c) {
        const float* xc = x + (size_t)c * K;
        float4 x0 = *reinterpret_cast<const float4*>(xc + k);
        float4 x1 = *reinterpret_cast<const float4*>(xc + k + 32);
        acc[c] = fmaf(qlo[0], x0.x, acc[c]);
        acc[c] = fmaf(qlo[1], x0.y, acc[c]);
        acc[c] = fmaf(qlo[2], x0.z, acc[c]);
        acc[c] = fmaf(qlo[3], x0.w, acc[c]);
        acc[c] = fmaf(qhi[0], x1.x, acc[c]);
        acc[c] = fmaf(qhi[1], x1.y, acc[c]);
        acc[c] = fmaf(qhi[2], x1.z, acc[c]);
        acc[c] = fmaf(qhi[3], x1.w, acc[c]);
    }
}

template <int B>
__device__ __forceinline__ void dot_q4_K(uint8_t* stage, const uint8_t* __restrict__ row,
                                         const float* __restrict__ x, int K, int lane, float (&acc)[B]) {
    const int nb = K >> 8;
    int bi = 0;
    for (; bi + 4 <= nb; bi += 4) {
        stage_copy(stage, row + (size_t)bi * 144, 4 * 36, lane);
#pragma unroll
        for (int u = 0; u < 4; ++u) q4k_comp<B>(stage + u * 144, (bi + u) << 8, x, K, lane, acc);
        __syncwarp();
    }
    for (; bi < nb; ++bi) {
        stage_copy(stage, row + (size_t)bi * 144, 36, lane);
        q4k_comp<B>(stage, bi << 8, x, K, lane, acc);
        __syncwarp();
    }
}

template <int B>
__device__ __forceinline__ void q5k_comp(const uint8_t* blk, int kbase, const float* __restrict__ x,
                                         int K, int lane, float (&acc)[B]) {
    const float d = ld_half(*reinterpret_cast<const uint16_t*>(blk));
    const float dmin = ld_half(*reinterpret_cast<const uint16_t*>(blk + 2));
    const uint8_t* sc = blk + 4;
    const int g = lane >> 3;
    float scf0, mnf0, scf1, mnf1;
    unpack_sub(sc, 2 * g, d, dmin, scf0, mnf0);
    unpack_sub(sc, 2 * g + 1, d, dmin, scf1, mnf1);
    const uint32_t qw = *reinterpret_cast<const uint32_t*>(blk + 48 + 4 * lane);
    const uint32_t hw = *reinterpret_cast<const uint32_t*>(blk + 16 + 4 * (lane & 7));
    const int shlo = 2 * g;
    const int shhi = 2 * g + 1;
    const int k = kbase + (g << 6) + ((lane & 7) << 2);
    float qlo[4], qhi[4];
#pragma unroll
    for (int r = 0; r < 4; ++r) {
        uint32_t b = (qw >> (8 * r)) & 0xFF;
        uint32_t hb = (hw >> (8 * r)) & 0xFF;
        qlo[r] = fmaf(scf0, (float)((b & 0xF) + (((hb >> shlo) & 1) << 4)), -mnf0);
        qhi[r] = fmaf(scf1, (float)((b >> 4) + (((hb >> shhi) & 1) << 4)), -mnf1);
    }
#pragma unroll
    for (int c = 0; c < B; ++c) {
        const float* xc = x + (size_t)c * K;
        float4 x0 = *reinterpret_cast<const float4*>(xc + k);
        float4 x1 = *reinterpret_cast<const float4*>(xc + k + 32);
        acc[c] = fmaf(qlo[0], x0.x, acc[c]);
        acc[c] = fmaf(qlo[1], x0.y, acc[c]);
        acc[c] = fmaf(qlo[2], x0.z, acc[c]);
        acc[c] = fmaf(qlo[3], x0.w, acc[c]);
        acc[c] = fmaf(qhi[0], x1.x, acc[c]);
        acc[c] = fmaf(qhi[1], x1.y, acc[c]);
        acc[c] = fmaf(qhi[2], x1.z, acc[c]);
        acc[c] = fmaf(qhi[3], x1.w, acc[c]);
    }
}

template <int B>
__device__ __forceinline__ void dot_q5_K(uint8_t* stage, const uint8_t* __restrict__ row,
                                         const float* __restrict__ x, int K, int lane, float (&acc)[B]) {
    const int nb = K >> 8;
    int bi = 0;
    for (; bi + 4 <= nb; bi += 4) {
        stage_copy(stage, row + (size_t)bi * 176, 4 * 44, lane);
#pragma unroll
        for (int u = 0; u < 4; ++u) q5k_comp<B>(stage + u * 176, (bi + u) << 8, x, K, lane, acc);
        __syncwarp();
    }
    for (; bi < nb; ++bi) {
        stage_copy(stage, row + (size_t)bi * 176, 44, lane);
        q5k_comp<B>(stage, bi << 8, x, K, lane, acc);
        __syncwarp();
    }
}

template <int B>
__device__ __forceinline__ void q6k_comp(const uint8_t* blk, int kbase, const float* __restrict__ x,
                                         int K, int lane, float (&acc)[B]) {
    const float d = ld_half(*reinterpret_cast<const uint16_t*>(blk + 208));
    const uint8_t* sc = blk + 192;
    const int h = lane >> 4;
    const int t15 = lane & 15;
    const int sq = t15 >> 2;
    const float s_lo = d * (float)(int8_t)sc[h * 8 + sq];
    const float s_hi = d * (float)(int8_t)sc[h * 8 + 4 + sq];
    const uint8_t* qlp = blk + 4 * lane;
    const uint32_t qlw = (uint32_t)(*reinterpret_cast<const uint16_t*>(qlp)) |
                         ((uint32_t)(*reinterpret_cast<const uint16_t*>(qlp + 2)) << 16);
    const uint8_t* qhp = blk + 128 + 32 * h + 4 * (t15 & 7);
    const uint32_t qhw = (uint32_t)(*reinterpret_cast<const uint16_t*>(qhp)) |
                         ((uint32_t)(*reinterpret_cast<const uint16_t*>(qhp + 2)) << 16);
    const int bshift = (t15 < 8) ? 0 : 2;
    const int e = (h << 7) + (t15 << 2);
    float qlo[4], qhi[4];
#pragma unroll
    for (int r = 0; r < 4; ++r) {
        uint32_t qb = (qlw >> (8 * r)) & 0xFF;
        uint32_t hb = (qhw >> (8 * r)) & 0xFF;
        int vl = (int)(qb & 0xF) + (((hb >> bshift) & 3) << 4) - 32;
        int vh = (int)(qb >> 4) + (((hb >> (bshift + 4)) & 3) << 4) - 32;
        qlo[r] = s_lo * (float)vl;
        qhi[r] = s_hi * (float)vh;
    }
    const int k = kbase + e;
#pragma unroll
    for (int c = 0; c < B; ++c) {
        const float* xc = x + (size_t)c * K;
        float4 x0 = *reinterpret_cast<const float4*>(xc + k);
        float4 x1 = *reinterpret_cast<const float4*>(xc + k + 64);
        acc[c] = fmaf(qlo[0], x0.x, acc[c]);
        acc[c] = fmaf(qlo[1], x0.y, acc[c]);
        acc[c] = fmaf(qlo[2], x0.z, acc[c]);
        acc[c] = fmaf(qlo[3], x0.w, acc[c]);
        acc[c] = fmaf(qhi[0], x1.x, acc[c]);
        acc[c] = fmaf(qhi[1], x1.y, acc[c]);
        acc[c] = fmaf(qhi[2], x1.z, acc[c]);
        acc[c] = fmaf(qhi[3], x1.w, acc[c]);
    }
}

template <int B>
__device__ __forceinline__ void dot_q6_K(uint8_t* stage, const uint8_t* __restrict__ row,
                                         const float* __restrict__ x, int K, int lane, float (&acc)[B]) {
    const int nb = K >> 8;
    int bi = 0;
    for (; bi + 4 <= nb; bi += 4) {
        stage_copy(stage, row + (size_t)bi * 210, 210, lane);
#pragma unroll
        for (int u = 0; u < 4; ++u) q6k_comp<B>(stage + u * 210, (bi + u) << 8, x, K, lane, acc);
        __syncwarp();
    }
    for (; bi < nb; ++bi) {
        stage_copy_u16(stage, row + (size_t)bi * 210, 105, lane);
        q6k_comp<B>(stage, bi << 8, x, K, lane, acc);
        __syncwarp();
    }
}

template <int B>
__device__ __forceinline__ void iq4nl_pair(const uint8_t* buf, int kbase, const float* __restrict__ x,
                                           int K, int lane, const float* __restrict__ tab, float (&acc)[B]) {
    const int sub = lane >> 4;
    const int j = lane & 15;
    const uint8_t* b = buf + 18 * sub;
    const float d = ld_half(*reinterpret_cast<const uint16_t*>(b));
    const uint8_t qb = b[2 + j];
    const float w0 = d * tab[qb & 0xF];
    const float w1 = d * tab[qb >> 4];
    const int k = kbase + (sub << 5) + j;
#pragma unroll
    for (int c = 0; c < B; ++c) {
        const float* xc = x + (size_t)c * K;
        acc[c] = fmaf(w0, xc[k], acc[c]);
        acc[c] = fmaf(w1, xc[k + 16], acc[c]);
    }
}

template <int B>
__device__ __forceinline__ void dot_iq4_nl(uint8_t* stage, const uint8_t* __restrict__ row,
                                           const float* __restrict__ x, int K, int lane,
                                           const float* __restrict__ tab, float (&acc)[B]) {
    const int nb = K >> 5;
    int bi = 0;
    for (; bi + 4 <= nb; bi += 4) {
        stage_copy(stage, row + (size_t)bi * 18, 18, lane);
        iq4nl_pair<B>(stage, bi << 5, x, K, lane, tab, acc);
        iq4nl_pair<B>(stage + 36, (bi + 2) << 5, x, K, lane, tab, acc);
        __syncwarp();
    }
    for (; bi < nb; ++bi) {
        stage_copy_u16(stage, row + (size_t)bi * 18, 9, lane);
        const float d = ld_half(*reinterpret_cast<const uint16_t*>(stage));
        const uint8_t qb = stage[2 + (lane & 15)];
        const int idx = (lane < 16) ? (qb & 0xF) : (qb >> 4);
        const float w = d * tab[idx];
        const int k = (bi << 5) + lane;
#pragma unroll
        for (int c = 0; c < B; ++c) acc[c] = fmaf(w, x[(size_t)c * K + k], acc[c]);
        __syncwarp();
    }
}

template <int B>
__device__ __forceinline__ void iq4xs_comp(const uint8_t* blk, int kbase, const float* __restrict__ x,
                                           int K, int lane, const float* __restrict__ tab, float (&acc)[B]) {
    const float d = ld_half(*reinterpret_cast<const uint16_t*>(blk));
    const uint32_t sh = *reinterpret_cast<const uint16_t*>(blk + 2);
    const uint32_t sl = *reinterpret_cast<const uint32_t*>(blk + 4);
    const int ib = lane >> 2;
    int ls = (int)(((sl >> (8 * (ib >> 1))) >> (4 * (ib & 1))) & 0xF);
    ls |= (int)(((sh >> (2 * ib)) & 3) << 4);
    const float dl = d * (float)(ls - 32);
    const uint32_t qw = *reinterpret_cast<const uint32_t*>(blk + 8 + 4 * lane);
    const int k = kbase + (ib << 5) + ((lane & 3) << 2);
    float qlo[4], qhi[4];
#pragma unroll
    for (int r = 0; r < 4; ++r) {
        uint32_t b = (qw >> (8 * r)) & 0xFF;
        qlo[r] = dl * tab[b & 0xF];
        qhi[r] = dl * tab[b >> 4];
    }
#pragma unroll
    for (int c = 0; c < B; ++c) {
        const float* xc = x + (size_t)c * K;
        float4 x0 = *reinterpret_cast<const float4*>(xc + k);
        float4 x1 = *reinterpret_cast<const float4*>(xc + k + 16);
        acc[c] = fmaf(qlo[0], x0.x, acc[c]);
        acc[c] = fmaf(qlo[1], x0.y, acc[c]);
        acc[c] = fmaf(qlo[2], x0.z, acc[c]);
        acc[c] = fmaf(qlo[3], x0.w, acc[c]);
        acc[c] = fmaf(qhi[0], x1.x, acc[c]);
        acc[c] = fmaf(qhi[1], x1.y, acc[c]);
        acc[c] = fmaf(qhi[2], x1.z, acc[c]);
        acc[c] = fmaf(qhi[3], x1.w, acc[c]);
    }
}

template <int B>
__device__ __forceinline__ void dot_iq4_xs(uint8_t* stage, const uint8_t* __restrict__ row,
                                           const float* __restrict__ x, int K, int lane,
                                           const float* __restrict__ tab, float (&acc)[B]) {
    const int nb = K >> 8;
    int bi = 0;
    for (; bi + 4 <= nb; bi += 4) {
        stage_copy(stage, row + (size_t)bi * 136, 4 * 34, lane);
#pragma unroll
        for (int u = 0; u < 4; ++u) iq4xs_comp<B>(stage + u * 136, (bi + u) << 8, x, K, lane, tab, acc);
        __syncwarp();
    }
    for (; bi < nb; ++bi) {
        stage_copy(stage, row + (size_t)bi * 136, 34, lane);
        iq4xs_comp<B>(stage, bi << 8, x, K, lane, tab, acc);
        __syncwarp();
    }
}

template <int T>
struct StageBytes {
    static constexpr int value = T == T_Q8_0 ? 4 * 34
                               : T == T_IQ4_NL ? 4 * 18
                               : T == T_Q4_K ? 4 * 144
                               : T == T_Q5_K ? 4 * 176
                               : T == T_Q6_K ? 4 * 210
                               : T == T_IQ4_XS ? 4 * 136
                               : 4;
};

template <int T, int B>
__device__ __forceinline__ void dot_row(uint8_t* stage, const uint8_t* __restrict__ row,
                                        const float* __restrict__ x, int K, int lane,
                                        const float* __restrict__ tab, float (&acc)[B]) {
    if constexpr (T == T_F32) {
        dot_f32<B>(row, x, K, lane, acc);
    } else if constexpr (T == T_F16) {
        dot_f16<B>(row, x, K, lane, acc);
    } else if constexpr (T == T_BF16) {
        dot_bf16<B>(row, x, K, lane, acc);
    } else if constexpr (T == T_Q8_0) {
        dot_q8_0<B>(stage, row, x, K, lane, acc);
    } else if constexpr (T == T_Q4_K) {
        dot_q4_K<B>(stage, row, x, K, lane, acc);
    } else if constexpr (T == T_Q5_K) {
        dot_q5_K<B>(stage, row, x, K, lane, acc);
    } else if constexpr (T == T_Q6_K) {
        dot_q6_K<B>(stage, row, x, K, lane, acc);
    } else if constexpr (T == T_IQ4_NL) {
        dot_iq4_nl<B>(stage, row, x, K, lane, tab, acc);
    } else if constexpr (T == T_IQ4_XS) {
        dot_iq4_xs<B>(stage, row, x, K, lane, tab, acc);
    }
}

template <int T, int B, bool SMEM>
__global__ void __launch_bounds__(QK_THREADS) k_gemv(const void* __restrict__ w, const float* __restrict__ xg,
                                                     float* __restrict__ y, int K, int N, size_t row_bytes) {
    __shared__ float tab[16];
    __shared__ __align__(16) uint8_t stage[QK_WARPS][StageBytes<T>::value];
    extern __shared__ __align__(16) float sx[];
    if constexpr (T == T_IQ4_NL || T == T_IQ4_XS) {
        if (threadIdx.x < 16) tab[threadIdx.x] = k_iq4nl_f[threadIdx.x];
    }
    const float* x = xg;
    if constexpr (SMEM) {
        const int n = K * B;
        for (int i = threadIdx.x; i < n; i += QK_THREADS) sx[i] = xg[i];
        x = sx;
    }
    if constexpr (SMEM || T == T_IQ4_NL || T == T_IQ4_XS) {
        __syncthreads();
    }
    const int lane = threadIdx.x & 31;
    const int warp = blockIdx.x * QK_WARPS + (threadIdx.x >> 5);
    if (warp >= N) return;
    const uint8_t* row = reinterpret_cast<const uint8_t*>(w) + (size_t)warp * row_bytes;
    uint8_t* mystage = stage[threadIdx.x >> 5];
    float acc[B];
#pragma unroll
    for (int c = 0; c < B; ++c) acc[c] = 0.0f;
    dot_row<T, B>(mystage, row, x, K, lane, tab, acc);
    warp_reduce_b<B>(acc);
    if (lane == 0) {
#pragma unroll
        for (int c = 0; c < B; ++c) y[(size_t)c * N + warp] = acc[c];
    }
}

#define HC_DOWN_G 32
#define HC_DOWN_GB (HC_DOWN_G * 34)

__device__ __forceinline__ float hc_sig(float x) {
    return 1.0f / (1.0f + expf(-x));
}

__global__ void __launch_bounds__(QK_THREADS) k_hc_down(const void* __restrict__ w,
        const float* __restrict__ res, const float* __restrict__ gamma,
        float* __restrict__ xn_out, float* __restrict__ r_out,
        int K, int N, int ne, int hcu, float eps, size_t row_bytes) {
    extern __shared__ __align__(16) float sx[];
    __shared__ __align__(16) uint8_t stage[QK_WARPS][HC_DOWN_GB];
    __shared__ float red[QK_WARPS][8];
    __shared__ float rr[8];
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int n4 = K >> 2;
    const float4* res4 = reinterpret_cast<const float4*>(res);
    float4* sx4 = reinterpret_cast<float4*>(sx);
    for (int i = tid; i < n4; i += QK_THREADS) sx4[i] = res4[i];
    __syncthreads();
    for (int s = 0; s < hcu; ++s) {
        const int base = s * ne;
        float ss = 0.0f;
        for (int i = tid; i < ne; i += QK_THREADS) {
            const float v = sx[base + i];
            ss += v * v;
        }
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) ss += __shfl_down_sync(0xffffffffu, ss, off);
        if (lane == 0) red[warp][s] = ss;
        __syncthreads();
        if (tid == 0) {
            float tot = 0.0f;
#pragma unroll
            for (int w2 = 0; w2 < QK_WARPS; ++w2) tot += red[w2][s];
            rr[s] = 1.0f / sqrtf(tot / (float)ne + eps);
        }
        __syncthreads();
        const float r = rr[s];
        for (int i = tid; i < ne; i += QK_THREADS) {
            sx[base + i] = sx[base + i] * r * gamma[base + i];
        }
        __syncthreads();
    }
    if (blockIdx.x == 0) {
        float4* xo4 = reinterpret_cast<float4*>(xn_out);
        for (int i = tid; i < n4; i += QK_THREADS) xo4[i] = sx4[i];
    }
    const int row = blockIdx.x * QK_WARPS + warp;
    if (row >= N) return;
    const int nb = K >> 5;
    const uint8_t* rp = reinterpret_cast<const uint8_t*>(w) + (size_t)row * row_bytes;
    uint8_t* buf = stage[warp];
    float acc[1];
    acc[0] = 0.0f;
    const int ngrp = nb / HC_DOWN_G;
    const int rem = nb - ngrp * HC_DOWN_G;
    if (ngrp > 0) {
        const uint4* src = reinterpret_cast<const uint4*>(rp);
        uint4 cur = src[lane];
        uint4 cur2 = src[32 + lane];
        uint4 cur3;
        if (lane < 4) cur3 = src[64 + lane];
        for (int gi = 0; gi < ngrp; ++gi) {
            uint4* d4 = reinterpret_cast<uint4*>(buf);
            d4[lane] = cur;
            d4[32 + lane] = cur2;
            if (lane < 4) d4[64 + lane] = cur3;
            __syncwarp();
            uint4 nxt;
            uint4 nxt2;
            uint4 nxt3;
            if (gi + 1 < ngrp) {
                const uint4* s2 = reinterpret_cast<const uint4*>(rp + (size_t)(gi + 1) * HC_DOWN_GB);
                nxt = s2[lane];
                nxt2 = s2[32 + lane];
                if (lane < 4) nxt3 = s2[64 + lane];
            }
            const int kb = gi * HC_DOWN_G * 32;
#pragma unroll
            for (int u = 0; u < 8; ++u) {
                q80_comp4<1>(buf + u * 136, kb + u * 128, sx, K, lane, acc);
            }
            cur = nxt;
            cur2 = nxt2;
            cur3 = nxt3;
            __syncwarp();
        }
    }
    if (rem > 0) {
        const int dblocks = ngrp * HC_DOWN_G;
        dot_q8_0<1>(buf, rp + (size_t)dblocks * 34, sx + dblocks * 32, rem * 32, lane, acc);
    }
    warp_reduce_b<1>(acc);
    if (lane == 0) r_out[row] = acc[0];
}

template <int T>
__global__ void __launch_bounds__(QK_THREADS) k_hc_up_mix(const void* __restrict__ w,
        const float* __restrict__ r_all, const float* __restrict__ xn,
        float* __restrict__ mixed, int K, int ne, int hcu, float inv_hc, size_t row_bytes,
        int has_inj) {
    __shared__ float tab[16];
    extern __shared__ __align__(16) uint8_t sraw[];
    if constexpr (T == T_IQ4_NL || T == T_IQ4_XS) {
        if (threadIdx.x < 16) tab[threadIdx.x] = k_iq4nl_f[threadIdx.x];
    }
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int OE = 16;
    const int e0 = blockIdx.x * OE;
    int no = ne - e0;
    if (no > OE) no = OE;
    if (no <= 0) return;
    const size_t kx = ((size_t)K + 3) & ~(size_t)3;
    float* slo = reinterpret_cast<float*>(sraw);
    uint8_t* srows = sraw + ((kx * 4 + 15) & ~(size_t)15);
    for (int i = tid; i < K; i += QK_THREADS) {
        const float v = r_all[i] * inv_hc;
        slo[i] = v / (1.0f + expf(-v));
    }
    const size_t cbytes = (size_t)no * row_bytes;
    const uint8_t* src0 = reinterpret_cast<const uint8_t*>(w) + (size_t)e0 * row_bytes;
    const size_t sstride = (size_t)ne * row_bytes;
    const bool vec = ((((uintptr_t)src0) & 15) == 0) && ((cbytes & 15) == 0) && ((sstride & 15) == 0);
    if (vec && hcu == 4) {
        const int n4 = (int)(cbytes >> 4);
        if (n4 <= QK_THREADS) {
            if (tid < n4) {
                const uint4* p0 = reinterpret_cast<const uint4*>(src0);
                const uint4* p1 = reinterpret_cast<const uint4*>(src0 + sstride);
                const uint4* p2 = reinterpret_cast<const uint4*>(src0 + 2 * sstride);
                const uint4* p3 = reinterpret_cast<const uint4*>(src0 + 3 * sstride);
                uint4 r0 = p0[tid];
                uint4 r1 = p1[tid];
                uint4 r2 = p2[tid];
                uint4 r3 = p3[tid];
                reinterpret_cast<uint4*>(srows)[tid] = r0;
                reinterpret_cast<uint4*>(srows + cbytes)[tid] = r1;
                reinterpret_cast<uint4*>(srows + 2 * cbytes)[tid] = r2;
                reinterpret_cast<uint4*>(srows + 3 * cbytes)[tid] = r3;
            }
        } else {
            for (int s = 0; s < hcu; ++s) {
                const uint4* p = reinterpret_cast<const uint4*>(src0 + (size_t)s * sstride);
                uint4* d = reinterpret_cast<uint4*>(srows + (size_t)s * cbytes);
                for (int i = tid; i < n4; i += QK_THREADS) d[i] = p[i];
            }
        }
    } else if (vec) {
        for (int s = 0; s < hcu; ++s) {
            const uint4* p = reinterpret_cast<const uint4*>(src0 + (size_t)s * sstride);
            uint4* d = reinterpret_cast<uint4*>(srows + (size_t)s * cbytes);
            const int n4 = (int)(cbytes >> 4);
            for (int i = tid; i < n4; i += QK_THREADS) d[i] = p[i];
        }
    } else {
        for (int s = 0; s < hcu; ++s) {
            const uint8_t* src = src0 + (size_t)s * sstride;
            uint8_t* dst = srows + (size_t)s * cbytes;
            for (size_t i = (size_t)tid; i < cbytes; i += QK_THREADS) dst[i] = src[i];
        }
    }
    __syncthreads();
    const int OPW = OE / QK_WARPS;
    if (has_inj && blockIdx.x == 0 && tid < hcu) {
        mixed[ne + tid] = r_all[K + tid] * inv_hc;
    }
    for (int j = 0; j < OPW; ++j) {
        const int lj = warp * OPW + j;
        if (lj >= no) continue;
        const int e = e0 + lj;
        float mixv = 0.0f;
        for (int s = 0; s < hcu; ++s) {
            const uint8_t* rowp = srows + (size_t)s * cbytes + (size_t)lj * row_bytes;
            float acc[1];
            acc[0] = 0.0f;
            if constexpr (T == T_Q6_K) {
                const int nb = K >> 8;
                for (int b = 0; b < nb; ++b) {
                    q6k_comp<1>(rowp + (size_t)b * 210, b << 8, slo, K, lane, acc);
                }
            } else {
                const int nb = K >> 5;
                int b = 0;
                for (; b + 4 <= nb; b += 4) {
                    q80_comp4<1>(rowp + (size_t)b * 34, b << 5, slo, K, lane, acc);
                }
                for (; b < nb; ++b) {
                    const uint8_t* blk = rowp + (size_t)b * 34;
                    const float d = ld_half(*reinterpret_cast<const uint16_t*>(blk));
                    const int8_t* qs = reinterpret_cast<const int8_t*>(blk + 2);
                    acc[0] = fmaf(d * (float)qs[lane], slo[(b << 5) + lane], acc[0]);
                }
            }
            float a = acc[0];
#pragma unroll
            for (int off = 16; off > 0; off >>= 1) a += __shfl_down_sync(0xffffffffu, a, off);
            if (lane == 0) mixv += xn[(size_t)s * ne + e] * hc_sig(a);
        }
        if (lane == 0) mixed[e] = mixv * inv_hc;
    }
}

__global__ void __launch_bounds__(QK_THREADS) k_hc_norm_batch(const float* __restrict__ res,
        const float* __restrict__ gamma, float* __restrict__ xn,
        int ne, int hcu, float eps) {
    const int s = blockIdx.x;
    const int t = blockIdx.y;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    __shared__ float red[QK_WARPS];
    const size_t off = (size_t)t * (size_t)(ne * hcu) + (size_t)s * (size_t)ne;
    const float* rp = res + off;
    const float* gp = gamma + (size_t)s * ne;
    float* xp = xn + off;
    float ss = 0.0f;
    for (int i = tid; i < ne; i += QK_THREADS) {
        const float v = rp[i];
        ss += v * v;
    }
#pragma unroll
    for (int d = 16; d > 0; d >>= 1) ss += __shfl_down_sync(0xffffffffu, ss, d);
    if (lane == 0) red[warp] = ss;
    __syncthreads();
    float tot = 0.0f;
#pragma unroll
    for (int w = 0; w < QK_WARPS; ++w) tot += red[w];
    const float rr = 1.0f / sqrtf(tot / (float)ne + eps);
    for (int i = tid; i < ne; i += QK_THREADS) {
        xp[i] = rp[i] * rr * gp[i];
    }
}

int qk_hc_norm_batch(const float* res, const float* gamma, float* xn, int ne, int hcu, float eps, int nt) {
    if (!res || !gamma || !xn || ne <= 0 || hcu <= 0 || hcu > 8 || nt <= 0) return -1;
    dim3 grid((unsigned)hcu, (unsigned)nt);
    k_hc_norm_batch<<<grid, QK_THREADS>>>(res, gamma, xn, ne, hcu, eps);
    cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        cudaGetLastError();
        return -2;
    }
    return 0;
}

static void hc_carveout_once(void) {
    static int done = 0;
    if (!done) {
        done = 1;
        cudaFuncSetAttribute(k_hc_down, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
    }
}

int qk_hc_down(uint64_t w, const float* res, const float* gamma, float* xn_out, float* r_out,
               int K, int N, int ne, int hcu, float eps) {
    if (w == 0 || !res || !gamma || !xn_out || !r_out) return -1;
    if (K <= 0 || (K & 3) != 0 || N <= 0 || ne <= 0 || hcu <= 0 || hcu > 8) return -1;
    if ((long long)ne * (long long)hcu != (long long)K) return -1;
    if ((K & 255) != 0 || (w & 15u) != 0) return -1;
    const size_t rb = (size_t)(K >> 5) * 34;
    const size_t smem = (size_t)K * sizeof(float);
    if (smem > 45056) return -1;
    hc_carveout_once();
    k_hc_down<<<(N + QK_WARPS - 1) / QK_WARPS, QK_THREADS, smem>>>(
        (const void*)(uintptr_t)w, res, gamma, xn_out, r_out, K, N, ne, hcu, eps, rb);
    cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        cudaGetLastError();
        return -2;
    }
    return 0;
}

int qk_hc_up_mix(int ggml_type, uint64_t w, const float* r_all, const float* xn, float* mixed,
                 int K, int ne, int hcu, float inv_hc, int has_inj) {
    if (w == 0 || !r_all || !xn || !mixed) return -1;
    if (K <= 0 || K > 512 || ne <= 0 || hcu <= 0 || hcu > 8 || (ne & 31) != 0) return -1;
    if ((w & 15u) != 0) return -1;
    size_t rb = 0;
    if (ggml_type == T_Q8_0) {
        if ((K & 31) != 0) return -1;
        rb = (size_t)(K >> 5) * 34;
    } else if (ggml_type == T_Q6_K) {
        if ((K & 255) != 0) return -1;
        rb = (size_t)(K >> 8) * 210;
    } else {
        return -1;
    }
    const int OE = 16;
    const int no = ne < OE ? ne : OE;
    const size_t kx = ((size_t)K + 3) & ~(size_t)3;
    const size_t smem = ((kx * 4 + 15) & ~(size_t)15) + (size_t)hcu * (size_t)no * rb;
    if (smem > 45056) return -1;
    dim3 grid((ne + OE - 1) / OE);
    if (ggml_type == T_Q8_0) {
        k_hc_up_mix<T_Q8_0><<<grid, QK_THREADS, smem>>>(
            (const void*)(uintptr_t)w, r_all, xn, mixed, K, ne, hcu, inv_hc, rb, has_inj);
    } else {
        k_hc_up_mix<T_Q6_K><<<grid, QK_THREADS, smem>>>(
            (const void*)(uintptr_t)w, r_all, xn, mixed, K, ne, hcu, inv_hc, rb, has_inj);
    }
    cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        cudaGetLastError();
        return -2;
    }
    return 0;
}

template <int T, int B>
__global__ void __launch_bounds__(QK_THREADS) k_hc_up_mix_batch(const void* __restrict__ w,
        const float* __restrict__ r_all, const float* __restrict__ xn,
        float* __restrict__ mixed, float* __restrict__ inject,
        int K, int ne, int hcu, float inv_hc, size_t row_bytes, int nd, int has_inj) {
    __shared__ float tab[16];
    extern __shared__ __align__(16) uint8_t sraw[];
    if constexpr (T == T_IQ4_NL || T == T_IQ4_XS) {
        if (threadIdx.x < 16) tab[threadIdx.x] = k_iq4nl_f[threadIdx.x];
    }
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int OE = 16;
    const int e0 = blockIdx.x * OE;
    int no = ne - e0;
    if (no > OE) no = OE;
    if (no <= 0) return;
    const size_t kx = ((size_t)K + 3) & ~(size_t)3;
    float* slo = reinterpret_cast<float*>(sraw);
    uint8_t* srows = sraw + ((kx * (size_t)B * 4 + 15) & ~(size_t)15);
    for (int i = tid; i < B * K; i += QK_THREADS) {
        const int c = i / K;
        const int j = i - c * K;
        const float v = r_all[(size_t)c * (size_t)nd + j] * inv_hc;
        slo[i] = v / (1.0f + expf(-v));
    }
    const size_t cbytes = (size_t)no * row_bytes;
    const uint8_t* src0 = reinterpret_cast<const uint8_t*>(w) + (size_t)e0 * row_bytes;
    const size_t sstride = (size_t)ne * row_bytes;
    const bool vec = ((((uintptr_t)src0) & 15) == 0) && ((cbytes & 15) == 0) && ((sstride & 15) == 0);
    if (vec && hcu == 4) {
        const int n4 = (int)(cbytes >> 4);
        if (n4 <= QK_THREADS) {
            if (tid < n4) {
                const uint4* p0 = reinterpret_cast<const uint4*>(src0);
                const uint4* p1 = reinterpret_cast<const uint4*>(src0 + sstride);
                const uint4* p2 = reinterpret_cast<const uint4*>(src0 + 2 * sstride);
                const uint4* p3 = reinterpret_cast<const uint4*>(src0 + 3 * sstride);
                uint4 r0 = p0[tid];
                uint4 r1 = p1[tid];
                uint4 r2 = p2[tid];
                uint4 r3 = p3[tid];
                reinterpret_cast<uint4*>(srows)[tid] = r0;
                reinterpret_cast<uint4*>(srows + cbytes)[tid] = r1;
                reinterpret_cast<uint4*>(srows + 2 * cbytes)[tid] = r2;
                reinterpret_cast<uint4*>(srows + 3 * cbytes)[tid] = r3;
            }
        } else {
            for (int s = 0; s < hcu; ++s) {
                const uint4* p = reinterpret_cast<const uint4*>(src0 + (size_t)s * sstride);
                uint4* d = reinterpret_cast<uint4*>(srows + (size_t)s * cbytes);
                for (int i = tid; i < n4; i += QK_THREADS) d[i] = p[i];
            }
        }
    } else if (vec) {
        for (int s = 0; s < hcu; ++s) {
            const uint4* p = reinterpret_cast<const uint4*>(src0 + (size_t)s * sstride);
            uint4* d = reinterpret_cast<uint4*>(srows + (size_t)s * cbytes);
            const int n4 = (int)(cbytes >> 4);
            for (int i = tid; i < n4; i += QK_THREADS) d[i] = p[i];
        }
    } else {
        for (int s = 0; s < hcu; ++s) {
            const uint8_t* src = src0 + (size_t)s * sstride;
            uint8_t* dst = srows + (size_t)s * cbytes;
            for (size_t i = (size_t)tid; i < cbytes; i += QK_THREADS) dst[i] = src[i];
        }
    }
    __syncthreads();
    const int OPW = OE / QK_WARPS;
    if (has_inj && blockIdx.x == 0 && tid < hcu) {
        for (int c = 0; c < B; ++c) {
            inject[(size_t)c * hcu + tid] = r_all[(size_t)c * (size_t)nd + K + tid] * inv_hc;
        }
    }
    for (int j = 0; j < OPW; ++j) {
        const int lj = warp * OPW + j;
        if (lj >= no) continue;
        const int e = e0 + lj;
        float mixv[B];
#pragma unroll
        for (int c = 0; c < B; ++c) mixv[c] = 0.0f;
        for (int s = 0; s < hcu; ++s) {
            const uint8_t* rowp = srows + (size_t)s * cbytes + (size_t)lj * row_bytes;
            float acc[B];
#pragma unroll
            for (int c = 0; c < B; ++c) acc[c] = 0.0f;
            if constexpr (T == T_Q6_K) {
                const int nb = K >> 8;
                for (int b = 0; b < nb; ++b) {
                    q6k_comp<B>(rowp + (size_t)b * 210, b << 8, slo, K, lane, acc);
                }
            } else {
                const int nb = K >> 5;
                int b = 0;
                for (; b + 4 <= nb; b += 4) {
                    q80_comp4<B>(rowp + (size_t)b * 34, b << 5, slo, K, lane, acc);
                }
                for (; b < nb; ++b) {
                    const uint8_t* blk = rowp + (size_t)b * 34;
                    const float d = ld_half(*reinterpret_cast<const uint16_t*>(blk));
                    const int8_t* qs = reinterpret_cast<const int8_t*>(blk + 2);
                    const int kk = (b << 5) + lane;
#pragma unroll
                    for (int c = 0; c < B; ++c) {
                        acc[c] = fmaf(d * (float)qs[lane], slo[(size_t)c * K + kk], acc[c]);
                    }
                }
            }
            warp_reduce_b<B>(acc);
            if (lane == 0) {
#pragma unroll
                for (int c = 0; c < B; ++c) {
                    mixv[c] += xn[(size_t)c * (size_t)(ne * hcu) + (size_t)s * ne + e] * hc_sig(acc[c]);
                }
            }
        }
        if (lane == 0) {
#pragma unroll
            for (int c = 0; c < B; ++c) {
                mixed[(size_t)c * ne + e] = mixv[c] * inv_hc;
            }
        }
    }
}

template <int T, int B>
static void launch_hc_up_batch_g(const void* w, const float* r_all, const float* xn, float* mixed,
                                 float* inject, int K, int ne, int hcu, float inv_hc,
                                 size_t rb, int nd, int has_inj, size_t smem, int grid) {
    k_hc_up_mix_batch<T, B><<<grid, QK_THREADS, smem>>>(w, r_all, xn, mixed, inject, K, ne, hcu,
                                                       inv_hc, rb, nd, has_inj);
}

template <int T>
static int launch_hc_up_batch(const void* w, const float* r_all, const float* xn, float* mixed,
                              float* inject, int K, int ne, int hcu, float inv_hc,
                              size_t rb, int nd, int has_inj, int nt) {
    const int OE = 16;
    const int no = ne < OE ? ne : OE;
    const size_t kx = ((size_t)K + 3) & ~(size_t)3;
    const int grid = (ne + OE - 1) / OE;
    for (int t0 = 0; t0 < nt; t0 += 8) {
        int b = nt - t0;
        if (b > 8) b = 8;
        const size_t smem = ((kx * (size_t)b * 4 + 15) & ~(size_t)15) + (size_t)hcu * (size_t)no * rb;
        if (smem > 45056) return -1;
        const float* rp = r_all + (size_t)t0 * (size_t)nd;
        const float* xp = xn + (size_t)t0 * (size_t)(ne * hcu);
        float* mp = mixed + (size_t)t0 * (size_t)ne;
        float* ip = has_inj ? inject + (size_t)t0 * hcu : NULL;
        switch (b) {
            case 1: launch_hc_up_batch_g<T, 1>(w, rp, xp, mp, ip, K, ne, hcu, inv_hc, rb, nd, has_inj, smem, grid); break;
            case 2: launch_hc_up_batch_g<T, 2>(w, rp, xp, mp, ip, K, ne, hcu, inv_hc, rb, nd, has_inj, smem, grid); break;
            case 3: launch_hc_up_batch_g<T, 3>(w, rp, xp, mp, ip, K, ne, hcu, inv_hc, rb, nd, has_inj, smem, grid); break;
            case 4: launch_hc_up_batch_g<T, 4>(w, rp, xp, mp, ip, K, ne, hcu, inv_hc, rb, nd, has_inj, smem, grid); break;
            case 5: launch_hc_up_batch_g<T, 5>(w, rp, xp, mp, ip, K, ne, hcu, inv_hc, rb, nd, has_inj, smem, grid); break;
            case 6: launch_hc_up_batch_g<T, 6>(w, rp, xp, mp, ip, K, ne, hcu, inv_hc, rb, nd, has_inj, smem, grid); break;
            case 7: launch_hc_up_batch_g<T, 7>(w, rp, xp, mp, ip, K, ne, hcu, inv_hc, rb, nd, has_inj, smem, grid); break;
            default: launch_hc_up_batch_g<T, 8>(w, rp, xp, mp, ip, K, ne, hcu, inv_hc, rb, nd, has_inj, smem, grid); break;
        }
    }
    return 0;
}

int qk_hc_up_mix_batch(int ggml_type, uint64_t w, const float* r_all, const float* xn, float* mixed,
                       float* inject, int K, int ne, int hcu, float inv_hc, int nd, int nt, int has_inj) {
    if (w == 0 || !r_all || !xn || !mixed) return -1;
    if (has_inj && !inject) return -1;
    if (K <= 0 || K > 512 || ne <= 0 || hcu <= 0 || hcu > 8 || (ne & 31) != 0) return -1;
    if (nt <= 0 || nd < K + (has_inj ? hcu : 0)) return -1;
    if ((w & 15u) != 0) return -1;
    size_t rb = 0;
    if (ggml_type == T_Q8_0) {
        if ((K & 31) != 0) return -1;
        rb = (size_t)(K >> 5) * 34;
    } else if (ggml_type == T_Q6_K) {
        if ((K & 255) != 0) return -1;
        rb = (size_t)(K >> 8) * 210;
    } else {
        return -1;
    }
    int rc = 0;
    if (ggml_type == T_Q8_0) {
        rc = launch_hc_up_batch<T_Q8_0>((const void*)(uintptr_t)w, r_all, xn, mixed, inject, K, ne, hcu,
                                        inv_hc, rb, nd, has_inj, nt);
    } else {
        rc = launch_hc_up_batch<T_Q6_K>((const void*)(uintptr_t)w, r_all, xn, mixed, inject, K, ne, hcu,
                                        inv_hc, rb, nd, has_inj, nt);
    }
    if (rc != 0) return rc;
    cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        cudaGetLastError();
        return -2;
    }
    return 0;
}

static int g_inited = 0;

int qk_init(void) {
    int nd = 0;
    cudaError_t e = cudaGetDeviceCount(&nd);
    if (e != cudaSuccess || nd <= 0) {
        cudaGetLastError();
        return -1;
    }
    if (cudaSetDevice(0) != cudaSuccess) return -1;
    if (cudaFree(0) != cudaSuccess) return -1;
    g_inited = 1;
    return 0;
}

void qk_shutdown(void) {
    qk_shim_core_shutdown();
    qk_shim2_shutdown();
    qk_shim_dp4a_shutdown();
    qk_phase2_shutdown();
    qk_dp4a_shutdown();
    qk_hc_r7_shutdown();
    cudaDeviceReset();
    g_inited = 0;
}

int qk_alloc(uint64_t* out, uint64_t bytes) {
    if (!out || bytes == 0) return -1;
    void* p = NULL;
    if (cudaMalloc(&p, (size_t)bytes) != cudaSuccess) {
        cudaGetLastError();
        return -2;
    }
    *out = (uint64_t)(uintptr_t)p;
    return 0;
}

int qk_free(uint64_t p) {
    if (p == 0) return 0;
    if (cudaFree((void*)(uintptr_t)p) != cudaSuccess) {
        cudaGetLastError();
        return -2;
    }
    return 0;
}

int qk_upload(uint64_t dst, const void* src, size_t nbytes) {
    if (dst == 0 || !src || nbytes == 0) return -1;
    if (cudaMemcpy((void*)(uintptr_t)dst, src, nbytes, cudaMemcpyHostToDevice) != cudaSuccess) {
        cudaGetLastError();
        return -2;
    }
    return 0;
}

int qk_download(void* dst, uint64_t src, size_t nbytes) {
    if (!dst || src == 0 || nbytes == 0) return -1;
    if (cudaMemcpy(dst, (const void*)(uintptr_t)src, nbytes, cudaMemcpyDeviceToHost) != cudaSuccess) {
        cudaGetLastError();
        return -2;
    }
    return 0;
}

int qk_sync(void) {
    if (cudaDeviceSynchronize() != cudaSuccess) {
        cudaGetLastError();
        return -2;
    }
    return 0;
}

static int row_bytes_of(int type, int K, size_t* rb) {
    if (K <= 0) return -1;
    switch (type) {
        case T_F32:
            *rb = (size_t)K * 4;
            return 0;
        case T_F16:
        case T_BF16:
            *rb = (size_t)K * 2;
            return 0;
        case T_Q8_0:
            if (K & 31) return -1;
            *rb = (size_t)(K >> 5) * 34;
            return 0;
        case T_IQ4_NL:
            if (K & 31) return -1;
            *rb = (size_t)(K >> 5) * 18;
            return 0;
        case T_Q4_K:
            if (K & 255) return -1;
            *rb = (size_t)(K >> 8) * 144;
            return 0;
        case T_Q5_K:
            if (K & 255) return -1;
            *rb = (size_t)(K >> 8) * 176;
            return 0;
        case T_Q6_K:
            if (K & 255) return -1;
            *rb = (size_t)(K >> 8) * 210;
            return 0;
        case T_IQ4_XS:
            if (K & 255) return -1;
            *rb = (size_t)(K >> 8) * 136;
            return 0;
        default:
            return -1;
    }
}

size_t qk_row_bytes(int ggml_type, int K) {
    size_t rb = 0;
    if (row_bytes_of(ggml_type, K, &rb) != 0) return 0;
    return rb;
}

template <int T, int B>
static int launch_tb(const void* w, const float* x, float* y, int K, int N, size_t rb, size_t smem, dim3 grid) {
    if (smem > 0) {
        k_gemv<T, B, true><<<grid, QK_THREADS, smem>>>(w, x, y, K, N, rb);
    } else {
        k_gemv<T, B, false><<<grid, QK_THREADS>>>(w, x, y, K, N, rb);
    }
    return 0;
}

template <int T>
static int launch_b(const void* w, const float* x, float* y, int K, int N, size_t rb, int nb) {
    dim3 grid((N + QK_WARPS - 1) / QK_WARPS);
    const size_t smem_need = (size_t)K * (size_t)nb * sizeof(float);
    const size_t smem = smem_need <= 32768 ? smem_need : 0;
    switch (nb) {
        case 1: return launch_tb<T, 1>(w, x, y, K, N, rb, smem, grid);
        case 2: return launch_tb<T, 2>(w, x, y, K, N, rb, smem, grid);
        case 3: return launch_tb<T, 3>(w, x, y, K, N, rb, smem, grid);
        case 4: return launch_tb<T, 4>(w, x, y, K, N, rb, smem, grid);
        case 5: return launch_tb<T, 5>(w, x, y, K, N, rb, smem, grid);
        case 6: return launch_tb<T, 6>(w, x, y, K, N, rb, smem, grid);
        case 7: return launch_tb<T, 7>(w, x, y, K, N, rb, smem, grid);
        case 8: return launch_tb<T, 8>(w, x, y, K, N, rb, smem, grid);
        default: return -1;
    }
}

static int launch_typed(int type, const void* w, const float* x, float* y, int K, int N, size_t rb, int nb) {
    switch (type) {
        case T_F32: return launch_b<T_F32>(w, x, y, K, N, rb, nb);
        case T_F16: return launch_b<T_F16>(w, x, y, K, N, rb, nb);
        case T_BF16: return launch_b<T_BF16>(w, x, y, K, N, rb, nb);
        case T_Q8_0: return launch_b<T_Q8_0>(w, x, y, K, N, rb, nb);
        case T_Q4_K: return launch_b<T_Q4_K>(w, x, y, K, N, rb, nb);
        case T_Q5_K: return launch_b<T_Q5_K>(w, x, y, K, N, rb, nb);
        case T_Q6_K: return launch_b<T_Q6_K>(w, x, y, K, N, rb, nb);
        case T_IQ4_NL: return launch_b<T_IQ4_NL>(w, x, y, K, N, rb, nb);
        case T_IQ4_XS: return launch_b<T_IQ4_XS>(w, x, y, K, N, rb, nb);
        default: return -1;
    }
}

static int gemv_common(int ggml_type, uint64_t w, int K, int N, const float* x, size_t nx, int batch,
                       float* y, size_t ny) {
    if (!g_inited) return 3;
    if (w == 0 || x == NULL || y == NULL || K <= 0 || N < 0 || batch <= 0) return -1;
    if (nx < (size_t)K * (size_t)batch) return -1;
    if (ny < (size_t)N * (size_t)batch) return -1;
    size_t rb = 0;
    if (row_bytes_of(ggml_type, K, &rb) != 0) return -1;
    if (ggml_type != T_F32 && ggml_type != T_F16 && ggml_type != T_BF16 && (w & 15u) != 0) return -1;
    if (N == 0) return 0;
    const void* wptr = (const void*)(uintptr_t)w;
    int done = 0;
    while (done < batch) {
        int n = batch - done;
        if (n > 8) n = 8;
        int r = launch_typed(ggml_type, wptr, x + (size_t)done * K, y + (size_t)done * N, K, N, rb, n);
        if (r != 0) return r;
        done += n;
    }
    cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        cudaGetLastError();
        return -2;
    }
    return 0;
}

int qk_gemv(int ggml_type, uint64_t w, int K, int N, const float* x, size_t nx, float* y, size_t ny) {
    return gemv_common(ggml_type, w, K, N, x, nx, 1, y, ny);
}

int qk_gemv_batch(int ggml_type, uint64_t w, int K, int N, const float* x, size_t nx, int batch,
                  float* y, size_t ny) {
    return gemv_common(ggml_type, w, K, N, x, nx, batch, y, ny);
}