#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <emmintrin.h>
#include <math.h>
#include <stdint.h>
#include <stddef.h>
#include <string.h>

#include "qkernels.h"
#include "qshim_internal.h"
#include "qdp4a.h"

#define DQ_WARPS 8
#define DQ_THREADS (DQ_WARPS * 32)
#define DQ_SPLIT_MAX_WARPS 8
#define DQ_SPLIT_N_THRESHOLD 400

#define DT_Q8_0 8
#define DT_Q4_K 12
#define DT_Q5_K 13
#define DT_Q6_K 14
#define DT_IQ4_XS 23

static_assert(sizeof(qk_act_block) == 276, "qk_act_block layout");

/* One-time init guard shared by all dp4a entry points; cleared by
 * qk_dp4a_shutdown() (called from qk_shutdown()) so re-init works. */
static int g_dp4a_inited = 0;

static int dp4a_ensure_init(void) {
    if (g_dp4a_inited) return 0;
    if (qk_init() != 0) return 3;
    g_dp4a_inited = 1;
    return 0;
}

void qk_dp4a_shutdown(void) { g_dp4a_inited = 0; }

__device__ static const int8_t k_dq_iq4nl[16] = {
    -127, -104, -83, -65, -49, -35, -22, -10,
    1, 13, 25, 38, 53, 69, 89, 113
};

__device__ __forceinline__ float dq_half(uint16_t bits) {
    return __half2float(__ushort_as_half(bits));
}

__device__ __forceinline__ float dq_i2f(int v) {
    return __int_as_float((int)0x4B400000 + v) - 12582912.0f;
}

__device__ __forceinline__ float dq_warp_reduce(float v) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_down_sync(0xffffffffu, v, off);
    }
    return v;
}

__device__ __forceinline__ void dq_stage_u4(uint8_t* dst, const uint8_t* src, int nq, int lane) {
    const uint4* s = reinterpret_cast<const uint4*>(src);
    uint4* d = reinterpret_cast<uint4*>(dst);
    int i = lane;
    if (i < nq) d[i] = __ldg(s + i);
    i += 32;
    if (i < nq) d[i] = __ldg(s + i);
    i += 32;
    if (i < nq) d[i] = __ldg(s + i);
    i += 32;
    if (i < nq) d[i] = __ldg(s + i);
    __syncwarp();
}

__device__ __forceinline__ void dq_stage_u2(uint8_t* dst, const uint8_t* src, int n2, int lane) {
    const uint2* s = reinterpret_cast<const uint2*>(src);
    uint2* d = reinterpret_cast<uint2*>(dst);
    int i = lane;
    if (i < n2) d[i] = __ldg(s + i);
    i += 32;
    if (i < n2) d[i] = __ldg(s + i);
    i += 32;
    if (i < n2) d[i] = __ldg(s + i);
    i += 32;
    if (i < n2) d[i] = __ldg(s + i);
    __syncwarp();
}

__device__ __forceinline__ void dq_stage_u1(uint8_t* dst, const uint8_t* src, int nh, int lane) {
    const uint16_t* s = reinterpret_cast<const uint16_t*>(src);
    uint16_t* d = reinterpret_cast<uint16_t*>(dst);
    int i = lane;
    if (i < nh) d[i] = __ldg(s + i);
    i += 32;
    if (i < nh) d[i] = __ldg(s + i);
    i += 32;
    if (i < nh) d[i] = __ldg(s + i);
    i += 32;
    if (i < nh) d[i] = __ldg(s + i);
    __syncwarp();
}

__device__ __forceinline__ void dq_k4_pair(uint32_t w1, uint32_t w2, uint32_t w3, int g,
                                           int& sc0, int& mn0, int& sc1, int& mn1) {
    if (g < 2) {
        const int sh = 16 * g;
        const uint32_t a = w1 >> sh;
        const uint32_t b = w2 >> sh;
        sc0 = (int)(a & 63u);
        sc1 = (int)((a >> 8) & 63u);
        mn0 = (int)(b & 63u);
        mn1 = (int)((b >> 8) & 63u);
    } else {
        const int sh = 8 * (2 * g - 4);
        const uint32_t c = w3 >> sh;
        const uint32_t d = w1 >> (sh + 2);
        const uint32_t e = w2 >> (sh + 2);
        sc0 = (int)((c & 15u) | (d & 0x30u));
        sc1 = (int)(((c >> 8) & 15u) | ((d >> 8) & 0x30u));
        mn0 = (int)(((c >> 4) & 15u) | (e & 0x30u));
        mn1 = (int)(((c >> 12) & 15u) | ((e >> 8) & 0x30u));
    }
}

__device__ __forceinline__ float dq_k4_block(const uint8_t* blk, const qk_act_block* abk, int lane) {
    const uint4 hdr = *reinterpret_cast<const uint4*>(blk);
    const uint32_t w0 = hdr.x, w1 = hdr.y, w2 = hdr.z, w3 = hdr.w;
    const float ad = abk->d;
    const float wd = dq_half((uint16_t)(w0 & 0xFFFFu)) * ad;
    const float wdm = dq_half((uint16_t)(w0 >> 16)) * ad;
    const int g = lane >> 3;
    int sc0, mn0, sc1, mn1;
    dq_k4_pair(w1, w2, w3, g, sc0, mn0, sc1, mn1);
    const uint32_t qw = *reinterpret_cast<const uint32_t*>(blk + 16 + 4 * lane);
    const int r0 = (lane & 7) << 2;
    const int8_t* aq = abk->qs;
    const uint32_t alo = *reinterpret_cast<const uint32_t*>(aq + (g << 6) + r0);
    const uint32_t ahi = *reinterpret_cast<const uint32_t*>(aq + (g << 6) + 32 + r0);
    const uint32_t qlo = qw & 0x0F0F0F0Fu;
    const uint32_t qhi = (qw >> 4) & 0x0F0F0F0Fu;
    float r = dq_i2f(__dp4a((int)qlo, (int)alo, 0)) * (wd * dq_i2f(sc0));
    r += dq_i2f(__dp4a((int)qhi, (int)ahi, 0)) * (wd * dq_i2f(sc1));
    if ((lane & 7) == 0) {
        r -= (wdm * dq_i2f(mn0)) * dq_i2f((int)abk->sums32[2 * g]);
        r -= (wdm * dq_i2f(mn1)) * dq_i2f((int)abk->sums32[2 * g + 1]);
    }
    return r;
}

__device__ __forceinline__ float dq_q5k_block(const uint8_t* blk, const qk_act_block* abk, int lane) {
    const uint4 hdr = *reinterpret_cast<const uint4*>(blk);
    const uint32_t w0 = hdr.x, w1 = hdr.y, w2 = hdr.z, w3 = hdr.w;
    const float ad = abk->d;
    const float wd = dq_half((uint16_t)(w0 & 0xFFFFu)) * ad;
    const float wdm = dq_half((uint16_t)(w0 >> 16)) * ad;
    const int g = lane >> 3;
    int sc0, mn0, sc1, mn1;
    dq_k4_pair(w1, w2, w3, g, sc0, mn0, sc1, mn1);
    const uint32_t hw = *reinterpret_cast<const uint32_t*>(blk + 16 + 4 * (lane & 7));
    const uint32_t qw = *reinterpret_cast<const uint32_t*>(blk + 48 + 4 * lane);
    const uint32_t qlo = (qw & 0x0F0F0F0Fu) | (((hw >> (2 * g)) & 0x01010101u) << 4);
    const uint32_t qhi = ((qw >> 4) & 0x0F0F0F0Fu) | (((hw >> (2 * g + 1)) & 0x01010101u) << 4);
    const int r0 = (lane & 7) << 2;
    const int8_t* aq = abk->qs;
    const uint32_t alo = *reinterpret_cast<const uint32_t*>(aq + (g << 6) + r0);
    const uint32_t ahi = *reinterpret_cast<const uint32_t*>(aq + (g << 6) + 32 + r0);
    float r = dq_i2f(__dp4a((int)qlo, (int)alo, 0)) * (wd * dq_i2f(sc0));
    r += dq_i2f(__dp4a((int)qhi, (int)ahi, 0)) * (wd * dq_i2f(sc1));
    if ((lane & 7) == 0) {
        r -= (wdm * dq_i2f(mn0)) * dq_i2f((int)abk->sums32[2 * g]);
        r -= (wdm * dq_i2f(mn1)) * dq_i2f((int)abk->sums32[2 * g + 1]);
    }
    return r;
}

__device__ __forceinline__ float dq_q6k_block(const uint8_t* blk, const qk_act_block* abk, int lane) {
    const int h = lane >> 4;
    const int t15 = lane & 15;
    const int sq = t15 >> 2;
    const int bshift = (t15 < 8) ? 0 : 2;
    const float ad = abk->d;
    const float wd = dq_half(*reinterpret_cast<const uint16_t*>(blk + 208)) * ad;
    const float s_lo = wd * dq_i2f((int)(int8_t)blk[192 + h * 8 + sq]);
    const float s_hi = wd * dq_i2f((int)(int8_t)blk[192 + h * 8 + 4 + sq]);
    const int qo = 4 * lane;
    const uint32_t qlw = (uint32_t)(*reinterpret_cast<const uint16_t*>(blk + qo)) |
                         ((uint32_t)(*reinterpret_cast<const uint16_t*>(blk + qo + 2)) << 16);
    const int qh_off = 128 + 32 * h + 4 * (t15 & 7);
    const uint32_t qhw = (uint32_t)(*reinterpret_cast<const uint16_t*>(blk + qh_off)) |
                         ((uint32_t)(*reinterpret_cast<const uint16_t*>(blk + qh_off + 2)) << 16);
    const uint32_t rlo = (qlw & 0x0F0F0F0Fu) | (((qhw >> bshift) & 0x03030303u) << 4);
    const uint32_t rhi = ((qlw >> 4) & 0x0F0F0F0Fu) | (((qhw >> (bshift + 4)) & 0x03030303u) << 4);
    const uint32_t wlo = (rlo + 0x60606060u) ^ 0x80808080u;
    const uint32_t whi = (rhi + 0x60606060u) ^ 0x80808080u;
    const int e = (h << 7) + (t15 << 2);
    const int8_t* aq = abk->qs;
    const uint32_t alo = *reinterpret_cast<const uint32_t*>(aq + e);
    const uint32_t ahi = *reinterpret_cast<const uint32_t*>(aq + e + 64);
    float r = dq_i2f(__dp4a((int)wlo, (int)alo, 0)) * s_lo;
    r += dq_i2f(__dp4a((int)whi, (int)ahi, 0)) * s_hi;
    return r;
}

__device__ __forceinline__ float dq_iq4xs_block(const uint8_t* blk, const qk_act_block* abk, int lane,
                                                const int8_t* tab) {
    const int ib = lane >> 2;
    const int r = lane & 3;
    const float ad = abk->d;
    const float wd = dq_half(*reinterpret_cast<const uint16_t*>(blk)) * ad;
    const uint32_t sh = *reinterpret_cast<const uint16_t*>(blk + 2);
    const uint32_t sl = *reinterpret_cast<const uint32_t*>(blk + 4);
    int ls = (int)(((sl >> (8 * (ib >> 1))) >> (4 * (ib & 1))) & 0xFu);
    ls |= (int)(((sh >> (2 * ib)) & 3u) << 4);
    const uint32_t qw = *reinterpret_cast<const uint32_t*>(blk + 8 + 4 * lane);
    const uint32_t b0 = (uint32_t)(uint8_t)tab[qw & 0xFu];
    const uint32_t b1 = (uint32_t)(uint8_t)tab[(qw >> 8) & 0xFu];
    const uint32_t b2 = (uint32_t)(uint8_t)tab[(qw >> 16) & 0xFu];
    const uint32_t b3 = (uint32_t)(uint8_t)tab[(qw >> 24) & 0xFu];
    const uint32_t c0 = (uint32_t)(uint8_t)tab[(qw >> 4) & 0xFu];
    const uint32_t c1 = (uint32_t)(uint8_t)tab[(qw >> 12) & 0xFu];
    const uint32_t c2 = (uint32_t)(uint8_t)tab[(qw >> 20) & 0xFu];
    const uint32_t c3 = (uint32_t)(uint8_t)tab[(qw >> 28) & 0xFu];
    const uint32_t wlo = b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);
    const uint32_t whi = c0 | (c1 << 8) | (c2 << 16) | (c3 << 24);
    const int8_t* aq = abk->qs;
    const uint32_t alo = *reinterpret_cast<const uint32_t*>(aq + (ib << 5) + (r << 2));
    const uint32_t ahi = *reinterpret_cast<const uint32_t*>(aq + (ib << 5) + 16 + (r << 2));
    const float dl = wd * dq_i2f(ls - 32);
    return dl * (dq_i2f(__dp4a((int)wlo, (int)alo, 0)) + dq_i2f(__dp4a((int)whi, (int)ahi, 0)));
}

__device__ __forceinline__ float dq_q80_block(const uint8_t* stg, const qk_act_block* abk, int lane) {
    const int sb = lane >> 2;
    const int r = lane & 3;
    const uint8_t* wb = stg + sb * 34;
    const float ad = abk->d;
    const float wd = dq_half(*reinterpret_cast<const uint16_t*>(wb)) * ad;
    const int o = 2 + (r << 3);
    const uint32_t w0 = (uint32_t)(*reinterpret_cast<const uint16_t*>(wb + o)) |
                       ((uint32_t)(*reinterpret_cast<const uint16_t*>(wb + o + 2)) << 16);
    const uint32_t w1 = (uint32_t)(*reinterpret_cast<const uint16_t*>(wb + o + 4)) |
                       ((uint32_t)(*reinterpret_cast<const uint16_t*>(wb + o + 6)) << 16);
    const int8_t* aq = abk->qs + (sb << 5) + (r << 3);
    const uint32_t a0 = *reinterpret_cast<const uint32_t*>(aq);
    const uint32_t a1 = *reinterpret_cast<const uint32_t*>(aq + 4);
    return wd * (dq_i2f(__dp4a((int)w0, (int)a0, 0)) + dq_i2f(__dp4a((int)w1, (int)a1, 0)));
}

template <int B>
__device__ __forceinline__ void dq_k4_block_m(const uint8_t* blk, const uint8_t* actb, size_t cstride,
                                              int lane, float* acc) {
    const uint4 hdr = *reinterpret_cast<const uint4*>(blk);
    const uint32_t w0 = hdr.x, w1 = hdr.y, w2 = hdr.z, w3 = hdr.w;
    const float wd0 = dq_half((uint16_t)(w0 & 0xFFFFu));
    const float wdm0 = dq_half((uint16_t)(w0 >> 16));
    const int g = lane >> 3;
    int sc0, mn0, sc1, mn1;
    dq_k4_pair(w1, w2, w3, g, sc0, mn0, sc1, mn1);
    const float scf0 = dq_i2f(sc0);
    const float scf1 = dq_i2f(sc1);
    const float mnf0 = dq_i2f(mn0);
    const float mnf1 = dq_i2f(mn1);
    const uint32_t qw = *reinterpret_cast<const uint32_t*>(blk + 16 + 4 * lane);
    const uint32_t qlo = qw & 0x0F0F0F0Fu;
    const uint32_t qhi = (qw >> 4) & 0x0F0F0F0Fu;
    const int r0 = (lane & 7) << 2;
#pragma unroll
    for (int c = 0; c < B; ++c) {
        const qk_act_block* abk = reinterpret_cast<const qk_act_block*>(actb + (size_t)c * cstride);
        const float ad = abk->d;
        const float wd = wd0 * ad;
        const float wdm = wdm0 * ad;
        const int8_t* aq = abk->qs;
        const uint32_t alo = *reinterpret_cast<const uint32_t*>(aq + (g << 6) + r0);
        const uint32_t ahi = *reinterpret_cast<const uint32_t*>(aq + (g << 6) + 32 + r0);
        float r = dq_i2f(__dp4a((int)qlo, (int)alo, 0)) * (wd * scf0);
        r += dq_i2f(__dp4a((int)qhi, (int)ahi, 0)) * (wd * scf1);
        if ((lane & 7) == 0) {
            r -= (wdm * mnf0) * dq_i2f((int)abk->sums32[2 * g]);
            r -= (wdm * mnf1) * dq_i2f((int)abk->sums32[2 * g + 1]);
        }
        acc[c] += r;
    }
}

template <int B>
__device__ __forceinline__ void dq_q5k_block_m(const uint8_t* blk, const uint8_t* actb, size_t cstride,
                                               int lane, float* acc) {
    const uint4 hdr = *reinterpret_cast<const uint4*>(blk);
    const uint32_t w0 = hdr.x, w1 = hdr.y, w2 = hdr.z, w3 = hdr.w;
    const float wd0 = dq_half((uint16_t)(w0 & 0xFFFFu));
    const float wdm0 = dq_half((uint16_t)(w0 >> 16));
    const int g = lane >> 3;
    int sc0, mn0, sc1, mn1;
    dq_k4_pair(w1, w2, w3, g, sc0, mn0, sc1, mn1);
    const float scf0 = dq_i2f(sc0);
    const float scf1 = dq_i2f(sc1);
    const float mnf0 = dq_i2f(mn0);
    const float mnf1 = dq_i2f(mn1);
    const uint32_t hw = *reinterpret_cast<const uint32_t*>(blk + 16 + 4 * (lane & 7));
    const uint32_t qw = *reinterpret_cast<const uint32_t*>(blk + 48 + 4 * lane);
    const uint32_t qlo = (qw & 0x0F0F0F0Fu) | (((hw >> (2 * g)) & 0x01010101u) << 4);
    const uint32_t qhi = ((qw >> 4) & 0x0F0F0F0Fu) | (((hw >> (2 * g + 1)) & 0x01010101u) << 4);
    const int r0 = (lane & 7) << 2;
#pragma unroll
    for (int c = 0; c < B; ++c) {
        const qk_act_block* abk = reinterpret_cast<const qk_act_block*>(actb + (size_t)c * cstride);
        const float ad = abk->d;
        const float wd = wd0 * ad;
        const float wdm = wdm0 * ad;
        const int8_t* aq = abk->qs;
        const uint32_t alo = *reinterpret_cast<const uint32_t*>(aq + (g << 6) + r0);
        const uint32_t ahi = *reinterpret_cast<const uint32_t*>(aq + (g << 6) + 32 + r0);
        float r = dq_i2f(__dp4a((int)qlo, (int)alo, 0)) * (wd * scf0);
        r += dq_i2f(__dp4a((int)qhi, (int)ahi, 0)) * (wd * scf1);
        if ((lane & 7) == 0) {
            r -= (wdm * mnf0) * dq_i2f((int)abk->sums32[2 * g]);
            r -= (wdm * mnf1) * dq_i2f((int)abk->sums32[2 * g + 1]);
        }
        acc[c] += r;
    }
}

template <int B>
__device__ __forceinline__ void dq_q6k_block_m(const uint8_t* blk, const uint8_t* actb, size_t cstride,
                                               int lane, float* acc) {
    const int h = lane >> 4;
    const int t15 = lane & 15;
    const int sq = t15 >> 2;
    const int bshift = (t15 < 8) ? 0 : 2;
    const float dqw = dq_half(*reinterpret_cast<const uint16_t*>(blk + 208));
    const float scf_lo = dq_i2f((int)(int8_t)blk[192 + h * 8 + sq]);
    const float scf_hi = dq_i2f((int)(int8_t)blk[192 + h * 8 + 4 + sq]);
    const int qo = 4 * lane;
    const uint32_t qlw = (uint32_t)(*reinterpret_cast<const uint16_t*>(blk + qo)) |
                         ((uint32_t)(*reinterpret_cast<const uint16_t*>(blk + qo + 2)) << 16);
    const int qh_off = 128 + 32 * h + 4 * (t15 & 7);
    const uint32_t qhw = (uint32_t)(*reinterpret_cast<const uint16_t*>(blk + qh_off)) |
                         ((uint32_t)(*reinterpret_cast<const uint16_t*>(blk + qh_off + 2)) << 16);
    const uint32_t rlo = (qlw & 0x0F0F0F0Fu) | (((qhw >> bshift) & 0x03030303u) << 4);
    const uint32_t rhi = ((qlw >> 4) & 0x0F0F0F0Fu) | (((qhw >> (bshift + 4)) & 0x03030303u) << 4);
    const uint32_t wlo = (rlo + 0x60606060u) ^ 0x80808080u;
    const uint32_t whi = (rhi + 0x60606060u) ^ 0x80808080u;
    const int e = (h << 7) + (t15 << 2);
#pragma unroll
    for (int c = 0; c < B; ++c) {
        const qk_act_block* abk = reinterpret_cast<const qk_act_block*>(actb + (size_t)c * cstride);
        const float wd = dqw * abk->d;
        const float s_lo = wd * scf_lo;
        const float s_hi = wd * scf_hi;
        const int8_t* aq = abk->qs;
        const uint32_t alo = *reinterpret_cast<const uint32_t*>(aq + e);
        const uint32_t ahi = *reinterpret_cast<const uint32_t*>(aq + e + 64);
        float r = dq_i2f(__dp4a((int)wlo, (int)alo, 0)) * s_lo;
        r += dq_i2f(__dp4a((int)whi, (int)ahi, 0)) * s_hi;
        acc[c] += r;
    }
}

template <int B>
__device__ __forceinline__ void dq_iq4xs_block_m(const uint8_t* blk, const uint8_t* actb, size_t cstride,
                                                 int lane, const int8_t* tab, float* acc) {
    const int ib = lane >> 2;
    const int r = lane & 3;
    const float dqw = dq_half(*reinterpret_cast<const uint16_t*>(blk));
    const uint32_t sh = *reinterpret_cast<const uint16_t*>(blk + 2);
    const uint32_t sl = *reinterpret_cast<const uint32_t*>(blk + 4);
    int ls = (int)(((sl >> (8 * (ib >> 1))) >> (4 * (ib & 1))) & 0xFu);
    ls |= (int)(((sh >> (2 * ib)) & 3u) << 4);
    const float lsf = dq_i2f(ls - 32);
    const uint32_t qw = *reinterpret_cast<const uint32_t*>(blk + 8 + 4 * lane);
    const uint32_t b0 = (uint32_t)(uint8_t)tab[qw & 0xFu];
    const uint32_t b1 = (uint32_t)(uint8_t)tab[(qw >> 8) & 0xFu];
    const uint32_t b2 = (uint32_t)(uint8_t)tab[(qw >> 16) & 0xFu];
    const uint32_t b3 = (uint32_t)(uint8_t)tab[(qw >> 24) & 0xFu];
    const uint32_t c0 = (uint32_t)(uint8_t)tab[(qw >> 4) & 0xFu];
    const uint32_t c1 = (uint32_t)(uint8_t)tab[(qw >> 12) & 0xFu];
    const uint32_t c2 = (uint32_t)(uint8_t)tab[(qw >> 20) & 0xFu];
    const uint32_t c3 = (uint32_t)(uint8_t)tab[(qw >> 28) & 0xFu];
    const uint32_t wlo = b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);
    const uint32_t whi = c0 | (c1 << 8) | (c2 << 16) | (c3 << 24);
    const int ao = (ib << 5) + (r << 2);
#pragma unroll
    for (int c = 0; c < B; ++c) {
        const qk_act_block* abk = reinterpret_cast<const qk_act_block*>(actb + (size_t)c * cstride);
        const float wd = dqw * abk->d;
        const float dl = wd * lsf;
        const int8_t* aq = abk->qs;
        const uint32_t alo = *reinterpret_cast<const uint32_t*>(aq + ao);
        const uint32_t ahi = *reinterpret_cast<const uint32_t*>(aq + ao + 16);
        const float r = dl * (dq_i2f(__dp4a((int)wlo, (int)alo, 0)) +
                              dq_i2f(__dp4a((int)whi, (int)ahi, 0)));
        acc[c] += r;
    }
}

template <int B>
__device__ __forceinline__ void dq_q80_block_m(const uint8_t* stg, const uint8_t* actb, size_t cstride,
                                               int lane, float* acc) {
    const int sb = lane >> 2;
    const int r = lane & 3;
    const uint8_t* wb = stg + sb * 34;
    const float dqw = dq_half(*reinterpret_cast<const uint16_t*>(wb));
    const int o = 2 + (r << 3);
    const uint32_t w0 = (uint32_t)(*reinterpret_cast<const uint16_t*>(wb + o)) |
                       ((uint32_t)(*reinterpret_cast<const uint16_t*>(wb + o + 2)) << 16);
    const uint32_t w1 = (uint32_t)(*reinterpret_cast<const uint16_t*>(wb + o + 4)) |
                       ((uint32_t)(*reinterpret_cast<const uint16_t*>(wb + o + 6)) << 16);
    const int ao = (sb << 5) + (r << 3);
#pragma unroll
    for (int c = 0; c < B; ++c) {
        const qk_act_block* abk = reinterpret_cast<const qk_act_block*>(actb + (size_t)c * cstride);
        const float wd = dqw * abk->d;
        const int8_t* aq = abk->qs + ao;
        const uint32_t a0 = *reinterpret_cast<const uint32_t*>(aq);
        const uint32_t a1 = *reinterpret_cast<const uint32_t*>(aq + 4);
        const float r = wd * (dq_i2f(__dp4a((int)w0, (int)a0, 0)) +
                              dq_i2f(__dp4a((int)w1, (int)a1, 0)));
        acc[c] += r;
    }
}

template <int T>
struct DqStageBytes {
    static constexpr int value = T == DT_Q8_0 ? 4 * 272
                               : T == DT_Q4_K ? 4 * 144
                               : T == DT_Q5_K ? 4 * 176
                               : T == DT_Q6_K ? 8 * 210
                               : T == DT_IQ4_XS ? 4 * 136
                               : 4;
};

template <int T>
__device__ __forceinline__ float dq_chunk(const uint8_t* rowp, const uint8_t* shact, int bi0, int bi1,
                                          int lane, uint8_t* stage, const int8_t* tab) {
    float acc = 0.0f;
    const int32_t bs = (int32_t)sizeof(qk_act_block);
    if constexpr (T == DT_Q4_K || T == DT_Q5_K || T == DT_Q8_0 || T == DT_IQ4_XS ||
                  T == DT_Q6_K) {
        if ((bi1 - bi0) <= 2 && (((uintptr_t)rowp) & 15u) == 0) {
            for (int bi = bi0; bi < bi1; ++bi) {
                const qk_act_block* abk =
                    reinterpret_cast<const qk_act_block*>(shact + (size_t)bi * bs);
                if constexpr (T == DT_Q4_K) {
                    acc += dq_k4_block(rowp + (size_t)bi * 144, abk, lane);
                } else if constexpr (T == DT_Q5_K) {
                    acc += dq_q5k_block(rowp + (size_t)bi * 176, abk, lane);
                } else if constexpr (T == DT_Q6_K) {
                    acc += dq_q6k_block(rowp + (size_t)bi * 210, abk, lane);
                } else if constexpr (T == DT_IQ4_XS) {
                    acc += dq_iq4xs_block(rowp + (size_t)bi * 136, abk, lane, tab);
                } else {
                    acc += dq_q80_block(rowp + (size_t)bi * 272, abk, lane);
                }
            }
            return acc;
        }
    }
    if constexpr (T == DT_Q4_K || T == DT_Q5_K) {
        const int stride = (T == DT_Q4_K) ? 144 : 176;
        int bi = bi0;
        while (bi + 4 <= bi1) {
            dq_stage_u4(stage, rowp + (size_t)bi * stride, 4 * stride / 16, lane);
#pragma unroll
            for (int u = 0; u < 4; ++u) {
                const qk_act_block* abk = reinterpret_cast<const qk_act_block*>(shact + (size_t)(bi + u) * bs);
                if constexpr (T == DT_Q4_K) {
                    acc += dq_k4_block(stage + u * stride, abk, lane);
                } else {
                    acc += dq_q5k_block(stage + u * stride, abk, lane);
                }
            }
            __syncwarp();
            bi += 4;
        }
        while (bi < bi1) {
            dq_stage_u4(stage, rowp + (size_t)bi * stride, stride / 16, lane);
            const qk_act_block* abk = reinterpret_cast<const qk_act_block*>(shact + (size_t)bi * bs);
            if constexpr (T == DT_Q4_K) {
                acc += dq_k4_block(stage, abk, lane);
            } else {
                acc += dq_q5k_block(stage, abk, lane);
            }
            __syncwarp();
            bi += 1;
        }
    } else if constexpr (T == DT_Q6_K) {
        int bi = bi0;
        while (bi + 8 <= bi1 && ((bi & 7) == 0)) {
            dq_stage_u4(stage, rowp + (size_t)bi * 210, 105, lane);
#pragma unroll
            for (int u = 0; u < 8; ++u) {
                const qk_act_block* abk = reinterpret_cast<const qk_act_block*>(shact + (size_t)(bi + u) * bs);
                acc += dq_q6k_block(stage + u * 210, abk, lane);
            }
            __syncwarp();
            bi += 8;
        }
        while (bi + 4 <= bi1 && ((bi & 3) == 0)) {
            dq_stage_u2(stage, rowp + (size_t)bi * 210, 105, lane);
#pragma unroll
            for (int u = 0; u < 4; ++u) {
                const qk_act_block* abk = reinterpret_cast<const qk_act_block*>(shact + (size_t)(bi + u) * bs);
                acc += dq_q6k_block(stage + u * 210, abk, lane);
            }
            __syncwarp();
            bi += 4;
        }
        while (bi < bi1) {
            dq_stage_u1(stage, rowp + (size_t)bi * 210, 105, lane);
            const qk_act_block* abk = reinterpret_cast<const qk_act_block*>(shact + (size_t)bi * bs);
            acc += dq_q6k_block(stage, abk, lane);
            __syncwarp();
            bi += 1;
        }
    } else if constexpr (T == DT_IQ4_XS) {
        int bi = bi0;
        while (bi + 4 <= bi1) {
            dq_stage_u4(stage, rowp + (size_t)bi * 136, 34, lane);
#pragma unroll
            for (int u = 0; u < 4; ++u) {
                const qk_act_block* abk = reinterpret_cast<const qk_act_block*>(shact + (size_t)(bi + u) * bs);
                acc += dq_iq4xs_block(stage + u * 136, abk, lane, tab);
            }
            __syncwarp();
            bi += 4;
        }
        while (bi < bi1) {
            dq_stage_u2(stage, rowp + (size_t)bi * 136, 17, lane);
            const qk_act_block* abk = reinterpret_cast<const qk_act_block*>(shact + (size_t)bi * bs);
            acc += dq_iq4xs_block(stage, abk, lane, tab);
            __syncwarp();
            bi += 1;
        }
    } else if constexpr (T == DT_Q8_0) {
        int bi = bi0;
        while (bi + 4 <= bi1) {
            dq_stage_u4(stage, rowp + (size_t)bi * 272, 68, lane);
#pragma unroll
            for (int u = 0; u < 4; ++u) {
                const qk_act_block* abk = reinterpret_cast<const qk_act_block*>(shact + (size_t)(bi + u) * bs);
                acc += dq_q80_block(stage + u * 272, abk, lane);
            }
            __syncwarp();
            bi += 4;
        }
        while (bi < bi1) {
            dq_stage_u4(stage, rowp + (size_t)bi * 272, 17, lane);
            const qk_act_block* abk = reinterpret_cast<const qk_act_block*>(shact + (size_t)bi * bs);
            acc += dq_q80_block(stage, abk, lane);
            __syncwarp();
            bi += 1;
        }
    }
    return acc;
}

template <int T, int B>
__device__ __forceinline__ void dq_chunk_m(const uint8_t* rowp, const uint8_t* shact, int bi0, int bi1,
                                           int lane, uint8_t* stage, const int8_t* tab, float* acc,
                                           int nb) {
    const int32_t bs = (int32_t)sizeof(qk_act_block);
    const size_t cstride = (size_t)nb * (size_t)bs;
    if constexpr (T == DT_Q4_K || T == DT_Q5_K) {
        const int stride = (T == DT_Q4_K) ? 144 : 176;
        int bi = bi0;
        while (bi + 4 <= bi1) {
            dq_stage_u4(stage, rowp + (size_t)bi * stride, 4 * stride / 16, lane);
#pragma unroll
            for (int u = 0; u < 4; ++u) {
                const uint8_t* actb = shact + (size_t)(bi + u) * (size_t)bs;
                if constexpr (T == DT_Q4_K) {
                    dq_k4_block_m<B>(stage + u * stride, actb, cstride, lane, acc);
                } else {
                    dq_q5k_block_m<B>(stage + u * stride, actb, cstride, lane, acc);
                }
            }
            __syncwarp();
            bi += 4;
        }
        while (bi < bi1) {
            dq_stage_u4(stage, rowp + (size_t)bi * stride, stride / 16, lane);
            const uint8_t* actb = shact + (size_t)bi * (size_t)bs;
            if constexpr (T == DT_Q4_K) {
                dq_k4_block_m<B>(stage, actb, cstride, lane, acc);
            } else {
                dq_q5k_block_m<B>(stage, actb, cstride, lane, acc);
            }
            __syncwarp();
            bi += 1;
        }
    } else if constexpr (T == DT_Q6_K) {
        int bi = bi0;
        while (bi + 8 <= bi1 && ((bi & 7) == 0)) {
            dq_stage_u4(stage, rowp + (size_t)bi * 210, 105, lane);
#pragma unroll
            for (int u = 0; u < 8; ++u) {
                const uint8_t* actb = shact + (size_t)(bi + u) * (size_t)bs;
                dq_q6k_block_m<B>(stage + u * 210, actb, cstride, lane, acc);
            }
            __syncwarp();
            bi += 8;
        }
        while (bi + 4 <= bi1 && ((bi & 3) == 0)) {
            dq_stage_u2(stage, rowp + (size_t)bi * 210, 105, lane);
#pragma unroll
            for (int u = 0; u < 4; ++u) {
                const uint8_t* actb = shact + (size_t)(bi + u) * (size_t)bs;
                dq_q6k_block_m<B>(stage + u * 210, actb, cstride, lane, acc);
            }
            __syncwarp();
            bi += 4;
        }
        while (bi < bi1) {
            dq_stage_u1(stage, rowp + (size_t)bi * 210, 105, lane);
            const uint8_t* actb = shact + (size_t)bi * (size_t)bs;
            dq_q6k_block_m<B>(stage, actb, cstride, lane, acc);
            __syncwarp();
            bi += 1;
        }
    } else if constexpr (T == DT_IQ4_XS) {
        int bi = bi0;
        while (bi + 4 <= bi1) {
            dq_stage_u4(stage, rowp + (size_t)bi * 136, 34, lane);
#pragma unroll
            for (int u = 0; u < 4; ++u) {
                const uint8_t* actb = shact + (size_t)(bi + u) * (size_t)bs;
                dq_iq4xs_block_m<B>(stage + u * 136, actb, cstride, lane, tab, acc);
            }
            __syncwarp();
            bi += 4;
        }
        while (bi < bi1) {
            dq_stage_u2(stage, rowp + (size_t)bi * 136, 17, lane);
            const uint8_t* actb = shact + (size_t)bi * (size_t)bs;
            dq_iq4xs_block_m<B>(stage, actb, cstride, lane, tab, acc);
            __syncwarp();
            bi += 1;
        }
    } else if constexpr (T == DT_Q8_0) {
        int bi = bi0;
        while (bi + 4 <= bi1) {
            dq_stage_u4(stage, rowp + (size_t)bi * 272, 68, lane);
#pragma unroll
            for (int u = 0; u < 4; ++u) {
                const uint8_t* actb = shact + (size_t)(bi + u) * (size_t)bs;
                dq_q80_block_m<B>(stage + u * 272, actb, cstride, lane, acc);
            }
            __syncwarp();
            bi += 4;
        }
        while (bi < bi1) {
            dq_stage_u4(stage, rowp + (size_t)bi * 272, 17, lane);
            const uint8_t* actb = shact + (size_t)bi * (size_t)bs;
            dq_q80_block_m<B>(stage, actb, cstride, lane, acc);
            __syncwarp();
            bi += 1;
        }
    }
}

template <int T>
__device__ __forceinline__ void dq_load_act(uint8_t* shact, const uint8_t* act_g, int nwords, int tid, int nthreads) {
    const uint32_t* asrc = reinterpret_cast<const uint32_t*>(act_g);
    uint32_t* adst = reinterpret_cast<uint32_t*>(shact);
    for (int i = tid; i < nwords; i += nthreads) {
        adst[i] = __ldg(asrc + i);
    }
}

template <int T>
__global__ void __launch_bounds__(DQ_THREADS) k_dq_gemv(const void* __restrict__ w,
                                                        const uint8_t* __restrict__ act_g,
                                                        float* __restrict__ y, int K, int N,
                                                        size_t row_bytes) {
    __shared__ int8_t tab[16];
    __shared__ __align__(16) uint8_t stage[DQ_WARPS][DqStageBytes<T>::value];
    extern __shared__ __align__(16) uint8_t shact[];
    const int nb = K >> 8;
    if constexpr (T == DT_IQ4_XS) { if (threadIdx.x < 16) tab[threadIdx.x] = k_dq_iq4nl[threadIdx.x]; }
    dq_load_act<T>(shact, act_g, nb * (int)(sizeof(qk_act_block) / sizeof(uint32_t)),
                   (int)threadIdx.x, DQ_THREADS);
    __syncthreads();
    const int lane = threadIdx.x & 31;
    const int wi = threadIdx.x >> 5;
    const int row = blockIdx.x * DQ_WARPS + wi;
    if (row >= N) return;
    const uint8_t* rowp = reinterpret_cast<const uint8_t*>(w) + (size_t)row * row_bytes;
    float acc = dq_chunk<T>(rowp, shact, 0, nb, lane, stage[wi], tab);
    acc = dq_warp_reduce(acc);
    if (lane == 0) y[row] = acc;
}

template <int T, int NW>
__global__ void __launch_bounds__(NW * 32) k_dq_gemv_split(const void* __restrict__ w,
                                                           const uint8_t* __restrict__ act_g,
                                                           float* __restrict__ y, int K, int N,
                                                           size_t row_bytes) {
    __shared__ int8_t tab[16];
    __shared__ __align__(16) uint8_t stage[NW][DqStageBytes<T>::value];
    __shared__ float part[NW];
    extern __shared__ __align__(16) uint8_t shact[];
    const int nb = K >> 8;
    if constexpr (T == DT_IQ4_XS) { if (threadIdx.x < 16) tab[threadIdx.x] = k_dq_iq4nl[threadIdx.x]; }
    dq_load_act<T>(shact, act_g, nb * (int)(sizeof(qk_act_block) / sizeof(uint32_t)),
                   (int)threadIdx.x, NW * 32);
    __syncthreads();
    const int lane = threadIdx.x & 31;
    const int wi = threadIdx.x >> 5;
    const int row = blockIdx.x;
    if (row < N) {
        const uint8_t* rowp = reinterpret_cast<const uint8_t*>(w) + (size_t)row * row_bytes;
        const int chunk = nb / NW;
        const int bi0 = wi * chunk;
        const int bi1 = (wi == NW - 1) ? nb : bi0 + chunk;
        float acc = dq_chunk<T>(rowp, shact, bi0, bi1, lane, stage[wi], tab);
        acc = dq_warp_reduce(acc);
        if (lane == 0) part[wi] = acc;
    }
    __syncthreads();
    if (threadIdx.x == 0 && row < N) {
        float s = 0.0f;
#pragma unroll
        for (int i = 0; i < NW; ++i) s += part[i];
        y[row] = s;
    }
}

template <int T, int B>
__global__ void __launch_bounds__(DQ_THREADS) k_dq_gemv_m(const void* __restrict__ w,
                                                          const uint8_t* __restrict__ act_g,
                                                          float* __restrict__ y, int K, int N,
                                                          size_t row_bytes) {
    __shared__ int8_t tab[16];
    __shared__ __align__(16) uint8_t stage[DQ_WARPS][DqStageBytes<T>::value];
    extern __shared__ __align__(16) uint8_t shact[];
    const int nb = K >> 8;
    if constexpr (T == DT_IQ4_XS) { if (threadIdx.x < 16) tab[threadIdx.x] = k_dq_iq4nl[threadIdx.x]; }
    dq_load_act<T>(shact, act_g, B * nb * (int)(sizeof(qk_act_block) / sizeof(uint32_t)),
                   (int)threadIdx.x, DQ_THREADS);
    __syncthreads();
    const int lane = threadIdx.x & 31;
    const int wi = threadIdx.x >> 5;
    const int row = blockIdx.x * DQ_WARPS + wi;
    if (row >= N) return;
    const uint8_t* rowp = reinterpret_cast<const uint8_t*>(w) + (size_t)row * row_bytes;
    float acc[B];
#pragma unroll
    for (int c = 0; c < B; ++c) acc[c] = 0.0f;
    dq_chunk_m<T, B>(rowp, shact, 0, nb, lane, stage[wi], tab, acc, nb);
#pragma unroll
    for (int c = 0; c < B; ++c) {
        const float a = dq_warp_reduce(acc[c]);
        if (lane == 0) y[(size_t)c * N + row] = a;
    }
}

template <int T, int NW, int B>
__global__ void __launch_bounds__(NW * 32) k_dq_gemv_split_m(const void* __restrict__ w,
                                                             const uint8_t* __restrict__ act_g,
                                                             float* __restrict__ y, int K, int N,
                                                             size_t row_bytes) {
    __shared__ int8_t tab[16];
    __shared__ __align__(16) uint8_t stage[NW][DqStageBytes<T>::value];
    __shared__ float part[NW * B];
    extern __shared__ __align__(16) uint8_t shact[];
    const int nb = K >> 8;
    if constexpr (T == DT_IQ4_XS) { if (threadIdx.x < 16) tab[threadIdx.x] = k_dq_iq4nl[threadIdx.x]; }
    dq_load_act<T>(shact, act_g, B * nb * (int)(sizeof(qk_act_block) / sizeof(uint32_t)),
                   (int)threadIdx.x, NW * 32);
    __syncthreads();
    const int lane = threadIdx.x & 31;
    const int wi = threadIdx.x >> 5;
    const int row = blockIdx.x;
    if (row < N) {
        const uint8_t* rowp = reinterpret_cast<const uint8_t*>(w) + (size_t)row * row_bytes;
        const int chunk = nb / NW;
        const int bi0 = wi * chunk;
        const int bi1 = (wi == NW - 1) ? nb : bi0 + chunk;
        float acc[B];
#pragma unroll
        for (int c = 0; c < B; ++c) acc[c] = 0.0f;
        dq_chunk_m<T, B>(rowp, shact, bi0, bi1, lane, stage[wi], tab, acc, nb);
#pragma unroll
        for (int c = 0; c < B; ++c) {
            const float a = dq_warp_reduce(acc[c]);
            if (lane == 0) part[wi * B + c] = a;
        }
    }
    __syncthreads();
    if (threadIdx.x == 0 && row < N) {
#pragma unroll
        for (int c = 0; c < B; ++c) {
            float s = 0.0f;
#pragma unroll
            for (int i = 0; i < NW; ++i) s += part[i * B + c];
            y[(size_t)c * N + row] = s;
        }
    }
}

void qk_pack_act_q8(const float* x, int K, void* out) {
    qk_act_block* ob = reinterpret_cast<qk_act_block*>(out);
    const int nb = K >> 8;
    const __m128 absmask = _mm_castsi128_ps(_mm_set1_epi32(0x7fffffff));
    for (int b = 0; b < nb; ++b) {
        const float* xb = x + (size_t)b * QK_DP4A_BLOCK;
        qk_act_block* o = ob + b;
        __m128 vmax = _mm_setzero_ps();
        for (int j = 0; j < QK_DP4A_BLOCK; j += 4) {
            const __m128 f = _mm_loadu_ps(xb + j);
            vmax = _mm_max_ps(vmax, _mm_and_ps(f, absmask));
        }
        vmax = _mm_max_ps(vmax, _mm_shuffle_ps(vmax, vmax, 0x4E));
        vmax = _mm_max_ps(vmax, _mm_shuffle_ps(vmax, vmax, 0xB1));
        const float amax = _mm_cvtss_f32(vmax);
        if (amax == 0.0f) {
            o->d = 0.0f;
            memset(o->qs, 0, QK_DP4A_BLOCK);
            memset(o->sums32, 0, sizeof(o->sums32));
            continue;
        }
        const __m128 vamax = _mm_set1_ps(amax);
        int found = 0;
        for (int j = 0; j < QK_DP4A_BLOCK; j += 4) {
            const __m128 f = _mm_loadu_ps(xb + j);
            const int mask = _mm_movemask_ps(_mm_cmpeq_ps(_mm_and_ps(f, absmask), vamax));
            if (mask != 0) {
                found = j + __builtin_ctz(mask);
                break;
            }
        }
        const float maxv = xb[found];
        const float iscale = -127.0f / maxv;
        o->d = 1.0f / iscale;
        const __m128 vis = _mm_set1_ps(iscale);
        for (int g = 0; g < 8; ++g) {
            __m128i sum = _mm_setzero_si128();
            for (int j = 0; j < 32; j += 8) {
                const __m128 f0 = _mm_loadu_ps(xb + g * 32 + j);
                const __m128 f1 = _mm_loadu_ps(xb + g * 32 + j + 4);
                const __m128i q0 = _mm_cvtps_epi32(_mm_mul_ps(f0, vis));
                const __m128i q1 = _mm_cvtps_epi32(_mm_mul_ps(f1, vis));
                sum = _mm_add_epi32(sum, _mm_add_epi32(q0, q1));
                const __m128i p16 = _mm_packs_epi32(q0, q1);
                const __m128i p8 = _mm_packs_epi16(p16, p16);
                const uint64_t w = (uint64_t)_mm_cvtsi128_si64(p8);
                memcpy(o->qs + g * 32 + j, &w, 8);
            }
            sum = _mm_add_epi32(sum, _mm_shuffle_epi32(sum, 0xB1));
            sum = _mm_add_epi32(sum, _mm_shuffle_epi32(sum, 0x4E));
            o->sums32[g] = (int16_t)_mm_cvtsi128_si32(sum);
        }
    }
}

static int dq_row_bytes(int type, int K, size_t* rb) {
    if (K <= 0 || (K & 255) != 0) return -1;
    const int nb = K >> 8;
    switch (type) {
        case DT_Q8_0: *rb = (size_t)K * 34 / 32; return 0;
        case DT_Q4_K: *rb = (size_t)nb * 144; return 0;
        case DT_Q5_K: *rb = (size_t)nb * 176; return 0;
        case DT_Q6_K: *rb = (size_t)nb * 210; return 0;
        case DT_IQ4_XS: *rb = (size_t)nb * 136; return 0;
        default: return -1;
    }
}

static int dq_pick_split(int type, int nb, int N) {
    if (N > DQ_SPLIT_N_THRESHOLD) return 0;
    int lim = (type == DT_Q6_K) ? nb / 8 : nb / 4;
    if (lim > DQ_SPLIT_MAX_WARPS) lim = DQ_SPLIT_MAX_WARPS;
    if (lim < 1 && type == DT_Q6_K) lim = nb / 4;
    int nw = 1;
    while (nw * 2 <= lim && (nb % (nw * 2)) == 0) nw *= 2;
    if (nw <= 1) return 0;
    if (type == DT_Q6_K && ((nb / nw) & 3) != 0) return 0;
    return nw;
}

template <int T>
static int dq_launch(const void* w, const uint8_t* act, float* y, int K, int N, size_t rb) {
    const int nb = K >> 8;
    const size_t smem = (size_t)nb * sizeof(qk_act_block);
    const int nw = dq_pick_split(T, nb, N);
    if (nw > 0) {
        dim3 grid((unsigned)N);
        switch (nw) {
            case 2: k_dq_gemv_split<T, 2><<<grid, 64, smem>>>(w, act, y, K, N, rb); break;
            case 4: k_dq_gemv_split<T, 4><<<grid, 128, smem>>>(w, act, y, K, N, rb); break;
            case 8: k_dq_gemv_split<T, 8><<<grid, 256, smem>>>(w, act, y, K, N, rb); break;
            default: return -1;
        }
    } else {
        dim3 grid((N + DQ_WARPS - 1) / DQ_WARPS);
        k_dq_gemv<T><<<grid, DQ_THREADS, smem>>>(w, act, y, K, N, rb);
    }
    cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        cudaGetLastError();
        return -2;
    }
    return 0;
}

int qk_gemv_q8(int ggml_type, uint64_t w, int K, int N, const void* act, size_t nact,
               float* y, size_t ny) {
    if (dp4a_ensure_init() != 0) return 3;
    if (w == 0 || act == NULL || y == NULL || K <= 0 || N < 0) return -1;
    if ((K & 255) != 0) return -1;
    if (ny < (size_t)N) return -1;
    const int nb = K >> 8;
    const size_t need = (size_t)nb * sizeof(qk_act_block);
    if (nact < need) return -1;
    if (need > 32768) return -1;
    size_t rb = 0;
    if (dq_row_bytes(ggml_type, K, &rb) != 0) return -1;
    if ((w & 15u) != 0) return -1;
    if (N == 0) return 0;
    const void* wp = reinterpret_cast<const void*>(uintptr_t(w));
    const uint8_t* ap = reinterpret_cast<const uint8_t*>(act);
    switch (ggml_type) {
        case DT_Q8_0: return dq_launch<DT_Q8_0>(wp, ap, y, K, N, rb);
        case DT_Q4_K: return dq_launch<DT_Q4_K>(wp, ap, y, K, N, rb);
        case DT_Q5_K: return dq_launch<DT_Q5_K>(wp, ap, y, K, N, rb);
        case DT_Q6_K: return dq_launch<DT_Q6_K>(wp, ap, y, K, N, rb);
        case DT_IQ4_XS: return dq_launch<DT_IQ4_XS>(wp, ap, y, K, N, rb);
        default: return -1;
    }
}

static int dq_stage_bytes(int type) {
    switch (type) {
        case DT_Q8_0: return 4 * 272;
        case DT_Q4_K: return 4 * 144;
        case DT_Q5_K: return 4 * 176;
        case DT_Q6_K: return 8 * 210;
        case DT_IQ4_XS: return 4 * 136;
        default: return 0;
    }
}

static int dq_batch_smem_ok(int type, int nb, int B, int nw) {
    const int sb = dq_stage_bytes(type);
    if (sb == 0) return 0;
    const int warps = nw > 0 ? nw : DQ_WARPS;
    size_t stat = 16 + (size_t)warps * (size_t)sb;
    if (nw > 0) stat += (size_t)nw * (size_t)B * sizeof(float);
    const size_t dyn = (size_t)B * (size_t)nb * sizeof(qk_act_block);
    return stat + dyn + 32 <= 49152;
}

template <int T, int B>
static int dq_launch_b(const void* w, const uint8_t* act, float* y, int K, int N, size_t rb) {
    const int nb = K >> 8;
    const size_t smem = (size_t)B * (size_t)nb * sizeof(qk_act_block);
    const int nw = dq_pick_split(T, nb, N);
    if (nw > 0) {
        if constexpr (B > 4) {
            return -3;
        } else {
        if (!dq_batch_smem_ok(T, nb, B, nw)) return -3;
        dim3 grid((unsigned)N);
        switch (nw) {
            case 2: k_dq_gemv_split_m<T, 2, B><<<grid, 64, smem>>>(w, act, y, K, N, rb); break;
            case 4: k_dq_gemv_split_m<T, 4, B><<<grid, 128, smem>>>(w, act, y, K, N, rb); break;
            case 8: k_dq_gemv_split_m<T, 8, B><<<grid, 256, smem>>>(w, act, y, K, N, rb); break;
            default: return -1;
        }
        }
    } else {
        if (!dq_batch_smem_ok(T, nb, B, 0)) return -3;
        dim3 grid((N + DQ_WARPS - 1) / DQ_WARPS);
        k_dq_gemv_m<T, B><<<grid, DQ_THREADS, smem>>>(w, act, y, K, N, rb);
    }
    cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        cudaGetLastError();
        return -2;
    }
    return 0;
}

template <int T>
static int dq_launch_batch_t(int B, const void* w, const uint8_t* act, float* y, int K, int N,
                             size_t rb) {
    switch (B) {
        case 2: return dq_launch_b<T, 2>(w, act, y, K, N, rb);
        case 3: return dq_launch_b<T, 3>(w, act, y, K, N, rb);
        case 4: return dq_launch_b<T, 4>(w, act, y, K, N, rb);
        case 5: return dq_launch_b<T, 5>(w, act, y, K, N, rb);
        case 6: return dq_launch_b<T, 6>(w, act, y, K, N, rb);
        case 7: return dq_launch_b<T, 7>(w, act, y, K, N, rb);
        case 8: return dq_launch_b<T, 8>(w, act, y, K, N, rb);
        default: return -1;
    }
}

static int dq_launch_batch(int type, const void* w, const uint8_t* act, float* y, int K, int N,
                           size_t rb, int B) {
    switch (type) {
        case DT_Q8_0: return dq_launch_batch_t<DT_Q8_0>(B, w, act, y, K, N, rb);
        case DT_Q4_K: return dq_launch_batch_t<DT_Q4_K>(B, w, act, y, K, N, rb);
        case DT_Q5_K: return dq_launch_batch_t<DT_Q5_K>(B, w, act, y, K, N, rb);
        case DT_Q6_K: return dq_launch_batch_t<DT_Q6_K>(B, w, act, y, K, N, rb);
        case DT_IQ4_XS: return dq_launch_batch_t<DT_IQ4_XS>(B, w, act, y, K, N, rb);
        default: return -1;
    }
}

int qk_gemv_q8_batch(int ggml_type, uint64_t w, int K, int N, const void* act, size_t nact,
                     int batch, float* y, size_t ny) {
    if (dp4a_ensure_init() != 0) return 3;
    if (w == 0 || act == NULL || y == NULL || K <= 0 || N < 0 || batch <= 0) return -1;
    if ((K & 255) != 0) return -1;
    if (ny < (size_t)N * (size_t)batch) return -1;
    const int nb = K >> 8;
    const size_t per = (size_t)nb * sizeof(qk_act_block);
    if (per > 32768) return -1;
    if (nact < per * (size_t)batch) return -1;
    size_t rb = 0;
    if (dq_row_bytes(ggml_type, K, &rb) != 0) return -1;
    if ((w & 15u) != 0) return -1;
    if (N == 0) return 0;
    const void* wp = reinterpret_cast<const void*>(uintptr_t(w));
    const uint8_t* ap = reinterpret_cast<const uint8_t*>(act);
    int done = 0;
    while (done < batch) {
        int g = batch - done;
        if (g > 8) g = 8;
        const uint8_t* ag = ap + (size_t)done * per;
        float* yg = y + (size_t)done * N;
        int step = g;
        int rc = 0;
        if (g == 1) {
            rc = qk_gemv_q8(ggml_type, w, K, N, ag, per, yg, (size_t)N);
        } else {
            rc = dq_launch_batch(ggml_type, wp, ag, yg, K, N, rb, g);
            if (rc == -3 && g > 4) {
                step = 4;
                rc = dq_launch_batch(ggml_type, wp, ag, yg, K, N, rb, 4);
            }
            if (rc == -3) {
                step = 1;
                rc = 0;
                for (int c = 0; c < g; ++c) {
                    rc = qk_gemv_q8(ggml_type, w, K, N, ag + (size_t)c * per, per,
                                    yg + (size_t)c * N, (size_t)N);
                    if (rc != 0) break;
                }
                if (rc == 0) step = g;
            }
        }
        if (rc != 0) return rc;
        done += step;
    }
    cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        cudaGetLastError();
        return -2;
    }
    return 0;
}

template <int T>
__global__ void __launch_bounds__(DQ_THREADS) k_moe_gu(const qk_moe_slot* __restrict__ slots,
                                                       int slot_off,
                                                       const uint8_t* __restrict__ act_g,
                                                       float* __restrict__ act_f, int K, int N,
                                                       size_t rb) {
    __shared__ int8_t tab[16];
    __shared__ __align__(16) uint8_t stage[DQ_WARPS][DqStageBytes<T>::value];
    __shared__ float gu[4][2];
    extern __shared__ __align__(16) uint8_t shact[];
    const int nb = K >> 8;
    if constexpr (T == DT_IQ4_XS) { if (threadIdx.x < 16) tab[threadIdx.x] = k_dq_iq4nl[threadIdx.x]; }
    dq_load_act<T>(shact, act_g, nb * (int)(sizeof(qk_act_block) / sizeof(uint32_t)),
                   (int)threadIdx.x, DQ_THREADS);
    __syncthreads();
    const int lane = threadIdx.x & 31;
    const int wi = threadIdx.x >> 5;
    const int rl = wi >> 1;
    const int up = wi & 1;
    const int row = blockIdx.x * 4 + rl;
    float v = 0.0f;
    if (row < N) {
        const int s = slot_off + blockIdx.y;
        const qk_moe_slot sl = slots[s];
        const uint64_t wb = up ? sl.wu : sl.wg;
        const uint8_t* rowp = reinterpret_cast<const uint8_t*>((uintptr_t)wb) + (size_t)row * rb;
        v = dq_chunk<T>(rowp, shact, 0, nb, lane, stage[wi], tab);
        v = dq_warp_reduce(v);
        if (lane == 0) gu[rl][up] = v;
    }
    __syncthreads();
    if (threadIdx.x < 4) {
        const int r = blockIdx.x * 4 + (int)threadIdx.x;
        if (r < N) {
            const int s = slot_off + blockIdx.y;
            const float ag = gu[threadIdx.x][0];
            const float au = gu[threadIdx.x][1];
            act_f[(size_t)s * N + r] = (ag / (1.0f + expf(-ag))) * au;
        }
    }
}

__global__ void __launch_bounds__(QK_DP4A_BLOCK) k_pack_act_q8_dev(const float* __restrict__ in,
                                                                   int ng, int nb_d,
                                                                   qk_act_block* __restrict__ out) {
    __shared__ float sdata[QK_DP4A_BLOCK];
    __shared__ float wmax[8];
    __shared__ int first;
    const int b = blockIdx.x;
    const int slot = b / nb_d;
    const int bi = b - slot * nb_d;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int wi = tid >> 5;
    const float v = in[(size_t)slot * ng + bi * QK_DP4A_BLOCK + tid];
    sdata[tid] = v;
    float ax = fabsf(v);
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) ax = fmaxf(ax, __shfl_xor_sync(0xffffffffu, ax, off));
    if (lane == 0) wmax[wi] = ax;
    __syncthreads();
    if (tid == 0) {
        float m = wmax[0];
#pragma unroll
        for (int i = 1; i < 8; ++i) m = fmaxf(m, wmax[i]);
        wmax[0] = m;
        first = QK_DP4A_BLOCK;
    }
    __syncthreads();
    const float amax = wmax[0];
    if (fabsf(v) == amax) atomicMin(&first, tid);
    __syncthreads();
    qk_act_block* o = out + b;
    if (amax == 0.0f) {
        if (tid == 0) o->d = 0.0f;
        o->qs[tid] = 0;
        if (tid < 8) o->sums32[tid] = 0;
        return;
    }
    const float maxv = sdata[first];
    const float iscale = -127.0f / maxv;
    if (tid == 0) o->d = 1.0f / iscale;
    int q = __float2int_rn(v * iscale);
    if (q > 127) q = 127;
    if (q < -128) q = -128;
    o->qs[tid] = (int8_t)q;
    int s = q;
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) s += __shfl_xor_sync(0xffffffffu, s, off);
    if (lane == 0) o->sums32[wi] = (int16_t)s;
}

template <int T>
__global__ void __launch_bounds__(DQ_THREADS) k_moe_down(const qk_moe_slot* __restrict__ slots,
                                                         int slot_off, int n_slots,
                                                         const uint8_t* __restrict__ act_q,
                                                         float* __restrict__ y, int K, int N,
                                                         size_t rb, int accumulate) {
    __shared__ int8_t tab[16];
    __shared__ __align__(16) uint8_t stage[DQ_WARPS][DqStageBytes<T>::value];
    extern __shared__ __align__(16) uint8_t shact[];
    const int nb = K >> 8;
    const int ab_bytes = nb * (int)sizeof(qk_act_block);
    if constexpr (T == DT_IQ4_XS) { if (threadIdx.x < 16) tab[threadIdx.x] = k_dq_iq4nl[threadIdx.x]; }
    {
        const uint32_t* src = reinterpret_cast<const uint32_t*>(act_q);
        uint32_t* dst = reinterpret_cast<uint32_t*>(shact);
        const int nwords = n_slots * ab_bytes / (int)sizeof(uint32_t);
        for (int i = (int)threadIdx.x; i < nwords; i += DQ_THREADS) dst[i] = __ldg(src + i);
    }
    __syncthreads();
    const int lane = threadIdx.x & 31;
    const int wi = threadIdx.x >> 5;
    const int row = blockIdx.x * DQ_WARPS + wi;
    if (row >= N) return;
    float acc = 0.0f;
    for (int i = 0; i < n_slots; ++i) {
        const qk_moe_slot sl = slots[slot_off + i];
        const uint8_t* rowp = reinterpret_cast<const uint8_t*>((uintptr_t)sl.wd) + (size_t)row * rb;
        const uint8_t* ab = shact + (size_t)i * ab_bytes;
        float v = dq_chunk<T>(rowp, ab, 0, nb, lane, stage[wi], tab);
        v = dq_warp_reduce(v);
        if (lane == 0) acc += v * sl.w;
    }
    if (lane == 0) {
        if (accumulate) y[row] += acc;
        else y[row] = acc;
    }
}

static int moe_gu_launch(int ggml_type, const qk_moe_slot* slots, int slot_off, int n_slots,
                         const void* act, size_t nact, float* act_f, int K, int N,
                         size_t row_bytes, cudaStream_t st) {
    if (dp4a_ensure_init() != 0) return 3;
    if (slots == NULL || act == NULL || act_f == NULL) return -1;
    if (K <= 0 || N <= 0 || (K & 255) != 0 || slot_off < 0 || n_slots <= 0) return -1;
    const int nb = K >> 8;
    const size_t need = (size_t)nb * sizeof(qk_act_block);
    if (nact < need || need > 32768) return -1;
    size_t rb = 0;
    if (dq_row_bytes(ggml_type, K, &rb) != 0 || rb != row_bytes) return -1;
    dim3 grid((unsigned)((N + 3) / 4), (unsigned)n_slots);
    const uint8_t* ap = reinterpret_cast<const uint8_t*>(act);
    switch (ggml_type) {
        case DT_Q8_0: k_moe_gu<DT_Q8_0><<<grid, DQ_THREADS, need, st>>>(slots, slot_off, ap, act_f, K, N, rb); break;
        case DT_Q4_K: k_moe_gu<DT_Q4_K><<<grid, DQ_THREADS, need, st>>>(slots, slot_off, ap, act_f, K, N, rb); break;
        case DT_Q5_K: k_moe_gu<DT_Q5_K><<<grid, DQ_THREADS, need, st>>>(slots, slot_off, ap, act_f, K, N, rb); break;
        case DT_Q6_K: k_moe_gu<DT_Q6_K><<<grid, DQ_THREADS, need, st>>>(slots, slot_off, ap, act_f, K, N, rb); break;
        case DT_IQ4_XS: k_moe_gu<DT_IQ4_XS><<<grid, DQ_THREADS, need, st>>>(slots, slot_off, ap, act_f, K, N, rb); break;
        default: return -1;
    }
    cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        cudaGetLastError();
        return -2;
    }
    return 0;
}

int qk_moe_gu_q8(int ggml_type, const qk_moe_slot* slots, int slot_off, int n_slots,
                 const void* act, size_t nact, float* act_f, int K, int N, size_t row_bytes) {
    return moe_gu_launch(ggml_type, slots, slot_off, n_slots, act, nact, act_f, K, N, row_bytes,
                         (cudaStream_t)0);
}

int qk_moe_gu_q8_on(int ggml_type, const qk_moe_slot* slots, int slot_off, int n_slots,
                    const void* act, size_t nact, float* act_f, int K, int N, size_t row_bytes,
                    void* stream) {
    return moe_gu_launch(ggml_type, slots, slot_off, n_slots, act, nact, act_f, K, N, row_bytes,
                         (cudaStream_t)stream);
}

static int moe_pack_launch(const float* act_f, int ng, int nb_d, int n_slots, void* act_q,
                           cudaStream_t st) {
    if (dp4a_ensure_init() != 0) return 3;
    if (act_f == NULL || act_q == NULL) return -1;
    if (ng <= 0 || nb_d <= 0 || n_slots <= 0 || ng != nb_d * QK_DP4A_BLOCK) return -1;
    dim3 grid((unsigned)(nb_d * n_slots));
    k_pack_act_q8_dev<<<grid, QK_DP4A_BLOCK, 0, st>>>(act_f, ng, nb_d, (qk_act_block*)act_q);
    cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        cudaGetLastError();
        return -2;
    }
    return 0;
}

int qk_moe_pack_act_q8(const float* act_f, int ng, int nb_d, int n_slots, void* act_q) {
    return moe_pack_launch(act_f, ng, nb_d, n_slots, act_q, (cudaStream_t)0);
}

int qk_moe_pack_act_q8_on(const float* act_f, int ng, int nb_d, int n_slots, void* act_q,
                          void* stream) {
    return moe_pack_launch(act_f, ng, nb_d, n_slots, act_q, (cudaStream_t)stream);
}

static int moe_down_launch(int ggml_type, const qk_moe_slot* slots, int slot_off, int n_slots,
                           const void* act_q, size_t nact, float* y, int K, int N,
                           size_t row_bytes, int accumulate, cudaStream_t st) {
    if (dp4a_ensure_init() != 0) return 3;
    if (slots == NULL || act_q == NULL || y == NULL) return -1;
    if (K <= 0 || N <= 0 || (K & 255) != 0 || slot_off < 0 || n_slots <= 0) return -1;
    const int nb = K >> 8;
    const size_t need = (size_t)nb * sizeof(qk_act_block) * (size_t)n_slots;
    if (nact < need || need > 32768) return -1;
    size_t rb = 0;
    if (dq_row_bytes(ggml_type, K, &rb) != 0 || rb != row_bytes) return -1;
    dim3 grid((unsigned)((N + DQ_WARPS - 1) / DQ_WARPS));
    const uint8_t* ap = reinterpret_cast<const uint8_t*>(act_q);
    switch (ggml_type) {
        case DT_Q8_0: k_moe_down<DT_Q8_0><<<grid, DQ_THREADS, need, st>>>(slots, slot_off, n_slots, ap, y, K, N, rb, accumulate); break;
        case DT_Q4_K: k_moe_down<DT_Q4_K><<<grid, DQ_THREADS, need, st>>>(slots, slot_off, n_slots, ap, y, K, N, rb, accumulate); break;
        case DT_Q5_K: k_moe_down<DT_Q5_K><<<grid, DQ_THREADS, need, st>>>(slots, slot_off, n_slots, ap, y, K, N, rb, accumulate); break;
        case DT_Q6_K: k_moe_down<DT_Q6_K><<<grid, DQ_THREADS, need, st>>>(slots, slot_off, n_slots, ap, y, K, N, rb, accumulate); break;
        case DT_IQ4_XS: k_moe_down<DT_IQ4_XS><<<grid, DQ_THREADS, need, st>>>(slots, slot_off, n_slots, ap, y, K, N, rb, accumulate); break;
        default: return -1;
    }
    cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        cudaGetLastError();
        return -2;
    }
    return 0;
}

int qk_moe_down_q8(int ggml_type, const qk_moe_slot* slots, int slot_off, int n_slots,
                   const void* act_q, size_t nact, float* y, int K, int N, size_t row_bytes,
                   int accumulate) {
    return moe_down_launch(ggml_type, slots, slot_off, n_slots, act_q, nact, y, K, N, row_bytes,
                           accumulate, (cudaStream_t)0);
}

int qk_moe_down_q8_on(int ggml_type, const qk_moe_slot* slots, int slot_off, int n_slots,
                      const void* act_q, size_t nact, float* y, int K, int N, size_t row_bytes,
                      int accumulate, void* stream) {
    return moe_down_launch(ggml_type, slots, slot_off, n_slots, act_q, nact, y, K, N, row_bytes,
                           accumulate, (cudaStream_t)stream);
}

template <int T>
__global__ void __launch_bounds__(128) k_fp_small_gemv(const void* __restrict__ w,
                                                       const float* __restrict__ xg,
                                                       float* __restrict__ y, int K, int N,
                                                       size_t row_bytes) {
    __shared__ float part[4];
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int wi = tid >> 5;
    const int n4 = K >> 2;
    const int row = blockIdx.x;
    if (row < N) {
        const uint8_t* rp = reinterpret_cast<const uint8_t*>(w) + (size_t)row * row_bytes;
        const int k0 = (n4 * wi) / 4;
        const int k1 = (n4 * (wi + 1)) / 4;
        float acc = 0.0f;
        const float4* xs4 = reinterpret_cast<const float4*>(xg);
        if constexpr (T == 0) {
            const float4* rf4 = reinterpret_cast<const float4*>(rp);
            for (int i = k0 + lane; i < k1; i += 32) {
                const float4 wv = __ldcs(rf4 + i);
                const float4 xv = __ldg(xs4 + i);
                acc = fmaf(wv.x, xv.x, acc);
                acc = fmaf(wv.y, xv.y, acc);
                acc = fmaf(wv.z, xv.z, acc);
                acc = fmaf(wv.w, xv.w, acc);
            }
        } else {
            const uint2* rb = reinterpret_cast<const uint2*>(rp);
            for (int i = k0 + lane; i < k1; i += 32) {
                const uint2 wv = __ldcs(rb + i);
                const float4 xv = __ldg(xs4 + i);
                const float w0 = __uint_as_float((uint32_t)(wv.x & 0xFFFFu) << 16);
                const float w1 = __uint_as_float((uint32_t)(wv.x >> 16) << 16);
                const float w2 = __uint_as_float((uint32_t)(wv.y & 0xFFFFu) << 16);
                const float w3 = __uint_as_float((uint32_t)(wv.y >> 16) << 16);
                acc = fmaf(w0, xv.x, acc);
                acc = fmaf(w1, xv.y, acc);
                acc = fmaf(w2, xv.z, acc);
                acc = fmaf(w3, xv.w, acc);
            }
        }
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) acc += __shfl_down_sync(0xffffffffu, acc, off);
        if (lane == 0) part[wi] = acc;
    }
    __syncthreads();
    if (tid == 0 && row < N) {
        y[row] = (part[0] + part[1]) + (part[2] + part[3]);
    }
}

int qk_gemv_fp_small(int ggml_type, uint64_t w, int K, int N, uint64_t x_dev, uint64_t y_dev) {
    if (dp4a_ensure_init() != 0) return 3;
    if (w == 0 || K <= 0 || N <= 0 || (K & 3) != 0 || K > 4096) return -1;
    if (ggml_type != 0 && ggml_type != 30) return -1;
    if ((w & 15u) != 0 || x_dev == 0 || y_dev == 0) return -1;
    size_t rb = ggml_type == 0 ? (size_t)K * 4 : (size_t)K * 2;
    const void* wp = reinterpret_cast<const void*>(uintptr_t(w));
    const float* xp = reinterpret_cast<const float*>(uintptr_t(x_dev));
    float* yp = reinterpret_cast<float*>(uintptr_t(y_dev));
    if (ggml_type == 0) {
        k_fp_small_gemv<0><<<(unsigned)N, 128>>>(wp, xp, yp, K, N, rb);
    } else {
        k_fp_small_gemv<30><<<(unsigned)N, 128>>>(wp, xp, yp, K, N, rb);
    }
    cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        cudaGetLastError();
        return -2;
    }
    return 0;
}
