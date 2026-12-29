#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <stdint.h>
#include <stddef.h>
#include <string.h>
#include "qkernels.h"

static __device__ __forceinline__ float hcr7_half(uint16_t bits) {
    return __half2float(__ushort_as_half(bits));
}
static __device__ __forceinline__ float hcr7_wsum(float v) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) v += __shfl_down_sync(0xffffffffu, v, off);
    return v;
}

static __device__ __forceinline__ void hcr7_q6k(const uint8_t* blk, const float* __restrict__ x,
                                                int lane, float& acc) {
    const float d = hcr7_half(*reinterpret_cast<const uint16_t*>(blk + 208));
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
    const float* xc = x;
    float4 x0 = *reinterpret_cast<const float4*>(xc + e);
    float4 x1 = *reinterpret_cast<const float4*>(xc + e + 64);
    acc = fmaf(qlo[0], x0.x, acc);
    acc = fmaf(qlo[1], x0.y, acc);
    acc = fmaf(qlo[2], x0.z, acc);
    acc = fmaf(qlo[3], x0.w, acc);
    acc = fmaf(qhi[0], x1.x, acc);
    acc = fmaf(qhi[1], x1.y, acc);
    acc = fmaf(qhi[2], x1.z, acc);
    acc = fmaf(qhi[3], x1.w, acc);
}

static __device__ __forceinline__ void hcr7_q80c4(const uint8_t* buf, int kbase,
                                                  const float* __restrict__ x, int lane, float& acc) {
    const int b = lane >> 3;
    const int r0 = (lane & 7) << 2;
    const uint8_t* blk = buf + b * 34;
    const float d = hcr7_half(*reinterpret_cast<const uint16_t*>(blk));
    const uint16_t w0 = *reinterpret_cast<const uint16_t*>(blk + 2 + r0);
    const uint16_t w1 = *reinterpret_cast<const uint16_t*>(blk + 4 + r0);
    const int k = kbase + (b << 5) + r0;
    const float q0 = d * (float)(int)(int8_t)(w0 & 0xFF);
    const float q1 = d * (float)(int)(int8_t)(w0 >> 8);
    const float q2 = d * (float)(int)(int8_t)(w1 & 0xFF);
    const float q3 = d * (float)(int)(int8_t)(w1 >> 8);
    float4 xv = *reinterpret_cast<const float4*>(x + k);
    acc = fmaf(q0, xv.x, acc);
    acc = fmaf(q1, xv.y, acc);
    acc = fmaf(q2, xv.z, acc);
    acc = fmaf(q3, xv.w, acc);
}

template <int T>
__global__ void __launch_bounds__(256) k_hc_up_r7(
        const void* __restrict__ w, const float* __restrict__ r_all,
        const float* __restrict__ xn, float* __restrict__ mixed,
        int K, int ne, int hcu, float inv_hc, size_t row_bytes, int has_inj,
        unsigned int* __restrict__ counter, unsigned int base) {
    __shared__ float slo[256];
    __shared__ int s_t;
    extern __shared__ __align__(16) uint8_t tile[];
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    if (tid < 256) {
        const float v = r_all[tid] * inv_hc;
        slo[tid] = v / (1.0f + expf(-v));
    }
    if (has_inj && blockIdx.x == 0 && tid < hcu) {
        mixed[ne + tid] = r_all[K + tid] * inv_hc;
    }
    __syncthreads();
    const int ntiles = (ne + 7) / 8;
    const int seg_u4 = (int)((8 * row_bytes) >> 4);
    const int total_u4 = hcu * seg_u4;
    const uint8_t* wbase = (const uint8_t*)w;
    for (;;) {
        if (tid == 0) s_t = (int)(atomicAdd(counter, 1u) - base);
        __syncthreads();
        const int t = s_t;
        if (t >= ntiles) break;
        const int e0 = t * 8;
        for (int i = tid; i < total_u4; i += 256) {
            int s2 = 0, off = i;
            if (off >= seg_u4) { off -= seg_u4; s2 = 1; }
            if (off >= seg_u4) { off -= seg_u4; s2 = 2; }
            if (off >= seg_u4) { off -= seg_u4; s2 = 3; }
            const uint4* src = reinterpret_cast<const uint4*>(wbase + (size_t)(s2 * ne + e0) * row_bytes);
            reinterpret_cast<uint4*>(tile)[i] = __ldg(src + off);
        }
        __syncthreads();
        const int e = t * 8 + warp;
        if (e < ne) {
            float mixv = 0.0f;
            for (int s2 = 0; s2 < hcu; ++s2) {
                const uint8_t* rp = tile + ((size_t)s2 * 8 + warp) * row_bytes;
                float acc = 0.0f;
                if constexpr (T == 14) {
                    hcr7_q6k(rp, slo, lane, acc);
                } else {
                    hcr7_q80c4(rp, 0, slo, lane, acc);
                    hcr7_q80c4(rp + 4 * 34, 128, slo, lane, acc);
                }
                acc = hcr7_wsum(acc);
                if (lane == 0) mixv += xn[s2 * ne + e] * (1.0f / (1.0f + expf(-acc)));
            }
            if (lane == 0) mixed[e] = mixv * inv_hc;
        }
        __syncthreads();
    }
}

static int hcr7_nsm(void) {
    static int n = 0;
    if (n <= 0) {
        int d = 0;
        if (cudaDeviceGetAttribute(&d, cudaDevAttrMultiProcessorCount, 0) != cudaSuccess || d <= 0) d = 20;
        n = d;
    }
    return n;
}

static unsigned int* g_hcr7_ctr = NULL;
static unsigned int g_hcr7_base = 0u;
static int g_hcr7_mb[2] = {0, 0};

void qk_hc_r7_shutdown(void) {
    if (g_hcr7_ctr) {
        if (cudaFree(g_hcr7_ctr) != cudaSuccess) cudaGetLastError();
    }
    g_hcr7_ctr = NULL;
    g_hcr7_base = 0u;
    g_hcr7_mb[0] = 0;
    g_hcr7_mb[1] = 0;
}

static unsigned int* hcr7_counter(void) {
    if (!g_hcr7_ctr) {
        if (cudaMalloc((void**)&g_hcr7_ctr, sizeof(unsigned int)) != cudaSuccess) {
            cudaGetLastError();
            g_hcr7_ctr = NULL;
            return NULL;
        }
        cudaMemset(g_hcr7_ctr, 0, sizeof(unsigned int));
    }
    return g_hcr7_ctr;
}

/* Fixed-shape fast path: K == 256, hcu == 4, ne % 8 == 0, and Q8_0/Q6_K rows
 * of 272/210 bytes; other shapes return -1 so the caller falls back. */
int qk_hc_up_r7(int ggml_type, uint64_t w, const float* r_all, const float* xn, float* mixed,
                int K, int ne, int hcu, float inv_hc, int has_inj) {
    if (w == 0 || !r_all || !xn || !mixed) return -1;
    if (K != 256 || ne <= 0 || hcu != 4 || (ne & 7) != 0) return -1;
    if ((w & 15u) != 0) return -1;
    size_t rb = 0;
    if (ggml_type == 8) rb = 272;
    else if (ggml_type == 14) rb = 210;
    else return -1;
    const size_t smem = (size_t)hcu * 8 * rb;
    if (smem > 32768) return -1;
    const int ti = (ggml_type == 14) ? 0 : 1;
    if (g_hcr7_mb[ti] <= 0) {
        int blocks = 0;
        if (ggml_type == 14) {
            cudaOccupancyMaxActiveBlocksPerMultiprocessor(&blocks, k_hc_up_r7<14>, 256, smem);
        } else {
            cudaOccupancyMaxActiveBlocksPerMultiprocessor(&blocks, k_hc_up_r7<8>, 256, smem);
        }
        if (blocks < 1) blocks = 1;
        g_hcr7_mb[ti] = blocks;
    }
    int grid = hcr7_nsm() * g_hcr7_mb[ti];
    const int ntiles = (ne + 7) / 8;
    if (grid > ntiles) grid = ntiles;
    unsigned int* ctr = hcr7_counter();
    if (!ctr) return -2;
    const unsigned int b0 = g_hcr7_base;
    g_hcr7_base += (unsigned int)(ntiles + grid);
    if (ggml_type == 14) {
        k_hc_up_r7<14><<<grid, 256, smem>>>((const void*)(uintptr_t)w, r_all, xn, mixed, K, ne,
                                           hcu, inv_hc, rb, has_inj, ctr, b0);
    } else {
        k_hc_up_r7<8><<<grid, 256, smem>>>((const void*)(uintptr_t)w, r_all, xn, mixed, K, ne,
                                          hcu, inv_hc, rb, has_inj, ctr, b0);
    }
    cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        cudaGetLastError();
        return -2;
    }
    return 0;
}
