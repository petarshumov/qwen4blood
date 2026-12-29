#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <stdint.h>
#include <stddef.h>
#include <math.h>

#include "qkernels.h"
#include "qshim_internal.h"
#include "qdp4a.h"

__device__ __forceinline__ float warp_all_sum(float v) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_xor_sync(0xffffffffu, v, off);
    }
    return v;
}

__global__ void k_gdn_d128(const float* __restrict__ q, const float* __restrict__ k,
                           const float* __restrict__ v, const float* __restrict__ g,
                           const float* __restrict__ beta, float* __restrict__ state,
                           float* __restrict__ out, int n_k_heads) {
    const int hv = blockIdx.x;
    const int hk = hv % n_k_heads;
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    __shared__ __align__(16) float sk[128];
    __shared__ __align__(16) float sq[128];
    if (threadIdx.x < 32) {
        reinterpret_cast<float4*>(sk)[threadIdx.x] =
            reinterpret_cast<const float4*>(k + (size_t)hk * 128)[threadIdx.x];
        reinterpret_cast<float4*>(sq)[threadIdx.x] =
            reinterpret_cast<const float4*>(q + (size_t)hk * 128)[threadIdx.x];
    }
    __syncthreads();
    const float4 k4 = reinterpret_cast<const float4*>(sk)[lane];
    const float4 q4 = reinterpret_cast<const float4*>(sq)[lane];
    const float e = expf(g[hv]);
    const float b = beta[hv];
    const float scale = 1.0f / sqrtf(128.0f);
    float* base = state + (size_t)hv * 16384;
    const float* vrow = v + (size_t)hv * 128;
    float* orow = out + (size_t)hv * 128;
    for (int j = warp; j < 128; j += 8) {
        float4* r = reinterpret_cast<float4*>(base + (size_t)j * 128) + lane;
        float4 m = *r;
        m.x *= e;
        m.y *= e;
        m.z *= e;
        m.w *= e;
        float s = m.x * k4.x + m.y * k4.y + m.z * k4.z + m.w * k4.w;
        s = warp_all_sum(s);
        const float delta = (vrow[j] - s) * b;
        m.x += delta * k4.x;
        m.y += delta * k4.y;
        m.z += delta * k4.z;
        m.w += delta * k4.w;
        *r = m;
        float acc = m.x * q4.x + m.y * q4.y + m.z * q4.z + m.w * q4.w;
        acc = warp_all_sum(acc);
        if (lane == 0) orow[j] = acc * scale;
    }
}

__global__ void k_gdn_generic(const float* __restrict__ q, const float* __restrict__ k,
                              const float* __restrict__ v, const float* __restrict__ g,
                              const float* __restrict__ beta, float* __restrict__ state,
                              float* __restrict__ out, int d, int n_k_heads) {
    extern __shared__ float sm[];
    float* sk = sm;
    float* sq = sm + d;
    const int hv = blockIdx.x;
    const int hk = hv % n_k_heads;
    for (int i = threadIdx.x; i < d; i += blockDim.x) {
        sk[i] = k[(size_t)hk * d + i];
        sq[i] = q[(size_t)hk * d + i];
    }
    __syncthreads();
    const float e = expf(g[hv]);
    const float b = beta[hv];
    const float scale = 1.0f / sqrtf((float)d);
    float* rowbase = state + (size_t)hv * (size_t)d * (size_t)d;
    for (int j = threadIdx.x; j < d; j += blockDim.x) {
        float* r = rowbase + (size_t)j * d;
        float s = 0.0f;
        for (int i = 0; i < d; ++i) {
            float m = r[i] * e;
            r[i] = m;
            s += m * sk[i];
        }
        const float delta = (v[(size_t)hv * d + j] - s) * b;
        float acc = 0.0f;
        for (int i = 0; i < d; ++i) {
            float m = r[i] + delta * sk[i];
            r[i] = m;
            acc += m * sq[i];
        }
        out[(size_t)hv * d + j] = acc * scale;
    }
}

__global__ void k_attn_token(const float* __restrict__ q, const float* __restrict__ kv, int n_kv,
                             const uint8_t* __restrict__ allowed, int n_head, int n_head_kv,
                             int head_dim, float kq_scale, size_t stride, size_t k_base,
                             size_t v_base, float* __restrict__ out, float* __restrict__ scores) {
    const int h = blockIdx.x;
    const int tid = threadIdx.x;
    const int nthreads = blockDim.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int nwarps = nthreads >> 5;
    const int group = n_head / n_head_kv;
    const int kh = h / group;
    const float* qh = q + (size_t)h * head_dim;
    float* sc = scores + (size_t)h * n_kv;
    __shared__ float red[32];
    for (int t = warp; t < n_kv; t += nwarps) {
        if (allowed[t]) {
            const float* kt = kv + (size_t)t * stride + k_base + (size_t)kh * head_dim;
            float s = 0.0f;
            for (int i = lane; i < head_dim; i += 32) s += qh[i] * kt[i];
#pragma unroll
            for (int off = 16; off > 0; off >>= 1) s += __shfl_down_sync(0xffffffffu, s, off);
            if (lane == 0) sc[t] = s * kq_scale;
        } else if (lane == 0) {
            sc[t] = -1.0e30f;
        }
    }
    __syncthreads();
    float lmax = -3.4e38f;
    for (int t = tid; t < n_kv; t += nthreads) {
        float vv = sc[t];
        if (vv > lmax) lmax = vv;
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        float o = __shfl_down_sync(0xffffffffu, lmax, off);
        if (o > lmax) lmax = o;
    }
    if (lane == 0) red[warp] = lmax;
    __syncthreads();
    float m = -3.4e38f;
    for (int w = 0; w < nwarps; ++w) {
        if (red[w] > m) m = red[w];
    }
    __syncthreads();
    float lsum = 0.0f;
    for (int t = tid; t < n_kv; t += nthreads) {
        float e = expf(sc[t] - m);
        sc[t] = e;
        lsum += e;
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) lsum += __shfl_down_sync(0xffffffffu, lsum, off);
    if (lane == 0) red[warp] = lsum;
    __syncthreads();
    float sum = 0.0f;
    for (int w = 0; w < nwarps; ++w) sum += red[w];
    const float inv = sum > 0.0f ? 1.0f / sum : 0.0f;
    for (int t = tid; t < n_kv; t += nthreads) sc[t] *= inv;
    __syncthreads();
    float* oh = out + (size_t)h * head_dim;
    for (int d = tid; d < head_dim; d += nthreads) {
        float acc = 0.0f;
        for (int t = 0; t < n_kv; ++t) {
            acc += sc[t] * kv[(size_t)t * stride + v_base + (size_t)kh * head_dim + d];
        }
        oh[d] = acc;
    }
}


__global__ void k_attn_batch(const float* __restrict__ q, const float* __restrict__ kv,
                             int n_kv0, const uint8_t* __restrict__ mask, int mask_stride,
                             int n_head, int n_head_kv, int head_dim, float kq_scale,
                             size_t stride, size_t k_base, size_t v_base, int vec4,
                             float* __restrict__ out) {
    extern __shared__ float sc[];
    const int h = blockIdx.x;
    const int t = blockIdx.y;
    const int n_kv = n_kv0 + t + 1;
    const int tid = threadIdx.x;
    const int nthreads = blockDim.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int nwarps = nthreads >> 5;
    const int group = n_head / n_head_kv;
    const int kh = h / group;
    const float* qh = q + ((size_t)t * n_head + h) * head_dim;
    float* oh = out + ((size_t)t * n_head + h) * head_dim;
    const uint8_t* mk = mask + (size_t)t * mask_stride;
    const size_t koff = k_base + (size_t)kh * head_dim;
    const size_t voff = v_base + (size_t)kh * head_dim;
    __shared__ float red[32];
    if (vec4) {
        const float4 qa = reinterpret_cast<const float4*>(qh)[lane];
        const float4 qb = reinterpret_cast<const float4*>(qh)[lane + 32];
        for (int c = warp; c < n_kv; c += nwarps) {
            if (mk[c]) {
                const float4* kc = reinterpret_cast<const float4*>(kv + (size_t)c * stride + koff);
                const float4 ka = kc[lane];
                const float4 kb = kc[lane + 32];
                float s = qa.x * ka.x + qa.y * ka.y + qa.z * ka.z + qa.w * ka.w +
                          qb.x * kb.x + qb.y * kb.y + qb.z * kb.z + qb.w * kb.w;
#pragma unroll
                for (int off = 16; off > 0; off >>= 1) s += __shfl_down_sync(0xffffffffu, s, off);
                if (lane == 0) sc[c] = s * kq_scale;
            } else if (lane == 0) {
                sc[c] = -1.0e30f;
            }
        }
    } else {
        for (int c = warp; c < n_kv; c += nwarps) {
            if (mk[c]) {
                const float* kc = kv + (size_t)c * stride + koff;
                float s = 0.0f;
                for (int i = lane; i < head_dim; i += 32) s += qh[i] * kc[i];
#pragma unroll
                for (int off = 16; off > 0; off >>= 1) s += __shfl_down_sync(0xffffffffu, s, off);
                if (lane == 0) sc[c] = s * kq_scale;
            } else if (lane == 0) {
                sc[c] = -1.0e30f;
            }
        }
    }
    __syncthreads();
    float lmax = -3.4e38f;
    for (int c = tid; c < n_kv; c += nthreads) {
        const float vv = sc[c];
        if (vv > lmax) lmax = vv;
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        const float o = __shfl_down_sync(0xffffffffu, lmax, off);
        if (o > lmax) lmax = o;
    }
    if (lane == 0) red[warp] = lmax;
    __syncthreads();
    float m = -3.4e38f;
    for (int w = 0; w < nwarps; ++w) {
        if (red[w] > m) m = red[w];
    }
    __syncthreads();
    float lsum = 0.0f;
    for (int c = tid; c < n_kv; c += nthreads) {
        const float e = expf(sc[c] - m);
        sc[c] = e;
        lsum += e;
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) lsum += __shfl_down_sync(0xffffffffu, lsum, off);
    if (lane == 0) red[warp] = lsum;
    __syncthreads();
    float sum = 0.0f;
    for (int w = 0; w < nwarps; ++w) sum += red[w];
    const float inv = sum > 0.0f ? 1.0f / sum : 0.0f;
    for (int c = tid; c < n_kv; c += nthreads) sc[c] *= inv;
    __syncthreads();
    for (int d = tid; d < head_dim; d += nthreads) {
        const float* vcol = kv + voff + d;
        float a0 = 0.0f;
        float a1 = 0.0f;
        float a2 = 0.0f;
        float a3 = 0.0f;
        int c = 0;
        for (; c + 3 < n_kv; c += 4) {
            a0 += sc[c] * vcol[(size_t)c * stride];
            a1 += sc[c + 1] * vcol[(size_t)(c + 1) * stride];
            a2 += sc[c + 2] * vcol[(size_t)(c + 2) * stride];
            a3 += sc[c + 3] * vcol[(size_t)(c + 3) * stride];
        }
        for (; c < n_kv; ++c) a0 += sc[c] * vcol[(size_t)c * stride];
        oh[d] = (a0 + a1) + (a2 + a3);
    }
}

__global__ void k_compact_mask(const uint8_t* __restrict__ mask, int mask_stride, int n_kv0,
                               int n_tokens, int cells_stride, int* __restrict__ cells,
                               int* __restrict__ counts) {
    const int t = blockIdx.x;
    if (t >= n_tokens) return;
    const int n_kv = n_kv0 + t + 1;
    const uint8_t* mk = mask + (size_t)t * mask_stride;
    int* out = cells + (size_t)t * cells_stride;
    const int tid = threadIdx.x;
    const int nt = blockDim.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int nwarps = nt >> 5;
    __shared__ int wsum[32];
    int total = 0;
    for (int base = 0; base < n_kv; base += nt) {
        const int c = base + tid;
        const int a = (c < n_kv) ? (mk[c] ? 1 : 0) : 0;
        int x = a;
        for (int off = 1; off < 32; off <<= 1) {
            const int v = __shfl_up_sync(0xffffffffu, x, off);
            if (lane >= off) x += v;
        }
        if (lane == 31) wsum[warp] = x;
        __syncthreads();
        int woff = 0;
        for (int w = 0; w < warp; ++w) woff += wsum[w];
        int bsum = 0;
        for (int w = 0; w < nwarps; ++w) bsum += wsum[w];
        const int pos = total + woff + (x - a);
        if (a) out[pos] = c;
        total += bsum;
        __syncthreads();
    }
    if (tid == 0) counts[t] = total;
}

__global__ void k_attn_batch_sparse(const float* __restrict__ q, const float* __restrict__ kv,
                                    int n_kv0, const uint8_t* __restrict__ mask, int mask_stride,
                                    const int* __restrict__ cells, int cells_stride,
                                    const int* __restrict__ counts, int n_head, int n_head_kv,
                                    int head_dim, float kq_scale, size_t stride, size_t k_base,
                                    size_t v_base, int vec4, float* __restrict__ out) {
    extern __shared__ float sc[];
    const int h = blockIdx.x;
    const int t = blockIdx.y;
    const int n_kv = n_kv0 + t + 1;
    const int n_all = counts[t];
    const bool dense = (long long)n_all * 8 >= (long long)n_kv * 7;
    const int n_sc = dense ? n_kv : n_all;
    const int tid = threadIdx.x;
    const int nthreads = blockDim.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int nwarps = nthreads >> 5;
    const int group = n_head / n_head_kv;
    const int kh = h / group;
    const float* qh = q + ((size_t)t * n_head + h) * head_dim;
    float* oh = out + ((size_t)t * n_head + h) * head_dim;
    const int* cl = cells + (size_t)t * cells_stride;
    const uint8_t* mk = mask + (size_t)t * mask_stride;
    const size_t koff = k_base + (size_t)kh * head_dim;
    const size_t voff = v_base + (size_t)kh * head_dim;
    __shared__ float red[32];
    if (n_sc <= 0) {
        for (int d = tid; d < head_dim; d += nthreads) oh[d] = 0.0f;
        return;
    }
    if (dense) {
        if (vec4) {
            const float4 qa = reinterpret_cast<const float4*>(qh)[lane];
            const float4 qb = reinterpret_cast<const float4*>(qh)[lane + 32];
            for (int c = warp; c < n_kv; c += nwarps) {
                if (mk[c]) {
                    const float4* kc =
                        reinterpret_cast<const float4*>(kv + (size_t)c * stride + koff);
                    const float4 ka = kc[lane];
                    const float4 kb = kc[lane + 32];
                    float s = qa.x * ka.x + qa.y * ka.y + qa.z * ka.z + qa.w * ka.w +
                              qb.x * kb.x + qb.y * kb.y + qb.z * kb.z + qb.w * kb.w;
#pragma unroll
                    for (int off = 16; off > 0; off >>= 1)
                        s += __shfl_down_sync(0xffffffffu, s, off);
                    if (lane == 0) sc[c] = s * kq_scale;
                } else if (lane == 0) {
                    sc[c] = -1.0e30f;
                }
            }
        } else {
            for (int c = warp; c < n_kv; c += nwarps) {
                if (mk[c]) {
                    const float* kc = kv + (size_t)c * stride + koff;
                    float s = 0.0f;
                    for (int i = lane; i < head_dim; i += 32) s += qh[i] * kc[i];
#pragma unroll
                    for (int off = 16; off > 0; off >>= 1)
                        s += __shfl_down_sync(0xffffffffu, s, off);
                    if (lane == 0) sc[c] = s * kq_scale;
                } else if (lane == 0) {
                    sc[c] = -1.0e30f;
                }
            }
        }
    } else if (vec4) {
        const float4 qa = reinterpret_cast<const float4*>(qh)[lane];
        const float4 qb = reinterpret_cast<const float4*>(qh)[lane + 32];
        for (int j = warp; j < n_all; j += nwarps) {
            const int c = cl[j];
            const float4* kc = reinterpret_cast<const float4*>(kv + (size_t)c * stride + koff);
            const float4 ka = kc[lane];
            const float4 kb = kc[lane + 32];
            float s = qa.x * ka.x + qa.y * ka.y + qa.z * ka.z + qa.w * ka.w +
                      qb.x * kb.x + qb.y * kb.y + qb.z * kb.z + qb.w * kb.w;
#pragma unroll
            for (int off = 16; off > 0; off >>= 1) s += __shfl_down_sync(0xffffffffu, s, off);
            if (lane == 0) sc[j] = s * kq_scale;
        }
    } else {
        for (int j = warp; j < n_all; j += nwarps) {
            const int c = cl[j];
            const float* kc = kv + (size_t)c * stride + koff;
            float s = 0.0f;
            for (int i = lane; i < head_dim; i += 32) s += qh[i] * kc[i];
#pragma unroll
            for (int off = 16; off > 0; off >>= 1) s += __shfl_down_sync(0xffffffffu, s, off);
            if (lane == 0) sc[j] = s * kq_scale;
        }
    }
    __syncthreads();
    float lmax = -3.4e38f;
    for (int j = tid; j < n_sc; j += nthreads) {
        const float vv = sc[j];
        if (vv > lmax) lmax = vv;
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        const float o = __shfl_down_sync(0xffffffffu, lmax, off);
        if (o > lmax) lmax = o;
    }
    if (lane == 0) red[warp] = lmax;
    __syncthreads();
    float m = -3.4e38f;
    for (int w = 0; w < nwarps; ++w) {
        if (red[w] > m) m = red[w];
    }
    __syncthreads();
    float lsum = 0.0f;
    for (int j = tid; j < n_sc; j += nthreads) {
        const float e = expf(sc[j] - m);
        sc[j] = e;
        lsum += e;
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) lsum += __shfl_down_sync(0xffffffffu, lsum, off);
    if (lane == 0) red[warp] = lsum;
    __syncthreads();
    float sum = 0.0f;
    for (int w = 0; w < nwarps; ++w) sum += red[w];
    const float inv = sum > 0.0f ? 1.0f / sum : 0.0f;
    for (int j = tid; j < n_sc; j += nthreads) sc[j] *= inv;
    __syncthreads();
    if (dense) {
        for (int d = tid; d < head_dim; d += nthreads) {
            const float* vcol = kv + voff + d;
            float a0 = 0.0f;
            float a1 = 0.0f;
            float a2 = 0.0f;
            float a3 = 0.0f;
            int c = 0;
            for (; c + 3 < n_kv; c += 4) {
                a0 += sc[c] * vcol[(size_t)c * stride];
                a1 += sc[c + 1] * vcol[(size_t)(c + 1) * stride];
                a2 += sc[c + 2] * vcol[(size_t)(c + 2) * stride];
                a3 += sc[c + 3] * vcol[(size_t)(c + 3) * stride];
            }
            for (; c < n_kv; ++c) a0 += sc[c] * vcol[(size_t)c * stride];
            oh[d] = (a0 + a1) + (a2 + a3);
        }
    } else {
        for (int d = tid; d < head_dim; d += nthreads) {
            const float* vcol = kv + voff + d;
            float a0 = 0.0f;
            float a1 = 0.0f;
            float a2 = 0.0f;
            float a3 = 0.0f;
            int j = 0;
            for (; j + 3 < n_all; j += 4) {
                const int c0 = cl[j];
                const int c1 = cl[j + 1];
                const int c2 = cl[j + 2];
                const int c3 = cl[j + 3];
                a0 += sc[j] * vcol[(size_t)c0 * stride];
                a1 += sc[j + 1] * vcol[(size_t)c1 * stride];
                a2 += sc[j + 2] * vcol[(size_t)c2 * stride];
                a3 += sc[j + 3] * vcol[(size_t)c3 * stride];
            }
            for (; j < n_all; ++j) a0 += sc[j] * vcol[(size_t)cl[j] * stride];
            oh[d] = (a0 + a1) + (a2 + a3);
        }
    }
}

__device__ __forceinline__ double warp_all_sum_d(double v) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_xor_sync(0xffffffffu, v, off);
    }
    return v;
}

__global__ void k_rmsnorm(const float* __restrict__ x, const float* __restrict__ w, float eps,
                          float* __restrict__ out, int n, int n_rows) {
    const int r = blockIdx.x;
    if (r >= n_rows) return;
    const float* xr = x + (size_t)r * n;
    float* orow = out + (size_t)r * n;
    double ss = 0.0;
    for (int i = threadIdx.x; i < n; i += blockDim.x) {
        float v = xr[i];
        ss += (double)v * (double)v;
    }
    ss = warp_all_sum_d(ss);
    __shared__ double red[32];
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int nwarps = blockDim.x >> 5;
    if (lane == 0) red[warp] = ss;
    __syncthreads();
    double tot = 0.0;
    for (int i = 0; i < nwarps; ++i) tot += red[i];
    const float mean = (float)(tot / (double)n);
    const float rr = 1.0f / sqrtf(mean + eps);
    for (int i = threadIdx.x; i < n; i += blockDim.x) orow[i] = xr[i] * rr * w[i];
}

__global__ void k_l2norm(const float* __restrict__ x, float eps, float* __restrict__ out, int n,
                         int n_rows) {
    const int r = blockIdx.x;
    if (r >= n_rows) return;
    const float* xr = x + (size_t)r * n;
    float* orow = out + (size_t)r * n;
    double ss = 0.0;
    for (int i = threadIdx.x; i < n; i += blockDim.x) {
        float v = xr[i];
        ss += (double)v * (double)v;
    }
    ss = warp_all_sum_d(ss);
    __shared__ double red[32];
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int nwarps = blockDim.x >> 5;
    if (lane == 0) red[warp] = ss;
    __syncthreads();
    double tot = 0.0;
    for (int i = 0; i < nwarps; ++i) tot += red[i];
    const float mean = (float)(tot / (double)n);
    const float fn = (float)n;
    const float rr = 1.0f / sqrtf(mean + eps / fn);
    const float sc = 1.0f / sqrtf(fn);
    for (int i = threadIdx.x; i < n; i += blockDim.x) orow[i] = (xr[i] * rr) * sc;
}

__global__ void k_rope(const float* __restrict__ x, const float* __restrict__ cv,
                       const float* __restrict__ sv, float* __restrict__ out, int head_dim,
                       int n_rot, int n_rows) {
    const int r = blockIdx.x;
    if (r >= n_rows) return;
    const float* xr = x + (size_t)r * head_dim;
    float* orow = out + (size_t)r * head_dim;
    const int half = n_rot / 2;
    for (int i = threadIdx.x; i < head_dim; i += blockDim.x) {
        if (i < half) {
            const float x0 = xr[i];
            const float x1 = xr[i + half];
            orow[i] = x0 * cv[i] - x1 * sv[i];
            orow[i + half] = x0 * sv[i] + x1 * cv[i];
        } else if (i >= n_rot) {
            orow[i] = xr[i];
        }
    }
}

static int launch_check(void) {
    cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        cudaGetLastError();
        return -2;
    }
    return 0;
}

int qk_gdn_step(const float* q, const float* k, const float* v, const float* g,
                const float* beta, float* state, float* out, int d_state, int n_k_heads,
                int n_v_heads) {
    if (!q || !k || !v || !g || !beta || !state || !out) return -1;
    if (d_state <= 0 || d_state > 4096 || n_k_heads <= 0 || n_v_heads <= 0) return -1;
    if (d_state == 128) {
        k_gdn_d128<<<n_v_heads, 256>>>(q, k, v, g, beta, state, out, n_k_heads);
    } else {
        const size_t smem = (size_t)2 * (size_t)d_state * sizeof(float);
        int threads = d_state < 256 ? d_state : 256;
        if (threads < 32) threads = 32;
        threads = (threads + 31) & ~31;
        k_gdn_generic<<<n_v_heads, threads, smem>>>(q, k, v, g, beta, state, out, d_state,
                                                    n_k_heads);
    }
    return launch_check();
}

#define GDN_BATCH_ROWS 16

__global__ void __launch_bounds__(256) k_gdn_batch_d128(
    const float* __restrict__ qa, const float* __restrict__ ka,
    const float* __restrict__ va, const float* __restrict__ ga,
    const float* __restrict__ ba, float* __restrict__ state,
    float* __restrict__ outa, int nt, int n_k_heads, int n_v_heads) {
    const int hv = blockIdx.x;
    const int rb = blockIdx.y;
    const int j0 = rb * GDN_BATCH_ROWS;
    const int hk = hv % n_k_heads;
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    __shared__ __align__(16) float sk[128];
    __shared__ __align__(16) float sq[128];
    __shared__ __align__(16) float sm[GDN_BATCH_ROWS * 128];
    float* sb = state + (size_t)hv * 16384 + (size_t)j0 * 128;
    const float4* sb4 = reinterpret_cast<const float4*>(sb);
    float4* sbw4 = reinterpret_cast<float4*>(sb);
    float4* sm4 = reinterpret_cast<float4*>(sm);
    for (int i = threadIdx.x; i < GDN_BATCH_ROWS * 32; i += 256) sm4[i] = sb4[i];
    const float scale = 1.0f / sqrtf(128.0f);
    for (int t = 0; t < nt; ++t) {
        const float* qt = qa + ((size_t)t * n_k_heads + hk) * 128;
        const float* kt = ka + ((size_t)t * n_k_heads + hk) * 128;
        if (threadIdx.x < 32) {
            reinterpret_cast<float4*>(sk)[threadIdx.x] =
                reinterpret_cast<const float4*>(kt)[threadIdx.x];
            reinterpret_cast<float4*>(sq)[threadIdx.x] =
                reinterpret_cast<const float4*>(qt)[threadIdx.x];
        }
        __syncthreads();
        const float4 k4 = reinterpret_cast<const float4*>(sk)[lane];
        const float4 q4 = reinterpret_cast<const float4*>(sq)[lane];
        const float e = expf(ga[(size_t)t * n_v_heads + hv]);
        const float b = ba[(size_t)t * n_v_heads + hv];
        const float* vt = va + ((size_t)t * n_v_heads + hv) * 128 + j0;
        float* ot = outa + ((size_t)t * n_v_heads + hv) * 128 + j0;
        const int r0 = warp * (GDN_BATCH_ROWS / 8);
#pragma unroll
        for (int r = 0; r < GDN_BATCH_ROWS / 8; ++r) {
            const int j = r0 + r;
            float4* m4 = sm4 + j * 32 + lane;
            float4 m = *m4;
            m.x *= e;
            m.y *= e;
            m.z *= e;
            m.w *= e;
            float s = m.x * k4.x + m.y * k4.y + m.z * k4.z + m.w * k4.w;
            s = warp_all_sum(s);
            const float delta = (vt[j] - s) * b;
            m.x += delta * k4.x;
            m.y += delta * k4.y;
            m.z += delta * k4.z;
            m.w += delta * k4.w;
            *m4 = m;
            float acc = m.x * q4.x + m.y * q4.y + m.z * q4.z + m.w * q4.w;
            acc = warp_all_sum(acc);
            if (lane == 0) ot[j] = acc * scale;
        }
        __syncthreads();
    }
    for (int i = threadIdx.x; i < GDN_BATCH_ROWS * 32; i += 256) sbw4[i] = sm4[i];
}

int qk_gdn_batch(const float* q, const float* k, const float* v, const float* g,
                 const float* beta, float* state, float* out, int nt, int d_state,
                 int n_k_heads, int n_v_heads) {
    if (!q || !k || !v || !g || !beta || !state || !out) return -1;
    if (nt <= 0 || d_state != 128 || n_k_heads <= 0 || n_v_heads <= 0) return -1;
    dim3 grid((unsigned)n_v_heads, (unsigned)(128 / GDN_BATCH_ROWS));
    k_gdn_batch_d128<<<grid, 256>>>(q, k, v, g, beta, state, out, nt, n_k_heads, n_v_heads);
    return launch_check();
}

int qk_attn_token(const float* q, const float* kv, int n_kv, const uint8_t* allowed, int n_head,
                  int n_head_kv, int head_dim, float kq_scale, size_t kv_token_stride,
                  size_t k_base, size_t v_base, float* out, float* scores) {
    if (!q || !kv || !allowed || !out || !scores) return -1;
    if (n_kv <= 0 || n_head <= 0 || n_head_kv <= 0 || n_head % n_head_kv != 0 || head_dim <= 0 ||
        head_dim > 1024)
        return -1;
    if (kv_token_stride < k_base + (size_t)n_head_kv * head_dim ||
        kv_token_stride < v_base + (size_t)n_head_kv * head_dim)
        return -1;
    const int threads = 256;
    k_attn_token<<<n_head, threads>>>(q, kv, n_kv, allowed, n_head, n_head_kv, head_dim, kq_scale,
                                      kv_token_stride, k_base, v_base, out, scores);
    return launch_check();
}

static int att_tiled_shape_ok(int n_head, int n_head_kv, int head_dim);
template <bool Q8>
static int att_tiled_run(const float* q, const float* kv, const int8_t* qkv, const float* qsc,
                         int n_kv0, int n_tokens, const uint8_t* mask, int mask_stride,
                         int n_head, int n_head_kv, float kq_scale, size_t stride,
                         size_t qstride, size_t k_base, size_t v_base, int* cells,
                         int cells_stride, int* counts, float* out);

int qk_attn_batch(const float* q, const float* kv, int n_kv0, int n_tokens,
                  const uint8_t* mask, int mask_stride, int n_head, int n_head_kv, int head_dim,
                  float kq_scale, size_t kv_token_stride, size_t k_base, size_t v_base,
                  float* out) {
    if (!q || !kv || !mask || !out) return -1;
    if (n_kv0 < 0 || n_tokens <= 0 || n_head <= 0 || n_head_kv <= 0 || n_head % n_head_kv != 0 ||
        head_dim <= 0 || head_dim > 1024)
        return -1;
    const int n_kv_max = n_kv0 + n_tokens;
    if (n_kv_max > QK_ATTN_BATCH_MAX_KV) return -1;
    if (mask_stride < n_kv_max) return -1;
    if (kv_token_stride < k_base + (size_t)n_head_kv * head_dim ||
        kv_token_stride < v_base + (size_t)n_head_kv * head_dim)
        return -1;
    const size_t smem = (size_t)n_kv_max * sizeof(float);
    const int vec4 = head_dim == 256 && (kv_token_stride & 3) == 0 && (k_base & 3) == 0 &&
                     (v_base & 3) == 0 && ((uintptr_t)q & 15) == 0 && ((uintptr_t)kv & 15) == 0 &&
                     ((uintptr_t)out & 15) == 0;
    k_attn_batch<<<dim3((unsigned)n_head, (unsigned)n_tokens), 256, smem>>>(
        q, kv, n_kv0, mask, mask_stride, n_head, n_head_kv, head_dim, kq_scale, kv_token_stride,
        k_base, v_base, vec4, out);
    return launch_check();
}

int qk_attn_batch_compact(const float* q, const float* kv, int n_kv0, int n_tokens,
                          const uint8_t* mask, int mask_stride, int n_head, int n_head_kv,
                          int head_dim, float kq_scale, size_t kv_token_stride, size_t k_base,
                          size_t v_base, int* cells, int cells_stride, int* counts, float* out) {
    if (!q || !kv || !mask || !out || !cells || !counts) return -1;
    if (n_kv0 < 0 || n_tokens <= 0 || n_head <= 0 || n_head_kv <= 0 || n_head % n_head_kv != 0 ||
        head_dim <= 0 || head_dim > 1024)
        return -1;
    const int n_kv_max = n_kv0 + n_tokens;
    if (n_kv_max > QK_ATTN_BATCH_MAX_KV) return -1;
    if (mask_stride < n_kv_max || cells_stride < n_kv_max) return -1;
    if (kv_token_stride < k_base + (size_t)n_head_kv * head_dim ||
        kv_token_stride < v_base + (size_t)n_head_kv * head_dim)
        return -1;
    if (att_tiled_shape_ok(n_head, n_head_kv, head_dim) && (kv_token_stride & 3) == 0 &&
        (k_base & 3) == 0 && (v_base & 3) == 0 && ((uintptr_t)q & 15) == 0 &&
        ((uintptr_t)kv & 15) == 0 && ((uintptr_t)out & 15) == 0) {
        k_compact_mask<<<n_tokens, 256>>>(mask, mask_stride, n_kv0, n_tokens, cells_stride, cells,
                                          counts);
        int rc0 = launch_check();
        if (rc0 != 0) return rc0;
        return att_tiled_run<false>(q, kv, NULL, NULL, n_kv0, n_tokens, mask, mask_stride, n_head,
                                    n_head_kv, kq_scale, kv_token_stride, kv_token_stride, k_base,
                                    v_base, cells, cells_stride, counts, out);
    }
    k_compact_mask<<<n_tokens, 256>>>(mask, mask_stride, n_kv0, n_tokens, cells_stride, cells,
                                      counts);
    int rc = launch_check();
    if (rc != 0) return rc;
    const size_t smem = (size_t)n_kv_max * sizeof(float);
    const int vec4 = head_dim == 256 && (kv_token_stride & 3) == 0 && (k_base & 3) == 0 &&
                     (v_base & 3) == 0 && ((uintptr_t)q & 15) == 0 && ((uintptr_t)kv & 15) == 0 &&
                     ((uintptr_t)out & 15) == 0;
    k_attn_batch_sparse<<<dim3((unsigned)n_head, (unsigned)n_tokens), 256, smem>>>(
        q, kv, n_kv0, mask, mask_stride, cells, cells_stride, counts, n_head, n_head_kv, head_dim,
        kq_scale, kv_token_stride, k_base, v_base, vec4, out);
    return launch_check();
}


#define ATT_TILE 16

__device__ __forceinline__ float att_warp_max(float v) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, off));
    return v;
}

__device__ __forceinline__ float att_warp_sum(float v) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) v += __shfl_xor_sync(0xffffffffu, v, off);
    return v;
}

__device__ __forceinline__ float att_dot56(const float* row, int lane, float4 qa, float4 qb) {
    const float4 ka = *reinterpret_cast<const float4*>(row + lane * 4);
    const float4 kb = *reinterpret_cast<const float4*>(row + 128 + lane * 4);
    return qa.x * ka.x + qa.y * ka.y + qa.z * ka.z + qa.w * ka.w +
           qb.x * kb.x + qb.y * kb.y + qb.z * kb.z + qb.w * kb.w;
}

__device__ __forceinline__ void att_acc56(float4* aa, float4* ab, const float* row, int lane,
                                          float p) {
    const float4 va = *reinterpret_cast<const float4*>(row + lane * 4);
    const float4 vb = *reinterpret_cast<const float4*>(row + 128 + lane * 4);
    aa->x = fmaf(p, va.x, aa->x);
    aa->y = fmaf(p, va.y, aa->y);
    aa->z = fmaf(p, va.z, aa->z);
    aa->w = fmaf(p, va.w, aa->w);
    ab->x = fmaf(p, vb.x, ab->x);
    ab->y = fmaf(p, vb.y, ab->y);
    ab->z = fmaf(p, vb.z, ab->z);
    ab->w = fmaf(p, vb.w, ab->w);
}

template <bool Q8>
__device__ __forceinline__ void att_load_tile(float* __restrict__ tile,
                                              const float* __restrict__ kv,
                                              const int8_t* __restrict__ qkv,
                                              const float* __restrict__ qsc, size_t stride,
                                              size_t qstride, size_t off, int t0, int n_valid,
                                              bool from_list, const int* __restrict__ cl,
                                              int tid) {
    if (!Q8) {
        const int total = n_valid * 64;
        for (int idx = tid; idx < total; idx += 256) {
            const int ci = idx >> 6;
            const int f4 = idx & 63;
            const int lg = from_list ? cl[t0 + ci] : (t0 + ci);
            const float4 v = *reinterpret_cast<const float4*>(kv + (size_t)lg * stride + off +
                                                               (size_t)f4 * 4);
            *reinterpret_cast<float4*>(tile + (size_t)ci * 256 + f4 * 4) = v;
        }
    } else {
        const int total = n_valid * 64;
        const int sstride = (int)(qstride >> 5);
        for (int idx = tid; idx < total; idx += 256) {
            const int ci = idx >> 6;
            const int d4 = (idx & 63) * 4;
            const int lg = from_list ? cl[t0 + ci] : (t0 + ci);
            const size_t base = (size_t)lg * qstride + off + (size_t)d4;
            int packed = 0;
            memcpy(&packed, qkv + base, 4);
            const float sc = qsc[(size_t)lg * (size_t)sstride + ((off + (size_t)d4) >> 5)];
            const int b0 = (int)(int8_t)(packed & 0xff);
            const int b1 = (int)(int8_t)((packed >> 8) & 0xff);
            const int b2 = (int)(int8_t)((packed >> 16) & 0xff);
            const int b3 = (int)(int8_t)((packed >> 24) & 0xff);
            float4 f;
            f.x = (__int_as_float(0x4B400000 + b0) - 12582912.0f) * sc;
            f.y = (__int_as_float(0x4B400000 + b1) - 12582912.0f) * sc;
            f.z = (__int_as_float(0x4B400000 + b2) - 12582912.0f) * sc;
            f.w = (__int_as_float(0x4B400000 + b3) - 12582912.0f) * sc;
            *reinterpret_cast<float4*>(tile + (size_t)ci * 256 + d4) = f;
        }
    }
}

__device__ __forceinline__ float att_row_softmax(float* sc, int nv, float* mp, float* lp) {
    const int lane = threadIdx.x & 31;
    const float sv = (lane < nv) ? sc[lane] : -3.0e38f;
    const float tm = att_warp_max(sv);
    const float m = *mp;
    const float mn = fmaxf(m, tm);
    const float alpha = (m > -1.0e29f) ? expf(m - mn) : 1.0f;
    const float pv = (sv > -1.0e29f) ? expf(sv - mn) : 0.0f;
    const float lsum = att_warp_sum(pv);
    *lp = (*lp) * alpha + lsum;
    *mp = mn;
    if (lane < nv) sc[lane] = pv;
    return alpha;
}

template <bool Q8>
__global__ void __launch_bounds__(256) k_attn_tiled(
    const float* __restrict__ q, const float* __restrict__ kv,
    const int8_t* __restrict__ qkv, const float* __restrict__ qsc, int n_kv0,
    const uint8_t* __restrict__ mask, int mask_stride, const int* __restrict__ cells,
    int cells_stride, const int* __restrict__ counts, int n_head, int n_head_kv, float kq_scale,
    size_t stride, size_t qstride, size_t k_base, size_t v_base, float* __restrict__ out) {
    extern __shared__ float sm[];
    float* tile = sm;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    float* sc = sm + (size_t)ATT_TILE * 256 + (size_t)warp * ATT_TILE;
    const int kh = blockIdx.x;
    const int t = blockIdx.y;
    const int h = kh * 8 + warp;
    float* oh = out + ((size_t)t * n_head + h) * 256;
    const int n_kv = n_kv0 + t + 1;
    const int n_all = counts[t];
    if (n_all <= 0) {
        const float4 z = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        *reinterpret_cast<float4*>(oh + lane * 4) = z;
        *reinterpret_cast<float4*>(oh + 128 + lane * 4) = z;
        return;
    }
    const bool dense = (long long)n_all * 8 >= (long long)n_kv * 7;
    const int n_iters = dense ? n_kv : n_all;
    const float* qp = q + ((size_t)t * n_head + h) * 256;
    const float4 qa = *reinterpret_cast<const float4*>(qp + lane * 4);
    const float4 qb = *reinterpret_cast<const float4*>(qp + 128 + lane * 4);
    float4 aa = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    float4 ab = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    float m = -3.0e38f;
    float l = 0.0f;
    const uint8_t* mk = mask + (size_t)t * mask_stride;
    const int* cl = cells + (size_t)t * cells_stride;
    const size_t koff = k_base + (size_t)kh * 256;
    const size_t voff = v_base + (size_t)kh * 256;
    for (int t0 = 0; t0 < n_iters; t0 += ATT_TILE) {
        int nv = n_iters - t0;
        if (nv > ATT_TILE) nv = ATT_TILE;
        att_load_tile<Q8>(tile, kv, qkv, qsc, stride, qstride, koff, t0, nv, !dense, cl, tid);
        __syncthreads();
        int i = 0;
        for (; i + 4 <= nv; i += 4) {
            float s0 = att_dot56(tile + (size_t)(i + 0) * 256, lane, qa, qb);
            float s1 = att_dot56(tile + (size_t)(i + 1) * 256, lane, qa, qb);
            float s2 = att_dot56(tile + (size_t)(i + 2) * 256, lane, qa, qb);
            float s3 = att_dot56(tile + (size_t)(i + 3) * 256, lane, qa, qb);
#pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                s0 += __shfl_down_sync(0xffffffffu, s0, off);
                s1 += __shfl_down_sync(0xffffffffu, s1, off);
                s2 += __shfl_down_sync(0xffffffffu, s2, off);
                s3 += __shfl_down_sync(0xffffffffu, s3, off);
            }
            if (lane == 0) {
                float r0 = s0 * kq_scale;
                float r1 = s1 * kq_scale;
                float r2 = s2 * kq_scale;
                float r3 = s3 * kq_scale;
                if (dense) {
                    if (!mk[t0 + i]) r0 = -1.0e30f;
                    if (!mk[t0 + i + 1]) r1 = -1.0e30f;
                    if (!mk[t0 + i + 2]) r2 = -1.0e30f;
                    if (!mk[t0 + i + 3]) r3 = -1.0e30f;
                }
                sc[i] = r0;
                sc[i + 1] = r1;
                sc[i + 2] = r2;
                sc[i + 3] = r3;
            }
        }
        for (; i < nv; ++i) {
            float s = att_dot56(tile + (size_t)i * 256, lane, qa, qb);
#pragma unroll
            for (int off = 16; off > 0; off >>= 1) s += __shfl_down_sync(0xffffffffu, s, off);
            if (lane == 0) {
                float res = s * kq_scale;
                if (dense && !mk[t0 + i]) res = -1.0e30f;
                sc[i] = res;
            }
        }
        __syncthreads();
        const float alpha = att_row_softmax(sc, nv, &m, &l);
        __syncthreads();
        att_load_tile<Q8>(tile, kv, qkv, qsc, stride, qstride, voff, t0, nv, !dense, cl, tid);
        __syncthreads();
        aa.x *= alpha;
        aa.y *= alpha;
        aa.z *= alpha;
        aa.w *= alpha;
        ab.x *= alpha;
        ab.y *= alpha;
        ab.z *= alpha;
        ab.w *= alpha;
        int vi = 0;
        for (; vi + 4 <= nv; vi += 4) {
            const float p0 = sc[vi];
            const float p1 = sc[vi + 1];
            const float p2 = sc[vi + 2];
            const float p3 = sc[vi + 3];
            att_acc56(&aa, &ab, tile + (size_t)(vi + 0) * 256, lane, p0);
            att_acc56(&aa, &ab, tile + (size_t)(vi + 1) * 256, lane, p1);
            att_acc56(&aa, &ab, tile + (size_t)(vi + 2) * 256, lane, p2);
            att_acc56(&aa, &ab, tile + (size_t)(vi + 3) * 256, lane, p3);
        }
        for (; vi < nv; ++vi)
            att_acc56(&aa, &ab, tile + (size_t)vi * 256, lane, sc[vi]);
        __syncthreads();
    }
    const float inv = l > 0.0f ? 1.0f / l : 0.0f;
    float4 oa;
    oa.x = aa.x * inv;
    oa.y = aa.y * inv;
    oa.z = aa.z * inv;
    oa.w = aa.w * inv;
    float4 ob;
    ob.x = ab.x * inv;
    ob.y = ab.y * inv;
    ob.z = ab.z * inv;
    ob.w = ab.w * inv;
    *reinterpret_cast<float4*>(oh + lane * 4) = oa;
    *reinterpret_cast<float4*>(oh + 128 + lane * 4) = ob;
}

template <bool Q8>
__global__ void __launch_bounds__(256) k_attn_decode(
    const float* __restrict__ q, const float* __restrict__ kv,
    const int8_t* __restrict__ qkv, const float* __restrict__ qsc,
    const int* __restrict__ counts, const int* __restrict__ cl, int n_head_kv, float kq_scale,
    size_t stride, size_t qstride, size_t k_base, size_t v_base, int n_splits,
    float* __restrict__ part_acc, float* __restrict__ part_ml) {
    extern __shared__ float sm[];
    float* tile = sm;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    float* sc = sm + (size_t)ATT_TILE * 256 + (size_t)warp * ATT_TILE;
    const int kh = blockIdx.x;
    const int s = blockIdx.y;
    const int h = kh * 8 + warp;
    const int n_all = counts[0];
    const int base = n_all / n_splits;
    const int rem = n_all % n_splits;
    const int j0 = s * base + (s < rem ? s : rem);
    const int cnt = base + (s < rem ? 1 : 0);
    const int j1 = j0 + cnt;
    const float* qp = q + (size_t)h * 256;
    const float4 qa = *reinterpret_cast<const float4*>(qp + lane * 4);
    const float4 qb = *reinterpret_cast<const float4*>(qp + 128 + lane * 4);
    float4 aa = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    float4 ab = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    float m = -3.0e38f;
    float l = 0.0f;
    const size_t koff = k_base + (size_t)kh * 256;
    const size_t voff = v_base + (size_t)kh * 256;
    for (int t0 = j0; t0 < j1; t0 += ATT_TILE) {
        int nv = j1 - t0;
        if (nv > ATT_TILE) nv = ATT_TILE;
        att_load_tile<Q8>(tile, kv, qkv, qsc, stride, qstride, koff, t0, nv, true, cl, tid);
        __syncthreads();
        int i = 0;
        for (; i + 4 <= nv; i += 4) {
            float s0 = att_dot56(tile + (size_t)(i + 0) * 256, lane, qa, qb);
            float s1 = att_dot56(tile + (size_t)(i + 1) * 256, lane, qa, qb);
            float s2 = att_dot56(tile + (size_t)(i + 2) * 256, lane, qa, qb);
            float s3 = att_dot56(tile + (size_t)(i + 3) * 256, lane, qa, qb);
#pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                s0 += __shfl_down_sync(0xffffffffu, s0, off);
                s1 += __shfl_down_sync(0xffffffffu, s1, off);
                s2 += __shfl_down_sync(0xffffffffu, s2, off);
                s3 += __shfl_down_sync(0xffffffffu, s3, off);
            }
            if (lane == 0) {
                sc[i] = s0 * kq_scale;
                sc[i + 1] = s1 * kq_scale;
                sc[i + 2] = s2 * kq_scale;
                sc[i + 3] = s3 * kq_scale;
            }
        }
        for (; i < nv; ++i) {
            float sv = att_dot56(tile + (size_t)i * 256, lane, qa, qb);
#pragma unroll
            for (int off = 16; off > 0; off >>= 1) sv += __shfl_down_sync(0xffffffffu, sv, off);
            if (lane == 0) sc[i] = sv * kq_scale;
        }
        __syncthreads();
        const float alpha = att_row_softmax(sc, nv, &m, &l);
        __syncthreads();
        att_load_tile<Q8>(tile, kv, qkv, qsc, stride, qstride, voff, t0, nv, true, cl, tid);
        __syncthreads();
        aa.x *= alpha;
        aa.y *= alpha;
        aa.z *= alpha;
        aa.w *= alpha;
        ab.x *= alpha;
        ab.y *= alpha;
        ab.z *= alpha;
        ab.w *= alpha;
        int vi = 0;
        for (; vi + 4 <= nv; vi += 4) {
            const float p0 = sc[vi];
            const float p1 = sc[vi + 1];
            const float p2 = sc[vi + 2];
            const float p3 = sc[vi + 3];
            att_acc56(&aa, &ab, tile + (size_t)(vi + 0) * 256, lane, p0);
            att_acc56(&aa, &ab, tile + (size_t)(vi + 1) * 256, lane, p1);
            att_acc56(&aa, &ab, tile + (size_t)(vi + 2) * 256, lane, p2);
            att_acc56(&aa, &ab, tile + (size_t)(vi + 3) * 256, lane, p3);
        }
        for (; vi < nv; ++vi)
            att_acc56(&aa, &ab, tile + (size_t)vi * 256, lane, sc[vi]);
        __syncthreads();
    }
    const size_t pi = (size_t)h * n_splits + s;
    *reinterpret_cast<float4*>(part_acc + pi * 256 + lane * 4) = aa;
    *reinterpret_cast<float4*>(part_acc + pi * 256 + 128 + lane * 4) = ab;
    if (lane == 0) {
        part_ml[pi * 2] = m;
        part_ml[pi * 2 + 1] = l;
    }
}

__global__ void __launch_bounds__(256) k_attn_decode_combine(
    const float* __restrict__ part_acc, const float* __restrict__ part_ml, int n_head,
    int n_splits, float* __restrict__ out) {
    const int h = blockIdx.x;
    const int tid = threadIdx.x;
    __shared__ float sw[32];
    if (tid < 32) {
        float ms = -3.0e38f;
        if (tid < n_splits) ms = part_ml[((size_t)h * n_splits + tid) * 2];
        const float mm = att_warp_max(ms);
        float w = 0.0f;
        if (tid < n_splits && ms > -1.0e29f)
            w = part_ml[((size_t)h * n_splits + tid) * 2 + 1] * expf(ms - mm);
        const float ll = att_warp_sum(w);
        const float inv = ll > 0.0f ? 1.0f / ll : 0.0f;
        if (tid < n_splits)
            sw[tid] = (tid < n_splits && ms > -1.0e29f) ? expf(ms - mm) * inv : 0.0f;
    }
    __syncthreads();
    float o = 0.0f;
    for (int s = 0; s < n_splits; ++s) {
        const float w = sw[s];
        if (w != 0.0f) o += w * part_acc[((size_t)h * n_splits + s) * 256 + tid];
    }
    out[(size_t)h * 256 + tid] = o;
}

__global__ void __launch_bounds__(256) k_kv_quant8(const float* __restrict__ src,
                                                   int8_t* __restrict__ dst,
                                                   float* __restrict__ scales, int span) {
    const int cell = blockIdx.x;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int nb = span >> 5;
    const float* scell = src + (size_t)cell * span;
    int8_t* dcell = dst + (size_t)cell * span;
    float* ocell = scales + (size_t)cell * nb;
    for (int b = warp; b < nb; b += 8) {
        const float v = scell[b * 32 + lane];
        const float a = att_warp_max(fabsf(v));
        int q = 0;
        if (a > 0.0f) {
            q = __float2int_rn(v * (127.0f / a));
            if (q > 127) q = 127;
            if (q < -127) q = -127;
        }
        dcell[b * 32 + lane] = (int8_t)q;
        if (lane == 0) ocell[b] = a / 127.0f;
    }
}

static float* g_dec_acc = NULL;
static size_t g_dec_acc_cap = 0;
static float* g_dec_ml = NULL;
static size_t g_dec_ml_cap = 0;

static float* dec_reserve(float** p, size_t* cap, size_t need) {
    if (need <= *cap) return *p;
    size_t ncap = need < 4096 ? 4096 : need;
    float* np = NULL;
    if (cudaMalloc((void**)&np, ncap * sizeof(float)) != cudaSuccess) {
        cudaGetLastError();
        return NULL;
    }
    if (*p) cudaFree(*p);
    *p = np;
    *cap = ncap;
    return np;
}

/* Fixed-shape contract: the tiled/decode and Q8-KV attention kernels assume
 * head_dim == 256 and a GQA ratio of 8 (8 warps, one per query head in a KV
 * group). Shapes that fail this predicate fall back to the generic sparse
 * batch kernel. Keep this in sync with the shim checks in qshim2.c
 * (qk_h_attn_batch / attn_layer_impl) if the model shape ever changes. */
static int att_tiled_shape_ok(int n_head, int n_head_kv, int head_dim) {
    return head_dim == 256 && n_head == n_head_kv * 8;
}

template <bool Q8>
static int att_tiled_run(const float* q, const float* kv, const int8_t* qkv, const float* qsc,
                         int n_kv0, int n_tokens, const uint8_t* mask, int mask_stride,
                         int n_head, int n_head_kv, float kq_scale, size_t stride,
                         size_t qstride, size_t k_base, size_t v_base, int* cells,
                         int cells_stride, int* counts, float* out) {
    const size_t smem = (size_t)(ATT_TILE * 256 + 8 * ATT_TILE) * sizeof(float);
    if (n_tokens == 1) {
        int n_splits = (n_kv0 + 1 + 63) / 64;
        if (n_splits < 1) n_splits = 1;
        if (n_splits > 32) n_splits = 32;
        float* dacc = dec_reserve(&g_dec_acc, &g_dec_acc_cap, (size_t)n_head * n_splits * 256);
        float* dml = dec_reserve(&g_dec_ml, &g_dec_ml_cap, (size_t)n_head * n_splits * 2);
        if (!dacc || !dml) return -2;
        k_attn_decode<Q8><<<dim3((unsigned)n_head_kv, (unsigned)n_splits), 256, smem>>>(
            q, kv, qkv, qsc, counts, cells, n_head_kv, kq_scale, stride, qstride, k_base,
            v_base, n_splits, dacc, dml);
        int rc = launch_check();
        if (rc != 0) return rc;
        k_attn_decode_combine<<<n_head, 256>>>(dacc, dml, n_head, n_splits, out);
        return launch_check();
    }
    k_attn_tiled<Q8><<<dim3((unsigned)n_head_kv, (unsigned)n_tokens), 256, smem>>>(
        q, kv, qkv, qsc, n_kv0, mask, mask_stride, cells, cells_stride, counts, n_head,
        n_head_kv, kq_scale, stride, qstride, k_base, v_base, out);
    return launch_check();
}

int qk_kv_quant8(const float* src, int8_t* dst, float* scales, int n_cells, int span) {
    if (!src || !dst || !scales || n_cells <= 0 || span <= 0 || (span & 31) != 0) return -1;
    k_kv_quant8<<<n_cells, 256>>>(src, dst, scales, span);
    return launch_check();
}

int qk_attn_batch_compact_q8(const float* q, const int8_t* qkv, const float* qscale,
                             int n_kv0, int n_tokens, const uint8_t* mask, int mask_stride,
                             int n_head, int n_head_kv, int head_dim, float kq_scale,
                             size_t qstride, size_t k_base, size_t v_base, int* cells,
                             int cells_stride, int* counts, float* out) {
    if (!q || !qkv || !qscale || !mask || !out || !cells || !counts) return -1;
    if (n_kv0 < 0 || n_tokens <= 0 || n_head <= 0 || n_head_kv <= 0 ||
        n_head % n_head_kv != 0 || head_dim <= 0 || head_dim > 1024)
        return -1;
    const int n_kv_max = n_kv0 + n_tokens;
    if (n_kv_max > QK_ATTN_BATCH_MAX_KV) return -1;
    if (mask_stride < n_kv_max || cells_stride < n_kv_max) return -1;
    if (!att_tiled_shape_ok(n_head, n_head_kv, head_dim)) return -1;
    if ((qstride & 31) != 0 || (k_base & 31) != 0 || (v_base & 31) != 0) return -1;
    if (((uintptr_t)q & 15) != 0 || ((uintptr_t)out & 15) != 0) return -1;
    if (v_base + (size_t)n_head_kv * head_dim > qstride) return -1;
    k_compact_mask<<<n_tokens, 256>>>(mask, mask_stride, n_kv0, n_tokens, cells_stride, cells,
                                      counts);
    int rc = launch_check();
    if (rc != 0) return rc;
    return att_tiled_run<true>(q, NULL, qkv, qscale, n_kv0, n_tokens, mask, mask_stride, n_head,
                               n_head_kv, kq_scale, qstride, qstride, k_base, v_base, cells,
                               cells_stride, counts, out);
}

int qk_rmsnorm(const float* x, const float* w, float eps, float* out, int n, int n_rows) {
    if (!x || !w || !out || n <= 0 || n_rows <= 0) return -1;
    int threads = n < 256 ? n : 256;
    threads = (threads + 31) & ~31;
    if (threads < 32) threads = 32;
    k_rmsnorm<<<n_rows, threads>>>(x, w, eps, out, n, n_rows);
    return launch_check();
}

int qk_l2norm(const float* x, float eps, float* out, int n, int n_rows) {
    if (!x || !out || n <= 0 || n_rows <= 0) return -1;
    int threads = n < 256 ? n : 256;
    threads = (threads + 31) & ~31;
    if (threads < 32) threads = 32;
    k_l2norm<<<n_rows, threads>>>(x, eps, out, n, n_rows);
    return launch_check();
}

int qk_rope(const float* x, const float* cos_v, const float* sin_v, float* out, int head_dim,
            int n_rot, int n_rows) {
    if (!x || !cos_v || !sin_v || !out || head_dim <= 0 || n_rot <= 0 || n_rot > head_dim ||
        (n_rot & 1) || n_rows <= 0)
        return -1;
    int threads = head_dim < 128 ? head_dim : 128;
    threads = (threads + 31) & ~31;
    if (threads < 32) threads = 32;
    k_rope<<<n_rows, threads>>>(x, cos_v, sin_v, out, head_dim, n_rot, n_rows);
    return launch_check();
}

#define GDN_HD 128

__device__ __forceinline__ float gdn_exp_poly(float x) {
    float z = x;
    if (z < -16.0f) z = -16.0f;
    if (z > 16.0f) z = 16.0f;
    const float y = z * 0.03125f;
    float p = 2.48015873015873e-5f;
    p = fmaf(p, y, 1.984126984126984e-4f);
    p = fmaf(p, y, 1.388888888888889e-3f);
    p = fmaf(p, y, 8.333333333333333e-3f);
    p = fmaf(p, y, 4.166666666666667e-2f);
    p = fmaf(p, y, 1.666666666666667e-1f);
    p = fmaf(p, y, 0.5f);
    p = fmaf(p, y, 1.0f);
    p = fmaf(p, y, 1.0f);
    p *= p;
    p *= p;
    p *= p;
    p *= p;
    p *= p;
    return p;
}

__global__ void __launch_bounds__(GDN_HD) k_gdn_prep(const float* __restrict__ qkvz,
                                                     float* __restrict__ hist,
                                                     const float* __restrict__ wt,
                                                     float* __restrict__ conv_out,
                                                     float* __restrict__ qn,
                                                     float* __restrict__ kn, int nkh, int nvh,
                                                     float eps) {
    __shared__ double s_ss[4];
    __shared__ float s_rr;
    const int row = blockIdx.x;
    const int t = threadIdx.x;
    const int ch = (2 * nkh + nvh) * GDN_HD;
    const int c = row * GDN_HD + t;
    const float h0 = hist[c];
    const float h1 = hist[ch + c];
    const float h2 = hist[2 * ch + c];
    const float xv = qkvz[c];
    const float w0 = wt[c];
    const float w1 = wt[ch + c];
    const float w2 = wt[2 * ch + c];
    const float w3 = wt[3 * ch + c];
    const float s01 = __fadd_rn(__fmul_rn(w0, h0), __fmul_rn(w1, h1));
    const float s012 = __fadd_rn(s01, __fmul_rn(w2, h2));
    const float acc = __fadd_rn(s012, __fmul_rn(w3, xv));
    const float e = gdn_exp_poly(-acc);
    const float so = __fdiv_rn(acc, __fadd_rn(1.0f, e));
    conv_out[c] = so;
    hist[c] = h1;
    hist[ch + c] = h2;
    hist[2 * ch + c] = xv;
    if (row < 2 * nkh) {
        __syncthreads();
        if (t < 4) {
            double ss = 0.0;
            const float* xr = conv_out + row * GDN_HD;
            for (int j = t; j < GDN_HD; j += 4) {
                const float a = xr[j];
                ss += (double)(a * a);
            }
            s_ss[t] = ss;
        }
        __syncthreads();
        if (t == 0) {
            const double ss = (s_ss[0] + s_ss[1]) + (s_ss[2] + s_ss[3]);
            const float mean = (float)(ss / (double)GDN_HD);
            s_rr = __fdiv_rn(1.0f, sqrtf(mean + eps / (float)GDN_HD));
        }
        __syncthreads();
        const float rr = s_rr;
        const float sc = __fdiv_rn(1.0f, sqrtf((float)GDN_HD));
        const float o = __fmul_rn(__fmul_rn(so, rr), sc);
        if (row < nkh) {
            qn[row * GDN_HD + t] = o;
        } else {
            kn[(row - nkh) * GDN_HD + t] = o;
        }
    }
}

__global__ void __launch_bounds__(256) k_gdn_gate_pack(const float* __restrict__ gdn_out,
                                                       const float* __restrict__ gamma,
                                                       const float* __restrict__ z,
                                                       qk_act_block* __restrict__ act, int nvh,
                                                       float eps) {
    __shared__ double s_ss[8];
    __shared__ float s_rr[2];
    __shared__ float s_val[256];
    __shared__ int s_q[256];
    __shared__ float s_scale;
    const int b = blockIdx.x;
    const int t = threadIdx.x;
    const int hsub = t >> 7;
    const int j = t & 127;
    const int hv = 2 * b + hsub;
    const float* xr = gdn_out + (size_t)hv * GDN_HD;
    const int s0 = hsub * 4;
    if (j < 4) {
        double ss = 0.0;
        for (int k = j; k < GDN_HD; k += 4) {
            const float a = xr[k];
            ss += (double)(a * a);
        }
        s_ss[s0 + j] = ss;
    }
    __syncthreads();
    if (j == 0) {
        const double ss = (s_ss[s0] + s_ss[s0 + 1]) + (s_ss[s0 + 2] + s_ss[s0 + 3]);
        const float mean = (float)(ss / (double)GDN_HD);
        s_rr[hsub] = __fdiv_rn(1.0f, sqrtf(mean + eps));
    }
    __syncthreads();
    const float rr = s_rr[hsub];
    const float x = xr[j];
    const float w = gamma[j];
    const float zz = z[(size_t)hv * GDN_HD + j];
    const float a = __fmul_rn(__fmul_rn(x, rr), w);
    const float e = gdn_exp_poly(-zz);
    const float sg = __fdiv_rn(1.0f, __fadd_rn(1.0f, e));
    s_val[t] = __fmul_rn(a, sg);
    __syncthreads();
    if (t == 0) {
        float amax = 0.0f;
        for (int i = 0; i < 256; ++i) {
            const float ax = fabsf(s_val[i]);
            if (ax > amax) amax = ax;
        }
        float sc = 0.0f;
        if (amax != 0.0f) {
            float maxv = 0.0f;
            for (int i = 0; i < 256; ++i) {
                if (fabsf(s_val[i]) == amax) {
                    maxv = s_val[i];
                    break;
                }
            }
            sc = -127.0f / maxv;
        }
        s_scale = sc;
        act[b].d = amax == 0.0f ? 0.0f : (1.0f / sc);
    }
    __syncthreads();
    const int q = __float2int_rn(s_val[t] * s_scale);
    s_q[t] = q > 127 ? 127 : (q < -127 ? -127 : q);
    __syncthreads();
    if (t < 8) {
        int sum = 0;
        for (int i = 0; i < 32; ++i) sum += s_q[t * 32 + i];
        act[b].sums32[t] = (int16_t)sum;
    }
    act[b].qs[t] = (int8_t)s_q[t];
}

__global__ void k_gdn_pack_act(const float* __restrict__ x, qk_act_block* __restrict__ out,
                               int nb) {
    const int b = blockIdx.x;
    if (b >= nb || threadIdx.x != 0) return;
    const float* xb = x + (size_t)b * QK_DP4A_BLOCK;
    qk_act_block* o = out + b;
    float amax = 0.0f;
    for (int j = 0; j < QK_DP4A_BLOCK; ++j) {
        const float ax = fabsf(xb[j]);
        if (ax > amax) amax = ax;
    }
    if (amax == 0.0f) {
        o->d = 0.0f;
        for (int j = 0; j < QK_DP4A_BLOCK; ++j) o->qs[j] = 0;
        for (int j = 0; j < 8; ++j) o->sums32[j] = 0;
        return;
    }
    float maxv = 0.0f;
    for (int j = 0; j < QK_DP4A_BLOCK; ++j) {
        if (fabsf(xb[j]) == amax) {
            maxv = xb[j];
            break;
        }
    }
    const float iscale = -127.0f / maxv;
    o->d = 1.0f / iscale;
    for (int g = 0; g < 8; ++g) {
        int sum = 0;
        for (int j = 0; j < 32; ++j) {
            const int q = __float2int_rn(xb[g * 32 + j] * iscale);
            const int qc = q > 127 ? 127 : (q < -127 ? -127 : q);
            o->qs[g * 32 + j] = (int8_t)qc;
            sum += qc;
        }
        o->sums32[g] = (int16_t)sum;
    }
}

__device__ __forceinline__ float gdn_warp_sum(float v) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) v += __shfl_down_sync(0xffffffffu, v, off);
    return v;
}

__device__ __forceinline__ float gdn_i2f(int v) {
    return __int_as_float((int)0x4B400000 + v) - 12582912.0f;
}

__device__ __forceinline__ float gdn_q80_dot(const uint8_t* stg, const qk_act_block* abk, int lane) {
    const int sb = lane >> 2;
    const int r = lane & 3;
    const uint8_t* wb = stg + sb * 34;
    const float ad = abk->d;
    const float wd = __half2float(__ushort_as_half(*reinterpret_cast<const uint16_t*>(wb))) * ad;
    const int o = 2 + (r << 3);
    const uint32_t w0 = (uint32_t)(*reinterpret_cast<const uint16_t*>(wb + o)) |
                       ((uint32_t)(*reinterpret_cast<const uint16_t*>(wb + o + 2)) << 16);
    const uint32_t w1 = (uint32_t)(*reinterpret_cast<const uint16_t*>(wb + o + 4)) |
                       ((uint32_t)(*reinterpret_cast<const uint16_t*>(wb + o + 6)) << 16);
    const int8_t* aq = abk->qs + (sb << 5) + (r << 3);
    const uint32_t a0 = *reinterpret_cast<const uint32_t*>(aq);
    const uint32_t a1 = *reinterpret_cast<const uint32_t*>(aq + 4);
    return wd * (gdn_i2f(__dp4a((int)w0, (int)a0, 0)) + gdn_i2f(__dp4a((int)w1, (int)a1, 0)));
}

__global__ void __launch_bounds__(GDN_HD) k_gdn_prep_beta(const float* __restrict__ qkvz,
                                                          float* __restrict__ hist,
                                                          const float* __restrict__ wt,
                                                          float* __restrict__ conv_out,
                                                          float* __restrict__ qn,
                                                          float* __restrict__ kn, int nkh, int nvh,
                                                          float eps,
                                                          const qk_act_block* __restrict__ act,
                                                          const uint8_t* __restrict__ bw, int nb,
                                                          const float* __restrict__ dt,
                                                          const float* __restrict__ av,
                                                          float* __restrict__ dg,
                                                          float* __restrict__ dbeta) {
    __shared__ double s_ss[4];
    __shared__ float s_rr;
    const int row = blockIdx.x;
    const int t = threadIdx.x;
    const int chn = (2 * nkh + nvh) * GDN_HD;
    const int c = row * GDN_HD + t;
    const float h0 = hist[c];
    const float h1 = hist[chn + c];
    const float h2 = hist[2 * chn + c];
    const float xv = qkvz[c];
    const float w0 = wt[c];
    const float w1 = wt[chn + c];
    const float w2 = wt[2 * chn + c];
    const float w3 = wt[3 * chn + c];
    const float s01 = __fadd_rn(__fmul_rn(w0, h0), __fmul_rn(w1, h1));
    const float s012 = __fadd_rn(s01, __fmul_rn(w2, h2));
    const float acc = __fadd_rn(s012, __fmul_rn(w3, xv));
    const float e = gdn_exp_poly(-acc);
    const float so = __fdiv_rn(acc, __fadd_rn(1.0f, e));
    conv_out[c] = so;
    hist[c] = h1;
    hist[chn + c] = h2;
    hist[2 * chn + c] = xv;
    if (row < 2 * nkh) {
        __syncthreads();
        if (t < 4) {
            double ss = 0.0;
            const float* xr = conv_out + row * GDN_HD;
            for (int j = t; j < GDN_HD; j += 4) {
                const float a = xr[j];
                ss += (double)(a * a);
            }
            s_ss[t] = ss;
        }
        __syncthreads();
        if (t == 0) {
            const double ss = (s_ss[0] + s_ss[1]) + (s_ss[2] + s_ss[3]);
            const float mean = (float)(ss / (double)GDN_HD);
            s_rr = __fdiv_rn(1.0f, sqrtf(mean + eps / (float)GDN_HD));
        }
        __syncthreads();
        const float rr = s_rr;
        const float sc = __fdiv_rn(1.0f, sqrtf((float)GDN_HD));
        const float o = __fmul_rn(__fmul_rn(so, rr), sc);
        if (row < nkh) {
            qn[row * GDN_HD + t] = o;
        } else {
            kn[(row - nkh) * GDN_HD + t] = o;
        }
    }
    if (row < 2 * nvh) {
        if (t < 32) {
            const uint8_t* rowp = bw + (size_t)row * (size_t)nb * 272u;
            float accb = 0.0f;
            for (int bi = 0; bi < nb; ++bi) {
                accb += gdn_q80_dot(rowp + (size_t)bi * 272u, act + bi, t);
            }
            accb = gdn_warp_sum(accb);
            if (t == 0) {
                if (row < nvh) {
                    dbeta[row] = 1.0f / (1.0f + expf(-accb));
                } else {
                    const int h = row - nvh;
                    const float zz = accb + dt[h];
                    dg[h] = (zz > 20.0f ? zz : log1pf(expf(zz))) * av[h];
                }
            }
        }
    }
}

__global__ void __launch_bounds__(512) k_gdn_step_gate(const float* __restrict__ q,
                                                       const float* __restrict__ k,
                                                       const float* __restrict__ v,
                                                       const float* __restrict__ g,
                                                       const float* __restrict__ beta,
                                                       float* __restrict__ state,
                                                       qk_act_block* __restrict__ act,
                                                       const float* __restrict__ gamma,
                                                       const float* __restrict__ z, int nkh,
                                                       int nvh, float eps) {
    __shared__ __align__(16) float sk[2][GDN_HD];
    __shared__ __align__(16) float sq[2][GDN_HD];
    __shared__ float s_out[256];
    __shared__ double s_ss[8];
    __shared__ float s_rr[2];
    __shared__ float s_val[256];
    __shared__ int s_q[256];
    __shared__ float s_wmax[8];
    __shared__ int s_widx[8];
    __shared__ float s_scale;
    const int b = blockIdx.x;
    const int half = threadIdx.x >> 8;
    const int t256 = threadIdx.x & 255;
    const int hv = 2 * b + half;
    const int hk = hv % nkh;
    const int lane = t256 & 31;
    const int warp = t256 >> 5;
    if (t256 < 32 && hv < nvh) {
        reinterpret_cast<float4*>(sk[half])[t256] =
            reinterpret_cast<const float4*>(k + (size_t)hk * GDN_HD)[t256];
        reinterpret_cast<float4*>(sq[half])[t256] =
            reinterpret_cast<const float4*>(q + (size_t)hk * GDN_HD)[t256];
    }
    __syncthreads();
    if (hv < nvh) {
        const float4 k4 = reinterpret_cast<const float4*>(sk[half])[lane];
        const float4 q4 = reinterpret_cast<const float4*>(sq[half])[lane];
        const float e = expf(g[hv]);
        const float be = beta[hv];
        const float scale = 1.0f / sqrtf((float)GDN_HD);
        float* base = state + (size_t)hv * 16384;
        const float* vrow = v + (size_t)hv * GDN_HD;
        float* orow = s_out + half * GDN_HD;
        for (int j = warp; j < GDN_HD; j += 8) {
            float4* r = reinterpret_cast<float4*>(base + (size_t)j * GDN_HD) + lane;
            float4 m = *r;
            m.x *= e;
            m.y *= e;
            m.z *= e;
            m.w *= e;
            float s = m.x * k4.x + m.y * k4.y + m.z * k4.z + m.w * k4.w;
            s = warp_all_sum(s);
            const float delta = (vrow[j] - s) * be;
            m.x += delta * k4.x;
            m.y += delta * k4.y;
            m.z += delta * k4.z;
            m.w += delta * k4.w;
            *r = m;
            float acc = m.x * q4.x + m.y * q4.y + m.z * q4.z + m.w * q4.w;
            acc = warp_all_sum(acc);
            if (lane == 0) orow[j] = acc * scale;
        }
    }
    __syncthreads();
    const int t = threadIdx.x;
    const int act_t = t < 256;
    const int hsub = (act_t ? t : 0) >> 7;
    const int j = (act_t ? t : 0) & 127;
    const int gw = (act_t ? t : 0) >> 5;
    const int gl = (act_t ? t : 0) & 31;
    const int hg = 2 * b + hsub;
    const int s0 = hsub * 4;
    if (act_t && j < 4) {
        double ss = 0.0;
        const float* xr = s_out + hsub * GDN_HD;
        for (int kk = j; kk < GDN_HD; kk += 4) {
            const float a = xr[kk];
            ss += (double)(a * a);
        }
        s_ss[s0 + j] = ss;
    }
    __syncthreads();
    if (act_t && j == 0) {
        const double ss = (s_ss[s0] + s_ss[s0 + 1]) + (s_ss[s0 + 2] + s_ss[s0 + 3]);
        const float mean = (float)(ss / (double)GDN_HD);
        s_rr[hsub] = __fdiv_rn(1.0f, sqrtf(mean + eps));
    }
    __syncthreads();
    float val = 0.0f;
    if (act_t) {
        const float rr = s_rr[hsub];
        const float x = s_out[t];
        const float w = gamma[j];
        const float zz = z[(size_t)hg * GDN_HD + j];
        const float a = __fmul_rn(__fmul_rn(x, rr), w);
        const float e2 = gdn_exp_poly(-zz);
        const float sg = __fdiv_rn(1.0f, __fadd_rn(1.0f, e2));
        val = __fmul_rn(a, sg);
        s_val[t] = val;
    }
    if (act_t) {
        float ax = fabsf(val);
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            const float o = __shfl_xor_sync(0xffffffffu, ax, off);
            if (o > ax) ax = o;
        }
        if (gl == 0) s_wmax[gw] = ax;
    }
    __syncthreads();
    if (t == 0) {
        float amax = 0.0f;
        for (int i = 0; i < 8; ++i) {
            if (s_wmax[i] > amax) amax = s_wmax[i];
        }
        s_wmax[0] = amax;
    }
    __syncthreads();
    const float amax = s_wmax[0];
    if (act_t) {
        const int eq = (fabsf(val) == amax) ? 1 : 0;
        const unsigned mask = __ballot_sync(0xffffffffu, eq);
        if (gl == 0) s_widx[gw] = mask != 0u ? (gw * 32 + __ffs((int)mask) - 1) : 0x7fffffff;
    }
    __syncthreads();
    if (t == 0) {
        int idx = s_widx[0];
        for (int i = 1; i < 8; ++i) {
            if (s_widx[i] < idx) idx = s_widx[i];
        }
        float sc = 0.0f;
        if (amax != 0.0f) {
            const int lim = idx < 256 ? idx : 255;
            sc = -127.0f / s_val[lim];
        }
        s_scale = sc;
        act[b].d = amax == 0.0f ? 0.0f : (1.0f / sc);
    }
    __syncthreads();
    if (act_t) {
        const int qv = __float2int_rn(s_val[t] * s_scale);
        s_q[t] = qv > 127 ? 127 : (qv < -127 ? -127 : qv);
    }
    __syncthreads();
    if (t < 8) {
        int sum = 0;
        for (int i = 0; i < 32; ++i) {
            sum += s_q[t * 32 + i];
        }
        act[b].sums32[t] = (int16_t)sum;
    }
    if (act_t) act[b].qs[t] = (int8_t)s_q[t];
}

__global__ void __launch_bounds__(256) k_gdn_beta_batch(const uint8_t* __restrict__ bw, int nb,
                                                         int nvh,
                                                         const qk_act_block* __restrict__ act,
                                                         int nt, const float* __restrict__ dt,
                                                         const float* __restrict__ av,
                                                         float* __restrict__ g_out,
                                                         float* __restrict__ b_out) {
    const int t = threadIdx.x & 31;
    const int wi = threadIdx.x >> 5;
    const int w = blockIdx.x * 8 + wi;
    const int tok = w / (2 * nvh);
    const int row = w - tok * (2 * nvh);
    if (tok >= nt) return;
    const uint8_t* rowp = bw + (size_t)row * (size_t)nb * 272u;
    const qk_act_block* at = act + (size_t)tok * (size_t)nb;
    float acc = 0.0f;
    for (int bi = 0; bi < nb; ++bi) {
        acc += gdn_q80_dot(rowp + (size_t)bi * 272u, at + bi, t);
    }
    acc = gdn_warp_sum(acc);
    if (t == 0) {
        if (row < nvh) {
            b_out[(size_t)tok * nvh + row] = 1.0f / (1.0f + expf(-acc));
        } else {
            const int h = row - nvh;
            const float zz = acc + dt[h];
            g_out[(size_t)tok * nvh + h] = (zz > 20.0f ? zz : log1pf(expf(zz))) * av[h];
        }
    }
}

__global__ void k_gdn_pack_act_many(const float* __restrict__ x, qk_act_block* __restrict__ out,
                                    int nb, int nt) {
    const int tok = blockIdx.y;
    const int b = blockIdx.x;
    if (tok >= nt || threadIdx.x != 0) return;
    const float* xb = x + ((size_t)tok * (size_t)nb + (size_t)b) * QK_DP4A_BLOCK;
    qk_act_block* o = out + (size_t)tok * (size_t)nb + b;
    float amax = 0.0f;
    for (int j = 0; j < QK_DP4A_BLOCK; ++j) {
        const float ax = fabsf(xb[j]);
        if (ax > amax) amax = ax;
    }
    if (amax == 0.0f) {
        o->d = 0.0f;
        for (int j = 0; j < QK_DP4A_BLOCK; ++j) o->qs[j] = 0;
        for (int j = 0; j < 8; ++j) o->sums32[j] = 0;
        return;
    }
    float maxv = 0.0f;
    for (int j = 0; j < QK_DP4A_BLOCK; ++j) {
        if (fabsf(xb[j]) == amax) {
            maxv = xb[j];
            break;
        }
    }
    const float iscale = -127.0f / maxv;
    o->d = 1.0f / iscale;
    for (int g = 0; g < 8; ++g) {
        int sum = 0;
        for (int j = 0; j < 32; ++j) {
            const int qv = __float2int_rn(xb[g * 32 + j] * iscale);
            const int qc = qv > 127 ? 127 : (qv < -127 ? -127 : qv);
            o->qs[g * 32 + j] = (int8_t)qc;
            sum += qc;
        }
        o->sums32[g] = (int16_t)sum;
    }
}

int qk_gdn_prep(const float* qkvz, float* hist, const float* wt, float* conv_out, float* qn,
                float* kn, int nkh, int nvh, float eps) {
    if (!qkvz || !hist || !wt || !conv_out || !qn || !kn) return -1;
    if (nkh <= 0 || nvh <= 0) return -1;
    const int rows = 2 * nkh + nvh;
    k_gdn_prep<<<rows, GDN_HD>>>(qkvz, hist, wt, conv_out, qn, kn, nkh, nvh, eps);
    return launch_check();
}

int qk_gdn_prep_beta(const float* qkvz, float* hist, const float* wt, float* conv_out, float* qn,
                     float* kn, int nkh, int nvh, float eps, const void* act, uint64_t bw, int nb,
                     const float* dt, const float* av, float* dg, float* dbeta) {
    if (!qkvz || !hist || !wt || !conv_out || !qn || !kn || !act || bw == 0 || !dt || !av ||
        !dg || !dbeta)
        return -1;
    if (nkh <= 0 || nvh <= 0 || nb <= 0) return -1;
    if ((bw & 15u) != 0) return -1;
    if (2 * nvh != 2 * nkh + nvh) return -1;
    k_gdn_prep_beta<<<2 * nkh + nvh, GDN_HD>>>(
        qkvz, hist, wt, conv_out, qn, kn, nkh, nvh, eps,
        reinterpret_cast<const qk_act_block*>(act), reinterpret_cast<const uint8_t*>(uintptr_t(bw)),
        nb, dt, av, dg, dbeta);
    return launch_check();
}

int qk_gdn_step_gate(const float* q, const float* k, const float* v, const float* g,
                     const float* beta, float* state, void* act, const float* gamma,
                     const float* z, int n_k_heads, int n_v_heads, float eps) {
    if (!q || !k || !v || !g || !beta || !state || !act || !gamma || !z) return -1;
    if (n_k_heads <= 0 || n_v_heads <= 0 || (n_v_heads & 1) != 0) return -1;
    k_gdn_step_gate<<<n_v_heads / 2, 512>>>(q, k, v, g, beta, state,
                                            reinterpret_cast<qk_act_block*>(act), gamma, z,
                                            n_k_heads, n_v_heads, eps);
    return launch_check();
}

int qk_gdn_beta_batch(const void* act, uint64_t bw, int nb, int nvh, int nt, const float* dt,
                      const float* av, float* g_out, float* b_out) {
    if (!act || bw == 0 || !dt || !av || !g_out || !b_out) return -1;
    if (nb <= 0 || nvh <= 0 || nt <= 0) return -1;
    if ((bw & 15u) != 0) return -1;
    const int nw = nt * 2 * nvh;
    k_gdn_beta_batch<<<(nw + 7) / 8, 256>>>(reinterpret_cast<const uint8_t*>(uintptr_t(bw)), nb, nvh,
                                            reinterpret_cast<const qk_act_block*>(act), nt, dt, av,
                                            g_out, b_out);
    return launch_check();
}

int qk_gdn_pack_act_many(const float* x, void* out, int K, int nt) {
    if (!x || !out || nt <= 0 || K <= 0 || (K % QK_DP4A_BLOCK) != 0) return -1;
    const int nb = K / QK_DP4A_BLOCK;
    dim3 grid((unsigned)nb, (unsigned)nt);
    k_gdn_pack_act_many<<<grid, 32>>>(x, reinterpret_cast<qk_act_block*>(out), nb, nt);
    return launch_check();
}

int qk_gdn_gate_pack(const float* gdn_out, const float* gamma, const float* z, void* act,
                     int nvh, float eps) {
    if (!gdn_out || !gamma || !z || !act || nvh <= 0 || (nvh & 1) != 0) return -1;
    k_gdn_gate_pack<<<nvh / 2, 256>>>(gdn_out, gamma, z,
                                      reinterpret_cast<qk_act_block*>(act), nvh, eps);
    return launch_check();
}

int qk_gdn_pack_act(const float* x, void* out, int K) {
    if (!x || !out || K <= 0 || (K % QK_DP4A_BLOCK) != 0) return -1;
    const int nb = K / QK_DP4A_BLOCK;
    k_gdn_pack_act<<<nb, 32>>>(x, reinterpret_cast<qk_act_block*>(out), nb);
    return launch_check();
}

__global__ void k_gate_pack_act(const float* __restrict__ attn, const float* __restrict__ gate,
                                void* __restrict__ act_out, int n) {
    __shared__ float vals[256];
    __shared__ float wmax[8];
    __shared__ float amax_s;
    __shared__ float iscale_s;
    __shared__ float d_s;
    const int b = blockIdx.x;
    const int t = threadIdx.x;
    const int idx = b * 256 + t;
    const int lane = t & 31;
    const int warp = t >> 5;
    float gval = 0.0f;
    if (idx < n) {
        gval = attn[idx] * (1.0f / (1.0f + expf(-gate[idx])));
    }
    vals[t] = gval;
    float av = fabsf(gval);
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        const float o = __shfl_xor_sync(0xffffffffu, av, off);
        if (o > av) av = o;
    }
    if (lane == 0) wmax[warp] = av;
    __syncthreads();
    if (t == 0) {
        float m = 0.0f;
        for (int w = 0; w < 8; ++w) {
            if (wmax[w] > m) m = wmax[w];
        }
        amax_s = m;
        if (m == 0.0f) {
            iscale_s = 0.0f;
            d_s = 0.0f;
        } else {
            float maxv = 0.0f;
            for (int j = 0; j < 256; ++j) {
                if (fabsf(vals[j]) == m) {
                    maxv = vals[j];
                    break;
                }
            }
            const float iscale = -127.0f / maxv;
            iscale_s = iscale;
            d_s = 1.0f / iscale;
        }
    }
    __syncthreads();
    qk_act_block* o = reinterpret_cast<qk_act_block*>(act_out) + b;
    if (t == 0) o->d = d_s;
    int q = 0;
    if (amax_s != 0.0f) q = __float2int_rn(vals[t] * iscale_s);
    o->qs[t] = (int8_t)q;
    int s = q;
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) s += __shfl_xor_sync(0xffffffffu, s, off);
    if (lane == 0) o->sums32[warp] = (int16_t)s;
}

int qk_gate_pack_act(const float* attn, const float* gate, void* act_out, int n) {
    if (!attn || !gate || !act_out) return -1;
    if (n <= 0 || (n & 255) != 0) return -1;
    k_gate_pack_act<<<n / 256, 256>>>(attn, gate, act_out, n);
    return launch_check();
}

__global__ void __launch_bounds__(512) k_gdn_step_gate_pack(
    const float* __restrict__ q, const float* __restrict__ k, const float* __restrict__ v,
    const float* __restrict__ g, const float* __restrict__ beta, float* __restrict__ state,
    const float* __restrict__ gamma, const float* __restrict__ z,
    qk_act_block* __restrict__ act, int n_k_heads, int nvh, float eps) {
    __shared__ __align__(16) float sk[2][128];
    __shared__ __align__(16) float sq[2][128];
    __shared__ float s_out[256];
    __shared__ double s_ss[8];
    __shared__ float s_rr[2];
    __shared__ float s_val[256];
    __shared__ int s_q[256];
    __shared__ float s_scale;
    const int b = blockIdx.x;
    const int t = threadIdx.x;
    const int hsub = t >> 8;
    const int tw = t & 255;
    const int lane = t & 31;
    const int warp = tw >> 5;
    const int hv = 2 * b + hsub;
    const int hk = hv % n_k_heads;
    if (tw < 32) {
        reinterpret_cast<float4*>(sk[hsub])[tw] =
            reinterpret_cast<const float4*>(k + (size_t)hk * 128)[tw];
        reinterpret_cast<float4*>(sq[hsub])[tw] =
            reinterpret_cast<const float4*>(q + (size_t)hk * 128)[tw];
    }
    __syncthreads();
    const float4 k4 = reinterpret_cast<const float4*>(sk[hsub])[lane];
    const float4 q4 = reinterpret_cast<const float4*>(sq[hsub])[lane];
    const float e = expf(g[hv]);
    const float bt = beta[hv];
    const float scale = 1.0f / sqrtf(128.0f);
    float* base = state + (size_t)hv * 16384;
    const float* vrow = v + (size_t)hv * 128;
    for (int j = warp; j < 128; j += 8) {
        float4* r = reinterpret_cast<float4*>(base + (size_t)j * 128) + lane;
        float4 m = *r;
        m.x *= e;
        m.y *= e;
        m.z *= e;
        m.w *= e;
        float s = m.x * k4.x + m.y * k4.y + m.z * k4.z + m.w * k4.w;
        s = warp_all_sum(s);
        const float delta = (vrow[j] - s) * bt;
        m.x += delta * k4.x;
        m.y += delta * k4.y;
        m.z += delta * k4.z;
        m.w += delta * k4.w;
        *r = m;
        float acc = m.x * q4.x + m.y * q4.y + m.z * q4.z + m.w * q4.w;
        acc = warp_all_sum(acc);
        if (lane == 0) s_out[hsub * 128 + j] = acc * scale;
    }
    __syncthreads();
    if (t < 256) {
        const int h2 = t >> 7;
        const int j = t & 127;
        const int s0 = h2 * 4;
        if (j < 4) {
            double ss = 0.0;
            for (int kk = j; kk < 128; kk += 4) {
                const float a = s_out[h2 * 128 + kk];
                ss += (double)(a * a);
            }
            s_ss[s0 + j] = ss;
        }
    }
    __syncthreads();
    if (t < 256) {
        const int h2 = t >> 7;
        const int j = t & 127;
        const int s0 = h2 * 4;
        if (j == 0) {
            const double ss = (s_ss[s0] + s_ss[s0 + 1]) + (s_ss[s0 + 2] + s_ss[s0 + 3]);
            const float mean = (float)(ss / (double)128);
            s_rr[h2] = __fdiv_rn(1.0f, sqrtf(mean + eps));
        }
    }
    __syncthreads();
    if (t < 256) {
        const int h2 = t >> 7;
        const int j = t & 127;
        const int hv2 = 2 * b + h2;
        const float rr = s_rr[h2];
        const float x = s_out[h2 * 128 + j];
        const float w = gamma[j];
        const float zz = z[(size_t)hv2 * 128 + j];
        const float a = __fmul_rn(__fmul_rn(x, rr), w);
        const float ee = gdn_exp_poly(-zz);
        const float sg = __fdiv_rn(1.0f, __fadd_rn(1.0f, ee));
        s_val[t] = __fmul_rn(a, sg);
    }
    __syncthreads();
    if (t == 0) {
        float amax = 0.0f;
        for (int i = 0; i < 256; ++i) {
            const float ax = fabsf(s_val[i]);
            if (ax > amax) amax = ax;
        }
        float sc = 0.0f;
        if (amax != 0.0f) {
            float maxv = 0.0f;
            for (int i = 0; i < 256; ++i) {
                if (fabsf(s_val[i]) == amax) {
                    maxv = s_val[i];
                    break;
                }
            }
            sc = -127.0f / maxv;
        }
        s_scale = sc;
        act[b].d = amax == 0.0f ? 0.0f : (1.0f / sc);
    }
    __syncthreads();
    if (t < 256) {
        const int qq = __float2int_rn(s_val[t] * s_scale);
        s_q[t] = qq > 127 ? 127 : (qq < -127 ? -127 : qq);
    }
    __syncthreads();
    if (t < 256) {
        if (t < 8) {
            int sum = 0;
            for (int i = 0; i < 32; ++i) sum += s_q[t * 32 + i];
            act[b].sums32[t] = (int16_t)sum;
        }
        act[b].qs[t] = (int8_t)s_q[t];
    }
}

int qk_gdn_step_gate_pack(const float* q, const float* k, const float* v, const float* g,
                          const float* beta, float* state, const float* gamma, const float* z,
                          void* act, int d_state, int n_k_heads, int n_v_heads, float eps) {
    if (!q || !k || !v || !g || !beta || !state || !gamma || !z || !act) return -1;
    if (d_state != 128 || n_k_heads <= 0 || n_v_heads <= 0 || (n_v_heads & 1) != 0) return -1;
    k_gdn_step_gate_pack<<<n_v_heads / 2, 512>>>(q, k, v, g, beta, state, gamma, z,
                                                  reinterpret_cast<qk_act_block*>(act),
                                                  n_k_heads, n_v_heads, eps);
    return launch_check();
}


__global__ void k_hc_combine_dev(float* __restrict__ res, const float* __restrict__ src,
                                 const float* __restrict__ w, int ne, int hcu) {
    const int e = blockIdx.x * blockDim.x + threadIdx.x;
    if (e >= ne) return;
    const float b = src[e];
    for (int s = 0; s < hcu; ++s) {
        const size_t idx = (size_t)s * ne + e;
        res[idx] = __fadd_rn(res[idx], __fmul_rn(b, w[s]));
    }
}

int qk_hc_combine_dev(float* res, const float* src, const float* w, int ne, int hcu) {
    if (!res || !src || !w || ne <= 0 || hcu <= 0 || hcu > 8) return -1;
    k_hc_combine_dev<<<(ne + 255) / 256, 256>>>(res, src, w, ne, hcu);
    return launch_check();
}


__global__ void k_attn_prep_qk(const float* __restrict__ qfull,
                               const float* __restrict__ kraw, const float* __restrict__ wq,
                               const float* __restrict__ wk, const float* __restrict__ cv,
                               const float* __restrict__ sv, float* __restrict__ q_out,
                               float* __restrict__ gate_out, float* __restrict__ kv_shadow,
                               size_t stride, size_t k_base, int cell, float eps, int n_head,
                               int n_head_kv, int head_dim, int n_rot) {
    const int b = blockIdx.x;
    if (b < n_head) {
        const float* xr = qfull + (size_t)b * 2 * head_dim;
        float* orow = q_out + (size_t)b * head_dim;
        float* grow = gate_out + (size_t)b * head_dim;
        __shared__ float s_rr;
        if (threadIdx.x == 0) {
            double ss = 0.0;
            for (int i = 0; i < head_dim; ++i) {
                const float sq = xr[i] * xr[i];
                ss += (double)sq;
            }
            const float mean = (float)(ss / (double)head_dim);
            s_rr = 1.0f / sqrtf(mean + eps);
        }
        __syncthreads();
        const float rr = s_rr;
        extern __shared__ float normed[];
        for (int i = threadIdx.x; i < head_dim; i += blockDim.x) {
            normed[i] = xr[i] * rr * wq[i];
            grow[i] = xr[head_dim + i];
        }
        __syncthreads();
        const int half = n_rot / 2;
        for (int i = threadIdx.x; i < head_dim; i += blockDim.x) {
            if (i < half) {
                const float x0 = normed[i];
                const float x1 = normed[i + half];
                orow[i] = x0 * cv[i] - x1 * sv[i];
                orow[i + half] = x0 * sv[i] + x1 * cv[i];
            } else if (i >= n_rot) {
                orow[i] = normed[i];
            }
        }
    } else {
        const int h = b - n_head;
        if (h >= n_head_kv) return;
        const float* xr = kraw + (size_t)h * head_dim;
        float* orow = kv_shadow + (size_t)cell * stride + k_base + (size_t)h * head_dim;
        __shared__ float s_rr;
        if (threadIdx.x == 0) {
            double ss = 0.0;
            for (int i = 0; i < head_dim; ++i) {
                const float sq = xr[i] * xr[i];
                ss += (double)sq;
            }
            const float mean = (float)(ss / (double)head_dim);
            s_rr = 1.0f / sqrtf(mean + eps);
        }
        __syncthreads();
        const float rr = s_rr;
        extern __shared__ float normed[];
        for (int i = threadIdx.x; i < head_dim; i += blockDim.x) {
            normed[i] = xr[i] * rr * wk[i];
        }
        __syncthreads();
        const int half = n_rot / 2;
        for (int i = threadIdx.x; i < head_dim; i += blockDim.x) {
            if (i < half) {
                const float x0 = normed[i];
                const float x1 = normed[i + half];
                orow[i] = x0 * cv[i] - x1 * sv[i];
                orow[i + half] = x0 * sv[i] + x1 * cv[i];
            } else if (i >= n_rot) {
                orow[i] = normed[i];
            }
        }
    }
}


int qk_attn_prep_qk(const float* qfull, const float* kraw, const float* wq, const float* wk,
                    const float* cv, const float* sv, float* q_out, float* gate_out,
                    float* kv_shadow, size_t stride, size_t k_base, int cell, float eps,
                    int n_head, int n_head_kv, int head_dim, int n_rot) {
    if (!qfull || !kraw || !wq || !wk || !cv || !sv || !q_out || !gate_out || !kv_shadow)
        return -1;
    if (n_head <= 0 || n_head_kv <= 0 || head_dim <= 0 || head_dim > 1024 || n_rot <= 0 ||
        n_rot > head_dim || (n_rot & 1) || cell < 0)
        return -1;
    int threads = head_dim < 256 ? head_dim : 256;
    threads = (threads + 31) & ~31;
    if (threads < 32) threads = 32;
    const size_t smem = (size_t)head_dim * sizeof(float);
    k_attn_prep_qk<<<n_head + n_head_kv, threads, smem>>>(
        qfull, kraw, wq, wk, cv, sv, q_out, gate_out, kv_shadow, stride, k_base, cell, eps, n_head,
        n_head_kv, head_dim, n_rot);
    return launch_check();
}

void qk_phase2_shutdown(void) {
    if (g_dec_acc && cudaFree(g_dec_acc) != cudaSuccess) cudaGetLastError();
    if (g_dec_ml && cudaFree(g_dec_ml) != cudaSuccess) cudaGetLastError();
    g_dec_acc = NULL;
    g_dec_ml = NULL;
    g_dec_acc_cap = 0;
    g_dec_ml_cap = 0;
}


