#include <cuda_runtime.h>
#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#include "qkernels.h"
#include "qshim_internal.h"
#include "qprof.h"
#include "qdp4a.h"

static int dq_env_fp32(void) {
    static int v = -1;
    if (v < 0) {
        const char* e = getenv("Q4B_GPU_FP32");
        v = (e != NULL && e[0] != '\0' && e[0] != '0') ? 1 : 0;
    }
    return v;
}

static int dq_env_legacy(void) {
    static int v = -1;
    if (v < 0) {
        const char* e = getenv("Q4B_GPU_MOE_LEGACY");
        v = (e != NULL && e[0] != '\0' && e[0] != '0') ? 1 : 0;
    }
    return v;
}

static int dq_env_no_shexp(void) {
    static int v = -1;
    if (v < 0) {
        const char* e = getenv("Q4B_SHEXP_OVERLAP");
        v = (e != NULL && e[0] == '0' && e[1] == '\0') ? 1 : 0;
    }
    return v;
}

static uint8_t* g_act_d = NULL;
static size_t g_act_d_cap = 0;
static void* g_act_h = NULL;
static size_t g_act_h_cap = 0;
static float* g_y_d = NULL;
static size_t g_y_d_cap = 0;
static float* g_y_h = NULL;
static size_t g_y_h_cap = 0;
static qk_moe_slot* g_mslots_h = NULL;
static size_t g_mslots_h_cap = 0;
static qk_moe_slot* g_mslots_d = NULL;
static size_t g_mslots_d_cap = 0;
static float* g_act_f_d = NULL;
static size_t g_act_f_d_cap = 0;
static uint8_t* g_act_q_d = NULL;
static size_t g_act_q_d_cap = 0;
static cudaStream_t g_sx_stream = NULL;
static int g_sx_pending = 0;
static int g_sx_nd = 0;
static qk_moe_slot* g_sx_slot_h = NULL;
static size_t g_sx_slot_h_cap = 0;
static qk_moe_slot* g_sx_slot_d = NULL;
static size_t g_sx_slot_d_cap = 0;
static uint8_t* g_sx_act_h = NULL;
static size_t g_sx_act_h_cap = 0;
static uint8_t* g_sx_act_d = NULL;
static size_t g_sx_act_d_cap = 0;
static float* g_sx_act_f_d = NULL;
static size_t g_sx_act_f_d_cap = 0;
static uint8_t* g_sx_act_q_d = NULL;
static size_t g_sx_act_q_d_cap = 0;
static float* g_sx_y_d = NULL;
static size_t g_sx_y_d_cap = 0;
static float* g_sx_y_h = NULL;
static size_t g_sx_y_h_cap = 0;

static int dq_grow_dev(uint8_t** pp, size_t* cap, size_t need) {
    if (*cap >= need) return 0;
    size_t ncap = *cap == 0 ? 4096 : *cap;
    while (ncap < need) ncap *= 2;
    uint8_t* np = NULL;
    if (cudaMalloc((void**)&np, ncap) != cudaSuccess) {
        cudaGetLastError();
        return -2;
    }
    if (*pp) cudaFree(*pp);
    *pp = np;
    *cap = ncap;
    return 0;
}

static int dq_grow_host(void** pp, size_t* cap, size_t need) {
    if (*cap >= need) return 0;
    size_t ncap = *cap == 0 ? 4096 : *cap;
    while (ncap < need) ncap *= 2;
    void* np = NULL;
    if (cudaHostAlloc(&np, ncap, cudaHostAllocDefault) != cudaSuccess) {
        cudaGetLastError();
        return -2;
    }
    if (*pp) cudaFreeHost(*pp);
    *pp = np;
    *cap = ncap;
    return 0;
}

static int dq_grow_y(size_t need) {
    if (dq_grow_dev((uint8_t**)&g_y_d, &g_y_d_cap, need * sizeof(float)) != 0) return -2;
    if (dq_grow_host((void**)&g_y_h, &g_y_h_cap, need * sizeof(float)) != 0) return -2;
    return 0;
}

static int dq_support(int ty, uint64_t w, int K, int N) {
    if (K <= 0 || N <= 0 || (K & 255) != 0) return 0;
    if ((K >> 8) * (int)sizeof(qk_act_block) > 32768) return 0;
    if ((w & 15u) != 0) return 0;
    if (qk_row_bytes(ty, K) == 0) return 0;
    return ty == 8 || ty == 12 || ty == 13 || ty == 14 || ty == 23;
}

static int dq_fp_small(int ggml_type, uint64_t w, int K, int N, const float* x, size_t nx,
                       float* y, size_t ny);

int qk_h_gemv_q8(int ggml_type, uint64_t w, int K, int N, const float* x, size_t nx, float* y,
                 size_t ny) {
    QP_TRACE("dq_gemv_q8");
    if (K <= 0 || N <= 0 || nx < (size_t)K || ny < (size_t)N) return -1;
    if (!dq_env_fp32() && (ggml_type == 0 || ggml_type == 30) && N <= 400 && (K & 3) == 0 &&
        K <= 4096 && (w & 15u) == 0) {
        int rc = dq_fp_small(ggml_type, w, K, N, x, nx, y, ny);
        if (rc == 0) return 0;
        if (rc != -1) return rc;
    }
    if (dq_env_fp32() || !dq_support(ggml_type, w, K, N)) {
        return qk_h_gemv(ggml_type, w, K, N, x, nx, y, ny);
    }
    const int nb = K >> 8;
    const size_t need = (size_t)nb * sizeof(qk_act_block);
    if (dq_grow_host(&g_act_h, &g_act_h_cap, need) != 0) return -2;
    qk_pack_act_q8(x, K, g_act_h);
    if (dq_grow_dev(&g_act_d, &g_act_d_cap, need) != 0) return -2;
    if (dq_grow_y((size_t)N) != 0) return -2;
    if (cudaMemcpyAsync(g_act_d, g_act_h, need, cudaMemcpyHostToDevice, 0) != cudaSuccess) {
        cudaGetLastError();
        return -2;
    }
    int rc = qk_gemv_q8(ggml_type, w, K, N, g_act_d, need, g_y_d, (size_t)N);
    if (rc != 0) {
        cudaStreamSynchronize(0);
        return rc;
    }
    if (cudaMemcpyAsync(g_y_h, g_y_d, (size_t)N * sizeof(float), cudaMemcpyDeviceToHost, 0) !=
        cudaSuccess) {
        cudaGetLastError();
        return -2;
    }
    if (cudaStreamSynchronize(0) != cudaSuccess) {
        cudaGetLastError();
        return -2;
    }
    memcpy(y, g_y_h, (size_t)N * sizeof(float));
    return 0;
}

int qk_h_gemv_q8_batch(int ggml_type, uint64_t w, int K, int N, const float* x, size_t nx,
                       int batch, float* y, size_t ny) {
    QP_TRACE("dq_gemv_q8_batch");
    if (K <= 0 || N <= 0 || batch <= 0) return -1;
    if (nx < (size_t)K * (size_t)batch || ny < (size_t)N * (size_t)batch) return -1;
    if (dq_env_fp32() || !dq_support(ggml_type, w, K, N)) {
        return qk_h_gemv_batch(ggml_type, w, K, N, x, nx, batch, y, ny);
    }
    const int nb = K >> 8;
    const size_t per = (size_t)nb * sizeof(qk_act_block);
    const size_t total = per * (size_t)batch;
    if (dq_grow_host(&g_act_h, &g_act_h_cap, total) != 0) return -2;
    uint8_t* hp = (uint8_t*)g_act_h;
    for (int c = 0; c < batch; ++c) {
        qk_pack_act_q8(x + (size_t)c * K, K, hp + (size_t)c * per);
    }
    if (dq_grow_dev(&g_act_d, &g_act_d_cap, total) != 0) return -2;
    if (dq_grow_y((size_t)N * (size_t)batch) != 0) return -2;
    if (cudaMemcpyAsync(g_act_d, g_act_h, total, cudaMemcpyHostToDevice, 0) != cudaSuccess) {
        cudaGetLastError();
        return -2;
    }
    int rc = qk_gemv_q8_batch(ggml_type, w, K, N, g_act_d, total, batch, g_y_d,
                              (size_t)N * (size_t)batch);
    if (rc != 0) {
        cudaStreamSynchronize(0);
        if (rc == -1 || rc > 0) {
            return qk_h_gemv_batch(ggml_type, w, K, N, x, nx, batch, y, ny);
        }
        return rc;
    }
    const size_t ybytes = (size_t)N * (size_t)batch * sizeof(float);
    if (cudaMemcpyAsync(g_y_h, g_y_d, ybytes, cudaMemcpyDeviceToHost, 0) != cudaSuccess) {
        cudaGetLastError();
        return -2;
    }
    if (cudaStreamSynchronize(0) != cudaSuccess) {
        cudaGetLastError();
        return -2;
    }
    memcpy(y, g_y_h, ybytes);
    return 0;
}

static int moe_kind_ok(int ty) {
    return ty == 8 || ty == 12 || ty == 13 || ty == 14 || ty == 23;
}

static float* g_fp_dx = NULL;
static size_t g_fp_dx_cap = 0;
static float* g_fp_dy = NULL;
static size_t g_fp_dy_cap = 0;
static float* g_fp_hx = NULL;
static size_t g_fp_hx_cap = 0;
static float* g_fp_hy = NULL;
static size_t g_fp_hy_cap = 0;

typedef struct {
    const float* host;
    float* dev;
    size_t n;
    int valid;
} DqGamma;

typedef struct {
    float* buf;
    size_t cap;
} DqBuf;

#define DQ_HC_GAMMA 128
static DqGamma g_dq_hcg[DQ_HC_GAMMA];
static DqBuf g_dq_hc_res = {NULL, 0}, g_dq_hc_xn = {NULL, 0}, g_dq_hc_r = {NULL, 0};
static DqBuf g_dq_hc_mixed = {NULL, 0}, g_dq_hc_out = {NULL, 0}, g_dq_hc_in = {NULL, 0};
static DqBuf g_dq_hc_ext = {NULL, 0};

static int dq_hc_dev_reserve(DqBuf* b, size_t need) {
    if (b->cap >= need) return 0;
    const size_t ncap = need < 4096 ? 4096 : need;
    float* np = NULL;
    if (cudaMalloc((void**)&np, ncap * sizeof(float)) != cudaSuccess) {
        cudaGetLastError();
        return -2;
    }
    if (b->buf) cudaFree(b->buf);
    b->buf = np;
    b->cap = ncap;
    return 0;
}

static int dq_hc_host_reserve(DqBuf* b, size_t need) {
    if (b->cap >= need) return 0;
    const size_t ncap = need < 4096 ? 4096 : need;
    float* np = NULL;
    if (cudaHostAlloc((void**)&np, ncap * sizeof(float), cudaHostAllocDefault) != cudaSuccess) {
        cudaGetLastError();
        return -2;
    }
    if (b->buf) cudaFreeHost(b->buf);
    b->buf = np;
    b->cap = ncap;
    return 0;
}

float* qk_h_hc_resdev(void) {
    return g_dq_hc_res.buf;
}

int qk_h_hc_dev_ok(void) {
    return dq_env_fp32() ? 0 : 1;
}

int qk_h_hc_res_load(const float* res, size_t n) {
    if (!res || n == 0) return -1;
    if (dq_hc_dev_reserve(&g_dq_hc_res, n) != 0) return -2;
    if (dq_hc_host_reserve(&g_dq_hc_in, n) != 0) return -2;
    memcpy(g_dq_hc_in.buf, res, n * sizeof(float));
    if (cudaMemcpyAsync(g_dq_hc_res.buf, g_dq_hc_in.buf, n * sizeof(float),
                        cudaMemcpyHostToDevice, 0) != cudaSuccess) {
        cudaGetLastError();
        return -2;
    }
    return 0;
}

int qk_h_hc_res_store(float* res, size_t n) {
    if (!res || n == 0 || !g_dq_hc_res.buf || g_dq_hc_res.cap < n) return -1;
    if (dq_hc_host_reserve(&g_dq_hc_in, n) != 0) return -2;
    if (cudaMemcpyAsync(g_dq_hc_in.buf, g_dq_hc_res.buf, n * sizeof(float),
                        cudaMemcpyDeviceToHost, 0) != cudaSuccess) {
        cudaGetLastError();
        return -2;
    }
    if (cudaStreamSynchronize(0) != cudaSuccess) {
        cudaGetLastError();
        return -2;
    }
    memcpy(res, g_dq_hc_in.buf, n * sizeof(float));
    return 0;
}

static float* dq_hc_gamma_get(int gid, const float* gamma, size_t n) {
    const int slot = ((gid % DQ_HC_GAMMA) + DQ_HC_GAMMA) % DQ_HC_GAMMA;
    DqGamma* gs = &g_dq_hcg[slot];
    if (!gs->valid || gs->host != gamma || gs->n != n) {
        if (gs->dev && gs->n != n) {
            cudaFree(gs->dev);
            gs->dev = NULL;
            gs->valid = 0;
        }
        if (!gs->dev) {
            if (cudaMalloc((void**)&gs->dev, n * sizeof(float)) != cudaSuccess) {
                cudaGetLastError();
                return NULL;
            }
        }
        if (cudaMemcpy(gs->dev, gamma, n * sizeof(float), cudaMemcpyHostToDevice) != cudaSuccess) {
            cudaGetLastError();
            gs->valid = 0;
            return NULL;
        }
        gs->host = gamma;
        gs->n = n;
        gs->valid = 1;
    }
    return gs->dev;
}

int qk_h_hc_mix_q8(int ty_d, uint64_t wd, int kd, int nd, int ty_u, uint64_t wu, int ku, int nu,
                   const float* gamma, size_t ng, const float* res, size_t nres, int gid, int ne,
                   int hcu, float eps, float inv_hc, float* mixed, size_t nmixed, float* inject,
                   size_t ninject, int has_inj) {
    QP_TRACE("dq_hc_mix_q8");
    if (dq_env_fp32()) return -1;
    if (!gamma || !res || !mixed) return -1;
    if (has_inj && !inject) return -1;
    if (kd <= 0 || nd <= 0 || ku <= 0 || nu <= 0 || ne <= 0 || hcu <= 0 || hcu > 8) return -1;
    if ((long long)ne * (long long)hcu != (long long)kd) return -1;
    if (kd != nu) return -1;
    if (ku != nd - (has_inj ? hcu : 0)) return -1;
    if (ty_d != 8) return -1;
    if (ty_u != 8 && ty_u != 14) return -1;
    if (ng < (size_t)kd || nres < (size_t)kd || nmixed < (size_t)ne) return -1;
    if (has_inj && ninject < (size_t)hcu) return -1;
    if ((wd & 15u) != 0 || (wu & 15u) != 0) return -1;
    float* gdev = dq_hc_gamma_get(gid, gamma, (size_t)kd);
    if (!gdev) return -2;
    const size_t outn = (size_t)ne + (has_inj ? (size_t)hcu : 0);
    if (dq_hc_dev_reserve(&g_dq_hc_res, (size_t)kd) != 0) return -2;
    if (dq_hc_dev_reserve(&g_dq_hc_xn, (size_t)kd) != 0) return -2;
    if (dq_hc_dev_reserve(&g_dq_hc_r, (size_t)nd) != 0) return -2;
    if (dq_hc_dev_reserve(&g_dq_hc_mixed, outn) != 0) return -2;
    if (dq_hc_host_reserve(&g_dq_hc_out, outn) != 0) return -2;
    if (dq_hc_host_reserve(&g_dq_hc_in, (size_t)kd) != 0) return -2;
    memcpy(g_dq_hc_in.buf, res, (size_t)kd * sizeof(float));
    if (cudaMemcpyAsync(g_dq_hc_res.buf, g_dq_hc_in.buf, (size_t)kd * sizeof(float),
                        cudaMemcpyHostToDevice, 0) != cudaSuccess) {
        cudaGetLastError();
        return -2;
    }
    int rc = qk_hc_down(wd, g_dq_hc_res.buf, gdev, g_dq_hc_xn.buf, g_dq_hc_r.buf, kd, nd, ne, hcu,
                        eps);
    if (rc != 0) {
        cudaStreamSynchronize(0);
        return rc;
    }
    rc = qk_hc_up_r7(ty_u, wu, g_dq_hc_r.buf, g_dq_hc_xn.buf, g_dq_hc_mixed.buf, ku, ne, hcu,
                     inv_hc, has_inj);
    if (rc == -1) rc = qk_hc_up_mix(ty_u, wu, g_dq_hc_r.buf, g_dq_hc_xn.buf, g_dq_hc_mixed.buf, ku, ne, hcu,
                                    inv_hc, has_inj);
    if (rc != 0) {
        cudaStreamSynchronize(0);
        return rc;
    }
    if (cudaMemcpyAsync(g_dq_hc_out.buf, g_dq_hc_mixed.buf, outn * sizeof(float),
                        cudaMemcpyDeviceToHost, 0) != cudaSuccess) {
        cudaGetLastError();
        return -2;
    }
    if (cudaStreamSynchronize(0) != cudaSuccess) {
        cudaGetLastError();
        return -2;
    }
    memcpy(mixed, g_dq_hc_out.buf, (size_t)ne * sizeof(float));
    if (has_inj) memcpy(inject, g_dq_hc_out.buf + ne, (size_t)hcu * sizeof(float));
    return 0;
}

int qk_h_hc_mix_q8x(int ty_d, uint64_t wd, int kd, int nd, int ty_u, uint64_t wu, int ku, int nu,
                    const float* gamma, size_t ng, const float* res, size_t nres, int gid, int ne,
                    int hcu, float eps, float inv_hc, float* mixed, size_t nmixed, float* inject,
                    size_t ninject, int has_inj, int ty_e1, uint64_t w_e1, int k_e1, int n_e1,
                    int ty_e2, uint64_t w_e2, int k_e2, int n_e2, float* ext1, size_t next1,
                    float* ext2, size_t next2, int res_dev) {
    QP_TRACE("dq_hc_mix_q8x");
    if (dq_env_fp32()) return -1;
    if (!gamma || !res || !mixed) return -1;
    if (has_inj && !inject) return -1;
    if (kd <= 0 || nd <= 0 || ku <= 0 || nu <= 0 || ne <= 0 || hcu <= 0 || hcu > 8) return -1;
    if ((long long)ne * (long long)hcu != (long long)kd) return -1;
    if (kd != nu) return -1;
    if (ku != nd - (has_inj ? hcu : 0)) return -1;
    if (ty_d != 8) return -1;
    if (ty_u != 8 && ty_u != 14) return -1;
    if (ng < (size_t)kd || nmixed < (size_t)ne) return -1;
    if (!res_dev && nres < (size_t)kd) return -1;
    if (res_dev && (!g_dq_hc_res.buf || g_dq_hc_res.cap < (size_t)kd)) return -1;
    if (has_inj && ninject < (size_t)hcu) return -1;
    if ((wd & 15u) != 0 || (wu & 15u) != 0) return -1;
    if (n_e1 < 0 || n_e2 < 0) return -1;
    if (w_e1 != 0) {
        if ((ty_e1 != 0 && ty_e1 != 30) || n_e1 <= 0 || (w_e1 & 15u) != 0) return -1;
        if (k_e1 != ne || (k_e1 & 3) != 0 || k_e1 > 4096) return -1;
    } else if (n_e1 != 0) {
        return -1;
    }
    if (w_e2 != 0) {
        if ((ty_e2 != 0 && ty_e2 != 30) || n_e2 <= 0 || (w_e2 & 15u) != 0) return -1;
        if (k_e2 != ne || (k_e2 & 3) != 0 || k_e2 > 4096) return -1;
    } else if (n_e2 != 0) {
        return -1;
    }
    const size_t ext_total = (size_t)n_e1 + (size_t)n_e2;
    if (n_e1 > 0 && (!ext1 || next1 < (size_t)n_e1)) return -1;
    if (n_e2 > 0 && (!ext2 || next2 < (size_t)n_e2)) return -1;
    float* gdev = dq_hc_gamma_get(gid, gamma, (size_t)kd);
    if (!gdev) return -2;
    const size_t outn = (size_t)ne + (has_inj ? (size_t)hcu : 0);
    if (dq_hc_dev_reserve(&g_dq_hc_xn, (size_t)kd) != 0) return -2;
    if (dq_hc_dev_reserve(&g_dq_hc_r, (size_t)nd) != 0) return -2;
    if (dq_hc_dev_reserve(&g_dq_hc_mixed, outn) != 0) return -2;
    if (dq_hc_host_reserve(&g_dq_hc_out, outn + ext_total) != 0) return -2;
    if (ext_total > 0 && dq_hc_dev_reserve(&g_dq_hc_ext, ext_total) != 0) return -2;
    if (!res_dev) {
        if (dq_hc_dev_reserve(&g_dq_hc_res, (size_t)kd) != 0) return -2;
        if (dq_hc_host_reserve(&g_dq_hc_in, (size_t)kd) != 0) return -2;
        memcpy(g_dq_hc_in.buf, res, (size_t)kd * sizeof(float));
        if (cudaMemcpyAsync(g_dq_hc_res.buf, g_dq_hc_in.buf, (size_t)kd * sizeof(float),
                            cudaMemcpyHostToDevice, 0) != cudaSuccess) {
            cudaGetLastError();
            return -2;
        }
    }
    int rc = qk_hc_down(wd, g_dq_hc_res.buf, gdev, g_dq_hc_xn.buf, g_dq_hc_r.buf, kd, nd, ne, hcu,
                        eps);
    if (rc == 0)
        rc = qk_hc_up_r7(ty_u, wu, g_dq_hc_r.buf, g_dq_hc_xn.buf, g_dq_hc_mixed.buf, ku, ne, hcu,
                         inv_hc, has_inj);
    if (rc == -1)
        rc = qk_hc_up_mix(ty_u, wu, g_dq_hc_r.buf, g_dq_hc_xn.buf, g_dq_hc_mixed.buf, ku, ne,
                          hcu, inv_hc, has_inj);
    if (rc == 0 && w_e1 != 0)
        rc = qk_gemv_fp_small(ty_e1, w_e1, k_e1, n_e1,
                              (uint64_t)(uintptr_t)g_dq_hc_mixed.buf,
                              (uint64_t)(uintptr_t)g_dq_hc_ext.buf);
    if (rc == 0 && w_e2 != 0)
        rc = qk_gemv_fp_small(ty_e2, w_e2, k_e2, n_e2,
                              (uint64_t)(uintptr_t)g_dq_hc_mixed.buf,
                              (uint64_t)(uintptr_t)(g_dq_hc_ext.buf + n_e1));
    if (rc != 0) {
        cudaStreamSynchronize(0);
        cudaGetLastError();
        return rc;
    }
    if (cudaMemcpyAsync(g_dq_hc_out.buf, g_dq_hc_mixed.buf, outn * sizeof(float),
                        cudaMemcpyDeviceToHost, 0) != cudaSuccess) {
        cudaGetLastError();
        return -2;
    }
    if (ext_total > 0 &&
        cudaMemcpyAsync(g_dq_hc_out.buf + outn, g_dq_hc_ext.buf, ext_total * sizeof(float),
                        cudaMemcpyDeviceToHost, 0) != cudaSuccess) {
        cudaGetLastError();
        return -2;
    }
    if (cudaStreamSynchronize(0) != cudaSuccess) {
        cudaGetLastError();
        return -2;
    }
    memcpy(mixed, g_dq_hc_out.buf, (size_t)ne * sizeof(float));
    if (has_inj) memcpy(inject, g_dq_hc_out.buf + ne, (size_t)hcu * sizeof(float));
    if (n_e1 > 0) memcpy(ext1, g_dq_hc_out.buf + outn, (size_t)n_e1 * sizeof(float));
    if (n_e2 > 0) memcpy(ext2, g_dq_hc_out.buf + outn + n_e1, (size_t)n_e2 * sizeof(float));
    return 0;
}

static int dq_fp_small(int ggml_type, uint64_t w, int K, int N, const float* x, size_t nx,
                       float* y, size_t ny) {
    QP_TRACE("fp_small");
    if (nx < (size_t)K || ny < (size_t)N) return -1;
    if (dq_grow_dev((uint8_t**)&g_fp_dx, &g_fp_dx_cap, (size_t)K * sizeof(float)) != 0)
        return -2;
    if (dq_grow_dev((uint8_t**)&g_fp_dy, &g_fp_dy_cap, (size_t)N * sizeof(float)) != 0)
        return -2;
    if (dq_grow_host((void**)&g_fp_hx, &g_fp_hx_cap, (size_t)K * sizeof(float)) != 0)
        return -2;
    if (dq_grow_host((void**)&g_fp_hy, &g_fp_hy_cap, (size_t)N * sizeof(float)) != 0)
        return -2;
    memcpy(g_fp_hx, x, (size_t)K * sizeof(float));
    if (cudaMemcpyAsync(g_fp_dx, g_fp_hx, (size_t)K * sizeof(float), cudaMemcpyHostToDevice, 0) !=
        cudaSuccess) {
        cudaGetLastError();
        return -2;
    }
    int rc = qk_gemv_fp_small(ggml_type, w, K, N, (uint64_t)(uintptr_t)g_fp_dx,
                              (uint64_t)(uintptr_t)g_fp_dy);
    if (rc != 0) {
        cudaStreamSynchronize(0);
        return rc;
    }
    if (cudaMemcpyAsync(g_fp_hy, g_fp_dy, (size_t)N * sizeof(float), cudaMemcpyDeviceToHost, 0) !=
        cudaSuccess) {
        cudaGetLastError();
        return -2;
    }
    if (cudaStreamSynchronize(0) != cudaSuccess) {
        cudaGetLastError();
        return -2;
    }
    memcpy(y, g_fp_hy, (size_t)N * sizeof(float));
    return 0;
}

int qk_h_moe_ffn_q8(int tyg, uint64_t wg, uint64_t wu, int kg, int ng,
                    int tyd, uint64_t wd, int kd, int nd,
                    const uint32_t* ids, size_t n_ids,
                    const float* wsel, size_t n_wsel,
                    int tysg, uint64_t wgs, uint64_t wus, int kgs,
                    int tysd, uint64_t wds, int kds, float ws, int has_s,
                    const float* x, size_t nx, float* y, size_t ny) {
    QP_TRACE("dq_moe_ffn_q8");
    if (dq_env_fp32()) return -1;
    if (dq_env_legacy()) return -1;
    if (ids == NULL || wsel == NULL || x == NULL || y == NULL) return -1;
    if (kg <= 0 || kg % QK_DP4A_BLOCK != 0 || ng <= 0 || ng % QK_DP4A_BLOCK != 0) return -1;
    if (kd != ng || nd <= 0) return -1;
    if (n_ids < 1 || n_ids > (size_t)(QK_MOE_MAX_SEL - 1) || n_wsel != n_ids) return -1;
    if (nx < (size_t)kg || ny < (size_t)nd) return -1;
    if (!moe_kind_ok(tyg) || !moe_kind_ok(tyd)) return -1;
    const int ns_total = (int)n_ids + (has_s ? 1 : 0);
    if (has_s) {
        if (!moe_kind_ok(tysg) || !moe_kind_ok(tysd)) return -1;
        if (kgs != kg || kds != kd || wgs == 0 || wus == 0 || wds == 0) return -1;
        if ((wgs & 15u) != 0 || (wus & 15u) != 0 || (wds & 15u) != 0) return -1;
    }
    size_t rbg = qk_row_bytes(tyg, kg);
    size_t rbd = qk_row_bytes(tyd, kd);
    size_t rbsg = has_s ? qk_row_bytes(tysg, kg) : rbg;
    size_t rbsd = has_s ? qk_row_bytes(tysd, kd) : rbd;
    if (rbg == 0 || rbd == 0 || rbsg == 0 || rbsd == 0) return -1;
    if ((wg & 15u) != 0 || (wu & 15u) != 0 || (wd & 15u) != 0) return -1;
    if (((size_t)ng * rbg) % 16u != 0 || ((size_t)nd * rbd) % 16u != 0) return -1;
    const int nb_g = kg >> 8;
    const int nb_d = kd >> 8;
    const size_t act_bytes = (size_t)nb_g * sizeof(qk_act_block);
    if (act_bytes > 32768) return -1;
    const size_t aq_bytes = (size_t)ns_total * (size_t)nb_d * sizeof(qk_act_block);
    if (aq_bytes > 32768) return -1;
    if (dq_grow_host((void**)&g_mslots_h, &g_mslots_h_cap,
                     (size_t)ns_total * sizeof(qk_moe_slot)) != 0) return -2;
    if (dq_grow_dev((uint8_t**)&g_mslots_d, &g_mslots_d_cap,
                    (size_t)ns_total * sizeof(qk_moe_slot)) != 0) return -2;
    for (int i = 0; i < (int)n_ids; ++i) {
        const uint64_t e = (uint64_t)ids[i];
        g_mslots_h[i].wg = wg + e * (uint64_t)ng * (uint64_t)rbg;
        g_mslots_h[i].wu = wu + e * (uint64_t)ng * (uint64_t)rbg;
        g_mslots_h[i].wd = wd + e * (uint64_t)nd * (uint64_t)rbd;
        g_mslots_h[i].w = wsel[i];
        g_mslots_h[i].pad = 0;
    }
    if (has_s) {
        g_mslots_h[n_ids].wg = wgs;
        g_mslots_h[n_ids].wu = wus;
        g_mslots_h[n_ids].wd = wds;
        g_mslots_h[n_ids].w = ws;
        g_mslots_h[n_ids].pad = 0;
    }
    if (dq_grow_host(&g_act_h, &g_act_h_cap, act_bytes) != 0) return -2;
    qk_pack_act_q8(x, kg, g_act_h);
    if (dq_grow_dev(&g_act_d, &g_act_d_cap, act_bytes) != 0) return -2;
    if (dq_grow_dev((uint8_t**)&g_act_f_d, &g_act_f_d_cap,
                    (size_t)ns_total * (size_t)ng * sizeof(float)) != 0) return -2;
    if (dq_grow_dev(&g_act_q_d, &g_act_q_d_cap, aq_bytes) != 0) return -2;
    if (dq_grow_y((size_t)nd) != 0) return -2;
    if (cudaMemcpyAsync(g_mslots_d, g_mslots_h, (size_t)ns_total * sizeof(qk_moe_slot),
                        cudaMemcpyHostToDevice, 0) != cudaSuccess) {
        cudaGetLastError();
        return -2;
    }
    if (cudaMemcpyAsync(g_act_d, g_act_h, act_bytes, cudaMemcpyHostToDevice, 0) != cudaSuccess) {
        cudaGetLastError();
        return -2;
    }
    const int gu_cnt = (has_s && tysg == tyg) ? ns_total : (int)n_ids;
    int rc = qk_moe_gu_q8(tyg, g_mslots_d, 0, gu_cnt, g_act_d, act_bytes, g_act_f_d, kg, ng, rbg);
    if (rc != 0) {
        cudaStreamSynchronize(0);
        return rc;
    }
    if (has_s && tysg != tyg) {
        rc = qk_moe_gu_q8(tysg, g_mslots_d, (int)n_ids, 1, g_act_d, act_bytes, g_act_f_d, kg, ng,
                          rbsg);
        if (rc != 0) {
            cudaStreamSynchronize(0);
            return rc;
        }
    }
    rc = qk_moe_pack_act_q8(g_act_f_d, ng, nb_d, ns_total, g_act_q_d);
    if (rc != 0) {
        cudaStreamSynchronize(0);
        return rc;
    }
    const int down_cnt = (has_s && tysd == tyd) ? ns_total : (int)n_ids;
    rc = qk_moe_down_q8(tyd, g_mslots_d, 0, down_cnt, g_act_q_d, aq_bytes, g_y_d, kd, nd, rbd, 0);
    if (rc != 0) {
        cudaStreamSynchronize(0);
        return rc;
    }
    if (has_s && tysd != tyd) {
        const size_t per = (size_t)nb_d * sizeof(qk_act_block);
        const uint8_t* aq_s = g_act_q_d + (size_t)n_ids * per;
        rc = qk_moe_down_q8(tysd, g_mslots_d, (int)n_ids, 1, aq_s, per, g_y_d, kd, nd, rbsd, 1);
        if (rc != 0) {
            cudaStreamSynchronize(0);
            return rc;
        }
    }
    if (cudaMemcpyAsync(g_y_h, g_y_d, (size_t)nd * sizeof(float), cudaMemcpyDeviceToHost, 0) !=
        cudaSuccess) {
        cudaGetLastError();
        return -2;
    }
    if (cudaStreamSynchronize(0) != cudaSuccess) {
        cudaGetLastError();
        return -2;
    }
    memcpy(y, g_y_h, (size_t)nd * sizeof(float));
    return 0;
}


int qk_h_shexp_launch(int tyg, uint64_t wg, uint64_t wu, int kg, int ng,
                      int tyd, uint64_t wd, int kd, int nd, float ws,
                      const float* x, size_t nx) {
    QP_TRACE("dq_shexp_launch");
    if (g_sx_pending) {
        cudaStreamSynchronize(g_sx_stream);
        g_sx_pending = 0;
    }
    if (dq_env_fp32() || dq_env_legacy() || dq_env_no_shexp()) return -1;
    if (x == NULL) return -1;
    if (kg <= 0 || kd <= 0 || ng <= 0 || nd <= 0) return -1;
    if ((kg & 255) != 0 || (kd & 255) != 0 || (ng & 255) != 0) return -1;
    if (kd != ng || nx < (size_t)kg) return -1;
    if (!moe_kind_ok(tyg) || !moe_kind_ok(tyd)) return -1;
    if ((wg & 15u) != 0 || (wu & 15u) != 0 || (wd & 15u) != 0) return -1;
    size_t rbg = qk_row_bytes(tyg, kg);
    size_t rbd = qk_row_bytes(tyd, kd);
    if (rbg == 0 || rbd == 0) return -1;
    if (((size_t)ng * rbg) % 16u != 0 || ((size_t)nd * rbd) % 16u != 0) return -1;
    const int nb_g = kg >> 8;
    const int nb_d = kd >> 8;
    const size_t act_bytes = (size_t)nb_g * sizeof(qk_act_block);
    const size_t aq_bytes = (size_t)nb_d * sizeof(qk_act_block);
    if (act_bytes > 32768 || aq_bytes > 32768) return -1;
    if (dq_grow_host((void**)&g_sx_slot_h, &g_sx_slot_h_cap, sizeof(qk_moe_slot)) != 0) return -2;
    if (dq_grow_dev((uint8_t**)&g_sx_slot_d, &g_sx_slot_d_cap, sizeof(qk_moe_slot)) != 0) return -2;
    g_sx_slot_h[0].wg = wg;
    g_sx_slot_h[0].wu = wu;
    g_sx_slot_h[0].wd = wd;
    g_sx_slot_h[0].w = ws;
    g_sx_slot_h[0].pad = 0;
    if (dq_grow_host((void**)&g_sx_act_h, &g_sx_act_h_cap, act_bytes) != 0) return -2;
    qk_pack_act_q8(x, kg, g_sx_act_h);
    if (dq_grow_dev(&g_sx_act_d, &g_sx_act_d_cap, act_bytes) != 0) return -2;
    if (dq_grow_dev((uint8_t**)&g_sx_act_f_d, &g_sx_act_f_d_cap,
                    (size_t)ng * sizeof(float)) != 0) return -2;
    if (dq_grow_dev(&g_sx_act_q_d, &g_sx_act_q_d_cap, aq_bytes) != 0) return -2;
    if (dq_grow_dev((uint8_t**)&g_sx_y_d, &g_sx_y_d_cap, (size_t)nd * sizeof(float)) != 0) return -2;
    if (dq_grow_host((void**)&g_sx_y_h, &g_sx_y_h_cap, (size_t)nd * sizeof(float)) != 0) return -2;
    if (g_sx_stream == NULL) {
        if (cudaStreamCreateWithFlags(&g_sx_stream, cudaStreamNonBlocking) != cudaSuccess) {
            cudaGetLastError();
            return -2;
        }
    }
    if (cudaMemcpyAsync(g_sx_slot_d, g_sx_slot_h, sizeof(qk_moe_slot), cudaMemcpyHostToDevice,
                        g_sx_stream) != cudaSuccess) {
        cudaGetLastError();
        return -2;
    }
    if (cudaMemcpyAsync(g_sx_act_d, g_sx_act_h, act_bytes, cudaMemcpyHostToDevice, g_sx_stream) !=
        cudaSuccess) {
        cudaGetLastError();
        return -2;
    }
    int rc = qk_moe_gu_q8_on(tyg, g_sx_slot_d, 0, 1, g_sx_act_d, act_bytes, g_sx_act_f_d, kg, ng,
                             rbg, g_sx_stream);
    if (rc == 0) {
        rc = qk_moe_pack_act_q8_on(g_sx_act_f_d, ng, nb_d, 1, g_sx_act_q_d, g_sx_stream);
    }
    if (rc == 0) {
        rc = qk_moe_down_q8_on(tyd, g_sx_slot_d, 0, 1, g_sx_act_q_d, aq_bytes, g_sx_y_d, kd, nd,
                               rbd, 0, g_sx_stream);
    }
    if (rc == 0 && cudaMemcpyAsync(g_sx_y_h, g_sx_y_d, (size_t)nd * sizeof(float),
                                   cudaMemcpyDeviceToHost, g_sx_stream) != cudaSuccess) {
        cudaGetLastError();
        rc = -2;
    }
    if (rc != 0) {
        cudaStreamSynchronize(g_sx_stream);
        return rc;
    }
    g_sx_nd = nd;
    g_sx_pending = 1;
    return 0;
}

int qk_h_shexp_result(float* y, size_t ny) {
    QP_TRACE("dq_shexp_result");
    if (!g_sx_pending || y == NULL) return -1;
    if (ny < (size_t)g_sx_nd) return -1;
    if (cudaStreamSynchronize(g_sx_stream) != cudaSuccess) {
        cudaGetLastError();
        g_sx_pending = 0;
        return -2;
    }
    memcpy(y, g_sx_y_h, (size_t)g_sx_nd * sizeof(float));
    g_sx_pending = 0;
    return 0;
}

static void dp_shut_dev(void** p, size_t* cap) {
    if (*p && cudaFree(*p) != cudaSuccess) cudaGetLastError();
    *p = NULL;
    *cap = 0;
}

static void dp_shut_host(void** p, size_t* cap) {
    if (*p && cudaFreeHost(*p) != cudaSuccess) cudaGetLastError();
    *p = NULL;
    *cap = 0;
}

void qk_shim_dp4a_shutdown(void) {
    if (g_sx_stream) {
        if (cudaStreamDestroy(g_sx_stream) != cudaSuccess) cudaGetLastError();
    }
    g_sx_stream = NULL;
    g_sx_pending = 0;
    g_sx_nd = 0;
    dp_shut_dev((void**)&g_act_d, &g_act_d_cap);
    dp_shut_host(&g_act_h, &g_act_h_cap);
    dp_shut_dev((void**)&g_y_d, &g_y_d_cap);
    dp_shut_host((void**)&g_y_h, &g_y_h_cap);
    dp_shut_host((void**)&g_mslots_h, &g_mslots_h_cap);
    dp_shut_dev((void**)&g_mslots_d, &g_mslots_d_cap);
    dp_shut_dev((void**)&g_act_f_d, &g_act_f_d_cap);
    dp_shut_dev((void**)&g_act_q_d, &g_act_q_d_cap);
    dp_shut_host((void**)&g_sx_slot_h, &g_sx_slot_h_cap);
    dp_shut_dev((void**)&g_sx_slot_d, &g_sx_slot_d_cap);
    dp_shut_host((void**)&g_sx_act_h, &g_sx_act_h_cap);
    dp_shut_dev((void**)&g_sx_act_d, &g_sx_act_d_cap);
    dp_shut_dev((void**)&g_sx_act_f_d, &g_sx_act_f_d_cap);
    dp_shut_dev((void**)&g_sx_act_q_d, &g_sx_act_q_d_cap);
    dp_shut_dev((void**)&g_sx_y_d, &g_sx_y_d_cap);
    dp_shut_host((void**)&g_sx_y_h, &g_sx_y_h_cap);
    dp_shut_dev((void**)&g_fp_dx, &g_fp_dx_cap);
    dp_shut_dev((void**)&g_fp_dy, &g_fp_dy_cap);
    dp_shut_host((void**)&g_fp_hx, &g_fp_hx_cap);
    dp_shut_host((void**)&g_fp_hy, &g_fp_hy_cap);
    for (int i = 0; i < DQ_HC_GAMMA; ++i) {
        if (g_dq_hcg[i].dev && cudaFree(g_dq_hcg[i].dev) != cudaSuccess) cudaGetLastError();
        g_dq_hcg[i].dev = NULL;
        g_dq_hcg[i].host = NULL;
        g_dq_hcg[i].n = 0;
        g_dq_hcg[i].valid = 0;
    }
    dp_shut_dev((void**)&g_dq_hc_res.buf, &g_dq_hc_res.cap);
    dp_shut_dev((void**)&g_dq_hc_xn.buf, &g_dq_hc_xn.cap);
    dp_shut_dev((void**)&g_dq_hc_r.buf, &g_dq_hc_r.cap);
    dp_shut_dev((void**)&g_dq_hc_mixed.buf, &g_dq_hc_mixed.cap);
    dp_shut_host((void**)&g_dq_hc_out.buf, &g_dq_hc_out.cap);
    dp_shut_host((void**)&g_dq_hc_in.buf, &g_dq_hc_in.cap);
    dp_shut_dev((void**)&g_dq_hc_ext.buf, &g_dq_hc_ext.cap);
}
