#include <cuda_runtime.h>
#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#include "qkernels.h"
#include "qshim_internal.h"
#include "qprof.h"
#include "qdp4a.h"

#define QSHIM_GDN_SLOTS 32
#define QSHIM_ATTN_SLOTS 16

static float* g_cb_dev = NULL;
static size_t g_cb_cap = 0;
static float* g_cb_hin = NULL;
static size_t g_cb_hin_cap = 0;
static float* g_cb_wd = NULL;
static size_t g_cb_wd_cap = 0;
static float* g_cb_wh = NULL;
static float* g_gdn_dev_out = NULL;
static float* g_attn_dev_out = NULL;


static float* dev_reserve(float** p, size_t* cap, size_t need) {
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

static float* host_reserve(float** p, size_t* cap, size_t need) {
    if (need <= *cap) return *p;
    size_t ncap = need < 4096 ? 4096 : need;
    float* np = NULL;
    if (cudaHostAlloc((void**)&np, ncap * sizeof(float), cudaHostAllocDefault) != cudaSuccess) {
        cudaGetLastError();
        return NULL;
    }
    if (*p) cudaFreeHost(*p);
    *p = np;
    *cap = ncap;
    return np;
}

typedef struct {
    float* state;
    size_t floats;
    int valid;
    float* hist;
    size_t hist_floats;
    int hist_valid;
    float* conv_wt;
    size_t conv_wt_floats;
    const float* conv_wt_host;
    float* gamma;
    size_t gamma_floats;
    const float* gamma_host;
    float* dt_dev;
    float* av_dev;
    int nvh_cached;
    const float* dt_host;
    const float* av_host;
} GdnSlot;

typedef struct {
    float* buf;
    size_t floats;
    int valid;
} GdnSnap;

static GdnSlot g_gdn[QSHIM_GDN_SLOTS];
static GdnSnap g_gdn_snap[QSHIM_GDN_SLOTS];
static float* g_gdn_dev = NULL;
static size_t g_gdn_dev_cap = 0;
static float* g_gdn_host = NULL;
static size_t g_gdn_host_cap = 0;
static float* g_gdn_out_host = NULL;
static size_t g_gdn_out_host_cap = 0;

int qk_h_hc_combine(int ne, int hcu, const float* w, size_t nw, int src_mode,
                    const float* host_src, size_t nsrc) {
    QP_TRACE("hc_combine_dev");
    if (ne <= 0 || hcu <= 0 || hcu > 8 || !w || nw < (size_t)hcu) return -1;
    float* res = qk_h_hc_resdev();
    if (!res) return -1;
    const float* dsrc = NULL;
    if (src_mode == 0) {
        if (!host_src || nsrc < (size_t)ne) return -1;
        float* hp = host_reserve(&g_cb_hin, &g_cb_hin_cap, (size_t)ne);
        if (!hp) return -2;
        memcpy(hp, host_src, (size_t)ne * sizeof(float));
        float* dp = dev_reserve(&g_cb_dev, &g_cb_cap, (size_t)ne);
        if (!dp) return -2;
        if (cudaMemcpyAsync(dp, hp, (size_t)ne * sizeof(float), cudaMemcpyHostToDevice, 0) !=
            cudaSuccess) {
            cudaGetLastError();
            return -2;
        }
        dsrc = dp;
    } else if (src_mode == 1) {
        if (!g_gdn_dev_out) return -1;
        dsrc = g_gdn_dev_out;
    } else if (src_mode == 2) {
        if (!g_attn_dev_out) return -1;
        dsrc = g_attn_dev_out;
    } else {
        return -1;
    }
    if (!g_cb_wh) {
        if (cudaHostAlloc((void**)&g_cb_wh, 8 * sizeof(float), cudaHostAllocDefault) !=
            cudaSuccess) {
            cudaGetLastError();
            return -2;
        }
    }
    memcpy(g_cb_wh, w, (size_t)hcu * sizeof(float));
    float* wd = dev_reserve(&g_cb_wd, &g_cb_wd_cap, 8);
    if (!wd) return -2;
    if (cudaMemcpyAsync(wd, g_cb_wh, (size_t)hcu * sizeof(float), cudaMemcpyHostToDevice, 0) !=
        cudaSuccess) {
        cudaGetLastError();
        return -2;
    }
    int rc = qk_hc_combine_dev(res, dsrc, wd, ne, hcu);
    if (rc != 0) return rc;
    return 0;
}

static int gdn_state_load(float* dstate, const float* hstate, size_t sn) {
    int nz = 0;
    if (((uintptr_t)hstate & 7u) == 0) {
        const uint64_t* p = (const uint64_t*)hstate;
        const size_t n = sn >> 1;
        uint64_t acc = 0u;
        for (size_t i = 0; i < n; ++i) acc |= p[i];
        if (sn & 1u) {
            uint32_t lo = 0u;
            memcpy(&lo, hstate + (sn - 1), sizeof(float));
            acc |= (uint64_t)lo;
        }
        nz = acc != 0u;
    } else {
        for (size_t i = 0; i < sn; ++i) {
            if (hstate[i] != 0.0f) {
                nz = 1;
                break;
            }
        }
    }
    if (!nz) {
        if (cudaMemsetAsync(dstate, 0, sn * sizeof(float), 0) != cudaSuccess) {
            cudaGetLastError();
            return -2;
        }
        return 0;
    }
    if (cudaMemcpy(dstate, hstate, sn * sizeof(float), cudaMemcpyHostToDevice) != cudaSuccess) {
        cudaGetLastError();
        return -2;
    }
    return 0;
}

static int gdn_state_init(float* dstate, const float* hstate, size_t sn, int reset) {
    if (reset == 2) {
        if (cudaMemsetAsync(dstate, 0, sn * sizeof(float), 0) != cudaSuccess) {
            cudaGetLastError();
            return -2;
        }
        return 0;
    }
    return gdn_state_load(dstate, hstate, sn);
}

static int gdn_slot_prep(GdnSlot* sl, size_t sn, const float* state, int reset,
                         const float* hist, size_t ch, const float* conv_wt, const float* gamma) {
    const size_t d = 128u;
    if (sl->floats != sn) {
        if (sl->state) cudaFree(sl->state);
        sl->state = NULL;
        sl->floats = 0;
        sl->valid = 0;
        if (cudaMalloc((void**)&sl->state, sn * sizeof(float)) != cudaSuccess) {
            cudaGetLastError();
            return -2;
        }
        sl->floats = sn;
    }
    if (reset || !sl->valid) {
        if (gdn_state_init(sl->state, state, sn, reset) != 0) {
            sl->valid = 0;
            return -2;
        }
        sl->valid = 1;
    }
    if (sl->hist_floats != 3 * ch) {
        if (sl->hist) cudaFree(sl->hist);
        sl->hist = NULL;
        sl->hist_floats = 0;
        sl->hist_valid = 0;
        if (cudaMalloc((void**)&sl->hist, 3 * ch * sizeof(float)) != cudaSuccess) {
            cudaGetLastError();
            return -2;
        }
        sl->hist_floats = 3 * ch;
    }
    if (!sl->conv_wt || sl->conv_wt_floats != 4 * ch) {
        if (sl->conv_wt) cudaFree(sl->conv_wt);
        sl->conv_wt = NULL;
        sl->conv_wt_floats = 0;
        sl->conv_wt_host = NULL;
        if (cudaMalloc((void**)&sl->conv_wt, 4 * ch * sizeof(float)) != cudaSuccess) {
            cudaGetLastError();
            return -2;
        }
        sl->conv_wt_floats = 4 * ch;
    }
    if (sl->conv_wt_host != conv_wt) {
        if (cudaMemcpy(sl->conv_wt, conv_wt, 4 * ch * sizeof(float),
                       cudaMemcpyHostToDevice) != cudaSuccess) {
            cudaGetLastError();
            sl->conv_wt_host = NULL;
            return -2;
        }
        sl->conv_wt_host = conv_wt;
    }
    if (!sl->gamma || sl->gamma_floats != d) {
        if (sl->gamma) cudaFree(sl->gamma);
        sl->gamma = NULL;
        sl->gamma_floats = 0;
        sl->gamma_host = NULL;
        if (cudaMalloc((void**)&sl->gamma, d * sizeof(float)) != cudaSuccess) {
            cudaGetLastError();
            return -2;
        }
        sl->gamma_floats = d;
    }
    if (sl->gamma_host != gamma) {
        if (cudaMemcpy(sl->gamma, gamma, d * sizeof(float), cudaMemcpyHostToDevice) !=
            cudaSuccess) {
            cudaGetLastError();
            sl->gamma_host = NULL;
            return -2;
        }
        sl->gamma_host = gamma;
    }
    return 0;
}

static int gdn_slot_dtav(GdnSlot* sl, const float* dt, const float* av, int nvh) {
    if (nvh <= 0 || !dt || !av) return -1;
    if (sl->nvh_cached != nvh || !sl->dt_dev || !sl->av_dev) {
        if (sl->dt_dev) cudaFree(sl->dt_dev);
        if (sl->av_dev) cudaFree(sl->av_dev);
        sl->dt_dev = NULL;
        sl->av_dev = NULL;
        sl->nvh_cached = 0;
        sl->dt_host = NULL;
        sl->av_host = NULL;
        if (cudaMalloc((void**)&sl->dt_dev, (size_t)nvh * sizeof(float)) != cudaSuccess) {
            cudaGetLastError();
            return -2;
        }
        if (cudaMalloc((void**)&sl->av_dev, (size_t)nvh * sizeof(float)) != cudaSuccess) {
            cudaGetLastError();
            cudaFree(sl->dt_dev);
            sl->dt_dev = NULL;
            return -2;
        }
        sl->nvh_cached = nvh;
    }
    if (sl->dt_host != dt) {
        if (cudaMemcpy(sl->dt_dev, dt, (size_t)nvh * sizeof(float),
                       cudaMemcpyHostToDevice) != cudaSuccess) {
            cudaGetLastError();
            sl->dt_host = NULL;
            return -2;
        }
        sl->dt_host = dt;
    }
    if (sl->av_host != av) {
        if (cudaMemcpy(sl->av_dev, av, (size_t)nvh * sizeof(float),
                       cudaMemcpyHostToDevice) != cudaSuccess) {
            cudaGetLastError();
            sl->av_host = NULL;
            return -2;
        }
        sl->av_host = av;
    }
    return 0;
}

static int gdn_run_abort(GdnSlot* sl, float* state, size_t sn, float* hist, size_t ch, int rc) {
    cudaStreamSynchronize(0);
    if (sl->state && sn > 0) {
        if (state && cudaMemcpy(state, sl->state, sn * sizeof(float),
                                cudaMemcpyDeviceToHost) != cudaSuccess) {
            cudaGetLastError();
        }
        sl->valid = 0;
    }
    if (sl->hist && ch > 0) {
        if (hist && cudaMemcpy(hist, sl->hist, 3 * ch * sizeof(float),
                               cudaMemcpyDeviceToHost) != cudaSuccess) {
            cudaGetLastError();
        }
        sl->hist_valid = 0;
    }
    return rc;
}

int qk_h_gdn(int slot, const float* q, size_t nq, const float* k, size_t nk, const float* v,
             size_t nv, const float* g, size_t ng, const float* beta, size_t nb, float* state,
             size_t nstate, float* out, size_t nout, int d, int nkh, int nvh, int reset) {
    QP_TRACE("gdn");
    if (slot < 0 || slot >= QSHIM_GDN_SLOTS) return -1;
    if (!q || !k || !v || !g || !beta || !state || !out) return -1;
    if (d <= 0 || nkh <= 0 || nvh <= 0) return -1;
    const size_t qn = (size_t)nkh * (size_t)d;
    const size_t vn = (size_t)nvh * (size_t)d;
    const size_t sn = vn * (size_t)d;
    if (nq < qn || nk < qn || nv < vn || ng < (size_t)nvh || nb < (size_t)nvh) return -1;
    if (nstate < sn || nout < vn) return -1;

    GdnSlot* sl = &g_gdn[slot];
    if (sl->floats != sn) {
        if (sl->state) {
            cudaFree(sl->state);
            sl->state = NULL;
        }
        if (cudaMalloc((void**)&sl->state, sn * sizeof(float)) != cudaSuccess) {
            cudaGetLastError();
            sl->state = NULL;
            sl->floats = 0;
            sl->valid = 0;
            return -2;
        }
        sl->floats = sn;
        sl->valid = 0;
    }
    if (reset || !sl->valid) {
        if (gdn_state_init(sl->state, state, sn, reset) != 0) {
            sl->valid = 0;
            return -2;
        }
        sl->valid = 1;
    }

    const size_t total = 2 * qn + vn + 2 * (size_t)nvh + vn;
    float* dh = host_reserve(&g_gdn_host, &g_gdn_host_cap, total);
    if (!dh) return -2;
    float* dq = dh;
    float* dk = dq + qn;
    float* dv = dk + qn;
    float* dg = dv + vn;
    float* db = dg + nvh;
    float* dout = db + nvh;
    memcpy(dq, q, qn * sizeof(float));
    memcpy(dk, k, qn * sizeof(float));
    memcpy(dv, v, vn * sizeof(float));
    memcpy(dg, g, (size_t)nvh * sizeof(float));
    memcpy(db, beta, (size_t)nvh * sizeof(float));

    float* dd = dev_reserve(&g_gdn_dev, &g_gdn_dev_cap, total);
    if (!dd) return -2;
    float* ddq = dd;
    float* ddk = ddq + qn;
    float* ddv = ddk + qn;
    float* ddg = ddv + vn;
    float* ddb = ddg + nvh;
    float* ddout = ddb + nvh;
    if (cudaMemcpyAsync(dd, dh, total * sizeof(float), cudaMemcpyHostToDevice, 0) !=
        cudaSuccess) {
        cudaGetLastError();
        return -2;
    }
    int rc = qk_gdn_step(ddq, ddk, ddv, ddg, ddb, sl->state, ddout, d, nkh, nvh);
    if (rc != 0) {
        cudaStreamSynchronize(0);
        if (cudaMemcpy(state, sl->state, sn * sizeof(float), cudaMemcpyDeviceToHost) ==
            cudaSuccess) {
            sl->valid = 0;
        }
        return rc;
    }
    if (cudaMemcpyAsync(out, ddout, vn * sizeof(float), cudaMemcpyDeviceToHost, 0) !=
        cudaSuccess) {
        cudaGetLastError();
        return -2;
    }
    if (cudaStreamSynchronize(0) != cudaSuccess) {
        cudaGetLastError();
        return -2;
    }
    return 0;
}

int qk_h_gdn_batch(int slot, const float* q, size_t nq, const float* k, size_t nk,
                   const float* v, size_t nv, const float* g, size_t ng,
                   const float* beta, size_t nb, float* state, size_t nstate, float* out,
                   size_t nout, int nt, int d, int nkh, int nvh, int reset) {
    QP_TRACE("gdn_batch");
    if (slot < 0 || slot >= QSHIM_GDN_SLOTS) return -1;
    if (!q || !k || !v || !g || !beta || !state || !out) return -1;
    if (nt <= 0 || d != 128 || nkh <= 0 || nvh <= 0) return -1;
    const size_t qn = (size_t)nkh * (size_t)d;
    const size_t vn = (size_t)nvh * (size_t)d;
    const size_t gn = (size_t)nvh;
    const size_t sn = vn * (size_t)d;
    if (nq < (size_t)nt * qn || nk < (size_t)nt * qn || nv < (size_t)nt * vn) return -1;
    if (ng < (size_t)nt * gn || nb < (size_t)nt * gn) return -1;
    if (nstate < sn || nout < (size_t)nt * vn) return -1;
    GdnSlot* sl = &g_gdn[slot];
    if (sl->floats != sn) {
        if (sl->state) {
            cudaFree(sl->state);
            sl->state = NULL;
        }
        if (cudaMalloc((void**)&sl->state, sn * sizeof(float)) != cudaSuccess) {
            cudaGetLastError();
            sl->state = NULL;
            sl->floats = 0;
            sl->valid = 0;
            return -2;
        }
        sl->floats = sn;
        sl->valid = 0;
    }
    if (reset || !sl->valid) {
        if (gdn_state_init(sl->state, state, sn, reset) != 0) {
            sl->valid = 0;
            return -2;
        }
        sl->valid = 1;
    }
    const size_t in_floats = 2 * qn + vn + 2 * gn;
    const size_t tin = (size_t)nt * in_floats;
    const size_t tout = (size_t)nt * vn;
    float* dh = host_reserve(&g_gdn_host, &g_gdn_host_cap, tin);
    if (!dh) return -2;
    float* qph = dh;
    float* kph = qph + (size_t)nt * qn;
    float* vph = kph + (size_t)nt * qn;
    float* gph = vph + (size_t)nt * vn;
    float* bph = gph + (size_t)nt * gn;
    memcpy(qph, q, (size_t)nt * qn * sizeof(float));
    memcpy(kph, k, (size_t)nt * qn * sizeof(float));
    memcpy(vph, v, (size_t)nt * vn * sizeof(float));
    memcpy(gph, g, (size_t)nt * gn * sizeof(float));
    memcpy(bph, beta, (size_t)nt * gn * sizeof(float));
    float* dd = dev_reserve(&g_gdn_dev, &g_gdn_dev_cap, tin + tout);
    if (!dd) return -2;
    float* qpd = dd;
    float* kpd = qpd + (size_t)nt * qn;
    float* vpd = kpd + (size_t)nt * qn;
    float* gpd = vpd + (size_t)nt * vn;
    float* bpd = gpd + (size_t)nt * gn;
    float* opd = dd + tin;
    if (cudaMemcpyAsync(dd, dh, tin * sizeof(float), cudaMemcpyHostToDevice, 0) !=
        cudaSuccess) {
        cudaGetLastError();
        return -2;
    }
    int rc = qk_gdn_batch(qpd, kpd, vpd, gpd, bpd, sl->state, opd, nt, d, nkh, nvh);
    if (rc != 0) {
        cudaStreamSynchronize(0);
        if (cudaMemcpy(state, sl->state, sn * sizeof(float), cudaMemcpyDeviceToHost) ==
            cudaSuccess) {
            sl->valid = 0;
        }
        return rc;
    }
    float* oh = host_reserve(&g_gdn_out_host, &g_gdn_out_host_cap, tout);
    if (!oh) return -2;
    if (cudaMemcpyAsync(oh, opd, tout * sizeof(float), cudaMemcpyDeviceToHost, 0) !=
        cudaSuccess) {
        cudaGetLastError();
        return -2;
    }
    if (cudaStreamSynchronize(0) != cudaSuccess) {
        cudaGetLastError();
        return -2;
    }
    memcpy(out, oh, tout * sizeof(float));
    return 0;
}

static float* g_tail_work = NULL;
static size_t g_tail_work_cap = 0;
static float* g_tail_in = NULL;
static size_t g_tail_in_cap = 0;
static float* g_tail_gb = NULL;
static size_t g_tail_gb_cap = 0;
static float* g_tail_out = NULL;
static size_t g_tail_out_cap = 0;

static float* g_beta_x = NULL;
static size_t g_beta_x_cap = 0;
static float* g_beta_gbo = NULL;
static size_t g_beta_gbo_cap = 0;
static float* g_beta_act = NULL;
static size_t g_beta_act_cap = 0;
static float* g_beta_dx = NULL;
static size_t g_beta_dx_cap = 0;
static float* g_beta_dg = NULL;
static size_t g_beta_dg_cap = 0;
static float* g_beta_db = NULL;
static size_t g_beta_db_cap = 0;

typedef struct {
    int active;
    int slot;
    size_t off_act;
    size_t off_gb;
    size_t off_qkvz;
    size_t off_conv;
    size_t off_qn;
    size_t off_kn;
    size_t off_gdn;
    size_t off_out;
    size_t kd;
    size_t ch;
    size_t sn;
    int ty_ssm;
    uint64_t w_ssm;
    int k_ssm;
    int n_ssm;
    int n_k_heads;
    int n_v_heads;
} TailPend;

static TailPend g_tpend = {0, -1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0};

static size_t tail_align128(size_t n) {
    return (n + 127u) & ~(size_t)127u;
}

static size_t tail_act_floats(int nb) {
    return (size_t)nb * (sizeof(qk_act_block) / sizeof(float));
}

static int tail_dp4a_ok(int ty, uint64_t w, int k, int n) {
    if (k <= 0 || n <= 0 || (k & 255) != 0) return 0;
    const size_t nbk = (size_t)(k >> 8);
    if (nbk * sizeof(qk_act_block) > 32768u) return 0;
    if ((w & 15u) != 0) return 0;
    if (qk_row_bytes(ty, k) == 0) return 0;
    return ty == 8 || ty == 12 || ty == 13 || ty == 14 || ty == 23;
}

static int tail_env_fp32(void) {
    static int v = -1;
    if (v < 0) {
        const char* e = getenv("Q4B_GPU_FP32");
        v = (e != NULL && e[0] != '\0' && e[0] != '0') ? 1 : 0;
    }
    return v;
}

static int tail_abort(TailPend* tp, GdnSlot* sl, float* state, float* hist, int rc) {
    cudaStreamSynchronize(0);
    if (sl->state && tp->sn > 0) {
        if (state && cudaMemcpy(state, sl->state, tp->sn * sizeof(float),
                                cudaMemcpyDeviceToHost) != cudaSuccess) {
            cudaGetLastError();
        }
        sl->valid = 0;
    }
    if (sl->hist && tp->ch > 0) {
        if (hist && cudaMemcpy(hist, sl->hist, 3 * tp->ch * sizeof(float),
                               cudaMemcpyDeviceToHost) != cudaSuccess) {
            cudaGetLastError();
        }
        sl->hist_valid = 0;
    }
    tp->active = 0;
    return rc;
}

int qk_h_gdn_tail_prep(int slot, int ty_qkv, uint64_t w_qkv, int k_qkv, int n_qkv,
                       const float* cur, size_t ncur, int ty_ssm, uint64_t w_ssm, int k_ssm,
                       int n_ssm, const float* conv_wt, size_t nwt, const float* gamma,
                       size_t ngam, const float* state, size_t nstate, const float* hist,
                       size_t nhist, int n_k_heads, int n_v_heads, float eps, int reset) {
    QP_TRACE("gdn_tail_prep");
    if (slot < 0 || slot >= QSHIM_GDN_SLOTS) return -1;
    if (!cur || !conv_wt || !gamma || !state || !hist) return -1;
    if (n_k_heads <= 0 || n_v_heads <= 0 || (n_v_heads & 1) != 0) return -1;
    if (n_ssm <= 0) return -1;
    if (tail_env_fp32()) return -1;
    if (!tail_dp4a_ok(ty_qkv, w_qkv, k_qkv, n_qkv)) return -1;
    if (!tail_dp4a_ok(ty_ssm, w_ssm, k_ssm, n_ssm)) return -1;
    const int d = 128;
    const size_t kd = (size_t)n_k_heads * (size_t)d;
    const size_t vd = (size_t)n_v_heads * (size_t)d;
    const size_t ch = 2 * kd + vd;
    if ((size_t)n_qkv != 2 * kd + 2 * vd) return -1;
    if ((size_t)k_ssm != vd) return -1;
    if (ncur < (size_t)k_qkv || nwt < 4 * ch || ngam < (size_t)d) return -1;
    if (nhist < 3 * ch || nstate < vd * (size_t)d) return -1;

    GdnSlot* sl = &g_gdn[slot];
    const size_t sn = vd * (size_t)d;
    if (gdn_slot_prep(sl, sn, state, reset, hist, ch, conv_wt, gamma) != 0) return -2;

    const int nbq = k_qkv >> 8;
    const int nbs = k_ssm >> 8;
    const size_t act_f = tail_act_floats(nbq > nbs ? nbq : nbs);
    float* hp = host_reserve(&g_tail_in, &g_tail_in_cap, tail_act_floats(nbq));
    if (!hp) return -2;
    qk_pack_act_q8(cur, k_qkv, hp);

    size_t a = act_f;
    const size_t off_act = 0;
    const size_t off_gb = tail_align128(a);
    a = off_gb + 2 * (size_t)n_v_heads;
    const size_t off_qkvz = tail_align128(a);
    a = off_qkvz + (size_t)n_qkv;
    const size_t off_conv = tail_align128(a);
    a = off_conv + ch;
    const size_t off_qn = tail_align128(a);
    a = off_qn + kd;
    const size_t off_kn = tail_align128(a);
    a = off_kn + kd;
    const size_t off_gdn = tail_align128(a);
    a = off_gdn + vd;
    const size_t off_out = tail_align128(a);
    a = off_out + (size_t)n_ssm;
    const size_t total = tail_align128(a);
    float* wb = dev_reserve(&g_tail_work, &g_tail_work_cap, total);
    if (!wb) return -2;
    float* d_act = wb + off_act;
    float* d_qkvz = wb + off_qkvz;
    float* d_conv = wb + off_conv;
    float* d_qn = wb + off_qn;
    float* d_kn = wb + off_kn;

    if (!sl->hist_valid || reset) {
        if (cudaMemcpyAsync(sl->hist, hist, 3 * ch * sizeof(float), cudaMemcpyHostToDevice,
                            0) != cudaSuccess) {
            cudaGetLastError();
            return -2;
        }
    }
    if (cudaMemcpyAsync(d_act, hp, tail_act_floats(nbq) * sizeof(float),
                        cudaMemcpyHostToDevice, 0) != cudaSuccess) {
        cudaGetLastError();
        cudaStreamSynchronize(0);
        sl->hist_valid = 0;
        return -2;
    }
    int rc = qk_gemv_q8(ty_qkv, w_qkv, k_qkv, n_qkv, d_act,
                        tail_act_floats(nbq) * sizeof(float), d_qkvz, (size_t)n_qkv);
    if (rc == 0) {
        rc = qk_gdn_prep(d_qkvz, sl->hist, sl->conv_wt, d_conv, d_qn, d_kn, n_k_heads,
                         n_v_heads, eps);
    }
    if (rc != 0) {
        cudaStreamSynchronize(0);
        sl->hist_valid = 0;
        g_tpend.active = 0;
        return rc;
    }
    sl->hist_valid = 1;
    g_tpend.active = 1;
    g_tpend.slot = slot;
    g_tpend.off_act = off_act;
    g_tpend.off_gb = off_gb;
    g_tpend.off_qkvz = off_qkvz;
    g_tpend.off_conv = off_conv;
    g_tpend.off_qn = off_qn;
    g_tpend.off_kn = off_kn;
    g_tpend.off_gdn = off_gdn;
    g_tpend.off_out = off_out;
    g_tpend.kd = kd;
    g_tpend.ch = ch;
    g_tpend.sn = sn;
    g_tpend.ty_ssm = ty_ssm;
    g_tpend.w_ssm = w_ssm;
    g_tpend.k_ssm = k_ssm;
    g_tpend.n_ssm = n_ssm;
    g_tpend.n_k_heads = n_k_heads;
    g_tpend.n_v_heads = n_v_heads;
    return 0;
}

int qk_h_gdn_tail_finish(int slot, const float* g, size_t ng, const float* beta, size_t nb,
                         float* state, size_t nstate, float* hist, size_t nhist, float* out,
                         size_t nout, int n_v_heads, float eps) {
    QP_TRACE("gdn_tail_finish");
    TailPend* tp = &g_tpend;
    if (!tp->active || tp->slot != slot) return -1;
    GdnSlot* sl = &g_gdn[slot];
    if (!g || !beta || !out || n_v_heads != tp->n_v_heads || ng < (size_t)n_v_heads ||
        nb < (size_t)n_v_heads || nout < (size_t)tp->n_ssm) {
        return tail_abort(tp, sl, state, hist, -1);
    }
    if ((state && nstate < tp->sn) || (hist && nhist < 3 * tp->ch)) {
        return tail_abort(tp, sl, state, hist, -1);
    }
    float* wb = g_tail_work;
    if (!wb) return tail_abort(tp, sl, state, hist, -2);
    float* d_act = wb + tp->off_act;
    float* d_gb = wb + tp->off_gb;
    float* d_qkvz = wb + tp->off_qkvz;
    float* d_conv = wb + tp->off_conv;
    float* d_qn = wb + tp->off_qn;
    float* d_kn = wb + tp->off_kn;
    float* d_gdn = wb + tp->off_gdn;
    float* d_out = wb + tp->off_out;
    float* ho = host_reserve(&g_tail_out, &g_tail_out_cap, (size_t)tp->n_ssm);
    float* hgb = host_reserve(&g_tail_gb, &g_tail_gb_cap, 2 * (size_t)n_v_heads);
    if (!ho || !hgb) return tail_abort(tp, sl, state, hist, -2);
    memcpy(hgb, g, (size_t)n_v_heads * sizeof(float));
    memcpy(hgb + n_v_heads, beta, (size_t)n_v_heads * sizeof(float));
    if (cudaMemcpyAsync(d_gb, hgb, 2 * (size_t)n_v_heads * sizeof(float), cudaMemcpyHostToDevice,
                        0) != cudaSuccess) {
        cudaGetLastError();
        return tail_abort(tp, sl, state, hist, -2);
    }
    int rc = qk_gdn_step_gate(d_qn, d_kn, d_conv + 2 * tp->kd, d_gb, d_gb + n_v_heads, sl->state,
                              d_act, sl->gamma, d_qkvz + tp->ch, tp->n_k_heads, n_v_heads, eps);
    (void)d_gdn;
    if (rc == 0) {
        rc = qk_gemv_q8(tp->ty_ssm, tp->w_ssm, tp->k_ssm, tp->n_ssm, d_act,
                        tail_act_floats(tp->k_ssm >> 8) * sizeof(float), d_out, (size_t)tp->n_ssm);
    }
    if (rc != 0) return tail_abort(tp, sl, state, hist, rc);
    if (cudaMemcpyAsync(ho, d_out, (size_t)tp->n_ssm * sizeof(float), cudaMemcpyDeviceToHost,
                        0) != cudaSuccess) {
        cudaGetLastError();
        return tail_abort(tp, sl, state, hist, -2);
    }
    if (cudaStreamSynchronize(0) != cudaSuccess) {
        cudaGetLastError();
        return tail_abort(tp, sl, state, hist, -2);
    }
    memcpy(out, ho, (size_t)tp->n_ssm * sizeof(float));
    sl->hist_valid = 1;
    tp->active = 0;
    return 0;
}

int qk_h_gdn_tail_finish_d(int slot, const float* g, size_t ng, const float* beta, size_t nb,
                            int n_v_heads, float eps) {
    QP_TRACE("gdn_tail_finish_d");
    TailPend* tp = &g_tpend;
    if (!tp->active || tp->slot != slot) return -1;
    GdnSlot* sl = &g_gdn[slot];
    if (!g || !beta || n_v_heads != tp->n_v_heads || ng < (size_t)n_v_heads ||
        nb < (size_t)n_v_heads) {
        return tail_abort(tp, sl, NULL, NULL, -1);
    }
    float* wb = g_tail_work;
    if (!wb) return tail_abort(tp, sl, NULL, NULL, -2);
    float* d_act = wb + tp->off_act;
    float* d_gb = wb + tp->off_gb;
    float* d_qkvz = wb + tp->off_qkvz;
    float* d_conv = wb + tp->off_conv;
    float* d_qn = wb + tp->off_qn;
    float* d_kn = wb + tp->off_kn;
    float* d_gdn = wb + tp->off_gdn;
    float* d_out = wb + tp->off_out;
    float* hgb = host_reserve(&g_tail_gb, &g_tail_gb_cap, 2 * (size_t)n_v_heads);
    if (!hgb) return tail_abort(tp, sl, NULL, NULL, -2);
    memcpy(hgb, g, (size_t)n_v_heads * sizeof(float));
    memcpy(hgb + n_v_heads, beta, (size_t)n_v_heads * sizeof(float));
    if (cudaMemcpyAsync(d_gb, hgb, 2 * (size_t)n_v_heads * sizeof(float), cudaMemcpyHostToDevice,
                        0) != cudaSuccess) {
        cudaGetLastError();
        return tail_abort(tp, sl, NULL, NULL, -2);
    }
    int rc = qk_gdn_step_gate_pack(d_qn, d_kn, d_conv + 2 * tp->kd, d_gb, d_gb + n_v_heads,
                                   sl->state, sl->gamma, d_qkvz + tp->ch, d_act, 128,
                                   tp->n_k_heads, n_v_heads, eps);
    if (rc != 0) {
        rc = qk_gdn_step(d_qn, d_kn, d_conv + 2 * tp->kd, d_gb, d_gb + n_v_heads, sl->state,
                         d_gdn, 128, tp->n_k_heads, n_v_heads);
        if (rc == 0)
            rc = qk_gdn_gate_pack(d_gdn, sl->gamma, d_qkvz + tp->ch, d_act, n_v_heads, eps);
    }
    if (rc == 0) {
        rc = qk_gemv_q8(tp->ty_ssm, tp->w_ssm, tp->k_ssm, tp->n_ssm, d_act,
                        tail_act_floats(tp->k_ssm >> 8) * sizeof(float), d_out, (size_t)tp->n_ssm);
    }
    if (rc != 0) return tail_abort(tp, sl, NULL, NULL, rc);
    g_gdn_dev_out = d_out;
    sl->hist_valid = 1;
    tp->active = 0;
    return 0;
}

int qk_h_gdn_tail_run(int slot, int ty_qkv, uint64_t w_qkv, int k_qkv, int n_qkv,
                      const float* cur, size_t ncur, int ty_beta, uint64_t w_beta, int k_beta,
                      int n_beta, const float* dt, size_t ndt, const float* av, size_t nav,
                      int ty_ssm, uint64_t w_ssm, int k_ssm, int n_ssm, const float* conv_wt,
                      size_t nwt, const float* gamma, size_t ngam, float* state, size_t nstate,
                      float* hist, size_t nhist, int n_k_heads, int n_v_heads, float eps, int reset,
                      float* out, size_t nout) {
    if (slot < 0 || slot >= QSHIM_GDN_SLOTS) return -1;
    if (!cur || !conv_wt || !gamma || !state || !hist || !out || !dt || !av) return -1;
    if (w_beta == 0 || n_k_heads <= 0 || n_v_heads <= 0 || (n_v_heads & 1) != 0) return -1;
    if (n_ssm <= 0 || k_beta <= 0 || (k_beta & 255) != 0) return -1;
    if (ty_beta != 8) return -1;
    if (n_beta != 2 * n_v_heads || k_beta != k_qkv) return -1;
    if (ndt < (size_t)n_v_heads || nav < (size_t)n_v_heads) return -1;
    if (tail_env_fp32()) return -1;
    if (!tail_dp4a_ok(ty_qkv, w_qkv, k_qkv, n_qkv)) return -1;
    if (!tail_dp4a_ok(ty_ssm, w_ssm, k_ssm, n_ssm)) return -1;
    const int d = 128;
    const size_t kd = (size_t)n_k_heads * (size_t)d;
    const size_t vd = (size_t)n_v_heads * (size_t)d;
    const size_t ch = 2 * kd + vd;
    if ((size_t)n_qkv != 2 * kd + 2 * vd) return -1;
    if ((size_t)k_ssm != vd) return -1;
    if (ncur < (size_t)k_qkv || nwt < 4 * ch || ngam < (size_t)d) return -1;
    if (nhist < 3 * ch || nstate < vd * (size_t)d) return -1;
    if (nout < (size_t)n_ssm) return -1;
    if (2 * n_v_heads != 2 * n_k_heads + n_v_heads) return -1;

    GdnSlot* sl = &g_gdn[slot];
    const size_t sn = vd * (size_t)d;
    if (gdn_slot_prep(sl, sn, state, reset, hist, ch, conv_wt, gamma) != 0) return -2;
    if (gdn_slot_dtav(sl, dt, av, n_v_heads) != 0) return -2;

    const int nbq = k_qkv >> 8;
    const int nbs = k_ssm >> 8;
    int nba = nbq > nbs ? nbq : nbs;
    if (n_v_heads / 2 > nba) nba = n_v_heads / 2;
    const size_t act_f = tail_act_floats(nba);
    float* hp = host_reserve(&g_tail_in, &g_tail_in_cap, act_f);
    if (!hp) return -2;
    qk_pack_act_q8(cur, k_qkv, hp);

    size_t a = act_f;
    const size_t off_act = 0;
    const size_t off_qkvz = tail_align128(a);
    a = off_qkvz + (size_t)n_qkv;
    const size_t off_conv = tail_align128(a);
    a = off_conv + ch;
    const size_t off_qn = tail_align128(a);
    a = off_qn + kd;
    const size_t off_kn = tail_align128(a);
    a = off_kn + kd;
    const size_t off_g = tail_align128(a);
    a = off_g + (size_t)n_v_heads;
    const size_t off_beta = tail_align128(a);
    a = off_beta + (size_t)n_v_heads;
    const size_t off_out = tail_align128(a);
    a = off_out + (size_t)n_ssm;
    const size_t total = tail_align128(a);
    float* wb = dev_reserve(&g_tail_work, &g_tail_work_cap, total);
    if (!wb) return -2;
    float* d_act = wb + off_act;
    float* d_qkvz = wb + off_qkvz;
    float* d_conv = wb + off_conv;
    float* d_qn = wb + off_qn;
    float* d_kn = wb + off_kn;
    float* d_g = wb + off_g;
    float* d_beta = wb + off_beta;
    float* d_out = wb + off_out;

    const size_t act_bytes = tail_act_floats(nbq) * sizeof(float);
    if (cudaMemcpyAsync(d_act, hp, act_bytes, cudaMemcpyHostToDevice, 0) != cudaSuccess) {
        cudaGetLastError();
        return -2;
    }
    if (!sl->hist_valid || reset) {
        if (cudaMemcpyAsync(sl->hist, hist, 3 * ch * sizeof(float), cudaMemcpyHostToDevice, 0) !=
            cudaSuccess) {
            cudaGetLastError();
            cudaStreamSynchronize(0);
            return -2;
        }
    }
    int rc = qk_gemv_q8(ty_qkv, w_qkv, k_qkv, n_qkv, d_act, act_bytes, d_qkvz, (size_t)n_qkv);
    if (rc == 0) {
        rc = qk_gdn_prep_beta(d_qkvz, sl->hist, sl->conv_wt, d_conv, d_qn, d_kn, n_k_heads,
                              n_v_heads, eps, (const void*)d_act, w_beta, k_beta >> 8, sl->dt_dev,
                              sl->av_dev, d_g, d_beta);
    }
    if (rc == 0) {
        rc = qk_gdn_step_gate(d_qn, d_kn, d_conv + 2 * kd, d_g, d_beta, sl->state, d_act, sl->gamma,
                              d_qkvz + ch, n_k_heads, n_v_heads, eps);
    }
    if (rc == 0) {
        rc = qk_gemv_q8(ty_ssm, w_ssm, k_ssm, n_ssm, d_act,
                        tail_act_floats(nbs) * sizeof(float), d_out, (size_t)n_ssm);
    }
    if (rc != 0) return gdn_run_abort(sl, state, sn, hist, ch, rc);
    float* ho = host_reserve(&g_tail_out, &g_tail_out_cap, (size_t)n_ssm);
    if (!ho) return gdn_run_abort(sl, state, sn, hist, ch, -2);
    if (cudaMemcpyAsync(ho, d_out, (size_t)n_ssm * sizeof(float), cudaMemcpyDeviceToHost, 0) !=
        cudaSuccess) {
        cudaGetLastError();
        return gdn_run_abort(sl, state, sn, hist, ch, -2);
    }
    if (cudaStreamSynchronize(0) != cudaSuccess) {
        cudaGetLastError();
        return gdn_run_abort(sl, state, sn, hist, ch, -2);
    }
    memcpy(out, ho, (size_t)n_ssm * sizeof(float));
    sl->hist_valid = 1;
    sl->valid = 1;
    return 0;
}

int qk_h_gdn_hist_export(int slot, const float* hist, size_t nhist) {
    QP_TRACE("gdn_export");
    if (slot < 0 || slot >= QSHIM_GDN_SLOTS) return -1;
    if (!hist) return -1;
    GdnSlot* sl = &g_gdn[slot];
    if (!sl->hist || sl->hist_floats == 0 || !sl->hist_valid) return 0;
    if (nhist < sl->hist_floats) return -1;
    if (cudaMemcpy((void*)hist, sl->hist, sl->hist_floats * sizeof(float),
                   cudaMemcpyDeviceToHost) != cudaSuccess) {
        cudaGetLastError();
        return -2;
    }
    sl->hist_valid = 0;
    return 1;
}

int qk_h_gdn_hist_dirty(int slot) {
    QP_TRACE("gdn_dirty");
    if (slot < 0 || slot >= QSHIM_GDN_SLOTS) return -1;
    g_gdn[slot].hist_valid = 0;
    return 0;
}

int qk_h_gdn_beta_batch(int slot, int ty_beta, uint64_t w_beta, int k_beta, int n_beta,
                        const float* dt, size_t ndt, const float* av, size_t nav, const float* x,
                        size_t nx, int nt, float* g_out, size_t ng, float* b_out, size_t nb) {
    if (slot < 0 || slot >= QSHIM_GDN_SLOTS) return -1;
    if (w_beta == 0 || !dt || !av || !x || !g_out || !b_out) return -1;
    if (k_beta <= 0 || (k_beta & 255) != 0 || n_beta <= 0 || (n_beta & 1) != 0 || nt <= 0) return -1;
    if (ty_beta != 8) return -1;
    const int nvh = n_beta / 2;
    if (ndt < (size_t)nvh || nav < (size_t)nvh) return -1;
    const size_t xy = (size_t)k_beta * (size_t)nt;
    const size_t on = (size_t)nvh * (size_t)nt;
    if (nx < xy || ng < on || nb < on) return -1;
    GdnSlot* sl = &g_gdn[slot];
    if (gdn_slot_dtav(sl, dt, av, nvh) != 0) return -2;
    float* hx = host_reserve(&g_beta_x, &g_beta_x_cap, xy);
    if (!hx) return -2;
    memcpy(hx, x, xy * sizeof(float));
    float* hg = host_reserve(&g_beta_gbo, &g_beta_gbo_cap, 2 * on);
    if (!hg) return -2;
    const int nblk = k_beta >> 8;
    float* dx = dev_reserve(&g_beta_dx, &g_beta_dx_cap, xy);
    float* dact = dev_reserve(&g_beta_act, &g_beta_act_cap, (size_t)nt * (size_t)nblk * 69u);
    float* dgo = dev_reserve(&g_beta_dg, &g_beta_dg_cap, on);
    float* dbo = dev_reserve(&g_beta_db, &g_beta_db_cap, on);
    if (!dx || !dact || !dgo || !dbo) return -2;
    if (cudaMemcpyAsync(dx, hx, xy * sizeof(float), cudaMemcpyHostToDevice, 0) != cudaSuccess) {
        cudaGetLastError();
        return -2;
    }
    int rc = qk_gdn_pack_act_many(dx, (void*)dact, k_beta, nt);
    if (rc == 0) {
        rc = qk_gdn_beta_batch((const void*)dact, w_beta, nblk, nvh, nt, sl->dt_dev, sl->av_dev,
                               dgo, dbo);
    }
    if (rc != 0) {
        cudaStreamSynchronize(0);
        return rc;
    }
    const size_t ob = on * sizeof(float);
    if (cudaMemcpyAsync(hg, dgo, ob, cudaMemcpyDeviceToHost, 0) != cudaSuccess) {
        cudaGetLastError();
        return -2;
    }
    if (cudaMemcpyAsync(hg + on, dbo, ob, cudaMemcpyDeviceToHost, 0) != cudaSuccess) {
        cudaGetLastError();
        return -2;
    }
    if (cudaStreamSynchronize(0) != cudaSuccess) {
        cudaGetLastError();
        return -2;
    }
    memcpy(g_out, hg, ob);
    memcpy(b_out, hg + on, ob);
    return 0;
}

void qk_h_gdn_reset_all(void) {
    g_tpend.active = 0;
    for (int i = 0; i < QSHIM_GDN_SLOTS; ++i) {
        if (g_gdn[i].state) cudaFree(g_gdn[i].state);
        g_gdn[i].state = NULL;
        g_gdn[i].floats = 0;
        g_gdn[i].valid = 0;
        if (g_gdn[i].hist) cudaFree(g_gdn[i].hist);
        g_gdn[i].hist = NULL;
        g_gdn[i].hist_floats = 0;
        g_gdn[i].hist_valid = 0;
        if (g_gdn[i].dt_dev) cudaFree(g_gdn[i].dt_dev);
        g_gdn[i].dt_dev = NULL;
        if (g_gdn[i].av_dev) cudaFree(g_gdn[i].av_dev);
        g_gdn[i].av_dev = NULL;
        g_gdn[i].nvh_cached = 0;
        g_gdn[i].dt_host = NULL;
        g_gdn[i].av_host = NULL;
        if (g_gdn[i].conv_wt) cudaFree(g_gdn[i].conv_wt);
        g_gdn[i].conv_wt = NULL;
        g_gdn[i].conv_wt_floats = 0;
        g_gdn[i].conv_wt_host = NULL;
        if (g_gdn[i].gamma) cudaFree(g_gdn[i].gamma);
        g_gdn[i].gamma = NULL;
        g_gdn[i].gamma_floats = 0;
        g_gdn[i].gamma_host = NULL;
        if (g_gdn_snap[i].buf) cudaFree(g_gdn_snap[i].buf);
        g_gdn_snap[i].buf = NULL;
        g_gdn_snap[i].floats = 0;
        g_gdn_snap[i].valid = 0;
    }
    g_gdn_dev_out = NULL;
    g_attn_dev_out = NULL;
}

int qk_h_gdn_snapshot_all(void) {
    int any = 0;
    for (int i = 0; i < QSHIM_GDN_SLOTS; ++i) {
        GdnSlot* sl = &g_gdn[i];
        GdnSnap* sn = &g_gdn_snap[i];
        if (sl->valid && sl->state && sl->floats > 0) {
            if (sn->floats != sl->floats) {
                if (sn->buf) cudaFree(sn->buf);
                sn->buf = NULL;
                sn->floats = sl->floats;
                if (cudaMalloc((void**)&sn->buf, sn->floats * sizeof(float)) != cudaSuccess) {
                    cudaGetLastError();
                    sn->buf = NULL;
                    sn->floats = 0;
                    sn->valid = 0;
                    return -2;
                }
            }
            if (cudaMemcpy(sn->buf, sl->state, sl->floats * sizeof(float),
                           cudaMemcpyDeviceToDevice) != cudaSuccess) {
                cudaGetLastError();
                sn->valid = 0;
                return -2;
            }
            sn->valid = 1;
            any = 1;
        } else {
            sn->valid = 0;
        }
    }
    return any;
}

int qk_h_gdn_restore_all(void) {
    for (int i = 0; i < QSHIM_GDN_SLOTS; ++i) {
        GdnSlot* sl = &g_gdn[i];
        GdnSnap* sn = &g_gdn_snap[i];
        sl->hist_valid = 0;
        if (!sn->valid || !sn->buf || sn->floats == 0) {
            sl->valid = 0;
            continue;
        }
        if (!sl->state || sl->floats != sn->floats) {
            if (sl->state) cudaFree(sl->state);
            sl->state = NULL;
            sl->floats = sn->floats;
            if (cudaMalloc((void**)&sl->state, sl->floats * sizeof(float)) != cudaSuccess) {
                cudaGetLastError();
                sl->state = NULL;
                sl->floats = 0;
                sl->valid = 0;
                return -2;
            }
        }
        if (cudaMemcpy(sl->state, sn->buf, sn->floats * sizeof(float),
                       cudaMemcpyDeviceToDevice) != cudaSuccess) {
            cudaGetLastError();
            sl->valid = 0;
            return -2;
        }
        sl->valid = 1;
    }
    return 0;
}

int qk_h_gdn_export(int slot, float* out, size_t nout) {
    if (slot < 0 || slot >= QSHIM_GDN_SLOTS) return -1;
    if (!out) return -1;
    GdnSlot* sl = &g_gdn[slot];
    if (!sl->valid || !sl->state || sl->floats == 0) return 0;
    if (nout < sl->floats) return -1;
    if (cudaMemcpy(out, sl->state, sl->floats * sizeof(float), cudaMemcpyDeviceToHost) !=
        cudaSuccess) {
        cudaGetLastError();
        return -2;
    }
    return 1;
}

typedef struct {
    float* kv;
    size_t cap_tokens;
    size_t uploaded;
    size_t span;
    int8_t* qkv;
    float* qscale;
    size_t qspan;
} AttnSlot;

static AttnSlot g_attn[QSHIM_ATTN_SLOTS];

static int g_attn_q8 = -1;

void qk_attn_set_q8(int on) { g_attn_q8 = on ? 1 : 0; }

static int attn_q8_on(void) {
    if (g_attn_q8 >= 0) return g_attn_q8;
    static int v = -1;
    if (v < 0) {
        const char* e = getenv("Q4B_ATTN_Q8");
        v = (e && e[0] == '0') ? 0 : 1;
    }
    return v;
}

static int attn_slot_q8_ensure(AttnSlot* sl, size_t span) {
    if (sl->qkv && sl->qscale && sl->qspan == span) return 0;
    if (sl->qkv) cudaFree(sl->qkv);
    if (sl->qscale) cudaFree(sl->qscale);
    sl->qkv = NULL;
    sl->qscale = NULL;
    sl->qspan = span;
    if (!attn_q8_on() || (span & 31) != 0 || sl->cap_tokens == 0) return 0;
    int8_t* q = NULL;
    float* sc = NULL;
    if (cudaMalloc((void**)&q, sl->cap_tokens * span) == cudaSuccess &&
        cudaMalloc((void**)&sc, sl->cap_tokens * (span >> 5) * sizeof(float)) == cudaSuccess) {
        sl->qkv = q;
        sl->qscale = sc;
        return 0;
    }
    cudaGetLastError();
    if (q) cudaFree(q);
    if (sc) cudaFree(sc);
    return 0;
}

static int attn_slot_grow(AttnSlot* sl, size_t ncap, size_t span) {
    float* np = NULL;
    if (cudaMalloc((void**)&np, ncap * span * sizeof(float)) != cudaSuccess) {
        cudaGetLastError();
        return -2;
    }
    if (sl->kv) cudaFree(sl->kv);
    sl->kv = np;
    sl->cap_tokens = ncap;
    sl->uploaded = 0;
    if (sl->qkv) cudaFree(sl->qkv);
    if (sl->qscale) cudaFree(sl->qscale);
    sl->qkv = NULL;
    sl->qscale = NULL;
    sl->qspan = 0;
    return attn_slot_q8_ensure(sl, span);
}

static int attn_q8_quant(AttnSlot* sl, size_t cell0, size_t n_cells, size_t span) {
    if (!sl->qkv || !sl->qscale || n_cells == 0 || (span & 31) != 0) return 0;
    return qk_kv_quant8(sl->kv + cell0 * span, sl->qkv + cell0 * span,
                        sl->qscale + cell0 * (span >> 5), (int)n_cells, (int)span);
}
static float* g_attn_q = NULL;
static size_t g_attn_q_cap = 0;
static float* g_attn_scores = NULL;
static size_t g_attn_scores_cap = 0;
static float* g_attn_out = NULL;
static size_t g_attn_out_cap = 0;
static float* g_attn_batch_q = NULL;
static size_t g_attn_batch_q_cap = 0;
static float* g_attn_batch_out = NULL;
static size_t g_attn_batch_out_cap = 0;
static uint8_t* g_attn_batch_mask = NULL;
static size_t g_attn_batch_mask_cap = 0;
static int* g_attn_batch_cells = NULL;
static size_t g_attn_batch_cells_cap = 0;
static int* g_attn_batch_counts = NULL;
static size_t g_attn_batch_counts_cap = 0;
static uint8_t* g_attn_mask_dev = NULL;
static size_t g_attn_mask_dev_cap = 0;
static float* g_rms_dx = NULL, *g_rms_dw = NULL, *g_rms_dy = NULL;
static size_t g_rms_cx = 0, g_rms_cw = 0, g_rms_cy = 0;
static float* g_l2_dx = NULL, *g_l2_dy = NULL;
static size_t g_l2_cx = 0, g_l2_cy = 0;
static float* g_rope_dx = NULL, *g_rope_dc = NULL, *g_rope_ds = NULL, *g_rope_dy = NULL;
static size_t g_rope_cx = 0, g_rope_cc = 0, g_rope_cs = 0, g_rope_cy = 0;

int qk_h_attn(int slot, const float* q, size_t nq, const float* kv, size_t nkv, int n_kv,
              const uint8_t* allowed, size_t nallowed, int n_head, int n_head_kv, int head_dim,
              float kq_scale, size_t kv_token_stride, size_t k_base, size_t v_base, float* out,
              size_t nout, int reset) {
    QP_TRACE("attn");
    if (slot < 0 || slot >= QSHIM_ATTN_SLOTS) return -1;
    if (!q || !kv || !allowed || !out) return -1;
    if (n_kv <= 0 || n_head <= 0 || n_head_kv <= 0 || n_head % n_head_kv != 0 || head_dim <= 0)
        return -1;
    if (nq < (size_t)n_head * head_dim || nout < (size_t)n_head * head_dim ||
        nallowed < (size_t)n_kv)
        return -1;
    const size_t klen = (size_t)n_head_kv * head_dim;
    if (v_base < k_base) return -1;
    const size_t span = (v_base - k_base) + klen;
    if (k_base + span > kv_token_stride) return -1;
    if (nkv < (size_t)(n_kv - 1) * kv_token_stride + k_base + span) return -1;

    AttnSlot* sl = &g_attn[slot];
    if (reset || sl->span != span || (size_t)n_kv <= sl->uploaded) sl->uploaded = 0;
    sl->span = span;
    if ((size_t)n_kv > sl->cap_tokens) {
        size_t ncap = (size_t)n_kv;
        if (ncap < sl->cap_tokens * 2) ncap = sl->cap_tokens * 2;
        if (ncap < 64) ncap = 64;
        int grc = attn_slot_grow(sl, ncap, span);
        if (grc != 0) return grc;
    }
    const size_t nup = (size_t)n_kv - sl->uploaded;
    if (nup > 0) {
        if (cudaMemcpy2D(sl->kv + sl->uploaded * span, span * sizeof(float),
                         kv + sl->uploaded * kv_token_stride + k_base, kv_token_stride * sizeof(float),
                         span * sizeof(float), nup, cudaMemcpyHostToDevice) != cudaSuccess) {
            cudaGetLastError();
            return -2;
        }
        sl->uploaded = (size_t)n_kv;
    }

    if ((size_t)n_kv > g_attn_mask_dev_cap) {
        size_t ncap = (size_t)n_kv < 4096 ? 4096 : (size_t)n_kv;
        uint8_t* np = NULL;
        if (cudaMalloc((void**)&np, ncap) != cudaSuccess) {
            cudaGetLastError();
            return -2;
        }
        if (g_attn_mask_dev) cudaFree(g_attn_mask_dev);
        g_attn_mask_dev = np;
        g_attn_mask_dev_cap = ncap;
    }
    if (cudaMemcpy(g_attn_mask_dev, allowed, (size_t)n_kv, cudaMemcpyHostToDevice) !=
        cudaSuccess) {
        cudaGetLastError();
        return -2;
    }

    float* dq = dev_reserve(&g_attn_q, &g_attn_q_cap, (size_t)n_head * head_dim);
    float* ds = dev_reserve(&g_attn_scores, &g_attn_scores_cap, (size_t)n_head * (size_t)n_kv);
    float* dout = dev_reserve(&g_attn_out, &g_attn_out_cap, (size_t)n_head * head_dim);
    if (!dq || !ds || !dout) return -2;
    if (cudaMemcpy(dq, q, (size_t)n_head * head_dim * sizeof(float), cudaMemcpyHostToDevice) !=
        cudaSuccess) {
        cudaGetLastError();
        return -2;
    }
    int rc = qk_attn_token(dq, sl->kv, n_kv, g_attn_mask_dev, n_head, n_head_kv, head_dim, kq_scale,
                           span, 0, klen, dout, ds);
    if (rc != 0) return rc;
    if (cudaMemcpy(out, dout, (size_t)n_head * head_dim * sizeof(float),
                   cudaMemcpyDeviceToHost) != cudaSuccess) {
        cudaGetLastError();
        return -2;
    }
    return 0;
}


int qk_h_attn_batch(int slot, const float* q, size_t nq, const float* kv, size_t nkv, int n_kv0,
                    int n_tokens, const uint8_t* mask, size_t nmask, int mask_stride, int n_head,
                    int n_head_kv, int head_dim, float kq_scale, size_t kv_token_stride,
                    size_t k_base, size_t v_base, float* out, size_t nout, int reset) {
    QP_TRACE("attn_batch");
    if (slot < 0 || slot >= QSHIM_ATTN_SLOTS) return -1;
    if (!q || !kv || !mask || !out) return -1;
    if (n_tokens <= 0 || n_kv0 < 0 || n_head <= 0 || n_head_kv <= 0 || n_head % n_head_kv != 0 ||
        head_dim <= 0)
        return -1;
    const int n_kv_max = n_kv0 + n_tokens;
    if (n_kv_max > QK_ATTN_BATCH_MAX_KV) return -1;
    const size_t qn = (size_t)n_tokens * (size_t)n_head * (size_t)head_dim;
    if (nq < qn || nout < qn) return -1;
    if (mask_stride < n_kv_max || nmask < (size_t)n_tokens * (size_t)mask_stride) return -1;
    const size_t klen = (size_t)n_head_kv * head_dim;
    if (v_base < k_base) return -1;
    const size_t span = (v_base - k_base) + klen;
    if (k_base + span > kv_token_stride) return -1;
    if (nkv < (size_t)(n_kv_max - 1) * kv_token_stride + k_base + span) return -1;

    AttnSlot* sl = &g_attn[slot];
    if (reset || sl->span != span || (size_t)n_kv_max < sl->uploaded) sl->uploaded = 0;
    sl->span = span;
    if ((size_t)n_kv_max > sl->cap_tokens) {
        size_t ncap = (size_t)n_kv_max + (size_t)n_kv_max / 4 + 64;
        if (ncap < sl->cap_tokens * 2) ncap = sl->cap_tokens * 2;
        if (ncap < 64) ncap = 64;
        int grc = attn_slot_grow(sl, ncap, span);
        if (grc != 0) return grc;
    }
    int erc = attn_slot_q8_ensure(sl, span);
    if (erc != 0) return erc;
    const size_t nup = (size_t)n_kv_max - sl->uploaded;
    if (nup > 0) {
        if (cudaMemcpy2D(sl->kv + sl->uploaded * span, span * sizeof(float),
                         kv + sl->uploaded * kv_token_stride + k_base, kv_token_stride * sizeof(float),
                         span * sizeof(float), nup, cudaMemcpyHostToDevice) != cudaSuccess) {
            cudaGetLastError();
            return -2;
        }
        int qrc = attn_q8_quant(sl, sl->uploaded, nup, span);
        if (qrc != 0) return qrc;
        sl->uploaded = (size_t)n_kv_max;
    }

    const size_t mask_bytes = (size_t)n_tokens * (size_t)mask_stride;
    if (mask_bytes > g_attn_batch_mask_cap) {
        uint8_t* np = NULL;
        if (cudaMalloc((void**)&np, mask_bytes) != cudaSuccess) {
            cudaGetLastError();
            return -2;
        }
        if (g_attn_batch_mask) cudaFree(g_attn_batch_mask);
        g_attn_batch_mask = np;
        g_attn_batch_mask_cap = mask_bytes;
    }
    float* dq = dev_reserve(&g_attn_batch_q, &g_attn_batch_q_cap, qn);
    float* dout = dev_reserve(&g_attn_batch_out, &g_attn_batch_out_cap, qn);
    if (!dq || !dout) return -2;
    const size_t cells_bytes = (size_t)n_tokens * (size_t)n_kv_max * sizeof(int);
    if (cells_bytes > g_attn_batch_cells_cap) {
        int* np = NULL;
        if (cudaMalloc((void**)&np, cells_bytes) != cudaSuccess) {
            cudaGetLastError();
            return -2;
        }
        if (g_attn_batch_cells) cudaFree(g_attn_batch_cells);
        g_attn_batch_cells = np;
        g_attn_batch_cells_cap = cells_bytes;
    }
    const size_t counts_bytes = (size_t)n_tokens * sizeof(int);
    if (counts_bytes > g_attn_batch_counts_cap) {
        int* np = NULL;
        if (cudaMalloc((void**)&np, counts_bytes) != cudaSuccess) {
            cudaGetLastError();
            return -2;
        }
        if (g_attn_batch_counts) cudaFree(g_attn_batch_counts);
        g_attn_batch_counts = np;
        g_attn_batch_counts_cap = counts_bytes;
    }
    if (cudaMemcpy(g_attn_batch_mask, mask, mask_bytes, cudaMemcpyHostToDevice) != cudaSuccess ||
        cudaMemcpy(dq, q, qn * sizeof(float), cudaMemcpyHostToDevice) != cudaSuccess) {
        cudaGetLastError();
        return -2;
    }
    int rc = 0;
    for (int t0 = 0; t0 < n_tokens; t0 += QK_ATTN_TILE) {
        int cnt = n_tokens - t0;
        if (cnt > QK_ATTN_TILE) cnt = QK_ATTN_TILE;
        /* Fixed model shape: mirrors att_tiled_shape_ok() in qphase2.cu
         * (head_dim 256, GQA ratio 8); the Q8 KV shadow path supports only
         * that shape and otherwise falls back to the dense float kernel. */
        if (sl->qkv && sl->qscale && head_dim == 256 && n_head == n_head_kv * 8 &&
            (span & 31) == 0 && (klen & 31) == 0)
            rc = qk_attn_batch_compact_q8(
                dq + (size_t)t0 * (size_t)n_head * (size_t)head_dim, sl->qkv, sl->qscale,
                n_kv0 + t0, cnt, g_attn_batch_mask + (size_t)t0 * (size_t)mask_stride, mask_stride,
                n_head, n_head_kv, head_dim, kq_scale, span, 0, klen,
                g_attn_batch_cells + (size_t)t0 * (size_t)n_kv_max, n_kv_max,
                g_attn_batch_counts + t0, dout + (size_t)t0 * (size_t)n_head * (size_t)head_dim);
        else
            rc = qk_attn_batch_compact(
                dq + (size_t)t0 * (size_t)n_head * (size_t)head_dim, sl->kv, n_kv0 + t0, cnt,
                g_attn_batch_mask + (size_t)t0 * (size_t)mask_stride, mask_stride, n_head,
                n_head_kv, head_dim, kq_scale, span, 0, klen,
                g_attn_batch_cells + (size_t)t0 * (size_t)n_kv_max, n_kv_max,
                g_attn_batch_counts + t0,
                dout + (size_t)t0 * (size_t)n_head * (size_t)head_dim);
        if (rc != 0) break;
    }
    if (rc != 0) return rc;
    if (cudaMemcpy(out, dout, qn * sizeof(float), cudaMemcpyDeviceToHost) != cudaSuccess) {
        cudaGetLastError();
        return -2;
    }
    return 0;
}

void qk_h_attn_reset_all(void) {
    for (int i = 0; i < QSHIM_ATTN_SLOTS; ++i) {
        if (g_attn[i].kv) cudaFree(g_attn[i].kv);
        if (g_attn[i].qkv) cudaFree(g_attn[i].qkv);
        if (g_attn[i].qscale) cudaFree(g_attn[i].qscale);
        g_attn[i].kv = NULL;
        g_attn[i].qkv = NULL;
        g_attn[i].qscale = NULL;
        g_attn[i].qspan = 0;
        g_attn[i].cap_tokens = 0;
        g_attn[i].uploaded = 0;
        g_attn[i].span = 0;
    }
}

int qk_h_rmsnorm(const float* x, size_t nx, const float* w, size_t nw, float eps, float* out,
                 size_t no, int n, int n_rows) {
    QP_TRACE("rmsnorm");
    if (!x || !w || !out || n <= 0 || n_rows <= 0) return -1;
    const size_t total = (size_t)n * (size_t)n_rows;
    if (nx < total || nw < (size_t)n || no < total) return -1;
    float* px = dev_reserve(&g_rms_dx, &g_rms_cx, total);
    float* pw = dev_reserve(&g_rms_dw, &g_rms_cw, (size_t)n);
    float* py = dev_reserve(&g_rms_dy, &g_rms_cy, total);
    if (!px || !pw || !py) return -2;
    if (cudaMemcpy(px, x, total * sizeof(float), cudaMemcpyHostToDevice) != cudaSuccess ||
        cudaMemcpy(pw, w, (size_t)n * sizeof(float), cudaMemcpyHostToDevice) != cudaSuccess) {
        cudaGetLastError();
        return -2;
    }
    int rc = qk_rmsnorm(px, pw, eps, py, n, n_rows);
    if (rc != 0) return rc;
    if (cudaMemcpy(out, py, total * sizeof(float), cudaMemcpyDeviceToHost) != cudaSuccess) {
        cudaGetLastError();
        return -2;
    }
    return 0;
}

int qk_h_l2norm(const float* x, size_t nx, float eps, float* out, size_t no, int n, int n_rows) {
    QP_TRACE("l2norm");
    if (!x || !out || n <= 0 || n_rows <= 0) return -1;
    const size_t total = (size_t)n * (size_t)n_rows;
    if (nx < total || no < total) return -1;
    float* px = dev_reserve(&g_l2_dx, &g_l2_cx, total);
    float* py = dev_reserve(&g_l2_dy, &g_l2_cy, total);
    if (!px || !py) return -2;
    if (cudaMemcpy(px, x, total * sizeof(float), cudaMemcpyHostToDevice) != cudaSuccess) {
        cudaGetLastError();
        return -2;
    }
    int rc = qk_l2norm(px, eps, py, n, n_rows);
    if (rc != 0) return rc;
    if (cudaMemcpy(out, py, total * sizeof(float), cudaMemcpyDeviceToHost) != cudaSuccess) {
        cudaGetLastError();
        return -2;
    }
    return 0;
}

int qk_h_rope(const float* x, size_t nx, const float* cos_v, size_t nc, const float* sin_v,
              size_t ns, float* out, size_t no, int head_dim, int n_rot, int n_rows) {
    QP_TRACE("rope");
    if (!x || !cos_v || !sin_v || !out) return -1;
    if (head_dim <= 0 || n_rot <= 0 || n_rot > head_dim || (n_rot & 1) || n_rows <= 0) return -1;
    const size_t total = (size_t)head_dim * (size_t)n_rows;
    const size_t half = (size_t)n_rot / 2;
    if (nx < total || no < total || nc < half || ns < half) return -1;
    float* px = dev_reserve(&g_rope_dx, &g_rope_cx, total);
    float* pc = dev_reserve(&g_rope_dc, &g_rope_cc, half);
    float* ps = dev_reserve(&g_rope_ds, &g_rope_cs, half);
    float* py = dev_reserve(&g_rope_dy, &g_rope_cy, total);
    if (!px || !pc || !ps || !py) return -2;
    if (cudaMemcpy(px, x, total * sizeof(float), cudaMemcpyHostToDevice) != cudaSuccess ||
        cudaMemcpy(pc, cos_v, half * sizeof(float), cudaMemcpyHostToDevice) != cudaSuccess ||
        cudaMemcpy(ps, sin_v, half * sizeof(float), cudaMemcpyHostToDevice) != cudaSuccess) {
        cudaGetLastError();
        return -2;
    }
    int rc = qk_rope(px, pc, ps, py, head_dim, n_rot, n_rows);
    if (rc != 0) return rc;
    if (cudaMemcpy(out, py, total * sizeof(float), cudaMemcpyDeviceToHost) != cudaSuccess) {
        cudaGetLastError();
        return -2;
    }
    return 0;
}

#define QSHIM_HC_GAMMA 256

typedef struct {
    const float* host;
    float* dev;
    size_t n;
    int valid;
} HcGamma;

typedef struct {
    float* buf;
    size_t cap;
} HcBuf;

static HcGamma g_hcg[QSHIM_HC_GAMMA];
static HcBuf g_hc_res = {NULL, 0}, g_hc_xn = {NULL, 0}, g_hc_r = {NULL, 0}, g_hc_mixed = {NULL, 0};
static HcBuf g_hc_out = {NULL, 0};
static HcBuf g_hcb_res = {NULL, 0}, g_hcb_xn = {NULL, 0}, g_hcb_r = {NULL, 0}, g_hcb_mixed = {NULL, 0}, g_hcb_inj = {NULL, 0};
static HcBuf g_hcb_hres = {NULL, 0}, g_hcb_hout = {NULL, 0};

static int hc_host_reserve(HcBuf* b, size_t need) {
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

static int hc_pin_reserve(HcBuf* b, size_t need) {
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

static int hc_dev_reserve(HcBuf* b, size_t need) {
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

static float* hc_gamma_get(int gid, const float* gamma, size_t n) {
    const int slot = ((gid % QSHIM_HC_GAMMA) + QSHIM_HC_GAMMA) % QSHIM_HC_GAMMA;
    HcGamma* gs = &g_hcg[slot];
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

int qk_h_hc_mix(int ty_d, uint64_t wd, int kd, int nd, int ty_u, uint64_t wu, int ku, int nu,
                const float* gamma, size_t ng, const float* res, size_t nres, int gid, int ne,
                int hcu, float eps, float inv_hc, float* mixed, size_t nmixed, float* inject,
                size_t ninject, int has_inj) {
    QP_TRACE("hc_mix");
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

    float* gdev = hc_gamma_get(gid, gamma, (size_t)kd);
    if (!gdev) return -2;

    const size_t outn = (size_t)ne + (has_inj ? (size_t)hcu : 0);
    if (hc_dev_reserve(&g_hc_res, (size_t)kd) != 0) return -2;
    if (hc_dev_reserve(&g_hc_xn, (size_t)kd) != 0) return -2;
    if (hc_dev_reserve(&g_hc_r, (size_t)nd) != 0) return -2;
    if (hc_dev_reserve(&g_hc_mixed, outn) != 0) return -2;
    if (hc_host_reserve(&g_hc_out, outn) != 0) return -2;

    if (cudaMemcpy(g_hc_res.buf, res, (size_t)kd * sizeof(float), cudaMemcpyHostToDevice) !=
        cudaSuccess) {
        cudaGetLastError();
        return -2;
    }
    int rc = qk_hc_down(wd, g_hc_res.buf, gdev, g_hc_xn.buf, g_hc_r.buf, kd, nd, ne, hcu, eps);
    if (rc != 0) {
        cudaStreamSynchronize(0);
        return rc;
    }
    rc = qk_hc_up_r7(ty_u, wu, g_hc_r.buf, g_hc_xn.buf, g_hc_mixed.buf, ku, ne, hcu, inv_hc,
                     has_inj);
    if (rc == -1) rc = qk_hc_up_mix(ty_u, wu, g_hc_r.buf, g_hc_xn.buf, g_hc_mixed.buf, ku, ne, hcu, inv_hc,
                                    has_inj);
    if (rc != 0) {
        cudaStreamSynchronize(0);
        return rc;
    }
    if (cudaMemcpy(g_hc_out.buf, g_hc_mixed.buf, outn * sizeof(float),
                   cudaMemcpyDeviceToHost) != cudaSuccess) {
        cudaGetLastError();
        return -2;
    }
    memcpy(mixed, g_hc_out.buf, (size_t)ne * sizeof(float));
    if (has_inj) memcpy(inject, g_hc_out.buf + ne, (size_t)hcu * sizeof(float));
    return 0;
}


int qk_h_hc_mix_batch(int ty_d, uint64_t wd, int kd, int nd, int ty_u, uint64_t wu, int ku, int nu,
                      const float* gamma, size_t ng, const float* res, size_t nres, int gid, int ne,
                      int hcu, float eps, float inv_hc, float* mixed, size_t nmixed, float* inject,
                      size_t ninject, int nt, int has_inj) {
    QP_TRACE("hc_mix_batch");
    if (!gamma || !res || !mixed) return -1;
    if (has_inj && !inject) return -1;
    if (kd <= 0 || nd <= 0 || ku <= 0 || nu <= 0 || ne <= 0 || hcu <= 0 || hcu > 8 || nt <= 0) return -1;
    if ((long long)ne * (long long)hcu != (long long)kd) return -1;
    if (kd != nu) return -1;
    if (ku != nd - (has_inj ? hcu : 0)) return -1;
    if (ty_d != 8) return -1;
    if (ty_u != 8 && ty_u != 14) return -1;
    if (ng < (size_t)kd || nres < (size_t)nt * (size_t)kd) return -1;
    if (nmixed < (size_t)nt * (size_t)ne) return -1;
    if (has_inj && ninject < (size_t)nt * (size_t)hcu) return -1;

    float* gdev = hc_gamma_get(gid, gamma, (size_t)kd);
    if (!gdev) return -2;

    if (hc_dev_reserve(&g_hcb_res, (size_t)nt * (size_t)kd) != 0) return -2;
    if (hc_dev_reserve(&g_hcb_xn, (size_t)nt * (size_t)kd) != 0) return -2;
    if (hc_dev_reserve(&g_hcb_r, (size_t)nt * (size_t)nd) != 0) return -2;
    if (hc_dev_reserve(&g_hcb_mixed, (size_t)nt * (size_t)ne) != 0) return -2;
    if (has_inj && hc_dev_reserve(&g_hcb_inj, (size_t)nt * (size_t)hcu) != 0) return -2;
    if (hc_pin_reserve(&g_hcb_hres, (size_t)nt * (size_t)kd) != 0) return -2;
    if (hc_pin_reserve(&g_hcb_hout, (size_t)nt * ((size_t)ne + (size_t)hcu)) != 0) return -2;

    memcpy(g_hcb_hres.buf, res, (size_t)nt * (size_t)kd * sizeof(float));
    if (cudaMemcpyAsync(g_hcb_res.buf, g_hcb_hres.buf, (size_t)nt * (size_t)kd * sizeof(float),
                        cudaMemcpyHostToDevice, 0) != cudaSuccess) {
        cudaGetLastError();
        return -2;
    }
    int rc = qk_hc_norm_batch(g_hcb_res.buf, gdev, g_hcb_xn.buf, ne, hcu, eps, nt);
    if (rc != 0) {
        cudaStreamSynchronize(0);
        return rc;
    }
    rc = qk_gemv_batch(8, wd, kd, nd, g_hcb_xn.buf, (size_t)nt * (size_t)kd, nt, g_hcb_r.buf,
                       (size_t)nt * (size_t)nd);
    if (rc != 0) {
        cudaStreamSynchronize(0);
        return rc;
    }
    rc = qk_hc_up_mix_batch(ty_u, wu, g_hcb_r.buf, g_hcb_xn.buf, g_hcb_mixed.buf,
                            has_inj ? g_hcb_inj.buf : NULL, ku, ne, hcu, inv_hc, nd, nt, has_inj);
    if (rc != 0) {
        cudaStreamSynchronize(0);
        return rc;
    }
    if (cudaMemcpyAsync(g_hcb_hout.buf, g_hcb_mixed.buf, (size_t)nt * (size_t)ne * sizeof(float),
                        cudaMemcpyDeviceToHost, 0) != cudaSuccess) {
        cudaGetLastError();
        return -2;
    }
    if (has_inj) {
        if (cudaMemcpyAsync(g_hcb_hout.buf + (size_t)nt * (size_t)ne, g_hcb_inj.buf,
                            (size_t)nt * (size_t)hcu * sizeof(float), cudaMemcpyDeviceToHost,
                            0) != cudaSuccess) {
            cudaGetLastError();
            return -2;
        }
    }
    if (cudaStreamSynchronize(0) != cudaSuccess) {
        cudaGetLastError();
        return -2;
    }
    memcpy(mixed, g_hcb_hout.buf, (size_t)nt * (size_t)ne * sizeof(float));
    if (has_inj) {
        memcpy(inject, g_hcb_hout.buf + (size_t)nt * (size_t)ne,
               (size_t)nt * (size_t)hcu * sizeof(float));
    }
    return 0;
}

static int al_env_fp32(void) {
    static int v = -1;
    if (v < 0) {
        const char* e = getenv("Q4B_GPU_FP32");
        v = (e != NULL && e[0] != '\0' && e[0] != '0') ? 1 : 0;
    }
    return v;
}

static int al_dq_ok(int ty, uint64_t w, int K, int N) {
    if (K <= 0 || N <= 0 || (K & 255) != 0) return 0;
    if ((K >> 8) * (int)sizeof(qk_act_block) > 32768) return 0;
    if ((w & 15u) != 0) return 0;
    if (qk_row_bytes(ty, K) == 0) return 0;
    return ty == 8 || ty == 12 || ty == 13 || ty == 14 || ty == 23;
}

static uint8_t* al_dev_bytes(uint8_t** p, size_t* cap, size_t need) {
    if (need <= *cap) return *p;
    size_t ncap = need < 4096 ? 4096 : need;
    uint8_t* np = NULL;
    if (cudaMalloc((void**)&np, ncap) != cudaSuccess) {
        cudaGetLastError();
        return NULL;
    }
    if (*p) cudaFree(*p);
    *p = np;
    *cap = ncap;
    return np;
}

static uint8_t* al_host_bytes(uint8_t** p, size_t* cap, size_t need) {
    if (need <= *cap) return *p;
    size_t ncap = need < 4096 ? 4096 : need;
    uint8_t* np = NULL;
    if (cudaHostAlloc((void**)&np, ncap, cudaHostAllocDefault) != cudaSuccess) {
        cudaGetLastError();
        return NULL;
    }
    if (*p) cudaFreeHost(*p);
    *p = np;
    *cap = ncap;
    return np;
}

static float *g_al_qfull = NULL, *g_al_qall = NULL, *g_al_gate = NULL, *g_al_kraw = NULL;
static float *g_al_attn = NULL, *g_al_out = NULL, *g_al_norm = NULL;
static float *g_al_hout = NULL, *g_al_hcell = NULL, *g_al_hnorm = NULL;
static size_t g_al_qfull_cap = 0, g_al_qall_cap = 0, g_al_gate_cap = 0, g_al_kraw_cap = 0;
static size_t g_al_attn_cap = 0, g_al_out_cap = 0, g_al_norm_cap = 0;
static size_t g_al_hout_cap = 0, g_al_hcell_cap = 0, g_al_hnorm_cap = 0;
static uint8_t *g_al_act_cur = NULL, *g_al_act_out = NULL, *g_al_mask = NULL, *g_al_hact = NULL;
static size_t g_al_act_cur_cap = 0, g_al_act_out_cap = 0, g_al_mask_cap = 0, g_al_hact_cap = 0;
static int *g_al_cells = NULL, *g_al_counts = NULL;
static size_t g_al_cells_cap = 0, g_al_counts_cap = 0;

static int attn_layer_impl(int slot, const float* cur, size_t ncur, int ty_q, uint64_t wq,
                    int ty_k, uint64_t wk, int ty_v, uint64_t wv, int ty_o, uint64_t wo,
                    const float* qn_w, size_t nqn, const float* kn_w, size_t nkn,
                    const float* cos_v, size_t ncos, const float* sin_v, size_t nsin,
                    int n_head, int n_head_kv, int head_dim, int n_rot, float eps,
                    float kq_scale, int n_kv0, const uint8_t* mask, size_t nmask,
                    float* kv_host, size_t nkvhost, size_t kv_token_stride, size_t k_base,
                    size_t v_base, float* out, size_t nout, int reset, int keep_dev) {
    QP_TRACE("attn_layer");
    if (slot < 0 || slot >= QSHIM_ATTN_SLOTS) return -1;
    if (!cur || !qn_w || !kn_w || !cos_v || !sin_v || !mask || !kv_host || !out) return -1;
    if (n_head <= 0 || n_head_kv <= 0 || n_head % n_head_kv != 0 || head_dim <= 0 ||
        head_dim > 1024)
        return -1;
    if (n_rot <= 0 || n_rot > head_dim || (n_rot & 1)) return -1;
    const int half = n_rot / 2;
    const int K = (int)ncur;
    const int klen = n_head_kv * head_dim;
    const int Nq = 2 * n_head * head_dim;
    const int Ko = n_head * head_dim;
    const int No = (int)ncur;
    if (K <= 0 || (K & 255) != 0 || Ko <= 0 || (Ko % 256) != 0) return -1;
    if (nqn < (size_t)head_dim || nkn < (size_t)head_dim || ncos < (size_t)half ||
        nsin < (size_t)half)
        return -1;
    if (n_kv0 < 0 || n_kv0 + 1 > QK_ATTN_BATCH_MAX_KV) return -1;
    if (nmask < (size_t)(n_kv0 + 1)) return -1;
    if (nout < (size_t)K) return -1;
    if (v_base != k_base + (size_t)klen) return -1;
    const size_t span = (size_t)klen * 2;
    if (k_base + span > kv_token_stride) return -1;
    if (nkvhost < (size_t)n_kv0 * kv_token_stride + k_base + span) return -1;
    if (al_env_fp32() || !al_dq_ok(ty_q, wq, K, Nq) || !al_dq_ok(ty_k, wk, K, klen) ||
        !al_dq_ok(ty_v, wv, K, klen) || !al_dq_ok(ty_o, wo, Ko, No))
        return -1;
    if (qk_init() != 0) return 3;

    const int n_kv = n_kv0 + 1;
    const size_t need_cur = (size_t)(K >> 8) * sizeof(qk_act_block);
    const size_t need_o = (size_t)(Ko >> 8) * sizeof(qk_act_block);
    const size_t norm_n = (size_t)2 * head_dim + 2 * half;

    float* qfull = dev_reserve(&g_al_qfull, &g_al_qfull_cap, (size_t)Nq);
    float* qall = dev_reserve(&g_al_qall, &g_al_qall_cap, (size_t)Ko);
    float* gate = dev_reserve(&g_al_gate, &g_al_gate_cap, (size_t)Ko);
    float* kraw = dev_reserve(&g_al_kraw, &g_al_kraw_cap, (size_t)klen);
    float* attn = dev_reserve(&g_al_attn, &g_al_attn_cap, (size_t)Ko);
    float* od = dev_reserve(&g_al_out, &g_al_out_cap, (size_t)No);
    float* norm_d = dev_reserve(&g_al_norm, &g_al_norm_cap, norm_n);
    float* hout = host_reserve(&g_al_hout, &g_al_hout_cap, (size_t)No);
    float* hcell = host_reserve(&g_al_hcell, &g_al_hcell_cap, span);
    float* hnorm = host_reserve(&g_al_hnorm, &g_al_hnorm_cap, norm_n);
    uint8_t* act_cur = al_dev_bytes(&g_al_act_cur, &g_al_act_cur_cap, need_cur);
    uint8_t* act_out = al_dev_bytes(&g_al_act_out, &g_al_act_out_cap, need_o);
    uint8_t* mask_d = al_dev_bytes(&g_al_mask, &g_al_mask_cap, (size_t)n_kv);
    uint8_t* hact = al_host_bytes(&g_al_hact, &g_al_hact_cap, need_cur);
    if (!qfull || !qall || !gate || !kraw || !attn || !od || !norm_d || !hout || !hcell ||
        !hnorm || !act_cur || !act_out || !mask_d || !hact)
        return -2;
    if ((size_t)n_kv * sizeof(int) > g_al_cells_cap) {
        size_t nb = (size_t)n_kv * sizeof(int);
        int* np = NULL;
        if (cudaMalloc((void**)&np, nb) != cudaSuccess) {
            cudaGetLastError();
            return -2;
        }
        if (g_al_cells) cudaFree(g_al_cells);
        g_al_cells = np;
        g_al_cells_cap = nb;
    }
    if ((size_t)n_kv * sizeof(int) > g_al_counts_cap) {
        size_t nb = (size_t)n_kv * sizeof(int);
        int* np = NULL;
        if (cudaMalloc((void**)&np, nb) != cudaSuccess) {
            cudaGetLastError();
            return -2;
        }
        if (g_al_counts) cudaFree(g_al_counts);
        g_al_counts = np;
        g_al_counts_cap = nb;
    }

    AttnSlot* sl = &g_attn[slot];
    if (reset || sl->span != span || (size_t)n_kv < sl->uploaded) sl->uploaded = 0;
    sl->span = span;
    if ((size_t)n_kv > sl->cap_tokens) {
        size_t ncap = (size_t)n_kv + (size_t)n_kv / 4 + 64;
        if (ncap < sl->cap_tokens * 2) ncap = sl->cap_tokens * 2;
        if (ncap < 64) ncap = 64;
        int grc = attn_slot_grow(sl, ncap, span);
        if (grc != 0) return grc;
    }
    int erc = attn_slot_q8_ensure(sl, span);
    if (erc != 0) return erc;

    qk_pack_act_q8(cur, K, hact);
    memcpy(hnorm, qn_w, (size_t)head_dim * sizeof(float));
    memcpy(hnorm + head_dim, kn_w, (size_t)head_dim * sizeof(float));
    memcpy(hnorm + 2 * head_dim, cos_v, (size_t)half * sizeof(float));
    memcpy(hnorm + 2 * head_dim + half, sin_v, (size_t)half * sizeof(float));
    if (cudaMemcpyAsync(act_cur, hact, need_cur, cudaMemcpyHostToDevice, 0) != cudaSuccess ||
        cudaMemcpyAsync(norm_d, hnorm, norm_n * sizeof(float), cudaMemcpyHostToDevice, 0) !=
            cudaSuccess ||
        cudaMemcpyAsync(mask_d, mask, (size_t)n_kv, cudaMemcpyHostToDevice, 0) != cudaSuccess) {
        cudaGetLastError();
        return -2;
    }
    if (sl->uploaded < (size_t)n_kv0) {
        const size_t nup = (size_t)n_kv0 - sl->uploaded;
        if (cudaMemcpy2DAsync(sl->kv + sl->uploaded * span, span * sizeof(float),
                              kv_host + sl->uploaded * kv_token_stride + k_base,
                              kv_token_stride * sizeof(float), span * sizeof(float), nup,
                              cudaMemcpyHostToDevice, 0) != cudaSuccess) {
            cudaGetLastError();
            return -2;
        }
    }

    const float* qn_d = norm_d;
    const float* kn_d = norm_d + head_dim;
    const float* cos_d = norm_d + 2 * head_dim;
    const float* sin_d = norm_d + 2 * head_dim + half;
    int rc = qk_gemv_q8(ty_q, wq, K, Nq, act_cur, need_cur, qfull, (size_t)Nq);
    if (rc == 0) rc = qk_gemv_q8(ty_k, wk, K, klen, act_cur, need_cur, kraw, (size_t)klen);
    if (rc == 0)
        rc = qk_gemv_q8(ty_v, wv, K, klen, act_cur, need_cur,
                        sl->kv + (size_t)n_kv0 * span + (v_base - k_base), (size_t)klen);
    if (rc == 0)
        rc = qk_attn_prep_qk(qfull, kraw, qn_d, kn_d, cos_d, sin_d, qall, gate, sl->kv, span, 0,
                             n_kv0, eps, n_head, n_head_kv, head_dim, n_rot);
    /* Fixed model shape: same head_dim 256 / GQA ratio 8 assumption as
     * att_tiled_shape_ok() in qphase2.cu. */
    const int use_q8 = sl->qkv && sl->qscale && head_dim == 256 && n_head == n_head_kv * 8 &&
                       (span & 31) == 0 && (klen & 31) == 0;
    if (rc == 0 && use_q8) {
        size_t q0 = sl->uploaded < (size_t)n_kv0 ? sl->uploaded : (size_t)n_kv0;
        rc = attn_q8_quant(sl, q0, (size_t)n_kv - q0, span);
    }
    if (rc == 0 && use_q8)
        rc = qk_attn_batch_compact_q8(qall, sl->qkv, sl->qscale, n_kv0, 1, mask_d, n_kv, n_head,
                                      n_head_kv, head_dim, kq_scale, span, 0, (size_t)klen,
                                      g_al_cells, n_kv, g_al_counts, attn);
    else if (rc == 0)
        rc = qk_attn_batch_compact(qall, sl->kv, n_kv0, 1, mask_d, n_kv, n_head, n_head_kv,
                                   head_dim, kq_scale, span, 0, (size_t)klen, g_al_cells, n_kv,
                                   g_al_counts, attn);
    if (rc == 0) rc = qk_gate_pack_act(attn, gate, act_out, Ko);
    if (rc == 0) rc = qk_gemv_q8(ty_o, wo, Ko, No, act_out, need_o, od, (size_t)No);
    if (rc != 0) {
        cudaStreamSynchronize(0);
        cudaGetLastError();
        return rc;
    }
    if ((!keep_dev &&
         cudaMemcpyAsync(hout, od, (size_t)No * sizeof(float), cudaMemcpyDeviceToHost, 0) !=
             cudaSuccess) ||
        cudaMemcpyAsync(hcell, sl->kv + (size_t)n_kv0 * span, span * sizeof(float),
                        cudaMemcpyDeviceToHost, 0) != cudaSuccess) {
        cudaGetLastError();
        return -2;
    }
    if (cudaStreamSynchronize(0) != cudaSuccess) {
        cudaGetLastError();
        return -2;
    }
    if (keep_dev) {
        g_attn_dev_out = od;
    } else {
        memcpy(out, hout, (size_t)No * sizeof(float));
    }
    memcpy(kv_host + (size_t)n_kv0 * kv_token_stride + k_base, hcell, span * sizeof(float));
    sl->uploaded = (size_t)n_kv;
    return 0;
}



int qk_h_attn_layer(int slot, const float* cur, size_t ncur, int ty_q, uint64_t wq,
                    int ty_k, uint64_t wk, int ty_v, uint64_t wv, int ty_o, uint64_t wo,
                    const float* qn_w, size_t nqn, const float* kn_w, size_t nkn,
                    const float* cos_v, size_t ncos, const float* sin_v, size_t nsin,
                    int n_head, int n_head_kv, int head_dim, int n_rot, float eps,
                    float kq_scale, int n_kv0, const uint8_t* mask, size_t nmask,
                    float* kv_host, size_t nkvhost, size_t kv_token_stride, size_t k_base,
                    size_t v_base, float* out, size_t nout, int reset) {
    return attn_layer_impl(slot, cur, ncur, ty_q, wq, ty_k, wk, ty_v, wv, ty_o, wo, qn_w, nqn, kn_w, nkn, cos_v, ncos, sin_v, nsin, n_head, n_head_kv, head_dim, n_rot, eps, kq_scale, n_kv0, mask, nmask, kv_host, nkvhost, kv_token_stride, k_base, v_base, out, nout, reset, 0);
}

int qk_h_attn_layer_d(int slot, const float* cur, size_t ncur, int ty_q, uint64_t wq,
                    int ty_k, uint64_t wk, int ty_v, uint64_t wv, int ty_o, uint64_t wo,
                    const float* qn_w, size_t nqn, const float* kn_w, size_t nkn,
                    const float* cos_v, size_t ncos, const float* sin_v, size_t nsin,
                    int n_head, int n_head_kv, int head_dim, int n_rot, float eps,
                    float kq_scale, int n_kv0, const uint8_t* mask, size_t nmask,
                    float* kv_host, size_t nkvhost, size_t kv_token_stride, size_t k_base,
                    size_t v_base, float* out, size_t nout, int reset) {
    return attn_layer_impl(slot, cur, ncur, ty_q, wq, ty_k, wk, ty_v, wv, ty_o, wo, qn_w, nqn, kn_w, nkn, cos_v, ncos, sin_v, nsin, n_head, n_head_kv, head_dim, n_rot, eps, kq_scale, n_kv0, mask, nmask, kv_host, nkvhost, kv_token_stride, k_base, v_base, out, nout, reset, 1);
}

static void shim2_free_dev(void** p, size_t* cap) {
    if (*p && cudaFree(*p) != cudaSuccess) cudaGetLastError();
    *p = NULL;
    *cap = 0;
}

static void shim2_free_host(void** p, size_t* cap) {
    if (*p && cudaFreeHost(*p) != cudaSuccess) cudaGetLastError();
    *p = NULL;
    *cap = 0;
}

void qk_shim2_shutdown(void) {
    qk_h_gdn_reset_all();
    qk_h_attn_reset_all();
    g_tpend.active = 0;
    g_tpend.slot = -1;
    g_attn_q8 = -1;
    shim2_free_dev((void**)&g_cb_dev, &g_cb_cap);
    shim2_free_host((void**)&g_cb_hin, &g_cb_hin_cap);
    shim2_free_dev((void**)&g_cb_wd, &g_cb_wd_cap);
    if (g_cb_wh && cudaFreeHost(g_cb_wh) != cudaSuccess) cudaGetLastError();
    g_cb_wh = NULL;
    g_gdn_dev_out = NULL;
    g_attn_dev_out = NULL;
    shim2_free_dev((void**)&g_gdn_dev, &g_gdn_dev_cap);
    shim2_free_host((void**)&g_gdn_host, &g_gdn_host_cap);
    shim2_free_host((void**)&g_gdn_out_host, &g_gdn_out_host_cap);
    shim2_free_dev((void**)&g_tail_work, &g_tail_work_cap);
    shim2_free_host((void**)&g_tail_in, &g_tail_in_cap);
    shim2_free_host((void**)&g_tail_gb, &g_tail_gb_cap);
    shim2_free_host((void**)&g_tail_out, &g_tail_out_cap);
    shim2_free_host((void**)&g_beta_x, &g_beta_x_cap);
    shim2_free_host((void**)&g_beta_gbo, &g_beta_gbo_cap);
    shim2_free_dev((void**)&g_beta_act, &g_beta_act_cap);
    shim2_free_dev((void**)&g_beta_dx, &g_beta_dx_cap);
    shim2_free_dev((void**)&g_beta_dg, &g_beta_dg_cap);
    shim2_free_dev((void**)&g_beta_db, &g_beta_db_cap);
    shim2_free_dev((void**)&g_attn_q, &g_attn_q_cap);
    shim2_free_dev((void**)&g_attn_scores, &g_attn_scores_cap);
    shim2_free_dev((void**)&g_attn_out, &g_attn_out_cap);
    shim2_free_dev((void**)&g_attn_batch_q, &g_attn_batch_q_cap);
    shim2_free_dev((void**)&g_attn_batch_out, &g_attn_batch_out_cap);
    shim2_free_dev((void**)&g_attn_batch_mask, &g_attn_batch_mask_cap);
    shim2_free_dev((void**)&g_attn_batch_cells, &g_attn_batch_cells_cap);
    shim2_free_dev((void**)&g_attn_batch_counts, &g_attn_batch_counts_cap);
    shim2_free_dev((void**)&g_attn_mask_dev, &g_attn_mask_dev_cap);
    shim2_free_dev((void**)&g_rms_dx, &g_rms_cx);
    shim2_free_dev((void**)&g_rms_dw, &g_rms_cw);
    shim2_free_dev((void**)&g_rms_dy, &g_rms_cy);
    shim2_free_dev((void**)&g_l2_dx, &g_l2_cx);
    shim2_free_dev((void**)&g_l2_dy, &g_l2_cy);
    shim2_free_dev((void**)&g_rope_dx, &g_rope_cx);
    shim2_free_dev((void**)&g_rope_dc, &g_rope_cc);
    shim2_free_dev((void**)&g_rope_ds, &g_rope_cs);
    shim2_free_dev((void**)&g_rope_dy, &g_rope_cy);
    for (int i = 0; i < QSHIM_HC_GAMMA; ++i) {
        if (g_hcg[i].dev && cudaFree(g_hcg[i].dev) != cudaSuccess) cudaGetLastError();
        g_hcg[i].dev = NULL;
        g_hcg[i].host = NULL;
        g_hcg[i].n = 0;
        g_hcg[i].valid = 0;
    }
    shim2_free_dev((void**)&g_hc_res.buf, &g_hc_res.cap);
    shim2_free_dev((void**)&g_hc_xn.buf, &g_hc_xn.cap);
    shim2_free_dev((void**)&g_hc_r.buf, &g_hc_r.cap);
    shim2_free_dev((void**)&g_hc_mixed.buf, &g_hc_mixed.cap);
    shim2_free_host((void**)&g_hc_out.buf, &g_hc_out.cap);
    shim2_free_dev((void**)&g_hcb_res.buf, &g_hcb_res.cap);
    shim2_free_dev((void**)&g_hcb_xn.buf, &g_hcb_xn.cap);
    shim2_free_dev((void**)&g_hcb_r.buf, &g_hcb_r.cap);
    shim2_free_dev((void**)&g_hcb_mixed.buf, &g_hcb_mixed.cap);
    shim2_free_dev((void**)&g_hcb_inj.buf, &g_hcb_inj.cap);
    shim2_free_host((void**)&g_hcb_hres.buf, &g_hcb_hres.cap);
    shim2_free_host((void**)&g_hcb_hout.buf, &g_hcb_hout.cap);
    shim2_free_dev((void**)&g_al_qfull, &g_al_qfull_cap);
    shim2_free_dev((void**)&g_al_qall, &g_al_qall_cap);
    shim2_free_dev((void**)&g_al_gate, &g_al_gate_cap);
    shim2_free_dev((void**)&g_al_kraw, &g_al_kraw_cap);
    shim2_free_dev((void**)&g_al_attn, &g_al_attn_cap);
    shim2_free_dev((void**)&g_al_out, &g_al_out_cap);
    shim2_free_dev((void**)&g_al_norm, &g_al_norm_cap);
    shim2_free_host((void**)&g_al_hout, &g_al_hout_cap);
    shim2_free_host((void**)&g_al_hcell, &g_al_hcell_cap);
    shim2_free_host((void**)&g_al_hnorm, &g_al_hnorm_cap);
    shim2_free_dev((void**)&g_al_act_cur, &g_al_act_cur_cap);
    shim2_free_dev((void**)&g_al_act_out, &g_al_act_out_cap);
    shim2_free_dev((void**)&g_al_mask, &g_al_mask_cap);
    shim2_free_host((void**)&g_al_hact, &g_al_hact_cap);
    shim2_free_dev((void**)&g_al_cells, &g_al_cells_cap);
    shim2_free_dev((void**)&g_al_counts, &g_al_counts_cap);
}
