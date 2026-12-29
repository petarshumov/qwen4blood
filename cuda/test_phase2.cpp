#include <cuda_runtime.h>

#include "qkernels.h"
#include "qdp4a.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <stdint.h>

#include <algorithm>
#include <chrono>
#include <random>
#include <vector>

#include "refquant.inc"

static int g_failures = 0;
static int g_checks = 0;

struct DevBuf {
    uint64_t p = 0;
    ~DevBuf() {
        if (p) qk_free(p);
    }
};

static double now_s() {
    using clock = std::chrono::steady_clock;
    return std::chrono::duration<double>(clock::now().time_since_epoch()).count();
}

static void gen_f(std::vector<float>& v, size_t n, uint64_t seed, float mean, float sigma) {
    v.resize(n);
    std::mt19937_64 rng(seed);
    std::normal_distribution<float> nd(mean, sigma);
    for (size_t i = 0; i < n; ++i) v[i] = nd(rng);
}

static void gdn_ref(const float* q, const float* k, const float* v, const float* g,
                    const float* beta, float* state, float* out, int d, int nkh, int nvh) {
    const float scale = 1.0f / sqrtf((float)d);
    std::vector<float> delta((size_t)d);
    for (int hv = 0; hv < nvh; ++hv) {
        const int hk = hv % nkh;
        const size_t off = (size_t)hv * d * d;
        const float* kh = k + (size_t)hk * d;
        const float* qh = q + (size_t)hk * d;
        const float decay = expf(g[hv]);
        const float bv = beta[hv];
        for (size_t i = 0; i < (size_t)d * d; ++i) state[off + i] *= decay;
        for (int j = 0; j < d; ++j) {
            float s = 0.0f;
            for (int i = 0; i < d; ++i) s += state[off + (size_t)j * d + i] * kh[i];
            delta[j] = (v[(size_t)hv * d + j] - s) * bv;
        }
        for (int j = 0; j < d; ++j) {
            for (int i = 0; i < d; ++i) state[off + (size_t)j * d + i] += delta[j] * kh[i];
        }
        for (int j = 0; j < d; ++j) {
            float s = 0.0f;
            for (int i = 0; i < d; ++i) s += state[off + (size_t)j * d + i] * qh[i];
            out[(size_t)hv * d + j] = s * scale;
        }
    }
}

static void softmax_ref(float* v, int n) {
    float m = v[0];
    for (int i = 1; i < n; ++i)
        if (v[i] > m) m = v[i];
    float s = 0.0f;
    for (int i = 0; i < n; ++i) {
        float e = expf(v[i] - m);
        v[i] = e;
        s += e;
    }
    float inv = s > 0.0f ? 1.0f / s : 0.0f;
    for (int i = 0; i < n; ++i) v[i] *= inv;
}

static void attn_ref(const float* q, const float* kv, int n_kv, const uint8_t* allowed,
                     int n_head, int n_head_kv, int head_dim, float kq_scale, size_t stride,
                     size_t k_base, size_t v_base, float* out, float* scores) {
    const int group = n_head / n_head_kv;
    std::vector<float> sc((size_t)n_kv);
    for (int h = 0; h < n_head; ++h) {
        const int kh = h / group;
        const float* qh = q + (size_t)h * head_dim;
        for (int t = 0; t < n_kv; ++t) {
            if (allowed[t]) {
                const float* kt = kv + (size_t)t * stride + k_base + (size_t)kh * head_dim;
                float s = 0.0f;
                for (int i = 0; i < head_dim; ++i) s += qh[i] * kt[i];
                sc[t] = s * kq_scale;
            } else {
                sc[t] = -1.0e30f;
            }
        }
        softmax_ref(sc.data(), n_kv);
        for (int i = 0; i < head_dim; ++i) {
            float acc = 0.0f;
            for (int t = 0; t < n_kv; ++t)
                acc += sc[t] * kv[(size_t)t * stride + v_base + (size_t)kh * head_dim + i];
            out[(size_t)h * head_dim + i] = acc;
            if (scores) scores[(size_t)h * n_kv + i % n_kv] = sc[i % n_kv];
        }
    }
}

static void rmsnorm_ref(const float* x, const float* w, float eps, float* out, int n,
                        int n_rows) {
    for (int r = 0; r < n_rows; ++r) {
        double ss = 0.0;
        for (int i = 0; i < n; ++i) {
            double v = x[(size_t)r * n + i];
            ss += v * v;
        }
        const float mean = (float)(ss / (double)n);
        const float rr = 1.0f / sqrtf(mean + eps);
        for (int i = 0; i < n; ++i) out[(size_t)r * n + i] = x[(size_t)r * n + i] * rr * w[i];
    }
}

static void l2norm_ref(const float* x, float eps, float* out, int n, int n_rows) {
    for (int r = 0; r < n_rows; ++r) {
        double ss = 0.0;
        for (int i = 0; i < n; ++i) {
            double v = x[(size_t)r * n + i];
            ss += v * v;
        }
        const float mean = (float)(ss / (double)n);
        const float fn = (float)n;
        const float rr = 1.0f / sqrtf(mean + eps / fn);
        const float sc = 1.0f / sqrtf(fn);
        for (int i = 0; i < n; ++i) out[(size_t)r * n + i] = (x[(size_t)r * n + i] * rr) * sc;
    }
}

static void rope_ref(const float* x, const float* cv, const float* sv, float* out, int head_dim,
                     int n_rot, int n_rows) {
    const int half = n_rot / 2;
    for (int r = 0; r < n_rows; ++r) {
        const float* xr = x + (size_t)r * head_dim;
        float* o = out + (size_t)r * head_dim;
        for (int i = 0; i < head_dim; ++i) o[i] = xr[i];
        for (int i = 0; i < half; ++i) {
            const float x0 = xr[i];
            const float x1 = xr[i + half];
            o[i] = x0 * cv[i] - x1 * sv[i];
            o[i + half] = x0 * sv[i] + x1 * cv[i];
        }
    }
}

static double max_rel_err(const std::vector<float>& a, const std::vector<float>& b) {
    double scale = 0.0;
    for (float v : b) scale = std::max(scale, (double)fabs(v));
    if (scale < 1e-6) scale = 1e-6;
    double worst = 0.0;
    for (size_t i = 0; i < a.size(); ++i) {
        double e = fabs((double)a[i] - (double)b[i]) / scale;
        if (e > worst) worst = e;
    }
    return worst;
}

static void check(const char* name, bool ok, double rel, const char* extra = "") {
    g_checks++;
    if (!ok) g_failures++;
    printf("%s %-40s max_rel=%.3e %s\n", ok ? "ok  " : "FAIL", name, rel, extra);
}

static const double GD_TOL = 2e-5;
static const double AT_TOL = 2e-5;
static const double VEC_TOL = 1e-5;

static void test_gdn_kernel(int d, int nkh, int nvh, int steps, uint64_t seed) {
    const size_t qn = (size_t)nkh * d;
    const size_t vn = (size_t)nvh * d;
    const size_t sn = vn * d;
    std::vector<float> hstate, dstate_init;
    gen_f(hstate, sn, seed, 0.0f, 0.1f);
    dstate_init = hstate;
    std::vector<float> hq, hk, hv, hg, hbeta, hout(vn);
    DevBuf dq, dk, dv, dg, db, ds, dout;
    if (qk_alloc(&dq.p, qn * 4) || qk_alloc(&dk.p, qn * 4) || qk_alloc(&dv.p, vn * 4) ||
        qk_alloc(&dg.p, nvh * 4) || qk_alloc(&db.p, nvh * 4) || qk_alloc(&ds.p, sn * 4) ||
        qk_alloc(&dout.p, vn * 4)) {
        check("gdn alloc", false, 0.0);
        return;
    }
    if (qk_upload(ds.p, hstate.data(), sn * 4) != 0) {
        check("gdn upload state", false, 0.0);
        return;
    }
    double worst = 0.0;
    double worst_state = 0.0;
    bool ok = true;
    for (int s = 0; s < steps; ++s) {
        gen_f(hq, qn, seed + 100 + s, 0.0f, 1.0f);
        gen_f(hk, qn, seed + 200 + s, 0.0f, 1.0f);
        gen_f(hv, vn, seed + 300 + s, 0.0f, 0.5f);
        hg.resize((size_t)nvh);
        hbeta.resize((size_t)nvh);
        std::mt19937_64 rng(seed + 400 + s);
        std::uniform_real_distribution<float> ug(-1.5f, -0.01f);
        std::uniform_real_distribution<float> ub(0.05f, 0.95f);
        for (int i = 0; i < nvh; ++i) {
            hg[i] = ug(rng);
            hbeta[i] = ub(rng);
        }
        qk_upload(dq.p, hq.data(), qn * 4);
        qk_upload(dk.p, hk.data(), qn * 4);
        qk_upload(dv.p, hv.data(), vn * 4);
        qk_upload(dg.p, hg.data(), (size_t)nvh * 4);
        qk_upload(db.p, hbeta.data(), (size_t)nvh * 4);
        int rc = qk_gdn_step((const float*)(uintptr_t)dq.p, (const float*)(uintptr_t)dk.p,
                             (const float*)(uintptr_t)dv.p, (const float*)(uintptr_t)dg.p,
                             (const float*)(uintptr_t)db.p, (float*)(uintptr_t)ds.p,
                             (float*)(uintptr_t)dout.p, d, nkh, nvh);
        if (rc != 0 || qk_sync() != 0) {
            ok = false;
            break;
        }
        std::vector<float> gstate(sn);
        qk_download(gstate.data(), ds.p, sn * 4);
        qk_download(hout.data(), dout.p, vn * 4);
        std::vector<float> rout(vn), ref_state = hstate;
        gdn_ref(hq.data(), hk.data(), hv.data(), hg.data(), hbeta.data(), ref_state.data(),
                rout.data(), d, nkh, nvh);
        worst = std::max(worst, max_rel_err(hout, rout));
        worst_state = std::max(worst_state, max_rel_err(gstate, ref_state));
        hstate = ref_state;
    }
    if (!ok) {
        check("gdn kernel", false, 0.0, "launch failed");
        return;
    }
    char extra[96];
    snprintf(extra, sizeof(extra), "d=%d nkh=%d nvh=%d steps=%d state_rel=%.2e", d, nkh, nvh, steps,
             worst_state);
    check("gdn kernel", worst <= GD_TOL && worst_state <= GD_TOL, std::max(worst, worst_state),
          extra);
}

static void test_gdn_shim(int slot, int d, int nkh, int nvh, int steps, uint64_t seed) {
    const size_t qn = (size_t)nkh * d;
    const size_t vn = (size_t)nvh * d;
    const size_t sn = vn * d;
    std::vector<float> host_state(sn), ref_state, info;
    gen_f(host_state, sn, seed, 0.0f, 0.1f);
    ref_state = host_state;
    std::vector<float> hq, hk, hv, hg, hbeta, hout(vn);
    double worst = 0.0;
    bool ok = true;
    for (int s = 0; s < steps; ++s) {
        gen_f(hq, qn, seed + 100 + s, 0.0f, 1.0f);
        gen_f(hk, qn, seed + 200 + s, 0.0f, 1.0f);
        gen_f(hv, vn, seed + 300 + s, 0.0f, 0.5f);
        hg.resize((size_t)nvh);
        hbeta.resize((size_t)nvh);
        std::mt19937_64 rng(seed + 400 + s);
        std::uniform_real_distribution<float> ug(-1.5f, -0.01f);
        std::uniform_real_distribution<float> ub(0.05f, 0.95f);
        for (int i = 0; i < nvh; ++i) {
            hg[i] = ug(rng);
            hbeta[i] = ub(rng);
        }
        int rc = qk_h_gdn(slot, hq.data(), qn, hk.data(), qn, hv.data(), vn, hg.data(), nvh,
                          hbeta.data(), nvh, host_state.data(), sn, hout.data(), vn, d, nkh, nvh,
                          s == 0 ? 1 : 0);
        if (rc != 0) {
            ok = false;
            break;
        }
        std::vector<float> rout(vn);
        gdn_ref(hq.data(), hk.data(), hv.data(), hg.data(), hbeta.data(), ref_state.data(),
                rout.data(), d, nkh, nvh);
        worst = std::max(worst, max_rel_err(hout, rout));
    }
    char extra[96];
    snprintf(extra, sizeof(extra), "slot=%d d=%d nkh=%d nvh=%d steps=%d", slot, d, nkh, nvh, steps);
    check("gdn shim (persistent device state)", ok && worst <= GD_TOL, worst, extra);
}

static void test_gdn_batch_kernel(int nkh, int nvh, int nt, uint64_t seed) {
    const int d = 128;
    const size_t qn = (size_t)nkh * d;
    const size_t vn = (size_t)nvh * d;
    const size_t sn = vn * d;
    const size_t qn_t = (size_t)nt * qn;
    const size_t vn_t = (size_t)nt * vn;
    const size_t gn_t = (size_t)nt * (size_t)nvh;
    std::vector<float> hstate, ref_state;
    gen_f(hstate, sn, seed, 0.0f, 0.1f);
    ref_state = hstate;
    std::vector<float> hq, hk, hv, hg, hbeta, hout(vn_t);
    std::vector<float> rout;
    DevBuf dq, dk, dv, dg, db, ds, dout;
    if (qk_alloc(&dq.p, qn_t * 4) || qk_alloc(&dk.p, qn_t * 4) || qk_alloc(&dv.p, vn_t * 4) ||
        qk_alloc(&dg.p, gn_t * 4) || qk_alloc(&db.p, gn_t * 4) || qk_alloc(&ds.p, sn * 4) ||
        qk_alloc(&dout.p, vn_t * 4)) {
        check("gdn batch alloc", false, 0.0);
        return;
    }
    qk_upload(ds.p, hstate.data(), sn * 4);
    gen_f(hq, qn_t, seed + 1, 0.0f, 1.0f);
    gen_f(hk, qn_t, seed + 2, 0.0f, 1.0f);
    gen_f(hv, vn_t, seed + 3, 0.0f, 0.5f);
    gen_f(hg, gn_t, seed + 4, -0.3f, 0.2f);
    gen_f(hbeta, gn_t, seed + 5, 0.5f, 0.2f);
    qk_upload(dq.p, hq.data(), qn_t * 4);
    qk_upload(dk.p, hk.data(), qn_t * 4);
    qk_upload(dv.p, hv.data(), vn_t * 4);
    qk_upload(dg.p, hg.data(), gn_t * 4);
    qk_upload(db.p, hbeta.data(), gn_t * 4);
    int rc = qk_gdn_batch((const float*)(uintptr_t)dq.p, (const float*)(uintptr_t)dk.p,
                          (const float*)(uintptr_t)dv.p, (const float*)(uintptr_t)dg.p,
                          (const float*)(uintptr_t)db.p, (float*)(uintptr_t)ds.p,
                          (float*)(uintptr_t)dout.p, nt, d, nkh, nvh);
    bool ok = rc == 0 && qk_sync() == 0;
    std::vector<float> gstate(sn);
    qk_download(gstate.data(), ds.p, sn * 4);
    qk_download(hout.data(), dout.p, vn_t * 4);
    rout.resize(vn_t);
    for (int t = 0; t < nt; ++t) {
        gdn_ref(hq.data() + (size_t)t * qn, hk.data() + (size_t)t * qn,
                hv.data() + (size_t)t * vn, hg.data() + (size_t)t * nvh,
                hbeta.data() + (size_t)t * nvh, ref_state.data(),
                rout.data() + (size_t)t * vn, d, nkh, nvh);
    }
    double worst = max_rel_err(hout, rout);
    double worst_state = max_rel_err(gstate, ref_state);
    char extra[96];
    snprintf(extra, sizeof(extra), "nt=%d nkh=%d nvh=%d state_rel=%.2e", nt, nkh, nvh, worst_state);
    check("gdn batch kernel", ok && worst <= GD_TOL && worst_state <= GD_TOL,
          std::max(worst, worst_state), extra);
}

static void test_gdn_batch_shim(int slot, int nt, uint64_t seed) {
    const int d = 128, nkh = 16, nvh = 32;
    const size_t qn = (size_t)nkh * d;
    const size_t vn = (size_t)nvh * d;
    const size_t sn = vn * d;
    const size_t qn_t = (size_t)nt * qn;
    const size_t vn_t = (size_t)nt * vn;
    const size_t gn_t = (size_t)nt * (size_t)nvh;
    std::vector<float> host_state(sn), ref_state;
    gen_f(host_state, sn, seed, 0.0f, 0.1f);
    ref_state = host_state;
    std::vector<float> hq, hk, hv, hg, hbeta, hout(vn_t), rout(vn_t);
    gen_f(hq, qn_t, seed + 1, 0.0f, 1.0f);
    gen_f(hk, qn_t, seed + 2, 0.0f, 1.0f);
    gen_f(hv, vn_t, seed + 3, 0.0f, 0.5f);
    gen_f(hg, gn_t, seed + 4, -0.3f, 0.2f);
    gen_f(hbeta, gn_t, seed + 5, 0.5f, 0.2f);
    int rc = qk_h_gdn_batch(slot, hq.data(), qn_t, hk.data(), qn_t, hv.data(), vn_t, hg.data(),
                            gn_t, hbeta.data(), gn_t, host_state.data(), sn, hout.data(),
                            vn_t, nt, d, nkh, nvh, 1);
    int ex = qk_h_gdn_export(slot, host_state.data(), sn);
    for (int t = 0; t < nt; ++t) {
        gdn_ref(hq.data() + (size_t)t * qn, hk.data() + (size_t)t * qn,
                hv.data() + (size_t)t * vn, hg.data() + (size_t)t * nvh,
                hbeta.data() + (size_t)t * nvh, ref_state.data(),
                rout.data() + (size_t)t * vn, d, nkh, nvh);
    }
    double worst = max_rel_err(hout, rout);
    double worst_state = max_rel_err(host_state, ref_state);
    char extra[112];
    snprintf(extra, sizeof(extra), "slot=%d nt=%d state_rel=%.2e", slot, nt, worst_state);
    check("gdn batch shim (device state export)", rc == 0 && ex > 0 && worst <= GD_TOL &&
              worst_state <= GD_TOL,
          std::max(worst, worst_state), extra);
}

static float gdn_exp_ref(float x) {
    if (x < -16.0f) x = -16.0f;
    if (x > 16.0f) x = 16.0f;
    const float y = x * 0.03125f;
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

static void gemv_q8_ref(int type, const std::vector<uint8_t>& w, int K, int N, const float* x,
                        float* y) {
    const int nb = K / 256;
    std::vector<uint8_t> act((size_t)nb * sizeof(qk_act_block));
    qk_pack_act_q8(x, K, act.data());
    const qk_act_block* ab = reinterpret_cast<const qk_act_block*>(act.data());
    const size_t rb = qk_row_bytes(type, K);
    std::vector<float> row((size_t)K);
    for (int n = 0; n < N; ++n) {
        dequant_row(type, w.data() + (size_t)n * rb, K, row.data());
        double s = 0.0;
        for (int b = 0; b < nb; ++b) {
            const double ad = (double)ab[b].d;
            for (int j = 0; j < 256; ++j) {
                s += (double)row[(size_t)b * 256 + j] * (ad * (double)ab[b].qs[j]);
            }
        }
        y[n] = (float)s;
    }
}

static void gdn_tail_ref(int ne, int nkh, int nvh, const float* cur, const float* g,
                         const float* beta, const float* conv_wt, const float* gamma, float eps,
                         const std::vector<uint8_t>& wq, const std::vector<uint8_t>& ws,
                         std::vector<float>& hist, std::vector<float>& state,
                         std::vector<float>& out, std::vector<float>& qkvz) {
    const int d = 128;
    const int kd = nkh * d;
    const int vd = nvh * d;
    const int ch = 2 * kd + vd;
    const int nqkv = 2 * kd + 2 * vd;
    qkvz.assign((size_t)nqkv, 0.0f);
    gemv_q8_ref(8, wq, ne, nqkv, cur, qkvz.data());
    std::vector<float> conv((size_t)ch);
    for (int c = 0; c < ch; ++c) {
        const float h0 = hist[c];
        const float h1 = hist[ch + c];
        const float h2 = hist[2 * ch + c];
        const float xv = qkvz[c];
        const float p0 = conv_wt[c] * h0;
        const float p1 = conv_wt[ch + c] * h1;
        const float p2 = conv_wt[2 * ch + c] * h2;
        const float p3 = conv_wt[3 * ch + c] * xv;
        const float acc = ((p0 + p1) + p2) + p3;
        const float e = gdn_exp_ref(-acc);
        conv[c] = acc / (1.0f + e);
        hist[c] = h1;
        hist[ch + c] = h2;
        hist[2 * ch + c] = xv;
    }
    std::vector<float> qn((size_t)kd), kn((size_t)kd);
    for (int r = 0; r < 2 * nkh; ++r) {
        const float* xr = conv.data() + (size_t)r * d;
        double s0 = 0.0, s1 = 0.0, s2 = 0.0, s3 = 0.0;
        for (int j = 0; j < d; j += 4) {
            s0 += (double)(xr[j] * xr[j]);
            s1 += (double)(xr[j + 1] * xr[j + 1]);
            s2 += (double)(xr[j + 2] * xr[j + 2]);
            s3 += (double)(xr[j + 3] * xr[j + 3]);
        }
        const double ss = (s0 + s1) + (s2 + s3);
        const float mean = (float)(ss / (double)d);
        const float rr = 1.0f / sqrtf(mean + eps / (float)d);
        const float sc = 1.0f / sqrtf((float)d);
        for (int j = 0; j < d; ++j) {
            const float o = (xr[j] * rr) * sc;
            if (r < nkh) {
                qn[(size_t)r * d + j] = o;
            } else {
                kn[(size_t)(r - nkh) * d + j] = o;
            }
        }
    }
    std::vector<float> gout((size_t)vd, 0.0f);
    gdn_ref(qn.data(), kn.data(), conv.data() + 2 * kd, g, beta, state.data(), gout.data(), d,
            nkh, nvh);
    std::vector<float> gated((size_t)vd);
    for (int hv = 0; hv < nvh; ++hv) {
        const float* xr = gout.data() + (size_t)hv * d;
        double s0 = 0.0, s1 = 0.0, s2 = 0.0, s3 = 0.0;
        for (int j = 0; j < d; j += 4) {
            s0 += (double)(xr[j] * xr[j]);
            s1 += (double)(xr[j + 1] * xr[j + 1]);
            s2 += (double)(xr[j + 2] * xr[j + 2]);
            s3 += (double)(xr[j + 3] * xr[j + 3]);
        }
        const float mean = (float)(((s0 + s1) + (s2 + s3)) / (double)d);
        const float rr = 1.0f / sqrtf(mean + eps);
        for (int j = 0; j < d; ++j) {
            const float z = qkvz[(size_t)ch + (size_t)hv * d + j];
            const float e = gdn_exp_ref(-z);
            const float sg = 1.0f / (1.0f + e);
            gated[(size_t)hv * d + j] = ((xr[j] * rr) * gamma[j]) * sg;
        }
    }
    out.assign((size_t)ne, 0.0f);
    gemv_q8_ref(8, ws, vd, ne, gated.data(), out.data());
}

static void test_gdn_pack_act(uint64_t seed) {
    const int K = 2048;
    std::vector<float> x;
    gen_f(x, K, seed, 0.0f, 1.0f);
    for (int i = 0; i < 256; ++i) x[(size_t)256 + i] = 0.0f;
    const int nb = K / 256;
    std::vector<uint8_t> act_host((size_t)nb * sizeof(qk_act_block)), act_dev(act_host.size());
    qk_pack_act_q8(x.data(), K, act_host.data());
    DevBuf dx, da;
    if (qk_alloc(&dx.p, (size_t)K * 4) || qk_alloc(&da.p, act_host.size())) {
        check("gdn pack act alloc", false, 0.0);
        return;
    }
    if (qk_upload(dx.p, x.data(), (size_t)K * 4)) {
        check("gdn pack act upload", false, 0.0);
        return;
    }
    int rc = qk_gdn_pack_act((const float*)(uintptr_t)dx.p, (void*)(uintptr_t)da.p, K);
    if (rc == 0) rc = qk_download(act_dev.data(), da.p, act_host.size());
    const bool same = rc == 0 && memcmp(act_host.data(), act_dev.data(), act_host.size()) == 0;
    check("gdn pack act (device == host bytes)", same, same ? 0.0 : 1.0, "K=2048");
}

static void test_gdn_tail_shim(int slot, uint64_t seed) {
    const int ne = 256, nkh = 4, nvh = 8;
    const int d = 128;
    const int kd = nkh * d, vd = nvh * d, ch = 2 * kd + vd;
    const int nqkv = 2 * kd + 2 * vd;
    const float eps = 1e-6f;
    std::vector<uint8_t> wq, ws;
    gen_weights(8, ne, nqkv, seed + 1, wq);
    gen_weights(8, vd, ne, seed + 2, ws);
    std::vector<float> cur, g, beta, wt, gamma, state, hist;
    gen_f(cur, ne, seed + 3, 0.0f, 1.0f);
    gen_f(g, nvh, seed + 4, -0.3f, 0.2f);
    gen_f(beta, nvh, seed + 5, 0.5f, 0.2f);
    gen_f(wt, 4 * ch, seed + 6, 0.0f, 0.5f);
    gen_f(gamma, d, seed + 7, 1.0f, 0.1f);
    gen_f(state, (size_t)vd * d, seed + 8, 0.0f, 0.1f);
    gen_f(hist, 3 * ch, seed + 9, 0.0f, 0.5f);
    std::vector<float> ref_state = state;
    std::vector<float> ref_hist = hist;
    DevBuf dwq, dws;
    if (qk_alloc(&dwq.p, wq.size()) || qk_alloc(&dws.p, ws.size())) {
        check("gdn tail alloc", false, 0.0);
        return;
    }
    if (qk_upload(dwq.p, wq.data(), wq.size()) || qk_upload(dws.p, ws.data(), ws.size())) {
        check("gdn tail upload", false, 0.0);
        return;
    }
    std::vector<float> out(ne, 0.0f), ref_out, qref;
    double worst = 0.0;
    for (int step = 0; step < 2; ++step) {
        int rc = qk_h_gdn_tail_prep(slot, 8, dwq.p, ne, nqkv, cur.data(), ne, 8, dws.p, vd, ne,
                                    wt.data(), 4 * ch, gamma.data(), d, state.data(),
                                    ref_state.size(), hist.data(), 3 * ch, nkh, nvh, eps,
                                    step == 0 ? 1 : 0);
        if (rc == 0) {
            rc = qk_h_gdn_tail_finish(slot, g.data(), nvh, beta.data(), nvh, state.data(),
                                      ref_state.size(), hist.data(), 3 * ch, out.data(), ne, nvh,
                                      eps);
        }
        if (rc == 0) rc = qk_h_gdn_hist_export(slot, hist.data(), 3 * ch) == 1 ? 0 : -1;
        gdn_tail_ref(ne, nkh, nvh, cur.data(), g.data(), beta.data(), wt.data(), gamma.data(), eps,
                     wq, ws, ref_hist, ref_state, ref_out, qref);
        const double e_out = max_rel_err(out, ref_out);
        const double e_hist = max_rel_err(hist, ref_hist);
        if (e_out > worst) worst = e_out;
        if (e_hist > worst) worst = e_hist;
        if (rc != 0 || e_out > 1e-4 || e_hist > 1e-4) {
            char extra[80];
            snprintf(extra, sizeof(extra), "step=%d rc=%d out_rel=%.2e hist_rel=%.2e", step, rc,
                     e_out, e_hist);
            check("gdn tail shim", false, worst, extra);
            return;
        }
    }
    check("gdn tail shim (prep+step+gate+ssm_out, hist export)", true, worst,
          "nkh=4 nvh=8 2 steps");
}

static void beta_ref(const std::vector<uint8_t>& bw, int ne, int nvh, const std::vector<float>& x,
                     const std::vector<float>& dt, const std::vector<float>& av,
                     std::vector<float>& g, std::vector<float>& beta) {
    g.assign((size_t)nvh, 0.0f);
    beta.assign((size_t)nvh, 0.0f);
    std::vector<float> logits((size_t)2 * nvh, 0.0f);
    gemv_q8_ref(8, bw, ne, 2 * nvh, x.data(), logits.data());
    for (int r = 0; r < 2 * nvh; ++r) {
        if (r < nvh) {
            beta[(size_t)r] = 1.0f / (1.0f + expf(-logits[(size_t)r]));
        } else {
            const int h = r - nvh;
            const float zz = logits[(size_t)r] + dt[(size_t)h];
            g[(size_t)h] = (zz > 20.0f ? zz : log1pf(expf(zz))) * av[(size_t)h];
        }
    }
}

static void test_gdn_tail_run(int slot, uint64_t seed) {
    const int ne = 256, nkh = 4, nvh = 8;
    const int d = 128;
    const int kd = nkh * d, vd = nvh * d, ch = 2 * kd + vd;
    const int nqkv = 2 * kd + 2 * vd;
    const float eps = 1e-6f;
    std::vector<uint8_t> wq, ws, wb;
    gen_weights(8, ne, nqkv, seed + 1, wq);
    gen_weights(8, vd, ne, seed + 2, ws);
    gen_weights(8, ne, 2 * nvh, seed + 12, wb);
    std::vector<float> cur, wt, gamma, state, hist, dt, av;
    gen_f(cur, ne, seed + 3, 0.0f, 1.0f);
    gen_f(wt, 4 * ch, seed + 6, 0.0f, 0.5f);
    gen_f(gamma, d, seed + 7, 1.0f, 0.1f);
    gen_f(state, (size_t)vd * d, seed + 8, 0.0f, 0.1f);
    gen_f(hist, 3 * ch, seed + 9, 0.0f, 0.5f);
    gen_f(dt, nvh, seed + 10, -2.0f, 2.0f);
    gen_f(av, nvh, seed + 11, -1.0f, 0.5f);
    std::vector<float> g, beta;
    beta_ref(wb, ne, nvh, cur, dt, av, g, beta);
    std::vector<float> ref_state = state;
    std::vector<float> ref_hist = hist;
    DevBuf dwq, dws, dwb;
    if (qk_alloc(&dwq.p, wq.size()) || qk_alloc(&dws.p, ws.size()) ||
        qk_alloc(&dwb.p, wb.size())) {
        check("gdn tail run alloc", false, 0.0);
        return;
    }
    if (qk_upload(dwq.p, wq.data(), wq.size()) || qk_upload(dws.p, ws.data(), ws.size()) ||
        qk_upload(dwb.p, wb.data(), wb.size())) {
        check("gdn tail run upload", false, 0.0);
        return;
    }
    std::vector<float> out(ne, 0.0f), ref_out, qref;
    double worst = 0.0;
    for (int step = 0; step < 2; ++step) {
        int rc = qk_h_gdn_tail_run(slot, 8, dwq.p, ne, nqkv, cur.data(), ne, 8, dwb.p, ne, 2 * nvh,
                                   dt.data(), nvh, av.data(), nvh, 8, dws.p, vd, ne, wt.data(),
                                   4 * ch, gamma.data(), d, state.data(), ref_state.size(),
                                   hist.data(), 3 * ch, nkh, nvh, eps, step == 0 ? 1 : 0,
                                   out.data(), ne);
        if (rc == 0) {
            const int hx = qk_h_gdn_hist_export(slot, hist.data(), 3 * ch);
            const int sx = qk_h_gdn_export(slot, state.data(), ref_state.size());
            if (hx != 1 || sx != 1) rc = -1;
        }
        gdn_tail_ref(ne, nkh, nvh, cur.data(), g.data(), beta.data(), wt.data(), gamma.data(), eps,
                     wq, ws, ref_hist, ref_state, ref_out, qref);
        const double e_out = max_rel_err(out, ref_out);
        const double e_hist = max_rel_err(hist, ref_hist);
        const double e_st = max_rel_err(state, ref_state);
        if (e_out > worst) worst = e_out;
        if (e_hist > worst) worst = e_hist;
        if (e_st > worst) worst = e_st;
        if (rc != 0 || e_out > 1e-4 || e_hist > 1e-4 || e_st > 1e-4) {
            char extra[128];
            snprintf(extra, sizeof(extra), "step=%d rc=%d out=%.2e hist=%.2e state=%.2e", step, rc,
                     e_out, e_hist, e_st);
            check("gdn tail run", false, worst, extra);
            return;
        }
    }
    check("gdn tail run (fused beta+prep+step+gate+ssm_out, 2 steps)", true, worst,
          "nkh=4 nvh=8");
    {
        const int nt = 3;
        std::vector<float> xb((size_t)nt * ne);
        gen_f(xb, (size_t)nt * ne, seed + 13, -1.0f, 1.0f);
        std::vector<float> gg((size_t)nt * nvh, 0.0f), bb((size_t)nt * nvh, 0.0f);
        int rc = qk_h_gdn_beta_batch(slot, 8, dwb.p, ne, 2 * nvh, dt.data(), nvh, av.data(), nvh,
                                     xb.data(), xb.size(), nt, gg.data(), gg.size(), bb.data(),
                                     bb.size());
        double berr = 0.0;
        for (int t = 0; t < nt; ++t) {
            std::vector<float> x1(xb.begin() + (size_t)t * ne, xb.begin() + (size_t)(t + 1) * ne);
            std::vector<float> g1, b1;
            beta_ref(wb, ne, nvh, x1, dt, av, g1, b1);
            for (int h = 0; h < nvh; ++h) {
                const double e1 = fabs((double)gg[(size_t)t * nvh + h] - (double)g1[(size_t)h]) /
                                  (1.0 + fabs((double)g1[(size_t)h]));
                const double e2 = fabs((double)bb[(size_t)t * nvh + h] - (double)b1[(size_t)h]) /
                                  (1.0 + fabs((double)b1[(size_t)h]));
                if (e1 > berr) berr = e1;
                if (e2 > berr) berr = e2;
            }
        }
        char extra[96];
        snprintf(extra, sizeof(extra), "nt=%d rel=%.2e rc=%d", nt, berr, rc);
        check("gdn beta batch (device == ref)", rc == 0 && berr < 1e-4, berr, extra);
    }
}

static void make_mask(std::vector<uint8_t>& m, int n_kv, int kind, uint64_t seed) {
    m.assign((size_t)n_kv, 0);
    std::mt19937_64 rng(seed);
    if (kind == 0) {
        for (int i = 0; i < n_kv; ++i) m[i] = 1;
    } else if (kind == 1) {
        std::uniform_real_distribution<float> u(0.0f, 1.0f);
        for (int i = 0; i < n_kv; ++i) m[i] = u(rng) < 0.25f ? 1 : 0;
        m[n_kv - 1] = 1;
    } else if (kind == 2) {
        const int n_pool = n_kv / 4;
        for (int b = 0; b < n_pool; ++b) {
            if (b % 3 != 1) {
                for (int c = 0; c < 4; ++c) m[(size_t)b * 4 + c] = 1;
            }
        }
        for (int t = n_pool * 4; t < n_kv; ++t) m[t] = 1;
    } else if (kind == 3) {
        m[(size_t)(n_kv / 2)] = 1;
    } else if (kind == 4) {
        for (int i = 0; i < n_kv; ++i) m[i] = 0;
    }
}

static void test_attn_kernel(int n_head, int n_head_kv, int head_dim, int n_kv, size_t stride,
                             size_t k_base, size_t v_base, int mask_kind, uint64_t seed) {
    const size_t qn = (size_t)n_head * head_dim;
    const size_t kvn = (size_t)n_kv * stride;
    std::vector<float> hq, hkv(kvn), hallowed, hout(qn);
    gen_f(hq, qn, seed, 0.0f, 1.0f);
    gen_f(hkv, kvn, seed + 7, 0.0f, 0.5f);
    std::vector<uint8_t> hmask;
    make_mask(hmask, n_kv, mask_kind, seed + 13);
    hallowed.resize((size_t)n_kv);
    for (int i = 0; i < n_kv; ++i) hallowed[i] = (float)hmask[i];
    const float kq_scale = 1.0f / sqrtf((float)head_dim);

    DevBuf dq, dkv, dall, dout, dsc;
    if (qk_alloc(&dq.p, qn * 4) || qk_alloc(&dkv.p, kvn * 4) || qk_alloc(&dall.p, n_kv) ||
        qk_alloc(&dout.p, qn * 4) || qk_alloc(&dsc.p, (size_t)n_head * n_kv * 4)) {
        check("attn alloc", false, 0.0);
        return;
    }
    qk_upload(dq.p, hq.data(), qn * 4);
    qk_upload(dkv.p, hkv.data(), kvn * 4);
    qk_upload(dall.p, hmask.data(), (size_t)n_kv);
    int rc = qk_attn_token((const float*)(uintptr_t)dq.p, (const float*)(uintptr_t)dkv.p, n_kv,
                           (const uint8_t*)(uintptr_t)dall.p, n_head, n_head_kv, head_dim,
                           kq_scale, stride, k_base, v_base, (float*)(uintptr_t)dout.p,
                           (float*)(uintptr_t)dsc.p);
    if (rc != 0 || qk_sync() != 0) {
        check("attn kernel", false, 0.0, "launch failed");
        return;
    }
    qk_download(hout.data(), dout.p, qn * 4);
    std::vector<float> rout(qn);
    attn_ref(hq.data(), hkv.data(), n_kv, hmask.data(), n_head, n_head_kv, head_dim, kq_scale,
             stride, k_base, v_base, rout.data(), NULL);
    double rel = max_rel_err(hout, rout);
    char name[64], extra[128];
    snprintf(name, sizeof(name), "attn kernel h=%d/%d d=%d nkv=%d m=%d", n_head, n_head_kv, head_dim,
             n_kv, mask_kind);
    snprintf(extra, sizeof(extra), "stride=%zu kbase=%zu base=%zu", stride, k_base, v_base);
    check(name, rel <= AT_TOL, rel, extra);

    if (mask_kind == 3) {
        double maxd = 0.0;
        for (int h = 0; h < n_head; ++h) {
            const int kh = h / (n_head / n_head_kv);
            const float* vcell = hkv.data() + (size_t)(n_kv / 2) * stride + v_base +
                                 (size_t)kh * head_dim;
            for (int i = 0; i < head_dim; ++i) {
                maxd = std::max(maxd, (double)fabs(hout[(size_t)h * head_dim + i] - vcell[i]));
            }
        }
        check("attn single-allowed equals V cell", maxd <= 1e-5, maxd);
    }
    if (mask_kind == 4) {
        double maxd = 0.0;
        for (int h = 0; h < n_head; ++h) {
            const int kh = h / (n_head / n_head_kv);
            std::vector<double> mean((size_t)head_dim, 0.0);
            for (int t = 0; t < n_kv; ++t)
                for (int i = 0; i < head_dim; ++i)
                    mean[i] += hkv[(size_t)t * stride + v_base + (size_t)kh * head_dim + i];
            for (int i = 0; i < head_dim; ++i) {
                mean[i] /= n_kv;
                maxd = std::max(maxd, fabs((double)hout[(size_t)h * head_dim + i] - mean[i]));
            }
        }
        check("attn all-masked uniform", maxd <= 1e-5, maxd);
    }
}

static void test_attn_shim_incremental(int slot, int n_head, int n_head_kv, int head_dim,
                                       int n_tokens, uint64_t seed) {
    const size_t qn = (size_t)n_head * head_dim;
    const size_t kvlay = (size_t)2 * n_head_kv * head_dim;
    const size_t n_layers = 10;
    const size_t stride = n_layers * kvlay;
    const size_t k_base = (size_t)slot * kvlay;
    const size_t v_base = k_base + (size_t)n_head_kv * head_dim;
    const size_t max_tok = (size_t)n_tokens + 4;
    std::vector<float> hkv(max_tok * stride, 0.0f);
    std::vector<float> hq(qn), hout(qn);
    const float kq_scale = 1.0f / sqrtf((float)head_dim);
    double worst = 0.0;
    bool ok = true;
    for (int t = 0; t < n_tokens; ++t) {
        std::vector<float> noise;
        gen_f(noise, stride, seed + 1000 + t, 0.0f, 0.5f);
        for (size_t i = 0; i < stride; ++i) hkv[(size_t)t * stride + i] = noise[i];
        gen_f(hq, qn, seed + 2000 + t, 0.0f, 1.0f);
        std::vector<uint8_t> hmask;
        make_mask(hmask, t + 1, 2, seed + 3000 + t);
        int rc = qk_h_attn(slot, hq.data(), qn, hkv.data(), hkv.size(), t + 1, hmask.data(),
                           hmask.size(), n_head, n_head_kv, head_dim, kq_scale, stride, k_base,
                           v_base, hout.data(), qn, t == 0 ? 1 : 0);
        if (rc != 0) {
            ok = false;
            break;
        }
        std::vector<float> rout(qn);
        attn_ref(hq.data(), hkv.data(), t + 1, hmask.data(), n_head, n_head_kv, head_dim,
                 kq_scale, stride, k_base, v_base, rout.data(), NULL);
        worst = std::max(worst, max_rel_err(hout, rout));
    }
    char extra[128];
    snprintf(extra, sizeof(extra), "slot=%d nkv=%d hd=%d", slot, n_tokens, head_dim);
    check("attn shim (incremental kv upload)", ok && worst <= AT_TOL, worst, extra);
}


static void test_attn_batch_kernel(int n_head, int n_head_kv, int head_dim, int n_tokens, int n_kv0,
                                   size_t stride, size_t k_base, size_t v_base, int make_kind,
                                   uint64_t seed) {
    const int n_kv_max = n_kv0 + n_tokens;
    const size_t qn = (size_t)n_tokens * n_head * head_dim;
    const size_t kvn = (size_t)n_kv_max * stride;
    const float kq_scale = 1.0f / sqrtf((float)head_dim);
    std::vector<float> q, kv, out(qn, 0.0f);
    gen_f(q, qn, seed, 0.0f, 1.0f);
    gen_f(kv, kvn, seed + 1, 0.0f, 0.5f);
    const int mask_stride = n_kv_max;
    std::vector<uint8_t> mask((size_t)n_tokens * mask_stride, 0);
    for (int t = 0; t < n_tokens; ++t) {
        const int n_kv = n_kv0 + t + 1;
        std::vector<uint8_t> row;
        make_mask(row, n_kv, make_kind, seed + 77 + t);
        for (int c = 0; c < n_kv; ++c) mask[(size_t)t * mask_stride + c] = row[c];
    }
    DevBuf dq, dkv, dm, dout;
    bool ok = true;
    if (qk_alloc(&dq.p, q.size() * 4) || qk_alloc(&dkv.p, kv.size() * 4) ||
        qk_alloc(&dm.p, mask.size()) || qk_alloc(&dout.p, out.size() * 4)) {
        check("attn_batch alloc", false, 0.0);
        return;
    }
    qk_upload(dq.p, q.data(), q.size() * 4);
    qk_upload(dkv.p, kv.data(), kv.size() * 4);
    qk_upload(dm.p, mask.data(), mask.size());
    int rc = qk_attn_batch((const float*)(uintptr_t)dq.p, (const float*)(uintptr_t)dkv.p, n_kv0,
                           n_tokens, (const uint8_t*)(uintptr_t)dm.p, mask_stride, n_head,
                           n_head_kv, head_dim, kq_scale, stride, k_base, v_base,
                           (float*)(uintptr_t)dout.p);
    if (rc != 0 || qk_sync() != 0) ok = false;
    qk_download(out.data(), dout.p, out.size() * 4);
    double worst = 0.0;
    std::vector<float> ref((size_t)n_head * head_dim);
    for (int t = 0; t < n_tokens && ok; ++t) {
        const int n_kv = n_kv0 + t + 1;
        attn_ref(q.data() + (size_t)t * n_head * head_dim, kv.data(), n_kv,
                 mask.data() + (size_t)t * mask_stride, n_head, n_head_kv, head_dim, kq_scale,
                 stride, k_base, v_base, ref.data(), NULL);
        double scale = 1e-6;
        for (float v : ref) scale = std::max(scale, (double)fabs(v));
        for (size_t i = 0; i < ref.size(); ++i) {
            const double a = out[(size_t)t * n_head * head_dim + i];
            const double d = fabs(a - (double)ref[i]) / scale;
            if (d > worst) worst = d;
        }
    }
    char extra[128];
    snprintf(extra, sizeof(extra), "heads=%d/%d hd=%d T=%d n_kv0=%d kind=%d", n_head, n_head_kv,
             head_dim, n_tokens, n_kv0, make_kind);
    check("attn_batch kernel", ok && worst <= AT_TOL, worst, extra);
}

static void test_attn_batch_compact_kernel(int n_head, int n_head_kv, int head_dim, int n_tokens,
                                           int n_kv0, size_t stride, size_t k_base, size_t v_base,
                                           int make_kind, uint64_t seed) {
    const int n_kv_max = n_kv0 + n_tokens;
    const size_t qn = (size_t)n_tokens * n_head * head_dim;
    const size_t kvn = (size_t)n_kv_max * stride;
    const float kq_scale = 1.0f / sqrtf((float)head_dim);
    std::vector<float> q, kv, out(qn, 0.0f);
    gen_f(q, qn, seed, 0.0f, 1.0f);
    gen_f(kv, kvn, seed + 1, 0.0f, 0.5f);
    const int mask_stride = n_kv_max;
    std::vector<uint8_t> mask((size_t)n_tokens * mask_stride, 0);
    for (int t = 0; t < n_tokens; ++t) {
        const int n_kv = n_kv0 + t + 1;
        std::vector<uint8_t> row;
        make_mask(row, n_kv, make_kind, seed + 177 + t);
        for (int c = 0; c < n_kv; ++c) mask[(size_t)t * mask_stride + c] = row[c];
    }
    DevBuf dq, dkv, dm, dout, dcells, dcounts;
    bool ok = true;
    if (qk_alloc(&dq.p, q.size() * 4) || qk_alloc(&dkv.p, kv.size() * 4) ||
        qk_alloc(&dm.p, mask.size()) || qk_alloc(&dout.p, out.size() * 4) ||
        qk_alloc(&dcells.p, (size_t)n_tokens * mask_stride * sizeof(int)) ||
        qk_alloc(&dcounts.p, (size_t)n_tokens * sizeof(int))) {
        check("attn_batch_compact alloc", false, 0.0);
        return;
    }
    qk_upload(dq.p, q.data(), q.size() * 4);
    qk_upload(dkv.p, kv.data(), kv.size() * 4);
    qk_upload(dm.p, mask.data(), mask.size());
    int rc = qk_attn_batch_compact(
        (const float*)(uintptr_t)dq.p, (const float*)(uintptr_t)dkv.p, n_kv0, n_tokens,
        (const uint8_t*)(uintptr_t)dm.p, mask_stride, n_head, n_head_kv, head_dim, kq_scale,
        stride, k_base, v_base, (int*)(uintptr_t)dcells.p, mask_stride,
        (int*)(uintptr_t)dcounts.p, (float*)(uintptr_t)dout.p);
    if (rc != 0 || qk_sync() != 0) ok = false;
    qk_download(out.data(), dout.p, out.size() * 4);
    double worst = 0.0;
    std::vector<float> ref((size_t)n_head * head_dim);
    for (int t = 0; t < n_tokens && ok; ++t) {
        const int n_kv = n_kv0 + t + 1;
        attn_ref(q.data() + (size_t)t * n_head * head_dim, kv.data(), n_kv,
                 mask.data() + (size_t)t * mask_stride, n_head, n_head_kv, head_dim, kq_scale,
                 stride, k_base, v_base, ref.data(), NULL);
        double scale = 1e-6;
        for (float v : ref) scale = std::max(scale, (double)fabs(v));
        for (size_t i = 0; i < ref.size(); ++i) {
            const double a = out[(size_t)t * n_head * head_dim + i];
            const double d = fabs(a - (double)ref[i]) / scale;
            if (d > worst) worst = d;
        }
    }
    char extra[128];
    snprintf(extra, sizeof(extra), "compact heads=%d/%d hd=%d T=%d n_kv0=%d kind=%d", n_head,
             n_head_kv, head_dim, n_tokens, n_kv0, make_kind);
    check("attn_batch_compact kernel", ok && worst <= AT_TOL, worst, extra);
}

static void test_attn_batch_shim(int slot, int n_head, int n_head_kv, int head_dim, int n_kv0,
                                 int t0, int t1, uint64_t seed, int q8) {
    const size_t kvlay = (size_t)2 * n_head_kv * head_dim;
    const size_t n_layers = 10;
    const size_t stride = n_layers * kvlay;
    const size_t k_base = (size_t)slot * kvlay;
    const size_t v_base = k_base + (size_t)n_head_kv * head_dim;
    const int n_tok = t0 + t1;
    const int n_kv_max = n_kv0 + n_tok;
    const int mask_stride = n_kv_max;
    const size_t qn = (size_t)n_tok * n_head * head_dim;
    const float kq_scale = 1.0f / sqrtf((float)head_dim);
    const size_t max_tok = (size_t)n_kv_max + 2;
    std::vector<float> hkv(max_tok * stride, 0.0f);
    {
        std::vector<float> noise;
        gen_f(noise, (size_t)n_kv_max * stride, seed + 5, 0.0f, 0.5f);
        for (size_t i = 0; i < noise.size(); ++i) hkv[i] = noise[i];
    }
    std::vector<float> hq, hout(qn, 0.0f);
    gen_f(hq, qn, seed + 6, 0.0f, 1.0f);
    std::vector<uint8_t> mask((size_t)n_tok * mask_stride, 0);
    for (int t = 0; t < n_tok; ++t) {
        const int n_kv = n_kv0 + t + 1;
        std::vector<uint8_t> row;
        make_mask(row, n_kv, 2, seed + 88 + t);
        for (int c = 0; c < n_kv; ++c) mask[(size_t)t * mask_stride + c] = row[c];
    }
    bool ok = true;
    qk_attn_set_q8(q8);
    int rc = qk_h_attn_batch(slot, hq.data(), hq.size(), hkv.data(), hkv.size(), n_kv0, t0,
                             mask.data(), mask.size(), mask_stride, n_head, n_head_kv, head_dim,
                             kq_scale, stride, k_base, v_base, hout.data(), hout.size(), 1);
    if (rc != 0) ok = false;
    if (ok) {
        rc = qk_h_attn_batch(slot, hq.data() + (size_t)t0 * n_head * head_dim,
                             hq.size() - (size_t)t0 * n_head * head_dim, hkv.data(), hkv.size(),
                             n_kv0 + t0, t1, mask.data() + (size_t)t0 * mask_stride,
                             mask.size() - (size_t)t0 * mask_stride, mask_stride, n_head,
                             n_head_kv, head_dim, kq_scale, stride, k_base, v_base,
                             hout.data() + (size_t)t0 * n_head * head_dim,
                             hout.size() - (size_t)t0 * n_head * head_dim, 0);
        if (rc != 0) ok = false;
    }
    double worst = 0.0;
    std::vector<float> ref((size_t)n_head * head_dim);
    for (int t = 0; t < n_tok && ok; ++t) {
        const int n_kv = n_kv0 + t + 1;
        attn_ref(hq.data() + (size_t)t * n_head * head_dim, hkv.data(), n_kv,
                 mask.data() + (size_t)t * mask_stride, n_head, n_head_kv, head_dim, kq_scale,
                 stride, k_base, v_base, ref.data(), NULL);
        double scale = 1e-6;
        for (float v : ref) scale = std::max(scale, (double)fabs(v));
        for (size_t i = 0; i < ref.size(); ++i) {
            const double a = hout[(size_t)t * n_head * head_dim + i];
            const double d = fabs(a - (double)ref[i]) / scale;
            if (d > worst) worst = d;
        }
    }
    char extra[128];
    snprintf(extra, sizeof(extra), "slot=%d T=%d+%d n_kv0=%d hd=%d q8=%d", slot, t0, t1, n_kv0,
             head_dim, q8);
    const double tol = q8 ? 2.0e-2 : AT_TOL;
    check(q8 ? "attn_batch shim q8 kv" : "attn_batch shim (incremental kv upload)",
          ok && worst <= tol, worst, extra);
    qk_attn_set_q8(0);
}

static void test_attn_batch_compact_q8_kernel(int n_head, int n_head_kv, int head_dim,
                                              int n_tokens, int n_kv0, size_t stride,
                                              size_t k_base, size_t v_base, int make_kind,
                                              uint64_t seed) {
    const int n_kv_max = n_kv0 + n_tokens;
    const size_t qn = (size_t)n_tokens * n_head * head_dim;
    const size_t kvn = (size_t)n_kv_max * stride;
    const float kq_scale = 1.0f / sqrtf((float)head_dim);
    std::vector<float> q, kv, out(qn, 0.0f);
    gen_f(q, qn, seed, 0.0f, 1.0f);
    gen_f(kv, kvn, seed + 1, 0.0f, 0.5f);
    const int mask_stride = n_kv_max;
    std::vector<uint8_t> mask((size_t)n_tokens * mask_stride, 0);
    for (int t = 0; t < n_tokens; ++t) {
        const int n_kv = n_kv0 + t + 1;
        std::vector<uint8_t> row;
        make_mask(row, n_kv, make_kind, seed + 177 + t);
        for (int c = 0; c < n_kv; ++c) mask[(size_t)t * mask_stride + c] = row[c];
    }
    DevBuf dq, dkv, dq8, dsc, dm, dout, dcells, dcounts;
    bool ok = true;
    if (qk_alloc(&dq.p, q.size() * 4) || qk_alloc(&dkv.p, kv.size() * 4) ||
        qk_alloc(&dq8.p, (size_t)n_kv_max * stride) ||
        qk_alloc(&dsc.p, (size_t)n_kv_max * (stride / 32) * 4) || qk_alloc(&dm.p, mask.size()) ||
        qk_alloc(&dout.p, out.size() * 4) ||
        qk_alloc(&dcells.p, (size_t)n_tokens * mask_stride * sizeof(int)) ||
        qk_alloc(&dcounts.p, (size_t)n_tokens * sizeof(int))) {
        check("attn_batch_compact q8 alloc", false, 0.0);
        return;
    }
    qk_upload(dq.p, q.data(), q.size() * 4);
    qk_upload(dkv.p, kv.data(), kv.size() * 4);
    qk_upload(dm.p, mask.data(), mask.size());
    int rc = qk_kv_quant8((const float*)(uintptr_t)dkv.p, (int8_t*)(uintptr_t)dq8.p,
                          (float*)(uintptr_t)dsc.p, n_kv_max, (int)stride);
    if (rc != 0) ok = false;
    if (ok) rc = qk_attn_batch_compact_q8(
        (const float*)(uintptr_t)dq.p, (const int8_t*)(uintptr_t)dq8.p,
        (const float*)(uintptr_t)dsc.p, n_kv0, n_tokens, (const uint8_t*)(uintptr_t)dm.p,
        mask_stride, n_head, n_head_kv, head_dim, kq_scale, stride, k_base, v_base,
        (int*)(uintptr_t)dcells.p, mask_stride, (int*)(uintptr_t)dcounts.p,
        (float*)(uintptr_t)dout.p);
    if (rc != 0 || qk_sync() != 0) ok = false;
    qk_download(out.data(), dout.p, out.size() * 4);
    double worst = 0.0;
    std::vector<float> ref((size_t)n_head * head_dim);
    for (int t = 0; t < n_tokens && ok; ++t) {
        const int n_kv = n_kv0 + t + 1;
        attn_ref(q.data() + (size_t)t * n_head * head_dim, kv.data(), n_kv,
                 mask.data() + (size_t)t * mask_stride, n_head, n_head_kv, head_dim, kq_scale,
                 stride, k_base, v_base, ref.data(), NULL);
        double scale = 1e-6;
        for (float v : ref) scale = std::max(scale, (double)fabs(v));
        for (size_t i = 0; i < ref.size(); ++i) {
            const double a = out[(size_t)t * n_head * head_dim + i];
            const double d = fabs(a - (double)ref[i]) / scale;
            if (d > worst) worst = d;
        }
    }
    char extra[128];
    snprintf(extra, sizeof(extra), "q8 heads=%d/%d hd=%d T=%d n_kv0=%d kind=%d", n_head, n_head_kv,
             head_dim, n_tokens, n_kv0, make_kind);
    check("attn_batch_compact q8 kernel", ok && worst <= 2.0e-2, worst, extra);
}

static void test_vectors() {
    for (int c = 0; c < 3; ++c) {
        const int n = c == 0 ? 128 : (c == 1 ? 256 : 2048);
        const int rows = c == 0 ? 32 : (c == 1 ? 16 : 4);
        const float eps = 1e-6f;
        std::vector<float> x, w, hout((size_t)n * rows);
        gen_f(x, (size_t)n * rows, 0x111 + c, 0.0f, 1.3f);
        gen_f(w, n, 0x222 + c, 1.0f, 0.2f);
        DevBuf dx, dw, dout;
        qk_alloc(&dx.p, x.size() * 4);
        qk_alloc(&dw.p, (size_t)n * 4);
        qk_alloc(&dout.p, hout.size() * 4);
        qk_upload(dx.p, x.data(), x.size() * 4);
        qk_upload(dw.p, w.data(), (size_t)n * 4);
        int rc = qk_rmsnorm((const float*)(uintptr_t)dx.p, (const float*)(uintptr_t)dw.p, eps,
                            (float*)(uintptr_t)dout.p, n, rows);
        qk_sync();
        qk_download(hout.data(), dout.p, hout.size() * 4);
        std::vector<float> ref(hout.size());
        rmsnorm_ref(x.data(), w.data(), eps, ref.data(), n, rows);
        char name[64];
        snprintf(name, sizeof(name), "rmsnorm kernel n=%d rows=%d", n, rows);
        check(name, rc == 0 && max_rel_err(hout, ref) <= VEC_TOL, max_rel_err(hout, ref));

        std::vector<float> hout2(hout.size());
        int rc2 = qk_h_rmsnorm(x.data(), x.size(), w.data(), n, eps, hout2.data(), hout2.size(), n,
                               rows);
        snprintf(name, sizeof(name), "rmsnorm shim n=%d rows=%d", n, rows);
        check(name, rc2 == 0 && max_rel_err(hout2, ref) <= VEC_TOL, max_rel_err(hout2, ref));

        rc = qk_l2norm((const float*)(uintptr_t)dx.p, eps, (float*)(uintptr_t)dout.p, n, rows);
        qk_sync();
        qk_download(hout.data(), dout.p, hout.size() * 4);
        l2norm_ref(x.data(), eps, ref.data(), n, rows);
        snprintf(name, sizeof(name), "l2norm kernel n=%d rows=%d", n, rows);
        check(name, rc == 0 && max_rel_err(hout, ref) <= VEC_TOL, max_rel_err(hout, ref));

        rc2 = qk_h_l2norm(x.data(), x.size(), eps, hout2.data(), hout2.size(), n, rows);
        snprintf(name, sizeof(name), "l2norm shim n=%d rows=%d", n, rows);
        check(name, rc2 == 0 && max_rel_err(hout2, ref) <= VEC_TOL, max_rel_err(hout2, ref));
    }

    for (int c = 0; c < 2; ++c) {
        const int hd = c == 0 ? 256 : 128;
        const int nrot = 64;
        const int rows = c == 0 ? 16 : 4;
        const int half = nrot / 2;
        std::vector<float> x, cv, sv, hout((size_t)hd * rows);
        gen_f(x, (size_t)hd * rows, 0x333 + c, 0.0f, 1.0f);
        gen_f(cv, half, 0x444 + c, 0.0f, 1.0f);
        gen_f(sv, half, 0x555 + c, 0.0f, 1.0f);
        DevBuf dx, dc, ds, dout;
        qk_alloc(&dx.p, x.size() * 4);
        qk_alloc(&dc.p, half * 4);
        qk_alloc(&ds.p, half * 4);
        qk_alloc(&dout.p, hout.size() * 4);
        qk_upload(dx.p, x.data(), x.size() * 4);
        qk_upload(dc.p, cv.data(), half * 4);
        qk_upload(ds.p, sv.data(), half * 4);
        int rc = qk_rope((const float*)(uintptr_t)dx.p, (const float*)(uintptr_t)dc.p,
                         (const float*)(uintptr_t)ds.p, (float*)(uintptr_t)dout.p, hd, nrot, rows);
        qk_sync();
        qk_download(hout.data(), dout.p, hout.size() * 4);
        std::vector<float> ref(hout.size());
        rope_ref(x.data(), cv.data(), sv.data(), ref.data(), hd, nrot, rows);
        char name[64];
        snprintf(name, sizeof(name), "rope kernel hd=%d rot=%d rows=%d", hd, nrot, rows);
        check(name, rc == 0 && max_rel_err(hout, ref) <= VEC_TOL, max_rel_err(hout, ref));
        std::vector<float> hout2(hout.size());
        int rc2 = qk_h_rope(x.data(), x.size(), cv.data(), half, sv.data(), half, hout2.data(),
                            hout2.size(), hd, nrot, rows);
        snprintf(name, sizeof(name), "rope shim hd=%d rot=%d rows=%d", hd, nrot, rows);
        check(name, rc2 == 0 && max_rel_err(hout2, ref) <= VEC_TOL, max_rel_err(hout2, ref));
    }
}

static void test_validation() {
    int bad = 0;
    float dummy[256] = {0};
    uint8_t mask[4] = {1, 1, 1, 1};
    if (qk_gdn_step(NULL, dummy, dummy, dummy, dummy, dummy, dummy, 128, 16, 32) >= 0) bad++;
    if (qk_gdn_step(dummy, dummy, dummy, dummy, dummy, dummy, dummy, 0, 16, 32) >= 0) bad++;
    if (qk_attn_token(dummy, dummy, 4, mask, 16, 3, 256, 0.0625f, 1024, 0, 512, dummy, dummy) >= 0)
        bad++;
    if (qk_attn_token(dummy, dummy, 0, mask, 16, 2, 256, 0.0625f, 1024, 0, 512, dummy, dummy) >= 0)
        bad++;
    if (qk_rmsnorm(dummy, dummy, 1e-6f, dummy, 0, 1) >= 0) bad++;
    if (qk_l2norm(NULL, 1e-6f, dummy, 128, 1) >= 0) bad++;
    if (qk_rope(dummy, dummy, dummy, dummy, 256, 63, 1) >= 0) bad++;
    if (qk_h_gdn(99, dummy, 8, dummy, 8, dummy, 8, dummy, 8, dummy, 8, dummy, 8, dummy, 8, 1, 1, 1,
                 0) >= 0)
        bad++;
    if (qk_h_attn(-1, dummy, 8, dummy, 8, 1, mask, 1, 1, 1, 8, 0.1f, 8, 0, 4, dummy, 8, 0) >= 0)
        bad++;
    char extra[48];
    snprintf(extra, sizeof(extra), "bad=%d", bad);
    check("phase2 argument validation", bad == 0, 0.0, extra);
}

static void bench_phase2() {
    printf("== phase2 benchmarks (GTX 1080 sm_61) ==\n");
    {
        const int d = 128, nkh = 16, nvh = 32;
        const size_t qn = (size_t)nkh * d, vn = (size_t)nvh * d, sn = vn * d;
        std::vector<float> q, k, v, g(nvh, -0.1f), b(nvh, 0.5f), out(vn), state(sn, 0.0f);
        gen_f(q, qn, 1, 0.0f, 1.0f);
        gen_f(k, qn, 2, 0.0f, 1.0f);
        gen_f(v, vn, 3, 0.0f, 1.0f);
        DevBuf dq, dk, dv, dg, db, ds, dout;
        qk_alloc(&dq.p, qn * 4);
        qk_alloc(&dk.p, qn * 4);
        qk_alloc(&dv.p, vn * 4);
        qk_alloc(&dg.p, nvh * 4);
        qk_alloc(&db.p, nvh * 4);
        qk_alloc(&ds.p, sn * 4);
        qk_alloc(&dout.p, vn * 4);
        qk_upload(dq.p, q.data(), qn * 4);
        qk_upload(dk.p, k.data(), qn * 4);
        qk_upload(dv.p, v.data(), vn * 4);
        qk_upload(dg.p, g.data(), nvh * 4);
        qk_upload(db.p, b.data(), nvh * 4);
        qk_upload(ds.p, state.data(), sn * 4);
        const int iters = 300;
        for (int i = 0; i < 5; ++i)
            qk_gdn_step((const float*)(uintptr_t)dq.p, (const float*)(uintptr_t)dk.p,
                        (const float*)(uintptr_t)dv.p, (const float*)(uintptr_t)dg.p,
                        (const float*)(uintptr_t)db.p, (float*)(uintptr_t)ds.p,
                        (float*)(uintptr_t)dout.p, d, nkh, nvh);
        qk_sync();
        double t0 = now_s();
        for (int i = 0; i < iters; ++i)
            qk_gdn_step((const float*)(uintptr_t)dq.p, (const float*)(uintptr_t)dk.p,
                        (const float*)(uintptr_t)dv.p, (const float*)(uintptr_t)dg.p,
                        (const float*)(uintptr_t)db.p, (float*)(uintptr_t)ds.p,
                        (float*)(uintptr_t)dout.p, d, nkh, nvh);
        qk_sync();
        double us = (now_s() - t0) / iters * 1e6;
        double bytes = (double)sn * 4 * 2 + (double)(2 * qn + vn + 2 * nvh + vn) * 4;
        printf("gdn_step d=128 nvh=32: %.2f us/layer  %.1f GB/s  (state %.2f MB)\n", us,
               bytes / (us * 1e-6) / 1e9, (double)sn * 4 / 1e6);

        double t1 = now_s();
        const int shim_iters = 100;
        for (int i = 0; i < shim_iters; ++i)
            qk_h_gdn(1, q.data(), qn, k.data(), qn, v.data(), vn, g.data(), nvh, b.data(), nvh,
                     state.data(), sn, out.data(), vn, d, nkh, nvh, 0);
        double us2 = (now_s() - t1) / shim_iters * 1e6;
        printf("gdn shim (q/k/v/g/beta upload + out download, device state resident): %.2f us/layer\n",
               us2);
        for (int nt = 64; nt <= 256; nt *= 4) {
            const size_t qn_t = (size_t)nt * qn;
            const size_t vn_t = (size_t)nt * vn;
            const size_t gn_t = (size_t)nt * (size_t)nvh;
            std::vector<float> bq, bk, bv, bg(gn_t, -0.1f), bb(gn_t, 0.5f), bout(vn_t);
            gen_f(bq, qn_t, 11, 0.0f, 1.0f);
            gen_f(bk, qn_t, 12, 0.0f, 1.0f);
            gen_f(bv, vn_t, 13, 0.0f, 1.0f);
            DevBuf bdq, bdk, bdv, bdg, bdb, bdout;
            qk_alloc(&bdq.p, qn_t * 4);
            qk_alloc(&bdk.p, qn_t * 4);
            qk_alloc(&bdv.p, vn_t * 4);
            qk_alloc(&bdg.p, gn_t * 4);
            qk_alloc(&bdb.p, gn_t * 4);
            qk_alloc(&bdout.p, vn_t * 4);
            qk_upload(bdq.p, bq.data(), qn_t * 4);
            qk_upload(bdk.p, bk.data(), qn_t * 4);
            qk_upload(bdv.p, bv.data(), vn_t * 4);
            qk_upload(bdg.p, bg.data(), gn_t * 4);
            qk_upload(bdb.p, bb.data(), gn_t * 4);
            const int b_iters = 100;
            for (int i = 0; i < 5; ++i)
                qk_gdn_batch((const float*)(uintptr_t)bdq.p, (const float*)(uintptr_t)bdk.p,
                             (const float*)(uintptr_t)bdv.p, (const float*)(uintptr_t)bdg.p,
                             (const float*)(uintptr_t)bdb.p, (float*)(uintptr_t)ds.p,
                             (float*)(uintptr_t)bdout.p, nt, d, nkh, nvh);
            qk_sync();
            double tb = now_s();
            for (int i = 0; i < b_iters; ++i)
                qk_gdn_batch((const float*)(uintptr_t)bdq.p, (const float*)(uintptr_t)bdk.p,
                             (const float*)(uintptr_t)bdv.p, (const float*)(uintptr_t)bdg.p,
                             (const float*)(uintptr_t)bdb.p, (float*)(uintptr_t)ds.p,
                             (float*)(uintptr_t)bdout.p, nt, d, nkh, nvh);
            qk_sync();
            double usb = (now_s() - tb) / b_iters * 1e6;
            printf("gdn_batch nt=%d d=128 nvh=32: %.2f us/layer (%.2f us/token)\n", nt, usb,
                   usb / nt);
            double ts = now_s();
            for (int i = 0; i < b_iters; ++i)
                qk_h_gdn_batch(2, bq.data(), qn_t, bk.data(), qn_t, bv.data(), vn_t, bg.data(),
                               gn_t, bb.data(), gn_t, state.data(), sn, bout.data(), vn_t, nt, d,
                               nkh, nvh, 0);
            double uss = (now_s() - ts) / b_iters * 1e6;
            printf("gdn_batch shim nt=%d: %.2f us/layer (%.2f us/token)\n", nt, uss, uss / nt);
        }
    }
    for (int c = 0; c < 3; ++c) {
        const int n_kv = c == 0 ? 21 : (c == 1 ? 256 : 2048);
        const int n_head = 16, n_head_kv = 2, hd = 256;
        const size_t qn = (size_t)n_head * hd;
        const size_t stride = (size_t)2 * n_head_kv * hd;
        const size_t kvn = (size_t)n_kv * stride;
        std::vector<float> q, kv(kvn, 0.1f), out(qn);
        std::vector<uint8_t> mask((size_t)n_kv, 1);
        gen_f(q, qn, 5, 0.0f, 1.0f);
        DevBuf dq, dkv, dm, dout, dsc;
        qk_alloc(&dq.p, qn * 4);
        qk_alloc(&dkv.p, kvn * 4);
        qk_alloc(&dm.p, n_kv);
        qk_alloc(&dout.p, qn * 4);
        qk_alloc(&dsc.p, (size_t)n_head * n_kv * 4);
        qk_upload(dq.p, q.data(), qn * 4);
        qk_upload(dkv.p, kv.data(), kvn * 4);
        qk_upload(dm.p, mask.data(), n_kv);
        const int iters = 200;
        for (int i = 0; i < 5; ++i)
            qk_attn_token((const float*)(uintptr_t)dq.p, (const float*)(uintptr_t)dkv.p, n_kv,
                          (const uint8_t*)(uintptr_t)dm.p, n_head, n_head_kv, hd, 1.0f / 16.0f,
                          stride, 0, (size_t)n_head_kv * hd, (float*)(uintptr_t)dout.p,
                          (float*)(uintptr_t)dsc.p);
        qk_sync();
        double t0 = now_s();
        for (int i = 0; i < iters; ++i)
            qk_attn_token((const float*)(uintptr_t)dq.p, (const float*)(uintptr_t)dkv.p, n_kv,
                          (const uint8_t*)(uintptr_t)dm.p, n_head, n_head_kv, hd, 1.0f / 16.0f,
                          stride, 0, (size_t)n_head_kv * hd, (float*)(uintptr_t)dout.p,
                          (float*)(uintptr_t)dsc.p);
        qk_sync();
        double us = (now_s() - t0) / iters * 1e6;
        double bytes = (double)kvn * 4 + (double)qn * 8;
        printf("attn_token heads=16/2 hd=256 n_kv=%-4d: %.2f us/layer  %.1f GB/s\n", n_kv, us,
               bytes / (us * 1e-6) / 1e9);
    }
    {
        const int n_head = 16, n_head_kv = 2, hd = 256;
        const size_t stride = (size_t)2 * n_head_kv * hd;
        const int ts[4] = {256, 512, 1024, 2048};
        for (int ci = 0; ci < 4; ++ci) {
            const int T = ts[ci];
            const int n_kv_max = T;
            const size_t qn = (size_t)T * n_head * hd;
            const size_t kvn = (size_t)n_kv_max * stride;
            const float kq_scale = 1.0f / sqrtf((float)hd);
            std::vector<float> q, kv(kvn, 0.1f), out(qn);
            gen_f(q, qn, 11 + ci, 0.0f, 1.0f);
            std::vector<uint8_t> mask((size_t)T * n_kv_max, 0);
            for (int t = 0; t < T; ++t)
                for (int c = 0; c <= t; ++c) mask[(size_t)t * n_kv_max + c] = 1;
            DevBuf dq, dkv, dm, dout;
            qk_alloc(&dq.p, q.size() * 4);
            qk_alloc(&dkv.p, kv.size() * 4);
            qk_alloc(&dm.p, mask.size());
            qk_alloc(&dout.p, out.size() * 4);
            qk_upload(dq.p, q.data(), q.size() * 4);
            qk_upload(dkv.p, kv.data(), kv.size() * 4);
            qk_upload(dm.p, mask.data(), mask.size());
            const int iters = T <= 512 ? 20 : (T == 1024 ? 10 : 4);
            for (int i = 0; i < 2; ++i)
                qk_attn_batch((const float*)(uintptr_t)dq.p, (const float*)(uintptr_t)dkv.p, 0, T,
                              (const uint8_t*)(uintptr_t)dm.p, n_kv_max, n_head, n_head_kv, hd,
                              kq_scale, stride, 0, (size_t)n_head_kv * hd,
                              (float*)(uintptr_t)dout.p);
            qk_sync();
            double t0 = now_s();
            for (int i = 0; i < iters; ++i)
                qk_attn_batch((const float*)(uintptr_t)dq.p, (const float*)(uintptr_t)dkv.p, 0, T,
                              (const uint8_t*)(uintptr_t)dm.p, n_kv_max, n_head, n_head_kv, hd,
                              kq_scale, stride, 0, (size_t)n_head_kv * hd,
                              (float*)(uintptr_t)dout.p);
            qk_sync();
            double us = (now_s() - t0) / iters * 1e6;
            double flops = 4.0 * (double)hd * n_head * (double)T * ((double)T + 1.0) / 2.0;
            printf("attn_batch T=%-5d (causal): %.1f us/layer  %.1f GFLOP/s\n", T, us,
                   flops / (us * 1e-6) / 1e9);
        }
    }
    {
        const int n_head = 16, n_head_kv = 2, hd = 256;
        const size_t stride = (size_t)2 * n_head_kv * hd;
        const int nks[3] = {256, 1024, 2048};
        for (int ci = 0; ci < 3; ++ci) {
            const int n_kv = nks[ci];
            const size_t qn = (size_t)n_head * hd;
            const size_t kvn = (size_t)n_kv * stride;
            const float kq_scale = 1.0f / sqrtf((float)hd);
            std::vector<float> q, kv(kvn, 0.1f), out(qn);
            gen_f(q, qn, 21 + ci, 0.0f, 1.0f);
            std::vector<uint8_t> mask((size_t)n_kv, 1);
            DevBuf dq, dkv, dm, dout;
            qk_alloc(&dq.p, q.size() * 4);
            qk_alloc(&dkv.p, kv.size() * 4);
            qk_alloc(&dm.p, mask.size());
            qk_alloc(&dout.p, out.size() * 4);
            qk_upload(dq.p, q.data(), q.size() * 4);
            qk_upload(dkv.p, kv.data(), kv.size() * 4);
            qk_upload(dm.p, mask.data(), mask.size());
            const int iters = 200;
            for (int i = 0; i < 5; ++i)
                qk_attn_batch((const float*)(uintptr_t)dq.p, (const float*)(uintptr_t)dkv.p, n_kv - 1,
                              1, (const uint8_t*)(uintptr_t)dm.p, n_kv, n_head, n_head_kv, hd,
                              kq_scale, stride, 0, (size_t)n_head_kv * hd,
                              (float*)(uintptr_t)dout.p);
            qk_sync();
            double t0 = now_s();
            for (int i = 0; i < iters; ++i)
                qk_attn_batch((const float*)(uintptr_t)dq.p, (const float*)(uintptr_t)dkv.p, n_kv - 1,
                              1, (const uint8_t*)(uintptr_t)dm.p, n_kv, n_head, n_head_kv, hd,
                              kq_scale, stride, 0, (size_t)n_head_kv * hd,
                              (float*)(uintptr_t)dout.p);
            qk_sync();
            double us = (now_s() - t0) / iters * 1e6;
            printf("attn_batch T=1 n_kv=%-4d (all allowed): %.2f us/layer\n", n_kv, us);
        }
    }
    {
        const int n_head = 16, n_head_kv = 2, hd = 256;
        const size_t stride = (size_t)2 * n_head_kv * hd;
        const int nks[2] = {2048, 4096};
        for (int ci = 0; ci < 2; ++ci) {
            const int n_kv = nks[ci];
            const size_t qn = (size_t)n_head * hd;
            const size_t kvn = (size_t)n_kv * stride;
            const float kq_scale = 1.0f / sqrtf((float)hd);
            std::vector<float> q, kv(kvn, 0.1f), out(qn);
            gen_f(q, qn, 31 + ci, 0.0f, 1.0f);
            for (int mode = 0; mode < 2; ++mode) {
                std::vector<uint8_t> mask((size_t)n_kv, 0);
                if (mode == 0) {
                    for (int c = 0; c < n_kv; ++c) mask[c] = 1;
                } else {
                    const int n_pool = n_kv / 4;
                    for (int b = 0; b < n_pool; ++b)
                        if (b % 2 == 0)
                            for (int c = 0; c < 4; ++c) mask[(size_t)b * 4 + c] = 1;
                    for (int t = n_pool * 4; t < n_kv; ++t) mask[t] = 1;
                }
                DevBuf dq, dkv, dm, dout, dcells, dcounts;
                qk_alloc(&dq.p, q.size() * 4);
                qk_alloc(&dkv.p, kv.size() * 4);
                qk_alloc(&dm.p, mask.size());
                qk_alloc(&dout.p, out.size() * 4);
                qk_alloc(&dcells.p, (size_t)n_kv * sizeof(int));
                qk_alloc(&dcounts.p, sizeof(int));
                qk_upload(dq.p, q.data(), q.size() * 4);
                qk_upload(dkv.p, kv.data(), kv.size() * 4);
                qk_upload(dm.p, mask.data(), mask.size());
                const int iters = 50;
                for (int i = 0; i < 3; ++i)
                    qk_attn_batch((const float*)(uintptr_t)dq.p, (const float*)(uintptr_t)dkv.p,
                                  n_kv - 1, 1, (const uint8_t*)(uintptr_t)dm.p, n_kv, n_head,
                                  n_head_kv, hd, kq_scale, stride, 0, (size_t)n_head_kv * hd,
                                  (float*)(uintptr_t)dout.p);
                qk_sync();
                double t0 = now_s();
                for (int i = 0; i < iters; ++i)
                    qk_attn_batch((const float*)(uintptr_t)dq.p, (const float*)(uintptr_t)dkv.p,
                                  n_kv - 1, 1, (const uint8_t*)(uintptr_t)dm.p, n_kv, n_head,
                                  n_head_kv, hd, kq_scale, stride, 0, (size_t)n_head_kv * hd,
                                  (float*)(uintptr_t)dout.p);
                qk_sync();
                const double dense_us = (now_s() - t0) / iters * 1e6;
                for (int i = 0; i < 3; ++i)
                    qk_attn_batch_compact(
                        (const float*)(uintptr_t)dq.p, (const float*)(uintptr_t)dkv.p, n_kv - 1, 1,
                        (const uint8_t*)(uintptr_t)dm.p, n_kv, n_head, n_head_kv, hd, kq_scale,
                        stride, 0, (size_t)n_head_kv * hd, (int*)(uintptr_t)dcells.p, n_kv,
                        (int*)(uintptr_t)dcounts.p, (float*)(uintptr_t)dout.p);
                qk_sync();
                t0 = now_s();
                for (int i = 0; i < iters; ++i)
                    qk_attn_batch_compact(
                        (const float*)(uintptr_t)dq.p, (const float*)(uintptr_t)dkv.p, n_kv - 1, 1,
                        (const uint8_t*)(uintptr_t)dm.p, n_kv, n_head, n_head_kv, hd, kq_scale,
                        stride, 0, (size_t)n_head_kv * hd, (int*)(uintptr_t)dcells.p, n_kv,
                        (int*)(uintptr_t)dcounts.p, (float*)(uintptr_t)dout.p);
                qk_sync();
                const double comp_us = (now_s() - t0) / iters * 1e6;
                printf("attn T=1 n_kv=%-4d %s: dense %.2f us compact %.2f us (%.2fx)\n", n_kv,
                       mode == 0 ? "all-allowed" : "qsa-50%", dense_us, comp_us,
                       dense_us / comp_us);
            }
        }
    }
    {
        const int n = 128, rows = 32;
        std::vector<float> x((size_t)n * rows, 0.1f), w((size_t)n, 1.0f), out(x.size());
        DevBuf dx, dw, dout;
        qk_alloc(&dx.p, x.size() * 4);
        qk_alloc(&dw.p, (size_t)n * 4);
        qk_alloc(&dout.p, x.size() * 4);
        qk_upload(dx.p, x.data(), x.size() * 4);
        qk_upload(dw.p, w.data(), (size_t)n * 4);
        const int iters = 1000;
        double t0 = now_s();
        for (int i = 0; i < iters; ++i)
            qk_rmsnorm((const float*)(uintptr_t)dx.p, (const float*)(uintptr_t)dw.p, 1e-6f,
                       (float*)(uintptr_t)dout.p, n, rows);
        qk_sync();
        printf("rmsnorm n=128 rows=32: %.2f us\n", (now_s() - t0) / iters * 1e6);
    }
    {
        printf("== gdn tail bench (nkh=16 nvh=32 ne=2048) ==\n");
        const int ne = 2048, nkh = 16, nvh = 32, d = 128;
        const int kd = nkh * d, vd = nvh * d, ch = 2 * kd + vd, nqkv = 2 * kd + 2 * vd;
        std::vector<uint8_t> wq, ws;
        gen_weights(13, ne, nqkv, 0x5151, wq);
        gen_weights(8, vd, ne, 0x5252, ws);
        DevBuf dwq, dws;
        if (qk_alloc(&dwq.p, wq.size()) == 0 && qk_alloc(&dws.p, ws.size()) == 0 &&
            qk_upload(dwq.p, wq.data(), wq.size()) == 0 &&
            qk_upload(dws.p, ws.data(), ws.size()) == 0) {
            std::vector<float> cur, g, beta, wt, gamma, state((size_t)vd * d, 0.0f),
                hist((size_t)3 * ch, 0.0f), out((size_t)ne, 0.0f);
            gen_f(cur, ne, 0x6161, 0.0f, 1.0f);
            gen_f(g, nvh, 0x6262, -0.3f, 0.2f);
            gen_f(beta, nvh, 0x6363, 0.5f, 0.2f);
            gen_f(wt, 4 * ch, 0x6464, 0.0f, 0.5f);
            gen_f(gamma, d, 0x6565, 1.0f, 0.1f);
            const int ok0 = qk_h_gdn_tail_prep(21, 13, dwq.p, ne, nqkv, cur.data(), ne, 8, dws.p,
                                               vd, ne, wt.data(), 4 * ch, gamma.data(), d,
                                               state.data(), state.size(), hist.data(), 3 * ch,
                                               nkh, nvh, 1e-6f, 1);
            int ok = ok0;
            if (ok == 0) {
                ok = qk_h_gdn_tail_finish(21, g.data(), nvh, beta.data(), nvh, state.data(),
                                          state.size(), hist.data(), 3 * ch, out.data(), ne, nvh,
                                          1e-6f);
            }
            if (ok == 0) {
                const int iters = 40;
                const double t0 = now_s();
                for (int i = 0; i < iters; ++i) {
                    qk_h_gdn_tail_prep(21, 13, dwq.p, ne, nqkv, cur.data(), ne, 8, dws.p, vd, ne,
                                       wt.data(), 4 * ch, gamma.data(), d, state.data(),
                                       state.size(), hist.data(), 3 * ch, nkh, nvh, 1e-6f, 0);
                    qk_h_gdn_tail_finish(21, g.data(), nvh, beta.data(), nvh, state.data(),
                                         state.size(), hist.data(), 3 * ch, out.data(), ne, nvh,
                                         1e-6f);
                }
                printf("gdn tail full layer (Q5_K 12288x2048 + Q8_0 2048x4096): %.2f us/layer\n",
                       (now_s() - t0) / iters * 1e6);
                std::vector<uint8_t> actq((size_t)(ne / 256) * sizeof(qk_act_block)),
                    acts((size_t)(vd / 256) * sizeof(qk_act_block));
                qk_pack_act_q8(cur.data(), ne, actq.data());
                qk_pack_act_q8(out.data(), vd, acts.data());
                DevBuf daq, das, dqkv, dout;
                if (qk_alloc(&daq.p, actq.size()) == 0 && qk_alloc(&das.p, acts.size()) == 0 &&
                    qk_alloc(&dqkv.p, (size_t)nqkv * 4) == 0 &&
                    qk_alloc(&dout.p, (size_t)ne * 4) == 0 &&
                    qk_upload(daq.p, actq.data(), actq.size()) == 0 &&
                    qk_upload(das.p, acts.data(), acts.size()) == 0) {
                    cudaEvent_t e0, e1;
                    cudaEventCreate(&e0);
                    cudaEventCreate(&e1);
                    float ms = 0.0f;
                    cudaEventRecord(e0);
                    for (int i = 0; i < iters; ++i) {
                        qk_gemv_q8(13, dwq.p, ne, nqkv, (const void*)(uintptr_t)daq.p, actq.size(),
                                   (float*)(uintptr_t)dqkv.p, (size_t)nqkv);
                    }
                    cudaEventRecord(e1);
                    cudaEventSynchronize(e1);
                    cudaEventElapsedTime(&ms, e0, e1);
                    printf("  attn_qkv_gate q8 gemv Q5_K 12288x2048: %.2f us\n", ms / iters * 1000.0f);
                    cudaEventRecord(e0);
                    for (int i = 0; i < iters; ++i) {
                        qk_gemv_q8(8, dws.p, vd, ne, (const void*)(uintptr_t)das.p, acts.size(),
                                   (float*)(uintptr_t)dout.p, (size_t)ne);
                    }
                    cudaEventRecord(e1);
                    cudaEventSynchronize(e1);
                    cudaEventElapsedTime(&ms, e0, e1);
                    printf("  ssm_out q8 gemv Q8_0 2048x4096: %.2f us\n", ms / iters * 1000.0f);
                    cudaEventDestroy(e0);
                    cudaEventDestroy(e1);
                }
            } else {
                printf("gdn tail bench skipped: rc=%d\n", ok);
            }
        }
    }
}

static void bench_attn_compact7() {
    printf("== compact tiled attention bench (heads=16/2 hd=256) ==\n");
    const int n_head = 16, n_head_kv = 2, hd = 256;
    const size_t stride = (size_t)2 * n_head_kv * hd;
    const float kq_scale = 1.0f / sqrtf((float)hd);
    const int ts[4] = {512, 1024, 2048, 4096};
    for (int ci = 0; ci < 4; ++ci) {
        const int T = ts[ci];
        const size_t qn = (size_t)T * n_head * hd;
        std::vector<float> q, kv;
        gen_f(q, qn, 11 + ci, 0.0f, 1.0f);
        gen_f(kv, (size_t)T * stride, 101 + ci, 0.0f, 0.5f);
        std::vector<uint8_t> mask((size_t)T * T, 0);
        for (int t = 0; t < T; ++t)
            for (int c = 0; c <= t; ++c) mask[(size_t)t * T + c] = 1;
        DevBuf dq, dkv, dq8, dsc, dm, dout, dcells, dcounts;
        if (qk_alloc(&dq.p, qn * 4) || qk_alloc(&dkv.p, (size_t)T * stride * 4) ||
            qk_alloc(&dq8.p, (size_t)T * stride) ||
            qk_alloc(&dsc.p, (size_t)T * (stride / 32) * 4) || qk_alloc(&dm.p, mask.size()) ||
            qk_alloc(&dout.p, qn * 4) || qk_alloc(&dcells.p, (size_t)T * T * 4) ||
            qk_alloc(&dcounts.p, (size_t)T * 4))
            continue;
        qk_upload(dq.p, q.data(), qn * 4);
        qk_upload(dkv.p, kv.data(), (size_t)T * stride * 4);
        qk_upload(dm.p, mask.data(), mask.size());
        if (qk_kv_quant8((const float*)(uintptr_t)dkv.p, (int8_t*)(uintptr_t)dq8.p,
                         (float*)(uintptr_t)dsc.p, T, (int)stride) != 0)
            continue;
        const int iters = T <= 512 ? 5 : (T == 1024 ? 3 : (T == 2048 ? 2 : 1));
        for (int mode = 0; mode < 2; ++mode) {
            double t0 = now_s();
            int rc = 0;
            for (int i = 0; i < iters; ++i) {
                if (mode == 0)
                    rc = qk_attn_batch_compact((const float*)(uintptr_t)dq.p,
                                               (const float*)(uintptr_t)dkv.p, 0, T,
                                               (const uint8_t*)(uintptr_t)dm.p, T, n_head,
                                               n_head_kv, hd, kq_scale, stride, 0,
                                               (size_t)n_head_kv * hd, (int*)(uintptr_t)dcells.p,
                                               T, (int*)(uintptr_t)dcounts.p,
                                               (float*)(uintptr_t)dout.p);
                else
                    rc = qk_attn_batch_compact_q8(
                        (const float*)(uintptr_t)dq.p, (const int8_t*)(uintptr_t)dq8.p,
                        (const float*)(uintptr_t)dsc.p, 0, T,
                        (const uint8_t*)(uintptr_t)dm.p, T, n_head, n_head_kv, hd, kq_scale,
                        stride, 0, (size_t)n_head_kv * hd, (int*)(uintptr_t)dcells.p, T,
                        (int*)(uintptr_t)dcounts.p, (float*)(uintptr_t)dout.p);
            }
            qk_sync();
            const double us = (now_s() - t0) / iters * 1e6;
            const double flops = 4.0 * (double)hd * n_head * (double)T * ((double)T + 1.0) / 2.0;
            printf("compact tiled %s T=%-5d causal: %.1f us/layer  %.1f GFLOP/s rc=%d\n",
                   mode == 0 ? "f32" : "q8 ", T, us, flops / (us * 1e-6) / 1e9, rc);
        }
    }
    const int nks[2] = {2048, 4096};
    for (int ci = 0; ci < 2; ++ci) {
        const int n_kv = nks[ci];
        const size_t qn = (size_t)n_head * hd;
        std::vector<float> q, kv;
        gen_f(q, qn, 31 + ci, 0.0f, 1.0f);
        gen_f(kv, (size_t)n_kv * stride, 131 + ci, 0.0f, 0.5f);
        for (int sp = 0; sp < 2; ++sp) {
            std::vector<uint8_t> mask((size_t)n_kv, 0);
            if (sp == 0) {
                for (int c = 0; c < n_kv; ++c) mask[c] = 1;
            } else {
                const int n_pool = n_kv / 4;
                for (int b = 0; b < n_pool; ++b)
                    if (b % 2 == 0)
                        for (int c = 0; c < 4; ++c) mask[(size_t)b * 4 + c] = 1;
                for (int t = n_pool * 4; t < n_kv; ++t) mask[t] = 1;
            }
            DevBuf dq, dkv, dq8, dsc, dm, dout, dcells, dcounts;
            if (qk_alloc(&dq.p, qn * 4) || qk_alloc(&dkv.p, (size_t)n_kv * stride * 4) ||
                qk_alloc(&dq8.p, (size_t)n_kv * stride) ||
                qk_alloc(&dsc.p, (size_t)n_kv * (stride / 32) * 4) ||
                qk_alloc(&dm.p, mask.size()) || qk_alloc(&dout.p, qn * 4) ||
                qk_alloc(&dcells.p, (size_t)n_kv * 4) || qk_alloc(&dcounts.p, 4))
                continue;
            qk_upload(dq.p, q.data(), qn * 4);
            qk_upload(dkv.p, kv.data(), (size_t)n_kv * stride * 4);
            qk_upload(dm.p, mask.data(), mask.size());
            if (qk_kv_quant8((const float*)(uintptr_t)dkv.p, (int8_t*)(uintptr_t)dq8.p,
                             (float*)(uintptr_t)dsc.p, n_kv, (int)stride) != 0)
                continue;
            const int iters = 100;
            for (int mode = 0; mode < 2; ++mode) {
                for (int i = 0; i < 5; ++i) {
                    if (mode == 0)
                        qk_attn_batch_compact(
                            (const float*)(uintptr_t)dq.p, (const float*)(uintptr_t)dkv.p,
                            n_kv - 1, 1, (const uint8_t*)(uintptr_t)dm.p, n_kv, n_head, n_head_kv,
                            hd, kq_scale, stride, 0, (size_t)n_head_kv * hd,
                            (int*)(uintptr_t)dcells.p, n_kv, (int*)(uintptr_t)dcounts.p,
                            (float*)(uintptr_t)dout.p);
                    else
                        qk_attn_batch_compact_q8(
                            (const float*)(uintptr_t)dq.p, (const int8_t*)(uintptr_t)dq8.p,
                            (const float*)(uintptr_t)dsc.p, n_kv - 1, 1,
                            (const uint8_t*)(uintptr_t)dm.p, n_kv, n_head, n_head_kv, hd,
                            kq_scale, stride, 0, (size_t)n_head_kv * hd,
                            (int*)(uintptr_t)dcells.p, n_kv, (int*)(uintptr_t)dcounts.p,
                            (float*)(uintptr_t)dout.p);
                }
                qk_sync();
                const double t0 = now_s();
                for (int i = 0; i < iters; ++i) {
                    if (mode == 0)
                        qk_attn_batch_compact(
                            (const float*)(uintptr_t)dq.p, (const float*)(uintptr_t)dkv.p,
                            n_kv - 1, 1, (const uint8_t*)(uintptr_t)dm.p, n_kv, n_head, n_head_kv,
                            hd, kq_scale, stride, 0, (size_t)n_head_kv * hd,
                            (int*)(uintptr_t)dcells.p, n_kv, (int*)(uintptr_t)dcounts.p,
                            (float*)(uintptr_t)dout.p);
                    else
                        qk_attn_batch_compact_q8(
                            (const float*)(uintptr_t)dq.p, (const int8_t*)(uintptr_t)dq8.p,
                            (const float*)(uintptr_t)dsc.p, n_kv - 1, 1,
                            (const uint8_t*)(uintptr_t)dm.p, n_kv, n_head, n_head_kv, hd,
                            kq_scale, stride, 0, (size_t)n_head_kv * hd,
                            (int*)(uintptr_t)dcells.p, n_kv, (int*)(uintptr_t)dcounts.p,
                            (float*)(uintptr_t)dout.p);
                }
                qk_sync();
                printf("decode compact %s n_kv=%-4d %s: %.2f us/layer\n",
                       mode == 0 ? "f32" : "q8 ", n_kv, sp == 0 ? "all" : "50%",
                       (now_s() - t0) / iters * 1e6);
            }
        }
    }
}

int main(int argc, char** argv) {
    (void)argc;
    (void)argv;
    setvbuf(stdout, NULL, _IOLBF, 0);
    if (qk_init() != 0) {
        printf("qk_init failed\n");
        return 2;
    }
    printf("== phase2 correctness ==\n");
    test_gdn_kernel(128, 16, 32, 4, 0x1001);
    test_gdn_kernel(64, 4, 8, 3, 0x1002);
    test_gdn_kernel(32, 2, 4, 3, 0x1003);
    test_gdn_shim(7, 128, 16, 32, 3, 0x1004);
    test_gdn_shim(8, 32, 2, 4, 3, 0x1005);
    test_gdn_batch_kernel(16, 32, 9, 0x1101);
    test_gdn_batch_kernel(16, 32, 1, 0x1102);
    test_gdn_batch_kernel(4, 8, 5, 0x1103);
    test_gdn_batch_shim(9, 7, 0x1104);
    test_gdn_batch_shim(10, 1, 0x1105);
    test_gdn_pack_act(0x1150);
    test_gdn_tail_shim(11, 0x1160);
    test_gdn_tail_run(12, 0x1170);

    test_attn_kernel(16, 2, 256, 1, 10240, 3 * 1024, 3 * 1024 + 512, 0, 0x2001);
    test_attn_kernel(16, 2, 256, 5, 10240, 3 * 1024, 3 * 1024 + 512, 1, 0x2002);
    test_attn_kernel(16, 2, 256, 21, 10240, 3 * 1024, 3 * 1024 + 512, 2, 0x2003);
    test_attn_kernel(16, 2, 256, 300, 10240, 0, 512, 2, 0x2004);
    test_attn_kernel(4, 2, 64, 12, 256, 0, 128, 1, 0x2005);
    test_attn_kernel(16, 2, 256, 8, 1024, 0, 512, 3, 0x2006);
    test_attn_kernel(16, 2, 256, 8, 1024, 0, 512, 4, 0x2007);
    test_attn_kernel(16, 2, 256, 700, 10240, 7 * 1024, 7 * 1024 + 512, 2, 0x2008);
    test_attn_shim_incremental(3, 16, 2, 256, 21, 0x2100);
    test_attn_shim_incremental(0, 16, 2, 256, 9, 0x2200);
    test_attn_batch_kernel(16, 2, 256, 12, 0, 10240, 3 * 1024, 3 * 1024 + 512, 0, 0x2301);
    test_attn_batch_kernel(16, 2, 256, 9, 0, 10240, 6 * 1024, 6 * 1024 + 512, 1, 0x2302);
    test_attn_batch_kernel(16, 2, 256, 7, 4, 10240, 2 * 1024, 2 * 1024 + 512, 2, 0x2303);
    test_attn_batch_kernel(4, 2, 64, 5, 0, 256, 0, 128, 2, 0x2304);
    test_attn_batch_kernel(16, 2, 256, 1, 20, 1024, 0, 512, 1, 0x2305);
    test_attn_batch_compact_kernel(16, 2, 256, 12, 0, 10240, 3 * 1024, 3 * 1024 + 512, 0, 0x2601);
    test_attn_batch_compact_kernel(16, 2, 256, 9, 0, 10240, 6 * 1024, 6 * 1024 + 512, 1, 0x2602);
    test_attn_batch_compact_kernel(16, 2, 256, 7, 4, 10240, 2 * 1024, 2 * 1024 + 512, 2, 0x2603);
    test_attn_batch_compact_kernel(16, 2, 256, 1, 4100, 1024, 0, 512, 2, 0x2604);
    test_attn_batch_compact_kernel(4, 2, 64, 5, 0, 256, 0, 128, 2, 0x2605);
    test_attn_batch_shim(5, 16, 2, 256, 0, 6, 5, 0x2400, 0);
    test_attn_batch_shim(6, 16, 2, 256, 9, 3, 4, 0x2500, 0);
    test_attn_batch_shim(5, 16, 2, 256, 0, 6, 5, 0x2401, 1);
    test_attn_batch_shim(6, 16, 2, 256, 9, 3, 4, 0x2501, 1);
    test_attn_batch_compact_q8_kernel(16, 2, 256, 12, 0, 10240, 3 * 1024, 3 * 1024 + 512, 0,
                                      0x2701);
    test_attn_batch_compact_q8_kernel(16, 2, 256, 9, 4, 10240, 6 * 1024, 6 * 1024 + 512, 2,
                                      0x2702);
    test_attn_batch_compact_q8_kernel(16, 2, 256, 1, 1400, 1024, 0, 512, 2, 0x2703);

    test_vectors();
    test_validation();
    bench_phase2();
    bench_attn_compact7();
    printf("== phase2 done: %d checks, failures=%d ==\n", g_checks, g_failures);
    qk_shutdown();
    return g_failures ? 1 : 0;
}
