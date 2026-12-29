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

static const int DQ_TYPES[] = {8, 12, 13, 14, 23};
static const int DQ_NTYPES = 5;

struct DevBufQ {
    uint64_t p = 0;
    ~DevBufQ() {
        if (p) qk_free(p);
    }
};

static void ref_q8_dot(int type, const uint8_t* row, int K, const qk_act_block* act, double* out_dot,
                       double* out_abs, std::vector<float>& tmp) {
    if ((int)tmp.size() < K) tmp.resize(K);
    dequant_row(type, row, K, tmp.data());
    double s = 0.0, a = 0.0;
    for (int b = 0; b < K / 256; ++b) {
        double ad = (double)act[b].d;
        for (int j = 0; j < 256; ++j) {
            double w = (double)tmp[b * 256 + j];
            double xv = ad * (double)act[b].qs[j];
            s += w * xv;
            a += fabs(w * xv);
        }
    }
    *out_dot = s;
    *out_abs = a;
}

static int g_fail = 0;

static bool check_q8(int type, const TypeInfo& ti, int K, int N, uint64_t seed, bool verbose) {
    std::vector<uint8_t> w;
    gen_weights(type, K, N, seed, w);
    std::vector<float> x;
    gen_x(K, seed + 17, x);
    const int nb = K / 256;
    std::vector<uint8_t> act((size_t)nb * sizeof(qk_act_block));
    qk_pack_act_q8(x.data(), K, act.data());
    const qk_act_block* ab = reinterpret_cast<const qk_act_block*>(act.data());
    DevBufQ dw, da, dy;
    if (qk_alloc(&dw.p, w.size()) != 0 || qk_alloc(&da.p, act.size()) != 0 ||
        qk_alloc(&dy.p, (size_t)N * 4) != 0) {
        printf("FAIL alloc %s K=%d N=%d\n", ti.name, K, N);
        g_fail++;
        return false;
    }
    if (qk_upload(dw.p, w.data(), w.size()) != 0 || qk_upload(da.p, act.data(), act.size()) != 0) {
        printf("FAIL upload %s K=%d N=%d\n", ti.name, K, N);
        g_fail++;
        return false;
    }
    std::vector<float> y(N, 0.0f);
    int rc = qk_gemv_q8(type, dw.p, K, N, (const void*)da.p, act.size(),
                        (float*)(uintptr_t)dy.p, (size_t)N);
    if (rc != 0) {
        printf("FAIL qk_gemv_q8 rc=%d %s K=%d N=%d\n", rc, ti.name, K, N);
        g_fail++;
        return false;
    }
    if (qk_download(y.data(), dy.p, (size_t)N * 4) != 0) {
        printf("FAIL download %s K=%d N=%d\n", ti.name, K, N);
        g_fail++;
        return false;
    }
    size_t rb = qk_row_bytes(type, K);
    std::vector<float> tmp;
    double max_rel = 0.0;
    bool ok = true;
    for (int n = 0; n < N; ++n) {
        double ref = 0.0, abssum = 0.0;
        ref_q8_dot(type, w.data() + (size_t)n * rb, K, ab, &ref, &abssum, tmp);
        double err = fabs((double)y[n] - ref);
        double tol = 1e-4 * abssum + 2e-3;
        double rel = abssum > 0 ? err / abssum : err;
        if (rel > max_rel) max_rel = rel;
        if (err > tol) {
            if (ok && verbose) {
                printf("FAIL %s K=%d N=%d row=%d got=%.7g ref=%.7g err=%.3g tol=%.3g\n", ti.name, K, N, n,
                       (double)y[n], ref, err, tol);
            }
            ok = false;
        }
    }
    if (!ok) {
        g_fail++;
        printf("FAIL %s K=%d N=%d max_rel=%.3g\n", ti.name, K, N, max_rel);
        return false;
    }
    if (verbose) {
        printf("ok %s K=%d N=%d max_rel=%.3g\n", ti.name, K, N, max_rel);
    }
    return true;
}

static float bench_gemv(int type, uint64_t w, int K, int N, uint64_t xd, uint64_t yd, int iters) {
    cudaEvent_t e0, e1;
    cudaEventCreate(&e0);
    cudaEventCreate(&e1);
    float best = 1e30f;
    for (int rep = 0; rep < 3; ++rep) {
        qk_sync();
        cudaEventRecord(e0);
        for (int i = 0; i < iters; ++i) {
            qk_gemv(type, w, K, N, (const float*)(uintptr_t)xd, (size_t)K, (float*)(uintptr_t)yd, (size_t)N);
        }
        cudaEventRecord(e1);
        cudaEventSynchronize(e1);
        float ms = 0.0f;
        cudaEventElapsedTime(&ms, e0, e1);
        ms /= (float)iters;
        if (ms < best) best = ms;
    }
    cudaEventDestroy(e0);
    cudaEventDestroy(e1);
    return best;
}

static bool check_moe(const char* name, int tg, int td, int tsg, int tsd, int Kg, int Ng, int Nd,
                      int n_total, int n_sel, bool with_shared, uint64_t seed, bool verbose) {
    std::vector<uint8_t> wg, wu, wd, wgs, wus, wds;
    gen_weights(tg, Kg, n_total * Ng, seed + 1, wg);
    gen_weights(tg, Kg, n_total * Ng, seed + 2, wu);
    gen_weights(td, Ng, n_total * Nd, seed + 3, wd);
    if (with_shared) {
        gen_weights(tsg, Kg, Ng, seed + 4, wgs);
        gen_weights(tsg, Kg, Ng, seed + 5, wus);
        gen_weights(tsd, Ng, Nd, seed + 6, wds);
    }
    std::vector<float> x;
    gen_x(Kg, seed + 7, x);
    std::vector<uint32_t> ids((size_t)n_sel);
    std::vector<float> wsel((size_t)n_sel);
    std::mt19937 rng((unsigned)seed);
    float wsum = 0.0f;
    for (int i = 0; i < n_sel; ++i) {
        ids[(size_t)i] = (uint32_t)(rng() % (unsigned)n_total);
        wsel[(size_t)i] = 0.05f + 0.15f * (float)(rng() % 1000) / 1000.0f;
        wsum += wsel[(size_t)i];
    }
    for (int i = 0; i < n_sel; ++i) wsel[(size_t)i] /= wsum;
    const float ws = 0.37f;
    DevBufQ dwg, dwu, dwd, dwgs, dwus, dwds;
    if (qk_alloc(&dwg.p, wg.size()) != 0 || qk_alloc(&dwu.p, wu.size()) != 0 ||
        qk_alloc(&dwd.p, wd.size()) != 0) {
        printf("FAIL moe alloc %s\n", name);
        g_fail++;
        return false;
    }
    qk_upload(dwg.p, wg.data(), wg.size());
    qk_upload(dwu.p, wu.data(), wu.size());
    qk_upload(dwd.p, wd.data(), wd.size());
    if (with_shared) {
        if (qk_alloc(&dwgs.p, wgs.size()) != 0 || qk_alloc(&dwus.p, wus.size()) != 0 ||
            qk_alloc(&dwds.p, wds.size()) != 0) {
            printf("FAIL moe alloc shared %s\n", name);
            g_fail++;
            return false;
        }
        qk_upload(dwgs.p, wgs.data(), wgs.size());
        qk_upload(dwus.p, wus.data(), wus.size());
        qk_upload(dwds.p, wds.data(), wds.size());
    }
    std::vector<float> y((size_t)Nd, 0.0f);
    int rc = qk_h_moe_ffn_q8(tg, dwg.p, dwu.p, Kg, Ng, td, dwd.p, Ng, Nd, ids.data(),
                             (size_t)n_sel, wsel.data(), (size_t)n_sel, with_shared ? tsg : 0,
                             dwgs.p, dwus.p, Kg, with_shared ? tsd : 0, dwds.p, Ng, ws,
                             with_shared ? 1 : 0, x.data(), x.size(), y.data(), y.size());
    if (rc != 0) {
        printf("FAIL moe %s rc=%d\n", name, rc);
        g_fail++;
        return false;
    }
    const int nbx = Kg / 256;
    std::vector<uint8_t> actx((size_t)nbx * sizeof(qk_act_block));
    qk_pack_act_q8(x.data(), Kg, actx.data());
    const qk_act_block* abx = reinterpret_cast<const qk_act_block*>(actx.data());
    const size_t rbg = qk_row_bytes(tg, Kg);
    const size_t rbd = qk_row_bytes(td, Ng);
    const size_t rbsg = with_shared ? qk_row_bytes(tsg, Kg) : rbg;
    const size_t rbsd = with_shared ? qk_row_bytes(tsd, Ng) : rbd;
    std::vector<double> ref((size_t)Nd, 0.0);
    std::vector<double> abssum((size_t)Nd, 0.0);
    std::vector<float> tmp;
    const int nslots = n_sel + (with_shared ? 1 : 0);
    for (int i = 0; i < nslots; ++i) {
        const bool is_s = (i == n_sel);
        const int e = is_s ? 0 : (int)ids[(size_t)i];
        const std::vector<uint8_t>& gv = is_s ? wgs : wg;
        const std::vector<uint8_t>& uv = is_s ? wus : wu;
        const std::vector<uint8_t>& dv = is_s ? wds : wd;
        const int gty = is_s ? tsg : tg;
        const int dty = is_s ? tsd : td;
        const size_t e_rbg = is_s ? rbsg : rbg;
        const size_t e_rbd = is_s ? rbsd : rbd;
        const double w = is_s ? (double)ws : (double)wsel[(size_t)i];
        const size_t gbase = is_s ? 0 : (size_t)e * (size_t)Ng * rbg;
        const size_t dbase = is_s ? 0 : (size_t)e * (size_t)Nd * rbd;
        std::vector<float> af((size_t)Ng);
        for (int r = 0; r < Ng; ++r) {
            double gd = 0.0, ga = 0.0, ud = 0.0, ua = 0.0;
            ref_q8_dot(gty, gv.data() + gbase + (size_t)r * e_rbg, Kg, abx, &gd, &ga, tmp);
            ref_q8_dot(gty, uv.data() + gbase + (size_t)r * e_rbg, Kg, abx, &ud, &ua, tmp);
            const float gf = (float)gd;
            const float uf = (float)ud;
            af[(size_t)r] = (gf / (1.0f + expf(-gf))) * uf;
        }
        const int nbd = Ng / 256;
        std::vector<uint8_t> ac((size_t)nbd * sizeof(qk_act_block));
        qk_pack_act_q8(af.data(), Ng, ac.data());
        const qk_act_block* ab = reinterpret_cast<const qk_act_block*>(ac.data());
        for (int r = 0; r < Nd; ++r) {
            double dd = 0.0, da = 0.0;
            ref_q8_dot(dty, dv.data() + dbase + (size_t)r * e_rbd, Ng, ab, &dd, &da, tmp);
            ref[(size_t)r] += dd * w;
            abssum[(size_t)r] += fabs(da * w);
        }
    }
    double max_rel = 0.0;
    bool ok = true;
    for (int r = 0; r < Nd; ++r) {
        const double err = fabs((double)y[(size_t)r] - ref[(size_t)r]);
        const double tol = 1e-4 * abssum[(size_t)r] + 2e-3;
        const double rel = abssum[(size_t)r] > 0 ? err / abssum[(size_t)r] : err;
        if (rel > max_rel) max_rel = rel;
        if (err > tol) {
            if (ok && verbose) {
                printf("FAIL moe %s row=%d got=%.7g ref=%.7g err=%.3g tol=%.3g\n", name, r,
                       (double)y[(size_t)r], ref[(size_t)r], err, tol);
            }
            ok = false;
        }
    }
    if (!ok) {
        g_fail++;
        printf("FAIL moe %s max_rel=%.3g\n", name, max_rel);
        return false;
    }
    if (verbose) printf("ok moe %s max_rel=%.3g\n", name, max_rel);
    return true;
}

static bool check_shexp(const char* name, int tg, int td, int K, int NG, int ND, uint64_t seed) {
    std::vector<uint8_t> wg, wu, wd;
    gen_weights(tg, K, NG, seed + 1, wg);
    gen_weights(tg, K, NG, seed + 2, wu);
    gen_weights(td, NG, ND, seed + 3, wd);
    std::vector<float> x;
    gen_x(K, seed + 4, x);
    const float ws = 0.31f;
    DevBufQ dwg, dwu, dwd;
    if (qk_alloc(&dwg.p, wg.size()) != 0 || qk_alloc(&dwu.p, wu.size()) != 0 ||
        qk_alloc(&dwd.p, wd.size()) != 0) {
        printf("FAIL shexp alloc %s\n", name);
        g_fail++;
        return false;
    }
    qk_upload(dwg.p, wg.data(), wg.size());
    qk_upload(dwu.p, wu.data(), wu.size());
    qk_upload(dwd.p, wd.data(), wd.size());
    std::vector<float> ynew((size_t)ND, 0.0f);
    int rc = qk_h_shexp_launch(tg, dwg.p, dwu.p, K, NG, td, dwd.p, NG, ND, ws, x.data(), x.size());
    if (rc == 0) rc = qk_h_shexp_result(ynew.data(), ynew.size());
    if (rc != 0) {
        printf("FAIL shexp async %s rc=%d\n", name, rc);
        g_fail++;
        return false;
    }
    std::vector<float> yg((size_t)NG), yu((size_t)NG), ya((size_t)NG), yd((size_t)ND);
    rc = qk_h_gemv_q8(tg, dwg.p, K, NG, x.data(), x.size(), yg.data(), yg.size());
    if (rc == 0) rc = qk_h_gemv_q8(tg, dwu.p, K, NG, x.data(), x.size(), yu.data(), yu.size());
    for (int i = 0; i < NG; ++i) ya[(size_t)i] = (yg[(size_t)i] / (1.0f + expf(-yg[(size_t)i]))) * yu[(size_t)i];
    if (rc == 0) rc = qk_h_gemv_q8(td, dwd.p, NG, ND, ya.data(), ya.size(), yd.data(), yd.size());
    if (rc != 0) {
        printf("FAIL shexp legacy %s rc=%d\n", name, rc);
        g_fail++;
        return false;
    }
    double max_rel = 0.0;
    bool ok = true;
    for (int i = 0; i < ND; ++i) {
        const double ref = (double)yd[(size_t)i] * (double)ws;
        const double err = fabs((double)ynew[(size_t)i] - ref);
        const double rel = err / (1.0 + fabs(ref));
        if (rel > max_rel) max_rel = rel;
        if (err > 1e-5 + 1e-5 * fabs(ref)) ok = false;
    }
    if (!ok) {
        g_fail++;
        printf("FAIL shexp %s max_rel=%.3g\n", name, max_rel);
        return false;
    }
    printf("ok shexp async %s max_rel=%.3g\n", name, max_rel);
    return true;
}

static void bench_moe_layer(bool with_shared) {
    const int Kg = 2048, Ng = 512, Nd = 2048, n_exp = 8;
    const int tg = 23, td = 12, tsg = 8, tsd = 8;
    std::vector<uint8_t> wg, wu, wd, wgs, wus, wds;
    gen_weights(tg, Kg, n_exp * Ng, 9001u, wg);
    gen_weights(tg, Kg, n_exp * Ng, 9002u, wu);
    gen_weights(td, Ng, n_exp * Nd, 9003u, wd);
    gen_weights(tsg, Kg, Ng, 9004u, wgs);
    gen_weights(tsg, Kg, Ng, 9005u, wus);
    gen_weights(tsd, Ng, Nd, 9006u, wds);
    std::vector<float> x;
    gen_x(Kg, 9007u, x);
    uint32_t ids[8] = {0, 3, 5, 7, 1, 4, 6, 2};
    float wsel[8] = {0.11f, 0.09f, 0.14f, 0.06f, 0.12f, 0.13f, 0.08f, 0.10f};
    float wsum = 0.0f;
    for (int i = 0; i < 8; ++i) wsum += wsel[i];
    for (int i = 0; i < 8; ++i) wsel[i] /= wsum;
    const float ws = 0.41f;
    DevBufQ dwg, dwu, dwd, dwgs, dwus, dwds;
    qk_alloc(&dwg.p, wg.size());
    qk_alloc(&dwu.p, wu.size());
    qk_alloc(&dwd.p, wd.size());
    qk_alloc(&dwgs.p, wgs.size());
    qk_alloc(&dwus.p, wus.size());
    qk_alloc(&dwds.p, wds.size());
    qk_upload(dwg.p, wg.data(), wg.size());
    qk_upload(dwu.p, wu.data(), wu.size());
    qk_upload(dwd.p, wd.data(), wd.size());
    qk_upload(dwgs.p, wgs.data(), wgs.size());
    qk_upload(dwus.p, wus.data(), wus.size());
    qk_upload(dwds.p, wds.data(), wds.size());
    const size_t rbg = qk_row_bytes(tg, Kg);
    const size_t rbd = qk_row_bytes(td, Ng);
    std::vector<float> y((size_t)Nd, 0.0f);
    std::vector<float> gate((size_t)Ng), up((size_t)Ng), act((size_t)Ng), down((size_t)Nd);
    const int iters = 100;
    auto t0 = std::chrono::steady_clock::now();
    for (int it = 0; it < iters; ++it) {
        int rc = qk_h_moe_ffn_q8(tg, dwg.p, dwu.p, Kg, Ng, td, dwd.p, Ng, Nd, ids, 8, wsel, 8,
                                 tsg, dwgs.p, dwus.p, Kg, tsd, dwds.p, Ng, ws,
                                 with_shared ? 1 : 0, x.data(), x.size(), y.data(), y.size());
        if (rc != 0) {
            printf("FAIL moe bench rc=%d\n", rc);
            g_fail++;
            return;
        }
    }
    auto t1 = std::chrono::steady_clock::now();
    const double fused_us = std::chrono::duration<double, std::micro>(t1 - t0).count() / iters;
    auto legacy = [&]() {
        for (int i = 0; i < 8; ++i) {
            const int e = (int)ids[i];
            qk_h_gemv_q8(tg, dwg.p + (uint64_t)e * Ng * rbg, Kg, Ng, x.data(), x.size(), gate.data(), gate.size());
            qk_h_gemv_q8(tg, dwu.p + (uint64_t)e * Ng * rbg, Kg, Ng, x.data(), x.size(), up.data(), up.size());
            for (int r = 0; r < Ng; ++r) {
                float g = gate[(size_t)r];
                act[(size_t)r] = (g / (1.0f + expf(-g))) * up[(size_t)r];
            }
            qk_h_gemv_q8(td, dwd.p + (uint64_t)e * Nd * rbd, Ng, Nd, act.data(), act.size(), down.data(), down.size());
            for (int r = 0; r < Nd; ++r) y[(size_t)r] += down[(size_t)r] * wsel[i];
        }
        if (with_shared) {
            qk_h_gemv_q8(tsg, dwgs.p, Kg, Ng, x.data(), x.size(), gate.data(), gate.size());
            qk_h_gemv_q8(tsg, dwus.p, Kg, Ng, x.data(), x.size(), up.data(), up.size());
            for (int r = 0; r < Ng; ++r) {
                float g = gate[(size_t)r];
                act[(size_t)r] = (g / (1.0f + expf(-g))) * up[(size_t)r];
            }
            qk_h_gemv_q8(tsd, dwds.p, Ng, Nd, act.data(), act.size(), down.data(), down.size());
            for (int r = 0; r < Nd; ++r) y[(size_t)r] += down[(size_t)r] * ws;
        }
    };
    auto t2 = std::chrono::steady_clock::now();
    for (int it = 0; it < iters; ++it) legacy();
    auto t3 = std::chrono::steady_clock::now();
    const double legacy_us = std::chrono::duration<double, std::micro>(t3 - t2).count() / iters;
    printf("moe layer (%s): fused=%.1f us  legacy=%0.1f us  speedup=%.2fx\n",
           with_shared ? "8+shared" : "8 routed", fused_us, legacy_us, legacy_us / fused_us);
}

static void bench_moe_single() {
    const int Kg = 2048, Ng = 512, Nd = 2048, n_exp = 8;
    const int tg = 23, td = 12;
    std::vector<uint8_t> wg, wu, wd;
    gen_weights(tg, Kg, n_exp * Ng, 9101u, wg);
    gen_weights(tg, Kg, n_exp * Ng, 9102u, wu);
    gen_weights(td, Ng, n_exp * Nd, 9103u, wd);
    std::vector<float> x;
    gen_x(Kg, 9104u, x);
    const uint32_t ids[1] = {3};
    const float wsel[1] = {0.25f};
    DevBufQ dwg, dwu, dwd;
    qk_alloc(&dwg.p, wg.size());
    qk_alloc(&dwu.p, wu.size());
    qk_alloc(&dwd.p, wd.size());
    qk_upload(dwg.p, wg.data(), wg.size());
    qk_upload(dwu.p, wu.data(), wu.size());
    qk_upload(dwd.p, wd.data(), wd.size());
    const size_t rbg = qk_row_bytes(tg, Kg);
    const size_t rbd = qk_row_bytes(td, Ng);
    std::vector<float> y((size_t)Nd, 0.0f);
    std::vector<float> gate((size_t)Ng), up((size_t)Ng), act((size_t)Ng), down((size_t)Nd);
    const int iters = 200;
    auto t0 = std::chrono::steady_clock::now();
    for (int it = 0; it < iters; ++it) {
        int rc = qk_h_moe_ffn_q8(tg, dwg.p, dwu.p, Kg, Ng, td, dwd.p, Ng, Nd, ids, 1, wsel, 1,
                                 0, 0, 0, Kg, 0, 0, Ng, 0.0f, 0, x.data(), x.size(), y.data(),
                                 y.size());
        if (rc != 0) {
            printf("FAIL moe single bench rc=%d\n", rc);
            g_fail++;
            return;
        }
    }
    auto t1 = std::chrono::steady_clock::now();
    const double fused_us = std::chrono::duration<double, std::micro>(t1 - t0).count() / iters;
    auto t2 = std::chrono::steady_clock::now();
    for (int it = 0; it < iters; ++it) {
        const int e = (int)ids[0];
        qk_h_gemv_q8(tg, dwg.p + (uint64_t)e * Ng * rbg, Kg, Ng, x.data(), x.size(), gate.data(), gate.size());
        qk_h_gemv_q8(tg, dwu.p + (uint64_t)e * Ng * rbg, Kg, Ng, x.data(), x.size(), up.data(), up.size());
        for (int r = 0; r < Ng; ++r) {
            float g = gate[(size_t)r];
            act[(size_t)r] = (g / (1.0f + expf(-g))) * up[(size_t)r];
        }
        qk_h_gemv_q8(td, dwd.p + (uint64_t)e * Nd * rbd, Ng, Nd, act.data(), act.size(), down.data(), down.size());
        for (int r = 0; r < Nd; ++r) y[(size_t)r] = down[(size_t)r] * wsel[0];
    }
    auto t3 = std::chrono::steady_clock::now();
    const double legacy_us = std::chrono::duration<double, std::micro>(t3 - t2).count() / iters;
    printf("moe single expert: fused=%.1f us  legacy=%.1f us  speedup=%.2fx\n", fused_us, legacy_us,
           legacy_us / fused_us);
}

static float bench_q8(int type, uint64_t w, int K, int N, uint64_t ad, uint64_t yd, int iters) {
    const int nb = K / 256;
    const size_t nact = (size_t)nb * sizeof(qk_act_block);
    cudaEvent_t e0, e1;
    cudaEventCreate(&e0);
    cudaEventCreate(&e1);
    float best = 1e30f;
    for (int rep = 0; rep < 3; ++rep) {
        qk_sync();
        cudaEventRecord(e0);
        for (int i = 0; i < iters; ++i) {
            qk_gemv_q8(type, w, K, N, (const void*)(uintptr_t)ad, nact, (float*)(uintptr_t)yd, (size_t)N);
        }
        cudaEventRecord(e1);
        cudaEventSynchronize(e1);
        float ms = 0.0f;
        cudaEventElapsedTime(&ms, e0, e1);
        ms /= (float)iters;
        if (ms < best) best = ms;
    }
    cudaEventDestroy(e0);
    cudaEventDestroy(e1);
    return best;
}

int main(int argc, char** argv) {
    const bool only_moe = argc > 1 && strcmp(argv[1], "--moe-bench") == 0;
    const bool do_bench = !(argc > 1 && (strcmp(argv[1], "--no-bench") == 0 || only_moe));
    if (qk_init() != 0) {
        printf("qk_init failed\n");
        return 2;
    }
    const TypeInfo* tis[DQ_NTYPES];
    for (int i = 0; i < DQ_NTYPES; ++i) {
        tis[i] = NULL;
        for (int j = 0; j < NTYPES; ++j) {
            if (TYPES[j].id == DQ_TYPES[i]) tis[i] = &TYPES[j];
        }
    }
    struct Case {
        int K, N;
    };
    const Case cases[] = {
        {256, 1}, {256, 3}, {256, 8192}, {512, 5}, {512, 2048},
        {2048, 1}, {2048, 7}, {2048, 17}, {2048, 512}, {2048, 260},
        {2048, 8192}, {4096, 129}, {4096, 2048}, {8192, 2}, {8192, 260},
    };
    const int ncases = (int)(sizeof(cases) / sizeof(cases[0]));
    for (int t = 0; t < DQ_NTYPES; ++t) {
        for (int c = 0; c < ncases; ++c) {
            int K = cases[c].K;
            int N = cases[c].N;
            if (qk_row_bytes(tis[t]->id, K) == 0) continue;
            check_q8(tis[t]->id, *tis[t], K, N, 0x1234u + (uint64_t)t * 100 + (uint64_t)c, N <= 3);
        }
    }
    check_moe("IQ4_XS/Q4_K+sQ8_0", 23, 12, 8, 8, 2048, 512, 2048, 16, 8, true, 0x777u, true);
    check_moe("IQ4_XS/Q4_K noshared", 23, 12, 0, 0, 2048, 512, 2048, 16, 8, false, 0x778u, true);
    check_moe("Q8_0/Q8_0+sQ6_K", 8, 8, 14, 14, 1024, 512, 1024, 8, 6, true, 0x779u, false);
    check_moe("Q5_K/Q5_K+sQ5_K", 13, 13, 13, 13, 1024, 512, 1024, 8, 5, true, 0x77au, false);
    check_moe("Q6_K/Q6_K+sIQ4_XS", 14, 14, 23, 23, 2048, 512, 1024, 8, 4, true, 0x77bu, false);
    check_shexp("Q8_0/Q8_0", 8, 8, 2048, 512, 2048, 0x77cu);
    check_shexp("IQ4_XS/Q4_K", 23, 12, 2048, 512, 2048, 0x77du);
    printf("correctness: %s (failures=%d)\n", g_fail == 0 ? "PASS" : "FAIL", g_fail);

    if (do_bench) {
        struct Shape {
            int K, N;
        };
        const Shape shapes[] = {
            {2048, 8192}, {4096, 2048}, {8192, 256}, {8192, 260},
            {2048, 512}, {512, 2048}, {256, 8192}, {2048, 260},
        };
        const int nshapes = (int)(sizeof(shapes) / sizeof(shapes[0]));
        printf("type    K      N      iters   fp32_us  fp32_GBs   q8_us   q8_GBs   speedup\n");
        for (int t = 0; t < DQ_NTYPES; ++t) {
            int type = tis[t]->id;
            for (int s = 0; s < nshapes; ++s) {
                int K = shapes[s].K;
                int N = shapes[s].N;
                size_t rb = qk_row_bytes(type, K);
                if (rb == 0) continue;
                std::vector<uint8_t> w;
                gen_weights(type, K, N, 777u + (uint64_t)type * 13 + (uint64_t)s, w);
                std::vector<float> x;
                gen_x(K, 999u, x);
                const int nb = K / 256;
                std::vector<uint8_t> act((size_t)nb * sizeof(qk_act_block));
                qk_pack_act_q8(x.data(), K, act.data());
                DevBufQ dw, dx, da, dy;
                qk_alloc(&dw.p, w.size());
                qk_alloc(&dx.p, (size_t)K * 4);
                qk_alloc(&da.p, act.size());
                qk_alloc(&dy.p, (size_t)N * 4);
                qk_upload(dw.p, w.data(), w.size());
                qk_upload(dx.p, x.data(), (size_t)K * 4);
                qk_upload(da.p, act.data(), act.size());
                double wbytes = (double)N * (double)rb;
                int iters = (int)(5e8 / (wbytes + 1024.0));
                if (iters < 20) iters = 20;
                if (iters > 2000) iters = 2000;
                float us32 = bench_gemv(type, dw.p, K, N, dx.p, dy.p, iters) * 1000.0f;
                float us8 = bench_q8(type, dw.p, K, N, da.p, dy.p, iters) * 1000.0f;
                double g32 = (wbytes + (double)K * 4 + (double)N * 4) / (us32 * 1e3);
                double g8 = (wbytes + (double)act.size() + (double)N * 4) / (us8 * 1e3);
                printf("%-7s %-6d %-6d %-7d %8.2f %8.1f  %8.2f %8.1f  %6.2fx\n", tis[t]->name, K, N, iters,
                       us32, g32, us8, g8, us32 / us8);
            }
        }
    }
    if (do_bench || only_moe) {
        bench_moe_layer(false);
        bench_moe_layer(true);
        bench_moe_single();
    }
    qk_shutdown();
    return g_fail == 0 ? 0 : 1;
}
