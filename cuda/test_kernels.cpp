#include "qkernels.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <stdint.h>

#include <algorithm>
#include <chrono>
#include <random>
#include <vector>

struct TypeInfo {
    int id;
    const char* name;
    int block;
    int block_bytes;
};

static const TypeInfo TYPES[] = {
    {0,  "F32",    1,   4},
    {1,  "F16",    1,   2},
    {30, "BF16",   1,   2},
    {8,  "Q8_0",   32,  34},
    {12, "Q4_K",   256, 144},
    {13, "Q5_K",   256, 176},
    {14, "Q6_K",   256, 210},
    {20, "IQ4_NL", 32,  18},
    {23, "IQ4_XS", 256, 136},
};
static const int NTYPES = (int)(sizeof(TYPES) / sizeof(TYPES[0]));

static const int KVALUES_IQ4NL[16] = {
    -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113
};

static inline uint16_t f32_to_f16(float f) {
    uint32_t u;
    memcpy(&u, &f, 4);
    uint32_t sign = (u >> 16) & 0x8000u;
    int32_t exp = (int32_t)((u >> 23) & 0xFF) - 127 + 15;
    uint32_t mant = u & 0x7FFFFFu;
    if (((u >> 23) & 0xFF) == 0xFF) return (uint16_t)(sign | 0x7C00u | (mant ? 0x200u : 0u));
    if (exp <= 0) {
        if (exp < -10) return (uint16_t)sign;
        mant |= 0x800000u;
        int shift = 14 - exp;
        uint32_t half = mant >> shift;
        mant &= (1u << shift) - 1u;
        uint32_t halfway = 1u << (shift - 1);
        if (mant > halfway || (mant == halfway && (half & 1))) half += 1;
        return (uint16_t)(sign | half);
    }
    mant += 0xFFFu + ((mant >> 13) & 1u);
    if (mant & 0x800000u) {
        mant = 0;
        exp += 1;
    }
    if (exp >= 31) return (uint16_t)(sign | 0x7C00u);
    return (uint16_t)(sign | ((uint32_t)exp << 10) | (mant >> 13));
}

static inline float f16_to_f32(uint16_t h) {
    uint32_t sign = ((uint32_t)h & 0x8000u) << 16;
    uint32_t e = (h >> 10) & 0x1Fu;
    uint32_t m = h & 0x3FFu;
    if (e == 0) {
        if (m == 0) {
            uint32_t u = sign;
            float f;
            memcpy(&f, &u, 4);
            return f;
        }
        float v = ldexpf((float)m, -24);
        return sign ? -v : v;
    }
    if (e == 31) {
        uint32_t u = sign | 0x7F800000u | (m << 13);
        float f;
        memcpy(&f, &u, 4);
        return f;
    }
    uint32_t u = sign | ((e - 15 + 127) << 23) | (m << 13);
    float f;
    memcpy(&f, &u, 4);
    return f;
}

static inline uint16_t f32_to_bf16(float f) {
    uint32_t u;
    memcpy(&u, &f, 4);
    u += 0x7FFFu + ((u >> 16) & 1u);
    return (uint16_t)(u >> 16);
}

static inline float bf16_to_f32(uint16_t h) {
    uint32_t u = (uint32_t)h << 16;
    float f;
    memcpy(&f, &u, 4);
    return f;
}

static inline uint16_t rd16(const uint8_t* p) {
    uint16_t v;
    memcpy(&v, p, 2);
    return v;
}

static inline void wr16(uint8_t* p, uint16_t v) {
    memcpy(p, &v, 2);
}

static inline float half_at(const uint8_t* p) {
    return f16_to_f32(rd16(p));
}

static void get_scale_min_k4(int j, const uint8_t* q, uint8_t* d, uint8_t* m) {
    if (j < 4) {
        *d = q[j] & 63;
        *m = q[j + 4] & 63;
    } else {
        *d = (q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4);
        *m = (q[j + 4] >> 4) | ((q[j] >> 6) << 4);
    }
}

static void dequant_row(int type, const uint8_t* row, int K, float* y) {
    switch (type) {
        case 0: {
            memcpy(y, row, (size_t)K * 4);
            break;
        }
        case 1: {
            for (int i = 0; i < K; ++i) y[i] = half_at(row + 2 * i);
            break;
        }
        case 30: {
            for (int i = 0; i < K; ++i) y[i] = bf16_to_f32(rd16(row + 2 * i));
            break;
        }
        case 8: {
            int nb = K / 32;
            for (int b = 0; b < nb; ++b) {
                const uint8_t* blk = row + 34 * b;
                float d = half_at(blk);
                const int8_t* qs = reinterpret_cast<const int8_t*>(blk + 2);
                for (int j = 0; j < 32; ++j) y[32 * b + j] = d * (float)qs[j];
            }
            break;
        }
        case 12: {
            int nb = K / 256;
            for (int b = 0; b < nb; ++b) {
                const uint8_t* blk = row + 144 * b;
                float d = half_at(blk);
                float dmin = half_at(blk + 2);
                const uint8_t* sc = blk + 4;
                const uint8_t* q = blk + 16;
                int is = 0;
                uint8_t s, m;
                for (int j = 0; j < 256; j += 64) {
                    get_scale_min_k4(is + 0, sc, &s, &m);
                    float d1 = d * (float)s, m1 = dmin * (float)m;
                    get_scale_min_k4(is + 1, sc, &s, &m);
                    float d2 = d * (float)s, m2 = dmin * (float)m;
                    for (int l = 0; l < 32; ++l) y[256 * b + j + l] = d1 * (float)(q[l] & 0xF) - m1;
                    for (int l = 0; l < 32; ++l) y[256 * b + j + 32 + l] = d2 * (float)(q[l] >> 4) - m2;
                    q += 32;
                    is += 2;
                }
            }
            break;
        }
        case 13: {
            int nb = K / 256;
            for (int b = 0; b < nb; ++b) {
                const uint8_t* blk = row + 176 * b;
                float d = half_at(blk);
                float dmin = half_at(blk + 2);
                const uint8_t* sc = blk + 4;
                const uint8_t* qh = blk + 16;
                const uint8_t* ql = blk + 48;
                int is = 0;
                uint8_t s, m;
                uint8_t u1 = 1, u2 = 2;
                for (int j = 0; j < 256; j += 64) {
                    get_scale_min_k4(is + 0, sc, &s, &m);
                    float d1 = d * (float)s, m1 = dmin * (float)m;
                    get_scale_min_k4(is + 1, sc, &s, &m);
                    float d2 = d * (float)s, m2 = dmin * (float)m;
                    for (int l = 0; l < 32; ++l)
                        y[256 * b + j + l] = d1 * ((float)(ql[l] & 0xF) + (qh[l] & u1 ? 16.f : 0.f)) - m1;
                    for (int l = 0; l < 32; ++l)
                        y[256 * b + j + 32 + l] = d2 * ((float)(ql[l] >> 4) + (qh[l] & u2 ? 16.f : 0.f)) - m2;
                    ql += 32;
                    is += 2;
                    u1 <<= 2;
                    u2 <<= 2;
                }
            }
            break;
        }
        case 14: {
            int nb = K / 256;
            for (int b = 0; b < nb; ++b) {
                const uint8_t* blk = row + 210 * b;
                float d = half_at(blk + 208);
                const uint8_t* ql = blk;
                const uint8_t* qh = blk + 128;
                const int8_t* sc = reinterpret_cast<const int8_t*>(blk + 192);
                float* out = y + 256 * b;
                for (int n = 0; n < 256; n += 128) {
                    for (int l = 0; l < 32; ++l) {
                        int is = l / 16;
                        int q1 = (int)((ql[l + 0] & 0xF) | (((qh[l] >> 0) & 3) << 4)) - 32;
                        int q2 = (int)((ql[l + 32] & 0xF) | (((qh[l] >> 2) & 3) << 4)) - 32;
                        int q3 = (int)((ql[l + 0] >> 4) | (((qh[l] >> 4) & 3) << 4)) - 32;
                        int q4 = (int)((ql[l + 32] >> 4) | (((qh[l] >> 6) & 3) << 4)) - 32;
                        out[n + l + 0] = d * (float)sc[is + 0] * (float)q1;
                        out[n + l + 32] = d * (float)sc[is + 2] * (float)q2;
                        out[n + l + 64] = d * (float)sc[is + 4] * (float)q3;
                        out[n + l + 96] = d * (float)sc[is + 6] * (float)q4;
                    }
                    ql += 64;
                    qh += 32;
                    sc += 8;
                }
            }
            break;
        }
        case 20: {
            int nb = K / 32;
            for (int b = 0; b < nb; ++b) {
                const uint8_t* blk = row + 18 * b;
                float d = half_at(blk);
                const uint8_t* qs = blk + 2;
                for (int j = 0; j < 16; ++j) {
                    y[32 * b + j] = d * (float)KVALUES_IQ4NL[qs[j] & 0xF];
                    y[32 * b + j + 16] = d * (float)KVALUES_IQ4NL[qs[j] >> 4];
                }
            }
            break;
        }
        case 23: {
            int nb = K / 256;
            for (int b = 0; b < nb; ++b) {
                const uint8_t* blk = row + 136 * b;
                float d = half_at(blk);
                uint32_t sh = rd16(blk + 2);
                const uint8_t* sl = blk + 4;
                const uint8_t* qs = blk + 8;
                for (int ib = 0; ib < 8; ++ib) {
                    int ls = ((sl[ib / 2] >> (4 * (ib % 2))) & 0xF) | (((sh >> (2 * ib)) & 3) << 4);
                    float dl = d * (float)(ls - 32);
                    for (int j = 0; j < 16; ++j) {
                        y[256 * b + 32 * ib + j] = dl * (float)KVALUES_IQ4NL[qs[j] & 0xF];
                        y[256 * b + 32 * ib + j + 16] = dl * (float)KVALUES_IQ4NL[qs[j] >> 4];
                    }
                    qs += 16;
                }
            }
            break;
        }
        default:
            break;
    }
}

static void cpu_dot_row(int type, const uint8_t* row, int K, const float* x, double* out_dot, double* out_abs,
                        std::vector<float>& tmp) {
    if ((int)tmp.size() < K) tmp.resize(K);
    dequant_row(type, row, K, tmp.data());
    double s = 0.0, a = 0.0;
    for (int i = 0; i < K; ++i) {
        double w = (double)tmp[i];
        double xv = (double)x[i];
        s += w * xv;
        a += fabs(w * xv);
    }
    *out_dot = s;
    *out_abs = a;
}

static void gen_weights(int type, int K, int N, uint64_t seed, std::vector<uint8_t>& out) {
    size_t rb = qk_row_bytes(type, K);
    out.assign((size_t)N * rb, 0);
    std::mt19937_64 rng(seed);
    std::normal_distribution<float> nd(0.0f, 0.5f);
    auto ur = [&](float lo, float hi) {
        return std::uniform_real_distribution<float>(lo, hi)(rng);
    };
    auto rb8 = [&]() { return (uint8_t)(rng() & 0xFFu); };
    for (int n = 0; n < N; ++n) {
        uint8_t* row = out.data() + (size_t)n * rb;
        switch (type) {
            case 0: {
                float* f = reinterpret_cast<float*>(row);
                for (int k = 0; k < K; ++k) f[k] = nd(rng);
                break;
            }
            case 1: {
                for (int k = 0; k < K; ++k) wr16(row + 2 * k, f32_to_f16(nd(rng)));
                break;
            }
            case 30: {
                for (int k = 0; k < K; ++k) wr16(row + 2 * k, f32_to_bf16(nd(rng)));
                break;
            }
            case 8: {
                int nb = K / 32;
                for (int b = 0; b < nb; ++b) {
                    float v[32];
                    float amax = 0.0f;
                    for (int j = 0; j < 32; ++j) {
                        v[j] = nd(rng);
                        if (fabsf(v[j]) > amax) amax = fabsf(v[j]);
                    }
                    float d = amax / 127.0f;
                    if (d == 0.0f) d = 1.0f / 127.0f;
                    uint8_t* blk = row + 34 * b;
                    wr16(blk, f32_to_f16(d));
                    int8_t* qs = reinterpret_cast<int8_t*>(blk + 2);
                    for (int j = 0; j < 32; ++j) {
                        long q = lrintf(v[j] / d);
                        if (q > 127) q = 127;
                        if (q < -127) q = -127;
                        qs[j] = (int8_t)q;
                    }
                }
                break;
            }
            case 12: {
                int nb = K / 256;
                for (int b = 0; b < nb; ++b) {
                    uint8_t* blk = row + 144 * b;
                    wr16(blk, f32_to_f16(ur(0.001f, 0.05f)));
                    wr16(blk + 2, f32_to_f16(ur(0.001f, 0.05f)));
                    for (int i = 0; i < 12; ++i) blk[4 + i] = rb8();
                    for (int i = 0; i < 128; ++i) blk[16 + i] = rb8();
                }
                break;
            }
            case 13: {
                int nb = K / 256;
                for (int b = 0; b < nb; ++b) {
                    uint8_t* blk = row + 176 * b;
                    wr16(blk, f32_to_f16(ur(0.001f, 0.05f)));
                    wr16(blk + 2, f32_to_f16(ur(0.001f, 0.05f)));
                    for (int i = 0; i < 12; ++i) blk[4 + i] = rb8();
                    for (int i = 0; i < 32; ++i) blk[16 + i] = rb8();
                    for (int i = 0; i < 128; ++i) blk[48 + i] = rb8();
                }
                break;
            }
            case 14: {
                int nb = K / 256;
                for (int b = 0; b < nb; ++b) {
                    uint8_t* blk = row + 210 * b;
                    for (int i = 0; i < 128; ++i) blk[i] = rb8();
                    for (int i = 0; i < 64; ++i) blk[128 + i] = rb8();
                    for (int i = 0; i < 16; ++i) blk[192 + i] = (uint8_t)(int8_t)((int)(rng() % 81) - 40);
                    wr16(blk + 208, f32_to_f16(ur(0.001f, 0.02f)));
                }
                break;
            }
            case 20: {
                int nb = K / 32;
                for (int b = 0; b < nb; ++b) {
                    uint8_t* blk = row + 18 * b;
                    wr16(blk, f32_to_f16(ur(0.005f, 0.2f)));
                    for (int i = 0; i < 16; ++i) blk[2 + i] = rb8();
                }
                break;
            }
            case 23: {
                int nb = K / 256;
                for (int b = 0; b < nb; ++b) {
                    uint8_t* blk = row + 136 * b;
                    wr16(blk, f32_to_f16(ur(0.001f, 0.02f)));
                    wr16(blk + 2, (uint16_t)(rng() & 0xFFFFu));
                    for (int i = 0; i < 4; ++i) blk[4 + i] = rb8();
                    for (int i = 0; i < 128; ++i) blk[8 + i] = rb8();
                }
                break;
            }
            default:
                break;
        }
    }
}

static void gen_x(int K, uint64_t seed, std::vector<float>& x) {
    x.resize(K);
    std::mt19937_64 rng(seed);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    for (int i = 0; i < K; ++i) x[i] = nd(rng);
}

static const double REL_TOL = 1e-4;
static const double ABS_TOL = 2e-3;

static int g_failures = 0;

struct DevBuf {
    uint64_t p = 0;
    ~DevBuf() {
        if (p) qk_free(p);
    }
};

static bool check_gemv(const TypeInfo& ti, int K, int N, uint64_t seed, int xmisalign) {
    size_t rb = qk_row_bytes(ti.id, K);
    if (rb == 0) {
        printf("FAIL %s K=%d N=%d: qk_row_bytes=0\n", ti.name, K, N);
        g_failures++;
        return false;
    }
    std::vector<uint8_t> hw;
    gen_weights(ti.id, K, N, seed, hw);
    std::vector<float> hx;
    gen_x(K + (xmisalign ? 1 : 0), seed ^ 0x9E3779B97F4A7C15ull, hx);
    if (xmisalign) memmove(hx.data() + 1, hx.data(), (size_t)K * 4), hx[0] = 0.0f;

    DevBuf dw, dx, dy;
    if (qk_alloc(&dw.p, hw.size()) || qk_alloc(&dx.p, hx.size() * 4) || qk_alloc(&dy.p, (size_t)N * 4)) {
        printf("FAIL %s K=%d N=%d: qk_alloc failed\n", ti.name, K, N);
        g_failures++;
        return false;
    }
    if (qk_upload(dw.p, hw.data(), hw.size()) || qk_upload(dx.p, hx.data(), hx.size() * 4)) {
        printf("FAIL %s K=%d N=%d: qk_upload failed\n", ti.name, K, N);
        g_failures++;
        return false;
    }
    const float* xd = reinterpret_cast<const float*>(dx.p) + (xmisalign ? 1 : 0);
    float* yd = reinterpret_cast<float*>(dy.p);
    int rc = qk_gemv(ti.id, dw.p, K, N, xd, (size_t)K, yd, (size_t)N);
    if (rc != 0) {
        printf("FAIL %s K=%d N=%d: qk_gemv rc=%d\n", ti.name, K, N, rc);
        g_failures++;
        return false;
    }
    if (qk_sync() != 0) {
        printf("FAIL %s K=%d N=%d: qk_sync failed\n", ti.name, K, N);
        g_failures++;
        return false;
    }
    std::vector<float> hy(N);
    if (qk_download(hy.data(), dy.p, (size_t)N * 4) != 0) {
        printf("FAIL %s K=%d N=%d: qk_download failed\n", ti.name, K, N);
        g_failures++;
        return false;
    }

    std::vector<float> tmp;
    double worst = 0.0;
    int worst_row = -1;
    double worst_abs = 0.0, worst_ref = 0.0;
    const float* xv = hx.data() + (xmisalign ? 1 : 0);
    for (int n = 0; n < N; ++n) {
        double dot, absSum;
        cpu_dot_row(ti.id, hw.data() + (size_t)n * rb, K, xv, &dot, &absSum, tmp);
        double err = fabs((double)hy[n] - dot);
        double rel = err / (absSum + 1.0);
        if (rel > worst) {
            worst = rel;
            worst_row = n;
            worst_abs = absSum;
            worst_ref = dot;
        }
        if (err > REL_TOL * absSum + ABS_TOL) {
            printf("FAIL %s K=%d N=%d row=%d: gpu=%.8g ref=%.8g err=%.3g absSum=%.3g tol=%.3g\n", ti.name, K, N, n,
                   (double)hy[n], dot, err, absSum, REL_TOL * absSum + ABS_TOL);
            g_failures++;
            return false;
        }
    }
    printf("ok   %-7s K=%-5d N=%-6d misalign=%d max_rel_err=%.2e (row %d ref=%.6g absSum=%.6g)\n", ti.name, K, N,
           xmisalign, worst, worst_row, worst_ref, worst_abs);
    return true;
}

static bool check_batch(const TypeInfo& ti, int K, int N, int batch, uint64_t seed) {
    size_t rb = qk_row_bytes(ti.id, K);
    std::vector<uint8_t> hw;
    gen_weights(ti.id, K, N, seed, hw);
    std::vector<float> hx;
    gen_x(K * batch, seed ^ 0x5555ull, hx);
    DevBuf dw, dx, dy;
    if (qk_alloc(&dw.p, hw.size()) || qk_alloc(&dx.p, hx.size() * 4) || qk_alloc(&dy.p, (size_t)batch * N * 4)) {
        printf("FAIL %s batch=%d: alloc\n", ti.name, batch);
        g_failures++;
        return false;
    }
    qk_upload(dw.p, hw.data(), hw.size());
    qk_upload(dx.p, hx.data(), hx.size() * 4);
    int rc = qk_gemv_batch(ti.id, dw.p, K, N, reinterpret_cast<const float*>(dx.p), (size_t)batch * K, batch,
                           reinterpret_cast<float*>(dy.p), (size_t)batch * N);
    if (rc != 0 || qk_sync() != 0) {
        printf("FAIL %s batch=%d: rc=%d\n", ti.name, batch, rc);
        g_failures++;
        return false;
    }
    std::vector<float> hy((size_t)batch * N);
    qk_download(hy.data(), dy.p, hy.size() * 4);
    std::vector<float> tmp;
    double worst = 0.0;
    for (int b = 0; b < batch; ++b) {
        for (int n = 0; n < N; ++n) {
            double dot, absSum;
            cpu_dot_row(ti.id, hw.data() + (size_t)n * rb, K, hx.data() + (size_t)b * K, &dot, &absSum, tmp);
            double err = fabs((double)hy[(size_t)b * N + n] - dot);
            double rel = err / (absSum + 1.0);
            if (rel > worst) worst = rel;
            if (err > REL_TOL * absSum + ABS_TOL) {
                printf("FAIL %s K=%d N=%d batch=%d b=%d n=%d: gpu=%.8g ref=%.8g err=%.3g absSum=%.3g\n", ti.name, K,
                       N, batch, b, n, (double)hy[(size_t)b * N + n], dot, err, absSum);
                g_failures++;
                return false;
            }
        }
    }
    printf("ok   %-7s batch K=%d N=%d batch=%d max_rel_err=%.2e\n", ti.name, K, N, batch, worst);
    return true;
}

static double now_s() {
    using clock = std::chrono::steady_clock;
    return std::chrono::duration<double>(clock::now().time_since_epoch()).count();
}

static void bench_case(const TypeInfo& ti, int K, int N, int batch) {
    size_t rb = qk_row_bytes(ti.id, K);
    if (rb == 0) {
        printf("bad shape %s K=%d\n", ti.name, K);
        return;
    }
    size_t wbytes = (size_t)N * rb;
    std::vector<uint8_t> hw;
    gen_weights(ti.id, K, N, 4242 + (uint64_t)ti.id, hw);
    std::vector<float> hx;
    gen_x(K * batch, 777, hx);
    DevBuf dw, dx, dy;
    if (qk_alloc(&dw.p, wbytes) || qk_alloc(&dx.p, hx.size() * 4) || qk_alloc(&dy.p, (size_t)batch * N * 4)) {
        printf("FAIL bench alloc %s K=%d N=%d\n", ti.name, K, N);
        g_failures++;
        return;
    }
    qk_upload(dw.p, hw.data(), wbytes);
    qk_upload(dx.p, hx.data(), hx.size() * 4);
    const float* xd = reinterpret_cast<const float*>(dx.p);
    float* yd = reinterpret_cast<float*>(dy.p);

    auto run = [&]() -> int {
        if (batch == 1)
            return qk_gemv(ti.id, dw.p, K, N, xd, (size_t)K, yd, (size_t)N);
        return qk_gemv_batch(ti.id, dw.p, K, N, xd, (size_t)batch * K, batch, yd, (size_t)batch * N);
    };
    for (int i = 0; i < 3; ++i) run();
    if (qk_sync() != 0) {
        printf("FAIL bench sync %s\n", ti.name);
        g_failures++;
        return;
    }
    double est = (double)wbytes / 150e9;
    int iters = (int)(0.20 / (est > 1e-7 ? est : 1e-7));
    iters = std::max(20, std::min(iters, 4000));
    double t0 = now_s();
    for (int i = 0; i < iters; ++i) {
        if (run() != 0) {
            printf("FAIL bench run %s\n", ti.name);
            g_failures++;
            return;
        }
    }
    if (qk_sync() != 0) {
        printf("FAIL bench sync2 %s\n", ti.name);
        g_failures++;
        return;
    }
    double t1 = now_s();
    double tper = (t1 - t0) / (double)iters;

    double lats[15];
    for (int i = 0; i < 15; ++i) {
        qk_sync();
        double a = now_s();
        run();
        qk_sync();
        lats[i] = now_s() - a;
    }
    std::sort(lats, lats + 15);
    double lat = lats[7];

    std::vector<float> hy((size_t)batch * N);
    qk_download(hy.data(), dy.p, hy.size() * 4);
    double cs = 0.0;
    for (size_t i = 0; i < hy.size(); ++i) cs += (double)hy[i];

    double bytes = (double)wbytes + 4.0 * K * batch + 4.0 * N * batch;
    double gbs = bytes / tper / 1e9;
    printf("%-7s %-6d %-6d %-4d %-6d %9.2f %8.1f %9.2f %12.4g\n", ti.name, K, N, batch, iters, tper * 1e6, gbs,
           lat * 1e6, cs);
}

int main(int argc, char** argv) {
    (void)argc;
    (void)argv;
    setvbuf(stdout, NULL, _IOLBF, 0);
    if (qk_init() != 0) {
        printf("qk_init failed\n");
        return 2;
    }
    printf("== qkernels correctness ==\n");
    for (int t = 0; t < NTYPES; ++t) {
        const TypeInfo& ti = TYPES[t];
        int B = ti.block;
        check_gemv(ti, B, 1, 0x100 + t, 0);
        check_gemv(ti, B, 3, 0x200 + t, 0);
        check_gemv(ti, 2048, 64, 0x300 + t, 0);
        check_gemv(ti, 2048, 257, 0x400 + t, 0);
        check_gemv(ti, 4096, 129, 0x500 + t, 0);
        check_gemv(ti, 2048, 8192, 0x600 + t, 0);
        check_gemv(ti, B * 2, 5, 0x680 + t, 0);
        check_gemv(ti, 16384, 2, 0x6A0 + t, 0);
        if (B == 1) {
            check_gemv(ti, 7, 3, 0x700 + t, 0);
            check_gemv(ti, 1, 2, 0x750 + t, 0);
            check_gemv(ti, 2048, 32, 0x780 + t, 1);
        }
        if (B == 32) {
            check_gemv(ti, 96, 5, 0x710 + t, 0);
        }
        if (B == 256) {
            check_gemv(ti, 512, 5, 0x720 + t, 0);
        }
    }
    printf("== batch correctness ==\n");
    for (int t = 0; t < NTYPES; ++t) {
        const TypeInfo& ti = TYPES[t];
        int K = ti.block == 1 ? 1024 : (ti.block == 32 ? 512 : 512);
        if (K % ti.block) K = ti.block * 4;
        check_batch(ti, K, 17, 3, 0x800 + t);
        check_batch(ti, K, 9, 9, 0x900 + t);
        check_batch(ti, ti.block * 2, 23, 8, 0xA00 + t);
        check_batch(ti, 2048, 8, 8, 0xB00 + t);
    }
    printf("== argument validation ==\n");
    {
        uint64_t wp = 0, xp = 0, yp = 0;
        qk_alloc(&wp, 1024);
        qk_alloc(&xp, 4096);
        qk_alloc(&yp, 4096);
        int bad = 0;
        if (qk_gemv(99, wp, 32, 1, (const float*)xp, 32, (float*)yp, 1) >= 0) bad++;
        if (qk_gemv(12, wp, 200, 1, (const float*)xp, 200, (float*)yp, 1) >= 0) bad++;
        if (qk_gemv(8, wp, 32, 1, (const float*)xp, 16, (float*)yp, 1) >= 0) bad++;
        if (qk_gemv(8, wp, 32, 1, (const float*)xp, 32, (float*)yp, 0) >= 0) bad++;
        if (qk_gemv(8, 0, 32, 1, (const float*)xp, 32, (float*)yp, 1) >= 0) bad++;
        if (qk_gemv(8, wp, -32, 1, (const float*)xp, 32, (float*)yp, 1) >= 0) bad++;
        if (qk_gemv_batch(8, wp, 32, 1, (const float*)xp, 32, 2, (float*)yp, 1) >= 0) bad++;
        if (qk_row_bytes(12, 200) != 0) bad++;
        if (qk_row_bytes(12, 256) != 144) bad++;
        if (qk_row_bytes(14, 4096) != 16 * 210) bad++;
        if (bad) {
            printf("FAIL validation: %d checks wrong\n", bad);
            g_failures++;
        } else {
            printf("ok   validation\n");
        }
        qk_free(wp);
        qk_free(xp);
        qk_free(yp);
    }
    printf("== benchmarks (GTX 1080 sm_61) ==\n");
    printf("%-7s %-6s %-6s %-4s %-6s %9s %8s %9s %12s\n", "type", "K", "N", "b", "iters", "us/op", "GB/s",
           "lat_us", "checksum");
    static const int SHAPES[][2] = {
        {2048, 8192},
        {4096, 2048},
        {8192, 256},
    };
    for (int t = 0; t < NTYPES; ++t) {
        for (int s = 0; s < 3; ++s) {
            bench_case(TYPES[t], SHAPES[s][0], SHAPES[s][1], 1);
        }
    }
    printf("== batch benchmarks ==\n");
    printf("%-7s %-6s %-6s %-4s %-6s %9s %8s %9s %12s\n", "type", "K", "N", "b", "iters", "us/op", "GB/s",
           "lat_us", "checksum");
    for (int t = 0; t < NTYPES; ++t) {
        bench_case(TYPES[t], 2048, 8192, 4);
    }
    for (int t = 0; t < NTYPES; ++t) {
        bench_case(TYPES[t], 2048, 8192, 2);
    }
    printf("== done, failures=%d ==\n", g_failures);
    qk_shutdown();
    return g_failures ? 1 : 0;
}