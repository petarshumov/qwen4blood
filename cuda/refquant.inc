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

