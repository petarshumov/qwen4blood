#include <cuda_runtime.h>
#include <stddef.h>
#include <stdint.h>
#include <string.h>

#include "qkernels.h"
#include "qshim_internal.h"
#include "qprof.h"

int qk_h_alloc(uint64_t * out, size_t n_out, uint64_t bytes) {
    (void) n_out;
    return qk_alloc(out, bytes);
}

int qk_h_free_vram(uint64_t * out, size_t n_out) {
    if (out == NULL || n_out < 2) {
        return -1;
    }
    if (qk_init() != 0) {
        return 3;
    }
    size_t free_bytes = 0;
    size_t total_bytes = 0;
    if (cudaMemGetInfo(&free_bytes, &total_bytes) != cudaSuccess) {
        cudaGetLastError();
        return -2;
    }
    out[0] = (uint64_t) free_bytes;
    out[1] = (uint64_t) total_bytes;
    return 0;
}

static float * g_hx = NULL;
static float * g_hy = NULL;
static size_t g_caphx = 0;
static size_t g_caphy = 0;
static float * g_dx = NULL;
static float * g_dy = NULL;
static size_t g_capdx = 0;
static size_t g_capdy = 0;

static int grow_host(float ** pp, size_t * cap, size_t need) {
    if (*cap >= need) {
        return 0;
    }
    size_t ncap = (*cap == 0) ? 4096 : *cap;
    while (ncap < need) {
        ncap *= 2;
    }
    float * p = NULL;
    if (cudaHostAlloc((void **) &p, ncap * sizeof(float), cudaHostAllocDefault) != cudaSuccess) {
        cudaGetLastError();
        return -2;
    }
    if (*pp != NULL) {
        cudaFreeHost(*pp);
    }
    *pp = p;
    *cap = ncap;
    return 0;
}

static int grow_dev(float ** pp, size_t * cap, size_t need) {
    if (*cap >= need) {
        return 0;
    }
    size_t ncap = (*cap == 0) ? 4096 : *cap;
    while (ncap < need) {
        ncap *= 2;
    }
    float * p = NULL;
    if (cudaMalloc((void **) &p, ncap * sizeof(float)) != cudaSuccess) {
        cudaGetLastError();
        return -2;
    }
    if (*pp != NULL) {
        cudaFree(*pp);
    }
    *pp = p;
    *cap = ncap;
    return 0;
}

int qk_h_gemv(int ggml_type, uint64_t w, int K, int N, const float * x, size_t nx, float * y, size_t ny) {
    QP_TRACE("h_gemv");
    if (K <= 0 || N <= 0 || nx < (size_t) K || ny < (size_t) N) {
        return -1;
    }
    size_t k = (size_t) K;
    size_t n = (size_t) N;
    if (grow_dev(&g_dx, &g_capdx, k) != 0) return -2;
    if (grow_dev(&g_dy, &g_capdy, n) != 0) return -2;
    if (grow_host(&g_hx, &g_caphx, k) != 0) return -2;
    if (grow_host(&g_hy, &g_caphy, n) != 0) return -2;
    memcpy(g_hx, x, k * sizeof(float));
    if (cudaMemcpyAsync(g_dx, g_hx, k * sizeof(float), cudaMemcpyHostToDevice, 0) != cudaSuccess) {
        cudaGetLastError();
        return -2;
    }
    int rc = qk_gemv(ggml_type, w, K, N, g_dx, k, g_dy, n);
    if (rc != 0) {
        cudaStreamSynchronize(0);
        return rc;
    }
    if (cudaMemcpyAsync(g_hy, g_dy, n * sizeof(float), cudaMemcpyDeviceToHost, 0) != cudaSuccess) {
        cudaGetLastError();
        return -2;
    }
    if (cudaStreamSynchronize(0) != cudaSuccess) {
        cudaGetLastError();
        return -2;
    }
    memcpy(y, g_hy, n * sizeof(float));
    return 0;
}

int qk_h_gemv_batch(int ggml_type, uint64_t w, int K, int N, const float * x, size_t nx, int batch, float * y, size_t ny) {
    QP_TRACE("h_gemv_batch");
    if (K <= 0 || N <= 0 || batch <= 0) {
        return -1;
    }
    size_t needx = (size_t) batch * (size_t) K;
    size_t needy = (size_t) batch * (size_t) N;
    if (nx < needx || ny < needy) {
        return -1;
    }
    if (grow_dev(&g_dx, &g_capdx, needx) != 0) return -2;
    if (grow_dev(&g_dy, &g_capdy, needy) != 0) return -2;
    if (grow_host(&g_hx, &g_caphx, needx) != 0) return -2;
    if (grow_host(&g_hy, &g_caphy, needy) != 0) return -2;
    memcpy(g_hx, x, needx * sizeof(float));
    if (cudaMemcpyAsync(g_dx, g_hx, needx * sizeof(float), cudaMemcpyHostToDevice, 0) != cudaSuccess) {
        cudaGetLastError();
        return -2;
    }
    int rc = qk_gemv_batch(ggml_type, w, K, N, g_dx, needx, batch, g_dy, needy);
    if (rc != 0) {
        cudaStreamSynchronize(0);
        return rc;
    }
    if (cudaMemcpyAsync(g_hy, g_dy, needy * sizeof(float), cudaMemcpyDeviceToHost, 0) != cudaSuccess) {
        cudaGetLastError();
        return -2;
    }
    if (cudaStreamSynchronize(0) != cudaSuccess) {
        cudaGetLastError();
        return -2;
    }
    memcpy(y, g_hy, needy * sizeof(float));
    return 0;
}

void qk_shim_core_shutdown(void) {
    if (g_dx) cudaFree(g_dx);
    if (g_dy) cudaFree(g_dy);
    if (g_hx) cudaFreeHost(g_hx);
    if (g_hy) cudaFreeHost(g_hy);
    g_dx = NULL;
    g_dy = NULL;
    g_hx = NULL;
    g_hy = NULL;
    g_capdx = 0;
    g_capdy = 0;
    g_caphx = 0;
    g_caphy = 0;
}
