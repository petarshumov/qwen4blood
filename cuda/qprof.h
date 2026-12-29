#ifndef QPROF_H
#define QPROF_H

/*
 * qprof.h - optional CUDA host-call profiler (compiled out by default).
 *
 * Build with -DQ4B_PROF to instrument the host shims: QP_TRACE("label") opens
 * a scope that records elapsed wall time plus synchronize/memcpy call counts
 * and H2D/D2H byte totals. While Q4B_PROF is defined the cudaMemcpy/Async,
 * cudaMemcpy2D/Async, cudaStreamSynchronize and cudaMemsetAsync calls in the
 * including translation unit are remapped to accounting wrappers. Without
 * Q4B_PROF, QP_TRACE expands to nothing and no runtime hooks or output exist.
 *
 * Runtime dump: if the Q4B_PROF_OUT environment variable is set to any
 * non-NULL value, buffered events are dumped to stderr at process exit (the
 * variable's value is NOT used as a file path despite its name). Line format:
 *   QP <label> <t0_ns> <t1_ns> <sync_n> <sync_ns> <memcpy_n> <memcpy_ns> <h2d_bytes> <d2h_bytes> <depth>
 * Storage is a fixed 40000-event array per translation unit including this
 * header (events past the limit are dropped).
 *
 * This is an intentional opt-in developer profiler, not leftover debug output.
 */

#ifdef Q4B_PROF

#include <time.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <cuda_runtime.h>

static inline long long qp_now(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (long long)ts.tv_sec * 1000000000LL + (long long)ts.tv_nsec;
}

typedef struct QpScope {
    const char* name;
    long long t0;
    long long sync_ns;
    long long mcpys_ns;
    unsigned long long h2d;
    unsigned long long d2h;
    int sync_n;
    int mcpys_n;
    int depth;
    struct QpScope* prev;
} QpScope;

typedef struct {
    const char* name;
    long long t0;
    long long t1;
    long long sync_ns;
    long long mcpys_ns;
    unsigned long long h2d;
    unsigned long long d2h;
    int sync_n;
    int mcpys_n;
    int depth;
} QpEv;

#define QP_MAX 40000
static QpEv qp_evs[QP_MAX];
static int qp_nevs = 0;
static int qp_atexit_done = 0;
static QpScope* qp_cur = NULL;
static int qp_depth = 0;

static void qp_dump(void) {
    if (getenv("Q4B_PROF_OUT") == NULL) return;
    for (int i = 0; i < qp_nevs; ++i) {
        QpEv* e = &qp_evs[i];
        fprintf(stderr, "QP %s %lld %lld %d %lld %d %lld %llu %llu %d\n", e->name, e->t0, e->t1,
                e->sync_n, e->sync_ns, e->mcpys_n, e->mcpys_ns, e->h2d, e->d2h, e->depth);
    }
}

static void qp_cleanup(QpScope* s) {
    long long t1 = qp_now();
    if (qp_nevs < QP_MAX) {
        QpEv* e = &qp_evs[qp_nevs++];
        e->name = s->name;
        e->t0 = s->t0;
        e->t1 = t1;
        e->sync_ns = s->sync_ns;
        e->mcpys_ns = s->mcpys_ns;
        e->h2d = s->h2d;
        e->d2h = s->d2h;
        e->sync_n = s->sync_n;
        e->mcpys_n = s->mcpys_n;
        e->depth = s->depth;
    }
    if (!qp_atexit_done) {
        qp_atexit_done = 1;
        atexit(qp_dump);
    }
    qp_depth--;
    qp_cur = s->prev;
}

static inline void qp_push(QpScope* s, const char* name) {
    s->name = name;
    s->t0 = qp_now();
    s->sync_ns = 0;
    s->mcpys_ns = 0;
    s->h2d = 0;
    s->d2h = 0;
    s->sync_n = 0;
    s->mcpys_n = 0;
    s->depth = qp_depth++;
    s->prev = qp_cur;
    qp_cur = s;
}

#define QP_TRACE(label) \
    QpScope qp_scope_ __attribute__((cleanup(qp_cleanup))); \
    qp_push(&qp_scope_, label)

static inline int qp_sync(cudaStream_t s) {
    long long a = qp_now();
    int rc = cudaStreamSynchronize(s);
    long long b = qp_now();
    if (qp_cur) { qp_cur->sync_n++; qp_cur->sync_ns += b - a; }
    return rc;
}

static inline int qp_memcpy_async(void* dst, const void* src, size_t n, unsigned int k, cudaStream_t s) {
    long long a = qp_now();
    int rc = cudaMemcpyAsync(dst, src, n, (enum cudaMemcpyKind)k, s);
    long long b = qp_now();
    if (qp_cur) {
        if (k == (unsigned int)cudaMemcpyHostToDevice) qp_cur->h2d += n;
        else if (k == (unsigned int)cudaMemcpyDeviceToHost) qp_cur->d2h += n;
        qp_cur->mcpys_n++;
        qp_cur->mcpys_ns += b - a;
    }
    return rc;
}

static inline int qp_memcpy(void* dst, const void* src, size_t n, unsigned int k) {
    long long a = qp_now();
    int rc = cudaMemcpy(dst, src, n, (enum cudaMemcpyKind)k);
    long long b = qp_now();
    if (qp_cur) {
        if (k == (unsigned int)cudaMemcpyHostToDevice) qp_cur->h2d += n;
        else if (k == (unsigned int)cudaMemcpyDeviceToHost) qp_cur->d2h += n;
        qp_cur->mcpys_n++;
        qp_cur->mcpys_ns += b - a;
    }
    return rc;
}

static inline int qp_memcpy2d(void* dst, size_t dp, const void* src, size_t sp, size_t w, size_t h, unsigned int k) {
    long long a = qp_now();
    int rc = cudaMemcpy2D(dst, dp, src, sp, w, h, (enum cudaMemcpyKind)k);
    long long b = qp_now();
    if (qp_cur) {
        if (k == (unsigned int)cudaMemcpyHostToDevice) qp_cur->h2d += w * h;
        else if (k == (unsigned int)cudaMemcpyDeviceToHost) qp_cur->d2h += w * h;
        qp_cur->mcpys_n++;
        qp_cur->mcpys_ns += b - a;
    }
    return rc;
}

static inline int qp_memcpy2d_async(void* dst, size_t dp, const void* src, size_t sp, size_t w, size_t h, unsigned int k, cudaStream_t s) {
    long long a = qp_now();
    int rc = cudaMemcpy2DAsync(dst, dp, src, sp, w, h, (enum cudaMemcpyKind)k, s);
    long long b = qp_now();
    if (qp_cur) {
        if (k == (unsigned int)cudaMemcpyHostToDevice) qp_cur->h2d += w * h;
        else if (k == (unsigned int)cudaMemcpyDeviceToHost) qp_cur->d2h += w * h;
        qp_cur->mcpys_n++;
        qp_cur->mcpys_ns += b - a;
    }
    return rc;
}

static inline int qp_memset_async(void* d, int v, size_t n, cudaStream_t s) {
    return cudaMemsetAsync(d, v, n, s);
}

#define cudaStreamSynchronize qp_sync
#define cudaMemcpyAsync qp_memcpy_async
#define cudaMemcpy qp_memcpy
#define cudaMemcpy2D qp_memcpy2d
#define cudaMemcpy2DAsync qp_memcpy2d_async
#define cudaMemsetAsync qp_memset_async

#else
#define QP_TRACE(label)
#endif

#endif
