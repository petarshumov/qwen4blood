#ifndef QKERNELS_H
#define QKERNELS_H

#include <stddef.h>
#include <stdint.h>

#include "qdp4a.h"

#ifdef __cplusplus
extern "C" {
#endif

/*
 * qkernels - sm_61 (GTX 1080) GEMV kernel library for the qwen4blood engine.
 * See docs/cuda.md for design, measurements and verified facts.
 *
 * Device memory is addressed by 64-bit opaque handles (the base address of a
 * cudaMalloc buffer, as returned by qk_alloc). All calls return 0 on success,
 * a negative error code, or a positive "not ready" code:
 *   -1  invalid argument / unsupported ggml type / bad shape / bad alignment
 *   -2  CUDA runtime error (the error is cleared, call qk_sync() to re-check)
 *    3  device not initialized (call qk_init() first)
 *
 * ABI conventions:
 *   qk_*   raw kernel-library API. Weight/activation buffers are passed as
 *          device pointers (opaque uint64_t cudaMalloc handles where noted);
 *          bare float* / void* pointers in raw kernels are device pointers.
 *   qk_h_* host shim API. Accepts host pointers for activations/state, stages
 *          them onto the device, and syncs before returning unless documented
 *          otherwise. A trailing "_d" means the output stays in device memory
 *          (no device-to-host copy, e.g. qk_h_gdn_tail_finish_d,
 *          qk_h_attn_layer_d); a trailing "_on" takes an explicit void* stream
 *          (cudaStream_t, NULL selects the default stream).
 *   A few helpers return 1 as a positive flag ("did export/anything",
 *   "feature available"): qk_h_gdn_export, qk_h_gdn_hist_export,
 *   qk_h_gdn_snapshot_all, qk_h_hc_dev_ok.
 *
 * Supported model shape contract: GDN kernels assume d_state == 128; the
 * tiled/decode and Q8-KV attention paths require head_dim == 256 with GQA
 * ratio n_head == 8 * n_head_kv (other shapes use generic fallback kernels);
 * hyper-connection r7 fast paths assume K == 256 and hcu == 4.
 *
 * ggml type ids (GGML numeric ids):
 *   F32=0  F16=1  Q8_0=8  Q4_K=12  Q5_K=13  Q6_K=14  IQ4_NL=20  IQ4_XS=23  BF16=30
 *
 * Weight buffer layout: N rows, each row K elements in the GGUF block layout
 * for the type (identical to llama.cpp). Row stride (bytes) = qk_row_bytes:
 *   F32 / F16 / BF16 : K * sizeof(elem)     any K >= 1
 *   Q8_0  (32)       : K%32==0,  (K/32)*34
 *   IQ4_NL(32)       : K%32==0,  (K/32)*18
 *   Q4_K  (256)      : K%256==0, (K/256)*144
 *   Q5_K  (256)      : K%256==0, (K/256)*176
 *   Q6_K  (256)      : K%256==0, (K/256)*210
 *   IQ4_XS(256)      : K%256==0, (K/256)*136
 *
 * The weight buffer handle must be 16-byte aligned for the quantized types
 * (any cudaMalloc buffer is 256-byte aligned); F32/F16/BF16 accept any
 * alignment for the weights, and for all types x/y may be any 4-byte aligned
 * pointer (vectorized loads are used only when alignment allows).
 *
 * y[n] = sum_k W[n,k] * x[k] for n in [0,N), k in [0,K).
 * The result is an fp32 dot product of the dequantized weights with fp32 x;
 * no activation quantization is performed, so results match a scalar CPU
 * reference to ~1e-8 relative error (accumulation order differs).
 */

int      qk_init(void);
void     qk_shutdown(void);

/* Allocate `bytes` of device memory; *out receives the handle. */
int      qk_alloc(uint64_t* out, uint64_t bytes);
int      qk_free(uint64_t p);
/* Host-shim allocation wrapper (`out` receives the handle, `n_out` is the
 * number of slice elements in the Blood binding and is currently unused). */
int      qk_h_alloc(uint64_t* out, size_t n_out, uint64_t bytes);

/* Synchronous host->device copy into device buffer `dst`. */
int      qk_upload(uint64_t dst, const void* src, size_t nbytes);
/* Synchronous device->host copy from device buffer `src`. */
int      qk_download(void* dst, uint64_t src, size_t nbytes);

/*
 * Single-vector GEMV.
 *   w  : device buffer, N rows x K elements (type `ggml_type`)
 *   x  : device buffer, at least nx floats, nx >= K
 *   y  : device buffer, at least ny floats, ny >= N
 */
int      qk_gemv(int ggml_type, uint64_t w, int K, int N,
                 const float* x, size_t nx, float* y, size_t ny);

/*
 * Batched GEMV: B = `batch` (>= 1) vectors packed row-major.
 *   x[b*K + k] : vector b, b in [0,batch), nx >= batch*K
 *   y[b*N + n] : result for vector b, row n, ny >= batch*N
 * Each warp reads a weight row once and reuses the dequantized values for all
 * (up to 8) batch vectors; batches > 8 are split into groups of 8.
 */
int      qk_gemv_batch(int ggml_type, uint64_t w, int K, int N,
                       const float* x, size_t nx, int batch,
                       float* y, size_t ny);

/* Host shim helpers (implemented in qshim.c / qshim2.c / qshim_dp4a.c). */
int      qk_h_free_vram(uint64_t* out, size_t n_out);
int      qk_h_gemv(int ggml_type, uint64_t w, int K, int N, const float* x, size_t nx, float* y,
                   size_t ny);
int      qk_h_gemv_batch(int ggml_type, uint64_t w, int K, int N, const float* x, size_t nx,
                         int batch, float* y, size_t ny);
int      qk_h_gemv_q8(int ggml_type, uint64_t w, int K, int N, const float* x, size_t nx,
                      float* y, size_t ny);
int      qk_h_gemv_q8_batch(int ggml_type, uint64_t w, int K, int N, const float* x, size_t nx,
                            int batch, float* y, size_t ny);

/*
 * dp4a activation-quantized GEMV (see docs/gpu-dp4a.md).
 *   act : device buffer of (K/256) qk_act_block structs packed by qk_pack_act_q8
 *         (cuda/qdp4a.h). y[n] = sum_k W[n,k] * (act.d * act.qs)[k].
 */
int      qk_gemv_q8(int ggml_type, uint64_t w, int K, int N, const void* act, size_t nact,
                    float* y, size_t ny);
void     qk_pack_act_q8(const float* x, int K, void* out);
/* Multi-column dp4a GEMV: batch packed activation vectors (batch-major, each
 * (K/256) qk_act_block structs) share one weight read in groups of up to 4
 * columns; output y[b*N + n] is batch-major. */
int      qk_gemv_q8_batch(int ggml_type, uint64_t w, int K, int N, const void* act, size_t nact,
                          int batch, float* y, size_t ny);

/*
 * Fused GPU-resident MoE expert path (see docs/gpu-moe-fused.md).
 *   qk_moe_gu_q8: gate+up+silu for slot_off..slot_off+n_slots-1 expert slots in
 *     one launch; act_f[slot*N + row] = silu(gate dot) * up dot.
 *   qk_moe_pack_act_q8: device Q8_K packing of act_f (n_slots * ng floats) into
 *     n_slots * nb_d qk_act_block structs, bit-identical to qk_pack_act_q8.
 *   qk_moe_down_q8: down projection over a contiguous slot range with fused
 *     weight w_s and fp32 accumulation into y (writes y if accumulate == 0).
 */
int      qk_moe_gu_q8(int ggml_type, const qk_moe_slot* slots, int slot_off, int n_slots,
                      const void* act, size_t nact, float* act_f, int K, int N,
                      size_t row_bytes);
int      qk_moe_pack_act_q8(const float* act_f, int ng, int nb_d, int n_slots, void* act_q);
int      qk_moe_down_q8(int ggml_type, const qk_moe_slot* slots, int slot_off, int n_slots,
                        const void* act_q, size_t nact, float* y, int K, int N,
                        size_t row_bytes, int accumulate);
int      qk_h_moe_ffn_q8(int tyg, uint64_t wg, uint64_t wu, int kg, int ng,
                         int tyd, uint64_t wd, int kd, int nd,
                         const uint32_t* ids, size_t n_ids,
                         const float* wsel, size_t n_wsel,
                         int tysg, uint64_t wgs, uint64_t wus, int kgs,
                         int tysd, uint64_t wds, int kds, float ws, int has_s,
                         const float* x, size_t nx, float* y, size_t ny);
int      qk_gemv_fp_small(int ggml_type, uint64_t w, int K, int N, uint64_t x_dev,
                          uint64_t y_dev);
/* Q8 hyper-connection mix (legacy non-fused path; not part of MoE). */
int      qk_h_hc_mix_q8(int ty_d, uint64_t wd, int kd, int nd, int ty_u, uint64_t wu, int ku,
                        int nu, const float* gamma, size_t ng, const float* res, size_t nres,
                        int gid, int ne, int hcu, float eps, float inv_hc, float* mixed,
                        size_t nmixed, float* inject, size_t ninject, int has_inj);

/* Stream variants of the fused MoE kernels (void* is a cudaStream_t; NULL =
 * default stream). Used by the async shared-expert overlap path. */
int      qk_moe_gu_q8_on(int ggml_type, const qk_moe_slot* slots, int slot_off, int n_slots,
                         const void* act, size_t nact, float* act_f, int K, int N,
                         size_t row_bytes, void* stream);
int      qk_moe_pack_act_q8_on(const float* act_f, int ng, int nb_d, int n_slots, void* act_q,
                              void* stream);
int      qk_moe_down_q8_on(int ggml_type, const qk_moe_slot* slots, int slot_off, int n_slots,
                           const void* act_q, size_t nact, float* y, int K, int N,
                           size_t row_bytes, int accumulate, void* stream);

/*
 * Async shared-expert chain (CPU-expert MoE layers, see docs/shexp-overlap.md).
 *   qk_h_shexp_launch: pack x (qk_pack_act_q8), copy to a dedicated non-blocking
 *     stream, launch gate+up+silu, device act pack and down (scaled by ws) on the
 *     device; returns without syncing so the caller can run CPU experts.
 *   qk_h_shexp_result: sync that stream and copy the nd scaled outputs to y.
 * launch returns -1 when the shapes/types are unsupported or the fp32/legacy
 * env fallbacks are set; result returns -1 if nothing is pending.
 */
int      qk_h_shexp_launch(int tyg, uint64_t wg, uint64_t wu, int kg, int ng,
                           int tyd, uint64_t wd, int kd, int nd, float ws,
                           const float* x, size_t nx);
int      qk_h_shexp_result(float* y, size_t ny);

/* Extensions / utilities (qk_row_bytes is also used by the shims and tests). */
int      qk_sync(void);
/* Bytes per row for a given type and K, or 0 if the type/shape is invalid. */
size_t   qk_row_bytes(int ggml_type, int K);

/*
 * Phase 2 kernels (see docs/cuda-phase2.md). All pointers are device pointers.
 *
 * qk_gdn_step: gated delta net recurrence for one layer / one token.
 *   q,k : n_k_heads * d_state floats (head-major); v : n_v_heads * d_state
 *   g,beta : n_v_heads floats; state : n_v_heads * d_state * d_state (in/out)
 *   out : n_v_heads * d_state. Head hv uses q/k head hv % n_k_heads.
 *   Mirrors ops.gdn_step: M *= exp(g); delta=(v-dot(M,k))*beta; M+=delta*k;
 *   out = dot(M,q)/sqrt(d_state).
 */
int      qk_gdn_step(const float* q, const float* k, const float* v, const float* g,
                     const float* beta, float* state, float* out,
                     int d_state, int n_k_heads, int n_v_heads);

/*
 * qk_gdn_batch: sequential GDN recurrence over nt tokens for one layer (d_state
 * must be 128). q,k : [nt][n_k_heads][128]; v,out : [nt][n_v_heads][128];
 * g,beta : [nt][n_v_heads]; state : [n_v_heads][128][128] (in/out, one
 * persistent buffer). Same math as applying qk_gdn_step nt times in order.
 */
int      qk_gdn_batch(const float* q, const float* k, const float* v, const float* g,
                      const float* beta, float* state, float* out, int nt, int d_state,
                      int n_k_heads, int n_v_heads);

/*
 * Device-resident GDN decode tail kernels (see docs/gdn-device.md). All pointers
 * are device pointers, d_state is 128.
 * qk_gdn_prep: one pass over the qkvz rows: 4-tap depthwise conv + silu + history
 *   shift (hist [3][ch] updated in place, wt [4][ch]) into conv_out [ch], then
 *   per-head L2 norm of the first nkh q rows -> qn and next nkh k rows -> kn
 *   (conv_out rows 2*nkh..2*nkh+nvh-1 are the v channels, unnormalised).
 * qk_gdn_gate_pack: rmsnorm + gamma + sigmoid(z) gate of gdn_out [nvh][128],
 *   z = qkvz + (2*nkh+nvh)*128 rows, packed straight into nvh/2 qk_act_block
 *   structs (identical to qk_pack_act_q8 of the gated vector).
 * qk_gdn_pack_act: device q8 activation packer, identical output to
 *   qk_pack_act_q8(x, K, out) (nb = K/256 qk_act_block structs).
 */
int      qk_gdn_prep(const float* qkvz, float* hist, const float* wt, float* conv_out,
                     float* qn, float* kn, int n_k_heads, int n_v_heads, float eps);
int      qk_gdn_gate_pack(const float* gdn_out, const float* gamma, const float* z, void* act,
                          int n_v_heads, float eps);
int      qk_gdn_step_gate_pack(const float* q, const float* k, const float* v, const float* g,
                               const float* beta, float* state, const float* gamma,
                               const float* z, void* act, int d_state, int n_k_heads,
                               int n_v_heads, float eps);
int      qk_gdn_pack_act(const float* x, void* out, int K);
int      qk_hc_combine_dev(float* res, const float* src, const float* w, int ne, int hcu);
/*
 * Round-7 GDN decode/offload extensions (see docs/gdn-r7.md).
 * qk_gdn_prep_beta: qk_gdn_prep plus the ssm_beta_alpha projection computed on
 *   device: block r < 2*n_v_heads computes row r of the Q8_0 bw matrix
 *   (nb = K/256 blocks of 272 bytes) dotted with the packed activation `act`
 *   (nb qk_act_block structs, the same blocks the qkv GEMV used), bitwise
 *   equal to qk_gemv_q8(8, bw, K, 2*nvh, act), then beta = sigmoid for
 *   r < nvh and g = softplus(dot + dt[h]) * av[h] for r >= nvh. Requires
 *   2*n_v_heads == 2*n_k_heads + n_v_heads.
 * qk_gdn_step_gate: one kernel for the recurrence plus the rmsnorm/gamma/
 *   sigmoid(z) gate and qk_act_block packing of qk_gdn_step + qk_gdn_gate_pack
 *   (bitwise identical outputs; n_v_heads even, d_state 128).
 * qk_gdn_beta_batch: batched beta/g for nt tokens over packed activations
 *   [nt][nb] qk_act_block -> g_out/b_out [nt][nvh], same arithmetic as
 *   qk_gdn_prep_beta. qk_gdn_pack_act_many packs nt activation vectors on
 *   device (same bytes as qk_pack_act_q8 per vector).
 */
int      qk_gdn_prep_beta(const float* qkvz, float* hist, const float* wt, float* conv_out,
                         float* qn, float* kn, int n_k_heads, int n_v_heads, float eps,
                         const void* act, uint64_t bw, int nb, const float* dt,
                         const float* av, float* dg, float* dbeta);
int      qk_gdn_step_gate(const float* q, const float* k, const float* v, const float* g,
                          const float* beta, float* state, void* act, const float* gamma,
                          const float* z, int n_k_heads, int n_v_heads, float eps);
int      qk_gdn_beta_batch(const void* act, uint64_t bw, int nb, int nvh, int nt,
                           const float* dt, const float* av, float* g_out, float* b_out);
int      qk_gdn_pack_act_many(const float* x, void* out, int K, int nt);

/*
 * qk_h_gdn_tail_prep / qk_h_gdn_tail_finish: one device-resident GDN decode step
 * for layer `slot` split around the host beta/g computation (see
 * docs/gdn-device.md). prep validates, stages `cur` and launches the
 * attn_qkv_gate dp4a GEMV into device qkvz plus qk_gdn_prep; finish stages g and
 * beta and launches qk_gdn_step, qk_gdn_gate_pack, the ssm_out dp4a GEMV and
 * one D2H + stream sync. The device conv history is authoritative after finish
 * (host `hist` is refreshed by qk_h_gdn_hist_export before any host-side conv
 * update). prep/finish return 0 on success, -1 if the shapes/types cannot take
 * this path (caller falls back to the host chain), -2 on CUDA errors.
 */
int      qk_h_gdn_tail_prep(int slot, int ty_qkv, uint64_t w_qkv, int k_qkv, int n_qkv,
                            const float* cur, size_t ncur, int ty_ssm, uint64_t w_ssm,
                            int k_ssm, int n_ssm, const float* conv_wt, size_t nwt,
                            const float* gamma, size_t ngam, const float* state,
                            size_t nstate, const float* hist, size_t nhist, int n_k_heads,
                            int n_v_heads, float eps, int reset);
int      qk_h_gdn_tail_finish(int slot, const float* g, size_t ng, const float* beta, size_t nb,
                              float* state, size_t nstate, float* hist, size_t nhist, float* out,
                              size_t nout, int n_v_heads, float eps);
/* Copies the device conv history of `slot` into `hist` (host) when the device
 * copy is newer; clears the device-valid flag. Returns 1 if copied, 0 if the
 * host slice was already authoritative, negative on error. */
int      qk_h_gdn_hist_export(int slot, const float* hist, size_t nhist);
/* Copies the authoritative device GDN state of `slot` into `out` (host) when
 * valid; returns 1 if copied, 0 if not valid, negative on error. */
int      qk_h_gdn_export(int slot, float* out, size_t nout);
/* Marks the device conv history of `slot` stale after a host-side conv update. */
int      qk_h_gdn_hist_dirty(int slot);
/*
 * qk_h_gdn_tail_run: single-call decode tail (see docs/gdn-r7.md). Does the
 * whole device-resident layer step in one host call: qkv dp4a GEMV, prep+beta
 * (qk_gdn_prep_beta with beta weights uploaded by the engine, dt/av cached per
 * slot), fused step+gate+pack (qk_gdn_step_gate), ssm_out dp4a GEMV, one pinned
 * D2H and one stream sync. w_beta is a device Q8_0 buffer of 2*n_v_heads rows x
 * k_beta elements (ty_beta == 8, k_beta == k_qkv); dt/av are host arrays of
 * n_v_heads floats. Returns 0 on
 * success, -1 if unsupported (fall back to the host chain), negative on CUDA
 * errors (state and history are exported to the host before returning).
 */
int      qk_h_gdn_tail_run(int slot, int ty_qkv, uint64_t w_qkv, int k_qkv, int n_qkv,
                           const float* cur, size_t ncur, int ty_beta, uint64_t w_beta,
                           int k_beta, int n_beta, const float* dt, size_t ndt, const float* av,
                           size_t nav, int ty_ssm, uint64_t w_ssm, int k_ssm, int n_ssm,
                           const float* conv_wt, size_t nwt, const float* gamma, size_t ngam,
                           float* state, size_t nstate, float* hist, size_t nhist,
                           int n_k_heads, int n_v_heads, float eps, int reset, float* out,
                           size_t nout);
/*
 * qk_h_gdn_beta_batch: batched beta/g for nt prefill tokens (see
 * docs/gdn-r7.md). w_beta is a device Q8_0 buffer of 2*n_v_heads rows x k_beta
 * elements (ty_beta == 8); x is [nt][k_beta] host floats; g_out and b_out are
 * [nt][nvh] host arrays. One pinned H2D of x, device pack + qk_gdn_beta_batch,
 * one pinned D2H + sync.
 */
int      qk_h_gdn_beta_batch(int slot, int ty_beta, uint64_t w_beta, int k_beta, int n_beta,
                             const float* dt, size_t ndt, const float* av, size_t nav,
                             const float* x, size_t nx, int nt, float* g_out, size_t ng,
                             float* b_out, size_t nb);

/*
 * qk_attn_token: attention for one query token over n_kv cached cells with an
 * allowed mask (0 = masked, score -1e30 as in ops.attention_token).
 *   q,out : n_head * head_dim; kv : base pointer with per-cell stride
 *   kv_token_stride floats; cell t / kv head kh has key at
 *   t*stride + k_base + kh*head_dim and value at t*stride + v_base + kh*head_dim.
 *   allowed : n_kv bytes. scores : scratch n_head * n_kv floats.
 *   Query head h uses kv head h / (n_head / n_head_kv).
 */
int      qk_attn_token(const float* q, const float* kv, int n_kv, const uint8_t* allowed,
                       int n_head, int n_head_kv, int head_dim, float kq_scale,
                       size_t kv_token_stride, size_t k_base, size_t v_base,
                       float* out, float* scores);

/*
 * qk_attn_batch: attention for n_tokens query tokens (t = 0..n_tokens-1) at
 * consecutive positions starting at n_kv0: token t attends to cells
 * 0..n_kv0+t with mask row mask[t*mask_stride + c] (1 = allowed, 0 = score
 * -1e30), identical math to qk_attn_token. q,out : [n_tokens][n_head*head_dim];
 * kv/mask layouts as in qk_attn_token. Needs n_kv0 + n_tokens <=
 * QK_ATTN_BATCH_MAX_KV (8192).
 */
#define QK_ATTN_BATCH_MAX_KV 8192
#define QK_ATTN_TILE 1024
int      qk_attn_batch(const float* q, const float* kv, int n_kv0, int n_tokens,
                       const uint8_t* mask, int mask_stride, int n_head, int n_head_kv,
                       int head_dim, float kq_scale, size_t kv_token_stride, size_t k_base,
                       size_t v_base, float* out);

/*
 * qk_attn_batch_compact: sparse-mask variant of qk_attn_batch. A device-side
 * pass compacts each token's allowed cells into cells[t*cells_stride + 0..n)
 * (counts[t] = number allowed; cells_stride >= n_kv0 + n_tokens) and the
 * attention kernel walks only those cells when the row is sparse (allowed <
 * 7/8 of n_kv); denser rows take the dense mask-check loop. Same math as
 * qk_attn_batch up to fp accumulation order; the softmax never sees masked
 * cells. All pointers device pointers; counts gets n_tokens ints.
 */
int      qk_attn_batch_compact(const float* q, const float* kv, int n_kv0, int n_tokens,
                               const uint8_t* mask, int mask_stride, int n_head, int n_head_kv,
                               int head_dim, float kq_scale, size_t kv_token_stride,
                               size_t k_base, size_t v_base, int* cells, int cells_stride,
                               int* counts, float* out);

/*
 * Q8 KV shadow variants: the device KV cells are also stored as int8 blocks of
 * 32 dims plus one float32 scale per block (dequant = q * scale). qkv holds
 * qstride bytes per cell (one per element of the float cell span), qscale
 * holds qstride/32 floats per cell; k_base/v_base are offsets in elements
 * relative to the start of the cell (must be multiples of 32). Same semantics
 * as qk_attn_batch_compact up to KV quantization error.
 */
int      qk_kv_quant8(const float* src, int8_t* dst, float* scales, int n_cells, int span);
int      qk_attn_batch_compact_q8(const float* q, const int8_t* qkv, const float* qscale,
                                  int n_kv0, int n_tokens, const uint8_t* mask, int mask_stride,
                                  int n_head, int n_head_kv, int head_dim, float kq_scale,
                                  size_t qstride, size_t k_base, size_t v_base, int* cells,
                                  int cells_stride, int* counts, float* out);

/*
 * Fused decode attention layer (see docs/attn-device.md). One host call per
 * layer keeps q/k/v gemvs, q/k norm+rope, KV cell write, attention, gate
 * sigmoid and out gemv on the device. Device pointers for weights; host
 * pointers for the per-token activations, mask and KV cell mirror.
 * k=cur len (n_embd), Nq=2*n_head*head_dim, Nk=Nv=n_head_kv*head_dim,
 * Ko=n_head*head_dim, No=k. Requires v_base == k_base + n_head_kv*head_dim
 * and n_kv0 + 1 <= QK_ATTN_BATCH_MAX_KV.
 */
int      qk_h_attn_layer(int slot, const float* cur, size_t ncur, int ty_q, uint64_t wq,
                         int ty_k, uint64_t wk, int ty_v, uint64_t wv, int ty_o, uint64_t wo,
                         const float* qn_w, size_t nqn, const float* kn_w, size_t nkn,
                         const float* cos_v, size_t ncos, const float* sin_v, size_t nsin,
                         int n_head, int n_head_kv, int head_dim, int n_rot, float eps,
                         float kq_scale, int n_kv0, const uint8_t* mask, size_t nmask,
                         float* kv_host, size_t nkvhost, size_t kv_token_stride, size_t k_base,
                         size_t v_base, float* out, size_t nout, int reset);
int      qk_attn_prep_qk(const float* qfull, const float* kraw, const float* wq,
                         const float* wk, const float* cv, const float* sv, float* q_out,
                         float* gate_out, float* kv_shadow, size_t stride, size_t k_base,
                         int cell, float eps, int n_head, int n_head_kv, int head_dim,
                         int n_rot);
int      qk_gate_pack_act(const float* attn, const float* gate, void* act_out, int n);

/* Row-wise vector kernels (x/out n_rows * n floats, w n floats). */
int      qk_rmsnorm(const float* x, const float* w, float eps, float* out,
                    int n, int n_rows);
int      qk_l2norm(const float* x, float eps, float* out, int n, int n_rows);
/* In-place safe: rotate pairs (i, i+n_rot/2) of the first n_rot dims of each
 * head_dim row; cos_v/sin_v have n_rot/2 entries; remaining dims copied. */
int      qk_rope(const float* x, const float* cos_v, const float* sin_v, float* out,
                 int head_dim, int n_rot, int n_rows);

/* Hyper-connection mix kernels (see docs/hc-kernels.md). Device pointers.
 * qk_hc_down: group-norm gamma of res (hcu streams x ne) into xn_out, then
 *   Q8_0 GEMV down (K = hcu*ne, N rows) into r_out.
 * qk_hc_up_mix: silu(r_all[0..K)*inv_hc) -> GEMV up (Q8_0 or Q6_K, K, nu = hcu*ne)
 *   -> mixed[e] = inv_hc * sum_s xn[s*ne+e] * sigmoid(gate[s*ne+e]). */
int      qk_hc_down(uint64_t w, const float* res, const float* gamma, float* xn_out,
                    float* r_out, int K, int N, int ne, int hcu, float eps);
int      qk_hc_up_mix(int ggml_type, uint64_t w, const float* r_all, const float* xn,
                      float* mixed, int K, int ne, int hcu, float inv_hc, int has_inj);
int      qk_hc_norm_batch(const float* res, const float* gamma, float* xn, int ne, int hcu,
                          float eps, int nt);
int      qk_hc_up_mix_batch(int ggml_type, uint64_t w, const float* r_all, const float* xn,
                            float* mixed, float* inject, int K, int ne, int hcu, float inv_hc,
                            int nd, int nt, int has_inj);
void     qk_hc_r7_shutdown(void);
int      qk_hc_up_r7(int ggml_type, uint64_t w, const float* r_all, const float* xn, float* mixed,
                     int K, int ne, int hcu, float inv_hc, int has_inj);
int      qk_h_hc_mix_batch(int ty_d, uint64_t wd, int kd, int nd, int ty_u, uint64_t wu, int ku, int nu,
                           const float* gamma, size_t ng, const float* res, size_t nres, int gid, int ne,
                           int hcu, float eps, float inv_hc, float* mixed, size_t nmixed, float* inject,
                           size_t ninject, int nt, int has_inj);
int      qk_h_hc_mix(int ty_d, uint64_t wd, int kd, int nd, int ty_u, uint64_t wu, int ku,
                     int nu, const float* gamma, size_t ng, const float* res, size_t nres,
                     int gid, int ne, int hcu, float eps, float inv_hc, float* mixed,
                     size_t nmixed, float* inject, size_t ninject, int has_inj);

/*
 * Host-shim entry points for the engine's device-resident GDN / attention /
 * hyper-connection paths (implemented in qshim2.c and qshim_dp4a.c).
 *
 * qk_h_gdn / qk_h_gdn_batch: single-token / batched GDN recurrence for slot
 *   with host state mirror; `reset` selects state init semantics (0 = use
 *   existing device state, 1 = load `state`, 2 = zero state).
 * qk_h_gdn_snapshot_all / qk_h_gdn_restore_all: snapshot/restore every GDN
 *   slot's device state (snapshot returns the number of slots saved, 0 if
 *   none; restore returns 0 or -2 on CUDA error).
 * qk_h_gdn_reset_all: free all per-slot device state, history, conv weights,
 *   gamma, dt/av caches and snapshots (called on model reset/reload).
 * qk_h_attn / qk_h_attn_batch: single-token / batched attention over cached
 *   KV for slot; `reset` invalidates the uploaded KV cache.
 * qk_h_attn_reset_all: free all attention slots' KV/Q8 shadow buffers.
 * qk_h_attn_layer_d: same as qk_h_attn_layer but the output remains in device
 *   memory (feed it to qk_h_hc_combine(src_mode=2) / next device op); `out` is
 *   not written.
 * qk_h_hc_combine: combine hcu residual streams into the device HC residual
 *   buffer. src_mode: 0 = upload host_src, 1 = use last GDN device output,
 *   2 = use last attention device output; w is hcu host weights.
 * qk_h_hc_res_load / qk_h_hc_res_store: copy the HC residual device buffer
 *   from / to a host float array of n floats.
 * qk_h_hc_resdev: internal accessor, declared in qshim_internal.h.
 * qk_h_hc_mix_q8x: qk_h_hc_mix_q8 extended with two small fp32/bf16
 *   projections (e1/e2) computed from the mixed result; when res_dev != 0 the
 *   residual input is read from the device buffer set by qk_h_hc_res_load
 *   (the implementation still requires a non-NULL `res` argument).
 * qk_h_hc_dev_ok: returns 1 when the device HC path is available, 0 when the
 *   Q4B_GPU_FP32 fallback is active.
 * qk_h_gdn_tail_finish_d: qk_h_gdn_tail_finish without the output D2H/sync;
 *   leaves the layer output in the shim's device work buffer for the
 *   subsequent device-resident combine/projection.
 * qk_h_rmsnorm / qk_h_l2norm / qk_h_rope: host-staged row-wise utility
 *   wrappers around qk_rmsnorm / qk_l2norm / qk_rope (test helpers).
 * qk_attn_set_q8: test hook to force the Q8 KV shadow path on/off.
 */
int      qk_h_gdn(int slot, const float* q, size_t nq, const float* k, size_t nk,
                  const float* v, size_t nv, const float* g, size_t ng, const float* beta,
                  size_t nb, float* state, size_t nstate, float* out, size_t nout, int d,
                  int nkh, int nvh, int reset);
int      qk_h_gdn_batch(int slot, const float* q, size_t nq, const float* k, size_t nk,
                        const float* v, size_t nv, const float* g, size_t ng,
                        const float* beta, size_t nb, float* state, size_t nstate,
                        float* out, size_t nout, int nt, int d, int nkh, int nvh, int reset);
int      qk_h_gdn_snapshot_all(void);
int      qk_h_gdn_restore_all(void);
void     qk_h_gdn_reset_all(void);
int      qk_h_gdn_tail_finish_d(int slot, const float* g, size_t ng, const float* beta,
                                size_t nb, int n_v_heads, float eps);
int      qk_h_attn(int slot, const float* q, size_t nq, const float* kv, size_t nkv, int n_kv,
                   const uint8_t* allowed, size_t nallowed, int n_head, int n_head_kv,
                   int head_dim, float kq_scale, size_t kv_token_stride, size_t k_base,
                   size_t v_base, float* out, size_t nout, int reset);
int      qk_h_attn_batch(int slot, const float* q, size_t nq, const float* kv, size_t nkv,
                         int n_kv0, int n_tokens, const uint8_t* mask, size_t nmask,
                         int mask_stride, int n_head, int n_head_kv, int head_dim,
                         float kq_scale, size_t kv_token_stride, size_t k_base, size_t v_base,
                         float* out, size_t nout, int reset);
void     qk_h_attn_reset_all(void);
int      qk_h_attn_layer_d(int slot, const float* cur, size_t ncur, int ty_q, uint64_t wq,
                           int ty_k, uint64_t wk, int ty_v, uint64_t wv, int ty_o, uint64_t wo,
                           const float* qn_w, size_t nqn, const float* kn_w, size_t nkn,
                           const float* cos_v, size_t ncos, const float* sin_v, size_t nsin,
                           int n_head, int n_head_kv, int head_dim, int n_rot, float eps,
                           float kq_scale, int n_kv0, const uint8_t* mask, size_t nmask,
                           float* kv_host, size_t nkvhost, size_t kv_token_stride,
                           size_t k_base, size_t v_base, float* out, size_t nout, int reset);
int      qk_h_hc_combine(int ne, int hcu, const float* w, size_t nw, int src_mode,
                         const float* host_src, size_t nsrc);
int      qk_h_hc_res_load(const float* res, size_t n);
int      qk_h_hc_res_store(float* res, size_t n);
int      qk_h_hc_dev_ok(void);
int      qk_h_hc_mix_q8x(int ty_d, uint64_t wd, int kd, int nd, int ty_u, uint64_t wu, int ku,
                         int nu, const float* gamma, size_t ng, const float* res, size_t nres,
                         int gid, int ne, int hcu, float eps, float inv_hc, float* mixed,
                         size_t nmixed, float* inject, size_t ninject, int has_inj, int ty_e1,
                         uint64_t w_e1, int k_e1, int n_e1, int ty_e2, uint64_t w_e2, int k_e2,
                         int n_e2, float* ext1, size_t next1, float* ext2, size_t next2,
                         int res_dev);
int      qk_h_rmsnorm(const float* x, size_t nx, const float* w, size_t nw, float eps,
                      float* out, size_t no, int n, int n_rows);
int      qk_h_l2norm(const float* x, size_t nx, float eps, float* out, size_t no, int n,
                     int n_rows);
int      qk_h_rope(const float* x, size_t nx, const float* cos_v, size_t nc,
                   const float* sin_v, size_t ns, float* out, size_t no, int head_dim,
                   int n_rot, int n_rows);
void     qk_attn_set_q8(int on);

#ifdef __cplusplus
}
#endif

#endif
