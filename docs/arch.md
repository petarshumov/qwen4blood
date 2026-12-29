# Qwen4-35B-A3B (`qwen4exp`) — exact forward-pass spec for v1

Reference implementation: llama.cpp commit `de66854b3` (`$LLAMA_DIR`) plus the GGUF
metadata/tensor list (`docs/tensor-manifest.md`). Every formula below names the reference
source (file:lines) it came from; verify notes and open questions are in `docs/arch-notes.md`.

Conventions:
- Gemm: `W [K, N]` has N rows of K elements (`y[n] = sum_k W[k,n] * x[k]`). GGUF shape `[K, N]`.
- `res` is the hyper-connected residual `[n_embd=2048, hc=4]`; flat index of element (e, h) is
  `e + 2048*h` (h = stream). All vectors/matmuls are F32.
- Layer index `il` 0..39 (trunk). 40 is the MTP block (spec in `docs/mtp.md`, not part of the trunk forward).
- Tensor types are from the actual UD-IQ4_XS GGUF (`docs/tensor-manifest.md`).

---

## 0. Constants (all verified)

| name | value |
|---|---|
| n_vocab | 248320 |
| n_embd | 2048 |
| n_layer (trunk) | 40 (0..39); layer 40 = MTP, skipped |
| hc (dsv4_hc_mult) | 4 |
| hc_dim = hc*n_embd | 8192 |
| hc_lr (hyper_connection.low_rank) | 256 |
| n_head | 16 |
| n_head_kv | 2 (GQA group = 8) |
| head_dim (key_length = value_length) | 256 |
| kq_scale (f_attention_scale=0 → 1/sqrt(256)) | 0.0625 |
| f_norm_rms_eps | 1e-6 (`9.99999997e-7` stored f32) |
| rope type | `LLAMA_ROPE_TYPE_IMROPE` (all layers) |
| n_rot (`rope.dimension_count`) | 64 |
| rope sections | [11, 11, 10, 0] |
| rope freq_base | 10,000,000 |
| rope freq_scale / ext_factor / attn_factor | 1.0 / 0.0 / 1.0 (plain rotation) |
| attn layers (full attention) | il % 4 == 3: 3, 7, 11, 15, 19, 23, 27, 31, 35, 39 (10 trunk + MTP 40) |
| recurrent (GDN) layers | the other 30: 0,1,2,4,5,6,8,9,10,...,38 |
| PLE layer | 1 only (`ple.layers=[1]`) |
| GDN ssm state_size (d_state, head dim) | 128 |
| GDN n_k_heads (group_count) | 16 |
| GDN n_v_heads (time_step_rank) | 32 |
| GDN inner_size / value dim | 4096 = 32*128 |
| GDN conv_kernel | 4 (state 3), conv channels 8192 = 2*2048 + 4096 |
| GDN L2 norm eps | 1e-6; output scale 1/sqrt(128) |
| MoE n_expert / used | 256 / 8; softmax routing, top-8 renormalized |
| MoE expert n_ff / shared n_ff | 512 / 512 |
| weight-sum clamp when renormalizing (eps=0) | 6.103515625e-5 |
| expert_weights_scale | 0.0 (no scaling) |
| PLE ngram_size | 3; heads_per_ngram 8 → 16 heads; head_dim 128 (`embedding_length_per_layer_input`) |
| PLE table rows `per_layer_token_embd` | 160003584 × 128 (IQ4_NL) |
| PLE eos_token_id | 248044 (hash placeholder / reset), image_token_id 248056 |
| PLE layer_multipliers | [23703573157769, 20109073645365, 8052911324071] |
| PLE head_offsets | [0,10000019,20000098,30000201,40000322,50000461,60000602,70000771,80000960,90001183,100001412,110001659,120001912,130002173,140002444,150002747] |
| PLE head_vocab_sizes | [10000019,10000079,10000103,10000121,10000139,10000141,10000169,10000189,10000223,10000229,10000247,10000253,10000261,10000271,10000303,10000339] |
| PLE conv | kernel 4, dilation 3, history 9, channels 8192 (hc_dim) |
| indexer | head_count 4, key_length 128, top_k 2048, kpool compress_ratio 4 |
| indexer score weight | 1/sqrt(128), summed over 4 heads of ReLU(dot) |
| indexer top pools per token | min(n_pool, top_k/kpool = 512) |
| indexer tail cells | (rank+1) mod 4 last cells (≤ 3) |

## 1. Tensor table (exact GGUF names, shapes `[ne0, ne1, ...]`, type)

Non-trunk / global:

| tensor | type | shape |
|---|---|---|
| token_embd.weight | Q5_K | [2048, 248320] |
| output.weight | Q6_K | [2048, 248320] |
| per_layer_token_embd.weight | IQ4_NL | [128, 160003584] (no scale tensor) |
| output_hc_norm.weight | F32 | [8192] = gamma [2048, 4], used as-is (converter folded 1+w) |
| output_hc_down.weight | Q8_0 | [8192, 256] |
| output_hc_up.weight | Q8_0 | [256, 8192] |

Every trunk layer `blk.il.*` (all 40):

| tensor | type | shape | notes |
|---|---|---|---|
| hc_attn_norm.weight | F32 | [8192] | gamma [2048,4], stream-major; multiply only |
| hc_attn_up.weight | Q6_K | [256, 8192] | |
| hc_attn_down_inject.weight | Q8_0 | [8192, 260] | rows 0..255 = down (low-rank), 256..259 = inject (only merged tensor exists) |
| hc_ffn_norm.weight | F32 | [8192] | |
| hc_ffn_up.weight | Q6_K | [256, 8192] | |
| hc_ffn_down_inject.weight | Q8_0 | [8192, 260] | |
| ffn_gate_inp.weight | F32 | [2048, 256] | router |
| ffn_gate_inp_shexp.weight | F32 | [2048] | 1-D shared-expert gate |
| ffn_gate_exps.weight | IQ4_XS | [2048, 512, 256] | separate gate (no ffn_gate_up_exps in this GGUF) |
| ffn_up_exps.weight | IQ4_XS | [2048, 512, 256] | |
| ffn_down_exps.weight | Q4_K | [512, 2048, 256] | |
| ffn_gate_shexp.weight | Q8_0 | [2048, 512] | |
| ffn_up_shexp.weight | Q8_0 | [2048, 512] | |
| ffn_down_shexp.weight | Q8_0 | [512, 2048] | |

Recurrent (GDN) layers only (il % 4 != 3; 30 layers: 0,1,2,4,5,6,...,38):

| tensor | type | shape | notes |
|---|---|---|---|
| attn_qkv_gate.weight | Q5_K | [2048, 12288] | rows `[q 2048 | k 2048 | v 4096 | z 4096]` |
| ssm_beta_alpha.weight | Q8_0 | [2048, 64] | rows `[beta 32 | alpha 32]` |
| ssm_conv1d.weight | F32 | [4, 8192] | [kernel, channel]; w[k,c] |
| ssm_dt.bias | F32 | [32] | dt bias per v head |
| ssm_a | F32 | [32] | stored negative (already -exp(A_log)); used as-is |
| ssm_norm.weight | F32 | [128] | gamma per v head dim |
| ssm_out.weight | Q8_0 | [4096, 2048] | |

Attention (QSA) layers only (il % 4 == 3; 10 trunk: 3,7,...,39; MTP 40 skipped):

| tensor | type | shape | notes |
|---|---|---|---|
| attn_q.weight | Q8_0 | [2048, 8192] | per head `[q 256 | gate 256]`, 16 heads × 512 |
| attn_k.weight | Q8_0 | [2048, 512] | 2 heads × 256 |
| attn_v.weight | Q8_0 | [2048, 512] | 2 heads × 256 |
| attn_q_norm.weight | F32 | [256] | per-head RMSNorm gamma |
| attn_k_norm.weight | F32 | [256] | per-head RMSNorm gamma |
| attn_output.weight | Q8_0 | [4096, 2048] | 16 heads × 256 → 2048 |
| indexer.q_proj.weight | BF16 | [2048, 512] | 4 heads × 128 |
| indexer.k_proj.weight | BF16 | [2048, 128] | single 128-d key per token (shared across 4 q heads) |
| indexer.q_norm.weight | F32 | [128] | per-head RMSNorm gamma |
| indexer.k_norm.weight | F32 | [128] | applied to pooled key |

PLE layer (il == 1 only; also recurrent):

| tensor | type | shape | notes |
|---|---|---|---|
| ple_key.weight | BF16 | [2048, 8192] | emb(2048) → key per hc stream (8192) |
| ple_value.weight | BF16 | [2048, 2048] | emb(2048) → value(2048) |
| ple_norm_key.weight | F32 | [8192] | gamma [2048,4] (stream-major) |
| ple_norm_query.weight | F32 | [8192] | gamma [2048,4] |
| ple_norm_conv.weight | F32 | [8192] | gamma [2048,4] |
| ple_conv1d.weight | F16 | [4, 8192] | depthwise, w[k, c] (c stream-major e+2048*h) |
| (table) per_layer_token_embd.weight | IQ4_NL | [128, 160003584] | shared across heads, flat rows |

No `output_norm`, no biases (other than ssm_dt.bias), no `ffn_gate_up_exps`, no separate
`hc_*_down` / `hc_*_inject` tensors in this GGUF.

## 2. Primitive ops

- `silu(x) = x / (1 + exp(-x))`.
- `sigmoid(x) = 1/(1+exp(-x))`.
- `softplus(x) = (x > 20) ? x : log1p(exp(x))` (ggml-impl.h:133).
- `sgn(x) = (x>0) - (x<0)` (vec.h:929).
- `RMSNorm_d(x, gamma, eps)`: `y[i] = x[i] / sqrt(mean_j(x[j]^2) + eps) * gamma[i]`, mean over
  d = ne0 (`ggml_compute_forward_rms_norm_f32`, ops.cpp:4256; sq sum accumulated in double, scale f32).
- `L2Norm_128(x, eps=1e-6)`: `x / sqrt(sum_j x[j]^2 + eps)` = `RMSNorm(x, eps/128) * (1/sqrt(128))`
  (models.h:14 build_gdn_l2_norm). The eps is INSIDE the sqrt.
- softmax over a vector: subtract max, exp, normalize (F32); masked entries are `-inf` (never enter).
- SwiGLU(a,b) = `silu(a) * b` (a = gate).
- `topk(v, k)`: descending by value; ties unspecified (std::partial_sort, ops.cpp:8907).

## 3. Embedding and hc residual init

`E = dequant_row(token_embd, token_id)` → [2048]. `res[e,h] = E[e]` for h=0..3 (4 identical copies;
`build_inp_embd` + `ggml_repeat_4d`, qwen4exp.cpp:529,544-547).

## 4. Hyper-connections

### 4.1 hc_mix(res, gamma, Wdown, Wup) → (mixed[2048], inject[4])
(qwen4exp.cpp:401-472; gamma = `hc_*_norm.weight` viewed [2048,4])

1. Per stream h, RMSNorm over e with eps=1e-6: `xnorm[e,h] = res[e,h] / sqrt(mean_e(res[:,h]^2)+eps)` then
   multiply `xnorm[e,h] *= gamma[e + 2048*h]`. (Gamma is already `1 + w` folded by the converter; never add 1.)
2. Flat `x` [8192], `x[e + 2048*h] = xnorm[e,h]`.
3. `r = Wdown @ x` → [260] (Wdown = `hc_*_down_inject.weight` [8192,260]).
4. Scale BOTH parts by `1/hc = 0.25` (applied to all 260 rows before split): `lo = 0.25*r[0..255]`,
   `inject = 0.25*r[256..259]` (qwen4exp.cpp:428-433).
5. `lo = silu(lo)` (inject is NOT silu'd).
6. `gate = Wup @ lo` → [8192] (Wup [256, 8192]), element layout [e + 2048*h].
7. `mixed[e] = (1/4) * Σ_{h=0..3} xnorm[e,h] * sigmoid(gate[e + 2048*h])` (qwen4exp.cpp:449-462).
8. Return `mixed[2048]` and `inject[4]` (post-1/4 scale, pre-activation).

### 4.2 hc_combine(res, block_out[2048], inject[4]) → res'[2048,4]
(qwen4exp.cpp:474-502)
`w[h] = 2 * sigmoid(inject[h])`; `res'[e,h] = res[e,h] + block_out[e] * w[h]`.
(2*sigmoid centres w on 1, so zero inject = plain residual add.)

### 4.3 hc head mixer (final, no inject)
(qwen4exp.cpp:628-638; tensors output_hc_norm [2048,4], output_hc_down [8192,256], output_hc_up [256,8192])
Same as hc_mix without inject: steps 1-2, `lo = 0.25 * (Wdown @ x)` [256], `lo = silu(lo)`,
`gate = Wup @ lo` [8192], `mixed[e] = 1/4 Σ_h xnorm[e,h]*sigmoid(gate[e+2048*h])` → [2048].
Then `logits = output.weight [2048, 248320] @ mixed` → [248320].

## 5. IMRoPE (exact)

- `llama_model_rope_type()` returns `LLAMA_ROPE_TYPE_IMROPE` for `LLM_ARCH_QWEN4EXP` unconditionally
  (llama-model.cpp:3639). `GGML_ROPE_TYPE_IMROPE = 40` (0b101000, ggml.h:81).
- `get_rope_params(cparams, il)`: `n_rot = hparams.n_rot(il) = n_rot_full = 64` (from
  `rope.dimension_count`; llama-model.cpp:1789), `n_offs = 0` (`n_lora_kv == 0`), `type = IMROPE`,
  `freq_base = cparams.rope_freq_base = 10000000.0`, `freq_scale = 1.0`, `ext_factor = 0.0`,
  `attn_factor = 1.0`, `factors = nullptr` (llama-model.cpp:3020-3031; formula in build_rope_impl
  llama-graph.cpp:1870-1900 → `ggml_rope_multi` since type & MROPE bits).
- Note: the separate `get_rope_params_indexer()` (which would force NEOX) exists at
  llama-model.cpp:3033 but qwen4exp does NOT call it — the indexer uses `build_rope` with the layer's
  IMROPE params (qwen4exp.cpp:1134,1068,1111). So indexer q and pooled k are IMROPE-rotated too.
- Positions: 4 lanes per token ("t,h,w,e" / section order tyxz). Text tokens expand to
  `[p, p, p, 0]` (llama-batch.cpp:240-260).
- Kernel math (ops.cpp:6350-6670):
  - `theta_scale = freq_base^(-2/n_dims) = 1e7^(-2/64) = 1e7^(-1/32) ≈ 0.6044`.
  - The cos/sin cache is built for pairs `i0 = 0,2,...,head_dim-2`, `sector = (i0/2) % sect_dims`,
    sect_dims = 32; only cache entries for the first 32 pairs are consumed by the rotation.
    IMROPE picks the lane by `sector % 3`: 0→t, 1→h, 2→w (with bounds `sector < 3*sections[x]`;
    sectors 0..31 all satisfy them); lane e is never used. Each lane's theta advances by
    theta_scale per pair, so for text (all lanes = p) pair k has angle `theta_k = p * theta_scale^k`,
    k=0..31.
  - Since freq_scale=1 and ext_factor=0: `cos = cos(theta_k)`, `sin = sin(theta_k)`, mscale=1.
  - `rotate_pairs(n_dims=64, n_offset=32)`: for k=0..31:
    `x0 = src[k]`, `x1 = src[k+32]`;
    `dst[k] = x0*cos - x1*sin`; `dst[k+32] = x0*sin + x1*cos`.
    ALL dims 64..head_dim-1 are copied unchanged. (This is not the usual (k, k+128) pairing: only
    the first 64 dims rotate, split at +32.)
- Applied to: attention Q and K (head dim 256, per head, at token position p); indexer Q (head dim
  128, per head, at p); indexer pooled K (128, at the block's first-member position `4b` for text).
  Not applied to V, not to indexer raw keys, not to GDN q/k/v.

## 6. GDN recurrent layer (il % 4 != 3)

(qwen4exp.cpp:1415-1556; delta-net-base.cpp:8-51; ops.cpp:11298-11560)

Input `cur` [2048].

1. `qkvz = attn_qkv_gate @ cur` [12288]: `q = qkvz[0..2047]`, `k = qkvz[2048..4095]`,
   `v = qkvz[4096..8191]`, `z = qkvz[8192..12287]`.
   Layouts: q,k → [128, 16] (head-major: head g dim d at `g*128 + d`); v, z → [128, 32].
2. `beta_alpha = ssm_beta_alpha @ cur` [64]: `beta_raw = ba[0..31]`, `alpha_raw = ba[32..63]`.
3. `beta[h] = sigmoid(beta_raw[h])`.
4. `alpha[h] = softplus(alpha_raw[h] + ssm_dt_bias[h])`.
5. `g[h] = alpha[h] * ssm_a[h]` (per v head h=0..31; ssm_a is stored negative, so g ≤ 0).
6. Conv1d over the 8192 channels of `x = qkvz[0..8191]` (q,k,v concatenated; z excluded):
   state `Sconv[0..2][c]` per channel c (3 rows, oldest→newest), init 0.
   `y[c] = w[0,c]*Sconv[0][c] + w[1,c]*Sconv[1][c] + w[2,c]*Sconv[2][c] + w[3,c]*x[c]`
   (kernel 4, dilation 1; w = ssm_conv1d [4,8192]); then `y[c] = silu(y[c])`.
   New state: `Sconv ← [Sconv[1], Sconv[2], x[c]]` (per channel; state column order oldest→newest).
   Equivalent general: out[t,c] = Σ_{k=0..3} w[k,c] * x[t-(3-k)][c], x[<0]=0.
7. Split `y` back: `q = y[0..2047]` [128,16], `k = y[2048..4095]` [128,16], `v = y[4096..8191]` [128,32].
8. L2-normalize q,k per head: `q[d] /= sqrt(Σ_d q[d]^2 + 1e-6)`, same for k.
9. Recurrence per v head `h = 0..31`:
   - k/q head used: `hk = h % 16` (op walks `iq1 = iv1 % neq1; ik1 = iv1 % nek1`, ops.cpp:11387-11388;
     qwen4exp has 16 k/q heads and 32 v heads, so v heads 0..15 pair with k/q 0..15,
     v heads 16..31 pair with k/q 0..15 again). Output scale is `1/sqrt(S_v) = 1/sqrt(128)`
     (ops.cpp:11381); state is stored transposed, `s_out[j*S_v + i] = S[i][j]` (ops.cpp:11475).
   - State `M_h` = 128×128 F32 stored as `M[j][i]` with `M[j][i] = S[i][j]` (j = v dim, i = k dim),
     init zeros. Per head contiguous: state[h][j][i].
   - `e = exp(g[h])`; decay: `M[j][i] *= e` for all i,j.
   - `delta[j] = (v[j] - Σ_i M[j][i]*k[i]) * beta[h]` for j=0..127.
   - `M[j][i] += delta[j] * k[i]` for all i,j.
   - `out[j] = (Σ_i M[j][i]*q[i]) * (1/sqrt(128))` for j=0..127.
   Matrix form: with `S[i][j]` (i = k-dim row, j = v-dim col): `S ← e*S + k (beta*(v - S·k))^T`;
   `o = (1/sqrt(128)) * S^T q`. (ggml stores the transpose M for contiguous access.)
10. `out` [128,32] flattened head-major → [4096].
11. Gated RMSNorm (qwen4exp.cpp:768-778): `norm[j] = RMSNorm_128(out_h, gamma=ssm_norm, eps=1e-6)` per
    head h; `gated[j] = norm[j] * sigmoid(z_h[j])` (sigmoid, NOT silu). z head order = v head order.
12. `cur_out = ssm_out.weight [4096,2048] @ gated_flat[4096]` → [2048].

State per recurrent layer: `Sconv` 3×8192 F32 (8192 = channels in q,k,v order), `M` 32×128×128 F32
(524288 floats) per sequence. Both persist across tokens.

Memory layout (as ggml stores them):
- `Sconv[c][t]` (channel c, history t=0 oldest .. 2 newest): offset `c*3 + t` (tensor [3, 8192], ne0=t).
- SSM state: element `M_h[j][i]` (v dim j, k dim i, head h) at offset `i + 128*j + 16384*h`
  (tensor [128, 128, 32]; ne0=i, ne1=j, ne2=h).

## 7. QSA indexer selection (attention layers only)

State per attention layer: raw indexer keys `R[r]` ∈ R^128 for every seen token r (unnormalized,
unrotated), pooled keys `Kpool[b]` ∈ R^128 for each complete block b of 4 cells (b: tokens
4b..4b+3 in sequence order for text). The indexer cache tracks the attention KV cell for cell
(assert qwen4exp.cpp:518); in append-only v1 only the open block's raw keys (≤3) are needed if
pooled keys are frozen at completion, but keeping R for all tokens matches llama.cpp and allows
re-pooling.

Order for token at 0-based sequence rank r (= position p for single-seq text):
(qwen4exp.cpp:1027-1236, 1119-1236; llama-memory-hybrid-idx.cpp:826-1070)

1. `k_raw = indexer.k_proj [2048,128] @ cur` → [128]; store `R[r] = k_raw` in the indexer cache
   (raw key only; the cache's "pooled slot" zeros are unused).
2. Pooling: when r completes a block (`r % 4 == 3`, block `b = r/4`):
   `Kpool[b] = RMSNorm_128( (Σ_{j=0..3} R[4b+j]) / 4, eps=1e-6, gamma=indexer.k_norm )`;
   then IMROPE `Kpool[b]` at position `pos_b = 4b` (first member's position; text lanes
   [4b,4b,4b,0]).
   (In general, blocks touched by an edit/new members are (re)pooled from their 4 raw keys; block
   membership is by sequence order, not position.)
3. `iq = indexer.q_proj [2048,512] @ cur` → [128, 4] (head h dim d at `h*128 + d`);
   per-head `RMSNorm_128(iq_h, eps=1e-6, gamma=indexer.q_norm)`; IMROPE at token position p.
4. Candidate pools for this token: all complete blocks b with `4b+3 ≤ r`, i.e. `b < floor((r+1)/4)`.
   (Other pools in the ubatch are masked to -inf and can only occupy dead top-k slots.)
5. `score[b] = (1/sqrt(128)) * Σ_{h=0..3} max(0, iq_h · Kpool[b])`; invisible → -inf.
   (lightning indexer, ops.cpp:12948-13040: weights are the constant 1/sqrt(128) for all 4 heads;
   mask added; no head softmax.)
6. `top = topk(score, min(n_pool, 512))` sorted descending by score; take the set of selected blocks
   (512 = indexer_top_k 2048 / kpool 4).
7. Visible attention cells = union of:
   - the 4 member cells `4b..4b+3` of every selected block b;
   - tail = the last `(r+1) % 4` cells of the current incomplete block, i.e. cells
     `r, r-1, ..., r - ((r+1)%4 - 1)` (0..3 cells, includes the current token). If `r % 4 == 3`
     the tail is empty; then the current token is visible only if its own block was selected in step 6.
8. Mask over KV cells: 0 for visible cells, -inf for everything else (all cells are in this sequence,
   all are ≤ r; no separate causal mask). For single-sequence text, cell index = token position
   (cells are allocated in sequence order), so the mask is simply over positions 0..r plus padding.
   When the number of visible complete pools ≤ 512 (i.e. up to ~2051 tokens) all of them are
   selected, and steps 5-7 degenerate to full causal attention over cells 0..r.
9. Do steps 1-8 BEFORE storing the current K/V in the attention cache; the selection may include
   cell r, which is stored by step 6 of attention below.

## 8. Attention layer (il % 4 == 3)

(qwen4exp.cpp:1239-1413; head mapping: flash attn `ik2 = iq2/rk2` ops.cpp:8990,9049; mul_mat
`i02 = i12/r2` ggml-cpu.c:1226,1265 — both group heads contiguously, hk = h / 8.)

Input `cur` [2048].

1. Run the QSA indexer selection (§7) on `cur` → mask over KV cells.
2. `qfull = attn_q [2048,8192] @ cur` → [8192]; per head h=0..15:
   `q_h = qfull[h*512 + 0..255]`, `gate_h = qfull[h*512 + 256..511]` (interleaved per head).
3. `K = attn_k [2048,512] @ cur` → [256, 2] (head-major h*256+e); `V = attn_v @ cur` → [256, 2].
4. Per-head RMSNorm: `q_h = RMSNorm_256(q_h, eps=1e-6, attn_q_norm)`; `k_h = RMSNorm_256(k_h, eps, attn_k_norm)`.
5. IMROPE: Q (each head, pos p) and K (each head, pos p) (§5). V untouched.
6. Append K, V to the KV cache at cell r: K stored post-norm+post-rope (head-major [2,256]),
   V raw [2,256].
7. Attention for each q head h=0..15, kv head `kh = h / 8`:
   for each visible cell c: `s[c] = (q_h · Kcache[c][kh]) * 0.0625`;
   masked cells are -inf; `p = softmax(s)`; `o_h[d] = Σ_c p[c] * Vcache[c][kh][d]` (d=0..255).
8. Per-head output gate: `o_h[d] *= sigmoid(gate_h[d])`.
9. Flatten head-major [4096]; `cur_out = attn_output.weight [4096,2048] @ flat` → [2048].

KV cache state per attention layer: K [cells, 2, 256] F32, V [cells, 2, 256] F32 (one cell per token
for single-seq text), plus the indexer state of §7 (raw keys and pooled keys).

## 9. MoE FFN block (every layer)

(qwen4exp.cpp:1558-1612; llama-graph.cpp:2436-2850)

Input `cur` [2048] (= ffn_mix.mixed).

Routed experts:
1. `logits = ffn_gate_inp [2048,256] @ cur` → [256]; `p = softmax(logits)` over all 256.
2. Select top-8 expert ids by p (descending; ties unspecified). `w_i = p[id_i]`.
3. Renormalize: `w_i /= max(Σ_{j=0..7} w_j, 6.103515625e-5)` (norm_w=true, expert_weights_norm_eps=0
   → clamp, llama-graph.cpp:2581-2602). No `expert_weights_scale` (0.0).
4. For each selected expert e: `up = ffn_up_exps[e] [2048,512] @ cur` (row e of [2048,512,256]);
   `gate = ffn_gate_exps[e] @ cur`; `act = silu(gate) * up` (SwiGLU, gate first); `down =
   ffn_down_exps[e] [512,2048] @ act` (expert weight tensor indexed by e).
5. `moe_out = Σ_{i=0..7} w_i * down_i` (accumulated in selection order).

Shared expert:
6. `up_s = ffn_up_shexp [2048,512] @ cur`; `gate_s = ffn_gate_shexp [2048,512] @ cur`;
   `act_s = silu(gate_s) * up_s`; `shexp = ffn_down_shexp [512,2048] @ act_s` → [2048].
7. `sg = sigmoid( ffn_gate_inp_shexp [2048] · cur )` (1-D dot product, scalar per token).
8. `ffn_out = moe_out + sg * shexp`.

## 10. PLE module (layer 1 only, applied to `res` before layer 1's attn hc_mix)

(qwen4exp.cpp:1614-1725 hash, 1791-1876 module; llama-batch.cpp:240-260)

State: last 2 token ids of the sequence (for n-gram predecessors) and PLE conv history
`P[0..8][c]` (9 × 8192 F32, oldest→newest, init 0).

### 10.1 N-gram hash rows (host-side, u64 wrapping)
For token at position p with id t_p:
1. `ctx[0] = t_p`.
   `cut = false`; for s=1,2: `prev = t_{p-s}` if it exists else missing; `t = cut ? eos : prev`;
   `cut = cut || missing || prev == eos`; `ctx[s] = cut ? eos : t`.
   i.e. an EOS (248044) or missing predecessor at s cuts it and all older positions to eos; the
   current token's own EOS does not cut its predecessors. `eos = 248044`.
2. n=2 (heads 0..7): `h2 = u64(ctx[0])*m[0] ^ u64(ctx[1])*m[1]`;
   for h=0..7: `row[h] = h2 % vocab[h] + offset[h]`.
3. n=3 (heads 8..15): `h3 = u64(ctx[0])*m[0] ^ u64(ctx[1])*m[1] ^ u64(ctx[2])*m[2]`;
   for h=8..15: `row[h] = h3 % vocab[h] + offset[h]`.
   (m = layer_multipliers, offsets/vocab = head tables in §0. Head bases: (n-2)*8.)
4. Gather: `emb[h*128 + e] = dequant(per_layer_token_embd, row[h])[e]` → [2048]
   (head-major: head slowest; no per-tensor scale in this GGUF).
5. Push t_p into the 2-token history (after the hashes are computed).

### 10.2 Module
Inputs: `emb` [2048], `hidden = res` [2048,4]; output replaces `res`.

1. `key = ple_key [2048,8192] @ emb` → [8192] (stream h = rows h*2048..h*2048+2047).
   `value = ple_value [2048,2048] @ emb` → [2048].
2. Grouped RMSNorm per stream (RMS over e=2048, eps=1e-6, gamma [2048,4] stream-major):
   `kn[e,h] = RMSNorm_e(key[:,h]) * ple_norm_key[e+2048*h]`;
   `qn[e,h] = RMSNorm_e(hidden[:,h]) * ple_norm_query[e+2048*h]`.
3. `s[h] = (1/sqrt(2048)) * Σ_{e=0..2047} kn[e,h] * qn[e,h]`.
4. `gate[h] = sigmoid( sgn(s[h]) * sqrt( max(|s[h]|, 1e-6) ) )`.
5. `gated[e,h] = value[e] * gate[h]` (value broadcast over streams).
6. `y = grouped RMSNorm(gated) with ple_norm_conv [2048,4]` (RMS over e per stream, × gamma).
7. Dilated causal depthwise conv over the 8192 channels c = e + 2048*h:
   kernel 4, dilation 3, history 9. For the current token, with `P[0..8][c]` the previous 9 y values
   (oldest→newest, zeros before sequence start):
   `pad[c] = [P[0..8][c], y[c]]` (indices 0..8 = history oldest→newest, 9 = current y);
   `z[c] = silu( w[0,c]*pad[0][c] + w[1,c]*pad[3][c] + w[2,c]*pad[6][c] + w[3,c]*pad[9][c] )`
   i.e. `silu( w[0,c]*P[0][c] + w[1,c]*P[3][c] + w[2,c]*P[6][c] + w[3,c]*y[c] )`
   (general: out[t,c] = Σ_{k=0..3} w[k,c] * y[t-(3-k)*3][c], missing y = 0; w = ple_conv1d [4,8192]).
8. Update `P ← [P[1..8], y]` (drop oldest, append current pre-conv y).
   Layout: `P[c][t]` channel c, history t=0 oldest..8 newest at offset `c*9 + t` (tensor [9, 8192]).
9. `res'[e,h] = hidden[e,h] + gated[e,h] + z[e + 2048*h]`.

Note: PLE emb/hash rows are computed once per token; for a chunked ubatch llama.cpp computes them
for every token in the ubatch before the layer loop (`build_inp_ple`, qwen4exp.cpp:1768-1789), and the
conv history update is per sequence inside `build_ple`. v1 does one token at a time.

## 11. Trunk and decode order (one token, position p)

State carries: pos p; token history (last 2 ids for PLE); per attention layer: KV cache + indexer raw
keys + pooled keys; per recurrent layer: Sconv (3×8192) + M (32×128×128); PLE conv history (9×8192).

```
E = tok_embd[token]                              # [2048] F32
res[e,h] = E[e]                                  # [2048,4] identical streams
for il in 0..39:
  if il == 1:
      res = PLE(res, token_ids[p-2..p])          # §10 (hash rows from p, p-1, p-2; conv state)
  mixed, inj = hc_mix(res, hc_attn_*)            # §4.1
  if il % 4 == 3:
      cur = attn_layer(mixed, il, p)             # §7 + §8 (indexer, QKV, norms, IMROPE, KV append, attention, gate, wo)
  else:
      cur = gdn_layer(mixed, il)                 # §6
  res = hc_combine(res, cur, inj)                # §4.2
  mixed, inj = hc_mix(res, hc_ffn_*)             # §4.1
  cur = moe_ffn(mixed, il)                       # §9
  res = hc_combine(res, cur, inj)                # §4.2
mixed = hc_head_mix(res)                         # §4.3 (output_hc_*)
logits = output.weight @ mixed                   # [248320]
```

Per-layer internal op order is the numbered order in §6 (GDN), §7 then §8 (attention: indexer BEFORE
qkv/attn), §9 (MoE). State mutations: GDN conv/state at §6.6 and §6.9; attention KV append at §8.6;
indexer raw key store at §7.1 and pooling at §7.2; PLE conv history at §10.2 step 8 and token history
at §10.1 step 5.

### 11.1 Sequence/prefill note
For a prefill ubatch, all formulas hold per token, except: QSA selection for token rank r uses only
blocks whose last member ≤ r (visible candidates) and the tail; pooled keys are computed when a block
completes; the attention mask is the selected-cell mask only; MoE routing is per token. v1 can do one
token at a time with the same decode path (positions increment by 1).

## 12. State layout/sizes (single sequence, F32)
| state | per layer | count | size/token |
|---|---|---|---|
| KV K (attn) | [cells,2,256] | 10 | 2048 B |
| KV V (attn) | [cells,2,256] | 10 | 2048 B |
| indexer raw keys | [cells,128] | 10 | 512 B |
| indexer pooled keys | [blocks,128] | 10 | 128 B per 4 tokens |
| GDN conv Sconv | 3×8192 | 30 | fixed 98,304 B |
| GDN state M | 32×128×128 | 30 | fixed 2,097,152 B |
| PLE conv history | 9×8192 | 1 | fixed 294,912 B |
| PLE token history | 2 ids | 1 | 8 B |

Fixed recurrent state total: 30*(98,304 + 2,097,152) + 294,912 ≈ 66.16 MB (independent of context).

## 13. Things that are NOT in the path
- No biases except `ssm_dt.bias`; no `output_norm`; no attention softcap (attn_soft_cap false);
  no MoE expert bias; no shared-expert intermediate; no hadamard/PRISM folding (no prism.hadamard
  keys in GGUF); no YaRN scaling; no layer 40 / MTP in the trunk forward (MTP is a separate opt-in path, `docs/mtp.md`); no `ffn_gate_up_exps`.
- Attention output is scaled by `sigmoid(gate)` only (no norm); GDN output uses gated RMSNorm with
  sigmoid(z).
- No KV-cache Hadamard rotation (`self_k_rot`/`self_v_rot` null without prism.hadamard).

## 14. Verification status / open questions
Facts above were verified from llama.cpp sources and GGUF metadata/tensors; see `docs/arch-notes.md`
for the line-by-line verification log, the gotcha list, and the full open-questions list.

Highest-risk items to re-check if greedy tokens diverge:
1. IMRoPE rotates only dims 0..63 per head, pairs (k, k+32) (§5).
2. QSA tail rule: when r%4==3 the tail is empty and self-cell is visible only via the token's own
   block being in the top-k (§7).
3. GDN v-head → q/k-head mapping `h % 16`, output scale 1/sqrt(128), and conv weight order
   w[0]=oldest (§6).
4. `hc_*_down_inject` row split [256 down | 4 inject], scale 1/4 on both, inject not silu'd (§4).
5. PLE hash EOS/missing rules, n=2 heads 0..7 / n=3 heads 8..15, and PLE conv dilation 3 / history 9
   with w[0] = lag 9 (§10).
6. KV cache dtype/flash-attention precision in llama-server (f16 K/V by default) vs our F32 scalar
   path; expect tiny logit differences, gate on greedy token ids.
7. Fused graph variants (`fused_dsv4_hc_pre/post`, `fused_top_k_mask`, `fused_conv_2d_dw`, `rs_replay`)
   assumed mathematically identical, not separately verified.
8. Top-k tie ordering (indexer `std::partial_sort`, MoE `argsort` desc) unspecified for exact ties.
9. PLE grouped-norm gamma assumed direct multiplicative (not 1+w folded like hc norms).
