# arch-notes — verification log, gotchas, open questions

Companion to `docs/arch.md`. All llama.cpp references are to commit `de66854b3` (`$LLAMA_DIR`),
checked 2026-12-28. GGUF values were checked with `gguf-py` and `docs/tensor-manifest.md`.

## Verified facts and where they came from

### Architecture / hparams
- `qwen4exp.block_count=41`, `expert_count=256`, `expert_used_count=8`, `expert_feed_forward_length=512`,
  `expert_shared_feed_forward_length=512`, `ssm.{conv_kernel=4,state_size=128,group_count=16,time_step_rank=32,inner_size=4096}`,
  `attention.{head_count=16,head_count_kv=2,key_length=256,value_length=256,indexer.head_count=4,indexer.key_length=128,indexer.top_k=2048}`,
  `hyper_connection.{count=4,low_rank=256}`, `rope.dimension_count=64`, `rope.freq_base=10000000`,
  `rope.dimension_sections=[11,11,10,0]`, `attention.layer_norm_rms_epsilon=1e-6` — read from GGUF KV
  (`gguf` field dump on shard 1).
- `attention.recurrent_layers` (41 entries): True on all il%4 != 3, False at 3,7,...,39,40;
  `attention.compress_ratios`: 4 at 3,7,...,39,40, else 0. So trunk has **30 recurrent + 10 attention**
  layers; the 11th attention block is MTP layer 40 (`nextn_predict_layers=1`).
  `load_arch_hparams` qwen4exp.cpp:168-175 would also derive recurrent from `full_attention_interval=4`.
- `indexer_kpool = 4`, `kpool_row=2` (raw key | pooled key), `kpool_by_order=true`,
  `kpool_select_tail=true` (qwen4exp.cpp:65-84).
- PLE: `ple_n_heads = (ngram-1)*heads_per_ngram = 2*8 = 16`, head_dim = 128 (qwen4exp.cpp:123-128).
- No `prism.hadamard.*` metadata keys in this GGUF → no weight Hadamard folding (`self_k_rot` /
  `self_v_rot` null, `hdmd` null, `w_scales` null); `build_lora_mm` reduces to plain matmul.

### RoPE / IMRoPE
- `llama_model_rope_type`: `case LLM_ARCH_QWEN4EXP: return LLAMA_ROPE_TYPE_IMROPE;` (llama-model.cpp:3639).
  `GGML_ROPE_TYPE_IMROPE 40` (binary `101000`), `GGML_ROPE_TYPE_MROPE` is a bitmask and `mode & MROPE`
  is true for IMROPE (ggml.h:81; ops.cpp:6538-6539).
- `hparams.n_rot()` = `is_swa(il) ? n_rot_swa : n_rot_full` (llama-hparams.cpp:110-116); `n_rot_full`
  read from `rope.dimension_count` (llama-model.cpp:1789) = 64. `has_rope(il)` always true for
  qwen4exp (`rope_pattern` all 1; router_layer=-1) → n_rot=64 for every layer, including the indexer.
- `get_rope_params` (llama-model.cpp:3016-3031): type = hparams.rope_type = IMROPE, n_offs=0
  (`n_lora_kv==0`), freq_base = `cparams.rope_freq_base` = `hparams.rope_freq_base_train` = 1e7
  (no rope.scaling.factor key → `rope_freq_scale_train = 1.0`, llama-model.cpp:1760-1766;
  `rope_scaling_type` defaults don't alter freq_scale when factor=1),
  `yarn_ext_factor`: hparams default -1 → set to 0 when scaling type is not YARN
  (llama-context.cpp:312-314); `yarn_attn_factor` = 1.0 (`get_yarn_attn_factor`, no ropescale) ×
  `rope_attn_factor` (default 1).
- `get_rope_params_indexer` (llama-model.cpp:3034-3046) sets type NEOX and zero factors — **not used by
  qwen4exp**: `build_qsa_mask` calls `build_rope(q, inp_pos, il)` (qwen4exp.cpp:1134) and pooled key
  uses `build_rope(pooled_new, new_pool_pos, il)` (qwen4exp.cpp:1068, 1111), i.e. the layer's
  `get_rope_params` (IMROPE). Only glm5-next and similar call `build_rope_indexer`.
- `build_rope_impl` dispatches to `ggml_rope_multi` for any type with MROPE bits
  (llama-graph.cpp:1870-1890), passing `hparams.rope_sections` as sections[4].
- Positions for text: `llama_batch_allocr` expands token entries to `[p, p, p, 0]` (section-major
  `pos[j*n_tok+i]`; llama-batch.cpp:240-260). Ubatch pos is stored section-major, which matches the
  rope kernel reading `pos[i2], pos[i2+ne2], pos[i2+2*ne2], pos[i2+3*ne2]`.
- Kernel: `theta_scale = powf(freq_base, -2.0f/n_dims)` (ops.cpp:6531); `ggml_mrope_cache_init`
  (ops.cpp:6400-6460) loops `i0=0..ne0-2 step 2` over the full head dim but `rotate_pairs` only reads
  the first n_dims entries; `IMROPE` selects lane by `sector%3` with `sector=(i0/2)%sect_dims`
  (sect_dims=32), lanes t/h/w with bounds `sector < 3*sections[x]`; for sections [11,11,10,0] all 32
  sectors used are covered by t/h/w (never e). With text lanes equal p, angle for pair k is
  `p * 0.6044...^k`.
- `rotate_pairs(n_dims=64, n_offset=n_dims/2=32)` (ops.cpp:6568-6578, 6580-6610): for i0=0..62 step 2:
  `ic=i0/2`, rotate `(src[ic], src[ic+32])`. **Rotation only touches dims 0..63 of each head; dims
  64..255 are copied through** (the "fill the remain channels" loop, ops.cpp:6586-6600). This is the
  single biggest RoPE gotcha: not (k, k+128), but (k, k+32) inside the first 64 dims.
- Pooled indexer key position: `new_pool_pos` lanes = [pos of first member, ext.y, ext.x, pos of first
  member] (llama-memory-hybrid-idx.cpp:967-977); for text cells `ext.y = pos` and `ext.x = pos`
  (llama-kv-cache.cpp:1328-1329) so all used lanes equal the first member's position; the no-mem path
  uses `[p, p, p, 0]` (qwen4exp.cpp:825). Lane 3 is never used with sections[3]=0.

### Hyper-connections
- `build_hc_mix` (qwen4exp.cpp:402-472): grouped RMSNorm over ne0=n_embd per stream, gamma
  `[n_embd, hc]` broadcast; flatten [hc_dim, nt]; single `build_lora_mm(w_down_inject, xn)` to
  `[hc_lr + hc, nt]`; scale all rows by `1/hc` (0.25) BEFORE split; lo = rows 0..255, inject = rows
  256..259 (offsets `n_lo = w_down_inject->ne[1]-hc`); `lo = silu(lo)`; `gate = w_up @ lo`; gated =
  `xn * sigmoid(gate)`; mixed = mean over hc streams. inject returned pre-sigmoid, post 1/4.
- `build_hc_combine` (qwen4exp.cpp:474-502): `w = 2*sigmoid(inject)`; `cur = residual + block_out*w`
  (block_out broadcast over hc).
- Gamma tensor: `hc_*_norm.weight` F32 `[8192]` loaded `{n_embd, hc}` with `TENSOR_ALLOW_RESHAPE`
  (qwen4exp.cpp:276, 280); comment at qwen4exp.cpp:414-415 says the converter folded `gamma = 1 + w`,
  so multiply by the stored value only. Checked values: blk.0 layers vary 0.44..3.9; blk.1 contains
  negatives (e.g. -0.35, 0.011) → definitely not raw ~1 weights; do not add 1 again.
- Head mixer: `build_hc_mix(res_hc, hc_head_norm, hc_head_down, hc_head_up, nullptr, nullptr, -1)`
  (qwen4exp.cpp:628-630) → same math with lo dim 256, no inject; then output.weight matmul.
- Fused variants (`ggml_dsv4_hc_pre_gated` / `ggml_dsv4_hc_post`) are selected by cparams flags and
  documented in-source as sigmoid gate + mean in one op / identity comb (qwen4exp.cpp:442-447,
  487-490). Non-fused path is the reference math; flag them as possible CUDA-only rounding differences.

### GDN layer
- `build_layer_attn_linear` (qwen4exp.cpp:1415-1556):
  - qkvz merged matmul, split n_z = ssm_d_state*ssm_dt_rank = 4096, n_qkv = 8192
    (qwen4exp.cpp:736-766).
  - beta view `[1,32,T]` at row 0; alpha `[32,T]` at row 32 (qwen4exp.cpp:1446-1449).
  - beta sigmoid; alpha_biased = alpha + ssm_dt; softplus; gate = alpha_softplus * ssm_a
    (qwen4exp.cpp:1460-1467).
  - conv: `build_conv_state_at` prepends `conv_kernel_size-1 = 3` state cols per channel,
    `ggml_ssm_conv`, `ggml_silu` (qwen4exp.cpp:1481-1497). Conv kernel channel order =
    qkv_mixed rows 0..8191 = q|k|v (qwen4exp.cpp:1504-1520). `build_conv_state_store` writes last
    `n_cols` columns of conv_input back to the recurrent row (llama-graph.cpp:4548-4573).
  - `ggml_compute_forward_ssm_conv_t` (ops.cpp:10077-10131): `out[t,c] = Σ_{k=0..3} w[k,c] *
    conv_input[t+k, c]`, weight layout [d_conv, channels] (ne0=k, k fastest), state rows oldest→newest.
  - L2 norm: `build_gdn_l2_norm` = `ggml_scale(ggml_rms_norm(x, eps/n), 1/sqrt(n))` (models.h:14-20) =
    `x / sqrt(Σ x^2 + eps)`, eps = f_norm_rms_eps = 1e-6, n = 128.
  - Recurrence: ops.cpp:11298-11525. `kda = (neg0 == S_v)` is false here (g ne0=1) → scalar decay
    `expf(g[0])`. State copy `memcpy(s_out, s_in, S_v*S_v*4)`; decay loop; delta loop; MAD loop;
    attn out dot × `scale = 1/sqrt(S_v)` (ops.cpp:11381, 11475-11520). Head indexing `iq1=iv1%neq1`,
    `ik1=iv1%nek1` (ops.cpp:11387-11388) — v head h uses q/k head h%16.
  - Gated output norm: `build_norm_gated` (qwen4exp.cpp:768-778): RMSNorm(o, ssm_norm, eps) *
    sigmoid(z) (sigmoid not silu).
  - `ssm_a` values checked: blk.0 all negative (−237.16 max magnitude, min −0.00478) → gate ≤ 0, decay
    exp(g) ≤ 1 as expected. `ssm_dt.bias` blk.0 range −10.125..2.734.
- State sizes from `llama_hparams::n_embd_s()` = ssm_d_state*ssm_d_inner = 524288 floats
  (llama-hparams.cpp:255-285) and `n_embd_r()` = (conv_kernel-1)*(d_inner + 2*n_group*d_state) =
  3*8192 = 24576 floats (llama-hparams.cpp:212-250).

### QSA indexer + attention
- `build_layer_attn` runs `build_qsa_sel` BEFORE `build_qkv` (qwen4exp.cpp:1339-1348) on the same
  `cur`; both indexer and q/k/v read the hc-mixed input.
- Raw key: `index_k_proj` only, stored unnormalized/unrotated (qwen4exp.cpp:1044-1049; cache packing
  `[raw | 0]`, 2*idx_dim rows, comment qwen4exp.cpp:1043).
- Pooling: mean of the 4 raw member keys → RMSNorm(index_k_norm) → rope at first member's position
  (qwen4exp.cpp:1059-1069); members chosen by sequence order (`kpool_by_order=true`).
- Indexer q: `index_q_proj` → [128,4,nt] → RMSNorm per head (index_q_norm) → rope at inp_pos
  (qwen4exp.cpp:1131-1135).
- Score: `ggml_lightning_indexer(q, pooled, weights=1/sqrt(128), pool_mask)` (qwen4exp.cpp:1139-1140;
  ops.cpp:12948-13040): `score[ik] = Σ_h max(q_h·k_ik,0) * w[h] + mask[ik]`; k has 1 head shared by 4 q
  heads; mask is 0/-inf (F16) from pool visibility.
- `top_k` = `min(n_pool, indexer_top_k/kpool)` = min(n_pool, 512) (qwen4exp.cpp:1143-1144);
  `ggml_top_k` uses `std::partial_sort` descending (ops.cpp:8874-8911).
- Selection mask: cells of selected pools (via pool_idxs) + tail_idxs, zero else (qwen4exp.cpp:1150-1235).
- Tail semantics (memory path, llama-memory-hybrid-idx.cpp:1048-1070): `n_tail = (rank+1) % kpool`;
  tail k=0 is the current cell, k=1 previous...; sentinel n_kv if missing. Mask: a pool is visible when
  its last member's rank ≤ token's rank (llama-memory-hybrid-idx.cpp:1004-1045).
- No-mem path equivalent (qwen4exp.cpp:797-845): tail = members of the open block including the token,
  padded with n_kv.
- Attention: `build_attn_qsa` (qwen4exp.cpp:1239-1322) → `build_attn_mha` with the sel mask, kq_scale
  0.0625 (=1/sqrt(256), qwen4exp.cpp:1381). No kq_mask/causal mask is used beyond the selection mask
  (comment qwen4exp.cpp:1150-1151). GQA head mapping: flash attn `ik2 = iq2 / (neq2/nek2)`
  (ops.cpp:8989, 9049), mul_mat `i02 = i12 / r2` (ggml-cpu.c:1226, 1265) → both are h/8.
- Attention output gate: gate = second 256 dims per head of `attn_q` output (view stride 512,
  qwen4exp.cpp:1353-1369), `sigmoid(gate)` multiplied elementwise on the [256,16,nt] attention output,
  reshape [4096,nt], `attn_output` (qwen4exp.cpp:1400-1410).
- Q/K RMSNorm per head with attn_q_norm / attn_k_norm (256) BEFORE rope (qwen4exp.cpp:1358-1375).
- KV cache: K stored after norm+rope, V as projected (qwen4exp.cpp:1276-1282).

### MoE
- `build_moe_ffn` call (qwen4exp.cpp:1570-1581): softmax gating, norm_w=true,
  w_scale=hparams.expert_weights_scale (0), no bias, separate gate/up tensors (no `ffn_gate_up_exps`
  in the GGUF).
- softmax over all 256 (llama-graph.cpp:2483-2488); `argsort_top_k`; renormalize with clamp min
  6.103515625e-5 because `expert_weights_norm_eps==0` (llama-graph.cpp:2581-2602); `w_scale` skipped
  (llama-graph.cpp:2604-2607); `cur = swiglu_split(gate, up)` = `silu(gate)*up`
  (llama-graph.cpp:2685-2686; vec.cpp:536); experts multiplied by weights then summed over 8
  (llama-graph.cpp:2821-2846).
- Shared expert: `ffn_gate_inp_shexp` is 1-D [2048] → `build_lora_mm` = dot product; sigmoid;
  `moe_out + sigmoid(dot)*shexp` (qwen4exp.cpp:1585-1609).

### PLE
- Hash rows (`llm_graph_input_qwen4exp_ple::set_input`, qwen4exp.cpp:1642-1725):
  - `ctx[0]=token`; for s=1..2: cut on missing or `eos` (248044), `ctx[s]=eos` after cut; token's own
    eos doesn't cut predecessors (qwen4exp.cpp:1687-1699).
  - `mixed_n = (t0*m0) ^ ... ^ (t_{n-1}*m_{n-1})`, u64; head base `(n-2)*heads_per_ngram = (n-2)*8`;
    `row = mixed % vocab[h] + offset[h]` (qwen4exp.cpp:1701-1712).
- Gather/layout (qwen4exp.cpp:1768-1789): `get_rows(table, rows)` → [128, 16*nt] → reshape
  [2048, nt] with head slowest; no per-tensor scale tensor in this GGUF (checked
  `docs/tensor-manifest.md`: only `per_layer_token_embd.weight`).
- Module (qwen4exp.cpp:1791-1876):
  - key/value matmuls from emb [2048]; key [8192] reshaped [2048,4]; grouped norms with [2048,4]
    gamma; query = grouped norm of hidden (res) with ple_norm_query.
  - `s = sum_rows(key*query) * 1/sqrt(2048)`; `gate = sigmoid(sgn(s)*sqrt(clamp(|s|,1e-6,inf)))`
    (qwen4exp.cpp:1812-1816).
  - gated = repeat(value,[2048,4,nt]) * gate; grouped norm with ple_norm_conv → 8192 channels;
    dilated depthwise conv kernel 4 dilation 3 with 9-col history (`hist=(kern-1)*dil`), silu
    (qwen4exp.cpp:1831-1871); output = hidden + gated + conv_out (qwen4exp.cpp:1875).
  - Conv orientation verified against `ggml_ssm_conv` semantics and the im2col path comment:
    `out[c,t] = Σ_k w[k,c] * x[c, t-(K-1-k)*dil]` (qwen4exp.cpp:1831-1833).
- PLE conv state row: `ple_conv_state() = (ple_conv_kernel-1)*ple_ngram_size*hc*n_embd = 9*8192`
  (llama-hparams.cpp:296-303); stored in its own recurrent cache (`get_p_l`, qwen4exp.cpp:1844).
- `ple_conv1d.weight` GGUF shape [4, 8192] F16: data layout w[k + 4*c] (numpy row = channel, 4 kernel
  values). Checked values small (~1e-3).
- PLE layer must be recurrent (checked in load_arch_hparams, qwen4exp.cpp:178-182); layer 1 is.

### Tensor inventory
- Generated from `docs/tensor-manifest.md`: 40 trunk layers each have hc_attn/ffn (norm, up,
  down_inject), ffn_gate_inp, ffn_gate_inp_shexp, MoE exps, shexp; 30 have attn_qkv_gate + ssm_*
  (ssm_a, ssm_dt.bias, ssm_conv1d.weight, ssm_beta_alpha.weight, ssm_norm.weight, ssm_out.weight);
  10 (3,7..39) have attn_q/k/v/q_norm/k_norm/output + indexer.{q_proj,k_proj,q_norm,k_norm};
  layer 1 additionally has ple_key, ple_value, ple_norm_{key,query,conv}, ple_conv1d; global
  token_embd (Q5_K), output (Q6_K), output_hc_{norm,down,up}, per_layer_token_embd (IQ4_NL,
  shard 2). Layer 40 (MTP) has Q5_K variants + nextn.* (skipped in v1).

## Gotchas (things likely to break parity)

1. **IMROPE rotates only the first 64 of 256 dims, pairing (k, k+32)**; dims 64..255 untouched.
   Indexer head dim is 128 and rotates the same first 64 dims. Do not apply standard NeoX rope.
2. **Indexer uses IMROPE too**, not NEOX: `get_rope_params_indexer` is dead code for this arch.
3. **Positions for text**: `[p,p,p,0]`; pooled key position = first member's position (4b), not last.
4. **hc gamma is used directly** (converter folded 1+w); values are arbitrary/negative. "Scale" 0.25 =
   1/hc is applied to BOTH lo and inject before split; inject is NOT silu'd; combine uses 2*sigmoid.
5. **GDN output scale is 1/sqrt(128)**, not 1/sqrt(256); L2 norm eps inside sqrt; decay is scalar
   `exp(g[h])` per v head (not per state dim); `ssm_a` is already negative.
6. **GDN v head h maps to q/k head h % 16**, not h/2.
7. **GDN conv weight order**: w[0] multiplies the oldest state entry, w[3] the current token;
   state layout [3, 8192] token-fastest, oldest→newest. Same for PLE conv (w[0] = lag 9, w[3] = current,
   dilation 3, history 9).
8. **Attention per-head gate** is interleaved in `attn_q`: `[q 256 | gate 256]` per head; gate is
   sigmoid (not silu). `attn_q_norm`/`attn_k_norm` are per-head 256 RMSNorms.
9. **QSA tail excludes the current token at block boundaries**: tail size `(r+1)%4`; when r%4==3 the
   token's own block is a candidate pool and self-attention happens only if that block is in the
   top-512. With ≤512 candidate pools every visible block is selected, so attention is full causal.
10. **Indexer score has no softmax over heads**: weighted sum of ReLU'd dots with constant weight
    1/sqrt(128), one shared pooled key per block, mask added (0/-inf), top-k by descending score.
11. **Raw indexer keys are unnormalized and unrotated**; norm+rope happen only after pooling.
12. **MoE weights are renormalized** over top-8 with clamp min 6.103515625e-5; experts have separate
    gate/up tensors (SwiGLU gate first); shared expert gate is sigmoid of a 1-D dot product.
13. **PLE eos_token_id = 248044** (padding token), not the tokenizer eos 248046. Missing predecessors
    are treated as eos; an eos predecessor cuts older context; the token's own eos doesn't cut.
14. **PLE head layout**: 16 heads × 128 = 2048, head slowest; n=2 hashes fill heads 0..7 (m0,m1),
    n=3 fills heads 8..15 (m0,m1,m2). Underlying table rows are global: row = offset[h] + mixed % vocab[h].
15. **PLE adds three terms** to res: hidden + gated (pre-norm, pre-conv) + silu(conv(norm(gated))).
16. **No `output_norm`**; final hc mixer is the norm. **No biases** except ssm_dt.
17. Trunk has 10 attention layers (indexer tensors on 10), MTP adds the 11th. Don't apply indexer on
    recurrent layers.

## Open questions / unverified (v1 parity risks)

- **KV cache dtype / flash attention precision.** llama-server on CUDA defaults to f16 KV cache and
  flash attention (`ggml_flash_attn_ext` casts K/V to F16 and q via q_to_vec_dot; llama-graph.cpp:
  3376-3440). Our scalar F32 path should match greedy tokens for typical inputs but can diverge at
  knife-edge logits. Check `/props` or `cparams` of the running server; if needed emulate F16 KV or
  compare with CPU-only llama.cpp build.
- **Fused op variants**: `cparams.fused_dsv4_hc_pre/post`, `fused_top_k_mask`, `fused_conv_2d_dw`,
  `rs_replay` (state replay with pending tokens) change graph structure, assumed mathematically
  equivalent. Not numerically verified here.
- **`ggml_top_k` tie behavior** (`std::partial_sort`) and `ggml_argsort_top_k` for MoE: exact ties
  (identical scores) pick an implementation-defined subset; unlikely with float scores but possible
  for all-masked/zero rows.
- **Accumulation order / precision in matmuls**: llama.cpp uses quantized dot-products with F32 (and
  sometimes BF16/amax policies) accumulators; bitwise parity is not expected. The reference scalar
  engine should use F32 (double for RMS reductions) and be validated on greedy tokens, not logits
  bit-equality.
- **Pooled key re-pooling on sequence edits** (seq_rm/seq_cp): v1 is append-only, no edits; the
  masked/padded pool handling (`n_pool` padded to kpool_pad, dummy cells, dead picks mapped to dump
  rows) only affects dead slots.
- **Chunked prefill / multi-token ubatch**: per-token formulas should be equivalent; v1 does one
  token at a time. The ubatch path also computes pools for pools completed at end of ubatch and masks
  earlier tokens; sequential processing computes each pool at its completion, same result.
- **`hc_*_down_inject` row order** assumed [down 256 | inject 4] from the merged-tensor convention
  (create_merged + view offsets, qwen4exp.cpp:425-433). It is also what the tensor name implies; not
  independently verified against the converter. Parity test on layer 0 output will confirm.
- **PLE `ple_norm_*` gamma folded or not**: hc norms are documented as 1+w folded; PLE grouped norms
  carry no such comment. We assume the stored tensors are direct gamma (standard multiply). If parity
  fails only on PLE layer output, inspect gamma statistics / converter.
- **`ggml_soft_max_ext` scale** applied as `softmax(scale*x + mask)` (non-flash path) vs flash kernel
  `s = dot*scale + mask`: equivalent; softmax exp implementation may use exp2 approximations (table
  based) in SIMD paths.
- **`build_attn_qsa` sel_rows path** (flash attention per-group cell lists) only changes graph shape,
  not the selected set; the mask path is the semantic reference.

## Exact source line references consulted

`$LLAMA_DIR` (commit de66854b3):
- `src/models/qwen4exp.cpp`: hparams load 27-189; tensor load 191-353; get_memory_layers 355-376;
  build_hc_mix 402-472; build_hc_combine 474-502; graph (loop) 504-639; build_qkvz 736-766;
  build_norm_gated 768-778; kpool input 812-845, 912-954, 957-977; qsa_top_k_rows 990-1021;
  build_qsa_sel 1027-1080; build_qsa_sel_no_mem 1083-1116; build_qsa_mask 1119-1236;
  build_attn_qsa 1239-1322; build_layer_attn 1324-1413; build_layer_attn_linear 1415-1556;
  build_layer_ffn 1558-1612; PLE hash set_input 1642-1725; build_conv_state_at 1729-1766;
  build_inp_ple 1768-1789; build_ple 1791-1876.
- `src/models/models.h`: build_gdn_l2_norm 14-20.
- `src/models/delta-net-base.cpp`: build_delta_net 8-51; build_conv_state 53-81;
  build_recurrent_attn 292-324.
- `src/llama-model.cpp`: defaults/GGUF generic reads 1690-1810 (rope_pattern, rope sections,
  n_rot_full 1787-1810, rope_freq_scale_train 1760-1766); get_rope_params 3016-3031;
  get_rope_params_indexer 3034-3046; get_rope_freq_base 3076-3079; llama_model_rope_type 3426-3654
  (Qwen4exp 3639); create_tensor_gate_up_exps 3848-3870; PRISM hadamard loading 2229-2390.
- `src/llama-hparams.cpp`: n_rot 110-116; n_embd_r 212-250; n_embd_s 255-285; is_ple/ple_conv_state
  258-303; n_pos_per_embd 313-317; has_rope 361-374.
- `src/llama-graph.cpp`: pos input 235-300; build_rope_impl 1870-1887; build_rope 1889-1891;
  build_rope_indexer 1893-1900; build_norm 2046-2075; build_qkv 2082-2216; build_ffn 2218-2392;
  build_moe_ffn 2436-2850 (softmax 2483-2488; top-k 2520-2560; renorm 2581-2602; w_scale 2604-2607;
  expert build 2650-2740; weighted sum 2791-2846); build_attn_mha 3354-3535.
- `src/llama-context.cpp`: cparams rope setup 236-237, 305-325; 178-215.
- `src/llama-batch.cpp`: pos expansion 240-260.
- `src/llama-memory-hybrid-idx.cpp`: set_input_kpool 826-1070 (pool build 700-810, mask/tail 1004-1070,
  pool_src/pos 967-977).
- `src/llama-kv-cache.cpp`: cell ext.x/ext.y 1328-1329; 2856-2857.
- `ggml/include/ggml.h`: rope type constants 75-85 (IMROPE 40).
- `ggml/src/ggml.c`: ggml_swiglu_split 3126-3131; ggml_mul_mat_ext 3449-3484; ggml_rope_multi 4428-4479;
  ggml_rope_ext 4481-4555; ggml_top_k 5520-5531; ggml_gated_delta_net_ext 6655-6667;
  ggml_lightning_indexer 6683-6718.
- `ggml/src/ggml-cpu/ops.cpp`: top_k 8872-8915; flash_attn_ext head mapping 8989-9055; rms_norm 4256-4320;
  rope cache init 6340-6460; rope flt 6480-6670; ssm_conv 10074-10145; gated_delta_net 11298-11560
  (scale 11381, head map 11387-11388, transposed state 11475); lightning_indexer 12948-13040;
  swiglu 3400-3450.
- `ggml/src/ggml-cpu/ggml-cpu.c`: mul_mat GQA mapping 1226, 1265.
- `ggml/src/ggml-cpu/vec.h`: sgn 929; swiglu_f16 1628; `vec.cpp` swiglu_f32 536.
- `ggml/src/ggml-impl.h`: softplus 133-135.
- `gguf-py` + `docs/tensor-manifest.md` for metadata, tensor names/shapes/types,
  and sampled tensor values (ssm_a, ssm_dt.bias, hc_*_norm, ple_conv1d, ssm_norm).
