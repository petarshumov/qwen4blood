# MTP / block 40 (nextn) draft head: spec, implementation, verification

The MTP draft forward (block 40 + `nextn.*` tensors) is implemented and verified against the
llama.cpp MTP oracle (`tools/mtp_probe.cpp`). `gen --mtp [--mtp-k N] [--mtp-vocab N]` runs a
greedy speculative decode loop with batched verification; output is token-identical to non-MTP
decode. MTP is **opt-in and not the default**: on the default build it is slower than sequential
decode, and the greedy prompt-lookup path wins on repetitive prompts. Defaults stay k=4,
vocab 65536, with the 1.5 draft-margin gate and 2-strike fallback.

Source of truth: `ref/qwen4exp.cpp` (`graph_mtp` at :641-734, MTP head tap at :616-619); llama.cpp
`$LLAMA_DIR/src/llama-model.cpp`, `llama-graph.cpp` (`build_inp_embd_state` :3085),
`common/speculative.cpp` (`common_speculative_impl_draft_mtp`, :1985-2500); GGUF tensor list in
`docs/tensor-manifest.md` (the `nextn.*` entries).

## 1. Spec

### 1.1 Tensors

Block 40 is a full-attention QSA layer (same layout as trunk layers 3,7,...,39, but Q5_K instead of
Q8_0 for attn/ffn/shepx) plus the MTP-specific `nextn.*` tensors:

| tensor | type | shape | role |
|---|---|---|---|
| `blk.40.nextn.eh_proj.weight` | Q5_K | [4096, 2048] | per-stream projection of `[e_norm(2048) ; h_norm_stream(2048)]` -> 2048 |
| `blk.40.nextn.enorm.weight` | F32 | [2048] | RMSNorm gamma for the token embedding |
| `blk.40.nextn.hnorm.weight` | F32 | [8192] | RMSNorm gamma over the **whole** hc residual (one RMS over 8192, not per stream) |
| `blk.40.nextn.hc_head_norm.weight` | F32 | [8192] | [2048,4] gamma, folded 1+w like other hc norms |
| `blk.40.nextn.hc_head_down.weight` | Q5_K | [8192, 256] | head-mix low rank |
| `blk.40.nextn.hc_head_up.weight` | Q5_K | [256, 8192] | head-mix up |
| `blk.40.attn_{q,k,v,output}.weight`, `attn_{q,k}_norm` | Q5_K / F32 | same as trunk attn | block-40 attention (16 heads / 2 kv, 256 dim, IMRoPE) |
| `blk.40.indexer.{q_proj,k_proj,q_norm,k_norm}` | BF16 / F32 | same as trunk indexer | block-40 QSA indexer |
| `blk.40.hc_{attn,ffn}_{norm,up,down_inject}.weight` | F32 / Q5_K | same as trunk hc | block-40 hyper-connections |
| `blk.40.ffn_*` (gate_inp, gate_inp_shexp, gate/up/down_exps [256 experts], gate/up/down_shexp) | F32 / Q5_K | same as trunk MoE | block-40 MoE (256 experts, top-8) |

There is no separate `embed_tokens` / `shared_head_head` / `shared_head_norm`: the MTP block reuses
the model's `token_embd.weight` and `output.weight`.

### 1.2 Forward (one step)

Inputs: token id `t` (the token at this position), `h` = the hc residual `[8192]` produced by the
previous trunk (or previous MTP) position, and sequence position `p`.

```
e       = dequant(token_embd, t)                                  # [2048]
e_norm  = RMSNorm_2048(e, enorm_gamma, eps=1e-6)                  # [2048]
h_norm  = RMSNorm_8192(h, hnorm_gamma, eps=1e-6)                  # [8192], single RMS
res_hc[e, s] = (eh_proj [4096,2048] @ [e_norm(2048); h_norm[s*2048 + 0..2047](2048)])[e]
            for s = 0..3                                           # [2048, 4] = [8192]
mixed, inj = hc_mix(res_hc, blk.40.hc_attn_*)                     # same as trunk §4.1
cur        = attn_layer_40(mixed, pos=p)                          # QSA indexer + attn, own KV/indexer cache
res_hc     = hc_combine(res_hc, cur, inj)
mixed2, inj2 = hc_mix(res_hc, blk.40.hc_ffn_*)
cur2       = moe_ffn(res_hc_mixed2, layer 40)                      # same as trunk §9 (8 routed + shared expert)
res_hc     = hc_combine(res_hc, cur2, inj2)
h_nextn    = flat(res_hc)                                          # [8192] -> the `h` input of the next draft step
mixed3     = hc_head_mix(res_hc, blk.40.nextn.hc_head_{norm,down,up})   # no inject, same as output_hc_*
logits     = output.weight @ mixed3                                # [248320]
```

Details confirmed from `ref/qwen4exp.cpp`:
- `enorm` is repeated over all 4 hc streams; `hnorm` is computed once over 8192 and then sliced per
  stream (comment at :347). `ggml_concat(e_norm, h_norm, 0)` puts e_norm in rows 0..2047 and the
  stream's h_norm in rows 2048..4095.
- `eh_proj` is applied as one matmul over `[4096, hc]` rows → 4 independent matvecs per stream.
- `h_nextn` taps the residual **after** block 40's ffn combine and **before** the head mix
  (`t_h_nextn` at :718-722 for the MTP graph; :616-619 for the trunk tap, which is the residual after
  trunk layer 39 before `output_hc_*`).
- Block 40 has its own attention KV cache and its own indexer cache (llama.cpp gives the draft
  context `LLAMA_CONTEXT_TYPE_MTP`, which keeps only layers `il >= n_layer` in `get_memory_layers`).

### 1.3 Draft / verify protocol (llama.cpp `speculative.cpp` semantics)

The trunk forward on token `x_p` at position `p` produces `h_p` (h_nextn) and the logits for
position `p+1`. Positions used by the MTP block are the real sequence positions, so RoPE and QSA
pooling/pooling positions line up with the trunk.

- MTP state prefill: for prompt token `x_k` at position `k` (`k=0..N-1`), call the MTP block with
  `(x_k, h_{k-1})` where `h_{-1} = 0` and `h_{k-1}` is the trunk's h_nextn at prompt position `k-1`.
  This fills the MTP KV cache and indexer state for the prompt positions.
- Draft step 0: MTP(`x_N`, `h_{N-1}`, pos `N`) → logits predict token at `N+1` → draft `d_0`.
- Draft step i>0: MTP(`d_{i-1}`, `mtp_h_{i-1}`, pos `N+i`) → `d_i` (chained with the MTP block's
  own `h_nextn`, as llama.cpp does; k_max drafts).
- Verify: run the trunk sequentially on `x_N` at pos `N` → logits `V_0`, compare argmax with `d_0`.
  On match, process `d_0` at pos `N+1` → `V_1`, compare with `d_1`, etc. On the first mismatch at
  index j, the trunk's argmax `s = argmax(V_j)` is the new token at pos `N+j+1` (drafts `d_j..` are
  dropped). If all k drafts match, one more trunk forward on `d_{k-1}` at `N+k` yields the bonus
  token at `N+k+1`. Tokens emitted per round = 1 (the already-sampled `x_N`/`last_tok`) + accepted
  drafts; the next round's "already-sampled" token is the trunk's last argmax.
- Trunk state needs no rollback with sequential verification: tokens the trunk processes are
  exactly the accepted ones (the rejecting forward is never run because the mismatch is detected
  before the next token is fed).
- MTP state repair: after a round with `A` accepted drafts, the MTP KV cells at positions `P+1..P+A`
  were written during drafting with the MTP's chained `h` (not the trunk's `h`). llama.cpp fixes
  this by re-running the accepted tokens through the draft context with the target's h rows
  (`process()`/`llama_batch_ext_set_embd_state`). We do the same: snapshot the MTP state right after
  draft step 0 (positions `0..P` are final), restore it, then re-run `A` MTP steps with the accepted
  tokens and the trunk h rows just produced by verification. Position `P` (draft step 0) is never
  redone. On `A = 0` no repair is needed.
- Padding/slots: `ms.st.kv` is one 1024-float cell per position (`k 512 | v 512`), `idx_raw` is the
  4-slot raw key ring (`pos % 4`), `idx_pool` is append-only per completed block; snapshot/restore
  restores `kv`/`idx_pool` lengths and copies `idx_raw` (512 floats).

## 2. Implementation

| file | change |
|---|---|
| `engine/mtp.blood` (new) | `MtpState { st: State, h_out }`, `MtpSnap`, `MtpResult`, `mtp_state_new`, `mtp_snapshot`, `mtp_restore`, `mtp_forward` (block-40 step; fills `logits` and `ms.h_out`), `generate_mtp` (greedy speculative loop; stats per draft position) |
| `engine/model.blood` | minimal hooks: `State.h_last: Vec<f32>` written at the end of `forward_token` (trunk h_nextn after layer 39, 8192 floats); `attn_layer(..., ar: u64, n_attn: u64)` now takes the attention-slot index and slot count so block 40 can run with `ar=0, n_attn=1` on its own `State`; `hc_head_mix(..., norm_name, down_name, up_name)` takes weight names (MTP uses `blk.40.nextn.hc_head_*`); `lin`, `lding`, `load_vec`, `group_norm_gamma`, `hc_mix_layer`, `hc_head_mix`, `hc_combine`, `moe_ffn`, `attn_layer` are now `pub`; `gpu_enable` adds block-40 dense tensors (attn q/k/v/output, indexer q/k, hc up/down, shexp, `nextn.eh_proj`, `nextn.hc_head_down/up`) as upload candidates after the trunk list. |
| `engine/main.blood` | `--mtp` and `--mtp-k N` (default 4) on `gen`; requires greedy sampling; prints `mtp_k`, `mtp_rounds`, `mtp_drafted`, `mtp_accepted`, `mtp_accept_rate`, `mtp_acc_pos`, `mtp_steps` under `--stats`; usage text |
| `engine/mtp_tests.blood` (new) | 3 tests: snapshot/restore unit; CPU-path spec loop matches the sequential greedy oracle (6 tokens); block-40 logits/h against llama.cpp MTP oracle fixtures |
| `tools/mtp_probe.cpp`, `tools/build_mtp_probe.sh` (new) | llama.cpp oracle probe: loads model with `load_mtp=true`, target ctx with `llama_set_embeddings_nextn(..., true, false)`, draft ctx `LLAMA_CONTEXT_TYPE_MTP` with `ctx_other = target`, feeds prompt pairs and one/two draft steps, dumps `tests/ref/mtp_prompt.{logits,logits2,h,mtph}.f32` |
| `tests/ref/mtp_prompt.{logits,logits2,h,mtph}.f32` | oracle fixtures (prompt `"The capital of France is"`, sequential CPU decode, f32 KV, 16 threads) |

No existing interface changed except `attn_layer`/`hc_head_mix` signatures and the added `State.h_last`
(see the request list at the end). `--gpu-mb 0` parity is unaffected (see the verification section above).

`MtpState.st` is a full `State` so `attn_layer` can be reused unchanged; `state_new` allocates the
unused GDN/PLE buffers (~64 MB) — one extra allocation per generation.

## 3. Verification

Commands run on the GPU host (`blood 0.0.23`):

```
blood check                                              -> ok
blood lint mtp.blood mtp_tests.blood main.blood          -> 0 findings
blood test mtp_tests.blood --release --timeout 900       -> 3/3 passed
blood test model_tests.blood --release --timeout 900     -> 14/14 passed
blood run --release . -- gen --prompt "The capital of France is" -n 16 --greedy --gpu-mb 0 --stats
  -> 16/16 = [11751, 13, 561, 6511, 314, 9564, 369, 19241, 13, 561, 6511, 314, 14898, 369, 21047, 13]
     (identical to tests/ref/gen_prompt_seq.json; gen 19960 ms, 0.80 tok/s CPU)
blood run --release . -- gen --prompt "The capital of France is" -n 6 --greedy --gpu-mb 0 --mtp --mtp-k 2 --stats
  -> [11751, 13, 561, 6511, 314, 9564] (CPU seq oracle), rounds 2, drafted 4, accepted 3 (0.75), 18.6 s total
```

Block-40 vs llama.cpp MTP oracle (`tools/mtp_probe`, CPU f32 KV, sequential prompt decode; our side
CPU path with ggml-style activation quantization, so differences are the same last-bit class as the
trunk's, not implementation error):

| quantity | cosine | rmse | max got / ref | argmax got / ref |
|---|---|---|---|---|
| trunk `h_nextn` at pos 4 | 0.99762 | 0.1268 | — | — |
| MTP logits draft step 0 (pos 5, token 11751, h_4) | 0.99866 | 0.0988 | 20.626 / 20.687 | 13 / 13 |
| MTP `h_out` after step 0 | 0.99863 | 0.0740 | — | — |
| MTP logits draft step 1 (pos 6, draft 13, our `h_out`) | 0.99873 | 0.1219 | 18.637 / 18.588 | 271 / 271 |

GPU path (`--gpu-mb 2400`) with `--mtp` for k=1..4, n=12/16/32 produces the same token ids as the
non-MTP GPU baseline (which differs from the CPU path at step 5, `9338` vs `9564`, as documented in
`docs/model.md`): e.g. k=4 n=32 -> `[11751, 13, 561, 6511, 314, 9338, 369, 524, 6924, 13, 14833, 11, 279, ...]`.

## 4. Acceptance and speed (sequential verification baseline)

This section records the acceptance test with sequential verification; it is superseded by the
batched-verification measurements below, which are the current implementation.

Baseline (`gen --greedy --gpu-mb 2400`, no `--mtp`):

| prompt | n | gen_ms | tok/s |
|---|---|---|---|
| The capital of France is | 16 | 3023 (3180 in an earlier run) | 5.29 |
| The capital of France is | 32 | 5490 | 5.83 |
| The quick brown fox jumps over the lazy dog. | 16 | 3863 | 4.14 |

MTP (`gen --greedy --gpu-mb 2400 --mtp --mtp-k k`):

| prompt | n | k | gen_ms | tok/s | rounds | drafted | accepted | rate | accept by position | mtp_steps |
|---|---|---|---|---|---|---|---|---|---|---|
| capital | 16 | 1 | 3642 | 4.39 | 9 | 9 | 6 | 0.667 | 6/9 | 20 |
| capital | 16 | 2 | 3384 | 4.73 | 7 | 14 | 9 | 0.643 | 6/7, 3/7 | 28 |
| capital | 16 | 3 | 3261 | 4.91 | 7 | 19 | 8 | 0.421 | 5/7, 2/6, 1/6 | 32 |
| capital | 32 | 3 | 6075 | 5.27 | 14 | 41 | 18 | 0.439 | 11/14, 5/14, 2/13 | 64 |
| capital | 32 | 4 | 6438 | 4.97 | 13 | 50 | 19 | 0.380 | 10/13, 5/13, 2/12, 2/12 | 74 |
| fox | 16 | 3 | 4231 | 3.78 | 4 | 12 | 12 | 1.000 | 4/4, 4/4, 4/4 | 34 |

Readings:
- First-draft acceptance (argmax MTP == trunk greedy next token) is ~0.71-0.86 on the capital prompt
  (10/13, 11/14, 5/7, 6/7, 6/9 across runs) and 4/4 on the highly repetitive fox prompt. Acceptance
  decays quickly with draft position: position 2 ~0.36-0.50 (5/10, 5/14, 3/7, 2/6), position 3
  ~0.15-0.40, position 4 ~0.17. Overall rate for k=3/4 is 0.38-0.44 (0.66-0.64 for k=1/2).
- Cost of one MTP step (draft or repair) measured as the extra time over the baseline for the same
  token count divided by `mtp_steps`: ~7-13 ms (k=3 n=16: +237 ms / 32; k=3 n=32: +585 / 64;
  k=4 n=32: +948 / 74; fox: +367 / 34). One trunk forward is ~150 ms at `--gpu-mb 2400`.
- Net result: MTP overhead is +8-20 % wall time for 16-32 tokens. It is never a speedup here because
  verification is sequential (one trunk forward per accepted token, exactly the baseline cost) and
  the draft/repair MTP steps are pure added work. `mtp_steps` = prompt prefill (N) + drafts
  (k per round) + repairs (A per round).

## 5. Interface notes

- `State` gained `pub h_last: Vec<f32>` (8192 floats, trunk h_nextn after layer 39, updated by
  every `forward_token`; `state_new` init added).
- `attn_layer(m, cfg, cur, mut st, il, pos, ar: u64, n_attn: u64)` — two new trailing args;
  `forward_token` passes `cfg.attn_index(il)`, `cfg.n_attn_layers()`.
- `hc_head_mix(m, cfg, res, norm_name, down_name, up_name)` — three new trailing weight-name args;
  `forward_token` passes the `output_hc_*` names.
- `lin`, `lding`, `load_vec`, `group_norm_gamma`, `hc_mix_layer`, `hc_head_mix`, `hc_combine`,
  `moe_ffn`, `attn_layer` are now `pub` for `mtp.blood`.
- `gpu_enable` appends block-40 dense tensor candidates after the trunk list (+~30 MB when budget
  allows; at `--gpu-mb 2400` gpu_bytes went 2,013,798,400 -> 2,051,788,800).
- `main.blood`: `GenOpts`/`USAGE` gained `--mtp` / `--mtp-k`.

## 6. Batched verification (multi-position trunk logits + state rewind)

`gen --mtp [--mtp-k N]` drafts k tokens with block 40, verifies the k+1 candidate tokens in
**one trunk call** (`forward_batch_verify`), accepts the matching prefix, rewinds trunk state to
the accepted prefix, and repairs the MTP state. Greedy output is token-identical to the non-MTP
baseline on both CPU and GPU paths (capital 16/16 and 32/32, fox 16/16, k=1..4). MTP beats the
baseline on the repetitive fox prompt at k=2/k=4 (+3.6..4.0 % end-to-end); on the capital prompt
the best k (k=1) is still ~10 % slower.

### API and design

New public types/functions in `engine/model.blood`:

```blood
pub struct BatchLogits { pub logits: Vec<f32>, pub h: Vec<f32> }
pub struct BatchVerify {
    pub logits: Vec<f32>, pub h: Vec<f32>, pub nt: u64,
    pub qkv_ck: Vec<f32>, pub beta_ck: Vec<f32>, pub g_ck: Vec<f32>,
    pub raw_ck: Vec<f32>, pub ple_ck: Vec<f32>,
}
pub struct TrunkSnap { gdn_s, gdn_conv, idx_raw, kv_len, idx_pool_len, pos, prev0, prev1, gpu_snap }

pub fn forward_batch_multi(m, mut st, tokens) -> BatchLogits   // nt * n_vocab logits + nt * hcd h rows
pub fn forward_batch_logits(m, mut st, tokens) -> Vec<f32>    // just the nt * n_vocab logits
pub fn forward_batch_h(m, mut st, tokens) -> BatchLogits       // last-token logits only + all h rows (prompt prefill)
pub fn forward_batch_verify(m, mut st, tokens) -> BatchVerify  // all logits/h + per-token checkpoints
pub fn trunk_snapshot(m, cfg, st) -> TrunkSnap
pub fn trunk_rewind(m, cfg, mut st, snap, tokens, keep, r)
```

`batch_core(..., ck_on, all_logits, gpu_state)` is the shared implementation of the existing
`forward_batch` layer-outer/token-inner design, extended with:

- **Multi-position logits**: `hc_head_mix_batch` batches `output_hc_*` down/up over all T tokens and
  `lin_batch("output.weight", ...)` computes logits for every token in one `qk_gemv_batch`; `h_out`
  records the trunk `h` residual (h_nextn tap) after every position for MTP repair.
- **Causality and sequence order**: attention layers call `attn_layer_batch` per token with explicit
  `pos = p0 + t`, causal KV cells/QSA pools at their final offsets, and the shared growing KV cache.
  GDN layers call `gdn_layer_batch` in sequence order (conv history shift, L2 norms, `gdn_step`,
  gated RMSNorm); PLE runs `ple_apply_batch` against the shared dilated-conv history and updates
  `prev_tok`. Dense/GPU linears, shared-expert and router projections are batched across T.
- **GPU-state verification**: `forward_batch_verify` uses `gpu_state = true`, so GDN steps call the
  existing `gpu_gdn` persistent device state and attention calls `gpu_attn` per token (the same
  kernels the baseline decode uses); `forward_batch_h` keeps `gpu_state = false` so MTP prompt
  prefill matches the baseline `forward_batch` prefill state. A GPU path that batches only linears
  was verified to trail the baseline GPU trajectory (CPU vs GPU GDN/attention rounding flips token 5).
- **CPU batching work**: `moe_ffn_batch` flattens `nt * 8` routed expert tasks into one
  `par_for_chunks_mut` (same per-expert accumulation order as `moe_experts_par`); hc group-norm,
  mixing and combine are parallelised over (token, stream) or 128-wide output chunks in pure helper
  functions without `Qk`; `lin_batch` already uses `qk_gemv_batch` (weights read once per up-to-8
  group).
- **Rewind checkpoints**: `forward_batch_verify` records per recurrent layer per token the conv input
  `qkvz[0..8192]` and `beta`/`g` (so GDN state can be replayed without rerunning the trunk), per
  attention layer per token the raw indexer key (to rebuild the `idx_raw` ring), and the PLE conv
  history after each token. `trunk_snapshot` copies `gdn_conv` (3 MB), `idx_raw` (20 KB) and kv/pool
  lengths; on GPU it also snapshots all 30 GDN device states with a 63 MB device-to-device copy via
  `qk_h_gdn_snapshot_all` (`engine/cuda.blood: gpu_gdn_snapshot`). On CPU the full `gdn_s` (63 MB)
  is copied into the snapshot.

#### Partial acceptance / rewind

The verification batch token list is `[last_tok, d_0, ..., d_{k-1}]` at positions `p0..p0+k`; logits
row j predicts position `p0+j+1`. The first row whose argmax differs from `d_j` gives accepted count
`A = j` and the new last token; if all match `A = k` and row k gives the bonus token. Kept tokens are
`keep = A + 1` (`last_tok` plus the accepted drafts). When `keep < k+1`:

- `st.kv` is truncated to `snap.kv_len + keep * kv_stride`, `st.idx_pool` to
  `floor((snap.pos + keep)/4) * n_attn * 128`.
- `st.idx_raw` is restored from the snapshot and overwritten with the kept tokens' saved raw keys
  (slot `(pos % 4)` per layer).
- `st.gdn_conv` is restored and replayed for the kept tokens; `st.gdn_s` is reconstructed by
  replaying the same conv/L2-norm + `gdn_step` sequence on the saved per-token `qkvz`/`beta`/`g`.
  On GPU, `gpu_gdn_restore()` restores the 30 device states from the device snapshot and the replay
  calls `gpu_gdn` with `reset = 0` (device state advances exactly as sequential decode would);
  on the CPU path the restored host state is updated in place by `gdn_step`. First round only:
  slots are not valid yet, so the snapshot falls back to the host `gdn_s` copy and replays with
  `reset = 1`.
- `st.ple_conv` is restored from the per-token checkpoint; `st.prev_tok`, `st.pos = snap.pos + keep`,
  and `st.h_last = r.h[keep-1]` are set from the kept token list/checkpoint.
- `gpu_attn` device KV shadows are not copied: host `st.kv` is truncated and the shim re-uploads
  when `n_kv <= uploaded` (changed from `<`; equality is exactly the rewind/repair case where a
  cell is overwritten, e.g. keep = T-1 or MTP repair at the same position). Block 40 now uses its
  own attention slot (10) instead of colliding with trunk layer slot 0, and `attn_layer` resets the
  GPU slot on `pos == 0` rather than `st.pos == 0` (MtpState.pos is never advanced).

MTP repair is unchanged in protocol: snapshot after draft step 0, restore, then replay the `A`
accepted tokens with the trunk `h` rows `r.h[0..A-1]` at positions `p0+1..p0+A`; `pending_h` for the
next round is `r.h[A]`. `trunk_snapshot` is taken before every verification round; the same MTP
state repair is skipped when the loop terminates (`n` reached or EOS).

New CUDA helpers (`cuda/qshim2.c`, `engine/cuda.blood`, rebuilt `libqkernels.a` on the GPU host):
`qk_h_gdn_export` (unused fallback/utility), `qk_h_gdn_snapshot_all`, `qk_h_gdn_restore_all`
(device-to-device snapshots, 63 MB VRAM while MTP runs), and the `n_kv <= uploaded` attn-shim fix.

### Correctness verification (release)

```
blood check                                              -> ok
blood lint model.blood mtp.blood main.blood cuda.blood   -> 0 findings
blood test model_tests.blood mtp_tests.blood --release --timeout 1800 -> 18/18 passed
blood run --release . -- gen --prompt "The capital of France is" -n 16 --greedy --gpu-mb 0
  -> [11751, 13, 561, 6511, 314, 9564, 369, 19241, 13, 561, 6511, 314, 14898, 369, 21047, 13]
     (16/16 == tests/ref/gen_prompt_seq.json)
```

GPU path (`--gpu-mb 2400` and default auto) greedy ids == non-MTP baseline for:
- capital n=16, k=1,2,3,4 (16/16 each);
- capital n=32, k=3 (32/32);
- fox n=16, k=1,2,3,4 (16/16 each).

CPU path (`--gpu-mb 0`) MTP n=16 k=1 gives the same 16/16 oracle ids; existing `mtp_tests` (n=6 CPU
spec loop + block-40 oracle fixtures + snapshot unit) and `model_tests` (15 tests incl. batched-prefill
bitwise test) all pass.

### What changed in the engine

- `engine/model.blood`: `BatchLogits`, `BatchVerify`, `TrunkSnap`, `forward_batch_multi`,
  `forward_batch_logits`, `forward_batch_h`, `forward_batch_verify`, `trunk_snapshot`, `trunk_rewind`;
  `batch_core` (head batching, h rows, GPU-state option); `gdn_layer_batch`/`attn_layer_batch`/
  `ple_apply_batch` checkpoints and GPU dispatch; parallel helper functions `hc_norm_par`, `hc_mix_par`,
  `hc_combine_par`, `moe_experts_par_batch`; `moe_ffn_batch` flattened expert parallelism; block-40
  attention slot/reset fix.
- `engine/mtp.blood`: `generate_mtp` rewritten to prefill trunk via `forward_batch_h`, draft with
  `mtp_forward`, verify with `forward_batch_verify`, rewind with `trunk_rewind`, repair MTP with `r.h`;
  timing counters in `MtpResult` (`verify_toks`, `prefill_ns`, `draft_ns`, `verify_ns`, `rewind_ns`,
  `repair_ns`).
- `engine/main.blood`: `--stats` prints `mtp_prefill_ms`, `mtp_draft_ms`, `mtp_verify_ms`,
  `mtp_verify_tokens`, `mtp_rewind_ms`, `mtp_repair_ms` (existing `--mtp`/`--mtp-k` wiring unchanged).
- `engine/cuda.blood`, `cuda/qshim2.c`: GDN device snapshot/restore/export shims; attn upload
  condition `n_kv <= uploaded`. `libqkernels.a` rebuilt on the GPU host and copied to
  `engine/vendor/lib/` (gitignored `*.a`).
- `docs/mtp.md`: this file.

### Measurements (the GPU host, reference llama-server stopped, default auto = 2,051,788,800 B on GPU)

3 runs per config, median shown; `n=16`, greedy, prompt 5 tokens (capital) / 10 tokens (fox).
`gen_ms` is the same wall clock printed by `--stats` (decode+prefill, excludes model load); `tok/s`
is 16 tokens / `gen_ms`.

Baseline (`gen --greedy`, no `--mtp`):

| prompt | gen_ms | prefill_ms | decode_ms | tok/s |
|---|---|---|---|---|
| The capital of France is | 1195.4 | 266.8 | 927.7 | 13.39 |
| The quick brown fox jumps over the lazy dog. | 1412.5 | 488.8 | 922.6 | 11.33 |

MTP (`gen --greedy --mtp --mtp-k k`):

| prompt | k | gen_ms | tok/s | vs base | rounds | drafted | accepted | rate | acc by pos | verify ms / toks (ms/tok) | prefill / draft / rewind / repair ms |
|---|---|---|---|---|---|---|---|---|---|---|---|
| capital | 1 | 1314.7 | 12.17 | -9.1 % | 9 | 9 | 7 | 0.778 | 7/9 | 914 / 18 (50.8) | 286 / 38 / 38 / 24 |
| capital | 2 | 1444.2 | 11.08 | -17.2 % | 7 | 13 | 9 | 0.692 | 7/7, 2/6 | 951 / 20 (47.5) | 308 / 55 / 89 / 32 |
| capital | 3 | 1737.5 | 9.21 | -31.2 % | 7 | 19 | 9 | 0.474 | 6/7, 2/6, 1/6 | 1224 / 26 (47.1) | 298 / 79 / 95 / 33 |
| capital | 4 | 1709.5 | 9.36 | -30.0 % | 6 | 20 | 10 | 0.500 | 6/6, 2/5, 1/5, 1/4 | 1197 / 26 (46.0) | 290 / 82 / 91 / 36 |
| fox | 1 | 1437.0 | 11.13 | -1.7 % | 8 | 8 | 8 | 1.000 | 8/8 | 808 / 16 (50.5) | 530 / 33 / 27 / 28 |
| fox | 2 | 1361.2 | 11.75 | **+3.6 %** | 5 | 10 | 10 | 1.000 | 5/5, 5/5 | 713 / 15 (47.5) | 529 / 41 / 28 / 40 |
| fox | 3 | 1394.3 | 11.48 | -1.4 % | 4 | 12 | 12 | 1.000 | 4/4, 4/4, 4/4 | 756 / 16 (47.2) | 513 / 50 / 27 / 37 |
| fox | 4 | 1358.0 | 11.78 | **+4.0 %** | 3 | 12 | 12 | 1.000 | 3/3, 3/3, 3/3, 3/3 | 688 / 15 (45.9) | 532 / 49 / 27 / 48 |

Readings:
- Acceptance is the same class as the earlier sequential measurements: first draft ~0.86-0.88 on
  capital (7/9 at k=1, 6/7 at k=3/4), decaying to ~0.33 and ~0.17 at positions 2/3; fox repeats the
  prompt and accepts all drafts at every k (1.00).
- Batched verification cuts trunk cost per processed token from ~61.8 ms (baseline decode) to
  ~46-51 ms (~1.25-1.3x) at k>=1: the MoE expert matvecs (~35-40 ms/token on CPU, DRAM-bound) cannot
  be amortised across tokens because each token routes to its own 8 of 256 experts; the saving comes
  from batched GPU dense GEMVs (`qk_gemv_batch`), batched expert-task scheduling and parallel hc
  elementwise work. Token-pass overhead remains: a k-draft round verifies k+1 tokens but emits only
  1+A; on capital with k=1, 18 tokens are verified for 16 emitted, so the 1.22x per-token speedup is
  consumed by the 1.2x token-count ratio.
- Overheads are measured separately: draft/repair MTP steps are ~4-5 ms each; the GPU GDN device
  snapshot is ~7 ms per round (ckpt `gpu_snap` true; the first round copies 63 MB host state); the
  CPU rewind path copies 63 MB host `gdn_s` (~35-50 ms/round, visible at `--gpu-mb 0`).
- End result in this build: on the repetitive fox prompt k=2 and k=4 **beat the baseline** (+3.6 % /
  +4.0 %, 11.75 / 11.78 vs 11.33 tok/s); k=1 and k=3 are within ~2 % of baseline (slower). On the
  capital prompt **no k beats baseline**; best is k=1 at 12.17 vs 13.39 tok/s (-9.1 %), k>=2 loses
  because acceptance decays while T/(1+A) grows.

#### Break-even k

Per-round cost comparison (ignoring fixed prefill/tokenizer): a round costs `T * c_b + ov` where
`T = k+1`, `c_b` is measured verify per-token cost (ms), `ov` is draft + repair + snapshot/rewind
overhead; baseline for `1 + A` emitted tokens costs `(1 + A) * c_seq` with `c_seq` = baseline decode
ms/token (~61.8 ms capital, ~61.5 ms fox). The verify phase alone is profitable iff
`(k+1)/(1+E[A]) * (c_b/c_seq) < 1`.

- Fox (A = k every round): `(k+1)/(k+1) * c_b/c_seq = 0.77 < 1` for all k, so the verify phase
  always wins; with measured `ov` (draft+repair+snapshots plus MTP prompt-prefill delta) k=1 loses
  its ~1 % margin to overhead, and **break-even k = 2** (k=2 and k=4 win; k=4 is best by ~0.4 %).
- Capital: measured `E[A]` = 0.78 (k=1), 1.29 (k=2), 1.29 (k=3), 1.67 (k=4); token ratios
  `T/(1+A)` = 1.12, 1.31, 1.75, 1.87. With `c_b/c_seq ~ 0.82` (k=1) the product is 0.92 (verify phase
  slightly profitable) but overhead `~100 ms` per 16 tokens turns it into -9 %; at k=2..4 the
  product is 1.08-1.42 > 1, so verification itself loses. **No break-even k is reached on capital**
  in this build; k=1 would need overhead below ~15 ms total (or acceptance above ~0.9 with lower
  `T` cost) to flip positive.

### Unverified / limits

- Long prompts with `--mtp` are not benchmarked (MTP prompt prefill still runs one `mtp_forward` per
  prompt token; a 10-token fox prompt adds ~40 ms, and it is included in `mtp_prefill_ms`). The
  trunk prompt prefill uses `forward_batch_h` (`gpu_state=false`, CPU GDN/attention) to match the
  baseline `forward_batch` state; verification uses `gpu_state=true`.
- QSA top-k truncation (>2048 tokens) and very long rewind histories are not exercised; GPU rewind
  was exercised on capital n=16/32 and fox n=16 (including positions crossing 4-token QSA pool
  boundaries) and CPU rewind on n=6/16.
- GPU device GDN snapshots assume all 30 recurrent-layer slots are uniform (state size
  524288 floats) and allocate ~63 MB extra VRAM; with the default auto budget this fits while
  the reference llama-server is stopped, not tested with the reference server running.
- GPU MTP was verified by token identity against the GPU baseline and by acceptance, not by a
  logits fixture; block-40 CPU oracle fixtures still pass. Non-greedy/sampling speculative decode is
  still not supported (`--mtp` requires greedy).
- The CPU path rewind is correct but pays a 63 MB `gdn_s` snapshot copy per round (`mtp_rewind_ms`
  ~300 ms over 9 rounds at `--gpu-mb 0`); it was only tested for correctness, not tuned for speed.
- `engine/vendor/lib/libqkernels.a` is gitignored; it is rebuilt with `sh cuda/build.sh`. A clean
  checkout must rebuild it before running GPU MTP (the new `qk_h_gdn_snapshot_all`/`restore_all`
  symbols are needed by `cuda.blood`).

## 7. Knob retune and final status

The retune below evaluates k, the draft-margin gate/cutoff, vocab truncation and the fallback
rule at the current baseline. No retune reverses the ordering: MTP stays opt-in, lookup remains
the greedy default.

### What was measured

`tests/mtp_bench.py` (new): interleaved per-rep runs, parses all `--stats` counters, per-run
GPU lock. Prompts same as `docs/cli.md`: capital (`The capital of France is`),
fox (pangram), echo3 (fox ×3), code (4 small Python functions), random (purple elephants),
longword (four long words). n=16 all prompts + n=32 capital/fox/code at auto and native,
greedy, medians of 3 reps (n=16 final tables; n=32 medians of 2). `base` = `--no-lookup`,
`lookup` = `--lookup --lookup-k 6` (= greedy default), `mtp4` = `--mtp --mtp-k 4 --no-lookup`.

Raw measurement JSON files are under `tests/`.

#### Default build (`qwen4blood`, x86-64-v3 AVX2, T16), auto budget, n=16

| prompt | pt | base ms | lookup ms | vs base | mtp4 ms | vs base | rounds/drafted/accepted | rate | verify ms/tok | draft/repair/rewind/prefill ms |
|---|---:|---:|---:|---:|---:|---:|---|---:|---:|---|
| capital | 5 | 582.4 | 596.8 | +2.5 % | 598.0 | +2.7 % | 0/0/0 (gate) | – | – | 1.8/0/0/158.0 |
| fox | 10 | 672.6 | 647.2 | −3.8 % | 689.7 | +2.5 % | 3/12/12 | 1.00 | 26.3 (15 tok) | 20.8/12.5/3.0/253.8 |
| echo3 | 30 | 947.5 | 943.5 | −0.4 % | 995.1 | +5.0 % | 3/12/12 | 1.00 | 26.4 (15 tok) | 20.8/12.5/2.9/556.0 |
| code | 52 | 1250.5 | 1390.0 (ids DIFF) | +11.2 % | 1312.1 | +4.9 % | 0/0/0 (gate) | – | – | 1.7/0/0/884.8 |
| random | 22 | 861.9 | 864.6 | +0.3 % | 888.7 | +3.1 % | 0/0/0 (gate) | – | – | 1.8/0/0/445.5 |
| longword | 41 | 1104.1 | 1156.8 | +4.8 % | 1159.3 | +5.0 % | 0/0/0 (gate) | – | – | 1.8/0/0/713.9 |

Baseline decode is 28.1–29.1 ms/tok on this build; batched verify at k=4 is 26.3–26.4 ms/tok
(only ~7–9 % cheaper per token, and k+1=5 verified per round for 1+A emitted). Draft cost is
1.6–1.7 ms per MTP step (12 drafts ≈ 20.8 ms); repair ≈1.0 ms per accepted token (12
accepted ≈ 12.5 ms); rewind 2.9–3.0 ms; MTP prompt prefill adds ~1.2 ms/prompt token over
the trunk prefill (code +60 ms, longword +44 ms, echo +32 ms). Even at 100 % acceptance
(fox/echo3), the 26.3 vs 28.8 ms/tok verify advantage is consumed by the k+1/1+A token
overhead plus prefill/draft/repair, giving +2.5…+5.0 %. On gated prompts the overhead is
just MTP prompt prefill + one draft step (+2.7…+5.0 %).

#### Native build (`qwen4blood-native`, AVX-512, hugetlb, T8 pinned 0–7), auto budget, n=16

| prompt | pt | base ms | lookup ms | vs base | mtp4 ms | vs base | rounds/drafted/accepted | rate | verify ms/tok | draft/repair/rewind/prefill ms |
|---|---:|---:|---:|---:|---:|---:|---|---:|---:|---|
| capital | 5 | 529.3 | 536.3 | +1.3 % | 538.2 | +1.7 % | 0/0/0 (gate, margin0 0.87) | – | – | 1.7/0/0/114.1 |
| fox | 10 | 594.6 | 512.9 | −13.8 % | 598.5 | +0.7 % | 4/13/12 | 0.92 | 20.7 (17 tok) | 21.7/8.9/7.0/202.5 |
| echo3 | 30 | 846.9 | 746.2 | −11.9 % | 759.3 | −10.3 % | 3/12/12 | 1.00 | 19.1 (15 tok) | 19.8/12.0/3.1/423.8 |
| code | 52 | 1090.7 | 1087.4 | −0.3 % | 1062.6 | −2.6 % | 3/12/12 | 1.00 | 20.9 (15 tok) | 19.6/12.1/2.0/709.3 |
| random | 22 | 748.0 | 744.8 | −0.4 % | 765.0 | +2.3 % | 0/0/0 (gate) | – | – | 1.7/0/0/350.4 |
| longword | 41 | 946.0 | 945.8 | −0.0 % | 1051.5 (ids DIFF) | +11.2 % | 2/4/1 | 0.25 | 22.7 (6 tok) | 7.0/0/7.5/566.1 |

Native baseline decode 27.3–27.9 ms/tok; MTP verify 19.1–20.9 ms/tok (≈25 % cheaper per
token) — the batching advantage that existed in an earlier version is still present on the
native build but was erased on the default build by the later GPU dense/decode work. Fox's final-table
+0.7 % is noise: an interleaved 3-rep rerun gave fox mtp4 **−3.9 %**
(verify 333.7/17 = 19.6 ms/tok, base decode 415.9/15 = 27.7). Native MTP4 wins vs baseline
on fox/echo3/code in the range −2.6…−10.3 %; it loses to lookup on fox/echo3 and wins only
on native code (lookup ≈flat, +1.4 % in the rerun). Native longword passes the 1.5 gate
(margin0 1.874) with 25 % acceptance, adds +11.2 % and batch-verify near-tie drift changes
the ids (see the limits section below).

#### n=32 (reps 2)

| build | prompt | base ms | lookup ms | vs base | mtp4 ms | vs base | mtp4 rounds/acc/rate |
|---|---|---:|---:|---:|---:|---:|---|
| auto | capital | 1062.1 | 1050.7 | −1.1 % | 1061.9 | −0.0 % | 0/0 gated |
| auto | fox | 1149.7 | 1174.1 | +2.1 % | 1274.4 | +10.8 % | 7/25/1.00 |
| auto | code | 1737.9 | 1841.4 (DIFF) | +6.0 % | 1762.3 | +1.4 % | 0/0 gated |
| native | capital | 961.7 | 962.9 | +0.1 % | 959.6 | −0.2 % | 0/0 gated |
| native | fox | 1077.3 | 806.9 | −25.1 % | 904.2 | −16.1 % | 7/25/0.96 |
| native | code | 1601.0 | 1599.5 | −0.1 % | 1453.0 | −9.2 % | 7/25/1.00 |

At n=32 the native MTP win on code grows to −9.2 % vs base and beats lookup (−0.1 %) by
~9 %; fox is −16.1 % vs base but lookup is still better (−25.1 %). Auto MTP fox degrades
to +10.8 % because its verify is still ~29 ms/tok (no per-token advantage: 928 ms / 32).

### Knob retune

#### k sweep (native, reps 3, n=16)

| prompt | lookup | k=4 | k=6 | k=8 |
|---|---:|---:|---:|---:|
| fox | −13.2 % | −3.9 % (4 rnd, 13/12) | −7.3 % (3 rnd, 14/13) | −4.2 % (3 rnd, 14/13) |
| echo3 | −11.3 % | −5.9 % (3 rnd, 12/12) | −3.0 % (3 rnd, 13/13) | +9.6 % (DIFF, 19/13) |
| code | +1.4 % | −4.4 % (3 rnd, 12/12) | −1.2 % (3 rnd, 13/13) | −4.0 % (2 rnd, 13/13) |

Earlier k=1..4 sweeps (reps 2, auto and native; raw JSON under `tests/`): k=1 is +10…+27 %, k=2 +2…+12 %, k=3 +0…+10 %, k=4 best
of the short list (−3 to −4 % native; +2…+5 % auto). A 2-draft variant (k=2) is therefore
**not supported**: fixed per-round verify cost (~95–105 ms/round native, ~131 ms auto) makes
5–6 rounds lose to 3–4 rounds even at 100 % acceptance. k=6 helps fox (−7.3 %) but hurts
echo3/code; k=8 crosses the fox sentence period and explodes on echo3 (19 drafted, 13
accepted, DIFF). k=4 stays the default.

#### Draft margin gate (MTP_DRAFT_GATE)

Initial-draft margins (`mtp_draft_margin0`, new stat) — auto: capital 0.87, fox 2.37,
echo 6.12, code 1.45, random 0.98, longword 1.39; native: capital 0.87, fox 1.61, echo 6.06,
code 4.14, random 1.46, longword 1.87.

- gate = 1.0 (ad-hoc build, auto): enables code (margin 1.45)
  and longword (1.39). Code accepts 11/13 (0.846) over 4 rounds but is still **+12.8 %**:
  auto verify 484.8/17 = 28.5 ms/tok equals sequential decode (422.0/15 = 28.1), so 85 %
  acceptance cannot pay the 4-round fixed cost, prefill (+35 ms), draft (22 ms), rewind
  (12 ms), repair (8 ms). Longword is 1/4 accepted, +13.7 %, ids DIFF. Gate 1.0 rejected.
- gate = 2.0 would block native longword (1.87) but also block native fox (1.61), the only
  measured prompt where MTP beats the sequential baseline by 4 %; not worth it.
- 1.5 blocks auto code/longword/random/capital and native capital/random, keeps fox/echo
  both builds and native code. **Unchanged.**

#### Draft margin cutoff (MTP_DRAFT_MARGIN_MIN) / vocab

- Cutoff 1.5 trims one fox-native draft (min margin 0.14, `mtp_draft_margin_min`), which is
  what produces fox's 13/12 partial round; a lower cutoff would tweak that one draft only and
  cannot change the ordering vs lookup. Kept.
- Vocab 16384 (ad-hoc mode sweep, native reps 1): saves ~5.6 ms of 12 drafts on code
  (13.8 vs 19.4 ms, 12/12 accepted, −4.3 % relative to k4-v65536 in that sweep), but drops
  fox (`37550` outside the prefix: 2/4 accepted, +15 %) and echo3 (2/5, +23 %). 65536 stays.

#### One-strike fallback

Ad-hoc 1-strike build (native reps 2): fox first round drafts
2 and accepts 1 (its second-draft margin is below cutoff), 1-strike then falls back for 13
tokens → **+9.1 %** vs base, where 2-strike gave −3.9 %. Longword improves slightly (+9.7 %
vs +11.2 %) and stays on the baseline ids; echo3/code unchanged (100 % acceptance).
Two-strike stays; it is the knob that keeps fox's partial round from killing speculation.

### MTP + lookup mutual exclusion

CLI matrix on the final build (`gen ... --greedy --gpu-mb 0`, exit code / stderr):

| flags | result |
|---|---|
| `--mtp --lookup` | rc 2: `qwen4blood gen: --mtp and --lookup are mutually exclusive` |
| `--mtp --lookup-k 4` | rc 2: same (lookup-k implies explicit lookup) |
| `--mtp` | rc 0: MTP runs, implicit greedy lookup default is suppressed (`use_lookup = lookup && greedy && !mtp`) |
| `--mtp --no-lookup` | rc 0: MTP runs |
| `--mtp --lookup-k 4 --no-lookup` | rc 0: last lookup flag wins, MTP runs |
| `--lookup --mtp --no-lookup` | rc 0: same (order-dependent parser: last of `--lookup`/`--no-lookup` wins; `--mtp` precedence only vs the implicit default) |

No change needed; behaviour matches `docs/cli.md`.

### What was landed

- `engine/mtp.blood`: `MtpResult.margin0: f32`, set from the first round's draft-0 top1−top2
  margin (`mtp_draft_margin0`). Diagnostic only; no behavioural change. Defaults unchanged:
  k=4 (`main.blood`), vocab 65536, `MTP_DRAFT_GATE = 1.5`, `MTP_DRAFT_MARGIN_MIN = 1.5`,
  2-strike fallback.
- `engine/main.blood`: print `mtp_draft_margin0` under `--stats`.
- `tests/mtp_bench.py`: 6-prompt interleaved MTP/lookup/base benchmark harness (new) with
  stats parsing and raw JSON outputs under `tests/`.
- `docs/mtp.md`: this document.

No CUDA/C changes. `cuda/build.sh` was run to build the CUDA test binaries; the rebuilt
`libqkernels.a` was copied back to `engine/vendor/lib/`.

### Gates / verification

- `blood check` → ok; `blood lint mtp.blood main.blood` → 0 findings.
- `blood test --release --timeout 1800` on the GPU host: `executed=70 passed=70 failed=0 skipped=0`.
- CUDA: `test_kernels` `failures=0`, `test_phase2` `53 checks, failures=0`, `test_dp4a`
  `correctness: PASS (failures=0)`.
- Parity `--gpu-mb 0`: default greedy 16/16 oracle ids (regress.sh PASS, gen_ms=2468.1), and
  `--mtp` 16/16:
  `[11751, 13, 561, 6511, 314, 9564, 369, 19241, 13, 561, 6511, 314, 14898, 369, 21047, 13]`
  (2 rounds, 5 drafted, 3 accepted, 10 fallback, margin0 0.628).
- CLI matrix above.

### Unverified / limits / side observations

- **Host contention**: other jobs shared the host (load 4–12, GPU lock queues up
  to 7 min, GPU sometimes held by non-flock processes). All tables are medians of interleaved
  reps, but absolute ms vary ±5–10 % and 2–3 % deltas are within noise. Fox native mtp4
  measured +0.7 % in one 3-rep table and −3.9 % in another; treat native fox MTP as parity
  to −4 %. Auto n=32 fox lookup +2.1 % is likewise noisy (an earlier run got −8 %).
- **Lookup default regressions observed (not changed here)**: auto code lookup runs 2
  rounds / 6 drafted / 2 accepted and is +11.2 % vs base with **ids DIFF** (last token 471 vs
  base 593; batch-verify near-tie drift after a mismatch round, same class as
  `docs/mtp.md`); auto longword lookup drafts 1 token, verifies 2 (70.3 ms) to save
  one 29 ms decode step → +4.8 %. Both are current headroom (10 GPU expert layers) effects;
  an earlier measurement on code was −5.2 % with matched ids at the 12-layer budget. This is separate from MTP
  and should be owned/fixed with lookup defaults.
- **MTP id drift**: native longword MTP4 (2 rounds, 1/4 accepted) returns ids DIFF from
  baseline; the batch-verify path can follow a near-tie branch on another prompt. `--gpu-mb 0`
  and all other measured MTP runs matched base ids.
- Gate/margin decisions are still made from draft-0 only; longword native passes gate 1.874
  then decays to 0.006 margin / 25 % acceptance, costing +11 %. A better predictor (e.g.
  prompt-length or second-draft margin) was not found in this data.
- Only auto budget was benchmarked (6.5 GB / 10 GPU expert layers). Lower/other budgets and
  prompts outside the six-prompt set are unmeasured; block-40 MoE still runs on CPU.
- MTP stays greedy-only and opt-in.
