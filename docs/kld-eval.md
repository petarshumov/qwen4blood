# KLD / perplexity quality gate across arithmetic paths

Every kernel change is gated on greedy ids and coarse tolerances, but the engine has several
arithmetic paths (CPU default, CPU native build, GPU dp4a, GPU fp32 fallback, and different
VRAM budgets). This document defines the KLD/perplexity gate used to compare them and records
both the initial measurement matrix and the current automated gate.

Reference: engine CPU default (`--gpu-mb 0`, batched prefill) unless stated otherwise. GPU runs
are serialized with `flock /tmp/qwen4blood-gpu.lock` and the reference llama-server is stopped.

Files:
- `engine/main.blood` — `logits` subcommand (dump format + sidecar summary).
- `tools/kld_eval.py` — compares two logit dumps; top-1 agreement, argmax ids, KLD, perplexity
  delta, cosine/RMSE/top-k overlap.
- `tools/kld_gate.py` — automated gate used by `scripts/regress.sh` (section 7).
- `tests/ref/kld_prompt.txt`, `tests/ref/kld_prompt.json`, `tests/ref/kld_cpu_oracle.f32` —
  stored prompt and CPU oracle fixture.
- `docs/kld-eval.md` — this document.

## 1. `qwen4blood logits`

```
qwen4blood logits [--prompt TEXT | --prompt-file PATH] --out PATH
                  [--positions last|all] [--top N] [-n N | --force-ids IDS]
                  [--seq-prefill] [--gpu-mb N] [--model-dir DIR]
```

Runs one prompt forward with the requested VRAM budget and writes raw little-endian f32
logits (position-major: `n_positions * n_vocab` floats, 993,280 bytes per position for
n_vocab=248320) to `--out`, plus a JSON summary sidecar at `<out>.json` and on stdout.

| flag | meaning |
|---|---|
| `--prompt` / `--prompt-file` | prompt text (file path read verbatim; a trailing newline is part of the prompt) |
| `--out PATH`, `-o PATH` | raw f32 logits file (required) |
| `--positions last` (default) | dump the final prompt position only (1 position) |
| `--positions all` | dump every prompt position (batched `forward_batch_multi`; with `--seq-prefill`, one `forward_token` per prompt token) |
| `--top N` | include the top-N logits of the final position in the summary (argmax/max_logit are always included) |
| `-n N`, `--steps N` | after prefill, greedily continue N tokens (argmax each step), appending each step's logits: `1+N` positions, `continuation_ids` = greedy tokens |
| `--force-ids a,b,c` | after prefill, feed these token ids through `forward_token` (teacher forcing), appending each step's logits: `1+len(ids)` positions |
| `--seq-prefill` | sequential decode path for prefill (`forward`), matching the llama.cpp golden oracle convention |
| `--gpu-mb N` / default auto | VRAM budget, same semantics as `gen` (`--gpu-mb 0` = CPU-only) |

`-n` and `--force-ids` are mutually exclusive. `logits` only calls `forward` / `forward_batch` /
`forward_batch_multi` / `forward_token` and dumps what they return; `generate` is untouched.
Verified: `--force-ids` set to the greedy run's own `continuation_ids` produces a byte-identical
dump (`cmp` on the 214-token prompt), and `-n 16` continuation ids are identical to
`qwen4blood gen --greedy` output for both `--gpu-mb 0` and auto on that prompt.

Sidecar/summary fields: `out`, `n_vocab`, `n_positions`, `positions` (`last`/`all`), `prompt_tokens`,
`prompt_ids`, `continuation_ids`, `gpu_bytes` (uploaded bytes; 0 on CPU), `gpu_ms` (gpu_enable
alloc/upload time), `prefill_ms`, `after_ms` (continuation steps), `argmax`, `max_logit`, `top`.

## 2. `tools/kld_eval.py`

```
# engine CPU oracle vs llama.cpp CPU sequential-prefill fixture (prompt must match)
python3 tools/kld_eval.py --test engine_seq_cpu.f32 --prompt "The capital of France is"

# any two dumps (raw f32; sidecars auto-detected for n_vocab/prompt ids/metadata)
python3 tools/kld_eval.py --ref cpu.f32 --test gpu.f32 --label gpu_vs_cpu --json-out report.json
```

With `--ref` omitted or `llama`, the reference is `tests/ref/gen_prompt_seq.json`'s
`first_logits_file` (`tests/ref/gen_prompt_seq.logits.f32`, llama.cpp CPU f32 sequential prefill)
and `--prompt`, if given, must equal the fixture prompt. Otherwise `--ref`/`--test` are two raw
dumps of equal length; `n_vocab` comes from `--n-vocab`, the sidecars, or the fixture (default
248320). Positions = file floats / n_vocab.

Metric definitions (per position p, reference logits `a`, test logits `b`):
- top-1 agreement: `argmax(a) == argmax(b)`; argmax id lists and first mismatch position are reported.
- `KLD(ref||test) = sum_i softmax(a)_i * (log softmax(a)_i - log softmax(b)_i)` in nats (and bits);
  mean over positions, position 0 (prompt last), positions 1..N-1 (continuation), last position,
  max position are reported.
- perplexity (teacher-forced): `t_p = argmax(a)` (the token the reference would generate at that
  position), `NLL_p = -log softmax(b)_p[t_p]`; `ppl = exp(mean_p NLL_p)`; `ppl_delta = ppl_test -
  ppl_ref`, `ppl_ratio = ppl_test / ppl_ref`. On a 1-position dump this is the usual "ppl of the
  reference argmax token". With `--force-ids` runs the token prefixes are identical in both dumps,
  so this is a valid teacher-forced comparison along a 16-token greedy continuation.
- also reported: max_abs, mean_abs, RMSE, cosine, top-k overlap over the last position, and
  `prompt_ids_match` / `continuation_ids_match` from the sidecars.

Reference default fixture (5-token prompt):

```
python3 tools/kld_eval.py --test dump.f32 --prompt "The capital of France is"
```

## 3. Prompts

### 5-token prompt

`The capital of France is` — `prompt_ids` `[760, 6511, 314, 9338, 369]`.

### 214-token prompt

`tests/ref/kld_prompt.txt` (exact contents below, includes the trailing newline; `--prompt-file`
tokenizes 214 ids, while `tok --text "$(cat file)"` strips the newline and gives 213):

```
The old lighthouse keeper climbed the spiral stairs before dawn, carrying a brass lantern and a thermos of black coffee. Below him the harbor was still asleep, its fishing boats moored in rows beneath a pale gray sky. Every morning he checked the oil reservoir, wiped the great glass lens with a soft cloth, and wrote the temperature, wind speed, and visibility in a leather logbook. The lamp had burned without interruption for forty-three years, through storms that tore shingles from the roof and winters when ice sealed the door shut. He believed that a steady light was a kind of promise, and he kept that promise carefully, one night at a time. Visitors sometimes asked whether he ever felt lonely. He would laugh, point toward the sea, and say that the ships were company enough, because each passing hull carried a few hundred people who slept a little easier knowing the beam was turning above them. Then he would climb back down, hang the lantern by the door, and walk home along the shingle beach while the sun rose behind the dunes.
```

Tokenization verified identical to llama.cpp (`prompt_ids` match in both JSON files):
`[760, 2235, 324, 55965, 51624, ...]`, 214 tokens. The continuation ids stored in
`tests/ref/kld_prompt.json` are the engine CPU greedy continuation under the current CPU
arithmetic: `[561, 2235, 324, 55965, 51624, 42942, 279, 39740, 30129, 1518, 37119, 11, 14885,
264, 34844, 70676]`. (An earlier CPU fixture used `[623, 279, 6092, ...]`; the router/MoE
sum-order changes moved it — the CPU path is internally consistent, `cpu5` is byte-identical
and `cpu_native == cpu_default`.)

## 4. Commands

Build: `blood build qwen4blood.main -o qwen4blood` (default) and `sh ../scripts/build-native.sh`
(`BLOOD_CPU=native`, output `qwen4blood-native`).

CPU dumps (no GPU lock needed, `--gpu-mb 0`):

```sh
./qwen4blood logits --prompt-file tests/ref/kld_prompt.txt --gpu-mb 0 -n 16 --top 10 --out /tmp/kld/cpu_oracle.f32
F=$(python3 -c 'import json; print(",".join(map(str,json.load(open("/tmp/kld/cpu_oracle.f32.json"))["continuation_ids"])))')
./qwen4blood logits --prompt-file tests/ref/kld_prompt.txt --gpu-mb 0 --force-ids "$F" --top 10 --out /tmp/kld/cpu_oracle_force.f32
./qwen4blood-native logits --prompt-file tests/ref/kld_prompt.txt --gpu-mb 0 --force-ids "$F" --out /tmp/kld/cpu_native_force.f32
Q4B_GPU_FP32=1 ./qwen4blood logits --prompt-file tests/ref/kld_prompt.txt --gpu-mb 0 --force-ids "$F" --out /tmp/kld/cpu_fp32env_force.f32
```

GPU dumps (serialized with the shared lock; one batch):

```sh
flock /tmp/qwen4blood-gpu.lock sh -c '
F=$(cat /tmp/kld/force_ids.txt)
./qwen4blood logits --prompt-file tests/ref/kld_prompt.txt -n 16 --out /tmp/kld/gpu_auto_greedy.f32
./qwen4blood logits --prompt-file tests/ref/kld_prompt.txt -n 16 --gpu-mb 7200 --out /tmp/kld/gpu_7200_greedy.f32
./qwen4blood-native logits --prompt-file tests/ref/kld_prompt.txt -n 16 --out /tmp/kld/gpu_auto_native_greedy.f32
./qwen4blood logits --prompt-file tests/ref/kld_prompt.txt --force-ids "$F" --out /tmp/kld/gpu_auto_force.f32
./qwen4blood logits --prompt-file tests/ref/kld_prompt.txt --gpu-mb 7200 --force-ids "$F" --out /tmp/kld/gpu_7200_force.f32
./qwen4blood-native logits --prompt-file tests/ref/kld_prompt.txt --force-ids "$F" --out /tmp/kld/gpu_auto_native_force.f32
Q4B_GPU_FP32=1 ./qwen4blood logits --prompt-file tests/ref/kld_prompt.txt --force-ids "$F" --out /tmp/kld/gpu_auto_fp32_force.f32
Q4B_GPU_FP32=1 ./qwen4blood logits --prompt-file tests/ref/kld_prompt.txt --gpu-mb 7200 --force-ids "$F" --out /tmp/kld/gpu_7200_fp32_force.f32
'
```

Comparisons: `python3 tools/kld_eval.py --ref /tmp/kld/cpu_oracle_force.f32 --test <path> --label <name> --json-out report.json`.

llama.cpp comparison on the same 214-token prompt (CPU, `n_gpu_layers=0`, sequential prefill;
took 129 s prefill for 214 tokens):

```sh
PROMPT="$(cat tests/ref/kld_prompt.txt)"$'\n'
tools/ref_logits -m $HOME/models/qwen4/UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf \
  -p "$PROMPT" -n 16 --n-ctx 2048 --n-batch 512 --threads 16 --ngl 0 --seq-prefill -o /tmp/kld/llama214
```

## 5. Initial measurement matrix (historical)

This matrix established the gate when `logits` and `tools/kld_eval.py` were introduced. It used
the earlier CPU continuation fixture (`[623, 279, 6092, ...]`) and a 7.38 GB uploaded set at
auto/7200. Current numbers are in section 7; the definitions above are unchanged.

### 5.1 Engine `--gpu-mb 0` CPU, `--seq-prefill` vs llama.cpp CPU f32 fixture (5-token prompt)

`logits --prompt "The capital of France is" --seq-prefill --gpu-mb 0` vs
`tests/ref/gen_prompt_seq.logits.f32` (`--prompt` matches fixture):

| metric | value |
|---|---|
| positions / top-1 agreement | 1 / 1 (argmax 11751 both; top-5 order differs at ranks 2-3) |
| KLD(ref||engine) | 0.018339 nats (0.026457 bits) |
| perplexity (teacher-forced 11751) | ref 4.017716, engine 3.451321, delta -0.566395, ratio 0.859026 |
| max_abs / mean_abs / RMSE | 1.015282 / 0.134956 / 0.171048 |
| cosine / top-10 overlap | 0.997636 / 10 |

Engine batched prefill (`forward_batch`, default) and sequential prefill (`--seq-prefill`) produce
byte-identical logits on this 5-token prompt (`cmp` passed), so the same numbers apply to both.
This is the pre-existing engine-vs-llama numeric offset noted in `docs/validation.md` (greedy 16/16
matches; logits are not bit-tight, cosine is below `parity.py --engine-logits`'s 0.999 threshold).

### 5.2 214-token prompt, 17 positions, each path vs `--gpu-mb 0` CPU oracle (`--force-ids`)

Reference = `cpu_oracle_force.f32` (default build, CPU). Position 0 = prompt last-position logits;
positions 1..16 = teacher-forced continuation. `KLD0` = position 0 KLD, `KLD1-16` = mean over
continuation positions, `KLDlast` = position 16. `gpu_bytes` was 7,376,719,872 B for all GPU
paths (the auto budget and explicit 7200 MB uploaded the same tensor set on that ~8 GB-free card).

| test path | gpu_bytes | top1 agree | mean KLD | KLD0 | KLD1-16 | KLDlast | max KLD | top10(last) | cos(last) | max_abs(last) |
|---|---|---|---|---|---|---|---|---|---|---|
| CPU native (`BLOOD_CPU=native`, `--gpu-mb 0`) | 0 | 17/17 | 0.00000 | 0.00000 | 0.00000 | 0.00000 | 0.00000 | 10 | 1.00000 | 0.000 |
| CPU default with `Q4B_GPU_FP32=1` | 0 | 17/17 | 0.00000 | 0.00000 | 0.00000 | 0.00000 | 0.00000 | 10 | 1.00000 | 0.000 |
| GPU dp4a auto | 7.38 GB | 15/17 | 0.09677 | 0.62196 | 0.06395 | 0.05528 | 0.62196 | 8 | 0.99055 | 2.073 |
| GPU dp4a `--gpu-mb 7200` | 7.38 GB | 15/17 | 0.09677 | 0.62196 | 0.06395 | 0.05528 | 0.62196 | 8 | 0.99055 | 2.073 |
| GPU dp4a native build (auto) | 7.38 GB | 15/17 | 0.09677 | 0.62196 | 0.06395 | 0.05528 | 0.62196 | 8 | 0.99055 | 2.073 |
| GPU `Q4B_GPU_FP32=1` auto | 7.38 GB | 16/17 | 0.09232 | 0.48315 | 0.06790 | 0.03199 | 0.48315 | 10 | 0.99008 | 2.012 |
| GPU `Q4B_GPU_FP32=1` `--gpu-mb 7200` | 7.38 GB | 16/17 | 0.09232 | 0.48315 | 0.06790 | 0.03199 | 0.48315 | 10 | 0.99008 | 2.012 |

Greedy trajectories (natural `-n 16`, no `--force-ids`): all GPU paths (auto, 7200, native)
produce the same 16 tokens `[3710, 1503, 411, 3255, 4390, 586, 883, 279, 11012, 2279, 314, 27224, 30, 561, 324, 55965]`
(verified identical to `gen --greedy` auto output). They differ from that period's CPU oracle
continuation `[623, 279, 6092, ...]` from the first token, so per-position KLD over unaligned
greedy dumps is meaningless (it explodes to ~13 nats); always use `--force-ids` for KLD along a
continuation. The first-token flip is in a near-flat story-continuation distribution (CPU top:
623, 4274, 760, 3710).

### 5.3 Same prompt vs llama.cpp CPU (`llama214`, sequential prefill, position 0 only)

The fixture prompt is 5 tokens; for the 214-token prompt the reference was generated directly with
`tools/ref_logits --seq-prefill`. Prompt ids match exactly; llama greedy ids are
`[760, 324, 55965, 51624, 579, 3255, ...]`, i.e. llama also differs from the engine CPU greedy
continuation (`[623, 279, 6092, ...]`) on the 214-token prompt. Llama's top logits at position 0:
`760:14.620`, `623:14.538` (0.08 gap), `4274:13.870`, `3710:13.636`, `42498:13.586`.

| test dump (position 0) | KLD vs llama | top-1 | max_abs | cos(last) | top10 |
|---|---|---|---|---|---|
| engine CPU oracle | 0.19261 | no (623 vs 760) | 2.865 | 0.981995 | 8 |
| engine GPU dp4a auto | 0.29756 | no (3710 vs 760) | 3.906 | 0.965330 | 9 |
| engine GPU fp32 auto | 0.25840 | yes (760) | 3.242 | 0.970351 | 9 |

The engine's own CPU path was already 0.19 nats from llama.cpp at this prompt length (argmax
flip on a 0.08-logit near tie), while GPU paths were ~0.26-0.30 nats from llama.cpp. The
GPU-vs-CPU drift (0.48-0.62 at position 0) is the same order as engine-vs-llama at 214 tokens;
this architecture (40 blocks of hyper-connections that amplify small arithmetic-order
differences) makes absolute logits sensitive to summation order.

### 5.4 Timing observations (single run)

| path | gpu_ms (alloc/upload) | prefill_ms (214 tok) | after_ms (16 steps) |
|---|---|---|---|
| CPU default | 0.0 | 11,030 (greedy) / 11,389 (force) | 1,437 / 1,268 |
| CPU native | 0.0 | 8,701 | 1,259 |
| GPU dp4a auto | 735 | 3,306 | 491 (~30.6 ms/token) |
| GPU dp4a 7200 | 727 | 3,305 | 470 |
| GPU dp4a native | 733 | 2,932 | 525 |
| GPU fp32 auto | 752 | 3,689 | 697 |
| GPU fp32 7200 | 728 | 3,770 | 709 |

## 6. Findings

1. The gate is in place and deterministic: `logits` mode reproduces `gen --greedy` ids on CPU and
   GPU, `--force-ids` of the greedy continuation is byte-identical to the greedy dump, and the CPU
   batched/sequential prefill paths are byte-identical on the 5-token prompt.
2. All multiple-arithmetic-path differences are quantified. On the 214-token prompt at that time,
   GPU paths drifted from the CPU oracle by mean KLD **0.097 nats** (dp4a) / **0.092 nats** (fp32
   env) across 17 teacher-forced positions; `KLD0` **0.622** / **0.483**; last-position KLD
   **0.055** / **0.032**; top-1 agreement **15/17** / **16/17**; last-position cosine **0.9906** /
   **0.9901**; top-10 overlap **8/10** / **10/10**; teacher-forced perplexity delta **-0.088
   (-2.5%)** / **+0.105 (+3.0%)** (sign flips, so ppl delta alone is not a monotone quality score).
3. dp4a vs GPU fp32 directly was **0.0678 nats mean / 0.3208 at position 0 / 0.0228 last**, top-1
   15/17. `Q4B_GPU_FP32=1` recovers only part of the drift, so most of the GPU-vs-CPU difference
   comes from GPU kernel accumulation order (hc mix, GDN/attention device tail, GPU gemv/batch
   kernels), not only from dp4a activation quantization. `Q4B_GPU_FP32=1` does not gate every
   kernel (hc mix uses custom `qk_hc_*` kernels; GDN/attention batch are fp32; MoE falls back to
   fp32 gemv only when `qk_h_moe_ffn_q8` returns -1).
4. `BLOOD_CPU=native` changes no numeric result on this prompt: CPU native == CPU default
   byte-for-byte, and GPU native == GPU default byte-for-byte.
5. The actionable absolute threshold is **engine path vs engine `--gpu-mb 0` oracle** on the same
   prompt/continuation: track mean KLD, position-0 KLD, last-position KLD, top-1 agreement and
   top-10 overlap, and fail on a regression beyond the recorded band. A llama.cpp-style absolute
   threshold (0.0007 nats on WikiText) is not achievable across these different arithmetic stacks
   for this model. The enforced band is **last-position KLD <= 0.10 nats, mean KLD <= 0.15 nats,
   position-0 KLD <= 0.80 nats**; greedy ids must still match the sequential oracle on the 5-token
   gate (16/16).

## 7. Automated regression gate (`tools/kld_gate.py`, `scripts/regress.sh`)

`scripts/regress.sh` runs the tokenizer/greedy gate and the KLD/ppl gate. `tools/kld_gate.py`
runs the `logits` subcommand and applies the band above (`--no-kld` skips the KLD part).

```
# gate only (same lock as scripts/regress.sh)
python3 tools/kld_gate.py --engine-dir engine --fixture tests/ref/gen_prompt_seq.json
# + 214-token prompt at --gpu-mb 2400 and auto (both pass)
python3 tools/kld_gate.py --engine-dir engine --long --long-budgets 2400,auto
```

Default checks (about 4 s idle; `logits` does not use lookup):

| check | reference | positions | top1 | mean KLD | pos0 KLD | last KLD | status |
|---|---|---:|---:|---:|---:|---:|---|
| `llama5` | `tests/ref/gen_prompt_seq.logits.f32` (llama.cpp CPU) vs engine CPU `--seq-prefill --gpu-mb 0` | 1 | 1/1 | 0.018339 | 0.018339 | 0.018339 | PASS |
| `cpu5` | stored CPU oracle `tests/ref/kld_cpu_oracle.f32` vs engine CPU `--seq-prefill --gpu-mb 0` (band 0.01 nats) | 1 | 1/1 | 0.000000 | 0.000000 | 0.000000 | PASS |
| `gpu5[auto]` | engine CPU oracle 17 positions (`--force-ids` fixture greedy ids) vs GPU auto | 17 | 17/17 | 0.0166 | 0.0187 | 0.0328 | PASS |

`--long` (214-token prompt `tests/ref/kld_prompt.txt`, continuation ids in
`tests/ref/kld_prompt.json`, engine CPU oracle regenerated per run), native/default GPU path,
17 teacher-forced positions, **current final gate**:

| test path | top1 | mean KLD | pos0 KLD | last KLD | status |
|---|---:|---:|---:|---:|---|
| `gpu214[2400]` (dense GPU, all 40 CPU experts) | 16/17 | 0.0334 | 0.391 | 0.0006 | PASS |
| `gpu214[auto]` (dense + 10 GPU expert layers, 6,504,304,640 B) | 16/17 | 0.0415 | 0.510 | 0.0005 | PASS |

`gpu214[auto]` **passes** the band. Earlier, before the grouped-MoE prefill correctness fix, the
GPU-resident expert prefill path drifted from the CPU oracle as the number of uploaded expert
layers grew (`gpu214[4096]` mean 0.236 / pos0 2.007, `[6144]` 0.417 / 3.083, `[auto]` 0.391 /
2.965, `[7200]` 0.405 / 3.226; `gpu214[2400]` passed at 0.070 / 0.161). The cause was a
write-offset bug in the grouped prefill path (worker output written to `pchunk[s*ne]` instead of
`pchunk[(gg*nv+s)*ne]`, so groups overwrote each other); fixing it made auto pass, as above. The
4096/6144/7200 rows were baseline/pre-fix measurements and have not been re-measured; the gate
enforces 2400 and auto.

Regeneration of the stored fixtures:

```sh
# 5-token CPU-oracle logits fixture (993,280 B)
qwen4blood logits --prompt "The capital of France is" --seq-prefill --gpu-mb 0 --top 10 \
  --out tests/ref/kld_cpu_oracle.f32   # sidecar goes to tests/ref/kld_cpu_oracle.json
# 214-token prompt continuation ids for tests/ref/kld_prompt.json
qwen4blood logits --prompt-file tests/ref/kld_prompt.txt --gpu-mb 0 -n 16 \
  --out /tmp/kld_prompt_greedy.f32
# copy n_vocab, prompt_tokens, prompt_ids, continuation_ids from the .json sidecar
```

The default gate output on the current tree:

```
[regress] gpu-mb=0: 16/16 greedy ids match -> PASS
[kld] llama5: positions=1 top1=1/1 mean=0.018339 pos0=0.018339 last=0.018339 max=0.018339 ppl 4.0177->3.4513 ratio=0.859026 -> PASS
[kld] cpu5: positions=1 top1=1/1 mean=0.000000 pos0=0.000000 last=0.000000 max=0.000000 ppl 3.4513->3.4513 ratio=1.000000 -> PASS
[kld] gpu5[auto]: positions=17 top1=17/17 mean=0.0166 pos0=0.0187 last=0.0328 -> PASS
[kld] RESULT: PASS
[regress] RESULT: PASS
```

The full engine suite is **70 tests** (`blood test --release`); `tests/parity.py` adds the
tokenizer 58/58 and greedy 16/16 gates, and the KLD gate above is part of `scripts/regress.sh`
rather than a unit test.

## 8. Caveats / unverified

- Only one 214-token prompt and one 16-token continuation were measured for the long-prompt
  matrix; a multi-prompt / 1-2k-token slice has not been run (llama.cpp CPU prefill took 129 s
  for 214 tokens).
- Timings in section 5.4 are single runs; they are not benchmark numbers (see
  `docs/performance.md`).
- Budget sweep rows 768/4096/6144 and `Q4B_GPU_MOE_LEGACY=1` were not re-measured after the
  grouped-prefill fix.
- Per-position logits with `--positions all` were smoke-tested on the 5-token prompt (5 positions,
  4,966,400 bytes) but the matrix used `--positions last` + `-n`/`--force-ids`.
- The 5-token `gpu5[auto]` check exercises the nv==1 fused GPU expert path; the 214-token check
  is the one that exercises grouped nv>=2 GPU expert prefill.
- llama.cpp comparison on the 214-token prompt used `tools/ref_logits --seq-prefill` (same golden
  convention as `gen_prompt_seq.json`); llama's batched prefill was not compared on this prompt.
