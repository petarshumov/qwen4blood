# GGUF weight store and quant dequantizers

Code: `engine/quant.blood`, `engine/ggufmodel.blood`. Tests: `engine/quant_tests.blood`,
`engine/ggufmodel_tests.blood`. Fixtures: `engine/testdata/` generated from the real model by
`tools/gen_quant_fixtures.py` (run with llama.cpp's `gguf-py`).

## API

```blood
pub enum Kind { F32, F16, BF16, Q8_0, Q4_K, Q5_K, Q6_K, IQ4_XS, IQ4_NL }
pub fn kind_of(ggml_type: u32) -> Option<Kind>
pub fn block_elems(k: Kind) -> u64
pub fn block_bytes(k: Kind) -> u64
pub fn row_elems(k: Kind, bytes: u64) -> u64
pub fn dequant_row(k: Kind, row: [u8], mut out: [f32]) -> bool

pub enum GgufError { Io, NoShards, TooManyShards, BadHeader, BadTensor }
@derive(Copy, Eq, Show)
pub struct TensorRef { pub shard, offset, size: u64, pub kind: Kind, pub ne0..ne3: u64 }
pub struct Model { ... }
pub fn open(dir: str) -> Model needs { std.sys.Fs } fails { GgufError }
pub fn close(move m: Model)
pub fn find(m: Model, name: str) -> Option<TensorRef>
pub fn tensor_bytes(m: Model, t: TensorRef) -> [u8]
pub fn row_bytes(t: TensorRef) -> u64
pub fn row_span(m: Model, t: TensorRef, row: u64) -> [u8]
```

- `shard` is 0 for the first `*.gguf` file (sorted by name) and 1 for the second; `offset` is the
  absolute file offset (GGUF `data_offset + tensor.offset`); `size` is `TensorInfo.byte_len`.
- `open` lists `dir` for `*.gguf` sorted, supports one or two shards, validates each via
  `pkg/gguf` `inspect` and `TensorIter`, and rejects tensor types not in `Kind`. It maps files
  through `std.sys.Fs.mmap_ro_os`, so it only needs the `std.sys.Fs` layer (no explicit Libc
  provide; works with `std.sys.Host`). The mapping is owned by `Model`; callers should call
  `close(move m)` when done or keep the model alive for the process lifetime.
- `tensor_bytes` / `row_span` return views into the mapping and return an empty slice when a
  range is out of bounds or a row index is out of range (`row >= ne1*ne2*ne3`).
- `dequant_row` returns `false` unless `row.len() % block_bytes == 0` and
  `out.len() == row.len()/block_bytes*block_elems`; a row may contain any number of blocks.

## Block geometry and dequantization (matches `ggml-quants.c`)

| Kind | ggml id | elems/block | bytes/block | block fields |
|---|---:|---:|---:|---|
| F32 | 0 | 1 | 4 | LE f32 |
| F16 | 1 | 1 | 2 | LE f16 |
| BF16 | 30 | 1 | 2 | LE u16 high half of f32 |
| Q8_0 | 8 | 32 | 34 | f16 d @0, i8 qs[32] @2 |
| Q4_K | 12 | 256 | 144 | f16 d @0, f16 dmin @2, u8 scales[12] @4, u8 qs[128] @16 |
| Q5_K | 13 | 256 | 176 | d @0, dmin @2, scales[12] @4, u8 qh[32] @16, u8 qs[128] @48 |
| Q6_K | 14 | 256 | 210 | u8 ql[128] @0, u8 qh[64] @128, i8 scales[16] @192, f16 d @208 |
| IQ4_NL | 20 | 32 | 18 | f16 d @0, u8 qs[16] @2 |
| IQ4_XS | 23 | 256 | 136 | f16 d @0, u16 scales_h @2, u8 scales_l[4] @4, u8 qs[128] @8 |

- `kvalues_iq4nl = [-127,-104,-83,-65,-49,-35,-22,-10,1,13,25,38,53,69,89,113]`.
- Q4_K/Q5_K `get_scale_min_k4(j, scales)`: for `j < 4`, `sc = scales[j] & 63`, `m = scales[j+4] & 63`;
  for `j >= 4`, `sc = (scales[j+4] & 15) | ((scales[j-4] >> 6) << 4)`,
  `m = (scales[j+4] >> 4) | ((scales[j] >> 6) << 4)`. Eight 32-element sub-blocks: each 64-element
  step handles two scales; low nibbles of `qs[0..32)` are sub-block `2i`, high nibbles sub-block
  `2i+1`. Q5_K adds bit `1 << (2*step)` / `2 << (2*step)` from `qh[l]` as the 5th bit.
- Q6_K: 16-element sub-blocks, six-bit signed values `0..63 - 32`, two 128-element chunks; per
  chunk `ql += 64`, `qh += 32`, `scales += 8`; output order per 32-element lane is
  `l`, `l+32`, `l+64`, `l+96` using scale indices `is`, `is+2`, `is+4`, `is+6` with `is = l/16`.
- IQ4_XS: eight 32-element sub-blocks, `ls = (scales_l[ib/2] >> 4*(ib%2)) & 0xf | ((scales_h >> 2*ib) & 3) << 4`,
  `dl = d * (ls - 32)`, nibbles map to `kvalues_iq4nl` (low nibbles first 16 outputs, high nibbles next 16).

## Verification

- `cd engine && blood test quant_tests.blood` passes 4 tests: kind ids, block geometry,
  wrong-length rejection, and dequant parity for all nine kinds on three rows each taken from
  real model tensors (rows 0, 1, 7; tensors listed in `engine/testdata/manifest.json`). Parity was
  also checked bit-exactly against `gguf-py` on all fixture rows (current test uses 1e-6 relative
  tolerance).
- `cd engine && blood test ggufmodel_tests.blood` passes 3 tests: opening the two tiny fixture
  GGUF shards, tensor lookup across both shards, `tensor_bytes`/`row_bytes`/`row_span` slicing
  against the raw fixture rows, and `row_span` -> `dequant_row` parity.
- The real 2-shard model (`$HOME/models/qwen4/UD-IQ4_XS`, 912 tensors) was opened
  and sample rows of all nine kinds (including shard-2 `per_layer_token_embd.weight` row 123456)
  were dequantized; f64 sums matched `gguf-py` outputs to < 1e-6 (rows: F32 1.2209983468055725,
  F16 -0.0040130615234375, BF16 -0.45399850606918335, Q8_0 -0.028533220291137695,
  Q4_K -0.9942296743392944, Q5_K 0.3393670320510864, Q6_K 1.49981689453125,
  IQ4_XS -0.9485437870025635, IQ4_NL 1.0431060791015625). This check was a temporary test file,
  removed from the repo; the model is not needed for the committed tests.
- Tensor summary: `docs/tensor-manifest.md` (912 tensors, 49 suffixes, 32,025,533,952 payload
  bytes) generated by `tools/dump_manifest.py --shards ...` and reproducible from the shards.

## Unverified / follow-ups

- Only scalar reference dequantization (no SIMD); see `docs/cpu-kernels.md` for the SIMD kernels.
- Q4_K/Q5_K/Q6_K/IQ4_XS/IQ4_NL fixtures cover 3 rows of one real tensor each; other tensors of the
  same types were checked indirectly via the real-model sum test (one row each).
- `open` requires 1-2 `*.gguf` files in the directory and fails if more than 2 are present.
