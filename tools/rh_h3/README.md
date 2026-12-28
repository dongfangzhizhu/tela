# RH-H3-Infinite -> tela native port (working notes)

Branch: `feat/rh-h3-infinite-native`. Target: run the RH-H3-Infinite single-GPU offline
path (generate / two-pass / cinema) on a single RTX 4090 (sm_89, 24 GB) using tela's
pure C++/CUDA stack.

## M1 — format survey & numeric oracle (done)

### RH single-file layout (`rh_h3_infinite_exp4c_g080_nvfp4.safetensors`, 12.53 GB, 932 tensors)

Metadata: `format=rh_h3_infinite_nvfp4_rht16_v1`, `do_rht=true`, `lora_merged=true`,
`wqkv_order=q,k,v`, `wup_order=val,gate`, `sf_layout=swizzle_32_4_4_tile_128x64x512`,
50 blocks, hidden 5376, inner 7168, ffn 14336.

Per block linear `blocks.N.{wqkv,wo,wup,wdown}`:
- `q`  U8 `[rows, cols/2]`: E2M1 nibbles, low nibble = even column
- `sf` U8 `[rows/128, cols/64, 512]`: E4M3 scale per (row, 16-col block), swizzled as
  `(((m_tile*(cols/64) + k_tile)*32 + row32)*4 + sub)*4 + sub_block`
  with `m_tile=row//128`, `row32=row%32`, `sub=(row%128)//32`, `k_tile=kb//4`, `sub_block=kb%4`
- `sg` F32 `[1]`: global scale, `s_glob = amax * 3 / (6*448)` (factor 3 for RHT)
- weights were quantized after a signed 16-point Walsh-Hadamard (`0x93`/`0x66` sign
  masks, in-lane even/odd pair + `shfl_xor` 1/2/4, `*0.25`), so decode applies the
  transpose of that orthogonal matrix.

Shapes: `wqkv [21504,5376]` (q,k,v), `wo [5376,7168]`, `wup [28672,5376]` (val,gate),
`wdown [5376,14336]`. Non-block tensors: `adaln_t_table [1025,8]`, `blocks.N.adaln_proj.linear.{weight F16 [96768,8], bias F16}`, norms BF16, `token_refiner.blocks.{0,1}.*` BF16,
`video_patch_proj/audio_patch_proj/condition_proj/final_layer.*`, `rope.inv_freq`.

### Oracle validation (`verify_blocks0.py`, `quant_eval.py`)

1. `rh_nvfp4.decode_linear` matches RH's own `encode` on random and real tiles
   (real 128x256 tile round trip rel_rms 0.0156; RHT16 matrix orthogonality error 0.0).
2. Decoded block-0 weights vs tela's independently converted
   `minimax-h3-fl2va-int4.safetensors` (dequantized with `tela_w4a4.dequant`):
   | RH tensor | tela layer | cos |
   |---|---|---|
   | `blocks.0.wqkv` | `attn.qkv_proj` | 0.98161 (q/k/v segments 0.984/0.984/0.975, cross-segment ~0) |
   | `blocks.0.wo` | `attn.out_proj` | 0.98546 |
   | `blocks.0.wup` (halves swapped) | `mlp.fc1` | 0.98088 (unswapped 0.00015) |
   | `blocks.0.wdown` | `mlp.fc2` | 0.98637 |
3. `token_refiner.blocks.0.mlp.fc1.weight` RH vs tela: first half vs first half cos
   0.99944, second vs second 0.99948 (i.e. tela's refiner fc1 is also `[gate,val]`,
   copied verbatim, **no swap**; block `mlp.fc1` is `[gate,val]` in tela while RH block
   `wup` is `[val,gate]`, hence swap only for block fc1).

### Key / dtype mapping for the converted checkpoint

- Block linears: `blocks.N.{wqkv,wo,wup,wdown}` -> `blocks.N.{attn.qkv_proj,attn.out_proj,mlp.fc1,mlp.fc2}`
  (no `model.diffusion_model.` prefix, exactly like tela's own int4 checkpoints).
- All other RH keys -> `model.diffusion_model.<same key>`; dtypes match tela canonical:
  `*.adaln_proj.linear.weight` F16->BF16, `*.adaln_proj.linear.bias` stays F16,
  `video_patch_proj.weight`, `audio_patch_proj.weight`, `final_layer.{video,audio}_out.weight`
  F32->BF16, biases/table/rope stay F32, everything else BF16 verbatim.

## M2 — offline conversion (route C)

### Validated path: decode NVFP4 -> BF16 source -> tela's own W4A4 quantizer

1. `python tools/rh_h3/build_bf16_from_rh.py` decodes the RH file into a BF16 source
   checkpoint (`rh_h3_infinite_exp4c_g080_bf16.safetensors`, 532 tensors, 40.22 GB,
   ~31 min at ~28 MB/s disk write).
2. `tela quantize --in <abs>/..._bf16.safetensors -o <abs>/..._tela_w4a4_native.safetensors \
   --format int4 --act-scales C:/AI_Models/minimaxnative/assets/h3-act-scales.safetensors \
   --device 0 --vram-budget 24gb` (10.97 GiB, 631 s; calibrator
   `native_hsvd_diag_gptq`, smooth alpha 0.5, clip_w auto_10pt, group 256, rank 32).
3. Render smoke test (probe + 4-step LCM) passed:
   - `--stop-after-step 2`: eval=1 block 49 `amax=1.1534e7 rms=9524 nan=0 inf=0`
     (REF fl2va-int4: `amax=1.1141e7 rms=9984`, same trajectory).
   - Full 4-step lcm `768x1344, 73f` -> 3.19 MB mp4, visually clean frame.

### Why naive requantization fails (diagnosis)

`convert_rh_to_tela.py` (RTN + post-hoc SVD residual) is superseded. It produces
~0.12 relative weight error per linear and a NaN/black render:
- tela H3 hidden state legitimately grows per block (rms 2.15 -> 7259 over 50 blocks,
  identical in REF), so tiny per-layer errors compound; the tail sits near an fp16
  overflow threshold.
- Probe (`TELA_DBG_PROBE=1`, print per-block hidden stats) showed the naive checkpoint
  stayed finite through eval=0 and eval=1 block 44, then block 45 MLP produced 1 inf
  (`amax 1.59e7`) and block 46+ went all-NaN. REF/quantized stay just under it.
- tela's calibrator first extracts a rank-32 weighted SVD of W, subtracts it, then
  GPTQ-quantizes the residual and refits 3 iterations; that is why its LoRA amplitude is
  ~10x the naive residual fit (which fits white quantization noise instead of structure).

### RH checkpoint structure notes (found during debugging)

- RH single file is a **hybrid**: blocks 0-24 are from `minimax-h3-fl2va`, blocks 25-49
  from `minimax-h3-ref2va` (verified: blocks 25-49 `adaln_proj` weights match
  `minimax-h3-ref2va-int4` exactly).
- fl2va and ref2va use opposite sign conventions (a curve-coordinate gauge) on
  `adaln_t_table` columns 4-7 and matching `adaln_proj` weight columns; the RH file
  stores fl2va's table with ref2va's block 25-49 weights, so those blocks see a ~2-4 %
  modulation relative difference vs a pure fl2va model. This is faithful to RH's file
  and is preserved by the conversion.

### Legacy direct encoder (kept for reference only)

`convert_rh_to_tela.py` + `tela_w4a4.py` write a self-contained `tela_w4a4_v1`
checkpoint directly from decoded RH tensors: `c = H256(W)/16`, `s = max(pmax/7, nmax/8)`
fp16, two's-complement int4 (low nibble = even col), rank-32 `torch.svd_lowrank`
residual, `smooth_scale = 1`. Useful as a format oracle / experiment harness, but the
output is not numerically stable for this model (black/NaN render).

Tools:
- `rh_nvfp4.py` — NVFP4-RHT16 decoder + encode replica + TensorStore reader
- `verify_blocks0.py` — real-weight decode sanity on layer 0
- `tela_w4a4.py` — tela int4 (de)quantization, FWHT256, smooth helper
- `quant_eval.py` — conversion fidelity sweep on layer 0
- `convert_rh_to_tela.py` — legacy direct requantizer (deprecated, see above)
- `build_bf16_from_rh.py` — RH NVFP4 -> BF16 tela source checkpoint (feeds `tela quantize`)
- `make_hybrid.py`, `compare_checkpoints.py`, `verify_conversion.py` — debugging helpers

Next: runtime direct-read of the RH NVFP4-RHT16 file (decode at load time, skipping the
40 GB BF16 intermediate), RH sampling / 2-pass / LBH-2D upscaler work items.
