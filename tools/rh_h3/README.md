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

### M2 runtime direct-read of the RH NVFP4-RHT16 file (done)

tela's tensor-core NVFP4 GEMM is sm_120/sm_121 only (`nvfp4_quant.cu: check_sm120_device`), so on the
RTX 4090 (sm_89) the RH file is consumed by a native C++ decoder at `tela quantize` load time instead
of at GEMM time. No 40 GB BF16 intermediate is written.

- `native/src/models/h3/rh_nvfp4.{h,cpp}`: detects metadata `format=rh_h3_infinite_nvfp4_rht16_v1`,
  maps tela block keys to RH stems (`attn.qkv_proj->wqkv`, `attn.out_proj->wo`, `mlp.fc1->wup` with
  row-half swap, `mlp.fc2->wdown`), and decodes `q`/`sf`/`sg` on the host in float32 using the
  swizzled `128x64x512` scale layout and the 16-point RHT transform (`std::jthread` row split).
  Non-block tensors are read directly from the same file (root `""`, mixed F16/BF16/F32 supported by
  the existing readers).
- `dit_weights.cpp`: `is_checkpoint` + `has_linear` route block linears through `load_folded_fp32`
  (and `materialize_bf16_linear`) into `l.values`; tela's existing calibrator then writes the usual
  `tela_w4a4_v1` checkpoint. `load_linear` rejects the RH file at render time with a message pointing
  at `tela quantize`.
- `pipeline.cpp`: family probe also accepts `blocks.0.wqkv.q` so the CLI routes the file to H3.
- Test `h3_rh_nvfp4` (`TELA_RH_NVFP4_CKPT` / `TELA_RH_NVFP4_REF` enable the real-file check):
  synthetic round-trip + wup/fc1 swap + real `blocks.0.wo` vs Python `rh_nvfp4.decode_linear`
  `rel_l2 = 7.26e-08`, `cos = 1.000000000`, `max_abs = 2.38e-07` (ref_max 1.86); transform
  orthogonality checked to 1e-12.

Direct export command and result:

```
tela.exe quantize --in D:/AI/convert/RH-H3-Infinite/models/rh_h3_infinite_exp4c_g080_nvfp4.safetensors \
  -o .../rh_h3_infinite_exp4c_g080_tela_w4a4_direct.safetensors --format int4 \
  --act-scales C:/AI_Models/minimaxnative/assets/h3-act-scales.safetensors --device 0 --vram-budget 24gb
```

`w4a4 exported self-contained (10.97 GiB · g=256 · r=32 · 570.31 s ...)` vs 631.24 s through the
40.22 GB BF16 intermediate (the 31 min decode + 40 GB disk write are gone). Metadata and 1332 key
sets are identical to the BF16-path checkpoint; per-layer dequantized weights have the same cosine
vs the RH source (`blocks.0.wo` 0.8493, `blocks.0.mlp.fc1` 0.9812, `blocks.0.attn.qkv_proj` 0.9685,
direct within 3e-5 of the BF16 path) — the bit-level GPTQ choices differ because the BF16 path
quantized from bf16-rounded weights while the direct path uses the full fp32 decode. A 2+2
LBH-2D render from the direct checkpoint succeeds (DiT 10.04 s, upscale 329.9 ms, 4.32 MB mp4,
clean frame at 1.5 s).

## M3 — two-pass (low-res + upscale) & LBH-2D upscaler native port (done)

### Sampling / schedule equivalence with RH

- RH `euler()` returns `(state, clean)`; `_run_steps` recombines `tv = (1 - sigma') * clean + sigma' * noise`,
  which is algebraically identical to tela `--sampler lcm` (`c_x = 0, w0 = 1 - sigma_t, c_eps = sigma_t`).
- RH `KNOTS_4STEP = (1000, 500, 150, 50, 0)` with shift video 12 / audio 3 maps to tela
  `--sampler lcm --shift 12/3 --knots 1.0,0.923077,0.679245,0.387097,0.0`.
  Do **not** also pass `--steps`: `--steps` clears `--knots` and falls back to the shifted schedule
  (s1 = 0.9730/0.9000), which does not match RH 4-step.
- `--latent-upscaler <ckpt>:2+2:size=768x1344` on `--size 512x896` runs stage 1 for 2 steps at the low
  resolution, lifts the video latent with `LatentUpscaler::upscale`, re-noises at the split sigma
  (`noise_scaling`) and carries the audio state (`apply_split_audio_carry`), then runs stage 2 for 2 steps
  at 768x1344. This matches RH `TWO_PASS_TIERS["2+2"]` (`split_idx=2`, `pass1_resolution 768x1344 -> 512x896`).

### LBH-2D native port (`native/src/models/h3/latent_upscaler.{h,cpp}`)

RH's original upscaler `minimax_h3_latent_upscaler_2d_conv_v1_fp16.safetensors` (262 F16 tensors, 364 MB)
is a 2D backbone (`VideoLatentResizer`) that the existing 3D-Conv parser rejected. `LatentUpscaler` now
probes `resizer.conv_in.weight` (4D) and switches to `cfg.lbh2d`:

| Component | LBH-2D definition | tela implementation |
|---|---|---|
| `resizer.conv_in` / `conv_out` | Conv2d 3x3, pad 1, 24 <-> 640 | `conv3d_bf16` with `kt=1`, c_in padded 24 -> 32 |
| `resizer.embed.linear.0/2` | Fourier 16 freq x (scale_h, scale_w) + tier 32 -> Linear 96->128, SiLU, Linear 128->128 | host fp32 (`compute_lbh2d_embedding`), `scale_h=h2/h1`, `scale_w=w2/w1`, `tier=1` (t = tier - 1 = 0) |
| `resizer.{in,out}_blocks.0..11` | ResBlockEmb: GroupNorm(32, eps 1e-5), SiLU, Conv2d 3x3; `emb_layers` SiLU + Linear(128->1280) -> (scale, shift) on `out_norm`; SiLU, zero-init Conv2d 3x3; identity skip | host folds `out_norm * (1 + scale) + shift` into the GN affine (`fold_adagn_host`, weight `* (1+gamma)`, bias `* (1+gamma) + beta`); 2D conv slabbed per frame |
| GroupNorm statistics | per frame (`(b t) c h w`) | `group_norm_stats_bf16(frames=t, hw=hw)` (the 3D path uses global `frames=1, hw=t*hw`) |
| `temporal_blocks.{0,1}` | per-frame GN -> SiLU -> dwconv k=5 (pad 2, groups=C) -> pwconv 1x1, residual | reused `temporal_dwconv_ndhwc_bf16` + `dense_gemm` (beta=1); applied after every even-index res block of in/out stage (`temporal_every=2`, same weights reused 6x per stage) |
| mid upsample | `F.interpolate(bilinear, align_corners=False)` | `resize_bilinear_ndhwc_bf16` |
| output | `conv_out(SiLU(norm_out(x)))` | per-frame GN -> SiLU -> `kt=1` conv |
| double normalization | `(z_norm - mu) / sigma -> resizer -> * sigma + mu` | existing `renorm_video_to_ndhwc_bf16` / `unrenorm_ndhwc_bf16_to_video` with `k_default_latents_mean/std` (identical to LBH `LATENTS_MEAN/STD`; tela sampler space is already normalized) |

Weights are read directly from `resizer.*` / `temporal_blocks.*` keys (no conversion). The file was copied
to `C:/AI_Models/minimaxnative/models/latent_upscale_models/` (364 MB) so bare-name resolution works.

Parity (`test_h3_latent_upscaler_parity`, env `TELA_LBH2D_REF_IN` / `TELA_LBH2D_REF_OUT` raw float32):

- t=3, 4x6 -> 6x9, tier=1, input `randn(seed 7)`: tela vs PyTorch fp32 reference
  `rel_l2 = 0.00923`, `cos = 0.999967`, `max_abs = 0.04292` (ref_max 3.87) — expected for bf16 compute
  (PyTorch fp16 vs fp32 was rel 0.001).
- resident vs streamed weights bitwise identical (0 ULP); SLAB16 vs SLAB4 `psnr = 61.77 dB`, `cos = 0.999989`.
- Existing 3D checkpoints still pass the same test (`h3_upscaler_lms_v0.1`, `..._3d_conv_v1_bf16`,
  `taomate_refvsr_upsampler`).

End-to-end two-pass run (`converted/`, tela.exe rebuilt 2026-12-28):

```
./tela.exe render --checkpoint D:/AI/convert/RH-H3-Infinite/converted/rh_h3_infinite_exp4c_g080_tela_w4a4_native.safetensors \
  --quant dit=w4a8 --quant text=int4 --quant vae-video-dec=int8 --lora none \
  --sampler lcm --shift 12/3 --knots 1.0,0.923077,0.679245,0.387097,0.0 \
  --size 512x896 --frames 73 --seed 1000 --audio generate --vram-budget 24gb \
  --latent-upscaler minimax_h3_latent_upscaler_2d_conv_v1_fp16.safetensors:2+2:size=768x1344 \
  --prompt "<cafe prompt>" -o two_pass_2p2_lbh2d_768x1344_73f.mp4
```

Result: `two_pass_2p2_lbh2d_768x1344_73f.mp4` (4.27 MB, 768x1344 73f h264 + aac 32 kHz stereo,
mean vol -40.4 dB), `latent_upscaler ms=331.0` (3D-conv version 520.6 ms), `sample_ms=10120.7`,
total 111.1 s (load 96.6 s), peak VRAM 16.30 GiB. Extracted frames at 0.5/1.5/2.5 s are clean and match
the theme/composition of the 3D-upscaler run (`two_pass_2p2_512to768_768x1344_73f.mp4`, 520.6 ms).

### Two-pass tiers 3+3 / 4+4 and 1-Pass Rollout

tela's `--latent-upscaler <ckpt>:<S1>+<S2>:size=WxH` split mode already matches the other two RH
tiers once the shifted knot list is passed explicitly (`--shift 12/3 --knots ...`, no `--steps`):

| RH tier | RH knots | stage split | tela `--knots` (video shift 12) |
|---|---|---|---|
| `2+2` (`fast_draft`) | `KNOTS_4STEP=(1000,500,150,50,0)` | `split_idx=2` | `1,0.923076923,0.679245283,0.387096774,0` |
| `3+3` (`balanced`) | `KNOTS_6STEP=(1000,750,500,250,100,40,0)` | `split_idx=3` | `1,0.972972973,0.923076923,0.8,0.571428571,0.333333333,0` |
| `4+4` (`cinema_pro`) | `KNOTS_8STEP=(1000,850,700,500,350,200,100,40,0)` | `split_idx=4` | `1,0.985507246,0.965517241,0.923076923,0.865979381,0.75,0.571428571,0.333333333,0` |

`split_idx` maps to `stage1_stop_after_step`; stage 2 receives the remaining knots and re-noises at
`full[split_idx]` (`noise_scaling` + audio carry). Stage 1 resolution for `768x1344` is `512x896` for
all three tiers (RH `pass1_resolution`).

### M4 — native RH multi-window rollout (done)

`--rh-rollout <seconds>` renders `ceil(seconds/5)` consecutive 5 s windows using RH's geometry and
history schedule, without tela's generic `--window-frames` mode:

- `native/src/models/h3/rh_rollout.{h,cpp}`: window geometry for 37 and 42 latent frames
  (124/141 decoded frames, 207/235 audio ticks), shifted RH knots, mild-step plans for 1-pass 4-NFE
  and 2+2 / 3+3 / 4+4, history video/audio extraction, bilinear history resize for stage 1,
  5-frame seam tail blend, lookahead audio limiter, and audio slice offsets.
- `native/src/models/common/sampler.{h,cu}`, `native/src/models/h3/dit.{h,cpp}`:
  `rh_history_input` re-noises the leading 7 video frames and 37 audio frames with RH's
  `GRAD_BASE` ramp and mild floor, and `assign_modulation` writes RH's history label timesteps.
  Fix A is enforced by `mask_output_kernel` pinning history rows to clean; Fix B is the
  `rh_history_input` rewrite of `x_in`.
- `native/src/models/h3/pipeline.cpp`, `pipeline/internal.h`, `pipeline/upscale.cpp`, `dit_sampler.cpp`:
  `render_rh_rollout` drives the window loop, hands off the Euler state (`Result::video_state`) from
  stage 1 to the upscaler, re-noises the carried audio state for stage 2, and decodes/blends/limits
  the assembled result once at the end.
- `native/tests/cpu/models/h3_rh_rollout.cpp`: CPU unit test registered as `h3_rh_rollout`.

History-row noise uses a deterministic hash-RNG seeded by window and step, so it is reproducible but
not bit-exact with RH's `torch.Generator` stream.

### Load optimization (done)

`TELA_LOAD_PROFILE` and `TELA_UPLOAD_PROFILE` attribute the 78.47 s checkpoint load to
`PinnedUploader::upload_batch` spending 64.89 s in `FILE_FLAG_NO_BUFFERING` reads at 0.145 GiB/s.
`MappedFile::prefers_cached_read_cold` now probes direct versus cached reads once per file on a cold
region and keeps the faster path. On this volume the cached path reaches 5.0 to 5.7 GiB/s warm and
0.70 GiB/s cold, cutting the paired 5 s rollout from 116.71 s to 40.96 s.

### Performance

Full numbers, before/after comparisons, and reproduction commands are in
[`docs/RH_H3_INFINITE_PERF_REPORT.md`](../../docs/RH_H3_INFINITE_PERF_REPORT.md).

Legacy single-window baseline at commit `336e4fb`, 73 frames at 768x1344, 3.0 s output:

| case | NFE (low/hi) | sample_ms | upscale_ms | decode_ms | load s | total s | peak VRAM |
|---|---|---|---|---|---|---|---|
| 1pass-4nfe | 4 / 0 | 15185.1 | — | 4310.1 | 82.57 | 102.39 | 16.30 GiB |
| 2+2 | 2 / 2 | 10222.1 | 346.6 | 3468.9 | 79.00 | 93.35 | 16.30 GiB |
| 3+3 | 3 / 3 | 15070.1 | 328.3 | 3457.6 | 78.23 | 97.49 | 16.30 GiB |
| 4+4 | 4 / 4 | 19880.7 | 334.7 | 3598.8 | 78.65 | 102.86 | 16.30 GiB |

2+2 cuts DiT time 32.8% vs full-resolution 4-NFE (10.09 s vs 15.01 s), matching RH's reported
`-31.3%` DiT for 2+2.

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
- `bench_tiers.py` — sequential 1-Pass / 2+2 / 3+3 / 4+4 and `--rh-rollout` render benchmark + log parser

Remaining gaps vs RH: NVFP4-RHT16 tensor-core GEMM is sm_120/sm_121-only and unavailable on sm_89;
the RH file is decoded natively at `tela quantize` load time instead. Full-Hessian calibration
(`--capture-hessians` -> `--hessians`) is available in tela but was not run for this model, since it
requires the original PyTorch model and its calibration corpus. History-row Gaussian noise is
reproducible via hash-RNG, not bit-exact with RH's `torch.Generator`.
