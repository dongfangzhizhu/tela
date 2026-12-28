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

`convert_rh_to_tela.py` writes a self-contained `tela_w4a4_v1` checkpoint (1332 tensors,
11.77 GB) consumable by `tela render --checkpoint <abs path> --quant dit=w4a8`.

Encoding per block linear (tela `tela_w4a4.py`):
1. decode RH weights to float32 (`decode_linear`), swap halves for `wup -> mlp.fc1`
2. `c = H256(W) / 16`, per-row per-256-group scale `s = max(pmax/7, nmax/8)` in fp16,
   `q = clamp(rint(c/s), -8, 7)` stored two's complement, low nibble = even column
3. rank-32 residual LoRA (`lora_up/lora_down`, BF16) from `torch.svd_lowrank(W - W_hat)`
4. `smooth_scale = 1` (BF16); act-scale smoothing was tested and increased weight error
   (act stats come from a different base checkpoint)

Measured block-0 weight rel error (vs RH decoded): ~0.119-0.120 for all four linears,
rank-32 residual only improves to ~0.118-0.119 (residual is near white noise after the
RHT16 rotation), act-smooth makes it worse (0.128-0.148).

Tools:
- `rh_nvfp4.py` — NVFP4-RHT16 decoder + encode replica + TensorStore reader
- `verify_blocks0.py` — real-weight decode sanity on layer 0
- `tela_w4a4.py` — tela int4 (de)quantization, FWHT256, smooth helper
- `quant_eval.py` — conversion fidelity sweep on layer 0
- `convert_rh_to_tela.py` — full checkpoint converter (streaming safetensors writer)

Next: run `tela render --checkpoint <converted> --quant dit=w4a8 ...` smoke test on the
4090, then implement runtime direct-read (decode NVFP4-RHT16 at load time) and the
RH sampling / 2-pass / LBH-2D upscaler work items.
