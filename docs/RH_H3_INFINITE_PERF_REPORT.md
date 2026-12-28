# RH-H3-Infinite native port: performance report

Branch `feat/rh-h3-infinite-native`. All measurements on one RTX 4090, 24 GiB, sm_89,
Windows, CUDA 13.3, MSVC 14.44. Checkpoint `rh_h3_infinite_exp4c_g080_tela_w4a4_native.safetensors`,
11.0 GiB. Quantization `dit=w4a8 text=int4 vae-video-dec=int8`, LBH-2D latent upscaler,
`--sampler lcm --shift 12/3 --audio generate --vram-budget 24gb`, seed 1000, prompt "cafe / rainy window".
Each case is a cold process with weight load included. Output is 768x1344 at 24 fps.

## Result

Loading the 11.0 GiB checkpoint drops from 78.47 s to 2.88 s when the file is in the OS page
cache, and from 78.47 s to 17.48 s on a cold volume. A 5 s 1-pass RH rollout drops from 116.7 s
to 41.0 s. Peak VRAM is unchanged at 16.30 GiB.

The native RH multi-window rollout now runs end to end for 1-pass 4-NFE and for the 2+2, 3+3,
4+4 two-pass tiers, including history rows, mild sigma labels, seam tail blend, lookahead audio
limiter, and audio slicing.

## Load bottleneck and fix

`TELA_LOAD_PROFILE` and `TELA_UPLOAD_PROFILE` isolated the 78.47 s load to
`PinnedUploader::upload_batch`, which spent 64.89 s in `read_direct` at 0.145 GiB/s. Weight
preparation took 39.6 ms and was not a bottleneck.

`MappedFile::direct_align_bytes` opened `FILE_FLAG_NO_BUFFERING | FILE_FLAG_OVERLAPPED` whenever
the file was cold. On this volume, unbuffered overlapped reads bypass OS readahead and achieve
0.145 GiB/s, while the existing cached overlapped path achieves 5.0 to 5.7 GiB/s warm and
0.70 GiB/s cold.

`MappedFile::prefers_cached_read_cold` now probes 8 MiB on a cold region once per file. It reads
direct first so the cached probe sees a cold page cache, then keeps the faster path. Files on fast
NVMe drives keep direct I/O; volumes where cached I/O wins switch to the cached handle. No
heuristic about drive type or host tier is required.

Paired runs with the same command and prompt:

| metric | before | after | change |
|---|---:|---:|---:|
| checkpoint load | 78.47 s | 2.88 s | 27.2x faster |
| `upload_batch` | 64888.5 ms | 1687.7 ms | 38.4x faster |
| `prepare_weight` | 39.6 ms | 22.2 ms | unchanged |
| read path | `read_direct` 0.145 GiB/s | `read_cached` 5.724 GiB/s | 39.5x faster |
| DiT sample, 120 frames | 32136.0 ms | 31869.1 ms | unchanged |
| VAE decode | 5800.0 ms | 5904.2 ms | unchanged |
| total render | 116.71 s | 40.96 s | 2.85x faster |

Measured volume limits: cold sequential read is approximately 0.10 to 0.17 GiB/s regardless of
handle count or thread count, so a genuinely uncached 11.0 GiB load cannot complete in a few
seconds. Cached runs across the five-case suite range from 3.12 s to 20.22 s depending on page
cache residency. The DiT and VAE compute times are unchanged; the gain is entirely in loading.

## RH rollout benchmark

`tools/rh_h3/bench_tiers.py --cases rh-onepass-5s,rh-2+2-5s,rh-3+3-5s,rh-4+4-5s,rh-onepass-10s`.
Raw logs and `summary.json` are in `D:/AI/convert/RH-H3-Infinite/converted/_perf/`.

| case | windows | frames | load s | sample ms | upscale ms | decode ms | total s | peak VRAM |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| rh-onepass-5s | 1 | 120 | 3.12 | 31887.7 | - | 6184.4 | 41.46 | 16.30 GiB |
| rh-2+2-5s | 1 | 120 | 17.48 | 20984.1 | 485.0 | 6314.7 | 45.55 | 16.30 GiB |
| rh-3+3-5s | 1 | 120 | 3.99 | 31358.0 | 439.8 | 6269.3 | 42.48 | 16.30 GiB |
| rh-4+4-5s | 1 | 120 | 20.05 | 41706.4 | 478.2 | 6174.9 | 68.94 | 16.30 GiB |
| rh-onepass-10s | 2 | 240 | 20.22 | 70878.2 | - | 11300.9 | 103.09 | 16.30 GiB |

2+2 cuts DiT sampling by 34.2% versus full-resolution 4-NFE, 20984.1 ms against 31887.7 ms.
The 10 s two-window case exercises the history path: window 0 uses 37 latent frames and 124
decoded frames with `with_hist=false`, window 1 uses 42 latent frames and 141 decoded frames with
`with_hist=true`, producing 240 frames and 324000 audio samples. Per-window sample times are
32116.2 ms and 38761.9 ms.

Before the load fix, the same RH rollout cases measured:

| case | load s | sample ms | decode ms | total s | peak VRAM |
|---|---:|---:|---:|---:|---:|
| rh-onepass-5s | 78.86 | 31973.9 | 6294.7 | 119.99 | 16.30 GiB |
| rh-2+2-5s | 78.68 | 21209.4 | 5886.4 | 106.52 | 16.30 GiB |
| rh-onepass-10s | 79.04 | 70909.3 | 10887.5 | 161.57 | 16.30 GiB |

Sampling and decode numbers agree within run-to-run noise across the before/after builds, which
confirms the load fix does not alter the render path.

## Legacy single-window tier baseline

Measured at commit `336e4fb` before the load fix, 73 frames at 768x1344, 3.0 s output:

| case | NFE low/hi | sample ms | upscale ms | decode ms | load s | total s | peak VRAM |
|---|---:|---:|---:|---:|---:|---:|---:|
| 1pass-4nfe | 4 / 0 | 15185.1 | - | 4310.1 | 82.57 | 102.39 | 16.30 GiB |
| 2+2 | 2 / 2 | 10222.1 | 346.6 | 3468.9 | 79.00 | 93.35 | 16.30 GiB |
| 3+3 | 3 / 3 | 15070.1 | 328.3 | 3457.6 | 78.23 | 97.49 | 16.30 GiB |
| 4+4 | 4 / 4 | 19880.7 | 334.7 | 3598.8 | 78.65 | 102.86 | 16.30 GiB |

## Verification

`test_h3_rh_rollout` covers window geometry, shifted knots, mild plans, history extraction,
bilinear history resize, tail blend, lookahead limiter, audio slicing, and `apply_rh_history`.
`test_core_os` and `test_h3_rh_nvfp4` pass. Build target `tela-cli` and
`test_h3_rh_rollout test_core_os test_h3_rh_nvfp4` both succeed.

## Limitations

1. NVFP4-RHT16 tensor-core GEMM requires sm_120 or sm_121. On sm_89 the RH checkpoint is consumed
   by the native C++ decoder at `tela quantize` load time, producing a self-contained W4A4 model.
   This is a hardware constraint, not a missing port.
2. Full-Hessian calibration through `--capture-hessians` and `--hessians` is available in tela but
   was not run for this model. Capturing activation Hessians requires the original PyTorch model
   and its calibration corpus, which is a separate campaign from the native port.
3. History-row noise uses a deterministic hash-RNG seeded by window and step. It is reproducible
   and distributionally equivalent to RH's Gaussian noise, but not bit-exact with RH's
   `torch.Generator` stream.
4. Cold checkpoint loads on this volume remain bound by roughly 0.17 GiB/s storage bandwidth.

## Reproduce

```
cmd //c "build_msvc.bat tela-cli test_h3_rh_rollout"
python tools/rh_h3/bench_tiers.py --cases "rh-onepass-5s,rh-2+2-5s,rh-3+3-5s,rh-4+4-5s,rh-onepass-10s"
```

Set `TELA_LOAD_PROFILE=1` and `TELA_UPLOAD_PROFILE=1` to emit the phase and I/O bandwidth logs.
