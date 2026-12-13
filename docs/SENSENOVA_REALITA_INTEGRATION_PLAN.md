# SenseNova-Realita 集成评估与开发实施方案

> **结论：完全可以集成，且与 `tela` 现有 `MiniMax-H3` 栈的组件复用率高达 ~90%。**
>
> `SenseNova-Realita` 本质上是基于 **`MiniMax-H3` 架构**通过 Self-Gradient Forcing 蒸馏得到的**因果流式（Causal Streaming）4 步音视频同步数字人模型**。其 DiT 主干权重结构、Video VAE、Audio VAE、Qwen3-VL 编码器、像素/RoPE 约定均与 `tela` 现有 `h3` 实现 1:1 对齐；且 `tela` 底层已具备分片 Safetensors 加载（`Safetensors::load_index`）以及非方阵矩形稠密注意力（`tela::attn::attend` 的 `args.q/k/v` + `args.kv_rows` 路径）。真正需要新增的是 **Pre-RoPE KV Cache 机制、流式分块调度器（`StreamingPlan` / `RenoiseScheduler`）、流式音视频编解码封装**，以及面向消费级单卡（24 GB / 32 GB）的 **KV Cache 显存优化与量化链路**。

---

## 1. 可行性结论与架构复用矩阵

### 1.1 许可证与分发边界
- **代码许可**：`SenseNova-Realita` 仓库代码采用 **Apache-2.0** 协议，与 `tela` 集成无代码许可障碍。
- **权重分发**：官方权重（`sensenova/SenseNova-Realita-V1.0` BF16，以及社区 FP8/GGUF）独立托管在 Hugging Face / ModelScope，由用户自行下载并按标准 `--checkpoint` / `--vae` / `--audio-vae` / `--text-encoder` 传入，与 `tela` 现有 H3 用法一致。

### 1.2 核心组件 1:1 复用矩阵

| 模块 | SenseNova-Realita 上游实现 | `tela` 现有能力 | 复用比例 | 差异与增量工作 |
| :--- | :--- | :--- | :---: | :--- |
| **DiT 主干结构与权重** | `MiniMaxH3Transformer3DModel`（50 层、`hidden=3072`、`heads=24`、`head_dim=128`、QK-Norm、SwiGLU、三模态 AdaLN、`video_in=96`、`audio_in=32`、`text_dim=5120`、`token_refiner`、`proj_in`/`audio_proj_in`/`proj_out`/`audio_proj_out`） | `native/src/models/h3/dit*.cpp`、`dit_weights.cpp`、`dit_quantize.cpp` | **95%** | 权重格式完全一致；只需新增支持 Pre-RoPE KV Cache 的 Block 前向路径，而非重写 DiT |
| **矩形稠密注意力 Kernel** | 上游使用 Hopper FA3 + 4 卡序列并行（SP4）实现 `(Q_len, KV_len)` 无因果掩码双向注意力 | `native/src/kernels/attn/attn.cu`（`Input::normed` + `args.q/k/v` + `args.kv_rows`） | **95%** | **`tela::attn::attend` 已原生支持非方阵 `(rows, kv_rows)` 稠密注意力**（含 `mma_fp8`/`mma_int8`/`mma_fp4`），无需 Hopper/FA3，直接单卡运行 |
| **分片权重加载** | `transformer_realita/diffusion_pytorch_model.safetensors.index.json` | `native/src/core/safetensors.h` (`Safetensors::load_index`) | **100%** | 直接复用，只需补充 Realita 模型识别/探测规则与 `--family realita` 显式入口 |
| **文本 / 视觉编码器** | `Qwen3VLForConditionalGeneration`（`hidden_states[50]`、`<Picture 1>: <|vision_start|>...<|vision_end|>`、`<Audio 1>: `） | `native/src/models/qwen3vl/`、`models/h3/prompt_format.cpp` | **95%** | 复用参考图+全局提示词编码；仅补充纯文本分段动作提示词 `encode_text(motion_text)`（`tag=1`） |
| **Video VAE** | `AutoencoderKLMiniMaxH3`（24 ch、16× 空间、17 帧 = 5 latent、`_decode_clip` 7-latent→28 帧窗口） | `native/src/models/h3/video_vae.cpp`、`video_vae_encode.cpp` | **90%** | 复用单窗编解码 kernel；外层封装流式 `VideoDecoder`（7-latent 滑窗、步长 5、取 `[3:20]` 并与前窗 `[23:28]` 做 5 帧线性 `_blend`） |
| **Audio VAE** | `AutoencoderKLMiniMaxH3Audio`（32 kHz 立体声、32 ch latent、40 Hz、`hop_length=800`） | `native/src/models/h3/audio_vae.cpp` | **85%** | 复用编解码算子；外层封装 `AudioDecoder`（基于感受野 `context_latents` 滑动输出）与 `CausalAudioEncoder`（15 s 因果滑窗，供 `RefA2V`） |
| **物理常数与 RoPE 约定** | `FPS=24`、`FRAMES_PER_CHUNK=17`、`LATENTS_PER_CHUNK=5`、`PIXEL_MEAN=(0.485,0.456,0.406)`、`PIXEL_STD=(0.229,0.224,0.225)`、`_ROPE_FRAME_RESCALE=5/3`、`_ROPE_FRAMES_PER_LATENT=(1,4,4,4,4)`、`_ROPE_SPATIAL_SCALE=32`、`REFERENCE_NOISE_AUGMENTATION=0.999` | `native/src/models/h3/config.h`、`pack.cpp`、`geometry.cpp` | **100%** | 完全一致，直接复用或提取为共享常量 |
| **KV Cache + 流式调度** | `kv_cache.py`、`streaming.py`、`scheduler.py`、`pipeline.py` | `tela` 中尚无 | **0%（新增）** | 本次集成的核心增量代码（约 1500–2500 行 C++/CUDA） |

---

## 2. 核心架构差异与 1:1 复现规范

> 严格遵守 `AGENTS.md` 中的 **Strict 1:1 Model-Port Fidelity Law**：在引入任何量化或性能优化前，必须先在 **BF16 精度下** 与上游 PyTorch 实现逐张量对齐（Tokenizer → Qwen3-VL → 参考编码 → 每一 chunk 的 4 步去噪 + 1 步干净提交 → 流式 VAE 解码），绝不自造桥接层或修改调度器公式。

### 2.1 Pre-RoPE KV Cache 与 Post-Cache K-RoPE（最关键差异）
在 `SenseNova-Realita/sensenova_realita/models/transformer.py` 中，Attention 的计算顺序**不是**常规 LLM 的“先 RoPE 再存 KV”，而是：

1. 对当前输入 `hidden_states` 投影得到 `(Q, K, V)`；
2. 对 `Q` 和 `K` 分别做 **QK-RMSNorm**（`V` 不做 Norm）；
3. 将 **尚未施加 RoPE 的 `K`** 与 `V` 按 `current_key` 写入（或拼接至）本层 `KVCache`：
   - 去噪步（`update_cache=False`）：读取 `prefix_keys` 对应的历史 `(K_prefix, V_prefix)`，与当前 `(K_cur, V_cur)` 临时拼接；
   - 干净提交步（`update_cache=True`）：将干净的 `(K_cur, V_cur)` 持久化写入 `KVCache[current_key]`；
4. **在拼接完成后施加 RoPE**：
   - `Q` 使用当前 chunk 的 `position_ids` 施加 RoPE；
   - 完整的 `[K_prefix, K_cur]` 使用**本次前向动态计算好的 `full_position_ids`** 施加 RoPE；
5. 调用无因果掩码的矩形稠密注意力：`Attn(Q[M, H, D], K_rot[N, H, D], V_full[N, H, D])`，其中 `M = Q_len`，`N = prefix_len + Q_len`。

**为什么必须存 Pre-RoPE K？**
当生成的 chunk 编号超过 `media_rope_max_chunk_offset = 7` 或发生分段动作提示词（Motion Prompt）切换时，历史 chunk（包括 sink chunk、近期音视频 chunk、纯音频历史 chunk）的**时间轴 `position_ids` 会整体动态重映射（shift/clamp）**。若缓存了旋转后的 `K`，重映射后相对位置将出错，导致长视频画面崩坏或口型漂移。

**在 `tela` 中的零冗余落地方式**：
- 复用 `tela::attn::attend`（`native/src/kernels/attn/attn.cu`），走 `args.q / args.k / args.v` + `args.rows = M` + `args.kv_rows = N` + `plan.keys = Keys::all`；
- 只需在 `native/src/models/realita/kernels/` 中增加两个极轻量的融合 CUDA kernel：
  1. `qkv_qknorm_split`：从 `qkv` 分离并对 `Q`/`K` 做 RMSNorm，写出 `Q_normed`、`K_pre_rope`、`V`；
  2. `apply_rope_strided`：根据 `position_ids`（或预计算的 `cos/sin` 表）对 `Q`（长度 `M`）和组装后的 `K_full`（长度 `N`）就地施加 3D/1D RoPE。

### 2.2 `StreamingPlan`：Token 分区、驱逐与 RoPE 位置重映射
对应上游 `sensenova_realita/streaming.py` 与 `kv_cache.py`，每个 DiT Block 的 `KVCache` 按逻辑键（Slot Key）存储不同生命周期的 `(K_pre_rope, V)`：

| Slot Key | 生命周期 | 默认位置起点 | 说明 |
| :--- | :--- | :--- | :--- |
| `GLOBAL_KEY` (`"global"`) | 全程常驻 | `0` | 全局提示词 + 参考图/参考音频的 Qwen3-VL 文本-视觉特征 |
| `REFERENCE_KEY` (`"reference"`) | 全程常驻 | 紧随 `GLOBAL_KEY`（`Ref` 模态） | 参考图 VAE latent（`noise_aug=0.999`）+ 可选参考音频 latent（`RefA2VA`） |
| `prompt_key(segment)` | 分段替换 | `motion_prompt_origin = 20480` | 当前段落的动作/台词文本特征（仅在 **noisy 去噪步** 参与 attention；**clean 提交步不包含它**） |
| `chunk_key(c)` | Sink 常驻 + 滑窗保留 | `media_origin = 30000` 起按 chunk 偏移 | 音视频混合 chunk：`sink_chunk_num = 1`（首个 chunk 永久保留）+ 最近 `latest_chunk_num = 2` 个 chunk |
| `audio_chunk_key(c)` | 旧 chunk 降级保留 | 沿用原 chunk 时间槽位 | 当旧 chunk 滑出视频窗口时，**丢弃其视频 token，仅保留音频 token**，最多保留 `audio_latest_chunk_num = 7` 个 chunk |

**关键约束与边界公式（必须用 CPU 单元测试 1:1 校验）**：
- `num_frames` 必须满足 `num_frames == 17 * n + 5`（默认每 chunk 17 帧 = 5 个 video latent，末尾 5 帧用于最后一个 7-latent 解码窗口）；
- RoPE 钳位上限：`media_rope_max_chunk_offset = 7`，且必须满足 `media_rope_max_chunk_offset >= max_sinks + audio_latest_chunk_num - 1`；
- 位置偏移：当当前 `chunk_index > media_rope_max_chunk_offset` 时，窗口内所有历史 chunk 与当前 chunk 统一减去 `(chunk_index - media_rope_max_chunk_offset)` 的时间偏移，防止外推超出训练位置范围；
- 每个 chunk 结束调用 `finish_chunk(c)`：执行视频 token 驱逐与音频降级（`chunk_key(old)` → `audio_chunk_key(old)`），并在超过 `audio_latest_chunk_num` 时彻底释放旧音频 slot。

### 2.3 4 步 `RenoiseScheduler` 与干净 KV 提交步
对应上游 `sensenova_realita/scheduler.py` 与 `pipeline.py:572-619`：

- **时间步表**：默认 4 步去噪，视频 `video_shift = 5.0`，音频 `audio_shift = 3.0`，按 `sigma_shifted = shift * t / (1 + (shift - 1) * t)` 计算视频与音频独立 sigma。
- **单 chunk 推理循环（共 5 次 DiT 前向：4 次去噪 + 1 次干净提交）**：
  1. 初始化高斯噪声 `state`（`RefA2V` 模式下，`state.audio` 固定为真实驱动音频 latent，`sigma.audio = 0`）；
  2. 对 `step = 0 .. 3`：
     - 使用 `noisy_prefix_keys`（**包含** `prompt_key(segment)`），`update_cache = False`；
     - 预测速度 `v`，计算去噪预测 `x0 = state - sigma * v`；
     - 若不是最后一步，按 `next_sigma` 执行重加噪：`state = (1 - next_sigma) * x0 + next_sigma * fresh_noise`（`RefA2V` 仍保持 `state.audio` 不变）；
  3. **Clean KV Commit Pass（第 5 次前向）**：
     - 输入最终 `x0`，设 `sigma.video = 0`、`sigma.audio = 0`（对应 `t = 1.0`）；
     - 使用 `clean_prefix_keys`（**严格剔除** `prompt_key(segment)`！）；
     - 设 `update_cache = True`，将干净的 `(K_pre_rope, V)` 写入 `chunk_key(c)`；
     - 调用 `finish_chunk(c)` 完成驱逐与音频降级。

### 2.4 三种任务模式
| 任务模式 | 输入 | 生成模态 | 音频处理逻辑 |
| :--- | :--- | :--- | :--- |
| **`Ref2VA`** | 参考图 + 全局/分段文本 | 视频 + 音频 | 视频与音频联合 4 步去噪生成 |
| **`RefA2V`** | 参考图 + 驱动音频 + 文本 | 仅视频（音频驱动口型） | `CausalAudioEncoder`（15 s 因果滑窗）编码驱动音频；去噪全程固定 `state.audio` 且 `sigma.audio = 0` |
| **`RefA2VA`** | 参考图 + 参考音色音频 + 文本 | 视频 + 音频（克隆音色） | 参考音频编码后写入 `REFERENCE_KEY`；后续 chunk 音视频联合去噪生成 |

### 2.5 流式编解码器（恒定 O(1) 显存）
对应上游 `sensenova_realita/models/vae.py:161-338`：
- **流式 `VideoDecoder`**：
  - 缓存待解码 latent 队列；每凑齐 7 个 latent（首次 chunk + 前 2 个边界或后续步长 5）调用 H3 `_decode_clip` 输出 28 帧；
  - 截取核心 17 帧 `[3:20]`，其中前 5 帧与上一窗口保留的尾部 `[23:28]` 做线性权重融合 `_blend`；
  - 流结束调用 `finish()` 输出最后 5 帧尾段。无论生成 10 秒还是 24 小时，VAE 显存保持恒定。
- **流式 `AudioDecoder`**：
  - 精确计算 Audio VAE 各卷积/上采样/残差层的感受野半径 `context_latents`；
  - 每新到 1 个 chunk 的音频 latent，结合左侧 `context_latents` 与右侧前瞻上下文解码，仅输出稳定区间的 PCM 样本并裁剪历史缓冲。
- **因果 `CausalAudioEncoder`（仅 `RefA2V`）**：
  - 以 15 秒滑动窗口（与上游一致）增量编码输入驱动音频，避免一次性编码超长音频导致显存爆炸。

---

## 3. 单卡显存预算与量化策略（RTX 4090 24 GB / RTX 5090 32 GB）

上游官方配置面向 4×H100/H800（SP4 + BF16），而 `tela` 的核心优势是**消费级单卡高性能推理**。以下为精确显存账本：

### 3.1 KV Cache 显存精确计算（50 层、`heads=24`、`head_dim=128`）
每个 token 在 50 层的 K+V 总字节数为：
$$\text{bytes/token (BF16)} = 50 \times 2 \times 24 \times 128 \times 2 = 614{,}400\ \text{B} \approx 0.586\ \text{MB/token}$$

按默认窗口（`1 sink + 2 latest` 共 3 个完整音视频 chunk + 最多 7 个纯音频 chunk + Global/Ref/Motion Prompt ≈ 1.3k tokens）：

| 分辨率 | Patch / latent | 视频 token / chunk (5 latents) | 峰值 KV 长度 | BF16 KV 显存 | FP8 / INT8 KV 显存 |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **544p (`960×544`)** | `30 × 17 = 510` | `2,550` | `~9,000` | **~5.2 GB** | **~2.6 GB** |
| **768p (`1344×768`)** | `42 × 24 = 1,008` | `5,040` | `~16,500` | **~9.7 GB** | **~4.9 GB** |

### 3.2 单卡端到端显存配置推荐

| 目标硬件 | 推荐配置 | 权重显存 | KV Cache 显存 | 激活 + VAE 缓冲 | 峰值总显存 |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **80 GB (A100/H100/RTX Pro 6000)** | BF16 权重 + BF16 KV（Phase 4 基准对齐） | ~32 GB | ~9.7 GB (768p) | ~4 GB | **~46 GB** |
| **RTX 5090 (32 GB)** | NVFP4 / W4A8 权重 + BF16 KV (768p) | ~11–13 GB | ~9.7 GB | ~4 GB | **~25–27 GB** |
| **RTX 4090 (24 GB)** | W4A8 权重 + BF16 KV (544p) **或** FP8 KV (768p) | ~12–13 GB | ~4.9–5.2 GB | ~3.5 GB | **~20.5–21.5 GB** |
| **16 GB 卡（可选扩展）** | W4A8 权重 + Pinned Host KV Offload（利用 `tela` 现有 `PinnedUploader` / `Ring` 按层异步预取） | ~12 GB | ~0.4 GB (2 层双缓冲) | ~3 GB | **~15.5 GB** |

> **关键设计决定**：
> 1. **阶段隔离**：Phase 0–4 全程使用 **BF16 权重 + BF16 KV**（大显存卡或 offload 验证），先确保与官方 PyTorch 逐张量对齐；
> 2. **量化优先复用 `tela quantize`**：DiT 权重结构与 H3 完全一致，直接复用 `models/h3/dit_quantize.cpp` 导出 `W4A8 (int4)` / `NVFP4`，几乎零改动即可将权重从 32 GB 压到 11–13 GB；
> 3. **KV 显存优化**：在 Phase 5 为 `KVCache` 增加 `FP8 E4M3` 存储选项（Pre-RoPE `K` 与 `V` 均在 Norm 后或值域可控，逐 head/token scale 量化损失极小，直接把 768p KV 从 9.7 GB 砍半至 4.9 GB），使 RTX 4090 24 GB 可原生流畅跑 768p。

---

## 4. `tela` 目标模块与目录规划

遵循 `docs/CODING_STYLE.md` 的分层原则与 **Rule of Two**（不把流式状态机硬塞进离线 `models/h3/pipeline.cpp`，也不复制粘贴 H3 的权重/VAE/Qwen3-VL 代码）：

```text
native/src/models/realita/              # 新增：薄模型族，复用 h3/qwen3vl/attn 原语
├── config.h                            # Realita 专用默认常数（shift=5/3, origins=20480/30000, sink=1 等）
├── streaming_plan.h / .cpp             # StreamingPlan：chunk/segment 规划、position_ids 重映射、驱逐决策（纯 CPU 可测）
├── kv_cache.h / .cpp                   # 50 层 Pre-RoPE KVCache（GPU 存储、slot 增删、视频驱逐/音频降级、FP8 可选）
├── scheduler.h / .cpp                  # 4 步 RenoiseScheduler（video_shift=5.0, audio_shift=3.0, RefA2V 音频锁定）
├── streaming_vae.h / .cpp              # 流式 VideoDecoder（7-latent + 5f blend）、AudioDecoder、CausalAudioEncoder
├── dit_streaming.h / .cpp              # 复用 h3::DitWeights / Linear，实现 Pre-RoPE KV + Post-Cache RoPE + attn::attend 前向
├── kernels/
│   ├── rope_kv.cu / .cuh               # qkv_qknorm_split + apply_rope_strided + kv_gather_concat（含 FP8 打包/解包）
├── manifest.h / .cpp                   # 分段任务解析（global_prompt + segments[{motion_prompt, num_chunks}] + task 模式）
└── pipeline.h / .cpp                   # RealitaPipeline（Ref2VA / RefA2V / RefA2VA）与 models::realita::family() 注册

native/src/models/h3/                   # 最小化共享抽取（不破坏现有 H3 行为）
├── dit_weights.h / dit_weights.cpp     # 暴露权重加载供 realita 复用
├── video_vae.h / audio_vae.h           # 暴露单窗 _decode_clip 与 Audio VAE 感受野元数据
└── prompt_format.h / .cpp              # 复用参考图/参考音频模板，新增纯文本 encode_text(motion_text) 辅助

native/src/engine/
└── registry.cpp                        # 注册 models::realita::family()，支持自动探测与 --family realita

native/tests/
├── realita_streaming_plan_test.cpp     # CPU 单测：StreamingPlan / position_ids / finish_chunk / RenoiseScheduler 1:1 校验
├── realita_kernels_test.cu             # L0 GPU 单测：qkv_qknorm_split + apply_rope_strided + 矩形 attn::attend 数值 oracle
└── realita_vae_stream_test.cpp         # L0 GPU 单测：流式 VideoDecoder / AudioDecoder 与整段解码的数值一致性

scripts/
└── dump_realita_ref.py                 # 从 SenseNova-Realita 官方 PyTorch 导出中间张量，用于 Phase 4 逐张量对齐
```

### 模型自动探测策略（避免与普通 H3 冲突）
由于 Realita 与普通 MiniMax-H3 的 DiT 权重张量名与形状完全相同，探测规则必须清晰、无歧义：
1. **显式优先**：支持 `--family realita`（或 CLI/API 参数指定），始终无条件路由到 `realita`；
2. **自动探测**：检查 checkpoint 目录/文件名（如含 `realita`、`transformer_realita`）、同目录 `config.json` / safetensors `__metadata__`（`tela_family=realita` 或 Realita 配置字段），若命中则自动选择 `realita`；
3. **默认回退**：未命中时保持路由到现有 `h3`，确保 100% 向后兼容。

---

## 5. 分阶段实施路线图（Phase 0 → Phase 6）

每个阶段均设有**明确交付物与硬性通过门槛**，遵循 `CONTRIBUTING.md Step 2` 的本地门禁顺序。

### Phase 0：环境基线与参考张量导出脚本（1–2 天）
- **目标**：建立上游 PyTorch 黄金基准，确认权重加载链路打通。
- **任务**：
  1. 编写 `scripts/dump_realita_ref.py`，在 `SenseNova-Realita` 环境下运行 `examples/examples.json` 中的最小样例（如 544p、2 chunks、`Ref2VA` 和 `RefA2V` 各 1 个），固定随机种子并导出：
     - `global_prompt_embeds`、`motion_prompt_embeds`、`ref_video_latent`、`ref_audio_latent`；
     - 每个 chunk 的 `position_ids`、`noisy_prefix_keys`、`clean_prefix_keys`、每步去噪后的 `x0`、clean pass 后第 0/25/49 层的 `K_pre_rope/V` 统计值；
     - 流式解码输出的帧与音频 PCM。
  2. 验证 `tela::Safetensors` 直接加载 `transformer_realita/diffusion_pytorch_model.safetensors.index.json` 与 `models/h3/dit_weights.cpp` 的键名匹配情况（记录是否有 `model.` / `transformer.` 前缀差异）。
- **通过标准**：`Safetensors` 成功映射全部 50 层权重且无缺键/形状错误；黄金参考包导出完成。

### Phase 1：Pre-RoPE / Post-Cache RoPE CUDA Kernels 与矩形 Attention 验证（2–3 天）
- **目标**：打通单层 Attention 的 GPU 数据通路，零寄存器溢出、零数据竞争。
- **任务**：
  1. 实现 `native/src/models/realita/kernels/rope_kv.cu`：
     - `qkv_qknorm_split`（融合 QK-RMSNorm + 分离 `Q / K_pre_rope / V`）；
     - `kv_gather_and_rope`（按 `prefix_keys` 列表将各 slot 的 `K_pre_rope, V` 拼入连续临时缓冲，并对 `K_full` 与 `Q` 施加动态 `position_ids` RoPE）；
  2. 编写 L0 GPU 测试 `realita_kernels_test.cu`：覆盖非方阵 `(M=5200, N=16500)` 等真实形状，与 FP32 CPU/GPU 参考实现对比 `tela::attn::attend` 数值精度（`mma_int8_f16`、`mma_fp8`、`mma_int8`）。
- **通过标准**：
  - `realita_kernels_test` 通过（相对误差满足 BF16/FP8 阈值）；
  - `scripts/check_spills.py build --strict-hot` 报告 `0` 热溢出；
  - `racecheck.sh` 报告 `0` 共享内存竞争。

### Phase 2：`StreamingPlan`、`KVCache` 与 `RenoiseScheduler`（3–4 天）
- **目标**：1:1 移植流式调度与缓存生命周期逻辑，纯逻辑零偏差。
- **任务**：
  1. 实现 `streaming_plan.h/.cpp`：完整复现 `GLOBAL_KEY`、`REFERENCE_KEY`、`prompt_key(seg)`、`chunk_key(c)`、`audio_chunk_key(c)` 编排、RoPE 位置偏移与 `media_rope_max_chunk_offset` 钳位、以及 `num_frames == 17*n + 5` 校验；
  2. 实现 `kv_cache.h/.cpp`：50 层 slot 管理、视频 token 驱逐与音频降级（`finish_chunk`）、段落切换时替换 `prompt_key`；
  3. 实现 `scheduler.h/.cpp`：4 步 `RenoiseScheduler`（`video_shift=5.0`、`audio_shift=3.0`、重加噪、`RefA2V` 音频锁定 `sigma.audio=0`）。
  4. 编写 CPU 单元测试 `realita_streaming_plan_test.cpp`，模拟 20 个 chunk + 3 次分段提示词切换，逐项比对 Phase 0 导出的 `position_ids` 和 `prefix_keys` 序列。
- **通过标准**：20-chunk 模拟中所有 `position_ids`、slot 驱逐/降级时序与上游 Python **100% 比特级一致**。

### Phase 3：流式 `VideoDecoder` / `AudioDecoder` / `CausalAudioEncoder` 与纯文本编码（3–4 天）
- **目标**：打通 O(1) 显存流式音视频编解码与分段动作提示词编码。
- **任务**：
  1. 封装 `VideoDecoder`：基于 H3 Video VAE 的 7-latent 窗口解码，实现 `[3:20]` 切片、5 帧线性 `_blend`、以及 `finish()` 尾帧输出；
  2. 封装 `AudioDecoder`：按各层感受野 `context_latents` 滑动解码并输出连续 32 kHz 立体声 PCM；
  3. 封装 `CausalAudioEncoder`：15 秒滑窗因果编码，支持 `RefA2V` 长音频输入；
  4. 在 Qwen3-VL 侧暴露纯文本 `encode_text(motion_text)`（`tag=1`），用于分段动作提示词编码。
  5. 编写 L0 测试 `realita_vae_stream_test.cpp`，对照 Phase 0 导出的官方流式解码结果验证帧 PSNR/SSIM 与音频波形误差。
- **通过标准**：流式视频解码与上游逐帧对齐（PSNR > 45 dB in BF16）；音频波形无接缝爆音/相位跳变；连续解码 50 个 chunk 显存无增长。

### Phase 4：端到端 BF16 `RealitaPipeline` 与 1:1 逐张量对齐（4–5 天）
- **目标**：完成 `Ref2VA`、`RefA2V`、`RefA2VA` 三种模式的 BF16 端到端推理，严格满足 **1:1 Model-Port Fidelity Law**。
- **任务**：
  1. 实现 `dit_streaming.h/.cpp` 与 `pipeline.h/.cpp`；
  2. 注册 `models::realita::family()` 到 `native/src/engine/registry.cpp`；
  3. 支持基础 CLI 参数与 `--manifest <json>`（支持多段 `segments` 动作提示词切换）；
  4. 注入固定噪声，逐 chunk 对比 `tela` BF16 输出与 Phase 0 官方 PyTorch 参考张量。
- **通过标准**：
  - 相同初始噪声下，第 0、1、2 chunk 的 `x0` latent 余弦相似度 > 0.999；
  - 渲染出的 `.mp4` 通过人工 1:1 局部裁剪检查（眼睛、口型、手部、发丝、音画同步零缺陷）。

### Phase 5：单卡量化、FP8 KV Cache 与性能优化（4–6 天）
- **目标**：在消费级单卡（RTX 4090 24 GB / RTX 5090 32 GB）实现实时或准实时流式生成。
- **任务**：
  1. 验证 `tela quantize` 对 Realita DiT 导出 `W4A8 (int4)` 与 `NVFP4`，实测画质无退化；
  2. 为 `KVCache` 新增 **FP8 E4M3 存储模式**（按 head/token scale 量化存储，gather 时反量化并施加 RoPE），将 768p KV 显存从 9.7 GB 降至 4.9 GB；
  3. （可选）支持主机锁页内存 KV Offload（双缓冲异步预取）以适配 16 GB 显卡；
  4. 针对稳定态 chunk（chunk 窗口满载后 `M` 与 `N` 形状完全固定！）引入 **CUDA Graph 捕获**，消除 50 层 × 5 步的 CPU launch 开销；
  5. 使用 `nsys` / `ncu` + `docs/PERF_ENGINEERING.md` 规范做 Roofline 检查并记录 `[tela:perf]` 基线。
- **通过标准**：
  - RTX 4090 24 GB 成功稳定运行 544p（BF16 KV）与 768p（FP8 KV），无 OOM、无 VRAM 分页悬崖；
  - 量化后 1:1 局部裁剪画质与 BF16 基线无明显退化（无糊脸、无口型错位、无高频噪点）。

### Phase 6：增量输出、Server 流式接口与最终视觉门禁（3–4 天）
- **目标**：打通生产可用的 CLI、HTTP/WebSocket 流式输出与 WebUI。
- **任务**：
  1. 集成增量音视频封装（边生成 chunk 边写入分段 MP4 / FFmpeg pipe），避免长视频把所有 RGB 帧缓存在内存；
  2. 在 `tela serve` 中暴露 Realita 任务参数（`family=realita`、`task=ref2va|refa2v|refa2va`、`segments` 分段列表）；
  3. 同步更新 `webui/index.html`（支持中英文界面选择 Realita 模式、上传参考图/驱动音频、编辑分段动作提示词）；
  4. 执行完整 Pre-Merge Gates（`style_scan`、`perf_lint`、多架构 `86;89;120` `check_spills.py --strict-hot`、全部 CPU + L0 测试、以及 **Canonical Visual Gate**：打开真实 `.mp4` 与首/中/尾帧 1:1 局部裁剪人工核验）。
- **通过标准**：全套静态检查、单测、L0 GPU 测试与人工 1:1 视觉验收全部通过。

---

## 6. 关键风险、避坑清单与应对措施

| 编号 | 风险 / 易错点 | 后果 | 规避措施 |
| :---: | :--- | :--- | :--- |
| **R1** | **误将 RoPE 后的 `K` 存入 KV Cache** | 超过 `chunk 7` 或切段时位置编码错位，画面瞬间崩坏/撕裂 | 严格在 `K` 经过 QK-Norm 后、RoPE 前写入缓存；每次前向在 gather 后按当前 `full_position_ids` 统一旋转 |
| **R2** | **Clean KV Commit Pass 未剔除 `prompt_key(segment)`** | 历史 KV 污染，导致后续分段切换动作提示词失效或语义串扰 | 在 `StreamingPlan` 中严格区分 `noisy_prefix_keys`（含 motion prompt）与 `clean_prefix_keys`（不含 motion prompt），并写死在 CPU 单元测试中 |
| **R3** | **`RefA2V` 模式误对驱动音频加噪或更新 `state.audio`** | 口型与输入音频脱节、背景音失真 | 4 步去噪中强制 `sigma.audio = 0` 且每步重加噪仅作用于 `state.video`，`state.audio` 始终锁定为 `CausalAudioEncoder` 编码的真实音频 latent |
| **R4** | **帧数或 RoPE 钳位参数违反约束** | 流式 VAE 尾窗越界或位置 ID 负数/重叠 | 在入口处强制校验 `num_frames == 17 * n + 5` 与 `media_rope_max_chunk_offset >= max_sinks + audio_latest_chunk_num - 1` |
| **R5** | **单卡 24 GB 显存溢出（VRAM Paging Cliff）** | 推理掉速 10× 甚至 OOM | Phase 5 必须配套 W4A8/NVFP4 权重 + FP8 KV Cache，并在初始化时做精确显存预算打印与提前报错 |
| **R6** | **与普通 H3 模型探测冲突** | 误把普通 H3 当 Realita 跑（或反之）导致输出全噪点 | 优先尊重 `--family realita`，自动探测严格依赖目录/metadata 特征，绝不靠猜权重形状（二者形状相同） |
| **R7** | **过早优化或魔改架构** | 难以定位是算法 bug 还是量化误差 | 严格遵守 **BF16 1:1 对齐先行**（Phase 4 完成且逐张量通过后，再进入 Phase 5 量化与 CUDA Graph） |

---

## 7. 预估总工期与里程碑总览

- **总计约 3–4 周（单人全职开发节奏）**：
  - **第 1 周**：Phase 0 + Phase 1 + Phase 2（打通权重加载、Pre-RoPE/Post-Cache RoPE kernel、矩形 Attention、以及 1:1 对齐的流式调度器与 KV Cache）；
  - **第 2 周**：Phase 3 + Phase 4（完成流式音视频 VAE + 端到端 BF16 `Ref2VA`/`RefA2V`/`RefA2VA` 逐张量对齐）；
  - **第 3 周**：Phase 5（W4A8/NVFP4 权重 + FP8 KV Cache + 稳定态 CUDA Graph，拿下单卡 RTX 4090/5090 性能目标）；
  - **第 4 周**：Phase 6（增量封装、`tela serve` + WebUI 联动、全套门禁与 1:1 视觉验收）。
