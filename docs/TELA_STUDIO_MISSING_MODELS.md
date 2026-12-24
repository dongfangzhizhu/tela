# Tela Studio 缺失模型清单（统一工作台 · Tela Studio v0.5.8）

> 数据来源：`GET /api/status` 的 `models.catalog`（2026-12-24 抓取）。模型目录：`C:\AI_Models\minimaxnative\models`。
>
> 当前已安装 **12 / 44** 项，缺失 **32** 项（缺失总体积约 **262.0 GB**）。核心出片链路已可用：
> `core_ready=true`、`ready_for_image=true`、`ready_for_video=true`、`ready_for_swap=true`、`ready_for_relayvsr_x2=true`、`ready_for_upscale=true`。
>
> 本机为 **RTX 4090（Ada · 24 GB）**：**NVFP4 系列仅支持 RTX 50 系（Blackwell）**，本机不适用；通用的 **INT4（W4A8）** 与 **INT8** 模型可直接使用。

## 一、补全后能解锁什么

| 当前状态 | 缺失项 | 补齐后获得 |
|---|---|---|
| `has_preview_taeh3=false` | `taeh3_preview_int8`（9.9 MB） | 实时多帧预览解码 |
| `ready_for_relayvsr_x4=false` | `relayvsr_x4_dit` + `relayvsr_x4_vae` | RelayVSR ×4 原生 4 倍超分 |
| `ready_for_seedvr2_3b=false` | `seedvr2_3b_dit`（SeedVR2 EMA VAE 已装） | SeedVR2 3B 质感超分 |
| `ready_for_latent_upscaler=false` | 任一潜空间二采放大器（3D-Conv / LMS v0.1 / TaoMate） | 潜空间二次采样放大 |
| `ready_for_controlnet=false` | `controlnet_union_v2_int8` | 深度 / 姿态 / 边缘控制 |
| `has_viggle_remake_swap=false`<br>`has_viggle_remake_edit=false` | Viggle Remake 换人 / 编辑底座（INT4 或 INT8 一套） | Viggle Remake 6 步换人 / 视频编辑 |

## 二、P0 · 推荐立即补全（小体积、收益直接，合计约 15.8 GB）

| 模型名称（ID） | 功能 | 大小 | 下载地址 | 存放位置（相对 `models` 目录） |
|---|---|---:|---|---|
| `taeh3_preview_int8`<br>TAEH3 实时多帧预览解码器 (INT8 · 9.9MB) | TAEH3 实时多帧预览解码器（9.9 MB），自动认出 vae_approx 目录，用于快速预览 | 0.01 GB | [hf-mirror](https://hf-mirror.com/sfumato-ai/TAEH3/resolve/main/taeh3_decoder_int8.safetensors) | `vae_approx/taeh3_decoder_int8.safetensors` |
| `lora_reframe_h3_v1`<br>ReFrameVideo 视频扩画幅与局部救片 LoRA (Ref2VA) | ReFrameVideo 视频扩画幅 / 局部救片 LoRA（Ref2VA），需叠挂 Pika Ref2VA 6 步 | 0.56 GB | [ModelScope](https://modelscope.cn/models/VoidEclipseAI/ReFrameVideo-LoRA/resolve/master/ReFrameVideo-H3-LoRA-v1.safetensors) | `loras/ReFrameVideo-H3-LoRA-v1.safetensors` |
| `lora_lightx2v_fl2va_8step`<br>LightX2V 8 步文生/首尾帧加速 LoRA (官方首推) | LightX2V 8 步文生 / 首尾帧加速 LoRA（官方首推），euler + shift 6/3 | 1.96 GB | [ModelScope](https://modelscope.cn/models/Comfy-Org/MiniMax-H3/resolve/master/loras/minimax_h3_fl2v_turbo_8step_v1.0_comfyui_bf16.safetensors) | `loras/minimax_h3_fl2v_turbo_8step_v1.0_comfyui_bf16.safetensors` |
| `lora_pika_fl2va_6step`<br>Pika Flex 6 步文生视频加速 LoRA | Pika Flex 6 步文生视频加速 LoRA，配合 FL2VA 底座 | 1.96 GB | [ModelScope](https://modelscope.cn/models/Comfy-Org/MiniMax-H3/resolve/master/loras/pika_h3_flex_fl2va_v1_bf16.safetensors) | `loras/pika_h3_flex_fl2va_v1_bf16.safetensors` |
| `lora_anyflow2_ref2va_4step`<br>AnyFlow 2.0 4步连续轨 LoRA (Ref2VA · Apache-2.0) | AnyFlow 2.0 4 步连续轨 LoRA（Ref2VA，Apache-2.0，NVIDIA 官方 4 步蒸馏，shift 12/3） | 2.59 GB | [hf-mirror](https://hf-mirror.com/sfumato-ai/AnyFlow2-H3-safetensors/resolve/main/anyflow2_h3_ref2va_33b_4step_bf16.safetensors) | `loras/anyflow2_h3_ref2va_33b_4step_bf16.safetensors` |
| `lora_anyflow2_t2va_4step`<br>AnyFlow 2.0 4步连续轨 LoRA (T2VA · Apache-2.0) | AnyFlow 2.0 4 步连续轨 LoRA（T2VA，Apache-2.0） | 2.59 GB | [hf-mirror](https://hf-mirror.com/sfumato-ai/AnyFlow2-H3-safetensors/resolve/main/anyflow2_h3_t2va_33b_4step_bf16.safetensors) | `loras/anyflow2_h3_t2va_33b_4step_bf16.safetensors` |
| `latent_upscaler_3d_conv`<br>H3 3D-Conv v1 潜空间二采放大器 (BF16) | H3 3D-Conv v1 潜空间二采放大器（BF16），与 LMS v0.1 二选一 | 0.64 GB | [hf-mirror](https://hf-mirror.com/LBH-123-AI/Minimax_h3_latent_Upscaler/resolve/main/minimax_h3_latent_upscaler_3d_conv_v1/minimax_h3_latent_upscaler_3d_conv_v1_bf16.safetensors) | `latent_upscale_models/minimax_h3_latent_upscaler_3d_conv_v1_bf16.safetensors` |
| `latent_upscaler_lms_v01`<br>H3 LMS v0.1 锐度潜空间二采放大器 (FP16) | H3 LMS v0.1 锐度潜空间二采放大器（FP16），与 3D-Conv 二选一 | 0.64 GB | [hf-mirror](https://hf-mirror.com/Alissonerdx/Minimax-H3-ComfyUI/resolve/main/latent_upscaler/h3_upscaler_lms_v0.1.safetensors) | `latent_upscale_models/h3_upscaler_lms_v0.1.safetensors` |
| `video_vae_fp16`<br>3D 视频独立编码/无损解码 VAE (FP16 · 可选) | 3D 视频独立编码 / 无损解码 VAE 的 FP16 高精度版（当前用 INT8 版，可选高质量替换） | 4.80 GB | [ModelScope](https://modelscope.cn/models/Comfy-Org/MiniMax-H3/resolve/master/vae/minimax_h3_video_vae_fp16.safetensors) | `vae/minimax_h3_video_vae_fp16.safetensors` |

## 三、P1 · 按功能模块补齐（合计约 41.2 GB，Viggle 取 INT4 两件套口径）

| 模型名称（ID） | 功能 | 大小 | 下载地址 | 存放位置（相对 `models` 目录） |
|---|---|---:|---|---|
| `relayvsr_x4_dit`<br>RelayVSR ×4 原生 4倍超分模型 (INT8 ConvRot) | RelayVSR ×4 原生 4 倍超分模型（INT8 ConvRot），需与 ×4 Flash VAE 配套 | 4.81 GB | [hf-mirror](https://hf-mirror.com/Comfy-Org/RelayVSR/resolve/main/diffusion_models/relayvsr_x4_int8_convrot.safetensors) | `diffusion_models/relayvsr_x4_int8_convrot.safetensors` |
| `relayvsr_x4_vae`<br>RelayVSR ×4 Flash 解码器 VAE (FP32) | RelayVSR ×4 Flash 解码器 VAE（FP32，122 MB），与 ×4 DiT 成套 | 0.12 GB | [hf-mirror](https://hf-mirror.com/Comfy-Org/RelayVSR/resolve/main/vae/relayvsr_flash_vae_x4_fp32.safetensors) | `vae/relayvsr_flash_vae_x4_fp32.safetensors` |
| `seedvr2_3b_dit`<br>SeedVR2 3B 质感超分模型 (INT8 ConvRot) | SeedVR2 3B 质感超分模型（INT8 ConvRot），需搭配已安装的 SeedVR2 EMA VAE | 3.22 GB | [hf-mirror](https://hf-mirror.com/Comfy-Org/SeedVR2/resolve/main/diffusion_models/seedvr2_3b_int8_convrot.safetensors) | `diffusion_models/seedvr2_3b_int8_convrot.safetensors` |
| `latent_upscaler_taomate_refvsr`<br>TaoMate-RefVSR 2K 潜空间放大器 (BF16) | TaoMate-RefVSR 2K 潜空间放大器（BF16），tela v0.5.24+ 1~2 步 | 1.38 GB | [hf-mirror](https://hf-mirror.com/TaoLiveAIGC/TaoMate-RefVSR/resolve/main/upsampler.safetensors) | `latent_upscale_models/taomate_refvsr_upsampler.safetensors` |
| `lora_taomate_refvsr_adapter`<br>TaoMate-RefVSR 2K Adapter LoRA (BF16) | TaoMate-RefVSR 2K Adapter LoRA（BF16），配套 Ref2VA 底座 | 2.48 GB | [hf-mirror](https://hf-mirror.com/TaoLiveAIGC/TaoMate-RefVSR/resolve/main/adapter.safetensors) | `loras/taomate_refvsr_adapter.safetensors` |
| `controlnet_union_v2_int8`<br>MiniMax-H3 Fun ControlNet-Union v2 剪枝版 (INT8 ConvRot) | MiniMax-H3 Fun ControlNet-Union v2 剪枝版（INT8 ConvRot），深度 / 姿态 / 边缘控制，仅兼容 INT8/BF16 视频底座 | 4.22 GB | [ModelScope](https://modelscope.cn/models/Comfy-Org/MiniMax-H3/resolve/master/model_patches/minimax_h3_fun_controlnet_union_2.0_pruned_int8_convrot.safetensors) | `model_patches/minimax_h3_fun_controlnet_union_2.0_pruned_int8_convrot.safetensors` |
| `adapter_pih3_4step_dwd`<br>pi-H3 1.5 4步 DWD 免解码适配器 | pi-H3 1.5 4 步 DWD 免解码适配器，配合 FL2VA INT8 + piflow 4 步 | 1.40 GB | [hf-mirror](https://hf-mirror.com/Lakonik/pi-H3/resolve/main/pi_h3_1_5_4step_dwd_adapter_int8_convrot.safetensors) | `loras/pi_h3_1_5_4step_dwd_adapter_int8_convrot.safetensors` |
| `dit_viggle_remake_swap_int4`<br>Viggle Remake 6步换人底座 (INT4 · 全通用轻量) | Viggle Remake 6 步换人底座 INT4，全显卡通用轻量版 | 11.78 GB | [hf-mirror](https://hf-mirror.com/sfumato-ai/Viggle-Remake-INT4/resolve/main/dit/viggle-remake-swap-int4.safetensors) | `diffusion_models/viggle-remake-swap-int4.safetensors` |
| `dit_viggle_remake_edit_int4`<br>Viggle Remake 6步视频编辑底座 (INT4 · 全通用轻量) | Viggle Remake 6 步视频编辑底座 INT4，支持 --pins | 11.78 GB | [hf-mirror](https://hf-mirror.com/sfumato-ai/Viggle-Remake-INT4/resolve/main/dit/viggle-remake-edit-int4.safetensors) | `diffusion_models/viggle-remake-edit-int4.safetensors` |
| `dit_viggle_remake_swap_int8`<br>Viggle Remake 6步换人底座 (INT8) | Viggle Remake 6 步换人底座 INT8（tela v0.4.19+） | 19.53 GB | [hf-mirror](https://hf-mirror.com/Viggle/Viggle-Remake/resolve/main/int8/viggle_remake_swap_pruned_int8_convrot.safetensors) | `diffusion_models/viggle_remake_swap_pruned_int8_convrot.safetensors` |
| `dit_viggle_remake_edit_int8`<br>Viggle Remake 6步视频编辑底座 (INT8) | Viggle Remake 6 步视频编辑底座 INT8 | 19.53 GB | [hf-mirror](https://hf-mirror.com/Viggle/Viggle-Remake/resolve/main/int8/viggle_remake_edit_pruned_int8_convrot.safetensors) | `diffusion_models/viggle_remake_edit_pruned_int8_convrot.safetensors` |

> Viggle Remake 说明：`swap` 与 `edit` 是两类不同任务，需要哪类装哪类；同一类在 INT4 / INT8 中**只需选一套**。
> RTX 4090 推荐 **INT4**（11.78 GB，显存更省）；INT8（19.53 GB）为备选，不要与 INT4 重复安装。
> TaoMate-RefVSR 需 `latent_upscaler_taomate_refvsr` 与 `lora_taomate_refvsr_adapter` **成套安装**。
> RelayVSR ×4 需 `relayvsr_x4_dit` 与 `relayvsr_x4_vae` **成套安装**。

## 四、P2 · 可选升级 / 替代（已有可用版本，合计约 86.1 GB）

| 模型名称（ID） | 功能 | 大小 | 下载地址 | 存放位置（相对 `models` 目录） |
|---|---|---:|---|---|
| `qwen3vl_int4`<br>Qwen3-VL 32B 文本编码器 (INT4 W4A8 · 轻量首推) | Qwen3-VL 32B 文本编码器 4-bit 轻量版（W4A8），体积比现用 INT8 减半，RTX 30/40/50 通用 | 14.73 GB | [hf-mirror](https://hf-mirror.com/sfumato-ai/MiniMax-H3-INT4/resolve/main/text_encoders/qwen3vl_32b_minimax_h3_int4.safetensors) | `text_encoders/qwen3vl_32b_minimax_h3_int4.safetensors` |
| `dit_ref2va_int4`<br>Ref2VA 换人/多参主模型 (通用 INT4 · W4A8) | Ref2VA 换人 / 多参考主模型通用 INT4（W4A8）轻量版，6–24 GB 显存可跑，替代现用 INT8 省显存 | 11.77 GB | [hf-mirror](https://hf-mirror.com/sfumato-ai/MiniMax-H3-INT4/resolve/main/dit/minimax-h3-ref2va-int4.safetensors) | `diffusion_models/minimax-h3-ref2va-int4.safetensors` |
| `dit_fl2va_int4`<br>FL2VA 文生/首尾帧主模型 (通用 INT4 · W4A8) | FL2VA 文生 / 首尾帧主模型通用 INT4（W4A8）轻量版，24 GB 卡约 15–25 秒 | 11.78 GB | [hf-mirror](https://hf-mirror.com/sfumato-ai/MiniMax-H3-INT4/resolve/main/dit/minimax-h3-fl2va-int4.safetensors) | `diffusion_models/minimax-h3-fl2va-int4.safetensors` |
| `dit_image_int4`<br>H3-Image 原生 16MP 生图底座 (通用 INT4 · W4A8) | H3-Image 原生 16MP 生图底座通用 INT4 版，6 步 PDD 出图 | 11.79 GB | [hf-mirror](https://hf-mirror.com/sfumato-ai/MiniMax-H3-INT4/resolve/main/dit/minimax-h3-image-int4.safetensors) | `diffusion_models/minimax-h3-image-int4.safetensors` |
| `dit_fasth3_omni_int8`<br>FastH3 Omni 8步 PDD 全能底座 (INT8) | FastH3 Omni 8 步 PDD 全能底座（INT8），32-bin 蒸馏音视频双头，euler + 8 步 + CFG 1 免 LoRA | 20.69 GB | [hf-mirror](https://hf-mirror.com/FastVideo/FastH3-Omni-Comfy/resolve/main/diffusion_models/fasth3_omniref_8step_pruned_int8_convrot.safetensors) | `diffusion_models/fasth3_omniref_8step_pruned_int8_convrot.safetensors` |
| `seedvr2_7b_sharp_dit`<br>SeedVR2 7B Sharp 旗舰高清超分 (FP16 / 即时 INT8) | SeedVR2 7B Sharp 旗舰高清超分（FP16，加载时自动即时量化为 INT8） | 15.35 GB | [hf-mirror](https://hf-mirror.com/Comfy-Org/SeedVR2/resolve/main/diffusion_models/seedvr2_7b_sharp_fp16.safetensors) | `diffusion_models/seedvr2_7b_sharp_fp16.safetensors` |

> 现有文本编码器 `qwen3vl_int8`（27.1 GB）与 INT8 主模型均已就绪；`qwen3vl_int4`、`dit_*_int4`、`dit_fasth3_omni_int8` 属于「更省显存 / 更快 / 不同风格」的可选替代，不是必需。

## 五、RTX 50 系（Blackwell）专用 NVFP4 —— 本机 4090 不适用（合计约 79.8 GB）

> 以下模型依赖 Blackwell 原生 FP4 指令，在 RTX 4090 上无法运行或没有意义，仅列出供其他机器参考。

| 模型名称（ID） | 功能 | 大小 | 下载地址 | 存放位置（相对 `models` 目录） |
|---|---|---:|---|---|
| `qwen3vl_nvfp4_awq`<br>Qwen3-VL 32B 文本编码器 (NVFP4 AWQ · 50系极速) | Qwen3-VL 32B 文本编码器 NVFP4-AWQ 版，仅 RTX 50 系可用 | 15.69 GB | [ModelScope](https://modelscope.cn/models/Comfy-Org/MiniMax-H3/resolve/master/text_encoders/qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors) | `text_encoders/qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors` |
| `dit_ref2va_nvfp4`<br>Ref2VA 换人/多参主模型 (Blackwell NVFP4) | Ref2VA 换人 / 多参考主模型，Blackwell NVFP4 原生 FP4，仅 RTX 50 系 | 12.83 GB | [hf-mirror](https://hf-mirror.com/sfumato-ai/MiniMax-H3-NVFP4/resolve/main/dit/minimax-h3-ref2va-nvfp4.safetensors) | `diffusion_models/minimax-h3-ref2va-nvfp4.safetensors` |
| `dit_fl2va_nvfp4`<br>FL2VA 文生/首尾帧主模型 (Blackwell NVFP4) | FL2VA 文生视频 / 首尾帧主模型，Blackwell NVFP4，仅 RTX 50 系 | 12.83 GB | [hf-mirror](https://hf-mirror.com/sfumato-ai/MiniMax-H3-NVFP4/resolve/main/dit/minimax-h3-fl2va-nvfp4.safetensors) | `diffusion_models/minimax-h3-fl2va-nvfp4.safetensors` |
| `dit_image_nvfp4`<br>H3-Image 原生 16MP 生图底座 (Blackwell NVFP4) | H3-Image 原生 16MP 生图底座，Blackwell NVFP4，仅 RTX 50 系 | 12.84 GB | [hf-mirror](https://hf-mirror.com/sfumato-ai/MiniMax-H3-NVFP4/resolve/main/dit/minimax-h3-image-nvfp4.safetensors) | `diffusion_models/minimax-h3-image-nvfp4.safetensors` |
| `dit_viggle_remake_swap_nvfp4`<br>Viggle Remake 6步换人底座 (NVFP4 · 50系极速) | Viggle Remake 6 步换人底座 NVFP4，仅 RTX 50 系 | 12.83 GB | [hf-mirror](https://hf-mirror.com/sfumato-ai/Viggle-Remake-NVFP4/resolve/main/dit/viggle-remake-swap-nvfp4.safetensors) | `diffusion_models/viggle-remake-swap-nvfp4.safetensors` |
| `dit_viggle_remake_edit_nvfp4`<br>Viggle Remake 6步视频编辑底座 (NVFP4 · 50系极速) | Viggle Remake 6 步视频编辑底座 NVFP4，仅 RTX 50 系 | 12.83 GB | [hf-mirror](https://hf-mirror.com/sfumato-ai/Viggle-Remake-NVFP4/resolve/main/dit/viggle-remake-edit-nvfp4.safetensors) | `diffusion_models/viggle-remake-edit-nvfp4.safetensors` |

## 六、下载与存放说明

1. **存放路径**：把文件放到 `C:\AI_Models\minimaxnative\models\<category>\<filename>`（表格最后一列已给出相对路径），文件名保持与 `filename` 一致。
   - `taeh3_preview_int8` 会被自动识别在 `vae_approx\` 或 `vae\` 目录。
   - 部分文件远端文件名与本地期望名不同：例如 `latent_upscaler_taomate_refvsr` 远端是 `upsampler.safetensors`，落地请命名为 `taomate_refvsr_upsampler.safetensors`；`lora_taomate_refvsr_adapter` 远端是 `adapter.safetensors`，落地命名为 `taomate_refvsr_adapter.safetensors`。
   - 只需把**单个权重文件**放到目标目录即可；目录结构与文件名会被 Studio 的模型扫描器自动识别，放好后刷新页面（重新打开 Studio 或点模型管理刷新）即可，无需重启。
2. **下载地址规则**：有 ModelScope 仓库的优先给 ModelScope 直链 `https://modelscope.cn/models/<repo>/resolve/master/<path>`；ModelScope 没有的给 hf-mirror 直链 `https://hf-mirror.com/<repo>/resolve/main/<path>`。
3. **一键下载脚本**（推荐，支持断点续传、自动选源、按优先级集合下载）：

```bat
:: 查看缺失清单（实时读取 /api/status）
C:\Users\Administrator\miniconda3\python.exe D:\AI\convert\minimaxnative\tools\download_studio_models.py --list

:: 先补 P0 小体积增强（约 15.8 GB）
C:\Users\Administrator\miniconda3\python.exe D:\AI\convert\minimaxnative\tools\download_studio_models.py --set p0

:: 按功能模块补 P1（约 41.2 GB，Viggle 两套 INT4 都在内）
C:\Users\Administrator\miniconda3\python.exe D:\AI\convert\minimaxnative\tools\download_studio_models.py --set p1

:: 只下某几个模型
C:\Users\Administrator\miniconda3\python.exe D:\AI\convert\minimaxnative\tools\download_studio_models.py relayvsr_x4_dit relayvsr_x4_vae seedvr2_3b_dit

:: 只预览下载地址，不实际下载
C:\Users\Administrator\miniconda3\python.exe D:\AI\convert\minimaxnative\tools\download_studio_models.py --set p1 --dry-run
```

   也可直接用 `curl.exe`（Windows 自带）下载单个文件，例如：

```bat
curl.exe -L -C - -o "C:\AI_Models\minimaxnative\models\vae_approx\taeh3_decoder_int8.safetensors" "https://hf-mirror.com/sfumato-ai/TAEH3/resolve/main/taeh3_decoder_int8.safetensors"
```

4. **体积提醒**：D 盘当前剩余约 300 GB，P0 + P1 约 56.9 GB；若还要补 P2（86.1 GB），请预留 80–100 GB 余量。`--all` 默认**不包含** NVFP4 模型。

## 七、已安装基线（12 项，供对照）

| 模型 ID | 名称 | 大小 | 文件 |
|---|---|---:|---|
| `qwen3vl_int8` | Qwen3-VL 32B 多模态文本编码器 (INT8 ConvRot) | 27.10 GB | `text_encoders/qwen3vl_32b_minimax_h3_int8_convrot.safetensors` |
| `video_vae_int8` | 3D 视频编解码器 VAE (INT8 · 无缝羽化) | 2.40 GB | `vae/minimax_h3_video_vae_int8_convrot.safetensors` |
| `audio_vae_fp32` | BigVGAN 32kHz 立体声音频 VAE | 0.50 GB | `vae/minimax_h3_audio_vae_fp32.safetensors` |
| `image_vae_2d` | Ostris 2D 高清生图专用 VAE | 1.11 GB | `vae/ostris_h3_image_vae_fp16.safetensors` |
| `dit_singularity_int8` | Singularity v1.3 换人增强底座 (INT8 · 魔搭直连) | 21.00 GB | `diffusion_models/Minimax-h3_Singularity_ref2va_Pruned_v1.3_int8.safetensors` |
| `dit_ref2va_int8` | 官方 Ref2VA 剪枝原版底座 (INT8 · 魔搭直连) | 21.00 GB | `diffusion_models/minimax_h3_ref2va_pruned_int8_convrot.safetensors` |
| `dit_fl2va_int8` | 官方 FL2VA 剪枝原版底座 (INT8 · 魔搭直连) | 21.00 GB | `diffusion_models/minimax_h3_fl2va_pruned_int8_convrot.safetensors` |
| `lora_pika_ref2va_6step` | Pika Flex 6 步极速换人/图生 LoRA | 1.96 GB | `loras/pika_h3_flex_ref2va_v1_bf16.safetensors` |
| `lora_codecopsd` | CodecOPSD 换人参考 Token 裁剪加速器 | 2.60 GB | `loras/codecopsd_minimax_h3_ref2va.safetensors` |
| `relayvsr_x2_dit` | RelayVSR ×2 极速超分模型 (INT8 ConvRot) | 4.81 GB | `diffusion_models/relayvsr_x2_lightx2v_int8_convrot.safetensors` |
| `relayvsr_x2_vae` | RelayVSR ×2 Flash 解码器 VAE (FP32) | 0.12 GB | `vae/relayvsr_flash_vae_x2_fp32.safetensors` |
| `seedvr2_ema_vae` | SeedVR2 3D EMA VAE 解码器 (FP16) | 0.48 GB | `vae/seedvr2_ema_vae_fp16.safetensors` |
