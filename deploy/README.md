# tela — MiniMax H3 本地部署包

`tela.exe`（C++20 / CUDA 原生推理）+ 权重 + 内置 WebUI 的免 Python 部署目录。
双击 `start.bat` 即可启动，浏览器打开 `http://<本机IP>:8080/` 使用。

---

## 1. 目录结构

```
C:\AI_Models\minimaxnative\
  tela.exe                主程序（内置 HTTP 服务 + WebUI 静态托管）
  h3.dll                  引擎实现
  tela_w4a4.dll           W4A4 量化内核（部分 checkpoint 需要）
  start.bat               一键启动脚本（GBK 编码，Windows 中文控制台）
  allow-firewall.bat      放行 8080 入站（首次局域网访问前运行一次，需管理员）
  README.md               本文件
  webui\                  WebUI 静态资源（index.html / app.js / app.css / i18n.js / favicon.svg）
  assets\
    qwen2-tokenizer\      Qwen3-VL 分词器（vocab.json / merges.txt / tokenizer_config.json）
    h3-act-scales.safetensors
    h3-image-act-scales.safetensors
  models\                 权重根目录（TELA_MODELS）
    diffusion_models\     minimax_h3_ref2va_pruned_int8_convrot.safetensors
                          minimax_h3_image_pruned_w4a8.safetensors
    text_encoders\        qwen3vl_32b_minimax_h3_int8_convrot.safetensors
    vae\                  minimax_h3_video_vae_int8_convrot.safetensors
                          minimax_h3_audio_vae_fp32.safetensors
                          ostris_h3_image_vae_fp16.safetensors
    loras\                codecopsd_minimax_h3_ref2va.safetensors（codec ref LoRA）
                          pika_h3_flex_ref2va_v1_bf16.safetensors
  output\                 渲染产物输出目录（TELA_OUTPUT_DIR）
  cache\                  权重/计划缓存（TELA_CACHE）
```

`webui\` 与 `assets\qwen2-tokenizer\` 必须是相对 `tela.exe` 的这两个位置，程序按此顺序查找，
不需要任何额外参数。若想放到别处，用 `--webui-dir <dir>` 覆盖。

---

## 2. 快速开始

1. 双击 `start.bat`。
2. 控制台会打印监听地址、局域网地址和 checkpoint；权重加载期间（数十秒到数分钟）WebUI 已经可以访问，状态卡片会显示加载进度。
3. 浏览器自动打开 `http://127.0.0.1:8080/`。

局域网内其他设备直接访问控制台打印的 **局域网** 地址即可（首次需放行防火墙，见第 4 节）。

---

## 3. 启动参数

脚本第一个参数如果是 `host:port`，就作为监听地址；其余参数原样透传给 `tela serve`。

```bat
start.bat                              :: 默认 0.0.0.0:8080，局域网可访问
start.bat 192.168.1.10:9000            :: 只监听指定网卡 + 指定端口
start.bat 0.0.0.0:8080 --api-key k3y   :: 保留局域网监听，但要求鉴权
start.bat 127.0.0.1:8080               :: 只允许本机
start.bat 0.0.0.0:8080 --device 1      :: 指定第二块 GPU
start.bat doctor                       :: 透传子命令（doctor / help / version）
```

常用透传参数：

| 参数 | 说明 |
| :--- | :--- |
| `--api-key <key>` / `--api-key-file <path>` | 开启 `/v1/*` 鉴权（`Authorization: Bearer <key>`） |
| `--device <n>` | CUDA 设备号，默认 0 |
| `--checkpoint <file>` | 覆盖启动 checkpoint（脚本默认 `minimax_h3_ref2va_pruned_int8_convrot.safetensors`） |
| `--no-webui` | 关闭静态站点，恢复纯 API 行为 |
| `--cors-origin <origin>` | 允许跨域来源 |
| `--max-queue <n>` / `--max-body-mb <n>` | 队列与请求体上限 |

环境变量：

| 变量 | 作用 |
| :--- | :--- |
| `TELA_LISTEN` | 默认监听地址，被第一个命令行参数覆盖 |
| `TELA_CHECKPOINT` | 默认 checkpoint 文件名 |
| `TELA_API_KEY` | 等价于 `--api-key` |
| `TELA_NO_BROWSER=1` | 启动时不自动打开浏览器 |
| `TELA_MODELS` / `TELA_CACHE` / `TELA_OUTPUT_DIR` | 脚本已自动指向本目录，一般不用改 |

---

## 4. 局域网访问

`0.0.0.0` 表示监听所有网卡，但 **Windows 防火墙默认拦截入站**。首次局域网访问前，
右键以管理员身份运行一次 `allow-firewall.bat`（等价命令）：

```bat
netsh advfirewall firewall add rule name="tela serve 8080" dir=in action=allow protocol=TCP localport=8080
```

删除规则：

```bat
netsh advfirewall firewall delete rule name="tela serve 8080"
```

安全提示：监听非 loopback 地址且未设 `--api-key` 时，同网段任何人都能提交渲染任务。
在家用/可信内网可以直接用；在公司网络或公网映射场景请务必加 `--api-key`。

---

## 5. HTTP 接口（OpenAI 兼容）

未设 `--api-key` 时无需鉴权；设了之后所有 `/v1/*` 需要 `Authorization: Bearer <key>`。

```bat
:: 健康检查
curl http://127.0.0.1:8080/health

:: 可用模型
curl http://127.0.0.1:8080/v1/models

:: 文生视频（codec 参考压缩：ref-tokens=codec:0.70）
curl -X POST http://127.0.0.1:8080/v1/videos ^
  -H "Content-Type: application/json" ^
  -d "{\"prompt\":\"a cat on a windowsill\",\"seconds\":5,\"size\":\"768x448\",\"options\":[\"ref-tokens=codec:0.70\"]}"

:: 图生视频：首帧 + 多图参考（input_reference 为第一张，ref 可重复）
curl -X POST http://127.0.0.1:8080/v1/videos ^
  -F "prompt=a cat turns its head" -F "frames=73" ^
  -F "input_reference=@first.png" -F "ref=@ref1.png" -F "ref=@ref2.png" ^
  -F "pins=0,45,90" -F "keyframe-until=0.6"

:: 文生图（负向提示词用 prompt-neg，且必须 cfg > 1 才生效）
curl -X POST http://127.0.0.1:8080/v1/images/generations ^
  -H "Content-Type: application/json" ^
  -d "{\"prompt\":\"a lighthouse at dusk\",\"prompt-neg\":\"blurry, watermark\",\"cfg\":2.0,\"size\":\"1024x1024\"}"

:: 查询任务 / 下载产物（WebUI 会带浏览器标识；直接下载可用 ?client= 同值）
curl -H "X-Tela-Client-Id: <browser-id>" http://127.0.0.1:8080/v1/videos/<id>
curl -o out.mp4 "http://127.0.0.1:8080/v1/videos/<id>/content?client=<browser-id>"
```

WebUI 自身使用 `GET /ui/api/config` 读取 codec 可用性，不修改任何既有接口行为。

### 任务隔离（浏览器标识）

WebUI 首次打开时在浏览器 `localStorage` 生成一个 UUID，保存在 `tela.client-id`。之后所有 `/v1/videos` 请求都带
`X-Tela-Client-Id: <该 UUID>`；`<video>` / `<a download>` 不能自定义请求头，所以媒体地址使用 `?client=<同一 UUID>`。
服务端只把任务返回给 owner 相同的浏览器：列表、查询、下载、删除、SSE events 都会过滤。
不带标识的 API 请求落在匿名命名空间，彼此可见，但看不到 WebUI 任务。
这只是**列表隔离**，不是鉴权；header 可被伪造，需要真正权限控制请同时启用 `--api-key`。
清除站点数据或换浏览器会生成新标识，旧任务不会再出现在列表里。

### WebUI 参数（与旧版 Python 页面对齐）

生成页已补回常用参数：

- **提示词**：正向 + 负向（负向走 `prompt-neg`，兼容 `negative-prompt` / `negative_prompt`，**不要**再写 `negative_prompt` 到 options）。负向提示词只有 `cfg > 1` 才生效；WebUI 在 CFG 留空且填写负向提示词时自动用 `2.0`。`(词:-1.5)` 这类权重语法不被引擎解析，编码前会自动剥离权重、保留文字。
- **参考素材**：多选、带序号；i2v 第一张作为 `input_reference`，其余按 `ref` 顺序发送，对应 `pins` 逐个填写。
- **首帧 / 尾帧 / 参考遮罩**：视频模式下 multipart 上传，走 `first-frame` / `last-frame` / `ref-mask`。
- **帧数 / 时长联动**：`fps` 取模型 `default_fps`（h3 为 24）；改任一方都会按 `17n+5` 对齐并回写另一方，请求只发 `frames`，避免两者打架。
- **尺寸**：H3 要求宽高都是 32 的正整数倍；视频模式默认选「自动（跟随参考图）」，按参考图宽高比选择约 `0.92 MP` 的 32 倍数尺寸（竖图 `941x1672` → `736x1312`，无参考图用 16:9）。也可手动选 `1280x736` / `736x1280` 等预设；自定义输入会自动对齐（例如 `720x1280` → `736x1280`）。
- **视频**：audio / crf / pix-fmt / keyframe-until / pins / remake / ref-cache，折叠区里还有 window-frames / overlap / rope / blend。WebUI 默认 `crf=12`，比引擎命令行默认 `16` 更利于保留细纹；`cfg > 1` 且未手动设置分窗时会强制单次采样，避免自动分窗与 CFG 冲突。
- **图像**：output-format / response-format、megapixels。
- **采样**：model（带量化标签）、sampler、seed、steps、cfg。
- **高级**：`quant` 不再接受请求级覆盖（服务端按设计拒绝）；量化由 checkpoint 决定，见 `/v1/models` 的 `format` 列。

---

## 6. codec 支持

WebUI 的 **codec 卡片**默认开启，参考素材存在时请求会附带：

- `ref-tokens=codec:0.70`（`0.30–1.00` 滑块可调，越低压缩越狠）
- `ref-vlm-drop=on`（可选，视觉塔丢 token）

codec 需要 **启动时挂载 ref LoRA**，`start.bat` 已默认加上
`--lora codecopsd_minimax_h3_ref2va.safetensors:1.0:ref`。
若 `models\loras\codecopsd_minimax_h3_ref2va.safetensors` 缺失，WebUI 里开关会变灰并提示该命令。

---

## 7. SenseNova-Realita 数字人

`tela` 内置 `realita` 模型族（Ref2VA / RefA2V / RefA2VA），权重独立存放在同级目录
`..\SenseNova-Realita-V1.0\`（可用 `TELA_REALITA_DIR` 覆盖）：

```
SenseNova-Realita-V1.0\
  realita-v1.0-w4a8.safetensors        主 DiT（W4A8，10.7 GB）
  qwen3vl_realita_w4a8.safetensors     Qwen3-VL 32B 文本编码器（W4A8，18.3 GB）
  audio_vae\                           音频 VAE（FP32，默认从权重目录自动发现）
  tokenizer\                           分词器
```

视频 VAE 复用 `models\vae\minimax_h3_video_vae_int8_convrot.safetensors`（INT8，2.81 GB）。
`start.bat` 已内置数字人分支：

```bat
set TELA_REALITA=1 && start.bat        :: 数字人模式（等价于传 realita checkpoint）
start.bat                              :: 默认 H3 模式，不受影响
```

数字人模式实际追加的参数：

```bat
--vae "%TELA_REALITA_VAE%" ^
--text-encoder "%TELA_REALITA_TEXT_ENCODER%" ^
--realita-task=%TELA_REALITA_TASK% ^
--realita-steps=%TELA_REALITA_STEPS%
```

可覆盖的环境变量：`TELA_REALITA_DIR`、`TELA_REALITA_CHECKPOINT`、`TELA_REALITA_VAE`、
`TELA_REALITA_TEXT_ENCODER`、`TELA_REALITA_TASK`（`ref2va` / `refa2v` / `refa2va`，默认 `ref2va`）、
`TELA_REALITA_STEPS`（默认 `4`）。数字人模式不会挂载 H3 的 codec ref LoRA。

HTTP 调用（multipart）：

```bat
curl -X POST http://127.0.0.1:8080/v1/videos ^
  -F "input_reference=@ref.png" -F "prompt=a young man smiling and talking" ^
  -F "realita-task=refa2v" -F "realita-steps=4" ^
  -F "audio=@drive.wav" -F "size=960x544" -F "seed=42"
```

`realita-segments` 为分段 JSON 数组（每段 `{"prompt":"...","num_chunks":N}`，首段从 chunk 0 开始），
`audio` 为驱动/参考音频（RefA2V / RefA2VA 必填，Ref2VA 不需要音频）：

- **Ref2VA**：参考图 + 提示词/分段提示词，同时生成视频和声音；台词可写在分段里，如 `<d>[Chinese] 大家好，欢迎来到直播间。</d>`。
- **RefA2V**：参考图 + 驱动音频，口型跟随输入录音；省略 `frames` 时输出时长自动匹配音频（WebUI 上传驱动音频后也会自动填帧数）。
- **RefA2VA**：参考图 + 参考音频（只提供音色）+ 分段里的新台词文本，同时生成视频和声音。

参考图会按上游 `match` 策略做**等比缩放 + 黑边**（只缩小，不拉伸）；推荐使用 768p（`1344x768`），544p 适合快速预览。WebUI 的「数字人」页已封装以上字段。

---

## 8. 常见问题

**启动报 `tokenizer not found`** — `assets\qwen2-tokenizer\vocab.json` 不在 exe 旁边，按第 1 节补齐。

**启动报 `checkpoint not found`** — `models\diffusion_models\` 下没有默认 checkpoint；用 `--checkpoint <文件名>` 指定，脚本在找不到默认项时会自动挑目录里第一个 `.safetensors`。

**浏览器打不开 / 局域网连不上** — 先确认控制台打印的是 `listening on 0.0.0.0:8080`，再检查防火墙（第 4 节）；本机可用 `curl http://127.0.0.1:8080/health` 排除程序问题。

**端口被占用** — `start.bat 0.0.0.0:8090` 换端口。

**显存不足** — 换更小的 checkpoint、降低分辨率/帧数，或用 `--device` 指定空闲 GPU。
