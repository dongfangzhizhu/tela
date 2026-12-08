# tela WebUI + Python 客户端

给 `tela serve` 配的一套零依赖工具：一个 Python 客户端库、六个调用示例、一个覆盖全部接口与参数的网页控制台。只用标准库，不需要 `pip install`。

## 启动

```bash
# 1) 先起引擎（另开一个终端，加载权重约 200s）
tela.bat serve --listen 127.0.0.1:8765

# 2) 再起 WebUI
python webui/server.py            # 打开 http://127.0.0.1:8770
```

Windows 下也可以直接双击 `webui/start.bat`。

`server.py` 会先探测一次引擎；引擎没起也照样能打开页面，只是顶部状态会显示离线。

## 局域网多人共用

```bash
# 引擎只监听本机即可；WebUI 对外开端口
python webui/server.py --host 0.0.0.0 --port 8770
```

启动信息里会打印可发给同事的 `LAN http://<ip>:8770` 地址。

**任务默认按浏览器隔离**：第一次访问时服务端下发一个 `tela_uid` cookie，之后每个 `/api/*` 请求都带 `X-Tela-Client: <uid>` 转发给引擎。引擎把任务记在创建者名下，`GET /v1/videos`、`GET /v1/videos/<id>`、`.../content`、`DELETE` 都只对本人生效，别人的 id 一律返回 404（不泄露存在性）。图片产物（`/v1/images/<id>/content`）同样按归属校验。

- 浏览器禁用 cookie 时，退化为按来源 IP 分桶，仍然不会串号。
- 想让所有人都看到全部任务（例如只有你一个人运维），加 `--shared` 或设 `TELA_WEBUI_SHARED=1`；此时代理发送 `X-Tela-Client: *`，引擎按运维视角返回全部任务。
- 参考图落盘文件名带随机后缀，两个人同时上传同名文件不会互相覆盖。
- 直接 `curl` 引擎（不带 `X-Tela-Client`）属于匿名桶，看不到 WebUI 用户的任务，WebUI 也看不到 curl 的任务。

## 为什么需要一个后端

`tela serve` 不返回 CORS 头，浏览器从别的端口直接 `fetch` 会被拦。所以 `server.py` 同时做两件事：托管页面，以及把 `/api/*` 同源代理到引擎。它不改动请求体（JSON 和 multipart 都原样转发），因此引擎支持什么，页面就能测什么。

## 界面

左侧六个入口，支持 `#t2i` / `#edit` / `#t2v` / `#i2v` / `#jobs` / `#docs` 直接深链：

| 页面 | 说明 |
|---|---|
| 服务状态 | GPU、显存占用条、渲染次数、队列深度、checkpoint 列表、释放显存 |
| 文生图 | `POST /v1/images/generations`；挂参考图即为图生图，可挂多张 |
| 图生图 / 编辑 | `POST /v1/images/edits`，必须带参考图（可多张），可选 mask |
| 文生视频 | `POST /v1/videos` 异步任务，进度轮询 + 播放/下载；可选参考图（可多张） |
| 图生视频 | 首帧 `input_reference`（可多选，第一张当首帧）、末帧 `ref`、可选 mask |
| 任务列表 | 全部任务、错误信息、下载、删除、批量清理 |
| 参数速查 | HTTP 一等字段表 + `options` 可传的全部 CLI 键 |

四个生成页共用同一份 **schema**（`index.html` 里的 `SCHEMA`），字段按页面过滤，因此不会出现"某个页面漏参数"的情况。表单分组：

- **提示词** — `prompt`、`negative_prompt`（负提示词，服务端别名 `prompt_neg`）
- **模型与尺寸** — `model`、`size`、`width`、`height`（`width`+`height` 同时填写时优先于 `size`，页面会把 `size` 从请求里去掉；只填一个会被拦下）
- **采样** — `steps`、`seed`、`cfg`/`guidance_scale`、`sampler`
- **量化 quant** — `dit` / `vae-video-dec` / `vae-video-enc` / `text` / `attn` / `attn-dense` / `attn-sparse`，多项合并成 `quant` 数组
- **图像输出** — `output_format`、`response_format`、`n`、`image_vae`
- **视频输出** — `seconds`、`frames`、`audio`、`crf`、`pix_fmt`、`keyframe_until`、`pins`、`remake`
- **参考与控制** — `refs`、`ref_mask`、`ref_cache`、`first_frame`、`last_frame`、`dwd_adapter`
- **显存与窗口** — `vram_budget`、`window_frames`、`window_overlap`、`window_rope`、`window_blend`
- **扩展** — `options`（任意 CLI `key=value`，每行一条）、`preset`

另外：参数按页面存 `localStorage`（刷新不丢）、`Ctrl+Enter` 提交、「预览请求」看最终 JSON、结果区显示 `wall/encode/dit/decode` 耗时、页面底部保留本次会话的结果条。

## 多图参考

引擎本身支持任意多张参考图（`--ref` 可重复），不是只有单图和首/末帧。三条通道等价，顺序都一致：

| 通道 | 用法 |
|---|---|
| 上传（页面「参考图上传」） | 文件框可多选，顺序即选择顺序；1 张仍是单图参考，多张自动走 `images[]` |
| JSON 字段 | `images: ["data:image/png;base64,...", "..."]` 或 `refs: ["/abs/a.png:0.92mp", "/abs/b.png"]` |
| multipart | 重复同名部件 `image=@a.png`、`image=@b.png`（引擎按出现顺序累加，不覆盖） |

- **顺序 = `refs` 顺序**。`pins` 是"每张参考图一个帧索引"，所以多图时 `pins` 数量必须和参考图数量一致，否则引擎直接报 `--pins must specify one frame index per reference image (N pins for M refs)`。
- **单图限尺寸**只有路径通道能做：`refs` 里写 `a.png:0.92mp` 或 `a.png:640x768`（`--ref` 的 `:size` 语法）；data-URI 上传没有位置塞这个后缀。
- 上传的图排在 `refs` 文本行之后；终端复现命令会把每张图落盘并逐条 `--ref` 出来（多图时按同样顺序）。
- `remake` / `viggle` 预设下是"1 个 guide 视频 + N 张参考图 + N 个 pins"，官方示例见 `README.md` 的 `--ref source.mp4 --ref ref1.png --ref ref2.png --pins 12,184`。

## 两种上传方式

参考图可以走两条路，页面底部切换：

- **JSON + data-URI**（默认）—— 文件读成 `data:image/png;base64,...` 塞进 JSON。**参数完整**，数组字段（`options`、`refs`、`quant` 多项）都能原样送达。
- **multipart 上传** —— 文件走 `multipart/form-data`。用于测上传通道；但引擎对同名标量是"后写覆盖"，所以数组字段会退化，页面会直接拦下并提示改用 JSON（`quant` 例外，它支持逗号合并）。

## 终端复现命令

每次点「生成 / 排队生成」，结果区上方都会出现一条可直接执行的命令，带 **复制** 和 **下载 .bat** 两个按钮。命令在 POST 之前就渲染，所以即使请求失败也能拿到参数。

```bat
tela.bat render --prompt @D:/AI/convert/minimaxnative/output/webui_refs/20261207-151153-21120-prompt.txt ^
  --prompt-neg @D:/AI/convert/minimaxnative/output/webui_refs/20261207-151153-21120-prompt-neg.txt ^
  --size 512x512 --steps 4 --seed 42 --cfg 1 --sampler euler --quant dit=int8 --frames 1 ^
  -o output/repro_20261207-151153.png
```

纯 ASCII 的 prompt 会直接内联成 `--prompt "a red fox"`；只要含中文等非 ASCII 字符，就自动落盘成 UTF-8 文件、改用 `--prompt @<file>` 传入（见下方第 3 条）。

字段映射：

| HTTP 字段 | CLI flag |
|---|---|
| `prompt` / `negative_prompt` | `--prompt` / `--prompt-neg` |
| `model` | `--checkpoint` |
| `size` / `width` `height` | `--size` / `--width` `--height` |
| `steps` `seed` `cfg` `sampler` | 同名 flag |
| `quant[]` | 每个部件一条 `--quant part=type` |
| `options[]` | 拆成 `--key value` |
| `refs[]` / `ref_mask` | `--ref` / `--mask` |
| `first_frame` / `last_frame` | `--first-frame` / `--last-frame` |
| `frames` / `seconds` | `--frames`（`seconds × 24` 换算） |
| `audio` `crf` `pix_fmt` `keyframe_until` `pins` `remake` | 同名 flag |
| `vram_budget` `window_*` `image_vae` `ref_cache` `dwd_adapter` `preset` | 连字符形式的同名 flag |
| `response_format` `n` `output_format` | 不映射（HTTP 专有；格式由 `-o` 扩展名决定） |

三个实现细节：

- **上传的参考图会先落盘**到 `output/webui_refs/`（`POST /api/savefile`），命令里用的是真实路径，所以贴到终端就能跑。
- **`.bat` 由服务端生成**（`POST /api/reprobat`），按 GBK 编码并写入绝对项目路径。原因是 cmd.exe 按控制台 ANSI 代码页读批处理，UTF-8 的中文 prompt 会被读坏；而在批处理里加 `chcp 65001` 会让 cmd 的文件偏移错位，把后面的行读乱。
- **非 ASCII prompt 一律走 `@file`**。把中文 prompt 内联进命令行（不管手敲还是批处理）都会被 cmd → 进程的 ANSI 转码破坏：实测「一只红狐狸的特写肖像」渲染出来的是一碗汤，日志里也看不到报错。引擎的 `--prompt` 支持 `@<path>`（UTF-8，≤1 MiB），所以 WebUI 把非 ASCII 提示词存成文件再引用，`--prompt @...-prompt.txt`。中文 prompt 请照此办理。

视频任务完成后，「任务列表」里对应行会出现「命令」链接，点一下即可复制那条命令（命令按 job id 存在 `localStorage`，仅本浏览器可见）。

## 下载下来的视频为什么一定是 `.mp4`

引擎写的是标准 MP4（H.264 + AAC，`-movflags +faststart`），问题出在**文件名**：Windows 的 MIME 库把 `video/mp4` 映射成 `.mpg4`（`HKCR\MIME\Database\Content Type\video/mp4`），所以一个只带 `Content-Type`、没有 `Content-Disposition` 的下载会被浏览器/系统存成 `content.mpg4` —— 文件本身是好的，但别的机器不认识 `.mpg4` 这个扩展名，双击就打不开。

现在代理会把引擎的 `Content-Disposition: inline; filename="<id>.mp4"` 原样转发（缺失时补一个），页面上的下载链接也自带 `download="<id>.mp4"`，因此落到硬盘上的永远是 `.mp4`。

## 接口对照

| 引擎路由 | WebUI 代理 | 页面 |
|---|---|---|
| `GET /health` | `GET /api/health` | 服务状态 |
| `POST /free` | `POST /api/free` | 服务状态 → 释放显存 |
| `GET /v1/models[/<id>]` | `GET /api/models` | 服务状态 → checkpoint 表 |
| `POST /v1/images/generations` | `POST /api/image` | 文生图 |
| `POST /v1/images/edits` | `POST /api/edit` | 图生图 / 编辑 |
| `GET /v1/images/<id>/content` | `GET /api/image/<id>/content` | `response_format=url` 时的图片 |
| `POST /v1/videos` | `POST /api/video` | 文生视频、图生视频 |
| `GET /v1/videos` | `GET /api/videos` | 任务列表 |
| `GET /v1/videos/<id>` | `GET /api/video/<id>` | 视频进度轮询 |
| `GET /v1/videos/<id>/content` | `GET /api/video/<id>/content` | 视频播放 / 下载 |
| `DELETE /v1/videos/<id>` | `DELETE /api/video/<id>` | 任务列表 → 删除 |

另有三个只服务 WebUI 的端点：`POST /api/savefile`（参考图落盘，返回真实路径）、`POST /api/reprobat`（生成 GBK 编码的复现 `.bat`）、`GET /api/image/<id>/content`（`response_format=url` 的图片）。

## 示例脚本

```bash
python webui/tela_client.py                              # 自检：health + models
python webui/examples/01_health.py --free                # 探活并释放显存
python webui/examples/02_text_to_image.py "a red fox" --size 1024x1024 --steps 8
python webui/examples/03_image_edit.py --image output/smoke.png "make it watercolor"
python webui/examples/04_text_to_video.py "the fox turns its head" --seconds 1.4 --audio generate
python webui/examples/05_image_to_video.py --image output/smoke.png "slow head turn"
python webui/examples/06_jobs.py --watch                 # 列出 / 轮询所有任务
python webui/examples/06_jobs.py --download vid_xxx -o out.mp4
```

`TELA_SERVER` 改地址，`TELA_TIMEOUT` 改超时（默认 3600s，冷启动一次编码要几分钟）：

```bash
TELA_SERVER=http://127.0.0.1:8766 python webui/examples/01_health.py
```

## 客户端库

```python
from tela_client import TelaClient

tela = TelaClient("http://127.0.0.1:8765")
img = tela.generate_image("a red fox", size="1024x1024", steps=8, seed=42,
                          negative_prompt="blurry, low quality")
img.save("fox.png")                     # img.wall_ms / img.seed / img.meta["encode_ms"]

job = tela.create_video("the fox turns its head", frames=33, audio="generate")
job = tela.wait_video(job["id"], on_progress=lambda j: print(j["status"], j["progress"]))
tela.save_video(job["id"], "fox.mp4")
```

`generate_image` / `create_video` 的额外关键字参数会原样当成请求字段转发，因此引擎的字段（`cfg`、`sampler`、`quant`、`options`、`keyframe_until`、`crf`、`pix_fmt` 等）不用在客户端再包一层。

## 几个实测参数

- 图像：`1024x1024` / `steps 8`，`wall ≈ 335s`，其中 `encode ≈ 313s`、`dit ≈ 1.3s`、`decode ≈ 19s`。编码慢是因为 25.6 GB 文本编码器塞不进 32 GB 内存，走的是 mmap 流式读盘；加内存到 64 GB 是收益最大的一步。
- 视频：`512x512` / `33 帧` / 8 步，`wall ≈ 611s`（`dit 3.2s`、`decode 54s`），输出 H.264 + AAC 32 kHz。
- 同一 prompt 第二次会命中 encode 缓存（`health.renders` 计数、`tela.cache_hit`），明显更快。
- 预设默认带 6 步加速 LoRA。测图像 checkpoint（`*_image_pruned_w4a8`）时建议在页面上把 `options` 设为 `lora=none`，并配 `sampler=euler`、`cfg=1.0`。
- **视频进度会长时间停在 5%**：引擎的 `progress` 在 prompt 编码阶段不更新，编码结束才从 86% 跳到 100%。看着像卡住，其实在跑。
