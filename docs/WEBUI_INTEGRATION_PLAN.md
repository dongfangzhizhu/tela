# WebUI 集成 H3 导演工作台与 Tela Studio 开发计划（v2.0 单后端统一架构）

- 文档状态：v2.0，Gate 0 决策已由用户拍板，GitHub 固定目录源码已拉取并验证
- 编写与更新日期：2026-12-23
- 主开发仓库：`D:\AI\convert\minimaxnative`
- 部署目录：`C:\AI_Models\minimaxnative`
- 第三方固定代码目录：`D:\AI\convert\workbench_integrations`

---

## 1. 已锁定需求与结论

### 1.1 用户已确认的决策

| 决策项 | 已确认选择 | 落地含义 |
| :--- | :--- | :--- |
| D1 主 WebUI | **A：`D:\AI\convert\minimaxnative\webui`**（Python WebUI） | 以该 Python WebUI 为统一后端与基础控制台底座，在其上扩展成唯一应用后端 |
| D2 网络与端口 | **支持局域网访问，且统一端口** | 所有 UI 页面、静态资源、业务 API、SSE 和媒体下载全部从同一个后端端口提供，局域网只开放这一个端口 |
| D3 使用性质 | **个人用** | 符合 Tela Studio Source-Available 社区许可证的个人非商业免费使用条款。不得打包成付费整合包售卖或对外收费分发 |
| 代码来源 | **必须从 GitHub 拉取到固定目录，由开发者自行完成** | 已完成。固定目录 `D:\AI\convert\workbench_integrations`，精确锁定 tag 与 commit，见第 3 节 |
| 后端形态 | **所有的 UI 程序公用同一个后端，通过接口调用** | 只存在一个对外的应用后端和一个访问端口。所有 UI 托管在该后端上，前端只调用该后端的 HTTP 接口。详见第 2 节 |

### 1.2 可行性结论

**可以集成，且能做到一个局域网端口、一个应用后端。**

实测依据支持以下设计：
- Studio 后端本身是 Python FastAPI，可直接在主后端进程内复用其 FastAPI `app` 实例、路由和服务单例，不另起 Python Web 服务器。
- 导演工作台后端是 Node Express，但其业务接口与 Studio 接口**实测路径零重叠**。主后端可以把导演工作台的全部接口原样挂在同一套 `/api` 路由下，内部通过本机私有 IPC 接口调用 Node 业务处理器。
- 经实测，本机安全策略禁止 AF_UNIX 套接字，但 **Windows 命名管道 `\\.\pipe\...` 可用**。Node 的 Express 可直接 `app.listen(pipePath)` 监听命名管道，Python `http.client` 可直接通过该管道收发标准 HTTP，**全程不监听任何额外的 TCP 端口**。

---

## 2. 「同一个后端」的精确架构定义

用户要求所有 UI 程序公用同一个后端、通过接口调用。这里需要区分**应用后端**与**底层 GPU 推理引擎**：

| 角色 | 进程形态 | 对浏览器/局域网是否可见 | 说明 |
| :--- | :--- | :--- | :--- |
| **唯一应用后端**（统一 Workbench Backend） | 1 个 Python FastAPI + uvicorn 进程 | 可见，监听局域网统一端口，**入口端口 8080**（用户要求与旧启动方式一致，可用 `WORKBENCH_PORT` 覆盖） | 托管全部 UI、静态文件、API、SSE、媒体流。浏览器只跟它通信 |
| Python WebUI 控制台业务逻辑 | 控制台页面（`C:\AI_Models\minimaxnative\webui`，含 `app.js` 等 `/ui/*` 资源）由主后端托管在 `/console`；页面请求 `/v1/*`、`/health`、`/free`、`/ui/api/config` 由主后端反代到引擎 | 只通过 `http://<主机>:8080/...` 调用 | 原 `webui/server.py` 保留可独立运行；统一后端不另起端口 |
| Studio 业务逻辑 | 在上述 Python 进程内直接运行 | 只通过 `http://<主机>:8080/api/...`、`/canvas/...` 调用 | 直接复用 `studio.app` 的路由与 `TaskManager` 等单例，不经过网络 HTTP 转发到别的 Python 服务 |
| 导演工作台 Node 业务处理器 | 唯一后端拉起的**内部子进程 worker**，不监听任何 TCP 端口 | 外部不可见，仅主后端经命名管道接口调用 | 浏览器仍只调主后端的 `/api/projects` 等接口，主后端通过命名管道把请求分发给 Express 内部 handler |
| tela 推理引擎 `tela.exe serve` | 唯一的常驻 C++ 推理进程 | 不对外暴露，仅绑 `127.0.0.1:8081` 回环端口（入口端口 + 1） | 它是模型权重加载与 GPU 计算载体，不是 UI 后端。所有出片请求由唯一后端/导演台通过内部 HTTP `/v1/*` 调用它，由它自己的队列串行渲染 |

一句话概括：**浏览器侧严格只有一个后端和一个端口；Studio 与基础控制台逻辑直接跑在该后端进程里；导演工作台的 Node 逻辑作为该后端内部的计算接口模块运行，靠本机命名管道接口调用，不开任何网络端口。**

> 若未来要求连 Node 子进程 worker 也不允许存在，即所有非引擎代码必须都在同一个 Python 解释器内，则唯一途径是把导演工作台 `server/` 下约 45 个模块、110 条路由从 JavaScript 逐行移植为 Python。这属于高工作量、高回归风险的可选项，本计划默认不采用，优先用上述内部接口调用架构。

---

## 3. 已完成动作与固定目录清单（2026-12-23 实做）

以下步骤已经执行并验证，不需要后续开发重复拉取：

### 3.1 固定目录与分支

| 项目 | 固定路径 | GitHub 仓库 | 锁定 Tag | Commit | 本地集成分支 |
| :--- | :--- | :--- | :--- | :--- | :--- |
| Tela Studio | `D:\AI\convert\workbench_integrations\tela-studio` | `https://github.com/panxxpan/Tela-H3-Studio.git` | `v0.5.8` | `04c0fb9241eafb5cda0f66d9ad61d27cf8d85525` | `integration/workbench` |
| H3 导演工作台 | `D:\AI\convert\workbench_integrations\h3-director-desk` | `https://github.com/liangton89-code/h3-director-desk.git` | `v2.0.0` | `93bf270715780d543dac07e1ac784aa8e3636e5c` | `integration/workbench` |
| tela 引擎源码 | `D:\AI\convert\minimaxnative`（沿用现有本地仓库，不重新克隆覆盖） | 本地已同步上游 `main` 并有本地改动 | 本地定制版 | 二进制版本 `0.5.26` | 沿用现有工作区 |
| 集成主后端代码 | `D:\AI\convert\minimaxnative\webui\workbench\`（待创建） | 属于本地 `tela` 仓库 | — | — | 本地开发分支 |

补充说明：
- 导演工作台远端 `main` 当前为 `78700fd7...`，比已安装的 `2.0.0` 更新。为保证一致性，我们选择并锁定 `v2.0.0` 标签。
- Studio 远端 `main` 当前正好等于 `v0.5.8` 标签 `04c0fb9`。
- 不要在 Electron 安装目录 `C:\Users\Administrator\AppData\Local\Programs\minimax-h3-director-desk\resources\app` 或 `C:\AI_Models\minimaxnative\Tela-H3-Studio-v0.5.8` 上继续叠加开发。那两份目录保留作对照与应急回退。

### 3.2 已完成的验证结果

1. **Studio 签名完整性**：在干净 `v0.5.8` GitHub 检出目录上调用官方 `verify_studio_integrity()`，返回 `ok: true, local_ok: true, reason: "ok"`，10 个保护文件全部匹配。注意 Windows 下 `core.autocrlf=true` 会产生 CRLF，裸算 `sha256(bytes)` 会有 8 个不一致，官方函数内部做了换行归一化，后续检查一律用官方 `verify_studio_integrity()`，不要用裸 sha256 误判。
2. **导演工作台源码构建**：在固定目录执行了 `npm ci --ignore-scripts --no-audit --no-fund`（共 552 个包）和 `npm run build`，均成功。构建出的 `dist/assets/index-DD3XRQWE.js` 与已安装桌面版中的文件哈希名完全一致，证明 `v2.0.0` tag 就是当前安装版的源码。
3. **3D 子应用路径**：`npm run build` 中的 `scripts/build-3d.mjs` 把 `director3d` 构建到 `public/3d`，生成的 `public/3d/index.html` 引用的是 `/3d/assets/index-*.js` 绝对路径。只要统一后端把 `/3d` 挂载到该目录，3D 导演台可直接工作，无需改 3D 子应用构建配置。
4. **完整应用上下文里的 Studio `/api/status`**：在干净 tag 上用 `fastapi.testclient.TestClient(studio.app.app)` 请求 `/api/status` 和 `/api/integrity/status`，均返回 **200**。之前线上 17860 实例出现的 500 是该本地混合文件目录或运行态的特有现象，干净官方代码没有复现。另有空指针隐患：`studio/services/model_env_ops.py` 的 `_build_mcp_status` 未判 `mcp_srv is None` 就直接 `.status()`，在非完整上下文调用会抛 `AttributeError`，顺手补空值保护即可。

### 3.3 官方上游 v0.5.8 原生 Bug（已在干净 GitHub tag 复核）

- `studio/app.py` 第 91–92 行在配置项 `tela_bin_dir` 非空时调用 `apply_tela_bin_dir(...)`。
- 官方 `studio/core/__init__.py` 只从 `studio.core.context` 显式导入了一批符号，**漏掉了 `apply_tela_bin_dir`**。
- 因此在干净官方 `v0.5.8` 上，只要 `studio_config.json` 里 `tela_bin_dir` 非空，启动就会抛 `NameError: name 'apply_tela_bin_dir' is not defined`。
- 修复方式：在 `studio/core/__init__.py` 导入列表和 `__all__` 中补上 `apply_tela_bin_dir`。该文件**不在** 10 个签名保护文件内，按许可证第 5(c) 条在文件头注明修改即可。

---

## 4. 许可证与完整性红线（集成全程有效）

导演工作台是 **MIT** 许可，可自由修改，保留 `LICENSE` 版权声明即可。

Studio 是 **Source-Available Community License v1.1**，必须严格遵守：
1. 个人非商业用途免费使用允许修改，但禁止转卖、禁止打包进付费一键包或收费整合包，第 3 条。
2. 必须完整保留 `LICENSE`、`studio/STUDIO_LICENSE.txt`、作者署名 `Shawll / panxxpan`、启动控制台与界面的免费/防骗声明、官方仓库链接、`studio/core/integrity_guard.py` 和签名文件 `studio/integrity_manifest.json`，第 5(b) 条。界面内嵌时完整显示 Studio 原页面，不遮挡这些声明。
3. 修改其他文件时在文件头明确标注修改日期与修改说明，第 5(c) 条。
4. **以下 10 个签名保护文件一律不改内容**（`integrity_guard.py` 的 `PROTECTED_RELATIVE_PATHS`）。改后哈希或签名不符，`enforce_task_integrity_or_raise` 会抛 **HTTP 403** 拦截任务，且违反许可证：
   - `run_tela.py`
   - `启动Tela创作中台.bat`
   - `studio/STUDIO_LICENSE.txt`
   - `studio/bootstrap.sh`
   - `studio/core/integrity_guard.py`
   - `studio/updater.py`
   - `studio/static/assets/author_avatar.png`
   - `studio/static/index.html`
   - `studio/static/js/modals/anti-resale.js`
   - `studio/static/js/main.js`
5. 不在 Studio 中做自动更新覆盖。其 `updater.py` 是受保护文件，集成模式下禁用自更新和后台 canvas 自动补丁线程，避免后台任务替换文件破坏集成状态。

---

## 5. 单后端统一路由与页面托管设计

### 5.1 为什么用同源 iframe 包三个 UI，而不是拼进同一个 DOM

三个 UI 都使用全局 CSS 与全局脚本状态。直接把 DOM 拼在同一个文档里会互相覆盖样式和变量。但在**单后端、单端口**架构下，它们之间的 iframe 是**同源同端口 iframe**：
- 外层统一外壳 `index.html` 负责左侧/顶部页签切换，内嵌三个同源 `<iframe>`：
  - 基础控制台：`src="/console"`
  - 导演工作台：`src="/desk/"`
  - Studio：`src="/studio"`
- 切换页签用 `display: none` 隐藏，不销毁 iframe DOM，页面编辑状态不会丢。
- 因为同源同端口，外层与 iframe 之间需要通信时可直接调用 `postMessage` 或共同调用同一后端接口；CSS 和全局变量仍然互相隔离。
- 所有 iframe 里的请求都发往同一个 origin（例如 `http://192.168.110.182:8080`），局域网任何电脑访问都天然正确，不存在写死 `127.0.0.1` 指向访问者电脑的问题。

### 5.2 路由与静态挂载总表（基于实测路由表核对）

实测统计：Studio 路由 99 条、导演工作台路由 110 条、Python WebUI 接口 14 条。
- `Studio ∩ Director Desk` 路径交集：**0 个**。
- `Studio ∩ Python WebUI` 路径交集：**0 个**。
- `Director Desk ∩ Python WebUI` 唯一重叠路径：`/api/health`。把 Python WebUI 接口统一挂到 `/api/console/*` 前缀后即可彻底消除。
- 根路径 `/` 在 Studio 路由里存在，用于返回 Studio 首页。我们把 Studio 首页改挂到 `/studio`（字节不变），把 `/` 留给统一外壳。

统一后端 `app` 的路由与挂载分配如下：

| URL 路径 | 指向 | 实现方式 | 是否改原前端文件 |
| :--- | :--- | :--- | :--- |
| `/` | 统一外壳首页（含页签导航与引擎状态栏） | 主后端 `FileResponse` 返回外壳 `shell.html` | 我们新写的页面 |
| `/console` | 控制台页面（部署目录 `C:\AI_Models\minimaxnative\webui\index.html`，引用 `/ui/*` 资源） | 主后端原样返回 `index.html`，不改页面文件 | 页面请求 `/v1/*`、`/health`、`/free` 由主后端反代引擎 |
| `/ui/*`、`/ui/api/config` | 控制台静态资源与配置接口 | 静态挂载到控制台目录；`/ui/api/config` 反代引擎同名接口 | 不改页面/脚本 |
| `/v1/*`、`/health`、`/free` | 常驻 tela 引擎兼容反代通道（控制台页面使用） | `httpx.AsyncClient(trust_env=False)` 流式反代，转发 `X-Tela-Client`、`Authorization`、`Range` | 新代码 |
| `/api/console/*` | （可选别名，未实现） | 控制台页面实际直接使用 `/v1/*` + `/health` + `/free`，不需要该前缀 | — |
| `/api/workbench/*` | 统一工作台控制接口：模块状态、引擎状态 | 当前实现 `GET /api/workbench/status`；GPU 互斥锁、登录会话、任务聚合在 P2/P3 实现 | 新代码 |
| `/studio`、`/studio/` | Studio 原版页面 | `FileResponse` 原样返回 `studio/static/index.html` 字节。把 `studio.app` 路由表中 path 为 `/` 和 `/favicon.ico` 的路由移除后改到这里 | **不改磁盘文件，不改响应字节，签名有效** |
| `/static/*` | Studio 静态文件 | 复用 `studio.app` 已挂载的 `/static` StaticFiles | 不改 |
| `/outputs/*` | Studio 生成产物目录 | 复用 `studio.app` 已挂载的 `/outputs` StaticFiles | 不改 |
| `/api/*` 中属于 Studio 的约 97 条路由、`/canvas/*` | Studio 业务接口 | 已在 `studio.app` 实例中，直接在同一进程执行 Python handler | 不改 |
| `/desk`、`/desk/` 及 `/desk/{full_path:path}` | 导演工作台 React SPA 产物 | `SPAStaticFiles` 挂载 `h3-director-desk/dist`，非文件路径回退 `index.html` | 只改 `vite.config.ts` 的 `base: "/desk/"` 后重新构建 |
| `/3d/*` | 导演工作台 3D 子应用 | `StaticFiles(directory=PUBLIC_3D, html=True)` | 不改，产物本来就是 `/3d/assets/...` |
| `/media/{pid}/{rel_path:path}` | 导演工作台项目媒体文件流 | 经内部 IPC 由 Express 原 handler 处理 `sendFile`，主后端流式回传 | 不改路径语义 |
| `/api/*` 中属于导演工作台的约 107 条路由 | 导演工作台业务接口、上传、任务、SSE | 主后端在 Studio 路由之后注册 `/api/{full_path:path}` 兜底路由，经命名管道原样转发给 Node Express（含 `/media/{full_path:path}`）；Studio 自有 `/api/*` 路由先匹配不受影响 | **前端 `src/` 一行不用改** |
| `/api/workbench/*` | 统一工作台控制接口：引擎档位、模块状态、GPU 互斥锁、登录会话、跨模块任务聚合 | 主后端原生实现 | 新代码 |
| `/health`、`/v1/*`（可选） | 统一后端代理到 tela 引擎的兼容通道 | 带鉴权的异步流式反代。主要供调试或高级脚本使用，三个内置 UI 都不依赖它 | 新代码 |

导演工作台前端 `src/` 中硬编码的非 `/api` 绝对路径只有两处：
- `src/api.ts` 中的 `/media/${projectId}/...`：根上已挂 `/media/...`，直接可用。
- `views/Director3DView.tsx` 中的 `/3d/?instanceId=...`：根上已挂 `/3d` 且 3D 产物引用 `/3d/assets/...`，同源 iframe 直接加载可用。
- `App.tsx` 的 `EventSource("/api/events")` 和 `views/CopilotDock.tsx` 的 `/api/copilot/chat` 都走 `/api/...`，直接落在主后端的 110 条导演台路由上，无需改动。

### 5.3 为什么复用 `studio.app` 的 FastAPI 实例而不是新建一个空 FastAPI

Studio 的服务代码大量通过 `studio/core/context.py` 的 `app_attr()` 查找全局对象。该函数首先检查 `sys.modules["studio.app"]` 上的属性，例如 `TASKS`、`MCP_SERVER`、`TELA_EXE`、`QUEUE_CTRL`。

因此集成入口应当：
```python
import studio.app as studio_app_module
app = studio_app_module.app  # 直接复用同一个 FastAPI 实例与其全部中间件、单例、静态挂载
```
在此基础上调整少量路由挂载点并 `include_router` / 注册我们的新路由，全部 Studio Python 代码都在同一个进程内自然工作。不要另外 `uvicorn` 起一个 Studio 进程再反代 HTTP，那会违背「公用同一个后端」的要求。

**启动与退出处理**：`studio/app.py` 的 `main()` 里硬编码了 `host="127.0.0.1"` 并自己跑 `server.run()`，所以我们的统一入口**不调用** `studio.app.main()`，而是用我们自己的 uvicorn 配置监听 `0.0.0.0:8080`。但必须手动补齐 `main()` 里对运行必要且符合许可证的启动步骤：
- 调用 `studio.core.context._configure_utf8_stdio()` 保证中文 Windows 日志不炸编码。
- 启动时调用 `verify_studio_integrity(trigger="startup")` 检查完整性。
- 按许可证第 5(b) 条在控制台完整打印 `format_anti_resale_banner_lines()` 的免费与防骗声明及作者署名，并在统一外壳页面页脚展示同样的官方仓库链接与免费软件声明。
- 根据 `studio_config.json` 的 `mcp_lan_enabled` 决定是否同步 `MCP_SERVER`（集成默认 `mcp_lan_enabled: false`）。
- 设置环境变量 `TELA_NO_BROWSER=1`、`TELA_DISABLE_AUTO_PATCH=1`，不启动自弹浏览器线程和后台 canvas 自动补丁线程，不在集成模式跑 Studio 自更新。
- 优雅关闭时执行 `MCP_SERVER.stop()`，并停掉 Node worker 子进程。

---

## 6. 导演工作台业务逻辑的「单后端内部接口调用」实现

### 6.1 关键本机实测结论：IPC 选 Windows 命名管道，不用 TCP，也不用 AF_UNIX

2026-12-23 已在本机实测：
- Node 监听 `%TEMP%` 下或 `D:` 盘上的 `.sock` AF_UNIX 文件，均报错 `listen EACCES: permission denied`（本机安全软件策略拦截 AF_UNIX）。
- Node 用 `http.createServer(app).listen("\\\\.\\pipe\\workbench_desk_smoke")` 监听 Windows 命名管道成功；Python 用 `open(r"\\.\pipe\workbench_desk_smoke", "r+b", buffering=0)` 配合 `http.client.HTTPConnection` 自定义 `sock` 包装发出 HTTP/1.1 请求，收到 **200 OK** 与完整 JSON 响应。

因此采用 **Windows 命名管道承载标准 HTTP/1.1** 作为唯一后端与内部 Node 处理器之间的接口通道。它是本机内核 IPC，不占任何 TCP 端口、不经过网卡、局域网无法连接。对 Express 而言它处理的就是标准 HTTP 请求，因此 `express.json`、`multer` 文件上传、`res.sendFile`、SSE `/api/events`、流式 `/api/copilot/chat` 全部按原逻辑工作，不需要写脆弱的 mock req/res 仿真器。

### 6.2 请求分发流程

1. 浏览器向 `http://<LAN-IP>:8080/api/projects`（或其他属于导演台的精确 `/api` 路径）发请求。
2. 主后端 FastAPI 中对应的导演台接口函数收到请求：
   - 从后端持有的 Node 命名管道连接池取一个空闲管道连接，或新建一条管道连接。普通 JSON/上传请求可复用 keep-alive 连接池；SSE `/api/events` 和长流式 `/api/copilot/chat` 每次分配**独立专用连接**，流结束后归还或关闭。
   - 把原始请求方法、路径、`query`、`Content-Type`、请求体字节流原样写入管道（multipart 上传直接流式透传原始字节，不解码重打包，避免文件名和数组字段变形）。
   - 读取 Express 返回的 HTTP 状态码、响应头和响应体。
   - 普通 JSON/二进制响应：返回 FastAPI `Response(status_code, content, headers, media_type)`。
   - SSE / 流式响应（响应头 `text/event-stream` 或分块流式）：用 `StreamingResponse` 边读管道边 yield 给浏览器，浏览器断开时关闭该条命名管道连接，触发 Express 的 `req.on("close")` 清理定时器与监听器（`index.mjs` 第 2066 行已依赖该事件）。
3. 纯静态和超大媒体文件优化：
   - `/3d/*` 由 FastAPI `StaticFiles` 直接从磁盘读取，不经过 Node。
   - `/desk/assets/*` 同样由 FastAPI 直接读 `dist` 静态目录。
   - `/media/...` 与下载类接口（Express 内部调 `res.sendFile(abs)`）可以先直接走管道回传，局域网千兆内性能足够；后续如有大视频下载瓶颈，再优化为 `sendFile` 路径旁路（worker 返回文件路径和响应头，FastAPI 用 `FileResponse` 直接流式发送磁盘文件，安全路径仍由 Express 原代码校验）。

### 6.3 Python 侧命名管道客户端要点（避免踩坑）

- Windows 命名管道的文件句柄**不是 Winsock socket**，不能包成 `socket.socket(fileno=...)`。直接用 `open(pipe_path, "r+b", buffering=0)` 返回的原始文件对象即可。
- 给 `http.client.HTTPConnection` 使用自定义子类，在 `connect()` 中打开命名管道文件并把一个轻量适配器赋给 `self.sock`。适配器至少实现：
  - `sendall(data)`：调用管道文件 `.write(data)`（原始无缓冲 FileIO 每次 write 完整写出，必要时循环写完）。
  - `makefile(mode, bufsize=-1)`：直接返回该无缓冲管道文件对象（已实测 `http.client` 兼容）。
  - `close()`：关闭文件句柄。
  - `settimeout(timeout)`：可用 `ctypes.windll.kernel32.CancelSynchronousIo` 配合读线程实现超时取消，简单做法是在 Python 读取响应头阶段用带超时的读线程/队列防止单次坏连接永久卡死。超时默认：普通 API 60 秒，任务提交类 120 秒；SSE 与 `/api/copilot/chat` 不设读取超时，依靠客户端断开关闭管道。
- `http.client` 默认在非 `Response` 流读完前会保持连接状态，流式响应必须读取到 EOF 或主动关闭该连接后再放回池，SSE 专用连接不回收复用。
- 管道名带当前主后端 PID，如 `\\.\pipe\tela_workbench_desk_<pid>`，避免多次启动冲突。管道 ACL 属于创建进程用户，外部局域网本就无法访问命名管道。

---

## 7. 引擎与显存统一治理（P2 核心，不可跳过）

单后端只解决了「一个入口、一个端口」，还不能自动解决 GPU 显存争抢。单卡 RTX 4090 24 GB 下必须同时做好以下几件事。

### 7.1 常驻 tela 引擎与双端口兼容

- 集成模式下常驻 `tela.exe serve` 只绑定回环地址（如 `127.0.0.1:8080`），由主后端内部访问。8765 兼容转发是否保留按需决定：
  - 若希望 H3 导演工作台桌面版或外部脚本继续直接访问引擎，可继续用现有 `tela_port_forward.py` 转发 8765，但防火墙只允许本机回环访问或在脚本绑 `127.0.0.1:8765`（建议转发监听地址在集成模式固定为 `127.0.0.1`）。
  - 引擎加载模型和推理的 `/v1/*` 全部由唯一后端通过 `httpx.AsyncClient(base_url="http://127.0.0.1:8080", trust_env=False)` 调用。设置 `trust_env=False` 避免 Windows 系统代理把本机回环请求转走。

### 7.2 消除模型/预设漂移

实测证据：
- tela `http.cpp` 的 `resolve_spec` 在请求 `model` 不等于当前 `active_model` 时会去 `model_roots` 探测并切换模型。导演工作台 `server/tela.mjs` 的 `render()` 每次 HTTP 请求体都带 `model: cfg.checkpoint`。
- 当前 `presets/default.txt` 被配置成 Singularity 预设（Pika LoRA + 6 步 knots + Spark），且 tela 在传了 `--checkpoint` 时也会自动套用 `default.txt (auto)`（`serve_restart.log` 已证实）。

治理措施：
1. **预设文件解耦**：
   - 把当前 `C:\AI_Models\minimaxnative\presets\default.txt` 的 Singularity 内容另存为 `presets\singularity.txt`。
   - 从上游核对并恢复 `presets\default.txt` 的官方默认内容。
   - 给 Singularity 启动参数显式加 `--preset singularity.txt`（`start_singularity.bat` 或其专用配置），避免其他 CLI 工具隐式吃到 Pika 6 步参数。
2. **导演工作台锁定模型与托管模式**：
   - 环境变量 `TELA_URL=http://127.0.0.1:8080`（或内部引擎端口）。
   - 环境变量 `TELA_CHECKPOINT=Minimax-h3_Singularity_ref2va_Pruned_v1.3_int8.safetensors`，必须与常驻引擎启动 checkpoint 完全一致。
   - 环境变量 `TELA_EXTERNAL_MANAGED=1`（我们在其 `tela.mjs` 新增的托管开关，MIT 允许）：
     - `killDaemon()` 不再执行 `taskkill /IM tela.exe /F`。外部托管模式下释放显存改为调用引擎 `/free` 或由主后端统一处理。
     - `ensureServeOnce()` 在引擎未 ready 时不自行 spawn 第二个 `tela.exe`，只轮询等待并在超时后报错。
3. **禁用覆盖 tela 二进制**：在导演工作台后端给 `/api/tela/update*` 加托管模式拦截，`TELA_EXTERNAL_MANAGED=1` 时返回禁用提示，保护本地定制的 `0.5.26` 二进制不被上游安装包覆盖。
4. **模型切换走显式入口**：用户需要切换 Singularity ↔ convrot 时，只能在统一外壳的「引擎设置」里点击切换档位，由主后端调用 `POST /api/workbench/engine/profile`：先拒绝新任务并等待现有队列排空 → 停止当前 `tela serve` → 以目标 checkpoint 与 preset 启动 → 轮询 `/health` ready → 恢复接收请求。绝不让前端普通渲染请求隐式切模型。

### 7.3 Studio 出片接入统一引擎的两级方案

Studio 默认通过 `tela render` CLI 子进程出片（`studio/compilers/pipelines.py` 生成参数，`studio/runtime.py` 的 `TaskManager` 用 `subprocess.Popen` 执行）。在常驻 `tela serve` 占用约 19.6 GiB 权重显存时并行跑 CLI 子进程必然争抢显存。

**第一级：GPU 互斥门禁（P2 前半段必须先完成的安全底线）**
- 主后端实现全局 GPU 租约锁 `gpu_lease`（内存锁 + 落盘 `gpu_lease.json` 防崩溃死锁）：
  - Studio 需要执行 CLI 任务（或用户手动切到 `cli-guarded` 模式）时申请 `exclusive-cli` 租约。
  - 申请前先检查常驻引擎 `/health` 的 `jobs_in_progress` 与 `jobs_queued` 为 0，然后调用引擎 `/free` 释放显存，再实测 `nvidia-smi` 空闲显存。
  - 实测若 `/free` 后剩余显存仍不足以运行 Studio 当前参数预算，则进入 `stop-serve` 模式：先停掉常驻 `tela serve` 进程，跑完 Studio CLI 后再重启常驻引擎并等 ready。用配置 `cli_isolation_mode: "auto"` 自动选择，默认保守以实测显存阈值为准。
  - 在租约被 Studio 持有时，导演工作台和基础控制台的出片请求在主后端排队或明确返回「GPU 正被 Studio 任务占用」，不允许直接打爆引擎。
  - 所有 Studio CLI 调用显式带上正确的 `--preset`（例如 `convrot.txt` 或指定预设路径），消除 `default.txt` 隐式套用风险。

**第二级：Studio HTTP `serve` 执行后端（P2 后半段目标，实现后默认启用）**
- 新增 Studio 非签名文件 `studio/serve_backend.py`，配置项 `studio_config.json` 新增 `"tela_exec_mode": "http-serve"` 与 `"tela_serve_url": "http://127.0.0.1:8080"`（修改 `config_store.py` 读取逻辑，按许可证 5(c) 标注）。
- **保留 Studio 的参数编译能力**：继续调用 `studio/compilers/pipelines.py` 生成编译后的 CLI 参数列表与 L0–L6 校验结果，然后在 `serve_backend.py` 里把 CLI 参数翻译成 tela HTTP 请求，不绕过它的编译器。
- 映射规则严格对照 `native/apps/tela/serve/routes.cpp` 与 `docs/cli.md` 实现：
  - `--prompt` → `prompt`；尺寸 `--size` 或 `--width/--height` → `size`；帧数/秒数 → `frames`/`seconds`；`--steps`、`--seed`、`--cfg`、`--sampler` 等映射为一等字段。
  - 其余采样/注意力/LoRA/Spark 等 `key=value` 参数放入 HTTP `options` 列表传递（HTTP `options` 支持任意 CLI `key=value`）。注意若常驻引擎启动时 `--lora` 已 fold，客户端再传同名 lora 语义要实测，避免重复挂载。需要动态 LoRA 的场景由引擎档位配置统一约定。
  - 本地参考图路径转为 `data:` URI 数组放入 `ref`/`images`/`input_reference`（对照 `routes.cpp` 实际字段名），提交前检查总 JSON 字节数。
  - 非 `render` 子命令（如 `upscale`、`refmod`、特殊后处理）先检查 tela HTTP 是否有等价接口；没有的列入「仅允许经第一级互斥门禁执行的 CLI 白名单」，并在界面任务日志明确标注执行路径。
- **任务生命周期**：提交后拿 `jobId` → 每 1–2 秒轮询 `GET /v1/videos/{id}` 更新 Studio `TaskManager` 的进度文本与百分比 → `completed` 后从 `/content` 下载到 Studio 期望的输出目录与命名规则 → 取消时调用 `DELETE /v1/videos/{id}`。所有请求统一带 `X-Tela-Client: tela-studio` 头，保证任务归属一致、取消不会 404。
- **准入验收**：用快照回归比较各典型工作流在独立 CLI 与 HTTP 模式下的有效引擎参数；同 seed 出片对比无可见差异；不支持映射的参数必须在提交前显式报错，严禁静默丢弃。

---

## 8. 局域网单端口安全与鉴权设计

导演工作台 Express 接口原本只监听本机回环、没有登录鉴权，却具备项目删除、文件上传写盘、子进程调用能力。一旦挂到 `0.0.0.0` 上给局域网访问，必须在主后端统一加鉴权。

1. **统一登录与访问令牌**：
   - 配置文件 `workbench_config.json` 保存局域网访问密码（首次启动生成随机初始密码写入文件并打印到控制台，用户可修改）。
   - 提供极简登录页 `/login` 与接口 `POST /api/workbench/auth/login`。验证通过后下发 `HttpOnly` 会话 Cookie（`SameSite=Lax`）。因为外壳和三个 iframe 都是同源，Cookie 自动在所有同源页面与 API 请求中生效。
   - FastAPI 全局鉴权中间件保护除 `/login`、`/api/workbench/auth/login`、外壳必需公开静态图标外的所有路由：`/api/*`（含 Studio 和导演台全部接口）、`/studio`、`/console`、`/desk`、`/static`、`/outputs`、`/media`、`/3d`、SSE 端点。
   - Studio 自己的 MCP LAN 服务默认关闭（`mcp_lan_enabled: false`），避免它另开一个局域网端口。若用户确实要用 Studio MCP，需单独配置 Bearer Token 并在文档注明它会额外监听一个仅 MCP 的端口，不纳入 UI 统一端口。
2. **监听与防火墙**：
   - 主后端监听 `0.0.0.0:8080`（端口可通过 `WORKBENCH_PORT` 覆盖，但所有 UI 始终只用这一个入口端口）。
   - tela `serve` 监听 `127.0.0.1`。
   - Node worker 只监听命名管道，不监听任何 IP 端口。
   - Windows 防火墙入站规则只为统一 WebUI 端口（TCP 8080）放行，复用或参考 `C:\AI_Models\minimaxnative\allow-firewall.bat` 写法新增规则，不为了 WebUI 去开放导演台 8787 或 Studio 17860。
3. **会话与隔离预期**：
   - 本方案定位个人/家庭局域网单用户或小团队受信使用。Studio 的 `TASKS`、`QUEUE_CTRL` 和导演台的任务队列都是单例，多个浏览器共享同一套任务队列。通过会话 Cookie 区分浏览器来源可透传不同 `X-Tela-Client` 桶，默认建议用统一桶 `workbench` 保证基础控制台和 Studio 任务在统一任务列表中可见，并在文档写明共享语义。

---

## 9. 统一后端工程结构与代码改动清单

### 9.1 主后端目录结构（放在 `webui/` 内，遵循 D1=A）

在 `D:\AI\convert\minimaxnative\webui\` 下新增包，不破坏原 `server.py` 单独启动能力：

```
webui/
  server.py                    # 原有 stdlib 控制台，保留可独立运行（未删除）
  workbench/                   # 已实现的统一后端包（python -m webui.workbench）
    __init__.py
    __main__.py                # 启动入口：端口预检→引擎→Node worker→uvicorn；退出清理
    config.py                  # 环境变量配置（默认入口 8080、引擎回环端口 = 入口+1）
    windows_job.py             # Windows Job Object：后端退出/被强杀时自动回收引擎与 worker
    engine_manager.py          # 常驻 tela serve 启停；显存安全阈值保护（空闲 <19GB 拒绝拉起）
    desk_ipc.py                # Node worker 启停 + 命名管道 HTTP 客户端（含 SSE/媒体流）
    app_factory.py             # 组装唯一 FastAPI app：复用 studio.app.app、外壳、控制台/导演台/Studio 挂载、引擎反代、/api 兜底转发
    static/
      shell.html / shell.css / shell.js  # 统一外壳：三页签同源 iframe + 顶部状态栏 + 许可证页脚
  （尚未实现：auth.py / gpu_lease.py / bridge_api.py / bridge_api / desk_routes.py / console_api.py / engine_manager 档位切换）
```

部署侧启动脚本（已部署）：
- `D:\AI\convert\minimaxnative\deploy\start_workbench.bat`（版本管理，GBK 编码）
- `C:\AI_Models\minimaxnative\start_workbench.bat`（部署副本）：设置 `WORKBENCH_*` 环境变量与 `PYTHONPATH`（含主仓与 Studio 固定目录），调用 `C:\Users\Administrator\miniconda3\python.exe -m webui.workbench`。支持 `--no-browser`、`--port <端口>`。
- **原 `C:\AI_Models\minimaxnative\start_singularity.bat` 与 `start.bat` 均未修改**；两者都会占用 8080，不能与统一工作台同时运行。

### 9.2 Studio 固定分支上的最小补丁清单

仓库：`D:\AI\convert\workbench_integrations\tela-studio`，分支 `integration/workbench`（基线 tag `v0.5.8`）。
除注明外均为非签名文件，每个修改文件头部按第 5(c) 条加一行修改说明注释，汇总写进根目录 `INTEGRATION_NOTES.md`。

| 文件 | 改动内容 | 是否在签名表 |
| :--- | :--- | :--- |
| `studio/core/__init__.py` | 在从 `context` 的导入列表与 `__all__` 中补充 `apply_tela_bin_dir`，修复官方 `NameError` | 否 |
| `studio/services/model_env_ops.py` | `_build_mcp_status` 在 `mcp_srv is None` 时返回安全的未运行状态字典，防 `AttributeError` | 否 |
| `studio/core/config_store.py` | 支持集成配置键 `tela_exec_mode`（默认 `http-serve`）、`tela_serve_url`、`tela_client_id` | 否 |
| `studio/serve_backend.py`（新增） | HTTP 适配器：调用 `pipelines` 编译结果并映射为 `/v1/videos`、图片 HTTP 调用、轮询、下载与取消 | 新文件，非原保护文件 |
| `studio/runtime.py` 或任务执行入口 | 按 `tela_exec_mode` 分发到 `serve_backend` 或走 GPU 租约门禁保护的 CLI 路径；调用主后端租约接口（同进程直接函数调用，不开端口） | 否 |
| `studio_config.json`（本地未入库配置） | `tela_bin_dir` 指向 `C:\AI_Models\minimaxnative`（或源码副本内的 `tela.exe`），`tela_exec_mode: "http-serve"`，`mcp_lan_enabled: false`，`auto_check_update: false` | 用户配置文件 |

严禁改动第 4 节列出的 10 个文件。主后端路由清理只在内存中 `app.routes` 列表层面进行（过滤掉 Studio 原 `path == "/"` 与 `path == "/favicon.ico"` 的路由对象并新增 `/studio` 路由），磁盘上的 `studio/static/index.html` 字节不变，响应字节也不变，官方 `verify_studio_integrity()` 继续返回 `ok: true`。

### 9.3 导演工作台固定分支上的最小补丁清单

仓库：`D:\AI\convert\workbench_integrations\h3-director-desk`，分支 `integration/workbench`（基线 tag `v2.0.0`）。MIT 许可，保留 `LICENSE` 与版权声明。

| 文件 | 改动内容 |
| :--- | :--- |
| `vite.config.ts` | `defineConfig` 增加 `base: "/desk/"`，`npm run build` 后主包静态引用变为 `/desk/assets/...`。`director3d` 的构建配置不改，保持 `/3d/` |
| `server/index.mjs` | 抽出并导出 `app`；把末尾的 `app.listen(...)` 放进 `startServer()` 函数，默认直接运行 `node server/index.mjs` 时照常调用；当环境变量 `DIRECTOR_NO_TCP_LISTEN === "1"` 时不调用 `app.listen`、不绑定任何 TCP 端口，只执行初始化逻辑，导出初始化 Promise 供 worker 使用 |
| `scripts/desk_worker.mjs`（新增） | 设置 `DIRECTOR_NO_TCP_LISTEN=1`、`TELA_EXTERNAL_MANAGED=1`、`DIRECTOR_NO_ENGINE=1` 后 import `../server/index.mjs`，拿到 `app` 后用 `app.listen(process.env.DIRECTOR_PIPE_PATH)` 监听指定 Windows 命名管道，并把 `console.log` 重定向到 stderr 避免污染（命名管道模式下 stdout 本来也不走 HTTP，重定向主要用于日志干净）。监听成功后向 stderr 打印 `PIPE_READY` 标记供 Python 等待确认 |
| `server/tela.mjs` | 支持 `TELA_EXTERNAL_MANAGED=1`：`killDaemon()` 不执行 `taskkill /IM tela.exe /F`，改为调用 `/free`；`ensureServeOnce()` 不 spawn 新 `tela.exe`，只轮询已有 `cfg.base` 直到 ready 或超时抛错 |
| `server/index.mjs` 与 `server/telaupdate.mjs` | 托管模式下拦截 `/api/tela/update` 及下载替换二进制接口，返回明确禁用错误；前端隐藏更新入口（定位 `src` 中更新按钮组件加开关或不改前端仅后端拒绝并弹友好提示） |
| `scripts/smoke.mjs` 或新增测试脚本 | 增加命名管道模式下 `GET /api/health`、`/api/projects` 的连通测试 |

前端 `src/api.ts`、`App.tsx`、`views/CopilotDock.tsx`、`views/Director3DView.tsx` **都不需要改路径**，因为 `/api`、`/media`、`/3d` 都在统一后端根上挂载。

---

## 10. 分阶段实施计划与验收标准

开发遵循仓库 `AGENTS.md`：涉及 `webui/` 视觉改动必须实机打开页面检查；单阶段变更满足 `>=250` 行或 `>=5` 文件时按要求跑结构与卫生审计；每次阶段验收通过后提交独立 commit，不在一个巨型 commit 里混合上游代码引入与业务改动。

### P0 收尾：补丁准备、数据备份与 IPC 最小闭环

**已完成部分（无需重做）**：GitHub 两仓库拉取到固定目录并建分支、依赖安装与基线构建验证、官方完整性校验通过、路由零冲突审计、`/api/status` 干净树 200 验证、命名管道 HTTP 连通性实测。

**待做任务**：
1. **备份现有用户数据与配置**（不移动、不覆盖原目录）：
   - 备份 `C:\AI_Models\minimaxnative\presets\default.txt`、`start.bat`、`start_singularity.bat`。
   - 备份 `C:\AI_Models\minimaxnative\Tela-H3-Studio-v0.5.8\studio_config.json`。
   - 备份导演工作台数据目录 `C:\Users\Administrator\AppData\Roaming\minimax-h3-director-desk\data` 下的配置与项目 JSON 索引；大型媒体文件记录路径并确保集成使用同一数据目录时不要两个实例并发写。
2. **落实第 9.2 与 9.3 节中除 HTTP 执行器外的基础补丁**：
   - Studio 分支先提交「补 `apply_tela_bin_dir` 导出 + `_build_mcp_status` 空值保护」小 commit，并用 `studio_config.json` 设 `tela_bin_dir=C:\AI_Models\minimaxnative` 验证直接启动 Studio 不再 `NameError` 且 `/api/integrity/status` 的 `local_ok: true`。验收后关闭这个独立测试进程。
   - 导演台分支提交 `vite.config.ts` `base: "/desk/"` 改动并 `npm run build`，核对 `dist/index.html` 中引用为 `/desk/assets/...`，同时检查 favicon 引用路径并在主后端兼容挂载。提交 `server/index.mjs` 可导入不监听改造与 `scripts/desk_worker.mjs`，本地用命令手动拉起 worker，验证命名管道下 `/api/health` 返回 200。
3. **预设解耦**：备份后把 Singularity 预设拆到 `presets/singularity.txt`、恢复 `default.txt`、更新 `start_singularity.bat` 显式指定预设，回归 `start_singularity.bat` 启动正常且日志 `preset=` 为预期预设。
4. **锁定数据目录与模型参数**：明确集成环境 `DIRECTOR_DATA` 使用独立目录还是正式目录，正式启用前只允许一个导演台实例写同一目录。

**验收与回滚**：所有补丁在各自仓库有独立 commit；主仓库没有非预期脏改动。回滚只需 checkout 回基线 tag 对应分支或切回独立测试目录。

---

### P1：单后端组装与三 UI 同端口托管

**目标**：运行一个 Python 后端进程、开放一个端口（默认 8080，可先用 `127.0.0.1` 联调，阶段验收时切 `0.0.0.0` 局域网实测），三个 UI 全部可用。**在 P2 GPU 互斥门禁完成前，Studio 的出片任务先在后端入口默认锁定并提示，只做界面、模型扫描、历史与预览参数等非出片功能验收；导演台出片允许（走常驻引擎）。**

#### 任务拆解

1. **实现 `app_factory.py` 组装唯一 FastAPI `app`**：
   - 将 Studio 固定目录加入 `sys.path`，导入 `studio.app as studio_app_module`，`app = studio_app_module.app`。
   - 清理内存路由表中 Studio 的 `/` 与 `/favicon.ico` 路由，新增 `/studio` 与 `/studio/` 返回 `studio/static/index.html`（`FileResponse`）。
   - 注册外壳 `/`（返回 `webui/workbench/static/shell.html`）与 `/console`（返回改造后的 Python WebUI 控制台 HTML）。
   - 挂载 `/desk`（`SPAStaticFiles` 指向 `h3-director-desk/dist`）与 `/3d`（`StaticFiles` 指向 `public/3d`，`html=True`）。
2. **移植基础控制台接口 `console_api.py`**：
   - 对照 `webui/server.py` 的 `Handler` 逻辑，把 14 个端点实现为 `/api/console/...` 的 FastAPI 路由（health、models、videos、video 状态/删除/内容流、image、edit、free、savefile、reprobat、image content 等）。
   - 用 `httpx.AsyncClient(trust_env=False)` 调用常驻 tela 引擎 `/health`、`/v1/*`；图片和视频流用 `StreamingResponse` 流式回传，不在内存里一次性缓冲大视频。
   - 改造控制台 HTML 的请求前缀为 `/api/console`。
3. **实现 `desk_ipc.py` 与 `desk_routes.py`**：
   - 从导演台固定仓库源码用脚本自动导出 110 条 `(method, path)` 清单生成路由表（在 `scripts` 提取脚本里写单元测试核对数量与 `server/index.mjs` 一致，不要手写漏掉路由）。
   - 排除 `server/index.mjs` 自身的 SPA `GET *`（不加入转发路由，避免吞掉外壳路由）。
   - FastAPI 收到这些路由的请求后通过命名管道 HTTP 转发；实现普通响应转发、multipart 原样转发、`text/event-stream` 的 `StreamingResponse` 边读边发、客户端断开关闭管道。
   - Node worker 随主后端启动而启动，主后端退出时 terminate 该子进程 PID 并等退出，超时再强制结束；worker 意外崩溃后按退避自动重启（如 1s、2s、4s，最多 5 次）。
4. **统一外壳页 `shell.html/shell.js/shell.css`**：
   - 顶部或左侧页签：「控制台」「导演工作台」「Studio」。支持 URL hash `#console` / `#desk` / `#studio`。
   - 三个同源 iframe 懒加载并 `display:none` 切换保活。
   - 顶部状态栏轮询 `/api/workbench/status`（每 3 秒一次，标签页隐藏时暂停），显示 tela 引擎 `ready`、当前模型名、GPU 显存余量、当前执行器与队列长度。
   - 外壳页脚显示 Studio 作者 `Shawll / panxxpan`、官方仓库链接与免费/防骗说明，页脚链接在新标签页打开（`target="_blank" rel="noopener"`）。
5. **手动执行 Studio 与主后端的启动初始化**：
   - 按第 5.3 节调用 UTF8 stdio、启动完整性校验、打印官方防骗横幅，设置 `TELA_NO_BROWSER=1`、`TELA_DISABLE_AUTO_PATCH=1`，不调用 `studio.app.main()`，由主后端自己的 uvicorn 跑 `app` 并处理退出时的 `MCP_SERVER.stop()`。
6. **写统一启停脚本 `deploy/start_workbench.bat`**：负责启动常驻引擎（或直接拉起 tela 引擎子进程，由 `engine_manager.py` 管理生命周期）、启动唯一 Python 后端并打开 `http://127.0.0.1:8080/`。脚本退出时清理引擎（若引擎由脚本拉起）。

#### P1 验收清单（全部实机执行并留记录）

- 进程与端口核验：
  - 监听 `8080` 的只有主后端 Python 进程；
  - Node worker 不存在任何 TCP `LISTENING` 端口（用 `netstat -ano` 按 Node PID 过滤验证为空）；
  - 不存在第二个 Python uvicorn/Studio Web 服务端口（17860 无监听或已被明确关闭）；
  - 局域网只开放 8080（集成模式下引擎也只绑 `127.0.0.1`）。
- 三页签界面与路由：
  - 本机通过 `http://127.0.0.1:8080/` 打开，局域网另一台电脑（或本机以局域网 IP `http://192.168.110.182:8080/` 模拟）打开同一页面，三个页签都能正常加载；
  - 连续来回切换页签 10 次，导演台表单草稿和 Studio 页面状态不丢；
  - Studio 的 `GET /api/integrity/status` 返回 `local_ok: true`、`tampered_files: []`，页面中作者头像、署名、免费与防骗声明完整可见；
  - 导演工作台 SPA 在 `/desk/` 下样式、脚本、图片正常，点开 3D 导演台 `/3d/?instanceId=...` 能加载出 Three.js 场景（检查 WebGL canvas 非纯黑报错）。
- 同后端 API 实测：
  - 控制台页通过 `/api/console/health` 和 `/api/console/models` 正常拉取引擎状态与模型；
  - 导演台页 `/api/projects`、`/api/workflows` 返回正常；`EventSource("/api/events")` 保持连接并收到 `event: ready` 事件；在页面上传一个图片资产，走通 multipart 原样转发与 `/media/...` 图片回显。
  - Studio 页模型目录扫描正常，`/api/preview-cmd` 参数预览返回正常。
- 出片链路（仅导演台对常驻引擎）：
  - 在导演台提交一个 3 秒低分辨率测试镜头，确认全程只有一个 `tela.exe` 推理进程，`/health` 的任务计数增加，完成后视频可正常播放下载，引擎当前模型保持 Singularity 不变。
- 视觉验收：按 `AGENTS.md` 零虚报规则保存三个页签全屏截图，检查无双重滚动条错位、无顶栏遮挡、无 iframe 高度塌陷、无署名被裁切。
- 关闭与回滚：关闭主后端后 Node worker 退出、8080 释放，不残留 `node.exe` 孤儿进程；原 `server.py` 仍可独立启动使用。

---

### P2：统一 GPU 引擎与 Studio 出片后端

**前置**：P1 全部通过。在 GPU 互斥门禁合入并验收前，禁止手动在集成模式并发跑 Studio `tela render` 和常驻引擎。

1. **落地 `gpu_lease.py` 互斥门禁**：
   - 实现内存锁 + `gpu_lease.json` 落盘租约，主后端启动时清理无主旧租约（核对持有进程 PID 已退出）。
   - 完成第 7.3 节第一级 `exclusive-cli` 流程，并实测常驻引擎 `/free` 后 `nvidia-smi` 真实空闲显存，据此决定默认 `free` 模式或 `stop-serve` 模式阈值。
   - Studio CLI 参数注入显式 `--preset`（按权重对应 `convrot.txt` 或 `singularity.txt` 等明确预设）消除 `default.txt` 污染。
   - 导演台与控制台提交渲染前经过同一租约协调：Studio 独占 GPU 时前端状态栏显示「GPU 被 Studio 任务占用」，导演台任务进入主后端等待队列或明确返回可重试的忙提示，不硬闯。
2. **完成 `tela.mjs` 与 `telaupdate.mjs` 托管模式补丁并验收**：
   - 点击导演台原有的释放/重启引擎入口不会杀掉共享 `tela.exe`。
   - 更新引擎接口在托管模式下被拒绝且不下载文件。
3. **开发 Studio HTTP `serve` 执行后端（`serve_backend.py`）**：
   - 按第 7.3 节第二级实现参数编译结果到 HTTP 请求与 `options` 的映射。
   - 建立参数映射单元测试，对照 `native/apps/tela/serve/routes.cpp` 的字段解析表覆盖至少 80% 常用字段，剩余字段清单列入文档。
   - 建立 CLI vs HTTP 对照测试快照集：文生视频、单参考图生视频、多参考 ref2va、首尾帧、音频开关、常用 Spark/knots 预设。
4. **引擎档位切换 `engine_manager.py` + `POST /api/workbench/engine/profile`**：
   - 支持在 `singularity` 和 `convrot` 两个白名单档位间显式切换，切换前排空任务，切换后同步更新导演台 `TELA_CHECKPOINT` 上下文（若模型名动态变化，重启 Node worker 并注入新的 `TELA_CHECKPOINT` 环境变量，防止旧 checkpoint 把新引擎权重切走）。

**P2 验收清单**：
- 连续交替执行「导演台视频 → Studio 任务 → 基础控制台视频」各 3 次，全程不出现 OOM 或 WDDM 显存颠簸卡死，`nvidia-smi` 峰值留有余量，同一时刻不出现两个加载模型的推理进程争抢显存。
- 默认 `http-serve` 模式下运行 Studio 任务时，系统始终只有常驻 `tela.exe` 一个推理进程，没有新 `tela render` 子进程。
- 提交任务后取消 Studio 任务，tela 引擎对应 job 被 `DELETE` 取消，导演台排队任务随后正常执行。
- 同 seed 对照测试画面 1:1 对比无可见差异。按仓库规则打开成片检查首、中、末帧及人物眼部、手部 1:1 原生分辨率裁切，无重影、死眼、肢体融化、色偏或闪烁。
- 强杀主后端模拟异常退出后重启，无死锁租约残留，端口和子进程状态干净。

---

### P3：局域网单端口加固与完整验收

**前置**：P2 通过。

1. **开启 `auth.py` 登录鉴权中间件**：保护所有 UI 路径与 API，确认未登录直接请求 `/api/projects`、`/api/settings`、`/outputs/...`、`/studio`、`/desk/`、`/api/events` 均返回 401/302 到登录页，登录后各 iframe 正常复用会话。
2. **防火墙与安全收敛**：
   - 新增脚本仅放行统一端口 8080 入站 TCP，不开放 Studio 17860、导演台 8787 或引擎 8080 给局域网。
   - 引擎监听地址核对为 `127.0.0.1`，Node worker 确认只走命名管道。
3. **局域网实机验证**：
   - 使用局域网内另一台设备（手机或另一台电脑）访问 `http://<本机局域网IP>:8080/`，登录后分别测试三个页签的上传、参数保存、出片、视频播放与下载、Studio 历史记录查看。
   - 验证 SSE 经局域网客户端长时间连接不断流，代理/系统缓存不误缓存 HTML 与 API（外壳与 Studio 页面响应带 `Cache-Control: no-cache`）。
4. **长跑稳定性**：连续运行 24 小时或连续跑 20 个混合任务，检查内存泄漏、命名管道连接泄漏、文件句柄泄漏（Windows 句柄数在资源管理器/性能监视器中观察）和日志膨胀。给 `desk_ipc` 设置空闲连接回收与最大管道池上限。

---

### P4：跨模块业务联动与体验增强（可选，按需）

通过主后端的 `bridge_api.py` 提供纯后端 API 联动，不依赖跨页 DOM 操作：
1. **统一任务中心**：`GET /api/workbench/tasks` 聚合 tela `/v1/videos`、导演台 `/api/jobs`、Studio `/api/task` 与 `/api/queue`，在统一外壳的抽屉面板展示进度、来源、错误和取消按钮。取消请求按来源分发到引擎 `DELETE /v1/videos/{id}`、导演台取消接口或 Studio 任务取消接口。
2. **资产互通**：
   - Studio 生成结果一键「送入导演台资产库」：主后端从本地 Studio `outputs` 目录读取文件，向内部导演台接口 `POST /api/projects/{pid}/assets` 发起 multipart 上传（走本机内部调用或复用命名管道，中文文件名做 UTF-8 编码并用 `fixUploadName` 实测）。
   - 导演台镜头参考图/尾帧一键「送入 Studio 作为参考图」：通过 Studio 现有上传接口（先读 `studio/routes/generation_routes.py` 确认 `/api/upload` 的参数契约再实现）提交并回填 Studio 参数。
3. **统一提示词与预设模板桥接**：评估把 Studio 的 H3 提示词优化技能（`h3_prompt_skill.py`，非签名文件）暴露为主后端接口 `/api/workbench/prompt/optimize`，供导演台分镜提示词直接调用。注意检查该接口是否调用外部 LLM（`llm_provider` 配置），个人本地离线时提示未配置即可，不擅自外发剧本内容。

---

## 11. 验证命令速查（Windows PowerShell）

```powershell
# 1. 核对固定目录代码版本
git -C D:\AI\convert\workbench_integrations\tela-studio rev-parse HEAD
git -C D:\AI\convert\workbench_integrations\tela-studio branch --show-current
git -C D:\AI\convert\workbench_integrations\h3-director-desk rev-parse HEAD
git -C D:\AI\convert\workbench_integrations\h3-director-desk branch --show-current

# 2. 核对局域网统一端口与回环内部端口（Node worker 不应出现在任何 TCP LISTENING 中）
netstat -ano | findstr "LISTENING" | findstr ":8080 :8081 :8765 :17860 :8787"

# 3. 主后端自身健康与引擎状态
curl.exe -s http://127.0.0.1:8080/api/workbench/status

# 4. 三类接口经同一个端口 8080 访问
curl.exe -s http://127.0.0.1:8080/health
curl.exe -s http://127.0.0.1:8080/v1/models
curl.exe -s http://127.0.0.1:8080/api/integrity/status
curl.exe -s http://127.0.0.1:8080/api/projects

# 5. 重建导演工作台前端产物（改动 vite.config.ts 后）
cd /d D:\AI\convert\workbench_integrations\h3-director-desk
npm run build
```

---

## 12. 决策记录与进度看板

### 12.1 已拍板记录

- D1 主 WebUI：**A，Python WebUI `D:\AI\convert\minimaxnative\webui`**。
- D2 网络与端口：**局域网访问 + 统一端口**（**入口端口 8080**，主后端监听 `0.0.0.0:8080`；引擎只绑 `127.0.0.1:8081`；Node worker 只走命名管道；登录鉴权在 P3 实现，当前尚未启用）。
- D3 使用性质：**个人用**。遵守 Studio 社区许可证免费、禁转卖、保留署名与完整性模块条款。
- 第三方代码来源：**GitHub 官方仓库拉取至固定目录 `D:\AI\convert\workbench_integrations`**，已完成。
- 后端形态：**所有 UI 共用一个 FastAPI 后端，通过 HTTP 接口调用**。Studio 与基础控制台在该进程内执行；导演台 Node 业务处理由该后端通过命名管道内部接口调用，不开任何额外 TCP 端口。

### 12.2 进度看板

| 阶段/事项 | 状态 | 证据或 commit | 备注 |
| :--- | :--- | :--- | :--- |
| Gate 0 决策拍板 | 已完成 | 2026-12-23 用户确认 | 见 12.1 |
| GitHub 拉取 Studio `v0.5.8` 至固定目录 | 已完成 | `D:\AI\convert\workbench_integrations\tela-studio`，commit `04c0fb9`，分支 `integration/workbench` | 官方完整性 `ok: true` |
| GitHub 拉取导演台 `v2.0.0` 至固定目录 | 已完成 | `D:\AI\convert\workbench_integrations\h3-director-desk`，commit `93bf270`，分支 `integration/workbench` | 构建产物哈希与安装版一致 |
| 路由冲突审计与 IPC 选型实测 | 已完成 | 本文第 5.2、6.1 节 | Studio ∩ 导演台路径为 0；AF_UNIX 被禁，命名管道 HTTP 200 |
| P0 收尾：Studio 最小补丁（导出 apply_tela_bin_dir、MCP 空值保护、studio_config.json） | 已完成 | 2026-12-23 本地提交；`verify_studio_integrity` → `local_ok: true` | 两个非保护文件，文件头已按许可证 5(c) 标注 |
| P0 收尾：导演台补丁（`base:"/desk/"` 重建、可导入不监听、`desk_worker.mjs`、`TELA_EXTERNAL_MANAGED`） | 已完成 | 2026-12-23 本地提交；`dist/index.html` 引用 `/desk/assets/...` | 命名管道实测 `PIPE_READY`、SSE、multipart、媒体 Range 206 均通过 |
| P0 收尾：预设解耦（`presets/singularity.txt`、恢复官方 default） | 未做 | | 当前统一引擎仍沿用 `presets/default.txt`（Singularity 内容）与原 `start.bat` 完全一致 |
| P1 单后端组装与三 UI 同端口托管（入口 8080） | 已完成（引擎真实冷启动待旧实例停止后验收） | `webui/workbench/` + `deploy/start_workbench.bat` + `C:\AI_Models\minimaxnative\start_workbench.bat` | 用替代端口 18080/18081 实测：三页 200、控制台 `/health`/`/v1/models`、导演台 `/api/health`/`/api/projects`/SSE/上传/媒体、Studio `/api/status`/`/api/preview-cmd`/`/api/integrity/status` 全通；worker 无 TCP 监听；强杀后端后 Job Object 自动清理 worker；显存不足时拒绝拉起第二个引擎 |
| P2 GPU 互斥与 Studio HTTP serve 执行后端 | 未开始 | | Studio 出片在 P2 前需人工避免与常驻引擎并发 |
| P3 局域网鉴权与单端口加固 | 未开始 | | 局域网开放前必须完成鉴权（当前 `/api/*`、`/studio` 等无登录保护） |
| P4 跨模块业务桥接 | 未开始，可选 | | P2 稳定后实施 |
