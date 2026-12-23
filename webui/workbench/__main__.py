"""Entry point: `python -m webui.workbench`.

Starts (in order) the resident tela engine on a loopback port, the director-desk Node worker on a
Windows named pipe, and the single FastAPI backend on the public entry port (default 0.0.0.0:8080).
"""

from __future__ import annotations

import argparse
import logging
import os
import socket
import sys
import threading
import time
import webbrowser

from .config import WorkbenchConfig

log = logging.getLogger("workbench")


def _setup_logging(level: str) -> None:
    logging.basicConfig(
        level=getattr(logging, level.upper(), logging.INFO),
        format="%(asctime)s [workbench] %(levelname)s %(name)s: %(message)s",
        datefmt="%H:%M:%S",
        stream=sys.stdout,
    )
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(errors="replace")
        except Exception:  # noqa: BLE001
            pass


def _port_problem(host: str, port: int) -> str:
    family = socket.AF_INET6 if ":" in host else socket.AF_INET
    sock = socket.socket(family, socket.SOCK_STREAM)
    try:
        if hasattr(socket, "SO_EXCLUSIVEADDRUSE"):
            try:
                sock.setsockopt(socket.SOL_SOCKET, socket.SO_EXCLUSIVEADDRUSE, 1)
            except OSError:
                pass
        sock.bind((host, port))
        return ""
    except OSError as exc:
        return str(exc)
    finally:
        sock.close()


def _lan_addresses() -> list[str]:
    found: list[str] = []
    try:
        for info in socket.getaddrinfo(socket.gethostname(), None, socket.AF_INET):
            address = info[4][0]
            if not address.startswith("127.") and address not in found:
                found.append(address)
    except OSError:
        pass
    return found


def _open_browser_later(url: str) -> None:
    time.sleep(1.8)
    try:
        webbrowser.open(url)
    except Exception:  # noqa: BLE001
        pass


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m webui.workbench", description="tela unified workbench backend")
    parser.add_argument("--host", default="", help="public listen host (overrides WORKBENCH_HOST)")
    parser.add_argument("--port", type=int, default=0, help="public listen port (overrides WORKBENCH_PORT)")
    parser.add_argument("--no-browser", action="store_true", help="do not open the shell page automatically")
    parser.add_argument("--print-config", action="store_true", help="print resolved config and exit")
    args = parser.parse_args(argv)

    if args.host:
        os.environ["WORKBENCH_HOST"] = args.host
    if args.port:
        os.environ["WORKBENCH_PORT"] = str(args.port)
    if args.no_browser:
        os.environ["WORKBENCH_NO_BROWSER"] = "1"

    cfg = WorkbenchConfig.from_env()
    if args.print_config:
        from .config import describe

        print("\n".join(describe(cfg)))
        return 0

    _setup_logging(cfg.log_level)
    os.environ.setdefault("TELA_NO_BROWSER", "1")
    os.environ.setdefault("TELA_DISABLE_AUTO_PATCH", "1")

    problem = _port_problem(cfg.host, cfg.port)
    if problem:
        log.error("entry port %s:%s is not available: %s", cfg.host, cfg.port, problem)
        log.error("close the process using this port first (an old start_singularity.bat instance also uses 8080).")
        return 1

    # Make the fixed integration checkouts importable before Studio is imported.
    for path in (str(cfg.repo_root), str(cfg.studio_root)):
        if path not in sys.path:
            sys.path.insert(0, path)
    os.chdir(str(cfg.tela_root))

    cfg.ensure_dirs()

    from .app_factory import WorkbenchContext, build_app
    from .desk_ipc import DeskWorker
    from .engine_manager import EngineManager
    from .windows_job import ProcessJob

    job = ProcessJob()
    engine = EngineManager(cfg, job)
    engine.start()
    desk = DeskWorker(cfg, engine.base_url, job)
    try:
        desk.start()
    except Exception as exc:  # noqa: BLE001
        log.error("director desk worker failed to start: %s", exc)
        log.error("the desk tab will show 502 errors until this is fixed; console and Studio remain available")

    ctx = WorkbenchContext(cfg=cfg, engine=engine, desk=desk)
    app = build_app(ctx)

    try:
        from studio.core import format_anti_resale_banner_lines
        from studio.core import STUDIO_VERSION

        banner_1, banner_2 = format_anti_resale_banner_lines()
    except Exception:  # noqa: BLE001
        banner_1, banner_2, STUDIO_VERSION = "", "", ctx.studio_version

    local_url = f"http://127.0.0.1:{cfg.port}/"
    print("=" * 70)
    print("  tela 统一工作台 (Unified Workbench)")
    print("-" * 70)
    print(f"  入口        : {local_url}")
    for address in _lan_addresses():
        print(f"  局域网      : http://{address}:{cfg.port}/")
    print(f"  控制台      : {local_url}console   (引擎 API 经统一后端代理: /v1, /health, /free)")
    print(f"  导演工作台  : {local_url}desk/     (Node 处理器经命名管道调用，无 TCP 端口)")
    print(f"  工作室      : {local_url}studio    (Tela Studio v{ctx.studio_version or STUDIO_VERSION})")
    print(f"  推理引擎    : {engine.base_url}  (仅回环，内部托管={engine.owned or engine.external_reused})")
    print(f"  数据目录    : {cfg.data_dir}")
    if engine.start_error:
        print(f"  [引擎警告]  {engine.start_error}")
    if not ctx.integrity.get("ok"):
        print(f"  [完整性警告] {ctx.integrity.get('reason')}")
    if banner_1:
        print("-" * 70)
        print(banner_1)
        print(banner_2)
    print("=" * 70, flush=True)

    if cfg.open_browser and os.environ.get("WORKBENCH_NO_BROWSER") != "1":
        threading.Thread(target=_open_browser_later, args=(local_url,), daemon=True).start()

    import uvicorn

    config = uvicorn.Config(
        app,
        host=cfg.host,
        port=cfg.port,
        log_level=cfg.log_level if cfg.log_level in ("critical", "error", "warning", "info", "debug") else "info",
        access_log=False,
        timeout_keep_alive=30,
    )
    server = uvicorn.Server(config)
    try:
        server.run()
    except KeyboardInterrupt:
        pass
    finally:
        print("\n[workbench] shutting down...", flush=True)
        try:
            from studio.app import MCP_SERVER  # type: ignore

            MCP_SERVER.stop()
        except Exception:  # noqa: BLE001
            pass
        desk.stop()
        engine.stop()
        job.close()
        print("[workbench] stopped.", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
