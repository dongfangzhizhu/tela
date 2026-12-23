"""Assemble the single unified FastAPI app.

The app instance of Tela Studio (`studio.app.app`) is reused in-process: its routes, singletons,
static mounts (/static, /outputs) and middleware stay intact. We only move its `/` page to `/studio`,
then add the workbench shell, the tela console at `/console`, the director desk SPA at `/desk`, the 3D
sub-app at `/3d`, engine passthrough routes (`/v1/*`, `/health`, `/free`, `/ui/*`) and the named-pipe
forwarder for all remaining director-desk `/api/*` and `/media/*` requests.
"""

from __future__ import annotations

import logging
import mimetypes
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import httpx
from fastapi import FastAPI, Request
from fastapi.responses import FileResponse, JSONResponse, Response, StreamingResponse
from fastapi.staticfiles import StaticFiles
from starlette.concurrency import run_in_threadpool
from starlette.exceptions import HTTPException as StarletteHTTPException

from .config import WorkbenchConfig
from .desk_ipc import DeskWorker
from .engine_manager import EngineManager

log = logging.getLogger("workbench.app")

HOP_BY_HOP = {
    "connection",
    "keep-alive",
    "proxy-authenticate",
    "proxy-authorization",
    "te",
    "trailers",
    "transfer-encoding",
    "upgrade",
    "content-length",
}
ENGINE_REQUEST_HEADERS = ("accept", "content-type", "authorization", "x-tela-client", "range", "if-range")
DESK_REQUEST_HEADERS = ("accept", "content-type", "authorization", "x-filename", "range", "if-range")


@dataclass
class WorkbenchContext:
    cfg: WorkbenchConfig
    engine: EngineManager
    desk: DeskWorker
    studio_version: str = ""
    integrity: dict[str, Any] = field(default_factory=dict)


class SPAStaticFiles(StaticFiles):
    """StaticFiles with SPA fallback: unknown non-file paths return index.html."""

    async def get_response(self, path: str, scope):
        try:
            response = await super().get_response(path, scope)
        except StarletteHTTPException as exc:
            if exc.status_code == 404:
                return await super().get_response("index.html", scope)
            raise
        if response.status_code == 404:
            return await super().get_response("index.html", scope)
        return response


def _filter_headers(headers) -> dict[str, str]:
    return {k: v for k, v in headers.items() if k.lower() not in HOP_BY_HOP}


def _json_error(message: str, status: int = 502) -> JSONResponse:
    return JSONResponse(
        {"ok": False, "error": {"message": message, "type": "workbench_proxy_error", "code": status}},
        status_code=status,
    )


def _request_headers(request: Request, allowed: tuple[str, ...]) -> dict[str, str]:
    headers: dict[str, str] = {}
    for name in allowed:
        value = request.headers.get(name)
        if value:
            headers[name] = value
    return headers


def _remove_studio_root_route(app: FastAPI) -> None:
    """Drop Studio's '/' page in memory only; the protected studio/static/index.html is untouched."""
    routes = app.router.routes
    kept = []
    removed = 0
    for route in routes:
        if getattr(route, "path", None) == "/":
            removed += 1
            continue
        kept.append(route)
    if removed:
        app.router.routes = kept
        log.info("moved Studio root page from / to /studio (%d route removed)", removed)


def build_app(ctx: WorkbenchContext) -> FastAPI:
    cfg = ctx.cfg

    # --- Studio (in-process reuse) -------------------------------------------------------------
    import studio.app as studio_module
    from studio.core import verify_studio_integrity

    app: FastAPI = studio_module.app
    ctx.studio_version = getattr(studio_module, "STUDIO_VERSION", "")
    try:
        integrity = verify_studio_integrity(trigger="startup")
    except Exception as exc:  # noqa: BLE001
        integrity = {"ok": False, "local_ok": False, "reason": str(exc), "tampered_files": []}
    ctx.integrity = {
        "ok": bool(integrity.get("ok")),
        "local_ok": bool(integrity.get("local_ok")),
        "reason": integrity.get("reason", ""),
        "tampered_files": integrity.get("tampered_files", []),
    }
    _remove_studio_root_route(app)

    shell_dir = Path(__file__).resolve().parent / "static"
    studio_index = cfg.studio_root / "studio" / "static" / "index.html"
    console_dir = cfg.console_dir
    console_index = console_dir / "index.html"
    desk_dist = cfg.desk_root / "dist"
    desk_3d = cfg.desk_root / "public" / "3d"

    # --- middleware: HTML / API responses must not be cached; block Studio self-update ---------
    blocked_update_paths = {
        "/api/update/prepare",
        "/api/update/rollback",
        "/api/update/restart",
        "/api/update/skip",
        "/api/update/ack-result",
        "/canvas/patch/install",
        "/canvas/patch/rollback",
    }

    @app.middleware("http")
    async def _workbench_no_cache(request: Request, call_next):
        path = request.url.path
        if request.method == "POST" and path in blocked_update_paths:
            return JSONResponse(
                {
                    "ok": False,
                    "error": "统一工作台集成模式下已禁用 Tela Studio 自动更新/补丁覆盖，请手动更新固定目录源码。",
                },
                status_code=403,
            )
        response = await call_next(request)
        if (
            path in ("/", "/console", "/console/", "/studio", "/studio/", "/desk", "/desk/")
            or path.startswith("/api/")
        ):
            response.headers.setdefault("Cache-Control", "no-cache")
        return response

    # --- static assets for the shell itself ---------------------------------------------------
    app.mount("/workbench-ui", StaticFiles(directory=str(shell_dir)), name="workbench_ui")

    # --- shell + console pages ----------------------------------------------------------------
    @app.get("/", include_in_schema=False)
    async def workbench_shell() -> FileResponse:
        return FileResponse(shell_dir / "shell.html", media_type="text/html; charset=utf-8")

    @app.get("/console", include_in_schema=False)
    @app.get("/console/", include_in_schema=False)
    async def console_page() -> Response:
        if not console_index.is_file():
            return _json_error(f"console page not found: {console_index}", 404)
        return FileResponse(console_index, media_type="text/html; charset=utf-8", headers={"Cache-Control": "no-cache"})

    # --- Studio page at /studio (original bytes, protected index.html untouched) ---------------
    @app.get("/studio", include_in_schema=False)
    @app.get("/studio/", include_in_schema=False)
    async def studio_page() -> Response:
        if not studio_index.is_file():
            return _json_error(f"studio page not found: {studio_index}", 404)
        return FileResponse(studio_index, media_type="text/html; charset=utf-8", headers={"Cache-Control": "no-cache"})

    # --- tela console assets under /ui (config endpoint must precede the static mount) --------
    @app.get("/ui/api/config", include_in_schema=False)
    async def console_ui_config(request: Request) -> Response:
        return await _proxy_engine(request, "/ui/api/config", cfg)

    if console_dir.is_dir():
        app.mount("/ui", StaticFiles(directory=str(console_dir)), name="console_ui")

    # --- resident engine passthrough (used by the console page) --------------------------------
    @app.api_route("/health", methods=["GET"], include_in_schema=False)
    async def engine_health(request: Request) -> Response:
        return await _proxy_engine(request, "/health", cfg)

    @app.api_route("/free", methods=["POST"], include_in_schema=False)
    async def engine_free(request: Request) -> Response:
        return await _proxy_engine(request, "/free", cfg)

    @app.api_route(
        "/v1/{full_path:path}",
        methods=["GET", "POST", "PUT", "PATCH", "DELETE", "OPTIONS", "HEAD"],
        include_in_schema=False,
    )
    async def engine_v1(full_path: str, request: Request) -> Response:
        return await _proxy_engine(request, "/v1/" + full_path, cfg)

    # --- director desk front-end + 3D sub-app --------------------------------------------------
    if desk_dist.is_dir():
        app.mount("/desk", SPAStaticFiles(directory=str(desk_dist), html=True), name="desk_spa")
    else:
        log.error("director desk dist directory not found: %s", desk_dist)
    if desk_3d.is_dir():
        app.mount("/3d", StaticFiles(directory=str(desk_3d), html=True), name="desk_3d")

    @app.get("/favicon.svg", include_in_schema=False)
    async def favicon_svg() -> Response:
        candidate = desk_dist / "favicon.svg"
        if candidate.is_file():
            return FileResponse(candidate, media_type="image/svg+xml")
        candidate = console_dir / "favicon.svg"
        if candidate.is_file():
            return FileResponse(candidate, media_type="image/svg+xml")
        return _json_error("favicon not found", 404)

    # --- workbench status ----------------------------------------------------------------------
    @app.get("/api/workbench/status", include_in_schema=False)
    async def workbench_status() -> JSONResponse:
        engine_status = await run_in_threadpool(ctx.engine.status)
        desk_health = await run_in_threadpool(ctx.desk.health)
        desk_info = ctx.desk.status()
        health = engine_status.get("health", {})
        return JSONResponse(
            {
                "ok": True,
                "entry": {"host": cfg.host, "port": cfg.port},
                "engine": {
                    "base": engine_status.get("base"),
                    "owned": engine_status.get("owned"),
                    "external_reused": engine_status.get("external_reused"),
                    "alive": engine_status.get("alive"),
                    "pid": engine_status.get("pid"),
                    "start_error": engine_status.get("start_error"),
                    "ready": bool(health.get("ready")),
                    "status": health.get("status") or ("unreachable" if not health.get("ok") else ""),
                    "error": health.get("error", ""),
                    "gpu": health.get("gpu", ""),
                    "version": health.get("version", ""),
                    "vram_free_mb": health.get("vram_free_mb"),
                    "vram_total_mb": health.get("vram_total_mb"),
                    "jobs_in_progress": health.get("jobs_in_progress"),
                    "jobs_queued": health.get("jobs_queued"),
                    "model": health.get("model") or cfg.engine_checkpoint,
                },
                "desk": {**desk_info, "ok": bool(desk_health.get("ok")), "error": desk_health.get("error", "")},
                "studio": {"version": ctx.studio_version, "integrity": ctx.integrity},
            }
        )

    # --- director desk media + API catch-all (must stay last) --------------------------------
    @app.api_route("/media/{full_path:path}", methods=["GET", "HEAD"], include_in_schema=False)
    async def desk_media(full_path: str, request: Request) -> Response:
        return await _proxy_desk(request, "/media/" + full_path, ctx)

    @app.api_route(
        "/api/{full_path:path}",
        methods=["GET", "POST", "PUT", "PATCH", "DELETE", "OPTIONS", "HEAD"],
        include_in_schema=False,
    )
    async def desk_api_catch_all(full_path: str, request: Request) -> Response:
        return await _proxy_desk(request, "/api/" + full_path, ctx)

    # quiet noisy uvicorn logs from Studio's own app title etc.
    mimetypes.init()
    return app


# ---------------------------------------------------------------------------------------------
# Proxy helpers (engine via httpx, desk via named-pipe http.client)
# ---------------------------------------------------------------------------------------------


async def _proxy_engine(request: Request, target_path: str, cfg: WorkbenchConfig) -> Response:
    base = f"http://{cfg.engine_host}:{cfg.engine_port}"
    query = request.url.query
    url = base + target_path + (("?" + query) if query else "")
    headers = _request_headers(request, ENGINE_REQUEST_HEADERS)
    headers["accept-encoding"] = "identity"
    body = await request.body() if request.method not in ("GET", "HEAD") else None

    client = httpx.AsyncClient(trust_env=False, timeout=httpx.Timeout(None, connect=5.0))
    try:
        upstream_request = client.build_request(request.method, url, headers=headers, content=body)
        upstream = await client.send(upstream_request, stream=True)
    except Exception as exc:  # noqa: BLE001
        await client.aclose()
        return _json_error(f"engine unreachable at {base}: {exc}", 502)

    async def stream_body():
        try:
            async for chunk in upstream.aiter_raw():
                if chunk:
                    yield chunk
        finally:
            try:
                await upstream.aclose()
            except Exception:  # noqa: BLE001
                pass
            await client.aclose()

    return StreamingResponse(
        stream_body(),
        status_code=upstream.status_code,
        headers=_filter_headers(upstream.headers),
        media_type=upstream.headers.get("content-type"),
    )


async def _proxy_desk(request: Request, target_path: str, ctx: WorkbenchContext) -> Response:
    query = request.url.query
    path_qs = target_path + (("?" + query) if query else "")
    headers = _request_headers(request, DESK_REQUEST_HEADERS)
    body = await request.body() if request.method not in ("GET", "HEAD") else None
    try:
        conn, resp = await run_in_threadpool(ctx.desk.open_request, request.method, path_qs, headers, body)
    except Exception as exc:  # noqa: BLE001
        log.warning("desk IPC request failed: %s %s: %s", request.method, path_qs, exc)
        return JSONResponse({"ok": False, "error": f"desk worker unavailable: {exc}"}, status_code=502)

    out_headers: dict[str, str] = {}
    for name, value in resp.getheaders():
        if name.lower() in HOP_BY_HOP:
            continue
        out_headers[name] = value

    def stream_body():
        try:
            while True:
                reader = getattr(resp, "read1", None)
                chunk = reader(65536) if reader is not None else resp.read(65536)
                if not chunk:
                    break
                yield chunk
        finally:
            try:
                resp.close()
            except Exception:  # noqa: BLE001
                pass
            try:
                conn.close()
            except Exception:  # noqa: BLE001
                pass

    return StreamingResponse(
        stream_body(),
        status_code=resp.status,
        headers=out_headers,
        media_type=resp.getheader("content-type"),
    )
