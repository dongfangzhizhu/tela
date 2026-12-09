"""tela WebUI - a same-origin front end for `tela serve`.

`tela serve` sends no CORS headers, so a page opened from another origin cannot
call it directly. This process serves the page and proxies `/api/*` to the
engine, which also keeps the browser from having to know the engine port.

    python webui/server.py                       # http://127.0.0.1:8770
    python webui/server.py --host 0.0.0.0        # share on the LAN
    python webui/server.py --port 8771 --tela http://127.0.0.1:8765

Every browser gets its own `tela_uid` cookie, forwarded to the engine as
`X-Tela-Client`. The engine keeps each job in the bucket of whoever created it,
so two people on the same LAN never see each other's renders.

Standard library only; no build step, no pip install.
"""

from __future__ import annotations

import argparse
import http.client
import json
import os
import re
import secrets
import socket
import sys
import time
import urllib.parse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
DEFAULT_TELA = os.environ.get("TELA_SERVER", "http://127.0.0.1:8765")
# Cold renders spend minutes in prompt encoding; never cut the proxy short.
PROXY_TIMEOUT = float(os.environ.get("TELA_TIMEOUT", "3600"))

UID_COOKIE = "tela_uid"
UID_PATTERN = re.compile(r"^[0-9a-f]{16}$")
CLIENT_HEADER = "X-Tela-Client"
# The engine treats this as "show me every job" - the operator view, opt-in only.
CLIENT_ALL = "*"


def cookie_value(header: str, name: str) -> str:
    for chunk in header.split(";"):
        key, _, value = chunk.strip().partition("=")
        if key == name:
            return value.strip()
    return ""


def split_base(base: str) -> tuple[str, int, str]:
    parsed = urllib.parse.urlsplit(base if "//" in base else "http://" + base)
    return parsed.hostname or "127.0.0.1", parsed.port or 80, parsed.path.rstrip("/")


def local_addresses() -> list[str]:
    """Best-effort LAN IPv4 list, so the operator knows what to hand out."""
    found: list[str] = []
    try:
        for info in socket.getaddrinfo(socket.gethostname(), None, socket.AF_INET):
            address = info[4][0]
            if not address.startswith("127.") and address not in found:
                found.append(address)
    except OSError:
        pass
    return found


class Proxy:
    def __init__(self, base: str) -> None:
        self.base = base
        self.host, self.port, self.prefix = split_base(base)

    def call(self, method: str, path: str, *, body: bytes | None = None,
             content_type: str | None = None, timeout: float = PROXY_TIMEOUT,
             stream: bool = False, client: str = "") -> tuple[int, str, bytes | http.client.HTTPResponse]:
        connection = http.client.HTTPConnection(self.host, self.port, timeout=timeout)
        headers = {}
        if content_type:
            headers["Content-Type"] = content_type
        if body is not None:
            headers["Content-Length"] = str(len(body))
        if client:
            headers[CLIENT_HEADER] = client
        try:
            connection.request(method, self.prefix + path, body=body, headers=headers)
            response = connection.getresponse()
            if stream:
                return response.status, response.getheader("Content-Type", ""), response
            return response.status, response.getheader("Content-Type", ""), response.read()
        except ConnectionError as error:
            connection.close()
            raise RuntimeError(f"engine unreachable at {self.base}: {error}") from None


class Handler(BaseHTTPRequestHandler):
    server_version = "tela-webui/1.0"
    protocol_version = "HTTP/1.1"
    proxy: Proxy = Proxy(DEFAULT_TELA)
    shared = False
    client_id = ""
    new_uid = ""

    # ------------------------------------------------------------------ plumbing

    def log_message(self, fmt: str, *args: Any) -> None:
        sys.stderr.write(f"[webui] {self.address_string()} {fmt % args}\n")

    def _identify(self) -> None:
        """Pick the client bucket for this request: one browser, one bucket.

        A missing cookie falls back to the peer address instead of a throwaway
        id, so a browser with cookies disabled still keeps its own jobs (and
        never picks up someone else's).
        """
        if self.shared:
            self.client_id = CLIENT_ALL
            self.new_uid = ""
            return
        uid = cookie_value(self.headers.get("Cookie", ""), UID_COOKIE)
        if UID_PATTERN.match(uid):
            self.client_id = uid
            self.new_uid = ""
            return
        self.client_id = f"ip:{self.client_address[0]}"
        self.new_uid = secrets.token_hex(8)

    def _send(self, status: int, content_type: str, payload: bytes,
              extra: dict[str, str] | None = None) -> None:
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(payload)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("Access-Control-Allow-Origin", "*")
        if self.new_uid:
            self.send_header("Set-Cookie",
                             f"{UID_COOKIE}={self.new_uid}; Path=/; Max-Age=31536000; SameSite=Lax; HttpOnly")
        for key, value in (extra or {}).items():
            self.send_header(key, value)
        self.end_headers()
        if self.command != "HEAD":
            try:
                self.wfile.write(payload)
            except (BrokenPipeError, ConnectionResetError):
                pass

    def _json(self, status: int, payload: Any) -> None:
        self._send(status, "application/json", json.dumps(payload).encode())

    def _error(self, status: int, message: str) -> None:
        self._json(status, {"error": {"message": message, "type": "webui_error", "code": status}})

    def _body(self) -> bytes:
        length = int(self.headers.get("Content-Length") or 0)
        return self.rfile.read(length) if length else b""

    def _forward_body(self, path: str, *, timeout: float = PROXY_TIMEOUT) -> None:
        """JSON or multipart, untouched - the engine parses both, so nothing is lost."""
        body = self._body()
        content_type = self.headers.get("Content-Type", "") or None
        if body and content_type and content_type.startswith("application/json"):
            try:
                json.loads(body)
            except ValueError as error:
                self._error(400, f"invalid JSON body: {error}")
                return
        status, _, data = self.proxy.call("POST", path, body=body, content_type=content_type,
                                          timeout=timeout, client=self.client_id)
        self._send(status, "application/json", data)

    # --------------------------------------------------------------------- verbs

    def do_OPTIONS(self) -> None:
        self.send_response(204)
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Methods", "GET, POST, DELETE, OPTIONS")
        self.send_header("Access-Control-Allow-Headers", "Content-Type")
        self.send_header("Content-Length", "0")
        self.end_headers()

    def do_GET(self) -> None:
        self._identify()
        split = urllib.parse.urlsplit(self.path)
        path, query = split.path, split.query
        if path in ("/", "/index.html"):
            page = HERE / "index.html"
            if not page.is_file():
                self._error(500, f"missing {page}")
                return
            self._send(200, "text/html; charset=utf-8", page.read_bytes())
            return
        if path == "/api/health":
            return self._relay("GET", "/health", timeout=30)
        if path == "/api/models":
            return self._relay("GET", "/v1/models", timeout=30)
        if path == "/api/videos":
            # The engine pages this list (default 20); the console wants them all.
            return self._relay("GET", "/v1/videos?" + (query or "limit=100"), timeout=30)
        if path.startswith("/api/video/"):
            rest = path[len("/api/video/"):]
            if rest.endswith("/content"):
                video_id = rest[: -len("/content")]
                return self._stream(f"/v1/videos/{video_id}/content", f"{video_id}.mp4")
            return self._relay("GET", f"/v1/videos/{rest}", timeout=60)
        if path.startswith("/api/image/") and path.endswith("/content"):
            # response_format=url hands back /v1/images/<id>/content; mirror it here so
            # the browser never has to reach the engine port directly.
            image_id = path[len("/api/image/"): -len("/content")]
            return self._stream(f"/v1/images/{image_id}/content", f"{image_id}.png")
        self._error(404, f"no route for GET {path}")

    def do_POST(self) -> None:
        self._identify()
        path = urllib.parse.urlsplit(self.path).path
        if path == "/api/free":
            return self._relay("POST", "/free", body=b"", timeout=180)
        if path == "/api/image":
            return self._forward_body("/v1/images/generations")
        if path == "/api/edit":
            return self._forward_body("/v1/images/edits")
        if path == "/api/video":
            return self._forward_body("/v1/videos", timeout=600)
        if path == "/api/savefile":
            return self._save_file()
        if path == "/api/reprobat":
            return self._repro_bat()
        self._error(404, f"no route for POST {path}")

    def do_DELETE(self) -> None:
        self._identify()
        path = urllib.parse.urlsplit(self.path).path
        if path.startswith("/api/video/"):
            return self._relay("DELETE", "/v1/videos/" + path[len("/api/video/"):], timeout=60)
        self._error(404, f"no route for DELETE {path}")

    # ------------------------------------------------------------------ handlers

    def _relay(self, method: str, path: str, *, body: bytes | None = None, timeout: float = 60) -> None:
        content_type = "application/json" if body is not None else None
        try:
            status, _, data = self.proxy.call(method, path, body=body, content_type=content_type,
                                              timeout=timeout, client=self.client_id)
        except RuntimeError as error:
            return self._error(502, str(error))
        self._send(status, "application/json", data)

    def _save_file(self) -> None:
        """Persist an uploaded reference so the printed CLI command has a real path."""
        body = self._body()
        if not body:
            return self._error(400, "empty upload")
        if len(body) > 64 * 1024 * 1024:
            return self._error(413, "upload exceeds 64 MiB")
        raw_name = urllib.parse.unquote(self.headers.get("X-Filename", "upload.bin"))
        name = os.path.basename(raw_name).strip() or "upload.bin"
        refs = HERE.parent / "output" / "webui_refs"
        refs.mkdir(parents=True, exist_ok=True)
        # The pid is the same for every user of this process, so two people
        # uploading "a.png" in the same second would otherwise overwrite.
        target = refs / f"{time.strftime('%Y%m%d-%H%M%S')}-{os.getpid()}-{secrets.token_hex(3)}-{name}"
        target.write_bytes(body)
        self._json(200, {"path": str(target).replace("\\", "/"), "bytes": len(body)})

    def _repro_bat(self) -> None:
        """Emit a runnable .bat for the printed CLI command.

        cmd.exe reads batch files in the console's ANSI code page, so a UTF-8 file
        with a Chinese prompt gets shredded; encoding as GBK is what actually works
        here. `chcp 65001` inside a batch file is not a fix - it desyncs cmd's file
        offset and mangles the following lines.
        """
        try:
            payload = json.loads(self._body() or b"{}")
        except ValueError as error:
            return self._error(400, f"invalid JSON body: {error}")
        command = str(payload.get("command") or "").strip()
        if not command:
            return self._error(400, "empty command")

        root = HERE.parent
        lines = ["@echo off", f'cd /d "{root}"', command.replace("%", "%%"), "pause", ""]
        text = "\r\n".join(lines)
        try:
            data = text.encode("gbk")
        except UnicodeEncodeError:
            data = text.replace("@echo off", "@echo off\r\nchcp 65001 >nul", 1).encode("utf-8-sig")
        self._send(200, "application/octet-stream", data,
                   {"Content-Disposition": 'attachment; filename="repro.bat"'})

    def _stream(self, engine_path: str, fallback_name: str = "") -> None:
        try:
            status, content_type, upstream = self.proxy.call(
                "GET", engine_path, timeout=PROXY_TIMEOUT, stream=True, client=self.client_id)
        except RuntimeError as error:
            return self._error(502, str(error))
        assert not isinstance(upstream, bytes)
        if status != 200:
            body = upstream.read()
            upstream.close()
            return self._send(status, "application/json", body)
        length = upstream.getheader("Content-Length")
        # Windows maps video/mp4 to the .mpg4 extension, so a download without an
        # explicit filename lands as "content.mpg4" and no other PC will open it.
        # Forwarding the engine's filename keeps every download a real .mp4.
        disposition = upstream.getheader("Content-Disposition")
        if not disposition and fallback_name:
            disposition = f'inline; filename="{fallback_name}"'
        self.send_response(200)
        self.send_header("Content-Type", content_type or "application/octet-stream")
        if length:
            self.send_header("Content-Length", length)
        if disposition:
            self.send_header("Content-Disposition", disposition)
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        try:
            while chunk := upstream.read(262144):
                self.wfile.write(chunk)
        except (BrokenPipeError, ConnectionResetError):
            pass
        finally:
            upstream.close()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--port", type=int, default=int(os.environ.get("TELA_WEBUI_PORT", "8080")))
    parser.add_argument("--host", default="0.0.0.0",
                        help="0.0.0.0 to serve the LAN; each browser still gets its own tasks")
    parser.add_argument("--tela", default=DEFAULT_TELA, help="engine base URL")
    parser.add_argument("--shared", action="store_true",
                        default=os.environ.get("TELA_WEBUI_SHARED", "") not in ("", "0"),
                        help="show every job to everyone (operator view); off = per-browser tasks")
    args = parser.parse_args()

    Handler.proxy = Proxy(args.tela)
    Handler.shared = args.shared
    server = ThreadingHTTPServer((args.host, args.port), Handler)
    server.daemon_threads = True

    host, port, _ = split_base(args.tela)
    print(f"tela webui   http://{args.host}:{args.port}", flush=True)
    print(f"engine       {args.tela}  ({host}:{port})", flush=True)
    print(f"tasks        {'shared (every job visible)' if args.shared else 'per browser (tela_uid cookie)'}",
          flush=True)
    if args.host not in ("127.0.0.1", "localhost"):
        for address in local_addresses():
            print(f"LAN          http://{address}:{args.port}", flush=True)
    try:
        status, _, body = Handler.proxy.call("GET", "/health", timeout=10)
        health = json.loads(body)
        print(f"engine state {health.get('status')}  gpu={health.get('gpu')}  "
              f"vram_free={health.get('vram_free_mb')} MB  renders={health.get('renders')}", flush=True)
    except Exception as error:  # noqa: BLE001 - a dead engine must not stop the UI
        print(f"engine state unreachable ({error}); start it with: tela.bat serve", flush=True)
    print("press Ctrl+C to stop", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nstopping")
    finally:
        server.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
