"""tela HTTP client - standard library only (Python 3.9+).

Covers every route the `tela serve` router exposes:

    GET    /health
    POST   /free
    GET    /v1/models[/<id>]
    POST   /v1/images/generations      -> synchronous, returns image bytes
    POST   /v1/images/edits            -> synchronous, needs a reference image
    POST   /v1/videos                  -> async job (202 + job id)
    GET    /v1/videos                  -> list jobs
    GET    /v1/videos/<id>             -> job status / progress
    GET    /v1/videos/<id>/content     -> mp4 bytes once completed
    DELETE /v1/videos/<id>

Typical use:

    from tela_client import TelaClient
    tela = TelaClient()                       # http://127.0.0.1:8765
    tela.health()
    img = tela.generate_image("a red fox", size="1024x1024", steps=8)
    img.save("fox.png")
    job = tela.create_video("the fox turns its head", frames=33, audio="generate")
    job = tela.wait_video(job["id"], on_progress=lambda j: print(j["progress"]))
    tela.save_video(job["id"], "fox.mp4")
"""

from __future__ import annotations

import base64
import json
import mimetypes
import os
import time
import urllib.error
import urllib.request
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Iterable, Mapping, Sequence

DEFAULT_BASE_URL = os.environ.get("TELA_SERVER", "http://127.0.0.1:8765")

# A cold image render is dominated by prompt encoding (minutes on a 32 GB box),
# so the default ceiling is generous rather than tight.
DEFAULT_TIMEOUT = float(os.environ.get("TELA_TIMEOUT", "3600"))


class TelaError(RuntimeError):
    """Non-2xx answer from the server, or an unreachable server."""

    def __init__(self, message: str, *, status: int | None = None, type: str | None = None,
                 code: int | str | None = None, path: str | None = None) -> None:
        self.status = status
        self.type = type
        self.code = code
        self.path = path
        detail = f"{message}"
        if status is not None:
            detail = f"HTTP {status} {path}: {message}"
        super().__init__(detail)


@dataclass
class ImageResult:
    """One generated still, plus the engine's own timing breakdown."""

    data: bytes
    format: str = "png"
    url: str | None = None
    created: int | None = None
    meta: dict[str, Any] = field(default_factory=dict)

    @property
    def width(self) -> int | None:
        return self.meta.get("width")

    @property
    def height(self) -> int | None:
        return self.meta.get("height")

    @property
    def seed(self) -> int | None:
        return self.meta.get("seed")

    @property
    def wall_ms(self) -> int | None:
        return self.meta.get("wall_ms")

    def save(self, path: str | os.PathLike[str]) -> Path:
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_bytes(self.data)
        return out

    def __repr__(self) -> str:
        return (f"ImageResult({self.width}x{self.height}, seed={self.seed}, "
                f"wall={self.wall_ms}ms, {len(self.data)} bytes)")


def _encode_scalar(value: Any) -> str:
    if isinstance(value, bool):
        return "true" if value else "false"
    return str(value)


def _multipart(fields: Mapping[str, Any], files: Sequence[tuple[str, str, bytes, str]]) -> tuple[bytes, str]:
    """Build a multipart/form-data body (the server parses it directly)."""
    boundary = "----tela" + uuid.uuid4().hex
    body = bytearray()
    for key, value in fields.items():
        if value is None:
            continue
        body += (f"--{boundary}\r\n"
                 f'Content-Disposition: form-data; name="{key}"\r\n\r\n'
                 f"{_encode_scalar(value)}\r\n").encode()
    for name, filename, data, content_type in files:
        body += (f"--{boundary}\r\n"
                 f'Content-Disposition: form-data; name="{name}"; filename="{filename}"\r\n'
                 f"Content-Type: {content_type}\r\n\r\n").encode()
        body += data + b"\r\n"
    body += f"--{boundary}--\r\n".encode()
    return bytes(body), f"multipart/form-data; boundary={boundary}"


def _read_file(path: str | os.PathLike[str]) -> tuple[str, bytes, str]:
    p = Path(path)
    data = p.read_bytes()
    content_type = mimetypes.guess_type(p.name)[0] or "application/octet-stream"
    return p.name, data, content_type


class TelaClient:
    def __init__(self, base_url: str | None = None, timeout: float = DEFAULT_TIMEOUT) -> None:
        self.base_url = (base_url or DEFAULT_BASE_URL).rstrip("/")
        self.timeout = timeout

    # ---------------------------------------------------------------- transport

    def _request(self, method: str, path: str, *, body: bytes | None = None,
                 content_type: str | None = None, timeout: float | None = None) -> tuple[int, str, bytes]:
        request = urllib.request.Request(self.base_url + path, data=body, method=method)
        if content_type:
            request.add_header("Content-Type", content_type)
        try:
            with urllib.request.urlopen(request, timeout=timeout or self.timeout) as response:
                return response.status, response.headers.get("Content-Type", ""), response.read()
        except urllib.error.HTTPError as error:
            raw = error.read()
            message, kind, code = f"HTTP {error.code}", None, None
            try:
                payload = json.loads(raw)
                inner = payload.get("error", payload)
                if isinstance(inner, dict):
                    message = inner.get("message", message)
                    kind = inner.get("type")
                    code = inner.get("code")
                elif isinstance(inner, str):
                    message = inner
            except (ValueError, AttributeError):
                if raw:
                    message = raw[:400].decode("utf-8", "replace")
            raise TelaError(message, status=error.code, type=kind, code=code, path=path) from None
        except urllib.error.URLError as error:
            raise TelaError(f"cannot reach {self.base_url}{path}: {error.reason}", path=path) from None

    def _json(self, method: str, path: str, payload: Any = None, *, timeout: float | None = None) -> Any:
        body = None
        content_type = None
        if payload is not None:
            body = json.dumps(payload).encode()
            content_type = "application/json"
        _, _, raw = self._request(method, path, body=body, content_type=content_type, timeout=timeout)
        if not raw:
            return None
        try:
            return json.loads(raw)
        except ValueError:
            return raw.decode("utf-8", "replace")

    # ------------------------------------------------------------------ service

    def health(self) -> dict[str, Any]:
        """GPU name, VRAM, render counter and queue depth."""
        return self._json("GET", "/health", timeout=30)

    def free(self) -> dict[str, Any]:
        """Ask the server to drop cached VRAM (models reload on the next render)."""
        return self._json("POST", "/free", timeout=120)

    def models(self) -> list[dict[str, Any]]:
        payload = self._json("GET", "/v1/models", timeout=30) or {}
        return payload.get("data", [])

    def model(self, model_id: str) -> dict[str, Any]:
        return self._json("GET", f"/v1/models/{model_id}", timeout=30)

    # ------------------------------------------------------------------- images

    def generate_image(self, prompt: str, **params: Any) -> ImageResult:
        """Text-to-image. Extra kwargs are forwarded verbatim as request fields.

        Useful fields: model, size ("1024x1024" or "0.92mp"), width/height, steps,
        seed (-1 = random), cfg, sampler (lcm|euler|piflow), negative_prompt,
        quant (str or list), options (list of "key=value" CLI pairs, e.g.
        ["lora=none"]), image_vae, output_format (png|jpeg|webp),
        response_format (b64_json|url).
        """
        payload: dict[str, Any] = {"prompt": prompt, "response_format": "b64_json"}
        payload.update(params)
        fmt = str(payload.get("output_format", "png")).lower()
        payload.setdefault("response_format", "b64_json")
        return self._image_call("/v1/images/generations", payload, fmt)

    def edit_image(self, prompt: str, image: str | os.PathLike[str] | bytes, *,
                   mask: str | os.PathLike[str] | None = None, **params: Any) -> ImageResult:
        """Image-to-image / inpaint. `image` may be a path or raw bytes; `mask` a path."""
        fields: dict[str, Any] = {"prompt": prompt}
        fields.update(params)
        files: list[tuple[str, str, bytes, str]] = []
        if isinstance(image, (bytes, bytearray)):
            files.append(("image", "upload.png", bytes(image), "image/png"))
        else:
            name, data, content_type = _read_file(image)
            files.append(("image", name, data, content_type))
        if mask is not None:
            name, data, content_type = _read_file(mask)
            files.append(("mask", name, data, content_type))
        body, content_type = _multipart(fields, files)
        fmt = str(fields.get("output_format", "png")).lower()
        _, _, raw = self._request("POST", "/v1/images/edits", body=body, content_type=content_type)
        return self._image_result(raw, fmt)

    def _image_call(self, path: str, payload: dict[str, Any], fmt: str) -> ImageResult:
        _, _, raw = self._request("POST", path,
                                  body=json.dumps(payload).encode(),
                                  content_type="application/json")
        return self._image_result(raw, fmt)

    def _image_result(self, raw: bytes, fmt: str) -> ImageResult:
        try:
            payload = json.loads(raw)
        except ValueError as error:
            raise TelaError(f"image endpoint returned non-JSON: {raw[:200]!r}") from error
        item = (payload.get("data") or [{}])[0]
        meta = payload.get("tela") or {}
        if "b64_json" in item:
            data = base64.b64decode(item["b64_json"])
            return ImageResult(data=data, format=fmt, created=payload.get("created"), meta=meta)
        if "url" in item:
            url = item["url"]
            absolute = url if url.startswith("http") else self.base_url + url
            _, _, data = self._request("GET", absolute[len(self.base_url):] if url.startswith("/") else url)
            return ImageResult(data=data, format=fmt, url=absolute, created=payload.get("created"), meta=meta)
        raise TelaError("image response carried neither b64_json nor url")

    # ------------------------------------------------------------------- videos

    def create_video(self, prompt: str, *, image: str | os.PathLike[str] | bytes | None = None,
                     last_frame: str | os.PathLike[str] | bytes | None = None,
                     mask: str | os.PathLike[str] | None = None, **params: Any) -> dict[str, Any]:
        """Queue a video job and return its record (status=queued).

        Fields: frames (>=5) or seconds, size/width/height, steps, seed, cfg,
        sampler, audio (forced|generate|none), negative_prompt, quant, options,
        keyframe_until, pins, remake, crf, pix_fmt, window_frames, ...
        """
        fields: dict[str, Any] = {"prompt": prompt}
        fields.update(params)
        if image is None and last_frame is None and mask is None:
            return self._json("POST", "/v1/videos", fields, timeout=300)

        files: list[tuple[str, str, bytes, str]] = []
        if image is not None:
            if isinstance(image, (bytes, bytearray)):
                files.append(("input_reference", "first_frame.png", bytes(image), "image/png"))
            else:
                name, data, content_type = _read_file(image)
                files.append(("input_reference", name, data, content_type))
        if last_frame is not None:
            name, data, content_type = _read_file(last_frame)
            files.append(("ref", name, data, content_type))
        if mask is not None:
            name, data, content_type = _read_file(mask)
            files.append(("mask", name, data, content_type))
        body, content_type = _multipart(fields, files)
        _, _, raw = self._request("POST", "/v1/videos", body=body, content_type=content_type, timeout=300)
        return json.loads(raw)

    def list_videos(self) -> list[dict[str, Any]]:
        payload = self._json("GET", "/v1/videos", timeout=30) or {}
        return payload.get("data", [])

    def get_video(self, video_id: str) -> dict[str, Any]:
        return self._json("GET", f"/v1/videos/{video_id}", timeout=60)

    def video_content(self, video_id: str) -> bytes:
        """mp4 bytes. Raises TelaError(409) while the job is not completed yet."""
        _, _, raw = self._request("GET", f"/v1/videos/{video_id}/content")
        return raw

    def delete_video(self, video_id: str) -> bool:
        try:
            self._request("DELETE", f"/v1/videos/{video_id}", timeout=60)
            return True
        except TelaError as error:
            if error.status == 404:
                return False
            raise

    def wait_video(self, video_id: str, *, timeout: float = 3600, interval: float = 2.0,
                   on_progress: Callable[[dict[str, Any]], None] | None = None) -> dict[str, Any]:
        """Poll until the job completes, fails, or `timeout` elapses."""
        deadline = time.monotonic() + timeout
        last: dict[str, Any] = {}
        while True:
            last = self.get_video(video_id)
            if on_progress:
                on_progress(last)
            if last.get("status") in ("completed", "failed"):
                return last
            if time.monotonic() >= deadline:
                raise TimeoutError(f"video {video_id} still {last.get('status')} after {timeout:.0f}s")
            time.sleep(interval)

    def save_video(self, video_id: str, path: str | os.PathLike[str]) -> Path:
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_bytes(self.video_content(video_id))
        return out


def main() -> int:
    """`python tela_client.py` doubles as a smoke test of the whole surface."""
    tela = TelaClient()
    health = tela.health()
    print(f"server   {tela.base_url}  v{health.get('version')}  gpu={health.get('gpu')}")
    print(f"vram     {health.get('vram_free_mb')} MB free / {health.get('vram_total_mb')} MB")
    print(f"renders  {health.get('renders')}  queued={health.get('jobs_queued')} "
          f"running={health.get('jobs_in_progress')}")
    for model in tela.models():
        print(f"  model  {model.get('id')}  {model.get('format')}  {model.get('bytes')} bytes")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
