"""Internal Node worker for the H3 director desk, reachable only through a Windows named pipe.

The Express app (server/index.mjs) is run by scripts/desk_worker.mjs with DIRECTOR_NO_TCP_LISTEN=1 and
serves plain HTTP/1.1 over a named pipe. This module starts that worker, checks its readiness and exposes a
blocking HTTP-over-pipe request primitive that FastAPI handlers call through the thread pool.
"""

from __future__ import annotations

import http.client
import io
import logging
import os
import subprocess
import threading
import time
from pathlib import Path

from .config import WorkbenchConfig
from .windows_job import ProcessJob

log = logging.getLogger("workbench.desk")

PIPE_PREFIX = r"\\.\pipe"


class _PipeSocket:
    """Minimal socket-like adapter over a named pipe file handle (http.client only needs these methods)."""

    def __init__(self, pipe_path: str) -> None:
        self._raw = open(pipe_path, "r+b", buffering=0)
        self._rfile = io.BufferedReader(self._raw, buffer_size=65536)
        self._closed = False

    def sendall(self, data: bytes) -> None:
        view = memoryview(data)
        while view:
            written = self._raw.write(view)
            if not written:
                raise ConnectionError("named pipe closed while writing")
            view = view[written:]

    def makefile(self, mode: str = "rb", buffering: int | None = None):
        if "w" in mode or "a" in mode:
            return self._raw
        return self._rfile

    def settimeout(self, timeout) -> None:  # noqa: ARG002 - pipes are local; timeout handled by caller policy
        return None

    def gettimeout(self):
        return None

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        try:
            self._rfile.close()
        except Exception:  # noqa: BLE001
            pass
        try:
            self._raw.close()
        except Exception:  # noqa: BLE001
            pass


class _PipeHTTPConnection(http.client.HTTPConnection):
    def __init__(self, pipe_path: str) -> None:
        super().__init__("localhost", timeout=None)
        self._pipe_path = pipe_path

    def connect(self) -> None:
        self.sock = _PipeSocket(self._pipe_path)


class DeskWorker:
    def __init__(self, cfg: WorkbenchConfig, engine_base_url: str, job: ProcessJob | None = None) -> None:
        self.cfg = cfg
        self.engine_base_url = engine_base_url
        self.job = job
        self.pipe_path = rf"{PIPE_PREFIX}\tela_workbench_desk_{os.getpid()}"
        self.proc: subprocess.Popen | None = None
        self._stdout_fp = None
        self._stderr_fp = None
        self._lock = threading.Lock()
        self.last_error = ""

    @property
    def stdout_log(self) -> Path:
        return self.cfg.logs_dir / "desk_worker.out.log"

    @property
    def stderr_log(self) -> Path:
        return self.cfg.logs_dir / "desk_worker.err.log"

    def _worker_env(self) -> dict[str, str]:
        cfg = self.cfg
        env = os.environ.copy()
        env.update(
            {
                "DIRECTOR_PIPE_PATH": self.pipe_path,
                "DIRECTOR_NO_TCP_LISTEN": "1",
                "DIRECTOR_NO_ENGINE": "1",
                "TELA_EXTERNAL_MANAGED": "1",
                "TELA_URL": self.engine_base_url,
                "TELA_CHECKPOINT": cfg.engine_checkpoint,
                "TELA_LORA": cfg.engine_lora,
                "TELA_EXE": str(cfg.tela_root / "tela.exe"),
                "TELA_MODELS": str(cfg.tela_root / "models"),
                "DIRECTOR_DATA": str(cfg.desk_data_dir),
                "TEMP": str(cfg.tmp_dir),
                "TMP": str(cfg.tmp_dir),
                "NODE_ENV": "production",
                "PYTHONUTF8": "1",
            }
        )
        if cfg.ffmpeg_path:
            env["FFMPEG_PATH"] = cfg.ffmpeg_path
        return env

    def start(self) -> None:
        cfg = self.cfg
        worker_script = cfg.desk_root / "scripts" / "desk_worker.mjs"
        if not worker_script.is_file():
            raise RuntimeError(f"desk worker script not found: {worker_script}")

        cfg.ensure_dirs()
        # Truncate per-run logs so PIPE_READY polling never sees a stale marker.
        self._stdout_fp = open(self.stdout_log, "wb")
        self._stderr_fp = open(self.stderr_log, "wb")
        node = cfg.node_exe
        env = self._worker_env()
        log.info("starting desk worker over %s", self.pipe_path)
        self.proc = subprocess.Popen(
            [node, str(worker_script), "--prod"],
            cwd=str(cfg.desk_root),
            env=env,
            stdin=subprocess.DEVNULL,
            stdout=self._stdout_fp,
            stderr=self._stderr_fp,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
        if self.job is not None:
            self.job.assign(self.proc)

        deadline = time.time() + cfg.desk_start_timeout
        while time.time() < deadline:
            if self.proc.poll() is not None:
                raise RuntimeError(
                    f"desk worker exited early (code {self.proc.returncode}).\n{self._tail_logs()}"
                )
            try:
                text = self.stderr_log.read_text(encoding="utf-8", errors="ignore")
            except OSError:
                text = ""
            if "PIPE_READY" in text:
                log.info("desk worker ready (pid=%s)", self.proc.pid)
                return
            time.sleep(0.15)
        raise RuntimeError(f"desk worker did not report PIPE_READY within {cfg.desk_start_timeout:.0f}s.\n{self._tail_logs()}")

    def _tail_logs(self, limit: int = 2000) -> str:
        parts: list[str] = []
        for name, path in (("stderr", self.stderr_log), ("stdout", self.stdout_log)):
            try:
                text = path.read_text(encoding="utf-8", errors="ignore")
            except OSError:
                text = ""
            if text:
                parts.append(f"--- {name} ---\n{text[-limit:]}")
        return "\n".join(parts) or "(no worker logs)"

    def ensure_started(self) -> None:
        if self.proc is not None and self.proc.poll() is None:
            return
        with self._lock:
            if self.proc is not None and self.proc.poll() is None:
                return
            log.warning("desk worker is not running, restarting it")
            self._close_logs()
            self.start()

    def _close_logs(self) -> None:
        for fp in (self._stdout_fp, self._stderr_fp):
            try:
                if fp is not None:
                    fp.close()
            except Exception:  # noqa: BLE001
                pass
        self._stdout_fp = None
        self._stderr_fp = None

    def stop(self) -> None:
        proc = self.proc
        if proc is not None and proc.poll() is None:
            log.info("stopping desk worker (pid=%s)", proc.pid)
            try:
                proc.terminate()
            except Exception:  # noqa: BLE001
                pass
            try:
                proc.wait(timeout=8)
            except Exception:  # noqa: BLE001
                try:
                    proc.kill()
                    proc.wait(timeout=5)
                except Exception:  # noqa: BLE001
                    pass
        self.proc = None
        self._close_logs()

    # ------------------------------------------------------------------ requests

    def open_request(self, method: str, path_qs: str, headers: dict[str, str], body: bytes | None):
        """Blocking: send one HTTP request over the pipe and return (connection, response)."""
        self.ensure_started()
        conn = _PipeHTTPConnection(self.pipe_path)
        try:
            conn.request(method, path_qs, body=body, headers=headers)
            resp = conn.getresponse()
            return conn, resp
        except Exception:
            try:
                conn.close()
            except Exception:  # noqa: BLE001
                pass
            raise

    def health(self) -> dict:
        conn = None
        try:
            conn, resp = self.open_request("GET", "/api/health", {"accept": "application/json"}, None)
            data = resp.read()
            import json

            payload = json.loads(data.decode("utf-8", errors="replace") or "{}")
            return {"ok": bool(payload.get("ok")), "data": payload}
        except Exception as exc:  # noqa: BLE001
            return {"ok": False, "error": str(exc)}
        finally:
            if conn is not None:
                try:
                    conn.close()
                except Exception:  # noqa: BLE001
                    pass

    def status(self) -> dict:
        alive = bool(self.proc is not None and self.proc.poll() is None)
        return {
            "alive": alive,
            "pid": self.proc.pid if alive and self.proc is not None else None,
            "pipe": self.pipe_path,
            "tcp_port": None,
        }
