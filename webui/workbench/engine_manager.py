"""Resident tela serve lifecycle for the unified workbench."""

from __future__ import annotations

import logging
import os
import socket
import subprocess
import sys
import time
from pathlib import Path

import httpx

from .config import WorkbenchConfig
from .windows_job import ProcessJob

log = logging.getLogger("workbench.engine")


def _gpu_free_mb() -> int | None:
    """Best-effort free VRAM query via nvidia-smi (returns None when unavailable)."""
    try:
        out = subprocess.run(
            ["nvidia-smi", "--query-gpu=memory.free", "--format=csv,noheader,nounits"],
            capture_output=True,
            text=True,
            timeout=6,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
        if out.returncode != 0:
            return None
        first = (out.stdout or "").strip().splitlines()[0].strip()
        return int(float(first))
    except Exception:  # noqa: BLE001
        return None


def _port_busy(host: str, port: int) -> bool:
    family = socket.AF_INET6 if ":" in host else socket.AF_INET
    with socket.socket(family, socket.SOCK_STREAM) as sock:
        try:
            sock.bind((host, port))
            return False
        except OSError:
            return True


class EngineManager:
    def __init__(self, cfg: WorkbenchConfig, job: ProcessJob | None = None) -> None:
        self.cfg = cfg
        self.job = job
        self.proc: subprocess.Popen | None = None
        self.owned = False
        self.external_reused = False
        self.start_error = ""
        self.started_at: float | None = None
        self._log_fp = None

    @property
    def base_url(self) -> str:
        return f"http://{self.cfg.engine_host}:{self.cfg.engine_port}"

    # ------------------------------------------------------------------ probes

    def health(self, timeout: float = 2.0) -> dict:
        try:
            with httpx.Client(trust_env=False, timeout=timeout) as client:
                resp = client.get(self.base_url + "/health")
            try:
                data = resp.json()
            except Exception:  # noqa: BLE001
                data = {}
            if not isinstance(data, dict):
                data = {}
            data.setdefault("ok", resp.status_code < 400)
            data["http_status"] = resp.status_code
            return data
        except Exception as exc:  # noqa: BLE001
            return {"ok": False, "error": str(exc)}

    def build_args(self) -> list[str]:
        cfg = self.cfg
        tela_exe = cfg.tela_root / "tela.exe"
        models_dir = cfg.tela_root / "models"
        args = [
            str(tela_exe),
            "serve",
            "--listen",
            f"{cfg.engine_host}:{cfg.engine_port}",
            "--checkpoint",
            cfg.engine_checkpoint,
            "--webui-dir",
            str(cfg.tela_root / "webui"),
        ]
        # Mirror the deployment's start.bat: the codec ref LoRA is attached when present; convrot keeps
        # its explicit preset while Singularity relies on presets/default.txt auto-apply.
        codec_lora = models_dir / "loras" / "codecopsd_minimax_h3_ref2va.safetensors"
        if codec_lora.is_file():
            args += ["--lora", "codecopsd_minimax_h3_ref2va.safetensors:1.0:ref"]
        if "minimax_h3_ref2va_pruned_int8_convrot" in cfg.engine_checkpoint.lower():
            if (cfg.tela_root / "presets" / "convrot.txt").is_file():
                args += ["--preset", "convrot.txt"]
        return args

    # ------------------------------------------------------------------ lifecycle

    def start(self) -> None:
        cfg = self.cfg
        tela_exe = cfg.tela_root / "tela.exe"
        models_dir = cfg.tela_root / "models"

        existing = self.health(timeout=1.5)
        if existing.get("ok"):
            self.external_reused = True
            log.info("detected existing tela engine on %s, reusing it (not spawning another)", self.base_url)
            return
        if not cfg.start_engine:
            log.info("WORKBENCH_START_ENGINE=0: expecting an external engine at %s", self.base_url)
            return
        if not tela_exe.is_file():
            self.start_error = f"tela.exe not found: {tela_exe}"
            log.error(self.start_error)
            return
        if not models_dir.is_dir():
            self.start_error = f"models directory not found: {models_dir}"
            log.error(self.start_error)
            return
        if _port_busy(cfg.engine_host, cfg.engine_port):
            self.start_error = f"internal engine port {cfg.engine_host}:{cfg.engine_port} is already in use by a non-tela process"
            log.error(self.start_error)
            return

        free_mb = _gpu_free_mb()
        if free_mb is not None and free_mb < cfg.min_free_vram_mb:
            self.start_error = (
                f"GPU free VRAM too low to load the resident engine safely ({free_mb} MiB < {cfg.min_free_vram_mb} MiB); "
                "close other tela / GPU jobs first (e.g. an old start_singularity.bat instance)"
            )
            log.error(self.start_error)
            return

        cfg.ensure_dirs()
        log_path = cfg.logs_dir / "engine.log"
        args = self.build_args()
        env = os.environ.copy()
        env.update(
            {
                "TELA_MODELS": str(models_dir),
                "TELA_OUTPUT_DIR": str(cfg.tela_root / "output"),
                "TELA_CACHE": str(cfg.tela_root / "cache"),
                "TELA_NO_BROWSER": "1",
                "TEMP": str(cfg.tmp_dir),
                "TMP": str(cfg.tmp_dir),
            }
        )
        log.info("starting resident engine: %s", " ".join(args))
        self._log_fp = open(log_path, "ab")
        flags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
        try:
            self.proc = subprocess.Popen(
                args,
                cwd=str(cfg.tela_root),
                env=env,
                stdin=subprocess.DEVNULL,
                stdout=self._log_fp,
                stderr=subprocess.STDOUT,
                creationflags=flags,
            )
        except Exception as exc:  # noqa: BLE001
            self.start_error = f"failed to spawn tela.exe: {exc}"
            log.error(self.start_error)
            return
        self.started_at = time.time()
        self.owned = True
        if self.job is not None:
            self.job.assign(self.proc)
        log.info("resident engine started (pid=%s, log=%s); weight loading may take several minutes", self.proc.pid, log_path)

    def stop(self) -> None:
        proc = self.proc
        if proc is not None and proc.poll() is None:
            log.info("stopping resident engine (pid=%s)", proc.pid)
            try:
                proc.terminate()
            except Exception:  # noqa: BLE001
                pass
            try:
                proc.wait(timeout=20)
            except Exception:  # noqa: BLE001
                try:
                    proc.kill()
                    proc.wait(timeout=5)
                except Exception:  # noqa: BLE001
                    pass
        self.proc = None
        if self._log_fp is not None:
            try:
                self._log_fp.close()
            except Exception:  # noqa: BLE001
                pass
            self._log_fp = None

    def status(self) -> dict:
        health = self.health(timeout=1.2)
        alive = bool(self.proc is not None and self.proc.poll() is None)
        return {
            "base": self.base_url,
            "owned": self.owned,
            "external_reused": self.external_reused,
            "alive": alive,
            "pid": self.proc.pid if alive and self.proc is not None else None,
            "start_error": self.start_error,
            "health": health,
        }
