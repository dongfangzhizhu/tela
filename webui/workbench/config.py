"""Runtime configuration for the unified workbench backend (env driven, no external deps)."""

from __future__ import annotations

import os
import shutil
import sys
from dataclasses import dataclass
from pathlib import Path


def _env(name: str, default: str = "") -> str:
    raw = os.environ.get(name)
    if raw is None:
        return default
    raw = raw.strip()
    return raw if raw else default


def _env_bool(name: str, default: bool) -> bool:
    raw = _env(name)
    if not raw:
        return default
    return raw.lower() not in ("0", "false", "no", "off", "n", "f")


def _env_int(name: str, default: int) -> int:
    raw = _env(name)
    try:
        value = int(raw)
    except (TypeError, ValueError):
        return default
    return value


DEPLOYED_TELA_ROOT = Path(r"C:\AI_Models\minimaxnative")


@dataclass
class WorkbenchConfig:
    # Public (LAN) entry
    host: str
    port: int
    log_level: str
    open_browser: bool
    # Internal resident tela engine
    start_engine: bool
    engine_host: str
    engine_port: int
    engine_checkpoint: str
    engine_lora: str
    min_free_vram_mb: int
    # Paths
    repo_root: Path
    tela_root: Path
    studio_root: Path
    desk_root: Path
    data_dir: Path
    desk_data_dir: Path
    console_dir: Path
    # Tools
    node_exe: str
    ffmpeg_path: str
    # Timeouts
    desk_start_timeout: float

    @property
    def logs_dir(self) -> Path:
        return self.data_dir / "logs"

    @property
    def tmp_dir(self) -> Path:
        return self.data_dir / "tmp"

    @classmethod
    def from_env(cls) -> "WorkbenchConfig":
        repo_root = Path(_env("WORKBENCH_REPO_ROOT", str(Path(__file__).resolve().parents[2]))).resolve()
        integrations_root = Path(
            _env("WORKBENCH_INTEGRATIONS_ROOT", str(repo_root.parent / "workbench_integrations"))
        )
        studio_root = Path(_env("WORKBENCH_STUDIO_ROOT", str(integrations_root / "tela-studio")))
        desk_root = Path(_env("WORKBENCH_DESK_ROOT", str(integrations_root / "h3-director-desk")))

        tela_root_raw = _env("WORKBENCH_TELA_ROOT")
        if tela_root_raw:
            tela_root = Path(tela_root_raw)
        elif (DEPLOYED_TELA_ROOT / "tela.exe").is_file():
            tela_root = DEPLOYED_TELA_ROOT
        else:
            tela_root = repo_root

        data_dir = Path(_env("WORKBENCH_DATA_DIR", str(tela_root / "workbench_data")))
        desk_data_dir = Path(_env("WORKBENCH_DESK_DATA", _env("DIRECTOR_DATA", str(data_dir / "desk"))))

        console_dir = Path(_env("WORKBENCH_CONSOLE_DIR", str(tela_root / "webui")))
        if not (console_dir / "index.html").is_file() and (repo_root / "webui" / "index.html").is_file():
            console_dir = repo_root / "webui"

        # The unified entry keeps the user-requested port 8080; the engine moves to a loopback-only
        # internal port (8081 by default) so it never competes with the public entry.
        host = _env("WORKBENCH_HOST", "0.0.0.0")
        port = _env_int("WORKBENCH_PORT", 8080)
        engine_host = _env("WORKBENCH_ENGINE_HOST", "127.0.0.1")
        engine_port = _env_int("WORKBENCH_ENGINE_PORT", port + 1 if port < 65535 else 8081)

        node_exe = _env("WORKBENCH_NODE", shutil.which("node") or "node")
        ffmpeg_path = _env("FFMPEG_PATH", "")
        if not ffmpeg_path:
            for candidate in ("D:/Tools/ffmpeg/ffmpeg.exe", str(tela_root / "ffmpeg.exe")):
                if Path(candidate).is_file():
                    ffmpeg_path = candidate
                    break

        return cls(
            host=host,
            port=port,
            log_level=_env("WORKBENCH_LOG_LEVEL", "info"),
            open_browser=_env_bool("WORKBENCH_OPEN_BROWSER", True) and not _env_bool("WORKBENCH_NO_BROWSER", False),
            start_engine=_env_bool("WORKBENCH_START_ENGINE", True),
            engine_host=engine_host,
            engine_port=engine_port,
            engine_checkpoint=_env(
                "WORKBENCH_ENGINE_CHECKPOINT",
                "Minimax-h3_Singularity_ref2va_Pruned_v1.3_int8.safetensors",
            ),
            engine_lora=_env("WORKBENCH_ENGINE_LORA", "pika_h3_flex_ref2va_v1_bf16.safetensors:1"),
            min_free_vram_mb=_env_int("WORKBENCH_MIN_FREE_VRAM_MB", 19000),
            repo_root=repo_root,
            tela_root=tela_root,
            studio_root=studio_root,
            desk_root=desk_root,
            data_dir=data_dir,
            desk_data_dir=desk_data_dir,
            console_dir=console_dir,
            node_exe=node_exe,
            ffmpeg_path=ffmpeg_path,
            desk_start_timeout=float(_env_int("WORKBENCH_DESK_START_TIMEOUT", 45)),
        )

    def ensure_dirs(self) -> None:
        for path in (
            self.data_dir,
            self.logs_dir,
            self.tmp_dir,
            self.desk_data_dir,
            self.tela_root / "output",
            self.tela_root / "cache",
        ):
            path.mkdir(parents=True, exist_ok=True)


def describe(cfg: WorkbenchConfig) -> list[str]:
    lines = [
        f"entry       : http://{cfg.host}:{cfg.port}/",
        f"engine      : http://{cfg.engine_host}:{cfg.engine_port}  (internal loopback, owned={cfg.start_engine})",
        f"tela root   : {cfg.tela_root}",
        f"studio      : {cfg.studio_root}",
        f"desk        : {cfg.desk_root}",
        f"data dir    : {cfg.data_dir}",
        f"desk data   : {cfg.desk_data_dir}",
        f"node        : {cfg.node_exe}",
        f"checkpoint  : {cfg.engine_checkpoint}",
    ]
    return lines


if __name__ == "__main__":
    print("\n".join(describe(WorkbenchConfig.from_env())))
    print("python:", sys.executable)
