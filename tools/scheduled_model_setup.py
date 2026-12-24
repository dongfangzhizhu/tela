#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Scheduled installer for every model that is usable on this machine's GPU.

What it does (idempotent, safe to re-run):
  1. Reads the Tela Studio model catalog directly from the studio package.
  2. Skips NVIDIA Blackwell-only NVFP4 models (this machine is an RTX 4090 / sm_89).
  3. Downloads every missing usable model, preferring the official ModelScope CLI
     (``modelscope download --model ... --local_dir ...``); falls back to the
     hf-mirror.com direct URL only when ModelScope does not host the repo/file.
  4. Reuses/relocates already-present files when the catalog expects them in
     another folder (e.g. the latent 3D-Conv upscaler moved from upscale_models/
     to latent_upscale_models/).
  5. For models that are safe drop-in replacements, backs up the old file to
     ``E:/baskup/weights/minimaxnative/models/<category>/<filename>`` (same
     relative layout as the live models directory), verifies the backup, and
     only then deletes the old file.
  6. Validates every downloaded file: size window, full safetensors header and
     data-offset integrity, Studio scanner recognition, ``tela doctor`` output.
  7. Runs a small set of real GPU smoke renders through ``tela.exe render``
     (after asking the resident workbench engine to release VRAM) to prove the
     new checkpoints / text encoder / LoRAs / latent upscaler actually work.
  8. Writes a machine-readable report and log; exits non-zero on hard failures.

The script is intentionally conservative about deletion: old files with hard
dependencies inside Studio (see KEEP_NOTES below) are never touched.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import os
import shutil
import subprocess
import sys
import time
import urllib.error
import urllib.request
from datetime import datetime
from pathlib import Path

try:  # make console output safe under cp936 / redirected logs
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")
except Exception:  # noqa: BLE001
    pass

# --------------------------------------------------------------------------- paths
TELA_ROOT = Path(r"C:\AI_Models\minimaxnative")
MODELS_DIR = TELA_ROOT / "models"
BACKUP_MODELS_DIR = Path(r"E:\baskup\weights\minimaxnative\models")
STATE_DIR = TELA_ROOT / "workbench_data" / "model_setup"
LOG_DIR = TELA_ROOT / "workbench_data" / "logs"
STAGING_DIR = MODELS_DIR / ".ms_staging"
TELA_EXE = TELA_ROOT / "tela.exe"
TELA_CACHE = TELA_ROOT / "cache"
STUDIO_ROOT = Path(r"D:\AI\convert\workbench_integrations\tela-studio")
WORKBENCH_URL = "http://127.0.0.1:8080"
ENGINE_URL = "http://127.0.0.1:8081"
GPU_CC = 89  # RTX 4090 (Ada)
MIN_GPU_FREE_MB = 20000

# --------------------------------------------------------------------------- policy
# NVFP4 models only run on Blackwell (RTX 50 series); this machine is Ada (sm_89).
EXCLUDED_PRECISIONS = {"nvfp4"}

# Files that are already present somewhere else and only need to be moved.
REUSE_MOVES = [
    {
        "id": "latent_upscaler_3d_conv",
        "from_rel": "upscale_models/minimax_h3_latent_upscaler_3d_conv_v1_bf16.safetensors",
        "to_rel": "latent_upscale_models/minimax_h3_latent_upscaler_3d_conv_v1_bf16.safetensors",
    },
]

# Drop-in replacements: install new -> verify new -> backup old -> verify backup -> delete old.
REPLACEMENTS = [
    {
        "new_id": "qwen3vl_int4",
        "old_id": "qwen3vl_int8",
        "old_rel": "text_encoders/qwen3vl_32b_minimax_h3_int8_convrot.safetensors",
        "reason": "Qwen3-VL 32B INT4 (W4A8) 是官方目录标注的“轻量首推”替代：体积由 27.1GB 降到 14.7GB，全卡通用；旧 INT8 备份后移除。",
    },
]

# Deliberately NOT replaced (hard dependencies inside Studio / engine):
KEEP_NOTES = {
    "dit_fl2va_int8": "pi-H3 1.5 DWD 适配器与视频换人（Video Swap）强制要求 FL2VA INT8 底座，删除会导致这些功能不可用。",
    "video_vae_int8": "Studio 的 core_ready 判定与核心套件强制要求 video_vae_int8；video_vae_fp16 是可选互补（vae-video-dec=fp16），并非替代品。",
    "dit_ref2va_int8": "官方剪枝满血 INT8，是 Studio“本地量化”功能的 INT8 源模型之一；新增 INT4 作为轻量并行选项，保留原版。",
    "dit_image_int8": "官方剪枝满血 INT8，保留作为生图底座与本地量化源；新增 INT4 作为轻量并行选项。",
    "dit_singularity_int8": "当前工作台/导演台驻留引擎的默认底座（presets/default.txt），没有 INT4 对应版本，必须保留。",
}

NVFP4_IDS_SKIPPED_REASON = "NVFP4 仅支持 RTX 50 系（Blackwell / sm_120+），本机 RTX 4090（sm_89）不可用"

log = logging.getLogger("model_setup")


# --------------------------------------------------------------------------- utils
def now_iso() -> str:
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def human_gb(num_bytes: float) -> str:
    return f"{num_bytes / (1024 ** 3):.1f} GiB ({num_bytes / 1e9:.1f} GB)"


def ensure_dirs() -> None:
    STATE_DIR.mkdir(parents=True, exist_ok=True)
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    (STATE_DIR / "logs").mkdir(parents=True, exist_ok=True)
    (STATE_DIR / "gpu_tests").mkdir(parents=True, exist_ok=True)


def setup_logging() -> None:
    log.setLevel(logging.INFO)
    fmt = logging.Formatter("%(asctime)s [%(levelname)s] %(message)s", datefmt="%Y-%m-%d %H:%M:%S")
    fh = logging.FileHandler(LOG_DIR / "model_setup.log", encoding="utf-8")
    fh.setFormatter(fmt)
    sh = logging.StreamHandler(sys.stdout)
    sh.setFormatter(fmt)
    log.handlers.clear()
    log.addHandler(fh)
    log.addHandler(sh)


def load_state() -> dict:
    p = STATE_DIR / "state.json"
    if p.is_file():
        try:
            return json.loads(p.read_text(encoding="utf-8"))
        except Exception:  # noqa: BLE001
            pass
    return {"items": {}, "replacements": {}, "last_run": {}}


def save_state(state: dict) -> None:
    p = STATE_DIR / "state.json"
    tmp = p.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(state, ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(tmp, p)


class RunLock:
    """Non-blocking exclusive lock so overlapping scheduled runs are harmless."""

    def __init__(self, path: Path):
        self.path = path
        self.fh = None

    def acquire(self) -> bool:
        import msvcrt  # noqa: PLC0415

        self.fh = open(self.path, "a+b")
        try:
            self.fh.seek(0)
            msvcrt.locking(self.fh.fileno(), msvcrt.LK_NBLCK, 1)
        except OSError:
            self.fh.close()
            self.fh = None
            return False
        self.fh.seek(0)
        self.fh.truncate()
        self.fh.write(str(os.getpid()).encode("ascii"))
        self.fh.flush()
        return True

    def release(self) -> None:
        if not self.fh:
            return
        import msvcrt  # noqa: PLC0415

        try:
            self.fh.seek(0)
            msvcrt.locking(self.fh.fileno(), msvcrt.LK_UNLCK, 1)
        except OSError:
            pass
        self.fh.close()
        self.fh = None


# --------------------------------------------------------------------------- studio integration
def _ensure_studio_path() -> None:
    if str(STUDIO_ROOT) not in sys.path:
        sys.path.insert(0, str(STUDIO_ROOT))


def load_catalog() -> list[dict]:
    _ensure_studio_path()
    from studio.catalog.definitions import MODEL_CATALOG  # noqa: PLC0415

    return [dict(item) for item in MODEL_CATALOG]


def studio_scan() -> dict:
    _ensure_studio_path()
    from studio.catalog.scanner import scan_models_directory  # noqa: PLC0415

    return scan_models_directory(Path(MODELS_DIR), gpu_cc=GPU_CC)


# --------------------------------------------------------------------------- network probes / download
UA = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64)"}
MS_RESOLVE = "https://modelscope.cn/models/{repo}/resolve/master/{path}"
HF_MIRROR = "https://hf-mirror.com/{repo}/resolve/main/{path}"


def ms_file_exists(repo: str, rel_path: str) -> bool:
    url = MS_RESOLVE.format(repo=repo, path=rel_path)
    req = urllib.request.Request(url, method="HEAD", headers=UA)
    try:
        with urllib.request.urlopen(req, timeout=20) as resp:
            return resp.status in (200, 206)
    except urllib.error.HTTPError:
        return False
    except Exception:  # noqa: BLE001
        return False


def modelscope_cli() -> str | None:
    cands = [
        Path(r"C:\Users\Administrator\miniconda3\Scripts\modelscope.exe"),
        Path(sys.executable).parent / "Scripts" / "modelscope.exe",
    ]
    for c in cands:
        if c.is_file():
            return str(c)
    return shutil.which("modelscope")


def build_sources(item: dict) -> list[dict]:
    """Ordered download sources for a catalog item (ModelScope CLI first)."""
    ms_repo, ms_path = item.get("ms_repo"), item.get("ms_path")
    hf_repo, hf_path = item.get("hf_repo"), item.get("hf_path")
    sources: list[dict] = []
    if ms_repo and ms_path:
        sources.append({"kind": "ms_cli", "repo": ms_repo, "path": ms_path})
    elif hf_repo and hf_path and ms_file_exists(hf_repo, hf_path):
        # Same repo id exists on ModelScope even though the catalog left ms_repo empty.
        sources.append({"kind": "ms_cli", "repo": hf_repo, "path": hf_path})
    if ms_repo and ms_path:
        sources.append({"kind": "http", "url": MS_RESOLVE.format(repo=ms_repo, path=ms_path), "label": "modelscope-http"})
    if hf_repo and hf_path:
        sources.append({"kind": "http", "url": HF_MIRROR.format(repo=hf_repo, path=hf_path), "label": "hf-mirror"})
    return sources


def expected_bytes(item: dict) -> int:
    return int(round(float(item.get("size_gb") or 0) * 1e9))


def size_in_window(size: int, expected: int) -> bool:
    if expected <= 0:
        return size > 0
    return int(expected * 0.9) <= size <= int(expected * 1.15)


def find_staged_file(staging: Path, rel_path: str, item: dict) -> Path | None:
    direct = staging / Path(*rel_path.split("/"))
    if direct.is_file():
        return direct
    base = Path(rel_path).name.lower()
    best = None
    for p in staging.rglob("*"):
        if not p.is_file():
            continue
        if ".msc" in p.parts:
            continue
        if p.name.lower() == base:
            if best is None or p.stat().st_size > best.stat().st_size:
                best = p
    if best is None:
        # last resort: any safetensors file in staging
        for p in staging.rglob("*.safetensors"):
            if ".msc" in p.parts:
                continue
            if best is None or p.stat().st_size > best.stat().st_size:
                best = p
    return best


def download_via_ms_cli(item: dict, repo: str, rel_path: str) -> Path | None:
    cli = modelscope_cli()
    if not cli:
        log.warning("modelscope CLI not found; cannot use ModelScope for %s", item["id"])
        return None
    staging = STAGING_DIR / item["id"]
    staging.mkdir(parents=True, exist_ok=True)
    per_log = STATE_DIR / "logs" / f"modelscope_{item['id']}.log"
    cmd = [cli, "download", "--model", repo, rel_path, "--local_dir", str(staging)]
    for attempt in (1, 2):
        with open(per_log, "a", encoding="utf-8", errors="replace") as lf:
            lf.write(f"\n===== {now_iso()} attempt {attempt}: {' '.join(cmd)}\n")
            lf.flush()
            try:
                proc = subprocess.run(
                    cmd,
                    stdout=lf,
                    stderr=subprocess.STDOUT,
                    stdin=subprocess.DEVNULL,
                    timeout=6 * 3600,
                    creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
                )
                rc = proc.returncode
            except subprocess.TimeoutExpired:
                rc = -9
                lf.write("\n[timeout after 6h]\n")
        if rc == 0:
            found = find_staged_file(staging, rel_path, item)
            if found and found.is_file() and found.stat().st_size > 0:
                return found
            log.warning("[%s] modelscope CLI exit 0 but downloaded file not found under %s", item["id"], staging)
        else:
            log.warning("[%s] modelscope CLI attempt %s failed (rc=%s), see %s", item["id"], attempt, rc, per_log)
            try:
                tail = "\n".join(per_log.read_text(encoding="utf-8", errors="replace").splitlines()[-15:])
                log.info("[%s] modelscope log tail:\n%s", item["id"], tail)
            except Exception:  # noqa: BLE001
                pass
        time.sleep(3)
    return None


def download_via_http(url: str, target: Path, item: dict, label: str, retries: int = 4) -> bool:
    """Streaming download with Range resume into ``<target>.part``."""
    import requests  # noqa: PLC0415

    expected = expected_bytes(item)
    target.parent.mkdir(parents=True, exist_ok=True)
    part = target.with_name(target.name + ".part")
    last_err = None
    for attempt in range(1, retries + 1):
        try:
            offset = part.stat().st_size if part.is_file() else 0
            headers = dict(UA)
            if offset:
                headers["Range"] = f"bytes={offset}-"
            with requests.get(url, headers=headers, stream=True, timeout=(20, 180), allow_redirects=True) as resp:
                if resp.status_code == 416 and part.is_file():
                    break
                resp.raise_for_status()
                if offset and resp.status_code == 200:
                    offset = 0
                    part.write_bytes(b"")
                total = None
                cr = resp.headers.get("content-range")
                if cr and "/" in cr:
                    try:
                        total = int(cr.rsplit("/", 1)[1])
                    except ValueError:
                        total = None
                elif resp.headers.get("content-length"):
                    total = offset + int(resp.headers["content-length"])
                if total and expected and total < int(expected * 0.5):
                    raise IOError(f"server returned suspiciously small content-length {total} for {url}")
                mode = "ab" if offset else "wb"
                done = offset
                started = time.time()
                last_log = 0.0
                with open(part, mode) as fh:
                    for chunk in resp.iter_content(chunk_size=4 * 1024 * 1024):
                        if not chunk:
                            continue
                        fh.write(chunk)
                        done += len(chunk)
                        now = time.time()
                        if now - last_log >= 20.0:
                            last_log = now
                            speed = (done - offset) / max(now - started, 0.001)
                            pct = f"{done * 100 / total:5.1f}%" if total else "  ?  "
                            log.info("[%s] %s %s %s / %s  %s/s", item["id"], label, pct,
                                     human_gb(done), human_gb(total) if total else "?", human_gb(speed))
            size = part.stat().st_size if part.is_file() else 0
            if not size_in_window(size, expected):
                raise IOError(f"size {size} out of expected window for {expected} bytes")
            os.replace(part, target)
            return True
        except Exception as exc:  # noqa: BLE001
            last_err = exc
            log.warning("[%s] %s attempt %s/%s failed: %s", item["id"], label, attempt, retries, exc)
            time.sleep(min(20, 3 * attempt))
    log.error("[%s] %s failed: %s", item["id"], label, last_err)
    return False


# --------------------------------------------------------------------------- verification helpers
def safetensors_check(path: Path) -> tuple[bool, str]:
    """Full structural validation: header JSON + exact data-section length."""
    try:
        size = path.stat().st_size
        if size < 1024:
            return False, f"file too small ({size} bytes)"
        with open(path, "rb") as f:
            raw = f.read(8)
            if len(raw) != 8:
                return False, "cannot read header length"
            hlen = int.from_bytes(raw, "little")
            if hlen <= 0 or hlen > 512 * 1024 * 1024:
                return False, f"unreasonable header length {hlen}"
            hdr = json.loads(f.read(hlen).decode("utf-8"))
        if not isinstance(hdr, dict):
            return False, "header is not a JSON object"
        data_start = 8 + hlen
        max_end = 0
        tensors = 0
        for k, v in hdr.items():
            if k == "__metadata__":
                continue
            if not isinstance(v, dict):
                return False, f"bad tensor entry {k}"
            offs = v.get("data_offsets")
            if isinstance(offs, list) and len(offs) == 2:
                tensors += 1
                if int(offs[1]) > max_end:
                    max_end = int(offs[1])
        if tensors <= 0:
            return False, "no tensors in header"
        if data_start + max_end != size:
            return False, f"data section mismatch: expected end {data_start + max_end}, file size {size}"
        return True, f"ok ({tensors} tensors, header {hlen} bytes)"
    except Exception as exc:  # noqa: BLE001
        return False, f"safetensors parse error: {exc}"


def verify_downloaded(path: Path, item: dict) -> tuple[bool, str]:
    if not path.is_file():
        return False, "file missing"
    size = path.stat().st_size
    exp = expected_bytes(item)
    if not size_in_window(size, exp):
        return False, f"size {size} outside expected window around {exp}"
    ok, msg = safetensors_check(path)
    if not ok:
        return False, msg
    return True, f"{msg}, {size} bytes"


def quick_fingerprint(path: Path) -> str:
    """Cheap but strong-ish fingerprint: size + hash of first/last 4 MiB + header area."""
    size = path.stat().st_size
    h = hashlib.sha256()
    h.update(str(size).encode("ascii"))
    with open(path, "rb") as f:
        head = f.read(4 * 1024 * 1024)
        h.update(head)
        if size > 8 * 1024 * 1024:
            f.seek(size - 4 * 1024 * 1024)
            h.update(f.read(4 * 1024 * 1024))
    return h.hexdigest()


def ensure_backup(old_abs: Path, old_rel: str) -> tuple[bool, str, Path]:
    bak = BACKUP_MODELS_DIR / Path(*old_rel.split("/"))
    if not old_abs.is_file():
        if bak.is_file():
            return True, "old file already removed; backup exists", bak
        return False, "old file missing and no backup exists", bak
    src_size = old_abs.stat().st_size
    if bak.is_file() and bak.stat().st_size == src_size:
        if quick_fingerprint(bak) == quick_fingerprint(old_abs):
            return True, "backup already present and verified", bak
        # same size but different content: re-copy
    bak.parent.mkdir(parents=True, exist_ok=True)
    tmp = bak.with_name(bak.name + ".tmp")
    log.info("backing up %s -> %s (%s)", old_abs, bak, human_gb(src_size))
    if tmp.exists():
        tmp.unlink()
    shutil.copy2(old_abs, tmp)
    if tmp.stat().st_size != src_size or quick_fingerprint(tmp) != quick_fingerprint(old_abs):
        try:
            tmp.unlink()
        except OSError:
            pass
        return False, "backup copy verification failed (size/fingerprint mismatch)", bak
    os.replace(tmp, bak)
    ok, msg = safetensors_check(bak)
    if not ok:
        return False, f"backup safetensors check failed: {msg}", bak
    return True, "backup copied and verified", bak


def delete_file(path: Path) -> tuple[bool, str]:
    for attempt in range(5):
        try:
            path.unlink()
            return True, "deleted"
        except FileNotFoundError:
            return True, "already absent"
        except Exception as exc:  # noqa: BLE001
            log.warning("delete attempt %s failed for %s: %s", attempt + 1, path, exc)
            try:
                requests_post(ENGINE_URL + "/free", timeout=60)
            except Exception:  # noqa: BLE001
                pass
            time.sleep(2 + attempt)
    return False, "delete failed after retries"


def requests_post(url: str, timeout: float = 60) -> dict:
    import requests  # noqa: PLC0415

    resp = requests.post(url, timeout=timeout)
    resp.raise_for_status()
    try:
        return resp.json()
    except Exception:  # noqa: BLE001
        return {}


# --------------------------------------------------------------------------- stages
def stage_reuse_moves(report: dict, dry_run: bool) -> None:
    for mv in REUSE_MOVES:
        src = MODELS_DIR / Path(*mv["from_rel"].split("/"))
        dst = MODELS_DIR / Path(*mv["to_rel"].split("/"))
        if dst.is_file():
            report["moves"].append({"id": mv["id"], "status": "already_present", "to": str(dst)})
            continue
        if not src.is_file():
            report["moves"].append({"id": mv["id"], "status": "source_absent", "from": str(src)})
            continue
        ok, msg = verify_downloaded(src, {"size_gb": src.stat().st_size / 1e9})
        if not ok:
            report["moves"].append({"id": mv["id"], "status": "source_invalid", "detail": msg})
            log.warning("[%s] existing file invalid (%s); will download instead", mv["id"], msg)
            continue
        log.info("[%s] moving existing %s -> %s", mv["id"], src, dst)
        if dry_run:
            report["moves"].append({"id": mv["id"], "status": "would_move", "from": str(src), "to": str(dst)})
            continue
        try:
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.move(str(src), str(dst))
            ok2, msg2 = safetensors_check(dst)
            report["moves"].append({"id": mv["id"], "status": "moved" if ok2 else "moved_unverified", "detail": msg2})
        except Exception as exc:  # noqa: BLE001
            report["moves"].append({"id": mv["id"], "status": "failed", "detail": str(exc)})
            log.error("[%s] move failed: %s", mv["id"], exc)


def stage_downloads(catalog: list[dict], scan: dict, state: dict, report: dict, args, on_item_done=None) -> None:
    excluded = [c for c in catalog if str(c.get("precision") or "").lower() in EXCLUDED_PRECISIONS or c.get("group") == "dit_nvfp4"]
    report["excluded_nvfp4"] = [
        {"id": c["id"], "size_gb": c.get("size_gb"), "filename": c["filename"], "reason": NVFP4_IDS_SKIPPED_REASON}
        for c in excluded
    ]

    targets = [c for c in catalog if c not in excluded]
    if args.only:
        only = {x.strip() for x in args.only.split(",") if x.strip()}
        targets = [c for c in targets if c["id"] in only]
        excluded = [c for c in excluded if c["id"] in only]

    installed_by_id = {c["id"]: bool(c.get("installed")) for c in scan.get("catalog", [])}
    pending = []
    for item in targets:
        if args.force:
            pending.append(item)
        elif not installed_by_id.get(item["id"], False):
            pending.append(item)
    report["pending_before"] = [c["id"] for c in pending]
    report["total_download_targets"] = len(pending)
    report["total_download_gb"] = round(sum(float(c.get("size_gb") or 0) for c in pending), 2)

    # disk space check: downloads for drop-in replacements may delete their old file as soon as
    # the new file is verified, so count that reclaimed space towards the required headroom.
    usage = shutil.disk_usage(MODELS_DIR)
    need = int(sum(float(c.get("size_gb") or 0) for c in pending) * 1e9)
    pending_ids = {c["id"] for c in pending}
    early_credit = 0
    for rule in REPLACEMENTS:
        old_p = MODELS_DIR / Path(*rule["old_rel"].split("/"))
        if rule["new_id"] in pending_ids and old_p.is_file():
            early_credit += old_p.stat().st_size
    effective_need = need - early_credit
    report["disk"] = {
        "free_before_bytes": usage.free,
        "required_bytes": need,
        "early_replacement_credit_bytes": early_credit,
        "effective_required_bytes": effective_need,
    }
    log.info("models dir free space: %s | planned download: %s, early-replacement credit: %s, effective: %s (%d models)",
             human_gb(usage.free), human_gb(need), human_gb(early_credit), human_gb(effective_need), len(pending))
    if not args.dry_run and usage.free < int(effective_need * 1.02) + 5 * 10 ** 9:
        raise SystemExit(
            f"insufficient free space on {MODELS_DIR.drive}: free {human_gb(usage.free)}, "
            f"effective need {human_gb(effective_need)}"
        )

    if args.dry_run:
        for item in pending:
            srcs = build_sources(item)
            log.info("[plan] %-32s %6.2f GB  sources=%s", item["id"], float(item.get("size_gb") or 0),
                     ", ".join(s["kind"] + ":" + (s.get("label") or s.get("repo")) for s in srcs))
        report["downloaded"] = []
        return

    for idx, item in enumerate(pending, 1):
        mid = item["id"]
        target = MODELS_DIR / item["category"] / item["filename"]
        rec = {"id": mid, "status": "pending", "target": str(target), "size_gb": item.get("size_gb")}
        log.info("==================== [%d/%d] %s  %.2f GB -> %s", idx, len(pending), mid,
                 float(item.get("size_gb") or 0), target)

        # already on disk with the right size (e.g. partial state from an earlier manual copy)?
        if target.is_file():
            ok, msg = verify_downloaded(target, item)
            if ok:
                rec.update({"status": "skipped_existing", "detail": msg, "source": "existing"})
                report["downloaded"].append(rec)
                state["items"][mid] = rec
                save_state(state)
                log.info("[%s] already present and valid (%s)", mid, msg)
                continue
            log.warning("[%s] existing target invalid (%s); re-downloading", mid, msg)

        placed = False
        tried = []
        for src in build_sources(item):
            tried.append(src["kind"] + ":" + str(src.get("label") or src.get("repo")))
            if src["kind"] == "ms_cli":
                log.info("[%s] downloading via ModelScope CLI: %s :: %s", mid, src["repo"], src["path"])
                got = download_via_ms_cli(item, src["repo"], src["path"])
                if got is None:
                    log.warning("[%s] ModelScope CLI failed, trying next source", mid)
                    continue
                ok, msg = verify_downloaded(got, item)
                if not ok:
                    log.error("[%s] ModelScope download invalid (%s); keeping staging for inspection", mid, msg)
                    continue
                target.parent.mkdir(parents=True, exist_ok=True)
                os.replace(got, target)
                shutil.rmtree(STAGING_DIR / mid, ignore_errors=True)
                placed = True
                rec.update({"status": "downloaded", "source": f"modelscope:{src['repo']}", "detail": msg})
                break
            elif src["kind"] == "http":
                log.info("[%s] downloading via %s: %s", mid, src["label"], src["url"])
                if download_via_http(src["url"], target, item, src["label"]):
                    ok, msg = verify_downloaded(target, item)
                    if ok:
                        placed = True
                        rec.update({"status": "downloaded", "source": src["label"], "detail": msg})
                        break
                    log.error("[%s] %s download invalid: %s", mid, src["label"], msg)
        if not placed:
            rec.update({"status": "failed", "tried": tried, "detail": "all sources failed"})
            log.error("[%s] FAILED (tried: %s)", mid, ", ".join(tried))
        else:
            ok, msg = verify_downloaded(target, item)
            if ok:
                log.info("[%s] verified: %s", mid, msg)
            else:
                rec.update({"status": "failed_verification", "detail": msg})
                log.error("[%s] post-place verification failed: %s", mid, msg)
        report["downloaded"].append(rec)
        state["items"][mid] = rec
        save_state(state)
        if placed and rec.get("status") == "downloaded" and on_item_done is not None:
            try:
                on_item_done(mid)
            except Exception as exc:  # noqa: BLE001
                log.warning("[%s] post-download hook failed: %s", mid, exc)

    # clean up empty staging root
    try:
        if STAGING_DIR.is_dir() and not any(STAGING_DIR.iterdir()):
            STAGING_DIR.rmdir()
    except OSError:
        pass


def stage_replacements(catalog: list[dict], state: dict, report: dict, args) -> None:
    by_id = {c["id"]: c for c in catalog}
    installed_after = {c["id"]: bool(c.get("installed")) for c in studio_scan().get("catalog", [])}
    for rule in REPLACEMENTS:
        new_id, old_id, old_rel = rule["new_id"], rule["old_id"], rule["old_rel"]
        rec = {"new_id": new_id, "old_id": old_id, "old_rel": old_rel, "reason": rule["reason"]}
        old_abs = MODELS_DIR / Path(*old_rel.split("/"))
        bak = BACKUP_MODELS_DIR / Path(*old_rel.split("/"))
        rec["backup_path"] = str(bak)

        existing = next((r for r in report["replacements"] if r.get("old_id") == old_id), None)
        if existing is not None and existing.get("status") == "replaced":
            log.info("[replace] %s already replaced in this run", old_id)
            continue
        if not installed_after.get(new_id, False):
            rec.update({"status": "skipped_new_not_installed"})
            report["replacements"].append(rec)
            log.warning("[replace] %s -> %s skipped: new model not installed", old_id, new_id)
            continue
        new_item = by_id.get(new_id)
        new_abs = MODELS_DIR / new_item["category"] / new_item["filename"]
        ok, msg = verify_downloaded(new_abs, new_item)
        if not ok:
            rec.update({"status": "skipped_new_invalid", "detail": msg})
            report["replacements"].append(rec)
            log.error("[replace] new model %s invalid: %s", new_id, msg)
            continue
        if not old_abs.is_file():
            if bak.is_file():
                rec.update({"status": "already_replaced", "detail": "old file absent; backup present"})
            else:
                rec.update({"status": "old_absent_no_backup"})
            report["replacements"].append(rec)
            continue
        if args.dry_run:
            rec.update({"status": "would_backup_and_replace"})
            report["replacements"].append(rec)
            log.info("[replace][plan] %s -> backup %s -> delete %s", old_rel, bak, old_abs)
            continue

        ok, bmsg, _ = ensure_backup(old_abs, old_rel)
        rec["backup"] = {"ok": ok, "detail": bmsg}
        if not ok:
            rec.update({"status": "backup_failed"})
            report["replacements"].append(rec)
            log.error("[replace] backup failed for %s: %s; old file kept", old_rel, bmsg)
            continue
        log.info("[replace] backup ok (%s); deleting old %s", bmsg, old_abs)
        dok, dmsg = delete_file(old_abs)
        if not dok:
            rec.update({"status": "delete_failed", "detail": dmsg})
            report["replacements"].append(rec)
            log.error("[replace] could not delete old file %s: %s (backup kept)", old_abs, dmsg)
            continue
        rec.update({"status": "replaced"})
        report["replacements"].append(rec)
        state["replacements"][old_id] = rec
        save_state(state)

    report["kept_with_reason"] = KEEP_NOTES


def stage_verify(catalog: list[dict], state: dict, report: dict, args) -> None:
    scan = studio_scan()
    cat_by_id = {c["id"]: c for c in scan.get("catalog", [])}
    usable = [c for c in catalog if str(c.get("precision") or "").lower() not in EXCLUDED_PRECISIONS and c.get("group") != "dit_nvfp4"]
    if args.only:
        only_ids = {x.strip() for x in args.only.split(",") if x.strip()}
        usable = [c for c in usable if c["id"] in only_ids]
    missing_usable = [c["id"] for c in usable if not cat_by_id.get(c["id"], {}).get("installed")]

    flags = {
        k: bool(scan.get(k))
        for k in (
            "core_ready", "ready_for_image", "ready_for_video", "ready_for_swap", "ready_for_relayvsr",
            "ready_for_relayvsr_x2", "ready_for_relayvsr_x4", "ready_for_seedvr2_3b", "ready_for_seedvr2_7b",
            "ready_for_upscale", "ready_for_latent_upscaler", "ready_for_controlnet",
            "has_h3_image_dit", "has_viggle_remake_swap", "has_viggle_remake_edit", "has_preview_taeh3",
        )
    }
    latent_variants = sorted({x.get("variant") for x in scan.get("available_latent_upscalers", [])})
    controlnets = [x.get("filename") for x in scan.get("available_controlnets", [])]
    upscalers = sorted({f"{x.get('family')}/{x.get('variant')}" for x in scan.get("available_upscalers", [])})
    te = [x.get("filename") for x in scan.get("available_text_encoders", [])]
    incompatible = scan.get("incompatible_dit") or []
    installed_count = sum(1 for c in scan.get("catalog", []) if c.get("installed"))

    expected_flags = [
        "core_ready", "ready_for_image", "ready_for_video", "ready_for_swap", "ready_for_relayvsr_x4",
        "ready_for_seedvr2_3b", "ready_for_seedvr2_7b", "ready_for_upscale", "ready_for_latent_upscaler",
        "ready_for_controlnet", "has_h3_image_dit", "has_viggle_remake_swap", "has_viggle_remake_edit",
        "has_preview_taeh3",
    ]
    if args.only:
        only = {x.strip() for x in args.only.split(",") if x.strip()}
        expected_flags = [f for f in expected_flags if not (
            (f == "ready_for_latent_upscaler" and not ({"latent_upscaler_3d_conv", "latent_upscaler_lms_v01", "latent_upscaler_taomate_refvsr"} & only))
            or (f == "ready_for_controlnet" and "controlnet_union_v2_int8" not in only)
            or (f == "has_preview_taeh3" and "taeh3_preview_int8" not in only)
            or (f == "ready_for_relayvsr_x4" and not ({"relayvsr_x4_dit", "relayvsr_x4_vae"} & only))
            or (f == "ready_for_seedvr2_3b" and "seedvr2_3b_dit" not in only)
            or (f == "ready_for_seedvr2_7b" and "seedvr2_7b_sharp_dit" not in only)
            or (f == "has_viggle_remake_swap" and not ({"dit_viggle_remake_swap_int4", "dit_viggle_remake_swap_int8"} & only))
            or (f == "has_viggle_remake_edit" and not ({"dit_viggle_remake_edit_int4", "dit_viggle_remake_edit_int8"} & only))
        )]
    flag_failures = [f for f in expected_flags if not flags.get(f)]
    unexpected_incompatible = [x for x in incompatible if x.get("reason")]

    report["scan"] = {
        "installed": installed_count,
        "total": len(scan.get("catalog", [])),
        "missing_usable": missing_usable,
        "flags": flags,
        "flag_failures": flag_failures,
        "latent_variants": latent_variants,
        "controlnets": controlnets,
        "upscalers": upscalers,
        "text_encoders": te,
        "incompatible_dit": incompatible,
        "unexpected_incompatible": unexpected_incompatible,
        "catalog_state": {c["id"]: {"installed": c.get("installed"), "abs_path": c.get("abs_path")} for c in usable},
    }
    log.info("Studio scan: installed %d/%d, missing usable=%s", installed_count, len(scan.get("catalog", [])),
             missing_usable or "none")
    log.info("Studio ready flags: %s", json.dumps(flags, ensure_ascii=False))
    log.info("latent variants=%s controlnets=%s upscalers=%s", latent_variants, controlnets, upscalers)
    if missing_usable:
        log.error("usable catalog entries still missing: %s", missing_usable)
    if flag_failures:
        log.error("ready flags still false: %s", flag_failures)
    if unexpected_incompatible:
        log.warning("incompatible models reported: %s", unexpected_incompatible)

    # safety: if the replacement broke core, restore the previous INT8 text encoder from backup
    for rule in REPLACEMENTS:
        old_id = rule["old_id"]
        rec = next((r for r in report["replacements"] if r.get("old_id") == old_id), None)
        core_ok = flags.get("core_ready") and len(te) > 0
        if rec and rec.get("status") == "replaced" and not core_ok:
            bak = BACKUP_MODELS_DIR / Path(*rule["old_rel"].split("/"))
            old_abs = MODELS_DIR / Path(*rule["old_rel"].split("/"))
            log.error("[rollback] replacement %s broke core readiness; restoring %s from backup", old_id, old_rel)
            if bak.is_file() and not old_abs.exists():
                old_abs.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(bak, old_abs)
                rec["rollback"] = "restored_old_from_backup"
            else:
                rec["rollback"] = "backup_missing_or_target_exists"
            state["replacements"][old_id] = rec
            save_state(state)

    # backend status consistency (if workbench is running)
    try:
        import requests  # noqa: PLC0415

        r = requests.get(WORKBENCH_URL + "/api/status", timeout=20)
        if r.status_code == 200:
            data = r.json()
            m = data.get("models", {})
            integ = data.get("integrity") or {}
            report["backend_status"] = {
                "http": 200,
                "integrity_ok": bool(integ.get("ok")),
                "integrity_local_ok": bool(integ.get("local_ok")),
                "boot_id": integ.get("boot_id"),
                "installed": sum(1 for c in m.get("catalog", []) if c.get("installed")),
                "core_ready": m.get("core_ready"),
                "ready_for_latent_upscaler": m.get("ready_for_latent_upscaler"),
                "ready_for_controlnet": m.get("ready_for_controlnet"),
                "has_preview_taeh3": m.get("has_preview_taeh3"),
            }
            log.info("workbench /api/status: %s", json.dumps(report["backend_status"], ensure_ascii=False))
        else:
            report["backend_status"] = {"http": r.status_code}
            log.warning("workbench /api/status returned %s", r.status_code)
    except Exception as exc:  # noqa: BLE001
        report["backend_status"] = {"error": str(exc)}
        log.info("workbench not reachable at %s (%s); skipped backend consistency check", WORKBENCH_URL, exc)


def stage_doctor(catalog: list[dict], report: dict, args) -> None:
    if not TELA_EXE.is_file():
        report["doctor"] = {"ok": False, "error": "tela.exe not found"}
        return
    cmd = [str(TELA_EXE), "doctor", "--json", "--models", str(MODELS_DIR)]
    env = os.environ.copy()
    env.update({"TELA_MODELS": str(MODELS_DIR), "TELA_CACHE": str(TELA_CACHE), "TELA_NO_BROWSER": "1"})
    try:
        proc = subprocess.run(cmd, cwd=str(TELA_ROOT), env=env, capture_output=True, text=True,
                              encoding="utf-8", errors="replace", timeout=300,
                              creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        if proc.returncode != 0:
            report["doctor"] = {"ok": False, "rc": proc.returncode, "stderr": (proc.stderr or "")[-800:]}
            log.warning("tela doctor exited %s: %s", proc.returncode, (proc.stderr or "")[-300:])
            return
        data = json.loads(proc.stdout)
        models = data.get("models", {})
        known = set()
        for key in ("checkpoints", "text_encoders", "vaes", "loras"):
            for entry in models.get(key, []) or []:
                if isinstance(entry, dict) and entry.get("name"):
                    known.add(str(entry["name"]).lower())
                elif isinstance(entry, str):
                    known.add(entry.lower())
        doctor_checked = [c for c in catalog if c.get("category") in ("diffusion_models", "text_encoders", "vae", "loras")]
        doctor_missing = [c["id"] for c in doctor_checked
                          if cat_id_installed(report, c["id"]) and c["filename"].lower() not in known]
        report["doctor"] = {
            "ok": True,
            "gpu_ok": bool(data.get("gpu", {}).get("ok")),
            "gpu_name": data.get("gpu", {}).get("name"),
            "vram_free_mb": data.get("gpu", {}).get("vram_free_mb"),
            "missing_components": models.get("missing_components"),
            "unseen_by_doctor": doctor_missing,
            "checkpoints": [e.get("name") for e in models.get("checkpoints", []) if isinstance(e, dict)],
            "text_encoders": list(models.get("text_encoders", []) or []),
        }
        log.info("tela doctor: gpu_ok=%s vram_free_mb=%s missing_components=%s unseen=%s",
                 report["doctor"]["gpu_ok"], report["doctor"]["vram_free_mb"],
                 report["doctor"]["missing_components"], doctor_missing or "none")
    except Exception as exc:  # noqa: BLE001
        report["doctor"] = {"ok": False, "error": str(exc)}
        log.warning("tela doctor failed: %s", exc)


def cat_id_installed(report: dict, cid: str) -> bool:
    return bool(report.get("scan", {}).get("catalog_state", {}).get(cid, {}).get("installed"))


# --------------------------------------------------------------------------- GPU smoke tests
def gpu_free_mb() -> int | None:
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=memory.free", "--format=csv,noheader,nounits"],
            text=True, timeout=15, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        ).strip().splitlines()
        if out:
            return int(out[0].strip())
    except Exception:  # noqa: BLE001
        pass
    # fallback: engine health
    try:
        import requests  # noqa: PLC0415

        r = requests.get(ENGINE_URL + "/health", timeout=5)
        if r.status_code == 200:
            v = r.json().get("vram_free_mb")
            if v is not None:
                return int(v)
    except Exception:  # noqa: BLE001
        pass
    return None


def release_engine_vram() -> tuple[bool, str]:
    try:
        requests_post(ENGINE_URL + "/free", timeout=120)
        log.info("asked resident engine to release VRAM (%s/free)", ENGINE_URL)
    except Exception as exc:  # noqa: BLE001
        log.info("engine not reachable at %s (%s); assuming GPU is free", ENGINE_URL, exc)
    deadline = time.time() + 90
    last = None
    while time.time() < deadline:
        last = gpu_free_mb()
        if last is not None and last >= MIN_GPU_FREE_MB:
            return True, f"free VRAM {last} MiB"
        time.sleep(3)
    return False, f"free VRAM only {last} MiB (< {MIN_GPU_FREE_MB} MiB)"


def run_gpu_smoke_tests(report: dict, state: dict, args) -> None:
    scan = studio_scan()
    installed = {c["id"] for c in scan.get("catalog", []) if c.get("installed")}
    tes = scan.get("available_text_encoders", []) or []
    te_file = ""
    for pref in ("qwen3vl_32b_minimax_h3_int4.safetensors", "qwen3vl_32b_minimax_h3_int8_convrot.safetensors"):
        if any(x.get("filename") == pref for x in tes):
            te_file = pref
            break
    if not te_file and tes:
        te_file = tes[0].get("filename", "")
    te_abs = (MODELS_DIR / "text_encoders" / te_file) if te_file else Path("")

    tests_dir = STATE_DIR / "gpu_tests"
    tests_dir.mkdir(parents=True, exist_ok=True)
    ref_png = tests_dir / "01_fl2va_int4_core.png"

    def build_tests() -> list[dict]:
        tests: list[dict] = []
        common = ["--size", "512x512", "--frames", "1", "--seed", "42", "--audio", "none"]

        def add(name: str, needed: set[str], args_extra: list[str], expect_substrings: list[str],
                out_name: str, ref_from: str = "", soft: bool = False) -> None:
            tests.append({
                "name": name, "needed": needed, "args": args_extra, "expect": expect_substrings,
                "out": str(tests_dir / out_name), "ref_from": ref_from, "soft": soft,
            })

        add("int4_fl2va_text2img", {"dit_fl2va_int4"}, [
            "--checkpoint", "minimax-h3-fl2va-int4.safetensors",
            "--prompt", "a red apple on a wooden table, product photo",
            "--steps", "2", "--lora", "none", *common,
            "-o", str(ref_png),
        ], ["minimax-h3-fl2va-int4.safetensors", "render ·"], "01_fl2va_int4_core.png")

        # Note: INT4 checkpoints require LoRA :branch mounting (never :fold) per tela engine rules.
        add("int4_ref2va_ref2v", {"dit_ref2va_int4"}, [
            "--checkpoint", "minimax-h3-ref2va-int4.safetensors",
            "--prompt", "same red apple, cinematic lighting",
            "--ref", "{REF}",
            "--steps", "6", "--lora", "pika_h3_flex_ref2va_v1_bf16.safetensors:1:branch", *common,
            "-o", str(tests_dir / "02_ref2va_int4_core.png"),
        ], ["minimax-h3-ref2va-int4.safetensors", "render ·"], "02_ref2va_int4_core.png", ref_from=str(ref_png))

        add("lora_lightx2v_fl2va_8step", {"dit_fl2va_int4", "lora_lightx2v_fl2va_8step"}, [
            "--checkpoint", "minimax-h3-fl2va-int4.safetensors",
            "--lora", "minimax_h3_fl2v_turbo_8step_v1.0_comfyui_bf16.safetensors:1:branch",
            "--prompt", "a cat sitting on a wooden chair", "--steps", "8", *common,
            "-o", str(tests_dir / "03_lora_lightx2v_fl2va_8step.png"),
        ], ["minimax_h3_fl2v_turbo_8step_v1.0_comfyui_bf16.safetensors", "render ·"],
            "03_lora_lightx2v_fl2va_8step.png")

        add("lora_pika_fl2va_6step", {"dit_fl2va_int4", "lora_pika_fl2va_6step"}, [
            "--checkpoint", "minimax-h3-fl2va-int4.safetensors",
            "--lora", "pika_h3_flex_fl2va_v1_bf16.safetensors:1:branch",
            "--prompt", "a small paper boat on a puddle", "--steps", "6", *common,
            "-o", str(tests_dir / "04_lora_pika_fl2va_6step.png"),
        ], ["pika_h3_flex_fl2va_v1_bf16.safetensors", "render ·"], "04_lora_pika_fl2va_6step.png")

        add("lora_anyflow2_ref2va_4step", {"dit_ref2va_int4", "lora_anyflow2_ref2va_4step"}, [
            "--checkpoint", "minimax-h3-ref2va-int4.safetensors",
            "--prompt", "same red apple at sunset",
            "--ref", "{REF}",
            "--lora", "anyflow2_h3_ref2va_33b_4step_bf16.safetensors:1:branch", "--steps", "4", *common,
            "-o", str(tests_dir / "05_lora_anyflow2_ref2va_4step.png"),
        ], ["anyflow2_h3_ref2va_33b_4step_bf16.safetensors", "render ·"], "05_lora_anyflow2_ref2va_4step.png",
            ref_from=str(ref_png))

        add("lora_anyflow2_t2va_4step", {"dit_fl2va_int4", "lora_anyflow2_t2va_4step"}, [
            "--checkpoint", "minimax-h3-fl2va-int4.safetensors",
            "--lora", "anyflow2_h3_t2va_33b_4step_bf16.safetensors:1:branch",
            "--prompt", "waves crashing on a rocky beach", "--steps", "4", *common,
            "-o", str(tests_dir / "06_lora_anyflow2_t2va_4step.png"),
        ], ["anyflow2_h3_t2va_33b_4step_bf16.safetensors", "render ·"], "06_lora_anyflow2_t2va_4step.png")

        add("latent_upscaler_3d_conv", {"dit_fl2va_int4", "latent_upscaler_3d_conv"}, [
            "--checkpoint", "minimax-h3-fl2va-int4.safetensors",
            "--prompt", "a red apple on a wooden table", "--steps", "2", "--lora", "none", *common,
            "--latent-upscaler", "minimax_h3_latent_upscaler_3d_conv_v1_bf16.safetensors",
            "-o", str(tests_dir / "07_latent_upscaler_3d_conv.png"),
        ], ["latent_upscaler src=", "render ·"], "07_latent_upscaler_3d_conv.png")

        # best-effort (soft) checks for the other two latent upscalers; syntax may be refined by tela
        add("latent_upscaler_lms_soft", {"dit_fl2va_int4", "latent_upscaler_lms_v01"}, [
            "--checkpoint", "minimax-h3-fl2va-int4.safetensors",
            "--prompt", "a red apple on a wooden table", "--steps", "2", "--lora", "none", *common,
            "--latent-upscaler", "h3_upscaler_lms_v0.1.safetensors",
            "-o", str(tests_dir / "08_latent_upscaler_lms.png"),
        ], ["render ·"], "08_latent_upscaler_lms.png", soft=True)

        add("latent_upscaler_taomate_soft", {"dit_fl2va_int4", "latent_upscaler_taomate_refvsr", "lora_taomate_refvsr_adapter"}, [
            "--checkpoint", "minimax-h3-fl2va-int4.safetensors",
            "--prompt", "a red apple on a wooden table", "--steps", "2",
            "--lora", "taomate_refvsr_adapter.safetensors:1:branch", *common,
            "--latent-upscaler", "taomate_refvsr_upsampler.safetensors",
            "-o", str(tests_dir / "09_latent_upscaler_taomate.png"),
        ], ["render ·"], "09_latent_upscaler_taomate.png", soft=True)
        return tests

    tests = build_tests()
    runnable = [t for t in tests if t["needed"] <= installed]
    skipped = [{"name": t["name"], "reason": "required models not installed: " + ",".join(sorted(t["needed"] - installed))}
               for t in tests if t["needed"] - installed]
    for s in skipped:
        log.warning("[gpu-test] skip %s (%s)", s["name"], s["reason"])

    if args.skip_gpu_tests:
        report["gpu_tests"] = {"skipped_by_flag": True, "runnable": [t["name"] for t in runnable], "skipped": skipped}
        log.info("GPU smoke tests skipped by --skip-gpu-tests")
        return
    if not runnable:
        report["gpu_tests"] = {"runnable": [], "results": [], "skipped": skipped}
        log.info("no GPU smoke tests runnable (required models not installed yet)")
        return

    ok_free, free_msg = release_engine_vram()
    log.info("GPU preparation: %s", free_msg)
    if not ok_free:
        report["gpu_tests"] = {"skipped_no_vram": True, "detail": free_msg, "skipped": skipped}
        log.warning("not enough free VRAM for GPU smoke tests (%s); downloads are still validated statically", free_msg)
        return

    env = os.environ.copy()
    env.update({
        "TELA_MODELS": str(MODELS_DIR),
        "TELA_CACHE": str(TELA_CACHE),
        "TELA_OUTPUT_DIR": str(tests_dir),
        "TELA_NO_BROWSER": "1",
        "TEMP": str(STATE_DIR / "tmp"),
        "TMP": str(STATE_DIR / "tmp"),
    })
    (STATE_DIR / "tmp").mkdir(parents=True, exist_ok=True)

    results = []
    for idx, t in enumerate(runnable, 1):
        name = t["name"]
        out = Path(t["out"])
        if out.exists():
            try:
                out.unlink()
            except OSError:
                pass
        ref_path = Path(t["ref_from"]) if t.get("ref_from") else None
        if ref_path is not None and not ref_path.is_file():
            results.append({"name": name, "ok": False, "soft": t["soft"], "error": f"reference image missing: {ref_path}"})
            log.warning("[gpu-test %d/%d] %s skipped: ref image missing", idx, len(runnable), name)
            continue
        argv = [str(TELA_EXE), "render"]
        for a in t["args"]:
            argv.append(str(ref_path) if a == "{REF}" and ref_path else a)
        if te_abs.is_file():
            argv += ["--text-encoder", str(te_abs)]
        log.info("[gpu-test %d/%d] %s: %s", idx, len(runnable), name, " ".join(argv[1:]))
        started = time.time()
        per_log = STATE_DIR / "logs" / f"gpu_test_{name}.log"
        try:
            proc = subprocess.run(argv, cwd=str(TELA_ROOT), env=env, capture_output=True, text=True,
                                  encoding="utf-8", errors="replace", timeout=900,
                                  creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
            rc, stdout, stderr = proc.returncode, proc.stdout or "", proc.stderr or ""
        except subprocess.TimeoutExpired as exc:
            rc, stdout, stderr = -9, (exc.stdout or "") if isinstance(exc.stdout, str) else "", "timeout after 900s"
        elapsed = round(time.time() - started, 1)
        per_log.write_text(f"$ {' '.join(argv)}\n\n--- stdout ---\n{stdout}\n--- stderr ---\n{stderr}\n", encoding="utf-8")

        # tela writes its progress/diagnostics to stderr, so evaluate the combined output
        combined = stdout + "\n" + stderr
        checks: list[tuple[str, bool, str]] = []
        checks.append(("exit_code", rc == 0, f"rc={rc}"))
        png_ok = out.is_file() and out.stat().st_size > 10_000 and out.read_bytes()[:4] == b"\x89PNG"
        checks.append(("png_output", png_ok, f"{out.stat().st_size if out.is_file() else 0} bytes"))
        for sub in t["expect"]:
            checks.append((f"log:{sub}", sub.lower() in combined.lower(), "found" if sub.lower() in combined.lower() else "missing"))
        if te_file:
            checks.append(("text_encoder_used", te_file.lower() in combined.lower(), te_file))
        hard_fail = [f"{n}: {d}" for n, ok, d in checks if not ok]
        ok = not hard_fail
        rec = {"name": name, "ok": ok, "soft": t["soft"], "rc": rc, "elapsed_s": elapsed,
               "out": str(out), "checks": {n: ok_ for n, ok_, _ in checks}}
        if hard_fail:
            rec["failures"] = hard_fail
            rec["tail"] = "\n".join(combined.splitlines()[-12:])
        results.append(rec)
        if ok:
            log.info("[gpu-test %d/%d] %s OK in %ss (%s)", idx, len(runnable), name, elapsed,
                     f"{out.stat().st_size} bytes" if out.is_file() else "")
        else:
            lvl = logging.WARNING if t["soft"] else logging.ERROR
            log.log(lvl, "[gpu-test %d/%d] %s FAILED in %ss: %s", idx, len(runnable), name, elapsed, "; ".join(hard_fail))
            log.log(lvl, "[gpu-test] tail:\n%s", rec.get("tail", ""))

    # confirm the engine is still healthy (it reloads lazily on the next workbench request)
    try:
        import requests  # noqa: PLC0415

        h = requests.get(ENGINE_URL + "/health", timeout=5)
        report["engine_health_after_tests"] = {"http": h.status_code}
    except Exception as exc:  # noqa: BLE001
        report["engine_health_after_tests"] = {"error": str(exc)}
    report["gpu_tests"] = {
        "text_encoder_file": te_file,
        "results": results,
        "skipped": skipped,
        "note": "驻留引擎在测试前已 /free 释放显存，下次工作台任务会按需自动重新加载。",
    }
    state["gpu_tests"] = {"at": now_iso(), "results": [{k: r[k] for k in ("name", "ok", "soft", "elapsed_s", "rc")} for r in results]}
    save_state(state)


# --------------------------------------------------------------------------- reporting
def overall_ok(report: dict, args) -> bool:
    for rec in report.get("downloaded", []):
        if rec.get("status") in ("failed", "failed_verification", "pending"):
            return False
    for rec in report.get("replacements", []):
        if rec.get("status") in ("backup_failed", "delete_failed", "skipped_new_invalid"):
            return False
    scan = report.get("scan", {})
    if scan.get("missing_usable") or scan.get("flag_failures"):
        return False
    for r in report.get("gpu_tests", {}).get("results", []) or []:
        if not r.get("ok") and not r.get("soft"):
            return False
    return True


def write_report(report: dict) -> Path:
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    path = STATE_DIR / f"report_{ts}.json"
    path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    latest = STATE_DIR / "report_latest.json"
    try:
        latest.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    except Exception:  # noqa: BLE001
        pass
    return path


def print_summary(report: dict, path: Path) -> None:
    log.info("=============================== SUMMARY ===============================")
    log.info("result: %s | duration: %ss", "SUCCESS" if report.get("ok") else "FAILED/PARTIAL", report.get("duration_s"))
    for rec in report.get("downloaded", []):
        log.info("  download %-32s %-10s %-16s %s", rec.get("id"), rec.get("status"), rec.get("source", ""), rec.get("detail", ""))
    for rec in report.get("moves", []):
        log.info("  move     %-32s %s", rec.get("id"), rec.get("status"))
    for rec in report.get("replacements", []):
        log.info("  replace  %-32s %s -> backup=%s", rec.get("old_id"), rec.get("status"), rec.get("backup_path"))
    scan = report.get("scan", {})
    log.info("  studio   installed=%s/%s missing_usable=%s flag_failures=%s",
             scan.get("installed"), scan.get("total"), scan.get("missing_usable"), scan.get("flag_failures"))
    for r in report.get("gpu_tests", {}).get("results", []) or []:
        log.info("  gpu-test %-32s %s%s (%ss)", r.get("name"), "OK" if r.get("ok") else "FAIL",
                 " [soft]" if r.get("soft") else "", r.get("elapsed_s", "-"))
    if report.get("disk"):
        try:
            free_after = shutil.disk_usage(MODELS_DIR).free
            log.info("  disk     free_after=%s", human_gb(free_after))
        except Exception:  # noqa: BLE001
            pass
    log.info("  report   %s", path)
    log.info("=======================================================================")


# --------------------------------------------------------------------------- main
def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Scheduled installer/validator for Tela Studio models (RTX 4090 usable set)")
    parser.add_argument("--scheduled", action="store_true", help="accepted for Task Scheduler invocations")
    parser.add_argument("--dry-run", action="store_true", help="plan only: no download / move / backup / delete / GPU tests")
    parser.add_argument("--skip-gpu-tests", action="store_true", help="skip tela.exe render smoke tests")
    parser.add_argument("--only", help="comma-separated catalog ids to limit the run to")
    parser.add_argument("--force", action="store_true", help="re-download even if already installed")
    parser.add_argument("--no-lock", action="store_true", help="do not take the single-instance lock")
    args = parser.parse_args(argv)

    ensure_dirs()
    setup_logging()
    started = time.time()

    lock = RunLock(STATE_DIR / "run.lock")
    if not args.no_lock and not args.dry_run and not lock.acquire():
        log.info("another model setup instance is already running; exiting")
        return 0
    try:
        log.info("################ scheduled_model_setup start (args=%s) ################", vars(args))
        state = load_state()
        disk_before = shutil.disk_usage(MODELS_DIR)
        report: dict = {
            "started_at": now_iso(),
            "args": vars(args),
            "models_dir": str(MODELS_DIR),
            "backup_dir": str(BACKUP_MODELS_DIR),
            "disk_free_before": human_gb(disk_before.free),
            "downloaded": [],
            "moves": [],
            "replacements": [],
        }
        catalog = load_catalog()
        scan_before = studio_scan()
        report["installed_before"] = sum(1 for c in scan_before.get("catalog", []) if c.get("installed"))
        log.info("catalog %d entries; installed before: %d", len(catalog), report["installed_before"])

        # 1) reuse/move existing files
        if not args.dry_run:
            stage_reuse_moves(report, dry_run=False)
        else:
            stage_reuse_moves(report, dry_run=True)

        # 2) downloads (drop-in replacement new models are followed by an immediate backup+replace
        #    so the old multi-GB file is freed before the rest of the queue is downloaded)
        scan_now = studio_scan()
        replacement_new_ids = {r["new_id"] for r in REPLACEMENTS}

        def _after_item_done(mid: str) -> None:
            if mid in replacement_new_ids:
                register = {"downloaded": [], "moves": [], "replacements": []}
                stage_replacements(catalog, state, register, args)
                for rec in register["replacements"]:
                    prev = next((r for r in report["replacements"] if r.get("old_id") == rec.get("old_id")), None)
                    if prev is not None:
                        prev.update(rec)
                    else:
                        report["replacements"].append(rec)

        stage_downloads(catalog, scan_now, state, report, args, on_item_done=_after_item_done)

        if args.dry_run:
            report.update({"dry_run": True, "ok": True, "duration_s": round(time.time() - started, 1)})
            save_state(state)
            path = write_report(report)
            print_summary(report, path)
            return 0

        # 3) replacements (backup -> verify -> delete)
        stage_replacements(catalog, state, report, args)

        # 4) verification: studio scanner + backend + tela doctor
        stage_verify(catalog, state, report, args)
        stage_doctor(catalog, report, args)

        # 5) GPU smoke tests
        run_gpu_smoke_tests(report, state, args)

        report["ok"] = overall_ok(report, args)
        report["duration_s"] = round(time.time() - started, 1)
        report["finished_at"] = now_iso()
        state["last_run"] = {
            "at": now_iso(), "ok": report["ok"], "duration_s": report["duration_s"],
            "missing_usable": report.get("scan", {}).get("missing_usable"),
            "flag_failures": report.get("scan", {}).get("flag_failures"),
        }
        save_state(state)
        path = write_report(report)
        print_summary(report, path)
        return 0 if report["ok"] else 1
    except SystemExit as exc:
        log.error("aborted: %s", exc)
        return int(exc.code or 2) if isinstance(exc.code, int) else 2
    except Exception as exc:  # noqa: BLE001
        log.exception("unexpected failure: %s", exc)
        return 2
    finally:
        if not args.no_lock:
            lock.release()


if __name__ == "__main__":
    sys.exit(main())
