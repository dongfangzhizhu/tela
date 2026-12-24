#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Download missing Tela Studio model weights into the configured models directory.

The catalog is read live from the unified workbench (`GET /api/status`), so the download
list always matches what Tela Studio currently reports as missing.

Examples:
  python tools/download_studio_models.py --list
  python tools/download_studio_models.py taeh3_preview_int8 lora_reframe_h3_v1
  python tools/download_studio_models.py --set p0
  python tools/download_studio_models.py --set p1 --source hf-mirror
  python tools/download_studio_models.py --all --dry-run

Notes:
  * ModelScope is preferred when the catalog has an ms_repo; otherwise hf-mirror is used.
  * Files are downloaded to ``<models_dir>/<category>/<catalog filename>`` and resume
    from ``*.part`` files, so an interrupted download can simply be re-run.
  * NVFP4 models only run on NVIDIA Blackwell (RTX 50 series); they are NOT included
    in ``--set all`` unless you pass ``--include-nvfp4``.
"""

from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path

import requests

DEFAULT_BASE = os.environ.get("WORKBENCH_URL", "http://127.0.0.1:8080")
DEFAULT_STATUS_JSON = Path(__file__).resolve().parent.parent / ".workbuddy" / "tmp" / "studio_status.json"
CHUNK = 1024 * 1024

# Priority sets mirror docs/TELA_STUDIO_MISSING_MODELS.md
P0 = {
    "taeh3_preview_int8",
    "lora_reframe_h3_v1",
    "lora_lightx2v_fl2va_8step",
    "lora_pika_fl2va_6step",
    "lora_anyflow2_ref2va_4step",
    "lora_anyflow2_t2va_4step",
    "latent_upscaler_3d_conv",
    "latent_upscaler_lms_v01",
    "video_vae_fp16",
}
P1 = {
    "relayvsr_x4_dit",
    "relayvsr_x4_vae",
    "seedvr2_3b_dit",
    "latent_upscaler_taomate_refvsr",
    "lora_taomate_refvsr_adapter",
    "controlnet_union_v2_int8",
    "adapter_pih3_4step_dwd",
    "dit_viggle_remake_swap_int4",
    "dit_viggle_remake_edit_int4",
    "dit_viggle_remake_swap_int8",
    "dit_viggle_remake_edit_int8",
}
P2 = {
    "qwen3vl_int4",
    "dit_ref2va_int4",
    "dit_fl2va_int4",
    "dit_image_int4",
    "dit_fasth3_omni_int8",
    "seedvr2_7b_sharp_dit",
}
NVFP4 = {
    "qwen3vl_nvfp4_awq",
    "dit_ref2va_nvfp4",
    "dit_fl2va_nvfp4",
    "dit_image_nvfp4",
    "dit_viggle_remake_swap_nvfp4",
    "dit_viggle_remake_edit_nvfp4",
}
SETS = {"p0": P0, "p1": P1, "p2": P2, "nvfp4": NVFP4, "all": P0 | P1 | P2}


def load_status(base: str, status_json: str | None) -> dict:
    if status_json:
        import json

        return json.loads(Path(status_json).read_text(encoding="utf-8"))
    try:
        resp = requests.get(base.rstrip("/") + "/api/status", timeout=30)
        resp.raise_for_status()
        return resp.json()
    except Exception as exc:  # noqa: BLE001
        if DEFAULT_STATUS_JSON.is_file():
            import json

            print(f"[warn] {base}/api/status unavailable ({exc}); using snapshot {DEFAULT_STATUS_JSON}")
            return json.loads(DEFAULT_STATUS_JSON.read_text(encoding="utf-8"))
        raise SystemExit(
            f"cannot read Studio status from {base}/api/status: {exc}\n"
            "Start the workbench first, or pass --status-json <saved status.json>."
        ) from exc


def resolve_url(item: dict, source: str) -> tuple[str, str]:
    """Return (url, source_label) for a catalog entry."""
    ms_repo, ms_path = item.get("ms_repo"), item.get("ms_path")
    hf_repo, hf_path = item.get("hf_repo"), item.get("hf_path")
    if source in ("auto", "modelscope") and ms_repo and ms_path:
        return f"https://modelscope.cn/models/{ms_repo}/resolve/master/{ms_path}", "modelscope"
    if hf_repo and hf_path:
        return f"https://hf-mirror.com/{hf_repo}/resolve/main/{hf_path}", "hf-mirror"
    if ms_repo and ms_path:
        return f"https://modelscope.cn/models/{ms_repo}/resolve/master/{ms_path}", "modelscope"
    raise ValueError("catalog entry has neither ms_repo nor hf_repo")


def human(n: float) -> str:
    for unit in ("B", "KB", "MB", "GB"):
        if n < 1024 or unit == "GB":
            return f"{n:.1f} {unit}" if unit != "B" else f"{int(n)} B"
        n /= 1024.0
    return f"{n:.1f} GB"


def download(url: str, target: Path, expected_bytes: int | None = None, retries: int = 3) -> bool:
    target.parent.mkdir(parents=True, exist_ok=True)
    part = target.with_name(target.name + ".part")
    last_err = None
    for attempt in range(1, retries + 1):
        try:
            offset = part.stat().st_size if part.is_file() else 0
            headers = {"User-Agent": "Mozilla/5.0"}
            if offset:
                headers["Range"] = f"bytes={offset}-"
            with requests.get(url, headers=headers, stream=True, timeout=(20, 120), allow_redirects=True) as resp:
                if resp.status_code == 416 and part.is_file():
                    # already complete according to server
                    break
                resp.raise_for_status()
                if offset and resp.status_code == 200:
                    offset = 0  # server ignored Range: restart cleanly
                    part.write_bytes(b"")
                total = None
                cr = resp.headers.get("content-range")
                if cr and "/" in cr:
                    total = int(cr.rsplit("/", 1)[1])
                elif resp.headers.get("content-length"):
                    total = offset + int(resp.headers["content-length"])
                mode = "ab" if offset else "wb"
                done = offset
                started = time.time()
                last_print = 0.0
                with open(part, mode) as fh:
                    for chunk in resp.iter_content(chunk_size=CHUNK):
                        if not chunk:
                            continue
                        fh.write(chunk)
                        done += len(chunk)
                        now = time.time()
                        if now - last_print >= 2.0 or (total and done >= total):
                            last_print = now
                            pct = f"{done * 100 / total:5.1f}%" if total else "  ?  "
                            speed = (done - offset) / max(now - started, 0.001)
                            print(f"    {pct} {human(done)}" + (f" / {human(total)}" if total else "") + f"  {human(speed)}/s", flush=True)
            if expected_bytes and part.is_file() and part.stat().st_size < expected_bytes * 0.9:
                raise IOError(f"size too small: {part.stat().st_size} bytes")
            os.replace(part, target)
            return True
        except Exception as exc:  # noqa: BLE001
            last_err = exc
            print(f"    [retry {attempt}/{retries}] {exc}", flush=True)
            time.sleep(2 * attempt)
    print(f"    [FAILED] {last_err}")
    return False


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Download missing Tela Studio models")
    parser.add_argument("ids", nargs="*", help="catalog ids to download")
    parser.add_argument("--list", action="store_true", help="list missing models and exit")
    parser.add_argument("--set", dest="sets", action="append", choices=sorted(SETS), help="download a priority set")
    parser.add_argument("--all", action="store_true", help="download all missing models except NVFP4")
    parser.add_argument("--include-nvfp4", action="store_true", help="allow NVFP4 models in --all")
    parser.add_argument("--source", choices=["auto", "modelscope", "hf-mirror"], default="auto")
    parser.add_argument("--models-dir", help="override target models directory")
    parser.add_argument("--base", default=DEFAULT_BASE)
    parser.add_argument("--status-json", help="use a saved /api/status JSON instead of querying the backend")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)

    status = load_status(args.base, args.status_json)
    catalog = status.get("models", {}).get("catalog", [])
    models_dir = Path(args.models_dir or status.get("config", {}).get("models_dir") or r"C:\AI_Models\minimaxnative\models")
    by_id = {item["id"]: item for item in catalog}
    missing = [item for item in catalog if not item.get("installed")]

    if args.list or not (args.ids or args.sets or args.all):
        print(f"models_dir : {models_dir}")
        print(f"installed  : {len(catalog) - len(missing)}/{len(catalog)}   missing: {len(missing)}")
        for item in missing:
            tags = []
            for name, members in (("P0", P0), ("P1", P1), ("P2", P2), ("NVFP4", NVFP4)):
                if item["id"] in members:
                    tags.append(name)
            size = f"{float(item.get('size_gb') or 0):5.2f} GB"
            print(f"  {item['id']:32} {size}  [{'/'.join(tags) or '-':5}]  {item.get('name', '')}")
        if args.list:
            return 0

    wanted: list[str] = []
    for mid in args.ids:
        if mid not in by_id:
            print(f"[warn] unknown id: {mid}")
        elif by_id[mid].get("installed"):
            print(f"[skip] already installed: {mid}")
        else:
            wanted.append(mid)
    for set_name in args.sets or []:
        wanted.extend(sorted(SETS[set_name]))
    if args.all:
        for item in missing:
            if item["id"] in NVFP4 and not args.include_nvfp4:
                continue
            wanted.append(item["id"])
    # de-dup, keep order, skip installed
    seen: set[str] = set()
    targets: list[dict] = []
    for mid in wanted:
        if mid in seen or mid not in by_id:
            continue
        seen.add(mid)
        item = by_id[mid]
        if item.get("installed"):
            continue
        targets.append(item)

    if not targets:
        print("nothing to download")
        return 0

    ok = fail = 0
    for idx, item in enumerate(targets, 1):
        try:
            url, label = resolve_url(item, args.source)
        except Exception as exc:  # noqa: BLE001
            print(f"[{idx}/{len(targets)}] {item['id']}: no URL ({exc})")
            fail += 1
            continue
        target = models_dir / item["category"] / item["filename"]
        size_gb = float(item.get("size_gb") or 0)
        if target.is_file():
            print(f"[{idx}/{len(targets)}] {item['id']}: exists, skip ({target})")
            continue
        print(f"[{idx}/{len(targets)}] {item['id']}  {size_gb:.2f} GB  via {label}")
        print(f"    {url}")
        print(f"    -> {target}")
        if args.dry_run:
            continue
        if download(url, target, expected_bytes=int(size_gb * 1024 ** 3) if size_gb > 0.05 else None):
            ok += 1
        else:
            fail += 1
    if not args.dry_run:
        print(f"done: {ok} downloaded, {fail} failed")
    return 1 if fail else 0


if __name__ == "__main__":
    sys.exit(main())
