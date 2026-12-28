#!/usr/bin/env python3
"""Benchmark tela's RH-H3-Infinite paths on one GPU (default: 1-Pass 4-NFE and two-pass 2+2 / 3+3 / 4+4).

Runs are sequential (each render holds the full DiT in VRAM). Every run writes its raw log and
emits a JSON summary + markdown table with load / DiT / VAE / upscale / total / peak VRAM.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path

KNOTS = {
    "4step": (1000, 500, 150, 50, 0),
    "6step": (1000, 750, 500, 250, 100, 40, 0),
    "8step": (1000, 850, 700, 500, 350, 200, 100, 40, 0),
}

TIERS = {
    # name: (knots_key, stage steps string, stage1 size, upscaler target)
    "1pass-4nfe": ("4step", None, "768x1344", None),
    "2+2": ("4step", "2+2", "512x896", "768x1344"),
    "3+3": ("6step", "3+3", "512x896", "768x1344"),
    "4+4": ("8step", "4+4", "512x896", "768x1344"),
}

DEFAULT_PROMPT = (
    "A cinematic medium shot of a young woman with dark hair sitting at a small cafe table by a window, "
    "gently lifting a ceramic cup and taking a sip, then looking out at a rainy street; warm interior light, "
    "soft reflections on the glass, natural handheld camera with a slow push-in, ambient cafe chatter and "
    "light rain on the window."
)


def shifted_knots(knots: tuple[int, ...], shift: float = 12.0) -> str:
    # RH KNOTS include the trailing 0; shifted_sigmas maps the non-zero knots then appends 0.
    vals = [shift * (k / 1000.0) / (1.0 + (shift - 1.0) * (k / 1000.0)) for k in knots[:-1]]
    vals.append(0.0)
    return ",".join(f"{v:.9g}" for v in vals)


def parse_metrics(text: str) -> dict:
    out: dict = {}
    m = re.search(r"w4a4 self-contained \([^)]*loaded in ([0-9.]+) s", text)
    if m:
        out["load_s"] = float(m.group(1))
    m = re.search(r"latent_upscaler src=(\S+) dst=(\S+) t=(\d+) ms=([0-9.]+)", text)
    if m:
        out["upscale_src"] = m.group(1)
        out["upscale_dst"] = m.group(2)
        out["upscale_ms"] = float(m.group(4))
    m = re.search(r"stages .*?upscale_ms=([0-9.]+)", text)
    if m:
        out["upscale_ms_plan"] = float(m.group(1))
    m = re.search(r"stages .*?sample_ms=([0-9.]+) decode_ms=([0-9.]+)", text)
    if m:
        out["sample_ms"] = float(m.group(1))
        out["decode_ms"] = float(m.group(2))
    m = re.search(
        r"\[tela:perf\].*?dit=([0-9.]+)s vae=([0-9.]+)s total=([0-9.]+)s peak_vram=([0-9.]+)GiB", text
    )
    if m:
        out["dit_s"] = float(m.group(1))
        out["vae_s"] = float(m.group(2))
        out["total_s"] = float(m.group(3))
        out["peak_vram_gib"] = float(m.group(4))
    m = re.search(r"(\d+) frames? .*?([0-9.]+) s per output second", text)
    if m:
        out["s_per_output_s"] = float(m.group(2))
    return out


def build_command(args, tier: str, out_dir: Path) -> list[str]:
    knots_key, split, stage1_size, target = TIERS[tier]
    cmd = [
        str(args.tela),
        "render",
        "--checkpoint",
        str(args.checkpoint),
        "--quant",
        "dit=w4a8",
        "--quant",
        "text=int4",
        "--quant",
        "vae-video-dec=int8",
        "--lora",
        "none",
        "--sampler",
        "lcm",
        "--shift",
        "12/3",
        "--knots",
        shifted_knots(KNOTS[knots_key]),
        "--size",
        stage1_size,
        "--frames",
        str(args.frames),
        "--seed",
        str(args.seed),
        "--audio",
        "generate",
        "--vram-budget",
        "24gb",
    ]
    if split is not None:
        spec = f"{args.upscaler}:{split}:size={target}"
        if args.upscaler_path:
            spec = f"{args.upscaler_path}:{split}:size={target}"
        cmd += ["--latent-upscaler", spec]
    cmd += ["--prompt", args.prompt, "-o", str(out_dir / f"perf_{tier}.mp4")]
    return cmd


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--tela", default=r"D:/AI/convert/RH-H3-Infinite/converted/tela.exe")
    ap.add_argument(
        "--checkpoint",
        default=r"D:/AI/convert/RH-H3-Infinite/converted/rh_h3_infinite_exp4c_g080_tela_w4a4_native.safetensors",
    )
    ap.add_argument("--upscaler", default="minimax_h3_latent_upscaler_2d_conv_v1_fp16.safetensors")
    ap.add_argument("--upscaler-path", default="")
    ap.add_argument("--models", default=r"C:/AI_Models/minimaxnative/models")
    ap.add_argument("--out-dir", default=r"D:/AI/convert/RH-H3-Infinite/converted/_perf")
    ap.add_argument("--frames", type=int, default=73)
    ap.add_argument("--seed", type=int, default=1000)
    ap.add_argument("--prompt", default=DEFAULT_PROMPT)
    ap.add_argument("--cases", default="1pass-4nfe,2+2,3+3,4+4")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ)
    env["TELA_MODELS"] = args.models

    results: dict[str, dict] = {}
    for tier in [c.strip() for c in args.cases.split(",") if c.strip()]:
        if tier not in TIERS:
            raise SystemExit(f"unknown case {tier!r}; expected one of {list(TIERS)}")
        cmd = build_command(args, tier, out_dir)
        if args.dry_run:
            print(" ".join(cmd))
            continue
        log_path = out_dir / f"perf_{tier}.log"
        print(f"[bench] {tier}: running ({' '.join(cmd[:4])} ...)", flush=True)
        t0 = time.time()
        with open(log_path, "w", encoding="utf-8") as log:
            proc = subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT, env=env)
        text = log_path.read_text(encoding="utf-8", errors="replace")
        metrics = parse_metrics(text)
        metrics["wall_s"] = round(time.time() - t0, 2)
        metrics["exit_code"] = proc.returncode
        results[tier] = metrics
        print(f"[bench] {tier}: exit={proc.returncode} {metrics}", flush=True)

    if args.dry_run:
        return 0
    (out_dir / "summary.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    cols = ["load_s", "sample_ms", "upscale_ms", "decode_ms", "dit_s", "vae_s", "total_s", "peak_vram_gib", "wall_s"]
    print("\n| case | " + " | ".join(cols) + " |")
    print("|---" * (len(cols) + 1) + "|")
    for tier, m in results.items():
        print(f"| {tier} | " + " | ".join(str(m.get(c, "")) for c in cols) + " |")
    return 0 if all(m.get("exit_code") == 0 for m in results.values()) else 1


if __name__ == "__main__":
    sys.exit(main())
