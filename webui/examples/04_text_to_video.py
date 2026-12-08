"""04 - text to video (POST /v1/videos, async job + polling).

    python examples/04_text_to_video.py "a fox turns its head, snow falling" --seconds 1.5
    python examples/04_text_to_video.py "..." --frames 33 --audio generate
    python examples/04_text_to_video.py "..." --no-wait     # just queue it, print the job id

The endpoint returns 202 with a job record; the render happens on the server's
worker thread, so progress is polled from GET /v1/videos/<id>.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from tela_client import TelaClient, TelaError  # noqa: E402


def progress_line(job: dict) -> str:
    pct = float(job.get("progress") or 0.0) * 100.0
    return (f"  {job.get('status'):12s} {pct:5.1f}%  {job.get('size'):9s} "
            f"{job.get('frames')}f  {float(job.get('elapsed_s') or 0):6.1f}s")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("prompt")
    parser.add_argument("-o", "--out", default="output/t2v.mp4")
    parser.add_argument("--server", default=None)
    parser.add_argument("--frames", type=int, default=None, help="frame count, >= 5 (24 fps)")
    parser.add_argument("--seconds", type=float, default=None, help="alternative to --frames")
    parser.add_argument("--size", default="512x512")
    parser.add_argument("--steps", type=int, default=8)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--audio", default=None, choices=["forced", "generate", "none"])
    parser.add_argument("--negative", default=None)
    parser.add_argument("--lora", default=None)
    parser.add_argument("--crf", type=int, default=None)
    parser.add_argument("--no-wait", action="store_true", help="queue and exit without polling")
    parser.add_argument("--timeout", type=float, default=3600)
    args = parser.parse_args()

    tela = TelaClient(args.server)
    params: dict = {"size": args.size, "steps": args.steps, "seed": args.seed}
    if args.frames is not None:
        params["frames"] = args.frames
    elif args.seconds is not None:
        params["seconds"] = args.seconds
    else:
        params["seconds"] = 1.0
    if args.audio:
        params["audio"] = args.audio
    if args.negative:
        params["negative_prompt"] = args.negative
    if args.lora:
        params["options"] = [f"lora={args.lora}"]
    if args.crf is not None:
        params["crf"] = args.crf

    try:
        job = tela.create_video(args.prompt, **params)
    except TelaError as error:
        print(f"queue failed: {error}", file=sys.stderr)
        return 1

    print(f"POST /v1/videos -> {job.get('id')}  status={job.get('status')}  "
          f"size={job.get('size')}  frames={job.get('frames')}  seconds={job.get('seconds')}")
    if args.no_wait:
        print("queued; poll it with examples/06_jobs.py --watch", job.get("id"))
        return 0

    started = time.monotonic()
    seen = {"status": None, "pct": -1}

    def on_progress(job: dict) -> None:
        pct = int(float(job.get("progress") or 0.0) * 100)
        if job.get("status") != seen["status"] or pct != seen["pct"]:
            seen["status"], seen["pct"] = job.get("status"), pct
            print(progress_line(job), flush=True)

    try:
        job = tela.wait_video(job["id"], timeout=args.timeout, on_progress=on_progress)
    except TimeoutError as error:
        print(f"timeout: {error}", file=sys.stderr)
        return 1

    if job.get("status") != "completed":
        print(f"render failed: {(job.get('error') or {}).get('message')}", file=sys.stderr)
        return 1

    path = tela.save_video(job["id"], args.out)
    tela_meta = job.get("tela") or {}
    print(f"saved    {path}  ({path.stat().st_size / 1024:.0f} KB)")
    print(f"video    {job.get('width')}x{job.get('height')}  {job.get('frames')} frames  "
          f"{job.get('seconds')} s")
    print(f"timing   wall={tela_meta.get('wall_ms')} ms  encode={tela_meta.get('encode_ms')} ms  "
          f"dit={tela_meta.get('dit_ms')} ms  decode={tela_meta.get('decode_ms')} ms")
    print(f"client   {time.monotonic() - started:.1f} s total")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
