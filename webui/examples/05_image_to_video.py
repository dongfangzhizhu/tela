"""05 - image to video (POST /v1/videos with a reference frame).

    python examples/05_image_to_video.py --image output/smoke.png "the fox turns its head, snow falling"
    python examples/05_image_to_video.py --image a.png --last-frame b.png "morph between the two"

`--image` becomes the first frame (multipart field `input_reference`), `--last-frame`
the final one (field `ref`). Both must be the same size as `--size` unless the
server can resample them; pass `--size auto` to keep the reference geometry.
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
    parser.add_argument("--image", required=True, help="first frame (or the only reference)")
    parser.add_argument("--last-frame", default=None, help="optional final frame")
    parser.add_argument("-o", "--out", default="output/i2v.mp4")
    parser.add_argument("--server", default=None)
    parser.add_argument("--frames", type=int, default=None)
    parser.add_argument("--seconds", type=float, default=None)
    parser.add_argument("--size", default="512x512")
    parser.add_argument("--steps", type=int, default=8)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--audio", default=None, choices=["forced", "generate", "none"])
    parser.add_argument("--lora", default=None)
    parser.add_argument("--no-wait", action="store_true")
    parser.add_argument("--timeout", type=float, default=3600)
    args = parser.parse_args()

    for path in filter(None, [args.image, args.last_frame]):
        if not Path(path).is_file():
            print(f"no such image: {path}", file=sys.stderr)
            return 1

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
    if args.lora:
        params["options"] = [f"lora={args.lora}"]

    try:
        job = tela.create_video(args.prompt, image=args.image, last_frame=args.last_frame, **params)
    except TelaError as error:
        print(f"queue failed: {error}", file=sys.stderr)
        return 1

    print(f"POST /v1/videos (multipart) -> {job.get('id')}  status={job.get('status')}  "
          f"size={job.get('size')}  frames={job.get('frames')}")
    if args.no_wait:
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
    print(f"saved    {path}  ({path.stat().st_size / 1024:.0f} KB)")
    print(f"client   {time.monotonic() - started:.1f} s total")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
