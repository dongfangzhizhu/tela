"""06 - job bookkeeping: list, watch, download, delete (the remaining video routes).

    python examples/06_jobs.py                       # GET /v1/videos
    python examples/06_jobs.py --watch               # poll everything still running
    python examples/06_jobs.py --download vid_...    # GET /v1/videos/<id>/content
    python examples/06_jobs.py --delete vid_...      # DELETE /v1/videos/<id>
    python examples/06_jobs.py --purge               # delete every finished job
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from tela_client import TelaClient, TelaError  # noqa: E402


def show(job: dict) -> str:
    pct = float(job.get("progress") or 0.0) * 100.0
    error = (job.get("error") or {}).get("message")
    tail = f"  error={error}" if error else ""
    return (f"{job.get('id'):26s} {job.get('status'):12s} {pct:5.1f}%  "
            f"{job.get('size'):9s} {job.get('frames')}f  {float(job.get('elapsed_s') or 0):6.1f}s{tail}")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--server", default=None)
    parser.add_argument("--watch", action="store_true", help="keep polling until nothing is active")
    parser.add_argument("--interval", type=float, default=2.0)
    parser.add_argument("--download", metavar="ID", default=None)
    parser.add_argument("-o", "--out", default=None)
    parser.add_argument("--delete", metavar="ID", default=None)
    parser.add_argument("--purge", action="store_true", help="delete completed and failed jobs")
    args = parser.parse_args()

    tela = TelaClient(args.server)

    if args.delete:
        print(f"deleted {args.delete}" if tela.delete_video(args.delete) else f"no such job {args.delete}")
        return 0

    if args.download:
        out = Path(args.out or f"output/{args.download}.mp4")
        try:
            path = tela.save_video(args.download, out)
        except TelaError as error:
            print(f"download failed: {error}", file=sys.stderr)
            return 1
        print(f"saved {path}  ({path.stat().st_size / 1024:.0f} KB)")
        return 0

    jobs = tela.list_videos()
    if not jobs:
        print("no jobs")
        return 0

    for job in jobs:
        print(show(job))

    if args.purge:
        removed = 0
        for job in jobs:
            if job.get("status") in ("completed", "failed") and tela.delete_video(job["id"]):
                removed += 1
        print(f"purged {removed} job(s)")
        return 0

    if args.watch:
        while True:
            jobs = tela.list_videos()
            active = [j for j in jobs if j.get("status") in ("queued", "in_progress")]
            print(f"--- {time.strftime('%H:%M:%S')} active={len(active)}/{len(jobs)}")
            for job in jobs:
                print(show(job))
            if not active:
                return 0
            time.sleep(args.interval)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
