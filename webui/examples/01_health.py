"""01 - service probe: /health, /v1/models, optional /free.

    python examples/01_health.py
    python examples/01_health.py --free          # also drop cached VRAM
    TELA_SERVER=http://127.0.0.1:8766 python examples/01_health.py
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from tela_client import TelaClient  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--server", default=None, help="base URL (default $TELA_SERVER or 127.0.0.1:8765)")
    parser.add_argument("--free", action="store_true", help="call POST /free to release VRAM")
    args = parser.parse_args()

    tela = TelaClient(args.server)
    health = tela.health()

    print(f"server     {tela.base_url}")
    print(f"version    {health.get('version')}  abi={health.get('abi_version')}")
    print(f"gpu        {health.get('gpu')}")
    free_mb, total_mb = health.get("vram_free_mb") or 0, health.get("vram_total_mb") or 0
    print(f"vram       {free_mb} MB free / {total_mb} MB total")
    print(f"renders    {health.get('renders')}  queued={health.get('jobs_queued')} "
          f"running={health.get('jobs_in_progress')}")
    print(f"codecs     preload={health.get('preload_codecs')}")
    print("models:")
    for model in tela.models():
        size = model.get("bytes") or 0
        print(f"  - {model.get('id'):52s} {model.get('format'):6s} {size / 1e9:6.2f} GB")

    if args.free:
        print("free:", tela.free())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
