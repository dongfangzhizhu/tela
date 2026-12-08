"""03 - image edit / image-to-image (POST /v1/images/edits, multipart).

    python examples/03_image_edit.py --image output/smoke.png "make it a watercolor painting"
    python examples/03_image_edit.py --image in.png --mask mask.png "replace the sky with aurora"

The reference image is uploaded as multipart/form-data; `--mask` (white = edit
area) is optional and only meaningful for inpainting-style edits.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from tela_client import TelaClient, TelaError  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("prompt")
    parser.add_argument("--image", required=True, help="source image path")
    parser.add_argument("--mask", default=None, help="optional mask path")
    parser.add_argument("-o", "--out", default="output/edit.png")
    parser.add_argument("--server", default=None)
    parser.add_argument("--size", default=None, help="omit to keep the reference geometry")
    parser.add_argument("--steps", type=int, default=8)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--lora", default=None)
    args = parser.parse_args()

    if not Path(args.image).is_file():
        print(f"no such image: {args.image}", file=sys.stderr)
        return 1

    tela = TelaClient(args.server)
    params: dict = {"steps": args.steps, "seed": args.seed, "output_format": "png"}
    if args.size:
        params["size"] = args.size
    if args.lora:
        params["options"] = [f"lora={args.lora}"]

    print(f"POST /v1/images/edits  image={args.image} mask={args.mask or '-'}")
    started = time.monotonic()
    try:
        result = tela.edit_image(args.prompt, args.image, mask=args.mask, **params)
    except TelaError as error:
        print(f"failed: {error}", file=sys.stderr)
        return 1

    path = result.save(args.out)
    print(f"saved    {path}  ({len(result.data) / 1024:.0f} KB)")
    print(f"image    {result.width}x{result.height}  seed={result.seed}")
    print(f"timing   wall={result.wall_ms} ms  encode={result.meta.get('encode_ms')} ms  "
          f"dit={result.meta.get('dit_ms')} ms  decode={result.meta.get('decode_ms')} ms")
    print(f"client   {time.monotonic() - started:.1f} s round-trip")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
