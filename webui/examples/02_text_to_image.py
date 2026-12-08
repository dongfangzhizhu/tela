"""02 - text to image (POST /v1/images/generations).

    python examples/02_text_to_image.py "a red fox in soft winter light"
    python examples/02_text_to_image.py "..." --size 1024x1024 --steps 8 --seed 42
    python examples/02_text_to_image.py "..." --model minimax_h3_image_pruned_w4a8.safetensors --lora none

`--lora none` drops the preset's 6-step acceleration LoRA, which is what the
image checkpoint wants (`--sampler euler --cfg 1.0`); the default preset is the
Ref2VA video model with the LoRA folded in.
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
    parser.add_argument("-o", "--out", default="output/t2i.png")
    parser.add_argument("--server", default=None)
    parser.add_argument("--model", default=None, help="checkpoint id from /v1/models")
    parser.add_argument("--size", default="1024x1024", help='"1024x1024" or "0.92mp"')
    parser.add_argument("--steps", type=int, default=8)
    parser.add_argument("--seed", type=int, default=42, help="-1 for random")
    parser.add_argument("--cfg", type=float, default=None)
    parser.add_argument("--sampler", default=None, choices=["lcm", "euler", "piflow"])
    parser.add_argument("--negative", default=None)
    parser.add_argument("--lora", default=None, help='e.g. "none"')
    parser.add_argument("--format", default="png", choices=["png", "jpeg", "webp"])
    args = parser.parse_args()

    tela = TelaClient(args.server)
    params: dict = {"size": args.size, "steps": args.steps, "seed": args.seed,
                    "output_format": args.format}
    if args.model:
        params["model"] = args.model
    if args.cfg is not None:
        params["cfg"] = args.cfg
    if args.sampler:
        params["sampler"] = args.sampler
    if args.negative:
        params["negative_prompt"] = args.negative
    if args.lora:
        params["options"] = [f"lora={args.lora}"]

    print(f"POST /v1/images/generations  size={args.size} steps={args.steps} seed={args.seed}")
    started = time.monotonic()
    try:
        result = tela.generate_image(args.prompt, **params)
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
