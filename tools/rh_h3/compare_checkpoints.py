"""Compare non-W4A4 tensors between two tela H3 checkpoints (reference int4 vs converted).

Usage: python compare_checkpoints.py <reference.safetensors> <candidate.safetensors>
"""
from __future__ import annotations

import sys

import torch
from safetensors import safe_open

QUANT_SUFFIXES = (".q_weight", ".w_scale", ".smooth_scale", ".lora_up", ".lora_down")


def main() -> int:
    ref_path, cand_path = sys.argv[1], sys.argv[2]
    ref = safe_open(ref_path, framework="pt", device="cpu")
    cand = safe_open(cand_path, framework="pt", device="cpu")
    ref_keys = {k for k in ref.keys() if not k.endswith(QUANT_SUFFIXES)}
    cand_keys = {k for k in cand.keys() if not k.endswith(QUANT_SUFFIXES)}
    only_ref = sorted(ref_keys - cand_keys)
    only_cand = sorted(cand_keys - ref_keys)
    print(f"non-quant tensors: ref={len(ref_keys)} cand={len(cand_keys)} only_ref={len(only_ref)} only_cand={len(only_cand)}")
    for k in only_ref[:10]:
        print("  only_ref:", k)
    for k in only_cand[:10]:
        print("  only_cand:", k)

    rows = []
    for key in sorted(ref_keys & cand_keys):
        a = ref.get_tensor(key)
        b = cand.get_tensor(key)
        if a.shape != b.shape:
            rows.append((float("-inf"), key, f"shape {tuple(a.shape)} vs {tuple(b.shape)}"))
            continue
        af = a.float().reshape(-1)
        bf = b.float().reshape(-1)
        denom = af.norm() * bf.norm()
        cos = float((af @ bf) / denom) if denom > 0 else float("nan")
        max_abs = float((af - bf).abs().max()) if af.numel() else 0.0
        rows.append((cos, key, f"max_abs={max_abs:.5g} ref_norm={float(af.norm()):.5g} cand_norm={float(bf.norm()):.5g}"))
    rows.sort(key=lambda r: r[0])
    print("\nworst 40 by cosine:")
    for cos, key, note in rows[:40]:
        print(f"  cos={cos: .6f}  {key}  {note}")
    if rows:
        import statistics

        finite = [r[0] for r in rows if r[0] == r[0]]
        print(f"\ncos summary: min={min(finite):.6f} p05={sorted(finite)[max(0, len(finite) // 20)]:.6f} "
              f"median={statistics.median(finite):.6f} max={max(finite):.6f} over {len(finite)} tensors")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
