"""Encode/decode helpers for tela's self-contained INT4 (tela_w4a4_v1) linear format.

Layout (matches tela native/src/kernels/linear/calibrate_int4.cu + int4_common.cuh):
  * ``q_weight``   U8  [rows, cols/2]  two's-complement int4 in [-8, 7], low nibble = even col
  * ``w_scale``    F16 [rows, cols/group]  per-row per-group (group=256) fp16 scale
  * ``smooth_scale`` BF16 [cols]
  * ``lora_up``    BF16 [rows, rank], ``lora_down`` BF16 [rank, cols] (already folded by /smooth)

Semantics: stored codes q approximate
    c = H256(W * smooth) * 0.0625,     q = clamp(rint(c / w_scale), -8, 7)
where H256 is the normalized Sylvester Walsh-Hadamard transform matching tela's
``walsh_hadamard<256>`` (8-point local butterfly + shfl_xor masks 1..16, norm 1/16).
Runtime reconstructs W_eff = H256(q * w_scale) * 0.0625 / smooth + lora_up @ lora_down.
"""

from __future__ import annotations

import numpy as np

try:  # torch is optional (GPU fast path); numpy path is the reference
    import torch
except Exception:  # pragma: no cover
    torch = None


# --------------------------------------------------------------------------- numpy

def fwht256_np(a: np.ndarray) -> np.ndarray:
    """Unnormalized Sylvester FWHT along the last axis (must be 256)."""
    v = a.reshape(-1, 256).copy()
    h = 1
    while h < 256:
        v = v.reshape(-1, 256 // (2 * h), 2, h)
        x = v[:, :, 0, :].copy()
        y = v[:, :, 1, :]
        v[:, :, 0, :] = x + y
        v[:, :, 1, :] = x - y
        v = v.reshape(-1, 256)
        h *= 2
    return v.reshape(a.shape)


def quantize_tela_int4_np(W: np.ndarray, smooth: np.ndarray | None = None, group: int = 256,
                          clip_ratio: float = 1.0):
    """Reference numpy encoder (no residual LoRA). Returns (q_weight, w_scale, smooth)."""
    W = np.ascontiguousarray(W, dtype=np.float32)
    rows, cols = W.shape
    assert cols % 256 == 0 and group == 256
    sm = np.ones(cols, dtype=np.float32) if smooth is None else smooth.astype(np.float32)
    sm_bf = _bf16_round(sm)
    Ws = W * sm_bf[None, :]
    g = cols // 256
    c = fwht256_np(Ws.reshape(rows, g, 256)) * np.float32(0.0625)
    pmax = c.max(axis=-1)
    nmax = (-c).max(axis=-1)
    s = np.maximum(pmax * (1.0 / 7.0), nmax * (1.0 / 8.0)) * np.float32(clip_ratio)
    s = np.clip(s, 1e-7, 65504.0).astype(np.float16).astype(np.float32)
    qf = np.clip(np.rint(c / s[:, :, None]), -8.0, 7.0).astype(np.int8)
    nib = (qf.astype(np.uint8) & 0xF).reshape(rows, cols)
    q_weight = (nib[:, 0::2] | (nib[:, 1::2] << 4)).astype(np.uint8)
    return q_weight, s, sm_bf


def dequant_tela_int4_np(q_weight: np.ndarray, w_scale: np.ndarray, smooth: np.ndarray | None,
                         lora_up: np.ndarray | None = None, lora_down: np.ndarray | None = None,
                         group: int = 256) -> np.ndarray:
    rows, cols_half = q_weight.shape
    cols = cols_half * 2
    nib = np.empty((rows, cols), dtype=np.uint8)
    nib[:, 0::2] = q_weight & 0xF
    nib[:, 1::2] = q_weight >> 4
    qs = nib.astype(np.int16)
    qs = np.where(qs >= 8, qs - 16, qs).astype(np.float32)
    c = (qs.reshape(rows, cols // group, group) * w_scale[:, :, None].astype(np.float32)).reshape(rows, cols)
    w = fwht256_np(c) * np.float32(0.0625)
    if smooth is not None:
        w = w / smooth.astype(np.float32)[None, :]
    if lora_up is not None and lora_down is not None:
        w = w + lora_up.astype(np.float32) @ lora_down.astype(np.float32)
    return w


def bf16_from_f32(x) -> np.ndarray:
    """Round float32 array to bfloat16 (RNE) and return raw uint16 bits."""
    u = np.ascontiguousarray(x, dtype=np.float32).view(np.uint32)
    r = ((u + np.uint32(0x7FFF) + ((u >> np.uint32(16)) & np.uint32(1))) >> np.uint32(16))
    return r.astype(np.uint16)


def _bf16_round(x: np.ndarray) -> np.ndarray:
    return (bf16_from_f32(x).astype(np.uint32) << 16).view(np.float32)


# --------------------------------------------------------------------------- torch

if torch is not None:
    @torch.no_grad()
    def fwht256_t(a: "torch.Tensor") -> "torch.Tensor":
        orig = a.shape
        v = a.reshape(-1, 256)
        h = 1
        while h < 256:
            v = v.reshape(-1, 256 // (2 * h), 2, h)
            x = v[:, :, 0, :]
            y = v[:, :, 1, :]
            v = torch.stack((x + y, x - y), dim=2).reshape(-1, 256)
            h *= 2
        return v.reshape(orig)

    @torch.no_grad()
    def quantize_tela_int4(W: "torch.Tensor", smooth: "torch.Tensor | None" = None, group: int = 256,
                           clip_ratio: float = 1.0, rank: int = 0, svd_niter: int = 4):
        """Encode float32 [rows, cols] weight into tela int4 tensors (GPU/CPU torch).

        Returns dict of tensors on CPU:
          q_weight U8 [rows, cols/2], w_scale F16 [rows, cols/group], smooth BF16 [cols],
          lora_up BF16 [rows, rank], lora_down BF16 [rank, cols] (folded by /smooth),
          plus 'rel_err' float (reconstruction error vs input W).
        """
        dev = W.device
        rows, cols = W.shape
        assert group == 256 and cols % 256 == 0, (group, cols)
        g = cols // 256
        if smooth is None:
            sm = torch.ones(cols, dtype=torch.float32, device=dev)
        else:
            sm = smooth.to(device=dev, dtype=torch.float32)
        sm = _bf16_t(sm)  # stored as BF16
        c = fwht256_t((W * sm[None, :]).reshape(rows, g, 256)) * 0.0625
        pmax = c.amax(dim=-1)
        nmax = (-c).amax(dim=-1)
        s = torch.maximum(pmax / 7.0, nmax / 8.0) * clip_ratio
        s = s.clamp(min=1e-7, max=65504.0).to(torch.float16).float()
        qf = torch.clamp(torch.round(c / s[:, :, None]), -8.0, 7.0)
        qf = qf.reshape(rows, cols)
        q_hat = qf * s.repeat_interleave(256, dim=1)
        w_hat = fwht256_t(q_hat.reshape(rows, g, 256)).reshape(rows, cols) * 0.0625 / sm[None, :]

        rank_use = int(rank)
        if rank_use > 0:
            res = W - w_hat
            # randomized truncated SVD on GPU; fall back to full svd_lowrank if needed
            U, S, V = torch.svd_lowrank(res, q=rank_use, niter=svd_niter)
            up = U * S.sqrt()[None, :]
            down = (S.sqrt()[:, None] * V.T) / sm[None, :]
            up_bf = up.to(torch.bfloat16)
            down_bf = down.to(torch.bfloat16)
            w_final = w_hat + up_bf.float() @ down_bf.float()
        else:
            up_bf = torch.zeros((rows, 8), dtype=torch.bfloat16, device=dev)
            down_bf = torch.zeros((8, cols), dtype=torch.bfloat16, device=dev)
            w_final = w_hat

        rel = float(((W - w_final).pow(2).mean().sqrt() / W.pow(2).mean().sqrt()).item())
        nib = qf.to(torch.int32).to(torch.uint8) & 0xF
        q_weight = (nib[:, 0::2] | (nib[:, 1::2] << 4)).to(torch.uint8).contiguous()
        return {
            "q_weight": q_weight.cpu(),
            "w_scale": s.to(torch.float16).contiguous().cpu(),
            "smooth_scale": sm.to(torch.bfloat16).contiguous().cpu(),
            "lora_up": up_bf.contiguous().cpu(),
            "lora_down": down_bf.contiguous().cpu(),
            "rel_err": rel,
        }

    def _bf16_t(x: "torch.Tensor") -> "torch.Tensor":
        return x.to(torch.bfloat16).float()


def smooth_from_act_scales(act: np.ndarray, W: np.ndarray, alpha: float = 0.5,
                           lo: float = 1e-3, hi: float = 1e3) -> np.ndarray:
    """SmoothQuant-style per-column smoothing from activation rms and weight column rms."""
    xr = np.maximum(np.asarray(act, dtype=np.float32), 1e-5)
    wr = np.maximum(np.sqrt((np.asarray(W, dtype=np.float32) ** 2).mean(axis=0)), 1e-5)
    sm = np.power(xr, alpha) / np.power(wr, 1.0 - alpha)
    return np.clip(sm, lo, hi).astype(np.float32)
