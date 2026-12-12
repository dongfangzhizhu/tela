import base64
import http.client
import io
import json
import os
import struct
import subprocess
import tempfile
import time
import urllib.error
import urllib.parse
import urllib.request
import wave

DEFAULT_SERVER_URL = "http://127.0.0.1:8080"
RETRY_BUDGET_S = 30.0
RETRY_BACKOFF_INITIAL_S = 0.25
RETRY_BACKOFF_MAX_S = 2.0
_NO_PROXY_OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))


def _is_loopback(url):
    host = (urllib.parse.urlparse(url).hostname or "").lower()
    return host in ("127.0.0.1", "localhost", "::1")


def _http_request(
    url,
    method="GET",
    body=None,
    content_type=None,
    api_key="",
    timeout=600,
    retry_budget_s=0.0,
):
    headers = {}
    if content_type:
        headers["Content-Type"] = content_type
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    deadline = time.monotonic() + float(retry_budget_s)
    delay_s = RETRY_BACKOFF_INITIAL_S
    opener = _NO_PROXY_OPENER.open if _is_loopback(url) else urllib.request.urlopen
    while True:
        req = urllib.request.Request(url, data=body, headers=headers, method=method)
        try:
            with opener(req, timeout=timeout) as resp:
                return resp.status, resp.read()
        except urllib.error.HTTPError as exc:
            detail = exc.read().decode("utf-8", errors="replace")
            raise RuntimeError(f"tela serve HTTP {exc.code}: {detail}") from exc
        except (urllib.error.URLError, OSError, TimeoutError, http.client.HTTPException) as exc:
            remaining_s = deadline - time.monotonic()
            if remaining_s <= 0.0:
                reason = exc.reason if isinstance(exc, urllib.error.URLError) else exc
                raise RuntimeError(f"tela serve unreachable at {url}: {reason}") from exc
            time.sleep(min(delay_s, remaining_s))
            delay_s = min(delay_s * 2.0, RETRY_BACKOFF_MAX_S)


def _json_request(url, method="GET", payload=None, api_key="", timeout=600, retry_budget_s=0.0):
    raw = json.dumps(payload).encode("utf-8") if payload is not None else None
    _, data = _http_request(
        url,
        method=method,
        body=raw,
        content_type="application/json" if raw else None,
        api_key=api_key,
        timeout=timeout,
        retry_budget_s=retry_budget_s,
    )
    return json.loads(data.decode("utf-8"))


def _delete_video_job(base, job_id, api_key=""):
    try:
        _http_request(f"{base}/v1/videos/{job_id}", method="DELETE", api_key=api_key, timeout=10)
    except Exception:
        pass


def _to_numpy(tensor):
    return tensor.detach().cpu().numpy() if hasattr(tensor, "detach") else tensor


def _tensor_to_data_uri(image_tensor, frame_index=0):
    import numpy as np
    from PIL import Image

    arr = _to_numpy(image_tensor)
    if arr.ndim == 4:
        arr = arr[frame_index]
    rgb = (np.clip(arr, 0.0, 1.0) * 255.0).round().astype(np.uint8)
    buf = io.BytesIO()
    Image.fromarray(rgb, mode="RGB").save(buf, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


def _mask_to_data_uri(mask_tensor):
    import numpy as np
    from PIL import Image

    arr = _to_numpy(mask_tensor)
    if arr.ndim == 3:
        arr = arr[0]
    if arr.ndim != 2:
        raise ValueError(f"MASK tensor must be [H, W] or [B, H, W], got shape {arr.shape}")
    gray = (np.clip(arr, 0.0, 1.0) * 255.0).round().astype(np.uint8)
    buf = io.BytesIO()
    Image.fromarray(gray, mode="L").save(buf, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


def _audio_to_data_uri(audio_dict):
    import numpy as np

    if not isinstance(audio_dict, dict) or "waveform" not in audio_dict or "sample_rate" not in audio_dict:
        raise ValueError("AUDIO input must be a dict with 'waveform' and 'sample_rate'")
    wav = _to_numpy(audio_dict["waveform"])
    sr = int(audio_dict["sample_rate"])
    if wav.ndim == 3:
        wav = wav[0]
    if wav.ndim == 1:
        wav = np.stack([wav, wav], axis=0)
    if wav.ndim != 2 or wav.shape[0] < 1:
        raise ValueError(f"AUDIO waveform must be [B, C, S] or [C, S], got shape {wav.shape}")
    if wav.shape[0] == 1:
        wav = np.repeat(wav, 2, axis=0)
    elif wav.shape[0] > 2:
        wav = wav[:2]
    interleaved = np.clip(wav.T, -1.0, 1.0)
    pcm16 = (interleaved * 32767.0).round().astype("<i2")
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(2)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(pcm16.tobytes())
    return "data:audio/wav;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


def _png_bytes_to_tensor(png_bytes):
    import numpy as np
    import torch
    from PIL import Image

    img = Image.open(io.BytesIO(png_bytes)).convert("RGB")
    arr = np.asarray(img, dtype=np.float32) / 255.0
    return torch.from_numpy(arr)[None, ...]


def _decode_mp4_to_tensors(mp4_path):
    import numpy as np
    import torch

    frames = []
    audio_chunks = []
    audio_sr = 32000

    try:
        import av

        with av.open(mp4_path) as container:
            if container.streams.video:
                for frame in container.decode(video=0):
                    frames.append(frame.to_ndarray(format="rgb24").astype(np.float32) / 255.0)
        with av.open(mp4_path) as container:
            if container.streams.audio:
                stream = container.streams.audio[0]
                audio_sr = int(stream.rate or 32000)
                resampler = av.AudioResampler(format="fltp", layout="stereo", rate=audio_sr)
                for aframe in container.decode(audio=0):
                    for resampled in resampler.resample(aframe):
                        audio_chunks.append(resampled.to_ndarray())
    except ImportError:
        probe = subprocess.run(
            [
                "ffprobe",
                "-v",
                "error",
                "-select_streams",
                "v:0",
                "-show_entries",
                "stream=width,height",
                "-of",
                "csv=p=0:s=x",
                mp4_path,
            ],
            capture_output=True,
            text=True,
            check=True,
        )
        w, h = [int(x) for x in probe.stdout.strip().splitlines()[0].split("x")]
        vid_raw = subprocess.run(
            ["ffmpeg", "-v", "error", "-i", mp4_path, "-f", "rawvideo", "-pix_fmt", "rgb24", "-"],
            capture_output=True,
            check=True,
        ).stdout
        frame_bytes = w * h * 3
        n_frames = len(vid_raw) // frame_bytes
        if n_frames > 0:
            arr = np.frombuffer(vid_raw[: n_frames * frame_bytes], dtype=np.uint8).reshape(n_frames, h, w, 3)
            frames = [arr.astype(np.float32) / 255.0]
        aud_proc = subprocess.run(
            ["ffmpeg", "-v", "error", "-i", mp4_path, "-f", "f32le", "-ar", str(audio_sr), "-ac", "2", "-"],
            capture_output=True,
            check=False,
        )
        if aud_proc.returncode == 0 and aud_proc.stdout:
            n_samp = len(aud_proc.stdout) // 8
            if n_samp > 0:
                inter = np.frombuffer(aud_proc.stdout[: n_samp * 8], dtype=np.float32).reshape(n_samp, 2)
                audio_chunks.append(inter.T)

    if frames:
        if len(frames) == 1 and frames[0].ndim == 4:
            images = torch.from_numpy(frames[0])
        else:
            images = torch.from_numpy(np.stack(frames, axis=0))
    else:
        images = torch.zeros((1, 64, 64, 3), dtype=torch.float32)

    if audio_chunks:
        cat = np.concatenate(audio_chunks, axis=1).astype(np.float32)
        if cat.shape[0] == 1:
            cat = np.repeat(cat, 2, axis=0)
        waveform = torch.from_numpy(cat[:2])[None, ...]
    else:
        waveform = torch.zeros((1, 2, 0), dtype=torch.float32)

    return images, {"waveform": waveform, "sample_rate": audio_sr}


def _resolve_server(server, fallback_url, fallback_model="", fallback_quant=""):
    if isinstance(server, dict):
        return (
            server.get("server_url", fallback_url).rstrip("/"),
            server.get("model", fallback_model) or fallback_model,
            server.get("quant", fallback_quant) or fallback_quant,
            server.get("api_key", ""),
        )
    return fallback_url.rstrip("/"), fallback_model, fallback_quant, ""


def _apply_common_bundles(payload, refs=None, inpaint=None, advanced=None):
    if refs:
        if refs.get("refs"):
            payload.setdefault("refs", []).extend(refs["refs"])
        if refs.get("audios"):
            payload.setdefault("audios", []).extend(refs["audios"])
        if refs.get("refmod"):
            payload["refmod"] = list(refs["refmod"])
    if inpaint:
        for key, val in inpaint.items():
            if val is not None and val != "":
                payload[key] = val
    if advanced:
        extra_opts = []
        for key, val in advanced.items():
            if key == "extra_options":
                extra_opts.extend(val)
            elif val is not None and val != "":
                payload[key] = val
        if extra_opts:
            payload.setdefault("options", []).extend(extra_opts)


class TelaServerConfig:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "server_url": ("STRING", {"default": DEFAULT_SERVER_URL}),
            },
            "optional": {
                "model": ("STRING", {"default": ""}),
                "quant": ("STRING", {"default": ""}),
                "api_key": ("STRING", {"default": ""}),
            },
        }

    RETURN_TYPES = ("TELA_SERVER",)
    RETURN_NAMES = ("server",)
    FUNCTION = "configure"
    CATEGORY = "tela"

    def configure(self, server_url, model="", quant="", api_key=""):
        return (
            {
                "server_url": server_url.rstrip("/"),
                "model": model.strip(),
                "quant": quant.strip(),
                "api_key": api_key.strip(),
            },
        )


class TelaFreeVRAM:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "server_url": ("STRING", {"default": DEFAULT_SERVER_URL}),
            },
            "optional": {
                "server": ("TELA_SERVER",),
                "trigger": ("*",),
            },
        }

    RETURN_TYPES = ("STRING",)
    RETURN_NAMES = ("status_json",)
    FUNCTION = "free_vram"
    OUTPUT_NODE = True
    CATEGORY = "tela"

    def free_vram(self, server_url, server=None, trigger=None):
        _ = trigger
        base, _, _, api_key = _resolve_server(server, server_url)
        resp = _json_request(base + "/free", method="POST", payload={}, api_key=api_key, timeout=60)
        return (json.dumps(resp),)


class TelaRefs:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {},
            "optional": {
                "prev_refs": ("TELA_REFS",),
                "image": ("IMAGE",),
                "image_size": ("STRING", {"default": ""}),
                "prompt_only": ("BOOLEAN", {"default": False}),
                "window": ("STRING", {"default": ""}),
                "video_path": ("STRING", {"default": ""}),
                "audio": ("AUDIO",),
                "refmod": ("STRING", {"default": ""}),
            },
        }

    RETURN_TYPES = ("TELA_REFS",)
    RETURN_NAMES = ("refs",)
    FUNCTION = "build"
    CATEGORY = "tela"

    def build(
        self,
        prev_refs=None,
        image=None,
        image_size="",
        prompt_only=False,
        window="",
        video_path="",
        audio=None,
        refmod="",
    ):
        out = {
            "refs": list(prev_refs.get("refs", [])) if prev_refs else [],
            "audios": list(prev_refs.get("audios", [])) if prev_refs else [],
            "refmod": list(prev_refs.get("refmod", [])) if prev_refs else [],
        }
        if image is not None:
            arr = _to_numpy(image)
            count = arr.shape[0] if arr.ndim == 4 else 1
            for idx in range(count):
                item = {"data": _tensor_to_data_uri(image, idx)}
                if image_size.strip():
                    item["size"] = image_size.strip()
                if prompt_only:
                    item["prompt_only"] = True
                if window.strip():
                    item["window"] = window.strip()
                out["refs"].append(item)
        if video_path.strip():
            item = {"data": video_path.strip()}
            if prompt_only:
                item["prompt_only"] = True
            if window.strip():
                item["window"] = window.strip()
            out["refs"].append(item)
        if audio is not None:
            out["audios"].append(_audio_to_data_uri(audio))
        if refmod.strip():
            for line in refmod.splitlines():
                tok = line.strip()
                if tok:
                    out["refmod"].append(tok)
        return (out,)


class TelaAdvancedOptions:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {},
            "optional": {
                "sampler": (
                    [
                        "",
                        "lcm",
                        "euler",
                        "piflow",
                        "res_multistep",
                        "res_2s",
                        "er_sde",
                        "euler_ancestral",
                        "dpmpp_2m",
                        "dpmpp_2m_sde",
                        "dpmpp_3m_sde",
                    ],
                    {"default": ""},
                ),
                "preset": ("STRING", {"default": ""}),
                "shift": ("STRING", {"default": ""}),
                "knots": ("STRING", {"default": ""}),
                "lora": ("STRING", {"default": ""}),
                "spark": (["", "on", "off"], {"default": ""}),
                "spark_topk": ("FLOAT", {"default": 0.0, "min": 0.0, "max": 1.0, "step": 0.05}),
                "step_cache": (["", "off", "reuse", "tea", "taylor", "reuse+tea", "reuse+taylor"], {"default": ""}),
                "ref_tokens": (["", "full", "codec", "pcrg"], {"default": ""}),
                "ref_cache": (["", "auto", "off", "dna"], {"default": ""}),
                "dwd_adapter": ("STRING", {"default": ""}),
                "image_vae": ("STRING", {"default": ""}),
                "extra_options": ("STRING", {"multiline": True, "default": ""}),
            },
        }

    RETURN_TYPES = ("TELA_OPTS",)
    RETURN_NAMES = ("advanced",)
    FUNCTION = "build"
    CATEGORY = "tela"

    def build(
        self,
        sampler="",
        preset="",
        shift="",
        knots="",
        lora="",
        spark="",
        spark_topk=0.0,
        step_cache="",
        ref_tokens="",
        ref_cache="",
        dwd_adapter="",
        image_vae="",
        extra_options="",
    ):
        opts = {}
        for k, v in (
            ("sampler", sampler),
            ("preset", preset),
            ("shift", shift),
            ("knots", knots),
            ("spark", spark),
            ("step-cache", step_cache),
            ("ref-tokens", ref_tokens),
            ("ref-cache", ref_cache),
            ("dwd-adapter", dwd_adapter),
            ("image-vae", image_vae),
        ):
            if isinstance(v, str) and v.strip():
                opts[k] = v.strip()
        if spark_topk > 0.0:
            opts["spark-topk"] = float(spark_topk)
        if lora.strip():
            loras = [ln.strip() for ln in lora.splitlines() if ln.strip()]
            opts["lora"] = loras if len(loras) > 1 else loras[0]
        extras = [ln.strip() for ln in extra_options.splitlines() if ln.strip()]
        if extras:
            opts["extra_options"] = extras
        return (opts,)


class TelaInpaint:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {},
            "optional": {
                "canvas_image": ("IMAGE",),
                "canvas_video_path": ("STRING", {"default": ""}),
                "mask": ("MASK",),
                "denoise": ("FLOAT", {"default": 0.75, "min": 0.01, "max": 1.0, "step": 0.05}),
                "diff_diffusion": (["auto", "on", "off"], {"default": "auto"}),
                "facefix": ("BOOLEAN", {"default": False}),
                "mask_invert": ("BOOLEAN", {"default": False}),
                "mask_grow": ("INT", {"default": 0, "min": 0, "max": 256}),
                "mask_feather": ("INT", {"default": 0, "min": 0, "max": 256}),
                "lock_video": ("BOOLEAN", {"default": False}),
            },
        }

    RETURN_TYPES = ("TELA_INPAINT",)
    RETURN_NAMES = ("inpaint",)
    FUNCTION = "build"
    CATEGORY = "tela"

    def build(
        self,
        canvas_image=None,
        canvas_video_path="",
        mask=None,
        denoise=0.75,
        diff_diffusion="auto",
        facefix=False,
        mask_invert=False,
        mask_grow=0,
        mask_feather=0,
        lock_video=False,
    ):
        out = {
            "denoise": float(denoise),
            "diff-diffusion": diff_diffusion,
        }
        if canvas_video_path.strip():
            out["canvas"] = canvas_video_path.strip()
        elif canvas_image is not None:
            out["canvas"] = _tensor_to_data_uri(canvas_image)
        if mask is not None:
            out["inpaint_mask"] = _mask_to_data_uri(mask)
        if facefix:
            out["facefix"] = True
        if mask_invert:
            out["mask_invert"] = True
        if mask_grow > 0:
            out["mask_grow"] = int(mask_grow)
        if mask_feather > 0:
            out["mask_feather"] = int(mask_feather)
        if lock_video:
            out["lock-video"] = True
        return (out,)


class TelaRefModList:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "server_url": ("STRING", {"default": DEFAULT_SERVER_URL}),
            },
            "optional": {
                "server": ("TELA_SERVER",),
            },
        }

    RETURN_TYPES = ("STRING",)
    RETURN_NAMES = ("refmods_json",)
    FUNCTION = "list_refmods"
    CATEGORY = "tela"

    def list_refmods(self, server_url, server=None):
        base, _, _, api_key = _resolve_server(server, server_url)
        resp = _json_request(base + "/v1/refmods", method="GET", api_key=api_key, timeout=30)
        return (json.dumps(resp),)


class TelaImageRender:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "server_url": ("STRING", {"default": DEFAULT_SERVER_URL}),
                "prompt": ("STRING", {"multiline": True, "default": ""}),
                "size": ("STRING", {"default": "1024x1024"}),
                "seed": ("INT", {"default": 0, "min": -1, "max": 0xFFFFFFFF}),
                "steps": ("INT", {"default": 0, "min": 0, "max": 100}),
                "cfg": ("FLOAT", {"default": 0.0, "min": 0.0, "max": 20.0, "step": 0.1}),
            },
            "optional": {
                "model": ("STRING", {"default": ""}),
                "quant": ("STRING", {"default": ""}),
                "prompt_neg": ("STRING", {"multiline": True, "default": ""}),
                "server": ("TELA_SERVER",),
                "refs": ("TELA_REFS",),
                "ref_image": ("IMAGE",),
                "inpaint": ("TELA_INPAINT",),
                "advanced": ("TELA_OPTS",),
            },
        }

    RETURN_TYPES = ("IMAGE",)
    RETURN_NAMES = ("image",)
    FUNCTION = "render"
    CATEGORY = "tela"

    def render(
        self,
        server_url,
        prompt,
        size,
        seed,
        steps,
        cfg,
        model="",
        quant="",
        prompt_neg="",
        server=None,
        refs=None,
        ref_image=None,
        inpaint=None,
        advanced=None,
    ):
        base, eff_model, eff_quant, api_key = _resolve_server(server, server_url, model.strip(), quant.strip())
        payload = {"prompt": prompt, "size": size, "seed": int(seed), "response_format": "b64_json"}
        if prompt_neg.strip():
            payload["prompt-neg"] = prompt_neg
        if steps > 0:
            payload["steps"] = int(steps)
        if cfg > 0.0:
            payload["cfg"] = float(cfg)
        if eff_model:
            payload["model"] = eff_model
        if eff_quant:
            payload["quant"] = eff_quant

        _apply_common_bundles(payload, refs=refs, inpaint=inpaint, advanced=advanced)
        endpoint = "/v1/images/generations"
        if ref_image is not None:
            payload["image"] = _tensor_to_data_uri(ref_image)
            endpoint = "/v1/images/edits"
        elif payload.get("refs") or payload.get("canvas") or payload.get("inpaint_mask"):
            endpoint = "/v1/images/edits"

        resp = _json_request(base + endpoint, method="POST", payload=payload, api_key=api_key)
        png_bytes = base64.b64decode(resp["data"][0]["b64_json"])
        return (_png_bytes_to_tensor(png_bytes),)


class TelaVideoRender:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "server_url": ("STRING", {"default": DEFAULT_SERVER_URL}),
                "prompt": ("STRING", {"multiline": True, "default": ""}),
                "size": ("STRING", {"default": "736x1024"}),
                "frames": ("INT", {"default": 73, "min": 5, "max": 1024}),
                "seed": ("INT", {"default": 0, "min": -1, "max": 0xFFFFFFFF}),
                "audio": (["generate", "forced", "none"], {"default": "generate"}),
            },
            "optional": {
                "model": ("STRING", {"default": ""}),
                "quant": ("STRING", {"default": ""}),
                "prompt_neg": ("STRING", {"multiline": True, "default": ""}),
                "steps": ("INT", {"default": 0, "min": 0, "max": 100}),
                "cfg": ("FLOAT", {"default": 0.0, "min": 0.0, "max": 20.0, "step": 0.1}),
                "seconds": ("FLOAT", {"default": 0.0, "min": 0.0, "max": 120.0, "step": 0.5}),
                "first_frame": ("IMAGE",),
                "last_frame": ("IMAGE",),
                "server": ("TELA_SERVER",),
                "refs": ("TELA_REFS",),
                "ref_image": ("IMAGE",),
                "inpaint": ("TELA_INPAINT",),
                "advanced": ("TELA_OPTS",),
                "remake": ("BOOLEAN", {"default": False}),
                "pins": ("STRING", {"default": ""}),
                "keyframe_until": ("FLOAT", {"default": 0.0, "min": 0.0, "max": 1.0, "step": 0.05}),
                "window_frames": ("INT", {"default": 0, "min": 0, "max": 512}),
                "window_overlap": ("INT", {"default": 0, "min": 0, "max": 128}),
                "window_blend": (["", "auto", "average", "pin", "warmup"], {"default": ""}),
                "window_rope": (["", "local", "global"], {"default": ""}),
                "crf": ("INT", {"default": -1, "min": -1, "max": 51}),
                "pix_fmt": (["", "yuv420p", "yuv444p"], {"default": ""}),
                "decode_tensors": ("BOOLEAN", {"default": True}),
                "poll_interval_s": ("FLOAT", {"default": 0.5, "min": 0.1, "max": 10.0, "step": 0.1}),
                "output_path": ("STRING", {"default": ""}),
            },
        }

    RETURN_TYPES = ("IMAGE", "AUDIO", "STRING")
    RETURN_NAMES = ("images", "audio", "video_path")
    FUNCTION = "render"
    OUTPUT_NODE = True
    CATEGORY = "tela"

    def render(
        self,
        server_url,
        prompt,
        size,
        frames,
        seed,
        audio,
        model="",
        quant="",
        prompt_neg="",
        steps=0,
        cfg=0.0,
        seconds=0.0,
        first_frame=None,
        last_frame=None,
        server=None,
        refs=None,
        ref_image=None,
        inpaint=None,
        advanced=None,
        remake=False,
        pins="",
        keyframe_until=0.0,
        window_frames=0,
        window_overlap=0,
        window_blend="",
        window_rope="",
        crf=-1,
        pix_fmt="",
        decode_tensors=True,
        poll_interval_s=0.5,
        output_path="",
    ):
        base, eff_model, eff_quant, api_key = _resolve_server(server, server_url, model.strip(), quant.strip())
        payload = {"prompt": prompt, "size": size, "seed": int(seed), "audio": audio}
        if seconds > 0.0:
            payload["seconds"] = float(seconds)
        else:
            payload["frames"] = int(frames)
        if prompt_neg.strip():
            payload["prompt-neg"] = prompt_neg
        if steps > 0:
            payload["steps"] = int(steps)
        if cfg > 0.0:
            payload["cfg"] = float(cfg)
        if eff_model:
            payload["model"] = eff_model
        if eff_quant:
            payload["quant"] = eff_quant
        if ref_image is not None:
            payload["input_reference"] = _tensor_to_data_uri(ref_image)
        if first_frame is not None:
            payload["first-frame"] = _tensor_to_data_uri(first_frame)
        if last_frame is not None:
            payload["last-frame"] = _tensor_to_data_uri(last_frame)
        if remake:
            payload["remake"] = True
        if pins.strip():
            payload["pins"] = pins.strip()
        if keyframe_until > 0.0:
            payload["keyframe-until"] = float(keyframe_until)
        if window_frames > 0:
            payload["window-frames"] = int(window_frames)
        if window_overlap > 0:
            payload["window-overlap"] = int(window_overlap)
        if window_blend.strip():
            payload["window-blend"] = window_blend.strip()
        if window_rope.strip():
            payload["window-rope"] = window_rope.strip()
        if crf >= 0:
            payload["crf"] = int(crf)
        if pix_fmt.strip():
            payload["pix-fmt"] = pix_fmt.strip()

        _apply_common_bundles(payload, refs=refs, inpaint=inpaint, advanced=advanced)

        pbar = None
        try:
            from comfy.utils import ProgressBar

            pbar = ProgressBar(100)
        except ImportError:
            pass

        job = _json_request(base + "/v1/videos", method="POST", payload=payload, api_key=api_key)
        job_id = job["id"]
        last_prog = 0
        while job.get("status") in ("queued", "in_progress"):
            prog = int(job.get("progress") or 0)
            if pbar is not None and prog > last_prog:
                pbar.update_absolute(min(prog, 100), 100)
                last_prog = prog
            time.sleep(float(poll_interval_s))
            job = _json_request(f"{base}/v1/videos/{job_id}", api_key=api_key, retry_budget_s=RETRY_BUDGET_S)
        if job.get("status") != "completed":
            if job.get("status") == "failed":
                _delete_video_job(base, job_id, api_key=api_key)
            err = (job.get("error") or {}).get("message", "unknown error")
            raise RuntimeError(f"tela video job {job_id} failed: {err}")
        if pbar is not None and last_prog < 100:
            pbar.update_absolute(100, 100)
        _, mp4_bytes = _http_request(
            f"{base}/v1/videos/{job_id}/content", api_key=api_key, retry_budget_s=RETRY_BUDGET_S
        )

        out_file = output_path.strip() or os.path.join(tempfile.gettempdir(), f"{job_id}.mp4")
        parent = os.path.dirname(os.path.abspath(out_file))
        if parent:
            os.makedirs(parent, exist_ok=True)
        with open(out_file, "wb") as fp:
            fp.write(mp4_bytes)
        _delete_video_job(base, job_id, api_key=api_key)

        if decode_tensors:
            images, audio_out = _decode_mp4_to_tensors(out_file)
        else:
            import torch

            images = torch.zeros((1, 64, 64, 3), dtype=torch.float32)
            audio_out = {"waveform": torch.zeros((1, 2, 0), dtype=torch.float32), "sample_rate": 32000}
        return (images, audio_out, out_file)


NODE_CLASS_MAPPINGS = {
    "TelaServerConfig": TelaServerConfig,
    "TelaFreeVRAM": TelaFreeVRAM,
    "TelaRefs": TelaRefs,
    "TelaAdvancedOptions": TelaAdvancedOptions,
    "TelaInpaint": TelaInpaint,
    "TelaRefModList": TelaRefModList,
    "TelaImageRender": TelaImageRender,
    "TelaVideoRender": TelaVideoRender,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "TelaServerConfig": "Tela Server Config",
    "TelaFreeVRAM": "Tela Free VRAM",
    "TelaRefs": "Tela References",
    "TelaAdvancedOptions": "Tela Advanced Options",
    "TelaInpaint": "Tela Inpaint / Canvas",
    "TelaRefModList": "Tela RefMod List",
    "TelaImageRender": "Tela Image Render",
    "TelaVideoRender": "Tela Video Render",
}
