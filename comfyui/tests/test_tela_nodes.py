import base64
import http.server
import io
import json
import os
import subprocess
import sys
import tempfile
import threading
import unittest

import numpy as np
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import tela_nodes  # noqa: E402


def _make_png_bytes(w=16, h=16, rgb=(120, 180, 240)):
    img = Image.new("RGB", (w, h), rgb)
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def _make_mp4_bytes(w=32, h=32, frames=6):
    with tempfile.TemporaryDirectory() as td:
        mp4 = os.path.join(td, "sample.mp4")
        subprocess.run(
            [
                "ffmpeg",
                "-v",
                "error",
                "-y",
                "-f",
                "lavfi",
                "-i",
                f"color=c=blue:s={w}x{h}:r=24:d={frames / 24.0:.4f}",
                "-f",
                "lavfi",
                "-i",
                f"sine=frequency=440:sample_rate=32000:duration={frames / 24.0:.4f}",
                "-c:v",
                "libx264",
                "-pix_fmt",
                "yuv420p",
                "-c:a",
                "aac",
                "-shortest",
                mp4,
            ],
            check=True,
        )
        with open(mp4, "rb") as fp:
            return fp.read()


class _MockTelaHandler(http.server.BaseHTTPRequestHandler):
    recorded = []
    png_bytes = _make_png_bytes()
    mp4_bytes = _make_mp4_bytes()
    poll_counts = {}

    def log_message(self, format, *args):
        pass

    def _send_json(self, code, obj):
        raw = json.dumps(obj).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)

    def do_GET(self):
        self.recorded.append(("GET", self.path, self.headers.get("Authorization"), None))
        if self.path == "/v1/refmods":
            self._send_json(200, {"object": "list", "data": [{"id": "hero", "object": "refmod", "bytes": 1024}]})
            return
        if self.path == "/v1/videos/vid_1":
            n = self.poll_counts.get("vid_1", 0) + 1
            self.poll_counts["vid_1"] = n
            if n == 1:
                self._send_json(200, {"id": "vid_1", "status": "in_progress", "progress": 50})
            else:
                self._send_json(200, {"id": "vid_1", "status": "completed", "progress": 100})
            return
        if self.path == "/v1/videos/vid_1/content":
            self.send_response(200)
            self.send_header("Content-Type", "video/mp4")
            self.send_header("Content-Length", str(len(self.mp4_bytes)))
            self.end_headers()
            self.wfile.write(self.mp4_bytes)
            return
        self._send_json(404, {"error": {"message": "not found"}})

    def do_POST(self):
        length = int(self.headers.get("Content-Length", "0"))
        body = json.loads(self.rfile.read(length).decode("utf-8")) if length else {}
        self.recorded.append(("POST", self.path, self.headers.get("Authorization"), body))
        if self.path == "/free":
            self._send_json(200, {"ok": True, "vram_free_mb": 22000})
            return
        if self.path in ("/v1/images/generations", "/v1/images/edits"):
            self._send_json(
                200,
                {"data": [{"b64_json": base64.b64encode(self.png_bytes).decode("ascii")}]},
            )
            return
        if self.path == "/v1/videos":
            self.poll_counts["vid_1"] = 0
            self._send_json(202, {"id": "vid_1", "status": "queued", "progress": 0})
            return
        self._send_json(404, {"error": {"message": "not found"}})

    def do_DELETE(self):
        self.recorded.append(("DELETE", self.path, self.headers.get("Authorization"), None))
        self._send_json(200, {"id": "vid_1", "deleted": True})


class TestTelaNodes(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _MockTelaHandler)
        cls.port = cls.server.server_address[1]
        cls.url = f"http://127.0.0.1:{cls.port}"
        cls.thread = threading.Thread(target=cls.server.serve_forever, daemon=True)
        cls.thread.start()

    @classmethod
    def tearDownClass(cls):
        cls.server.shutdown()
        cls.server.server_close()

    def setUp(self):
        _MockTelaHandler.recorded.clear()

    def test_all_8_nodes_registered(self):
        expected = {
            "TelaServerConfig",
            "TelaFreeVRAM",
            "TelaRefs",
            "TelaAdvancedOptions",
            "TelaInpaint",
            "TelaRefModList",
            "TelaImageRender",
            "TelaVideoRender",
        }
        self.assertTrue(expected.issubset(set(tela_nodes.NODE_CLASS_MAPPINGS.keys())))

    def test_server_config_free_and_refmods(self):
        (srv,) = tela_nodes.TelaServerConfig().configure(self.url, model="h3-int8", quant="dit=int8", api_key="secret")
        (free_json,) = tela_nodes.TelaFreeVRAM().free_vram(self.url, server=srv)
        self.assertTrue(json.loads(free_json)["ok"])
        (rm_json,) = tela_nodes.TelaRefModList().list_refmods(self.url, server=srv)
        self.assertEqual(json.loads(rm_json)["data"][0]["id"], "hero")
        self.assertEqual(_MockTelaHandler.recorded[0][2], "Bearer secret")

    def test_image_render_legacy_and_composed(self):
        img_in = np.full((1, 16, 16, 3), 0.5, dtype=np.float32)
        mask_in = np.ones((16, 16), dtype=np.float32)
        (refs,) = tela_nodes.TelaRefs().build(image=img_in, image_size="1mp", prompt_only=True, window="0..1", refmod="hero:0.8")
        (inpaint,) = tela_nodes.TelaInpaint().build(canvas_image=img_in, mask=mask_in, denoise=0.7, facefix=True, mask_grow=8)
        (adv,) = tela_nodes.TelaAdvancedOptions().build(sampler="er_sde", spark="on", spark_topk=0.25, extra_options="cfg-norm=1.0")
        (out,) = tela_nodes.TelaImageRender().render(
            self.url, "a portrait", "512x512", 42, 6, 3.0, prompt_neg="blurry", refs=refs, inpaint=inpaint, advanced=adv
        )
        self.assertEqual(tuple(out.shape), (1, 16, 16, 3))
        method, path, _, body = _MockTelaHandler.recorded[-1]
        self.assertEqual((method, path), ("POST", "/v1/images/edits"))
        self.assertEqual(body["refs"][0]["size"], "1mp")
        self.assertTrue(body["refs"][0]["prompt_only"])
        self.assertEqual(body["mask_grow"], 8)
        self.assertEqual(body["sampler"], "er_sde")
        self.assertIn("cfg-norm=1.0", body["options"])

    def test_video_render_native_tensors_and_audio(self):
        img_in = np.full((1, 16, 16, 3), 0.25, dtype=np.float32)
        wav = np.zeros((1, 2, 1600), dtype=np.float32)
        (refs,) = tela_nodes.TelaRefs().build(image=img_in, audio={"waveform": wav, "sample_rate": 32000})
        with tempfile.TemporaryDirectory() as td:
            out_mp4 = os.path.join(td, "out.mp4")
            images, audio_out, path = tela_nodes.TelaVideoRender().render(
                self.url,
                "a blue clip",
                "32x32",
                6,
                7,
                "generate",
                first_frame=img_in,
                refs=refs,
                poll_interval_s=0.01,
                output_path=out_mp4,
            )
            self.assertEqual(path, out_mp4)
            self.assertTrue(os.path.exists(out_mp4))
            self.assertEqual(images.ndim, 4)
            self.assertEqual(images.shape[-1], 3)
            self.assertGreaterEqual(images.shape[0], 4)
            self.assertEqual(audio_out["waveform"].shape[0], 1)
            self.assertEqual(audio_out["waveform"].shape[1], 2)
            self.assertGreater(audio_out["waveform"].shape[2], 0)
            post_body = [r[3] for r in _MockTelaHandler.recorded if r[0] == "POST" and r[1] == "/v1/videos"][0]
            self.assertTrue(post_body["first-frame"].startswith("data:image/png;base64,"))
            self.assertTrue(post_body["audios"][0].startswith("data:audio/wav;base64,"))


if __name__ == "__main__":
    unittest.main()
