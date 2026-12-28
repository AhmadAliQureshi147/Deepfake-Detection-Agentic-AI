import io
import os
from pathlib import Path
import sys
import tempfile
import unittest
import wave
from unittest.mock import patch

import numpy as np
from fastapi.testclient import TestClient

from api.main import app
from api.audio import detectors
from api.audio.fusion import fuse


def recording(silent=False):
    buf = io.BytesIO()
    with wave.open(buf, "wb") as output:
        output.setparams((1, 2, 8000, 0, "NONE", "NONE"))
        x = np.arange(24000)
        output.writeframes(((0 if silent else 4000)*np.sin(x*.25)).astype("<i2").tobytes())
    return buf.getvalue()


class PipelineTests(unittest.TestCase):
    def setUp(self):
        env = patch.dict(os.environ, OPENAI_API_KEY="", SPECTRA_ONNX_PATH="", MODULATE_API_KEY="",
                         ORUK_API_KEY="", AUDIO_LOCAL_MODEL="pellav3", PELLAV3_SCRIPT="",
                         PELLAV3_PYTHON=sys.executable)
        env.start()
        self.addCleanup(env.stop)
        self.client = TestClient(app)

    def upload(self, data):
        return self.client.post("/api/analyze", files={"file": ("wrong.jpg", data, "image/jpeg")})

    @patch("api.audio.detectors.requests.post")
    def test_pella_cli_and_cloud(self, post):
        with tempfile.TemporaryDirectory() as folder:
            script = Path(folder) / "fake_inference.py"
            os.environ["PELLAV3_SCRIPT"] = str(script)
            script.write_text(
                "import sys, wave, os\n"
                "assert not os.getenv('MODULATE_API_KEY')\n"
                "with wave.open(sys.argv[1]) as audio:\n"
                " assert audio.getframerate()==16000 and audio.getnframes()==48000\n"
                "print('p_fake=0.96 FAKE')\n"
            )
            self.assertEqual(self.upload(recording()).json()["verdict"], "Fake speech")
            post.assert_not_called()
            os.environ["MODULATE_API_KEY"] = "mock"
            post.return_value.status_code = 200
            post.return_value.json.return_value = dict(duration_ms=3000, frames=[
                dict(start_time_ms=0, end_time_ms=3000, verdict="non-synthetic", confidence=.99)])
            report = self.upload(recording()).json()
            self.assertEqual(report["verdict"], "Fake speech")
            self.assertEqual(report["segments"][0]["verdict"], "Real speech")
            self.assertTrue(report["needs_human_review"])
            post.return_value.status_code = 503
            script.write_text("print('p_fake: 0.02')\n")
            self.assertEqual(self.upload(recording()).json()["verdict"], "Real speech")
            script.write_text("print('p_fake=1.2')\n")
            self.assertEqual(self.upload(recording()).json()["verdict"], "Inconclusive speech type")

    def test_audio_without_credentials(self):
        for silent in (True, False):
            response = self.upload(recording(silent))
            self.assertEqual(response.status_code, 200, response.text[:200])
            report = response.json()
            self.assertEqual(len(report["agents"]), 13)
            self.assertEqual(report["verdict"], "Inconclusive speech type")
            self.assertEqual(report["duration_ms"], 3000)
            self.assertGreaterEqual(len(report["charts"]), 3)
            self.assertFalse(any(c["status"] == "error" for c in report["agents"]))

    def test_media_routing(self):
        self.assertEqual(self.upload(b"not audio").status_code, 400)
        with patch("api.main.run_agentic_investigation", return_value={"label": "Real"}):
            self.assertEqual(self.upload(b"\xff\xd8\xff\xe0"+bytes(128)).json(), {"label": "Real"})

    def test_conflict_and_quality(self):
        frames = detectors._parse_modulate({"duration_ms": 6000, "frames": [
            dict(start_time_ms=0, end_time_ms=4000, verdict="synthetic", confidence=.95),
            dict(start_time_ms=2000, end_time_ms=6000, verdict="synthetic", confidence=.95)
        ]})["frames"]
        natural = [dict(f, verdict="non-synthetic") for f in frames]
        self.assertEqual(fuse(frames, frames, 6000, False)["verdict"], "Fake speech")
        self.assertEqual(fuse(natural, [], 6000, False)["verdict"], "Real speech")
        disagreed = fuse(natural, frames, 6000, False)
        self.assertEqual(disagreed["verdict"], "Real speech")
        self.assertTrue(disagreed["needs_human_review"])
        self.assertEqual(fuse(frames, frames, 6000, True)["verdict"], "Inconclusive speech type")
        self.assertEqual(fuse([], [dict(f, verdict="no-content") for f in frames],
                              6000, False)["verdict"], "Inconclusive speech type")
