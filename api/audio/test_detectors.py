"""Offline contract tests: no weights or provider credentials required."""

import os
import unittest
from unittest.mock import patch

import numpy as np
import requests

if __package__:
    from . import detectors
else:
    import detectors


class DetectorTests(unittest.TestCase):
    def setUp(self):
        env = patch.dict(os.environ, AUDIO_LOCAL_MODEL="spectra", SPECTRA_ONNX_PATH=__file__,
                         MODULATE_API_KEY="mock", ORUK_API_KEY="")
        env.start()
        self.addCleanup(env.stop)
        for name, target, attr in (("post", requests, "post"), ("session", detectors, "_session")):
            mocked = patch.object(target, attr)
            setattr(self, name, mocked.start())
            self.addCleanup(mocked.stop)
        self.post.return_value.status_code = 200
        self.run_model = self.session.return_value.run

    def test_unconfigured(self):
        os.environ.pop("SPECTRA_ONNX_PATH")
        os.environ.pop("MODULATE_API_KEY")
        os.environ.pop("ORUK_API_KEY", None)
        for result in (detectors.local(np.ones(16000), {}), detectors.cloud(b"foo", "a.mp3")):
            self.assertEqual(result["status"], "skipped")
            self.assertEqual(result["frames"], [])
        self.session.assert_not_called()
        self.post.assert_not_called()

    def test_overlapping_windows_and_tail(self):
        self.run_model.side_effect = [[np.array([[10, v]])] for v in (-0.9, -4, 2)]
        samples = np.ones(100000, dtype=np.float32)
        result = detectors.local(samples, {"sample_rate": 48000})
        self.assertEqual(result["status"], "completed")
        frames = result["frames"]
        self.assertEqual([f["start_ms"] for f in frames], [0, 2018, 2212])
        self.assertEqual(frames[-1]["end_ms"], 6250)
        self.assertEqual([f["verdict"] for f in frames],
                         ["non-synthetic", "synthetic", "non-synthetic"])
        self.assertGreater(frames[1]["confidence"], 0.9)
        scores = result["evidence"]
        self.assertAlmostEqual(scores["genuine_score"] + scores["synthetic_score"], 1)
        names, inputs = self.run_model.call_args.args
        self.assertEqual(names, ["logits"])
        self.assertEqual(inputs["wav"].shape, (1, 64600))
        self.assertAlmostEqual(inputs["wav"][0, 0], 0.03)
        self.assertTrue(np.all(samples == 1))

    def test_short_and_silent_clips(self):
        self.run_model.return_value = [np.array([[0, 3]])]
        result = detectors.local(np.ones(16000), {})
        self.assertEqual(result["frames"][0]["end_ms"], 1000)
        self.assertEqual(self.run_model.call_args.args[1]["wav"][0, 16000], 1)
        silent = detectors.local(np.zeros(16000), {})
        self.assertEqual(silent["frames"][0]["verdict"], "no-content")
        self.assertIsNone(silent["evidence"]["synthetic_score"])
        self.run_model.assert_called_once()

    def test_local_fallback(self):
        self.session.side_effect = ImportError()
        self.assertEqual(detectors.local(np.ones(16000), {})["status"], "skipped")
        self.session.side_effect = RuntimeError()
        self.assertEqual(detectors.local(np.ones(16000), {})["status"], "error")

    def test_modulate_contract(self):
        self.post.return_value.json.return_value = {
            "duration_ms": 8000, "release_id": "2026-12-11-1", "frames": [
                dict(start_time_ms=0, end_time_ms=4000, verdict="non-synthetic", confidence=0.97),
                dict(start_time_ms=4000, end_time_ms=8000, verdict="no-content", confidence=1),
            ],
        }
        result = detectors.cloud(b"raw", "/tmp/test.wav")
        self.post.assert_called_once_with(
            "https://platform.modulate.ai/api/velma-2-synthetic-voice-detection-batch",
            headers={"X-API-Key": "mock"}, files={"upload_file": ("test.wav", b"raw")},
            timeout=(10, 120), allow_redirects=False,
        )
        self.assertEqual(result["frames"][0], dict(start_ms=0, end_ms=4000,
                                                   verdict="non-synthetic", confidence=0.97))
        self.assertIn("0 of 1", result["summary"])

    def test_cloud_failures(self):
        self.post.return_value.json.return_value = {
            "duration_ms": 1000, "release_id": "test", "frames": [
                dict(start_time_ms=0, end_time_ms=1000, verdict="synthetic", confidence=np.nan),
            ],
        }
        self.assertEqual(detectors.cloud(b"raw", "a.wav")["status"], "error")
        self.post.return_value.status_code = 422
        self.assertIn("422", detectors.cloud(b"raw", "a.wav")["summary"])
        self.post.side_effect = requests.Timeout("private detail")
        result = detectors.cloud(b"raw", "a.wav")
        self.assertEqual(result["status"], "error")
        self.assertNotIn("private detail", str(result))
