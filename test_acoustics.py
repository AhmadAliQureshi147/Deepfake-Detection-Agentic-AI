"""Deterministic synthetic fixtures, without model or decoder dependencies."""
import base64
import io
import json
import unittest

import numpy as np
from PIL import Image

from api.audio import acoustics as dsp


class TestAcoustics(unittest.TestCase):
    def test_contract_and_silence(self):
        silence = np.zeros(1600, dtype="f")
        for check in (dsp.quality, dsp.spectral, dsp.temporal, dsp.prosody, dsp.splicing):
            result = check(silence, {})
            self.assertEqual(set(result), {"summary", "findings", "limitations", "evidence", "charts"})
            json.dumps(result, allow_nan=False)
            for png in result["charts"].values():
                with Image.open(io.BytesIO(base64.b64decode(png, validate=True))) as image:
                    self.assertEqual(image.format, "PNG")
                    image.verify()
        evidence = dsp.quality(silence, {})["evidence"]
        self.assertIs(evidence["unreliable"], True)
        self.assertEqual(evidence["active_seconds"], 0.)
        self.assertIsNone(dsp.prosody(silence, {})["evidence"]["pitch_median_hz"])

    def test_tone_with_single_frame_in_last_fft_batch(self):
        x = (.4 * np.sin(2 * np.pi * 200 * np.arange(256 * 320 + 301) / 16000)).astype("f")
        x.flags.writeable = False
        self.assertAlmostEqual(dsp.prosody(x, {})["evidence"]["pitch_median_hz"], 200, delta=3)
        spectral = dsp.spectral(x, {})
        self.assertLess(spectral["evidence"]["median_flux"], .01)
        self.assertEqual(len(spectral["charts"]), 2)
        evidence = dsp.quality(x, {"codec": "mp3", "bit_rate": "32000"})["evidence"]
        self.assertTrue(evidence["lossy_codec_hint"])
        self.assertIs(evidence["unreliable"], False)

    def test_repeat_pause_and_background_change(self):
        noise = np.random.default_rng(42).normal(0, .06, 16000).astype("f")
        x = np.concatenate([noise, np.zeros(8000, dtype="f"), noise, noise * .02])
        timing = dsp.temporal(x, {})["evidence"]
        self.assertIn([1., 1.5], timing["pauses_seconds"])
        self.assertTrue(timing["repeated_pairs_seconds"])
        self.assertIn(2.5, dsp.splicing(x, {})["evidence"]["noise_floor_shift_seconds"])

    def test_click_and_clipping(self):
        x = np.zeros(16000, dtype="f")
        x[8000:9000] = 1.
        self.assertIn(.5, dsp.splicing(x, {})["evidence"]["sample_jump_seconds"])
        self.assertAlmostEqual(dsp.quality(x, {})["evidence"]["clipping_fraction"], .0625)
