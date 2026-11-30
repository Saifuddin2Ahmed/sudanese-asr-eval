"""Anti-phase stereo clips must not be cancelled by the downmix (paper v2 fix).

230 SDN v1.1 clips (58 test, 115 dev, 57 train) store the same signal on both channels with
one channel sign-inverted. The v1 loader averaged the channels, which cancelled the speech.
"""
import os
import sys
import unittest

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "experiments"))
try:
    import data  # needs soundfile (the experiments extra)
except ImportError as e:  # pragma: no cover
    data = None
    _why = str(e)


def _speech(n=16000, seed=0):
    rng = np.random.default_rng(seed)
    t = np.arange(n) / 16000
    return (0.3 * np.sin(2 * np.pi * 220 * t) * (1 + 0.5 * np.sin(2 * np.pi * 3 * t))
            + 0.02 * rng.standard_normal(n)).astype(np.float32)


@unittest.skipIf(data is None, "experiments dependencies not installed")
class TestStereoDownmix(unittest.TestCase):
    def test_antiphase_is_detected_and_kept(self):
        x = _speech()
        rng = np.random.default_rng(1)
        st = np.stack([x, -0.97 * x + 0.005 * rng.standard_normal(len(x)).astype(np.float32)], axis=1)
        self.assertTrue(data.is_antiphase(st))
        m = data.downmix(st, "auto")
        self.assertEqual(m.dtype, np.float32)
        self.assertGreater(np.corrcoef(m, x)[0, 1], 0.99)  # same polarity as the left channel
        self.assertGreater(np.sqrt(np.mean(m ** 2)), 0.8 * np.sqrt(np.mean(x ** 2)))

    def test_v1_mean_mode_reproduces_the_cancellation(self):
        x = _speech()
        st = np.stack([x, -x], axis=1)
        self.assertLess(np.abs(data.downmix(st, "mean")).max(), 1e-6)
        self.assertLess(np.abs(data._to16k(st, 16000, stereo="mean")).max(), 1e-6)
        self.assertGreater(np.abs(data._to16k(st, 16000, stereo="auto")).max(), 0.1)

    def test_in_phase_and_mono_unchanged(self):
        x, y = _speech(seed=0), _speech(seed=2)
        st = np.stack([x, 0.9 * x + 0.1 * y], axis=1)
        self.assertFalse(data.is_antiphase(st))
        np.testing.assert_array_equal(data.downmix(st, "auto"), st.mean(axis=1).astype(np.float32))
        np.testing.assert_array_equal(data.downmix(x, "auto"), x)
        # unrelated channels (corr ~ 0) are averaged as before
        rng = np.random.default_rng(3)
        st2 = rng.standard_normal((16000, 2)).astype(np.float32)
        self.assertFalse(data.is_antiphase(st2))

    def test_silent_channel_and_bad_mode(self):
        x = _speech()
        st = np.stack([x, np.zeros_like(x)], axis=1)
        self.assertFalse(data.is_antiphase(st))
        with self.assertRaises(ValueError):
            data.downmix(st, "left")

    def test_default_mode_is_auto(self):
        self.assertEqual(os.environ.get("SUDANESE_ASR_STEREO", "auto"), data.STEREO_MODE)


if __name__ == "__main__":
    unittest.main()
