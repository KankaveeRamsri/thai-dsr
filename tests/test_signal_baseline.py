"""Signal-processing baseline on synthetic signals (no project audio)."""

import builtins
import io
import sys
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]
import run_sp_baseline as runner  # noqa: E402
import sp_baseline_tests as stats  # noqa: E402
from src.preprocessing import signal_baseline as sp  # noqa: E402

SR = sp.SAMPLE_RATE
SETTINGS = {"stationary": True, "strength": 0.8, "wpe_taps": 10, "reference_rate": 4.0}


def syllables(rate, seconds=3.0):
    """A 150 Hz harmonic tone whose level rises and falls ``rate`` times per second."""
    t = np.arange(int(seconds * SR)) / SR
    tone = sum(np.sin(2 * np.pi * 150 * k * t) / k for k in range(1, 8))
    return (0.2 * tone * (0.03 + np.sin(np.pi * rate * t) ** 2)).astype(np.float32)


class SignalBaseline(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(0)

    def test_noise_reduction_lowers_noise_and_keeps_length(self):
        clean = syllables(3)
        clean[: SR // 2] = 0
        noisy = clean + 0.02 * self.rng.standard_normal(len(clean)).astype(np.float32)
        for stationary in (True, False):
            out = sp.reduce_noise(noisy, stationary, 1.0)
            self.assertEqual(len(out), len(noisy))
            self.assertLess(np.std(out[2000:6000]), 0.7 * np.std(noisy[2000:6000]))

    def test_dereverberation_shortens_a_decaying_tail(self):
        # a recursive echo every 50 ms is exactly what linear prediction can remove
        dry = np.zeros(4 * SR)
        for start in range(0, 4 * SR, SR):  # noise bursts, 0.3 s on and 0.7 s off
            dry[start:start + 4800] = self.rng.standard_normal(4800)
        wet = dry.copy()
        for i in range(800, len(wet)):
            wet[i] += 0.8 * wet[i - 800]
        wet *= 0.1 / wet.std()
        out = sp.dereverberate(wet, 10)
        self.assertEqual(len(out), len(wet))
        gaps = np.concatenate([np.arange(s + 7000, s + 10000) for s in range(0, 4 * SR, SR)])
        self.assertLess(out[gaps].std() / out.std(), 0.5 * wet[gaps].std() / wet.std())

    def test_syllable_rate_and_factor(self):
        for rate in (3, 5):
            self.assertAlmostEqual(sp.syllable_rate(syllables(rate)), rate, delta=0.8)
        self.assertEqual(sp.syllable_rate(np.full(SR, 1e-4, dtype=np.float32)), 0.0)
        self.assertEqual(sp.stretch_factor(0.0, 4.0), 1.0)
        self.assertEqual(sp.stretch_factor(100.0, 4.0), 1.33)
        self.assertEqual(sp.stretch_factor(4.0, 4.0), 1.0)

    def test_time_stretch_changes_duration(self):
        wav = syllables(4)
        for factor in (0.75, 1.33):
            self.assertAlmostEqual(len(sp.time_stretch(wav, factor)) / len(wav), factor, delta=0.03)

    def test_process_is_deterministic_and_opens_no_parameter_file(self):
        wav = syllables(4) + 0.01 * self.rng.standard_normal(3 * SR).astype(np.float32)
        opened, real = [], builtins.open

        def spy(file, *args, **kwargs):
            opened.append(str(file))
            return real(file, *args, **kwargs)
        with mock.patch.object(builtins, "open", spy), mock.patch.object(io, "open", spy):
            outs = {name: sp.process(wav, SETTINGS, name) for name in ("SP1", "SP2", "SP3")}
        self.assertFalse([f for f in opened if "param" in f or "manifest" in f])
        for name, out in outs.items():
            self.assertTrue(np.isfinite(out).all())
            np.testing.assert_array_equal(out, sp.process(wav, SETTINGS, name))
        self.assertFalse(np.allclose(outs["SP1"], outs["SP2"]))
        with self.assertRaises(ValueError):
            sp.process(wav, SETTINGS, "SP4")


class ScoringAndRules(unittest.TestCase):
    def test_margin_counts_every_other_speaker_once(self):
        clean = np.array([[1, 0], [0.6, 0.8], [0, 1], [0, 1], [1, 0]], dtype=float)
        scorer = runner.Scorer(list("abcde"), ["s", "s", "t", "t", "u"], clean, lambda wav: np.array([1.0, 0.0]))
        got = scorer("a", None)
        self.assertAlmostEqual(got["spk_sim_other"], 0.6)          # b only, never a itself
        self.assertAlmostEqual(got["spk_margin"], 0.6 - (0 + 1) / 2)  # t counts once although it has two clips

    def test_ties_go_to_the_weaker_processing(self):
        self.assertEqual(runner.pick([0.100, 0.2005, 0.202]), 1)
        self.assertEqual(runner.pick([0.100, 0.199, 0.202]), 2)
        self.assertEqual([s["strength"] for s in runner.SP1_GRID], [0.6, 0.6, 0.8, 0.8, 1.0, 1.0])

    def test_test_split_is_locked(self):
        with mock.patch.object(sys, "argv", ["run_sp_baseline.py", "test"]), self.assertRaises(SystemExit) as stop:
            runner.main()
        self.assertIn("approval", str(stop.exception))

    def frames(self, sim, margin):
        rng = np.random.default_rng(1)
        ids = pd.Index([f"c{i}" for i in range(120)], name="utterance_id")
        base = rng.normal(0, 0.02, 120)
        return {name: pd.DataFrame({"client_id": [f"s{i // 4}" for i in range(120)],
                                    "spk_sim_other": base + sim[name] + rng.normal(0, 0.005, 120),
                                    "spk_margin": base + margin[name] + rng.normal(0, 0.005, 120)}, index=ids)
                for name in sim}

    def test_wording_rule(self):
        families = {f: stats.FAMILIES[f] for f in ("B1", "B3")}
        low = {"floor": 0.2, "SP1": 0.2, "SP2": 0.2, "SP3": 0.2, "L3": 0.3}
        sp_high = {**low, "SP2": 0.4}
        floor_high = {**low, "floor": 0.3}

        def said(sim, margin):
            return stats.wording(stats.run_tests(self.frames(sim, margin), 200, families))
        self.assertIn("closer to the speaker", said(low, low))
        for margin in (sp_high, floor_high):  # one failed margin comparison, the floor included, is enough
            text = said(low, margin)
            self.assertIn("cleaner audio", text)
            self.assertNotIn("closer to the speaker", text)
        self.assertIn("a baseline scores higher", said(sp_high, low))
        self.assertNotIn("closer to the speaker", said(sp_high, low))


if __name__ == "__main__":
    unittest.main()
