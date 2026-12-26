"""Probes on synthetic features: planted signals are found, noise scores at chance."""

import sys
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]
import run_probing  # noqa: E402
from src.evaluation import probes  # noqa: E402

DIM = 40


def clip_means(rng, n_speakers, per_speaker, signal, basis):
    speakers = np.repeat(np.arange(n_speakers), per_speaker)
    voice = rng.normal(size=(n_speakers, len(basis))) @ basis
    return signal * voice[speakers] + rng.normal(size=(len(speakers), DIM)), speakers


class SpeakerTest(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(0)
        self.basis = self.rng.normal(size=(5, DIM))

    def score(self, signal, k=1):
        x, s = clip_means(self.rng, 80, 7, signal, self.basis)
        lda = probes.SpeakerLDA().fit(x, s)
        y, t = clip_means(self.rng, 30, 8, signal, self.basis)
        return probes.speaker_separation(lda(y), lda(y), t, k)[1].mean()

    def test_planted_speaker_is_found_in_unseen_speakers(self):
        self.assertGreater(self.score(1.0), 0.95)

    def test_noise_is_at_chance(self):
        self.assertLess(abs(self.score(0.0) - 0.5), 0.05)

    def test_averaging_clips_helps_a_noisy_speaker(self):
        self.assertGreater(self.score(0.25, k=4), self.score(0.25, k=1) + 0.03)

    def test_a_clip_is_never_compared_with_itself(self):
        y = self.rng.normal(size=(60, DIM))   # identical rows on both sides would give AUC 1
        auc = probes.speaker_separation(probes.unit(y), probes.unit(y), np.repeat(np.arange(15), 4), 2)[1]
        self.assertLess(abs(auc.mean() - 0.5), 0.1)

    def test_too_few_clips(self):
        with self.assertRaises(ValueError):
            probes.speaker_separation(np.ones((4, 2)), np.ones((4, 2)), [0, 0, 1, 1], 2)


class RidgeTest(unittest.TestCase):
    def fit(self, signal):
        rng = np.random.default_rng(1)
        x, w = rng.normal(size=(6000, DIM)).astype(np.float32), rng.normal(size=DIM)
        y = signal * x @ w + rng.normal(size=6000) + 7
        ridge = probes.Ridge(DIM)
        for part in range(0, 4000, 1000):
            ridge.add(x[part:part + 1000], y[part:part + 1000])
        ridge.solve(1.0)
        error, spread, *_ = probes.r2_parts(y[4000:], ridge(x[4000:]), ridge.y_mean)
        return 1 - error / spread

    def test_planted_and_absent_signal(self):
        self.assertGreater(self.fit(1.0), 0.9)
        self.assertLess(abs(self.fit(0.0)), 0.03)


class ContentTest(unittest.TestCase):
    def run_probe(self, planted, fixed=False):
        rng, symbols = np.random.default_rng(2), list("abcdef")
        codes = rng.normal(size=(7, DIM)).astype(np.float32) * 3
        clips, targets = [], []
        for _ in range(160):
            text = rng.integers(1, 7, size=6)
            frames = np.concatenate([np.repeat([0, t], [2, 3]) for t in text] + [[0, 0]])
            clips.append((codes[frames] if planted else 0) + rng.normal(size=(len(frames), DIM)).astype(np.float32))
            targets.append(text.tolist())
        if fixed:
            clips = probes.Whitened(clips, probes.Whitened.fit(clips[:130]))
            clips = [clips[i] for i in range(len(clips))]
        model = probes.train_ctc(clips[:130], targets[:130], 7, lr=0.03, cosine=fixed)
        texts = ["".join(symbols[i - 1] for i in t) for t in targets[130:]]
        return np.mean([probes.greedy(model, c, symbols) == t for c, t in zip(clips[130:], texts)])

    def test_planted_and_absent_characters(self):
        self.assertGreater(self.run_probe(True), 0.8)
        self.assertLess(self.run_probe(False), 0.1)

    def test_corrected_optimiser(self):
        self.assertGreater(self.run_probe(True, fixed=True), 0.8)
        self.assertLess(self.run_probe(False, fixed=True), 0.1)


class GuardTest(unittest.TestCase):
    def test_test_clips_are_refused(self):
        clips = run_probing.load_clips()
        self.assertEqual({k: len(v) for k, v in clips.items()}, {"train": 2383, "val": 305})
        test = run_probing.test_ids()
        self.assertFalse(test & {c for frame in clips.values() for c in frame["utterance_id"]})
        with self.assertRaises(SystemExit):
            run_probing.refuse_test([sorted(test)[0]])
        with self.assertRaises(SystemExit):
            run_probing.refuse_test([f"/x/{sorted(test)[0]}_severe.wav"])

    def test_bootstrap_is_paired(self):
        boot = probes.Bootstrap(48, 500)
        a = np.random.default_rng(3).normal(size=48)
        difference = boot.draws(a + 1, np.ones(48)) - boot.draws(a, np.ones(48))
        self.assertTrue(np.allclose(difference, 1))


if __name__ == "__main__":
    unittest.main()
