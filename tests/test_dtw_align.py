"""DTW alignment from audio features, and proof that its path sees no distortion parameters."""

import ast
import contextlib
import io
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import numpy as np
import pandas as pd
import soundfile as sf
import torch

from src.preprocessing.distortion import add_noise_and_reverb, segment_tempo_perturbation
from src.preprocessing.extract_embedding import registered_hidden_states
from src.training import train
from src.training.dataset import DysarthricDataset
from src.utils import dtw_align
from src.utils.dtw_align import DTWMap, align, cost_matrix, dtw_path, feature_layer, w2v_to_mel_grid
from src.utils.mel import compute_mel
from src.utils.time_warp import TempoWarp

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import cache_dtw_targets  # noqa: E402

SR = 16000


def speech_like(seconds=2.0, seed=0):
    """A sequence of random vowel-like sounds, so every moment has its own spectrum."""
    rng = np.random.default_rng(seed)
    pieces = []
    while sum(map(len, pieces)) < seconds * SR:
        t = np.arange(int(rng.uniform(0.08, 0.2) * SR)) / SR
        tones = sum(rng.uniform(0.2, 1) * np.sin(2 * np.pi * rng.uniform(150, 3500) * t) for _ in range(4))
        pieces.append(tones * np.hanning(len(t)))
    return (0.1 * np.concatenate(pieces)[: int(seconds * SR)]).astype(np.float32)


def distort(clean, seed=1):
    """(distorted waveform, logged segments): severe tempo changes, then noise and reverb."""
    rng, record = np.random.default_rng(seed), {}
    stretched = segment_tempo_perturbation(clean, SR, (0.3, 0.5), (0.6, 1.4), rng=rng, record=record)
    return add_noise_and_reverb(stretched, SR, (18, 18), 0.05, 0.05, rng=rng), record["tempo_segments"]


def log_mel(audio):
    return compute_mel(audio, sr=SR).T


class PathTest(unittest.TestCase):
    def test_identical_features_give_the_identity(self):
        x = np.random.default_rng(0).normal(size=(50, 8))
        for feature in ("logmel", "w2v06"):
            np.testing.assert_allclose(align(x, x, feature).clean_positions(), np.arange(50))

    def test_step_pattern_end_points_and_monotonicity(self):
        cost = np.random.default_rng(1).random((60, 90))
        clean, distorted = dtw_path(cost)
        self.assertEqual((clean[0], distorted[0], clean[-1], distorted[-1]), (0, 0, 59, 89))
        self.assertLessEqual(set(zip(np.diff(clean), np.diff(distorted))), {(1, 1), (1, 2), (2, 1)})
        self.assertTrue((np.diff(DTWMap(clean, distorted).clean_positions()) > 0).all())

    def test_path_is_optimal(self):
        """Against exhaustive search over every admissible path of a small matrix."""
        cost = np.random.default_rng(2).random((7, 8))

        def best(i, j):
            if (i, j) == (0, 0):
                return 2 * cost[0, 0]
            options = [np.inf]
            if i >= 1 and j >= 1:
                options.append(best(i - 1, j - 1) + 2 * cost[i, j])
            if i >= 1 and j >= 2:
                options.append(best(i - 1, j - 2) + 2 * cost[i, j - 1] + cost[i, j])
            if i >= 2 and j >= 1:
                options.append(best(i - 2, j - 1) + 2 * cost[i - 1, j] + cost[i, j])
            return min(options)

        clean, distorted = dtw_path(cost)
        total = 2 * cost[0, 0]
        for (i0, j0), (i, j) in zip(zip(clean, distorted), zip(clean[1:], distorted[1:])):
            middle = {(1, 1): cost[i, j], (1, 2): 2 * cost[i, j - 1], (2, 1): 2 * cost[i - 1, j]}[(i - i0, j - j0)]
            total += middle + cost[i, j]
        self.assertAlmostEqual(total, best(6, 7))

    def test_rejects_impossible_input(self):
        for shape in ((10, 30), (30, 10), (1, 5)):
            with self.assertRaises(ValueError):
                dtw_path(np.ones(shape))
        with self.assertRaises(ValueError):
            dtw_path(np.full((5, 5), np.nan))
        with self.assertRaises(ValueError):
            feature_layer("mfcc")

    def test_warp_frames_checks_length_and_interpolates(self):
        warp = DTWMap([0, 1, 2], [0, 2, 4])
        np.testing.assert_allclose(warp.warp_frames(np.array([[0.0], [10.0], [20.0]]))[:, 0], [0, 5, 10, 15, 20])
        with self.assertRaises(ValueError):
            warp.warp_frames(np.zeros((4, 1)))

    def test_cosine_distance_ignores_feature_scale(self):
        rng = np.random.default_rng(3)
        a, b = rng.normal(size=(20, 6)), rng.normal(size=(25, 6))
        scale = np.array([1, 10, 100, 1, 1, 800])
        np.testing.assert_allclose(cost_matrix(a, b, "cosine"), cost_matrix(a * scale, b * scale + 5, "cosine"))


class RecoveryTest(unittest.TestCase):
    def test_recovers_unseen_tempo_changes_from_audio(self):
        errors, linear = [], []
        for seed in range(3):
            clean = speech_like(seed=seed)
            distorted, segments = distort(clean, seed)
            a, b = log_mel(clean), log_mel(distorted)
            centres = (np.arange(len(b)) + 0.5) * 256 / 22050
            truth = np.clip(TempoWarp(segments, SR).distorted_to_clean(centres) * 22050 / 256 - 0.5, 0, len(a) - 1)
            errors.append(np.abs(align(a, b, "logmel").clean_positions() - truth))
            linear.append(np.abs(np.arange(len(b)) * (len(a) - 1) / (len(b) - 1) - truth))
        errors, linear = np.concatenate(errors), np.concatenate(linear)
        self.assertLess(np.median(errors), 2.0)
        self.assertLess(np.percentile(errors, 95), 0.5 * np.percentile(linear, 95))

    def test_w2v_grid_uses_true_frame_centres(self):
        """Each hidden frame stores its own time; interpolation must return the mel frame's time."""
        times = (np.arange(100) * 320 + 200) / 16000
        n_mel = 170
        expected = (np.arange(n_mel) + 0.5) * 256 / 22050
        got = w2v_to_mel_grid(times[:, None], n_mel)[:, 0]
        inside = (expected >= times[0]) & (expected <= times[-1])
        np.testing.assert_allclose(got[inside], expected[inside], atol=1e-6)


class Layer24DefinitionTest(unittest.TestCase):
    def test_index_24_is_the_post_layernorm_output_in_either_transformers_version(self):
        blocks = [torch.full((1, 2, 3), float(k)) for k in range(24)]
        before, after = torch.full((1, 2, 3), 99.0), torch.full((1, 2, 3), -1.0)
        for last in (after, before):  # 4.x stores the normalised output, 5.x the raw block 24
            states = registered_hidden_states(SimpleNamespace(hidden_states=(*blocks, last), last_hidden_state=after))
            self.assertEqual(len(states), 25)
            self.assertTrue(torch.equal(states[24], after))
            self.assertTrue(torch.equal(states[23], blocks[23]))


class NoOracleInformationTest(unittest.TestCase):
    """The dtw path: build the manifest, cache the targets, train, all without distortion parameters."""

    FORBIDDEN = ("tempo_segments", "TempoWarp", "distortion_params", "src.preprocessing.distortion", "time_warp")

    def test_sources_never_mention_distortion_parameters(self):
        for path in ("src/utils/dtw_align.py", "scripts/cache_dtw_targets.py",
                     "scripts/build_cv_training_manifest.py", "scripts/build_cv_distorted_index.py"):
            tree = ast.parse((ROOT / path).read_text(encoding="utf-8"))
            docstrings = {id(node.body[0].value) for node in ast.walk(tree)
                          if isinstance(node, (ast.Module, ast.FunctionDef, ast.ClassDef))
                          and ast.get_docstring(node) is not None}
            for node in ast.walk(tree):
                if id(node) in docstrings:  # prose may name what is avoided
                    continue
                words = [getattr(node, k) for k in ("id", "attr", "arg", "module", "name")
                         if isinstance(getattr(node, k, None), str)]
                if isinstance(node, ast.Constant) and isinstance(node.value, str):
                    words.append(node.value)
                for word in words:
                    for term in self.FORBIDDEN:
                        self.assertNotIn(term, word, f"{path}: line {getattr(node, 'lineno', '?')}")

    def test_index_holds_no_distortion_columns(self):
        index = pd.read_csv(ROOT / "data/manifests/cv27_th_distorted_index.csv", nrows=5)
        self.assertEqual(list(index.columns),
                         ["clip_id", "severity", "n_samples", "distorted_path", "distorted_sha256"])

    def test_dataset_refuses_distortion_params_and_needs_the_cache(self):
        with tempfile.TemporaryDirectory() as folder:
            manifest = Path(folder) / "manifest.csv"
            pd.DataFrame({"utterance_id": ["a"], "severity": ["severe"]}).to_csv(manifest, index=False)
            with self.assertRaisesRegex(ValueError, "distortion_params"):
                DysarthricDataset(manifest, folder, layer=3, alignment="dtw", distortion_params="x.csv",
                                  mel_cache_dir=folder)
            with self.assertRaisesRegex(ValueError, "mel_cache_dir"):
                DysarthricDataset(manifest, folder, layer=3, alignment="dtw")

    def test_caching_and_training_open_no_parameter_file(self):
        opened, recording = [], [True]

        def hook(event, arguments):
            if recording[0] and event == "open" and isinstance(arguments[0], (str, bytes, os.PathLike)):
                opened.append(os.fsdecode(arguments[0]))

        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            (root / "emb").mkdir()
            rows, names = [], [f"clip{i}" for i in range(4)]
            for i, name in enumerate(names):
                clean = speech_like(0.8, seed=i)
                distorted, _ = distort(clean, seed=i)
                for kind, audio in (("clean", clean), ("severe", distorted)):
                    sf.write(root / f"{name}_{kind}.wav", audio, SR)
                rows.append({"utterance_id": name, "speaker_id": name, "clean_path": root / f"{name}_clean.wav",
                             "distorted_path": root / f"{name}_severe.wav", "severity": "severe"})
                np.save(root / "emb" / f"{name}_severe_layer03.npy",
                        np.random.default_rng(i).normal(size=(40, 1024)).astype(np.float32))
            pd.DataFrame(rows).to_csv(root / "manifest.csv", index=False)
            (root / "splits.json").write_text(json.dumps(
                {"splits": {"train": names[:2], "val": names[2:3], "test": names[3:]}}))
            cache = ["cache", "--feature", "logmel", "--manifest", str(root / "manifest.csv"), "--out-dir", folder]
            fit = ["train", "--alignment", "dtw", "--manifest", str(root / "manifest.csv"),
                   "--splits", str(root / "splits.json"), "--fixed-splits", "--embeddings-dir", str(root / "emb"),
                   "--mel-cache-dir", folder, "--layer", "3", "--num-epochs", "1", "--num-workers", "0",
                   "--device", "cpu", "--checkpoint-dir", str(root / "ckpt"), "--log-dir", str(root / "logs"),
                   "--best-checkpoint", str(root / "best.pt"), "--loss-curve", str(root / "loss.png")]
            sys.addaudithook(hook)  # cannot be removed, so it is switched off below
            try:
                with mock.patch.object(TempoWarp, "__init__", side_effect=AssertionError("oracle map used")), \
                        contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
                    with mock.patch.object(sys, "argv", cache):
                        cache_dtw_targets.main()
                    with mock.patch.object(sys, "argv", fit):
                        train.main()
            finally:
                recording[0] = False
            checkpoint = torch.load(root / "best.pt", map_location="cpu", weights_only=True)
            target = np.load(root / "dtw" / "clip0_severe.npy")
            frames = log_mel(sf.read(root / "clip0_severe.wav", dtype="float32")[0]).shape

        self.assertEqual(target.shape, frames)
        self.assertEqual(checkpoint["alignment"], "dtw")
        self.assertEqual(checkpoint["alignment_meta"]["feature"], "logmel")
        self.assertTrue(any(name.endswith("manifest.csv") for name in opened), "the audit hook saw nothing")
        self.assertEqual([name for name in opened if "distortion_params" in name], [])

    def test_trainer_refuses_distortion_params(self):
        with tempfile.TemporaryDirectory() as folder:
            manifest = Path(folder) / "manifest.csv"
            pd.DataFrame({"utterance_id": ["a"], "severity": ["severe"]}).to_csv(manifest, index=False)
            arguments = ["train", "--alignment", "dtw", "--manifest", str(manifest), "--mel-cache-dir", folder,
                         "--distortion-params", "data/manifests/cv27_th_distortion_params.csv", "--layer", "3",
                         "--checkpoint-dir", folder, "--log-dir", folder]
            with mock.patch.object(sys, "argv", arguments), self.assertRaisesRegex(ValueError, "distortion_params"):
                train.main()


if __name__ == "__main__":
    unittest.main()
