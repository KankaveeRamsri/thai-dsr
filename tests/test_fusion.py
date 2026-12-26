"""Fusion mapper on two layers of the distorted audio (docs/fusion_plan.md): synthetic data only."""

import json
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import soundfile as sf
import torch

from src.inference.run import load_mapper
from src.models.encoder import Wav2Vec2ContentEncoder
from src.training.dataset import DysarthricDataset, load_layers
from src.training.input_norm import check_reference_stats, compute_train_input_stats
from src.training import fusion
from src.training.train import INCOMPLETE
from src.utils.config import layer_label, normalize_layer

REPO = Path(__file__).resolve().parents[1]
FUSION_PARAMETERS = fusion.N_PARAMETERS


def _make_data(root, with_test=True):
    rng = np.random.default_rng(0)
    rows, ids = [], [f"utt{i}" for i in range(8)]
    for i, uid in enumerate(ids):
        if i >= 6 and not with_test:
            continue
        sf.write(root / f"{uid}.wav", (0.1 * rng.standard_normal(8000)).astype(np.float32), 16000)
        for layer in (3, 18):
            np.save(root / f"{uid}_severe_layer{layer:02d}.npy",
                    (layer * rng.standard_normal((25, 1024)) + layer).astype(np.float32))
        rows.append({"utterance_id": uid, "speaker_id": f"s{i}", "clean_path": str(root / f"{uid}.wav"),
                     "distorted_path": str(root / f"{uid}.wav"), "severity": "severe",
                     "transcript": "", "duration_sec": 0.5})
    pd.DataFrame(rows).to_csv(root / "manifest.csv", index=False)
    splits = {"train": ids[:4], "val": ids[4:6], "test": ids[6:]}
    (root / "splits.json").write_text(json.dumps({"splits": splits}))
    return splits


def _train(root, run, layers, epochs=1, extra=(), expect=0):
    out = root / run
    cmd = [sys.executable, "-m", "src.training.train", "--layers", *map(str, layers),
           "--manifest", str(root / "manifest.csv"), "--splits", str(root / "splits.json"),
           "--fixed-splits", "--embeddings-dir", str(root), "--num-epochs", str(epochs), "--preload",
           "--device", "cpu", "--num-workers", "0", "--skip-test",
           "--checkpoint-dir", str(out), "--log-dir", str(out),
           "--best-checkpoint", str(out / "best.pt"), "--loss-curve", str(out / "loss.png"),
           "--save-latest", str(out / "latest.pt"), "--auto-resume", *extra]
    result = subprocess.run(cmd, cwd=REPO, capture_output=True, text=True)
    if result.returncode != expect:
        raise AssertionError(f"exit {result.returncode}\n" + result.stdout[-2000:] + result.stderr[-2000:])
    return result.stdout


def _load(path):
    return torch.load(path, map_location="cpu", weights_only=True)


class LayerSpecTest(unittest.TestCase):
    def test_single_layer_stays_an_int_and_order_is_kept(self):
        self.assertEqual(normalize_layer(9), 9)
        self.assertEqual(normalize_layer([9]), 9)
        self.assertEqual(normalize_layer([18, 3]), (18, 3))
        self.assertEqual((layer_label(3), layer_label((3, 18)), layer_label([18, 18])), ("03", "03-18", "18-18"))
        for bad in ([], 25, [3, -1]):
            with self.assertRaises(ValueError):
                normalize_layer(bad)


class FusionInputTest(unittest.TestCase):
    def test_halves_are_the_layers_in_order_and_controls_are_duplicates(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            _make_data(root)
            def item(layer):
                return DysarthricDataset(root / "manifest.csv", root, layer=layer)[0][0]
            l3, l18, fused = item(3), item(18), item((3, 18))
            self.assertEqual(tuple(fused.shape), (l3.shape[0], 2048))
            self.assertTrue(torch.equal(fused, torch.cat([l3, l18], dim=1)))
            self.assertTrue(torch.equal(item((3, 3)), torch.cat([l3, l3], dim=1)))
            self.assertTrue(torch.equal(item((18, 18)), torch.cat([l18, l18], dim=1)))
            np.testing.assert_array_equal(load_layers(root, "utt0_severe", 3), np.load(root / "utt0_severe_layer03.npy"))

    def test_each_half_has_the_statistics_of_its_single_layer(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            splits = _make_data(root)
            def stats(layer):
                return compute_train_input_stats(DysarthricDataset(root / "manifest.csv", root, layer=layer), splits, layer)
            (m3, s3, _), (m18, s18, _), (mean, std, meta) = stats(3), stats(18), stats((3, 18))
            self.assertTrue(torch.equal(mean, torch.cat([m3, m18])))
            self.assertTrue(torch.equal(std, torch.cat([s3, s18])))
            self.assertEqual(meta["layer"], [3, 18])
            reference = {"layer03_mean": m3.numpy(), "layer03_std": s3.numpy(),
                         "layer18_mean": m18.numpy(), "layer18_std": s18.numpy()}
            self.assertEqual(check_reference_stats(mean, std, (3, 18), reference), 0.0)
            with self.assertRaises(ValueError):  # halves in the wrong order
                check_reference_stats(mean, std, (18, 3), reference)
            with self.assertRaises(ValueError):
                check_reference_stats(mean, std * 1.01, (3, 18), reference)

    def test_stored_reference_statistics(self):
        with np.load(REPO / "results/cv27_dtw_runs/input_stats_layers03_18.npz") as stored:
            meta = json.loads(str(stored["meta"]))
            for layer in ("layer03", "layer18"):
                self.assertEqual(stored[f"{layer}_mean"].shape, (1024,))
                self.assertGreater(float(stored[f"{layer}_std"].min()), 0)
                self.assertEqual((meta[layer]["split"], meta[layer]["n_clips"]), ("train", 2383))

    def test_encoder_reads_one_file_and_concatenates_its_layers(self):
        states = [torch.full((1, 7, 1024), float(i)) for i in range(25)]
        encoder = Wav2Vec2ContentEncoder.__new__(Wav2Vec2ContentEncoder)
        encoder.layer, encoder.device, paths = (3, 18), "cpu", []
        encoder._load_audio = lambda path: paths.append(path) or np.zeros(16000, dtype=np.float32)
        encoder.feature_extractor = lambda audio, **_: SimpleNamespace(input_values=torch.zeros(1, len(audio)))
        encoder.model = lambda values, **_: SimpleNamespace(hidden_states=states, last_hidden_state=states[-1])
        output = encoder.encode("distorted.wav")
        self.assertEqual((output.shape, paths), ((7, 2048), ["distorted.wav"]))
        self.assertTrue((output[:, :1024] == 3).all() and (output[:, 1024:] == 18).all())
        encoder.layer = 3
        self.assertEqual(encoder.encode("distorted.wav").shape, (7, 1024))


class FusionTrainingTest(unittest.TestCase):
    def test_same_size_and_start_for_all_three_and_no_test_loss(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            _make_data(root, with_test=False)  # as on Kaggle: the manifest holds no test clip
            hashes = set()
            for run, layers in (("F", (3, 18)), ("D3", (3, 3)), ("D18", (18, 18))):
                log = _train(root, run, layers)
                self.assertNotIn("test loss", log.lower())
                best = _load(root / run / "best.pt")
                hashes.add(best["init_sha256"])
                self.assertEqual(best["model_config"]["mapper"]["input_dim"], 2048)
                self.assertEqual(best["train_config"]["data"]["layer"], list(layers))
                model = load_mapper(root / run / "best.pt", torch.device("cpu"), REPO / "configs/model.yaml",
                                    REPO / "configs/train.yaml", layer=list(layers))
                self.assertEqual(sum(p.numel() for p in model.parameters()), FUSION_PARAMETERS)
            self.assertEqual(len(hashes), 1)
            for wrong in (3, (18, 3), (3, 3)):
                with self.assertRaises(ValueError):
                    load_mapper(root / "F" / "best.pt", torch.device("cpu"), REPO / "configs/model.yaml",
                                REPO / "configs/train.yaml", layer=wrong)

    def test_deadline_stops_cleanly_and_resume_equals_an_uninterrupted_run(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            _make_data(root, with_test=False)
            log = _train(root, "late", (3, 18), extra=("--deadline", str(time.time() - 1)), expect=INCOMPLETE)
            self.assertIn("Out of time before epoch 1", log)
            _train(root, "full", (3, 18), epochs=2)
            _train(root, "split", (3, 18), epochs=1)
            log = _train(root, "split", (3, 18), epochs=2, extra=("--deadline", str(time.time() - 1)), expect=INCOMPLETE)
            self.assertIn("Out of time before epoch 2", log)
            self.assertEqual(_load(root / "split" / "latest.pt")["epoch"], 1)
            self.assertIn("at epoch 2", _train(root, "split", (3, 18), epochs=2))
            full, resumed = _load(root / "full" / "latest.pt"), _load(root / "split" / "latest.pt")
            self.assertEqual((resumed["val_losses"], resumed["init_sha256"]), (full["val_losses"], full["init_sha256"]))
            for name, tensor in full["model_state_dict"].items():
                self.assertTrue(torch.equal(tensor, resumed["model_state_dict"][name]), name)
            # All epochs done but the session died before the end: the rerun only finishes up.
            self.assertIn("Training complete", _train(root, "split", (3, 18), epochs=2))


class KaggleHelpersTest(unittest.TestCase):
    def test_models_and_run_names(self):
        self.assertEqual(list(fusion.MODELS.items()), [("F", (3, 18)), ("D3", (3, 3)), ("D18", (18, 18))])
        self.assertEqual([fusion.run_name(name) for name in fusion.MODELS],
                         ["cv27_layer03-18_dtw", "cv27_layer03-03_dtw", "cv27_layer18-18_dtw"])

    def test_projection_uses_measured_speed_and_leaves_out_the_first_epoch(self):
        line = "epoch {} time {}s (train {}s) train_loss=1.0 val_loss=1.0"
        lines = [(100.0, "start"), (150.0, line.format(1, 30.0, 25.0)),   # start-up 20 s, slow first epoch
                 (163.0, line.format(2, 12.0, 10.0)), (176.0, line.format(3, 12.0, 10.0))]
        speed = fusion.measure_epochs(lines, n_train=400, n_val=80)
        self.assertAlmostEqual(speed["train_s_per_clip"], 0.025)
        self.assertAlmostEqual(speed["val_s_per_clip"], 0.025)
        self.assertAlmostEqual(speed["save_s_per_epoch"], 1.0)
        self.assertAlmostEqual(speed["startup_s"], 20.0)
        epoch_s, hours = fusion.project_model(speed, 480)
        self.assertAlmostEqual(epoch_s, 0.025 * 2688)
        self.assertAlmostEqual(hours, (50 * (67.2 + 1) + 20 * 2688 / 480) / 3600)
        with self.assertRaises(ValueError):
            fusion.measure_epochs(lines[:2], 400, 80)

    def test_a_smoke_or_wrong_model_does_not_pass_as_finished(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            _make_data(root, with_test=False)
            _train(root, "D3", (3, 3))
            best, latest = _load(root / "D3" / "best.pt"), _load(root / "D3" / "latest.pt")
            with self.assertRaisesRegex(ValueError, "train clips.*DTW targets.*epochs"):
                fusion.check_finished("D3", best, latest, {})
            best["input_norm"]["n_clips"], best["alignment"], best["alignment_meta"] = 2383, "dtw", {}
            latest["epoch"], latest["val_losses"] = 50, latest["val_losses"] + [99.0] * 49
            self.assertEqual(fusion.check_finished("D3", best, latest, {})["best_epoch"], 1)
            with self.assertRaisesRegex(ValueError, "layers"):
                fusion.check_finished("F", best, latest, {})

    def test_notebook_compiles_and_uses_the_planned_settings(self):
        notebook = json.loads((REPO / "notebooks/kaggle_fusion.ipynb").read_text())
        source = "\n".join("".join(cell["source"]) for cell in notebook["cells"] if cell["cell_type"] == "code")
        compile(source, "kaggle_fusion.ipynb", "exec")
        self.assertRegex(source, r'REF = "[0-9a-f]{40}"')
        self.assertIn("--skip-test", source)
        self.assertIn('DATASET_NAME = "thai-dsr-cv27-dtw"', source)
        self.assertTrue(all(not cell.get("outputs") for cell in notebook["cells"]))


if __name__ == "__main__":
    unittest.main()
