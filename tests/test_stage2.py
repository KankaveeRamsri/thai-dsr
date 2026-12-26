"""Stage 2 training pairs and vocoder fine-tuning (Amendments 5 and 6), on synthetic data only."""

import csv
import json
import tempfile
import unittest
from collections import Counter
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import numpy as np
import pandas as pd
import torch

from src.training import finetune_vocoder_stage2 as vocoder
from src.training import stage2
from src.utils.config import load_yaml_config, DEFAULT_TRAIN_CONFIG_PATH
from src.utils.dtw_align import DTWMap

MODEL_CONFIG = {"mapper": {"architecture": "bilstm", "input_dim": 6, "lstm_hidden_size": 4, "lstm_num_layers": 2,
                           "dropout": 0.1, "projection_hidden_dim": 5, "mel_dim": 80, "input_norm": True}}


class ScheduleTest(unittest.TestCase):
    def checkpoint(self, losses, best_epoch):
        return {"best_epoch": best_epoch, "val_losses": losses, "train_config": {"optim": {"learning_rate": 1e-3}}}

    def test_replay(self):
        # best at epoch 2, then 6 epochs without improvement: the rate drops from epoch 9
        losses = [1.0, 0.9] + [0.95] * 6 + [0.8, 0.7]
        self.assertEqual(stage2.replay_schedule(self.checkpoint(losses, 10)), (10, 9))
        self.assertEqual(stage2.replay_schedule(self.checkpoint(losses, 9)), (9, 9))
        self.assertEqual(stage2.replay_schedule(self.checkpoint(losses[:2], 2)), (2, None))

    def test_roles(self):
        self.assertEqual(stage2.ROLE[18], "confirmatory")
        self.assertTrue(stage2.ROLE[3].startswith("exploratory"))
        self.assertEqual(set(stage2.ROLE), {3, 18})


class FoldsTest(unittest.TestCase):
    def test_fold_splits_keep_speakers_apart_and_cover_every_clip_once(self):
        splits = json.loads(stage2.SPLITS_PATH.read_text(encoding="utf-8"))["splits"]
        with open(stage2.SPLITS_PATH.with_name("cv27_th_speaker_split.csv"), encoding="utf-8") as handle:
            speaker = {row["clip_id"]: row["client_id"] for row in csv.DictReader(handle)}
        folds, held_out = stage2.load_folds(), Counter()
        for fold in range(stage2.N_FOLDS):
            part = stage2.fold_splits(splits, folds, fold)
            outside = [clip for clip in splits["train"] if clip not in set(part["train"])]
            self.assertFalse({speaker[c] for c in part["train"]} & {speaker[c] for c in part["val"] + part["test"]})
            self.assertTrue(set(outside) <= set(part["val"]))
            held_out.update(outside)
        self.assertEqual(held_out, Counter(splits["train"]))

    def test_train_fold_uses_its_clips_and_the_replayed_rate(self):
        rng = np.random.default_rng(0)
        items = [(torch.from_numpy(rng.normal(size=(12, 6)).astype(np.float32)), torch.zeros(12, 80)) for _ in range(8)]

        class Data:
            manifest = pd.DataFrame({"utterance_id": [f"c{i}" for i in range(8)]})
            used = Counter()

            def __len__(self):
                return 8

            def __getitem__(self, index):
                self.used[index] += 1
                return items[index]

        train_config = load_yaml_config(DEFAULT_TRAIN_CONFIG_PATH)
        checkpoint = {"train_config": train_config, "model_config": MODEL_CONFIG}
        splits = {"train": [f"c{i}" for i in range(5)], "val": ["c5", "c6"], "test": ["c7"]}
        rates, build = [], stage2.build_optimizer

        def spy(model, config):
            optimizer = build(model, config)
            optimizer.register_step_pre_hook(lambda opt, *_: rates.append(opt.param_groups[0]["lr"]))
            return optimizer

        data = Data()
        with mock.patch.object(stage2, "build_optimizer", spy), mock.patch("builtins.print"):
            payload, _ = stage2.train_fold(data, splits, checkpoint, 18, 3, 3, torch.device("cpu"))
        self.assertEqual(set(data.used), {0, 1, 2, 3, 4})          # never the held-out side
        np.testing.assert_allclose(rates, [1e-3] * 4 + [1e-4] * 2)  # 2 batches per epoch
        self.assertEqual(payload["input_norm"]["clip_ids_sha256"], stage2.clip_ids_sha256(splits["train"]))


class UnwarpTest(unittest.TestCase):
    def test_unwarp_inverts_warp(self):
        warp = DTWMap([0, 1, 3, 4, 5, 6], [0, 2, 3, 4, 6, 7])
        frames = np.linspace(0, 1, 7)[:, None].astype(np.float32)
        np.testing.assert_allclose(warp.unwarp_frames(warp.warp_frames(frames)), frames, atol=0.05)
        self.assertEqual(warp.unwarp_frames(np.zeros((8, 80), np.float32)).shape, (7, 80))
        with self.assertRaises(ValueError):
            warp.unwarp_frames(np.zeros((7, 80), np.float32))


def write_pairs(folder, n_train=5, n_val=2):
    """Mels whose value is the frame index / 1000 and waveforms whose value is the sample's frame / 1000."""
    folder, frames = Path(folder), 40
    (folder / "wav22").mkdir(parents=True)
    for split, count in (("train", n_train), ("val", n_val)):
        (folder / "mels" / split).mkdir(parents=True)
        for i in range(count):
            index = np.arange(frames + i)
            np.save(folder / "mels" / split / f"{split}{i}.npy", np.repeat(index[:, None] / 1000, 80, 1).astype(np.float32))
            np.save(folder / "wav22" / f"{split}{i}.npy", np.repeat(index / 1000, 256).astype(np.float32))


class PairsTest(unittest.TestCase):
    def test_batches_are_aligned_repeatable_and_cover_an_epoch(self):
        with tempfile.TemporaryDirectory() as folder:
            write_pairs(folder)
            pairs, again = vocoder.Pairs(folder, "train"), vocoder.Pairs(folder, "train")
            for step in range(6):
                mel, wave, epoch = pairs.batch(step, size=2)
                self.assertEqual((tuple(mel.shape), tuple(wave.shape), epoch), ((2, 80, 32), (2, 8192), step // 2))
                torch.testing.assert_close(wave.reshape(2, 32, 256).mean(-1), mel[:, 0])
                self.assertTrue(torch.equal(mel, again.batch(step, size=2)[0]))
            self.assertFalse(torch.equal(pairs.batch(0, size=4)[0], pairs.batch(1, size=4)[0]))

    def test_registered_settings(self):
        self.assertEqual((vocoder.STEPS, vocoder.VAL_EVERY, vocoder.BATCH, vocoder.SEGMENT_FRAMES * vocoder.HOP,
                          vocoder.LR_G, vocoder.LR_D, vocoder.LR_DECAY, vocoder.MEL_WEIGHT, vocoder.LOSS_FMAX, vocoder.SEED),
                         (10_000, 1_000, 16, 8192, 1e-4, 2e-4, 0.999, 45, 8000, 42))


class Bias(torch.nn.Module):
    """Stand-in generator: a learned gain and offset, one output sample block per frame."""

    def __init__(self):
        super().__init__()
        self.gain, self.offset = torch.nn.Parameter(torch.tensor(0.5)), torch.nn.Parameter(torch.tensor(0.1))

    def forward(self, mel):
        return (self.gain * mel[:, :1] + self.offset).repeat_interleave(256, dim=-1)


class Critic(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.conv = torch.nn.Conv1d(1, 2, 9, 4)

    def forward(self, real, fake):
        a, b = self.conv(real), self.conv(fake)
        return [a.flatten(1)], [b.flatten(1)], [[a]], [[b]]


class TrainLoopTest(unittest.TestCase):
    """The loop around the models: selection, resume and the step-0 rule."""

    def run_loop(self, folder, out, validation, stop_at=None):
        def start(*_):
            torch.manual_seed(0)
            return Bias(), Critic(), Critic()

        args = SimpleNamespace(device="cpu", smoke_steps=0, pairs=Path(folder), pretrained=Path(folder), out=Path(out), deadline=0)
        original, calls = vocoder.train_step, []

        def step(*a):
            calls.append(1)
            if stop_at and len(calls) == stop_at:
                args.deadline = 1  # in the past: stop after this step
            return original(*a)

        config = SimpleNamespace(sampling_rate=22050, n_fft=1024, hop_size=256, win_size=1024, num_mels=80)
        (Path(folder) / "config.json").write_text("{}")
        with mock.patch.multiple(vocoder, STEPS=6, VAL_EVERY=2, BATCH=2, load_start=start, train_step=step,
                                 load_config=lambda _: config, validate=lambda *_: next(validation)), \
                mock.patch.object(vocoder.Pairs, "batch", lambda self, s, _b=vocoder.Pairs.batch: _b(self, s, size=2)), \
                mock.patch("builtins.print"):
            vocoder.train(args)

    def test_resume_continues_exactly(self):
        with tempfile.TemporaryDirectory() as folder:
            pairs = Path(folder) / "pairs"
            write_pairs(pairs)
            self.run_loop(pairs, Path(folder) / "a", iter([4.0, 3.0, 2.0, 1.0]))
            values = iter([4.0, 3.0, 2.0, 1.0])
            with self.assertRaises(SystemExit) as stopped:
                self.run_loop(pairs, Path(folder) / "b", values, stop_at=3)
            self.assertEqual(stopped.exception.code, stage2.INCOMPLETE)
            self.run_loop(pairs, Path(folder) / "b", values)
            states = [torch.load(Path(folder) / run / "g_00000006", weights_only=True)["generator"] for run in "ab"]
            for name in states[0]:
                self.assertTrue(torch.equal(states[0][name], states[1][name]), name)
            self.assertFalse((Path(folder) / "b/resume_state.pt").exists())
            self.assertEqual(*[(Path(folder) / run / "history.csv").read_text() for run in "ab"])

    def test_lowest_validation_error_is_kept(self):
        with tempfile.TemporaryDirectory() as folder:
            pairs, out = Path(folder) / "pairs", Path(folder) / "out"
            write_pairs(pairs)
            self.run_loop(pairs, out, iter([4.0, 3.0, 2.0, 2.0]))
            self.assertEqual([p.name for p in out.glob("g_*")], ["g_00000004"])
            self.assertEqual(json.loads((out / "result.json").read_text())["best_step"], 4)

    def test_step_zero_can_win(self):
        with tempfile.TemporaryDirectory() as folder:
            pairs, out = Path(folder) / "pairs", Path(folder) / "out"
            write_pairs(pairs)
            self.run_loop(pairs, out, iter([1.0, 3.0, 2.0, 1.0]))
            self.assertEqual(list(out.glob("g_*")), [])
            self.assertFalse(json.loads((out / "result.json").read_text())["stage2_system"])


if __name__ == "__main__":
    unittest.main()
