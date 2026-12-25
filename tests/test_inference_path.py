"""Inference (src/inference/run.py) takes the distorted recording and nothing else (Amendment 5)."""

import builtins
import contextlib
import inspect
import io
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import numpy as np
import soundfile as sf
import torch

from src.inference import run
from src.utils import dtw_align, time_warp
from src.utils.mel import compute_mel

SR, HOP = 16000, 256


class FakeEncoder:
    def __init__(self):
        self.paths = []

    def encode(self, path):
        self.paths.append(str(path))
        return np.zeros((sf.info(path).frames // 320, 1024), dtype=np.float32)


class InferencePathTest(unittest.TestCase):
    def run_once(self, folder):
        folder = Path(folder)
        rng = np.random.default_rng(0)
        distorted = folder / "clip_severe.wav"
        sf.write(distorted, 0.1 * rng.normal(size=2 * SR), SR)
        sf.write(folder / "clip.wav", 0.1 * rng.normal(size=int(1.6 * SR)), SR)  # the clean clip, as bait
        (folder / "distortion_params.csv").write_text("clip_id,severity,tempo_segments\n")
        encoder, seen, read = FakeEncoder(), [], []

        def mapper(embedding):
            return torch.zeros(1, embedding.shape[1], 80)

        def vocoder(mel):
            seen.append(tuple(mel.shape))
            return torch.zeros(1, 1, mel.shape[2] * HOP)

        def forbidden(*args, **kwargs):
            raise AssertionError("inference must not align or un-warp")

        def spy(original):
            def call(file, mode="r", *args, **kwargs):
                if "r" in str(mode) and str(file).startswith(str(folder)):
                    read.append(Path(file).name)
                return original(file, mode, *args, **kwargs)
            return call

        read_audio = sf.read

        def spy_audio(file, *args, **kwargs):
            read.append(Path(file).name)
            return read_audio(file, *args, **kwargs)

        with mock.patch.object(dtw_align, "align", forbidden), mock.patch.object(dtw_align, "dtw_path", forbidden), \
                mock.patch.object(dtw_align.DTWMap, "__init__", forbidden), \
                mock.patch.object(time_warp.TempoWarp, "__init__", forbidden), \
                mock.patch.object(builtins, "open", spy(open)), mock.patch.object(sf, "read", spy_audio), \
                contextlib.redirect_stdout(io.StringIO()):
            output = run.reconstruct(str(distorted), str(folder / "out"), encoder, mapper, vocoder,
                                     SimpleNamespace(sampling_rate=22050), torch.device("cpu"))
        return distorted, encoder, seen, read, output

    def test_only_the_distorted_file_is_read_and_nothing_is_aligned(self):
        with tempfile.TemporaryDirectory() as folder:
            distorted, encoder, _, read, _ = self.run_once(folder)
            self.assertEqual(encoder.paths, [str(distorted)])
            self.assertEqual(set(read), {distorted.name})

    def test_the_vocoder_gets_the_mel_on_the_distorted_timeline(self):
        with tempfile.TemporaryDirectory() as folder:
            distorted, _, seen, _, output = self.run_once(folder)
            frames = compute_mel(sf.read(distorted, dtype="float32")[0], sr=SR).shape[1]
            self.assertEqual(seen, [(1, 80, frames)])
            self.assertEqual(sf.info(output).frames, frames * HOP)

    def test_no_argument_can_carry_clean_audio_or_a_time_map(self):
        self.assertEqual(list(inspect.signature(run.reconstruct).parameters),
                         ["wav_path", "output_dir", "encoder", "mapper", "hifigan", "hifigan_config", "device"])


if __name__ == "__main__":
    unittest.main()
