"""The registered Stage 2 layer rule, and severity-by-severity ASR runs."""

import tempfile
import unittest
from pathlib import Path

import pandas as pd

from scripts.evaluate_asr import already_scored
from scripts.select_stage2_layer import select


def chosen(cer, similarity):
    table = select(pd.DataFrame({"layer": [3, 6, 9], "cer": cer, "spk_sim_other": similarity}))
    return int(table.loc[table["chosen"], "layer"].iloc[0])


class SelectTest(unittest.TestCase):
    def test_lowest_cer_wins_when_no_other_layer_is_close(self):
        self.assertEqual(chosen([0.70, 0.60, 0.65], [0.3, 0.1, 0.2]), 6)

    def test_speaker_similarity_decides_within_the_margin(self):
        self.assertEqual(chosen([0.62, 0.60, 0.63], [0.25, 0.20, 0.90]), 3)

    def test_exact_tie_goes_to_the_lower_layer(self):
        self.assertEqual(chosen([0.61, 0.60, 0.60], [0.2, 0.2, 0.2]), 3)


class AlreadyScoredTest(unittest.TestCase):
    def test_severe_only_file_does_not_hide_the_other_severities(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "asr_metrics.csv"
            severe, mild = [("a", "severe", None)], [("a", "mild", None)]
            self.assertFalse(already_scored(path, severe))
            pd.DataFrame({"utterance_id": ["a"], "severity": ["severe"]}).to_csv(path, index=False)
            self.assertTrue(already_scored(path, severe))
            self.assertFalse(already_scored(path, mild + severe))


if __name__ == "__main__":
    unittest.main()
