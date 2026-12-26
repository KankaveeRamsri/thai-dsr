"""Decision rule of the registered severe tests (scripts/dtw_severe_tests.py)."""

import sys
import unittest
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import dtw_severe_tests as severe  # noqa: E402


class DecisionTest(unittest.TestCase):
    def test_decisions(self):
        for diff, p, predicted, expected in [
                (-0.05, 0.01, "lower", "supported"), (0.05, 0.01, "lower", "contradicted"),
                (-0.05, 0.05, "lower", "not supported"), (-0.05, float("nan"), "lower", "not supported"),
                (-0.019, 0.001, "lower", "undetermined (seed 43)"), (0.03, 0.01, None, "above floor"),
                (-0.03, 0.01, None, "below floor"), (0.03, 0.2, None, "no difference shown")]:
            self.assertEqual(severe.decide(diff, p, predicted), expected)

    def test_families_match_the_plan(self):
        sizes = {name: len(pairs) for name, (_, _, pairs) in severe.FAMILIES.items()}
        self.assertEqual(sizes, {"H3": 4, "H4": 4, "H5": 6, "identity": 6})
        self.assertEqual(severe.FAMILIES["H3"][2][0], (3, 18))   # shallow - deep
        self.assertEqual(severe.FAMILIES["H4"][2][0], (18, 3))   # deep - shallow

    def test_cer_difference_is_a_corpus_rate(self):
        index = pd.Index(["a", "b", "c"], name="utterance_id")
        base = pd.DataFrame({"client_id": ["s1", "s1", "s2"], "cer_edits": [5, 5, 5], "cer_ref_len": [10, 30, 10]}, index)
        other = base.assign(cer_edits=[0, 5, 5])
        self.assertAlmostEqual(severe.paired(other, base, "cer", 50)[0], -5 / 50)


if __name__ == "__main__":
    unittest.main()
