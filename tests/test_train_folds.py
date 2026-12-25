"""Speaker-disjoint folds for the out-of-fold mapper mels (Amendment 5)."""

import csv
import json
import unittest
from collections import Counter
from pathlib import Path

from scripts.build_train_folds import assign_folds

MANIFESTS = Path(__file__).resolve().parents[1] / "data/manifests"


class TrainFoldsTest(unittest.TestCase):
    def test_committed_folds(self):
        with open(MANIFESTS / "cv27_th_train_folds.csv") as handle:
            folds = {row["clip_id"]: int(row["fold"]) for row in csv.DictReader(handle)}
        with open(MANIFESTS / "cv27_th_speaker_split.csv") as handle:
            speaker = {row["clip_id"]: row["client_id"] for row in csv.DictReader(handle)}
        splits = json.loads((MANIFESTS / "cv27_th_splits.json").read_text())["splits"]
        self.assertEqual(set(folds), set(splits["train"]))
        self.assertEqual(folds, assign_folds({clip: speaker[clip] for clip in splits["train"]}))
        self.assertEqual(max(Counter(s for s, _ in {(speaker[c], f) for c, f in folds.items()}).values()), 1)
        self.assertFalse({speaker[c] for c in folds} & {speaker[c] for c in splits["val"] + splits["test"]})
        sizes = Counter(folds.values())
        self.assertEqual(set(sizes), set(range(5)))
        self.assertLess(max(sizes.values()) / min(sizes.values()), 1.1)


if __name__ == "__main__":
    unittest.main()
