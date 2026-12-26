#!/usr/bin/env python3
"""Which of our clips did the frozen encoder see when it was fine-tuned?

Compares our split with the published Common Voice 7.0 split lists of airesearch/wav2vec2-large-xlsr-53-th
(docs/probing_plan.md). Clips by id, sentences after normalize_thai, speakers through the clip ids: a speaker
counts as seen when any of their clips in the Common Voice 27.0 release is in the encoder's training list.
The test split was added for the sensitivity analysis of Amendment 10 (docs/ablation_plan.md); the probes never
used it. Writes results/cv27_probing/encoder_overlap.{csv,json} and the per-clip flags {val,test}_in_encoder_train.csv.
"""

import hashlib
import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.evaluation.thai_text import normalize_thai  # noqa: E402
from src.utils.config import cv_data_root  # noqa: E402

OUT = ROOT / "results/cv27_probing"
COMMIT = "2205f8bdc8ad8f74e2a4968abe1e77f37dc43c83"
SOURCE = f"https://raw.githubusercontent.com/vistec-AI/wav2vec2-large-xlsr-53-th/{COMMIT}/notebooks/artifacts/"


def main():
    data = cv_data_root().parent
    folder, release = data / "downloads/vistec_cv7_splits", data / "cv-corpus-27.0-2026-09-11/th/validated.tsv"
    lists, files = {}, {}
    for name in ("train", "dev", "test"):
        path = folder / f"{name}_cleaned.tsv"
        lists[name] = pd.read_csv(path, sep="\t", quoting=3)
        files[path.name] = {"url": SOURCE + path.name, "bytes": path.stat().st_size, "rows": len(lists[name]),
                            "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}
    clips = {name: set(frame["path"].str.removesuffix(".mp3")) for name, frame in lists.items()}
    seen_sentences = set(lists["train"]["sentence"].astype(str).map(normalize_thai))
    everyone = pd.read_csv(release, sep="\t", quoting=3, usecols=["client_id", "path"], low_memory=False)
    seen_speakers = set(everyone.loc[everyone["path"].str.removesuffix(".mp3").isin(clips["train"]), "client_id"])

    ours = pd.read_csv(ROOT / "data/manifests/cv27_th_speaker_split.csv", usecols=["clip_id", "client_id", "split", "sentence"])
    ours["in_encoder_train"] = ours["clip_id"].isin(clips["train"])
    ours["in_encoder_dev"], ours["in_encoder_test"] = (ours["clip_id"].isin(clips[n]) for n in ("dev", "test"))
    ours["sentence_in_encoder_train"] = ours["sentence"].map(normalize_thai).isin(seen_sentences)
    ours["speaker_in_encoder_train"] = ours["client_id"].isin(seen_speakers)
    rows = []
    for split, part in ours.groupby("split"):
        flags = [c for c in ours if c.startswith("in_") or c.endswith("_encoder_train")]
        unseen = part[~part["in_encoder_train"]]
        rows.append({"split": split, "clips": len(part), **{c: int(part[c].sum()) for c in dict.fromkeys(flags)},
                     "speakers": part["client_id"].nunique(),
                     "speakers_seen": part.loc[part["speaker_in_encoder_train"], "client_id"].nunique(),
                     "clips_not_in_train_list": len(unseen), "their_speakers": unseen["client_id"].nunique(),
                     "their_sentences_seen": int(unseen["sentence_in_encoder_train"].sum())})
    table = pd.DataFrame(rows)
    OUT.mkdir(parents=True, exist_ok=True)
    table.to_csv(OUT / "encoder_overlap.csv", index=False)
    for split, columns in (("val", []), ("test", ["speaker_in_encoder_train"])):
        ours[ours["split"] == split][["clip_id", "in_encoder_train", "sentence_in_encoder_train", *columns]].to_csv(
            OUT / f"{split}_in_encoder_train.csv", index=False)
    (OUT / "encoder_overlap.json").write_text(json.dumps({"encoder": "airesearch/wav2vec2-large-xlsr-53-th",
                                                          "commit": COMMIT, "files": files}, indent=2) + "\n")
    print(table.T.to_string())


if __name__ == "__main__":
    main()
