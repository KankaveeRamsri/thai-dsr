#!/usr/bin/env python3
"""Build the Kaggle Dataset folder for notebooks/kaggle_ablation.ipynb (--alignment dtw).

Contents of <data root>/../kaggle/thai-dsr-cv27-dtw/ (audio: never commit it):
  cv27_distorted_severe_wavs.tar  distorted/severe/*.wav, the 2,996 clips the trainer reads
  cv27_mel_dtw.tar                mel_cache/dtw/*.npy and dtw_meta.json
  layers_reference.npz            layers 3/6/9/12/18/24 of 12 severe test clips, extracted on
                                  the Mac (reference check for every layer)
  meta/                           the four manifests, equal to data/manifests/ in the repo
  files.sha256, SHA256SUMS, kaggle_dataset.json

No distortion parameters and no tempo targets go in, so the notebook cannot
read them (docs/ablation_plan.md, Amendment 4).
"""

import argparse
import hashlib
import json
import random
import shutil
import tarfile
from pathlib import Path
import sys

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.utils.config import cv_data_root  # noqa: E402

NAME = "thai-dsr-cv27-dtw"
LAYERS = (3, 6, 9, 12, 18, 24)
MANIFESTS = ("cv27_th_speaker_split.csv", "cv27_th_splits.json", "cv27_th_distorted_index.csv",
             "cv27_th_clean_16k_index.csv")
N_REFERENCE = 12


def sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 24), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", type=Path, default=None, help=f"default: <data root>/../kaggle/{NAME}")
    parser.add_argument("--reference-embeddings", type=Path, default=None,
                        help="default: <data root>/embeddings_test_layers")
    args = parser.parse_args()
    root = cv_data_root()
    out = args.out or root.parent / "kaggle" / NAME
    if out.exists():
        raise SystemExit(f"{out} exists: move it away first")

    index = pd.read_csv(ROOT / "data/manifests/cv27_th_distorted_index.csv")
    index = index[index["severity"] == "severe"].sort_values("distorted_path")
    dtw = root / "mel_cache" / "dtw"
    targets = [dtw / f"{clip}_severe.npy" for clip in index["clip_id"]]
    missing = [t.name for t in targets if not t.exists()]
    if missing:
        raise SystemExit(f"{len(missing)} dtw target(s) missing, e.g. {missing[0]}: run scripts/cache_dtw_targets.py")

    (out / "meta").mkdir(parents=True)
    sums = []
    with tarfile.open(out / "cv27_distorted_severe_wavs.tar", "w") as tar:
        for row in index.itertuples():
            digest = sha256(root / row.distorted_path)
            if digest != row.distorted_sha256:
                raise SystemExit(f"{row.distorted_path} differs from the frozen checksum")
            tar.add(root / row.distorted_path, arcname=row.distorted_path)
            sums.append((digest, row.distorted_path))
    with tarfile.open(out / "cv27_mel_dtw.tar", "w") as tar:
        for path in [dtw / "dtw_meta.json", *targets]:
            tar.add(path, arcname=f"mel_cache/dtw/{path.name}")
            sums.append((sha256(path), f"mel_cache/dtw/{path.name}"))
    (out / "files.sha256").write_text("".join(f"{d}  {p}\n" for d, p in sums))

    test = sorted(json.loads((ROOT / "data/manifests/cv27_th_splits.json").read_text())["splits"]["test"])
    clips = [f"{clip}_severe" for clip in sorted(random.Random(42).sample(test, N_REFERENCE))]
    folder = args.reference_embeddings or root / "embeddings_test_layers"
    arrays = {f"{clip}_layer{layer:02d}": np.load(folder / f"{clip}_layer{layer:02d}.npy")
              for clip in clips for layer in LAYERS}
    meta = {"layers": LAYERS, "clips": clips, "wav": {clip: f"distorted/severe/{clip}.wav" for clip in clips},
            "definition": "hidden_states index; 24 is last_hidden_state (after the final LayerNorm)",
            "made_with": "src/preprocessing/extract_embedding.py on the Mac CPU, fp32, transformers 4.57.6"}
    np.savez(out / "layers_reference.npz", meta=np.array(json.dumps(meta)), **arrays)

    for name in MANIFESTS:
        shutil.copyfile(ROOT / "data/manifests" / name, out / "meta" / name)
    (out / "kaggle_dataset.json").write_text(json.dumps({
        "name": NAME, "purpose": "layer ablation with DTW targets (docs/ablation_plan.md, Amendment 4)",
        "dtw": json.loads((dtw / "dtw_meta.json").read_text()),
        "contains_distortion_parameters": False}, indent=2) + "\n")
    files = sorted(p for p in out.rglob("*") if p.is_file())
    (out / "SHA256SUMS").write_text("".join(f"{sha256(p)}  {p.relative_to(out).as_posix()}\n" for p in files))
    total = sum(p.stat().st_size for p in out.rglob("*") if p.is_file())
    print(f"wrote {out}: {len(index)} wavs, {len(targets)} dtw targets, {total / 1e9:.2f} GB")


if __name__ == "__main__":
    main()
