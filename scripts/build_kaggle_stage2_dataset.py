#!/usr/bin/env python3
"""Build the Kaggle Dataset folder for notebooks/kaggle_stage2.ipynb (Amendments 5 and 6).

Contents of <data root>/../kaggle/thai-dsr-cv27-stage2/ (audio and checkpoints: never commit it):
  cv27_clean_trainval_wavs.tar  clean_16k/*.wav for the 2,383 train and 305 validation clips
  mappers/                      best.pt of the Stage 1 dtw runs of layers 18 and 3
  hifigan/                      UNIVERSAL_V1: config.json, g_02500000, do_02500000
  files.sha256, SHA256SUMS, kaggle_dataset.json

No test clip and no distortion parameter goes in. The distorted wavs and the DTW targets come
from the dataset thai-dsr-cv27-dtw, attached next to this one.
"""

import argparse
import json
import shutil
import sys
import tarfile
from pathlib import Path

import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]
from build_kaggle_dtw_dataset import sha256  # noqa: E402
from src.training.finetune_vocoder_stage2 import load_config, load_start  # noqa: E402
from src.training.stage2 import ROLE, load_full_run  # noqa: E402
from src.utils.config import cv_data_root  # noqa: E402

NAME = "thai-dsr-cv27-stage2"
HIFIGAN_FILES = ("config.json", "g_02500000", "do_02500000")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", type=Path, default=None, help=f"default: <data root>/../kaggle/{NAME}")
    parser.add_argument("--runs", type=Path, default=None, help="default: <data root>/kaggle_runs/dtw_20261224/runs")
    parser.add_argument("--hifigan", type=Path, default=ROOT / "vendor/hifi-gan/checkpoints/UNIVERSAL_V1")
    args = parser.parse_args()
    root = cv_data_root()
    out, runs = args.out or root.parent / "kaggle" / NAME, args.runs or root / "kaggle_runs/dtw_20261224/runs"
    if out.exists():
        raise SystemExit(f"{out} exists: move it away first")
    missing = [name for name in HIFIGAN_FILES if not (args.hifigan / name).exists()]
    if missing:
        raise SystemExit(f"{args.hifigan} lacks {missing}: get UNIVERSAL_V1 from the link in the HiFi-GAN README")
    load_start(args.hifigan, load_config(args.hifigan), torch.device("cpu"))  # fails unless every weight matches

    index = pd.read_csv(ROOT / "data/manifests/cv27_th_clean_16k_index.csv")
    index = index[index["split"].isin(["train", "val"])].sort_values("clean_path")
    if index["split"].value_counts().to_dict() != {"train": 2383, "val": 305}:
        raise SystemExit(f"unexpected clips: {index['split'].value_counts().to_dict()}")
    for name in ("mappers", "hifigan"):
        (out / name).mkdir(parents=True)
    recorded = pd.read_csv(ROOT / "results/cv27_dtw_runs/checkpoints.csv").set_index("layer")
    for layer in ROLE:
        source = runs / f"cv27_layer{layer:02d}_dtw/best.pt"
        load_full_run(source, layer)
        if sha256(source) not in set(recorded.loc[layer].astype(str)):
            raise SystemExit(f"{source} differs from results/cv27_dtw_runs/checkpoints.csv")
        shutil.copyfile(source, out / f"mappers/cv27_layer{layer:02d}_dtw.pt")
    for name in HIFIGAN_FILES:
        shutil.copyfile(args.hifigan / name, out / "hifigan" / name)
    sums = []
    with tarfile.open(out / "cv27_clean_trainval_wavs.tar", "w") as tar:
        for row in index.itertuples():
            digest = sha256(root / row.clean_path)
            if digest != row.clean_sha256:
                raise SystemExit(f"{row.clean_path} differs from the frozen checksum")
            tar.add(root / row.clean_path, arcname=row.clean_path)
            sums.append((digest, row.clean_path))
    (out / "files.sha256").write_text("".join(f"{d}  {p}\n" for d, p in sums))
    (out / "kaggle_dataset.json").write_text(json.dumps({
        "name": NAME, "purpose": "Stage 2 vocoder fine-tuning (docs/ablation_plan.md, Amendments 5 and 6)",
        "layers": {str(layer): role for layer, role in ROLE.items()},
        "contains_test_clips": False, "contains_distortion_parameters": False}, indent=2) + "\n")
    files = sorted(p for p in out.rglob("*") if p.is_file())
    (out / "SHA256SUMS").write_text("".join(f"{sha256(p)}  {p.relative_to(out).as_posix()}\n" for p in files))
    print(f"wrote {out}: {len(index)} clean wavs, {sum(p.stat().st_size for p in files) / 1e9:.2f} GB")
    print(f"do_02500000 sha256 {sha256(out / 'hifigan/do_02500000')}")


if __name__ == "__main__":
    main()
