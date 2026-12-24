#!/usr/bin/env python3
"""Cache DTW-aligned training targets: the clean mel on the distorted timeline.

Reads audio only. For every row of the training manifest with the requested
severity it aligns the clean and the distorted clip with src/utils/dtw_align.py
and writes <out-dir>/dtw/<utterance_id>_<severity>.npy, (T_distorted, 80), plus
dtw_meta.json (feature type, settings, versions). No distortion parameter is
read; see docs/ablation_plan.md, Amendment 4. The feature type was chosen on the
validation split by scripts/diagnose_dtw_alignment.py.

Existing files are kept if dtw_meta.json matches, so an interrupted run resumes.
Default out-dir: <data root>/mel_cache (outside the repository).
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import transformers

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.preprocessing.extract_embedding import extract_all_hidden_states, load_audio, load_model  # noqa: E402
from src.utils.config import cv_data_root  # noqa: E402
from src.utils.dtw_align import FEATURE_TYPES, SETTINGS, align, feature_layer, w2v_to_mel_grid  # noqa: E402
from src.utils.mel import compute_mel  # noqa: E402

MANIFEST_COLUMNS = ["utterance_id", "clean_path", "distorted_path", "severity"]
SAMPLE_RATE = 16000


def dtw_target(clean_path, distorted_path, feature, encode=None):
    """(T_distorted, 80) clean mel aligned to the distorted clip, from the two wavs only.

    ``encode(path)`` returns the ``(T, D)`` wav2vec2 states of the feature's layer
    (not needed for log-mel).
    """
    paths = (clean_path, distorted_path)
    mels = [compute_mel(load_audio(p), sr=SAMPLE_RATE).T.astype(np.float32) for p in paths]
    features = mels if feature_layer(feature) is None else [
        w2v_to_mel_grid(encode(p), len(mel)) for p, mel in zip(paths, mels)]
    target = align(*features, feature).warp_frames(mels[0])
    assert target.shape == mels[1].shape
    return target


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--feature", choices=FEATURE_TYPES, required=True)
    parser.add_argument("--manifest", type=Path, default=None, help="default: <data root>/training_manifest.csv")
    parser.add_argument("--severity", default="severe", help="severity to cache, or 'all'")
    parser.add_argument("--out-dir", type=Path, default=None, help="default: <data root>/mel_cache")
    parser.add_argument("--limit", type=int, default=0, help="first N rows only (smoke test)")
    args = parser.parse_args()
    root = cv_data_root()
    rows = pd.read_csv(args.manifest or root / "training_manifest.csv", usecols=MANIFEST_COLUMNS)
    if args.severity != "all":
        rows = rows[rows["severity"] == args.severity]
    if args.limit:
        rows = rows.head(args.limit)
    if rows.empty:
        raise SystemExit("no manifest rows to cache")
    out = (args.out_dir or root / "mel_cache") / "dtw"
    out.mkdir(parents=True, exist_ok=True)

    meta = {"feature": args.feature, "settings": SETTINGS, "transformers": transformers.__version__,
            "torch": torch.__version__, "inputs": "clean and distorted audio only"}
    meta_path = out / "dtw_meta.json"
    if meta_path.exists() and json.loads(meta_path.read_text()) != meta:
        raise SystemExit(f"{meta_path} describes different targets; use another --out-dir or delete the folder")
    meta_path.write_text(json.dumps(meta, indent=2) + "\n")

    encode, layer = None, feature_layer(args.feature)
    if layer is not None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        extractor, model = load_model(device)

        def encode(path):
            return extract_all_hidden_states(path, extractor, model, device)[layer][0].cpu().numpy()

    written = 0
    for count, row in enumerate(rows.itertuples(), 1):
        path = out / f"{row.utterance_id}_{row.severity}.npy"
        if not path.exists():
            partial = path.with_suffix(".tmp")
            with open(partial, "wb") as handle:
                np.save(handle, dtw_target(row.clean_path, row.distorted_path, args.feature, encode))
            partial.replace(path)
            written += 1
        if count % 250 == 0 or count == len(rows):
            print(f"  {count}/{len(rows)}", flush=True)
    print(f"wrote {written} dtw targets ({len(rows) - written} already there) with {args.feature} to {out}")


if __name__ == "__main__":
    main()
