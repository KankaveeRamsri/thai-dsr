#!/usr/bin/env python3
"""Index the frozen distorted wavs from the files themselves: paths, checksums, lengths.

Writes data/manifests/cv27_th_distorted_index.csv with clip_id, severity,
n_samples, distorted_path (relative to the data root) and distorted_sha256.
It holds nothing about how a file was distorted, so the training path can use
it instead of cv27_th_distortion_params.csv (docs/ablation_plan.md, Amendment 4).
"""

import argparse
import hashlib
import sys
from pathlib import Path

import pandas as pd
import soundfile as sf

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.utils.config import cv_data_root  # noqa: E402


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", type=Path, default=ROOT / "data/manifests/cv27_th_distorted_index.csv")
    args = parser.parse_args()
    root = cv_data_root()
    rows = []
    for path in sorted((root / "distorted").glob("*/*.wav")):
        severity = path.parent.name
        rows.append({
            "clip_id": path.stem[: -len(severity) - 1], "severity": severity, "n_samples": sf.info(path).frames,
            "distorted_path": path.relative_to(root).as_posix(),
            "distorted_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        })
    index = pd.DataFrame(rows).sort_values(["clip_id", "severity"])
    index.to_csv(args.out, index=False)
    print(f"wrote {args.out}: {index.groupby('severity').size().to_dict()}")


if __name__ == "__main__":
    main()
