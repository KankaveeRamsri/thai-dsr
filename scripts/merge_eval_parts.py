#!/usr/bin/env python3
"""Merge per-severity runs of scripts/evaluate_cv_aligned.py into one system folder.

An evaluation split by severity (a --manifest filtered to one severity, each with its own
--out-dir) loses less when it is interrupted. Rows are scored independently and every
severity holds every clip, so the speaker references are the same as in a single run.

  merge_eval_parts.py --parts <dir>/mild <dir>/moderate <dir>/severe --name <system> --out-dir <eval dir>
"""

import argparse
import json
import shutil
from pathlib import Path

import pandas as pd


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--parts", nargs="+", type=Path, required=True)
    parser.add_argument("--name", required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    args = parser.parse_args()
    folders = [part / args.name for part in args.parts]
    tables = [pd.read_csv(folder / "per_utterance.csv") for folder in folders]
    infos = [json.loads((folder / "run_info.json").read_text()) for folder in folders]
    if len({info["checkpoint"]["sha256"] for info in infos}) != 1 or len({i["ecapa"]["revision"] for i in infos}) != 1:
        raise SystemExit("the parts come from different checkpoints or speaker encoders")
    if len({frozenset(table["utterance_id"]) for table in tables}) != 1:
        raise SystemExit("the parts cover different clips")
    merged = pd.concat(tables).sort_values(["severity", "utterance_id"], ignore_index=True)
    if merged.duplicated(["utterance_id", "severity"]).any():
        raise SystemExit("the parts overlap")
    out = args.out_dir / args.name
    if (out / "per_utterance.csv").exists():
        raise SystemExit(f"{out} already holds an evaluation")
    for folder in folders:
        for kind in ("audio", "audio_melwarp"):
            (out / kind).mkdir(parents=True, exist_ok=True)
            for wav in sorted((folder / kind).glob("*.wav")):
                shutil.copy2(wav, out / kind / wav.name)
    info = {**infos[0], "rows": len(merged), "seconds": sum(i["seconds"] for i in infos),
            "max_abs_length_residual": max(i["max_abs_length_residual"] for i in infos),
            "pesq_failed": sum(i["pesq_failed"] for i in infos), "merged_from": [str(f) for f in folders]}
    (out / "run_info.json").write_text(json.dumps(info, indent=2, ensure_ascii=False))
    merged.to_csv(out / "per_utterance.csv", index=False)
    print(f"{out}: {len(merged)} rows from {len(folders)} parts")


if __name__ == "__main__":
    main()
