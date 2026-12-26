"""Stage 2 training pairs: out-of-fold mapper mels on the clean timeline (docs/ablation_plan.md,
Amendments 5 and 6).

  prepare  one wav2vec2 pass per clip: embeddings of the chosen layer, the audio-only DTW map
           (checked against the cached training target) and the clean waveform at 22.05 kHz.
           Then checks that the full mapper reproduces its validation loss.
  folds    trains the 5 fold mappers: E epochs with the full run's learning-rate schedule
           replayed. No validation loss is computed.
  mels     out-of-fold mels for the train clips and full-mapper mels for the validation clips,
           un-warped to the clean timeline, plus the mel L1 check table.

The manifest holds train and validation clips only. Nothing here reads a test clip or a
distortion parameter. The vocoder is trained by src/training/finetune_vocoder_stage2.py.
"""

import argparse
import csv
import hashlib
import json
import sys
import time
from pathlib import Path

import librosa
import numpy as np
import torch
from torch.utils.data import DataLoader, Subset

from src.models.mapper import build_mapper_from_config
from src.training.dataset import DysarthricDataset, collate_fn
from src.training.input_norm import compute_train_input_stats
from src.training.splits import row_indices_for_split
from src.training.train import build_optimizer, run_epoch, set_seed
from src.utils.config import DEFAULT_TRAIN_CONFIG_PATH, REPO_ROOT, load_yaml_config
from src.utils.dtw_align import DTWMap, align, feature_layer, w2v_to_mel_grid
from src.utils.mel import HIFIGAN_SAMPLE_RATE, compute_mel

# Registered in Amendment 5: layer -> (E, first epoch at lr 1e-4 or None).
SCHEDULE = {3: (31, 29), 6: (20, 15), 9: (24, 24), 12: (9, None), 18: (18, 16), 24: (12, 12)}
ROLE = {18: "confirmatory", 3: "exploratory (added after the Stage 1 test results, Amendment 6)"}
N_FOLDS, SEVERITY, SAMPLE_RATE = 5, "severe", 16000
MAP_TOLERANCE, MAP_MAX_BAD = 0.05, 0.01   # mean abs mel difference; share of clips allowed above it
VAL_LOSS_TOLERANCE = 0.005
SPLITS_PATH = REPO_ROOT / "data/manifests/cv27_th_splits.json"
FOLDS_PATH = REPO_ROOT / "data/manifests/cv27_th_train_folds.csv"
INCOMPLETE = 3                            # exit code: out of time, run again to continue


def replay_schedule(checkpoint):
    """(E, first epoch at the reduced learning rate or None) of a finished full run."""
    epochs = int(checkpoint["best_epoch"])
    base = float(checkpoint["train_config"]["optim"]["learning_rate"])
    optimizer = torch.optim.SGD([torch.nn.Parameter(torch.zeros(1))], lr=base)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="min", patience=5)
    for epoch, loss in enumerate(checkpoint["val_losses"][:epochs - 1], 1):
        scheduler.step(loss)
        if optimizer.param_groups[0]["lr"] < base:
            return epochs, epoch + 1
    return epochs, None


def load_folds():
    with open(FOLDS_PATH, encoding="utf-8") as handle:
        return {row["clip_id"]: int(row["fold"]) for row in csv.DictReader(handle)}


def fold_splits(splits, folds, fold):
    """The full split with one fold of the train clips moved to the held-out side."""
    held_out = [clip for clip in splits["train"] if folds[clip] == fold]
    return {"train": [clip for clip in splits["train"] if folds[clip] != fold],
            "val": list(splits["val"]) + held_out, "test": list(splits["test"])}


def clip_ids_sha256(clips):
    return hashlib.sha256("\n".join(sorted(clips)).encode()).hexdigest()


def load_full_run(path, layer):
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    if checkpoint["alignment"] != "dtw" or int(checkpoint["input_norm"]["layer"]) != layer:
        raise SystemExit(f"{path} is not a dtw checkpoint of layer {layer}")
    if replay_schedule(checkpoint) != SCHEDULE[layer]:
        raise SystemExit(f"{path}: schedule {replay_schedule(checkpoint)}, registered {SCHEDULE[layer]}")
    return checkpoint


def mapper_from(checkpoint, device):
    mapper = build_mapper_from_config(checkpoint["model_config"]).to(device)
    mapper.load_state_dict(checkpoint["model_state_dict"])
    return mapper.eval()


def open_dataset(args, preload):
    dataset = DysarthricDataset(manifest_path=args.manifest, embeddings_dir=args.work / "embeddings", severity=SEVERITY,
                                layer=args.layer, alignment="dtw", mel_cache_dir=args.mel_cache_dir, preload=preload)
    splits = json.loads(SPLITS_PATH.read_text(encoding="utf-8"))["splits"]
    present = set(dataset.manifest["utterance_id"])
    if present & set(splits["test"]):
        raise SystemExit("the Stage 2 manifest must not hold test clips")
    missing = {name: len(set(splits[name]) - present) for name in ("train", "val")}
    if missing["val"] or (missing["train"] and not args.smoke):
        raise SystemExit(f"clips missing from the manifest: {missing}")
    return dataset, {name: [clip for clip in clips if clip in present or name == "test"]
                     for name, clips in splits.items()}


def record_timing(work, **values):
    path = work / "timings.json"
    known = json.loads(path.read_text()) if path.exists() else {}
    path.write_text(json.dumps({**known, **values}, indent=2))


# --- prepare -----------------------------------------------------------------------------

def prepare(args, device):
    from src.preprocessing.extract_embedding import extract_all_hidden_states, load_audio, load_model, save_hidden_states

    checkpoint = load_full_run(args.full_checkpoint, args.layer)
    dataset, splits = open_dataset(args, preload=False)
    feature = dataset.alignment_meta["feature"]
    for name in ("embeddings", "maps", "wav22"):
        (args.work / name).mkdir(parents=True, exist_ok=True)
    extractor, model = load_model(device)
    differences, start = [], time.time()
    for count, row in enumerate(dataset.manifest.itertuples(), 1):
        paths = (row.clean_path, row.distorted_path)
        states = [extract_all_hidden_states(path, extractor, model, device) for path in paths]
        audio = [load_audio(path) for path in paths]
        mels = [compute_mel(a, sr=SAMPLE_RATE).T.astype(np.float32) for a in audio]
        features = [w2v_to_mel_grid(s[feature_layer(feature)][0].cpu().numpy(), len(m)) for s, m in zip(states, mels)]
        warp = align(*features, feature)
        target = np.load(Path(args.mel_cache_dir) / "dtw" / f"{row.utterance_id}_{SEVERITY}.npy")
        differences.append(float(np.abs(warp.warp_frames(mels[0]) - target).mean()))
        save_hidden_states(states[1], row.distorted_path, str(args.work / "embeddings"), layer=args.layer, verbose=False)
        np.savez(args.work / "maps" / f"{row.utterance_id}.npz", clean=warp.clean_knots, distorted=warp.distorted_knots)
        np.save(args.work / "wav22" / f"{row.utterance_id}.npy",
                librosa.resample(audio[0], orig_sr=SAMPLE_RATE, target_sr=HIFIGAN_SAMPLE_RATE).astype(np.float32))
        if count % 500 == 0 or count == len(dataset):
            print(f"prepare: {count}/{len(dataset)} {time.time() - start:.0f}s", flush=True)
    seconds = (time.time() - start) / len(dataset)
    bad = float(np.mean(np.asarray(differences) > MAP_TOLERANCE))
    print(f"DTW maps against the cached targets: mean abs mel difference {np.mean(differences):.5f}, "
          f"max {np.max(differences):.4f}, {bad:.2%} of clips above {MAP_TOLERANCE}", flush=True)
    if bad > MAP_MAX_BAD:
        raise SystemExit("the DTW maps do not reproduce the training targets: stopping")
    del model

    # The full mapper on these embeddings and targets must give the validation loss of its own run.
    loader = DataLoader(Subset(dataset, row_indices_for_split(dataset.manifest, splits["val"])),
                        batch_size=int(checkpoint["train_config"]["optim"]["batch_size"]), collate_fn=collate_fn)
    loss, expected = run_epoch(mapper_from(checkpoint, device), loader, device, 1.0), float(checkpoint["best_val_loss"])
    print(f"full mapper validation loss {loss:.4f}, its own run {expected:.4f}", flush=True)
    if abs(loss - expected) > VAL_LOSS_TOLERANCE:
        raise SystemExit("the full mapper does not reproduce its validation loss: stopping")
    record_timing(args.work, prepare_s_per_clip=seconds, map_mean_abs_difference=float(np.mean(differences)),
                  map_share_above_tolerance=bad, full_mapper_val_loss=loss)


# --- fold mappers ------------------------------------------------------------------------

def fold_dir(args, fold):
    return args.out / f"cv27_layer{args.layer:02d}_dtw_fold{fold}"


def train_fold(dataset, splits, checkpoint, layer, epochs, drop_epoch, device):
    """One mapper on ``splits['train']``: Stage 1 recipe, fixed length, replayed learning rate."""
    train_config, model_config = checkpoint["train_config"], checkpoint["model_config"]
    optim_config, seed = train_config["optim"], int(train_config["runtime"]["seed"])
    set_seed(seed)
    mean, std, meta = compute_train_input_stats(dataset, splits, layer=layer)
    mapper = build_mapper_from_config(model_config).to(device)
    mapper.set_input_stats(mean, std)
    optimizer = build_optimizer(mapper, optim_config)
    loader = DataLoader(Subset(dataset, row_indices_for_split(dataset.manifest, splits["train"])), shuffle=True,
                        generator=torch.Generator().manual_seed(seed), batch_size=int(optim_config["batch_size"]),
                        collate_fn=collate_fn, pin_memory=device.type == "cuda")
    losses, seconds = [], []
    for epoch in range(1, epochs + 1):
        rate = float(optim_config["learning_rate"]) * (0.1 if drop_epoch and epoch >= drop_epoch else 1.0)
        for group in optimizer.param_groups:
            group["lr"] = rate
        start = time.time()
        losses.append(run_epoch(mapper, loader, device, float(train_config["loss"]["reconstruction_weight"]),
                                optimizer=optimizer))
        seconds.append(time.time() - start)
        if not np.isfinite(losses[-1]):
            raise SystemExit(f"non-finite training loss at epoch {epoch}")
        print(f"  epoch {epoch}/{epochs} lr {rate:g} train_loss={losses[-1]:.4f} {seconds[-1]:.1f}s", flush=True)
    payload = {"model_state_dict": {k: v.cpu() for k, v in mapper.state_dict().items()}, "model_config": model_config,
               "train_config": train_config, "input_norm": meta, "alignment": "dtw", "epoch": epochs,
               "lr_drop_epoch": drop_epoch, "train_losses": losses}
    return payload, float(np.min(seconds)) / len(loader)


def folds(args, device):
    checkpoint = load_full_run(args.full_checkpoint, args.layer)
    epochs, drop_epoch = (2, 2) if args.smoke else SCHEDULE[args.layer]
    dataset, splits = open_dataset(args, preload=True)
    fold_of, durations, per_batch = load_folds(), [], []
    for fold in range(N_FOLDS):
        out, current = fold_dir(args, fold), fold_splits(splits, fold_of, fold)
        if (out / "DONE").exists():
            print(f"fold {fold}: already done", flush=True)
            continue
        if args.deadline and time.time() + 1.1 * max(durations, default=0) > args.deadline:
            print(f"fold {fold}: not started, out of time", flush=True)
            sys.exit(INCOMPLETE)
        print(f"fold {fold}: {len(current['train'])} train clips, {epochs} epochs, lr 1e-4 from {drop_epoch}", flush=True)
        start = time.time()
        payload, seconds = train_fold(dataset, current, checkpoint, args.layer, epochs, drop_epoch, device)
        out.mkdir(parents=True, exist_ok=True)
        torch.save({**payload, "fold": fold, "smoke": args.smoke}, out / "mapper.pt")
        (out / "DONE").touch()
        durations.append(time.time() - start)
        per_batch.append(seconds)
    if per_batch:
        record_timing(args.work, fold_s_per_batch=float(np.mean(per_batch)))


# --- out-of-fold mels --------------------------------------------------------------------

@torch.no_grad()
def mels(args, device):
    dataset, splits = open_dataset(args, preload=False)
    fold_of, splits_of = load_folds(), {}
    full = mapper_from(load_full_run(args.full_checkpoint, args.layer), device)
    fold_mappers = []
    for fold in range(N_FOLDS):
        payload = torch.load(fold_dir(args, fold) / "mapper.pt", map_location="cpu", weights_only=True)
        expected = clip_ids_sha256(fold_splits(splits, fold_of, fold)["train"])
        if (payload["fold"], payload["input_norm"]["layer"], payload["smoke"]) != (fold, args.layer, args.smoke) \
                or payload["input_norm"]["clip_ids_sha256"] != expected:
            raise SystemExit(f"{fold_dir(args, fold)}: trained on other clips, layer or mode")
        fold_mappers.append(mapper_from(payload, device))
    for name in ("train", "val"):
        (args.work / "mels" / name).mkdir(parents=True, exist_ok=True)
        splits_of.update({clip: name for clip in splits[name]})

    errors, start = {"full mapper, train (in-sample)": [], "fold mappers, train (out-of-fold)": [],
                     "full mapper, validation": []}, time.time()
    for index, clip in enumerate(dataset.manifest["utterance_id"]):
        embedding, target = dataset[index]
        embedding = embedding[None].to(device)
        predict = lambda mapper: mapper(embedding)[0].cpu().numpy()  # noqa: E731
        from_full = predict(full)
        error = float(np.abs(from_full - target.numpy()).mean())
        if splits_of[clip] == "train":
            mel = predict(fold_mappers[fold_of[clip]])
            errors["full mapper, train (in-sample)"].append(error)
            errors["fold mappers, train (out-of-fold)"].append(float(np.abs(mel - target.numpy()).mean()))
        else:
            mel = from_full
            errors["full mapper, validation"].append(error)
        knots = np.load(args.work / "maps" / f"{clip}.npz")
        np.save(args.work / "mels" / splits_of[clip] / f"{clip}.npy", DTWMap(knots["clean"], knots["distorted"]).unwarp_frames(mel))
    record_timing(args.work, mels_s_per_clip=(time.time() - start) / len(dataset))

    in_sample, out_of_fold, validation = (float(np.mean(v)) for v in errors.values())
    closed = abs(out_of_fold - validation) < abs(out_of_fold - in_sample)
    table = [{"mapper and clips": name, "clips": len(values), "mel_l1": round(float(np.mean(values)), 4)}
             for name, values in errors.items()]
    args.out.mkdir(parents=True, exist_ok=True)
    with open(args.out / f"cv27_layer{args.layer:02d}_oof_check.csv", "w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=table[0])
        writer.writeheader()
        writer.writerows(table)
    for row in table:
        print(f"  {row['mapper and clips']:36s} {row['clips']:5d} clips  mel L1 {row['mel_l1']:.4f}")
    print(f"gap {'closed' if closed else 'NOT closed'}: out-of-fold is nearer to "
          f"{'validation' if closed else 'in-sample train'} (descriptive, stops nothing)", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", choices=("prepare", "folds", "mels"))
    parser.add_argument("--layer", type=int, required=True, choices=sorted(ROLE))
    parser.add_argument("--manifest", type=Path, required=True, help="severe train and validation rows only")
    parser.add_argument("--mel-cache-dir", type=Path, required=True, help="holds dtw/ (targets and dtw_meta.json)")
    parser.add_argument("--full-checkpoint", type=Path, required=True, help="best.pt of the Stage 1 run of this layer")
    parser.add_argument("--work", type=Path, required=True, help="scratch: embeddings, maps, wav22, mels")
    parser.add_argument("--out", type=Path, required=True, help="kept: fold mappers and the check table")
    parser.add_argument("--deadline", type=float, default=0, help="unix time after which no fold is started")
    parser.add_argument("--smoke", action="store_true", help="a few train clips (all validation clips), 2 epochs per fold; models are not for use")
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    args.work.mkdir(parents=True, exist_ok=True)
    seed = int(load_yaml_config(DEFAULT_TRAIN_CONFIG_PATH)["runtime"]["seed"])
    if seed != 42:
        raise SystemExit("the registered seed is 42")
    {"prepare": prepare, "folds": folds, "mels": mels}[args.command](args, torch.device(args.device))


if __name__ == "__main__":
    main()
