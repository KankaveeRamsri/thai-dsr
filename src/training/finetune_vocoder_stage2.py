"""Stage 2: fine-tune HiFi-GAN UNIVERSAL_V1 on un-warped mapper mels (docs/ablation_plan.md,
Amendments 5 and 6).

Input: <pairs>/mels/{train,val}/<clip>.npy, (T, 80) on the clean timeline, and the clean
recordings <pairs>/wav22/<clip>.npy, both written by src/training/stage2.py.

All settings are registered and fixed below. Every VAL_EVERY steps, and at step 0, the vocoder
runs on the full validation mels; the step with the lowest mean mel L1 (0-8 kHz) is kept in
<out> as g_<step> with its config.json, so <out> loads like any HiFi-GAN folder. If step 0 wins
no generator is kept.

Data order and crops depend only on seed, epoch and clip, so a run that stops at --deadline
(exit code 3, state in <out>/resume_state.pt) continues exactly where it stopped.
"""

import argparse
import csv
import itertools
import json
import os
import shutil
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from src.inference.run import MEL_CLAMP_MAX, MEL_CLAMP_MIN
from src.training.finetune_hifigan import (
    MultiPeriodDiscriminator, MultiScaleDiscriminator, Generator, discriminator_loss, feature_loss,
    generator_loss, load_config, seed_everything, set_requires_grad, waveform_to_mel,
)
from src.training.stage2 import INCOMPLETE

STEPS, VAL_EVERY, BATCH, SEGMENT_FRAMES, HOP, SEED = 10_000, 1_000, 16, 32, 256, 42
LR_G, LR_D, BETAS, LR_DECAY = 1e-4, 2e-4, (0.8, 0.99), 0.999
MEL_WEIGHT, LOSS_FMAX = 45, 8000
WINDOW = 20                # steps per timing window; the first window is warm-up
STOP_MARGIN = 420          # seconds kept for one validation pass and saving the state


class Pairs:
    """Mel and waveform pairs of one split, held in RAM."""

    def __init__(self, folder, split):
        paths = sorted((Path(folder) / "mels" / split).glob("*.npy"))
        if not paths:
            raise SystemExit(f"no mels in {folder}/mels/{split}")
        self.clips = [path.stem for path in paths]
        self.mels = [np.clip(np.load(path), MEL_CLAMP_MIN, MEL_CLAMP_MAX).T.astype(np.float32) for path in paths]
        self.waves = [np.load(Path(folder) / "wav22" / f"{clip}.npy").astype(np.float32) for clip in self.clips]
        for clip, mel, wave in zip(self.clips, self.mels, self.waves):
            if mel.shape[1] != len(wave) // HOP or mel.shape[1] < SEGMENT_FRAMES:
                raise SystemExit(f"{clip}: {mel.shape[1]} frames for {len(wave)} samples")

    def __len__(self):
        return len(self.clips)

    def batch(self, step, seed=SEED, size=BATCH):
        """The batch of 0-based ``step``: (mels (B, 80, 32), waveforms (B, 8192), epoch)."""
        per_epoch = len(self) // size
        epoch, position = divmod(step, per_epoch)
        rng = np.random.default_rng([seed, epoch])
        order, offsets = rng.permutation(len(self)), rng.random(len(self))
        mels, waves = [], []
        for index in order[position * size:(position + 1) * size]:
            start = int(offsets[index] * (self.mels[index].shape[1] - SEGMENT_FRAMES + 1))
            mels.append(self.mels[index][:, start:start + SEGMENT_FRAMES])
            waves.append(self.waves[index][start * HOP:(start + SEGMENT_FRAMES) * HOP])
        return torch.from_numpy(np.stack(mels)), torch.from_numpy(np.stack(waves)), epoch


def load_start(pretrained, config, device):
    """Generator and discriminators of UNIVERSAL_V1 (weights only; every key must match)."""
    generator = Generator(config).to(device)
    mpd, msd = MultiPeriodDiscriminator().to(device), MultiScaleDiscriminator().to(device)
    generator.load_state_dict(torch.load(pretrained / "g_02500000", map_location=device, weights_only=True)["generator"])
    state = torch.load(pretrained / "do_02500000", map_location="cpu", weights_only=True)
    mpd.load_state_dict(state["mpd"])
    msd.load_state_dict(state["msd"])
    return generator, mpd, msd


@torch.no_grad()
def validate(generator, pairs, config, device):
    """Mean over clips of the mel L1 (0-8 kHz) between the vocoded mel and the clean waveform."""
    generator.eval()
    errors = []
    for mel, wave in zip(pairs.mels, pairs.waves):
        output = generator(torch.from_numpy(mel)[None].to(device))
        reference = torch.from_numpy(wave[:output.shape[-1]])[None, None].to(device)
        errors.append(F.l1_loss(waveform_to_mel(output, config), waveform_to_mel(reference, config)).item())
    generator.train()
    return float(np.mean(errors))


def train_step(models, optimizers, mel, real, config):
    """One discriminator and one generator update; returns the three losses."""
    (generator, mpd, msd), (optim_g, optim_d) = models, optimizers
    generated = generator(mel)
    for module in (mpd, msd):
        set_requires_grad(module, True)
    optim_d.zero_grad(set_to_none=True)
    loss_d = sum(discriminator_loss(*disc(real, generated.detach())[:2])[0] for disc in (mpd, msd))
    loss_d.backward()
    optim_d.step()

    for module in (mpd, msd):
        set_requires_grad(module, False)
    optim_g.zero_grad(set_to_none=True)
    loss_mel = F.l1_loss(waveform_to_mel(generated, config), waveform_to_mel(real, config))
    loss_g = MEL_WEIGHT * loss_mel
    for disc in (mpd, msd):
        _, fake, features_real, features_fake = disc(real, generated)
        loss_g = loss_g + generator_loss(fake)[0] + feature_loss(features_real, features_fake)
    loss_g.backward()
    optim_g.step()
    values = loss_g.item(), loss_d.item(), loss_mel.item()
    if not np.isfinite(values).all():
        raise SystemExit(f"non-finite loss {values}: stopping (to be reported)")
    return values


def save_atomic(payload, path):
    temporary = path.with_name(path.name + ".tmp")
    torch.save(payload, temporary)
    os.replace(temporary, path)


def train(args):
    device, started = torch.device(args.device), time.time()
    steps, val_every = (args.smoke_steps, args.smoke_steps) if args.smoke_steps else (STEPS, VAL_EVERY)
    seed_everything(SEED)
    config = load_config(args.pretrained)
    config.fmax_for_loss = LOSS_FMAX
    trainset, valset = Pairs(args.pairs, "train"), Pairs(args.pairs, "val")
    args.out.mkdir(parents=True, exist_ok=True)
    generator, mpd, msd = models = load_start(args.pretrained, config, device)
    optim_g = torch.optim.AdamW(generator.parameters(), LR_G, betas=BETAS)
    optim_d = torch.optim.AdamW(itertools.chain(msd.parameters(), mpd.parameters()), LR_D, betas=BETAS)
    for module in models:
        module.train()
    step, history, val_seconds, windows = 0, [], [], []
    state_path = args.out / "resume_state.pt"
    if state_path.exists():
        state = torch.load(state_path, map_location="cpu", weights_only=True)
        for name, item in (("generator", generator), ("mpd", mpd), ("msd", msd), ("optim_g", optim_g), ("optim_d", optim_d)):
            item.load_state_dict(state[name])
        step, history = state["step"], state["history"]
        print(f"resumed at step {step}", flush=True)
    print(f"{len(trainset)} train and {len(valset)} val clips | {steps} steps, batch {BATCH}, "
          f"{len(trainset) // BATCH} per epoch | {device}", flush=True)

    def check():
        start = time.time()
        value = validate(generator, valset, config, device)
        val_seconds.append(time.time() - start)
        best = min((h["val_mel_l1"] for h in history), default=float("inf"))
        history.append({"step": step, "val_mel_l1": value})
        if step and value < best:
            for old in args.out.glob("g_*"):
                old.unlink()
            save_atomic({"generator": generator.state_dict()}, args.out / f"g_{step:08d}")
        with open(args.out / "history.csv", "w", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=["step", "val_mel_l1"])
            writer.writeheader()
            writer.writerows(history)
        print(f"step {step}: val mel L1 {value:.4f}{' (best)' if value < best else ''}", flush=True)

    if not history:
        check()
    window_start, window_steps = time.time(), 0
    while step < steps:
        mel, real, epoch = trainset.batch(step)
        for optimizer, rate in ((optim_g, LR_G), (optim_d, LR_D)):
            for group in optimizer.param_groups:
                group["lr"] = rate * LR_DECAY ** epoch
        losses = train_step(models, (optim_g, optim_d), mel.to(device), real[:, None].to(device), config)
        step += 1
        window_steps += 1
        if window_steps == WINDOW:
            windows.append((time.time() - window_start) / WINDOW)
            if step % 100 == 0 or args.smoke_steps:
                print(f"step {step}/{steps} epoch {epoch + 1} gen {losses[0]:.3f} disc {losses[1]:.3f} "
                      f"mel {losses[2]:.4f} | {windows[-1]:.3f} s/step", flush=True)
            window_start, window_steps = time.time(), 0
        if step % val_every == 0 or step == steps:
            check()
            window_start, window_steps = time.time(), 0
        if step < steps and args.deadline and time.time() + STOP_MARGIN > args.deadline:
            save_atomic({"generator": generator.state_dict(), "mpd": mpd.state_dict(), "msd": msd.state_dict(),
                         "optim_g": optim_g.state_dict(), "optim_d": optim_d.state_dict(), "step": step,
                         "history": history}, state_path)
            print(f"out of time at step {step}/{steps}: state saved, run again with this output attached", flush=True)
            sys.exit(INCOMPLETE)

    best = min(history, key=lambda h: h["val_mel_l1"])   # the earliest step on an exact tie
    timing = {"sec_per_step": float(np.median(windows[1:] or windows)) if windows else None,
              "val_s_per_clip": float(np.mean(val_seconds)) / len(valset), "session_s": time.time() - started}
    result = {"best_step": best["step"], "best_val_mel_l1": best["val_mel_l1"], "step0_val_mel_l1": history[0]["val_mel_l1"],
              "stage2_system": best["step"] > 0, "steps": step, "smoke": bool(args.smoke_steps), "timing": timing,
              "settings": {"steps": STEPS, "val_every": VAL_EVERY, "batch": BATCH, "segment_frames": SEGMENT_FRAMES,
                           "seed": SEED, "lr_g": LR_G, "lr_d": LR_D, "betas": BETAS, "lr_decay_per_epoch": LR_DECAY,
                           "mel_weight": MEL_WEIGHT, "loss_fmax": LOSS_FMAX}}
    (args.out / "result.json").write_text(json.dumps(result, indent=2))
    if best["step"]:
        shutil.copyfile(args.pretrained / "config.json", args.out / "config.json")
    state_path.unlink(missing_ok=True)
    print(f"best step {best['step']}, val mel L1 {best['val_mel_l1']:.4f} (step 0: {history[0]['val_mel_l1']:.4f}); "
          f"{timing['sec_per_step'] or float('nan'):.3f} s/step", flush=True)
    if not best["step"]:
        print("step 0 wins: fine-tuning did not help, there is no Stage 2 system (a null result)", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--pairs", type=Path, required=True, help="the --work folder of src/training/stage2.py")
    parser.add_argument("--pretrained", type=Path, required=True, help="UNIVERSAL_V1: config.json, g_ and do_02500000")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--deadline", type=float, default=0, help="unix time by which to stop and save the state")
    parser.add_argument("--smoke-steps", type=int, default=0, help="time this many steps; the model is not for use")
    parser.add_argument("--device", default="cuda")
    train(parser.parse_args())


if __name__ == "__main__":
    main()
