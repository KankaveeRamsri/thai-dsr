"""Signal-processing baseline: SP1 noise reduction, SP2 dereverberation + SP1, SP3 SP2 + time-stretch.

Plan: docs/sp_baseline_plan.md. Every function sees one distorted 16 kHz waveform and fixed
settings: no clean audio, transcript, tempo segment or other distortion parameter.
"""

import noisereduce
import numpy as np
import parselmouth
from nara_wpe.utils import istft, stft
from nara_wpe.wpe import wpe
from parselmouth.praat import call

SAMPLE_RATE = 16000
WPE_FFT, WPE_HOP, WPE_DELAY, WPE_ITERATIONS = 512, 128, 3, 3
DIP_DB, RANGE_DB = 2.0, 25.0
FACTOR_LIMITS = (0.75, 1.33)


def reduce_noise(wav, stationary, strength):
    """Spectral gating; the noise level comes from the clip itself."""
    out = noisereduce.reduce_noise(y=np.asarray(wav, dtype=np.float32), sr=SAMPLE_RATE, stationary=stationary,
                                   prop_decrease=strength, n_jobs=1, use_tqdm=False)
    return np.asarray(out, dtype=np.float32)


def dereverberate(wav, taps):
    """Single-channel WPE (weighted prediction error)."""
    spectrum = stft(np.asarray(wav, dtype=np.float64)[None], size=WPE_FFT, shift=WPE_HOP)  # (1, frames, bins)
    clean = wpe(spectrum.transpose(2, 0, 1), taps=taps, delay=WPE_DELAY, iterations=WPE_ITERATIONS)
    out = istft(clean.transpose(1, 2, 0), size=WPE_FFT, shift=WPE_HOP)[0]
    out = np.pad(out, (0, max(0, len(wav) - len(out))))[:len(wav)]
    return out.astype(np.float32)


def syllable_rate(wav):
    """Voiced intensity peaks per second of non-silent audio (after de Jong & Wempe 2009); 0 without peaks."""
    sound = parselmouth.Sound(np.asarray(wav, dtype=np.float64), SAMPLE_RATE)
    intensity = sound.to_intensity(minimum_pitch=50.0)
    times, level = intensity.xs(), intensity.values[0]
    floor = level.max() - RANGE_DB
    pitch = sound.to_pitch_ac(time_step=0.02, pitch_floor=75.0, pitch_ceiling=500.0)
    peaks, dip = 0, -np.inf  # dip: lowest level since the last counted peak
    for i in range(1, len(level) - 1):
        dip = min(dip, level[i])
        if level[i] > level[i - 1] and level[i] >= level[i + 1] and level[i] > floor and level[i] - dip >= DIP_DB:
            if np.isfinite(pitch.get_value_at_time(times[i])):
                peaks += 1
                dip = level[i]
    speaking = float((level > floor).sum()) * (times[1] - times[0])
    return peaks / speaking if peaks else 0.0


def stretch_factor(rate, reference_rate):
    """Above 1 lengthens (a fast clip is slowed down)."""
    return float(np.clip(rate / reference_rate, *FACTOR_LIMITS)) if rate > 0 else 1.0


def time_stretch(wav, factor):
    """Praat overlap-add: duration x factor, pitch unchanged."""
    # Praat draws random numbers in voiceless parts: fix them, so a clip always gives the same output
    parselmouth.praat.run("random_initializeWithSeedUnsafelyButPredictably (42)")
    sound = parselmouth.Sound(np.asarray(wav, dtype=np.float64), SAMPLE_RATE)
    return call(sound, "Lengthen (overlap-add)", 75.0, 500.0, factor).values[0].astype(np.float32)


def process(wav, settings, system):
    """``system`` SP1, SP2 or SP3 on one distorted waveform."""
    if system not in ("SP1", "SP2", "SP3"):
        raise ValueError(system)
    out = wav if system == "SP1" else dereverberate(wav, settings["wpe_taps"])
    out = reduce_noise(out, settings["stationary"], settings["strength"])
    if system == "SP3":
        out = time_stretch(out, stretch_factor(syllable_rate(wav), settings["reference_rate"]))
    return out
