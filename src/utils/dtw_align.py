"""Clean -> distorted time alignment from audio features only (docs/ablation_plan.md, Amendment 4).

Dynamic time warping between features of the clean and the distorted recording
gives the time map used to move the clean mel onto the distorted timeline. The
only inputs are the two waveforms' features: nothing here knows how the
distorted clip was made, and nothing accepts such information. The oracle map
(src/utils/time_warp.py) is a separate module that this one does not use.

Both clips are described on the HiFi-GAN mel frame grid (22.05 kHz, hop 256;
frame ``j`` is centred at ``(j + 0.5) * hop`` samples). Settings are fixed by
Amendment 4:

- features z-normalised per dimension within each clip; Euclidean distance for
  log-mel, cosine distance for wav2vec2 layers
- fixed end points, Sakoe-Chiba symmetric steps with slope constraint P = 1
- a continuous, strictly increasing map, linear between successive step ends
"""

import re

import numba
import numpy as np

MEL_SAMPLE_RATE = 22050
MEL_HOP = 256
W2V_SAMPLE_RATE = 16000
W2V_STRIDE = 320            # wav2vec2 convolutional front end: 20 ms hop, 25 ms receptive field
W2V_RECEPTIVE_FIELD = 400

FEATURE_TYPES = ("logmel", "w2v03", "w2v06", "w2v09", "w2v12", "w2v18", "w2v24")
STD_FLOOR = 1e-5
SETTINGS = {
    "grid": "HiFi-GAN mel frames (22050 Hz, hop 256)",
    "normalisation": "z-score per dimension within each clip",
    "distance": {"logmel": "euclidean", "w2v": "cosine"},
    "step_pattern": "Sakoe-Chiba symmetric, slope constraint P=1 (local slope 1/2 to 2)",
    "endpoints": "fixed",
    "time_map": "piecewise linear between step end points, no smoothing",
}


def feature_layer(feature):
    """wav2vec2 layer of a feature type, or None for log-mel."""
    if feature == "logmel":
        return None
    match = re.fullmatch(r"w2v(\d{2})", feature)
    if not match or not 0 <= int(match.group(1)) <= 24:
        raise ValueError(f"unknown feature type {feature!r}, expected one of {FEATURE_TYPES}")
    return int(match.group(1))


def w2v_to_mel_grid(hidden, n_frames):
    """Interpolate ``(T, D)`` wav2vec2 states at the centres of ``n_frames`` mel frames."""
    hidden = np.asarray(hidden, dtype=np.float32)
    seconds = (np.arange(n_frames) + 0.5) * MEL_HOP / MEL_SAMPLE_RATE
    return _interpolate(hidden, (seconds * W2V_SAMPLE_RATE - W2V_RECEPTIVE_FIELD / 2) / W2V_STRIDE)


def cost_matrix(clean, distorted, distance):
    """``(T_clean, T_distorted)`` frame distances after per-clip z-normalisation."""
    a, b = _znorm(clean), _znorm(distorted)
    if distance == "cosine":
        a = a / np.maximum(np.linalg.norm(a, axis=1, keepdims=True), 1e-8)
        b = b / np.maximum(np.linalg.norm(b, axis=1, keepdims=True), 1e-8)
        return 1.0 - a @ b.T
    if distance == "euclidean":
        squared = (a ** 2).sum(1)[:, None] + (b ** 2).sum(1)[None] - 2.0 * (a @ b.T)
        return np.sqrt(np.maximum(squared, 0.0))
    raise ValueError(f"unknown distance {distance!r}")


class DTWMap:
    """Monotone frame map between the clean and the distorted timeline."""

    def __init__(self, clean_knots, distorted_knots):
        self.clean_knots = np.asarray(clean_knots, dtype=np.float64)
        self.distorted_knots = np.asarray(distorted_knots, dtype=np.float64)

    @property
    def n_clean(self):
        return int(self.clean_knots[-1]) + 1

    @property
    def n_distorted(self):
        return int(self.distorted_knots[-1]) + 1

    def clean_positions(self):
        """Fractional clean frame index for every distorted frame."""
        return np.interp(np.arange(self.n_distorted), self.distorted_knots, self.clean_knots)

    def warp_frames(self, clean_frames):
        """Resample ``(T_clean, D)`` frames onto the distorted frame grid."""
        clean_frames = np.asarray(clean_frames)
        if len(clean_frames) != self.n_clean:
            raise ValueError(f"{len(clean_frames)} clean frames, the map covers {self.n_clean}")
        return _interpolate(clean_frames, self.clean_positions())

    def unwarp_frames(self, distorted_frames):
        """Resample ``(T_distorted, D)`` frames onto the clean frame grid (inverse of ``warp_frames``)."""
        distorted_frames = np.asarray(distorted_frames)
        if len(distorted_frames) != self.n_distorted:
            raise ValueError(f"{len(distorted_frames)} distorted frames, the map covers {self.n_distorted}")
        return _interpolate(distorted_frames, np.interp(np.arange(self.n_clean), self.clean_knots, self.distorted_knots))


def align(clean_features, distorted_features, feature):
    """DTWMap between two feature sequences that are already on the mel grid."""
    distance = "euclidean" if feature_layer(feature) is None else "cosine"
    cost = cost_matrix(clean_features, distorted_features, distance)
    return DTWMap(*dtw_path(cost))


def dtw_path(cost):
    """Step end points ``(clean, distorted)`` of the best P = 1 path through ``cost``."""
    cost = np.ascontiguousarray(cost, dtype=np.float64)
    n, m = cost.shape
    if min(n, m) < 2:
        raise ValueError(f"need at least 2 frames per clip, got {n} and {m}")
    if (m - 1) > 2 * (n - 1) or (n - 1) > 2 * (m - 1):
        raise ValueError(f"no path: {n} clean and {m} distorted frames differ by more than a factor of 2")
    if not np.isfinite(cost).all():
        raise ValueError("non-finite feature distances")
    steps = _accumulate(cost)
    i, j = n - 1, m - 1
    clean, distorted = [i], [j]
    while i or j:
        di, dj = ((1, 1), (1, 2), (2, 1))[steps[i, j]]
        i, j = i - di, j - dj
        clean.append(i)
        distorted.append(j)
    return clean[::-1], distorted[::-1]


@numba.njit(cache=True)
def _accumulate(cost):
    """Best incoming step per cell: 0 = (1, 1), 1 = (1, 2), 2 = (2, 1), in (clean, distorted).

    Weights are those of the symmetric form, so every full path has the same
    total weight and neither long nor short paths are favoured.
    """
    n, m = cost.shape
    total = np.full((n, m), np.inf)
    steps = np.zeros((n, m), dtype=np.uint8)
    total[0, 0] = 2.0 * cost[0, 0]
    for i in range(1, n):
        for j in range(1, m):
            best, step = total[i - 1, j - 1] + 2.0 * cost[i, j], 0
            if j >= 2:
                value = total[i - 1, j - 2] + 2.0 * cost[i, j - 1] + cost[i, j]
                if value < best:
                    best, step = value, 1
            if i >= 2:
                value = total[i - 2, j - 1] + 2.0 * cost[i - 1, j] + cost[i, j]
                if value < best:
                    best, step = value, 2
            total[i, j], steps[i, j] = best, step
    return steps


def _znorm(x):
    x = np.asarray(x, dtype=np.float64)
    return (x - x.mean(axis=0)) / np.maximum(x.std(axis=0), STD_FLOOR)


def _interpolate(frames, position):
    """Linear interpolation of ``(T, D)`` frames at fractional frame positions."""
    position = np.clip(position, 0, len(frames) - 1)
    low = np.floor(position).astype(int)
    high = np.minimum(low + 1, len(frames) - 1)
    weight = (position - low)[:, None]
    return ((1 - weight) * frames[low] + weight * frames[high]).astype(frames.dtype)
