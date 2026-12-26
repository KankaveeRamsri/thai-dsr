"""Linear probes on frozen features (docs/probing_plan.md): speaker LDA, F0 ridge, character CTC."""

import numpy as np
import scipy.linalg
import torch
from sklearn.covariance import ledoit_wolf

LDA_DIM, RIDGE, SEED = 100, 1000.0, 42
CTC_LR, CTC_BATCH, CTC_EPOCHS = 1e-3, 16, 30
DRAWS = 200
FIXED_LR, WHITEN_FLOOR, CONSTANT = 1e-2, 1e-2, 30.0    # corrected CTC optimiser, docs/probing_plan.md, Deviation 1


def unit(x):
    return x / np.linalg.norm(x, axis=1, keepdims=True)


# --- speaker -----------------------------------------------------------------------------

class SpeakerLDA:
    """LDA with one pooled, Ledoit-Wolf shrunk within-speaker covariance; output is L2-normalised."""

    def fit(self, x, speakers):
        x = np.asarray(x, dtype=np.float64)
        self.mean, self.std = x.mean(0), x.std(0) + 1e-8
        x = (x - self.mean) / self.std
        _, code = np.unique(speakers, return_inverse=True)
        counts = np.bincount(code)
        centres = np.zeros((len(counts), x.shape[1]))
        np.add.at(centres, code, x)
        centres /= counts[:, None]
        within, self.shrinkage = ledoit_wolf(x - centres[code], assume_centered=True)
        weighted = centres * np.sqrt(counts / len(x))[:, None]
        dims = min(LDA_DIM, len(counts) - 1, x.shape[1])
        size = x.shape[1]
        _, vectors = scipy.linalg.eigh(weighted.T @ weighted, within, subset_by_index=[size - dims, size - 1])
        self.projection = vectors
        return self

    def standardise(self, x):
        return (np.asarray(x, dtype=np.float64) - self.mean) / self.std

    def __call__(self, x):
        return unit(self.standardise(x) @ self.projection)


def speaker_separation(a, b, speakers, k, draws=DRAWS, seed=SEED):
    """Per speaker: how often its group of k clips from ``a`` is closer to its own group of k *other* clips
    from ``b`` than another speaker's group is (AUC), and the mean cosine gap. Rows of a and b are the same clips."""
    speakers = np.asarray(speakers)
    names = np.unique(speakers)
    members = [np.flatnonzero(speakers == name) for name in names]
    if min(map(len, members)) < 2 * k:
        raise ValueError(f"every speaker needs {2 * k} clips")
    rng, n = np.random.default_rng(seed), len(names)
    auc, gap = np.zeros(n), np.zeros(n)
    for _ in range(draws):
        picks = np.stack([rng.permutation(m)[:2 * k] for m in members])
        left, right = unit(a[picks[:, :k]].mean(1)), unit(b[picks[:, k:]].mean(1))
        cosine = left @ right.T
        own, others = np.diag(cosine), cosine[~np.eye(n, dtype=bool)].reshape(n, n - 1)
        auc += ((others < own[:, None]) + 0.5 * (others == own[:, None])).mean(1)
        gap += own - others.mean(1)
    return names, auc / draws, gap / draws


# --- F0 ----------------------------------------------------------------------------------

class Ridge:
    """Ridge regression from running sums, so frames never have to be in memory together."""

    def __init__(self, dim):
        self.xx, self.xy, self.x, self.y, self.n = np.zeros((dim, dim)), np.zeros(dim), np.zeros(dim), 0.0, 0

    def add(self, x, y):
        x64 = x.astype(np.float64)
        self.xx += x64.T @ x64
        self.xy += x64.T @ y
        self.x += x64.sum(0)
        self.y += float(y.sum())
        self.n += len(y)

    def solve(self, penalty=RIDGE):
        x_mean, self.y_mean = self.x / self.n, self.y / self.n
        covariance = self.xx - self.n * np.outer(x_mean, x_mean)
        self.weights = np.linalg.solve(covariance + penalty * np.eye(len(x_mean)), self.xy - self.n * x_mean * self.y_mean)
        self.bias = self.y_mean - x_mean @ self.weights
        return self

    def __call__(self, x):
        return x @ self.weights + self.bias


def r2_parts(y, predicted, train_mean):
    """(squared error, spread around the train mean, the same two after removing the clip means)."""
    centred, centred_prediction = y - y.mean(), predicted - predicted.mean()
    return (float(((y - predicted) ** 2).sum()), float(((y - train_mean) ** 2).sum()),
            float(((centred - centred_prediction) ** 2).sum()), float((centred ** 2).sum()))


# --- content -----------------------------------------------------------------------------

class Whitened:
    """Decorrelated clips plus one constant input. An affine map, so the probe stays linear in the features."""

    def __init__(self, clips, matrix):
        self.clips, self.matrix = clips, matrix

    @staticmethod
    def fit(clips, every=3):
        """Whitening matrix from every third frame; directions with little variance are damped."""
        xx, x, n = 0.0, 0.0, 0
        for start in range(0, len(clips), 100):
            block = np.concatenate([clips[i] for i in range(start, min(start + 100, len(clips)))])[::every].astype(np.float64)
            xx, x, n = xx + block.T @ block, x + block.sum(0), n + len(block)
        values, vectors = np.linalg.eigh(xx / n - np.outer(x / n, x / n))
        return (vectors / np.sqrt(values + WHITEN_FLOOR * values.mean())).astype(np.float32)

    def __len__(self):
        return len(self.clips)

    def __getitem__(self, i):
        white = self.clips[i] @ self.matrix
        return np.concatenate([white, np.full((len(white), 1), CONSTANT, np.float32)], axis=1)


def train_ctc(clips, targets, n_symbols, epochs=CTC_EPOCHS, lr=CTC_LR, log=None, cosine=False):
    """One linear layer on standardised features. ``clips[i]`` gives a (frames, dim) float32 array; symbol 0 is blank."""
    torch.manual_seed(SEED)
    model = torch.nn.Linear(clips[0].shape[1], n_symbols)
    optimizer = torch.optim.Adam(model.parameters(), lr)
    steps = epochs * int(np.ceil(len(targets) / CTC_BATCH))
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, steps) if cosine else None
    loss_of = torch.nn.CTCLoss(zero_infinity=True)
    rng = np.random.default_rng(SEED)
    for epoch in range(epochs):
        order, losses = rng.permutation(len(targets)), []
        for start in range(0, len(order), CTC_BATCH):
            index = order[start:start + CTC_BATCH]
            batch = [torch.from_numpy(clips[i]) for i in index]
            scores = model(torch.nn.utils.rnn.pad_sequence(batch)).log_softmax(-1)
            loss = loss_of(scores, torch.cat([torch.tensor(targets[i]) for i in index]),
                           torch.tensor([len(b) for b in batch]), torch.tensor([len(targets[i]) for i in index]))
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            if schedule:
                schedule.step()
            losses.append(loss.item())
        if not np.isfinite(losses).all():
            raise SystemExit("non-finite CTC loss")
        if log and (epoch + 1) % 10 == 0:
            log(f"    epoch {epoch + 1}: train CTC loss {np.mean(losses):.3f}")
    return model


@torch.no_grad()
def greedy(model, clip, symbols):
    best = model(torch.from_numpy(clip)).argmax(-1).numpy()
    keep = np.append(True, best[1:] != best[:-1]) & (best != 0)
    return "".join(symbols[i - 1] for i in best[keep])


# --- intervals ---------------------------------------------------------------------------

class Bootstrap:
    """Speaker resamples shared by every score, so differences are paired. A score is sum(num) / sum(den)."""

    def __init__(self, n_speakers, n_boot=10000, seed=SEED):
        self.weights = np.random.default_rng(seed).multinomial(n_speakers, np.full(n_speakers, 1 / n_speakers), size=n_boot)

    def draws(self, num, den):
        """The estimate first, then one value per resample."""
        num, den = np.asarray(num, dtype=float), np.asarray(den, dtype=float)
        return np.append(num.sum() / den.sum(), (self.weights @ num) / (self.weights @ den))

    @staticmethod
    def interval(draws):
        return float(draws[0]), *map(float, np.percentile(draws[1:], [2.5, 97.5]))
