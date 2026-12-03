"""NumPy inference for the Bigdata ICT episode model (trained before 2026-11-27)."""
from pathlib import Path

import numpy as np

MODEL = Path(__file__).with_name("linac_ict_attention.npz")
# ATF dcct_bunch_population.cpp uses 2.8847e9 stored electrons per mA.
DR_MA_PER_MODEL_UNIT = 1e10 / 2.8847e9


class ICTPreview:
    def __init__(self, path=MODEL):
        with np.load(path, allow_pickle=False) as data:
            self.params = dict(data)
        self.knobs = self.params["knobs"].tolist()
        self.outputs = self.params["outputs"].tolist()
        self.groups = self.params["groups"].tolist()

    def encode(self, settings):
        x = np.asarray(settings, dtype=float)
        if x.ndim != 2 or x.shape[1] != len(self.knobs) or not len(x) or not np.isfinite(x).all():
            raise ValueError("Expected finite settings for all 17 knobs.")
        phase = self.params["phase"]
        angle = np.deg2rad(x[:, phase])
        return np.column_stack([np.sin(angle), np.cos(angle), x[:, ~phase]])

    def predict(self, group, initial, measured, candidates):
        """Return LN0, LNE and DR in units of 10^10 particles."""
        cal = self.encode(initial)
        y = np.asarray(measured, dtype=float)
        if (len(np.unique(cal.round(8), axis=0)) != len(cal) or y.shape != (len(cal), 3)
                or not np.isfinite(y).all()):
            raise ValueError("Supply distinct valid initial settings and their three ICT readings.")
        if group not in self.groups:
            raise ValueError(f"Unsupported group {group}")
        queries = self.encode(candidates)
        scale = self.params["scale"]
        width = np.maximum(cal.std(0), scale * .1)
        center = cal.mean(0)
        cal_norm = ((cal - center) / width).clip(-6, 6)
        query_norm = ((queries - center) / width).clip(-6, 6)
        y_center = y.mean(0)
        y_scale = y.std(0).clip(.01)
        values = (y - y_center) / y_scale
        family = np.array([name == group for name in self.groups])

        batches = []
        for start in range(0, len(queries), 128):
            batch = slice(start, start + 128)
            diff = (queries[batch, None] - cal) / scale
            logits = -np.log(np.square(diff).sum(-1).clip(1e-12))
            gap = query_norm[batch, None] - cal_norm
            shape = gap.shape[:2]
            features = np.concatenate([
                gap, logits.clip(-10, 10)[:, :, None] / 5,
                np.broadcast_to(values, (*shape, 3)),
                np.broadcast_to(family, (*shape, len(family))),
            ], axis=-1)
            estimates = []
            for w1, b1, w2, b2 in zip(*(self.params[k] for k in ("w1", "b1", "w2", "b2"))):
                hidden = np.tanh(features @ w1.T + b1)
                log_weights = logits[:, :, None] + 2 * np.tanh(hidden @ w2.T + b2)
                weights = np.exp(log_weights - log_weights.max(axis=1, keepdims=True))
                weights /= weights.sum(axis=1, keepdims=True)
                estimates.append((weights * values).sum(axis=1) * y_scale + y_center)
            batches.append(np.mean(estimates, axis=0))
        return np.concatenate(batches)
