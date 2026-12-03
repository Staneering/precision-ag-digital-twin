"""Micro-benchmark: cost of one rollout, and the effect of batching."""
from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from backend import config
from backend.features import FeatureScaler
from backend.lstm_model import MoistureLSTM

torch.set_num_threads(1)


def build():
    model = MoistureLSTM(n_features=len(config.LSTM_FEATURES), hidden=64, layers=2,
                         dropout=0.1)
    model.load_state_dict(torch.load(config.MODEL_DIR / "lstm_irrigation.pt",
                                     map_location="cpu"))
    model.eval()
    scaler = FeatureScaler.load(config.MODEL_DIR / "lstm_scaler.json")
    return model, scaler


def timeit(label, fn, reps=3):
    fn()  # warm
    best = min((lambda: (lambda t0: (fn(), (time.perf_counter() - t0) * 1000)[1])(
        time.perf_counter()))() for _ in range(reps))
    print(f"{label}: {best:.0f} ms")
    return best


def main() -> int:
    model, scaler = build()
    rng = np.random.default_rng(0)
    window = rng.normal(size=(config.LOOKBACK, 4)).astype(np.float32)
    cov = rng.normal(size=(config.HORIZON, 3)).astype(np.float32)

    timeit("single rollout (batch 1)", lambda: model.rollout(window, cov, scaler))

    # Batch the baseline + scenario rollouts together.
    def batched():
        model._cache.clear()
        w2 = np.stack([window, window], axis=0)          # (2, lookback, 4)
        c2 = np.stack([cov, cov * 1.1], axis=0)          # (2, horizon, 3)
        seq = torch.from_numpy(w2).clone()
        level = seq[:, -1, 0].clone()
        covt = torch.from_numpy(c2).transpose(0, 1).contiguous()   # (horizon, 2, 3)
        with torch.no_grad():
            for step in range(config.HORIZON):
                d = model(seq).squeeze(-1)
                level = level + d
                seq[:, :-1, :] = seq[:, 1:, :].clone()
                seq[:, -1, 0] = level
                seq[:, -1, 1:] = covt[step]
        return level

    timeit("batched rollout (batch 2)", batched)

    # How long does a single forward over the full window take?
    x = torch.from_numpy(window).unsqueeze(0)
    with torch.no_grad():
        timeit("one forward pass (96 steps)", lambda: model(x))
    return 0


if __name__ == "__main__":
    sys.exit(main())
