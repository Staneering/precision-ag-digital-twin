"""Benchmark the ingestion gate and the batched rollout."""
from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from backend import config
from backend.anomaly import AnomalyGate

torch.set_num_threads(1)


def bench(label, fn, reps=20):
    fn()
    t = time.perf_counter()
    for _ in range(reps):
        fn()
    print(f"{label}: {(time.perf_counter() - t) * 1000 / reps:.1f} ms")


def main() -> int:
    gate = AnomalyGate.load(config.MODEL_DIR / "anomaly_iforest.joblib")
    row = np.asarray(gate.center, dtype=np.float64).ravel()

    print(f"forest n_jobs: {gate.model.n_jobs}")
    bench("gate.score (one row, n_jobs as fitted)",
          lambda: gate.score(row))

    gate.model.n_jobs = 1
    bench("gate.score (one row, n_jobs=1)",
          lambda: gate.score(row))

    print("\n--- rollout: batch 1 vs batch 2 ---")
    from backend.features import FeatureScaler
    from backend.lstm_model import MoistureLSTM

    model = MoistureLSTM(n_features=len(config.LSTM_FEATURES), hidden=64, layers=2,
                         dropout=0.1)
    model.load_state_dict(torch.load(config.MODEL_DIR / "lstm_irrigation.pt",
                                     map_location="cpu"))
    model.eval()
    scaler = FeatureScaler.load(config.MODEL_DIR / "lstm_scaler.json")

    rng = np.random.default_rng(0)
    window = rng.normal(size=(config.LOOKBACK, 4)).astype(np.float32)
    cov = rng.normal(size=(config.HORIZON, 3)).astype(np.float32)

    def one():
        model._cache.clear()
        model.rollout(window, cov, scaler)

    bench("rollout batch 1 (96 steps)", one, reps=3)

    def two():
        model._cache.clear()
        w2 = np.stack([window, window], axis=0)
        c2 = np.stack([cov, cov * 1.1], axis=0)
        seq = torch.from_numpy(w2).clone()
        level = seq[:, -1, 0].clone()
        covt = torch.from_numpy(c2).transpose(0, 1).contiguous()
        with torch.no_grad():
            for step in range(config.HORIZON):
                d = model(seq).squeeze(-1)
                level = level + d
                seq[:, :-1, :] = seq[:, 1:, :].clone()
                seq[:, -1, 0] = level
                seq[:, -1, 1:] = covt[step]
        return level

    bench("rollout batch 2 (96 steps, both series)", two, reps=3)
    return 0


if __name__ == "__main__":
    sys.exit(main())
