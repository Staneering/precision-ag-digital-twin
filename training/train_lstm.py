"""Train the LSTM irrigation forecaster (strategy 2B).

The model learns a one-step-ahead mapping from a 24 h history of
[Soil_Moisture, Soil_Temp, Ambient_Temp, Ambient_Humidity] to the next 15-min
soil-moisture step. Rolling that mapping out recursively for 96 steps yields
the 24 h decay curve, and because the rollout is fed with future covariates
rather than a fixed prediction, the digital twin can push hypothetical weather
through the same weights for its what-if engine.

Split is chronological (80/20): the validation block is strictly later in time
than the training block, so the reported error is a genuine forward-looking
forecast error rather than an interpolation artefact.

Training consumes the *sanitised* stream, not the raw one. The twin serves the
forecaster de-spiked packets (the anomaly gate quarantines faults and holds
the last known good reading), so training on raw telemetry would both poison
the loss with injected 99%-VWC spikes and create a train/serve mismatch. The
gate artefact used here is the same one that runs at inference time.
"""
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from backend import config
from backend.anomaly import AnomalyGate
from backend.features import FeatureScaler, make_delta_windows
from backend.lstm_model import MoistureLSTM

TRAIN_FRACTION = 0.8
EPOCHS = int(os.environ.get("LSTM_EPOCHS", 60))
PATIENCE = 8
BATCH_SIZE = 128
HIDDEN = 64
LAYERS = 2
DROPOUT = 0.1
LEARNING_RATE = 2e-3
SEED = 42


def rollout_metrics(model, scaler, series, origins, horizons) -> dict:
    """Recursive multi-step error at the requested horizons."""
    results = {}
    for horizon in horizons:
        errors = []
        for origin in origins:
            window = series[origin - config.LOOKBACK + 1 : origin + 1]
            start = origin + 1
            cov_future = series[start : start + config.HORIZON, 1:]
            if len(cov_future) < config.HORIZON:
                continue
            pred = model.rollout(window, cov_future, scaler)
            actual = scaler.inverse_transform_column(series[start : start + config.HORIZON, 0])
            errors.append(pred[:horizon] - actual[:horizon])
        err = np.concatenate(errors) if errors else np.array([np.nan])
        results[f"{horizon * config.STEP_MINUTES // 60}h"] = {
            "rmse": round(float(np.sqrt(np.nanmean(err ** 2))), 4),
            "mae": round(float(np.nanmean(np.abs(err))), 4),
        }
    return results


def sanitise_stream(df: pd.DataFrame) -> tuple[np.ndarray, int]:
    """De-spike the telemetry stream with the serving-time anomaly gate.

    Flagged packets are replaced by the last known good reading, exactly as
    the digital twin does when it holds state through a fault.
    """
    gate = AnomalyGate.load(config.MODEL_DIR / "anomaly_iforest.joblib")
    sensor_matrix = df[config.SENSOR_FEATURES].to_numpy(dtype=np.float64)
    flags = gate.score_many(sensor_matrix)

    raw = df[config.LSTM_FEATURES].to_numpy(dtype=np.float64)
    clean = raw.copy()
    held = 0
    for i, flagged in enumerate(flags):
        if flagged and i > 0:
            clean[i] = clean[i - 1]
            held += 1
    return clean, held


def main() -> None:
    torch.manual_seed(SEED)
    np.random.seed(SEED)
    torch.set_num_threads(8)

    df = pd.read_csv(config.DATA_CSV)
    raw, held = sanitise_stream(df)

    split = int(len(raw) * TRAIN_FRACTION)
    scaler = FeatureScaler.fit(raw[:split])
    series = scaler.transform(raw)

    train_series, val_series = series[:split], series[split:]
    X_train, y_train = make_delta_windows(train_series, config.LOOKBACK)
    X_val, y_val = make_delta_windows(val_series, config.LOOKBACK)

    # The first validation window straddles the split boundary; keep only
    # windows whose target lies strictly inside the validation block.
    X_train = X_train[: len(X_train) - config.LOOKBACK]
    y_train = y_train[: len(y_train) - config.LOOKBACK]

    model = MoistureLSTM(n_features=len(config.LSTM_FEATURES), hidden=HIDDEN,
                         layers=LAYERS, dropout=DROPOUT)
    criterion = nn.MSELoss()
    optimiser = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE, weight_decay=1e-5)

    train_loader = DataLoader(
        TensorDataset(torch.from_numpy(X_train), torch.from_numpy(y_train)),
        batch_size=BATCH_SIZE, shuffle=True, generator=torch.Generator().manual_seed(SEED),
    )
    val_loader = DataLoader(
        TensorDataset(torch.from_numpy(X_val), torch.from_numpy(y_val)),
        batch_size=BATCH_SIZE, shuffle=False,
    )

    best_val, best_state, wait = float("inf"), None, 0
    history = []
    for epoch in range(1, EPOCHS + 1):
        model.train()
        train_loss = 0.0
        for xb, yb in train_loader:
            optimiser.zero_grad()
            loss = criterion(model(xb), yb)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimiser.step()
            train_loss += loss.item() * xb.size(0)

        model.eval()
        val_loss = 0.0
        with torch.no_grad():
            for xb, yb in val_loader:
                val_loss += criterion(model(xb), yb).item() * xb.size(0)

        train_loss /= len(train_loader.dataset)
        val_loss /= len(val_loader.dataset)
        history.append({"epoch": epoch, "train_mse": round(train_loss, 6),
                        "val_mse": round(val_loss, 6)})

        if val_loss < best_val - 1e-6:
            best_val = val_loss
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
            wait = 0
        else:
            wait += 1
            if wait >= PATIENCE:
                print(f"early stop at epoch {epoch}")
                break

    model.load_state_dict(best_state)
    model.eval()

    # Persist the fitted weights before scoring, so a failure in the metric
    # pass can never discard a completed training run.
    scaler.save(config.MODEL_DIR / "lstm_scaler.json")
    torch.save(model.state_dict(), config.MODEL_DIR / "lstm_irrigation.pt")

    # ---- one-step metrics (reconstructed level, denormalised to % VWC) --
    with torch.no_grad():
        delta_pred = model(torch.from_numpy(X_val)).numpy()
    last_level = X_val[:, -1, 0]
    pred_next = last_level + delta_pred          # scaled moisture at t+1
    true_next = last_level + y_val               # scaled moisture at t+1
    one_step = {
        "rmse_scaled": round(float(np.sqrt(np.mean((pred_next - true_next) ** 2))), 5),
        "rmse_pct_vwc": round(float(np.sqrt(np.mean(
            ((pred_next - true_next) * scaler.std[0]) ** 2))), 4),
        "mae_pct_vwc": round(float(np.mean(
            np.abs((pred_next - true_next) * scaler.std[0]))), 4),
    }

    # ---- recursive multi-step metrics on the validation block ------------
    # Origins must leave a full 24 h rollout inside the validation block.
    last_origin = len(val_series) - config.HORIZON - 1
    origins = [config.LOOKBACK + i for i in
                range(0, last_origin - config.LOOKBACK + 1, 24)]
    horizons = [24, 48, 96]  # 6 h, 12 h, 24 h
    multi = rollout_metrics(model, scaler, val_series, origins, horizons)

    # ---- persistence baseline (tomorrow's moisture = today's) ------------
    baseline = {}
    for horizon in horizons:
        errs = []
        for origin in origins:
            start = origin + 1
            if start + config.HORIZON > len(val_series):
                continue
            actual = scaler.inverse_transform_column(
                val_series[start : start + config.HORIZON, 0])
            naive = np.repeat(scaler.inverse_transform_column(
                val_series[origin - 23 : origin + 1, 0])[-1], config.HORIZON)
            errs.append(naive[:horizon] - actual[:horizon])
        err = np.concatenate(errs)
        baseline[f"{horizon * config.STEP_MINUTES // 60}h"] = {
            "rmse": round(float(np.sqrt(np.mean(err ** 2))), 4),
            "mae": round(float(np.mean(np.abs(err))), 4),
        }

    metrics = {
        "train_rows": int(split),
        "val_rows": int(len(raw) - split),
        "sanitised_rows_held": int(held),
        "target_stream": "sanitised (anomaly-gate de-spiked)",
        "train_windows": int(len(X_train)),
        "val_windows": int(len(X_val)),
        "epochs_run": len(history),
        "best_val_mse_scaled": round(float(best_val), 8),
        "one_step": one_step,
        "multi_step_rollout": multi,
        "persistence_baseline": baseline,
        "lookback": config.LOOKBACK,
        "horizon": config.HORIZON,
        "hidden": HIDDEN,
        "layers": LAYERS,
        "dropout": DROPOUT,
        "learning_rate": LEARNING_RATE,
        "batch_size": BATCH_SIZE,
        "seed": SEED,
        "history": history,
    }

    with open(config.MODEL_DIR / "lstm_metrics.json", "w", encoding="utf-8") as fh:
        json.dump(metrics, fh, indent=2)

    print(json.dumps({k: v for k, v in metrics.items() if k != "history"}, indent=2))
    print(f"saved -> {config.MODEL_DIR / 'lstm_irrigation.pt'}")


if __name__ == "__main__":
    main()
