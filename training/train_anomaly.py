"""Train the Isolation Forest anomaly gate on the Monguno synthetic dataset.

Unsupervised by design (strategy 2A): the gate never sees Anomaly_Label. The
labels are used only afterwards, as an independent audit of how well the gate
reproduces the injected fault taxonomy (spike / drift / zero), plus a
constructed detached-probe scenario for the multivariate case named in the
strategy (EC and moisture collapse together while microclimatic trends hold).
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix, f1_score, precision_score, recall_score

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from backend import config
from backend.anomaly import AnomalyGate


def fault_masks(df: pd.DataFrame) -> dict:
    spike = df["Soil_Moisture"] == 99.0
    drift = (df["Electrical_Conductivity"] == 0.1) & ~spike
    zero = df["Ambient_Temp"] == -40.0
    return {"spike": spike, "drift": drift, "zero": zero}


def detached_probe_scenario(df: pd.DataFrame, y: np.ndarray, n: int = 600,
                             seed: int = 0) -> np.ndarray:
    """Probe leaves wet soil: EC and moisture collapse, microclimate stable."""
    rng = np.random.default_rng(seed)
    healthy = df.loc[y == 0, config.SENSOR_FEATURES].to_numpy(dtype=np.float64)
    probe = healthy[rng.choice(len(healthy), n, replace=False)].copy()
    probe[:, config.SENSOR_FEATURES.index("Soil_Moisture")] = probe[:, 2] * 0.55 - 1.0
    probe[:, config.SENSOR_FEATURES.index("Electrical_Conductivity")] *= 0.45
    return probe


def main() -> None:
    df = pd.read_csv(config.DATA_CSV)
    X = df[config.SENSOR_FEATURES].to_numpy(dtype=np.float64)
    y = df["Anomaly_Label"].to_numpy(dtype=int)

    gate = AnomalyGate.fit(X, contamination=0.02)
    flagged = gate.score_many(X)

    masks = fault_masks(df)
    per_type = {
        name: {
            "instances": int(m.sum()),
            "recall": round(float(flagged[m].mean()), 4),
        }
        for name, m in masks.items()
    }

    probe = detached_probe_scenario(df, y)
    probe_detected = float(gate.score_many(probe).mean())

    metrics = {
        "rows": int(len(df)),
        "labelled_anomalies": int(y.sum()),
        "flagged_by_gate": int(flagged.sum()),
        "precision": round(float(precision_score(y, flagged)), 4),
        "recall": round(float(recall_score(y, flagged)), 4),
        "f1": round(float(f1_score(y, flagged)), 4),
        "confusion": confusion_matrix(y, flagged).tolist(),
        "false_positive_rate_healthy": round(float(flagged[y == 0].mean()), 6),
        "recall_by_fault_type": per_type,
        "detached_probe_detection": round(probe_detected, 4),
        "physical_limits_robust_z": [round(float(v), 3) for v in gate.limits],
        "structural_threshold": round(float(gate.threshold), 5),
    }

    model_path = config.MODEL_DIR / "anomaly_iforest.joblib"
    gate.save(model_path)
    with open(config.MODEL_DIR / "anomaly_metrics.json", "w", encoding="utf-8") as fh:
        json.dump(metrics, fh, indent=2)

    print(json.dumps(metrics, indent=2))
    print(f"saved -> {model_path}")


if __name__ == "__main__":
    main()
