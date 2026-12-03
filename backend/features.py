"""Feature scaling and time-series windowing shared by training and serving."""
import json

import numpy as np


class FeatureScaler:
    """Per-feature standardisation fitted on the training split only.

    Kept as a tiny serialisable class (mean/std JSON) rather than sklearn's
    StandardScaler so the LSTM artefact bundle is self-contained and the
    digital-twin server never needs the training dataframe to serve.
    """

    def __init__(self, mean=None, std=None):
        self.mean = None if mean is None else np.asarray(mean, dtype=np.float64)
        self.std = None if std is None else np.asarray(std, dtype=np.float64)

    @classmethod
    def fit(cls, values: np.ndarray) -> "FeatureScaler":
        values = np.asarray(values, dtype=np.float64)
        return cls(mean=values.mean(axis=0), std=values.std(axis=0))

    def transform(self, values: np.ndarray) -> np.ndarray:
        return (np.asarray(values, dtype=np.float64) - self.mean) / self.std

    def inverse_transform(self, values: np.ndarray) -> np.ndarray:
        return np.asarray(values, dtype=np.float64) * self.std + self.mean

    def inverse_transform_column(self, values: np.ndarray, index: int = 0) -> np.ndarray:
        """Undo the scaling for a single feature column."""
        return np.asarray(values, dtype=np.float64) * self.std[index] + self.mean[index]

    def save(self, path):
        path = str(path)
        with open(path, "w", encoding="utf-8") as fh:
            json.dump({"mean": self.mean.tolist(), "std": self.std.tolist()}, fh)

    @classmethod
    def load(cls, path) -> "FeatureScaler":
        with open(str(path), encoding="utf-8") as fh:
            blob = json.load(fh)
        return cls(mean=blob["mean"], std=blob["std"])


def make_windows(series: np.ndarray, lookback: int):
    """Rolling windows: X = series[i:i+lookback], y = series[i+lookback].

    ``series`` is already scaled; the target column (soil moisture) must be
    column 0 so single-step prediction and recursive rollout stay aligned.
    """
    X, y = [], []
    for i in range(len(series) - lookback):
        X.append(series[i : i + lookback])
        y.append(series[i + lookback, 0])
    return np.asarray(X, dtype=np.float32), np.asarray(y, dtype=np.float32)


def make_delta_windows(series: np.ndarray, lookback: int):
    """Rolling windows whose target is the *change* in soil moisture.

    Predicting the change keeps the forecast anchored to the observed level:
    the rollout carries the current moisture forward and adds the learned
    dynamics, instead of regressing toward the population mean.
    """
    X, y = [], []
    for i in range(len(series) - lookback):
        X.append(series[i : i + lookback])
        y.append(series[i + lookback, 0] - series[i + lookback - 1, 0])
    return np.asarray(X, dtype=np.float32), np.asarray(y, dtype=np.float32)
