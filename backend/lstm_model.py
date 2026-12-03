"""LSTM irrigation forecaster (strategy 2B).

A seq2one LSTM over deep 24 h histories of [Soil_Moisture, Soil_Temp,
Ambient_Temp, Ambient_Humidity] that predicts the *change* in soil moisture
over the next 15-minute step. Predicting the change rather than the absolute
level keeps the forecast anchored to the observed root-zone moisture: the
rollout carries the current level forward and adds the learned dynamics, so a
field that is wet stays wet and a pre-irrigation impulse is honoured instead of
being averaged away toward the population mean.

Because prediction is one-step-ahead with covariates, the model rolls out
recursively for a full 24 h decay curve - and, crucially for the digital
twin's "what-if" engine, the future weather it is fed during rollout can be
hypothetical (e.g. a 40 degC Sahelian wind shift) rather than observed.
"""
from __future__ import annotations

import numpy as np
import torch
from torch import nn

from .config import HORIZON, LOOKBACK


class MoistureLSTM(nn.Module):
    """Input (batch, lookback, 4 features) -> next-step *change* in moisture."""

    def __init__(self, n_features: int = 4, hidden: int = 64, layers: int = 2,
                 dropout: float = 0.1):
        super().__init__()
        self.lstm = nn.LSTM(
            input_size=n_features,
            hidden_size=hidden,
            num_layers=layers,
            batch_first=True,
            dropout=dropout if layers > 1 else 0.0,
        )
        self.head = nn.Sequential(
            nn.Linear(hidden, 32),
            nn.ReLU(),
            nn.Linear(32, 1),
        )
        self._cache: dict[tuple, np.ndarray] = {}

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out, _ = self.lstm(x)
        return self.head(out[:, -1, :]).squeeze(-1)

    # ------------------------------------------------------------ rollout --
    @torch.no_grad()
    def rollout(self, window: np.ndarray, future_covariates: np.ndarray,
                scaler) -> np.ndarray:
        """Recursive multi-step forecast of the soil-moisture decay curve.

        window            : (lookback, 4) scaled history ending at "now"
        future_covariates : (horizon, 3) scaled [Soil_Temp, Ambient_Temp,
                            Ambient_Humidity] for every future step - observed
                            persistence for a plain forecast, scenario weather
                            for a what-if simulation
        returns           : (horizon,) soil moisture in real %VWC units
        """
        window = np.asarray(window, dtype=np.float32).copy()
        future_covariates = np.asarray(future_covariates, dtype=np.float32)
        if future_covariates.shape[0] < HORIZON:
            raise ValueError("future_covariates shorter than HORIZON")

        # The recursion re-reads the whole window at every step, so the same
        # (window, covariates) pair recurs often - the twin polls the forecast
        # on every tick and the what-if engine reuses the baseline rollout.
        # Cache the last result so a repeat costs nothing.
        key = (window.tobytes(), future_covariates.tobytes())
        hit = self._cache.get(key)
        if hit is not None:
            return hit

        seq = torch.from_numpy(window).unsqueeze(0).clone()
        level = float(seq[0, -1, 0].item())   # scaled moisture at "now"
        preds = np.empty(HORIZON, dtype=np.float64)
        cov = torch.from_numpy(future_covariates)
        for step in range(HORIZON):
            level = level + float(self(seq).item())
            preds[step] = level
            # Slide the window left by one and write the new row into the
            # vacated slot. Cheaper than rebuilding the tensor every step.
            seq[:, :-1, :] = seq[:, 1:, :].clone()
            seq[0, -1, 0] = level
            seq[0, -1, 1:] = cov[step]

        values = scaler.inverse_transform_column(preds, 0)
        if len(self._cache) >= 8:
            self._cache.clear()
        self._cache[key] = values
        return values
