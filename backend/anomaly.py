"""Isolation Forest ingestion gate (strategy 2A).

Unsupervised security gate at the telemetry interface: scores every incoming
packet against the structural distribution of the six sensor variables and
flags electrical packet dropout, calibration drift, and detached-probe faults.
While the gate is latched, automated downstream logic (irrigation scheduler and
fertigation dosing) is paused so a faulty reading can never flood or burn the
crop.

The gate has two cooperating layers, both fitted without labels:

1. Adaptive physical envelope - the strategy's "uncorrupted historical
   bounds". Per feature, a robust centre (median) and spread (1.4826 x MAD) are
   computed, and the admissible limit is derived from the population's own
   99th-percentile reach: ``L = max(2 x q99, q99 + 1)`` in robust-z units.
   A reading beyond its limit is physically implausible for that instrument
   (a 99% VWC spike, a 0.1 dS/m dead-circuit drop, a -40 degC unplugged
   DHT). Limits are per feature because pH is legitimately wide-tailed here:
   fertigation resets pH to 5.8, which makes the distribution bimodal and its
   MAD small, while every other axis is tightly bounded.

2. Isolation Forest - multivariate structural scoring. The forest is fitted
   to the clean core (rows inside the envelope) so it learns the shape of the
   healthy manifold rather than memorising the fault signatures. A forest
   alarm only becomes a gate trip when corroborated by at least two features
   jointly deviating, which is the signature of a probe leaving wet soil
   (EC and moisture collapse together while microclimatic trends hold).
"""
from __future__ import annotations

import joblib
import numpy as np
from sklearn.ensemble import IsolationForest

from .config import SENSOR_FEATURES

MAD_TO_SIGMA = 1.4826   # scale MAD into a standard-deviation equivalent
LIMIT_SCALE = 2.0       # multiple of the population's 99th-percentile reach
LIMIT_MARGIN = 1.0      # absolute floor on that multiple
CORROBORATION = 0.5     # joint-deviation test at half the physical limit
MIN_JOINT_FEATURES = 2  # features that must deviate together
STRUCTURAL_PCTL = 5.0   # forest score percentile defining structural isolation


class AnomalyGate:
    """Thin wrapper so the server never touches sklearn internals directly."""

    def __init__(self, model: IsolationForest, features: list[str] | None = None,
                 center=None, spread=None, limits=None, threshold=None):
        self.model = model
        self.features = list(features or SENSOR_FEATURES)
        self.center = None if center is None else np.asarray(center, dtype=np.float64)
        self.spread = None if spread is None else np.asarray(spread, dtype=np.float64)
        self.limits = None if limits is None else np.asarray(limits, dtype=np.float64)
        self.threshold = threshold

    # ------------------------------------------------------------- train --
    @classmethod
    def fit(cls, X: np.ndarray, contamination: float = 0.02, seed: int = 42) -> "AnomalyGate":
        X = np.asarray(X, dtype=np.float64)

        # Step 1 - robust envelope of the uncorrupted signal.
        center = np.median(X, axis=0)
        spread = np.median(np.abs(X - center), axis=0) * MAD_TO_SIGMA
        spread = np.maximum(spread, 1e-6)
        z = np.abs(X - center) / spread
        q99 = np.percentile(z, 99, axis=0)
        limits = np.maximum(q99 * LIMIT_SCALE, q99 + LIMIT_MARGIN)
        core_mask = np.all(z <= limits, axis=1)

        # Step 2 - fit the forest to the clean core only.
        model = IsolationForest(
            n_estimators=300,
            contamination=contamination,
            random_state=seed,
            n_jobs=1,  # per-call parallelism would dominate single-packet scoring
        )
        model.fit(X[core_mask])

        # Step 3 - structural threshold on the healthy manifold.
        core_scores = model.decision_function(X[core_mask])
        threshold = float(np.percentile(core_scores, STRUCTURAL_PCTL))

        return cls(model, features=SENSOR_FEATURES, center=center, spread=spread,
                   limits=limits, threshold=threshold)

    # ------------------------------------------------------------ infer ---
    def _z(self, row: np.ndarray) -> np.ndarray:
        return np.abs(np.asarray(row, dtype=np.float64).ravel() - self.center) / self.spread

    def _evaluate(self, row: np.ndarray) -> dict:
        z = self._z(row)
        breaches = np.flatnonzero(z > self.limits)
        near = np.flatnonzero(z > CORROBORATION * self.limits)
        score = float(self.model.decision_function(
            np.asarray(row, dtype=np.float64).reshape(1, -1))[0])

        hard = len(breaches) > 0
        structural = (score < self.threshold) and len(near) >= MIN_JOINT_FEATURES
        is_anomaly = bool(hard or structural)

        if hard:
            offending = [self.features[i] for i in breaches]
            mode = "physical"
        elif structural:
            offending = [self.features[i] for i in near]
            mode = "structural"
        else:
            offending = []
            mode = "nominal"

        return {
            "is_anomaly": is_anomaly,
            "alarm_score": round(float(np.clip(0.5 - score, 0.0, 1.0) * 2.0), 4),
            "offending": offending,
            "mode": mode,
            "forest_score": round(score, 5),
        }

    def score(self, row) -> dict:
        """Score one packet (ordered per ``self.features``)."""
        return self._evaluate(np.asarray(row, dtype=np.float64).ravel())

    def score_many(self, rows) -> np.ndarray:
        """Vectorised batch scoring -> boolean array of anomaly flags."""
        rows = np.asarray(rows, dtype=np.float64)
        z = np.abs(rows - self.center) / self.spread
        hard = np.any(z > self.limits, axis=1)
        scores = self.model.decision_function(rows)
        near = np.sum(z > CORROBORATION * self.limits, axis=1) >= MIN_JOINT_FEATURES
        return hard | ((scores < self.threshold) & near)

    def score_many_detailed(self, rows) -> list[dict]:
        """Batch scoring returning the full verdict for every row.

        ``score`` re-enters the estimator once per packet, and on a single row
        that estimator overhead dwarfs the tree walk itself - tens of
        milliseconds for one reading. The twin replays a fixed log, so the
        whole verdict table is produced by one batched forest call and then
        read back by index. The numbers are identical to ``score``: the
        forest's per-row score does not depend on what else is in the batch.
        """
        rows = np.asarray(rows, dtype=np.float64)
        if rows.ndim == 1:
            rows = rows.reshape(1, -1)
        z = np.abs(rows - self.center) / self.spread
        scores = self.model.decision_function(rows)
        hard_mask = z > self.limits
        near_mask = z > CORROBORATION * self.limits
        near_counts = near_mask.sum(axis=1)

        verdicts = []
        for i in range(len(rows)):
            breaches = np.flatnonzero(hard_mask[i])
            near = np.flatnonzero(near_mask[i])
            score = float(scores[i])
            hard = breaches.size > 0
            structural = (score < self.threshold) and near_counts[i] >= MIN_JOINT_FEATURES
            if hard:
                offending = [self.features[j] for j in breaches]
                mode = "physical"
            elif structural:
                offending = [self.features[j] for j in near]
                mode = "structural"
            else:
                offending = []
                mode = "nominal"
            verdicts.append({
                "is_anomaly": bool(hard or structural),
                "alarm_score": round(float(np.clip(0.5 - score, 0.0, 1.0) * 2.0), 4),
                "offending": offending,
                "mode": mode,
                "forest_score": round(score, 5),
            })
        return verdicts

    # ----------------------------------------------------------- persist --
    def save(self, path):
        joblib.dump(
            {
                "model": self.model,
                "features": self.features,
                "center": self.center,
                "spread": self.spread,
                "limits": self.limits,
                "threshold": self.threshold,
            },
            str(path),
        )

    @classmethod
    def load(cls, path) -> "AnomalyGate":
        blob = joblib.load(str(path))
        return cls(
            model=blob["model"],
            features=blob["features"],
            center=blob.get("center"),
            spread=blob.get("spread"),
            limits=blob.get("limits"),
            threshold=blob.get("threshold"),
        )
