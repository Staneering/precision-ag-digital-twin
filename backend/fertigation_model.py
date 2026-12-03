"""Trained fertigation dose-response model (v1).

Strategy section 2C asks for a fertigation model that watches measured EC
against the tomato band and triggers proportional volumetric nutrient dosing.
The algorithmic logic array in `backend/fertigation.py` implements that as
closed-form arithmetic and stays in place as the rule-based controller.

This module is the learned counterpart of that array. Instead of computing a
dose arithmetically from the current EC deficit, it predicts the root-zone EC
that a *candidate* dose leaves behind three hours later. A controller can then
search the candidate dose space for the dose that lands closest to the target
band, which is the formulation the fertv2 dataset notes prescribe:

    "At deployment, the model must evaluate candidate doses to forecast
     resulting EC, with independent dose limits and an agronomically verified
     EC target."

Two properties matter more than the estimator choice:

* The feature builder lives here, not in the training script, so the model
  cannot drift between training and serving. Both the trainer and the runtime
  call `build_features` on the same rolling history.
* Dose limits are supplied by the caller. The model never embeds a dose
  ceiling, because a ceiling is an agronomic decision, not a learned one.

Why two stages. A dose is dispensed on roughly one telemetry packet in
seventy, so a single fit over the whole season spends almost all of its
capacity on the no-dose rows and under-resolves the dose response - measured
as a response slope about a third of the simulator's true value. The model is
therefore split along the only axis that matters:

    predicted EC after 3 h = baseline(state)  +  increment(state, dose)

`baseline` is fitted on the rows where no dose was dispensed, so it learns the
natural trajectory from the whole season. `increment` is fitted on the rows
where a dose *was* dispensed, against the baseline's own prediction, so it
learns the dose response from the only rows that contain one. The increment
is near-linear in the dose with a mild dependence on root temperature and pH,
which is what the fertv2 replay shows.

Training data is the synthetic fertv2 replay, so the model learns that
simulator's dose-response law. It is not calibrated against field soil
chemistry, and the millilitre scale it learned is the simulator's.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

# ---------------------------------------------------------------- history ---
# 12 h of 15-minute history. The deepest lag the model reads is 48 steps, so
# the window holds rows t-48..t inclusive (49 samples); the fertv2 dose
# response decays over roughly two days, so 12 h of raw EC plus an explicit
# "hours since last dose" term covers the observed dynamics.
HISTORY_STEPS = 49
LAGS_STEPS = (1, 3, 6, 12, 24, 48)
ROLL_STEPS = (12, 48)

# The target is the EC exactly 12 steps (3 h) after the current sample.
TARGET_OFFSET_STEPS = 12

FEATURE_NAMES = (
    # current state
    "ec_now",
    "ph_now",
    "soil_temp_now",
    "soil_moisture_now",
    "ambient_temp_now",
    "ambient_humidity_now",
    "irrigation_state",
    "hour_sin",
    "hour_cos",
    # the decision being evaluated
    "candidate_dose_ml",
    "dose_event",
    "tsld_hours",
    # EC history
    "ec_lag_1",
    "ec_lag_3",
    "ec_lag_6",
    "ec_lag_12",
    "ec_lag_24",
    "ec_lag_48",
    "ec_roll_12_mean",
    "ec_roll_12_std",
    "ec_roll_48_mean",
    "ec_roll_48_std",
    "ec_delta_3h",
    "ec_delta_12h",
    # other channels
    "soil_temp_lag_6",
    "soil_temp_lag_24",
    "soil_moisture_lag_24",
    "ambient_temp_lag_24",
    "ambient_humidity_lag_24",
    "ph_lag_6",
)

# The dose response is modelled against the baseline's prediction. The dose
# itself carries the response; the three interactions let its slope follow
# root temperature, pH and the current EC, all centred on their training
# means so the intercept stays interpretable as "increment at zero dose".
INCREMENT_FEATURE_NAMES = ("dose_ml", "dose_x_soil_temp", "dose_x_ph", "dose_x_ec")

# Column names in the fertv2 telemetry.
COL_EC = "Electrical_Conductivity"
COL_PH = "Soil_pH"
COL_SOIL_TEMP = "Soil_Temp"
COL_SOIL_MOISTURE = "Soil_Moisture"
COL_AMBIENT_TEMP = "Ambient_Temp"
COL_AMBIENT_HUMIDITY = "Ambient_Humidity"
COL_IRRIGATION = "Irrigation_State"
COL_HOUR = "Hour"
COL_DOSE = "Fertilizer_Dose_mL"
COL_TSLD = "Time_Since_Last_Dose_Hours"


def _f(row: dict, key: str, default: float = 0.0) -> float:
    """Read one numeric field, mapping missing or non-finite values to a default."""
    value = row.get(key, default)
    if value is None:
        return default
    try:
        value = float(value)
    except (TypeError, ValueError):
        return default
    if not np.isfinite(value):
        return default
    return value


def build_features(history: list[dict], candidate_dose_ml: float,
                   tsld_hours: float) -> dict:
    """Feature row for one (state, candidate dose) pair.

    history        : the last HISTORY_STEPS telemetry rows, oldest first, with
                     the current sample last. Each row is a dict keyed by the
                     fertv2 column names.
    candidate_dose_ml : the dose under evaluation, in millilitres. This is the
                     quantity the model learns a response for, so the same
                     history yields a different prediction for every candidate.
    tsld_hours    : hours elapsed since the last dose *strictly before* the
                     current sample. It is deliberately not reset by the
                     candidate dose: the age of the previous application tells
                     the model how much of that dose is still in the root zone,
                     and zeroing it would hide the state a dosing decision
                     actually depends on. A candidate dose is signalled
                     separately by the `dose_event` flag.
    """
    if len(history) < HISTORY_STEPS:
        raise ValueError(
            f"need {HISTORY_STEPS} history rows, got {len(history)}"
        )

    now = history[-1]
    ec_now = _f(now, COL_EC)
    hour = _f(now, COL_HOUR)
    dose = float(candidate_dose_ml)

    def lag(k: int) -> dict:
        return history[-1 - k]

    ec_values = np.array([_f(r, COL_EC) for r in history], dtype=np.float64)
    roll_12 = ec_values[-ROLL_STEPS[0]:]
    roll_48 = ec_values[-ROLL_STEPS[1]:]

    features = {
        "ec_now": ec_now,
        "ph_now": _f(now, COL_PH),
        "soil_temp_now": _f(now, COL_SOIL_TEMP),
        "soil_moisture_now": _f(now, COL_SOIL_MOISTURE),
        "ambient_temp_now": _f(now, COL_AMBIENT_TEMP),
        "ambient_humidity_now": _f(now, COL_AMBIENT_HUMIDITY),
        "irrigation_state": _f(now, COL_IRRIGATION),
        "hour_sin": float(np.sin(2 * np.pi * hour / 24.0)),
        "hour_cos": float(np.cos(2 * np.pi * hour / 24.0)),
        "candidate_dose_ml": dose,
        "dose_event": 1.0 if dose > 0 else 0.0,
        "tsld_hours": float(tsld_hours),
        "ec_roll_12_mean": float(roll_12.mean()),
        "ec_roll_12_std": float(roll_12.std()),
        "ec_roll_48_mean": float(roll_48.mean()),
        "ec_roll_48_std": float(roll_48.std()),
    }
    for k in LAGS_STEPS:
        features[f"ec_lag_{k}"] = _f(lag(k), COL_EC)
    features["ec_delta_3h"] = ec_now - features["ec_lag_12"]
    features["ec_delta_12h"] = ec_now - features["ec_lag_48"]

    features["soil_temp_lag_6"] = _f(lag(6), COL_SOIL_TEMP)
    features["soil_temp_lag_24"] = _f(lag(24), COL_SOIL_TEMP)
    features["soil_moisture_lag_24"] = _f(lag(24), COL_SOIL_MOISTURE)
    features["ambient_temp_lag_24"] = _f(lag(24), COL_AMBIENT_TEMP)
    features["ambient_humidity_lag_24"] = _f(lag(24), COL_AMBIENT_HUMIDITY)
    features["ph_lag_6"] = _f(lag(6), COL_PH)

    return {name: float(features[name]) for name in FEATURE_NAMES}


def increment_matrix(X: np.ndarray, centers: dict,
                     feature_names: tuple[str, ...] = FEATURE_NAMES) -> np.ndarray:
    """Design matrix for the dose-increment stage.

    Kept next to `increment_features` so the trainer's vectorised path and
    the runtime's single-row path cannot drift apart.
    """
    dose = X[:, feature_names.index("candidate_dose_ml")]
    soil_temp = X[:, feature_names.index("soil_temp_now")]
    ph = X[:, feature_names.index("ph_now")]
    ec = X[:, feature_names.index("ec_now")]
    return np.column_stack([
        dose,
        dose * (soil_temp - centers["soil_temp"]),
        dose * (ph - centers["ph"]),
        dose * (ec - centers["ec"]),
    ])


def increment_features(features: dict, centers: dict) -> list[float]:
    """Design row for the dose-increment stage."""
    dose = float(features["candidate_dose_ml"])
    return [
        dose,
        dose * (float(features["soil_temp_now"]) - centers["soil_temp"]),
        dose * (float(features["ph_now"]) - centers["ph"]),
        dose * (float(features["ec_now"]) - centers["ec"]),
    ]


def increment_matrix_for_doses(base_features: dict, doses, centers: dict
                               ) -> np.ndarray:
    """Increment design matrix for a whole candidate dose grid.

    The baseline does not depend on the candidate dose, so the grid is built
    from one dose-free feature row and the doses are substituted in one go.
    That keeps a dose search to two estimator calls instead of two per
    candidate, which matters because the controller runs inside a request.
    """
    doses = np.asarray(list(doses), dtype=np.float64)
    soil_temp = float(base_features["soil_temp_now"])
    ph = float(base_features["ph_now"])
    ec = float(base_features["ec_now"])
    return np.column_stack([
        doses,
        doses * (soil_temp - centers["soil_temp"]),
        doses * (ph - centers["ph"]),
        doses * (ec - centers["ec"]),
    ])


class FertigationModel:
    """Loaded fertigation dose-response model.

    The wrapped pair of estimators turns a (state, candidate dose) pair into
    the EC that will be measured three hours later: a baseline trained on the
    no-dose rows, plus a dose increment trained on the dose rows.
    """

    def __init__(self, baseline, increment=None, meta: dict | None = None,
                 feature_names: tuple[str, ...] = FEATURE_NAMES):
        self.baseline = baseline
        self.increment = increment
        self.meta = meta or {}
        self.feature_names = tuple(feature_names)

    # ---------------------------------------------------------- artefacts --
    def save(self, path) -> None:
        import joblib

        joblib.dump(
            {
                "baseline": self.baseline,
                "increment": self.increment,
                "feature_names": self.feature_names,
                "meta": self.meta,
            },
            Path(path),
        )

    @classmethod
    def load(cls, path) -> "FertigationModel":
        import joblib

        blob = joblib.load(str(path))
        return cls(blob["baseline"], blob.get("increment"), blob.get("meta", {}),
                   blob.get("feature_names", FEATURE_NAMES))

    # ---------------------------------------------------------- prediction --
    @property
    def _centers(self) -> dict:
        return self.meta.get("increment_centers", {
            "soil_temp": 0.0, "ph": 0.0, "ec": 0.0})

    def _baseline_and_increment(self, history: list[dict], doses, tsld_hours: float):
        """Evaluate the baseline once and the increment over a dose grid.

        The baseline is the no-dose trajectory, so it never sees the candidate
        dose: one evaluation serves every candidate, and the single-dose and
        grid paths cannot disagree.
        """
        base_features = build_features(history, 0.0, tsld_hours)
        base_row = np.array(
            [[base_features[name] for name in self.feature_names]],
            dtype=np.float64)
        base = float(self.baseline.predict(base_row)[0])
        if self.increment is None:
            return base, None
        inc = self.increment.predict(
            increment_matrix_for_doses(base_features, doses, self._centers))
        return base, np.asarray(inc, dtype=np.float64)

    def predict_ec_after(self, history: list[dict], candidate_dose_ml: float,
                         tsld_hours: float) -> float:
        """Predicted root-zone EC three hours after the candidate dose."""
        base, inc = self._baseline_and_increment(
            history, [float(candidate_dose_ml)], tsld_hours)
        if inc is None:
            return base
        return base + float(inc[0])

    def predict_ec_after_many(self, history: list[dict], doses,
                              tsld_hours: float) -> np.ndarray:
        """Predicted EC for a whole candidate dose grid, in one call."""
        doses = np.asarray(list(doses), dtype=np.float64)
        if doses.size == 0:
            return np.empty(0, dtype=np.float64)
        base, inc = self._baseline_and_increment(history, doses, tsld_hours)
        if inc is None:
            return np.full(doses.size, base, dtype=np.float64)
        return base + inc

    def dose_response_curve(self, history: list[dict], doses, tsld_hours: float
                            ) -> list[dict]:
        """Predicted EC against a candidate dose grid, for inspection."""
        doses = list(doses)
        predictions = self.predict_ec_after_many(history, doses, tsld_hours)
        return [
            {"dose_ml": round(float(d), 3), "predicted_ec": round(float(p), 4)}
            for d, p in zip(doses, predictions)
        ]

    # ----------------------------------------------------------- controller --
    def choose_dose(self, history: list[dict], target_ec: float,
                    tsld_hours: float, min_ml: float, max_ml: float,
                    step_ml: float = 0.25) -> dict:
        """Pick the smallest candidate dose that reaches the target EC.

        min_ml / max_ml are the caller's independent dose limits; the model
        does not carry a ceiling of its own. When even the largest allowed
        dose falls short of the target the result is flagged
        ``achievable: False`` rather than dosing to the limit blindly, so the
        caller can defer rather than over-fertilise.
        """
        min_ml = float(min_ml)
        max_ml = float(max_ml)
        step_ml = float(step_ml)
        if max_ml < min_ml:
            raise ValueError("max_ml below min_ml")
        if step_ml <= 0:
            raise ValueError("step_ml must be positive")

        grid = np.arange(min_ml, max_ml + step_ml / 2.0, step_ml)

        # One baseline evaluation and one increment evaluation serve the whole
        # search, including the "do not dose" candidate.
        candidates = np.concatenate([[0.0], grid])
        base, inc = self._baseline_and_increment(history, candidates, tsld_hours)
        if inc is None:
            predictions = np.full(candidates.size, base, dtype=np.float64)
        else:
            predictions = base + inc
        no_dose_ec = float(predictions[0])
        grid_predictions = predictions[1:]
        # "No dose" is only a legal candidate when the field is not sitting on
        # a dose event; a zero dose with a zero elapsed time is a state the
        # training data never contains.
        no_dose_usable = tsld_hours > 0
        reported_no_dose = round(no_dose_ec, 4) if no_dose_usable else None

        if no_dose_usable and no_dose_ec >= target_ec:
            return {
                "dose_ml": 0.0,
                "predicted_ec": round(no_dose_ec, 4),
                "no_dose_ec": reported_no_dose,
                "target_ec": float(target_ec),
                "achievable": True,
                "reason": f"EC already forecast at {no_dose_ec:.2f} dS/m without "
                          f"dosing; no application needed.",
            }
        reaching = np.flatnonzero(grid_predictions >= target_ec)
        if reaching.size:
            index = int(reaching[0])
            dose = float(grid[index])
            predicted = float(grid_predictions[index])
            return {
                "dose_ml": round(dose, 2),
                "predicted_ec": round(predicted, 4),
                "no_dose_ec": reported_no_dose,
                "target_ec": float(target_ec),
                "achievable": True,
                "reason": f"Smallest allowed dose reaching {target_ec:.2f} dS/m is "
                          f"{dose:.2f} ml, forecast EC {predicted:.2f} dS/m.",
            }

        best = float(grid_predictions[-1])
        return {
            "dose_ml": round(float(grid[-1]), 2),
            "predicted_ec": round(best, 4),
            "no_dose_ec": reported_no_dose,
            "target_ec": float(target_ec),
            "achievable": False,
            "reason": f"Target {target_ec:.2f} dS/m is unreachable within the "
                      f"{min_ml:.1f}-{max_ml:.1f} ml limit (best forecast "
                      f"{best:.2f} dS/m); defer the application.",
        }

    # ------------------------------------------------------------- support --
    @property
    def dose_support(self) -> tuple[float, float]:
        """The dose range the model was actually trained on."""
        lo = self.meta.get("dose_support_min")
        hi = self.meta.get("dose_support_max")
        if lo is None or hi is None:
            return (0.0, 0.0)
        return (float(lo), float(hi))

    def in_support(self, dose_ml: float) -> bool:
        """True when a dose sits inside the observed training support."""
        lo, hi = self.dose_support
        if hi <= lo:
            return False
        return lo <= float(dose_ml) <= hi

    def describe(self) -> dict:
        return json.loads(json.dumps(self.meta))
