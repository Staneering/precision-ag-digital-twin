"""Train the v1 fertigation dose-response model (strategy 2C, learned variant).

The model answers one question: *if I dispense this many millilitres of
nutrient stock now, what will the root-zone EC read in three hours?*  That is
the dose-response formulation the fertv2 dataset notes prescribe - the model
never sees the future EC as an input, it learns the map from (current root-zone
state, candidate dose) to (EC three hours later), and the controller searches
the candidate dose space for the application that lands on target.

Protocol, taken from data/fertv2/fertigation_v2_dataset_notes.txt:

* Chronological 70/15/15 split with a 3 h embargo between blocks.  Nearby
  time records are never split across train and test, because a random split
  would put a dose event and the rows it explains on opposite sides of the
  boundary and inflate the score.
* Anomalies are filtered during feature engineering, not only at the
  endpoints.  A sample is only usable when its own reading and its target
  reading are genuine; the history between them is repaired by holding the
  last known good packet forward, exactly as the twin's anomaly gate does at
  serving time, so training and serving see the same stream.
* EC_After_3H is a target only.  It never enters the feature set.
* Dose limits are independent of the model: the estimator learns a response
  curve, the caller supplies the agronomic ceiling.

Two stages.  A dose is dispensed on about one packet in seventy, so a single
fit over the whole season spends nearly all its capacity on the no-dose rows
and under-resolves the dose response - the measured slope comes out at roughly
a third of the simulator's true value.  The model is therefore split:

    predicted EC after 3 h = baseline(state) + increment(state, dose)

`baseline` is fitted on the rows where no dose was dispensed, so it learns the
natural trajectory from the whole season.  `increment` is fitted on the rows
where a dose was dispensed, against the baseline's own prediction, so it
learns the dose response from the only rows that contain one.

The algorithmic logic array in backend/fertigation.py is not replaced by this
script.  It is evaluated head to head against the learned controller and both
results are written to the metrics file.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import KFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from backend import config
from backend.fertigation import decide as rule_decide
from backend.fertigation_model import (
    FEATURE_NAMES,
    HISTORY_STEPS,
    TARGET_OFFSET_STEPS,
    FertigationModel,
    build_features,
    increment_matrix,
)

SEED = 42
TRAIN_FRACTION = 0.70
VAL_FRACTION = 0.15
EMBARGO_HOURS = 3
EMBARGO_STEPS = EMBARGO_HOURS * 60 // config.STEP_MINUTES

# Independent dose limits. These are agronomic ceilings, not learned
# quantities: the model is evaluated over a candidate grid bounded by them.
DOSE_MIN_ML = 3.0
DOSE_MAX_ML = 17.0

IDX = {name: i for i, name in enumerate(FEATURE_NAMES)}


# ------------------------------------------------------------------ data ---
def load_dataset() -> pd.DataFrame:
    df = pd.read_csv(config.FERTV2_CSV)
    df["Timestamp"] = pd.to_datetime(df["Timestamp"])
    return df


def check_target_column(df: pd.DataFrame) -> dict:
    """Confirm EC_After_3H really is the EC exactly 12 steps ahead."""
    ec = df["Electrical_Conductivity"].to_numpy(dtype=np.float64)
    future = np.full_like(ec, np.nan)
    future[:-TARGET_OFFSET_STEPS] = ec[TARGET_OFFSET_STEPS:]
    published = df["EC_After_3H"].to_numpy(dtype=np.float64)
    valid = np.isfinite(published) & np.isfinite(future)
    delta = np.abs(published[valid] - future[valid])
    return {
        "target_offset_steps": TARGET_OFFSET_STEPS,
        "rows_compared": int(valid.sum()),
        "max_abs_difference": round(float(delta.max()), 9) if delta.size else None,
        "matches_shifted_ec": bool(delta.size and delta.max() < 1e-9),
    }


def compute_tsld_prev(df: pd.DataFrame) -> np.ndarray:
    """Hours since the last dose *strictly before* each row.

    The published Time_Since_Last_Dose_Hours resets to 0 on the row where the
    dose is dispensed, so it says nothing about the application before it.
    The age of that previous application tells the model how much of it is
    still in the root zone, and it is exactly the state a real dosing
    decision is taken against, so it is reconstructed here:

        no dose at row i  -> the published value already refers to the
                             previous application
        dose at row i     -> the previous application was
                             tsld[i-1] + 0.25 hours old
    """
    tsld = df["Time_Since_Last_Dose_Hours"].to_numpy(dtype=np.float64)
    dose = df["Fertilizer_Dose_mL"].to_numpy(dtype=np.float64)
    out = np.full(len(df), np.nan)
    for i in range(len(df)):
        if not np.isfinite(tsld[i]):
            continue
        if dose[i] > 0:
            out[i] = tsld[i - 1] + 0.25 if i > 0 and np.isfinite(tsld[i - 1]) else np.nan
        else:
            out[i] = tsld[i]
    return out


def validate_tsld(df: pd.DataFrame) -> dict:
    """Check the published dose clock behaves the way the notes describe."""
    tsld = df["Time_Since_Last_Dose_Hours"].to_numpy(dtype=np.float64)
    dose = df["Fertilizer_Dose_mL"].to_numpy(dtype=np.float64)
    n = len(df)

    event_rows = np.flatnonzero(dose > 0)
    reset_ok = int(np.sum(np.isclose(tsld[event_rows], 0.0)))

    stepped = 0
    ladder_ok = 0
    for i in range(1, n):
        if not (np.isfinite(tsld[i]) and np.isfinite(tsld[i - 1])):
            continue
        if dose[i] == 0:
            stepped += 1
            if abs((tsld[i - 1] + 0.25) - tsld[i]) < 1e-9:
                ladder_ok += 1
    return {
        "dose_events": int(event_rows.size),
        "events_with_clock_reset_to_zero": reset_ok,
        "non_event_rows": stepped,
        "non_event_rows_following_the_15_min_ladder": ladder_ok,
        "max_published_tsl_hours": round(float(np.nanmax(tsld)), 3),
    }


def repaired_rows(df: pd.DataFrame):
    """Hold the last known good packet forward through every fault.

    This is what the digital twin does at serving time: the anomaly gate
    quarantines a faulty packet and the last known good reading is held in its
    place. Training on repaired windows rather than on windows with the fault
    dropped keeps the feature distribution the model meets in the field, and
    discarding every sample whose 49-row window touches a fault would throw
    away most of the season (163 faults x 49 rows).

    Event columns are carried through unrepaired: the dose that was actually
    dispensed and the hours since it are facts about the schedule, not sensor
    readings that can be corrupt.
    """
    labels = df["Anomaly_Label"].to_numpy(dtype=np.float64)
    rows = df.to_dict("records")
    repaired: list[dict] = []
    last_good: dict | None = None
    held = 0
    for i, row in enumerate(rows):
        if labels[i] > 0 and last_good is not None:
            fixed = dict(last_good)
            for key in ("Fertilizer_Dose_mL", "Time_Since_Last_Dose_Hours"):
                if key in row:
                    fixed[key] = row[key]
            repaired.append(fixed)
            held += 1
        else:
            repaired.append(row)
            if labels[i] == 0:
                last_good = row
    return repaired, held


def build_design(df: pd.DataFrame):
    """Feature matrix, target vector and the bookkeeping needed for reporting."""
    rows, held_rows = repaired_rows(df)
    labels = df["Anomaly_Label"].to_numpy(dtype=np.float64)
    tsld_prev = compute_tsld_prev(df)
    n = len(df)

    feature_rows: list[list[float]] = []
    targets: list[float] = []
    source_index: list[int] = []
    doses: list[float] = []
    tslds: list[float] = []
    dropped_endpoint = 0
    dropped_pre_first_dose = 0

    for i in range(HISTORY_STEPS - 1, n - TARGET_OFFSET_STEPS):
        row = rows[i]
        target = row.get("EC_After_3H")
        if target is None or not np.isfinite(target):
            continue
        # The endpoints must be genuine readings: the twin never asks for a
        # decision on a quarantined packet, and a corrupt target is not a
        # measurement. The history *between* them is repaired above.
        if labels[i] > 0 or labels[i + TARGET_OFFSET_STEPS] > 0:
            dropped_endpoint += 1
            continue
        if not np.isfinite(tsld_prev[i]):
            dropped_pre_first_dose += 1
            continue  # before the first dose event: no dose history to learn from
        dose = float(row.get("Fertilizer_Dose_mL") or 0.0)

        features = build_features(rows[i - HISTORY_STEPS + 1: i + 1], dose,
                                  float(tsld_prev[i]))
        feature_rows.append([features[name] for name in FEATURE_NAMES])
        targets.append(float(target))
        source_index.append(i)
        doses.append(dose)
        tslds.append(float(tsld_prev[i]))

    X = np.asarray(feature_rows, dtype=np.float64)
    y = np.asarray(targets, dtype=np.float64)
    return {
        "X": X,
        "y": y,
        "index": np.asarray(source_index, dtype=np.int64),
        "dose": np.asarray(doses, dtype=np.float64),
        "tsld": np.asarray(tslds, dtype=np.float64),
        "rows": rows,
        "held_rows": held_rows,
        "dropped_endpoint": dropped_endpoint,
        "dropped_pre_first_dose": dropped_pre_first_dose,
    }


def split_masks(index: np.ndarray, n_rows: int) -> dict:
    """Chronological 70/15/15 split with a 3 h embargo on each boundary."""
    train_end = int(TRAIN_FRACTION * n_rows)
    val_end = int((TRAIN_FRACTION + VAL_FRACTION) * n_rows)

    train = index < (train_end - EMBARGO_STEPS)
    val = (index >= train_end + EMBARGO_STEPS) & (index < val_end - EMBARGO_STEPS)
    test = index >= val_end + EMBARGO_STEPS
    return {
        "train": train,
        "val": val,
        "test": test,
        "train_end": train_end,
        "val_end": val_end,
        "embargo_steps": EMBARGO_STEPS,
    }


# ------------------------------------------------------------- the model ---
def baseline_features(X: np.ndarray) -> np.ndarray:
    """The baseline's view of a row: what the season looks like with no dose."""
    view = X.copy()
    view[:, IDX["candidate_dose_ml"]] = 0.0
    view[:, IDX["dose_event"]] = 0.0
    return view


def fit_baseline(X: np.ndarray, y: np.ndarray, dose: np.ndarray, mask: np.ndarray):
    """Fit the natural-trajectory model on the rows where no dose was given."""
    baseline = HistGradientBoostingRegressor(
        max_iter=800,
        learning_rate=0.05,
        max_depth=8,
        min_samples_leaf=10,
        l2_regularization=1.0,
        random_state=SEED,
    )
    baseline.fit(baseline_features(X[mask]), y[mask])
    return baseline


def increment_candidates(centers: dict) -> dict:
    """Candidate forms for the dose increment, keyed by name."""
    return {
        "dose_only": lambda: LinearRegression(fit_intercept=False),
        "dose_and_interactions_ridge": lambda: Ridge(
            alpha=1.0, fit_intercept=False),
        "dose_and_interactions_ols": lambda: LinearRegression(
            fit_intercept=False),
        "dose_with_intercept_ols": lambda: LinearRegression(fit_intercept=True),
    }


def select_increment(inc_X: np.ndarray, residual: np.ndarray, centers: dict,
                     folds: int = 5) -> tuple[object, dict]:
    """Choose the increment form by cross-validation over the dose events.

    Folds are contiguous blocks of the event rows, so the selection never
    separates events that are close in time.
    """
    candidates = increment_candidates(centers)
    splitter = KFold(n_splits=folds, shuffle=False)
    scores: dict[str, list[float]] = {}
    for name, factory in candidates.items():
        errors = []
        for train_idx, test_idx in splitter.split(inc_X):
            estimator = factory()
            estimator.fit(inc_X[train_idx], residual[train_idx])
            errors.append(np.abs(estimator.predict(inc_X[test_idx]) - residual[test_idx]))
        scores[name] = errors

    results = {
        name: round(float(np.mean(np.concatenate(values))), 6)
        for name, values in scores.items()
    }
    best = min(results, key=results.get)
    return candidates[best](), {
        "selected": best,
        "cv_mean_absolute_increment_error_dS_m": results,
        "folds": folds,
        "fold_scheme": "contiguous blocks of the dose events",
    }


# ------------------------------------------------------------- evaluation ---
def score(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    return {
        "rmse": round(float(np.sqrt(mean_squared_error(y_true, y_pred))), 5),
        "mae": round(float(mean_absolute_error(y_true, y_pred)), 5),
        "r2": round(float(r2_score(y_true, y_pred)), 5) if len(y_true) > 1 else None,
    }


def composite_predict(model: FertigationModel, X: np.ndarray) -> np.ndarray:
    """baseline(state) + increment(state, dose) for a whole design matrix."""
    base = model.baseline.predict(baseline_features(X))
    if model.increment is None:
        return base
    inc = model.increment.predict(increment_matrix(X, model._centers, FEATURE_NAMES))
    return base + inc


def dose_recovery(model: FertigationModel, design: dict, split: dict,
                  limit_ml: float = DOSE_MAX_ML) -> dict:
    """Invert the model at every dose event: what dose explains the observed EC?

    If the model has genuinely learned the simulator's dose-response law, the
    dose it recovers should track the dose that was actually dispensed.
    """
    rows = design["rows"]
    doses = design["dose"]
    index = design["index"]
    y = design["y"]

    events = (doses > 0) & split["test"]
    recovered: list[float] = []
    applied: list[float] = []
    predicted: list[float] = []
    observed: list[float] = []

    grid = np.arange(0.0, limit_ml + 0.125, 0.25)
    for k in np.flatnonzero(events):
        i = int(index[k])
        history = rows[i - HISTORY_STEPS + 1: i + 1]
        curve = model.predict_ec_after_many(history, grid, float(design["tsld"][k]))
        best = int(np.argmin(np.abs(curve - y[k])))
        recovered.append(float(grid[best]))
        applied.append(float(doses[k]))
        predicted.append(float(curve[best]))
        observed.append(float(y[k]))

    recovered = np.asarray(recovered)
    applied = np.asarray(applied)
    if recovered.size < 2:
        return {"events": int(recovered.size)}

    corr = float(np.corrcoef(recovered, applied)[0, 1])
    slope = float(np.polyfit(applied, recovered, 1)[0])
    return {
        "events": int(recovered.size),
        "mean_absolute_recovery_error_ml": round(
            float(np.mean(np.abs(recovered - applied))), 3),
        "median_absolute_recovery_error_ml": round(
            float(np.median(np.abs(recovered - applied))), 3),
        "recovery_slope": round(slope, 3),
        "recovery_correlation": round(corr, 4),
        "mean_applied_ml": round(float(applied.mean()), 3),
        "mean_recovered_ml": round(float(recovered.mean()), 3),
    }


def simulator_conversion(design: dict, split: dict) -> dict:
    """Millilitres per dS/m implied by the fertv2 simulator's own events."""
    rows = design["rows"]
    doses = design["dose"]
    index = design["index"]
    y = design["y"]

    events = (doses > 0) & split["test"]
    net_change = []
    event_doses = []
    for k in np.flatnonzero(events):
        i = int(index[k])
        ec_now = float(rows[i]["Electrical_Conductivity"])
        net_change.append(float(y[k]) - ec_now)
        event_doses.append(float(doses[k]))
    if len(event_doses) < 2:
        return {}
    slope, intercept = np.polyfit(np.asarray(event_doses), np.asarray(net_change), 1)
    return {
        "events": len(event_doses),
        "dS_m_per_ml": round(float(slope), 5),
        "ml_per_dS_m": round(float(1.0 / slope), 2) if slope > 0 else None,
        "intercept": round(float(intercept), 5),
    }


def calibration(model: FertigationModel, design: dict, split: dict) -> dict:
    """Is the model's dose response the right shape and the right size?

    Two things are checked at every dose event in the test split: the
    predicted EC at the dose that was actually dispensed (is the level right?)
    and the slope of the model's own dose-response curve (is the *response*
    right?).
    """
    rows = design["rows"]
    doses = design["dose"]
    index = design["index"]
    y = design["y"]
    tsld = design["tsld"]

    events = (doses > 0) & split["test"]
    residuals = []
    slopes = []
    for k in np.flatnonzero(events):
        i = int(index[k])
        history = rows[i - HISTORY_STEPS + 1: i + 1]
        predicted = model.predict_ec_after(history, float(doses[k]), float(tsld[k]))
        residuals.append(float(y[k]) - predicted)
        grid = np.arange(0.0, DOSE_MAX_ML + 0.125, 0.25)
        curve = model.predict_ec_after_many(history, grid, float(tsld[k]))
        slopes.append(float(np.polyfit(grid, curve, 1)[0]))
    residuals = np.asarray(residuals)
    slopes = np.asarray(slopes)
    if residuals.size == 0:
        return {}
    return {
        "events": int(residuals.size),
        "mean_residual_dS_m": round(float(residuals.mean()), 5),
        "mean_absolute_residual_dS_m": round(float(np.abs(residuals).mean()), 5),
        "mean_model_slope_dS_m_per_ml": round(float(slopes.mean()), 6),
        "min_model_slope_dS_m_per_ml": round(float(slopes.min()), 6),
    }


def controller_comparison(model: FertigationModel, design: dict, split: dict,
                           target_ec: float) -> dict:
    """Head to head: the learned controller against the algorithmic logic array."""
    rows = design["rows"]
    doses = design["dose"]
    index = design["index"]
    tslds = design["tsld"]

    rule_doses: list[float] = []
    rule_states: list[int] = []
    model_doses: list[float] = []
    model_achievable: list[bool] = []
    applied: list[float] = []

    test_positions = np.flatnonzero(split["test"])
    for k in test_positions:
        i = int(index[k])
        history = rows[i - HISTORY_STEPS + 1: i + 1]
        ec = float(rows[i]["Electrical_Conductivity"])
        ph = float(rows[i]["Soil_pH"])
        soil_temp = float(rows[i]["Soil_Temp"])

        decision = rule_decide(ec, ph, soil_temp)
        rule_states.append(int(decision["state"]))
        rule_doses.append(float(decision["dose_ml"]))

        proposal = model.choose_dose(history, target_ec, float(tslds[k]),
                                     DOSE_MIN_ML, DOSE_MAX_ML)
        model_doses.append(float(proposal["dose_ml"]))
        model_achievable.append(bool(proposal["achievable"]))
        applied.append(float(doses[k]))

    rule_doses = np.asarray(rule_doses)
    rule_states = np.asarray(rule_states)
    model_doses = np.asarray(model_doses)
    model_achievable = np.asarray(model_achievable)
    applied = np.asarray(applied)

    event_mask = applied > 0
    return {
        "target_ec": target_ec,
        "test_rows": int(len(test_positions)),
        "rule": {
            "proposed_dose_rate": round(float((rule_states == 1).mean()), 4),
            "mean_dose_ml_when_dosed": round(
                float(rule_doses[rule_states == 1].mean()) if (rule_states == 1).any() else 0.0, 3),
            "max_dose_ml": round(float(rule_doses.max()), 3),
        },
        "model": {
            "proposed_dose_rate": round(float((model_doses > 0).mean()), 4),
            "achievable_rate": round(float(np.mean(model_achievable)), 4),
            "mean_dose_ml_when_dosed": round(
                float(model_doses[model_doses > 0].mean()) if (model_doses > 0).any() else 0.0, 3),
            "max_dose_ml": round(float(model_doses.max()), 3),
        },
        "at_simulator_dose_events": {
            "events": int(event_mask.sum()),
            "mean_applied_ml": round(float(applied[event_mask].mean()), 3) if event_mask.any() else None,
            "mean_rule_ml": round(float(rule_doses[event_mask].mean()), 3) if event_mask.any() else None,
            "mean_model_ml": round(float(model_doses[event_mask].mean()), 3) if event_mask.any() else None,
        },
    }


def reachability(model: FertigationModel, design: dict, split: dict,
                 target_ec: float) -> dict:
    """How far can the model push EC from a typical state, within the limits?"""
    rows = design["rows"]
    index = design["index"]
    tslds = design["tsld"]
    positions = np.flatnonzero(split["test"])
    if positions.size == 0:
        return {}

    grid = np.arange(0.0, DOSE_MAX_ML + 0.125, 0.25)
    best = []
    ceilings = []
    for k in positions:
        i = int(index[k])
        history = rows[i - HISTORY_STEPS + 1: i + 1]
        curve = model.predict_ec_after_many(history, grid, float(tslds[k]))
        best.append(float(curve[0]))
        ceilings.append(float(curve[-1]))
    best = np.asarray(best)
    ceilings = np.asarray(ceilings)
    return {
        "target_ec": target_ec,
        "dose_limit_ml": [DOSE_MIN_ML, DOSE_MAX_ML],
        "mean_ec_without_dosing": round(float(best.mean()), 4),
        "mean_ec_at_max_dose": round(float(ceilings.mean()), 4),
        "best_ceiling_across_rows": round(float(ceilings.max()), 4),
        "fraction_reaching_target": round(float((ceilings >= target_ec).mean()), 4),
    }


# ------------------------------------------------------------------ main ---
def main() -> None:
    np.random.seed(SEED)
    df = load_dataset()
    target_check = check_target_column(df)
    print(f"dataset rows: {len(df)}  target check: {target_check}")

    design = build_design(df)
    splits = split_masks(design["index"], len(df))
    X, y = design["X"], design["y"]
    tr, va, te = splits["train"], splits["val"], splits["test"]
    print(f"usable samples {len(y)}  train {tr.sum()}  val {va.sum()}  test {te.sum()}")

    dose = design["dose"]
    train_events = tr & (dose > 0)
    train_quiet = tr & (dose == 0)
    print(f"train: {train_quiet.sum()} no-dose rows, {train_events.sum()} dose events")

    # ---- stage one: the natural trajectory, from the no-dose rows only ----
    baseline = fit_baseline(X, y, dose, train_quiet)
    nat = baseline.predict(baseline_features(X))

    # ---- stage two: the dose increment, from the dose rows only ----
    centers = {
        "soil_temp": float(X[train_events][:, IDX["soil_temp_now"]].mean()),
        "ph": float(X[train_events][:, IDX["ph_now"]].mean()),
        "ec": float(X[train_events][:, IDX["ec_now"]].mean()),
    }
    inc_X = increment_matrix(X[train_events], centers, FEATURE_NAMES)
    residual = y[train_events] - nat[train_events]
    increment, increment_info = select_increment(inc_X, residual, centers)
    increment.fit(inc_X, residual)
    print(f"increment form: {increment_info['selected']}  "
          f"cv MAE {increment_info['cv_mean_absolute_increment_error_dS_m'][increment_info['selected']]}")

    model = FertigationModel(baseline, increment,
                             meta={"increment_centers": centers})
    model.feature_names = FEATURE_NAMES

    # ---- comparison: a single-stage fit over the whole season ----
    single = HistGradientBoostingRegressor(
        max_iter=800, learning_rate=0.05, max_depth=8, min_samples_leaf=10,
        l2_regularization=1.0, random_state=SEED)
    single.fit(X[tr], y[tr])
    single_pred = single.predict(X[te])

    ridge = make_pipeline(StandardScaler(), Ridge(alpha=1.0))
    ridge.fit(X[tr], y[tr])

    composite = composite_predict(model, X)
    persistence = X[:, IDX["ec_now"]]
    single_pred = single.predict(X)
    ridge_pred = ridge.predict(X)
    dose_events = te & (dose > 0)

    metrics_test = {
        "model_two_stage": score(y[te], composite[te]),
        "model_single_stage": score(y[te], single_pred[te]),
        "persistence_ec_now": score(y[te], persistence[te]),
        "linear_ridge_single_stage": score(y[te], ridge_pred[te]),
        "baseline_stage_only": score(y[te], nat[te]),
    }
    metrics_events = {
        "events": int(dose_events.sum()),
        "model_two_stage": score(y[dose_events], composite[dose_events]) if dose_events.any() else {},
        "model_single_stage": score(y[dose_events], single_pred[dose_events]) if dose_events.any() else {},
        "persistence_ec_now": score(y[dose_events], persistence[dose_events]) if dose_events.any() else {},
    }
    metrics_val = {
        "model_two_stage": score(y[va], composite[va]),
        "model_single_stage": score(y[va], single_pred[va]),
    }

    recovery = dose_recovery(model, design, splits)
    conversion = simulator_conversion(design, splits)
    calib = calibration(model, design, splits)
    comparison = controller_comparison(model, design, splits, config.EC_TARGET)
    reach = reachability(model, design, splits, config.EC_TARGET)

    # What the model's own dose-response curve implies as a conversion rate.
    mid = int(np.flatnonzero(te)[len(np.flatnonzero(te)) // 2])
    i = int(design["index"][mid])
    history = design["rows"][i - HISTORY_STEPS + 1: i + 1]
    curve = model.dose_response_curve(history, np.arange(0.0, DOSE_MAX_ML + 0.125, 0.25),
                                      float(design["tsld"][mid]))
    curve_y = np.array([c["predicted_ec"] for c in curve])
    curve_x = np.array([c["dose_ml"] for c in curve])
    model_slope = float(np.polyfit(curve_x, curve_y, 1)[0])

    train_doses = design["dose"][tr]
    nonzero_train = train_doses[train_doses > 0]
    meta = {
        "name": "fertigation_v1",
        "strategy_section": "2C (learned variant)",
        "trained_on": "data/fertv2/monguno_fertigation_synthetic_v2.csv",
        "target": "EC_After_3H (root-zone EC 3 h ahead)",
        "target_offset_steps": TARGET_OFFSET_STEPS,
        "architecture": "two stage: baseline(state) + increment(state, dose)",
        "baseline_estimator": "HistGradientBoostingRegressor",
        "increment_estimator": type(increment).__name__,
        "increment_selection": increment_info,
        "increment_centers": centers,
        "history_steps": HISTORY_STEPS,
        "n_features": len(FEATURE_NAMES),
        "feature_names": list(FEATURE_NAMES),
        "dose_support_min": round(float(nonzero_train.min()), 3),
        "dose_support_max": round(float(nonzero_train.max()), 3),
        "dose_limit_ml": [DOSE_MIN_ML, DOSE_MAX_ML],
        "ec_target_dS_m": config.EC_TARGET,
        "ec_band_dS_m": [config.EC_MIN, config.EC_MAX],
        "model_implied_dS_m_per_ml": round(model_slope, 5),
        "model_implied_ml_per_dS_m": round(float(1.0 / model_slope), 2) if model_slope > 0 else None,
        "seed": SEED,
    }
    model.meta = meta
    model.save(config.FERTIGATION_MODEL)
    metrics = {
        "dataset": {
            "rows": int(len(df)),
            "usable_samples": int(len(y)),
            "dropped": int(len(df) - len(y)),
            "anomaly_flagged_rows": int(df["Anomaly_Label"].sum()),
            "history_rows_held_at_last_known_good": int(design["held_rows"]),
            "dropped_faulty_endpoint": int(design["dropped_endpoint"]),
            "dropped_before_first_dose": int(design["dropped_pre_first_dose"]),
            "dose_events": int((dose > 0).sum()),
            "target_column_check": target_check,
            "dose_clock_check": validate_tsld(df),
        },
        "split": {
            "scheme": "chronological 70/15/15 with 3 h embargo",
            "train_rows": int(tr.sum()),
            "val_rows": int(va.sum()),
            "test_rows": int(te.sum()),
            "train_end_index": splits["train_end"],
            "val_end_index": splits["val_end"],
            "embargo_steps": EMBARGO_STEPS,
            "embargo_hours": EMBARGO_HOURS,
        },
        "val_metrics": metrics_val,
        "test_metrics": metrics_test,
        "test_metrics_dose_events": metrics_events,
        "dose_response_calibration": calib,
        "dose_recovery": recovery,
        "simulator_conversion": conversion,
        "controller_comparison": comparison,
        "reachability": reach,
        "model": meta,
    }
    config.FERTIGATION_METRICS.write_text(json.dumps(metrics, indent=2), encoding="utf-8")

    print(json.dumps({k: v for k, v in metrics.items() if k != "model"}, indent=2))
    print(f"saved -> {config.FERTIGATION_MODEL}")
    print(f"saved -> {config.FERTIGATION_METRICS}")


if __name__ == "__main__":
    main()
