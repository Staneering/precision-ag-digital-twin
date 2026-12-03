"""End-to-end checks for the Monguno v2 pipeline.

Run with:  python -m pytest tests -q     (from the v2 folder)
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from backend import config
from backend.actuation import CommandBus
from backend.anomaly import AnomalyGate
from backend.fertigation import decide
from backend.features import FeatureScaler
from backend.lstm_model import MoistureLSTM


@pytest.fixture(scope="module")
def df():
    return pd.read_csv(config.DATA_CSV)


@pytest.fixture(scope="module")
def gate():
    return AnomalyGate.load(config.MODEL_DIR / "anomaly_iforest.joblib")


# --------------------------------------------------------------- anomaly --
def test_gate_flags_every_injected_fault(gate, df):
    X = df[config.SENSOR_FEATURES].to_numpy(dtype=np.float64)
    flags = gate.score_many(X)
    labels = df["Anomaly_Label"].to_numpy(dtype=int)
    assert flags[labels == 1].all(), "gate missed an injected fault"


def test_gate_is_quiet_on_healthy_traffic(gate, df):
    X = df[config.SENSOR_FEATURES].to_numpy(dtype=np.float64)
    flags = gate.score_many(X)
    labels = df["Anomaly_Label"].to_numpy(dtype=int)
    fp_rate = flags[labels == 0].mean()
    assert fp_rate < 0.005, f"false positive rate too high: {fp_rate:.4f}"


def test_gate_names_the_offending_channel(gate, df):
    row = df.loc[df["Soil_Moisture"] == 99.0].iloc[0]
    verdict = gate.score([row[f] for f in config.SENSOR_FEATURES])
    assert verdict["is_anomaly"]
    assert "Soil_Moisture" in verdict["offending"]
    assert verdict["mode"] == "physical"


def test_gate_detects_joint_probe_detachment(gate, df):
    """EC and moisture collapse together while microclimate holds steady."""
    healthy = df.loc[df["Anomaly_Label"] == 0, config.SENSOR_FEATURES]
    probe = healthy.copy()
    probe["Soil_Moisture"] = probe["Soil_Moisture"] * 0.55 - 1.0
    probe["Electrical_Conductivity"] = probe["Electrical_Conductivity"] * 0.45
    flags = gate.score_many(probe.to_numpy(dtype=np.float64))
    assert flags.mean() > 0.8, f"only {flags.mean():.2%} of detached probes flagged"


# ------------------------------------------------------------ fertigation --
def test_fertigation_doses_when_ec_is_low():
    decision = decide(ec=0.9, ph=6.0, soil_temp=25.0)
    assert decision["state"] == 1
    assert decision["dose_ml"] > 0
    assert decision["motor_steps"] == int(round(decision["dose_ml"]
                                                * config.STEPPER_MICROSTEPS_PER_ML))


def test_fertigation_holds_inside_the_band():
    decision = decide(ec=1.5, ph=6.0, soil_temp=25.0)
    assert decision["state"] == 0
    assert decision["dose_ml"] == 0


def test_fertigation_withholds_when_ec_is_too_high():
    decision = decide(ec=2.1, ph=6.0, soil_temp=25.0)
    assert decision["state"] == 0
    assert "burn" in decision["reason"].lower()


def test_fertigation_vetoes_on_invalid_ph():
    decision = decide(ec=0.9, ph=7.0, soil_temp=25.0)
    assert decision["state"] == 0
    assert "pH" in decision["reason"]


def test_fertigation_dose_clears_the_ec_deficit():
    ec = 0.9
    decision = decide(ec=ec, ph=6.0, soil_temp=25.0)
    # A stock dose sized for the deficit should land EC on the target band.
    recovered = ec + decision["dose_ml"] / config.STOCK_ML_PER_DS_M
    assert config.EC_MIN <= recovered <= config.EC_MAX


# ------------------------------------------------------------------ LSTM --
@pytest.fixture(scope="module")
def lstm():
    scaler = FeatureScaler.load(config.MODEL_DIR / "lstm_scaler.json")
    model = MoistureLSTM(n_features=len(config.LSTM_FEATURES), hidden=64,
                         layers=2, dropout=0.1)
    model.load_state_dict(torch.load(config.MODEL_DIR / "lstm_irrigation.pt",
                                     map_location="cpu"))
    model.eval()
    return model, scaler


def test_rollout_shape_and_plausibility(lstm, df):
    model, scaler = lstm
    raw = df[config.LSTM_FEATURES].to_numpy(dtype=np.float64)
    scaled = scaler.transform(raw[-config.LOOKBACK - config.HORIZON:])
    window = scaled[: config.LOOKBACK]
    future = scaled[config.LOOKBACK : config.LOOKBACK + config.HORIZON, 1:]
    series = model.rollout(window, future, scaler)
    assert series.shape == (config.HORIZON,)
    assert np.all(np.isfinite(series))
    assert series.min() > 0, "forecasted moisture went non-physical"


def test_rollout_responds_to_a_hotter_drier_scenario(lstm, df):
    """The what-if engine must actually react to hypothetical weather."""
    model, scaler = lstm
    raw = df[config.LSTM_FEATURES].to_numpy(dtype=np.float64)
    scaled = scaler.transform(raw[-config.LOOKBACK - config.HORIZON:])
    window = scaled[: config.LOOKBACK]
    future = scaled[config.LOOKBACK : config.LOOKBACK + config.HORIZON, 1:]

    baseline = model.rollout(window, future, scaler)
    hot = future.copy()
    hot[:, 1] += 8.0     # ambient temperature +8 degC
    hot[:, 2] -= 15.0    # relative humidity -15 %
    scenario = model.rollout(window, hot, scaler)

    assert scenario.mean() < baseline.mean(), "a hotter, drier scenario dried nothing"


def test_rollout_never_exceeds_physical_bounds(lstm, df):
    model, scaler = lstm
    raw = df[config.LSTM_FEATURES].to_numpy(dtype=np.float64)
    scaled = scaler.transform(raw[-config.LOOKBACK - config.HORIZON:])
    window = scaled[: config.LOOKBACK]
    future = scaled[config.LOOKBACK : config.LOOKBACK + config.HORIZON, 1:]
    series = model.rollout(window, future, scaler)
    assert series.max() <= 60.0, "forecast exceeded soil saturation"


# -------------------------------------------------------------- actuation --
def test_command_bus_publishes_on_the_right_topics():
    bus = CommandBus()
    irrigation = bus.command_irrigation(1)
    fertigation = bus.command_fertigation(dose_ml=1.4, motor_steps=2240)
    assert irrigation["topic"] == config.TOPIC_IRRIGATE
    assert irrigation["payload"]["gpio"] == config.IRRIGATION_GPIO
    assert irrigation["payload"]["active_low"] is True
    assert fertigation["topic"] == config.TOPIC_FERTIGATE
    assert fertigation["payload"]["microsteps"] == 2240
    assert len(bus.journal) == 2
