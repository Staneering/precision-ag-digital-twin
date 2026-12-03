"""Bidirectional digital twin service for the Monguno precision-agriculture loop.

Physical -> virtual ("living mirror"): every telemetry packet passes through the
Isolation Forest gate before it is allowed to update the 3D twin. Faulty
packets are quarantined, the last known good state is held, and the automation
latch stops the irrigation scheduler and fertigation dosing until the stream is
clean again.

Virtual -> physical ("what-if" engine): the operator can push hypothetical
weather (a 40 degC arid wind shift) straight through the trained LSTM to see the
projected moisture depletion curve before committing to a pre-irrigation.

Actuators: irrigation and fertigation decisions are published as MQTT-shaped
control packets on the dedicated actuator topics.
"""
from __future__ import annotations

import sys
import threading
import time
from collections import deque
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from backend import config
from backend.actuation import CommandBus
from backend.anomaly import AnomalyGate
from backend.fertigation import decide as fertigation_decide
from backend.features import FeatureScaler
from backend.lstm_model import MoistureLSTM

STATIC_DIR = Path(__file__).resolve().parent / "static"

# The rollout is a 96-step recursion over a 96-step window: tiny tensors, so
# the cost is framework overhead rather than arithmetic. One thread measures
# the same as four and does not thrash when several clients poll at once.
torch.set_num_threads(1)

# Serialises the forecast rollouts. Concurrent clients otherwise duplicate the
# same CPU-bound work and each request waits behind the others.
_rollout_lock = threading.Lock()

# Requests slower than this are echoed to the console as SLOW lines.
SLOW_REQUEST_MS = 400


class Twin:
    """Holds the replay cursor, the sanitised signal, and the model artefacts."""

    def __init__(self) -> None:
        self.df = pd.read_csv(config.DATA_CSV)
        self.df["Timestamp"] = pd.to_datetime(self.df["Timestamp"])

        self.gate = AnomalyGate.load(config.MODEL_DIR / "anomaly_iforest.joblib")
        self.scaler = FeatureScaler.load(config.MODEL_DIR / "lstm_scaler.json")
        self.lstm = MoistureLSTM(n_features=len(config.LSTM_FEATURES), hidden=64,
                                 layers=2, dropout=0.1)
        self.lstm.load_state_dict(
            torch.load(config.MODEL_DIR / "lstm_irrigation.pt", map_location="cpu")
        )
        self.lstm.eval()

        self.bus = CommandBus()
        self.cursor = config.LOOKBACK          # need a full window to forecast
        self.latched = False                    # anomaly latch stops automation
        self.auto_actuate = True
        self.events: deque = deque(maxlen=60)
        self.history: deque = deque(maxlen=120)
        self.sanitised: list[dict] = []        # de-spiked stream for the LSTM
        self.commands: deque = deque(maxlen=config.COMMAND_JOURNAL_MAX)
        self.raw = self.df[config.SENSOR_FEATURES].to_numpy(dtype=np.float64)

        # Future covariates are drawn from a pre-de-spiked copy of the stream,
        # so a faulted weather reading cannot poison a projection.
        # The gate is deterministic and the twin replays a fixed log, so every
        # packet's verdict is scored up front in one batched forest call and
        # read back by index afterwards. Scoring per packet cost ~40 ms of
        # estimator overhead and dominated the ingest loop.
        self.verdicts = self.gate.score_many_detailed(self.raw)
        flags = [v["is_anomaly"] for v in self.verdicts]
        self.clean_lstm = self.df[config.LSTM_FEATURES].to_numpy(dtype=np.float64)
        for i, flagged in enumerate(flags):
            if flagged and i > 0:
                self.clean_lstm[i] = self.clean_lstm[i - 1]

        # Prime the sanitised stream so the twin opens on a healthy state.
        for row in self.raw[: self.cursor]:
            self.sanitised.append(dict(zip(config.SENSOR_FEATURES, row)))

    # ------------------------------------------------------------ ingest --
    def _packet(self, index: int) -> dict:
        row = self.raw[index]
        return dict(zip(config.SENSOR_FEATURES, row))

    def _ingest(self, index: int) -> dict:
        """Run one telemetry packet through the full ingestion pipeline."""
        packet = self._packet(index)
        verdict = self.verdicts[index]

        ts = self.df.at[index, "Timestamp"].strftime("%Y-%m-%dT%H:%M:%S")
        result = {
            "timestamp": ts,
            "index": int(index),
            "raw": {k: round(float(v), 3) for k, v in packet.items()},
            "gate": verdict,
            "sanitised": not verdict["is_anomaly"],
        }

        if verdict["is_anomaly"]:
            self.latched = True
            self._event("anomaly", ts, verdict["offending"], verdict["mode"])
            # Carry the last known good reading forward into the sanitised
            # stream so the forecast is not poisoned by the fault.
            if self.sanitised:
                self.sanitised.append(dict(self.sanitised[-1]))
        else:
            if self.latched:
                self._event("recovered", ts, [], "stream clean")
            self.latched = False
            self.sanitised.append(dict(packet))
            result["fertigation"] = self._fertigation(packet)
            self._maybe_irrigate(packet, result)

        self.history.append({
            "timestamp": ts,
            "soil_moisture": round(float(packet["Soil_Moisture"]), 2),
            "ec": round(float(packet["Electrical_Conductivity"]), 3),
            "ambient_temp": round(float(packet["Ambient_Temp"]), 2),
            "anomaly": bool(verdict["is_anomaly"]),
        })
        return result

    def _event(self, kind: str, ts: str, offending: list[str], message: str) -> None:
        self.events.append({
            "kind": kind,
            "timestamp": ts,
            "message": message,
            "offending": offending,
        })

    # ------------------------------------------------------- automation ---
    def _fertigation(self, packet: dict) -> dict:
        decision = fertigation_decide(
            ec=packet["Electrical_Conductivity"],
            ph=packet["Soil_pH"],
            soil_temp=packet["Soil_Temp"],
        )
        if self.auto_actuate and decision["state"] == 1 and not self.latched:
            packet_cmd = self.bus.command_fertigation(decision["dose_ml"],
                                                      decision["motor_steps"])
            self.commands.append(packet_cmd)
            self._event("fertigation", self.df.at[self.cursor, "Timestamp"]
                        .strftime("%Y-%m-%dT%H:%M:%S"), [],
                        f"Dosed {decision['dose_ml']} ml ({decision['motor_steps']} "
                        f"microsteps) to the root zone.")
        return decision

    def _maybe_irrigate(self, packet: dict, result: dict) -> None:
        if packet["Soil_Moisture"] < config.SM_IRRIGATE_BELOW:
            result["irrigation_advised"] = True
            if self.auto_actuate and not self.latched:
                cmd = self.bus.command_irrigation(1)
                self.commands.append(cmd)
                self._event("irrigation", self.df.at[self.cursor, "Timestamp"]
                            .strftime("%Y-%m-%dT%H:%M:%S"), [],
                            f"Solenoid relay GPIO {config.IRRIGATION_GPIO} energised "
                            f"for {config.IRRIGATE_SECONDS}s.")
        else:
            result["irrigation_advised"] = False

    # ---------------------------------------------------------- forecast --
    def _window(self) -> np.ndarray:
        rows = self.sanitised[-config.LOOKBACK:]
        return np.asarray(
            [[r[f] for f in config.LSTM_FEATURES] for r in rows], dtype=np.float64
        )

    def _future_covariates(self, temp_shift: float = 0.0,
                            humidity_shift: float = 0.0) -> np.ndarray:
        """Scaled future covariates [Soil_Temp, Ambient_Temp, Ambient_Humidity].

        Shifts are applied in physical units before scaling, so a +10 degC
        scenario really is +10 degC rather than ten scaled units.
        """
        raw = self.clean_lstm[
            self.cursor + 1 : self.cursor + 1 + config.HORIZON
        ].copy()
        raw[:, config.LSTM_FEATURES.index("Ambient_Temp")] += temp_shift
        raw[:, config.LSTM_FEATURES.index("Ambient_Humidity")] += humidity_shift
        return self.scaler.transform(raw)[:, 1:]

    def forecast(self) -> dict:
        """24 h LSTM projection using the observed future weather."""
        window = self._window()
        scaled = self.scaler.transform(window)
        future = self._future_covariates()
        with _rollout_lock:
            series = self.lstm.rollout(scaled, future, self.scaler)
        return {
            "horizon_hours": config.HORIZON * config.STEP_MINUTES // 60,
            "step_minutes": config.STEP_MINUTES,
            "start": self.df.at[self.cursor, "Timestamp"].strftime("%Y-%m-%dT%H:%M"),
            "values": [round(float(v), 3) for v in series],
            "threshold": config.SM_IRRIGATE_BELOW,
            "min_value": round(float(series.min()), 2),
            "min_at_hours": round(float(series.argmin()) * config.STEP_MINUTES / 60, 1),
            "breaches_threshold": bool(series.min() < config.SM_IRRIGATE_BELOW),
        }

    def what_if(self, temp_shift: float, humidity_shift: float,
                pre_irrigate: bool) -> dict:
        """Push hypothetical weather through the trained LSTM."""
        window = self._window()

        # The baseline is the field under observed weather with no
        # intervention; the scenario adds the hypothetical climate and, when
        # asked, the pre-irrigation refill. Feeding one window to both would
        # lift the baseline too and hide what the intervention actually did.
        scaled = self.scaler.transform(window)
        if pre_irrigate:
            irrigated = window.copy()
            irrigated[-1, 0] += config.SM_IRRIGATE_REFILL
            scenario_scaled = self.scaler.transform(irrigated)
        else:
            scenario_scaled = scaled

        future = self._future_covariates()
        scenario = self._future_covariates(temp_shift, humidity_shift)

        with _rollout_lock:
            baseline = self.lstm.rollout(scaled, future, self.scaler)
            projected = self.lstm.rollout(scenario_scaled, scenario, self.scaler)

        return {
            "scenario": {
                "temp_shift": temp_shift,
                "humidity_shift": humidity_shift,
                "pre_irrigate": pre_irrigate,
            },
            "baseline": [round(float(v), 3) for v in baseline],
            "projected": [round(float(v), 3) for v in projected],
            "baseline_min": round(float(baseline.min()), 2),
            "projected_min": round(float(projected.min()), 2),
            "stress_hours_earlier": round(
                float((projected < config.SM_IRRIGATE_BELOW).sum()
                      - (baseline < config.SM_IRRIGATE_BELOW).sum())
                * config.STEP_MINUTES / 60, 1),
            "threshold": config.SM_IRRIGATE_BELOW,
        }

    # ------------------------------------------------------------- state --
    def state(self) -> dict:
        latest = self.sanitised[-1] if self.sanitised else {}
        row = self.raw[self.cursor]
        packet = dict(zip(config.SENSOR_FEATURES, row))
        gate_verdict = self.verdicts[self.cursor]
        fert = fertigation_decide(packet["Electrical_Conductivity"], packet["Soil_pH"],
                                  packet["Soil_Temp"])
        return {
            "timestamp": self.df.at[self.cursor, "Timestamp"].strftime("%Y-%m-%dT%H:%M:%S"),
            "cursor": int(self.cursor),
            "total_rows": int(len(self.df)),
            "raw": {k: round(float(v), 3) for k, v in packet.items()},
            "display": {k: round(float(v), 3) for k, v in latest.items()},
            "gate": gate_verdict,
            "latched": bool(self.latched),
            "auto_actuate": self.auto_actuate,
            "fertigation": fert,
            "irrigation_advised": bool(packet["Soil_Moisture"] < config.SM_IRRIGATE_BELOW),
            "actuators": {
                "irrigation": bool(self.df.at[self.cursor, "Irrigation_State"]),
                "fertigation": bool(self.df.at[self.cursor, "Fertigation_State"]),
            },
            "thresholds": {
                "ec_min": config.EC_MIN, "ec_max": config.EC_MAX,
                "ph_min": config.PH_MIN, "ph_max": config.PH_MAX,
                "sm_trigger": config.SM_IRRIGATE_BELOW,
            },
            "history": list(self.history),
            "events": list(self.events)[-12:],
            "commands": list(self.commands)[-12:],
        }


# --------------------------------------------------------------------------
app = FastAPI(title="Monguno Precision Agriculture Digital Twin", version="2.0")
twin = Twin()


@app.middleware("http")
async def log_slow_requests(request, call_next):
    """Report any request the twin takes unusually long to answer.

    The rollout endpoints run a 96-step LSTM recursion; a slow response there
    is the usual reason the browser's request queue backs up, so it is worth
    seeing on the console rather than inferring it from a stalled chart.
    """
    started = time.perf_counter()
    response = await call_next(request)
    elapsed_ms = (time.perf_counter() - started) * 1000
    if elapsed_ms > SLOW_REQUEST_MS:
        print(f"SLOW  {request.method} {request.url.path} "
              f"{elapsed_ms:.0f} ms", flush=True)
    return response


class AdvanceRequest(BaseModel):
    steps: int = 1


class IrrigationRequest(BaseModel):
    state: int = 1


class FertigationRequest(BaseModel):
    dose: bool = True


class WhatIfRequest(BaseModel):
    temp_shift: float = 0.0
    humidity_shift: float = 0.0
    pre_irrigate: bool = False


class AutoActuateRequest(BaseModel):
    enabled: bool = True


@app.get("/api/state")
def get_state():
    return twin.state()


@app.post("/api/advance")
def advance(req: AdvanceRequest):
    steps = max(1, min(req.steps, 240))
    result = None
    for _ in range(steps):
        if twin.cursor + 1 >= len(twin.df):
            break
        twin.cursor += 1
        result = twin._ingest(twin.cursor)
    return {"state": twin.state(), "last_packet": result}


@app.post("/api/reset")
def reset():
    twin.cursor = config.LOOKBACK
    twin.latched = False
    twin.events.clear()
    twin.history.clear()
    twin.commands.clear()
    twin.bus.clear()
    twin.sanitised = [
        dict(zip(config.SENSOR_FEATURES, row)) for row in twin.raw[: twin.cursor]
    ]
    return twin.state()


@app.post("/api/seek")
def seek(payload: dict):
    """Jump the replay cursor, rebuilding the sanitised window around it."""
    target = int(payload.get("cursor", twin.cursor))
    target = max(config.LOOKBACK, min(target, len(twin.df) - 1))
    twin.cursor = target
    twin.latched = False
    twin.sanitised = []
    start = target - config.LOOKBACK + 1
    for index in range(start, target + 1):
        packet = dict(zip(config.SENSOR_FEATURES, twin.raw[index]))
        verdict = twin.verdicts[index]
        twin.sanitised.append(dict(twin.sanitised[-1]) if (verdict["is_anomaly"]
                                                           and twin.sanitised) else packet)
    twin.history.clear()
    return twin.state()


@app.get("/api/forecast")
def get_forecast():
    return twin.forecast()


@app.post("/api/whatif")
def what_if(req: WhatIfRequest):
    return twin.what_if(req.temp_shift, req.humidity_shift, req.pre_irrigate)


@app.post("/api/actuate/irrigation")
def actuate_irrigation(req: IrrigationRequest):
    if twin.latched:
        raise HTTPException(
            status_code=409,
            detail="Anomaly gate is latched: automated actuation is paused until "
                   "the telemetry stream is clean.",
        )
    cmd = twin.bus.command_irrigation(req.state)
    twin.commands.append(cmd)
    twin._event("irrigation", twin.state()["timestamp"], [],
                f"Manual solenoid command on GPIO {config.IRRIGATION_GPIO}.")
    return {"command": cmd, "state": twin.state()}


@app.post("/api/actuate/fertigation")
def actuate_fertigation(req: FertigationRequest):
    if twin.latched:
        raise HTTPException(
            status_code=409,
            detail="Anomaly gate is latched: automated actuation is paused until "
                   "the telemetry stream is clean.",
        )
    latest = twin.sanitised[-1]
    decision = fertigation_decide(latest["Electrical_Conductivity"], latest["Soil_pH"],
                                  latest["Soil_Temp"])
    if req.dose and decision["state"] == 1:
        cmd = twin.bus.command_fertigation(decision["dose_ml"], decision["motor_steps"])
        twin.commands.append(cmd)
        twin._event("fertigation", twin.state()["timestamp"], [],
                    f"Manual dose {decision['dose_ml']} ml "
                    f"({decision['motor_steps']} microsteps).")
        return {"command": cmd, "decision": decision, "state": twin.state()}
    return {"command": None, "decision": decision, "state": twin.state()}


@app.post("/api/auto-actuate")
def set_auto_actuate(req: AutoActuateRequest):
    twin.auto_actuate = req.enabled
    return twin.state()


@app.get("/api/commands")
def get_commands():
    return {"commands": list(twin.bus.journal)}


@app.get("/")
def index():
    return FileResponse(STATIC_DIR / "index.html")


app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")
