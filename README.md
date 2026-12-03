# Precision Agriculture Digital Twin

End-to-end IoT pipeline: synthetic field data → three operational models → a bidirectional digital twin
with a WebGL 3D crop field, a what-if simulation engine, and an MQTT-shaped
actuator pipeline.

```
├── code_generationscript.py        # synthetic data generator (given)
├── data/
│   └── monguno_precision_agric_data.csv
├── backend/
│   ├── config.py                   # features, thresholds, hardware constants
│   ├── features.py                 # scaler + windowing
│   ├── anomaly.py                  # Isolation Forest ingestion gate
│   ├── lstm_model.py               # LSTM irrigation forecaster
│   ├── fertigation.py              # EC/pH algorithmic logic array
│   └── actuation.py                # MQTT command bus (relay + stepper)
├── training/
│   ├── train_anomaly.py
│   └── train_lstm.py
├── models/                         # fitted artefacts + metrics
├── digital_twin/
│   ├── server.py                   # FastAPI twin service
│   └── static/                     # 3D WebGL front end (Three.js, vendored)
└── tests/test_pipeline.py
```

## Running it

```bash
pip install -r requirements.txt

# 1. synthetic field data (90 days, 15-minute cadence)
python code_generationscript.py     # writes monguno_precision_agric_data.csv

# 2. train the models
python training/train_anomaly.py
python training/train_lstm.py

# 3. run the twin
uvicorn digital_twin.server:app --port 8077
#   -> http://127.0.0.1:8077
```

## The three operational modules

| Module | Strategy | Artefact | Measured |
|---|---|---|---|
| Anomaly gate (Isolation Forest) | 2A | `models/anomaly_iforest.joblib` | recall 1.00, precision 0.99, F1 0.997 |
| Irrigation forecaster (LSTM) | 2B | `models/lstm_irrigation.pt` | see `models/lstm_metrics.json` |
| Fertigation logic array (EC/pH) | 2C | `backend/fertigation.py` | proportional dosing to the 1.2–1.8 dS/m band, pH 5.5–6.5 veto |

### Anomaly gate (2A)

Two cooperating layers, both fitted without labels:

* **Adaptive physical envelope** — per-feature robust centre and spread
  (median, 1.4826·MAD) with the admissible limit taken from the population's own
  99th-percentile reach. Limits are per feature because pH is legitimately
  wide-tailed here (fertigation resets pH to 5.8, making the distribution
  bimodal), so one global cutoff cannot separate faults from healthy readings.
* **Isolation Forest** — fitted to the *clean core* (rows inside the envelope) so
  it learns the healthy manifold instead of memorising the fault signatures. A
  forest alarm only trips the gate when corroborated by at least two features
  jointly deviating — the signature of a probe leaving wet soil, where EC and
  moisture collapse together while microclimatic trends hold.

When the gate latches, the twin holds the last known good reading and the
actuation endpoints refuse commands (HTTP 409) so a faulty packet can never
flood or burn the crop.

### Irrigation forecaster (2B)

One-step-ahead LSTM over a 24 h history of `[Soil_Moisture, Soil_Temp,
Ambient_Temp, Ambient_Humidity]`, rolled out recursively for 96 steps (24 h).
Because the rollout is fed with *future covariates*, the same weights drive the
twin's what-if engine: hypothetical weather is substituted into the rollout and
the projected moisture-depletion curve comes straight out of the trained model.
The split is chronological (80/20), so the reported error is a genuine
forward-looking forecast error. A persistence baseline is reported alongside
for comparison.

Measured on the chronological validation split, delivered from
`models/lstm_metrics.json`:

| Horizon | LSTM RMSE (% VWC) | Persistence RMSE (% VWC) |
|---|---|---|
| 6 h | 1.14 | 1.28 |
| 12 h | 1.69 | 1.94 |
| 24 h | 2.38 | 2.79 |

One-step-ahead error is 0.41 %VWC RMSE (0.12 in scaled units). Training ran
for 53 epochs and stopped early on the validation loss.

### Fertigation logic array (2C)

EC is the proxy for total dissolved nutrients. The controller checks EC against
the tomato band (1.2–1.8 dS/m), verifies pH sits in the mineral-absorption
window (5.5–6.5), sizes a proportional stock dose to clear the measured EC
deficit, and converts that volume into NEMA 17 microsteps.

## Digital twin

* **Physical → virtual** — the server replays the telemetry stream through the
  gate; sanitised packets drive soil colour, crop vigour and leaf colour in
  the 3D scene, and conduit glow marks active irrigation / fertigation.
* **Virtual → physical** — the what-if panel pushes a temperature and humidity
  shift (and an optional pre-irrigation impulse) through the trained LSTM and
  plots the projected depletion curve against the observed-weather baseline.
* **Actuators** — irrigation and fertigation decisions are published as MQTT
  packets on `monguno/field1/actuator/*`; the journal is visible in the UI.
  With `paho-mqtt` installed and a broker reachable the packets are published
  for real, otherwise they are journalled in-process.

### Response times

A 24 h projection is a 96-step LSTM recursion, so `/api/forecast` and
`/api/whatif` are the two expensive endpoints. With the replay running they
answer in roughly 0.4 s and 0.6 s; the telemetry tick answers in under 50 ms.

Two decisions keep them there. The anomaly gate is scored once over the whole
replay log at start-up and read back by index afterwards, so ingesting a
packet costs a dictionary lookup rather than a 40 ms forest call. And the 3D
scene is drawn on demand — at 30 fps while an actuator is running and at a slow
heartbeat otherwise — because a browser redrawing the scene every animation
frame takes the CPU the rollouts need, which stretched the what-if from 0.6 s
to 3 s.

## Notes and limitations

* The LSTM is trained on synthetic data generated by `code_generationscript.py`,
  so the reported accuracy measures fit against that generator's physics, not
  field truth. The moisture decay in the generator is slow (roughly one
  irrigation event per 13 days), which makes the 24 h forecast a gentler
  problem than a real field would present.
* The what-if engine changes the *future weather* fed to the rollout. It does
  not simulate a different crop, soil type or irrigation strategy.
* The 3D scene is a schematic mirror, not a photogrammetric reconstruction.
* `paho-mqtt` is optional; without a broker the actuator bus is an in-process
  journal.
