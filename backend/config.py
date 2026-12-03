"""Central configuration for the Monguno precision-agriculture pipeline.

All agronomic thresholds and hardware constants come from the project strategy
document (section 2, "Model Operational Training Matrix") and the synthetic
data generator (code_generationscript.py), so the trained models, the
fertigation logic array, and the digital twin all agree on one set of numbers.
"""
from pathlib import Path

# ---------------------------------------------------------------- paths ----
V2_DIR = Path(__file__).resolve().parent.parent
DATA_CSV = V2_DIR / "data" / "monguno_precision_agric_data.csv"
MODEL_DIR = V2_DIR / "models"
MODEL_DIR.mkdir(exist_ok=True)

# The fertv2 replay: a second synthetic season generated with an explicit
# dose-response model for the nutrient channel. Used to train the v1
# fertigation dose-response model (strategy 2C, learned variant).
FERTV2_DIR = V2_DIR / "data" / "fertv2"
FERTV2_CSV = FERTV2_DIR / "monguno_fertigation_synthetic_v2.csv"
FERTV2_CLEAN_CSV = FERTV2_DIR / "monguno_fertigation_train_clean.csv"
FERTIGATION_MODEL = MODEL_DIR / "fertigation_v1.joblib"
FERTIGATION_METRICS = MODEL_DIR / "fertigation_v1_metrics.json"

# ------------------------------------------------------------- features ----
# The six sensor variables ingested by the anomaly gate (strategy 2A).
SENSOR_FEATURES = [
    "Ambient_Temp",
    "Ambient_Humidity",
    "Soil_Moisture",
    "Soil_Temp",
    "Electrical_Conductivity",
    "Soil_pH",
]

# The four variables fed to the LSTM irrigation forecaster (strategy 2B).
LSTM_FEATURES = ["Soil_Moisture", "Soil_Temp", "Ambient_Temp", "Ambient_Humidity"]
LSTM_TARGET = "Soil_Moisture"

# ------------------------------------------------------------ cadence -----
STEP_MINUTES = 15
LOOKBACK = 96            # 24 h of history per training window
HORIZON = 96             # 24 h forecast (recursive rollout), 15-min steps

# ------------------------------------------------- fertigation targets ----
# Tomato crop agronomic windows from strategy 2C.
EC_MIN = 1.2             # dS/m, below this the crop is nutrient-starved
EC_MAX = 1.8             # dS/m, above this risks nutrient burn
EC_TARGET = 1.5          # dosing midpoint used to size a dose
PH_MIN = 5.5             # optimal mineral-absorption window
PH_MAX = 6.5

# ---------------------------------------------------- irrigation rule -----
# Mirrors the generator's control law: trigger below 22% VWC, refill +12%.
SM_IRRIGATE_BELOW = 22.0
SM_IRRIGATE_REFILL = 12.0

# ------------------------------------------------ actuator hardware -------
# Irrigation: active-low 5 V opto-isolated relay on GPIO 26 switching a 12 V
# solenoid valve (strategy 4).
IRRIGATION_GPIO = 26
IRRIGATE_SECONDS = 900   # 15-minute solenoid open window

# Fertigation: NEMA 17 (200 steps/rev) on a A4988-class driver at 1/16
# microstepping = 3200 microsteps/rev driving a 2.0 ml/rev peristaltic head.
STEPPER_MICROSTEPS_PER_ML = 3200 / 2.0   # 1600 microsteps per ml of stock
STOCK_ML_PER_DS_M = 4.0  # ml of stock solution that raises root-zone EC by 1 dS/m

# --------------------------------------------------------- MQTT topics ----
MQTT_HOST = "localhost"
MQTT_PORT = 1883
TOPIC_TELEMETRY = "monguno/field1/telemetry"
TOPIC_ANOMALY = "monguno/field1/anomaly"
TOPIC_IRRIGATE = "monguno/field1/actuator/irrigation"
TOPIC_FERTIGATE = "monguno/field1/actuator/fertigation"

# Rolling window of published actuator packets kept in memory and exposed by
# /api/commands. Bounds the response size over a long replay.
COMMAND_JOURNAL_MAX = 200
