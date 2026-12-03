"""Render the ESP32 field-node architecture diagram.

Illustrates the replacement of the Raspberry Pi edge with an ESP32 leaf node:
control plane (laptop now, cloud later) <-> MQTT broker over Wi-Fi <-> ESP32
carrying the sensors and the actuators.
"""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch, Rectangle

INK = "#16191D"
CP_EDGE, CP_FILL = "#2F5D8C", "#EAF1F8"
ED_EDGE, ED_FILL = "#1B6B5C", "#E6F2EF"
MQ_EDGE, MQ_FILL = "#8A5A00", "#FBF2DE"
NEU_EDGE, NEU_FILL = "#5C636B", "#F3F4F5"
ACCENT = "#9A3412"
BODY = "#3A4048"

LINE_H = 2.35


def box(x, y, w, title, lines=(), fill=NEU_FILL, edge=NEU_EDGE, tcol=INK,
        lcol=BODY, fs=8.2, tfs=9.4, pad=0.9, ls="-", mono=False):
    """Rounded box; height is derived from the number of body lines."""
    n = len(lines)
    h = pad + 2.7 + max(n, 1) * LINE_H + 0.3
    ax.add_patch(FancyBboxPatch(
        (x, y), w, h, boxstyle="round,pad=0,rounding_size=0.9",
        linewidth=1.3, edgecolor=edge, facecolor=fill, linestyle=ls, zorder=2))
    if title:
        ax.text(x + pad, y + pad + 0.3, title, fontsize=tfs, fontweight="bold",
                color=tcol, va="top", ha="left", zorder=3)
    for i, line in enumerate(lines):
        ax.text(x + pad, y + pad + 3.4 + i * LINE_H, line, fontsize=fs,
                color=lcol, va="top", ha="left", zorder=3,
                fontfamily="monospace" if mono else None)
    return y + h


def head(x, y, w, h, text, edge):
    ax.add_patch(Rectangle((x, y), w, h, linewidth=0, facecolor=edge, zorder=3))
    ax.text(x + w / 2, y + h / 2, text, fontsize=9.0, fontweight="bold",
            color="white", ha="center", va="center", zorder=4)


def flow(x1, y1, x2, y2, color, marker):
    ax.add_patch(FancyArrowPatch(
        (x1, y1), (x2, y2), arrowstyle="-|>", mutation_scale=16,
        linewidth=2.0, color=color, zorder=6, shrinkA=0, shrinkB=0))
    ax.add_patch(Circle((40.5, y1), 1.45, linewidth=0, facecolor=color, zorder=7))
    ax.text(40.5, y1, marker, fontsize=8.2, color="white", ha="center",
            va="center", fontweight="bold", zorder=8)


fig, ax = plt.subplots(figsize=(14.0, 12.5), dpi=140)
ax.set_xlim(0, 100)
ax.set_ylim(0, 112)
ax.invert_yaxis()
ax.axis("off")
fig.patch.set_facecolor("white")

# ------------------------------------------------------------------ title --
ax.text(1, 1.2, "Monguno precision agriculture \u2014 field architecture with ESP32",
        fontsize=16.5, fontweight="bold", color=INK, ha="left", va="top")
ax.text(1, 4.2,
        "The ESP32 replaces the Raspberry Pi entirely as the edge node: it carries sensors and actuators only. "
        "Every model, decision and pixel of the twin stays on the control plane.",
        fontsize=9.6, color="#52585F", ha="left", va="top")

# ------------------------------------------------------- control plane ----
head(1.0, 7.4, 30.0, 3.2, "CONTROL PLANE   laptop now \u2192 cloud later", CP_EDGE)

CX, CW = 1.0, 25.6
y = box(CX, 11.8, CW, "Digital twin  (FastAPI + WebGL)",
        ["/api/state \u00b7 /api/forecast \u00b7 /api/whatif",
         "actuator panel \u00b7 event log \u00b7 3D field"],
        CP_FILL, CP_EDGE, CP_EDGE, fs=8.1, tfs=9.2)
y = box(CX, y + 1.6, CW, "Models  (never on the ESP32)",
        ["anomaly gate \u2014 Isolation Forest",
         "LSTM irrigation forecaster",
         "fertigation dose-response model",
         "96-sample window \u2192 24 h warm-up"],
        CP_FILL, CP_EDGE, CP_EDGE, fs=8.1, tfs=9.2)
y = box(CX, y + 1.6, CW, "CommandBus  +  MQTT client",
        ["logical actuator ids, not GPIO numbers",
         "command_id \u00b7 state_ts \u00b7 issued_at"],
        CP_FILL, CP_EDGE, CP_EDGE, fs=8.1, tfs=9.2)
box(CX, y + 1.6, CW, "Replay source (CSV) \u2014 shadow mode",
    ["offline demos \u00b7 model evaluation",
     "runs beside live mode, same downstream"],
    "#FAFAFB", "#9AA1A9", "#6B727A", fs=8.1, tfs=8.3, ls="--")

# right-hand MQTT strip on the control plane
ax.add_patch(FancyBboxPatch(
    (27.4, 11.8), 3.6, 43.6, boxstyle="round,pad=0,rounding_size=0.9",
    linewidth=1.3, edgecolor=CP_EDGE, facecolor=CP_FILL, zorder=2))
ax.text(29.2, 33.6, "MQTT\nclient\n(TLS)", fontsize=8.4, color=CP_EDGE,
        ha="center", va="center", fontweight="bold", zorder=3)

# ------------------------------------------------------------ mqtt link ----
head(34.0, 7.4, 13.0, 3.2, "MQTT LINK", MQ_EDGE)
box(34.0, 11.8, 13.0, "Broker",
    ["Mosquitto", "(laptop)", "\u2192 EMQX / HiveMQ", "(cloud later)"],
    MQ_FILL, MQ_EDGE, MQ_EDGE, fs=8.1, tfs=9.2)
box(34.0, 25.6, 13.0, "Wi-Fi",
    ["TLS 1.2 \u00b7 QoS 1"], MQ_FILL, MQ_EDGE, MQ_EDGE, fs=8.0, tfs=9.2)
ax.plot([40.5, 40.5], [32.6, 55.4], color=MQ_EDGE, linewidth=2.2, zorder=5)

# --------------------------------------------------------------- esp32 -----
head(50.0, 7.4, 49.0, 3.2, "ESP32 FIELD NODE   \u2014   the whole edge", ED_EDGE)

ax.add_patch(FancyBboxPatch(
    (50.0, 11.8), 4.6, 43.6, boxstyle="round,pad=0,rounding_size=0.9",
    linewidth=1.3, edgecolor=ED_EDGE, facecolor=ED_FILL, zorder=2))
ax.text(52.3, 33.6, "Wi-Fi\nradio\n+\nTLS", fontsize=8.4, color=ED_EDGE,
        ha="center", va="center", fontweight="bold", zorder=3)

EX, EW = 55.2, 43.8
y = box(EX, 11.8, EW, "FreeRTOS tasks",
        ["mqtt client \u2014 TLS, reconnect, backoff",
         "telemetry sampler \u2014 every 15 min",
         "safety supervisor \u2014 interlocks",
         "ota + task watchdog"],
        ED_FILL, ED_EDGE, ED_EDGE, fs=8.1, tfs=9.2)
y = box(EX, y + 1.6, EW, "Sensors",
        ["DHT22 \u2014 ambient temperature, humidity",
         "RS485 Modbus probe array \u2014 EC, pH,",
         "     soil temperature, soil moisture",
         "ADS1115 on I\u00b2C \u2014 analogue channels"],
        ED_FILL, ED_EDGE, ED_EDGE, fs=8.1, tfs=9.2)
y = box(EX, y + 1.6, EW, "Actuators",
        ["opto-isolated relay (GPIO) \u2192 12 V solenoid",
         "A4988 1/16 microstep \u2192 NEMA 17",
         "     \u2192 peristaltic head (2.0 ml/rev)",
         "flow sensor \u2014 ml actually delivered"],
        ED_FILL, ED_EDGE, ED_EDGE, fs=8.1, tfs=9.2)

ax.add_patch(FancyBboxPatch(
    (50.0, 55.4), 49.0, 6.0, boxstyle="round,pad=0,rounding_size=0.9",
    linewidth=1.3, edgecolor=ACCENT, facecolor="#FDF3EC",
    linestyle="--", zorder=2))
ax.text(51.2, 57.2,
        "Fail-safe: refuses stale, duplicate or unacknowledged commands",
        fontsize=8.5, color=ACCENT, ha="left", va="center", fontweight="bold",
        zorder=3)
ax.text(51.2, 59.6,
        "and never actuates while the MQTT link is down.",
        fontsize=8.5, color=ACCENT, ha="left", va="center", fontweight="bold",
        zorder=3)

# --------------------------------------------------------------- arrows ----
flow(54.6, 38.0, 31.0, 38.0, ED_EDGE, "1")
flow(31.0, 45.0, 54.6, 45.0, CP_EDGE, "2")
flow(54.6, 52.0, 31.0, 52.0, ED_EDGE, "3")

# ------------------------------------------------------ message contract ---
ax.text(1, 65.0, "Message contract \u2014 what actually crosses the wire",
        fontsize=11.0, fontweight="bold", color=INK, ha="left", va="top")

rows = [
    ("1", ED_EDGE, "ESP32 \u2192 control plane", "monguno/field1/telemetry",
     "every 15 min \u00b7 QoS 1 \u00b7 retained \u00b7 column names match fertv2",
     "Timestamp \u00b7 Hour \u00b7 Ambient_Temp \u00b7 Ambient_Humidity \u00b7 Soil_Moisture \u00b7 Soil_Temp",
     "Electrical_Conductivity \u00b7 Soil_pH \u00b7 Irrigation_State \u00b7 Fertilizer_Dose_mL \u00b7 seq"),
    ("2", CP_EDGE, "control plane \u2192 ESP32", "monguno/field1/actuator/fertigation",
     "on decision \u00b7 QoS 1 \u00b7 clean session so stale doses never fire late",
     "command_id \u00b7 actuator \u00b7 dose_ml \u00b7 microsteps \u00b7 step_rate_hz",
     "state_ts \u00b7 issued_at \u00b7 expires_at"),
    ("3", ED_EDGE, "ESP32 \u2192 control plane", ".../actuator/fertigation/ack  +  .../status",
     "per command \u00b7 then a 15-minute heartbeat",
     "command_id \u00b7 status \u00b7 microsteps_executed \u00b7 ml_delivered \u00b7 fault",
     "RSSI \u00b7 uptime \u00b7 firmware \u00b7 free heap \u00b7 tank level \u00b7 reset reason"),
]

y = 70.0
for marker, colour, direction, topic, cadence, keys1, keys2 in rows:
    ax.add_patch(Circle((2.0, y + 0.6), 1.35, linewidth=0, facecolor=colour, zorder=3))
    ax.text(2.0, y + 0.6, marker, fontsize=8.0, color="white", ha="center",
            va="center", fontweight="bold", zorder=4)
    ax.text(4.6, y + 0.6, direction, fontsize=9.0, color=colour, ha="left",
            va="center", fontweight="bold", zorder=4)
    ax.text(23.0, y + 0.6, topic, fontsize=8.6, color=INK, ha="left",
            va="center", fontfamily="monospace", fontweight="bold", zorder=4)
    ax.text(4.6, y + 3.4, cadence, fontsize=8.0, color="#61686F", ha="left",
            va="center", zorder=4)
    ax.text(4.6, y + 6.0, keys1, fontsize=7.9, color=BODY, ha="left",
            va="center", fontfamily="monospace", zorder=4)
    ax.text(4.6, y + 8.4, keys2, fontsize=7.9, color=BODY, ha="left",
            va="center", fontfamily="monospace", zorder=4)
    y += 11.2

ax.text(1, 105.4,
        "The ESP32 never runs a model. It reads, it actuates, it acknowledges, and it refuses to act on a command it cannot trust.",
        fontsize=9.8, color=INK, ha="left", va="center", fontstyle="italic",
        fontweight="bold")
ax.text(1, 108.8,
        "Training pipeline, anomaly gate, digital twin, fertigation strategy \u2014 all unchanged, all on the control plane.",
        fontsize=8.7, color="#52585F", ha="left", va="center")

fig.savefig("C:/Users/HomePC/.t3/userdata/attachments/esp32_field_architecture.png",
            dpi=140, facecolor="white")
print("written")
