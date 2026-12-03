# Hardware integration design

**Status:** design only. No hardware path has been built.
**Scope:** how the physical field layer attaches to the v2 system that already
exists.
**Date:** 2026-11-18

---

## 1. The seam is already cut

The v2 system was built with a hardware boundary in mind, and it survived.
`backend/actuation.py` is that boundary: it converts a cloud-side decision into
a hardware-shaped command and publishes it on a dedicated topic.

```python
CommandBus.command_irrigation(state)        -> {"gpio": 26, "active_low": true,
                                                "state": 1, "open_seconds": 900}
CommandBus.command_fertigation(dose_ml, steps) -> {"driver": "NEMA17/1-16microstep",
                                                "dose_ml": 16.2, "microsteps": 25920}
```

Both payloads are already in the shape a driver wants. `digital_twin/server.py`
publishes them from `/api/actuate/irrigation` and `/api/actuate/fertigation`
and from the auto-actuation path, and journals every packet so the UI can show
what was commanded.

The physical constants are already in `backend/config.py`:

| Constant | Value | Meaning |
|---|---|---|
| `IRRIGATION_GPIO` | 26 | active-low opto-isolated relay driving the 12 V solenoid |
| `IRRIGATE_SECONDS` | 900 | 15-minute solenoid open window |
| `STEPPER_MICROSTEPS_PER_ML` | 1600 | 3200 microsteps/rev ÷ 2.0 ml/rev |
| `STOCK_ML_PER_DS_M` | 4.0 | ml of stock per dS/m of EC rise |

And the volume→steps conversion is done in one place, `backend/fertigation.py`:

```python
dose_ml = round(deficit * config.STOCK_ML_PER_DS_M, 2)
steps   = int(round(dose_ml * config.STEPPER_MICROSTEPS_PER_ML))
```

That single line is the whole dosing mechanism, and it is the same line the
learned model will feed, because the model also emits millilitres.

## 2. What is actually simulated

Stating this plainly, because "the packets look like hardware" and "the
hardware runs" are different claims.

| Element | Status |
|---|---|
| Relay command payload | **Produced.** `gpio: 26`, `active_low: true` |
| Stepper command payload | **Produced.** `microsteps` count is correct arithmetic |
| MQTT publish | **Inert.** paho-mqtt is not installed; `publish.single` is inside a bare `except: pass`, so a failed publish is swallowed and the packet is journalled with `published: False` |
| MQTT broker | **Absent.** Nothing on this host runs one |
| GPIO output | **Absent.** No `RPi.GPIO`, no `lgpio`, no `pigpio` installed. The `gpio: 26` field is a number in JSON |
| Stepper pulse generation | **Absent.** Nothing drives the A4988 |
| Live sensor ingest | **Absent.** The twin replays a CSV. `TOPIC_TELEMETRY` and `TOPIC_ANOMALY` are declared in `config.py` and referenced nowhere else. The server never subscribes to anything |
| Delivery acknowledgement | **Absent.** A commanded dose is indistinguishable from a delivered one |
| Flow measurement | **Absent.** `2.0 ml/rev` is a nominal catalogue figure |
| EC feedback | **Absent.** The EC in the loop comes from the replay log, not a probe |

## 3. Target architecture

The server must not drive GPIO. It is a FastAPI app that currently runs on a
Windows laptop, and GPIO only exists on a Raspberry Pi. Three layers:

```
  ┌─────────────────────────────┐        ┌──────────────────────────┐
  │  Control plane (server)     │        │  Edge (Raspberry Pi)     │
  │                             │        │                          │
  │  digital_twin/server.py     │  MQTT  │  edge_agent.py           │
  │   models, decisions, twin   │───────▶│   ├─ relay driver  (GPIO)│
  │   CommandBus ──▶ publisher  │        │   ├─ stepper driver(A4988)│
  │                             │◀───────│   ├─ interlocks          │
  │  subscribes: telemetry, ack │        │   └─ MQTT client         │
  └─────────────────────────────┘        └──────────────────────────┘
                                              │
                                      ┌───────┴────────┐
                                      │ sensors, probes │
                                      └────────────────┘
```

A separate edge process is not optional. It gives the field a safety boundary
the server cannot override: the agent enforces its own interlocks no matter
what arrives on the topic, and the control plane can be restarted, replaced or
run off-site without touching the hardware.

## 4. The five gaps, in build order

### Gap 1 — Live telemetry ingest

Today the twin's input is `self.df.at[self.cursor, ...]`. In the field the
input is a packet on `monguno/field1/telemetry`.

The gate already supports this: `AnomalyGate.score(row)` is the single-packet
path, and `score_many_detailed` exists only because batch scoring was faster
for replay. So live ingest means subscribing to the telemetry topic, calling
`score()` per packet, feeding the sanitised stream the same way, and advancing
the cursor on receipt rather than on a timer.

The edge gateway reads the DHT22 ambient stream and the RS485 multi-probe
array (soil moisture, soil temperature, EC, pH) and publishes at the same
15-minute cadence as `STEP_MINUTES`, so the model window is unchanged.

### Gap 2 — Broker and a real publisher

Install Mosquitto on the Pi. Add `paho-mqtt` to `requirements.txt`.

`CommandBus` needs one substantive change: `publish.single` opens and closes a
connection per packet, which loses the keepalive and gives no delivery
guarantee. A long-lived client with reconnect and LWT belongs there instead.
The topic names in `config.py` are already correct and need no change.

### Gap 3 — The edge agent and the relay driver

The agent subscribes to `monguno/field1/actuator/irrigation` and executes:

```python
GPIO.setmode(GPIO.BCM)
GPIO.setup(26, GPIO.OUT)
GPIO.output(26, GPIO.HIGH)          # active low: HIGH = valve closed
GPIO.output(26, GPIO.LOW)           # valve energised
# hold open_seconds, then release, on a non-blocking timer
GPIO.output(26, GPIO.HIGH)
```

The opto-isolated relay means the Pi's 3.3 V never enters the 12 V circuit.
The solenoid is inductive, so the relay module needs its flyback diode, and
the GPIO must not source the relay coil directly if it draws more than ~16 mA.

Irrigation first: it is one pin, it fails safe, and it is verifiable by
listening to the valve.

### Gap 4 — The stepper driver and flow metering

The agent executes the fertigation payload by pulsing the A4988:

```
microsteps = dose_ml * STEPPER_MICROSTEPS_PER_ML      # 16.2 ml -> 25,920
```

Timing matters more than resolution. A peristaltic head is accurate in the
20–60 RPM band and slips above it, and microstepping buys repeatability, not
volumetric accuracy — the error lives in the tubing and the head, not the
step count. So:

* Fix the dosing RPM as a configured constant. At 40 RPM, a 16.2 ml dose takes
  about 12 seconds.
* Reduce the A4988 current limit when using 1/16 microstepping; too much
  current causes lost microsteps.
* **Measure delivered volume against commanded steps** on first bring-up. Lost
  steps are silent, and a flow meter is the only thing that catches them.

### Gap 5 — Acknowledgement and closed loop

The dataset notes are explicit: *"No volume measurement is required to log a
motor command, but a real system MUST calibrate actual delivered volume."*

The agent publishes an acknowledgement after each actuation:

```json
{"command_id": "...", "microsteps_executed": 25920, "ml_delivered": 16.14,
 "flow_ml_min": 82.0, "status": "ok", "fault": null}
```

The server subscribes and records it, so the UI can show commanded against
delivered, and so a command that never executed is distinguishable from one
that did.

The EC probe then closes the loop: the predicted EC from the model is compared
against the measured EC from the probe. That comparison — not a metric on the
synthetic dataset — is the thing that tells you the model is calibrated in the
field.

## 5. Calibration: the part that determines accuracy

Three constants in `config.py` are currently nominal. On real hardware they
are measurements, and none of them can be inferred from the code.

| Constant | Current | How it is really determined |
|---|---|---|
| `STOCK_ML_PER_DS_M` | 4.0 | Dispense a known volume into a known volume of water, measure the EC rise, solve for the constant. This is the number that makes either controller's millilitre figure physically meaningful. |
| ml per revolution | 2.0 ml/rev (in the stepper constant) | Weigh the delivered volume (1 ml ≈ 1 g for dilute solution) after N revolutions at the chosen RPM. Divide. |
| Flow versus RPM | assumed | Verify the delivered volume is stable across the chosen speed band, or hold the RPM fixed and calibrate there. |

The fertv2 simulator uses roughly 110 ml per dS/m, about 27× the algorithmic
array's 4.0. That gap is a modelling artefact, not a hardware fact. On the
field there is one tank and one measured concentration, and both controllers
must be re-derived from it.

## 6. Interlocks that belong on the edge

The server-side anomaly latch already exists and already blocks actuation
(the `/api/actuate/*` endpoints return 409 when latched). That latch is about
*faulty telemetry*. The edge needs its own, about *actuated or imminent
actuation*:

* Maximum single dose (ml) and maximum total per hour.
* Supply-line flow or tank-level check before any dose.
* Soil-moisture floor before dosing — do not dose into dry soil.
* EC probe sanity: faulted or flatlined readings block dosing.
* Missing acknowledgement within N seconds raises an alarm and latches further
  dosing until cleared.
* Watchdog: loss of MQTT for N minutes stops the edge.
* Manual override with an audit trail. The command journal already provides it.

## 7. Where the learned fertigation model fits

The model emits millilitres, which is the unit the stepper driver consumes, so
the plumbing is unchanged: `choose_dose` returns `dose_ml`, `fertigation.py`
converts to steps, the payload goes out on the same topic.

Two differences matter for the field:

* The model's `choose_dose` takes `min_ml` and `max_ml` from the caller. On
  the field these become hardware safety limits, not modelling bounds.
* The model's dose magnitudes come from the fertv2 simulator's nutrient
  channel. Until the tank concentration is measured (§5), the model's millilitre
  figure is a simulator quantity and must not drive the pump.

So the order is: calibrate the tank, then decide which controller is primary.
The algorithmic array has the advantage that its output can be re-derived from
a measured concentration; the learned model has to be re-validated against the
same measurement.

## 8. What must not be trusted

Straight from the fertv2 dataset notes, and it applies to the hardware layer
too:

* Doses in the dataset are *"mathematical simulation values; NOT validated
  field-safe recommendations."*
* *"A model trained exclusively on this data learns the simulator, NOT verified
  plant nutrition or real fertilizer needs."*
* *"Response magnitudes and delays are illustrative, not soil chemistry
  validation."*

The system can be deployed to hardware with the algorithmic array and a
calibrated tank. The learned model joins as the primary controller only after
it has been measured against the real tank and the real probe.

## 9. Recommended order of work

| Step | What | Why this order |
|---|---|---|
| 1 | Broker + live telemetry ingest | Everything downstream consumes real sensor readings; the replay must become a shadow mode, not the only mode |
| 2 | Edge agent with the relay | One pin, fails safe, verifiable by ear |
| 3 | Edge agent with the stepper + flow meter | This is where accuracy is won or lost |
| 4 | Tank and flow calibration | Turns nominal constants into measured ones |
| 5 | Acks and EC feedback loop | Makes commanded and delivered distinguishable |
| 6 | Interlocks, watchdog, alarms | Before unattended operation |
| 7 | Learned model as primary controller | Only after steps 4 and 5 give it something to be checked against |

Steps 1 and 2 can run against the existing twin in shadow mode: the twin
computes and publishes, the hardware executes, and the journal records both.
