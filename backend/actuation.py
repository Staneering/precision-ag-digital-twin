"""Actuator execution pipeline (strategy 4).

Turns cloud decisions into edge commands shaped as MQTT publications on the
dedicated control topics:

* Irrigation  -> GPIO 26 drops low, energising an active-low 5 V opto-isolated
  relay that closes the 12 V DC solenoid valve circuit.
* Fertigation -> an exact microstep count for the NEMA 17 driver, so dosing
  volume is independent of line pressure.

If paho-mqtt and a broker are available the packets are actually published;
otherwise the bus degrades to an in-process journal so the digital twin and
tests keep working offline.
"""
from __future__ import annotations

import json
import time
from collections import deque

from . import config

try:  # optional dependency - the twin runs fine without a live broker
    import paho.mqtt.client as _mqtt  # noqa: F401
    _PAHO = True
except Exception:  # pragma: no cover - depends on env
    _PAHO = False


class CommandBus:
    def __init__(self, host: str = config.MQTT_HOST, port: int = config.MQTT_PORT):
        self.host, self.port = host, port
        # Bounded: the journal is a rolling window over published packets, not
        # a permanent record - an unbounded list turns /api/commands into a
        # multi-megabyte response after a long replay.
        self.journal: deque = deque(maxlen=config.COMMAND_JOURNAL_MAX)
        self._client = None
        if _PAHO:
            try:
                import paho.mqtt.publish as publish
                self._publish = lambda topic, payload: publish.single(
                    topic, payload, hostname=self.host, port=self.port)
            except Exception:
                self._client = None

    def clear(self) -> None:
        """Drop journalled packets.

        /api/reset rewinds the replay, so the journal has to rewind with it -
        otherwise the MQTT panel keeps showing packets published before the
        reset happened.
        """
        self.journal.clear()

    def publish(self, topic: str, payload: dict) -> dict:
        packet = {
            "topic": topic,
            "payload": payload,
            "published": False,
            "ts": time.strftime("%Y-%m-%dT%H:%M:%S"),
        }
        if getattr(self, "_publish", None):
            try:
                self._publish(topic, json.dumps(payload))
                packet["published"] = True
            except Exception:
                pass
        self.journal.append(packet)
        return packet

    # ---------------------------------------------------------- commands --
    def command_irrigation(self, state: int) -> dict:
        """state=1 energises the solenoid relay (GPIO pulled active-low)."""
        payload = {
            "gpio": config.IRRIGATION_GPIO,
            "active_low": True,
            "state": state,
            "open_seconds": config.IRRIGATE_SECONDS if state else 0,
            "source": "digital-twin",
        }
        return self.publish(config.TOPIC_IRRIGATE, payload)

    def command_fertigation(self, dose_ml: float, motor_steps: int) -> dict:
        payload = {
            "driver": "NEMA17/1-16microstep",
            "dose_ml": dose_ml,
            "microsteps": motor_steps,
            "source": "digital-twin",
        }
        return self.publish(config.TOPIC_FERTIGATE, payload)
