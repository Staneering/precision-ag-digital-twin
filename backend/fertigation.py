"""Algorithmic logic array for fertigation (strategy 2C).

With direct macronutrient sensing deliberately omitted, EC is the proxy for
total dissolved nutrient concentration. The controller compares live EC
against the tomato agronomic band (1.2-1.8 dS/m), verifies soil pH sits in the
mineral-absorption window (5.5-6.5), and - only when both are valid - sizes a
proportional volumetric dose that clears the measured EC deficit and converts
it into NEMA 17 stepper microsteps for the peristaltic dosing head.
"""
from __future__ import annotations

from . import config


def decide(ec: float, ph: float, soil_temp: float) -> dict:
    """Return the fertigation decision for one field packet.

    Dose sizing: stock_ml = (EC_TARGET - EC) * STOCK_ML_PER_DS_M, then
    microsteps = stock_ml * STEPPER_MICROSTEPS_PER_ML.
    """
    ec_ok = config.EC_MIN <= ec <= config.EC_MAX
    ph_ok = config.PH_MIN <= ph <= config.PH_MAX
    deficit = round(config.EC_TARGET - ec, 3)

    if not ph_ok:
        return {
            "state": 0,
            "dose_ml": 0.0,
            "motor_steps": 0,
            "reason": f"Soil pH {ph:.2f} outside absorption window "
                      f"({config.PH_MIN}-{config.PH_MAX}); dosing withheld "
                      f"to avoid nutrient lock-out.",
        }
    if ec >= config.EC_MAX:
        return {
            "state": 0,
            "dose_ml": 0.0,
            "motor_steps": 0,
            "reason": f"EC {ec:.2f} dS/m at or above burn threshold "
                      f"({config.EC_MAX}); hold pure water.",
        }
    if deficit <= 0.02:  # inside the band with margin - no dose needed
        return {
            "state": 0,
            "dose_ml": 0.0,
            "motor_steps": 0,
            "reason": f"EC {ec:.2f} dS/m within agronomic band "
                      f"({config.EC_MIN}-{config.EC_MAX}); no dose required.",
        }

    dose_ml = round(deficit * config.STOCK_ML_PER_DS_M, 2)
    steps = int(round(dose_ml * config.STEPPER_MICROSTEPS_PER_ML))
    return {
        "state": 1,
        "dose_ml": dose_ml,
        "motor_steps": steps,
        "reason": f"EC {ec:.2f} dS/m below band floor {config.EC_MIN} "
                  f"(deficit {deficit} dS/m, pH {ph:.2f} valid): dose "
                  f"{dose_ml} ml stock solution.",
    }
