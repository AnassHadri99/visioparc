"""Regle de promotion : le candidat remplace-t-il le modele en service ?"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Decision:
    promoted: bool
    reasons: list[str]


def decide(candidate: dict, production: dict | None, rule: dict) -> Decision:
    failures = []
    if candidate["f1_macro"] < rule["min_f1_macro"]:
        failures.append(f"F1 {candidate['f1_macro']} < minimum {rule['min_f1_macro']}")
    if candidate["worst_camera_accuracy"] < rule["min_worst_camera_accuracy"]:
        failures.append(
            f"pire camera {candidate['worst_camera_accuracy']} < minimum {rule['min_worst_camera_accuracy']}"
        )
    if production is not None:
        target = round(production["f1_macro"] + rule["min_gain"], 4)
        if candidate["f1_macro"] < target:
            failures.append(f"F1 {candidate['f1_macro']} < modele en service {target}")
    return Decision(not failures, failures or ["Tous les controles sont valides."])
