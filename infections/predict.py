"""Analyse les photos d'un même cas. Recherche seulement : ne pas utiliser pour un patient.

    python -m infections.predict --model modele photo1.jpg photo2.jpg
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import onnxruntime
import torch

from glowscan_model.data import clean_image

from .clinical import LEVELS, apply_calibration
from .dataset import transform

CLASSES = ("non_infectieux", "dermatophytose", "impetigo", "folliculite", "herpes", "zona", "molluscum", "autre_infection")
WARNING = "Prototype de recherche. Ne pas utiliser pour un patient. « Peu probable » n'exclut pas une infection."


def answer(probabilities: np.ndarray, calibration: dict) -> dict:
    """`probabilities` : une ligne par photo du même cas. Comme pendant la mesure, on en prend la moyenne."""
    mean = probabilities.mean(0)
    chance = float(apply_calibration(1 - mean[:1], (calibration["pente"], calibration["ordonnee"]))[0])
    level = LEVELS[(chance >= calibration["seuil_bas"]) + (chance >= calibration["seuil_haut"])]
    return {"infection": level, "probabilite_calibree": round(chance, 3),
            "scores": {name: round(float(p), 3) for name, p in zip(CLASSES, mean, strict=True)}, "avertissement": WARNING}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", type=Path, default=Path("modele"), help="modele_infections.onnx et calibration.json")
    parser.add_argument("photos", type=Path, nargs="+")
    args = parser.parse_args()
    batch = torch.stack([transform(False)(clean_image(p.read_bytes())) for p in args.photos]).numpy()
    session = onnxruntime.InferenceSession(args.model / "modele_infections.onnx")
    probabilities = torch.tensor(session.run(None, {"photo": batch})[0]).softmax(1).numpy()
    calibration = json.loads((args.model / "calibration.json").read_text())
    print(json.dumps(answer(probabilities, calibration), indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
