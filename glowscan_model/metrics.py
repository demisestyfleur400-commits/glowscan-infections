"""Mesures par phototype. L'unité est le cas (lésion ou dossier), jamais l'image seule."""
from __future__ import annotations

import math

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

GROUPS = {"I-III": ("I", "II", "III"), "IV": ("IV",), "V": ("V",), "VI": ("VI",),
          "IV-VI": ("IV", "V", "VI"), "Tous": None}


def wilson(successes: int, total: int, z: float = 1.959964) -> tuple[float, float]:
    """Intervalle de Wilson à 95 % pour une proportion."""
    if total == 0:
        return math.nan, math.nan
    p = successes / total
    denominator = 1 + z * z / total
    centre = p + z * z / (2 * total)
    half = z * math.sqrt(p * (1 - p) / total + z * z / (4 * total * total))
    return (centre - half) / denominator, (centre + half) / denominator


def cluster_interval(values: np.ndarray, clusters: np.ndarray, draws: int = 2000,
                     seed: int = 0) -> tuple[float, float]:
    """Intervalle à 95 % d'une moyenne, en rééchantillonnant les patients et non les cas."""
    if len(values) == 0:
        return math.nan, math.nan
    codes, names = pd.factorize(clusters)
    sums = np.bincount(codes, weights=values)
    counts = np.bincount(codes)
    picks = np.random.default_rng(seed).integers(0, len(names), (draws, len(names)))
    means = sums[picks].sum(1) / counts[picks].sum(1)
    low, high = np.percentile(means, [2.5, 97.5])
    return float(low), float(high)


def threshold_for_sensitivity(y: np.ndarray, score: np.ndarray, target: float) -> float:
    """Plus haut seuil gardant au moins `target` de sensibilité (alerte si score >= seuil)."""
    positives = np.sort(score[y == 1])[::-1]
    if len(positives) == 0:
        raise ValueError("Aucun cas grave pour choisir le seuil")
    return float(positives[math.ceil(target * len(positives) - 1e-9) - 1])


def by_group(cases: pd.DataFrame) -> pd.DataFrame:
    """Attend les colonnes grave, alert, score, fst, patient (une ligne par cas)."""
    rows = []
    for name, types in GROUPS.items():
        part = cases if types is None else cases[cases["fst"].isin(types)]
        pos, neg = part[part["grave"] == 1], part[part["grave"] == 0]
        found = int(pos["alert"].sum())
        sens_low, sens_high = wilson(found, len(pos))
        correct = (~neg["alert"].astype(bool)).to_numpy(float)
        spec_low, spec_high = cluster_interval(correct, neg["patient"].to_numpy())
        rows.append({
            "phototype": name, "graves": len(pos), "graves_detectes": found,
            "sensibilite": found / len(pos) if len(pos) else math.nan,
            "sens_bas": sens_low, "sens_haut": sens_high,
            "non_graves": len(neg), "patients_non_graves": neg["patient"].nunique(),
            "specificite": correct.mean() if len(neg) else math.nan,
            "spec_bas": spec_low, "spec_haut": spec_high,
            "auroc": roc_auc_score(part["grave"], part["score"]) if len(pos) and len(neg) else math.nan,
        })
    return pd.DataFrame(rows)
