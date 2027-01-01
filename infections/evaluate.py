"""Mesures par maladie, un résultat par patient (moyenne de ses photos)."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix, roc_auc_score

from glowscan_model.metrics import threshold_for_sensitivity, wilson

TARGET_SENSITIVITY = 0.90


def case_table(frame: pd.DataFrame, probabilities: np.ndarray) -> pd.DataFrame:
    """Une ligne par cas ; la classe 0 est « non infectieux »."""
    columns = [f"p{i}" for i in range(probabilities.shape[1])]
    table = pd.DataFrame(probabilities, columns=columns)
    table[["case", "cible"]] = frame[["case", "cible"]].to_numpy()
    cases = table.groupby("case", sort=False).agg({**dict.fromkeys(columns, "mean"), "cible": "first"}).reset_index()
    cases["cible"] = cases["cible"].astype(int)
    cases["prediction"] = cases[columns].to_numpy().argmax(1)
    cases["score_infection"] = 1 - cases["p0"]
    return cases


def per_class(cases: pd.DataFrame, classes: list[str]) -> pd.DataFrame:
    rows = []
    for index, name in enumerate(classes):
        truth, found = cases["cible"] == index, cases["prediction"] == index
        tp, fp = int((truth & found).sum()), int((~truth & found).sum())
        fn, tn = int((truth & ~found).sum()), int((~truth & ~found).sum())
        low, high = wilson(tp, tp + fn)
        rows.append({"classe": name, "cas": tp + fn, "trouves": tp, "sensibilite": tp / max(tp + fn, 1),
                     "sensibilite_basse": low, "sensibilite_haute": high, "specificite": tn / max(tn + fp, 1),
                     "f1": 2 * tp / max(2 * tp + fp + fn, 1),
                     "auroc": roc_auc_score(truth, cases[f"p{index}"]) if 0 < truth.sum() < len(truth) else np.nan})
    return pd.DataFrame(rows)


def evaluate(val: pd.DataFrame, test: pd.DataFrame, classes: list[str], out: Path) -> dict:
    """Le seuil « infection » est choisi sur la validation, puis appliqué une seule fois au test."""
    table = per_class(test, classes)
    table.to_csv(out / "resultats_par_maladie.csv", index=False)
    matrix = confusion_matrix(test["cible"], test["prediction"], labels=range(len(classes)))
    pd.DataFrame(matrix, index=classes, columns=classes).to_csv(out / "matrice_confusion.csv")
    threshold = threshold_for_sensitivity(
        (val["cible"] > 0).to_numpy(float), val["score_infection"].to_numpy(), TARGET_SENSITIVITY)
    infected, alert = test["cible"] > 0, test["score_infection"] >= threshold
    print(table.round(3).to_string(index=False))
    print(pd.DataFrame(matrix, index=classes, columns=classes).to_string())
    return {"cas_test": len(test), "exactitude": float((test["cible"] == test["prediction"]).mean()),
            "rappel_moyen": float(table["sensibilite"].mean()), "f1_moyen": float(table["f1"].mean()),
            "infection": {"seuil": threshold, "cas": int(infected.sum()), "trouves": int((infected & alert).sum()),
                          "non_infectieux": int((~infected).sum()), "fausses_alertes": int((~infected & alert).sum()),
                          "auroc": float(roc_auc_score(infected, test["score_infection"]))}}
