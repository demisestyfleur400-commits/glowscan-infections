"""Compare une expérience à la référence, sur les mêmes patients et à sensibilité égale.

    python -m infections.compare --reference resultats/reference --candidate resultats/experience_peaux_claires
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

SENSITIVITIES = (0.80, 0.90)


def specificity_at(infected: np.ndarray, score: np.ndarray, target: float) -> float:
    """Meilleure spécificité quand au moins `target` des infections sont trouvées."""
    positives = np.sort(score[infected])[::-1]
    threshold = positives[int(np.ceil(target * len(positives) - 1e-9)) - 1]
    return float((score[~infected] < threshold).mean())


def measures(table: pd.DataFrame, column: str) -> dict[str, float]:
    """Moyenne des découpages : les scores de deux modèles différents ne sont jamais mélangés."""
    rows = []
    for _, part in table.groupby("decoupage"):
        infected, score = part["infection"].to_numpy(bool), part[column].to_numpy()
        if 0 < infected.sum() < len(infected):
            rows.append({"auroc": roc_auc_score(infected, score)} | {
                f"spécificité à {100 * s:.0f} % de sensibilité": specificity_at(infected, score, s) for s in SENSITIVITIES})
    return pd.DataFrame(rows).mean().to_dict()


def compare(reference: pd.DataFrame, candidate: pd.DataFrame, draws: int = 1000) -> pd.DataFrame:
    keys = ["case", "decoupage", "infection"]
    both = reference[[*keys, "probabilite"]].merge(candidate[[*keys, "probabilite"]], on=keys, suffixes=("_ref", "_exp"))
    if len(both) != len(reference) or len(both) != len(candidate):
        raise ValueError("les deux dossiers ne testent pas les mêmes patients dans les mêmes découpages")
    first, second = measures(both, "probabilite_ref"), measures(both, "probabilite_exp")
    rng, gaps = np.random.default_rng(0), []
    groups = [index.to_numpy() for _, index in both.groupby(["decoupage", "infection"]).groups.items()]
    for _ in range(draws):  # on retire au sort des patients, les mêmes pour les deux modèles
        drawn = both.loc[np.concatenate([rng.choice(g, len(g)) for g in groups])]
        a, b = measures(drawn, "probabilite_ref"), measures(drawn, "probabilite_exp")
        gaps.append({k: b[k] - a[k] for k in a})
    gaps = pd.DataFrame(gaps)
    return pd.DataFrame([{"mesure": k, "reference": first[k], "experience": second[k], "ecart": second[k] - first[k],
                          "ecart_bas": gaps[k].quantile(0.025), "ecart_haut": gaps[k].quantile(0.975)} for k in first])


def verdict(table: pd.DataFrame) -> str:
    """Le gain doit se voir à sensibilité égale : une AUROC meilleure ne suffit pas."""
    equal = table[table["mesure"] != "auroc"]
    if (equal["ecart_bas"] > 0).all():
        return "Gain démontré à sensibilité égale."
    return "Pas de gain démontré à sensibilité égale : la référence reste la référence."


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--candidate", type=Path, required=True)
    args = parser.parse_args()
    table = compare(*(pd.read_csv(folder / "patients.csv") for folder in (args.reference, args.candidate)))
    table.to_csv(args.candidate / "comparaison_reference.csv", index=False)
    print(table.round(3).to_string(index=False))
    print("\n" + verdict(table))


if __name__ == "__main__":
    main()
