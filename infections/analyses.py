"""Analyses statistiques de l'article, à partir des réponses de la validation croisée. Aucune photo n'est nécessaire.

    python -m infections.analyses --reference resultats/predictions/peaux_foncees_seules.csv \
        --candidate resultats/predictions/avec_peaux_claires.csv --scin data/infections --out resultats/article

`--scin` est facultatif : c'est un dossier qui contient scin_cases.csv. Il ajoute l'âge, le sexe et l'origine déclarés.
Le test de McNemar, l'intervalle de Nadeau et Bengio et l'analyse par sexe ont été ajoutés après avoir vu les résultats.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import binomtest, rankdata
from scipy.stats import t as student

from .clinical import LEVELS, by_fold, calibration_table, mean_interval
from .compare import compare

VERSIONS = ("reference", "candidate")
KEYS = ["case", "decoupage", "infection", "cible", "fst"]
DRAWS = 1000
MIN_CASES = 15  # sous ce nombre d'infections ou de non-infections, un groupe n'a pas d'AUROC dans le rapport
YOUNG = ("AGE_18_TO_29", "AGE_30_TO_39")


def auroc(infected: np.ndarray, score: np.ndarray) -> float:
    """Même valeur que sklearn.metrics.roc_auc_score, mais assez rapide pour le bootstrap."""
    positives = int(infected.sum())
    negatives = len(infected) - positives
    return float((rankdata(score)[infected].sum() - positives * (positives + 1) / 2) / (positives * negatives))


def paired(reference: pd.DataFrame, candidate: pd.DataFrame) -> pd.DataFrame:
    """Une ligne par cas, avec les réponses des deux versions."""
    both = reference.merge(candidate, on=KEYS, suffixes=("_reference", "_candidate"), validate="one_to_one")
    if not len(both) == len(reference) == len(candidate):
        raise ValueError("les deux fichiers ne testent pas les mêmes cas dans les mêmes découpages")
    return both


def folds_of(table: pd.DataFrame, version: str) -> list[tuple[np.ndarray, np.ndarray]]:
    """Scores des cas infectés et non infectés, pour chaque découpage qui contient les deux."""
    rows = []
    for _, part in table.groupby("decoupage"):
        infected, score = part["infection"].to_numpy(bool), part[f"probabilite_{version}"].to_numpy()
        if infected.any() and not infected.all():
            rows.append((score[infected], score[~infected]))
    return rows


def mean_auroc(folds: list[tuple[np.ndarray, np.ndarray]]) -> float:
    return float(np.mean([auroc(np.arange(len(p) + len(n)) < len(p), np.concatenate([p, n])) for p, n in folds]))


def auroc_interval(table: pd.DataFrame, version: str, draws: int = DRAWS) -> dict[str, float]:
    """AUROC moyenne des découpages. Les cas sont retirés au sort par découpage et par étiquette."""
    rng, folds = np.random.default_rng(0), folds_of(table, version)
    drawn = [mean_auroc([(rng.choice(p, len(p)), rng.choice(n, len(n))) for p, n in folds]) for _ in range(draws)]
    low, high = np.quantile(drawn, [0.025, 0.975])
    return {"auroc": mean_auroc(folds), "bas": float(low), "haut": float(high)}


def corrected_interval(gaps: np.ndarray, ratio: float) -> dict[str, float]:
    """Nadeau et Bengio (1999) : `ratio` est la taille du test divisée par celle de l'apprentissage."""
    count, mean = len(gaps), float(gaps.mean())
    half = student.ppf(0.975, count - 1) * np.sqrt((1 / count + ratio) * gaps.var(ddof=1))
    return {"ecart": mean, "bas": float(mean - half), "haut": float(mean + half)}


def mcnemar(first: pd.Series, second: pd.Series) -> dict[str, float]:
    """Test exact, sur les seuls cas où les deux versions répondent différemment."""
    only_first, only_second = int((first & ~second).sum()), int((~first & second).sum())
    differing = only_first + only_second
    p = binomtest(only_first, differing).pvalue if differing else 1.0
    return {"reference": int(first.sum()), "candidate": int(second.sum()), "total": len(first),
            "seulement_reference": only_first, "seulement_candidate": only_second, "p": float(p)}


def responses(both: pd.DataFrame) -> dict[str, dict]:
    infected, rows = both["infection"].astype(bool), {}
    for threshold, levels in (("seuil bas", LEVELS[1:]), ("seuil haut", LEVELS[2:])):
        alerts = [both[f"niveau_{v}"].isin(levels) for v in VERSIONS]
        rows[f"Infections trouvées, {threshold}"] = mcnemar(*(a[infected] for a in alerts))
        rows[f"Fausses alertes, {threshold}"] = mcnemar(*(a[~infected] for a in alerts))
    named = [both[f"prediction_{v}"] == both["cible"] for v in VERSIONS]
    rows["Infections bien nommées"] = mcnemar(*(n[infected] for n in named))
    rows["Cas non infectieux bien classés"] = mcnemar(*(n[~infected] for n in named))
    return rows


def describe(both: pd.DataFrame, scin: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, int]]:
    """Ajoute le sexe déclaré et compte les caractéristiques des cas évalués."""
    info = scin.set_index("case_id").loc[both["case"].str.removeprefix("scin:").astype("int64")]
    sex = info["sex_at_birth"].map({"FEMALE": "femmes", "MALE": "hommes"}).fillna("sexe non précisé").to_numpy()
    age, race = info["age_group"].fillna("AGE_UNKNOWN"), info["combined_race"].replace("PREFER_NOT_TO_ANSWER", np.nan)
    counts = {name: int((sex == name).sum()) for name in ("femmes", "hommes", "sexe non précisé")}
    counts |= {"âge connu": int((age != "AGE_UNKNOWN").sum()), "moins de 40 ans": int(age.isin(YOUNG).sum()),
               "origine déclarée": int(race.notna().sum()),
               "noir ou afro-américain": int(race.str.contains("BLACK", na=False).sum())}
    return both.assign(sexe=sex), counts


def analyse(reference: pd.DataFrame, candidate: pd.DataFrame, scin: pd.DataFrame | None = None,
            draws: int = DRAWS) -> dict:
    both, tables = paired(reference, candidate), dict(zip(VERSIONS, (reference, candidate)))
    folds = {v: by_fold(t) for v, t in tables.items()}
    test = both.groupby("decoupage").size()
    parts = len(test)  # une part pour tester, une pour valider, les autres pour apprendre
    groups = {f"phototype {name}": both[both["fst"] == name] for name in ("IV", "V", "VI")}
    result = {"cas": len(both), "infections": int(both["infection"].sum()),
              "mesures": {v: {m: mean_interval(f[m].tolist()) for m in f.columns[1:]} for v, f in folds.items()},
              "ecart_bootstrap": compare(reference, candidate, draws).set_index("mesure").to_dict("index"),
              "ecart_nadeau_bengio": corrected_interval(
                  folds["candidate"]["auroc"].to_numpy() - folds["reference"]["auroc"].to_numpy(), 1 / (parts - 2)),
              "reponses": responses(both),
              "calibration": {v: calibration_table(t).to_dict("records") for v, t in tables.items()}}
    if scin is not None:
        both, result["caracteristiques"] = describe(both, scin)
        groups |= {name: part for name, part in both.groupby("sexe")}
    result["groupes"] = {
        name: {"cas": len(part), "infections": int(part["infection"].sum())}
        | {v: auroc_interval(part, v, draws) for v in VERSIONS
           if min(part["infection"].sum(), (~part["infection"]).sum()) >= MIN_CASES}
        for name, part in groups.items()}
    return result


def report(result: dict) -> str:
    def shown(row: dict[str, float], key: str) -> str:
        return f"{row[key]:.2f} ({row['bas']:.2f} à {row['haut']:.2f})"

    measures, gap, corrected = result["mesures"], result["ecart_bootstrap"], result["ecart_nadeau_bengio"]
    lines = ["# Analyses de l'article", "",
             f"{result['cas']} cas à peau foncée, dont {result['infections']} infections. Référence : peaux foncées seules. "
             "Candidate : avec peaux claires à l'apprentissage.", "", "## Mesures, moyenne des découpages", "",
             "| Mesure | Référence | Candidate |", "|---|---|---|"]
    lines += [f"| {name} | " + " | ".join(shown(measures[v][name], "moyenne") for v in VERSIONS) + " |"
              for name in measures["reference"]]
    lines += ["", "## Écart entre les versions", "", "| Mesure | Méthode | Écart |", "|---|---|---|"]
    lines += [f"| {name} | bootstrap apparié | {row['ecart']:.3f} ({row['ecart_bas']:.3f} à {row['ecart_haut']:.3f}) |"
              for name, row in gap.items()]
    lines += [f"| auroc | Nadeau et Bengio | {corrected['ecart']:.3f} ({corrected['bas']:.3f} à {corrected['haut']:.3f}) |",
              "", "## Réponses sur les mêmes cas", "", "| Réponse | Référence | Candidate | p (McNemar exact) |",
              "|---|---|---|---|"]
    for name, row in result["reponses"].items():
        p = "< 0,001" if row["p"] < 0.001 else f"{row['p']:.2f}"
        lines.append(f"| {name} | {row['reference']}/{row['total']} | {row['candidate']}/{row['total']} | {p} |")
    lines += ["", "## Calibration de la version candidate", "", "| Cas | Probabilité annoncée | Infections réelles |",
              "|---|---|---|"]
    lines += [f"| {b['patients']} | {100 * b['annoncee']:.0f} % | {100 * b['reelle']:.0f} % |"
              for b in result["calibration"]["candidate"]]
    lines += ["", "## AUROC par groupe", "", "| Groupe | Cas | Infections | Référence | Candidate |", "|---|---|---|---|---|"]
    for name, row in result["groupes"].items():
        cells = [shown(row[v], "auroc") if v in row else "trop peu de cas" for v in VERSIONS]
        lines.append(f"| {name} | {row['cas']} | {row['infections']} | {cells[0]} | {cells[1]} |")
    if "caracteristiques" in result:
        lines += ["", "## Cas évalués", "", "| Caractéristique | Cas |", "|---|---|"]
        lines += [f"| {name} | {count} |" for name, count in result["caracteristiques"].items()]
    return "\n".join([*lines, "", "**Prototype de recherche : ne pas utiliser pour un patient.**", ""])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--candidate", type=Path, required=True)
    parser.add_argument("--scin", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    scin = pd.read_csv(args.scin / "scin_cases.csv") if args.scin else None
    result = analyse(pd.read_csv(args.reference), pd.read_csv(args.candidate), scin)
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "analyses.json").write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    (args.out / "analyses.md").write_text(report(result), encoding="utf-8")
    print(report(result))


if __name__ == "__main__":
    main()
