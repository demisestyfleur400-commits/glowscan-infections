"""Méthode d'évaluation figée, et rapport lisible par un clinicien.

Pour chaque découpage, la validation sert à calibrer les probabilités et à choisir les deux seuils. Les patients du
test ne servent qu'à mesurer. Seuil bas : au moins 90 % de sensibilité, puis la meilleure spécificité possible.
Seuil haut : au moins 90 % de spécificité.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import expit, logit
from scipy.stats import t as student
from sklearn.metrics import confusion_matrix, roc_auc_score

from glowscan_model.metrics import threshold_for_sensitivity, wilson

from .evaluate import per_class

SENSITIVITY = 0.90
SPECIFICITY = 0.90
LEVELS = ("peu_probable", "incertain", "probable")
PREVALENCES = (0.10, 0.30, 0.50)


def _logit(score: np.ndarray) -> np.ndarray:
    return logit(np.clip(score, 1e-6, 1 - 1e-6))


def fit_calibration(infected: np.ndarray, score: np.ndarray) -> tuple[float, float]:
    """Pente et ordonnée (méthode de Platt, cibles adoucies). La pente reste positive : l'ordre des patients est gardé."""
    x, positive, negative = _logit(score), infected.sum(), (~infected).sum()
    target = np.where(infected, (positive + 1) / (positive + 2), 1 / (negative + 2))

    def loss(parameters: np.ndarray) -> float:
        z = np.exp(parameters[0]) * x + parameters[1]
        return float(np.mean(np.logaddexp(0, z) - target * z))

    slope, intercept = minimize(loss, [0.0, 0.0], method="Nelder-Mead", bounds=[(-4, 4), (-10, 10)]).x
    return float(np.exp(slope)), float(intercept)


def apply_calibration(score: np.ndarray, calibration: tuple[float, float]) -> np.ndarray:
    return expit(calibration[0] * _logit(score) + calibration[1])


def thresholds(infected: np.ndarray, score: np.ndarray) -> tuple[float, float]:
    low = threshold_for_sensitivity(infected.astype(float), score, SENSITIVITY)
    healthy = np.sort(score[~infected])
    allowed = int((1 - SPECIFICITY) * len(healthy) + 1e-9)
    high = float(np.nextafter(healthy[len(healthy) - allowed - 1], np.inf))
    return low, max(low, high)


def assign_levels(cases: pd.DataFrame) -> pd.DataFrame:
    """Ne renvoie que les patients testés, avec leur probabilité calibrée et leur niveau."""
    tables = []
    for _, part in cases.groupby("decoupage"):
        val, test = part[part["part"] == "val"], part[part["part"] == "test"]
        infected = (val["cible"] > 0).to_numpy()
        calibration = fit_calibration(infected, val["score_infection"].to_numpy())
        low, high = thresholds(infected, apply_calibration(val["score_infection"].to_numpy(), calibration))
        chance = apply_calibration(test["score_infection"].to_numpy(), calibration)
        tables.append(test.assign(infection=test["cible"] > 0, probabilite=chance, seuil_bas=low, seuil_haut=high,
                                  niveau=np.select([chance >= high, chance >= low], LEVELS[:0:-1], LEVELS[0])))
    return pd.concat(tables, ignore_index=True)


def final_calibration(cases: pd.DataFrame) -> dict:
    """Réglages du modèle final, tirés des patients testés par les modèles qui ne les avaient jamais vus."""
    test = cases[cases["part"] == "test"]
    infected, score = (test["cible"] > 0).to_numpy(), test["score_infection"].to_numpy()
    calibration = fit_calibration(infected, score)
    low, high = thresholds(infected, apply_calibration(score, calibration))
    return {"pente": calibration[0], "ordonnee": calibration[1], "seuil_bas": low, "seuil_haut": high}


def rate(successes: int, total: int) -> str:
    if total == 0:
        return "aucun patient"
    low, high = wilson(successes, total)
    return f"{successes}/{total}, soit {100 * successes / total:.0f} % ({100 * low:.0f} à {100 * high:.0f})"


def predictive_values(sensitivity: float, specificity: float, prevalence: float) -> tuple[float, float]:
    """Valeurs prédictives positive et négative pour une fréquence d'infection donnée."""
    alert = sensitivity * prevalence + (1 - specificity) * (1 - prevalence)
    calm = specificity * (1 - prevalence) + (1 - sensitivity) * prevalence
    positive = sensitivity * prevalence / alert if alert else np.nan
    return positive, specificity * (1 - prevalence) / calm if calm else np.nan


def mean_interval(values: list[float]) -> dict[str, float]:
    """Moyenne des découpages et intervalle de Student à 95 %."""
    array = np.asarray(values, float)
    half = student.ppf(0.975, len(array) - 1) * array.std(ddof=1) / np.sqrt(len(array))
    return {"moyenne": float(array.mean()), "bas": float(array.mean() - half), "haut": float(min(array.mean() + half, 1)),
            "min": float(array.min()), "max": float(array.max())}


def by_fold(cases: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for fold, part in cases.groupby("decoupage"):
        infected, row = part["infection"], {"decoupage": fold, "auroc": roc_auc_score(part["infection"], part["probabilite"])}
        for name, levels in (("bas", LEVELS[1:]), ("haut", LEVELS[2:])):
            alert = part["niveau"].isin(levels)
            row |= {f"sensibilite_{name}": alert[infected].mean(), f"specificite_{name}": (~alert)[~infected].mean()}
        rows.append(row)
    return pd.DataFrame(rows)


def calibration_table(cases: pd.DataFrame, groups: int = 5) -> pd.DataFrame:
    """Compare la probabilité annoncée à la fréquence réelle, par cinquième de patients."""
    band = pd.qcut(cases["probabilite"].rank(method="first"), groups, labels=False)
    return cases.groupby(band).agg(patients=("case", "size"), annoncee=("probabilite", "mean"),
                                   reelle=("infection", "mean")).reset_index(drop=True)


def clinical_report(cases: pd.DataFrame, classes: list[str], out: Path, title: str = "référence, peaux IV à VI") -> dict:
    cases = assign_levels(cases)
    cases.to_csv(out / "patients.csv", index=False)
    table, folds = per_class(cases, classes), by_fold(cases)
    table.to_csv(out / "resultats_par_maladie.csv", index=False)
    folds.to_csv(out / "resultats_par_decoupage.csv", index=False)
    pd.DataFrame(confusion_matrix(cases["cible"], cases["prediction"], labels=range(len(classes))),
                 index=classes, columns=classes).to_csv(out / "matrice_confusion.csv")
    infected = cases["infection"].to_numpy()
    measures = {name: mean_interval(folds[name].tolist()) for name in folds.columns[1:]}
    bands = calibration_table(cases)
    gap = float((bands["patients"] * (bands["annoncee"] - bands["reelle"]).abs()).sum() / len(cases))
    summary = {"patients": len(cases), "infections": int(infected.sum()), "mesures": measures, "ecart_calibration": gap,
               "brier": float(((cases["probabilite"] - infected) ** 2).mean()), "f1_moyen": float(table["f1"].mean()),
               "niveaux": {}}

    def shown(name: str, scale: int = 100) -> str:
        m = measures[name]
        if scale == 1:
            return f"{m['moyenne']:.2f} ({m['bas']:.2f} à {m['haut']:.2f})"
        return f"{100 * m['moyenne']:.0f} % ({100 * m['bas']:.0f} à {100 * m['haut']:.0f})"

    auroc = measures["auroc"]
    lines = [f"# Rapport clinique du modèle infections : {title}", "",
             f"{len(cases)} patients de phototype IV à VI ou Monk 6 et plus, dont {infected.sum()} avec une infection. "
             f"Validation croisée par patient en {len(folds)} découpages : chacun est testé une fois, par un modèle qui ne "
             "l'a jamais vu.", "",
             f"**Distinguer infection et non infection :** AUROC moyenne {shown('auroc', 1)}, de {auroc['min']:.2f} à "
             f"{auroc['max']:.2f} selon le découpage. Le hasard donne 0,50.", "", "## Deux réglages", "",
             "Moyenne des découpages, avec l'intervalle de confiance à 95 %. Les seuils sont choisis sur la validation.", "",
             "| Réglage | Sensibilité (infections trouvées) | Spécificité (non-infections laissées tranquilles) | "
             "Quand il alerte, il a raison |", "|---|---|---|---|"]
    for name, key, levels in (("Alerter dès « incertain »", "bas", LEVELS[1:]), ("Alerter si « probable »", "haut", LEVELS[2:])):
        alert = cases["niveau"].isin(levels).to_numpy()
        tp, fp = int((alert & infected).sum()), int((alert & ~infected).sum())
        lines.append(f"| {name} | {shown(f'sensibilite_{key}')} | {shown(f'specificite_{key}')} | {rate(tp, tp + fp)} |")
        summary["niveaux"][levels[0]] = {"trouvees": tp, "fausses_alertes": fp, "sans_infection": int((~infected).sum())}
    lines += ["", "## Ce que veut dire chaque réponse", "", "| Réponse | Patients | Vraie infection |", "|---|---|---|"]
    for level in LEVELS[::-1]:
        here = (cases["niveau"] == level).to_numpy()
        lines.append(f"| {level.replace('_', ' ')} | {here.sum()} | {rate(int(infected[here].sum()), int(here.sum()))} |")
    lines += ["", "## Les probabilités sont-elles justes ?", "",
              f"Écart moyen entre probabilité annoncée et fréquence réelle : {100 * gap:.0f} points.", "",
              "| Patients | Probabilité annoncée | Infections réelles |", "|---|---|---|"]
    lines += [f"| {b.patients} | {100 * b.annoncee:.0f} % | {100 * b.reelle:.0f} % |" for b in bands.itertuples()]
    lines += ["", f"Ces probabilités valent pour un groupe où {100 * infected.mean():.0f} % des patients ont une infection. "
              "Ailleurs, il faut les recalibrer.", "", "## Selon la fréquence des infections dans la consultation", "",
              "Calcul à partir des mesures ci-dessus, en alertant dès « incertain ».", "",
              "| Patients infectés | Une alerte est juste | L'absence d'alerte est juste |", "|---|---|---|"]
    alert = cases["niveau"].isin(LEVELS[1:]).to_numpy()
    for prevalence in PREVALENCES:
        positive, negative = predictive_values(alert[infected].mean(), (~alert)[~infected].mean(), prevalence)
        lines.append(f"| {100 * prevalence:.0f} % | {100 * positive:.0f} % | {100 * negative:.0f} % |")
    lines += ["", "## Par phototype, en alertant dès « incertain »", "", "| Phototype | Infections trouvées | Fausses alertes |",
              "|---|---|---|"]
    for name in ("IV", "V", "VI"):
        here = (cases["fst"] == name).to_numpy()
        lines.append(f"| {name} | {rate(int((alert & infected & here).sum()), int((infected & here).sum()))} | "
                     f"{rate(int((alert & ~infected & here).sum()), int((~infected & here).sum()))} |")
    lines += ["", "## Par maladie : le modèle donne-t-il le bon nom ?", "",
              "| Maladie | Bien nommée | Spécificité | F1 |", "|---|---|---|---|"]
    for row in table.itertuples():
        lines.append(f"| {row.classe.replace('_', ' ')} | {rate(row.trouves, row.cas)} | {100 * row.specificite:.0f} % | {row.f1:.2f} |")
    lines += ["", "## Ce que ce rapport ne prouve pas", "",
              "- La référence est l'avis de dermatologues sur photo, sans prélèvement ni examen.",
              "- Aucun médecin n'a été comparé au modèle sur les mêmes photos.",
              "- Les photos ont été envoyées par des volontaires aux États-Unis, pas en Afrique.",
              "- Les cas où une infection est citée sans arriver en tête sont exclus. La vraie vie est plus difficile.",
              "- Les découpages partagent des patients d'apprentissage : l'intervalle de confiance est un peu trop étroit.", "",
              "**Prototype de recherche : ne pas utiliser pour un patient.**", ""]
    (out / "rapport_clinique.md").write_text("\n".join(lines), encoding="utf-8")
    return summary
