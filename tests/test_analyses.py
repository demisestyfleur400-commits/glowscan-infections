import numpy as np
import pandas as pd
import pytest
from scipy.stats import t as student
from sklearn.metrics import roc_auc_score

from infections.analyses import analyse, auroc, auroc_interval, corrected_interval, mcnemar, paired, report


def cases(shift: float, seed: int) -> pd.DataFrame:
    rng, count = np.random.default_rng(seed), 300
    target = np.arange(count) % 3
    chance = np.clip(0.3 + shift * (target > 0) + rng.normal(0, 0.15, count), 0.01, 0.99)
    return pd.DataFrame({
        "case": [f"scin:{i}" for i in range(count)], "decoupage": np.arange(count) // 3 % 5, "cible": target,
        "prediction": np.where(chance > 0.5, 1, 0), "infection": target > 0, "probabilite": chance,
        "fst": np.where(np.arange(count) % 2, "IV", "V"),
        "niveau": np.select([chance > 0.6, chance > 0.3], ["probable", "incertain"], "peu_probable")})


def test_auroc_matches_sklearn_with_ties():
    rng = np.random.default_rng(0)
    infected, score = rng.random(200) < 0.3, rng.integers(0, 10, 200) / 10
    assert auroc(infected, score) == pytest.approx(roc_auc_score(infected, score))


def test_corrected_interval_is_wider_than_student():
    gaps = np.array([0.05, 0.12, 0.08, 0.15, 0.10])
    plain = corrected_interval(gaps, 0)
    half = student.ppf(0.975, 4) * gaps.std(ddof=1) / np.sqrt(5)
    assert plain["haut"] - plain["ecart"] == pytest.approx(half)
    assert corrected_interval(gaps, 1 / 3)["bas"] < plain["bas"]


def test_mcnemar_uses_only_differing_cases():
    first = pd.Series([True] * 50 + [True] * 1 + [False] * 9)
    second = pd.Series([True] * 50 + [False] * 1 + [True] * 9)
    row = mcnemar(first, second)
    assert (row["seulement_reference"], row["seulement_candidate"]) == (1, 9)
    assert row["p"] == pytest.approx(2 * (1 + 10) / 2 ** 10)
    assert mcnemar(first, first)["p"] == 1


def test_paired_refuses_different_cases():
    with pytest.raises(ValueError):
        paired(cases(0.1, 0), cases(0.2, 1).iloc[1:])


def test_analysis_reads_scin_and_counts_groups():
    scin = pd.DataFrame({"case_id": range(300), "sex_at_birth": ["FEMALE", "MALE", "OTHER_OR_UNSPECIFIED"] * 100,
                         "age_group": ["AGE_18_TO_29", "AGE_50_TO_59", "AGE_UNKNOWN"] * 100,
                         "combined_race": ["BLACK_OR_AFRICAN_AMERICAN,WHITE", "PREFER_NOT_TO_ANSWER", None] * 100})
    result = analyse(cases(0.05, 0), cases(0.25, 1), scin, draws=50)
    assert result["caracteristiques"] == {"femmes": 100, "hommes": 100, "sexe non précisé": 100, "âge connu": 200,
                                          "moins de 40 ans": 100, "origine déclarée": 100, "noir ou afro-américain": 100}
    assert result["ecart_nadeau_bengio"]["ecart"] == pytest.approx(result["ecart_bootstrap"]["auroc"]["ecart"])
    assert result["groupes"]["phototype VI"] == {"cas": 0, "infections": 0}
    assert "trop peu de cas" in report(result)


def test_interval_contains_the_estimate():
    row = auroc_interval(paired(cases(0.1, 0), cases(0.2, 1)), "candidate", 200)
    assert row["bas"] < row["auroc"] < row["haut"]
