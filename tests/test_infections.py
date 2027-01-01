from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
import torch
from PIL import Image

from infections import crossval
from infections.card import write_card
from infections.clinical import (apply_calibration, assign_levels, clinical_report, fit_calibration,
                                 predictive_values)
from infections.compare import compare, verdict
from infections.dataset import FOLDS, Exposure, prepare, transform
from infections.evaluate import case_table, per_class
from infections.fetch_african_infectious_derm import clean, duplicate_pairs, is_dark
from infections.gradcam import grad_cam
from infections.labels import read_differential
from infections.predict import answer
from infections.train import FROZEN, build, class_weights, focal_loss


@pytest.mark.parametrize("differential, expected", [
    ({"Tinea": 0.5, "Eczema": 0.5}, "dermatophytose"),
    ({"Eczema": 0.6, "Tinea": 0.4}, None),
    ({"Eczema": 1.0}, "non_infectieux"),
    ({"Leprosy": 1.0}, "autre_infection"),
    ({"Scabies": 1.0}, "gale"),
    ({}, None),
])
def test_read_differential(differential, expected):
    assert read_differential(differential) == expected


def test_dark_uses_either_scale():
    monk = pd.DataFrame({"us": [6, 5, np.nan], "india": [np.nan, 2, np.nan]})
    assert is_dark(pd.Series(["III", "II", "IV"]), monk).tolist() == [True, False, True]


def photo(path, seed, side=256):
    rng = np.random.default_rng(seed)
    coarse = Image.fromarray(rng.integers(0, 255, (16, 16, 3), dtype=np.uint8)).resize((side, side), 0)
    path.parent.mkdir(parents=True, exist_ok=True)
    coarse.save(path)


def test_clean_flags_and_links_duplicates(tmp_path):
    photo(tmp_path / "images/a.jpg", 1)
    photo(tmp_path / "images/b.jpg", 1, side=300)
    photo(tmp_path / "images/c.jpg", 2)
    Image.new("RGB", (256, 256), "brown").save(tmp_path / "images/flat.jpg")
    (tmp_path / "images/bad.jpg").write_bytes(b"pas une image")
    names = ["a", "b", "c", "flat", "bad"]
    result = clean(pd.DataFrame({"image_id": names, "case": names}), tmp_path).set_index("image_id")
    assert result["etat"].to_dict() == {"a": "ok", "b": "doublon", "c": "ok", "flat": "floue", "bad": "corrompue"}
    assert result.loc["a", "groupe"] == result.loc["b", "groupe"] != result.loc["c", "groupe"]


def test_duplicate_pairs_limit():
    assert duplicate_pairs(np.array([0, 0b111, 0xFFFFFFFF], dtype=np.uint64), limit=3) == [(0, 1)]


def manifest(tmp_path):
    rows = []
    for disease, fst, count in (("zona", "V", 20), ("gale", "V", 3), ("non_infectieux", "IV", 40),
                                ("zona", "I", 10), ("non_infectieux", "I", 30)):
        for i in range(count):
            case = f"{disease}{fst}{i}"
            rows += [{"image_id": f"{case}_{k}", "case": case, "groupe": case, "fst": fst, "maladie": disease,
                      "peau_foncee": fst != "I", "etat": "ok"} for k in range(2)]
    pd.DataFrame(rows).to_csv(tmp_path / "manifest.csv", index=False)


def test_split_never_mixes_patients(tmp_path):
    manifest(tmp_path)
    frame, classes = prepare(tmp_path, reinforce=True)
    assert classes == ["non_infectieux", "zona", "autre_infection"]
    assert (frame.groupby("case")["part"].nunique() == 1).all()
    assert set(frame.loc[~frame["peau_foncee"], "part"]) == {"train"}
    light = frame[~frame["peau_foncee"]]
    assert (light["cible"] == 0).sum() == (light["cible"] > 0).sum()
    assert frame.groupby("part")["cible"].nunique().tolist() == [3, 3, 3]
    strict, _ = prepare(tmp_path, reinforce=False)
    assert strict["peau_foncee"].all()
    test = [set(f.loc[f["part"] == "test", "image_id"]) for f in (strict, frame)]
    assert test[0] == test[1]


def test_exposure_never_changes_hue():
    image = torch.rand(3, 8, 8) * 0.9 + 0.05
    for _ in range(20):
        ratio = Exposure(0.15)(image) / image
        assert ratio.max() - ratio.min() < 1e-5


def test_transform_shapes():
    image = Image.new("RGB", (400, 250), "brown")
    assert transform(True)(image).shape == transform(False)(image).shape == (3, 224, 224)


def test_loss_and_weights():
    weights = class_weights(np.array([0] * 90 + [1] * 10), 2)
    assert weights[1] / weights[0] == pytest.approx(3.0, rel=1e-4)
    good = focal_loss(torch.tensor([[5.0, -5.0]]), torch.tensor([0]), weights)
    assert good < focal_loss(torch.tensor([[-5.0, 5.0]]), torch.tensor([0]), weights)


def test_measures_by_case():
    frame = pd.DataFrame({"case": ["a", "a", "b"], "cible": [1, 1, 0]})
    cases = case_table(frame, np.array([[0.4, 0.6], [0.8, 0.2], [0.9, 0.1]]))
    assert cases["prediction"].tolist() == [0, 0]
    table = per_class(cases, ["non", "oui"])
    assert table["sensibilite"].tolist() == [1.0, 0.0] and table["f1"].tolist() == [pytest.approx(2 / 3), 0.0]


def test_model_freezes_and_explains():
    model = build(3, None)
    assert all(p.requires_grad != n.startswith(FROZEN) for n, p in model.named_parameters())
    heat, probabilities = grad_cam(model.eval(), torch.randn(3, 224, 224))
    assert heat.shape == (224, 224) and 0 <= heat.min() and heat.max() <= 1
    assert probabilities.sum().item() == pytest.approx(1, abs=1e-5)


def test_folds_test_each_patient_once(tmp_path):
    manifest(tmp_path)
    tested = []
    for fold in range(FOLDS):
        frame, _ = prepare(tmp_path, reinforce=True, fold=fold)
        assert (frame.groupby("case")["part"].nunique() == 1).all()
        test = frame[frame["part"] == "test"]
        assert test["peau_foncee"].all()
        tested += test["case"].unique().tolist()
    assert len(tested) == len(set(tested)) == 63


def scored(rng, count, shift, target, fold):
    score = 1 / (1 + np.exp(-rng.normal(shift, 1, count)))
    return pd.DataFrame({"case": [f"{target}-{fold}-{i}" for i in range(count)], "p0": 1 - score, "p1": score,
                         "score_infection": score, "cible": target, "prediction": (score > 0.5).astype(int),
                         "fst": "V", "maladie": "zona", "decoupage": fold})


def two_parts(rng, fold, shift=1.2, count=40):
    return pd.concat([scored(rng, count, shift if t else -1, t, fold).assign(part=part, case=lambda d: part + d["case"])
                      for part in ("val", "test") for t in (0, 1)])


def test_clinical_report(tmp_path):
    rng = np.random.default_rng(0)
    cases = pd.concat([two_parts(rng, f) for f in range(FOLDS)], ignore_index=True)
    summary = clinical_report(cases, ["non_infectieux", "zona"], tmp_path)
    assert summary["patients"] == 400
    assert summary["mesures"]["sensibilite_bas"]["moyenne"] == pytest.approx(0.90, abs=0.05)
    assert summary["mesures"]["specificite_haut"]["moyenne"] == pytest.approx(0.90, abs=0.05)
    assert summary["niveaux"]["probable"]["trouvees"] < summary["niveaux"]["incertain"]["trouvees"]
    assert "ne pas utiliser pour un patient" in (tmp_path / "rapport_clinique.md").read_text(encoding="utf-8")


def test_calibration_corrects_overconfidence():
    rng = np.random.default_rng(1)
    truth = rng.uniform(0.05, 0.95, 4000)
    infected = rng.uniform(size=4000) < truth
    overconfident = 1 / (1 + (1 / truth - 1) ** 3)
    slope, intercept = fit_calibration(infected, overconfident)
    assert slope == pytest.approx(1 / 3, abs=0.03) and intercept == pytest.approx(0, abs=0.1)
    fixed = apply_calibration(overconfident, (slope, intercept))
    assert np.abs(fixed - truth).max() < 0.05


def test_thresholds_only_use_validation():
    rng = np.random.default_rng(2)
    cases = pd.concat([two_parts(rng, f) for f in range(2)], ignore_index=True)
    before = assign_levels(cases)
    cases.loc[cases["part"] == "test", "cible"] = 0
    after = assign_levels(cases)
    assert (before["niveau"] == after["niveau"]).all() and (before["probabilite"] == after["probabilite"]).all()


def test_compare_same_patients_only():
    rng = np.random.default_rng(3)
    good = assign_levels(pd.concat([two_parts(rng, f, shift=2) for f in range(2)], ignore_index=True))
    noise = good.assign(probabilite=rng.uniform(size=len(good)))
    table = compare(noise, good, draws=50).set_index("mesure")
    assert table.loc["auroc", "ecart_bas"] > 0
    assert verdict(table.reset_index()).startswith("Gain")
    assert verdict(compare(good, good, draws=5)).startswith("Pas de gain")
    with pytest.raises(ValueError):
        compare(noise, good.iloc[1:], draws=5)


def test_predictive_values():
    positive, negative = predictive_values(0.9, 0.8, 0.1)
    assert positive == pytest.approx(1 / 3) and negative == pytest.approx(0.72 / 0.73)


def test_crossval_resumes_and_refuses_other_settings(tmp_path, monkeypatch):
    data, out = tmp_path / "data", tmp_path / "out"
    data.mkdir()
    manifest(data)
    done = []

    def fake_fold(fold, args, device):
        done.append(fold)
        if fold == 3 and done.count(3) == 1:
            raise KeyboardInterrupt
        rng = np.random.default_rng(fold)
        cases = two_parts(rng, fold, count=9)
        return cases.assign(p2=0.0, meilleure_epoque=2)

    monkeypatch.setattr(crossval, "run_fold", fake_fold)
    monkeypatch.setattr(crossval, "check_fold", lambda cases, fold, args: None)  # testé à part
    command = ["crossval", "--data", str(data), "--weights", "x", "--out", str(out), "--no-final"]
    monkeypatch.setattr("sys.argv", command)
    with pytest.raises(KeyboardInterrupt):
        crossval.main()
    crossval.main()
    assert done == [0, 1, 2, 3, 3, 4]
    monkeypatch.setattr("sys.argv", [*command, "--epochs", "3"])
    with pytest.raises(SystemExit):
        crossval.main()


def test_resumed_fold_must_match_the_data(tmp_path):
    manifest(tmp_path)
    args = SimpleNamespace(data=tmp_path, reinforce=True, seed=0, proprietary=None)
    frame, _ = prepare(tmp_path, True, 0, None, 0)
    cases = frame[frame["part"] != "train"].drop_duplicates("case")[["case", "part", "cible"]]
    crossval.check_fold(cases, 0, args)
    with pytest.raises(SystemExit):
        crossval.check_fold(cases.iloc[1:], 0, args)
    with pytest.raises(SystemExit):
        crossval.check_fold(cases.assign(cible=1 - cases["cible"].clip(upper=1)), 0, args)


def test_card_goes_with_the_model(tmp_path):
    measure = {"moyenne": 0.73, "bas": 0.70, "haut": 0.76}
    names = ("auroc", "sensibilite_bas", "specificite_bas", "sensibilite_haut", "specificite_haut")
    summary = {"patients": 665, "infections": 193, "mesures": dict.fromkeys(names, measure)}
    write_card(summary, {"seuil_bas": 0.2, "seuil_haut": 0.4}, ["non_infectieux", "zona"], 2350, 1352, 3, tmp_path)
    card, credits = ((tmp_path / n).read_text(encoding="utf-8") for n in ("FICHE_MODELE.md", "LICENCES.md"))
    assert "Ne pas utiliser pour un patient" in card and "0.73 (0.70 à 0.76)" in card and "73 % (70 à 76)" in card
    assert "SCIN Data Use License" in credits and "Copyright (c) Meta Platforms" in credits


def test_answer_uses_both_thresholds():
    calibration = {"pente": 1.0, "ordonnee": 0.0, "seuil_bas": 0.2, "seuil_haut": 0.6}
    for infected, level in ((0.1, "peu_probable"), (0.4, "incertain"), (0.8, "probable")):
        photos = np.array([[1 - infected, infected, *[0.0] * 6]] * 2)
        assert answer(photos, calibration)["infection"] == level
