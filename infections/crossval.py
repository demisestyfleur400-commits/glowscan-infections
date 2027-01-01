"""Mesure le ConvNeXt sur 5 découpages : chaque patient à peau foncée est testé une fois, par un modèle
qui ne l'a jamais vu. Puis entraîne le modèle final sur tous les patients.

    python -m infections.crossval --data data/infections --weights convnext_small_22k_1k_224.pth --out resultats/reference --reinforce

La version de référence apprend aussi sur des peaux I à III (`--reinforce`), mais n'est mesurée que sur peaux foncées.
Sans cette option, elle apprend sur les peaux IV à VI seulement ; `infections.compare` compare les deux. Les patients des articles médicaux ne sont jamais lus ici.

Chaque découpage terminé est enregistré dans `--out`. Relancer la même commande reprend au suivant.
"""
from __future__ import annotations

import json
import logging
import time

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

from .card import write_card
from .clinical import clinical_report, final_calibration
from .dataset import FOLDS, Photos, prepare
from .evaluate import case_table
from .train import arguments, build, export, fit, predict

log = logging.getLogger(__name__)
SETTINGS = ("reinforce", "epochs", "patience", "batch", "lr", "seed")


def check_settings(args) -> None:
    """Refuse de mélanger dans un même dossier des découpages entraînés avec des réglages différents."""
    current = {name: getattr(args, name) for name in SETTINGS} | {"proprietary": str(args.proprietary or "")}
    path = args.out / "reglages.json"
    if path.exists() and json.loads(path.read_text()) != current:
        raise SystemExit(f"{path} contient d'autres réglages : choisir un nouveau dossier --out")
    path.write_text(json.dumps(current, indent=2))


def run_fold(fold: int, args, device: torch.device) -> pd.DataFrame:
    torch.manual_seed(args.seed + fold)
    frame, classes = prepare(args.data, args.reinforce, args.seed, args.proprietary, fold)
    model, history = fit(build(len(classes), args.weights).to(device), frame, len(classes), args, device)
    best = min(history, key=lambda h: h["perte_validation"])["epoque"]
    tables = []
    for part in ("val", "test"):
        rows = frame[frame["part"] == part]
        logits = predict(model, DataLoader(Photos(rows, False), args.batch, num_workers=args.workers), device)
        cases = case_table(rows, logits.softmax(1).numpy())
        first = rows.drop_duplicates("case").set_index("case")
        tables.append(cases.assign(fst=cases["case"].map(first["fst"]), maladie=cases["case"].map(first["maladie"]),
                                   part=part, decoupage=fold, meilleure_epoque=best))
    return pd.concat(tables, ignore_index=True)


def check_fold(cases: pd.DataFrame, fold: int, args) -> None:
    """Un découpage repris doit contenir exactement les patients et les étiquettes des données actuelles."""
    frame, _ = prepare(args.data, args.reinforce, args.seed, args.proprietary, fold)
    for part in ("val", "test"):
        now = frame[frame["part"] == part].groupby("case")["cible"].first()
        if now.to_dict() != cases[cases["part"] == part].set_index("case")["cible"].to_dict():
            raise SystemExit(f"decoupage_{fold}.csv ne correspond plus aux données : choisir un nouveau dossier --out")


def final_model(cases: pd.DataFrame, summary: dict, args, device: torch.device) -> float:
    """Tous les patients servent à apprendre : ce modèle n'a plus de test à lui, sa qualité est celle des 5 mesures."""
    torch.manual_seed(args.seed)
    frame, classes = prepare(args.data, args.reinforce, args.seed, args.proprietary)
    epochs = int(np.median(cases.groupby("decoupage")["meilleure_epoque"].first()))
    model, _ = fit(build(len(classes), args.weights).to(device), frame.assign(part="train"), len(classes), args,
                   device, stop_at=epochs)
    calibration = final_calibration(cases)
    (args.out / "calibration.json").write_text(json.dumps(calibration, indent=2))
    dark = int(frame["peau_foncee"].fillna(False).astype(bool).sum())
    light = int((~frame["peau_foncee"].fillna(True).astype(bool)).sum())
    write_card(summary, calibration, classes, light, dark, epochs, args.out, bool(args.proprietary))
    return export(model, classes, args.out)


def main() -> None:
    parser = arguments(__doc__)
    parser.add_argument("--no-final", action="store_true", help="mesurer seulement")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", datefmt="%H:%M:%S")
    args.out.mkdir(parents=True, exist_ok=True)
    check_settings(args)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    parts = []
    for fold in range(FOLDS):
        path = args.out / f"decoupage_{fold}.csv"
        if not path.exists():
            start = time.monotonic()
            log.info("découpage %d sur %d (%s)", fold + 1, FOLDS, device)
            temporary = path.with_suffix(".partiel")
            run_fold(fold, args, device).to_csv(temporary, index=False)
            temporary.replace(path)  # un fichier coupé en plein milieu n'est jamais pris pour un résultat
            log.info("découpage %d terminé en %.0f min", fold + 1, (time.monotonic() - start) / 60)
        else:
            check_fold(pd.read_csv(path), fold, args)
            log.info("découpage %d déjà fait, repris", fold + 1)
        parts.append(pd.read_csv(path))
    cases = pd.concat(parts, ignore_index=True)
    if cases.loc[cases["part"] == "test", "case"].duplicated().any():
        raise ValueError("un patient a été testé deux fois")
    _, classes = prepare(args.data, args.reinforce, args.seed, args.proprietary)
    title = "apprentissage sur peaux I à VI" if args.reinforce else "apprentissage sur peaux IV à VI seulement"
    summary = clinical_report(cases, classes, args.out, title)
    if not args.no_final:
        summary["ecart_onnx"] = final_model(cases, summary, args, device)
        log.info("modèle final écrit dans %s", args.out)
    (args.out / "resume.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False))
    print((args.out / "rapport_clinique.md").read_text())


if __name__ == "__main__":
    main()
