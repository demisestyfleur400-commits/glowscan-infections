"""Point de comparaison : DINOv2 gelé et régression logistique, mêmes classes, mêmes 5 découpages, même rapport.

    python -m infections.frozen --data data/infections --scin data --out resultats/temoin_dinov2

`--scin` est le dossier de `glowscan_model.embed`, qui contient manifest.csv et embeddings_detail.npy.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .clinical import clinical_report
from .dataset import FOLDS, prepare
from .evaluate import case_table

REGULARISATION = 1e3  # alpha = 1 / C


def vectors_for(frame: pd.DataFrame, scin: Path) -> np.ndarray:
    manifest = pd.read_csv(scin / "manifest.csv")
    known = manifest.loc[manifest["source"] == "SCIN", "image_id"].reset_index(drop=True)
    vectors = np.load(scin / "embeddings_detail.npy")
    if len(known) != len(vectors):
        raise ValueError("manifest.csv et embeddings_detail.npy ne correspondent pas")
    return vectors[pd.Index(known).get_indexer_for(frame["image_id"])]


def run(frame: pd.DataFrame, vectors: np.ndarray) -> dict[str, pd.DataFrame]:
    train = (frame["part"] == "train").to_numpy()
    head = make_pipeline(StandardScaler(), LogisticRegression(alpha=REGULARISATION, max_iter=3000))
    targets = frame["cible"].to_numpy()
    counts = np.bincount(targets[train])
    weights = np.sqrt(1 / counts)[targets[train]]
    head.fit(vectors[train], targets[train], logisticregression__sample_weight=weights / weights.mean())
    parts = {part: (frame["part"] == part).to_numpy() for part in ("val", "test")}
    return {part: case_table(frame[rows], head.predict_proba(vectors[rows])) for part, rows in parts.items()}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--scin", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--reinforce", action="store_true")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    tables = []
    for fold in range(FOLDS):
        frame, classes = prepare(args.data, args.reinforce, args.seed, fold=fold)
        for part, cases in run(frame, vectors_for(frame, args.scin)).items():
            fst = frame.drop_duplicates("case").set_index("case")["fst"]
            tables.append(cases.assign(part=part, decoupage=fold, fst=cases["case"].map(fst)))
    title = "témoin DINOv2" + (", avec peaux I à III" if args.reinforce else ", peaux IV à VI")
    summary = clinical_report(pd.concat(tables, ignore_index=True), classes, args.out, title)
    (args.out / "resume.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False))
    print((args.out / "rapport_clinique.md").read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()
