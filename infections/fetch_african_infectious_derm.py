"""Collecte, filtre et nettoie les photos d'infections cutanées sur peaux foncées.

Source des photos : SCIN (stockage public officiel de Google), dont la licence permet l'usage commercial.
Fitzpatrick17k est publié sous CC BY-NC-SA 3.0 et ses photos appartiennent à deux atlas : le script lit
seulement ses étiquettes, pour les compter. Aucune de ses photos n'entre dans le jeu destiné au produit.

    python -m infections.fetch_african_infectious_derm --data data/infections
"""
from __future__ import annotations

import argparse
import ast
import json
import logging
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image, UnidentifiedImageError
from scipy.fft import dctn
from scipy.ndimage import laplace

from glowscan_model.data import METADATA, _get, download, image_path, scin_manifest

from .labels import FAMILIES, FITZPATRICK17K_DISEASE, read_differential

log = logging.getLogger(__name__)
FITZPATRICK17K = "https://raw.githubusercontent.com/mattgroh/fitzpatrick17k/main/fitzpatrick17k.csv"
DARK = ("IV", "V", "VI")
MONK_DARK = 6
MIN_SIDE = 200      # pixels
MIN_SHARPNESS = 8.0  # variance du laplacien sur 256 pixels : n'écarte que les photos vraiment floues
MAX_HASH_DISTANCE = 6  # bits sur 64


def fetch_labels(root: Path) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    root.mkdir(parents=True, exist_ok=True)
    urls = {**{k: v for k, v in METADATA.items() if k.startswith("scin")}, "fitzpatrick17k.csv": FITZPATRICK17K}
    for name, url in urls.items():
        if not (root / name).exists():
            (root / name).write_bytes(_get(url))
    return tuple(pd.read_csv(root / name) for name in urls)


def is_dark(fst: pd.Series, monk: pd.DataFrame) -> pd.Series:
    """Phototype IV à VI, ou teinte Monk 6 et plus selon l'un des deux groupes d'annotateurs."""
    return fst.isin(DARK) | (monk >= MONK_DARK).any(axis=1)


def select(cases: pd.DataFrame, labels: pd.DataFrame) -> pd.DataFrame:
    """Une ligne par photo : tous les cas dont la maladie est lisible, avec l'indicateur « peau foncée »."""
    photos = scin_manifest(cases, labels)[["image_id", "source", "url", "license", "case", "fst"]]
    info = cases.merge(labels, on="case_id").set_index("case_id")
    keys = photos["case"].str.split(":").str[1].astype("int64")
    raw = info["weighted_skin_condition_label"].loc[keys]
    photos["maladie"] = [read_differential(ast.literal_eval(value)) for value in raw]
    monk = info[["monk_skin_tone_label_us", "monk_skin_tone_label_india"]].loc[keys].reset_index(drop=True)
    photos["monk"] = monk.max(axis=1)
    photos["peau_foncee"] = is_dark(photos["fst"], monk)
    photos["famille"] = photos["maladie"].map(FAMILIES)
    return photos[photos["maladie"].notna()].reset_index(drop=True)


def inspect(path: Path) -> tuple[str, float, int]:
    """État de la photo, netteté et empreinte visuelle (pHash 64 bits)."""
    try:
        with Image.open(path) as image:
            image.load()
            gray = image.convert("L")
    except (OSError, UnidentifiedImageError):
        return "corrompue", 0.0, 0
    if min(gray.size) < MIN_SIDE:
        return "trop_petite", 0.0, 0
    scale = 256 / min(gray.size)
    view = np.asarray(gray.resize([round(s * scale) for s in gray.size], Image.Resampling.LANCZOS), float)
    sharpness = float(laplace(view).var())
    small = np.asarray(gray.resize((32, 32), Image.Resampling.LANCZOS), float)
    block = dctn(small, norm="ortho")[:8, :8].ravel()
    bits = block > np.median(block[1:])
    return ("floue" if sharpness < MIN_SHARPNESS else "ok"), sharpness, int(np.packbits(bits).view(">u8")[0])


def duplicate_pairs(hashes: np.ndarray, limit: int = MAX_HASH_DISTANCE) -> list[tuple[int, int]]:
    hashes = hashes.astype(np.uint64)
    pairs = []
    for i in range(len(hashes) - 1):
        near = np.flatnonzero(np.bitwise_count(hashes[i + 1:] ^ hashes[i]) <= limit)
        pairs += [(i, i + 1 + int(j)) for j in near]
    return pairs


def clean(photos: pd.DataFrame, root: Path) -> pd.DataFrame:
    """Marque chaque photo écartée et relie les cas qui partagent une même photo."""
    with ThreadPoolExecutor(8) as pool:
        results = list(pool.map(inspect, (image_path(root, i) for i in photos["image_id"])))
    photos = photos.copy()
    photos["etat"], photos["nettete"], hashes = (list(column) for column in zip(*results))
    good = np.flatnonzero(photos["etat"] == "ok")
    parent = {case: case for case in photos["case"]}

    def root_of(case: str) -> str:
        while parent[case] != case:
            case = parent[case]
        return case

    state, case = photos["etat"].to_numpy(dtype=object), photos["case"].to_numpy()
    for a, b in duplicate_pairs(np.array(hashes, dtype=np.uint64)[good]):
        first, second = good[a], good[b]
        parent[root_of(case[second])] = root_of(case[first])
        state[second] = "doublon"
    photos["etat"] = state
    photos["groupe"] = [root_of(c) for c in case]  # sert au découpage : un groupe reste entier
    return photos


def fitzpatrick17k_counts(table: pd.DataFrame) -> pd.DataFrame:
    kept = table[(table["fitzpatrick_scale"] >= 4) & table["label"].isin(FITZPATRICK17K_DISEASE)]
    return (kept.assign(maladie=kept["label"].map(FITZPATRICK17K_DISEASE))
            .groupby(["maladie", "fitzpatrick_scale"]).size().unstack(fill_value=0).reset_index())


def report(photos: pd.DataFrame, fitzpatrick: pd.DataFrame, root: Path) -> str:
    dark = photos[photos["peau_foncee"]]
    kept = dark[dark["etat"] == "ok"]
    order = [*FAMILIES, "autre_infection", "non_infectieux"]
    phototype = kept["fst"].fillna("inconnu (Monk 6+)").where(kept["fst"].isin(DARK) | kept["fst"].isna(),
                                                               "I-III (Monk 6+)")
    table = pd.crosstab(kept["maladie"], phototype).reindex(order, fill_value=0)
    table["photos"] = table.sum(axis=1)
    table["cas"] = kept.groupby("maladie")["case"].nunique().reindex(order, fill_value=0)
    table.to_csv(root / "rapport_maladies.csv")
    states = dark["etat"].value_counts().to_dict()
    (root / "rapport.json").write_text(json.dumps({
        "photos_peau_foncee_avant_nettoyage": len(dark), "etats": states, "photos_gardees": len(kept),
        "cas_gardes": int(kept["case"].nunique())}, indent=2, ensure_ascii=False))
    return (f"Peaux foncées : {len(dark)} photos lues, états {states}\n\n{table.to_string()}\n\n"
            f"Fitzpatrick17k (non commercial, compté mais non utilisé) :\n{fitzpatrick.to_string(index=False)}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data", type=Path, default=Path("data/infections"))
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    cases, labels, fitzpatrick = fetch_labels(args.data)
    photos = select(cases, labels)
    failed = download(photos, args.data)
    if failed:
        log.warning("%d photos non téléchargées, comptées comme corrompues", len(failed))
    photos = clean(photos, args.data)
    photos.to_csv(args.data / "manifest.csv", index=False)
    print(report(photos, fitzpatrick17k_counts(fitzpatrick), args.data))


if __name__ == "__main__":
    main()
