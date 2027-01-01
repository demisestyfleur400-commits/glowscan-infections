"""Construction du manifeste et téléchargement des images à licence commerciale.

Aucune donnée non commerciale n'entre ici : la licence est contrôlée image par image.
Les images sont réencodées sans métadonnées (EXIF, GPS, commentaires).
"""
from __future__ import annotations

import argparse
import ast
import io
import logging
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image, ImageOps

from .taxonomy import isic_labels, scin_labels

log = logging.getLogger(__name__)

ISIC = "https://isic-archive.s3.amazonaws.com"
SCIN = "https://storage.googleapis.com/dx-scin-public-data"
METADATA = {
    "ISIC_metadata.parquet": f"{ISIC}/snapshots/ISIC_metadata.parquet",
    "scin_cases.csv": f"{SCIN}/dataset/scin_cases.csv",
    "scin_labels.csv": f"{SCIN}/dataset/scin_labels.csv",
}
COMMERCIAL_LICENSES = frozenset({"CC-0", "CC-BY", "SCIN"})
FST = ("I", "II", "III", "IV", "V", "VI")
SIDE = 448  # petit côté conservé : assez pour une entrée de 224 à 448 pixels

COLUMNS = ["image_id", "source", "url", "license", "attribution", "patient", "case",
           "fst", "grave", "family", "confirmed"]


def _get(url: str, attempts: int = 4) -> bytes:
    for attempt in range(attempts):
        try:
            with urllib.request.urlopen(url, timeout=60) as response:
                return response.read()
        except OSError:
            if attempt == attempts - 1:
                raise
            time.sleep(2 ** attempt)
    raise AssertionError("inatteignable")


def fetch_metadata(root: Path) -> None:
    root.mkdir(parents=True, exist_ok=True)
    for name, url in METADATA.items():
        target = root / name
        if not target.exists():
            target.write_bytes(_get(url))


def _none(value: object) -> str | None:
    return None if value is None or pd.isna(value) else str(value)


def isic_manifest(meta: pd.DataFrame) -> pd.DataFrame:
    """Photos cliniques ISIC (pas de dermoscopie), sous CC-0 ou CC-BY seulement."""
    keep = (meta["copyright_license"].isin(["CC-0", "CC-BY"])
            & meta["image_type"].astype(str).str.startswith("clinical"))
    short = {"Federal University of Espírito Santo (UFES)": "PAD-UFES-20",
             "Hospital Italiano de Buenos Aires": "HIBA",
             "Memorial Sloan Kettering Cancer Center": "MSKCC"}
    rows = []
    for r in meta[keep].itertuples(index=False):
        grave, family = isic_labels(_none(r.diagnosis_1), _none(r.diagnosis_3))
        source = short.get(str(r.attribution), "ISIC-anonyme")
        patient = _none(r.patient_id)
        lesion = _none(r.lesion_id)
        rows.append((
            r.isic_id, source, f"{ISIC}/images/{r.isic_id}.jpg", str(r.copyright_license),
            str(r.attribution), f"isic:{patient}" if patient else None,
            f"isic:{lesion or r.isic_id}", _none(r.fitzpatrick_skin_type), grave, family,
            _none(r.diagnosis_confirm_type) == "histopathology"))
    return pd.DataFrame(rows, columns=COLUMNS)


def _scin_fst(row: pd.Series, self_reported: object) -> str | None:
    """Médiane basse des avis de dermatologues, sinon phototype déclaré."""
    votes = [row[f"dermatologist_fitzpatrick_skin_type_label_{i}"] for i in (1, 2, 3)]
    numbers = sorted(int(v[-1]) for v in votes if isinstance(v, str) and v[-1:].isdigit())
    if numbers:
        return FST[numbers[(len(numbers) - 1) // 2] - 1]
    if isinstance(self_reported, str) and self_reported[-1:].isdigit():
        return FST[int(self_reported[-1]) - 1]
    return None


def scin_manifest(cases: pd.DataFrame, labels: pd.DataFrame) -> pd.DataFrame:
    merged = cases.merge(labels, on="case_id", validate="one_to_one")
    rows = []
    for _, r in merged.iterrows():
        raw = r["weighted_skin_condition_label"]
        differential = ast.literal_eval(raw) if isinstance(raw, str) else {}
        if not differential:
            continue
        grave, family = scin_labels(differential)
        fst = _scin_fst(r, r["fitzpatrick_skin_type"])
        for i in (1, 2, 3):
            path = r[f"image_{i}_path"]
            if isinstance(path, str):
                case = f"scin:{r['case_id']}"
                rows.append((f"SCIN_{Path(path).stem}", "SCIN", f"{SCIN}/{path}", "SCIN",
                             "Google SCIN", case, case, fst, grave, family, False))
    return pd.DataFrame(rows, columns=COLUMNS)


def build_manifest(root: Path) -> pd.DataFrame:
    fetch_metadata(root)
    manifest = pd.concat([
        isic_manifest(pd.read_parquet(root / "ISIC_metadata.parquet")),
        scin_manifest(pd.read_csv(root / "scin_cases.csv"), pd.read_csv(root / "scin_labels.csv")),
    ], ignore_index=True)
    forbidden = set(manifest["license"]) - COMMERCIAL_LICENSES
    if forbidden:
        raise ValueError(f"Licence non commerciale dans le manifeste : {forbidden}")
    return manifest.drop_duplicates("image_id", ignore_index=True)


def clean_image(data: bytes, side: int = SIDE) -> Image.Image:
    """Oriente, convertit en RVB, réduit, et abandonne toutes les métadonnées."""
    with Image.open(io.BytesIO(data)) as raw:
        image = ImageOps.exif_transpose(raw).convert("RGB")
    scale = side / min(image.size)
    if scale < 1:
        image = image.resize([max(side, round(s * scale)) for s in image.size], Image.Resampling.LANCZOS)
    return Image.fromarray(np.asarray(image))


def image_path(root: Path, image_id: str) -> Path:
    return root / "images" / f"{image_id}.jpg"


def download(manifest: pd.DataFrame, root: Path, workers: int = 16) -> list[str]:
    """Télécharge les images absentes. Renvoie les identifiants en échec."""
    (root / "images").mkdir(parents=True, exist_ok=True)

    def one(item: tuple[str, str]) -> str | None:
        image_id, url = item
        target = image_path(root, image_id)
        if target.exists():
            return None
        try:
            image = clean_image(_get(url))
        except (OSError, ValueError) as error:
            log.warning("%s : %s", image_id, error)
            return image_id
        partial = target.with_suffix(".part")
        image.save(partial, "JPEG", quality=92)
        partial.rename(target)
        return None

    with ThreadPoolExecutor(workers) as pool:
        results = list(pool.map(one, zip(manifest["image_id"], manifest["url"])))
    return [r for r in results if r]



def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO)
    manifest = build_manifest(args.data)
    failed = download(manifest, args.data)
    manifest = manifest[~manifest["image_id"].isin(failed)]
    manifest.to_csv(args.data / "manifest.csv", index=False)
    log.info("%d images prêtes, %d en échec", len(manifest), len(failed))


if __name__ == "__main__":
    main()
