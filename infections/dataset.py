"""Découpage par patient, classes et préparation des photos."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image
from torch.utils.data import Dataset
from torchvision.transforms import v2

from glowscan_model.data import image_path

from .labels import FAMILIES, NOT_INFECTIOUS, OTHER_INFECTION

MIN_CASES = 10  # sous ce nombre de cas sur peau foncée, la maladie rejoint « autre_infection »
SPLITS = {"train": 0.70, "val": 0.15, "test": 0.15}
FOLDS = 5  # trois parts pour apprendre, une pour valider, une pour tester
SIDE = 224
MEAN, STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)


def add_classes(photos: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    dark = photos[photos["peau_foncee"]]
    cases = dark.groupby("maladie")["case"].nunique()
    own = [d for d in FAMILIES if cases.get(d, 0) >= MIN_CASES]
    classes = [NOT_INFECTIOUS, *own, OTHER_INFECTION]
    photos = photos.assign(classe=photos["maladie"].where(photos["maladie"].isin(classes), OTHER_INFECTION))
    return photos, classes


def split(photos: pd.DataFrame, seed: int = 0) -> pd.Series:
    """70/15/15 par classe, en gardant entier chaque groupe (patient et photos en double)."""
    rng = np.random.default_rng(seed)
    group_class = photos.groupby("groupe")["classe"].first()
    assigned = {}
    for _, groups in group_class.groupby(group_class):
        names = rng.permutation(groups.index.to_numpy())
        held = max(1, round(len(names) * SPLITS["test"]))
        parts = ("test", held), ("val", held), ("train", len(names) - 2 * held)
        labels = np.concatenate([np.repeat(part, count) for part, count in parts])
        assigned.update(zip(names, labels))
    return photos["groupe"].map(assigned)


def split_fold(photos: pd.DataFrame, fold: int, seed: int = 0) -> pd.Series:
    """Validation croisée en FOLDS parts : sur l'ensemble, chaque patient est testé exactement une fois."""
    rng = np.random.default_rng(seed)
    group_class = photos.groupby("groupe")["classe"].first()
    numbers, start = {}, 0
    for _, groups in group_class.groupby(group_class):
        names = rng.permutation(groups.index.to_numpy())
        numbers.update(zip(names, (start + np.arange(len(names))) % FOLDS))
        start += len(names)  # les restes de division ne tombent pas tous dans la même part
    number = photos["groupe"].map(numbers)
    return pd.Series(np.select([number == fold, number == (fold + 1) % FOLDS], ["test", "val"], "train"), photos.index)


def prepare(root: Path, reinforce: bool, seed: int = 0, proprietary: Path | None = None,
            fold: int | None = None) -> tuple[pd.DataFrame, list[str]]:
    """Validation et test : peaux foncées seulement.

    `reinforce` ajoute les peaux I à III à l'apprentissage : les infections, et autant de photos non
    infectieuses, sinon le modèle apprendrait que « peau claire » veut dire infection.
    """
    photos = pd.read_csv(root / "manifest.csv")
    photos["chemin"] = [str(image_path(root, i)) for i in photos["image_id"]]
    photos, classes = add_classes(photos[photos["etat"] == "ok"].reset_index(drop=True))
    dark = photos[photos["peau_foncee"]].copy()
    dark["part"] = split(dark, seed) if fold is None else split_fold(dark, fold, seed)
    if reinforce:
        light = photos[~photos["peau_foncee"] & ~photos["groupe"].isin(dark["groupe"])]
        infected = light["classe"] != NOT_INFECTIOUS
        others = light[~infected]
        extra = pd.concat([light[infected], others.sample(min(infected.sum(), len(others)), random_state=seed)])
        dark = pd.concat([dark, extra.assign(part="train")], ignore_index=True)
    if proprietary:  # photos validées par les médecins : jamais dans la validation ni le test
        own = pd.read_csv(proprietary / "manifest.csv").assign(etat="ok")
        own["groupe"] = own["case"]
        own["chemin"] = [str(image_path(proprietary, i)) for i in own["image_id"]]
        own["classe"] = own["maladie"].where(own["maladie"].isin(classes), OTHER_INFECTION)
        dark = pd.concat([dark, own.assign(part="train")], ignore_index=True)
    parts = dark.groupby("groupe")["part"].nunique()
    if (parts > 1).any():
        raise ValueError("un même patient se trouve dans deux parties")
    dark["cible"] = dark["classe"].map(classes.index)
    return dark.reset_index(drop=True), classes


class Exposure(torch.nn.Module):
    """Même facteur sur les trois canaux : l'exposition change, la teinte jamais."""

    def __init__(self, amount: float = 0.15) -> None:
        super().__init__()
        self.amount = amount

    def forward(self, image: torch.Tensor) -> torch.Tensor:
        factor = 1 + (2 * torch.rand(1).item() - 1) * self.amount
        return image * min(factor, 1 / max(image.max().item(), 1e-6))  # sans écrêter un seul canal


class PadSquare(torch.nn.Module):
    """La photo entière est gardée : rien n'est coupé sur les bords."""

    def forward(self, image: Image.Image) -> Image.Image:
        side = max(image.size)
        canvas = Image.new("RGB", (side, side), tuple(round(255 * m) for m in MEAN))
        canvas.paste(image, ((side - image.width) // 2, (side - image.height) // 2))
        return canvas


def transform(train: bool) -> v2.Compose:
    final = [v2.Normalize(MEAN, STD)]
    base = [PadSquare(), v2.ToImage(), v2.ToDtype(torch.float32, scale=True)]
    if not train:
        return v2.Compose([*base, v2.Resize((SIDE, SIDE), antialias=True), *final])
    return v2.Compose([
        *base, v2.RandomResizedCrop(SIDE, scale=(0.7, 1.0), ratio=(0.9, 1.1), antialias=True),
        v2.RandomHorizontalFlip(), v2.RandomVerticalFlip(),
        v2.RandomRotation(30, interpolation=v2.InterpolationMode.BILINEAR, fill=list(MEAN)),
        Exposure(), *final])


class Photos(Dataset):
    def __init__(self, frame: pd.DataFrame, train: bool) -> None:
        self.paths = frame["chemin"].tolist()
        self.targets = frame["cible"].tolist()
        self.transform = transform(train)

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, int]:
        with Image.open(self.paths[index]) as image:
            return self.transform(image.convert("RGB")), self.targets[index]
