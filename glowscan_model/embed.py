"""Vecteurs d'images avec DINOv2 ViT-B/14 gelé (Apache 2.0), et regroupement des quasi-doublons."""
from __future__ import annotations

import argparse
import logging
from pathlib import Path

import numpy as np
import pandas as pd
import timm
import torch
from PIL import Image
from timm.models.vision_transformer import checkpoint_filter_fn
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms as T

from .data import image_path

log = logging.getLogger(__name__)
ARCHITECTURE = "vit_base_patch14_reg4_dinov2"
WEIGHTS_URL = "https://dl.fbaipublicfiles.com/dinov2/dinov2_vitb14/dinov2_vitb14_reg4_pretrain.pth"
IMAGE_SIZE = 224  # petit côté ; le grand côté suit les proportions de la photo
PATCH = 14
PREPROCESSING = "photo-entiere-224"  # enregistré avec la tête, vérifié à la prédiction
DETAIL_SIZE = 448  # pour les infections, dont les signes sont plus fins
MAX_RATIO = 6  # au-delà, la photo est tassée pour borner la mémoire, jamais coupée

_NORMALIZE = T.Compose([
    T.ToTensor(),
    T.Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225)),
])


def target_size(width: int, height: int, side: int = IMAGE_SIZE) -> tuple[int, int]:
    """Taille (largeur, hauteur) en multiples de 14, sans recadrage."""
    ratio = min(max(width, height) / min(width, height), MAX_RATIO)
    long_side = round(side * ratio / PATCH) * PATCH
    return (long_side, side) if width >= height else (side, long_side)


def to_tensor(image: Image.Image, side: int = IMAGE_SIZE) -> torch.Tensor:
    """Photo entière : aucun bord n'est coupé."""
    image = image.convert("RGB")
    return _NORMALIZE(image.resize(target_size(*image.size, side), Image.Resampling.BICUBIC))


def load_backbone(weights: Path, side: int = IMAGE_SIZE) -> torch.nn.Module:
    model = timm.create_model(ARCHITECTURE, pretrained=False, num_classes=0, img_size=side,
                              dynamic_img_size=True)
    state = torch.load(weights, map_location="cpu", weights_only=True)
    model.load_state_dict(checkpoint_filter_fn(state, model), strict=True)
    return model.eval()


class _Images(Dataset):
    def __init__(self, paths: list[Path], side: int) -> None:
        self.paths = paths
        self.side = side

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, index: int) -> torch.Tensor:
        with Image.open(self.paths[index]) as image:
            return to_tensor(image, self.side)


@torch.inference_mode()
def features(model: torch.nn.Module, batch: torch.Tensor) -> torch.Tensor:
    """Jeton de classe concaténé à la moyenne des jetons d'image (1 536 valeurs)."""
    with torch.autocast(batch.device.type, torch.bfloat16):
        tokens = model.forward_features(batch)
    tokens = tokens.float()
    return torch.cat([tokens[:, 0], tokens[:, model.num_prefix_tokens:].mean(1)], dim=1)


def batches_by_size(paths: list[Path], batch_size: int, side: int = IMAGE_SIZE) -> list[list[int]]:
    """Lots d'indices dont les photos ont la même taille cible."""
    groups: dict[tuple[int, int], list[int]] = {}
    for index, path in enumerate(paths):
        with Image.open(path) as image:
            groups.setdefault(target_size(*image.size, side), []).append(index)
    return [g[i:i + batch_size] for g in groups.values() for i in range(0, len(g), batch_size)]


def embed(paths: list[Path], weights: Path, batch_size: int = 32, side: int = IMAGE_SIZE) -> np.ndarray:
    model = load_backbone(weights, side)
    batches = batches_by_size(paths, batch_size, side)
    loader = DataLoader(_Images(paths, side), batch_sampler=batches, num_workers=1)
    vectors = np.empty((len(paths), 2 * model.num_features), dtype=np.float32)
    done = 0
    for i, (indices, batch) in enumerate(zip(batches, loader)):
        vectors[indices] = features(model, batch).numpy()
        done += len(indices)
        if i % 20 == 0:
            log.info("%d / %d images", done, len(paths))
    return vectors


def merge_duplicates(vectors: np.ndarray, groups: pd.Series, threshold: float = 0.97) -> pd.Series:
    """Fusionne les groupes (patients) dont deux images sont presque identiques."""
    unit = vectors / np.linalg.norm(vectors, axis=1, keepdims=True)
    codes, names = pd.factorize(groups)
    parent = np.arange(len(names))

    def root(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for start in range(0, len(unit), 1024):
        rows, cols = np.nonzero(unit[start:start + 1024] @ unit.T >= threshold)
        for a, b in zip(codes[rows + start], codes[cols]):
            ra, rb = root(a), root(b)
            if ra != rb:
                parent[max(ra, rb)] = min(ra, rb)
    return pd.Series([names[root(c)] for c in codes], index=groups.index)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--weights", type=Path, required=True)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO)
    manifest = pd.read_csv(args.data / "manifest.csv")
    vectors = embed([image_path(args.data, i) for i in manifest["image_id"]], args.weights)
    np.save(args.data / "embeddings.npy", vectors)
    detail = manifest[manifest["source"] == "SCIN"]
    np.save(args.data / "embeddings_detail.npy", embed(
        [image_path(args.data, i) for i in detail["image_id"]], args.weights, 16, DETAIL_SIZE))


if __name__ == "__main__":
    main()
