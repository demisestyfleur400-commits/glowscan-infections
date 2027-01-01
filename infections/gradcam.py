"""Cartes Grad-CAM : où le modèle regarde-t-il pour donner sa réponse ?

    python -m infections.gradcam --run resultats/infections
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image, ImageDraw
from torch.nn import functional as F

from .dataset import MEAN, SIDE, STD, transform
from .train import build


def load(path: Path) -> tuple[torch.nn.Module, list[str]]:
    bundle = torch.load(path, map_location="cpu", weights_only=True)
    model = build(len(bundle["classes"]), None)
    model.load_state_dict(bundle["model"])
    return model.eval(), bundle["classes"]


def grad_cam(model: torch.nn.Module, image: torch.Tensor, target: int | None = None) -> tuple[np.ndarray, torch.Tensor]:
    """Carte entre 0 et 1 (SIDE x SIDE) et probabilités. Sans cible, explique la classe prédite."""
    features = model.forward_features(image[None])
    features.retain_grad()
    logits = model.forward_head(features)
    target = int(logits.argmax()) if target is None else target
    model.zero_grad(set_to_none=True)
    logits[0, target].backward()
    weights = features.grad.mean((2, 3), keepdim=True)
    heat = F.relu((weights * features).sum(1, keepdim=True)).detach()
    heat = F.interpolate(heat, (SIDE, SIDE), mode="bilinear", align_corners=False)[0, 0].numpy()
    return heat / max(float(heat.max()), 1e-9), logits.detach().softmax(1)[0]


def overlay(image: torch.Tensor, heat: np.ndarray) -> tuple[Image.Image, Image.Image]:
    rgb = (image.permute(1, 2, 0).numpy() * STD + np.array(MEAN)).clip(0, 1)
    colour = np.stack([np.ones_like(heat), 1 - 0.7 * heat, np.zeros_like(heat)], axis=2)
    alpha = 0.6 * heat[..., None]
    return tuple(Image.fromarray((255 * x).astype(np.uint8)) for x in (rgb, rgb * (1 - alpha) + colour * alpha))


def sheet(model: torch.nn.Module, classes: list[str], rows: pd.DataFrame) -> Image.Image:
    """Planche : photo, puis la même avec sa carte de chaleur, la vraie classe et la classe prédite."""
    columns, height = 4, SIDE + 34
    canvas = Image.new("RGB", (columns * (2 * SIDE + 8), -(-len(rows) // columns) * height), "white")
    draw, prepare = ImageDraw.Draw(canvas), transform(False)
    for i, row in enumerate(rows.itertuples()):
        with Image.open(row.chemin) as photo:
            tensor = prepare(photo.convert("RGB"))
        heat, probabilities = grad_cam(model, tensor)
        x, y = i % columns * (2 * SIDE + 8), i // columns * height
        for k, view in enumerate(overlay(tensor, heat)):
            canvas.paste(view, (x + k * SIDE, y + 32))
        best = int(probabilities.argmax())
        draw.text((x + 4, y + 2), f"avis dermatologues : {row.classe}", fill="black")
        draw.text((x + 4, y + 16), f"modele : {classes[best]} ({probabilities[best]:.0%})",
                  fill="green" if best == row.cible else "red")
    return canvas


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run", type=Path, required=True, help="dossier produit par infections.train")
    parser.add_argument("--per-class", type=int, default=2)
    parser.add_argument("--skip", nargs="*", default=[], help="photos à ne pas montrer (visage, zone intime)")
    args = parser.parse_args()
    model, classes = load(args.run / "modele_infections.pth")
    frame = pd.read_csv(args.run / "decoupage.csv")
    test = frame[(frame["part"] == "test") & ~frame["image_id"].isin(args.skip)].drop_duplicates("case")
    chosen = test.groupby("classe", sort=False).head(args.per_class).sort_values("cible")
    sheet(model, classes, chosen).save(args.run / "gradcam.jpg", quality=88)
    print(f"{len(chosen)} cartes : {args.run / 'gradcam.jpg'}")


if __name__ == "__main__":
    main()
