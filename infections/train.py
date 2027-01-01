"""Entraîne un ConvNeXt-Small sur les infections cutanées et le mesure sur des patients jamais vus.

    python -m infections.train --data data/infections --weights convnext_small_22k_1k_224.pth --out resultats/infections
"""
from __future__ import annotations

import argparse
import copy
import json
import logging
from pathlib import Path

import numpy as np
import pandas as pd
import timm
import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader

from .dataset import MEAN, SIDE, STD, Photos, prepare
from .evaluate import case_table, evaluate

log = logging.getLogger(__name__)
ARCHITECTURE = "convnext_small"
FROZEN = ("stem", "stages.0", "stages.1")  # couches génériques : trop peu de photos pour les réapprendre


def build(classes: int, weights: Path | None) -> torch.nn.Module:
    model = timm.create_model(ARCHITECTURE, num_classes=classes, drop_path_rate=0.2, drop_rate=0.3)
    if weights:
        state = torch.load(weights, map_location="cpu", weights_only=True)["model"]
        state = timm.models.convnext.checkpoint_filter_fn(state, model)
        state = {k: v for k, v in state.items() if not k.startswith("head.fc")}
        missing, unexpected = model.load_state_dict(state, strict=False)
        if unexpected or set(missing) != {"head.fc.weight", "head.fc.bias"}:
            raise ValueError(f"poids incompatibles : {missing} {unexpected}")
    for name, parameter in model.named_parameters():
        parameter.requires_grad = not name.startswith(FROZEN)
    return model


def class_weights(targets: np.ndarray, classes: int, power: float = 0.5) -> torch.Tensor:
    """Racine de l'inverse des effectifs : corrige le déséquilibre sans surexposer les classes minuscules."""
    counts = np.bincount(targets, minlength=classes).clip(1)
    weights = (counts.sum() / counts) ** power
    return torch.tensor(weights / np.average(weights, weights=counts), dtype=torch.float32)


def focal_loss(logits: torch.Tensor, targets: torch.Tensor, weights: torch.Tensor, gamma: float = 2.0) -> torch.Tensor:
    log_p = F.log_softmax(logits.float(), dim=1).gather(1, targets[:, None])[:, 0]
    return (weights[targets] * (1 - log_p.exp()) ** gamma * -log_p).mean()


def predict(model: torch.nn.Module, loader: DataLoader, device: torch.device) -> torch.Tensor:
    model.eval()
    with torch.inference_mode(), torch.autocast(device.type, dtype=amp_type(device)):
        return torch.cat([model(images.to(device)).float().cpu() for images, _ in loader])


def amp_type(device: torch.device) -> torch.dtype:
    return torch.float16 if device.type == "cuda" else torch.bfloat16


def fit(model: torch.nn.Module, frame: pd.DataFrame, classes: int, args: argparse.Namespace,
        device: torch.device, stop_at: int | None = None) -> tuple[torch.nn.Module, list[dict]]:
    """Garde l'époque où la perte de validation est la plus basse, ou s'arrête à `stop_at` sans validation."""
    train, val = (frame[frame["part"] == part] for part in ("train", "val"))
    loader = DataLoader(Photos(train, True), args.batch, shuffle=True, drop_last=True, num_workers=args.workers)
    held = DataLoader(Photos(val, False), args.batch, num_workers=args.workers)
    weights = class_weights(train["cible"].to_numpy(), classes).to(device)
    truth = torch.tensor(val["cible"].to_numpy())
    head = [p for n, p in model.named_parameters() if p.requires_grad and n.startswith("head")]
    body = [p for n, p in model.named_parameters() if p.requires_grad and not n.startswith("head")]
    rates = [args.lr, args.lr * 10]
    optimiser = torch.optim.AdamW([{"params": body, "lr": rates[0]}, {"params": head, "lr": rates[1]}], weight_decay=0.05)
    schedule = torch.optim.lr_scheduler.OneCycleLR(optimiser, rates, total_steps=args.epochs * len(loader), pct_start=0.15)
    scaler = torch.amp.GradScaler(device.type, enabled=device.type == "cuda")
    best, best_state, waited, history = float("inf"), None, 0, []
    for epoch in range(1, args.epochs + 1):
        model.train()
        total = 0.0
        for images, targets in loader:
            images, targets = images.to(device), targets.to(device)
            with torch.autocast(device.type, dtype=amp_type(device)):
                logits = model(images)
            loss = focal_loss(logits, targets, weights)
            optimiser.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(optimiser)
            torch.nn.utils.clip_grad_norm_(body + head, 1.0)
            scaler.step(optimiser)
            scaler.update()
            schedule.step()
            total += loss.item()
        if stop_at:
            history.append({"epoque": epoch, "perte_apprentissage": total / len(loader)})
            log.info("%s", history[-1])
            if epoch == stop_at:
                return model, history
            continue
        logits = predict(model, held, device)
        val_loss = focal_loss(logits, truth, weights.cpu()).item()
        cases = case_table(val, logits.softmax(1).numpy())
        recall = cases.assign(ok=cases["cible"] == cases["prediction"]).groupby("cible")["ok"].mean().mean()
        history.append({"epoque": epoch, "perte_apprentissage": total / len(loader), "perte_validation": val_loss,
                        "rappel_moyen_validation": float(recall)})
        log.info("%s", history[-1])
        if val_loss < best:
            best, best_state, waited = val_loss, copy.deepcopy(model.state_dict()), 0
        else:
            waited += 1
            if waited >= args.patience:
                log.info("arrêt anticipé à l'époque %d", epoch)
                break
    model.load_state_dict(best_state)
    return model, history


def export(model: torch.nn.Module, classes: list[str], out: Path) -> float:
    """Écrit .pth et .onnx, puis renvoie l'écart maximal entre les deux."""
    import onnxruntime

    model = model.cpu().eval()
    torch.save({"model": model.state_dict(), "classes": classes, "architecture": ARCHITECTURE, "side": SIDE,
                "mean": MEAN, "std": STD}, out / "modele_infections.pth")
    sample = torch.randn(2, 3, SIDE, SIDE)
    path = out / "modele_infections.onnx"
    torch.onnx.export(model, (sample,), path, input_names=["photo"], output_names=["scores"], dynamo=True,
                      dynamic_shapes=({0: torch.export.Dim("lot", min=1, max=64)},), external_data=False)
    with torch.inference_mode():
        expected = model(sample).numpy()
    found = onnxruntime.InferenceSession(path).run(None, {"photo": sample.numpy()})[0]
    return float(np.abs(expected - found).max())


def arguments(description: str) -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=description, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--reinforce", action="store_true", help="ajoute les peaux I à III à l'apprentissage seulement")
    parser.add_argument("--proprietary", type=Path, help="dossier de photos privées : manifest.csv et images/")
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--patience", type=int, default=4)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--seed", type=int, default=0)
    return parser


def main() -> None:
    args = arguments(__doc__).parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", datefmt="%H:%M:%S")
    args.out.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    frame, classes = prepare(args.data, args.reinforce, proprietary=args.proprietary)
    frame.to_csv(args.out / "decoupage.csv", index=False)
    log.info("%s, %s", device, frame["part"].value_counts().to_dict())
    model, history = fit(build(len(classes), args.weights).to(device), frame, len(classes), args, device)
    pd.DataFrame(history).to_csv(args.out / "historique.csv", index=False)
    results = {}
    for part in ("val", "test"):
        rows = frame[frame["part"] == part]
        logits = predict(model, DataLoader(Photos(rows, False), args.batch, num_workers=args.workers), device)
        cases = case_table(rows, logits.softmax(1).numpy())
        cases.to_csv(args.out / f"cas_{part}.csv", index=False)
        results[part] = cases
    summary = evaluate(results["val"], results["test"], classes, args.out)
    summary["ecart_onnx"] = export(model, classes, args.out)
    (args.out / "resume.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False))
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
