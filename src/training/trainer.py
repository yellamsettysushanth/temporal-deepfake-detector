"""Train against video targets and evaluate the best checkpoint once on test."""

import argparse
import csv
import json
import logging
from pathlib import Path
from typing import Any

import torch
from torch.utils.data import DataLoader

from src.data.dataset import FrameBaselineDataset, VideoFaceDataset
from src.models.spatial_baseline import SpatialBaseline
from src.models.temporal_detector import TemporalDeepfakeDetector
from src.utils.config import Config, load_config
from src.utils.device import amp, device, grad_scaler
from src.utils.seed import seed_all

from .losses import loss
from .metrics import curves, evaluate


def restore(path: Path, dev: torch.device) -> tuple[TemporalDeepfakeDetector, Config]:
    state = torch.load(path, map_location="cpu", weights_only=True)
    cfg = Config.model_validate(state["config"])
    cfg.model.pretrained = False
    model = TemporalDeepfakeDetector(cfg.model)
    model.load_state_dict(state["model"])
    return model.to(dev).eval(), cfg


def train(cfg: Config, path: Path, out: Path, kind: str) -> Path:
    seed_all(cfg.seed)
    dev = device()
    c = cfg.training
    folder = out / kind
    folder.mkdir(parents=True, exist_ok=True)
    best_path = out / "checkpoints" / f"best_{kind}.pt"
    best_path.parent.mkdir(exist_ok=True)
    dataset = FrameBaselineDataset if kind == "baseline" else VideoFaceDataset
    partitions = {s: dataset(path, s) for s in ("train", "val", "test")}
    loaders = {
        s: DataLoader(
            partitions[s],
            drop_last=(s == "train" and len(partitions[s]) > c.batch_size),
            batch_size=c.batch_size,
            shuffle=s == "train",
            num_workers=cfg.data.num_workers,
            generator=torch.Generator().manual_seed(cfg.seed),
            pin_memory=dev.type == "cuda",
        )
        for s in ("train", "val", "test")
    }
    rows = loaders["train"].dataset.rows
    positives = sum(int(r["label"]) for r in rows)
    if positives in (0, len(rows)):
        raise ValueError("Both training classes required")
    weight = torch.tensor((len(rows) - positives) / positives, device=dev)
    model = (
        SpatialBaseline(cfg.model)
        if kind == "baseline"
        else TemporalDeepfakeDetector(cfg.model)
    ).to(dev)
    encoder = set(model.backbone.parameters())
    if isinstance(model, SpatialBaseline):
        encoder.difference_update(model.backbone.get_classifier().parameters())
    opt = torch.optim.AdamW(
        [
            dict(
                params=[p for p in model.parameters() if p in encoder], lr=c.backbone_lr
            ),
            dict(
                params=[p for p in model.parameters() if p not in encoder], lr=c.head_lr
            ),
        ],
        weight_decay=c.weight_decay,
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(opt, c.epochs)
    scaler = grad_scaler(dev)

    def run(split: str) -> tuple[float, list[float], list[float]]:
        training = split == "train"
        model.train(training)
        if training:
            if epoch <= cfg.model.freeze_backbone_epochs:
                model.freeze_backbone()
            else:
                model.unfreeze_backbone()
        total = 0.0
        truth: list[float] = []
        probs: list[float] = []
        for batch in loaders[split]:
            x, y = batch["frames"].to(dev), batch["label"].to(dev)
            if x.shape[1:] != (
                cfg.data.num_frames,
                3,
                cfg.data.img_size,
                cfg.data.img_size,
            ):
                raise ValueError("Re-extract with matching config")
            if training:
                opt.zero_grad(set_to_none=True)
            with torch.set_grad_enabled(training), amp(dev):
                outputs = model(x)
                value = loss(outputs, y, weight, c)
            if training:
                scaler.scale(value).backward()
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(model.parameters(), c.grad_clip_norm)
                scaler.step(opt)
                scaler.update()
            total += value.item() * len(y)
            truth.extend(y.tolist())
            probs.extend(outputs["video_logit"].detach().float().sigmoid().tolist())
        return total / len(truth), truth, probs

    history: list[dict[str, Any]] = []
    best = -1.0
    stale = 0
    for epoch in range(1, c.epochs + 1):
        train_loss, _, _ = run("train")
        val_loss, y, p = run("val")
        scores = evaluate(y, p)
        history.append(
            dict(epoch=epoch, train_loss=train_loss, val_loss=val_loss, **scores)
        )
        logging.info("model=%s epoch=%d validation=%s", kind, epoch, json.dumps(scores))
        scheduler.step()
        if scores["roc_auc"] > best:
            best = scores["roc_auc"]
            stale = 0
            tmp = best_path.with_suffix(".tmp")
            torch.save(
                dict(
                    model=model.state_dict(),
                    config=cfg.model_dump(),
                    epoch=epoch,
                    threshold=scores["optimal_threshold"],
                ),
                tmp,
            )
            tmp.replace(best_path)
            evaluate(y, p, folder=folder)
        else:
            stale += 1
        (folder / "history.json").write_text(json.dumps(history, indent=2))
        with (folder / "history.csv").open("w", newline="") as file:
            writer = csv.DictWriter(file, fieldnames=list(history[0]))
            writer.writeheader()
            writer.writerows(history)
        if stale >= c.early_stopping_patience:
            break
    curves(history, folder)
    state = torch.load(best_path, map_location="cpu", weights_only=True)
    model.load_state_dict(state["model"])
    _, y, p = run("test")
    test = evaluate(y, p, state["threshold"])
    test["validation_threshold"] = test.pop("optimal_threshold")
    (folder / "test.json").write_text(json.dumps(test, indent=2))
    return best_path


def main(kind: str) -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/config.yaml")
    parser.add_argument(
        "--splits", type=Path, default=Path("data/processed/splits.csv")
    )
    parser.add_argument("--out", type=Path, default=Path("artifacts"))
    args = parser.parse_args()
    train(load_config(args.config), args.splits, args.out, kind)
