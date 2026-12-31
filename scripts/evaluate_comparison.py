"""Evaluate both checkpoints on one ordered stream of held-out clips."""

import argparse
import json
from pathlib import Path
from typing import Any

import torch
from matplotlib import pyplot as plt
from sklearn.metrics import precision_recall_curve, roc_curve
from torch.utils.data import DataLoader

from src.data.dataset import VideoFaceDataset
from src.models.spatial_baseline import SpatialBaseline
from src.models.temporal_detector import TemporalDeepfakeDetector
from src.training.metrics import evaluate
from src.utils.config import Config
from src.utils.device import device

LABELS = {"baseline": "Spatial Baseline", "temporal": "Temporal Detector"}
KEYS = ("roc_auc", "pr_auc", "f1", "eer", "log_loss", "accuracy")


@torch.no_grad()
def compare(
    baseline_ckpt: Path, temporal_ckpt: Path, splits_csv: Path, output_dir: Path
) -> dict[str, Any]:
    dev = device()
    models: dict[str, torch.nn.Module] = {}
    thresholds: dict[str, float] = {}
    shapes = set()
    sizes = []
    for name, cls, path in [
        ("baseline", SpatialBaseline, baseline_ckpt),
        ("temporal", TemporalDeepfakeDetector, temporal_ckpt),
    ]:
        state = torch.load(path, map_location="cpu", weights_only=True)
        cfg = Config.model_validate(state["config"])
        cfg.model.pretrained = False
        model = cls(cfg.model)
        model.load_state_dict(state["model"])
        models[name] = model.eval().to(dev)
        thresholds[name] = float(state["threshold"])
        shapes.add((cfg.data.num_frames, 3, cfg.data.img_size, cfg.data.img_size))
        sizes.append(cfg.training.batch_size)
    if len(shapes) != 1:
        raise ValueError("Checkpoint input shapes differ")
    data = VideoFaceDataset(splits_csv, "test")
    y: list[float] = []
    ids: list[str] = []
    predictions: dict[str, list[float]] = {key: [] for key in LABELS}
    for batch in DataLoader(
        data, batch_size=min(4, *sizes), shuffle=False, drop_last=False
    ):
        x = batch["frames"].to(dev)
        if tuple(x.shape[1:]) not in shapes:
            raise ValueError("Test input dimensions do not match checkpoints")
        y.extend(batch["label"].tolist())
        ids.extend(batch["video_id"])
        for name, m in models.items():
            predictions[name].extend(m(x)["video_logit"].sigmoid().tolist())
    if len(ids) != len(set(ids)) or len(set(y)) != 2:
        raise ValueError("Need unique test videos with both labels")
    summary: dict[str, Any] = {"test_count": len(ids), "video_ids": ids}
    output_dir.mkdir(parents=True, exist_ok=True)
    fig, (roc, pr) = plt.subplots(1, 2, figsize=(11, 5), layout="constrained")
    roc.plot([0, 1], [0, 1], "--", color="gray", lw=1)
    pr.axhline(sum(y) / len(y), ls="--", color="gray", lw=1)
    table = [
        "| Model | ROC-AUC | PR-AUC | F1 | EER | Log-Loss | Accuracy |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for name, values in predictions.items():
        metrics = evaluate(y, values, thresholds[name])
        metrics["validation_threshold"] = metrics.pop("optimal_threshold")
        summary[name] = metrics
        label = LABELS[name]
        table.append(
            f"| {label} | " + " | ".join(f"{metrics[k]:.4f}" for k in KEYS) + " |"
        )
        f, t, _ = roc_curve(y, values)
        precision, recall, _ = precision_recall_curve(y, values)
        roc.plot(f, t, lw=2, label=f"{label} ({metrics['roc_auc']:.3f})")
        pr.plot(recall, precision, lw=2, label=f"{label} ({metrics['pr_auc']:.3f})")
    for ax, title, xlabel, ylabel in [
        (roc, "ROC", "False positive rate", "True positive rate"),
        (pr, "Precision–recall", "Recall", "Precision"),
    ]:
        ax.set(
            title=title,
            xlabel=xlabel,
            ylabel=ylabel,
            xlim=(-0.01, 1.01),
            ylim=(-0.01, 1.01),
        )
        ax.grid(alpha=0.2)
        ax.legend(loc="lower left", fontsize=9)
    fig.savefig(output_dir / "comparison_roc_pr.png", dpi=160)
    plt.close(fig)
    (output_dir / "comparison_summary.json").write_text(
        json.dumps(summary, indent=2, allow_nan=False)
    )
    print(chr(10).join(table))
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    for arg in ("baseline-ckpt", "temporal-ckpt", "splits-csv", "output-dir"):
        parser.add_argument("--" + arg, type=Path, required=True)
    compare(**vars(parser.parse_args()))
