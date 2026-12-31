"""Binary metrics and validation diagnostics."""

from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import numpy as np
from matplotlib import pyplot as plt
from sklearn import metrics as m


def evaluate(
    y: list[float],
    p: list[float],
    threshold: float | None = None,
    folder: Path | None = None,
) -> dict[str, Any]:
    if len(set(y)) != 2:
        raise ValueError("Both classes required")
    f, t, cut = m.roc_curve(y, p, drop_intermediate=False)
    precision, recall, _ = m.precision_recall_curve(y, p)
    j = int(np.argmax((t - f)[1:])) + 1
    choice = float(cut[j]) if threshold is None else threshold
    pred = np.asarray(p) >= choice
    delta = f + t - 1
    i = int(np.searchsorted(delta, 0))
    eer = float(np.interp(0, delta[i - 1 : i + 1], f[i - 1 : i + 1]))
    if folder:
        folder.mkdir(parents=True, exist_ok=True)
        for name, x, z, xlabel, ylabel in [
            ("roc", f, t, "False positive rate", "True positive rate"),
            ("pr", recall, precision, "Recall", "Precision"),
        ]:
            fig, ax = plt.subplots()
            ax.plot(x, z)
            ax.set(xlabel=xlabel, ylabel=ylabel, xlim=(0, 1), ylim=(0, 1.02))
            fig.savefig(folder / f"{name}_curve.png")
            plt.close(fig)
    return dict(
        roc_auc=float(m.roc_auc_score(y, p)),
        pr_auc=float(m.auc(recall, precision)),
        log_loss=float(m.log_loss(y, p)),
        f1=float(m.f1_score(y, pred)),
        accuracy=float(m.accuracy_score(y, pred)),
        eer=eer,
        optimal_threshold=choice,
        confusion_matrix=m.confusion_matrix(y, pred).tolist(),
    )


def curves(history: list[dict[str, Any]], folder: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    for ax, keys in zip(axes, [["train_loss", "val_loss"], ["roc_auc", "pr_auc"]]):
        for key in keys:
            ax.plot([r["epoch"] for r in history], [r[key] for r in history], label=key)
        ax.set_xlabel("Epoch")
        ax.legend()
    fig.tight_layout()
    fig.savefig(folder / "training_curves.png")
    plt.close(fig)
