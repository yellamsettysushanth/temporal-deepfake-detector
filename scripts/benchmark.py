"""Report warmed, batch-one CPU latency for matching artifacts."""

import argparse
import time
from collections.abc import Callable
from pathlib import Path

import numpy as np
import torch

from src.inference.export_onnx import NAMES, session
from src.models.spatial_baseline import SpatialBaseline
from src.training.trainer import restore
from src.utils.seed import seed_all


def measure(label: str, path: Path, call: Callable[[], object], runs: int) -> None:
    for _ in range(5):
        call()
    times = []
    for _ in range(runs):
        start = time.perf_counter_ns()
        call()
        times.append((time.perf_counter_ns() - start) / 1e6)
    values = [
        path.stat().st_size / 1e6,
        np.mean(times),
        *np.percentile(times, [50, 95, 99]),
    ]
    print(f"| {label} | " + " | ".join(f"{v:.2f}" for v in values) + " |")


@torch.no_grad()
def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=Path("artifacts"))
    parser.add_argument("--runs", type=int, default=100)
    args = parser.parse_args()
    if args.runs < 1:
        parser.error("Positive run count required")
    torch.set_num_threads(min(4, torch.get_num_threads()))
    pt = args.root / "checkpoints/best_temporal.pt"
    graph = args.root / "onnx/temporal_detector.onnx"
    model, c = restore(pt, torch.device("cpu"))
    seed_all(c.seed)
    ort = session(graph)
    x = torch.randn(1, c.data.num_frames, 3, c.data.img_size, c.data.img_size)
    inputs = {"frames": x.numpy()}
    for actual, expected in zip(ort.run(NAMES, inputs), model(x).values()):
        np.testing.assert_allclose(actual, expected.numpy(), atol=1e-3, rtol=0)
    print("| CPU FP32 | MB | Mean ms | p50 ms | p95 ms | p99 ms |")
    print("|---|---:|---:|---:|---:|---:|")
    measure("PyTorch temporal", pt, lambda: model(x), args.runs)
    measure("ONNX Runtime", graph, lambda: ort.run(NAMES, inputs), args.runs)
    baseline = pt.with_name("best_baseline.pt")
    if baseline.exists():
        spatial = SpatialBaseline(c.model).eval()
        spatial.load_state_dict(
            torch.load(baseline, map_location="cpu", weights_only=True)["model"]
        )
        measure("PyTorch spatial", baseline, lambda: spatial(x), args.runs)


if __name__ == "__main__":
    main()
