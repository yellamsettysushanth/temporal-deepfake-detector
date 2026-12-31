"""Exercise both complete training paths on generated clips."""

import argparse
import logging
import time
from pathlib import Path

import av
import cv2
import numpy as np
import torch

from src.data.extract_faces import detector, prepare
from src.data.splits import split
from src.inference.export_onnx import export
from src.training.trainer import restore, train
from src.utils.config import Config
from src.utils.seed import seed_all


def generate(raw: Path) -> None:
    for fake, folder in enumerate(("real", "fake")):
        (raw / folder).mkdir(parents=True, exist_ok=True)
        for i in range(6):
            path = raw / folder / f"id{i}_clip.mp4"
            with av.open(str(path), "w") as container:
                stream = container.add_stream("libx264", rate=12)
                stream.width = stream.height = 128
                stream.pix_fmt = "yuv420p"
                for j in range(16):
                    img = np.full((128, 128, 3), 30 + i * 4, np.uint8)
                    x = 64 + round(5 * np.sin(j * 0.3 + i)) + fake * (j % 2 * 12 - 6)
                    cv2.ellipse(
                        img,
                        (x, 64),
                        (39, 52),
                        0,
                        0,
                        360,
                        (115 + i * 8, 162, 184 + fake * 60 * (j % 2)),
                        -1,
                    )
                    for side in (-1, 1):
                        cv2.circle(img, (x + side * 14, 53), 7, (245, 245, 245), -1)
                        cv2.circle(img, (x + side * 14, 53), 4, (10, 10, 10), -1)
                    cv2.ellipse(img, (x, 78), (16, 8), 0, 0, 180, (45, 35, 90), 3)
                    for packet in stream.encode(
                        av.VideoFrame.from_ndarray(img, format="bgr24")
                    ):
                        container.mux(packet)
                for packet in stream.encode():
                    container.mux(packet)


def train_smoke(raw: Path, out: Path, skip: bool) -> tuple[Path, Path]:
    """Train fresh, small checkpoints for integration testing."""
    torch.set_num_threads(min(4, torch.get_num_threads()))
    cfg = Config()
    seed_all(cfg.seed)
    cfg.data.img_size = 64
    cfg.data.num_workers = 0
    cfg.model.pretrained = False
    cfg.model.hidden_dim = 16
    cfg.model.freeze_backbone_epochs = 1
    cfg.training.epochs = 2
    cfg.training.batch_size = 4
    generate(raw)
    splits = split(
        prepare(raw, raw.parent / "processed", cfg.data, detector(skip)), cfg
    )
    train(cfg, splits, out, "baseline")
    checkpoint = train(cfg, splits, out, "temporal")
    return splits, checkpoint


def smoke(skip: bool) -> None:
    start = time.perf_counter()
    raw = Path("data/smoke/raw")
    out = Path("artifacts/smoke")
    splits, checkpoint = train_smoke(raw, out, skip)
    from scripts.evaluate_comparison import compare

    compare(
        checkpoint.with_name("best_baseline.pt"), checkpoint, splits, out / "comparison"
    )
    model, c = restore(checkpoint, torch.device("cpu"))
    export(model, c, out / "onnx/temporal_detector.onnx")
    from src.inference.predictor import Predictor

    for backend in ("pytorch", "onnx"):
        result = Predictor(out, backend, skip).analyze(raw / "fake/id0_clip.mp4")
        assert len(result.frame_scores) == 16
        assert len(result.top_suspicious_frames) == (3 if backend == "pytorch" else 0)
    from streamlit.testing.v1 import AppTest

    ui = AppTest.from_file("app/streamlit_app.py", default_timeout=90).run()
    ui.toggle[0].set_value(True).run()
    assert not ui.exception and not ui.error and len(ui.metric) == 3
    ui.selectbox[0].select("ONNX").run()
    assert not ui.exception and not ui.error and len(ui.metric) == 3
    logging.info("smoke_seconds=%.2f", time.perf_counter() - start)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--skip-mtcnn", action="store_true")
    smoke(parser.parse_args().skip_mtcnn)
