"""Serialized access protects detector and Grad-CAM hook state."""

import time
from pathlib import Path
from threading import Lock
from typing import Literal

import torch
from pydantic import BaseModel, Field

from src.data.augmentations import transform
from src.data.extract_faces import detector, extract
from src.explainability.gradcam import gradcam, png
from src.training.trainer import restore
from src.utils.config import Config
from src.utils.device import device

from .export_onnx import NAMES, session


class Frame(BaseModel):
    frame_idx: int
    timestamp_sec: float
    fake_prob: float = Field(ge=0, le=1)
    attention_weight: float


class Suspicious(BaseModel):
    frame_idx: int
    timestamp_sec: float
    fake_prob: float
    original_b64: str
    gradcam_b64: str


class Result(BaseModel):
    verdict: Literal["FAKE", "REAL"]
    fake_probability: float = Field(ge=0, le=1)
    frame_scores: list[Frame]
    top_suspicious_frames: list[Suspicious]
    inference_time_ms: float


class Predictor:
    def __init__(
        self,
        root: Path = Path("artifacts"),
        backend: str = "pytorch",
        skip_mtcnn: bool = False,
    ) -> None:
        self.lock = Lock()
        self.backend = backend
        self.device = device() if backend == "pytorch" else torch.device("cpu")
        if backend == "pytorch":
            self.model, self.cfg = restore(
                root / "checkpoints/best_temporal.pt", self.device
            )
        elif backend == "onnx":
            path = root / "onnx/temporal_detector.onnx"
            self.cfg = Config.model_validate_json(path.with_suffix(".json").read_text())
            self.runtime = session(path)
        else:
            raise ValueError("Unknown backend")
        self.det = detector(skip_mtcnn)

    def analyze(self, path: Path, threshold: float | None = None) -> Result:
        with self.lock:
            start = time.perf_counter()
            if path.suffix.lower() not in {".mov", ".mp4", ".avi"}:
                raise ValueError("Unsupported extension")
            frames, times, _ = extract(path, self.cfg.data, self.det)
            x = transform(frames)[None].to(device=self.device, dtype=torch.float32)
            options = self.cfg.inference
            with torch.no_grad():
                if self.backend == "pytorch":
                    outputs = self.model(x)
                    z, f, a = [outputs[name] for name in NAMES]
                else:
                    z, f, a = [
                        torch.from_numpy(v)
                        for v in self.runtime.run(NAMES, {"frames": x.numpy()})
                    ]
            prob = z.sigmoid().item()
            scores = [
                Frame(frame_idx=i, timestamp_sec=t, fake_prob=p, attention_weight=w)
                for i, (t, p, w) in enumerate(
                    zip(times, f[0].sigmoid().tolist(), a[0].tolist())
                )
            ]
            cams = (
                gradcam(self.model, x, options.top_k_gradcam)
                if self.backend == "pytorch"
                else []
            )
            top = [
                Suspicious(
                    frame_idx=i,
                    timestamp_sec=times[i],
                    fake_prob=scores[i].fake_prob,
                    original_b64=png(orig),
                    gradcam_b64=png(overlay),
                )
                for i, orig, overlay in cams
            ]
            cutoff = options.threshold if threshold is None else threshold
            return Result(
                verdict="FAKE" if prob >= cutoff else "REAL",
                fake_probability=prob,
                frame_scores=scores,
                top_suspicious_frames=top,
                inference_time_ms=(time.perf_counter() - start) * 1000,
            )
