"""Device policy for training and serving."""

from contextlib import AbstractContextManager, nullcontext
import os

import torch


def device() -> torch.device:
    override = os.environ.get("DEEPFAKE_DEVICE")
    if override:
        return torch.device(override)
    if torch.cuda.is_available():
        return torch.device("cuda")
    # PyTorch 2.2.x MPS produces NaNs during bidirectional LSTM backward.
    return torch.device("cpu")


def amp(dev: torch.device) -> AbstractContextManager:
    return torch.amp.autocast("cuda") if dev.type == "cuda" else nullcontext()


def face_device() -> torch.device:
    """MTCNN requires detector operations unavailable on MPS."""
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def grad_scaler(dev: torch.device) -> torch.cuda.amp.GradScaler:
    """Disabled scaling is a transparent FP32 optimizer wrapper."""
    return torch.cuda.amp.GradScaler(enabled=dev.type == "cuda")
