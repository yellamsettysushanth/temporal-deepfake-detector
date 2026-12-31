"""Export the clip model and verify all outputs with two batch sizes."""

import argparse
import logging
from pathlib import Path

import onnxruntime as ort
import torch

from src.models.temporal_detector import TemporalDeepfakeDetector
from src.training.trainer import restore
from src.utils.config import Config
from src.utils.seed import seed_all

NAMES = ["video_logit", "frame_logits", "attention_weights"]


def session(path: Path) -> ort.InferenceSession:
    options = ort.SessionOptions()
    options.intra_op_num_threads = min(4, torch.get_num_threads())
    return ort.InferenceSession(str(path), options, providers=["CPUExecutionProvider"])


@torch.no_grad()
def export(model: TemporalDeepfakeDetector, c: Config, path: Path) -> float:
    path.parent.mkdir(parents=True, exist_ok=True)
    model.cpu().eval()
    d = c.data
    x = torch.randn(1, d.num_frames, 3, d.img_size, d.img_size)
    torch.onnx.export(
        model,
        x,
        str(path),
        opset_version=c.inference.onnx_opset,
        input_names=["frames"],
        output_names=NAMES,
        dynamic_axes={key: {0: "batch"} for key in ["frames", *NAMES]},
    )
    runtime = session(path)
    error = 0.0
    for batch in (x, torch.cat([x, torch.randn_like(x)])):
        ref = model(batch)
        for name, value in zip(NAMES, runtime.run(NAMES, {"frames": batch.numpy()})):
            diff = (ref[name] - torch.from_numpy(value)).abs().max().item()
            if not diff < 1e-3:
                raise ArithmeticError(f"{name} parity error {diff}")
            error = max(error, diff)
    path.with_suffix(".json").write_text(c.model_dump_json(indent=2))
    logging.info("onnx=%s max_abs_diff=%g", path, error)
    return error


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument(
        "--checkpoint",
        type=Path,
        default=Path("artifacts/checkpoints/best_temporal.pt"),
    )
    p.add_argument(
        "--output", type=Path, default=Path("artifacts/onnx/temporal_detector.onnx")
    )
    args = p.parse_args()
    model, cfg = restore(args.checkpoint, torch.device("cpu"))
    seed_all(cfg.seed)
    export(model, cfg, args.output)
