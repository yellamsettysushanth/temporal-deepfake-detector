"""Localize positive evidence for selected frame logits."""

import base64

import cv2
import numpy as np
import torch
from torch import Tensor, nn

from src.data.augmentations import MEAN, STD
from src.models.temporal_detector import TemporalDeepfakeDetector


def png(image: np.ndarray) -> str:
    ok, data = cv2.imencode(".png", cv2.cvtColor(image, cv2.COLOR_RGB2BGR))
    if not ok:
        raise ValueError("PNG encoding failed")
    return base64.b64encode(data.tobytes()).decode("ascii")


def target(backbone: nn.Module) -> nn.Module:
    return next(
        mod for mod in reversed(list(backbone.modules())) if isinstance(mod, nn.Conv2d)
    )


@torch.enable_grad()
@torch.backends.cudnn.flags(enabled=False)
def gradcam(
    model: TemporalDeepfakeDetector, x: Tensor, k: int = 3
) -> list[tuple[int, np.ndarray, np.ndarray]]:
    """Capture feature maps and their gradients without accumulating parameter gradients."""
    if x.shape[0] != 1:
        raise ValueError("Expected a single clip")
    cache: dict[str, Tensor] = {}

    def capture(module: nn.Module, args: tuple[Tensor, ...], output: Tensor) -> None:
        cache["features"] = output.clone()

        def backward(grad: Tensor) -> None:
            cache["grad"] = grad.detach()

        output.register_hook(backward)

    hook = target(model.backbone).register_forward_hook(capture)
    try:
        x = x.detach().requires_grad_()
        logits = model.eval()(x)["frame_logits"][0]
        ids = logits.topk(min(k, len(logits))).indices.tolist()
        results = []
        for j, i in enumerate(ids):
            torch.autograd.grad(logits[i], x, retain_graph=j + 1 < len(ids))
            weights = cache["grad"][i].mean((1, 2), keepdim=True)
            heat = (weights * cache["features"][i].detach()).sum(0).relu().cpu().numpy()
            heat = cv2.resize(heat, (x.size(-1), x.size(-2)))
            heat = heat / max(float(heat.max()), 1e-30)
            color = cv2.applyColorMap((heat * 255).astype(np.uint8), cv2.COLORMAP_JET)[
                :, :, ::-1
            ]
            orig = (
                ((x[0, i].detach().cpu() * STD + MEAN).clamp(0, 1) * 255)
                .round()
                .byte()
                .permute(1, 2, 0)
                .numpy()
            )
            results.append((i, orig, cv2.addWeighted(orig, 0.55, color, 0.45, 0)))
        return results
    finally:
        hook.remove()
