"""Weighted binary cross entropy with optional focal modulation."""

import torch
from torch import Tensor
from torch.nn.functional import binary_cross_entropy_with_logits

from src.utils.config import Training


def loss(
    outputs: dict[str, Tensor], y: Tensor, pos_weight: Tensor, c: Training
) -> Tensor:
    def binary(z: Tensor, target: Tensor) -> Tensor:
        value = binary_cross_entropy_with_logits(
            z.float(), target, pos_weight=pos_weight, reduction="none"
        )
        if c.use_focal_loss:
            value = value * torch.sigmoid((1 - 2 * target) * z.float()).square()
        return value.mean()

    frames = outputs["frame_logits"]
    return binary(outputs["video_logit"], y) + c.aux_frame_loss_weight * binary(
        frames, y[:, None].expand_as(frames)
    )
