"""Frame-independent benchmark."""

import timm
import torch
from torch import Tensor, nn

from src.utils.config import Model


class Staged(nn.Module):
    backbone: nn.Module

    def freeze_backbone(self) -> None:
        self.backbone.requires_grad_(False).eval()

    def unfreeze_backbone(self) -> None:
        self.backbone.requires_grad_(True).train(self.training)


class SpatialBaseline(Staged):
    def __init__(self, c: Model = Model()) -> None:
        super().__init__()
        self.backbone = timm.create_model(
            c.backbone, pretrained=c.pretrained, num_classes=1
        )

    def freeze_backbone(self) -> None:
        super().freeze_backbone()
        self.backbone.get_classifier().requires_grad_(True).train(self.training)

    def forward(self, x: Tensor) -> dict[str, Tensor]:
        if x.ndim == 4:
            x = x[:, None]
        b, t = x.shape[:2]
        z = self.backbone(x.flatten(0, 1)).reshape(b, t).float()
        # Stable log odds of mean sigmoid even with extreme logits.
        f = nn.functional.logsigmoid
        video = torch.logsumexp(f(z), 1) - torch.logsumexp(f(-z), 1)
        return dict(
            video_logit=video, frame_logits=z, attention_weights=torch.ones_like(z) / t
        )
