"""Bidirectional sequence modeling with learned temporal pooling."""

import timm
import torch
from torch import Tensor, nn

from src.utils.config import Model

from .spatial_baseline import Staged


class TemporalDeepfakeDetector(Staged):
    def __init__(self, c: Model = Model()) -> None:
        super().__init__()
        self.backbone = timm.create_model(
            c.backbone, pretrained=c.pretrained, num_classes=0, global_pool="avg"
        )
        d = self.backbone.num_features
        width = 2 * c.hidden_dim
        self.prepare = nn.Sequential(nn.LayerNorm(d), nn.Dropout(c.dropout))
        self.recurrent = c.temporal_head == "bilstm_attention"
        if self.recurrent:
            self.sequence = nn.LSTM(
                d,
                c.hidden_dim,
                c.num_layers,
                batch_first=True,
                bidirectional=True,
                dropout=c.dropout if c.num_layers > 1 else 0.0,
            )
        else:
            self.project = nn.Linear(d, width)
            self.sequence = nn.TransformerEncoder(
                nn.TransformerEncoderLayer(
                    width,
                    4 if width % 4 == 0 else 2,
                    2 * width,
                    c.dropout,
                    batch_first=False,
                ),
                c.num_layers,
                enable_nested_tensor=False,
            )
        self.frame = nn.Linear(width, 1)
        self.attention = nn.Sequential(
            nn.Linear(width, c.hidden_dim), nn.Tanh(), nn.Linear(c.hidden_dim, 1)
        )
        self.video = nn.Linear(width, 1)

    def forward(self, x: Tensor) -> dict[str, Tensor]:
        b, t = x.shape[:2]
        z = self.prepare(self.backbone(x.flatten(0, 1)).reshape(b, t, -1))
        if self.recurrent:
            h, _ = self.sequence(z)
        else:
            z = self.project(z)
            pos = torch.arange(t, device=x.device)[:, None]
            freq = 10000.0 ** (
                -torch.arange(0, z.size(-1), 2, device=x.device).float() / z.size(-1)
            )
            angle = pos * freq
            h = self.sequence(
                (z + torch.cat([angle.sin(), angle.cos()], 1)).transpose(0, 1)
            ).transpose(0, 1)
        a = self.attention(h).softmax(1)
        return dict(
            video_logit=self.video((a * h).sum(1)).squeeze(-1),
            frame_logits=self.frame(h).squeeze(-1),
            attention_weights=a.squeeze(-1),
        )
