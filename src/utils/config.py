"""Validate YAML and serialized checkpoint settings."""

from pathlib import Path
from typing import Literal

import yaml
from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    NonNegativeInt,
    PositiveFloat,
    PositiveInt,
)


class Settings(BaseModel):
    model_config = ConfigDict(extra="forbid", validate_assignment=True)


class Data(Settings):
    num_frames: PositiveInt = 16
    img_size: PositiveInt = 224
    face_margin: float = Field(0.2, ge=0)
    min_valid_faces: PositiveInt = 4
    train_ratio: PositiveFloat = 0.7
    val_ratio: PositiveFloat = 0.15
    test_ratio: PositiveFloat = 0.15
    num_workers: NonNegativeInt = 4


class Model(Settings):
    backbone: Literal["efficientnet_b0", "xception"] = "efficientnet_b0"
    pretrained: bool = True
    temporal_head: Literal["bilstm_attention", "transformer"] = "bilstm_attention"
    hidden_dim: PositiveInt = 256
    num_layers: PositiveInt = 2
    dropout: float = Field(0.3, ge=0, lt=1)
    freeze_backbone_epochs: NonNegativeInt = 2


class Training(Settings):
    epochs: PositiveInt = 20
    batch_size: PositiveInt = 8
    backbone_lr: PositiveFloat = 0.0001
    head_lr: PositiveFloat = 0.001
    weight_decay: float = Field(0.0001, ge=0)
    aux_frame_loss_weight: float = Field(0.3, ge=0)
    grad_clip_norm: PositiveFloat = 1.0
    early_stopping_patience: PositiveInt = 5
    use_focal_loss: bool = False


class Inference(Settings):
    threshold: float = Field(0.5, ge=0, le=1)
    top_k_gradcam: NonNegativeInt = 3
    onnx_opset: PositiveInt = 17


class Config(Settings):
    seed: NonNegativeInt = 42
    data: Data = Data()
    model: Model = Model()
    training: Training = Training()
    inference: Inference = Inference()

    def model_post_init(self, context: object) -> None:
        d = self.data
        if (
            abs(d.train_ratio + d.val_ratio + d.test_ratio - 1) > 1e-7
            or d.min_valid_faces > d.num_frames
        ):
            raise ValueError("Check split ratios and minimum valid faces")


def load_config(path: str | Path = "configs/config.yaml") -> Config:
    return Config.model_validate(yaml.safe_load(Path(path).read_text()) or {})
