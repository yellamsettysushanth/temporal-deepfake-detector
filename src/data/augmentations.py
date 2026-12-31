"""Replay one random augmentation across a clip."""

import random

import albumentations as A
import numpy as np
import torch

MEAN = torch.tensor([0.485, 0.456, 0.406])[:, None, None]
STD = torch.tensor([0.229, 0.224, 0.225])[:, None, None]


def transform(frames: list[np.ndarray], train: bool = False) -> torch.Tensor:
    if train:
        aug = A.ReplayCompose(
            [
                A.HorizontalFlip(),
                A.Rotate(limit=10),
                A.RandomBrightnessContrast(0.15, 0.15),
                A.GaussianBlur(blur_limit=(3, 5), p=0.2),
                A.ImageCompression(quality_range=(40, 95)),
            ]
        )
        aug.set_random_seed(random.getrandbits(32))
        first = aug(image=frames[0])
        frames = [first["image"]] + [
            A.ReplayCompose.replay(first["replay"], image=f)["image"]
            for f in frames[1:]
        ]
    x = torch.from_numpy(np.stack(frames)).permute(0, 3, 1, 2).float() / 255
    return (x - MEAN) / STD
