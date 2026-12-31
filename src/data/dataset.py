"""Shared video partitions for both models."""

import csv
import json
from pathlib import Path
from typing import Any

import cv2
import torch
from torch.utils.data import Dataset

from .augmentations import transform


class VideoFaceDataset(Dataset):
    def __init__(self, path: Path, split: str) -> None:
        with path.open() as file:
            self.rows = [r for r in csv.DictReader(file) if r["split"] == split]
        self.train = split == "train"

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, i: int) -> dict[str, Any]:
        row = self.rows[i]
        times = json.loads(row["timestamps_json"])
        images = [
            cv2.cvtColor(
                cv2.imread(str(Path(row["frame_dir"]) / f"frame_{j:02}.jpg")),
                cv2.COLOR_BGR2RGB,
            )
            for j in range(len(times))
        ]
        return dict(
            frames=transform(images, self.train),
            label=torch.tensor(float(row["label"])),
            video_id=row["video_id"],
            timestamps=times,
        )


class FrameBaselineDataset(VideoFaceDataset):
    """Keep clips intact so frame averaging uses the same video weights."""
