"""Seed all numerical libraries before model construction."""

import logging
import os
import random

import numpy as np
import torch


def seed_all(seed: int) -> None:
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.use_deterministic_algorithms(True, warn_only=True)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    logging.basicConfig(
        level=logging.INFO,
        format="time=%(asctime)s level=%(levelname)s module=%(name)s %(message)s",
    )
