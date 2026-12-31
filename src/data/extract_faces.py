"""Uniform video sampling and face extraction."""

import argparse
import csv
import hashlib
import json
import logging
import random
from pathlib import Path
from typing import Protocol

import cv2
import numpy as np
from facenet_pytorch import MTCNN

from src.utils.config import Data, load_config
from src.utils.device import face_device
from src.utils.seed import seed_all

from .adapters import FORMATS, discover, official_paths, pools


class Detector(Protocol):
    def detect(self, img: np.ndarray) -> tuple[np.ndarray | None, np.ndarray]: ...


def detector(skip: bool = False) -> Detector | None:
    return (
        None
        if skip
        else MTCNN(
            keep_all=True,
            post_process=False,
            device=face_device(),
        )
    )


def crop(rgb: np.ndarray, det: Detector | None, c: Data) -> np.ndarray | None:
    h, w = rgb.shape[:2]
    if det is not None:
        if min(h, w) < 20:
            return None
        boxes, _ = det.detect(rgb)
        if boxes is None or not len(boxes):
            return None
        x, y, r, b = max(boxes, key=lambda a: (a[2] - a[0]) * (a[3] - a[1]))
        dx, dy = (r - x) * c.face_margin, (b - y) * c.face_margin
        left, top = max(0, int(x - dx)), max(0, int(y - dy))
        right, bottom = min(w, int(np.ceil(r + dx))), min(h, int(np.ceil(b + dy)))
        if right <= left or bottom <= top:
            return None
        rgb = rgb[top:bottom, left:right]
    return cv2.resize(rgb, (c.img_size, c.img_size), interpolation=cv2.INTER_AREA)


def extract(
    path: Path, c: Data, det: Detector | None
) -> tuple[list[np.ndarray], list[float], int]:
    """Count distinct detections even when a short clip repeats indices."""
    cap = cv2.VideoCapture(str(path))
    found: dict[int, np.ndarray] = {}
    times: dict[int, float] = {}
    try:
        n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        if n <= 0 or n > 500000:
            raise ValueError("Invalid or excessive frame count")
        indices = np.linspace(0, n - 1, c.num_frames).round().astype(int).tolist()
        wanted = set(indices)
        for i in range(n):
            if not cap.grab():
                raise ValueError("Truncated video")
            if i not in wanted:
                continue
            ok, bgr = cap.retrieve()
            if not ok:
                raise ValueError("Unreadable frame")
            times[i] = cap.get(cv2.CAP_PROP_POS_MSEC) / 1000
            face = crop(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB), det, c)
            if face is not None:
                found[i] = face
    finally:
        cap.release()
    if len(found) < c.min_valid_faces:
        raise ValueError(f"Only {len(found)} valid face frames")
    if any(not np.isfinite(t) or t < 0 for t in times.values()) or len(
        set(times.values())
    ) != len(times):
        import av

        with av.open(str(path)) as video:
            times = {
                i: float(f.time)
                for i, f in enumerate(video.decode(video=0))
                if i in wanted and f.time is not None
            }
        if set(times) != wanted:
            raise ValueError("Missing presentation timestamps")
    return (
        [found[min(found, key=lambda j: abs(i - j))] for i in indices],
        [times[i] for i in indices],
        len(found),
    )


def prepare(
    raw: Path,
    out: Path,
    c: Data,
    det: Detector | None,
    *,
    dataset_format: str = "generic",
    max_per_class: int | None = None,
    seed: int = 42,
    actor_pools: bool = False,
    official_test: Path | None = None,
) -> Path:
    """Refill skipped candidates before balancing, preserving any official holdout."""
    if max_per_class is not None and max_per_class < 1:
        raise ValueError("Positive class cap required")
    if official_test and dataset_format != "celebdf":
        raise ValueError("Official list requires celebdf")
    items = discover(raw, dataset_format)
    locked = official_paths(raw, official_test, items) if official_test else set()
    groups = (
        pools(items, c, seed, locked, max_per_class)
        if actor_pools or locked
        else {"": items}
    )
    rng = random.Random(seed)
    limits: dict[str, int] = {}
    if max_per_class is not None:
        names = [name for name in groups if name != "official"]
        if max_per_class < len(names):
            raise ValueError("Cap too small for all splits")
        weights = [getattr(c, f"{name}_ratio") if name else 1.0 for name in names]
        targets = [max_per_class * w / sum(weights) for w in weights]
        quotas = [max(1, int(t)) for t in targets]
        while sum(quotas) != max_per_class:
            direction = 1 if sum(quotas) < max_per_class else -1
            idx = max(
                (i for i, q in enumerate(quotas) if q + direction > 0),
                key=lambda i: direction * (targets[i] - quotas[i]),
            )
            quotas[idx] += direction
        limits = dict(zip(names, quotas))
    out.mkdir(parents=True, exist_ok=True)
    manifest = out / "manifest.csv"
    rows: list[list[object]] = []
    for name, group in groups.items():
        accepted: list[list[list[object]]] = [[], []]
        for label, folder in enumerate(("real", "fake")):
            candidates = [x for x in group if x[1] == label]
            if name in limits:
                rng.shuffle(candidates)
            for p, _, actors in candidates:
                if name in limits and len(accepted[label]) >= limits[name]:
                    break
                try:
                    frames, times, count = extract(p, c, det)
                except (ValueError, cv2.error, RuntimeError, OSError) as exc:
                    if name == "official":
                        raise ValueError(
                            f"Cannot extract official test video {p}"
                        ) from exc
                    logging.warning("skip=%s reason=%s", p, exc)
                    continue
                vid = (
                    folder
                    + "_"
                    + hashlib.sha256(
                        p.relative_to(raw).as_posix().encode()
                    ).hexdigest()[:20]
                )
                dest = out / "faces" / vid
                dest.mkdir(parents=True, exist_ok=True)
                for i, img in enumerate(frames):
                    if not cv2.imwrite(
                        str(dest / f"frame_{i:02}.jpg"),
                        cv2.cvtColor(img, cv2.COLOR_RGB2BGR),
                    ):
                        raise OSError(dest)
                accepted[label].append(
                    [
                        vid,
                        label,
                        "|".join(actors) or vid,
                        dest,
                        json.dumps(times),
                        count,
                        p,
                        name,
                    ]
                )
        n = min(map(len, accepted)) if name in limits else None
        if n is not None and n < limits[name]:
            logging.warning(
                "pool=%s valid_per_class=%d requested=%d", name, n, limits[name]
            )
        if name and not all(accepted):
            raise ValueError(f"Insufficient valid videos in {name}")
        for part in accepted:
            rows.extend(part[:n])
    with manifest.open("w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(
            "video_id label actor_id frame_dir timestamps_json valid_face_count source_path planned_split".split()
        )
        writer.writerows(rows)
    return manifest


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("raw", type=Path)
    parser.add_argument("--out", type=Path, default=Path("data/processed"))
    parser.add_argument("--config", default="configs/config.yaml")
    parser.add_argument("--skip-mtcnn", action="store_true")
    parser.add_argument("--dataset-format", choices=FORMATS, default="generic")
    parser.add_argument("--max-per-class", type=int)
    parser.add_argument("--actor-pools", action="store_true")
    parser.add_argument("--official-test", type=Path)
    parser.add_argument("--seed", type=int)
    args = parser.parse_args()
    cfg = load_config(args.config)
    seed = cfg.seed if args.seed is None else args.seed
    seed_all(seed)
    prepare(
        args.raw,
        args.out,
        cfg.data,
        detector(args.skip_mtcnn),
        dataset_format=args.dataset_format,
        max_per_class=args.max_per_class,
        seed=seed,
        actor_pools=args.actor_pools,
        official_test=args.official_test,
    )
