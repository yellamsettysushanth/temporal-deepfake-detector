"""Discover benchmark layouts and plan actor-disjoint sampling before decoding."""

import logging
import random
import re
from collections import Counter
from pathlib import Path

from src.utils.config import Data

Candidate = tuple[Path, int, tuple[str, ...]]
FORMATS = {
    "generic": (("real",), ("fake",)),
    "celebdf": (("Celeb-real", "YouTube-real"), ("Celeb-synthesis",)),
    "ffpp": (
        ("original_sequences/*/c23/videos",),
        ("manipulated_sequences/*/c23/videos",),
    ),
}


def discover(raw: Path, fmt: str) -> list[Candidate]:
    """Use folder labels, never the inverted Celeb-DF list labels."""
    result: list[Candidate] = []
    for label, patterns in enumerate(FORMATS[fmt]):
        for pattern in patterns:
            for folder in sorted(raw.glob(pattern)):
                for path in sorted(folder.rglob("*")):
                    if not path.is_file() or path.suffix.lower() not in {
                        ".mov",
                        ".avi",
                        ".mp4",
                    }:
                        continue
                    actors = re.findall(r"id\d+", path.stem.lower())
                    if fmt != "celebdf" and re.fullmatch(
                        r"\d{3}(?:_\d{3})?", path.stem
                    ):
                        actors = path.stem.split("_")
                    result.append((path, label, tuple(sorted(set(actors)))))
    if {x[1] for x in result} != {0, 1}:
        raise ValueError(f"Missing real or fake videos in {raw} ({fmt})")
    return result


def official_paths(raw: Path, file: Path, items: list[Candidate]) -> set[Path]:
    paths = set()
    for line in file.read_text(encoding="utf-8-sig").splitlines():
        if not line.strip():
            continue
        name = re.sub(r"^[01]\s+", "", line.strip()).replace(chr(92), "/")
        paths.add(raw / name)
    if not paths or not paths.issubset({p for p, _, _ in items}):
        raise ValueError("Official list is empty or contains undiscovered videos")
    return paths


def pools(
    items: list[Candidate], cfg: Data, seed: int, locked: set[Path], cap: int | None
) -> dict[str, list[Candidate]]:
    """Select a seeded assignment with sufficient within-pool swaps and discard cross-pool clips."""
    available = [x for x in items if x[0] not in locked]
    weights = {"train": cfg.train_ratio, "val": cfg.val_ratio}
    if not locked:
        weights["test"] = cfg.test_ratio
    ids = sorted({a for _, _, actors in available for a in actors})
    rng = random.Random(seed)
    best = -1.0
    selected: dict[str, list[Candidate]] = {}
    keys = list(weights)
    ratios = [w / sum(weights.values()) for w in weights.values()]
    for _ in range(64):
        assignment = dict(zip(ids, rng.choices(keys, weights=ratios, k=len(ids))))
        groups: dict[str, list[Candidate]] = {key: [] for key in keys}
        unknown = []
        for item in available:
            names = {assignment[a] for a in item[2]}
            if not names:
                unknown.append(item)
            elif len(names) == 1:
                groups[names.pop()].append(item)
        for item, name in zip(
            unknown, rng.choices(keys, weights=ratios, k=len(unknown))
        ):
            groups[name].append(item)
        counts = [Counter(x[1] for x in g) for g in groups.values()]
        if any(len(c) != 2 for c in counts):
            continue
        score = sum(
            min(min(c.values()), max(1, round(cap * r)) if cap else len(items))
            for c, r in zip(counts, ratios)
        )
        if score > best:
            best, selected = score, groups
    if not selected:
        raise ValueError("Insufficient independent actors for all partitions")
    logging.info(
        "excluded_cross_pool=%d", len(available) - sum(map(len, selected.values()))
    )
    if locked:
        selected["official"] = [x for x in items if x[0] in locked]
    return selected
