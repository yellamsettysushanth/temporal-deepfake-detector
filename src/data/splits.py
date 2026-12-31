"""Stratify connected identity groups by minimizing class-count error."""

import argparse
import csv
import random
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from scipy.optimize import LinearConstraint, milp

from src.utils.config import Config, load_config


def split(path: Path, cfg: Config) -> Path:
    with path.open() as file:
        rows = list(csv.DictReader(file))
    if not rows or len({r["video_id"] for r in rows}) != len(rows):
        raise ValueError("Empty or duplicate video IDs")
    planned = {r.get("planned_split", "") for r in rows}
    if planned != {""}:
        official = "official" in planned
        if planned != {"train", "val", "official" if official else "test"}:
            raise ValueError("Incomplete split plan")
        for r in rows:
            r["split"] = (
                "test" if r["planned_split"] == "official" else r["planned_split"]
            )
        return save(path, rows, official)
    parent: dict[str, str] = {}

    def root(a: str) -> str:
        parent.setdefault(a, a)
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    for r in rows:
        r["actor_id"] = r["actor_id"].strip() or r["video_id"]
        for a in r["actor_id"].split("|"):
            parent[root(a)] = root(r["video_id"])
    groups: dict[str, Counter[str]] = defaultdict(Counter)
    for r in rows:
        groups[root(r["video_id"])][r["label"]] += 1
    buckets: dict[tuple[int, int], list[str]] = defaultdict(list)
    for g, v in groups.items():
        buckets[v["0"], v["1"]].append(g)
    # Integer variables count groups of each composition per partition.
    counts = np.array(list(buckets)).T
    k = len(buckets)
    totals = counts.sum(axis=0) @ np.array(list(map(len, buckets.values())))
    if totals != len(rows):
        raise ValueError("Expected binary labels")
    d = cfg.data
    target = np.outer(
        [d.train_ratio, d.val_ratio, d.test_ratio],
        counts @ list(map(len, buckets.values())),
    ).flatten()
    matrix = np.kron(np.eye(3), counts)
    eq = np.hstack([np.tile(np.eye(k), (1, 3)), np.zeros((k, 6))])
    sizes = list(map(len, buckets.values()))
    result = milp(
        np.r_[np.zeros(3 * k), 1 / np.maximum(target, 1)],
        integrality=np.r_[np.ones(3 * k), np.zeros(6)],
        constraints=[
            LinearConstraint(eq, sizes, sizes),
            LinearConstraint(np.c_[matrix, np.zeros((6, 6))], 1, np.inf),
            LinearConstraint(np.c_[matrix, -np.eye(6)], -np.inf, target),
            LinearConstraint(np.c_[matrix, np.eye(6)], target, np.inf),
        ],
    )
    if result.x is None:
        raise ValueError(
            "Need independent groups with both classes in each split. Check actor connections."
        )
    rng = random.Random(cfg.seed)
    names = ["train", "val", "test"]
    assigned: dict[str, str] = {}
    for ids, amounts in zip(
        buckets.values(), result.x[: 3 * k].round().astype(int).reshape(3, k).T
    ):
        rng.shuffle(ids)
        for name, n in zip(names, amounts):
            for _ in range(n):
                assigned[ids.pop()] = name
    for r in rows:
        r["split"] = assigned[root(r["video_id"])]
    return save(path, rows, False)


def save(path: Path, rows: list[dict[str, str]], official: bool) -> Path:
    names = ["train", "val", "test"]
    for s in names:
        if {r["label"] for r in rows if r["split"] == s} != {"0", "1"}:
            raise ValueError(f"Missing class in {s}")
    for key in ("actor_id", "video_id"):
        train, val, test = [
            {a for r in rows if r["split"] == s for a in r[key].split("|")}
            for s in names
        ]
        if train & val or (
            (key == "video_id" or not official) and (train | val) & test
        ):
            raise ValueError(f"{key} overlap across partitions")
        assert train.isdisjoint(val)
        if key == "video_id" or not official:
            assert train.isdisjoint(test) and val.isdisjoint(test)
    out = path.with_name("splits.csv")
    with out.open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    return out


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--manifest", type=Path, default=Path("data/processed/manifest.csv"))
    p.add_argument("--config", default="configs/config.yaml")
    args = p.parse_args()
    split(args.manifest, load_config(args.config))
