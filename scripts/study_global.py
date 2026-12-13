"""Global study: exact counts under every definition, and sampling, over training.

Protocol: docs/study/protocol.md, "Global study". One JSON file per trained network in
runs/study/<commit>/global/; a finished file is skipped, so an interrupted run resumes.
"""

from __future__ import annotations

import sys
import time
from dataclasses import dataclass
from typing import Any

import numpy as np
import torch
from study_common import DATA, PILOT_SEED, SAFETY_SECONDS, SMOKE, run_jobs, study_dir, write_json

from mangrove.network import ExactMLP
from mangrove.regions import Domain, TractabilityLimit, enumerate_regions, function_pieces
from mangrove.study.data import load_banknote, load_mnist
from mangrove.study.grokking import parameters_of
from mangrove.study.sampling import sampled_region_counts
from mangrove.training import accuracy, build_mlp, scaled_split, toy_dataset, train

DATASETS = {"moons": 2, "circles": 2, "mnist-pca3": 3, "banknote": 4}
WIDTHS = (2, 4) if SMOKE else (2, 4, 8, 16, 32)
DEPTHS = (2,) if SMOKE else (1, 2, 3)
SEEDS = (PILOT_SEED,) if SMOKE else (0, 1, 2, 3, 4)
CHECKPOINTS = (0, 100) if SMOKE else (0, 10, 30, 100, 300, 1000, 3000)
LEARNING_RATE = 1e-2
SAMPLE_SIZES = (100, 1_000, 10_000, 100_000)
MAX_REGIONS = 20_000
WIDEST_ABOVE_2D = 16
PLANE = 2
PCA_POINTS = 1_000


@dataclass(frozen=True)
class Job:
    dataset: str
    depth: int
    width: int
    seed: int

    @property
    def name(self) -> str:
        return f"{self.dataset}-d{self.depth}-w{self.width}-s{self.seed}"


def split(dataset: str, seed: int) -> tuple[Any, Any, Any, Any]:
    if dataset in ("moons", "circles"):
        return toy_dataset(dataset, seed)
    if dataset == "banknote":
        return scaled_split(*load_banknote(DATA), seed)
    images, labels = load_mnist(DATA, "train")
    chosen = np.random.default_rng(seed).choice(len(images), PCA_POINTS, replace=False)
    x, y = images[chosen], labels[chosen] % 2
    # Components of the sampled images; the split below then scales by its training part only.
    x = x - x.mean(axis=0)
    _, _, components = np.linalg.svd(x, full_matrices=False)
    return scaled_split(x @ components[: DATASETS[dataset]].T, y, seed)


def measure(model: torch.nn.Sequential, n: int, seed: int) -> dict[str, Any]:
    entry: dict[str, Any] = {
        "sampled": sampled_region_counts(parameters_of(model), 1.0, SAMPLE_SIZES, seed)
    }
    start = time.perf_counter()
    try:
        enum = enumerate_regions(
            ExactMLP.from_torch(model),
            Domain.box(n),
            lower_dimensional=False,
            max_regions=MAX_REGIONS,
            time_limit=SAFETY_SECONDS,
        )
    except TractabilityLimit as exc:
        return entry | {"status": "limit", "reason": str(exc)}
    full = enum.full_dimensional
    pieces = function_pieces(enum)
    merged = [p for p in pieces.open_connected if len(p.regions) > 1]
    # H9: in every region of the piece some hidden layer has no active neuron.
    dead = [p for p in merged if all(any(not any(b) for b in full[i].pattern) for i in p.regions)]
    return entry | {
        "status": "ok",
        "r2": len(full),
        "r4": len(pieces.open_connected),
        "r5": len(pieces.closed_connected),
        "r6": len({p.affine_map for p in pieces.open_connected}),
        "merged_pieces": len(merged),
        "merged_pieces_dead": len(dead),
        "seconds": time.perf_counter() - start,
    }


def work(job: Job) -> str:
    torch.use_deterministic_algorithms(True)
    torch.set_num_threads(1)
    n = DATASETS[job.dataset]
    x_tr, x_te, y_tr, y_te = split(job.dataset, job.seed)
    torch.manual_seed(job.seed)
    model = build_mlp(n, job.width, job.depth)
    rows: list[dict[str, Any]] = []

    def record(step: int, current: torch.nn.Sequential) -> None:
        rows.append(
            {
                "step": step,
                "train_accuracy": accuracy(current, x_tr, y_tr),
                "test_accuracy": accuracy(current, x_te, y_te),
                **measure(current, n, job.seed),
            }
        )

    train(
        model,
        x_tr,
        y_tr,
        steps=max(CHECKPOINTS),
        learning_rate=LEARNING_RATE,
        checkpoints=CHECKPOINTS,
        on_checkpoint=record,
    )
    write_json(
        study_dir() / "global" / f"{job.name}.json",
        {
            "dataset": job.dataset,
            "input_dim": n,
            "depth": job.depth,
            "width": job.width,
            "seed": job.seed,
            "sample_sizes": SAMPLE_SIZES,
            "checkpoints": rows,
        },
    )
    return f"{job.name}: " + " ".join(str(r.get("r2", "limit")) for r in rows)


def main() -> int:
    out = study_dir() / "global"
    jobs = [
        Job(dataset, depth, width, seed)
        for width in WIDTHS
        for depth in DEPTHS
        for dataset, n in DATASETS.items()
        for seed in SEEDS
        if width <= WIDEST_ABOVE_2D or n == PLANE
    ]
    run_jobs(work, [j for j in jobs if not (out / f"{j.name}.json").is_file()])
    return 0


if __name__ == "__main__":
    sys.exit(main())
