"""Local study: the hyperplane-cut estimator against exact counts, on MNIST, over training.

Protocol: docs/study/protocol.md, "Local study". Three stages, each resumable:

1. train one network per seed, saving its checkpoints (weights) and accuracies;
2. E1 per point and layer for every setting, in float64;
3. exact C and R for settings A, B and C.

Output: runs/study/<commit>/local/seed<k>/.
"""

from __future__ import annotations

import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt
import torch
from study_common import DATA, PILOT_SEED, SAFETY_SECONDS, SMOKE, run_jobs, study_dir, write_json

from mangrove.network import ExactMLP
from mangrove.regions import TractabilityLimit
from mangrove.study.data import load_mnist
from mangrove.study.grokking import MnistRun, checkpoint_steps, parameters_of, train_mnist
from mangrove.study.local_complexity import ExactLocal, hyperplane_cuts, orthonormal_frame

type Floats = npt.NDArray[np.float64]

CFG = MnistRun(steps=100, checkpoints_per_decade=1) if SMOKE else MnistRun()
SEEDS = (PILOT_SEED,) if SMOKE else (0, 1, 2, 3, 4)
STEPS = checkpoint_steps(CFG.steps, CFG.checkpoints_per_decade)
MAP_STEPS = (0, 100) if SMOKE else (0, 1_000, 10_000, 100_000)
SPLITS = ("train", "test", "random")
ESTIMATOR_POINTS = 1_000
MAX_REGIONS = 4_096


@dataclass(frozen=True)
class Setting:
    name: str
    p: int
    radius: float
    splits: tuple[str, ...]
    points: int
    steps: tuple[int, ...]


def points(full: int) -> int:
    return 4 if SMOKE else full


EXACT = (
    Setting("A", 25, 0.005, SPLITS, points(200), tuple(STEPS)),
    Setting("B", 2, 0.5, ("train",), points(40), tuple(STEPS)),
    *(
        Setting(f"C-p{p}-r{r}", p, r, ("train",), points(40), MAP_STEPS)
        for p, radii in ((2, (0.05, 0.1, 0.2, 0.5, 1.0)), (8, (0.05, 0.1)), (25, (0.05,)))
        for r in radii
    ),
)
ESTIMATED = tuple(
    Setting(f"D-r{r}", 25, r, SPLITS, ESTIMATOR_POINTS, tuple(STEPS)) for r in (0.005, 0.05, 0.5)
)


def seed_dir(seed: int) -> Path:
    return study_dir() / "local" / f"seed{seed}"


def sample_points(seed: int) -> tuple[dict[str, Floats], dict[str, npt.NDArray[np.int64]]]:
    """Training images (drawn with replacement, as in the authors' code), test images and uniform
    points of [0, 1]^784."""
    rng = np.random.default_rng(seed)
    x_train, y_train = load_mnist(DATA, "train")
    x_test, y_test = load_mnist(DATA, "test")
    i = rng.integers(len(x_train), size=CFG.train_points)
    j = rng.permutation(len(x_test))[:ESTIMATOR_POINTS]
    uniform = rng.uniform(size=(ESTIMATOR_POINTS, x_train.shape[1]))
    return (
        {"train": x_train[i], "test": x_test[j], "random": uniform},
        {"train": y_train[i], "test": y_test[j], "all_test": y_test},
    )


def train_seed(seed: int) -> str:
    torch.use_deterministic_algorithms(True)
    torch.set_num_threads(1)
    start = time.perf_counter()
    out = seed_dir(seed)
    out.mkdir(parents=True, exist_ok=True)
    x, y = sample_points(seed)
    x_test, y_test = load_mnist(DATA, "test")
    np.savez_compressed(out / "points.npz", allow_pickle=False, **x)
    inputs = {"train": torch.tensor(x["train"]), "test": torch.tensor(x_test)}
    labels = {"train": torch.tensor(y["train"]), "test": torch.tensor(y_test)}
    curve: list[dict[str, float]] = []

    def record(step: int, model: torch.nn.Sequential) -> None:
        flat = {}
        for k, (w, b) in enumerate(parameters_of(model)):
            flat[f"w{k}"], flat[f"b{k}"] = w, b
        np.savez(out / f"weights-{step}.npz", allow_pickle=False, **flat)
        with torch.no_grad():
            scores = {
                f"{s}_accuracy": float((model(inputs[s]).argmax(1) == labels[s]).double().mean())
                for s in inputs
            }
        curve.append({"step": step, **scores})

    train_mnist(x["train"], y["train"], CFG, seed, record)
    write_json(out / "training.json", curve)  # written last: its presence means "trained"
    last = curve[-1]
    return (
        f"seed {seed}: train {last['train_accuracy']:.3f} test {last['test_accuracy']:.3f} "
        f"in {time.perf_counter() - start:.0f} s"
    )


def load_weights(seed: int, step: int) -> list[tuple[Floats, Floats]]:
    with np.load(seed_dir(seed) / f"weights-{step}.npz") as f:
        return [(f[f"w{k}"], f[f"b{k}"]) for k in range(CFG.depth)]


def load_points(seed: int, split: str, count: int) -> Floats:
    with np.load(seed_dir(seed) / "points.npz") as f:
        return np.asarray(f[split][:count])


def estimate(job: tuple[Setting, int]) -> str:
    """E1 per layer (last entry: output units) for every step, split and point of a setting."""
    setting, seed = job
    torch.set_num_threads(1)
    frame = orthonormal_frame(784, setting.p, seed)
    result = {}
    for split in setting.splits:
        x = load_points(seed, split, setting.points)
        result[split] = np.stack(
            [
                hyperplane_cuts(load_weights(seed, step), x, frame, setting.radius)
                for step in setting.steps
            ]
        )
    np.savez_compressed(seed_dir(seed) / f"e1-{setting.name}.npz", allow_pickle=False, **result)
    return f"E1 {setting.name} seed {seed}"


def exact(job: tuple[Setting, int, int]) -> str:
    """C per hidden layer and R for every split and point of a setting at one step."""
    setting, seed, step = job
    start = time.perf_counter()
    weights = load_weights(seed, step)
    net = ExactMLP.from_float_parameters(
        [w.tolist() for w, _ in weights], [b.tolist() for _, b in weights]
    )
    local = ExactLocal(net, orthonormal_frame(784, setting.p, seed), setting.radius)
    result: dict[str, list[dict[str, Any]]] = {}
    for split in setting.splits:
        rows: list[dict[str, Any]] = []
        for x in load_points(seed, split, setting.points):
            try:
                c = local.count(x.tolist(), max_regions=MAX_REGIONS, time_limit=SAFETY_SECONDS)
            except TractabilityLimit as exc:
                rows.append({"status": "limit", "reason": str(exc)})
            else:
                rows.append({"status": "ok", "regions": c.regions, "cuts": c.cuts})
        result[split] = rows
    write_json(exact_path(setting, seed, step), result)
    return f"exact {setting.name} seed {seed} step {step}: {time.perf_counter() - start:.0f} s"


def exact_path(setting: Setting, seed: int, step: int) -> Path:
    return seed_dir(seed) / f"exact-{setting.name}-{step}.json"


def main() -> int:
    run_jobs(train_seed, [s for s in SEEDS if not (seed_dir(s) / "training.json").is_file()])
    run_jobs(
        estimate,
        [
            (setting, s)
            for setting in (*EXACT, *ESTIMATED)
            for s in SEEDS
            if not (seed_dir(s) / f"e1-{setting.name}.npz").is_file()
        ],
    )
    run_jobs(
        exact,
        [
            (setting, s, step)
            for setting in EXACT
            for s in SEEDS
            for step in setting.steps
            if not exact_path(setting, s, step).is_file()
        ],
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
