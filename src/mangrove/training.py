"""Deterministic toy datasets and training, shared by the benchmarks and the conformance suite.

Needs the ``study`` dependency group (scikit-learn), imported only when a dataset is built, so
the core library does not depend on it.
"""

from __future__ import annotations

from collections.abc import Callable, Collection
from dataclasses import dataclass

import numpy as np
import numpy.typing as npt
import torch

__all__ = ["ToyData", "accuracy", "build_mlp", "scaled_split", "toy_dataset", "train"]

type Array = npt.NDArray[np.float64]
type Labels = npt.NDArray[np.float64] | npt.NDArray[np.int64]


@dataclass(frozen=True)
class ToyData:
    """Settings of the two-moons and two-circles generators (decision 003, 3.5)."""

    n_samples: int = 1000
    moons_noise: float = 0.1
    circles_noise: float = 0.05
    circles_factor: float = 0.5
    test_fraction: float = 0.2


def toy_dataset(
    name: str, seed: int, cfg: ToyData = ToyData()
) -> tuple[Array, Array, Array, Array]:
    """Train/test split, scaled to [-1, 1]^2 by the training extremes (decision 003, 3.3).

    Test points may fall outside the box; they are kept as they are, not clipped.
    """
    from sklearn.datasets import make_circles, make_moons  # noqa: PLC0415 (optional group)

    if name == "moons":
        x, y = make_moons(cfg.n_samples, noise=cfg.moons_noise, random_state=seed)
    elif name == "circles":
        x, y = make_circles(
            cfg.n_samples, noise=cfg.circles_noise, factor=cfg.circles_factor, random_state=seed
        )
    else:
        raise ValueError(f"unknown dataset {name!r}")
    return scaled_split(x, y, seed, cfg.test_fraction)


def scaled_split(
    x: Array, y: Labels, seed: int, test_fraction: float = 0.2
) -> tuple[Array, Array, Array, Array]:
    """A stratified split, with both parts scaled so the training part spans [-1, 1]^n."""
    from sklearn.model_selection import train_test_split  # noqa: PLC0415 (optional group)

    x_tr, x_te, y_tr, y_te = train_test_split(
        x, y, test_size=test_fraction, random_state=seed, stratify=y
    )
    lo, hi = x_tr.min(axis=0), x_tr.max(axis=0)
    return 2 * (x_tr - lo) / (hi - lo) - 1, 2 * (x_te - lo) / (hi - lo) - 1, y_tr, y_te


def build_mlp(input_dim: int, width: int, depth: int) -> torch.nn.Sequential:
    """``depth`` hidden ReLU layers of ``width`` units and one output, PyTorch's default init."""
    layers: list[torch.nn.Module] = []
    fan_in = input_dim
    for _ in range(depth):
        layers += [torch.nn.Linear(fan_in, width), torch.nn.ReLU()]
        fan_in = width
    layers.append(torch.nn.Linear(fan_in, 1))
    return torch.nn.Sequential(*layers)


def train(  # noqa: PLR0913 (training settings, all named at the call)
    model: torch.nn.Sequential,
    x: Array,
    y: Labels,
    *,
    steps: int,
    learning_rate: float,
    checkpoints: Collection[int] = (),
    on_checkpoint: Callable[[int, torch.nn.Sequential], None] | None = None,
) -> torch.nn.Sequential:
    """Full-batch Adam on the logistic loss: deterministic, with no batch order to record.

    ``on_checkpoint(s, model)`` sees the model after ``s`` updates, for each ``s`` in
    ``checkpoints``; observing the model does not change the training.
    """
    xt = torch.tensor(x, dtype=torch.float32)
    yt = torch.tensor(y, dtype=torch.float32).unsqueeze(1)
    opt = torch.optim.Adam(model.parameters(), lr=learning_rate)
    loss_fn = torch.nn.BCEWithLogitsLoss()
    for step in range(steps + 1):
        if on_checkpoint is not None and step in checkpoints:
            on_checkpoint(step, model)
        if step < steps:
            opt.zero_grad()
            loss_fn(model(xt), yt).backward()
            opt.step()
    return model


def accuracy(model: torch.nn.Sequential, x: Array, y: Labels) -> float:
    with torch.no_grad():
        logits = model(torch.tensor(x, dtype=torch.float32)).squeeze(1)
    return float(((logits > 0).numpy() == y.astype(bool)).mean())
