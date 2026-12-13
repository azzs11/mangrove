"""The MNIST network of the re-test (decision 003, 3.7), trained deterministically.

Settings follow arXiv 2402.15555 and, where the paper is silent, the authors' training script
(``AhmedImtiazPrio/grok-adversarial`` at ``74d36ce``): mean squared error on one-hot targets,
AdamW, learning rate 1e-3, float64, pixels in [0, 1], and training indices drawn with
replacement. In that script "depth 4" counts the output layer, so there are three hidden layers.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
import numpy.typing as npt
import torch

__all__ = ["MnistRun", "checkpoint_steps", "mnist_mlp", "parameters_of", "train_mnist"]

type Floats = npt.NDArray[np.float64]
type Labels = npt.NDArray[np.int64]

N_CLASSES = 10


@dataclass(frozen=True)
class MnistRun:
    depth: int = 4  # linear layers, output included
    width: int = 200
    train_points: int = 1000
    batch_size: int = 200
    learning_rate: float = 1e-3
    weight_decay: float = 0.01
    steps: int = 100_000
    checkpoints_per_decade: int = 8


def checkpoint_steps(total: int, per_decade: int) -> list[int]:
    """0, then log-spaced steps from 1 to ``total``, without repeats."""
    count = round(np.log10(total) * per_decade) + 1
    return sorted({0, *(round(float(s)) for s in np.logspace(0, np.log10(total), count))})


def mnist_mlp(cfg: MnistRun, input_dim: int = 784) -> torch.nn.Sequential:
    """PyTorch's default initialisation, in float64."""
    sizes = [input_dim, *([cfg.width] * (cfg.depth - 1)), N_CLASSES]
    modules: list[torch.nn.Module] = []
    for k in range(cfg.depth):
        modules.append(torch.nn.Linear(sizes[k], sizes[k + 1], dtype=torch.float64))
        if k < cfg.depth - 1:
            modules.append(torch.nn.ReLU())
    return torch.nn.Sequential(*modules)


def parameters_of(model: torch.nn.Sequential) -> list[tuple[Floats, Floats]]:
    """A float64 copy of ``(W, b)`` for each linear layer."""
    return [
        (
            m.weight.detach().to(torch.float64).numpy().copy(),
            m.bias.detach().to(torch.float64).numpy().copy(),
        )
        for m in model
        if isinstance(m, torch.nn.Linear)
    ]


def train_mnist(
    x: Floats,
    y: Labels,
    cfg: MnistRun,
    seed: int,
    on_checkpoint: Callable[[int, torch.nn.Sequential], None],
) -> torch.nn.Sequential:
    """Minibatch AdamW; each epoch is one seeded permutation. Calls back before step ``s``."""
    torch.manual_seed(seed)
    model = mnist_mlp(cfg, x.shape[1])
    inputs = torch.tensor(x, dtype=torch.float64)
    targets = torch.eye(N_CLASSES, dtype=torch.float64)[torch.tensor(y)]
    optimiser = torch.optim.AdamW(
        model.parameters(), lr=cfg.learning_rate, weight_decay=cfg.weight_decay
    )
    due = set(checkpoint_steps(cfg.steps, cfg.checkpoints_per_decade))
    order = torch.empty(0, dtype=torch.int64)
    for step in range(cfg.steps + 1):
        if step in due:
            on_checkpoint(step, model)
        if step == cfg.steps:
            break
        if len(order) == 0:
            order = torch.randperm(len(inputs))
        batch, order = order[: cfg.batch_size], order[cfg.batch_size :]
        optimiser.zero_grad()
        loss = torch.nn.functional.mse_loss(model(inputs[batch]), targets[batch])
        loss.backward()  # type: ignore[no-untyped-call]
        optimiser.step()
    return model
