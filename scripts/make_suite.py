"""Write the conformance suite of decision 006.

Cases:

- hand:    the networks of ``mangrove.examples``, several degenerate on purpose;
- random:  PyTorch's default initialisation, input dimension 2 and 3, widths {4, 8, 16},
           depths {1, 2, 3}, seeds {0, 1, 2};
- trained: the two-moons and two-circles networks of ``benchmarks/bench_regions.py`` (same data,
           seed, optimiser and steps), widths {4, 8, 16}, depths {1, 2, 3}.

Every case lists all three tools. SplineCam works on a 2D square slice: the identity slice for
2-input networks, and a seeded random orthonormal pair of directions for 3-input ones.

Output: runs/conformance/<commit>/suite/ (refuses to overwrite an existing suite).
"""

from __future__ import annotations

import json
import os
import sys
from fractions import Fraction
from pathlib import Path

import torch

from mangrove import examples, io
from mangrove.conformance.suite import TOOLS, Case, Slice, write_case
from mangrove.exact import QMatrix
from mangrove.network import ExactMLP
from mangrove.subspace import random_directions
from mangrove.training import build_mlp, toy_dataset, train

ROOT = Path(__file__).resolve().parents[1]
WIDTHS = (4, 8, 16)
DEPTHS = (1, 2, 3)
SEEDS = (0, 1, 2)
TRAIN_STEPS = 2000  # as in benchmarks/bench_regions.py
LEARNING_RATE = 1e-2

IDENTITY = QMatrix([[Fraction(1), Fraction(0)], [Fraction(0), Fraction(1)]])
ZERO2 = (Fraction(0), Fraction(0))


def plane_slice(n: int, seed: int, half_width: Fraction) -> Slice:
    if n == 2:  # noqa: PLR2004 (the plane itself)
        return Slice(ZERO2, IDENTITY, half_width)
    return Slice(tuple(Fraction(0) for _ in range(n)), random_directions(n, 2, seed), half_width)


def hand_cases() -> list[Case]:
    builders = {
        "stargalla-fig1": examples.stargalla_figure_1,
        "two-cones": examples.two_cones,
        "concurrent-lines": examples.concurrent_lines,
        "duplicated-neurons": examples.duplicated_neurons,
        "dead-neurons": examples.dead_neurons,
    }
    return [
        Case(
            name=f"hand-{name}",
            kind="hand",
            network=build(),
            provenance=io.Provenance(source="mangrove.examples", note=build.__name__),
            tools=TOOLS,
            slice=Slice(ZERO2, IDENTITY, Fraction(2)),
        )
        for name, build in builders.items()
    ]


def random_cases() -> list[Case]:
    cases = []
    for n in (2, 3):
        for depth in DEPTHS:
            for width in WIDTHS:
                for seed in SEEDS:
                    torch.manual_seed(seed)
                    model = build_mlp(n, width, depth)
                    cases.append(
                        Case(
                            name=f"random-n{n}-d{depth}-w{width}-s{seed}",
                            kind="random",
                            network=ExactMLP.from_torch(model),
                            provenance=io.Provenance(
                                source="torch", note=f"default init, torch.manual_seed({seed})"
                            ),
                            tools=TOOLS,
                            slice=plane_slice(n, seed, Fraction(2)),
                        )
                    )
    return cases


def trained_cases() -> list[Case]:
    cases = []
    seed = 0
    for dataset in ("moons", "circles"):
        x_tr, _, y_tr, _ = toy_dataset(dataset, seed)
        for depth in DEPTHS:
            for width in WIDTHS:
                torch.manual_seed(seed)
                model = train(
                    build_mlp(2, width, depth),
                    x_tr,
                    y_tr,
                    steps=TRAIN_STEPS,
                    learning_rate=LEARNING_RATE,
                )
                cases.append(
                    Case(
                        name=f"trained-{dataset}-d{depth}-w{width}-s{seed}",
                        kind="trained",
                        network=ExactMLP.from_torch(model),
                        provenance=io.Provenance(
                            source="torch",
                            note=f"{dataset}, full-batch Adam lr={LEARNING_RATE}, "
                            f"{TRAIN_STEPS} steps, seed {seed}",
                        ),
                        tools=TOOLS,
                        slice=Slice(ZERO2, IDENTITY, Fraction(1)),
                    )
                )
    return cases


def main() -> int:
    torch.use_deterministic_algorithms(True)
    torch.set_num_threads(1)
    commit = os.environ.get("MANGROVE_COMMIT", "unknown")
    root = ROOT / "runs" / "conformance" / commit / "suite"
    if root.exists():
        print(f"{root.relative_to(ROOT)} exists; remove it to rebuild", file=sys.stderr)
        return 1
    root.mkdir(parents=True)
    cases = [*hand_cases(), *random_cases(), *trained_cases()]
    for case in cases:
        write_case(root, case)
    manifest = {"commit": commit, "cases": [c.name for c in cases]}
    (root / "suite.json").write_text(json.dumps(manifest, indent=1) + "\n", encoding="utf-8")
    print(f"{len(cases)} cases in {root.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
