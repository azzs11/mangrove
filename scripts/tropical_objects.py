"""Tropical objects of the suite's trained two-input networks (decision 008).

Trains each network as ``scripts/make_suite.py`` does, reads the irredundant ``F`` and ``G`` off
its activation regions on R^2, and computes their dual subdivisions and the decision boundary.
Writes to ``runs/tropical/<commit>/``:

* ``summary.json``: region counts, monomials before and after removing redundant ones, timings;
* ``polynomials.json``: every polynomial with its dual cells as exact "p/q" strings, the input of
  ``adapters/oscar``;
* ``<name>-{light,dark}.svg`` for the networks in ``FIGURES``.
"""

from __future__ import annotations

import json
import os
import time
from fractions import Fraction
from pathlib import Path

import matplotlib.pyplot as plt
import torch

from mangrove.dual import DualSubdivision, decision_boundary, dual_subdivision, irredundant_forms
from mangrove.network import ExactMLP
from mangrove.plot.palette import DARK, LIGHT
from mangrove.plot.tropical import tropical_figure
from mangrove.regions import Domain, enumerate_regions, function_pieces
from mangrove.training import build_mlp, toy_dataset, train
from mangrove.tropical import TermBudgetError, TropicalPolynomial, tropicalize

ROOT = Path(__file__).resolve().parents[1]
SEED = 0
TRAIN_STEPS = 2000  # as in scripts/make_suite.py
LEARNING_RATE = 1e-2
NETWORKS = [(d, depth, w) for d in ("moons", "circles") for depth in (1, 2, 3) for w in (4, 8)]
FIGURES = {("moons", 2, 8), ("circles", 2, 4), ("circles", 3, 4)}
EXPANSION_BUDGET = 100_000


def q(v: Fraction) -> str:
    return f"{v.numerator}/{v.denominator}"


def expansion_size(net: ExactMLP) -> list[int] | None:
    """Monomials of the layer-by-layer expansion of ``F`` and ``G``; None if over the budget."""
    try:
        ((f, g),) = tropicalize(net, budget=EXPANSION_BUDGET)
    except TermBudgetError:
        return None
    return [f.monomial_count, g.monomial_count]


def describe(name: str, poly: TropicalPolynomial, sub: DualSubdivision) -> dict[str, object]:
    exponents = list(poly.terms)
    index = {a: i for i, a in enumerate(exponents)}
    return {
        "name": name,
        "exponents": [[q(v) for v in a] for a in exponents],
        "coefficients": [q(poly.terms[a]) for a in exponents],
        "dimension": sub.dimension,
        "irredundant": sorted(index[a] for a in sub.polynomial.terms),
        "cells": sorted(sorted(index[a] for a in c.exponents) for c in sub.cells),
    }


def main() -> int:
    commit = os.environ.get("MANGROVE_COMMIT", "unknown")
    out = ROOT / "runs" / "tropical" / commit
    out.mkdir(parents=True, exist_ok=True)
    plt.rcParams["svg.hashsalt"] = "mangrove"
    summary, polynomials = [], []
    for dataset, depth, width in NETWORKS:
        name = f"trained-{dataset}-d{depth}-w{width}-s{SEED}"
        x, _, y, _ = toy_dataset(dataset, SEED)
        torch.manual_seed(SEED)
        model = train(
            build_mlp(2, width, depth), x, y, steps=TRAIN_STEPS, learning_rate=LEARNING_RATE
        )
        net = ExactMLP.from_torch(model)
        start = time.perf_counter()
        enum = enumerate_regions(net, Domain.whole_space(2), lower_dimensional=False)
        (form,) = irredundant_forms(net, enum)
        form_seconds = time.perf_counter() - start
        parts = (("F", form.numerator), ("G", form.denominator))
        start = time.perf_counter()
        subs = [dual_subdivision(p) for _, p in parts]
        dual_seconds = time.perf_counter() - start
        polynomials += [
            describe(f"{name}-{label}", p, sub) for (label, p), sub in zip(parts, subs, strict=True)
        ]
        pieces = function_pieces(enum)
        row = {
            "network": name,
            "r2": len(enum.full_dimensional),
            "cells": form.cells,
            "r4": len(pieces.open_connected),
            "r6": len({p.affine_map for p in pieces.open_connected}),
            "monomials": [p.monomial_count for _, p in parts],
            "expansion_monomials": expansion_size(net),
            "expansion_budget": EXPANSION_BUDGET,
            "dual_cells": [len(sub.cells) for sub in subs],
            "boundary_edges": len(decision_boundary(form)),
            "seconds": {"form": round(form_seconds, 2), "dual": round(dual_seconds, 2)},
        }
        summary.append(row)
        print(json.dumps(row), flush=True)
        if (dataset, depth, width) in FIGURES:
            caption = f"{dataset}, depth {depth}, width {width}; commit {commit[:12]}"
            for mode_name, mode in (("light", LIGHT), ("dark", DARK)):
                fig = tropical_figure(parts, mode, caption=caption)
                fig.savefig(out / f"{name}-{mode_name}.svg", metadata={"Date": None})
                plt.close(fig)
    document = {"commit": commit, "networks": summary}
    (out / "summary.json").write_text(json.dumps(document, indent=1), encoding="utf-8")
    (out / "polynomials.json").write_text(
        json.dumps({"commit": commit, "polynomials": polynomials}, indent=1), encoding="utf-8"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
