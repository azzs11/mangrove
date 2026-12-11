"""Region figures (decision 007) for the suite's trained two-input networks.

Trains each network exactly as ``scripts/make_suite.py`` does (same data, seed, optimiser and
steps), computes its exact region geometry on [-1, 1]^2, the data's domain, and writes
``runs/figures/<commit>/<name>-{light,dark}.svg``, the explorer ``<name>.html``, and ``<name>.json``
with the counts, every polygon and every classified edge as exact "p/q" strings.
"""

from __future__ import annotations

import json
import os
from fractions import Fraction
from pathlib import Path

import matplotlib.pyplot as plt
import torch

from mangrove.network import ExactMLP
from mangrove.plot.explorer import explorer_html
from mangrove.plot.palette import DARK, LIGHT
from mangrove.plot.regions import phantom_audit, region_figure, region_geometry
from mangrove.training import build_mlp, toy_dataset, train

ROOT = Path(__file__).resolve().parents[1]
SEED = 0
TRAIN_STEPS = 2000  # as in scripts/make_suite.py
LEARNING_RATE = 1e-2
# A wide network where the definitions agree, and the two narrow ones where the benchmark
# (runs/benchmarks, commit a657fd8) finds Definition 2 and Definition 4 apart.
NETWORKS = (("moons", 2, 8), ("circles", 2, 4), ("circles", 3, 4))


def q(v: Fraction) -> str:
    return f"{v.numerator}/{v.denominator}"


def main() -> int:
    commit = os.environ.get("MANGROVE_COMMIT", "unknown")
    out = ROOT / "runs" / "figures" / commit
    out.mkdir(parents=True, exist_ok=True)
    plt.rcParams["svg.hashsalt"] = "mangrove"
    for dataset, depth, width in NETWORKS:
        name = f"trained-{dataset}-d{depth}-w{width}-s{SEED}"
        x_tr, x_te, y_tr, y_te = toy_dataset(dataset, SEED)
        torch.manual_seed(SEED)
        model = train(
            build_mlp(2, width, depth), x_tr, y_tr, steps=TRAIN_STEPS, learning_rate=LEARNING_RATE
        )
        net = ExactMLP.from_torch(model)
        geometry = region_geometry(net, Fraction(1))
        caption = f"{dataset}, depth {depth}, width {width}; [-1, 1]²; commit {commit[:12]}"
        for mode_name, mode in (("light", LIGHT), ("dark", DARK)):
            fig = region_figure(net, geometry, mode, caption=caption, points=(x_te, y_te))
            fig.savefig(
                out / f"{name}-{mode_name}.svg",
                metadata={"Date": None},
                bbox_inches="tight",
                pad_inches=0.15,
            )
            plt.close(fig)
        audit = phantom_audit(geometry)
        page = explorer_html(
            geometry,
            title=f"{dataset.capitalize()}, depth {depth}, width {width}",
            caption=caption,
        )
        (out / f"{name}.html").write_text(page, encoding="utf-8")
        data = {
            "network": name,
            "commit": commit,
            "half_width": q(geometry.half_width),
            "activation_regions": geometry.activation_regions,
            "pieces": geometry.pieces,
            "phantom_sides": audit.sides,
            "phantom_sides_flat": audit.flat,
            "phantom_sides_with_dead_later_layer": audit.dead_layer,
            "polygons": [[[q(c) for c in p] for p in poly] for poly in geometry.polygons],
            "edges": [
                {"kind": e.kind, "p": [q(c) for c in e.p], "q": [q(c) for c in e.q]}
                for e in geometry.edges
            ],
            "decision_boundary": [[[q(c) for c in p] for p in seg] for seg in geometry.boundary],
        }
        (out / f"{name}.json").write_text(json.dumps(data, indent=1) + "\n", encoding="utf-8")
        phantoms = sum(e.kind == "phantom" for e in geometry.edges)
        print(
            f"{name}: {geometry.activation_regions} regions, {geometry.pieces} pieces, "
            f"{len(geometry.edges)} edges of which {phantoms} phantom; phantom sides flat "
            f"{audit.flat}/{audit.sides}, with a dead later layer {audit.dead_layer}/{audit.sides}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
