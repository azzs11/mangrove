"""Analyse the study runs exactly as docs/study/protocol.md says.

Reads runs/study/<commit>/{global,local}; writes report.json (every number), report.md (verdicts
and tables) and the figures, light and dark, next to them. The analysis code and the protocol were
committed together, before any run.
"""

from __future__ import annotations

import json
import sys
from collections import defaultdict
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import numpy.typing as npt
from study_common import COMMIT, study_dir, write_json
from study_local import ESTIMATED, EXACT, MAP_STEPS, SEEDS, SPLITS, STEPS, Setting, exact_path

from mangrove.plot.palette import DARK, LIGHT
from mangrove.plot.study import Panel, Series, line_panels
from mangrove.study.analysis import Phases, find_phases, undercount, undercount_change
from mangrove.study.stats import Interval, cluster_bootstrap, kendall_tau_b, sign_agreement

type Floats = npt.NDArray[np.float64]
type Json = dict[str, Any]

MAX_STOPPED = 0.05
ACCURATE = 0.01
TREND = 0.95
RARE = 0.10
NARROW, WIDE = 4, 8
SAMPLING_WIDTH, SAMPLING_SIZE = 16, 10_000
SPLIT_NAMES = {"train": "training", "test": "test", "random": "random"}


def fmt(i: Interval, digits: int = 3) -> str:
    return f"{i.value:.{digits}f} [{i.low:.{digits}f}, {i.high:.{digits}f}]"


# -- local study ----------------------------------------------------------------------------------


class Local:
    """One setting's measures as arrays ``[seed, point, checkpoint]``; NaN marks a stopped count."""

    def __init__(self, setting: Setting, split: str, base: Path, exact: bool = True) -> None:
        self.setting, self.split = setting, split
        e1 = []
        for seed in SEEDS:
            with np.load(base / f"seed{seed}" / f"e1-{setting.name}.npz") as f:
                e1.append(np.moveaxis(f[split], 0, 1))  # [point, step, layer]
        layers = np.stack(e1).astype(np.float64)
        self.by_layer = layers
        self.e1 = layers[..., :-1].sum(-1)
        self.e1_plus = layers.sum(-1)
        if not exact:
            return
        shape = (*self.e1.shape, layers.shape[-1] - 1)
        self.c_by_layer = np.full(shape, np.nan)
        self.r = np.full(self.e1.shape, np.nan)
        self.by_time = 0
        for i, seed in enumerate(SEEDS):
            for k, step in enumerate(setting.steps):
                rows = json.loads(exact_path(setting, seed, step).read_text())[split]
                for j, row in enumerate(rows):
                    if row["status"] == "ok":
                        self.c_by_layer[i, j, k] = row["cuts"]
                        self.r[i, j, k] = row["regions"]
                    else:
                        self.by_time += "time" in row["reason"]
        self.c = self.c_by_layer.sum(-1)
        self.stopped = np.isnan(self.c).mean(axis=(0, 1))  # share per checkpoint

    def filled(self, values: Floats) -> Floats:
        """Stopped counts (at most 5% where this is used) replaced by the mean of the other points
        of the same seed and checkpoint, so that every checkpoint has the same points."""
        return np.where(np.isnan(values), np.nanmean(values, axis=1, keepdims=True), values)

    def undercount_at(self, k: int) -> Interval | None:
        """U at checkpoint ``k``; None beyond the censoring limit of the protocol."""
        if self.stopped[k] > MAX_STOPPED:
            return None
        estimate, exact = self.counted_pairs()
        return undercount(estimate[:, :, k], exact[:, :, k])

    def counted_pairs(self) -> tuple[Floats, Floats]:
        """E1 and C with both set to 0 where C was stopped, so the point leaves both sums of U."""
        ok = ~np.isnan(self.c)
        return np.where(ok, self.e1, 0.0), np.where(ok, self.c, 0.0)

    def stopped_note(self) -> str:
        """Share of stopped counts, and how many the machine-dependent time limit stopped."""
        return (
            f"Setting {self.setting.name}, {SPLIT_NAMES[self.split]} points: "
            f"{self.stopped.mean():.2%} of counts stopped, at most {self.stopped.max():.2%} at one "
            f"checkpoint; {self.by_time} by the time limit."
        )


def usable(data: Local) -> bool:
    return bool((data.stopped <= MAX_STOPPED).all())


def curve(values: Floats, label: str, slot: int, steps: Sequence[int], dashed: bool) -> Series:
    """Mean over seeds and points with its interval, per checkpoint."""
    intervals = [cluster_bootstrap(values[:, :, k]) for k in range(len(steps))]
    return Series(
        label,
        slot,
        steps,
        [i.value for i in intervals],
        [i.low for i in intervals],
        [i.high for i in intervals],
        dashed,
    )


def phase_row(name: str, split: str, p: Phases) -> str:
    cells = " | ".join(
        f"{c.verdict}: {fmt(c.difference)}" for c in (p.descent, p.ascent, p.second_descent)
    )
    return f"| {name} | {SPLIT_NAMES[split]} | {p.minimum_step} | {p.maximum_step} | {cells} |"


PHASE_HEAD = [
    "| Measure | Points | t_a | t_b | Descent | Ascent | Second descent |",
    "|---|---|---|---|---|---|---|",
]


def training_table(base: Path, out: Json) -> list[str]:
    lines = ["## Local study", ""]

    training = [json.loads((base / f"seed{s}" / "training.json").read_text()) for s in SEEDS]
    final = [t[-1] for t in training]
    lines += ["Accuracy after the last step, per seed:", "", "| Seed | Training | Test |"]
    lines += ["|---|---|---|"]
    lines += [
        f"| {s} | {f['train_accuracy']:.3f} | {f['test_accuracy']:.3f} |"
        for s, f in zip(SEEDS, final, strict=True)
    ]
    out["training"] = {str(s): t for s, t in zip(SEEDS, training, strict=True)}
    return lines


def setting_a(base: Path, out: Json, figures: Json) -> list[str]:
    """Undercount, phases, and cuts against regions, at the published radius."""
    settings = {s.name: s for s in EXACT}
    verdicts = out["hypotheses"]
    a = {split: Local(settings["A"], split, base) for split in SPLITS}
    stopped = {split: float(np.isnan(d.c).mean()) for split, d in a.items()}
    under = [a["train"].undercount_at(k) for k in range(len(STEPS))]
    out["A"] = {
        "steps": STEPS,
        "stopped_share": stopped,
        "stopped_by_time": sum(d.by_time for d in a.values()),
        "undercount_train": under,
        "e1_total": {s: float(np.nansum(d.e1)) for s, d in a.items()},
        "c_total": {s: float(np.nansum(d.c)) for s, d in a.items()},
        "pairs_with_e1_above_c": int(sum((d.e1 > d.c).sum() for d in a.values())),
    }
    worst = max((u.high for u in under if u is not None), default=float("nan"))
    h1 = all(u is not None and u.high < ACCURATE for u in under)
    verdicts["H1"] = {"supported": h1, "evidence": f"largest upper end of U: {worst:.4f}"}

    lines = ["", "### Stopped counts", "", *(f"- {d.stopped_note()}" for d in a.values())]
    lines += ["", "### Phases at the published radius (setting A)", "", *PHASE_HEAD]
    phases: dict[str, dict[str, Phases]] = defaultdict(dict)
    for split, d in a.items():
        for name, values in (("E1", d.e1), ("E1⁺", d.e1_plus), ("C", d.c), ("R", d.r)):
            if name in ("C", "R") and not usable(d):
                lines.append(f"| {name} | {SPLIT_NAMES[split]} | beyond the limit | | | | |")
                continue
            phases[name][split] = find_phases(d.filled(values), STEPS)
            lines.append(phase_row(name, split, phases[name][split]))
    out["A"]["phases"] = {m: {s: p.to_json() for s, p in d.items()} for m, d in phases.items()}
    h4 = [phases[m]["train"].verdicts if "train" in phases[m] else None for m in ("C", "R")]
    verdicts["H4"] = {
        "supported": all(v == ("present",) * 3 for v in h4),
        "evidence": f"C: {h4[0]}; R: {h4[1]}",
    }
    c_curves, r_curves = (np.nanmean(v, axis=1) for v in (a["train"].c, a["train"].r))
    agree, moved = sign_agreement(c_curves.mean(0), r_curves.mean(0))
    out["A"]["tau_c_r"] = kendall_tau_b(c_curves.mean(0), r_curves.mean(0))
    verdicts["H7"] = {
        "supported": usable(a["train"]) and moved > 0 and agree / moved >= TREND,
        "evidence": f"{agree} of {moved} steps in the same direction, "
        f"tau_b {out['A']['tau_c_r']:.3f}"
        if usable(a["train"])
        else "beyond the limit",
    }
    panels = [
        Panel(
            f"{SPLIT_NAMES[split].capitalize()} points",
            "neurons per neighbourhood",
            (
                curve(d.e1_plus, "E1⁺, with output units", 2, STEPS, False),
                curve(d.filled(d.c), "C, exact", 0, STEPS, False),
                curve(d.e1, "E1, estimator", 1, STEPS, True),
            ),
        )
        for split, d in a.items()
        if usable(d)
    ]
    region_panels = [
        Panel(
            f"{SPLIT_NAMES[split].capitalize()} points",
            "regions per neighbourhood",
            (curve(d.filled(d.r), "R, exact", 0, STEPS, False),),
        )
        for split, d in a.items()
        if usable(d)
    ]
    for stem, chosen, what in (
        ("local-cuts", panels, "Neurons cutting a neighbourhood"),
        ("local-regions", region_panels, "Regions in a neighbourhood"),
    ):
        figures[stem] = (
            chosen,
            {"title": f"{what}, P = 25, r = 0.005", "xlabel": "training step", "steps": True},
        )
    return lines


def setting_b(base: Path, out: Json, figures: Json) -> list[str]:
    """Does the undercount change during training?"""
    b = Local(next(s for s in EXACT if s.name == "B"), "train", base)
    under_b = [b.undercount_at(k) for k in range(len(STEPS))]
    known = [(s, u) for s, u in zip(STEPS, under_b, strict=True) if u is not None]
    within = np.flatnonzero(b.stopped <= MAX_STOPPED)
    if len(within):
        low, high, change = undercount_change(*(v[:, :, within] for v in b.counted_pairs()))
        out["hypotheses"]["H3"] = {
            "supported": change.low > 0,
            "evidence": f"U at step {STEPS[within[high]]} minus U at step {STEPS[within[low]]}: "
            f"{fmt(change)}",
        }
    else:
        out["hypotheses"]["H3"] = {"supported": False, "evidence": "beyond the limit"}
    out["B"] = {
        "steps": STEPS,
        "stopped": b.stopped.tolist(),
        "stopped_by_time": b.by_time,
        "undercount": under_b,
        "undercount_by_layer": [
            [
                1
                - float(np.nansum(np.where(np.isnan(b.c), 0, b.by_layer[..., layer])[:, :, k]))
                / max(float(np.nansum(b.c_by_layer[:, :, k, layer])), 1.0)
                for layer in range(b.c_by_layer.shape[-1])
            ]
            for k in range(len(STEPS))
        ],
    }
    figures["undercount-training"] = (
        [
            Panel(
                "Training points",
                "share of cut neurons missed",
                (
                    Series(
                        "undercount",
                        0,
                        [s for s, _ in known],
                        [u.value for _, u in known],
                        [u.low for _, u in known],
                        [u.high for _, u in known],
                    ),
                ),
            )
        ],
        {
            "title": "Undercount over training, P = 2, r = 0.5",
            "xlabel": "training step",
            "steps": True,
            "columns": 1,
        },
    )
    return ["", "### Undercount over training (setting B)", "", f"- {b.stopped_note()}"]


def setting_c(base: Path, out: Json) -> list[str]:
    """Undercount by radius and dimension."""
    lines = ["", "### Undercount U by radius (setting C, training points)", ""]
    lines += ["| P | r | " + " | ".join(f"step {s}" for s in MAP_STEPS) + " |"]
    lines += ["|---|---|" + "---|" * len(MAP_STEPS)]
    table: dict[str, list[Interval | None]] = {}
    for s in EXACT:
        if not s.name.startswith("C"):
            continue
        d = Local(s, "train", base)
        table[s.name] = [d.undercount_at(k) for k in range(len(MAP_STEPS))]
        cells = [
            f"beyond the limit ({d.stopped[k]:.0%} stopped)" if u is None else fmt(u)
            for k, u in enumerate(table[s.name])
        ]
        lines.append(f"| {s.p} | {s.radius} | " + " | ".join(cells) + " |")
    out["C"] = {"steps": MAP_STEPS, "undercount": table}
    small, large = table["C-p2-r0.05"], table["C-p2-r1.0"]
    growing = [
        u is not None and v is not None and v.low > u.high
        for u, v in zip(small, large, strict=True)
    ]
    out["hypotheses"]["H2"] = {
        "supported": all(growing),
        "evidence": f"disjoint and larger at r = 1 at {sum(growing)} of {len(growing)} checkpoints",
    }
    return lines


def setting_d(base: Path, out: Json, figures: Json) -> list[str]:
    """The estimator alone: output units, and the choice of radius."""
    verdicts = out["hypotheses"]
    lines = ["", "### Phases of the estimator by radius (setting D)", "", *PHASE_HEAD]
    d_phases: dict[str, dict[str, dict[str, Phases]]] = {}
    panels = []
    for s in ESTIMATED:
        d_phases[s.name] = {"E1": {}, "E1⁺": {}}
        series = []
        for slot, split in enumerate(SPLITS):
            d = Local(s, split, base, exact=False)
            for name, values in (("E1", d.e1), ("E1⁺", d.e1_plus)):
                p = find_phases(values, STEPS)
                d_phases[s.name][name][split] = p
                lines.append(phase_row(f"{name}, r = {s.radius}", split, p))
            series.append(curve(d.e1, f"{SPLIT_NAMES[split]} points", slot, STEPS, False))
        panels.append(Panel(f"r = {s.radius}", "E1 per neighbourhood", tuple(series)))
    figures["radius-phases"] = (
        panels,
        {
            "title": "The estimator at three radii, P = 25",
            "xlabel": "training step",
            "steps": True,
        },
    )
    out["D"] = {
        r: {m: {s: p.to_json() for s, p in by.items()} for m, by in ms.items()}
        for r, ms in d_phases.items()
    }
    changed = [
        f"{r} {split}"
        for r, ms in d_phases.items()
        for split in SPLITS
        if ms["E1"][split].verdicts != ms["E1⁺"][split].verdicts
    ]
    verdicts["H5"] = {
        "supported": bool(changed),
        "evidence": "verdicts differ for: " + (", ".join(changed) or "none"),
    }
    by_radius = {r: ms["E1"]["train"].verdicts for r, ms in d_phases.items()}
    verdicts["H6"] = {
        "supported": len(set(by_radius.values())) == 1,
        "evidence": "; ".join(f"{r}: {v}" for r, v in by_radius.items()),
    }
    return lines


# -- global study ---------------------------------------------------------------------------------


def definitions(runs: list[Json], out: Json) -> list[str]:
    rows = [{**run, **row} for run in runs for row in run["checkpoints"]]
    ok = [r for r in rows if r["status"] == "ok"]
    stopped = [r for r in rows if r["status"] != "ok"]
    verdicts = out["hypotheses"]

    def share(chosen: list[dict[str, Any]]) -> tuple[int, int]:
        return sum(r["r2"] != r["r4"] for r in chosen), len(chosen)

    lines = ["", "## Global study", ""]
    by_time = sum("time" in r["reason"] for r in stopped)
    lines += [f"{len(runs)} networks, {len(rows)} checkpoints, {len(stopped)} beyond the limit, "]
    lines[-1] += f"{by_time} of them stopped by the time limit."
    lines += ["", "Networks where R2 ≠ R4, by width:", ""]
    lines += ["| Width | At step 0 | After training starts | Median R2/R4 where they differ |"]
    lines += ["|---|---|---|---|"]
    by_width = {}
    for width in sorted({r["width"] for r in ok}):
        chosen = [r for r in ok if r["width"] == width]
        start, later = (
            share([r for r in chosen if (r["step"] == 0) == first]) for first in (True, False)
        )
        ratios = [r["r2"] / r["r4"] for r in chosen if r["r2"] != r["r4"]]
        median = float(np.median(ratios)) if ratios else None
        by_width[width] = {"step_0": start, "later": later, "median_ratio": median}
        lines.append(
            f"| {width} | {start[0]} of {start[1]} | {later[0]} of {later[1]} | "
            f"{'' if median is None else f'{median:.2f}'} |"
        )
    narrow = share([r for r in ok if r["width"] <= NARROW])
    wide = share([r for r in ok if r["width"] >= WIDE])
    rates = [a / b if b else float("nan") for a, b in (narrow, wide)]
    verdicts["H8"] = {
        "supported": rates[1] < RARE and rates[0] > rates[1],
        "evidence": f"width ≥ {WIDE}: {wide[0]} of {wide[1]} ({rates[1]:.1%}); "
        f"width ≤ {NARROW}: {narrow[0]} of {narrow[1]} ({rates[0]:.1%})",
    }
    merged = sum(r["merged_pieces"] for r in ok)
    dead = sum(r["merged_pieces_dead"] for r in ok)
    verdicts["H9"] = {
        "supported": merged == dead and merged > 0,
        "evidence": f"{dead} of {merged} merged pieces have a dead layer in every region",
    }
    agree = moved = 0
    for run in runs:
        c = run["checkpoints"]
        if any(r["status"] != "ok" for r in c):
            continue
        a, m = sign_agreement(*(np.array([float(r[k]) for r in c]) for k in ("r2", "r4")))
        agree, moved = agree + a, moved + m
    verdicts["H10"] = {
        "supported": moved > 0 and agree / moved >= TREND,
        "evidence": f"{agree} of {moved} steps ({agree / max(moved, 1):.1%}) agree",
    }
    chain = sum(not r["r6"] <= r["r5"] <= r["r4"] <= r["r2"] for r in ok)
    other = {k: sum(r["r4"] != r[k] for r in ok) for k in ("r5", "r6")}
    lines += ["", f"R4 ≠ R5 in {other['r5']} checkpoints and R4 ≠ R6 in {other['r6']}, "]
    lines[-1] += f"of {len(ok)}. The chain R6 ≤ R5 ≤ R4 ≤ R2 fails in {chain}."
    out["global"] = {
        "networks": len(runs),
        "checkpoints": len(rows),
        "stopped_by_time": by_time,
        "stopped": [f"{r['dataset']}-d{r['depth']}-w{r['width']}-s{r['seed']}" for r in stopped],
        "by_width": by_width,
        "r4_differs_from": other,
        "chain_violations": chain,
    }
    return lines


def sampling(runs: list[Json], out: Json, figures: Json) -> list[str]:
    every = [{**run, **r} for run in runs for r in run["checkpoints"]]
    ok = [r for r in every if r["status"] == "ok"]
    stopped = [(r["input_dim"], r["width"]) for r in every if r["status"] != "ok"]
    sizes = runs[0]["sample_sizes"]
    lines = ["", "Median share of regions found by uniform sampling (E2/R2), by width:", ""]
    lines += ["| n | Width | " + " | ".join(f"N = {s}" for s in sizes) + " | Stopped |"]
    lines += ["|---|---|" + "---|" * (len(sizes) + 1)]
    found: dict[tuple[int, int], list[float]] = {}
    for n in sorted({r["input_dim"] for r in ok}):
        for width in sorted({r["width"] for r in ok if r["input_dim"] == n}):
            shares = np.array(
                [
                    [e / r["r2"] for e in r["sampled"]]
                    for r in ok
                    if (r["input_dim"], r["width"]) == (n, width)
                ]
            )
            found[(n, width)] = np.median(shares, axis=0).tolist()
            cells = " | ".join(f"{v:.2f}" for v in found[(n, width)])
            lines.append(f"| {n} | {width} | {cells} | {stopped.count((n, width))} |")
    widest = max(w for _, w in found)
    at = min(SAMPLING_WIDTH, widest)
    k = sizes.index(SAMPLING_SIZE)
    medians = [found[(n, at)][k] for n in (2, 3, 4)]
    out["hypotheses"]["H11"] = {
        "supported": medians[0] > medians[1] > medians[2],
        "evidence": f"medians at width {at}: "
        + ", ".join(f"{m:.3f}" for m in medians)
        + "; stopped checkpoints left out: "
        + ", ".join(str(stopped.count((n, at))) for n in (2, 3, 4)),
    }
    figures["sampling"] = (
        [
            Panel(
                f"Width {at}",
                "share of regions found",
                tuple(
                    Series(f"n = {n}", slot, sizes, found[(n, at)])
                    for slot, n in enumerate((2, 3, 4))
                ),
            )
        ],
        {
            "title": "Regions found by uniform sampling",
            "xlabel": "sample size N",
            "columns": 1,
        },
    )
    out["sampling_median"] = {f"n{n}-w{w}": v for (n, w), v in found.items()}
    return lines


def to_plain(value: Any) -> Any:
    """Intervals become ``[value, low, high]``, so report.json holds only JSON types."""
    if isinstance(value, Interval):
        return [value.value, value.low, value.high]
    if isinstance(value, dict):
        return {str(k): to_plain(v) for k, v in value.items()}
    if isinstance(value, list | tuple):
        return [to_plain(v) for v in value]
    return value


def main() -> int:
    base = study_dir()
    local = base / "local"
    runs = [json.loads(p.read_text()) for p in sorted((base / "global").glob("*.json"))]
    out: Json = {"commit": COMMIT, "hypotheses": {}}
    figures: Json = {}
    body = training_table(local, out)
    body += setting_a(local, out, figures)
    body += setting_b(local, out, figures)
    body += setting_c(local, out)
    body += setting_d(local, out, figures)
    body += definitions(runs, out)
    body += sampling(runs, out, figures)
    head = ["# Study report", "", f"Runs and analysis at commit `{COMMIT}`.", ""]
    head += ["| # | Supported | Evidence |", "|---|---|---|"]
    for name in sorted(out["hypotheses"], key=lambda h: int(h[1:])):
        h = out["hypotheses"][name]
        h["supported"] = bool(h["supported"])
        head.append(f"| {name} | {'yes' if h['supported'] else 'no'} | {h['evidence']} |")
    (base / "report.md").write_text("\n".join([*head, "", *body]) + "\n", encoding="utf-8")
    write_json(base / "report.json", to_plain(out))
    plt.rcParams["svg.hashsalt"] = "mangrove"
    for stem, (panels, options) in figures.items():
        for mode_name, mode in (("light", LIGHT), ("dark", DARK)):
            banded = any(x.low is not None for panel in panels for x in panel.series)
            bands = "Bands: 95% bootstrap intervals. " if banded else ""
            fig = line_panels(panels, mode, caption=f"{bands}Commit {COMMIT[:12]}", **options)
            fig.savefig(base / f"{stem}-{mode_name}.svg", metadata={"Date": None})
            plt.close(fig)
    print("\n".join(head))
    return 0


if __name__ == "__main__":
    sys.exit(main())
