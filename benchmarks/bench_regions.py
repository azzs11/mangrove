"""Cost of the exact region oracle on trained networks (decision 005).

Trains small ReLU MLPs on two moons and two circles, then counts their regions exactly on the box
[-1, 1]^2 (decision 003, 3.3 a). Inputs are min–max scaled with the training split's extremes.
Records LP solves and wall time per network. This measures how far exact counting reaches in the
global regime. It is not the study: the counts are kept so they can be recomputed and compared
later, but they are not a finding.

Every network is trained deterministically on the CPU and its weights are saved, so any count can
be recomputed from the file without retraining. A network whose enumeration exceeds the time limit
is recorded as a tractability limit, not dropped.

Output: runs/benchmarks/regions-<timestamp>.json and regions-<timestamp>/<name>.safetensors
"""

from __future__ import annotations

import json
import os
import platform
import time
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from pathlib import Path

import torch
from safetensors.torch import save_file

from mangrove.network import ExactMLP
from mangrove.regions import Domain, TractabilityLimit, count_regions
from mangrove.training import ToyData, accuracy, build_mlp, toy_dataset, train

ROOT = Path(__file__).resolve().parents[1]


@dataclass(frozen=True)
class Config:
    datasets: tuple[str, ...] = ("moons", "circles")
    data: ToyData = field(default_factory=ToyData)
    widths: tuple[int, ...] = (4, 8, 16, 32)
    depths: tuple[int, ...] = (1, 2, 3)
    seeds: tuple[int, ...] = (0,)
    steps: int = 2000
    learning_rate: float = 1e-2
    time_limit_seconds: float = 300.0


CONFIG = Config()


def main() -> None:
    torch.use_deterministic_algorithms(True)
    torch.set_num_threads(1)
    timestamp = datetime.now(UTC).isoformat(timespec="seconds")
    stem = f"regions-{timestamp.replace(':', '')}"
    out_dir = ROOT / "runs" / "benchmarks"
    weights_dir = out_dir / stem
    weights_dir.mkdir(parents=True, exist_ok=True)

    results = []
    for dataset in CONFIG.datasets:
        for seed in CONFIG.seeds:
            x_tr, x_te, y_tr, y_te = toy_dataset(dataset, seed, CONFIG.data)
            for depth in CONFIG.depths:
                for width in CONFIG.widths:
                    name = f"{dataset}-d{depth}-w{width}-s{seed}"
                    torch.manual_seed(seed)
                    model = train(
                        build_mlp(2, width, depth),
                        x_tr,
                        y_tr,
                        steps=CONFIG.steps,
                        learning_rate=CONFIG.learning_rate,
                    )
                    save_file(dict(model.state_dict()), str(weights_dir / f"{name}.safetensors"))
                    entry: dict[str, object] = {
                        "name": name,
                        "dataset": dataset,
                        "seed": seed,
                        "depth": depth,
                        "width": width,
                        "train_accuracy": accuracy(model, x_tr, y_tr),
                        "test_accuracy": accuracy(model, x_te, y_te),
                    }
                    net = ExactMLP.from_torch(model)
                    t0 = time.perf_counter()
                    try:
                        c = count_regions(net, Domain.box(2), time_limit=CONFIG.time_limit_seconds)
                    except TractabilityLimit as exc:
                        entry |= {"status": "limit", "reason": str(exc)}
                    else:
                        entry |= {
                            "status": "ok",
                            "r1": c.r1,
                            "r2": c.r2,
                            "r3_bounds": c.r3_bounds,
                            "r4": c.r4,
                            "r5": c.r5,
                            "r6": c.r6,
                            "lp_count": c.lp_count,
                            "enumeration_seconds": c.seconds,
                        }
                    entry["total_seconds"] = time.perf_counter() - t0
                    results.append(entry)
                    print(json.dumps(entry), flush=True)

    record = {
        "benchmark": "regions",
        "commit": os.environ.get("MANGROVE_COMMIT", "unknown"),
        "timestamp": timestamp,
        "machine": platform.machine(),
        "python": platform.python_version(),
        "torch": torch.__version__,
        "config": asdict(CONFIG),
        "weights": str(weights_dir.relative_to(ROOT)),
        "results": results,
    }
    out = out_dir / f"{stem}.json"
    out.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    print(out.relative_to(ROOT))


if __name__ == "__main__":
    main()
