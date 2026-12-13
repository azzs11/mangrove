"""Shared by the study scripts: where results go, and which code may produce them."""

from __future__ import annotations

import json
import os
import sys
from collections.abc import Callable, Iterable
from multiprocessing import get_context
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
COMMIT = os.environ.get("MANGROVE_COMMIT", "unknown")
WORKERS = int(os.environ.get("STUDY_WORKERS", "6"))
# A smoke run exercises every step on a tiny configuration with the pilot seed. Its output goes
# to its own folder and is never a result.
SMOKE = os.environ.get("STUDY_SMOKE", "") == "1"
PILOT_SEED = 100
SAFETY_SECONDS = 900.0  # protocol, "Limits and censoring"


def study_dir() -> Path:
    """runs/study/<commit>, refusing uncommitted code: the protocol ties results to a commit."""
    if SMOKE:
        return ROOT / "runs" / "study" / "smoke"
    if COMMIT == "unknown" or COMMIT.endswith("-dirty"):
        sys.exit(f"study runs need a clean commit, got {COMMIT!r}; STUDY_SMOKE=1 for a trial")
    return ROOT / "runs" / "study" / COMMIT


def write_json(path: Path, content: Any) -> None:
    """Write through a temporary file, so an interrupted run leaves no half-written result."""
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_suffix(".partial")
    partial.write_text(json.dumps(content) + "\n", encoding="utf-8")
    partial.replace(path)


def run_jobs[J](work: Callable[[J], str], jobs: Iterable[J]) -> None:
    """Run independent jobs on a pool of fresh processes, printing each one's line as it ends."""
    pending = list(jobs)
    print(f"{len(pending)} jobs on {WORKERS} workers", flush=True)
    with get_context("spawn").Pool(WORKERS, maxtasksperchild=20) as pool:
        for i, line in enumerate(pool.imap_unordered(work, pending), start=1):
            print(f"[{i}/{len(pending)}] {line}", flush=True)
