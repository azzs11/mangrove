"""Run SplineCam on every conformance case that asks for it (decision 006).

Input:  /suite/<case>/{case.json, network.json}
Output: /out/<case>/splinecam.json

SplineCam partitions a 2D polygon in input space into the network's activation regions. The
polygon is the case's square slice {origin + D t : t ∈ [-h, h]^2}. For each region it returns
the vertex cycle in SplineCam's own 2D coordinates; the adapter maps every vertex back to input
space with SplineCam's projection T and reports the vertex mean, which lies inside the region
because regions are convex. The oracle then decides, exactly, which activation region each mean
lies in.

Shims, applied in this process before SplineCam is imported; SplineCam's files are not
modified:

- CPU: its compute path calls ``.cuda()`` and defaults ``device='cuda'``; both go to the CPU.
- TorchScript: it decorates plain functions with ``@torch.jit.script``, which current PyTorch
  rejects at import (untyped default arguments). The decorator is replaced by the identity.
  TorchScript compiles the same Python, so this changes speed, not results.
"""

from __future__ import annotations

import inspect
import json
import multiprocessing as mp
import os
import sys
import time
import traceback
from fractions import Fraction
from pathlib import Path
from queue import Empty
from typing import Any

import torch

TIME_LIMIT = float(os.environ.get("CASE_TIME_LIMIT", "600"))


def _cpu(device: Any) -> Any:
    if isinstance(device, str) and device.startswith("cuda"):
        return "cpu"
    if isinstance(device, torch.device) and device.type == "cuda":
        return torch.device("cpu")
    return device


def _on_cpu(fn: Any) -> Any:
    def wrapper(*args: Any, **kwargs: Any) -> Any:
        if "device" in kwargs:
            kwargs["device"] = _cpu(kwargs["device"])
        return fn(*args, **kwargs)

    return wrapper


def install_cpu_shim() -> None:
    torch.jit.script = lambda fn=None, *a, **k: fn  # type: ignore[assignment]
    torch.Tensor.cuda = lambda self, *a, **k: self  # type: ignore[method-assign]
    torch.nn.Module.cuda = lambda self, *a, **k: self  # type: ignore[method-assign]
    # SplineCam passes device="cuda" explicitly at call sites; device choice reaches tensors
    # only through Tensor.to and the device= keyword of the factories below.
    original_to = torch.Tensor.to

    def to(self: torch.Tensor, *args: Any, **kwargs: Any) -> torch.Tensor:
        args = tuple(_cpu(a) for a in args)
        if "device" in kwargs:
            kwargs["device"] = _cpu(kwargs["device"])
        return original_to(self, *args, **kwargs)

    torch.Tensor.to = to  # type: ignore[method-assign]
    for name in (
        "zeros",
        "ones",
        "empty",
        "full",
        "eye",
        "arange",
        "tensor",
        "rand",
        "randn",
        "zeros_like",
        "ones_like",
        "empty_like",
    ):
        setattr(torch, name, _on_cpu(getattr(torch, name)))
    import splinecam  # noqa: PLC0415

    for module in (splinecam.compute, splinecam.graph, splinecam.utils, splinecam.wrappers):
        for obj in list(vars(module).values()):
            targets = [obj]
            if inspect.isclass(obj):
                targets = [v for v in vars(obj).values() if inspect.isfunction(v)]
            for fn in targets:
                if not inspect.isfunction(fn):
                    continue
                if fn.__defaults__:
                    fn.__defaults__ = tuple("cpu" if d == "cuda" else d for d in fn.__defaults__)
                if fn.__kwdefaults__:
                    fn.__kwdefaults__ = {
                        k: "cpu" if v == "cuda" else v for k, v in fn.__kwdefaults__.items()
                    }


def parse_q(s: str) -> Fraction:
    p, q = s.split("/")
    return Fraction(int(p), int(q))


def build_model(doc: dict[str, Any]) -> torch.nn.Sequential:
    layers: list[torch.nn.Module] = []
    for k, layer in enumerate(doc["layers"]):
        w = [[float(parse_q(v)) for v in row] for row in layer["weight"]]
        b = [float(parse_q(v)) for v in layer["bias"]]
        lin = torch.nn.Linear(len(w[0]), len(w), dtype=torch.float64)
        with torch.no_grad():
            lin.weight.copy_(torch.tensor(w, dtype=torch.float64))
            lin.bias.copy_(torch.tensor(b, dtype=torch.float64))
        layers.append(lin)
        if k < len(doc["layers"]) - 1:
            layers.append(torch.nn.ReLU())
    return torch.nn.Sequential(*layers).eval()


def slice_polygon(spec: dict[str, Any]) -> torch.Tensor:
    s = spec["slice"]
    origin = torch.tensor([float(parse_q(v)) for v in s["origin"]], dtype=torch.float64)
    d = torch.tensor(
        [[float(parse_q(v)) for v in row] for row in s["directions"]], dtype=torch.float64
    )
    h = float(parse_q(s["half_width"]))
    corners = [(-h, -h), (h, -h), (h, h), (-h, h), (-h, -h)]  # closed, as SplineCam expects
    return torch.stack([origin + d @ torch.tensor(c, dtype=torch.float64) for c in corners])


def compute(case_dir: str, queue: mp.Queue) -> None:  # type: ignore[type-arg]
    try:
        install_cpu_shim()
        import splinecam as sc  # noqa: PLC0415

        spec = json.loads((Path(case_dir) / "case.json").read_text())
        doc = json.loads((Path(case_dir) / "network.json").read_text())
        model = build_model(doc)
        domain = slice_polygon(spec)
        t_mat = sc.utils.get_proj_mat(domain)
        nn = sc.wrappers.model_wrapper(
            model, input_shape=(spec["input_dim"],), T=t_mat, dtype=torch.float64, device="cpu"
        )
        verified = bool(nn.verify())
        t0 = time.perf_counter()
        cycles, _, _ = sc.compute.get_partitions_with_db(domain, t_mat, nn)
        seconds = time.perf_counter() - t0
        regions = []
        for cyc in cycles:
            uv = torch.as_tensor(cyc, dtype=torch.float64)
            if len(uv) > 1 and torch.allclose(uv[0], uv[-1], rtol=0, atol=1e-12):
                uv = uv[:-1]  # a closed cycle repeats its first vertex
            x = (t_mat[:, :-1] @ uv.T + t_mat[:, -1:]).T
            area = 0.5 * float(
                torch.sum(
                    uv[:, 0] * torch.roll(uv[:, 1], -1) - torch.roll(uv[:, 0], -1) * uv[:, 1]
                ).abs()
            )
            regions.append({"mean": x.mean(0).tolist(), "area": area, "vertices": len(uv)})
        queue.put(
            {
                "status": "ok",
                "count": len(regions),
                "regions": regions,
                "verify": verified,
                "seconds": seconds,
            }
        )
    except Exception as exc:
        trace = traceback.format_exc(limit=-4)
        queue.put(
            {
                "status": "error",
                "error": f"{type(exc).__name__}: {exc}"[:500],
                "traceback": trace[-3000:],
            }
        )


def await_result(proc: Any, queue: Any, t0: float) -> dict[str, Any]:
    """Read the child's result before joining it: a large result fills the pipe, and a child
    blocked on writing never exits, so joining first would turn every big case into a timeout."""
    while time.perf_counter() - t0 < TIME_LIMIT:
        try:
            result: dict[str, Any] = queue.get(timeout=1.0)
        except Empty:
            if not proc.is_alive() and queue.empty():
                return {"status": "error", "error": f"exited with code {proc.exitcode}"}
            continue
        proc.join(10)
        return result
    proc.kill()
    proc.join()
    return {"status": "timeout", "seconds": time.perf_counter() - t0}


def main() -> int:
    ctx = mp.get_context("fork")
    for case_dir in sorted(p for p in Path("/suite").iterdir() if (p / "case.json").is_file()):
        spec = json.loads((case_dir / "case.json").read_text())
        if "splinecam" not in spec["tools"]:
            continue
        queue: mp.Queue = ctx.Queue()  # type: ignore[type-arg]
        proc = ctx.Process(target=compute, args=(str(case_dir), queue))
        t0 = time.perf_counter()
        proc.start()
        run = await_result(proc, queue, t0)
        out = {
            "tool": "splinecam",
            "revision": os.environ.get("SPLINECAM_REVISION", "unknown"),
            "torch": torch.__version__,
            "case": case_dir.name,
            "time_limit_seconds": TIME_LIMIT,
            "runs": [{"mode": "float64", **run}],
        }
        (Path("/out") / case_dir.name).mkdir(parents=True, exist_ok=True)
        (Path("/out") / case_dir.name / "splinecam.json").write_text(json.dumps(out, indent=1))
        print(case_dir.name, run.get("count", run["status"]), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
