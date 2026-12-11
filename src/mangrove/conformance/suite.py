"""The conformance suite: one directory per case, read by every adapter (decision 006).

A case is ``<suite>/<name>/network.json`` (the exact network, format ``mangrove.network``) and
``<suite>/<name>/case.json`` (which tools apply, and the 2D slice for tools that only work in the
plane). Everything is exact: the slice's origin, directions and half-width are ``"p/q"`` strings.
"""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from mangrove import io
from mangrove.exact import QMatrix, fraction_to_string, parse_fraction
from mangrove.network import ExactMLP
from mangrove.regions import Domain
from mangrove.subspace import restrict

__all__ = ["TOOLS", "Case", "Slice", "iter_suite", "read_case", "write_case"]

type Tool = Literal["tropicalnn", "splinecam", "canonicalpoly"]
TOOLS: tuple[Tool, ...] = ("tropicalnn", "splinecam", "canonicalpoly")
type Kind = Literal["hand", "random", "trained"]

_RationalStr = io.RationalStr


@dataclass(frozen=True, slots=True)
class Slice:
    """The square ``{origin + D t : t ∈ [-h, h]^2}``, with ``D`` an n×2 matrix of full rank."""

    origin: tuple[Fraction, ...]
    directions: QMatrix
    half_width: Fraction

    def network_on_slice(self, net: ExactMLP) -> ExactMLP:
        """The 2-input network ``t ↦ net(origin + D t)`` (decision 004)."""
        return restrict(net, self.origin, self.directions)

    def domain(self) -> Domain:
        return Domain.box(2, -self.half_width, self.half_width)


@dataclass(frozen=True, slots=True)
class Case:
    name: str
    kind: Kind
    network: ExactMLP
    provenance: io.Provenance
    tools: tuple[Tool, ...]
    slice: Slice


class _SliceDocument(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)
    origin: list[_RationalStr]
    directions: list[list[_RationalStr]] = Field(description="n rows of 2 entries")
    half_width: _RationalStr


class _CaseDocument(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)
    format: Literal["mangrove.case"] = "mangrove.case"
    version: Literal[1] = 1
    name: str = Field(pattern=r"^[a-z0-9][a-z0-9_.-]*$")
    kind: Kind
    input_dim: int
    tools: list[Tool]
    slice: _SliceDocument


def write_case(root: Path, case: Case) -> Path:
    directory = root / case.name
    directory.mkdir(parents=True, exist_ok=False)
    io.save(directory / "network.json", case.network, case.provenance)
    s = case.slice
    doc = _CaseDocument(
        name=case.name,
        kind=case.kind,
        input_dim=case.network.input_dim,
        tools=list(case.tools),
        slice=_SliceDocument(
            origin=[fraction_to_string(v) for v in s.origin],
            directions=[[fraction_to_string(v) for v in row] for row in s.directions.rows()],
            half_width=fraction_to_string(s.half_width),
        ),
    )
    (directory / "case.json").write_text(doc.model_dump_json(indent=1) + "\n", encoding="utf-8")
    return directory


def read_case(directory: Path) -> Case:
    doc = _CaseDocument.model_validate_json((directory / "case.json").read_text(encoding="utf-8"))
    net, provenance = io.load(directory / "network.json")
    if net.input_dim != doc.input_dim:
        raise ValueError(f"{directory}: network input dimension does not match case.json")
    s = doc.slice
    return Case(
        name=doc.name,
        kind=doc.kind,
        network=net,
        provenance=provenance,
        tools=tuple(doc.tools),
        slice=Slice(
            origin=tuple(parse_fraction(v) for v in s.origin),
            directions=QMatrix([[parse_fraction(v) for v in row] for row in s.directions]),
            half_width=parse_fraction(s.half_width),
        ),
    )


def iter_suite(root: Path) -> Iterator[Case]:
    for directory in sorted(p for p in root.iterdir() if (p / "case.json").is_file()):
        yield read_case(directory)
