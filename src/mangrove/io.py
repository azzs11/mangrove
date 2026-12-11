"""Exchange format for exact networks (decision 004, C).

Networks cross process boundaries (the Polymake program, external-tool adapters, recorded
results) as JSON. Every rational is a ``"p/q"`` string, never a JSON number, because JSON numbers
are read as floats by most parsers and that would silently break exactness. The JSON Schema in
``schemas/network.v1.schema.json`` is generated from :class:`NetworkDocument`, so other languages
validate against exactly what Python writes.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Annotated, Any, Literal

from pydantic import BaseModel, ConfigDict, Field, StringConstraints

from mangrove.exact import QMatrix, fraction_to_string, parse_fraction
from mangrove.network import ExactMLP, Layer

__all__ = [
    "FORMAT_VERSION",
    "LayerDocument",
    "NetworkDocument",
    "Provenance",
    "dumps",
    "json_schema",
    "load",
    "loads",
    "render_json_schema",
    "save",
]

FORMAT_VERSION = 1

RationalStr = Annotated[str, StringConstraints(pattern=r"^-?[0-9]+/[1-9][0-9]*$")]


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class LayerDocument(_Strict):
    weight: list[list[RationalStr]] = Field(description="Row-major (out, in) matrix")
    bias: list[RationalStr] = Field(description="Length out")


class Provenance(_Strict):
    source: str = Field(description="How the network was obtained, e.g. 'torch' or 'restriction'")
    checkpoint_sha256: str | None = Field(default=None, pattern=r"^[0-9a-f]{64}$")
    note: str | None = None


class NetworkDocument(_Strict):
    format: Literal["mangrove.network"] = "mangrove.network"
    version: Literal[1] = 1
    activation: Literal["relu"] = "relu"
    layers: list[LayerDocument] = Field(min_length=1)
    provenance: Provenance

    @classmethod
    def from_network(cls, net: ExactMLP, provenance: Provenance) -> NetworkDocument:
        return cls(
            layers=[
                LayerDocument(
                    weight=[[fraction_to_string(x) for x in row] for row in layer.weight.rows()],
                    bias=[fraction_to_string(x) for x in layer.bias.column_values()],
                )
                for layer in net.layers
            ],
            provenance=provenance,
        )

    def to_network(self) -> ExactMLP:
        layers = []
        for doc in self.layers:
            weight = QMatrix([[parse_fraction(x) for x in row] for row in doc.weight])
            bias = QMatrix.column(parse_fraction(x) for x in doc.bias)
            layers.append(Layer(weight, bias))
        return ExactMLP(tuple(layers))


def dumps(net: ExactMLP, provenance: Provenance) -> str:
    return NetworkDocument.from_network(net, provenance).model_dump_json()


def loads(text: str) -> tuple[ExactMLP, Provenance]:
    doc = NetworkDocument.model_validate_json(text)
    return doc.to_network(), doc.provenance


def save(path: Path, net: ExactMLP, provenance: Provenance) -> None:
    path.write_text(dumps(net, provenance), encoding="utf-8")


def load(path: Path) -> tuple[ExactMLP, Provenance]:
    return loads(path.read_text(encoding="utf-8"))


def json_schema() -> dict[str, Any]:
    return NetworkDocument.model_json_schema()


def render_json_schema() -> str:
    """The schema file's exact contents; a test keeps the committed file in sync with this."""
    return json.dumps(json_schema(), indent=2, sort_keys=True) + "\n"
