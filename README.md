# Mangrove

Exact ground truth for the linear-region structure of ReLU networks.

A ReLU network splits its input space into pieces on which it is affine. Those pieces are how the
field measures expressivity and how it describes what happens during training. There are at least
six non-equivalent definitions of a "linear region", several exact tools that have never been
checked against each other, and influential results that rest on approximate counts. Mangrove
computes the regions of a trained network in exact rational arithmetic, under each definition, and
uses that as a reference to check the existing tools and approximate measures.

Status: phase P2 done (exact region counts); P3 (conformance with external tools) in progress. See [`docs/plan.md`](docs/plan.md) for the roadmap
and [`docs/decisions/`](docs/decisions/) for the design decisions.

## What works so far

- **Exact networks** (`mangrove.network`): read a trained PyTorch MLP; every parameter becomes the
  exact rational it already is; exact evaluation and activation patterns.
- **Subspace restriction** (`mangrove.subspace`): the network on a P-dimensional affine slice,
  exactly, which keeps local region counts tractable for high-dimensional inputs.
- **Tropical form** (`mangrove.tropical`): the network as a difference of two tropical
  polynomials, and their Newton polytopes.
- **Certified counts** (`mangrove.certificate`): a proof of the number of regions that a small
  standalone program checks with the Python standard library only.
- **Tropical objects** (`mangrove.dual`): the monomials that matter, read off the activation
  regions without the exponential expansion; dual subdivisions, tropical curves and the decision
  boundary.
- **Exchange format** (`mangrove.io`): JSON with `"p/q"` rationals and a generated JSON Schema.
- **Exact region counts** (`mangrove.regions`): every activation region on a box, on all of
  `R^n`, or on a local ℓ1 ball, and counts under five of the six linear-region definitions of
  Stargalla, Hertrich and Reichman (2025), with bounds for the sixth.

[`docs/concepts/exact-networks.md`](docs/concepts/exact-networks.md) explains why each step is exact.
[`docs/concepts/regions.md`](docs/concepts/regions.md) explains how regions are enumerated and counted.
[`docs/concepts/conformance.md`](docs/concepts/conformance.md) explains how other tools are checked against them.
[`docs/concepts/phantom-edges.md`](docs/concepts/phantom-edges.md) explains the region figure, and where activation regions and linear regions part.
[`docs/concepts/tropical-objects.md`](docs/concepts/tropical-objects.md) explains the Newton polygon, its dual subdivision and the decision boundary.

## Development

Everything runs in a container; the only host requirements are Docker and `make`.

```sh
make build      # build the development image
make check      # lint, strict type check and tests, as CI runs them
make shell      # interactive shell in the container
make clean-env  # remove the images and containers again
```

The container mounts only this repository, runs without network access, as a non-root user, with
4 CPUs and 6 GB of memory. See [decision 001](docs/decisions/001-dev-environment.md) for why.

## Layout

| Path | Contents |
|---|---|
| `src/mangrove/` | The library |
| `tests/` | Test suite |
| `docs/` | Plan, concepts, decision records and literature survey |
| `schemas/` | JSON Schema of the exchange format (generated) |
| `benchmarks/` | Timing scripts; results go to `runs/` with the commit that produced them |
| `scripts/` | Maintenance scripts run through `make` |
| `checker/` | Standalone program that checks certified region counts |
| `adapters/` | One container per external tool for the conformance harness |

## Licence

Mangrove's source is under the [Apache License 2.0](LICENSE). It depends on `pycddlib`, which is
GPL-2.0-or-later, so a distribution that includes both falls under the GPL.
`adapters/canonicalpoly` is a separate program under GPL-3.0-or-later
([decision 009](docs/decisions/009-licence-and-name.md)).
