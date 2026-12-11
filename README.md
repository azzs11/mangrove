# Mangrove

Exact ground truth for the linear-region structure of ReLU networks.

A ReLU network splits its input space into pieces on which it is affine. Those pieces are how the
field measures expressivity and how it describes what happens during training. There are at least
six non-equivalent definitions of a "linear region", several exact tools that have never been
checked against each other, and influential results that rest on approximate counts. Mangrove
computes the regions of a trained network in exact rational arithmetic, under each definition, and
uses that as a reference to check the existing tools and approximate measures.

Status: phase P1 done (exact representation). See [`docs/plan.md`](docs/plan.md) for the
roadmap and [`docs/decisions/`](docs/decisions/) for the design decisions.

## What works so far

- **Exact networks** (`mangrove.network`): read a trained PyTorch MLP; every parameter becomes the
  exact rational it already is; exact evaluation and activation patterns.
- **Subspace restriction** (`mangrove.subspace`): the network on a P-dimensional affine slice,
  exactly, which keeps local region counts tractable for high-dimensional inputs.
- **Tropical form** (`mangrove.tropical`): the network as a difference of two tropical
  polynomials, and their Newton polytopes.
- **Exchange format** (`mangrove.io`): JSON with `"p/q"` rationals and a generated JSON Schema.

[`docs/concepts/exact-networks.md`](docs/concepts/exact-networks.md) explains why each step is exact.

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
