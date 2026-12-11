# adapters/tropicalnn

Runs TropicalNN.jl (Lezeau et al., MIT licence) on a conformance suite (decision 006).

- Pinned to commit `784f19944beb90df4f85384e7ccfdb688200251e` through `Manifest.toml`.
- `run.jl` reads every case in `/suite` whose `case.json` lists `tropicalnn`. It rebuilds the
  network with exact `Rational{BigInt}` weights and calls `linear_regions(network; mode)` with
  `OscarMode()` (exact) and with `HiGHSMode()` (floating point, default tolerance). It writes
  `/out/<case>/tropicalnn.json`.
- TropicalNN.jl's regions are cells with one affine map, joined across shared facets, on all of
  `R^n`. This is Definition 4 of Stargalla et al., so the oracle's R4 on `R^n` is the counterpart.

`make lock-tropicalnn` re-resolves `Manifest.toml` (needs network). `make conform-tropicalnn`
builds the image and runs it with no network, a read-only root and no capabilities.
