# adapters/splinecam

Runs SplineCam (Humayun et al., CVPR 2023; MIT licence) on a conformance suite (decision 006).

- Pinned to commit `8b1bea1067ed4161b058f60bf7a820cc2091bbc3`. The source tarball is checked by
  SHA-256 at build time, and the conda environment by `explicit-linux-aarch64.txt` (URLs and
  MD5 hashes; `make lock-splinecam` regenerates it from `environment.yml`).
- The network is evaluated in float64. The slice is the square
  `{origin + D t : t ∈ [-h, h]^2}` from `case.json`, given to SplineCam as a closed polygon in
  input space.
- Each region's vertex mean is mapped back to input space with SplineCam's own projection and
  reported, together with the region's area. The oracle identifies the region by its exact
  activation pattern at that point.

Shims, applied in the adapter's process before SplineCam is imported (its files are not edited):

| Shim | Why | Effect on results |
|---|---|---|
| `.cuda()` and `device="cuda"` redirected to the CPU | The compute path assumes a GPU | None; same arithmetic in float64 |
| `@torch.jit.script` replaced by the identity | Current PyTorch rejects SplineCam's untyped defaults at import | None; TorchScript compiles the same Python |

SplineCam pins PyTorch 1.12 and graph-tool 2.45 for Python 3.8. Neither is built for
linux-aarch64, so the adapter uses PyTorch 2.15 and graph-tool 2.98. Any disagreement is
therefore reported against these versions.
