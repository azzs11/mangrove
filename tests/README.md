# tests

Run with `make test` (inside the container).

| File | What it checks |
|---|---|
| `_reference.py` | Not a test: pure-`Fraction` reference implementations and Hypothesis strategies. The library uses FLINT; agreement with these naive versions is the evidence that neither has an arithmetic bug |
| `test_environment.py` | The toolchain provides exact arithmetic: float32 values are exact dyadic rationals, and `cdd.gmp` solves LPs exactly |
| `test_exact.py` | `QMatrix` against the reference; float rejection; exact float conversion; `"p/q"` parsing |
| `test_network.py` | Parameters read from PyTorch are exactly the stored values; exact forward pass equals the reference exactly and a float64 pass to rounding; activation-pattern convention; structure validation |
| `test_subspace.py` | Restriction commutes with evaluation and activation patterns exactly; directions are reproducible, dyadic and orthonormal to float precision; neighbourhood vertices map to `±r e_p` |
| `test_tropical.py` | `N = F − G` exactly at random points for several architectures; a hand-worked example; one-hidden-layer Newton polytopes equal independently built zonotopes; term budget |
| `test_io.py` | JSON round trips are exact (including non-dyadic rationals); rationals are never JSON numbers; malformed documents are rejected; the committed schema is current |
| `test_certificate.py` | The standalone checker confirms the oracle's counts on degenerate, random and trained networks, and rejects altered certificates |
| `test_lab.py`, `lab.test.mjs` | The browser lab's region counts equal the exact oracle's on the networks of `fixtures/lab.json` (`node tests/lab.test.mjs` for the JavaScript side) |

Property-based tests use Hypothesis; its example database lives in `.hypothesis/` (gitignored).
