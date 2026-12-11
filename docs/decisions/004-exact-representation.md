# 004: Exact network representation, subspace restriction and exchange format (P1)

Status: proposed
Date: 2026-12-11
Depends on: 002, 003

## Context

P1 turns a trained PyTorch MLP into an exact object the oracle can work on. That covers three
pieces from decision 003:

1. **Exact weights:** every float32 parameter as the rational it already is (003, 3.1a).
2. **Subspace restriction:** the network restricted to `x0 + A·t`, `t ∈ R^P`. That is the network
   with first layer `(W1·A, W1·x0 + b1)` (003, 3.0). For the local regime with 784 inputs and width
   200, this is a 200×784 by 784×P exact product per neighbourhood, repeated for every data point
   and checkpoint. It is the main arithmetic cost of P1.
3. **Exchange format:** how exact networks and results move between Python, the Julia Polymake
   program and the external tools (002).

The tropical representation (Zhang, Naitzat, Lim) is also built in P1. With rational weights its
exponents are rational, which Lezeau et al. call tropical Puiseux polynomials.

## A. Exact matrix arithmetic

| Option | What it is | Notes |
|---|---|---|
| a. `fractions.Fraction` in nested tuples | Standard library | Simplest; slowest |
| b. `gmpy2.mpq` in nested lists | GMP rationals, Python loops | Faster scalars, still Python-level loops |
| c. `python-flint` `fmpq_mat` | FLINT exact rational matrices in C | Matrix products and solves run in C; wheels for macOS arm64 and Linux x86_64/aarch64 (0.9.0, Jul 2026) |
| d. SymPy `Matrix` | Symbolic CAS | General but slow; brings a large dependency |
| e. NumPy object arrays of `Fraction` | Vectorised syntax | Python-level speed; weak typing |

What comparable work used: TropicalNN.jl uses Julia `Rational{BigInt}`; polypart uses `Fraction`
and gmpy2 through pycddlib; Masden uses floating-point PyTorch.

An exploratory run on the restriction product (200×784 times 784×8, dyadic weights, rational
directions) gave identical results for a, b and c, with c fastest by a wide margin. A committed
benchmark under `benchmarks/` records the figures in P1.

**Choice: c behind a small internal interface.** `mangrove.exact` wraps `fmpq_mat` and converts to
`Fraction` only at the pycddlib boundary (`cdd.gmp` takes `Fraction`). The interface keeps FLINT
out of the rest of the code base, so a correctness bug can be isolated by swapping in option a,
which the test suite runs as a reference on small cases.

## B. Neighbourhood directions

The estimator (E1) uses P orthonormal random directions. Exactly orthonormal directions with
irrational entries cannot be represented in rationals, but exactly orthogonal rational matrices
exist: the Cayley transform `Q = (I − S)(I + S)^{-1}` of a skew-symmetric rational `S` is
orthogonal and rational.

| Option | Directions |
|---|---|
| a. Float orthonormal directions, rationalised after the fact | Only approximately orthogonal; the estimator and the oracle would see slightly different neighbourhoods unless both use the rationalised version |
| b. Cayley transform of a seeded rational skew-symmetric matrix, first P columns | Exactly orthonormal, exactly rational |
| c. Signed coordinate directions | Exact but not random; biased towards axes |

**Choice: b.** The float estimator is given the float values of the same rational vertices, so
both measure the same neighbourhood up to the estimator's own float evaluation. This is the
apples-to-apples comparison that the original check lacked.

## C. Exchange format

| Option | Format | Notes |
|---|---|---|
| a. JSON with rationals as `"p/q"` strings, schema-versioned | Text | Readable from any language including Julia; exact; large for big networks |
| b. safetensors (float32) plus a JSON manifest | Binary plus text | Exact for trained weights (they are float32), but cannot hold non-dyadic rationals such as restricted networks |
| c. NumPy `.npz` of numerators and denominators | Binary | Exact; Python-centric; integers can overflow int64 |
| d. ONNX | Binary | No rational type |
| e. Protocol Buffers | Binary with schema | Exact with string or bytes fields; extra tooling |

**Choice: a for exchange, plus b for checkpoints.** Trained checkpoints are stored as safetensors,
which is compact, exact for float32 and preserves the bits. Anything that crosses a process
boundary (the Polymake program, adapters, recorded results) uses versioned JSON with `"p/q"`
strings, validated by a pydantic model on the Python side and a JSON Schema file that other
languages can use. Every document records the format version, the source checkpoint hash and how
it was produced (for example, the restriction subspace).

## D. Training dependency

PyTorch 2.15.0 is used CPU-only (003, 3.9). On Linux x86_64, the default PyPI wheel pulls in the
CUDA libraries. **Choice:** pin torch to the official CPU index through `[tool.uv.sources]`, which
provides `+cpu` wheels for Linux aarch64 and x86_64, so the local image and the CI image resolve
the same build.

## Consequences

- New dependencies: `python-flint`, `torch` (CPU index), `safetensors`, `pydantic`.
- Modules for P1: `mangrove.exact` (rational matrices), `mangrove.network` (exact MLP, loading
  from PyTorch, evaluation), `mangrove.subspace` (restriction and Cayley directions),
  `mangrove.tropical` (tropical Puiseux representation, small networks), `mangrove.io` (JSON
  exchange and schema).
- Tests:
  - Exact evaluation equals a float forward pass within float error, and equals the `Fraction`
    reference implementation exactly.
  - Restriction commutes with evaluation: `N(x0 + A·t) = N_A(t)` exactly, for random `t`.
  - Cayley matrices satisfy `QᵀQ = I` exactly.
  - JSON round trips are exact.
  - The tropical form satisfies `N = F ⊘ G`, checked pointwise in exact arithmetic.
  - For one hidden layer, the Newton polytopes of F and G are the zonotopes predicted by Zhang,
    Naitzat, Lim, checked on hand-worked examples.
