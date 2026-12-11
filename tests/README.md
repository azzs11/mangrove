# tests

Run with `make test` (inside the container).

| File | What it checks |
|---|---|
| `test_environment.py` | The toolchain provides the exact arithmetic the oracle relies on: float32 weights are exact dyadic rationals, and `cdd.gmp` solves LPs in exact rationals |

Property-based tests use Hypothesis; its example database is kept in `.hypothesis/` (gitignored).
