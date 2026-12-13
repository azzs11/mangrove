# 009: Licence and distribution name

Status: accepted (2026-12-13)
Date: 2026-12-13
Depends on: 005 (`cdd.gmp` as the exact engine), 006 (canonicalpoly kept in its own program)

## Context

A repository without a licence cannot be reused by anyone. The name `mangrove` on PyPI belongs to a
PostgreSQL extension manager.

One fact limits the licence. `pycddlib`, which every exact path imports, is GPL-2.0-or-later.
Mangrove's own source may carry any licence compatible with the GPL, but a distribution that
combines it with `pycddlib` is covered by the GPL as a whole.

## Options

| # | Licence of Mangrove's source | Compatible with `pycddlib` | Code reusable without `pycddlib` | Patent grant |
|---|---|---|---|---|
| a | **Apache-2.0** | Yes, through GPL-3.0 | Yes, permissively | Yes |
| b | MIT | Yes | Yes, permissively | No |
| c | GPL-3.0-or-later | Yes | Under the GPL only | Yes |
| d | Apache-2.0, after replacing `pycddlib` | Not needed | Yes | Yes |

## What comparable work did

SplineCam, TropicalNN.jl, AffineLens and parx are MIT. canonicalpoly is GPL-3.0. polypart is MIT and
depends on `pycddlib`, as option b would.

## Choice

**Apache-2.0 for the source, and `mangrove-tropical` as the distribution name.** The import name stays
`mangrove`.

- The README says that the installed combination with `pycddlib` falls under the GPL.
- `adapters/canonicalpoly` stays GPL-3.0-or-later; it is a separate program.
- Option d would need another exact LP and double-description engine, and a new validation of every
  count. Nothing so far calls for it.

## Consequences

- Installing both `mangrove-tropical` and the unrelated `mangrove` in one environment could clash,
  because both may provide a package called `mangrove`. The README says so at release.
- The name was free on PyPI on 2026-12-13. It is not reserved until the first upload.

## Sources

- pycddlib 3.0.2, licence classifier: https://pypi.org/project/pycddlib/
- Apache-2.0 and GPL-3.0: https://www.apache.org/licenses/GPL-compatibility.html
