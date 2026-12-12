# scripts

Maintenance scripts, run inside the container through `make`.

| Script | Make target | Does |
|---|---|---|
| `write_schemas.py` | `make schema` | Regenerates `schemas/*.schema.json` from the pydantic models |
| `make_suite.py` | `make suite` | Writes the conformance suite of the current commit |
| `conformance_report.py` | `make conform-report` | Compares every tool result with the oracle; writes `report.json`, `report.md` and a chart |
| `region_figures.py` | `make figures` | Draws the region figures and explorer pages of the trained two-input networks |
