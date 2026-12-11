# scripts

Maintenance scripts, run inside the container through `make`.

| Script | Make target | Does |
|---|---|---|
| `write_schemas.py` | `make schema` | Regenerates `schemas/*.schema.json` from the pydantic models |
