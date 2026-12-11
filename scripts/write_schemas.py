"""Write the JSON Schema files for the exchange format from the pydantic models.

The committed files are what non-Python consumers (the Polymake program, adapters) validate
against; `tests/test_io.py` fails if they drift from the models.
"""

from pathlib import Path

from mangrove.io import render_json_schema

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    out = ROOT / "schemas" / "network.v1.schema.json"
    out.parent.mkdir(exist_ok=True)
    out.write_text(render_json_schema(), encoding="utf-8")
    print(f"wrote {out.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
