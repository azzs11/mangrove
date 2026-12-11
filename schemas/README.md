# schemas

JSON Schema files for the exchange format (decision 004, C). They are generated from the pydantic
models in `mangrove.io` by `make schema`; never edit them by hand. `tests/test_io.py` fails when a
file is out of date.

| File | Describes |
|---|---|
| `network.v1.schema.json` | An exact ReLU network: layers of `"p/q"` weight matrices and bias vectors, plus provenance |
