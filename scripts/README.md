# scripts

Maintenance scripts, run inside the container through `make`.

| Script | Make target | Does |
|---|---|---|
| `write_schemas.py` | `make schema` | Regenerates `schemas/*.schema.json` from the pydantic models |
| `make_suite.py` | `make suite` | Writes the conformance suite of the current commit |
| `conformance_report.py` | `make conform-report` | Compares every tool result with the oracle; writes `report.json`, `report.md` and a chart |
| `region_figures.py` | `make figures` | Draws the region figures and explorer pages of the trained two-input networks |
| `film_check.py` | `make films` | Films the motion between checkpoints of trained two-input networks and checks every interval against the enumerator |
| `checkpoint_films.py` | `make checkpoints`, `make checkpoints-report` | Films every training step of the two-input networks and measures what checkpoint schedules miss |
| `rounding_study.py` | `make rounding`, `make rounding-report` | Rounds the two-input networks to 8 down to 2 bits and measures the exact area of disagreement and the region changes |
| `verifier_exam.py` | `make exam` | Writes the verifier exam (ONNX networks, VNN-LIB questions, exact answers) and grades a verifier's answers |
| `tropical_objects.py` | `make tropical` | Irredundant tropical forms, dual subdivisions and figures of the trained two-input networks |
| `fetch_data.py` | `make data` | Downloads MNIST and banknote authentication and checks their hashes |
| `study_global.py`, `study_local.py` | `make study` | Run the study of `docs/study/protocol.md`; need a clean commit, resume when interrupted |
| `study_report.py` | `make study-report` | The analysis fixed in the protocol: verdicts, tables and figures |
| `record_site.mjs` | (on the host, see the file) | Works the built site like a visitor in headless Chrome, checks that it responds, and takes pictures |
| `recording.py` | `make recording` | Turns those pictures into the README's images |
| `study_common.py` | | Output folder, commit check and worker pool shared by the three above |
