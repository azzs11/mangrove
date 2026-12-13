# adapters/abcrown

Sits the verifier exam (`docs/study/verifiers.md`) with α,β-CROWN at commit `f017550` (BSD-3-Clause),
on CPU, one process per question as in VNN-COMP's `run_instance.sh`, 60 seconds each.

**Setting.** `config.yaml` keeps the tool's defaults except the device: complete branch and bound,
with no MIP step, so no Gurobi licence is involved. The environment is the tool's own `uv.lock`
with its CPU extra, installed at a fixed commit with its `auto_LiRPA` submodule. The image is
linux/amd64, because the locked `vnnlib` 1.0.2 publishes no wheel or source for linux/arm64; on
Apple silicon it runs under emulation, which is slower and computes what a native x86-64 machine would.

**Reading the answers.** The first line of the results file is `unsat` (the property holds),
`sat` (violated) or `timeout`. After `sat` the file holds the counterexample as `(X_i value)`
pairs; the values are read as exact decimals and the grader evaluates the network at that point
in rational arithmetic. A `sat` without a readable point is graded as a wrong answer.

`make exam-abcrown` builds the image, runs every question that has no result yet, and grades.
