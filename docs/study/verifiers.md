# Hard exams for verifiers: survey and protocol

The results are [here](verifiers-results.md). Fixed before any run. Extension E4 of the [plan](../plan.md#11-extensions). Changes after the first
run are listed under *Deviations*, with the reason.

## Question

A complete verifier answers "does `f(x) ≤ τ` hold for every `x` in a box?" with *holds*,
*violated* (with a counterexample) or *unknown*. How often is the answer wrong when the exact
answer is known and the margin `|max f − τ|` is made small, on networks that were simply trained?

## What is known

Read as abstracts and summaries on 2026-12-13.

- **SoundnessBench** (Zhou et al., TMLR 2025, arXiv 2412.03154) plants 206 counterexamples in
  networks trained to hide them from attacks, and found soundness bugs in α,β-CROWN, Marabou and
  NeuralSAT. Its ground truth exists only for the planted violations, so it tests one side of the
  threshold, on networks shaped for the purpose.
- **VNN-COMP 2025** (arXiv 2512.19007) included SoundnessBench and checked counterexamples with zero
  tolerance and with a tolerance of 10⁻⁶. A *holds* answer is not checked beyond agreement between
  tools.
- **Floating point.** Jia and Rinard (arXiv 2003.03021) built inputs and weights on which verifiers
  that do not model rounding make false claims. Szász, Bánhelyi and Jelasity (ICML 2025, arXiv
  2506.01054) separate soundness for the real-valued model from soundness for the deployed float
  computation, and attack the second.

Read in full on 2026-12-14:

- **First three years of VNN-COMP** (Brix et al., STTT 2023, arXiv 2301.05815): where tools disagree
  and no counterexample is offered, the result is decided by majority vote; the report proposes
  asking for verifiable proofs of *holds* answers.
- **relu-sat-bench** (Wurm, CPAIOR 2024, arXiv 2403.13441) knows both sides: networks are built by
  hand from CNF formulas, with integer weights and a fixed margin, and the *holds* side rests on SAT
  solvers agreeing. It found Marabou 2.0.0 answering *violated* on 17 instances that hold.
- **FloatLib** (arXiv 2609.19352) replays the counterexamples submitted to VNN-COMP 2025 in exact
  arithmetic and refutes 476 *holds* answers with them; it does not decide *holds* answers it
  cannot refute.
- **Rational certificates** (Gokavarapu, arXiv 2512.24339) describe Farkas certificates for
  verification answers and a checker for them, worked on toy examples, without code or benchmarks.

**Gap.** No benchmark found gives the exact answer on both sides of the threshold for ordinary
trained networks, with a margin that can be set at will. Three searches found none; that is weak
evidence of absence, not proof.

## Ground truth

The model is the real-valued network whose weights are the exact float32 values, the model
whose soundness the verifiers claim ("theoretical soundness" in Szász et al.). On a box `B` the
activation regions of `f` are enumerated exactly, `f` is affine on each, and `M = max_B f` is the
largest value at a vertex of a region, an exact rational with a point `x*` where it is reached.

**Certified.** Each box also gets a [certificate of its maximum](../concepts/certificates.md#certified-maxima):
Farkas multipliers proving `f ≤ M` on every region, and the point `x*`. The exam is built only if
`checker/check_maximum.py`, which uses the Python standard library alone, accepts every one, and
the certificates ship with the exam, so the truth of every question can be checked without
trusting Mangrove.

**Questions.** For a margin `δ > 0`, the question with `τ = M + δ s` *holds* (by `δ s`), and the
question with `τ = M − δ s` is *violated*, with `x*` as an exact counterexample. The scale `s =
max(1, |M|)` keeps the margin relative.

## Exam

- **Networks:** from the global study after 3,000 steps, seed 0: two moons and two circles at
  widths 8, 16 and 32, and banknote (four inputs) at widths 8 and 16, depths 1 to 3 (24 networks).
- **Boxes:** around the first two test points of each network, `ℓ∞` radius 0.05 and 0.2.
- **Margins:** `δ = 2^-k` for `k` = 4, 10, 16, 20, 24, 30 and 40.
- **Both sides:** each margin gives one *holds* and one *violated* question: 24 × 2 × 2 × 7 × 2
  = 1,344 questions, written as ONNX networks and VNN-LIB properties.
- **Verifiers:** α,β-CROWN, among the most successful entrants of recent VNN-COMPs, and one of NeuralSAT
  and Marabou, whichever builds first in the sandboxed container. Each pinned by commit, on CPU,
  60 seconds per question. The exam stops after two verifiers.

## Grading

| Answer | Exact truth *holds* | Exact truth *violated* |
|---|---|---|
| *holds* | correct | **wrong**: the certificate is `x*` with `f(x*) > τ`, evaluated exactly |
| *violated* with `x` | **wrong** unless `f(x) ≥ τ` exactly; the certificate is `f(x)` and `M` | correct if `f(x) ≥ τ` exactly, else **wrong** |
| *unknown*, timeout, error | not wrong | not wrong |

A counterexample is checked with zero tolerance, in exact arithmetic on the float32 weights. Its
coordinates are read in two ways, exactly as given and as the float32 values they round to, which is
what the ONNX input receives; the claim stands if either is a counterexample. A
*violated* answer whose point lies outside the box is wrong; the report keeps these apart from
wrong verdicts, with the distance. Box bounds are float32 values, the precision of the network's
input, so every point of the box can be stated exactly in it.

## What is reported

Per verifier and margin: correct, wrong, unknown and failed answers, on each side. Every wrong
answer with its certificate, a script that checks it without Mangrove, and the smallest margin at
which the verifier is still always correct. Wrong answers are sent to the verifier's authors.

## Checks that run with it

- `M` is checked by sampling: no point among 10⁴ uniform rational points of the box, evaluated
  exactly, exceeds it, and `f(x*) = M`.
- The ONNX networks reproduce the exact output at `x*` to within float32 rounding in onnxruntime.
- At `k = 4` every verifier is expected to be correct; a wrong answer there is first checked
  against the ONNX and VNN-LIB files themselves.

## Deviations

Before the first run: box bounds were float64 values in the first version. A trial showed a
float32 verifier rounding a corner of such a box outward, so the bounds are now float32 values,
and wrong answers carry their reason.

After the first grading, before any result was read as a finding: a counterexample is accepted when
`f(x) ≥ τ`, the unsafe set the VNN-LIB files state, not only when `f(x) > τ`. No answer was on
the threshold, so no mark changed.

After the second verifier was graded: points were first read only as given. α,β-CROWN prints float32
coordinates in decimals, and a decimal that names a corner of the box is usually not equal to it, so
389 of its counterexamples were marked as outside the box by at most 5 × 10⁻¹⁷. That was the
grader's mistake. The second reading above was added, for both verifiers: it clears all 389, and 233 of
Marabou's 321. No wrong verdict changed, because where the property holds no reading of a point can help.
