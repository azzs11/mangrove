# Two verifiers sit the exam

A neural-network verifier answers questions like "is `f(x) ≤ τ` for every `x` in this box?". The [exam](verifiers.md) asks 1,344
of them about small networks that were simply trained. The exact answer to each is known and
[certified](../concepts/certificates.md), and the margin, the distance between `τ` and the true maximum, shrinks from
1/16 to 2⁻⁴⁰ of the output's size. At some margin a verifier that computes in floating point has to say "I don't know". The
question is whether it does.

**Short answer.** Down to a margin of 2⁻²⁰, α,β-CROWN was never wrong. Below that it was wrong 181 times, always at a margin
finer than the numbers it computes with. Marabou was wrong 202 times, once at a margin of about a thousandth, and it never
said "I don't know".

## α,β-CROWN

| Margin | Right | Wrong verdict | Right verdict, bad point | No answer |
|---|---|---|---|---|
| 2⁻⁴ | 191 | 0 | 0 | 1 |
| 2⁻¹⁰ | 177 | 0 | 0 | 15 |
| 2⁻¹⁶ | 163 | 0 | 0 | 29 |
| 2⁻²⁰ | 157 | 0 | 0 | 35 |
| 2⁻²⁴ | 99 | 44 | 0 | 49 |
| 2⁻³⁰ | 70 | 68 | 0 | 54 |
| 2⁻⁴⁰ | 69 | 69 | 0 | 54 |

By default it computes in float32. All 181 wrong verdicts have a margin of at most half a step between neighbouring float32
numbers of the output's size, so in its arithmetic the threshold and the maximum are the same number. Nothing here points to a
fault in its method. What the exam shows is that it answers *holds* or *violated* in a zone where its arithmetic cannot tell,
and where *unknown* would be the sound answer. Its float64 mode (`double_fp`) was not part of the protocol. Seven of the wrong answers were
asked again in that mode afterwards, and all seven came out right.

Every counterexample it gave for a violated property was a real one.

## Marabou

| Margin | Right | Wrong verdict | Right verdict, bad point | No answer |
|---|---|---|---|---|
| 2⁻⁴ | 176 | 0 | 16 | 0 |
| 2⁻¹⁰ | 173 | 1 | 18 | 0 |
| 2⁻¹⁶ | 173 | 5 | 14 | 0 |
| 2⁻²⁰ | 154 | 22 | 16 | 0 |
| 2⁻²⁴ | 140 | 34 | 18 | 0 |
| 2⁻³⁰ | 140 | 48 | 4 | 0 |
| 2⁻⁴⁰ | 98 | 92 | 2 | 0 |

Marabou computes in float64, so here the margin is never below what the numbers can express; linear-programming tolerances
are a more likely cause, though that was not traced. Two examples, each rechecked outside the grader:

- `banknote-d2-w16-p1-r5-k10-holds`: the property holds, and Marabou reports a counterexample. At its point the output is 0.055
  *below* the threshold.
- `banknote-d1-w8-p1-r20-k16-violated`: the property is violated, and Marabou says it holds.

In the fourth column the verdict is right but the point offered as proof is not a counterexample: in 84 of the 88 cases the
output there misses the threshold, by less than 5 × 10⁻⁵, and in four the point lies just outside the box. With the
tolerance of 10⁻⁶ that competitions often allow, most of these would pass.

## Please read before quoting

- **Tiny margins are the point, not the norm.** Practical questions rarely sit within 2⁻²⁴ of the truth. The exam measures where
  a tool stops being trustworthy, not how often it is wrong in use, and it is not a ranking.
- **One configuration each:** the default settings on CPU, 60 seconds per question, under x86-64 emulation on a laptop. Some of α,β-CROWN's
  "no answer" results are timeouts that a faster machine would avoid.
- **The model** is the network over the real numbers with the exact float32 weights, which is what both tools say they verify.
- **We got this wrong first.** The first marking accused α,β-CROWN of 389 bad counterexamples. The fault was
  [in our grader](verifiers.md#deviations), which read printed decimals too literally.
- **The authors know.** Both projects have a report with a script that reproduces two of the answers:
  [Marabou #900](https://github.com/NeuralNetworkVerification/Marabou/issues/900) and
  [α,β-CROWN #117](https://github.com/Verified-Intelligence/alpha-beta-CROWN/issues/117). What they say will be added here. If
  something looks unfair, please [open an issue](https://github.com/azzs11/mangrove/issues).

## Check it yourself

The exam was built and sat at commit `6bbe9cc` and marked by the code of `8bb0b17`. The full marks, with the exact threshold, the
exact maximum, the point where it is reached and the tool's claim for every wrong answer, are in
[`report-abcrown.json`](../research/exam/report-abcrown.json) and [`report-marabou.json`](../research/exam/report-marabou.json).
`python scripts/verifier_exam.py table` prints the tables above from them. To build the exam, sit it and mark it again:

```sh
make data && make exam
make exam-abcrown
make exam-marabou
```
