# 010: The interactive site, and what to add after the study

Status: accepted (2026-12-13)
Date: 2026-12-13
Depends on: 003, 005, 007. Extends 007 (iii) from a page per network to a live one.

## Context

The site explains exact regions but shows none. Someone new to the subject should be able to see a network's
regions, change the network, and take the result into Python. The project also needs a short list of further
ideas that are not already done elsewhere.

## Options for the interactive part

| # | Option | Exact | Live training | Cost to a visitor |
|---|---|---|---|---|
| a | Embed the pages of `make figures` | Yes | No | About 100 kB each |
| b | Python in the browser (Pyodide) | Needs cddlib, FLINT and PyTorch built for it | Slow | Tens of megabytes |
| c | Float geometry in JavaScript | No | Yes | Small |
| d | **Integer geometry in JavaScript (`BigInt`)** | Yes | Yes | Small, no dependencies |
| e | A server | Yes | Yes | Has to be run and paid for |

## What comparable work did

TensorFlow Playground and neural-viz train in the browser but do not compute regions. parx draws exact regions
with plotly from Python. A Colab notebook (zfurman56/polytopes) shows them in 2D and 3D. One search on 2026-12-13
found no page that trains a network and computes its regions exactly.

## Choice

**Option d.** With weights on a grid of `2^-k`, every affine map has integer coefficients over one power of two, and
polygon vertices are integer cross products. No linear program is needed in two dimensions.

This is a second implementation of the counts, so it is tested as one: the same networks must give the same R2, R4
and R6 in Python and in the browser. It stays limited to two inputs, one output and 1,500 regions.

The slider for `k` shows the exact effect of rounding weights. Rounding is also what makes the integers small, so
the page says that the rounded network is the one analysed.

**Front page (amended the same day).** The first version was the lab above text pages, which left newcomers to work out
the ideas alone. The page now opens with a trained network drawn as a landscape, followed by nine short steps from
one neuron to a certified count. One picture stays in view and changes as the text is read. One renderer draws both map
and landscape, so a step can tip one into the other. Every picture and number is computed in the page.

## Extensions considered

| Idea | Closest work found | Verdict |
|---|---|---|
| **Certified counts**: a file that lets a short independent program confirm a region count | Rational certificates for verification queries (arXiv 2512.24339); none found for counts | Take, first |
| **Geometry of quantisation**: exact change of regions and boundary from float32 to a few bits | Nothing found on region geometry | Take, second |
| **Topology of the decision boundary during training** | Exact Betti numbers at initialisation (arXiv 2207.07696); topology of activation patterns over training epochs | Take, third; the new part is trained boundaries, exactly |
| Lossless compression from dead plateaus | Serra et al. (arXiv 2001.00218, 2102.07804) remove stable neurons exactly | Drop: well covered |
| Region counts over training | Several studies, see the survey | Drop: well covered |

Each verdict rests on one or two searches and abstracts, not a survey. Each extension starts with a proper one.

## Consequences

- The extensions are phase P7, after the release. The study protocol is frozen and is not affected.
- The fixture `tests/fixtures/lab.json` is written by `node tests/lab.test.mjs --write`. CI checks it with the Python
  oracle. Running the JavaScript side needs Node, which the container does not have.
- The lab follows the palette and edge styles of 007, works with a keyboard, and does not animate when the
  visitor asks for reduced motion.

## Sources

- https://playground.tensorflow.org, https://github.com/MrZoller/neural-viz, https://github.com/Johanmkr/parx
- https://arxiv.org/abs/2512.24339, https://arxiv.org/abs/2207.07696, https://arxiv.org/abs/2001.00218,
  https://arxiv.org/abs/2102.07804
