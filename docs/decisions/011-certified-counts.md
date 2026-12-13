# 011: Certified region counts

Status: accepted (2026-12-13)
Date: 2026-12-13
Depends on: 005, 010 (first extension)

## Context

An exact count still has to be believed: the enumeration, cdd and FLINT could all have bugs. The aim is a file that
a short program can check, so that trusting a count needs only that program.

Two things have to be shown. Every counted region exists and has an interior, which a point in it proves. And
**no region is missing**, which is the hard half.

## Options

| # | Evidence that nothing is missing | Checker | Any dimension |
|---|---|---|---|
| a | Areas of the regions add up to the area of the square | Exact polygon areas and overlaps | No, two inputs |
| b | An infeasibility proof for every absent pattern | Simple | Yes, but there are 2^neurons of them |
| c | **The splitting tree, with a proof wherever a branch is not taken** | Short recursion | Yes |
| d | Run a second program and compare | None | Yes, but it is agreement, not proof |

## What comparable work did

arXiv 2512.24339 gives rational Farkas certificates for verification queries on ReLU networks and checks them exactly.
Parallel enumeration (arXiv 2403.00860) and AffineLens list regions without certificates. Two searches on 2026-12-13
found no certificate for a complete region count.

## Choice

**Option c.** Neurons are taken in order, layer by layer. On the cell reached so far the next pre-activation `z` is
affine, and the node says one of three things:

- **split**: both sides are followed.
- **on** or **off**: the other side has no interior. The proof is a list of numbers `λ_i ≥ 0` with
  `z + Σ λ_i g_i = c ≤ 0` as an identity (for *off*; `−z` for *on*), where `g_i ≥ 0` are the inequalities of the cell.
  Then `z ≤ 0` on the whole cell. By Farkas' lemma such numbers exist whenever the claim is true.
- **leaf**: a point strictly inside the box where every neuron has the claimed state, and none is zero unless it
  is constant there. A neighbourhood of the point then lies in the region.

Different leaves differ in some neuron, so leaves are distinct regions. Every full-dimensional region follows its own
signs down the tree and can only be turned away at a node whose proof rules it out. So the number of leaves is R2.

## Consequences

- `mangrove.certificate` writes certificates. `checker/check_count.py` uses only the Python standard library and
  imports nothing from Mangrove.
- What remains to be trusted: the checker, Python's integers and fractions, and that the network file is the network
  meant.
- The certificate covers R2 on a box. R4 would also need proofs of adjacency and is left open.

## Sources

- https://arxiv.org/abs/2512.24339, https://arxiv.org/abs/2403.00860
- Schrijver, *Theory of Linear and Integer Programming*, 1986, section 7.3 (Farkas' lemma)
