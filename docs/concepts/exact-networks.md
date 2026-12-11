# Exact networks, subspaces and tropical form

This page explains what Mangrove computes in phase P1 and why each step is exact.

## A trained network is a rational function

A float32 number is `m · 2^e` for integers `m` and `e`, so it is a rational number with a
power-of-two denominator. Converting the stored parameters with `Fraction(float(w))` therefore
loses nothing. The resulting `ExactMLP` *is* the trained network as a mathematical function, not
an approximation of it.

The one detail is signed zero: `-0.0` becomes `0`. They are the same real number, so they define
the same hyperplanes and regions.

Inside Mangrove, floats are rejected: `QMatrix` refuses a `float` entry. That way a value computed
in floating point cannot slip into an exact computation unnoticed.

## Restricting to a subspace

Pick a base point `x0` and `P` directions, the columns of `D` (n × P). The map
`t ↦ N(x0 + D t)` is again a ReLU network. Only the first layer changes:

```
W1' = W1 · D        b1' = W1 · x0 + b1
```

Every hidden pre-activation of the new network at `t` equals the old one at `x0 + D t`, so the
activation patterns agree point by point. The regions of the restricted network are exactly the
original regions cut by the subspace.

This is why local counts stay tractable for 784-dimensional MNIST inputs: counting regions in a
P-dimensional neighbourhood is a P-dimensional problem (decision 003, section 3.0). The directions
are float64 orthonormal vectors converted exactly. The estimator being audited and the exact oracle
use the same numbers, so they look at the same neighbourhood.

## Tropical form

In max-plus arithmetic, "addition" is `max` and "multiplication" is `+`. A tropical polynomial is
a maximum of affine functions `max_k (c_k + ⟨a_k, x⟩)`.

Zhang, Naitzat and Lim (2018) showed that every ReLU network is a difference `F − G` of two such
polynomials. `mangrove.tropical` builds `F` and `G` layer by layer:

- Split each weight matrix into its positive and negative parts, `W = W⁺ − W⁻`.
- Each pre-activation becomes `H − K`, where `H` and `K` use only nonnegative weights.
  Nonnegative scaling preserves `max`, so `H` and `K` are tropical polynomials.
- ReLU turns `H − K` into `max(H, K) − K`, which is still a difference of tropical polynomials.

With rational weights the exponents `a_k` are rational. Lezeau et al. call these tropical Puiseux
polynomials.

The Newton polytope of a polynomial is the convex hull of its exponents. For one hidden layer it
is a zonotope, a Minkowski sum of line segments: one segment per neuron, scaled by that neuron's
output weight. Neurons with positive output weight build `F`'s zonotope, and those with negative
output weight build `G`'s. The tests check this against an independent construction of the
zonotope, and the identity `N = F − G` exactly at random rational points.

The number of monomials can grow exponentially, so `tropicalize` takes a term budget and stops
with `TermBudgetError` rather than running out of memory.

## Exchange format

Networks are written as JSON with every rational as a `"p/q"` string, never as a JSON number,
because most JSON readers would turn a number into a float. The schema in
`schemas/network.v1.schema.json` is generated from the Python model, and a test fails if the two
drift apart.
