# Tropical objects

Tropical mathematics replaces addition with “take the larger one” and multiplication with addition. It sounds like a dare. It
is also, exactly, what a ReLU network does all day.

A ReLU network is a difference `N = F − G` of two convex functions, each a maximum of affine
functions ([tropical form](exact-networks.md#tropical-form)). This page is about the geometry of `F`
and `G`, computed by `mangrove.dual`.

## Monomials that matter

Multiplying out the layers produces monomials very quickly, but a monomial `c + ⟨a, x⟩` matters only if
it is the unique maximum somewhere. Those can be read off the activation regions: with every sign
fixed, `F` and `G` are affine, so each region names one monomial of `F` and one of `G`. Every
monomial that matters is named by some region, because it wins on an open set and an open set
meets a full-dimensional region. The lists are therefore never longer than the number of regions.

How much shorter than the full expansion, on the twelve trained two-input networks of `make tropical`
(commit `f016939`, `runs/tropical/<commit>/summary.json`): with one hidden layer the expansion is already
small (16 monomials of `G` against 11 that matter at width 4, 32 against 16 at width 8). With two hidden
layers of width 4 it has 11,664 monomials of `G` against 33 that matter (two moons), and 36,864 against
37 (two circles). Every other network went past the budget of 100,000 monomials, while at most 195
monomials matter in any of them.

## Newton polygon and dual subdivision

Plot the exponents `a` of the monomials that matter. Their convex hull is the Newton polytope. Give
each point the height `c`, take the upper hull, and project it back down: the polytope is now
cut into cells. This picture is dual to the function's creases.

| Subdivision | Function on the input space |
|---|---|
| point (monomial) | region where that monomial is the maximum |
| edge | crease between two regions, perpendicular to the edge |
| cell | vertex where the cell's monomials tie |
| edge on the outside | crease that goes to infinity |

The reason is one line: a facet `c = β − ⟨x, a⟩` of the upper hull says that all monomials satisfy
`c + ⟨a, x⟩ ≤ β`, with equality on the facet. So the facet's slope is an input `x`, and the points on
it are the monomials that tie there.

## Decision boundary

For one output, the boundary `N = 0` is where `F = G`, so it lies in the creases of `max(F, G)`
(Zhang, Naitzat and Lim 2018). It consists of the creases where a monomial of `F` meets one of `G`.
The creases between two monomials of the same polynomial have a constant sign on both sides.

## What it says about region counts

`F` and `G` are convex, so the cells on which both are affine are convex, and `N` is affine on each.
The number of cells is an upper bound for Definition 3 (convex regions), at most the number of
activation regions:

    R4 ≤ R3 ≤ cells ≤ R2.

Definition 3 has no known finite algorithm, so a tighter interval is useful. The cells can only be
fewer than the activation regions when a neuron changes sign without bending `F` or `G`, for example
because every path from it to the output passes through neurons that are off.
