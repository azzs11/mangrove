# Checking other tools against the exact oracle

Put several region counters in a room, give them the same network, and see who agrees. Nobody seems to have tried it, which is
usually a sign that it will be interesting. It was: [here is what happened](conformance-results.md).

Every tool in this field reports region counts, and almost none has been checked against another
tool (see the [survey](../research/prior-art.md)). The conformance harness runs four of them on
the same networks and compares each with the exact oracle on its own terms.

## Like with like

The tools do not count the same thing, so each is compared with the exact quantity it computes:

- **TropicalNN.jl** joins cells that carry the same affine map and share a facet, on all of
  `R^n`. That is Definition 4 (open connected pieces). The oracle supplies the pieces with
  their exact affine maps, so the comparison is a comparison of multisets of maps, not just of
  counts.
- **SplineCam** splits a 2D slice into activation regions (Definition 2). Its region centres are
  converted to exact rationals, and the oracle names the activation region each one lies in.
  Two centres in one region, or a region with none, is a disagreement even when the counts
  agree.
- **canonicalpoly** returns the vertices of the canonical polyhedral complex, cut by every
  neuron and by the decision boundary. The oracle computes the same vertices exactly, as the
  vertices of its region closures, with the sign of every neuron at each one. Vertices are matched by
  those signs, because two of them can lie closer together than any sensible tolerance.

## Classes

A difference is classified by a check whenever one exists:

- **D, definition:** the tool's count equals the oracle's count under another definition.
- **G, genericity:** the case is degenerate by construction (parallel, concurrent or duplicated
  hyperplanes, dead neurons) and the tool assumes general position.
- **N, numerical:** everything missed or added is thinner than the tool's tolerance. The test
  uses the exact ℓ∞ inradius ρ, which brackets the Euclidean inradius r used by floating-point
  tools: ρ ≤ r ≤ √n ρ. For a vertex, the test is its distance from the exact position, or the exact
  condition number of its equations: if rounding the weights to float32 can already make them
  singular, no float32 solver can be expected to find the vertex.
- **F, failure:** a crash or timeout on a generic case.
- **E, proven error:** an exact check, described below, shows that the tool's answer is wrong.
- **U, unexplained:** none of the above. Each one is investigated by hand.

## Certificates for a vertex that should not exist

A vertex reported by a tool but absent from the oracle could be a numerical near-miss or not a
vertex at all. Two exact checks tell these apart without trusting either side's floats:

- **Realisability.** A sign sequence fixes the activation pattern, so every pre-activation is
  affine on the sign region and the sequence is a system of strict inequalities and equations.
  One exact LP either returns a point carrying the sequence or certifies that no point of
  `R^n` does (`mangrove.regions.realise_sign_sequence`).
- **Rank.** A vertex solves `n` of the equations `z_i = 0`, which needs rank `n` on its sign
  region. If only one first-layer neuron is active there, every second-layer neuron is a
  multiple of one linear function, their zero sets are parallel, and the system is singular.
  A solver without a rank test still returns a point, far away (`zero_set_rank`).

Both are exact, so a vertex flagged by them is wrong whatever floating-point type produced it.

For a partition of a slice there is a simpler invariant: the regions tile it, so their areas sum
to the slice's area and none is empty. The SplineCam comparison reports the empty regions and
the fraction of the slice covered whenever either is off. On the hand-built two-cones network,
where several lines meet at the origin, SplineCam returns 16 regions where there are 6, and
10 of the 16 have zero area.

## Checking the oracle itself

A disagreement says something about a tool only if the oracle is right. Brute-force enumeration
covers tiny networks. For every one-hidden-layer network in the suite there is a second check: its
regions on a box are the cells of one hyperplane arrangement.
[polypart](https://pypi.org/project/polypart/) enumerates those in exact arithmetic by a different
algorithm, working from vertices instead of LPs. Cells and regions must correspond one to one, and
no difference is excused as numerical or degenerate.

## When it was our fault

Four apparent disagreements were bugs on this side of the table, which is why each adapter is
first run on cases with known answers:

- SplineCam's region cycles are not always closed. Dropping a "repeated" last vertex removed a
  real one and put a triangle's centre on its edge.
- canonicalpoly repeats each vertex once for every region around it, because its deduplication
  keys on tensors, which hash by identity.
- The comparison used to pair each exact vertex with the first reported one near it. When two vertices
  lay within the tolerance of each other it swapped them, and accused canonicalpoly of two wrong signs
  each time. Two, every time, was the clue.
- canonicalpoly needs float32 models. This is harmless here, because every suite weight is
  exactly a float32.
