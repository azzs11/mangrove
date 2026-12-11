# Checking other tools against the exact oracle

Every tool in this field reports region counts, and almost none has been checked against another
tool (see the [survey](../research/prior-art.md)). The conformance harness runs three of them on
the same networks and compares each with the exact oracle on its own terms
([decision 006](../decisions/006-conformance-harness.md)).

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
  vertices of its region closures, with the sign of every neuron at each one.

## Classes

A difference is classified by a check whenever one exists:

- **D, definition:** the tool's count equals the oracle's count under another definition.
- **G, genericity:** the case is degenerate by construction (parallel, concurrent or duplicated
  hyperplanes, dead neurons) and the tool assumes general position.
- **N, numerical:** everything missed or added is thinner than the tool's tolerance. The test
  uses the exact ℓ∞ inradius ρ, which brackets the Euclidean inradius r used by floating-point
  tools: ρ ≤ r ≤ √n ρ.
- **F, failure:** a crash or timeout on a generic case.
- **U, unexplained:** none of the above. Each one is investigated by hand.

## Pitfalls found while building the adapters

Three apparent disagreements were adapter bugs, not tool bugs, which is why each adapter is
first run on cases with known answers:

- SplineCam's region cycles are not always closed. Dropping a "repeated" last vertex removed a
  real one and put a triangle's centre on its edge.
- canonicalpoly repeats each vertex once for every region around it, because its deduplication
  keys on tensors, which hash by identity.
- canonicalpoly needs float32 models. This is harmless here, because every suite weight is
  exactly a float32.
