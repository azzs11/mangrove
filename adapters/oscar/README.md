# Oscar (Polymake)

Run `make tropical`, then `make check-polymake`. The result is `runs/tropical/<commit>/oscar.json`.

Recomputes the dual subdivisions from `scripts/tropical_objects.py` with Polymake's regular
subdivisions, called through Oscar (decision 008). It is a check on `mangrove.dual`, not a tool
under test.

There is no image of its own: `run.jl` runs in the TropicalNN.jl image, whose manifest pins Oscar.
Rationals cross the boundary as `"p/q"` strings. Polymake lifts points and takes the lower hull, so
the coefficients are negated.

A polynomial agrees when the maximal cells are equal as sets of monomials. A polynomial with a single
monomial has nothing to subdivide and is listed as such.
