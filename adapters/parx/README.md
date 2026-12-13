# adapters/parx

Runs parx 0.1.3 (Mylius-Kroken, MIT) on every case of the suite, at any depth and input dimension.

parx enumerates the full-dimensional activation regions of the hidden layers on all of `R^n`. It
starts in the region of a seed point and crosses one facet at a time, depth first. Which facets
exist, and whether a region has an interior, is decided by HiGHS LPs in float64: a region is kept
only if its Chebyshev ball has radius above `1e-8`. The search is complete in principle, because
the full-dimensional cells of a polyhedral subdivision of `R^n` are connected through their
facets. Its float decisions are what is under test.

**What is run.** The adapter calls the `exact_python` finder directly, on the hidden layers'
weights rounded to float64, with a fixed seed point drawn with `random.Random(0)` from
`[-1/2, 1/2]^n`. That is the search `compute_partition(..., method="exact_python")` runs after
loading a torch module. The Julia finders (`exact_julia`, the default `sparse_julia`) run the
same search through JuMP; they are not run here.

**What is compared.** Each region is reported by its Chebyshev centre, taken as an exact rational,
and by the pattern parx assigns it. The oracle names the exact pattern at the centre and must find
it equal to parx's. The two agree only if regions correspond one to one. A difference is numerical
(N) when parx only missed regions, all thinner than its `1e-8` radius (decided from the exact
inradius, as for TropicalNN.jl), and degenerate (G) on the hand cases.

**Dependencies.** `import parx` raises an error unless a `julia` binary is on `PATH`, although the
Python finder never starts Julia, so the binary is copied from the same pinned image the
TropicalNN.jl adapter uses. `requirements.txt` pins parx and the four packages its modules import
by hash and installs them with `--no-deps`. torch, juliacall and nbformat are declared by parx but
not needed by this path.
