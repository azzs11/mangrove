# Counting linear regions exactly

"How many linear regions does this network have?" has no single answer. Stargalla, Hertrich and
Reichman (NeurIPS 2025, arXiv:2505.16716) give six inequivalent definitions and prove

    R6 ≤ R5 ≤ R4 ≤ R3 ≤ R2 ≤ R1.

Mangrove computes R1, R2, R4, R5 and R6 exactly, and the interval [R4, R2] for R3. No finite
algorithm is known for R3. Decision [005](../decisions/005-region-enumeration.md) records why the
method below was chosen.

## Activation regions (R1, R2)

Call a neuron active when its pre-activation is strictly positive. An activation region is the set
of inputs that share one on/off pattern. Fix the patterns of layers 1 to l − 1. On that set, the
input to layer l is an affine function of the network input, because ReLU acts as either the
identity or zero. Each layer-l pre-activation g is therefore affine there too. So the region splits
into `{g > 0}` and `{g ≤ 0}`, and both pieces are again polyhedra, described by strict and
non-strict inequalities. Splitting neuron by neuron and keeping the non-empty pieces produces every
activation region exactly once.

Emptiness is decided by a linear program over the rationals:

    maximise s   subject to   g ≥ s on strict rows,   g ≥ 0 on the others,   s ≤ 1.

The set is non-empty exactly when the optimum is positive. It has an interior exactly when the
same LP with every row strict has a positive optimum. R2 counts the regions with an interior. R1
also counts the thin ones, such as a ray along which a hyperplane of a later layer sits exactly on
a fold of an earlier one.

Rows whose normal is zero, such as a dead neuron's `0 ≤ 0`, are settled before the LP. They hold
everywhere or nowhere. Making `0 ≥ 0` strict would turn it into the false `0 > 0` and wrongly empty
the set.

## Pieces of the function (R4, R5, R6)

On each full-dimensional region the network is one exact affine map.

- R6 counts the distinct maps.
- R4 counts connected components after merging regions that carry the same map and whose closures
  share an (n − 1)-dimensional face.
- R5 merges such regions as soon as their closures touch at all.

The dimension of an intersection of closures comes from its implicit equalities, which `cdd.gmp`
finds exactly; the rank of their normals is computed in FLINT. The two-cones network (f = 0 on two
opposite quadrants that meet only at the origin) separates R4 = 6 from R5 = 5.

## Local neighbourhoods

The ℓ1 ball `Σ|t_i| ≤ r` has 2^P facets, which is too many to list for P = 25. With auxiliary
variables `u_i ≥ ±t_i` and `Σ u_i ≤ r`, it needs only 2P + 1 inequalities. The ball is the
projection of the lifted set, and a point with strict slack projects to one, so every emptiness
and interior question gets the same answer.

R4 and R5 need the dimension of the projected set, where two closures meet inside the ball.
Projection commutes with taking affine hulls. If the lifted set's implicit equalities are
`E z = e`, the projection onto the first k coordinates has dimension `k − rank E + rank E_u`,
where `E_u` holds the columns of the auxiliary variables.

## How it is checked

- Brute force over every activation pattern on tiny networks.
- An LP-free exact 1D algorithm that sorts breakpoints.
- Zaslavsky's count `Σ_{i≤n} C(N, i)` for one layer in general position, with general position
  verified exactly.
- The hand-worked values of Stargalla et al.'s Figure 1 (R1 = 7, R2 = 5, R4 = R5 = R6 = 3).
- Degenerate networks: concurrent, duplicated and dead neurons.
- Invariance under permuting neurons and positively rescaling them.
- The definition chain on random networks.
- Agreement of the lifted ℓ1 ball with its explicit facets.
- Local patterns matching the full network's patterns at the mapped points.
