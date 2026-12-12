# adapters/polypart

Cross-checks the oracle with polypart 0.2.0 (MIT), a second exact region counter (decisions 002
and 006).

With one hidden layer, the activation regions on a box are the full-dimensional cells of the
hyperplane arrangement `{w_j · x + b_j = 0}`, cut by the box. polypart computes exactly that, in
rational arithmetic. The adapter runs it on every one-hidden-layer case of the suite, on the box
`[-h, h]^n` with `h` the half-width of the case's slice. Deeper networks are skipped, because the
zero sets of later layers bend.

**How independent it is.** polypart decides which hyperplanes cut a cell from the signs at the
cell's vertices, found by double description. The oracle solves an LP for each split. The
algorithms are different, but both rely on cddlib's exact arithmetic, so a fault inside cddlib
could affect both. The brute-force and one-dimensional tests do not close that gap completely:
only the one-dimensional reference uses no cddlib at all.

**What is compared.** Each cell is reported by the mean of its vertices, an exact interior point.
The oracle names the activation pattern there, and the two partitions agree only if cells and
regions correspond one to one. Neither side rounds or assumes general position, so every
difference counts as unexplained (U), on the degenerate cases too.

**Dependencies.** `requirements.txt` pins polypart and the three packages it imports by hash and
installs them with `--no-deps`. polypart's metadata also asks for `resource`, a PyPI package that
shares its name with a standard-library module, and for notebook and plotting packages. Its
modules import none of them.
