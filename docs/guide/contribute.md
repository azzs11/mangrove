# Improve it

## Set up

```sh
make build   # the development image
make check   # lint, types and tests, as CI runs them
make docs    # this site, into site/
```

Everything runs in a container with no network access, so it cannot install things on your machine or phone home about you.

## Find your way

| To change | Look at |
|---|---|
| How regions are found or counted | `src/mangrove/regions.py` |
| Certificates and their checkers | `src/mangrove/certificate.py`, `src/mangrove/search.py`, `checker/` |
| Tropical objects | `src/mangrove/tropical.py`, `src/mangrove/dual.py` |
| The lab: geometry and training | `docs/javascripts/lab-core.mjs` |
| The lab: drawing and controls | `docs/javascripts/lab.mjs`, `docs/javascripts/view.mjs`, `docs/stylesheets/mangrove.css` |
| Films | `src/mangrove/kinetics.py`, `docs/javascripts/film-core.mjs`, `docs/javascripts/film.mjs` |
| The front page story | `docs/index.md`, `docs/javascripts/story.mjs` |
| Another tool to compare with | a new folder in `adapters/`, see its README |

## Three rules

1. **Exact means exact.** If a floating-point number decides a count, it is a bug, however good it looks.
2. **Bring a witness.** Every change arrives with a check against something independent: brute force on tiny networks, another
   tool, or a hand-worked example. After changing `lab-core.mjs`, run `node tests/lab.test.mjs` and `node tests/film.test.mjs`.
3. **Numbers come from scripts.** A number on these pages can tell you which script and commit it came from. If you find one that
   cannot, that is a very good first issue.

For anything larger, open an issue first: the options, what others did, and which one you would choose.

## Where help is most useful

The [plan](../plan.md#11-extensions) lists the next ideas, each with what is already known and what would
count as done.
