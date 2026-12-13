# Improve it

## Set up

```sh
make build   # the development image
make check   # lint, types and tests, as CI runs them
make docs    # this site, into site/
```

Everything runs in a container without network access, so nothing is installed on your machine.

## Find your way

| To change | Look at |
|---|---|
| How regions are found or counted | `src/mangrove/regions.py` |
| Certificates and their checker | `src/mangrove/certificate.py`, `checker/check_count.py` |
| Tropical objects | `src/mangrove/tropical.py`, `src/mangrove/dual.py` |
| The lab: geometry and training | `docs/javascripts/lab-core.mjs` |
| The lab: drawing and controls | `docs/javascripts/lab.mjs`, `docs/javascripts/view.mjs`, `docs/stylesheets/mangrove.css` |
| The front page story | `docs/index.md`, `docs/javascripts/story.mjs` |
| Another tool to compare with | a new folder in `adapters/`, see its README |

## Three rules

1. **Exact means exact.** No floating point in anything that decides a count.
2. **A check comes with the change.** Compare with an independent method: brute force on tiny networks, another
   tool, or a hand-worked example. After changing `lab-core.mjs`, run `node tests/lab.test.mjs`.
3. **Numbers come from scripts.** Any number in these pages names the script and commit that produced it.

Larger choices get a short [decision record](../decisions/000-contribution.md) first: the options, what others did,
and why one was chosen.

## Where help is most useful

The [plan](../plan.md#11-extensions) lists the next ideas, each with what is already known and what would
count as done.
