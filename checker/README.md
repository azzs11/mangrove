# checker

Programs that confirm Mangrove's certificates without trusting Mangrove: they use only the Python standard library and share
no code with the package. Copy the folder anywhere and run

```sh
python checker/check_count.py network.json certificate.json     # a number of regions
python checker/check_maximum.py network.json certificate.json   # the largest output on a box, region by region
python checker/check_search.py network.json certificate.json    # the same, or an upper bound, found by search
```

`mangrove certify` and `mangrove bound` write such certificates, as do `certify_count` and `certify_maximum` in
`mangrove.certificate`, and `search_maximum` and `prove_at_most` in `mangrove.search`. Why a passing check is a proof is
explained in [certificates](../docs/concepts/certificates.md).
