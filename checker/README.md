# checker

`check_count.py` confirms a region count, and `check_maximum.py` the largest output on a box, from a certificate,
without trusting Mangrove: they use only the Python standard library and share no code with the package.

```sh
python checker/check_count.py network.json certificate.json
python checker/check_maximum.py network.json certificate.json
```

Write the certificates with `mangrove.certificate.certify_count` and `certify_maximum`. Why a passing check is a proof is explained in
[certified counts](../docs/concepts/certificates.md).
