# checker

`check_count.py` confirms a region count from a certificate, without trusting Mangrove: it uses only the Python
standard library and shares no code with the package.

```sh
python checker/check_count.py network.json certificate.json
```

Write the certificate with `mangrove.certificate.certify_count`. Why a passing check is a proof is explained in
[certified counts](../docs/concepts/certificates.md).
