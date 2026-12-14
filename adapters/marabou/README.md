# Marabou adapter

Sits the [verifier exam](../../docs/study/verifiers.md) with
[Marabou](https://github.com/NeuralNetworkVerification/Marabou) 2.0.0, from its PyPI wheel, on CPU.

```sh
make exam-marabou COMMIT=<commit>
```

The wheel exists for x86-64 only, so on Apple silicon the image runs under emulation. Each question
runs in its own process with Marabou's 60-second timeout. A counterexample is read as float64 values,
which are exact, and checked by the grader in exact arithmetic.
