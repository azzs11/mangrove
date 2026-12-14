"""One exam question in Marabou; prints one JSON line. Run by run.py in its own process.

The question is read from the VNN-LIB file the exam wrote, which has a fixed shape: bounds on
each X_i and one assertion Y_0 >= tau. Bounds are set as Python floats, which hold the file's
numbers exactly (the exam writes them as float32 and float64 values).
"""

import json
import re
import sys

from maraboupy import Marabou

BOUND = re.compile(r"\(assert \((<=|>=) X_(\d+) ([-+0-9.eE]+)\)\)")
GOAL = re.compile(r"\(assert \(>= Y_0 ([-+0-9.eE]+)\)\)")


def main() -> None:
    onnx, vnnlib, timeout = sys.argv[1], sys.argv[2], int(sys.argv[3])
    with open(vnnlib) as file:
        text = file.read()
    network = Marabou.read_onnx(onnx)
    inputs = network.inputVars[0].flatten()
    output = network.outputVars[0].flatten()[0]
    bounds = BOUND.findall(text)
    if len(bounds) != 2 * len(inputs) or len(GOAL.findall(text)) != 1:
        raise SystemExit("not an exam question: expected two bounds per input and one goal")
    for sign, i, value in bounds:
        (network.setUpperBound if sign == "<=" else network.setLowerBound)(
            inputs[int(i)], float(value)
        )
    (tau,) = GOAL.findall(text)
    network.setLowerBound(output, float(tau))  # the unsafe set: Y_0 >= tau
    options = Marabou.createOptions(timeoutInSeconds=timeout, verbosity=0)
    code, values, _ = network.solve(options=options, verbose=False)
    point = [repr(float(values[v])) for v in inputs] if code == "sat" else None
    print(json.dumps({"code": code, "point": point}))


if __name__ == "__main__":
    main()
