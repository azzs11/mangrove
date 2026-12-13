---
hide:
  - navigation
  - toc
---

<div class="hero" markdown>

# See exactly what a neural network does

A ReLU network cuts its input into flat pieces and computes a simple formula on each one. Mangrove finds
every piece of a trained network, in exact arithmetic.

</div>

<div class="mg-lab"></div>

This network is training in your browser. Colour is its output, the thick line is where its decision
flips, and each cell is a region with a formula of its own.
[What am I looking at?](lab/index.md){ .md-button .md-button--primary } [Use it on your network](guide/start.md){ .md-button }

## Why count exactly

Region counts are used to say how expressive a network is and how it changes while it learns. Papers use at
least six different definitions, the tools that count had not been checked against each other, and some
well-known results rest on estimates. Mangrove is the reference to check them against.

<div class="grid cards" markdown>

-   **Regions that are not there**

    Across a phantom edge the neurons change and the function does not. One definition counts two
    regions, another counts one.

    [Phantom edges](concepts/phantom-edges.md)

-   **Other tools, checked**

    Existing tools run on one set of networks. Every disagreement is classified, with an exact
    certificate where possible.

    [Conformance](concepts/conformance.md)

-   **The tropical side**

    A ReLU network is a difference of two tropical polynomials. Their Newton polygons are a dual
    picture of the same regions.

    [Tropical objects](concepts/tropical-objects.md)

-   **A study fixed in advance**

    Does a published claim about training survive exact counting? The questions and the decision rules
    were committed before any run.

    [Protocol](study/protocol.md)

</div>

[Read the plan](plan.md) · [Contribute](guide/contribute.md) · [API](api/exact.md)
