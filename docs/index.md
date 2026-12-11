# Mangrove

<p class="eyebrow">Exact geometry of ReLU networks</p>

A ReLU network splits its input space into pieces on which it is affine. Those pieces are how
the field measures expressivity and describes training. There are at least six non-equivalent
definitions of a "linear region", several exact tools that have never been checked against each
other, and influential results that rest on approximate counts.

Mangrove computes the regions of a trained network in exact rational arithmetic, under each
definition, and uses that as a reference for the existing tools and approximate measures.

[Read the plan](plan.md){ .md-button .md-button--primary } [Browse the API](api/exact.md){ .md-button }

<div class="grid cards" markdown>

-   **Exact oracle**

    Every weight becomes the rational it already is. Regions are enumerated layer by layer with
    exact linear programs and counted under five of the six definitions, with bounds for the
    sixth.

    [Regions](concepts/regions.md)

-   **Phantom edges**

    Where the activation pattern changes but the function does not. They separate regions that
    one definition counts apart and another counts as one, and they lie in dead plateaus.

    [Phantom edges](concepts/phantom-edges.md)

-   **Conformance**

    Three existing tools run on one seeded suite, each compared with the exact quantity it
    computes. Every disagreement is classified, with exact certificates where possible.

    [Conformance](concepts/conformance.md)

-   **Decisions**

    Each design choice is recorded with the options, what comparable work used, and why one
    was chosen.

    [Decision records](decisions/000-contribution.md)

</div>

## Status

Exact region counts are done (phase P2). Conformance with external tools (P3) is in progress.
The [plan](plan.md) lists the phases and what "done" means for each.
