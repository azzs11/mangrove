---
title: Mangrove
hide:
  - navigation
  - toc
---

<div class="mg-hero breakout">
<canvas role="img" aria-label="A neural network's output drawn as a landscape of flat facets, changing as it trains"></canvas>
<div class="hero-text">
<h1>See exactly what a neural network does</h1>
<p>This landscape is a network, learning in your browser. It is made of flat facets. Mangrove finds every one, without rounding.</p>
<p><a class="md-button md-button--primary" href="#how-it-works">Show me how</a> <a class="md-button" href="lab/">Open the lab</a></p>
</div>
</div>

<h2 class="section-title" id="how-it-works">From one neuron to a whole network</h2>

<div class="mg-story">
<div class="story-stage"><canvas role="img" aria-label="Illustration of the step being read"></canvas><div class="story-label"></div></div>
<div class="story-steps">
<section class="story-step" data-act="data"><h3>Start with some dots</h3><p>Red dots sit inside a ring of blue ones. We want a network that tells them apart, and then we want to know <em>exactly</em> what it learned.</p></section>
<section class="story-step" data-act="neuron"><h3>One neuron draws one line</h3><p>A neuron adds up its inputs. If the total is positive it passes the number on; otherwise it stays silent. The switch happens along a straight line, so one neuron cuts the square in two.</p></section>
<section class="story-step" data-act="layer"><h3>Four neurons, four lines</h3><p>Each cell between the lines has its own combination of neurons that are on. That combination is the cell's <em>activation pattern</em>.</p></section>
<section class="story-step" data-act="bend"><h3>The next layer bends</h3><p>Second-layer neurons see what the first layer passes on. Their lines turn a corner wherever they cross an earlier line. This is how depth makes complicated shapes out of straight cuts.</p></section>
<section class="story-step" data-act="colour"><h3>Every cell is one simple formula</h3><p>Inside a cell the network is just <code>a·x₁ + b·x₂ + c</code>. Colour shows the result, red for positive and blue for negative. The thick line is zero, where the decision flips.</p></section>
<section class="story-step" data-act="phantom"><h3>Some borders are not really there</h3><p>Across an orange dashed border a neuron switches, but the output is the same on both sides. We call it a <a href="concepts/phantom-edges/">phantom edge</a>. Count activation patterns and you get one number; count pieces of the function and you get a smaller one. Papers use both, and call both “linear regions”.</p></section>
<section class="story-step" data-act="landscape"><h3>Tip it over</h3><p>Lift every cell to the height of its output. The network is a landscape made of perfectly flat facets, folded along the lines you just saw. The flat plain is where the phantom edges were hiding.</p></section>
<section class="story-step" data-act="round"><h3>Now round the weights</h3><p>Phones and chips store weights coarsely. Here they are rounded in bigger and bigger steps. Each picture is exact for its rounded network, so you can see the moment the shape breaks.</p></section>
<section class="story-step" data-act="proof"><h3>And prove nothing was missed</h3><p>Mangrove can write a <a href="concepts/certificates/">certificate</a>: a point in every region, and a proof that each branch left out is empty. A short separate program checks it, so you do not have to trust us.</p></section>
</div>
</div>

<h2 class="section-title" id="your-turn">Your turn</h2>

Train one yourself. Change the data, the size or the rounding, and point at any region to read its formula.

<div class="mg-lab"></div>

<h2 class="section-title" id="why">Why it matters</h2>

Region counts are used to say how powerful a network is and how it changes while it learns. Papers use at least six
different definitions, the counting tools had not been checked against each other, and some well-known results rest on
estimates. Mangrove is the reference to check them against.

<div class="grid cards" markdown>

-   **Check the tools**

    Existing tools run on one set of networks. Every disagreement is classified, with an exact certificate where
    possible.

    [Conformance](concepts/conformance.md)

-   **Re-test a famous claim**

    Do regions really migrate while a network trains? The questions and the rules for deciding were fixed before any run.

    [Study protocol](study/protocol.md)

-   **Use it**

    Point it at your own PyTorch network and get an exact count in a few lines.

    [Get started](guide/start.md)

-   **Improve it**

    Where things are, the three rules, and the ideas that are waiting for someone.

    [Contribute](guide/contribute.md)

</div>
