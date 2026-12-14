---
title: Exact maps of ReLU networks
hide:
  - navigation
  - toc
---

<div class="mg-hero breakout">
<canvas role="img" aria-label="A neural network drawn as a coastal landscape of flat facets, changing as it trains"></canvas>
<div class="hero-text">
<h1>Here be ReLUs</h1>
<p>Old maps put dragons wherever the surveyor gave up. Neural networks mostly get the same treatment.</p>
<p>But a ReLU network <em>is</em> a map. It has flat countries, straight borders and a coastline where it changes its mind. So I went and surveyed some.</p>
<p><a class="md-button md-button--primary" href="#survey">Start at the beach</a></p>
<span class="scrawl">it's still learning, hence the earthquakes</span>
<p class="hero-readout" aria-live="off"></p>
</div>
</div>
<div class="coast breakout" style="--under: var(--deep)" aria-hidden="true"><svg viewBox="0 0 1000 100" preserveAspectRatio="none"><path d="M-5 105V62L70 40 150 66 260 30 330 58 455 44 540 78 640 52 735 70 830 34 905 60 1005 38V105z"/></svg></div>

<h2 class="section-title" id="survey">How to draw a network, starting with nothing</h2>

<div class="mg-story">
<div class="story-stage"><canvas role="img" aria-label="Chart for the step being read"></canvas><div class="story-label"></div></div>
<div class="story-steps">
<section class="story-step" data-act="data"><h3>Some things live on land. Some live in the sea.</h3><p>Crosses belong on land. Rings belong in the water. That is the whole brief. Nobody has drawn any land yet.</p></section>
<section class="story-step" data-act="neuron"><h3>A neuron is someone with one opinion</h3><p>It holds a straight line and cares only which side you are on. On one side it speaks up, louder the further you go. On the other it says nothing at all, for ever.</p><p>Move your pointer over the chart. You are holding the line now.</p><span class="scrawl">go on, you can't break it</span></section>
<section class="story-step" data-act="layer"><h3>Four neurons, and there are already factions</h3><p>Each patch between the lines has a different set of neurons talking. The literature calls these <em>activation regions</em>, which makes them sound as if they have a parliament.</p></section>
<section class="story-step" data-act="bend"><h3>The second layer draws on a folded map</h3><p>It never sees the crosses and rings. It only hears what the first four said about them. So its lines are straight in its own world and kinked in ours, with a kink wherever they cross somebody else's line.</p><p>Every elaborate shape a ReLU network makes is this one trick, done again.</p></section>
<section class="story-step" data-act="colour"><h3>Now add water</h3><p>Inside a patch the whole network collapses to one line of school algebra, <code>a·x + b·y + c</code>. Work it out, then flood everything below zero.</p><p>What stays dry is where the network says yes. The numbers are heights and depths, as on any chart. The thick line is the coast, or, to use its stage name, the <em>decision boundary</em>.</p><span class="scrawl">mangroves grow exactly there. yes, that is the whole reason for the name</span></section>
<section class="story-step" data-act="phantom"><h3>Some borders are a clerical error</h3><p>Cross a magenta line and a neuron duly flips. Nothing else happens. The formula on the far side is the same to the last digit, because somebody further along had stopped listening.</p><p>So how many regions are there? Count the paperwork and you get one number. Count the terrain and you get a smaller one. Papers do both, and call both “linear regions”. I call the borders <a href="concepts/phantom-edges/">phantom edges</a>. They have their own page, because of course they do.</p></section>
<section class="story-step" data-act="landscape"><h3>Seen from a passing gull</h3><p>Same chart, tipped over. It is an island with perfectly flat sides. The sea floor around it is flat too, which is how those phantom borders got away with it for so long.</p></section>
<section class="story-step" data-act="round"><h3>Now vandalise it</h3><p>Phones keep weights in as few digits as they can get away with. Slide left to keep fewer.</p><input type="range" min="0" max="10" value="10" aria-label="Digits kept, in powers of two"><p>Each chart is exact for its own butchered network, so whatever you see going wrong really is going wrong.</p></section>
<section class="story-step" data-act="proof"><h3>You shouldn't believe me, either</h3><p>Counting is easy to get wrong and tedious to check. So Mangrove can hand over its working: someone standing in every region, and a proof for each place it claims is empty.</p><p>A <a href="concepts/certificates/">short separate program</a> marks it. It shares no code with mine and has no reason to be kind.</p></section>
</div>
</div>

<div class="coast breakout" style="--under: var(--land)" aria-hidden="true"><svg viewBox="0 0 1000 100" preserveAspectRatio="none"><path d="M-5 105V50L95 72 180 28 290 60 370 36 480 70 600 24 690 62 790 46 880 76 1005 30V105z"/></svg></div>
<div class="band-land breakout">
<h2 class="section-title" id="your-turn">Your boat</h2>
<p class="prose">Pick a sea, decide how many neurons you can afford, and press the button. The rounding slider is for people who like to watch things sink.</p>
<div class="mg-lab"></div>
</div>

<h2 class="section-title" id="films">What the photographs missed</h2>

<p class="prose">Most studies save a network every so often and compare the pictures. Here is everything that happened in between, found exactly. Slide the cameras apart and see how little is left. <a href="lab/films/">How it works.</a></p>

<div class="mg-film"></div>

<h2 class="section-title" id="why">Why would anyone do this</h2>

<div class="prose" markdown>

People count a network's regions to say how clever it is. They watch the count move to say what it is learning.
That would be fine, except that there are at least six definitions of “region”, the programs that do the counting had,
as far as I can find, never been introduced to each other, and one well-known result about training leans on an estimate whose
error I could not find measured anywhere.

So I am measuring it. Every count here is done in fractions, the kind you learned at ten, so nothing gets rounded
on the way. I also [wrote down how I would judge the answer](study/protocol.md) before looking at any of it.

<span class="scrawl right">annoyingly, this means I can be wrong in public</span>

</div>

<ul class="onward">
<li><a href="concepts/conformance-results/"><b>What happened when the tools met</b><span>they did not all get on</span></a></li>
<li><a href="guide/start/"><b>Point it at your own network</b><span>PyTorch in, exact numbers out</span></a></li>
<li><a href="lab/"><b>A bigger boat</b><span>the lab, with things to try</span></a></li>
<li><a href="guide/contribute/"><b>Fix something</b><span>there is a list</span></a></li>
</ul>
