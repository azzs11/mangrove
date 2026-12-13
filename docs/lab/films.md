# Films

Suppose you want to know how a football match went, and all you have is one photograph every ten minutes. You could say who
was winning. You could not say who scored, and you would miss the goal that was disallowed altogether.

Studies of how regions change during training work from photographs. They save the network every so often and count.
This page has the whole match.

<div class="mg-film"></div>

Green ticks are regions being born, magenta ticks are regions dying, and the little cameras are the photographs. Step
through with *change →* and the ring shows you where to look. It is usually somewhere small.

## Why this is possible

Between one training step and the next, every weight moves in a straight line. (The optimiser only jumps, so the straight
line is a choice, but it is the plainest one and it passes through every network that training really visited.)

Inside a region, then, every fold is a line whose coefficients are polynomials in time. Regions can appear or vanish only at
a moment when three of those lines pass through one point, and "three lines pass through one point" is a determinant being
zero. So each moment is the root of a polynomial, and roots of polynomials can be located exactly. No sampling in time is
involved, which is why the film can claim to have missed nothing. The [proof](../api/kinetics.md) is three short steps.

## Two things to look for

- **Swaps.** One region shrinks to a point and a different one grows out of the other side. The count before and after is the
  same. Anyone who only counts sees a quiet period.
- **Round trips.** A region dies and is born again, or the reverse, between two photographs. Slide the cameras further
  apart and watch how many changes disappear.

## How far to trust it

The weights are rounded to multiples of `1/4096` at each step, and the film between those networks is exact, in whole
numbers. The same calculation exists twice, in Python and in this page, and the two agree on every event of 18 test films
(`tests/test_film.py`, `tests/film.test.mjs`). The Python version is also checked against the region enumerator, which knows
nothing about films.

This shows what happens in small networks with two inputs. How much real studies miss is a different question, and it
gets [its own protocol](../plan.md#11-extensions) before anybody answers it.

## From Python

```python
from mangrove.kinetics import region_events

film = region_events(before, after)  # two ExactMLP networks of the same shape
for event in film.events:
    print(float(event.after), len(event.born), "born,", len(event.died), "died")
```
