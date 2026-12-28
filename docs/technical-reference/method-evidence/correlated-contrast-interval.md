---
orphan: true
---

# Correlated contrast interval

This study is designed to test the [interval for a difference of bounded means](../inference.md#small-sample-scale).
It has no results yet. Its primary law compares a doubling of treatment odds
with the known natural course. The two risks are 0.045 and 0.0045, with treatment
probability 0.5. A second independent stream repeats that comparison.

Each cell has 4,000 replicates. Lost and withheld fits count as misses.
The 99% Clopper-Pearson interval for coverage must lie within [0.92, 0.98].
Each tail's 99% lower limit must be at most 0.040. The seven cells designed to
expose hidden variance require only the coverage floor, since widening can be
conservative by design. On those draws the interval without the supplement must
fail the floor. The low-correlation cell also checks MOVER, and the two-node
stochastic cell checks summing plain residual squares across groups.

The remaining comparisons test the direction of the skew correction, excess
length under small changes in odds and the cost of widening when policies
differ on few rows. The hidden-side and two-direction cells limit mean length
to 1.5 and 1.03 times the length without the supplement, respectively.
The targets are analytic except for the dynamic regimen, evaluated by quadrature.
There is no known independent implementation of this interval for a TMLE curve.
