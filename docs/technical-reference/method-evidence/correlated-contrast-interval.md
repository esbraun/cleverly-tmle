---
orphan: true
---

# Correlated contrast interval

This study is designed to test the [interval for a difference of bounded means](../inference.md#small-sample-scale).
It has no results yet. Its primary law compares a doubling of treatment odds
with the known natural course. The two risks are 0.045 and 0.0045, with treatment
probability 0.5. A second independent stream repeats that comparison.

Each cell has 4,000 replicates. Lost and withheld fits miss coverage.
Each lost fit also counts against each tail separately and cannot help a
control fail. More than 1% failed fits fails a cell. A withheld interval
stays in the rows and does not count toward that limit. Every kept fit in
a cell with a control must use the skew-widened $t$.

The 99% Clopper-Pearson interval for coverage must lie within [0.92, 0.98].
Each tail's 99% lower limit must be at most 0.040. The seven cells designed to
expose hidden variance require only the coverage floor, since widening can be
conservative by design. On those draws the interval without the supplement must
fail the floor. The low-correlation cell also checks MOVER, and the two-node
stochastic cell checks summing plain residual squares across groups.

The remaining comparisons test the direction of the skew correction, excess
length under small changes in odds and the cost of widening when policies
differ on few rows. The hidden-side and two-direction cells limit the mean
of the per-fit length ratios to 1.5 and 1.03, respectively. Each ratio
divides the reported length by the length without the supplement.

The rows retain the support label. In design checks, every fit of
`policy_pair` and `two_stochastic` read `experimental`, as did about 25%
of `rare_tilt_down` and 23% of `low_correlation`. Coverage on those laws
does not establish support for the route.

Unit tests and design pilots supply the evidence for ordering by the
probability before bounding and for the second set of cuts, which orders
followers by full path weight. The study cells do not isolate those two
parts of the rule.

The targets are analytic except for the dynamic regimen, evaluated by quadrature.
There is no known independent implementation of this interval for a TMLE curve.
