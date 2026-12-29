"""Run the declared primary and properties with resumable parallel checkpoints.

Diagnose a red cell on its recorded draws. Inspect lost fits, bias, reported
SE against empirical SD and both tails. Never move the correlation cutoff.
A confirmed shortfall at rare_tilt, rare_tilt_down, small_tilt, thin_tilt
or subset_pair stops the merge for a new plan. If only policy_pair or
static_pair fails, mark differences on that route using the new interval
experimental until repaired. Failure at hidden_side, empty_side, graded_pair,
two_parts, tied_parts, low_correlation, two_ways or two_stochastic stops the
merge for a new plan for the added variance. Diagnose a changed committed
verdict before declaration. A confirmed red supported row blocks the merge.
"""

from pathlib import Path

from tests.canonical.declared_run import run
from tests.studies import correlated_contrast_interval as study

if __name__ == "__main__":
    run(study, study, here=Path(__file__).resolve().parent)
