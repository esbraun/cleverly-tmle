"""Primary fit and replay for curve-levels-g31-weighted-per-horizon-n2000."""

from tests.studies.canonical_curve_levels import PrimaryRunner

_runner = PrimaryRunner("curve-levels-g31-weighted-per-horizon-n2000")
STUDY = _runner.STUDY
PRIMARY_N = STUDY.n
PRIMARY_REPLICATES = STUDY.replicates
CONFIGURATION = _runner.CONFIGURATION
TRUTH = _runner.TRUTH
draw_from_seed = _runner.draw_from_seed
draw_scenario = _runner.draw_scenario
draw_and_fit = _runner.draw_and_fit
