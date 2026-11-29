# Ratio trimming on the hazard LTMLE (`option-ratio-trim-hazard`)

This study measures `LTMLE(survival_model="hazard", ratio_trim=q)`, which caps every per-node
factor of the hazard clever covariate's weight at the regimen's quantile `q` of all per-node
factors, at every arm, on a three-node survival law with weak support (X80 plan section 5).
Under a binding trim each regimen is targeted by its own walk inside the fit. The trimmed fit
withholds its interval, so the study reads the point estimate only. It has no comparator: every
cell is read against the exact truth.

On law `LH` the study's trim binds at node 1 only. A later node's factor is `1 / c`, at most
1.0821, below every threshold of the law (the smallest is 1.488), so no fit caps a later-node
factor and the study reports the trimmed share at node 1 alone. The later-node cap is covered by
the fast-tier held-law hand check,
`tests/unit/test_longitudinal_ratio_trim_hazard.py::TestTheHandConstruction::test_the_held_weights_equal_the_hand_construction`,
whose threshold lies below one and so caps every later factor, and by its `node_one_only`
mutation control for both algorithms
(`TestMutationControls::test_capping_node_1_alone_fails_for_both_algorithms`).

| file | role |
| --- | --- |
| `tests/studies/canonical_option_ratio_trim_hazard.py` | The record and the primary phase. |
| `tests/studies/option_ratio_trim_hazard_properties.py` | The property families and their rules. |
| `tests/studies/_option_trim_hazard_law.py` | The law, learners, fits, thresholds, trimmed shares and exact-law limits. |
| `tests/studies/option_ratio_trim_hazard_pilot.py` | The pre-read pilot and its committed summary. |
| `tests/unit/test_option_ratio_trim_hazard_design.py` | The design test: every declared number, recomputed. |
| `tests/unit/test_option_ratio_trim_hazard_witness.py` | The fast-tier exact-law witnesses and mutation controls. |
| `tests/unit/test_longitudinal_ratio_trim_hazard.py` | The hand-construction checks of the trimmed weight on every engine. |

## State of this directory

Declared, not registered. The record, the 57 property cells, the exact limits, the red-cell
reading (`regenerate.py`) and the planning replicate count are fixed, and the design review's
findings are resolved in the declaration. The pilot (`option_ratio_trim_hazard_pilot.py`, 1,000
draws of every fit) comes next, and the design test reads its summary to confirm or raise the
replicate count. The rule is met by 4,600 when every pilot value sits at the 0.12 SD ceiling, but
a spread between cells inside the ceiling can need more, so the count is capped at `R_MAX` =
4,600 (`regenerate.py`). A count above the cap, or no count, is a finding before the run, with the
same end as a value above the ceiling. The declared run follows. No run has written into this directory, and the
record is not in `registered()`.

The red-cell reading gates 17 rows: the 16 point and necessity cells and the primary truth row.
Every one is a bias row, so a red row is never a finite-sample red and never ends as an owner
row. A control passes only if it is also equivalent to its exact limit: the 99% interval of its
errors about the limit must lie inside the positives' margin of 0.25 SD. That check is part of
the control's published verdict, so a control off its limit is red in `properties.csv`. Every
cell and the primary run 1,200 replications, the count the sizing rule gives at the planning
bias of 0.05 SD.

The primary row is point-only, so it passes on the bias leg alone. A smoke run cannot pass it: at
2 replicates the interval of the standardized bias is far wider than the 0.25 margin. Its
published plug-in SE ratio (about 0.4) and coverage (about 0.55) are diagnostics of a trimmed
fit, not an interval failure.

## Run

Run a disposable smoke of the primary phase:

```bash
python tests/canonical/option_ratio_trim_hazard/regenerate.py --replicates 2 --output /tmp/option-ratio-trim-hazard-smoke
```

Run the declared study, after the design review and the pilot:

```bash
python tests/canonical/option_ratio_trim_hazard/regenerate.py --output <empty scratch directory>
```
