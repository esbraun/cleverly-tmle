# Ratio trimming on the hazard LTMLE (`option-ratio-trim-hazard`)

This study measures `LTMLE(survival_model="hazard", ratio_trim=q)`, which caps every per-node
factor of the hazard clever covariate's weight at the regimen's quantile `q` of all per-node
factors, at every arm, on a three-node survival law with weak support (X80 plan section 5).
Under a binding trim each regimen is targeted by its own walk inside the fit. The trimmed fit
withholds its interval, so the study reads the point estimate only. It has no comparator: every
cell is read against the exact truth.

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

Declared, not registered. The record, the cells, the exact limits, the red-cell reading
(`regenerate.py`) and the planning replicate count are fixed. The design review comes next, then
the pilot (`option_ratio_trim_hazard_pilot.py`, 1,000 draws of every fit), whose summary the
design test reads to confirm or raise the replicate count, then the declared run. No run has
written into this directory, and the record is not in `registered()`.

The primary row is point-only, so it passes on the bias leg alone. A smoke run cannot pass it: at
2 replicates the interval of the standardized bias is far wider than the 0.25 margin.

## Run

Run a disposable smoke of the primary phase:

```bash
python tests/canonical/option_ratio_trim_hazard/regenerate.py --replicates 2 --output /tmp/option-ratio-trim-hazard-smoke
```

Run the declared study, after the design review and the pilot:

```bash
python tests/canonical/option_ratio_trim_hazard/regenerate.py --output <empty scratch directory>
```
