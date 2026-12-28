# The targeting floor of the outcome scale (X337)

This directory holds a repeated-sampling study of `submodel_alpha="auto"`, the default that resolves
the floor of a logistic targeting step from the sample. One sample of each cell is fitted once for
each floor. Two cells read `variance="policy_weighted"` on that default.

| gate | role | rule, on a 99% interval |
| --- | --- | --- |
| bias, and its control at the fixed floor | positive, control | the standardized bias inside ±0.15, and wholly outside it for the control |
| SE ratio and coverage | positive | inside [0.93, 1.07] and [0.92, 0.98] with two fitted models |
| runaway, converged share, mean difference | positive | unpruned tree hazards stay as stable as at the fixed floor |
| spread, and its control at 1e-9 | positive, control | the SD of the estimate against the one at the fixed floor, with one nearest neighbour |
| policy-weighted interval, and three controls | positive, control | the rules of `mtp-policy-variance` on the default floor |

`gates.csv` holds the 108 gates and `readings.csv` every reading. One estimate is red, the untreated
risk by visit 1 in `hazard_fitted`; `tests/diagnostics/x337_outcome_floor` holds its diagnosis.

The three shards ran at commit `12fe60a9`, where the study was `gated`. The merge ran at `df7b4bcf`,
where the policy is `reporting`, the route of a red cell without a defect. No row was fitted again.
Two later edits change no result: `_spread` returns 0 for an empty cell, and `differential_cells` names
fewer cells of the property differential. `gates.csv` recomputes unchanged.

No canonical implementation is compared. `equivalence.csv` is empty and schema-valid.

The run takes three shards and a merge, from the repository root:

```bash
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python -u -m tests.canonical.outcome_floor_targeting.regenerate --output <empty dir i> --jobs <cores> --shard <i>/3
python -u -m tests.canonical.outcome_floor_targeting.regenerate --output <empty dir> --jobs <cores> --merge <dir 1> <dir 2> <dir 3>
```

The declarations are in `tests/studies/outcome_floor_targeting.py`, its `_law` and its `_properties`
module. The design test is `tests/unit/test_outcome_floor_targeting_design.py`.
