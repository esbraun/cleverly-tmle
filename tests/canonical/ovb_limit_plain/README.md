# Omitted-variable bound limits of a plain fit (X326)

This directory holds a repeated-sampling study of the one-sided confidence limits of
`omitted_variable_bounds` on a complete-data fit of two arms, read at the 95% level that the package
reports by default and at 97.5%. Its ten cells differ in the outcome, the folds, the size, the
number of covariates and the learners.

| property family | role | rule |
| --- | --- | --- |
| `default_level_coverage` | positive | the coverage of the 95% limit inside 0.92 to 0.98, the refusal rate below 0.015, at least 0.90 of the draws in the scope of the row, and a 97.5% limit that covers more often |
| `upper_level_coverage` | positive | the coverage of the 97.5% limit at or above 0.955 |
| `level_control` | control | the limit read at 85% falls below 0.92 |
| `wide_level_control` | control | the limit read at 99.5% lies above 0.98 |
| `moved_logit_control` | control | the 95% limit of the rule before X326, on the lower end of the arm-1 mean at `cf_y = cf_d = 0.5`, falls below 0.92 |

A cell has 20,000, 24,000 or 60,000 property draws and 4,000 primary draws, at `n = 2000` or
`n = 8000`. `ovb_limit_plain_pilot.csv` and `ovb_limit_plain_pilot_nuisances.csv` beside the study
modules hold the pilot that set these counts, on seeds of its own.

No canonical implementation is compared. `equivalence.csv` is empty and schema-valid.

The run takes eight shards and a merge, from the repository root:

```bash
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python -u -m tests.canonical.ovb_limit_plain.regenerate --output <empty dir i> --jobs <cores> --shard <i>/8
python -u -m tests.canonical.ovb_limit_plain.regenerate --output <empty dir> --jobs <cores> --merge <dir 1> ... <dir 8>
```

The declarations are in `tests/studies/ovb_limit_plain.py` and
`tests/studies/ovb_limit_plain_properties.py`. The design test is
`tests/unit/test_ovb_limit_plain_design.py`.
