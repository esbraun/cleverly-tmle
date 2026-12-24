# Omitted-variable bound limits at the default level (X321)

This directory holds a repeated-sampling study of the one-sided confidence limits of
`omitted_variable_bounds`, read at the 95% level that the package reports by default and at 97.5%.
Its cells are the fits of `ovb-limit-coverage` (O1 to O5) and the gated fits of
`learned-rule-ovb-limits` (S1 to S7), each at the default strengths (`cf_y = cf_d = 0.03`) and at
the strengths of those studies (`cf_y = 0.3`, `cf_d = 0.2`).

**Status: run and registered.** The declared run at commit 3c19a0c6 passed every gate. Each
`ovb_limit` row of the registry cites its cells for both levels.

| property family | role | rule |
| --- | --- | --- |
| `default_level_coverage` | positive | the coverage of the 95% limit inside 0.92 to 0.98, the refusal rate below the cell's bound, at least 0.90 of the draws in the scope of the row, and a 97.5% limit that covers more often |
| `upper_level_coverage` | positive | the coverage of the 97.5% limit at or above 0.955 |
| `level_control` | control | the limit read at 85% falls below 0.92 |
| `wide_level_control` | control | the limit read at 99.5% lies above 0.98 |

Each cell has 20,000 property draws and, outside S5, 4,000 primary draws, all at `n = 2000`. The
two ends of the controlled direct effect at `Z = 1` are diagnostic.

No canonical implementation is compared. `equivalence.csv` is empty and schema-valid.

The run takes two shards and a merge, from the repository root:

```bash
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python -u -m tests.canonical.ovb_limit_default_level.regenerate --output <empty dir 1> --jobs <cores> --shard 1/2
python -u -m tests.canonical.ovb_limit_default_level.regenerate --output <empty dir 2> --jobs <cores> --shard 2/2
python -u -m tests.canonical.ovb_limit_default_level.regenerate --output <empty dir> --jobs <cores> --merge <dir 1> <dir 2>
```

The declarations are in `tests/studies/ovb_limit_default_level.py` and
`tests/studies/ovb_limit_default_level_properties.py`. The design test is
`tests/unit/test_ovb_limit_default_level_design.py`.
