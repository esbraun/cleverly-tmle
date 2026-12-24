# Clustered TMLE when few sites respond to treatment (`clustered-site-composition`)

This study measures the clustered interval of in-sample and stacked `TMLE` when a tenth, half or all
of the clusters respond to treatment, at 26, 52 and 104 clusters. It licenses no support row. Its
readings where a tenth respond are stated limits of `T11.in_sample`, `T11.stacked` and `T12`, each on
the row its design reads. It has no comparator.

| file | role |
| --- | --- |
| `tests/studies/clustered_site_composition.py` | The record, the laws, the designs and the primary phase. |
| `tests/studies/clustered_site_composition_properties.py` | The property cells, the declared reading and its clauses. |
| `tests/unit/test_clustered_site_composition_design.py` | The design test: every declared number, recomputed. |
| `pilot-readings.csv` | The pilot readings that the predictions were computed from. |
| `readings.csv` | The declared reading of each cell with rare responders. |
| `composition.csv` | Coverage by the number of responding clusters a draw holds. |

## State of this directory

Registered. The declared run at commit `c69b4202` is committed here. Five of 104 property cells are red,
all where a tenth of the clusters respond and cluster sizes are unequal. Each reads
`predicted shortfall`, and `X238-rare-clusters` owns them. The evidence page is
`docs/technical-reference/method-evidence/clustered-site-composition.md`.

## Run

Run the declared study (about 85 minutes on 4 cores):

```bash
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 NUMEXPR_NUM_THREADS=1 \
  python -m tests.canonical.clustered_site_composition.regenerate --output <empty scratch directory> --jobs "$(nproc --all)"
```
