# Learned-rule omitted-variable bound limits

This directory holds the gated repeated-sampling study of X11 part (n2). It measures the one-sided
confidence limits of the omitted-variable bound of a learned-rule value, of its strata, levels and
contrasts, and of the value of the optimal rule: the fold-norm scale
`nu_bar = sum_v omega_v nu_v` and, on the optimal value's upper side, the exact known scale or the
majorant `M`. **Status: run and registered.** The declared run (commit 80da1a41) passed every gate, and eight `ovb_limit` registry rows, one per feature rule of the gated cells, cite it. [The method-evidence page](../../../docs/technical-reference/method-evidence/learned-rule-ovb-limits.md) reads the results.

| part | declaration |
| --- | --- |
| cells | S1 fold-evaluated, S2 stacked, S3 split mean (`repeats=5`), S4 strata (V = 5, three strata and the marginal), S5 intermediate (both levels), S6 contrasts (`Static(0)` and the natural course), S7 optimal value with the known `g`: gated, 26 rows. S8 three arms, S9 optimal value with the estimated `g`, S10 the same in sample: reporting, 6 rows, because their estimates read experimental |
| laws and fits | each cell reuses a shipped X11 law module and its declared learners (`tests/studies/_learned_rule_ovb_limits_law.py`); n = 2,000 everywhere |
| strengths | calibration `(cf_y, cf_d, rho) = (0.3, 0.2, 1)`, S = 0.274; necessity `(0.5, 0.5, 1)`, S = 0.707; limits read at `level=0.975` |
| row | one end of one bound: its center `psi +/- S * scale`, the SD of its own curve under the cell's variance rule, and the reported interval rule about the center at that SE (`bound_limits`), its own side clamped at the point end as the package clamps it; that limit reproduces the reported one to 1e-10, or the run stops. Each row records whether the clamp moved it |
| refusals | read from `SensitivityBounds.limit_refusal`: a refused end is a withheld property row (`withheld=1`, `refusal=<key>`) whose bands are not read, and each gated positive's refusal rate must have its 99% upper bound below its cell's bound (0.12 at S5, whose `z = 0` refuses on about 5% of fits and `z = 1` on under 1%, and 0.015 elsewhere). A refused draw lowers its cell's requested count; `failed_replicates` counts recorded failures only. In the primary phase, which S5 does not have, a refusal raises `LimitRefused`, a recorded failure |
| clamp | read from `SensitivityBounds.limit_clamped`, checked against the rebuilt read, and published per row |
| conditional coverage | each calibration positive's draws, two-sided coverage with its 99% Clopper-Pearson interval, and one-sided coverage with its 99% upper bound, by its smallest fold t-ratio in (2, 3], (3, 4] and above 4: diagnostic, with the (2, 3] bin's difference from the draws above 3 and the declared reading of that bin in `near_cutoff_suspect` (from the 95% bounds `near_cutoff_coverage_upper95` and `near_cutoff_one_sided_upper95`) and `near_cutoff_specific` |
| truth | per draw: every fold rule refit with `fit_on_rows` and required to equal the stored fold rule on every row (rule L4); `theta_n +/- S sigma_0 nu_bar_n` on the law module's trapezoid grid; the optimal upper end `theta_s + S sigma_0 nu_sup` (S7) or `theta_s + S sigma_0 sqrt(M)` (S9, S10) |
| `scale_ordering` | `nu_n <= nu_bar_n` and `nu2_sup <= M` with floor 1e-12 on every draw; a violation raises and stops the run |
| primary | 4,000 draws per gated cell but S5, read by the shared performance tests: at the property phase's count its bias leg tolerates the same bias |
| `interval_calibration` | 4,000 draws per cell; positive: SE-ratio band, coverage band and bias equivalence, with its clamp rate and one-sided coverage published; `inflated_se_control` (SE x 1.5) must leave the band above; S8 to S10 rows are diagnostic |
| `rule_bound_necessity` | `stratum_share` (S4), `level_mask` (S5), `difference_known` and `difference_natural_course` (S6), `upper_scale` (S7), each against its positive end on the same draw; least displacement at least 0.25 positive-arm SDs |
| diagnostics | `reporting_necessity` (`upper_scale` at S9), `exact_endpoint_coverage` on all 32 ends, `fold_norm_gap` on `weak_blip` and `exceptional` (1,000 draws each, S1's fit) |
| seeds | `seed=20891284`, `resampling_seed=20891285`, chosen so that no declared sample seed equals another X11 study's, a committed X11 pilot's or a smoke seed |
| comparator | none: no maintained package computes this bound for a learned-rule value |

The sizing pilot is `tests/studies/learned_rule_ovb_limits_pilot.py` (400 draws per cell on its own
stream); its committed summary `tests/studies/learned_rule_ovb_limits_pilot.csv` feeds
`tests/unit/test_learned_rule_ovb_limits_design.py`, whose pilot checks skip until it exists. The
registry rows a pass would add and the red-cell readings are declared in
`tests/studies/learned_rule_ovb_limits.py` (`LIMIT_ROWS`, `RED_CELL_READINGS`).

## Run

A declared run takes `--output` and `--jobs` only, with one thread per numerical library, from a
clean tree whose HEAD is pushed:

```bash
python -u -m tests.canonical.learned_rule_ovb_limits.regenerate --jobs <cores> --output <empty scratch directory>
```

A smoke run passes another `--replicates` and writes outside the repository:

```bash
python -u -m tests.canonical.learned_rule_ovb_limits.regenerate --replicates 2 --jobs 2 --allow-failures --output <scratch> --property-harness-check 2
```
