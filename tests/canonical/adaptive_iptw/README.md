# AdaptiveIPTW gate evidence (`adaptive-iptw`)

This study fits `AdaptiveIPTW` on exact laws. It tests the targeted and one-step forms, the
mechanism learners that the theory allows, and the cases where the theory predicts a bias. It is
Python only. The R `drtmle` comparator is declared as `STUDY.pending_reference` and ran in the
pairing study `adaptive-iptw-pairing` (`tests/canonical/adaptive_iptw_pairing`).

| file | role |
| --- | --- |
| `tests/studies/canonical_adaptive_iptw.py` | The record, the fits, the scenes, the readers, the truths and the primary phase. |
| `tests/studies/adaptive_iptw_properties.py` | The property families and their rules. |
| `tests/studies/adaptive_iptw_laws.py` | The laws P, PD, VL1 and VL0, their exact truths and the learners. |
| `tests/unit/test_adaptive_iptw_study_design.py` | The design test: items 1 to 8 of the plan. |
| `tests/unit/_adaptive_iptw_study_support.py` | The population engine that the design test reads. |

## State of this directory

The directory holds the driver and the committed artifacts of the declared run. The run is the
repeat after the fold-wise reduced regression replaced the pooled one. The study is registered
in `tests/studies/evidence/registry.py`, with the `reporting` publication policy and the
`pending_reference` `drtmle`. The evidence page is
`docs/technical-reference/method-evidence/adaptive-iptw.md`. The red cells have owners in
`tests/studies/evidence/red_cells.py`. The support rows `AI.*` in
`src/cleverly/_support_rows.py` cite the cells of the study. Each red cell that a row cites carries
its disposition in `tests/studies/evidence/support_dispositions.py`. The diagnostic of the
composite cell that was red at 400 draws is `tests/diagnostics/adaptive_iptw_composite_l3/`.

The design test sets every count in `canonical_adaptive_iptw.py`. It fails when a constant
differs from its computation. Fix-7 part E sized the bias and calibration families family-wise:
each family passes together with probability 0.95, and every row still passes with 0.90 on its
own. The committed artifacts are the run at these counts, from a clean checkout of `e4138ae`. The
run before kept the earlier counts (`R_CAL` 2,000, `R_BIAS` 400, `R_LADDER` 1,000, `R_RAISED`
`p_rate` 600 and `rm` 800), and its draws are the prefix of this one.

| constant | value | rule |
| --- | --- | --- |
| `R_CAL` | 4,400 | Smallest multiple of 400 at which the 31 calibration cells pass together with probability 0.95 at target (0.998) and each cell passes with 0.90 given its frozen 2,000-draw pilot reading at `305c37c`, the prefix of the run (the clustered `ey0` cell, 0.926). |
| `R_BIAS` | 1,200 | Smallest multiple of 400 at which the bias family passes with probability 0.95 (0.962 with `R_LADDER`). The family is the gated bias rows, the ladder rungs, the targeted necessity rows, their displacements and the slope. |
| `R_RAISED` | none | No scene needs more than `R_BIAS`. |
| `R_LADDER` | 1,400 | Smallest multiple of 200 at which the same family reaches 0.95 at `R_BIAS`. |
| `R_VL` | 1,200 | The spread interval excludes 1 with probability 0.95 (0.961). |

**Role rule** (item 2, rev 3.9). A row with `|b| <= 0.05` is positive. A row with `|b| >= 0.5` is
a control. A row between the two stays positive only when some declared `R` of at most 1,600
passes it with probability 0.90 and `|b(4n)| < |b(n)|`. Any other middle-band row goes to
reporting before the run (`DESIGN_ROUTED`). The set is empty now. The law P `rate` rows are in
the middle band, and their bias falls with `n`.

**Law M `rate` rows.** Law M is not H1. A shift of the logits along a covariate breaks the level
sets of each `g_a`, so the validity term is first order and `b` grows with `n`. The review of
rev 3.8 found this (`b` of `ey[low]`: -0.198 at n = 2,000 and -0.375 at 32,000). The learner
now shrinks each arm probability to uniform by `2 n^(-1/3)`. Each shrunk probability is a
function of the true one, so the level sets survive and `b` is below 1e-3 at every `n`. The
VL1 `level_set_breaking` control measures the failure itself.

**Expected red rows.** At target, a correct run shows about 0.04 red rows by chance: 0.00
calibration rows and 0.04 bias, ladder and necessity rows (`EXPECTED_CHANCE_REDS`). Given the
frozen 2,000-draw pilot readings at `305c37c`, the calibration cells expect about 0.26 reds.
`RED_READING` in the runner module holds the reading of a red row, and `regenerate.py` repeats
it.

**Calibration sensitivity.** At `R_CAL = 4,400` a row passes when the estimated ratio lies in
about [0.957, 1.043]. A true ratio of 0.98 passes with probability 0.99, and 0.97 with
probability 0.90. The clustered `ey0` cell read 1.030 (0.990 to 1.072) at 2,000 draws. A pass
there means equivalent within 7%, not calibrated at 1. The registered 2,000 draws are read again
inside the 4,400 (a second look), which at most about doubles a cell's false-pass rate, to about
0.01. The registered run reads 1.005 (0.978 to 1.034) there.

**Duplicate verdicts.** A `targeting_necessity` targeted row reads the same estimates as the
`bias` row of the same key, so the evidence page counts that verdict once.

Two limits of the instruments. The necessity variance bound assumes independent arms. The
exact paired variance is smaller (`rm_d`: probability 0.999 instead of 0.961). The pairing
study ran the R comparator, and `pending_reason` points to it.

## Edits after the run

The run before Fix-7 part E had two hand edits to `configuration` in `manifest.json`
(`failure_bound` and `replicates`). The Fix-7 regeneration writes its manifest whole, so the
edits no longer apply.

## Run

Run a disposable smoke of the primary and property phases into a scratch directory:

```bash
python tests/canonical/adaptive_iptw/regenerate.py --replicates 20 --output /tmp/adaptive-iptw-smoke
```

A `--replicates` count other than 4,400 (`R_CAL`) runs the primary phase only. For the property phase,
call `adaptive_iptw_properties.generate_property_rows(n_jobs=1, budget=20)`.

Run the declared study from a clean, pushed tree on one thread per library:

```bash
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 NUMEXPR_NUM_THREADS=1
python tests/canonical/adaptive_iptw/regenerate.py --output /tmp/adaptive-iptw-run-1 --jobs 4
```

Resume a stopped run at the same commit with a new empty `--output`. The checkpoints sit in
`~/.cache/cleverly/runs/adaptive-iptw/<key>`. A container that loses `~/.cache` restarts the
run, which costs about 10 CPU-hours at the part E sizes (2.4 times the earlier run, by a timed smoke). After the run, refresh the document:

```bash
python -m tests.studies.evidence.document --slug adaptive-iptw
```
