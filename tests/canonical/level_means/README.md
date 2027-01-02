# Conditional interval study for rule means

The study asks whether widening a
binary mean interval after one constant final treatment level covers the original
population mean on the selected samples. A study pass gives no general conditional
coverage or standard error calibration claim. No external implementation matches the
allowance. The independent calculation in `study.py` uses the private ordinary estimate,
its recorded score and the preceding clever covariate. Unit tests check the separate
terms, including nonzero drift and deliberate faults.

Use one independent generator per row with key [root, cell, index, 1, 9] and a zero-based
index. Reserve 38762012 for timing and 38762013 for the registered run. Shard s of eight
takes indices s−1 modulo eight. Reject samples before fitting only. Never replace a failed
fit. In cell 1 the targeting step has no finite solution when every untreated
person above the cutoff has the outcome that no treated follower has. The library then
withholds the interval. Such a sample stays in the cell and counts as a miss, with length
1 and ordinary length 0. In 100,000 samples on another seed root the rate was .00071. The
merge prints the count, and more than six turn the cell red. The targeting step of cells
2 through 6 has one column, so it fails only if all followers share one outcome, which
has probability below 1e-9. Any other withheld interval stops the run. For all other samples of cells 1 through 8 require a nonempty constant set of treated followers at the
final visit. Require the public interval to contain the ordinary interval and match
the independent calculation at relative tolerance 1e-10 and absolute tolerance 1e-13.
Record coverage and length for the public, ordinary and score-only intervals, follower
count, plan mass, both allowances, truth, estimate and ordinary and widened standard errors.

The default fit uses one-fold iterated LTMLE with linear outcome and logistic treatment
regressions. In the one-visit law W is uniform, treatment is independent with probability
.4, and the rule treats above .98. Risk is .005 for treated people above the cutoff
and .4 elsewhere.

| Cell | Draws | Law and target | Required result |
| --- | ---: | --- | --- |
| 0 | 32 | 400 rows, cutoff .5, risks .4 and .2, both follower groups varying. Alternate longitudinal and point fits | Exact match to the parent for estimate, curve, variance, standard error, limits, p-value, status and support label |
| 1 | 2000 | 1000 rows, point logistic TMLE, .3921 | At least 1871 covered |
| 2 | 2000 | Same law, pooled five-fold LTMLE | At least 1871 covered |
| 3 | 4000 | 400 rows, cutoff .5, risks .03 and .2, .115 | At least 3724 covered and mean width at most 2.5 times ordinary |
| 4 | 2000 | 1000 rows, fair first treatment and covariate, second treatment probability .03 above .85 and .4 elsewhere. Treat everyone first and only above .85 second. Risk .5 if treated above .85 at the second visit, .4 otherwise. Target .415 | At least 1871 covered |
| 5 | 2000 | Replace six of 1000 rows with W=.999, treated, weight 30 and a common fair outcome. Redraw both bit and background until agreement. Target (994 × .3921 + 90)/1174 | At least 1871 covered |
| 6 | 2000 | Fixed 5656-row design in hard(), common fair bit on four followers and independent binomial counts with sizes 2376 and 24 at .0175. Target 54/2424 | At least 1871 covered |
| 7 | 1000 | Cell 4 law, omit plan mass on the same rows | No losses and at least eight rescues with mass |
| 8 | 1000 | Cell 6 law, ordinary interval | At most 896 covered |

The coverage gates invert two-sided exact 99% intervals against .92. Cell 8 uses
the upper endpoint, cells 1 through 6 use the lower. Cell 7 has one-sided sign
probability at most 1/256. The size command reports joint power by a union bound,
assuming .95 coverage, the cell 1 rate above, expected width excess over 2.5 times ordinary at most −.06,
.04 rescue probability, .63 ordinary coverage in cell 8 and successful fits.
Stop on any other failure and retain all rows for diagnosis. Run only after review.

The first run stopped at cell 1, index 1331, on a withheld interval that the driver did not
expect. No gate was read. The rule for separated samples was added then, with the same laws,
seeds and gates. The second run drew all rows again and returned the 14,198 finished rows byte
for byte.

## Results

Every gate passes. `verdicts.csv` holds the counts and mean lengths, `rows.parquet` every draw
of cells 1 to 8 and `run.json` the commit of the run. Cell 0 equals the parent in all 32 rows.
