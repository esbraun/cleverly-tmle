# Study of the `poor_overlap` caution

`tests/studies/caution_counts.py` holds the laws, the seeds, the gates and the controls. The
[evidence page](../../../docs/technical-reference/method-evidence/caution-counts.md) gives the
results.

| file | content |
| --- | --- |
| `rows.parquet` | one row for each estimate of each sample: whether its interval covers (empty when withheld), whether the caution fired, whether a count was unread, and the codes of all its cautions. A sample that the library refused has one row with the code `refused` |
| `verdicts.csv` | the counts that the gates read, and the intervals with no caution of any kind |
| `run.json` | the commit, the seed roots, the time, the samples of each law and the hashes |

The run is at the commit that `run.json` names, before the cautions replaced the support label in
the output. The full record of the run, with the value and the line of each caution, is not
committed. Its hash is in `run.json`. Nothing reruns for a change of a text. Rerun the study when
a change moves the two counts in `src/cleverly/inference/_readings.py` or their lines in
`overlap_cautions` of `src/cleverly/_cautions.py`.
