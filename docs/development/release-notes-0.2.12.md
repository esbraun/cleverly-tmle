# cleverly 0.2.12

## Changed

- `StructuralNestedMean`: a repeated fit counts each distinct split once. A drawn split that
  holds out the same groups of rows as an earlier one is drawn again, duplicate frozen splits or
  seeds are refused, and a clustered fit at two to four folds whose clusters cannot supply 11
  distinct splits is refused with a message naming the cluster count (two clusters with
  `repeats=11` used to fit). A repeated fit that combines an even number of splits, or uses
  user-supplied frozen folds, reads `experimental` with a reason.
