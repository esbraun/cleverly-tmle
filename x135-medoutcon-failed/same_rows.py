"""Check the finalizing rerun's medoutcon rows equal the refused run's (re-review R5).

    python same_rows.py <refused ref dir> <rerun output dir>
Exits 0 when every medoutcon estimate and std_error matches exactly, else prints the worst and
exits 1.
"""

import sys

import pandas as pd

keys = ["scenario", "replicate", "estimand"]
old, new = (
    pd.read_parquet(f"{d}/replicates.parquet").query("implementation == 'medoutcon'")
    for d in sys.argv[1:3]
)
joined = old.merge(new, on=keys, suffixes=("_old", "_new"), validate="one_to_one")
worst = max(
    (joined[f"{c}_old"] - joined[f"{c}_new"]).abs().max() for c in ("estimate", "std_error")
)
print(f"{len(joined)} of {len(old)} medoutcon rows joined; largest difference {worst:.3g}")
sys.exit(0 if len(joined) == len(old) == len(new) and worst == 0 else 1)
