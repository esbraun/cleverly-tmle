"""X341: one row per end of every probe, for evidence/summary.csv.

    python summarize.py RAW_DIR OUT.csv
RAW_DIR holds the files of tree_probe.py (`<cell>_<learner>_<n>.csv`), `lr.csv` of lr_probe.py,
`rule_boost_3000.csv` of rule_probe.py and `tilt_<learner>_<n>_<p>.csv` of tilt_probe.py.
`shift` is in standard errors: against the fit with the true nuisances (tree_probe), against the
study's own learners (lr_probe), or against the exact influence curve (the other two).
`coverage` is one-sided at 95%, and two-sided at 95% on a tilt. `coverage_true` is that of the
paired fit. `beyond` is the shift of an end, in standard errors of that end, less the shift of its own
estimate, in standard errors of that estimate. For a learned rule both are in standard errors of the end. `coverage_licensed` leaves out the draws that the registry does not license.
"""

import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

raw, rows = Path(sys.argv[1]), []


def add(key, x, shift, covered, licensed, **more):
    x = x.assign(shift=shift, covered=covered.astype(float), licensed=licensed.astype(float))
    inside = x.loc[x["licensed"] == 1.0, "covered"]
    n = len(x)
    rows.append(
        {
            **key,
            "draws": n,
            "shift": x["shift"].mean(),
            "shift_error": x["shift"].std() / np.sqrt(n),
            "coverage": x["covered"].mean(),
            "coverage_error": np.sqrt(x["covered"].mean() * (1 - x["covered"].mean()) / n),
            "licensed": x["licensed"].mean(),
            "coverage_licensed": inside.mean(),
            **more,
        }
    )


def true(s):
    return s.map({True: 1.0, False: 0.0, "True": 1.0, "False": 0.0})


def beyond_estimate(x, own):
    """The shift of an end less that of the estimate itself, draw by draw.

    Each shift is over its own standard error, and that of an end is the larger by 1% to 7%.
    """
    gap = x["shift"].to_numpy() - own.loc[x["draw"]].to_numpy()
    return {"beyond": gap.mean(), "beyond_error": gap.std() / np.sqrt(len(gap))}


for path in sorted(raw.glob("*.csv")):
    d = pd.read_csv(path, low_memory=False)
    if re.match(r"(C5|B5|AC10)_", path.name):
        refused = d[d["failed"].notna()].groupby(["estimand", "strength"]).size()
        d = d[d["failed"].isna()]
        own = {
            e: x.set_index("draw")["shift"]
            for e, x in d[(d["strength"] == "none") & (d["end"] == "lower")].groupby("estimand")
        }
        for (e, s, end), x in d.groupby(["estimand", "strength", "end"], sort=False):
            first = x.iloc[0]
            add(
                {
                    "group": "plain",
                    "law": first.cell,
                    "learner": first.learner,
                    "n": first.n,
                    "covariates": 3 if first.cell == "AC10" else 10,
                    "target": e,
                    "strength": s,
                    "end": end,
                },
                x,
                x["shift"],
                true(x["covered"]),
                true(x["licensed"]),
                **beyond_estimate(x, own.get(e)),
                coverage_true=true(x["covered_true"]).mean(),
                refused=refused.get((e, s), 0),
                error_alpha=x["err_alpha"].mean(),
                error_q=x["err_q"].mean(),
            )
    elif path.name == "lr.csv":
        d = d[d["failed"].isna()]
        wide = (
            d.drop(columns="failed")
            .pivot(index=["draw", "strength", "end"], columns="learner")
            .dropna()
        )
        for (s, end), x in wide.groupby(["strength", "end"], sort=False):
            y = pd.DataFrame({"a": x[("error", "boost")]})
            shift = x[("error", "boost")] - x[("error", "declared")]
            gap = shift - (x[("own", "boost")] - x[("own", "declared")])
            add(
                {
                    "group": "learned_rule",
                    "law": "S1",
                    "learner": "boost",
                    "n": 2000,
                    "covariates": 2,
                    "target": "ey_learned_rule",
                    "strength": s,
                    "end": end,
                },
                y,
                shift,
                x[("covered", "boost")],
                x[("licensed", "boost")],
                beyond=gap.mean(),
                beyond_error=gap.std() / np.sqrt(len(gap)),
                coverage_true=x[("covered", "declared")].mean(),
            )
    elif path.name.startswith("rule_"):
        d = d[(d["level"] == 0.95) & d["covered"].notna()]
        for (s, end), x in d.groupby(["strength", "end"], sort=False):
            gap = (x["drift"] - x["own"]) / x["sd"]
            add(
                {
                    "group": "learned_rule",
                    "law": "constant rule",
                    "learner": "boost",
                    "n": x["n"].iloc[0],
                    "covariates": x["p"].iloc[0],
                    "target": "ey_learned_rule",
                    "strength": "measured" if s > 0.1 else "default",
                    "end": end,
                },
                x,
                x["drift"] / x["sd"],
                x["covered"],
                true(x["licensed"]),
                beyond=gap.mean(),
                beyond_error=gap.std() / np.sqrt(len(gap)),
            )
    elif path.name.startswith("tilt_"):
        learner = path.name.split("_")[1]
        for g, x in d.groupby("gamma"):
            add(
                {
                    "group": "tilt",
                    "law": "missingness tilt",
                    "learner": learner,
                    "n": x["n"].iloc[0],
                    "covariates": x["p"].iloc[0],
                    "target": "ey1",
                    "strength": f"gamma {g:g}",
                    "end": "both",
                },
                x,
                x["drift"] / x["sd"],
                x["covered"],
                true(x["licensed"]),
            )
out = pd.DataFrame(rows)
out.to_csv(sys.argv[2], index=False, float_format="%.4g")
