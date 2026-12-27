# ruff: noqa: E402 (the thread limits and the arguments are set before the numerical imports)
"""X341: the limits of a learned rule under boosting, on cell S1 of `learned-rule-ovb-limits`.

    PYTHONPATH=. python lr_probe.py OUT.csv DRAWS JOBS
Each draw is fitted with the study's learners (`declared`) and with boosting for both models
(`boost`), in the same folds. An end targets the value of the rule that the fit itself learned, as
in the study. A limit of a learned rule stands on the mean of the fold norms and not on the norm of the
combined rule, which gives the printed end. `error` is that center of the limit less its target, over the
standard error of the center, and `own` is the error of the estimate over the same standard error.
"""

import os
import sys
import warnings

for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[name] = "1"
warnings.filterwarnings("ignore")
OUT, DRAWS, JOBS = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
sys.argv = ["tree_probe.py", os.devnull, "B5", "boost", "2000", "1", "1", "1"]
from multiprocessing import Pool

import pandas as pd
import tree_probe  # the fast binning

from cleverly.exceptions import CapabilityError
from tests.studies import _learned_rule_law as base
from tests.studies import _learned_rule_ovb_limits_law as law

DECLARED = base.outcome_learner, base.treatment_learner
BOOST = (lambda: tree_probe.learners("boost")[0], lambda: tree_probe.learners("boost")[1])


def one(r):
    frame, rows = law.draw("S1", 2000, 343_000_000 + r), []
    parameter = law.PARAMETERS["S1"][0]
    for kind, (outcome, treatment) in (("declared", DECLARED), ("boost", BOOST)):
        base.outcome_learner, base.treatment_learner = outcome, treatment
        fit = law.fit("S1", frame, r)
        truth = law.parameter_truth("S1", parameter, law.split_rules("S1", fit))
        for name, (cf_y, cf_d) in (("default", (0.03, 0.03)), ("measured", (0.3, 0.2))):
            strength = law.strength_of(cf_y, cf_d, 1.0)
            try:
                b = law.ov.omitted_variable_bounds(fit, parameter.name, cf_y=cf_y, cf_d=cf_d)
                limits = b.ci_lower, b.ci_upper
                elements = law.ov.sensitivity_elements(fit, parameter.name)
            except CapabilityError as error:
                rows.append(
                    {"draw": r, "learner": kind, "strength": name, "failed": str(error)[:50]}
                )
                continue
            for side, end, limit in ((-1, "lower", limits[0]), (1, "upper", limits[1])):
                target = truth.target(end, strength)
                read = law.end_reading("S1", fit, parameter, elements, b, end)
                rows.append(
                    {
                        "draw": r,
                        "learner": kind,
                        "strength": name,
                        "end": end,
                        "failed": "",
                        "error": (read.center - target) / read.std_error,
                        "own": (fit[parameter.name].psi - truth.value) / read.std_error,
                        "covered": float(side * (limit - target) >= 0),
                        "licensed": float(b.limit_reading.licensed),
                        "supported": float(fit[parameter.name].support.label == "supported"),
                    }
                )
    return rows


if __name__ == "__main__":
    with Pool(JOBS) as pool:
        d = pd.DataFrame([x for rows in pool.imap_unordered(one, range(DRAWS)) for x in rows])
    d.to_csv(OUT, index=False, float_format="%.5g")
    print(d[d.failed != ""].groupby(["learner", "strength"]).size().to_string())
    g = d[d.failed == ""].groupby(["strength", "end", "learner"])
    print(g[["error", "covered", "licensed", "supported"]].mean().assign(draws=g.size()).round(3))
