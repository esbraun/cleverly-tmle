"""The point C-TMLE searches whose numbers ``golden/ctmle_search.json`` pins (X140).

The file was recorded on the search code before X140 changed what a search holds in memory. The
change must not move a result, so the file is not recorded again: ``--exact`` compares this
machine's numbers with it bit for bit, and ``test_ctmle_search_memory.py`` compares them to a
rounding tolerance, which another version of a linear algebra library needs.

Run ``python -m tests.unit._ctmle_search_pins --exact`` from the repository root.
"""

from __future__ import annotations

import argparse
import json
import warnings
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.special import expit

from cleverly.estimators import CTMLE, PropensityArrays
from cleverly.learners import GLM

GOLDEN = Path(__file__).parent / "golden" / "ctmle_search.json"
COVARIATES = ["W1", "W2", "W3", "W4", "W5"]
N = 400

#: The record's per-position numbers; the penalized risk is summed in another order since X140.
FLOAT_FIELDS = ("train_risk", "train_loss", "penalty", "treatment_risk", "cv_risk")
EXACT_FIELDS = (
    "path",
    "n_steps",
    "labels",
    "selected",
    "final",
    "stopped_at",
    "candidate_fits",
    "mechanism_fits",
    "target_solves",
)


def frame(kind: str) -> pd.DataFrame:
    """One sample: ``binary`` or ``three`` arms, ``missing`` outcomes, ``continuous`` outcome."""
    rng = np.random.default_rng(140)
    w = rng.normal(size=(N, len(COVARIATES)))
    if kind == "three":
        scores = np.column_stack([np.zeros(N), 0.6 * w[:, 0], 0.5 * w[:, 1] - 0.4 * w[:, 3]])
        shares = np.exp(scores) / np.exp(scores).sum(axis=1, keepdims=True)
        a = (rng.uniform(size=N)[:, None] > np.cumsum(shares, axis=1)[:, :2]).sum(axis=1)
    else:
        a = rng.binomial(1, expit(0.7 * w[:, 0] - 0.5 * w[:, 1] + 0.6 * w[:, 3]))
    # The products of confounders leave the main-terms outcome model wrong, so a longer path helps.
    score = 1.5 * w[:, 0] * w[:, 1] * (1 + a) - w[:, 3] * a + 0.5 * w[:, 2] + 0.8 * w[:, 1]
    y = score + rng.normal(size=N) if kind == "continuous" else rng.binomial(1, expit(score))
    out = pd.DataFrame(w, columns=COVARIATES)
    out["A"] = a
    out["Y"] = np.asarray(y, dtype=float)
    out["w"] = rng.uniform(0.4, 2.0, size=N)
    out["D"] = 1
    if kind == "missing":
        out["D"] = rng.binomial(1, expit(1.5 + 0.5 * w[:, 1] + 0.3 * a))
        out.loc[out["D"] == 0, "Y"] = np.nan
    return out


def _arrays() -> PropensityArrays:
    w = frame("binary")["W1"].to_numpy()
    return PropensityArrays(full=expit(0.6 * w), cv=expit(0.5 * w))


_GREEDY: dict[str, Any] = {"strategy": "greedy"}
_ORDERED: dict[str, Any] = {"strategy": "ordered", "ordering": ["W2", "W1", "W5", "W4", "W3"]}
_DISCRETE: dict[str, Any] = {
    "strategy": "discrete",
    "candidates": [["W1"], ["W1", "W4"], ["W2", "W3"], COVARIATES],
}
_LASSO: dict[str, Any] = {"strategy": "lasso", "lambdas": (0.2, 0.1, 0.05, 0.02, 0.01, 0.004)}
_LEARNERS: dict[str, Any] = {
    "strategy": "learners",
    "treatment_candidates": [_arrays(), GLM(family="binomial")],
    "cross_fit": False,
    "selection_split": tuple(index % 3 for index in range(N)),
}

#: ``name: (sample, fit columns, estimator settings)``.
CASES: dict[str, tuple[str, dict[str, Any], dict[str, Any]]] = {
    "greedy": ("binary", {}, _GREEDY),
    "greedy_three_arms": ("three", {}, _GREEDY),
    "greedy_three_arms_joint": (
        "three",
        {},
        {**_GREEDY, "selection_estimand": "ey", "estimands": ("ey",)},
    ),
    "greedy_weights": ("binary", {"weights": "w"}, _GREEDY),
    "greedy_missing": ("missing", {"delta": "D"}, {**_GREEDY, "cross_fit": False}),
    "greedy_single": ("binary", {}, {**_GREEDY, "cross_fit": False}),
    "greedy_repeats": ("binary", {}, {**_GREEDY, "repeats": 2}),
    "greedy_bootstrap": ("binary", {}, {**_GREEDY, "n_bootstrap": 3}),
    "greedy_no_penalty": ("binary", {}, {**_GREEDY, "penalty": False}),
    "greedy_by_arm": ("binary", {}, {**_GREEDY, "outcome_by_arm": True}),
    "greedy_patience": ("binary", {}, {**_GREEDY, "patience": 1}),
    "ordered": ("binary", {}, _ORDERED),
    "ordered_logistic": ("binary", {}, {"strategy": "ordered", "preorder": "logistic"}),
    "ordered_partial": ("binary", {}, {"strategy": "ordered", "preorder": "partial_correlation"}),
    "ordered_continuous": ("continuous", {}, {**_ORDERED, "q_bounds": (-30.0, 30.0)}),
    "discrete": ("binary", {}, _DISCRETE),
    "discrete_patience": ("binary", {}, {**_DISCRETE, "patience": 1}),
    "lasso": ("binary", {}, _LASSO),
    "lasso_three_arms": ("three", {}, _LASSO),
    "lasso_weights": ("binary", {"weights": "w"}, _LASSO),
    "lasso_missing_single": ("missing", {"delta": "D"}, {**_LASSO, "cross_fit": False}),
    "lasso_patience": ("binary", {}, {**_LASSO, "patience": 1}),
    "learners": ("binary", {}, _LEARNERS),
    "learners_patience": ("binary", {}, {**_LEARNERS, "patience": 1}),
    "oat": ("binary", {}, {"strategy": "oat"}),
    "oat_shared": ("three", {}, {"strategy": "oat", "oat_design": "shared"}),
    "oat_by_arm": ("binary", {}, {"strategy": "oat", "outcome_by_arm": True}),
}


def fit(name: str) -> Any:
    """The fitted result of one case."""
    kind, columns, settings = CASES[name]
    learners: dict[str, Any] = {"outcome_learner": GLM()}
    if settings["strategy"] != "lasso":
        learners["treatment_learner"] = GLM(family="multinomial" if kind == "three" else "binomial")
    if kind == "missing":
        learners["missingness_learner"] = GLM(family="binomial")
    if kind != "continuous":
        learners["outcome_learner"] = GLM(family="binomial")
    options: dict[str, Any] = {"n_folds": 3, "random_state": 7, "estimands": ("ate",)}
    # The file was recorded at this bound, which was the default until the outcome floor of X337.
    options["alpha"] = 0.9995
    if settings["strategy"] != "oat":
        options["selection_folds"] = 3
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return (
            CTMLE(simultaneous=False, **{**options, **learners, **settings})
            .fit(frame(kind), outcome="Y", treatment="A", covariates=COVARIATES, **columns)
            .single()
        )


def record(result: Any) -> dict[str, Any]:
    """The pinned numbers of one fit, as JSON holds them."""
    out: dict[str, Any] = {
        "estimates": {
            key: [
                float(result[key].psi),
                float(result[key].variance),
                float(np.sum(np.abs(result[key].influence_curve))),
            ]
            for key in sorted(result.estimates)
        }
    }
    if result.bootstrap is not None:
        out["draws"] = [float(value) for value in result.bootstrap.draws["ate"]]
    selection = result.extra.get("ctmle")
    if hasattr(selection, "cv_risk"):
        for field in FLOAT_FIELDS:
            out[field] = [float(value) for value in getattr(selection, field)]
        for field in EXACT_FIELDS:
            out[field] = json.loads(json.dumps(getattr(selection, field), default=int))
    return out


def main() -> None:
    """Compare every case with the file, or write the file once."""
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--exact", action="store_true", help="compare bit for bit")
    group.add_argument("--write", action="store_true", help="record the file")
    chosen = parser.parse_args()
    found = {name: record(fit(name)) for name in CASES}
    if chosen.write:
        GOLDEN.write_text(json.dumps(found, indent=1, sort_keys=True) + "\n", encoding="utf-8")
        return
    pinned = json.loads(GOLDEN.read_text(encoding="utf-8"))
    for name, values in found.items():
        moved = [key for key in pinned[name] if pinned[name][key] != values.get(key)]
        worst = 0.0
        if "cv_risk" in moved:
            old, new = (np.array(each["cv_risk"]) for each in (pinned[name], values))
            worst = float(np.max(np.abs(new / old - 1.0)))
        print(f"{name}: moved {moved}, cv_risk by {worst:.2e}")


if __name__ == "__main__":
    main()
