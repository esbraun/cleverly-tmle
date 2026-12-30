"""The status of every estimate of the floor families on a grid of cluster counts (X54 (l) test 7).

Run on the code *before* the per-estimate floor tables (cleverly-tmle ``7ed98ccdb``, main when X54
(l) PR 1 began) to write ``_estimand_floor_snapshot.json``; ``test_estimand_floor_snapshot``
reruns :func:`snapshot` on the current code and asserts that no estimate reads a lighter label
than the snapshot recorded, except the declared moves. The old rule is the old code's output,
not a copy of it.

.. code-block:: bash

    OMP_NUM_THREADS=1 python -m tests.unit._estimand_floor_snapshot --write

Each grid entry is a configuration (a family, a fit option and a draw law) and a cluster count;
its value maps each estimate's name to its parameter status, or holds the refusal's class.
"""

from __future__ import annotations

import argparse
import json
import warnings
from collections.abc import Callable
from pathlib import Path
from typing import Any, Final
from unittest import mock

import numpy as np
import pandas as pd

#: The committed snapshot.
SNAPSHOT: Final[Path] = Path(__file__).with_name("_estimand_floor_snapshot.json")
#: Counts on both sides of every point floor (6, 8, 10, 15 and 40).
POINT_COUNTS: Final[tuple[int, ...]] = (5, 6, 7, 8, 9, 10, 14, 15, 39, 40)
#: Counts on both sides of every ``LTMLE`` floor (4, 6, 9, 12, 20 and 40).
LTMLE_COUNTS: Final[tuple[int, ...]] = (4, 5, 6, 8, 9, 11, 12, 19, 20, 39, 40)
#: The point configurations.
POINT_FITS: Final[tuple[str, ...]] = (
    "tmle_in_sample_known",
    "tmle_stacked_estimated",
    "tmle_fold_evaluated_known",
    "drtmle_known",
)


def _rule(w: pd.DataFrame) -> np.ndarray:
    return (np.asarray(w["W1"]) > 0).astype(float)


def _density(w: pd.DataFrame) -> np.ndarray:
    return np.column_stack([np.full(len(w), 0.3), np.full(len(w), 0.7)])


def _statuses(result: Any) -> dict[str, str]:
    return {str(name): str(estimate.inference) for name, estimate in result.estimates.items()}


def _point_options() -> dict[str, tuple[str, dict[str, Any]]]:
    from cleverly.bases import Linear, Modifiers
    from cleverly.effect_modification import EffectModification
    from cleverly.interventions import (
        Incremental,
        LearnedRule,
        NaturalCourse,
        RiskRatioTilt,
        Rule,
        Static,
        Stochastic,
    )
    from cleverly.learners import GLM

    return {
        "ey_obs par paf": ("binary", {"estimands": ("ate", "ey0", "ey1", "ey_obs", "par", "paf")}),
        "att atc rr or": ("binary", {"estimands": ("ate", "att", "atc", "rr", "or")}),
        "known rule": (
            "binary",
            {
                "estimands": None,
                "interventions": [
                    Rule(_rule, "w1pos", rule_kind="known"),
                    Static(0.0, "never"),
                ],
            },
        ),
        "known stochastic": (
            "binary",
            {
                "estimands": None,
                "interventions": [
                    Stochastic(_density, "p07", density_kind="known"),
                    Static(0.0, "never"),
                ],
            },
        ),
        "ipsi": (
            "binary",
            {"estimands": None, "incremental": [Incremental(2.0)], "g_bounds": "auto"},
        ),
        "rr tilt": ("binary", {"estimands": None, "policies": [RiskRatioTilt(2.0)]}),
        "learned rule": (
            "binary",
            {
                "estimands": None,
                "learned_rule": LearnedRule(loss="plug_in"),
                "interventions": [Static(1.0, "treat"), NaturalCourse()],
            },
        ),
        "projection": (
            "binary",
            {
                "estimands": None,
                "effect_modification": EffectModification(
                    Linear(["W1"]), Modifiers(["W1"]), "difference"
                ),
            },
        ),
        "three-arm": (
            "three",
            {"estimands": ("ey", "ate"), "treatment_learner": GLM(family="multinomial")},
        ),
    }


def _point_frame(kind: str, clusters: int) -> pd.DataFrame:
    from tests.studies import few_cluster_floor_tmle as source

    frame = source.draw("equal10", clusters, 5)
    if kind == "three":
        frame = frame.copy()
        frame["A"] = np.random.default_rng(2).integers(0, 3, size=len(frame)).astype(float)
    return frame


def _derived(result: Any) -> dict[str, str]:
    out: dict[str, str] = {}
    for tag, call in (
        ("derived ratio", lambda: result.ratio("ey1", "ey0")),
        (
            "derived log ratio",
            lambda: result.contrast(lambda x: np.log(x[0] / x[1]), ["ey1", "ey0"], scale="ratio"),
        ),
    ):
        try:
            out[tag] = str(call().inference)
        except Exception as error:  # a refusal is the reading
            out[tag] = f"REFUSED {type(error).__name__}"
    return out


def _point_entries() -> dict[str, Callable[[int], dict[str, str]]]:
    from cleverly.estimators import DRTMLE, TMLE
    from tests.studies import few_cluster_floor_tmle as source

    entries: dict[str, Callable[[int], dict[str, str]]] = {}
    for fit in POINT_FITS:
        for tag, (kind, options) in _point_options().items():
            name = fit
            if kind == "three":
                if fit == "drtmle_known":
                    continue
                name = fit.replace("_known", "_estimated")

            def entry(
                clusters: int, name: str = name, kind: str = kind, options: dict = options
            ) -> dict[str, str]:
                result = source.point_result(
                    name, _point_frame(kind, clusters), clusters, **options
                )
                out = _statuses(result)
                if "ey1" in out and "ey0" in out:
                    out.update(_derived(result))
                return out

            entries[f"{name} | {tag}"] = entry

        cls = DRTMLE if fit.startswith("drtmle") else TMLE
        names = (
            ("ate", "ey0", "ey1")
            if fit.startswith(("drtmle", "tmle_fold"))
            else ("ate", "ey0", "ey1", "att", "rr")
        )

        def stratified(
            clusters: int, fit: str = fit, cls: type = cls, names: tuple = names
        ) -> dict[str, str]:
            original = cls.fit

            def fit_with_strata(self: Any, data: Any, **roles: Any) -> Any:
                roles["covariates"] = [*roles["covariates"], "S"]
                return original(self, data, strata=["S"], **roles)

            frame = _point_frame("binary", clusters)
            frame["S"] = (frame["W1"] > 0).astype(float)
            with mock.patch.object(cls, "fit", fit_with_strata):
                result = source.point_result(fit, frame, clusters, estimands=names)
            return _statuses(result)

        entries[f"{fit} | strata"] = stratified
    return entries


def _ltmle_entries() -> dict[str, Callable[[int], dict[str, str]]]:
    from cleverly.interventions import Stochastic
    from cleverly.learners import GLM
    from cleverly.longitudinal import LTMLE, DynamicRegimen
    from cleverly.msm import MSM
    from tests.studies import few_cluster_floor_ltmle as xl
    from tests.studies import few_cluster_floor_tmle as source
    from tests.studies.clustered_crossfit_ltmle import ID, NODES
    from tests.studies.clustered_few_cluster_tmle import fit_cleverly
    from tests.unit._capability_sweep_support import _categorical_frame

    duration = {"always": 1.0, "never": 0.0}
    msm = MSM(
        design=lambda label, history, rows: np.column_stack(
            [np.ones(len(rows)), np.full(len(rows), duration[str(label)])]
        ),
        terms=("(intercept)", "a"),
        design_kind="known",
    )

    # The studies return the true mechanism through a learner, without truncation. The package reads
    # that as an estimated mechanism below the measured bound, so these fits take the default bound.
    def one_node(clusters: int) -> dict[str, str]:
        frame = source.draw("unequal_informative", clusters, 11)
        result = fit_cleverly(frame, g_bounds="auto")
        return {**_statuses(result), **_derived_regimen(result)}

    def one_node_msm(clusters: int) -> dict[str, str]:
        frame = source.draw("unequal_informative", clusters, 11)
        result = LTMLE(
            {"never": 0, "always": 1},
            msm=msm,
            n_folds=1,
            simultaneous=False,
            **source.ltmle_settings(),
        ).fit(frame, outcome="Y", treatment=["A"], baseline=["W1", "W2"], id="cluster")
        return _statuses(result)

    def two_node(
        n_folds: int | None, censored: bool, stochastic: bool = False
    ) -> Callable[[int], dict[str, str]]:
        def entry(clusters: int) -> dict[str, str]:
            frame, _ = xl.draw("equal40", clusters, 11)
            overrides: dict[str, Any] = {} if n_folds is None else {"n_folds": n_folds}
            nodes = dict(NODES)
            if not censored:
                overrides["censoring_learner"] = None
                nodes = {k: v for k, v in NODES.items() if k != "censoring"}
                frame = frame.dropna(subset=["Y"])
            estimator = xl.subject(clusters, **{"g_bounds": "auto", **overrides})
            if stochastic:
                plans = dict(estimator.regimens)
                plans["mix"] = DynamicRegimen(
                    "mix",
                    (
                        Stochastic(_density, "q", density_kind="known"),
                        Stochastic(_density, "q", density_kind="known"),
                    ),
                )
                estimator.regimens = plans
            result = estimator.fit(frame, outcome="Y", id=ID, **nodes)
            return {**_statuses(result), **_derived_regimen(result)}

        return entry

    def three_level(n_folds: int) -> Callable[[int], dict[str, str]]:
        def entry(clusters: int) -> dict[str, str]:
            frame = _categorical_frame(3, n=clusters * 100, seed=8)
            frame["id"] = np.repeat(np.arange(clusters), 100).astype(float)
            result = LTMLE(
                {"zero": 0, "two": 2, "one": 1},
                reference="zero",
                n_folds=n_folds,
                simultaneous=False,
                random_state=0,
                outcome_learner=GLM(),
                pseudo_learner=GLM(),
                treatment_learner=GLM(family="multinomial"),
            ).fit(
                frame,
                outcome="Y",
                id="id",
                treatment=["A1", "A2"],
                baseline=["W"],
                time_varying=[[], ["L2"]],
            )
            return _statuses(result)

        return entry

    return {
        "ltmle_in_sample | one node": one_node,
        "ltmle_in_sample | one node msm": one_node_msm,
        "ltmle_cross_fitted | two nodes censored rule": two_node(None, True),
        "ltmle_cross_fitted | two nodes censored stochastic": two_node(None, True, True),
        "ltmle_cross_fitted | two nodes uncensored rule": two_node(None, False),
        "ltmle_in_sample | two nodes censored rule": two_node(1, True),
        "ltmle_in_sample | three levels": three_level(1),
        "ltmle_cross_fitted | three levels": three_level(5),
    }


def _derived_regimen(result: Any) -> dict[str, str]:
    names = [str(name) for name in result.estimates]
    always = next((n for n in names if n == "ey_regimen[always]"), None)
    never = next((n for n in names if n == "ey_regimen[never]"), None)
    if always is None or never is None:
        return {}
    try:
        return {"derived ratio": str(result.ratio(always, never).inference)}
    except Exception as error:  # a refusal is the reading
        return {"derived ratio": f"REFUSED {type(error).__name__}"}


def snapshot() -> dict[str, dict[str, dict[str, str]]]:
    """Every configuration's statuses at each of its counts."""
    out: dict[str, dict[str, dict[str, str]]] = {}
    groups = ((_point_entries(), POINT_COUNTS), (_ltmle_entries(), LTMLE_COUNTS))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for entries, counts in groups:
            for name, entry in entries.items():
                out[name] = {}
                for clusters in counts:
                    try:
                        out[name][str(clusters)] = entry(clusters)
                    except Exception as error:  # a refusal is the reading
                        out[name][str(clusters)] = {"REFUSED": type(error).__name__}
    return out


def main() -> None:
    """Write the snapshot, or print it."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--write", action="store_true")
    args = parser.parse_args()
    data = snapshot()
    text = json.dumps(data, indent=1, sort_keys=True) + "\n"
    if args.write:
        SNAPSHOT.write_text(text)
    else:
        print(text)


if __name__ == "__main__":
    main()
