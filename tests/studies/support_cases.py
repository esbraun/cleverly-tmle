"""The configuration each support row declares, built at the size of the study cell it stands for.

A row of :mod:`cleverly._support_rows` names a configuration that a registered study covers.
A :class:`RowCase` builds one concrete fit of that configuration without fitting anything: an
estimator, the prepared data, and the resolved estimands. The test in
``tests/unit/test_support_rows.py`` classifies each case and requires it to land on its own
row, and the phase-1 run records the key of each study's real runner so that a case that drifts
from its runner shows up as a mismatch.

The data come from the generator below, not from the law of the study. The key reads the
structure of a fit (the roles, the family, the arm count, the weights, the cluster count, the
missing columns) and never reads a value, so a small draw with the study's structure
classifies as the study's fit does. The cluster counts follow the cell: a cell at 10 to 39
clusters uses its own count, so it lands in the ``t`` tier. Each case names in ``source`` the
file and line of the runner or property function whose estimator settings it copies.

A point case builds its estimator and data and classifies them. A longitudinal case, and a
point case that copies a study's own fit function, runs that function with the record switch's
entry points replaced: the fit stops where the classifier reads its key, before any learner
runs. The case then holds the key and the learner classes the study's real fit produces, with
no second copy of the study's settings.
"""

from __future__ import annotations

import functools
import importlib
import pathlib
import warnings
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, replace
from typing import Any, cast
from unittest import mock

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

from cleverly._design_width import DesignWidth, design_width
from cleverly._support import (
    Classification,
    SupportKey,
    blip_key,
    classify,
    classify_key,
    longitudinal_key,
    point_key,
    structural_key,
)
from cleverly.data.causal_data import CausalData
from cleverly.estimators import CTMLE, DRTMLE, TMLE
from cleverly.interventions import Incremental, Rule, Scale, Shift, Static, Stochastic
from cleverly.interventions.learned import LearnedRule
from cleverly.msm import MSM
from cleverly.targets import resolve_estimands

__all__ = [
    "CASES",
    "PLAN_CASES",
    "Observed",
    "RowCase",
    "capture",
    "case_key",
    "classification",
    "frame",
    "resolved_plans",
    "study_fit",
]

Built = tuple[Any, CausalData, tuple[str, ...]]


@dataclass(frozen=True)
class Observed:
    """The key and learner classes of a study's own fit, read where the classifier reads them.

    Parameters
    ----------
    key : SupportKey
        The key of the fit.
    learners : mapping of str to type or None
        The learner class per nuisance role.
    width : DesignWidth or None
        The width of an in-sample point fit's outcome regression, read on the drawn sample.
    """

    key: SupportKey
    learners: Mapping[str, type | None]
    width: DesignWidth | None = None


@dataclass(frozen=True)
class RowCase:
    """One concrete fit that stands for a support row.

    Parameters
    ----------
    row : str
        The support row id.
    slug : str
        The registered study.
    cell : str
        The runner scenario or property cell the case stands for.
    source : str
        ``file:line`` of the runner or property function whose settings the case copies.
    build : callable
        Builds the unfitted estimator, the prepared data and the resolved estimands, or returns
        the :class:`Observed` key of a study's own fit.
    """

    row: str
    slug: str
    cell: str
    source: str
    build: Callable[[], Built | Observed]


def classification(case: RowCase) -> Classification:
    """Classify a case against the registered rows.

    Parameters
    ----------
    case : RowCase
        The case.

    Returns
    -------
    Classification
        The row the case lands on, or the nearest row.
    """
    built = case.build()
    if isinstance(built, Observed):
        return replace(classify_key(built.key, built.learners), design_width=built.width)
    estimator, data, estimands = built
    return classify(estimator, data, estimands)


def case_key(case: RowCase) -> SupportKey:
    """The key a case's fit produces.

    Parameters
    ----------
    case : RowCase
        The case.

    Returns
    -------
    SupportKey
        The key the classifier reads for the case.
    """
    built = case.build()
    if isinstance(built, Observed):
        return built.key
    estimator, data, estimands = built
    return point_key(estimator, data, estimands)[0]


class _Reached(BaseException):
    """Raised by the replaced entry points, so no fit goes past its classifier."""

    def __init__(self, observed: Observed) -> None:
        super().__init__()
        self.observed = observed


def capture(run: Callable[[], Any]) -> Observed:
    """Run a study's fit until the support classifier reads its key.

    Parameters
    ----------
    run : callable
        Calls the study's own fit function on a drawn sample.

    Returns
    -------
    Observed
        The key and the learner classes of the fit.

    Raises
    ------
    RuntimeError
        When the call returns without reaching a classifier.
    """
    longitudinal = importlib.import_module("cleverly.longitudinal.estimator")
    structural = importlib.import_module("cleverly.longitudinal.structural")
    blip = importlib.import_module("cleverly.longitudinal.blip")
    point = importlib.import_module("cleverly.estimators.tmle")

    def at_longitudinal(estimator: Any, data: Any, **settings: Any) -> None:
        # The plans feed the policy-map condition, which the key does not read.
        settings.pop("source", None)
        settings.pop("plans", None)
        raise _Reached(Observed(*longitudinal_key(estimator, data, **settings)))

    def at_structural(estimator: Any, data: Any, **settings: Any) -> None:
        settings.pop("source", None)
        raise _Reached(Observed(*structural_key(estimator, data, **settings)))

    def at_blip(estimator: Any, data: Any, **settings: Any) -> None:
        settings.pop("source", None)
        raise _Reached(Observed(*blip_key(estimator, data, **settings)))

    def at_point(
        estimator: Any, data: Any, estimands: Any, *, source: str = "", conditions: Any = ()
    ) -> None:
        key, learners = point_key(estimator, data, tuple(estimands))
        row = classify_key(key, learners).row
        width = design_width(estimator, data, estimands, row=None if row is None else row.id)
        raise _Reached(Observed(key, learners, width))

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        with (
            mock.patch.object(longitudinal, "classify_longitudinal_fit", at_longitudinal),
            mock.patch.object(structural, "classify_structural_fit", at_structural),
            mock.patch.object(blip, "classify_blip_fit", at_blip),
            mock.patch.object(point, "classify_point_fit", at_point),
        ):
            try:
                run()
            except _Reached as reached:
                return reached.observed
    raise RuntimeError("the study's fit returned without reaching the support classifier")


class _Stopped(BaseException):
    """Raised inside a study's fit once it holds what a caller of :func:`_run_until` reads."""

    def __init__(self, value: Any) -> None:
        super().__init__()
        self.value = value


def _run_until(case: RowCase, target: Any, attribute: str, replacement: Any) -> Any:
    """Run the study's fit of a longitudinal case until ``replacement`` raises :class:`_Stopped`."""

    def run_through(run: Callable[[], Any]) -> Any:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            with mock.patch.object(target, attribute, replacement):
                run()
        raise RuntimeError(f"the study's fit of {case.row} returned without stopping")

    with mock.patch(f"{__name__}.capture", run_through):
        try:
            case.build()
        except _Stopped as stopped:
            return stopped.value
    raise RuntimeError(f"the case of {case.row} builds no longitudinal fit")


def resolved_plans(case: RowCase) -> tuple[Any, tuple[Any, ...]]:
    """The analysis panel and the resolved plans of a longitudinal case, without a fit.

    Parameters
    ----------
    case : RowCase
        A case whose ``build`` runs a study's own longitudinal fit function.

    Returns
    -------
    tuple
        The panel and the plans, as the support classifier receives them.
    """

    def at_longitudinal(estimator: Any, data: Any, **settings: Any) -> None:
        raise _Stopped((data, tuple(settings["plans"])))

    module = importlib.import_module("cleverly.longitudinal.estimator")
    return cast(
        "tuple[Any, tuple[Any, ...]]",
        _run_until(case, module, "classify_longitudinal_fit", at_longitudinal),
    )


def study_fit(case: RowCase) -> tuple[Any, Any, dict[str, Any]]:
    """The unfitted estimator of a longitudinal case, its data and its ``fit`` settings.

    Parameters
    ----------
    case : RowCase
        A case whose ``build`` runs a study's own longitudinal fit function.

    Returns
    -------
    tuple
        The estimator, the data and the settings, so ``estimator.fit(data, **settings)`` is the
        first fit the study's function runs.
    """
    engine = importlib.import_module("cleverly.longitudinal.estimator")._SequentialEstimator

    def at_fit(self: Any, data: Any, **settings: Any) -> None:
        raise _Stopped((self, data, settings))

    return cast("tuple[Any, Any, dict[str, Any]]", _run_until(case, engine, "fit", at_fit))


# ----------------------------------------------------------------------------- data


def frame(
    n: int = 240,
    *,
    y: str = "binary",
    arms: int = 2,
    dose: bool = False,
    delta: bool = False,
    delta_a: bool = False,
    strata: bool = False,
    weights: bool | str = False,
    clusters: int | None = None,
    known: bool = False,
    intermediate: bool = False,
    seed: int = 0,
) -> pd.DataFrame:
    """A small sample with the structure of a study cell.

    Parameters
    ----------
    n : int, default 240
        Rows. With ``clusters`` the count rounds down to a multiple of it.
    y : {"binary", "continuous", "bounded"}, default "binary"
        The outcome law.
    arms : int, default 2
        The number of treatment levels, ignored when ``dose`` is set.
    dose : bool, default False
        A continuous treatment.
    delta, delta_a : bool, default False
        Missing outcomes and a missing treatment, as columns ``Delta`` and ``DeltaA``.
    strata : bool, default False
        A baseline stratum column ``V`` with three levels.
    weights : bool or "cluster_average", default False
        A column ``w`` of positive weights; ``"cluster_average"`` scales them to sum to 1 in
        each cluster, so every cluster carries the same mass.
    clusters : int or None, default None
        The cluster count. Each cluster holds the same number of rows.
    known : bool, default False
        Probability columns ``p0``, ``p1`` (and ``p2``) of a declared mechanism.
    intermediate : bool, default False
        A binary intermediate column ``Z``.
    seed : int, default 0
        The seed.

    Returns
    -------
    DataFrame
        The columns ``Y``, ``A``, ``W1``, ``W2`` and those the flags add.
    """
    rng = np.random.default_rng(seed)
    if clusters is not None:
        n = (n // clusters) * clusters
    w1, w2 = rng.standard_normal(n), rng.standard_normal(n)
    if dose:
        a = np.round(2.0 + 0.5 * w1 + rng.standard_normal(n), 3)
    else:
        a = rng.integers(0, arms, n).astype(float)
        a[:arms] = np.arange(arms, dtype=float)
    mean = 0.3 * a + 0.4 * w1 - 0.2 * w2
    if y == "binary":
        outcome = rng.binomial(1, 1.0 / (1.0 + np.exp(-mean))).astype(float)
    elif y == "bounded":
        outcome = rng.beta(2.0 + np.exp(mean) / 4.0, 3.0)
    else:
        outcome = mean + rng.standard_normal(n)
    data = pd.DataFrame({"Y": outcome, "A": a, "W1": w1, "W2": w2})
    if delta:
        observed = rng.random(n) < 0.8
        observed[:4] = True
        data["Delta"] = observed.astype(float)
        data.loc[~observed, "Y"] = np.nan
    if delta_a:
        recorded = rng.random(n) < 0.85
        recorded[:4] = True
        data["DeltaA"] = recorded.astype(float)
        data.loc[~recorded, "A"] = np.nan
    if strata:
        data["V"] = np.arange(n) % 3
    if clusters is not None:
        data["cluster"] = np.arange(n) * clusters // n
    if weights == "cluster_average":
        # Varying weights that sum to 1 in each cluster, as the cluster-average cell's 1 / n_j
        # do: every cluster carries the same mass.
        raw = 0.5 + rng.random(n)
        data["w"] = raw / np.bincount(data["cluster"], weights=raw)[data["cluster"]]
    elif weights:
        data["w"] = 0.5 + rng.random(n)
    if intermediate:
        data["Z"] = rng.binomial(1, 0.5, n).astype(float)
    if known:
        levels = 1 if dose else arms
        for index in range(levels):
            data[f"p{index}"] = 1.0 / levels
    return data


def _roles(data: pd.DataFrame, **flags: bool) -> dict[str, Any]:
    """The ``from_frame`` keywords for the columns ``data`` holds."""
    roles: dict[str, Any] = {}
    if "Delta" in data:
        roles["delta"] = "Delta"
    if "DeltaA" in data:
        roles["treatment_delta"] = "DeltaA"
    if "V" in data:
        roles["strata"] = ["V"]
    if "w" in data:
        roles["weights"] = "w"
    if "cluster" in data:
        roles["id"] = "cluster"
    if "Z" in data:
        roles["intermediate"] = "Z"
    if "p0" in data:
        levels = [column for column in data if column.startswith("p")]
        roles["treatment_probabilities"] = {
            float(index): column for index, column in enumerate(levels)
        }
        if "w" in data:
            # The declared probabilities are the tilted law's mechanism (the shipped reading).
            roles["mechanism_law"] = "target"
    if flags.get("dose"):
        roles["treatment_kind"] = "continuous"
    return roles


def _build(
    estimator: Any, data: pd.DataFrame, estimands: Sequence[str] | None = None, **flags: bool
) -> Built:
    """Prepare the data and resolve the estimands of ``estimator``, as the fit does."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        prepared = CausalData.from_frame(
            data,
            outcome="Y",
            treatment="A",
            covariates=["W1", "W2", *(["V"] if "V" in data else [])],
            **_roles(data, **flags),
        )
    names = resolve_estimands(
        estimator.estimands if estimands is None else estimands,
        prepared.family,
        prepared.n_arms,
        axis=estimator._axis,
    )
    return estimator, prepared, names


def _case(
    row: str,
    slug: str,
    cell: str,
    source: str,
    make: Callable[[], Any],
    data: Mapping[str, Any],
    estimands: Sequence[str] | None = None,
    **flags: bool,
) -> RowCase:
    """A case whose estimator is ``make()`` and whose data is ``frame(**data)``."""
    return RowCase(
        row,
        slug,
        cell,
        source,
        lambda: _build(make(), frame(**data), estimands, **flags),
    )


# ----------------------------------------------------------------------------- settings

ARM_ALL = ("ey1", "ey0", "ate", "att", "atc", "ey_obs", "par", "paf", "rr", "or")
ARM_CONTINUOUS = ("ey1", "ey0", "ate", "att", "atc", "ey_obs", "par")
THREE = ("ey", "ate", "rr", "or")
ATE = ("ey0", "ey1", "ate")

_ST = "tests/studies/"


class _KnownDensity(LogisticRegression):
    """A stand-in for a study's oracle density: the support key reads only its marker.

    T21 and T22 cover a known density (the shift studies pass the law's exact density), so a
    case of either row declares one. A fit of the same configuration with a learned density
    reads experimental (X121).
    """

    cleverly_density = "known"


def _tmle(**kwargs: Any) -> Callable[[], TMLE]:
    return lambda: TMLE(simultaneous=False, **kwargs)


def _drtmle(**kwargs: Any) -> Callable[[], DRTMLE]:
    return lambda: DRTMLE(simultaneous=False, **kwargs)


def _ctmle(**kwargs: Any) -> Callable[[], CTMLE]:
    return lambda: CTMLE(simultaneous=False, **kwargs)


def _regimes() -> Any:
    return TMLE(
        cross_fit=False,
        interventions=(
            Static(0.0, name="never"),
            Rule(lambda data: np.zeros(len(data)), name="rule", rule_kind="known"),
        ),
    )


def _stochastic() -> Any:
    return TMLE(
        cross_fit=False,
        interventions=(
            Static(0.0, name="never"),
            Stochastic(lambda data: np.full(len(data), 0.5), name="tilt", density_kind="known"),
        ),
    )


def _msm(**kwargs: Any) -> Callable[[], TMLE]:
    def design(arm: Any, data: Any) -> np.ndarray:
        w = np.asarray(data["W1"], dtype=float)
        return np.column_stack([np.ones(len(w)), np.full(len(w), float(arm)), w])

    declared = MSM(
        design=design, terms=("(intercept)", "a", "W1"), design_kind="known", weights_kind="known"
    )
    return lambda: TMLE(simultaneous=False, msm=declared, **kwargs)


def _t_cases() -> tuple[RowCase, ...]:
    cases: list[RowCase] = []
    add = cases.append
    for cell, outcome, estimands in (
        ("binary", "binary", ARM_ALL),
        ("continuous", "continuous", ARM_CONTINUOUS),
    ):
        add(
            _case(
                f"T01.{cell}",
                "canonical-tmle",
                cell,
                _ST + "canonical_tmle.py:249",
                _tmle(cross_fit=False),
                {"y": outcome},
                estimands,
            )
        )
    add(
        _case(
            "T01.binary",
            "full-refit-bootstrap-and-derived-contrasts",
            "boot_ate_point_tmle",
            _ST + "full_refit_bootstrap_properties.py:283",
            _tmle(cross_fit=False, n_bootstrap=5),
            {"y": "binary"},
            ("ate",),
        )
    )
    for cell, outcome, estimands in (
        ("binary", "binary", ARM_ALL),
        ("continuous", "bounded", ARM_CONTINUOUS),
    ):
        q = {} if outcome == "binary" else {"q_bounds": (0.0, 1.0)}
        add(
            _case(
                f"T02.{cell}",
                "canonical-cvtmle",
                cell,
                _ST + "canonical_cvtmle.py:209",
                _tmle(cross_fit=True, n_folds=10, **q),
                {"y": outcome},
                estimands,
            )
        )
        add(
            _case(
                f"T03.{cell}",
                "fold-evaluated-cvtmle",
                cell,
                _ST + "fold_evaluated_cvtmle.py:128",
                _tmle(cross_fit=True, n_folds=10, cv_evaluation=True, **q),
                {"y": outcome},
                ("ey1", "ey0", "ate", "att", "atc"),
            )
        )
        add(
            _case(
                f"T05.{cell}",
                "repeated-crossfit-tmle",
                cell,
                _ST + "repeated_crossfit.py:134",
                _tmle(cross_fit=True, n_folds=5, repeats=3, **q),
                {"y": outcome},
                estimands,
            )
        )
    add(
        _case(
            "T03.binary",
            "fold-targeted-cvtmle",
            "binary",
            _ST + "fold_targeted_cvtmle.py:181",
            _tmle(cross_fit=True, n_folds=2, cv_evaluation=True),
            {"y": "binary"},
            ("ate",),
        )
    )
    add(
        _case(
            "T04",
            "fold-targeted-cvtmle",
            "binary",
            _ST + "fold_targeted_cvtmle.py:181",
            _tmle(cross_fit=True, n_folds=2, cv_evaluation=True, targeting_scheme="fold"),
            {"y": "binary"},
            ("ate",),
        )
    )
    add(
        _case(
            "T06",
            "weighted-tmle",
            "binary_biased_sample",
            _ST + "canonical_weighted_tmle.py:188",
            _tmle(cross_fit=False),
            {"weights": True},
            ("ey0", "ey1", "ate", "rr", "or"),
        )
    )
    add(
        _case(
            "T07",
            "learned-weighted-tmle",
            "continuous_selected_weighted_nuisances",
            _ST + "canonical_learned_weighted_tmle.py:155",
            _tmle(cross_fit=False, fluctuation="linear"),
            {"y": "continuous", "weights": True},
            ("ey0", "ey1", "ate"),
        )
    )
    add(
        _case(
            "T08",
            "canonical-multi-arm-tmle",
            "multi_arm_binary",
            _ST + "canonical_multi_arm_tmle.py:109",
            _tmle(cross_fit=False, reference=0.0),
            {"arms": 3},
            THREE,
        )
    )
    add(
        _case(
            "T10.unweighted",
            "clustered-tmle",
            "clustered_binary",
            _ST + "canonical_clustered_tmle.py:215",
            _tmle(cross_fit=True, n_folds=5),
            # The cell's 200 clusters of 10: the row covers no fewer clusters (X182-F14).
            {"clusters": 200, "n": 2000},
            ATE,
        )
    )
    add(
        _case(
            "T10.unweighted",
            "clustered-unequal-cvtmle",
            "unequal_informative",
            _ST + "clustered_unequal_cvtmle.py:237",
            _tmle(cross_fit=True, n_folds=5),
            {"clusters": 200, "n": 1200},
            ATE,
        )
    )
    add(
        _case(
            "T10.cluster_average",
            "clustered-unequal-cvtmle",
            "unequal_informative_cluster_average",
            _ST + "clustered_unequal_cvtmle.py:237",
            _tmle(cross_fit=True, n_folds=5),
            {"clusters": 200, "n": 1200, "weights": "cluster_average"},
            ATE,
        )
    )
    add(
        _case(
            "T10.fold_evaluated",
            "clustered-unequal-cvtmle",
            "cluster_robust_fold_evaluated_cluster_covariate",
            _ST + "clustered_unequal_properties.py:198",
            _tmle(cross_fit=True, n_folds=10, cv_evaluation=True),
            {"clusters": 40, "n": 1200},
            ("ey1",),
        )
    )
    for suffix, settings in (
        ("in_sample", {"cross_fit": False}),
        ("stacked", {"cross_fit": True, "n_folds": 5}),
        ("fold_evaluated", {"cross_fit": True, "n_folds": 5, "cv_evaluation": True}),
    ):
        add(
            _case(
                f"T11.{suffix}",
                "clustered-few-cluster-tmle",
                "few_cluster_reference",
                _ST + "clustered_few_cluster_properties.py:196",
                _tmle(**settings),
                {"clusters": 20, "n": 200},
                ("ate",),
            )
        )
    add(
        _case(
            "T13",
            "canonical-stratified-tmle",
            "stratified_binary",
            _ST + "canonical_stratified_tmle.py:230",
            _tmle(cross_fit=False),
            {"strata": True},
            ("ey1", "ey0", "ate", "att", "par"),
        )
    )
    add(
        _case(
            "T14",
            "canonical-stratified-tmle",
            "stratified_binary",
            _ST + "canonical_stratified_tmle.py:230",
            _tmle(cross_fit=True, n_folds=5),
            {"strata": True},
            ("ey1", "ey0", "ate"),
        )
    )
    add(
        _case(
            "T15",
            "canonical-stratified-incremental-msm",
            "stratified_incremental",
            _ST + "canonical_stratified_incremental_msm.py:326",
            _tmle(cross_fit=False, incremental=[Incremental(2.0), Incremental(0.5)]),
            {"strata": True},
        )
    )
    add(
        _case(
            "T16.logit_binary",
            "canonical-stratified-incremental-msm",
            "interval_calibration/logit",
            _ST + "stratified_incremental_msm_properties.py:314",
            _msm(cross_fit=False),
            {"strata": True},
        )
    )
    add(
        _case(
            "T16.dose_logit",
            "canonical-stratified-incremental-msm",
            "double_robustness/continuous_logit",
            _ST + "stratified_incremental_msm_properties.py:364",
            _msm(cross_fit=False, density_bins=5),
            {"strata": True, "dose": True},
            dose=True,
        )
    )
    add(
        _case(
            "T16.dose_identity",
            "canonical-stratified-incremental-msm",
            "double_robustness/continuous_identity",
            _ST + "stratified_incremental_msm_properties.py:364",
            _msm(cross_fit=False, density_bins=5),
            {"strata": True, "dose": True, "y": "continuous"},
            dose=True,
        )
    )
    add(
        _case(
            "T16.natural_course",
            "canonical-stratified-incremental-msm",
            "interval_calibration/natural",
            _ST + "stratified_incremental_msm_properties.py:337",
            _tmle(cross_fit=True, n_folds=5, estimands=("ey_obs",)),
            {"strata": True, "delta": True},
        )
    )
    add(
        _case(
            "T17",
            "canonical-stratified-msm-identity",
            "stratified_msm_identity",
            _ST + "canonical_stratified_msm_identity.py:190",
            _msm(cross_fit=False),
            {"strata": True, "y": "continuous"},
        )
    )
    add(
        _case(
            "T18",
            "point-msm",
            "bounded_continuous_projection",
            _ST + "canonical_point_msm.py:186",
            _msm(cross_fit=False),
            {"y": "continuous"},
        )
    )
    add(
        RowCase(
            "T19",
            "deterministic-regimes",
            "binary_dynamic_rule",
            _ST + "canonical_deterministic_regimes.py:136",
            lambda: _build(_regimes(), frame()),
        )
    )
    add(
        RowCase(
            "T20",
            "stochastic-regimes",
            "binary_known_stochastic",
            _ST + "canonical_stochastic_regimes.py:139",
            lambda: _build(_stochastic(), frame()),
        )
    )
    add(
        _case(
            "T21",
            "shift-policies",
            "continuous_modified_policy",
            _ST + "canonical_shift_policies.py:215",
            _tmle(
                cross_fit=False,
                policies=(Shift(0.0, cap=None), Shift(0.25, cap=None)),
                density_bins=320,
                treatment_learner=_KnownDensity(max_iter=1000),
            ),
            {"y": "continuous", "dose": True},
            dose=True,
        )
    )
    add(
        _case(
            "T22",
            "policy-point-mtp",
            "policy_point",
            _ST + "canonical_policy_point_mtp.py:429",
            _tmle(
                cross_fit=False,
                policies=(Shift(0.0, cap=None), Scale(1.25, cap=5.0, name="x1.25")),
                density_bins=5,
                treatment_learner=_KnownDensity(max_iter=1000),
            ),
            {"dose": True},
            dose=True,
        )
    )
    add(
        _case(
            "T23",
            "incremental-interventions",
            "binary_incremental_odds",
            _ST + "canonical_incremental_interventions.py:126",
            _tmle(cross_fit=False, incremental=[Incremental(2.0), Incremental(0.5)]),
            {},
        )
    )
    for slug, cell, source in (
        ("learned-rule-cvtmle", "non_exceptional", _ST + "_learned_rule_law.py:164"),
        ("learned-rule-cvtmle", "misspecified_limit", _ST + "_learned_rule_law.py:164"),
    ):
        add(
            _case(
                "T24",
                slug,
                cell,
                source,
                _tmle(cross_fit=True, n_folds=10, cv_evaluation=True, learned_rule=LearnedRule()),
                {},
            )
        )
    add(
        _case(
            "T25",
            "mar-tmle",
            "binary_mar_observational",
            _ST + "canonical_mar_tmle.py:118",
            _tmle(cross_fit=False),
            {"delta": True},
            ATE,
        )
    )
    add(
        _case(
            "T25",
            "mar-natural-course-tmle",
            "binary_mar_natural_course",
            _ST + "canonical_mar_natural_course.py:198",
            _tmle(cross_fit=False),
            {"delta": True},
            ("ey_obs",),
        )
    )
    add(
        _case(
            "T25",
            "mar-attributable-tmle",
            "binary_mar_attributable",
            _ST + "canonical_mar_attributable.py:583",
            _tmle(cross_fit=False),
            {"delta": True},
            ("ey_obs", "ey0", "par", "paf"),
        )
    )
    for suffix, outcome, arms, estimands in (
        ("binary", "binary", 2, ("ey0", "ey1", "ate", "rr", "or")),
        ("continuous", "bounded", 2, ("ey0", "ey1", "ate")),
        ("three_arm", "binary", 3, THREE),
        ("three_arm_continuous", "bounded", 3, ("ey", "ate")),
    ):
        q = {} if outcome == "binary" else {"q_bounds": (0.0, 1.0)}
        add(
            _case(
                f"T26.{suffix}",
                "stacked-mar-arm-indexed-cvtmle",
                f"{suffix}_stacked",
                _ST + "canonical_mar_arm_indexed_cvtmle.py:337",
                _tmle(cross_fit=True, n_folds=10, reference=0.0 if arms == 3 else None, **q),
                {"y": outcome, "arms": arms, "delta": True},
                estimands,
            )
        )
    add(
        _case(
            "T26.binary",
            "stacked-mar-natural-course-cvtmle",
            "binary_mar_natural_course_flexible",
            _ST + "canonical_mar_natural_course_cvtmle.py:211",
            _tmle(cross_fit=True, n_folds=10),
            {"delta": True},
            ("ey_obs",),
        )
    )
    add(
        _case(
            "T26.binary",
            "mar-attributable-tmle",
            "binary_mar_attributable_cvtmle",
            _ST + "canonical_mar_attributable.py:583",
            _tmle(cross_fit=True, n_folds=10),
            {"delta": True},
            ("ey_obs", "ey0", "par", "paf"),
        )
    )
    add(
        _case(
            "T26.three_arm",
            "mar-attributable-tmle",
            "three_arm_mar_attributable_cvtmle",
            _ST + "canonical_mar_attributable.py:583",
            _tmle(cross_fit=True, n_folds=10, reference=0.0),
            {"delta": True, "arms": 3},
            ("ey_obs", "ey", "par"),
        )
    )
    add(
        _case(
            "T27.continuous",
            "mar-natural-course-tmle",
            "continuous_mar_natural_course",
            _ST + "canonical_mar_natural_course.py:198",
            _tmle(cross_fit=False, q_bounds=(0.0, 1.0)),
            {"y": "bounded", "delta": True},
            ("ey_obs",),
        )
    )
    add(
        _case(
            "T27.continuous",
            "mar-attributable-tmle",
            "continuous_mar_attributable",
            _ST + "canonical_mar_attributable.py:583",
            _tmle(cross_fit=False, q_bounds=(0.0, 1.0)),
            {"y": "bounded", "delta": True},
            ("ey_obs", "ey0", "par"),
        )
    )
    for suffix, slug_cell, kwargs, data, estimands in (
        (
            "three_arm",
            "three_arm_mar_attributable",
            {"reference": 0.0},
            {"delta": True, "arms": 3},
            ("ey_obs", "ey", "par"),
        ),
        (
            "weighted",
            "binary_mar_attributable_weighted",
            {},
            {"delta": True, "weights": True},
            ("ey_obs", "ey0", "par", "paf"),
        ),
        (
            "clustered",
            "binary_mar_attributable_clustered",
            {},
            {"delta": True, "clusters": 100, "n": 2000},
            ("ey_obs", "ey0", "par", "paf"),
        ),
    ):
        add(
            _case(
                f"T29.{suffix}",
                "mar-attributable-tmle",
                slug_cell,
                _ST + "canonical_mar_attributable.py:583",
                _tmle(cross_fit=False, **kwargs),
                data,
                estimands,
            )
        )
    add(
        _case(
            "T30",
            "cde-tmle",
            "binary_cde_z0_mar",
            _ST + "canonical_cde_tmle.py:145",
            _tmle(cross_fit=False),
            {"delta": True, "intermediate": True},
            ("ey0", "ey1", "ate", "rr", "or"),
        )
    )
    add(
        _case(
            "T31",
            "known-treatment-mechanism",
            "binary_q_correct",
            _ST + "canonical_known_mechanism.py:303",
            _tmle(cross_fit=False),
            {"known": True},
            ("ey0", "ey1", "ate", "rr", "or", "att", "atc"),
        )
    )
    add(
        _case(
            "T31",
            "known-treatment-mechanism",
            "ate__known_g__q_wrong__percentile",
            _ST + "canonical_known_mechanism.py:303",
            _tmle(cross_fit=False, n_bootstrap=5),
            {"known": True},
            ("ate",),
        )
    )
    add(
        _case(
            "T31.incremental",
            "known-treatment-mechanism",
            "ey_ipsi__known_g__incremental",
            _ST + "canonical_known_mechanism.py:303",
            _tmle(cross_fit=False, incremental=[Incremental(2.0)]),
            {"known": True},
        )
    )
    add(
        _case(
            "T32",
            "known-treatment-mechanism",
            "ate__known_g__q_wrong__cv",
            _ST + "canonical_known_mechanism.py:303",
            _tmle(cross_fit=True, n_folds=5),
            {"known": True},
            ("ate",),
        )
    )
    return tuple(cases)


def _d_cases() -> tuple[RowCase, ...]:
    cases: list[RowCase] = []
    add = cases.append
    stacked = {"cross_fit": True, "n_folds": 5}
    add(
        _case(
            "D01",
            "canonical-drtmle",
            "both_correct",
            _ST + "canonical_drtmle.py:362",
            _drtmle(reduced_crossfit="pooled", **stacked),
            {},
            ATE,
        )
    )
    add(
        _case(
            "D11",
            "drtmle-one-wrong",
            "q_wrong_g_glm_cf",
            _ST + "drtmle_one_wrong.py:452",
            _drtmle(**stacked),
            {},
            ATE,
        )
    )
    add(
        _case(
            "D11",
            "drtmle-foldwise",
            "treatment_correct",
            _ST + "drtmle_foldwise.py:186",
            _drtmle(cross_fit=True, n_folds=10),
            {},
            ATE,
        )
    )
    add(
        _seeded(
            "D11",
            "drtmle-foldwise-n1500",
            "both_correct",
            "drtmle_foldwise_n1500.py:294",
            "drtmle_foldwise_n1500",
            "both_correct",
            400,
            lambda study, frame: study.foldwise.fit_cleverly(
                frame, "both_correct", study.foldwise.PRIMARY_FIT
            ),
        )
    )
    add(
        _seeded(
            "D12",
            "multi-arm-drtmle-foldwise",
            "multi_arm_binary_drtmle",
            "multi_arm_drtmle_foldwise.py:231",
            "multi_arm_drtmle_foldwise",
            "multi_arm_binary_drtmle",
            400,
        )
    )
    add(
        _observed(
            "D12",
            "drtmle-foldwise",
            "double_robustness/multi_arm_drtmle__treatment_correct",
            "drtmle_foldwise_properties.py:709",
            "drtmle_foldwise_properties",
            lambda module: _study("multi_arm_drtmle_foldwise").draw_from_seed(
                "multi_arm_binary_drtmle", 400, 0
            )[0],
            lambda module, frame: DRTMLE(**module.multi_arm_settings(module.multi_arm_cell())).fit(
                frame, outcome="Y", treatment="A", covariates=["W1", "W2", "W3"]
            ),
        )
    )
    add(
        _seeded(
            "D13",
            "stratified-drtmle-foldwise",
            "stratified_both_correct",
            "stratified_drtmle_foldwise.py:374",
            "stratified_drtmle_foldwise",
            "stratified_both_correct",
            600,
        )
    )
    add(
        _observed(
            "D13",
            "drtmle-foldwise",
            "double_robustness/marginal_ate__stratified",
            "drtmle_foldwise_properties.py:724",
            "drtmle_foldwise_properties",
            lambda module: module.stratified.draw_from_seed(module.stratified.SCENARIO, 600, 0)[0],
            lambda module, frame: module.stratified_fit(frame),
        )
    )
    add(
        _case(
            "D02",
            "canonical-multi-arm-drtmle",
            "multi_arm_binary_drtmle",
            _ST + "canonical_multi_arm_drtmle.py:249",
            _drtmle(reference=0.0, reduced_crossfit="pooled", **stacked),
            {"arms": 3},
            THREE,
        )
    )
    add(
        _case(
            "D03",
            "canonical-stratified-drtmle",
            "stratified_both_correct",
            _ST + "canonical_stratified_drtmle.py:282",
            _drtmle(reduced_crossfit="pooled", **stacked),
            {"strata": True},
            ("ey", "ate"),
        )
    )
    add(
        _case(
            "D04",
            "clustered-unequal-cvtmle",
            "unequal_informative",
            _ST + "clustered_unequal_properties.py:235",
            _drtmle(**stacked),
            {"clusters": 200, "n": 1200},
            ("ate",),
        )
    )
    add(
        _case(
            "D05",
            "clustered-few-cluster-tmle",
            "few_cluster_reference",
            _ST + "clustered_few_cluster_properties.py:214",
            _drtmle(**stacked),
            {"clusters": 20, "n": 400},
            ("ate",),
        )
    )
    for suffix, guard, arms in (
        ("none", (), 2),
        ("q", ("Q",), 2),
        ("g", ("g",), 2),
        ("qg", ("Q", "g"), 2),
        ("none_three_arm", (), 3),
    ):
        add(
            _case(
                f"D06.{suffix}",
                "known-treatment-mechanism-drtmle",
                f"guard_{suffix}",
                _ST + "canonical_known_mechanism_drtmle.py:179",
                _drtmle(cross_fit=False, guard=guard),
                {"known": True, "arms": arms},
                ATE if arms == 2 else ("ey", "ate"),
            )
        )
    add(
        _case(
            "D06.qg",
            "drtmle-one-wrong",
            "q_wrong_g_known",
            _ST + "drtmle_one_wrong.py:452",
            _drtmle(cross_fit=False),
            {"known": True},
            ATE,
        )
    )
    add(
        _case(
            "D07.estimated_g",
            "drtmle-one-wrong",
            "q_wrong_g_glm",
            _ST + "drtmle_one_wrong.py:452",
            _drtmle(cross_fit=False),
            {},
            ATE,
        )
    )
    add(
        _case(
            "D08",
            "mar-drtmle",
            "binary_mar_randomized",
            _ST + "canonical_mar_drtmle.py:134",
            _drtmle(cross_fit=False, randomized=True),
            {"delta": True, "known": True},
            ATE,
        )
    )
    add(
        _case(
            "D08",
            "drtmle-one-wrong",
            "mar_q_wrong_pi_slow",
            _ST + "drtmle_one_wrong.py:440",
            _drtmle(cross_fit=False, randomized=True),
            {"delta": True, "known": True},
            ATE,
        )
    )
    add(
        _case(
            "D09",
            "multi-arm-mar-drtmle",
            "three_arm_mar_randomized",
            _ST + "canonical_multi_arm_mar_drtmle.py:185",
            _drtmle(cross_fit=False, randomized=True, reference=0.0),
            {"delta": True, "known": True, "arms": 3},
            THREE,
        )
    )
    for suffix, arms, flags, tmle in (
        ("outcome", 2, {"delta": True}, False),
        ("outcome_treatment", 2, {"delta": True, "delta_a": True}, False),
        ("three_arm", 3, {"delta": True, "delta_a": True, "arms": 3}, False),
        ("tmle_outcome_treatment", 2, {"delta": True, "delta_a": True}, True),
        ("tmle_three_arm", 3, {"delta": True, "delta_a": True, "arms": 3}, True),
    ):
        make = (
            _tmle(cross_fit=False, reference=0.0 if arms == 3 else None)
            if tmle
            else _drtmle(cross_fit=False, reference=0.0 if arms == 3 else None)
        )
        add(
            _case(
                f"D10.{suffix}",
                "composite-missing-drtmle",
                {
                    "outcome": "binary_observational_mar",
                    "outcome_treatment": "binary_mar_outcome_and_treatment",
                    "three_arm": "three_arm_mar_outcome_and_treatment",
                    "tmle_outcome_treatment": "binary_mar_outcome_and_treatment",
                    "tmle_three_arm": "three_arm_mar_outcome_and_treatment",
                }[suffix],
                _ST + "canonical_composite_drtmle.py:261",
                make,
                flags,
                ("ey0", "ey1", "ate", "rr", "or") if arms == 2 else THREE,
            )
        )
    return tuple(cases)


def _c_cases() -> tuple[RowCase, ...]:
    cases: list[RowCase] = []
    add = cases.append
    for strategy in ("greedy", "ordered", "discrete"):
        extra: dict[str, Any] = (
            {"candidates": [["W1"], ["W1", "W2"]]} if strategy == "discrete" else {}
        )
        if strategy == "ordered":
            extra = {"ordering": ["W1", "W2"]}
        add(
            _case(
                f"C01.{strategy}",
                "canonical-ctmle-selector",
                f"binary_{strategy}",
                _ST + "canonical_ctmle_selector.py:170",
                _ctmle(strategy=strategy, cross_fit=False, **extra),
                {},
                ("ate",),
            )
        )
        add(
            _case(
                f"C02.{strategy}",
                "canonical-multi-arm-ctmle-selector",
                f"multi_arm_selector_{strategy}",
                _ST + "canonical_multi_arm_ctmle_selector.py:132",
                _ctmle(strategy=strategy, cross_fit=False, reference=0.0, **extra),
                {"arms": 3},
                THREE,
            )
        )
    shared = {"strategy": "oat", "oat_design": "shared"}
    per_arm = {"strategy": "oat", "oat_design": "per_arm"}
    add(
        _case(
            "C03",
            "canonical-ctmle-oat",
            "binary",
            _ST + "canonical_ctmle_oat.py:140",
            _ctmle(cross_fit=False, **shared),
            {},
            ("ey0", "ey1", "ate", "rr", "or"),
        )
    )
    add(
        _case(
            "C03.stacked",
            "canonical-ctmle-oat",
            "crossfit_overfitting",
            _ST + "ctmle_oat_properties.py:185",
            _ctmle(cross_fit=True, n_folds=5, q_bounds=(0.0, 1.0), **shared),
            {"y": "bounded"},
            ("ate",),
        )
    )
    add(
        _case(
            "C04",
            "canonical-multi-arm-ctmle-oat",
            "multi_arm_binary_oat",
            _ST + "canonical_multi_arm_ctmle_oat.py:121",
            _ctmle(cross_fit=False, reference=0.0, **shared),
            {"arms": 3},
            THREE,
        )
    )
    add(
        _case(
            "C05.binary",
            "ctmle-oat-per-arm",
            "binary_active",
            _ST + "canonical_ctmle_oat_per_arm.py:357",
            _ctmle(cross_fit=False, **per_arm),
            {},
            ("ey0", "ey1", "ate", "rr", "or", "par", "paf"),
        )
    )
    add(
        _case(
            "C05.three_arm",
            "ctmle-oat-per-arm",
            "three_arm_active",
            _ST + "canonical_ctmle_oat_per_arm.py:357",
            _ctmle(cross_fit=False, reference=0.0, **per_arm),
            {"arms": 3},
            THREE,
        )
    )
    add(
        _case(
            "C05.binary_stacked",
            "ctmle-oat-per-arm",
            "interval_calibration",
            _ST + "ctmle_oat_per_arm_properties.py:367",
            _ctmle(cross_fit=True, n_folds=5, **per_arm),
            {},
            ("ate",),
        )
    )
    add(
        _case(
            "C05.three_arm_stacked",
            "ctmle-oat-per-arm",
            "simultaneous_coverage",
            _ST + "ctmle_oat_per_arm_properties.py:410",
            _ctmle(cross_fit=True, n_folds=5, reference=0.0, **per_arm),
            {"arms": 3},
            ("ey", "ate"),
        )
    )
    add(
        _case(
            "C05.weighted_stacked",
            "ctmle-oat-per-arm",
            "binary_weighted__correctly_specified",
            _ST + "ctmle_oat_per_arm_properties.py:367",
            _ctmle(cross_fit=True, n_folds=5, **per_arm),
            {"weights": True},
            ("ate",),
        )
    )
    add(
        _case(
            "C05.repeated",
            "ctmle-oat-per-arm",
            "binary_repeats__correctly_specified",
            _ST + "ctmle_oat_per_arm_properties.py:367",
            _ctmle(cross_fit=True, n_folds=5, repeats=3, **per_arm),
            {},
            ("ate",),
        )
    )
    strata_missing = _ST + "canonical_ctmle_oat_per_arm_strata_missing.py:403"
    add(
        _case(
            "C06.strata",
            "ctmle-oat-per-arm-strata-missing",
            "strata",
            strata_missing,
            _ctmle(cross_fit=False, **per_arm),
            {"strata": True},
            ATE,
        )
    )
    add(
        _case(
            "C06.missing_outcome",
            "ctmle-oat-per-arm-strata-missing",
            "missing_outcome",
            strata_missing,
            _ctmle(cross_fit=False, **per_arm),
            {"delta": True},
            ("ey0", "ey1", "ate", "rr", "or"),
        )
    )
    add(
        _case(
            "C06.three_arm_missing",
            "ctmle-oat-per-arm-strata-missing",
            "three_arm_missing",
            strata_missing,
            _ctmle(cross_fit=False, reference=0.0, **per_arm),
            {"delta": True, "arms": 3},
            THREE,
        )
    )
    add(
        _case(
            "C06.missing_treatment",
            "ctmle-oat-per-arm-strata-missing",
            "missing_treatment",
            strata_missing,
            _ctmle(cross_fit=False, **per_arm),
            {"delta": True, "delta_a": True},
            ("ey0", "ey1", "ate", "rr", "or"),
        )
    )
    derivative = "canonical_ctmle_derivative"

    def derived(**options: Any) -> Callable[[], Any]:
        return lambda: _study(derivative).estimator(lambdas=None, **options)

    where = _ST + "canonical_ctmle_derivative.py:253"
    for row, cell, options, data, names in (
        ("C10.in_sample", "in_sample", {}, {}, ATE),
        ("C10.stacked", "cross_fitted", {"cross_fit": True}, {}, ("ate",)),
        ("C10.multi_arm", "multi_arm", {"three_arm": True}, {"arms": 3}, ("ate",)),
        ("C10.missing_outcome", "missing_outcome", {}, {"delta": True}, ("ate",)),
        (
            "C10.clustered",
            "cluster_robust",
            {"cross_fit": True},
            # The cell's 100 clusters of 20: the row covers no fewer clusters (X182-F14).
            {"n": 2000, "clusters": 100},
            ("ate",),
        ),
    ):
        add(_case(row, "ctmle-derivative", cell, where, derived(**options), data, names))
    parametric = "canonical_ctmle_oat_per_arm_parametric"
    where = _ST + "canonical_ctmle_oat_per_arm_parametric.py:689"
    for row, cell, data in (
        # The studies' 1,500 rows: these in-sample cases are read for their width as well.
        ("C11.binary", "binary_active__ate__corrected", {"n": 1500}),
        ("C11.bounded", "bounded_outcome__ate__corrected", {"n": 1500, "y": "bounded"}),
    ):
        options = {"q_bounds": (0.0, 1.0)} if "y" in data else {}
        add(
            _case(
                row,
                "ctmle-oat-per-arm-parametric",
                cell,
                where,
                lambda options=options: _study(parametric).estimator(
                    _study(parametric).Fit("main", **options)
                ),
                data,
                ("ate",),
            )
        )
    crossfit = "canonical_ctmle_oat_per_arm_parametric_crossfit"
    where = _ST + "canonical_ctmle_oat_per_arm_parametric_crossfit.py:634"
    for row, cell, repeats, names in (
        ("C11.stacked", "crossfit_1500__ate__corrected", 1, ("ey0", "ey1", "ate", "rr", "or")),
        ("C11.repeated", "repeats__ate__corrected", 3, ATE),
    ):
        add(
            _case(
                row,
                "ctmle-oat-per-arm-parametric-crossfit",
                cell,
                where,
                lambda repeats=repeats, names=names: _study(crossfit).estimator(
                    _study(crossfit).Fit("main", estimands=names, repeats=repeats)
                ),
                {},
                names,
            )
        )
    extensions = "canonical_ctmle_oat_per_arm_parametric_extensions"
    where = _ST + "canonical_ctmle_oat_per_arm_parametric_extensions.py:906"
    # The configurations of X58b2. A case needs no reference arm: the key reads structure only,
    # and the generator labels the arms by number.
    for row, cell, fit, data, names in (
        (
            "C11.binary",
            "binary_population__par__corrected",
            {"estimands": ("ey0", "ey1", "ate", "ey_obs", "par", "paf"), "simultaneous": True},
            {"n": 1500},
            ("ey0", "ey1", "ate", "ey_obs", "par", "paf"),
        ),
        (
            "C11.k_arms",
            "three_arm__ey_0__corrected",
            {"estimands": ("ey", "ate", "rr", "or", "ey_obs", "par", "paf"), "k": 3},
            {"n": 1500, "arms": 3},
            ("ey", "ate", "rr", "or", "ey_obs", "par", "paf"),
        ),
        (
            "C11.weighted",
            "weighted__ate__corrected",
            {
                "estimands": ("ey0", "ey1", "ate", "rr", "or", "ey_obs", "par", "paf"),
                "weighted": True,
            },
            {"n": 1500, "weights": True},
            ("ey0", "ey1", "ate", "rr", "or", "ey_obs", "par", "paf"),
        ),
        (
            "C11.weighted_stacked",
            "weighted_crossfit__ate__corrected",
            {"estimands": ATE, "cross_fit": True, "weighted": True},
            {"weights": True},
            ATE,
        ),
        (
            "C11.stacked_k_arms",
            "three_arm_crossfit__ate_1_vs_0__corrected",
            {"estimands": ("ey", "ate"), "k": 3, "cross_fit": True, "simultaneous": True},
            {"arms": 3},
            ("ey", "ate"),
        ),
        (
            "C11.stacked_k_arms_weighted",
            "composition__ate_0_vs_1__corrected",
            {"estimands": ("ey", "ate"), "k": 3, "cross_fit": True, "weighted": True},
            {"arms": 3, "weights": True},
            ("ey", "ate"),
        ),
    ):
        add(
            _case(
                row,
                "ctmle-oat-per-arm-parametric-extensions",
                cell,
                where,
                lambda fit=fit: _study(extensions).estimator(_study(extensions).Fit("main", **fit)),
                data,
                names,
            )
        )
    return tuple(cases)


# ----------------------------------------------------------------- studies' own fits


def _study(name: str) -> Any:
    return importlib.import_module(f"tests.studies.{name}")


def _observed(
    row: str,
    slug: str,
    cell: str,
    where: str,
    module: str,
    draw: Callable[[Any], Any],
    fit: Callable[[Any, Any], Any],
) -> RowCase:
    """A case that runs the study's own ``fit`` on ``draw(study)`` up to the classifier.

    ``where`` is ``<file>:<line>`` of the fit function, relative to ``tests/studies``.
    """

    def build() -> Observed:
        study = _study(module)
        frame = draw(study)
        return capture(lambda: fit(study, frame))

    return RowCase(row, slug, cell, _ST + where, build)


def _seeded(
    row: str,
    slug: str,
    cell: str,
    where: str,
    module: str,
    scenario: str,
    n: int,
    fit: Callable[[Any, Any], Any] | None = None,
) -> RowCase:
    """A case that draws ``n`` rows of ``scenario`` and runs the study's ``fit_cleverly``."""
    return _observed(
        row,
        slug,
        cell,
        where,
        module,
        lambda study: study.draw_from_seed(scenario, n, 0)[0],
        fit or (lambda study, frame: study.fit_cleverly(frame)),
    )


def _crossfit_properties(name: str) -> Callable[[Any], Any]:
    """The calibration draw of an SDR property law, at the size its fits read."""
    return lambda study: study._calibration_frame(name, 2000, 0)[0]


def _long_cases() -> tuple[RowCase, ...]:
    """The longitudinal cases: each one runs the study's own fit to its classifier."""
    cases: list[RowCase] = []

    def seeded(
        row: str,
        slug: str,
        cell: str,
        where: str,
        scenario: str,
        n: int,
        fit: Callable[[Any, Any], Any] | None = None,
    ) -> None:
        module = where.partition(".py")[0]
        cases.append(_seeded(row, slug, cell, where, module, scenario, n, fit))

    def observed(
        row: str,
        slug: str,
        cell: str,
        where: str,
        draw: Callable[[Any], Any],
        fit: Callable[[Any, Any], Any],
    ) -> None:
        cases.append(_observed(row, slug, cell, where, where.partition(".py")[0], draw, fit))

    # Study primary fits, one sample of the runner's scenario at a size that keeps its structure.
    end = "censored_end_of_study"
    seeded("G01", "canonical-ltmle", end, "canonical_ltmle.py:238", end, 400)
    seeded("G02", "canonical-ltmle-crossfit", end, "canonical_ltmle_crossfit.py:194", end, 400)
    selected = "selected_censored_end_of_study"
    seeded("G03", "weighted-ltmle", selected, "canonical_weighted_ltmle.py:99", selected, 400)
    seeded(
        "G04",
        "weighted-ltmle-crossfit",
        selected,
        "canonical_weighted_ltmle_crossfit.py:121",
        selected,
        400,
    )
    clustered = "clustered_end_of_study"
    seeded(
        "G05.cross_fitted",
        "clustered-cross-fitted-ltmle",
        clustered,
        "clustered_crossfit_ltmle.py:224",
        clustered,
        4000,
    )
    few = "few_unequal_informative_j20"
    seeded("G06", "clustered-few-cluster-tmle", few, "clustered_few_cluster_tmle.py:250", few, 250)
    few = "few_equal_j20"
    seeded(
        "G07", "few-cluster-cross-fitted-ltmle", few, "few_cluster_crossfit_ltmle.py:192", few, 800
    )
    cat = "categorical_end_of_study"
    seeded(
        "G08.in_sample",
        "canonical-categorical-ltmle",
        cat,
        "canonical_categorical_ltmle.py:97",
        cat,
        400,
    )
    seeded(
        "G08.cross_fitted",
        "canonical-categorical-ltmle-crossfit",
        cat,
        "canonical_categorical_ltmle_crossfit.py:107",
        cat,
        400,
    )
    policy = "categorical_policy_end_of_study"
    stochastic = "canonical_stochastic_categorical_ltmle.py:238"
    seeded("G08.in_sample", "stochastic-categorical-ltmle", policy, stochastic, policy, 400)
    seeded(
        "G08.cross_fitted",
        "stochastic-categorical-ltmle",
        "crossfit",
        stochastic,
        policy,
        400,
        lambda study, frame: study.fit(frame, n_folds=5),
    )
    for suffix, scenario in (
        ("continuous", "mtp_continuous"),
        ("continuous_cross_fitted", "mtp_continuous_crossfit"),
        ("categorical", "mtp_categorical"),
        ("rr_tilt", "rr_tilt"),
    ):
        seeded(
            f"G10.{suffix}",
            "longitudinal-mtp",
            scenario,
            "canonical_longitudinal_mtp.py:382",
            scenario,
            # The cross-fitted key reads the bin count, oracle_bins(n): the study's 320 at 2,000.
            2000 if suffix == "continuous_cross_fitted" else 400,
            lambda study, frame, scenario=scenario: study.fit(frame, scenario),
        )
    survival = "censored_survival_curve"
    seeded(
        "G11",
        "canonical-ltmle-survival",
        survival,
        "canonical_ltmle_survival.py:246",
        survival,
        2000,
    )
    seeded(
        "G12",
        "canonical-ltmle-survival-crossfit",
        survival,
        "canonical_ltmle_survival_crossfit.py:217",
        survival,
        400,
    )
    competing = "censored_competing_risk_curve"
    seeded(
        "G13.in_sample",
        "canonical-ltmle-competing",
        competing,
        "canonical_ltmle_competing.py:266",
        competing,
        400,
    )
    seeded(
        "G13.cross_fitted",
        "canonical-ltmle-competing-crossfit",
        competing,
        "canonical_ltmle_competing_crossfit.py:87",
        competing,
        400,
    )

    # Point-treatment survival: a held baseline treatment.
    def held(file: str, line: int, scenario: str) -> tuple[str, str, Callable[[Any, Any], Any]]:
        return (
            f"{file}.py:{line}",
            scenario,
            lambda study, frame: study.fit(scenario, frame),
        )

    for row, slug, file, line, scenario in (
        ("G14.survival", "point-treatment-survival", "canonical_point_survival", 240, "survival"),
        ("G14.competing", "point-treatment-survival", "canonical_point_survival", 240, "competing"),
        (
            "G17.survival",
            "point-treatment-survival-crossfit",
            "canonical_point_survival_crossfit",
            150,
            "survival",
        ),
        (
            "G17.three_arm",
            "point-treatment-survival-crossfit",
            "canonical_point_survival_crossfit",
            150,
            "three_arm",
        ),
        (
            "G18.stochastic",
            "point-treatment-survival-policies",
            "canonical_point_survival_policies",
            238,
            "policy",
        ),
        (
            "G18.policy",
            "point-treatment-survival-policies",
            "canonical_point_survival_policies",
            238,
            "mtp",
        ),
    ):
        where, name, fit = held(file, line, scenario)
        observed(
            row,
            slug,
            name,
            where,
            lambda study, name=name: study.draw_from_seed(name, 400, 0)[0],
            fit,
        )
    held_properties = "point_survival_properties.py:262"
    for row, label in (
        ("G14.three_arm", "three_arm_t3"),
        ("G14.continuous_time", "continuous_t4"),
        ("G14.end_of_study", "end_of_study"),
        ("G15", "weighted_t5"),
        ("G16", "clustered_t5"),
    ):
        observed(
            row,
            "point-treatment-survival",
            label,
            held_properties,
            lambda study, label=label: study.draw(label, 2000, 0),
            lambda study, frame, label=label: study.fit_label(label, frame),
        )

    # Hazard targeting of a held baseline treatment.
    hazard_module = "canonical_point_survival_hazard"
    for row, scenario in (("G30.survival", "survival"), ("G30.competing", "competing")):
        observed(
            row,
            "point-survival-hazard",
            scenario,
            f"{hazard_module}.py:230",
            lambda study, scenario=scenario: study.draw_from_seed(scenario, 400, 0)[0],
            lambda study, frame, scenario=scenario: study.fit(scenario, frame),
        )
    curve_properties = "point_survival_curve_properties.py:262"
    for row, slug, label, folds in (
        ("G30.survival", "point-survival-curve", "survival_t5_per_horizon", 1),
        ("G31.survival", "point-survival-curve", "survival_t5", 1),
        ("G31.competing", "point-survival-curve", "competing_t4", 1),
        ("G31.three_arm", "point-survival-curve", "rule_t3", 1),
        ("G31.weighted", "point-survival-curve", "weighted_t5", 1),
        ("G31.weighted_per_horizon", "point-survival-curve", "weighted_t5_per_horizon", 1),
        ("G31.clustered", "point-survival-curve", "clustered_t5", 1),
        ("G31.clustered_per_horizon", "point-survival-curve", "clustered_t5_per_horizon", 1),
        ("G31.isotonic", "point-survival-curve", "isotonic_t2", 1),
        ("G32.survival", "point-survival-curve-crossfit", "survival_t5", 5),
        ("G32.survival_per_horizon", "point-survival-curve-crossfit", "survival_t5_per_horizon", 5),
        ("G32.competing", "point-survival-curve-crossfit", "competing_t4", 5),
    ):
        observed(
            row,
            slug,
            label,
            curve_properties,
            lambda study, label=label: study.draw(label, 2000, 0),
            lambda study, frame, label=label, folds=folds: study.fit_label(
                label, frame, n_folds=folds
            ),
        )
    seeded(
        "G19",
        "longitudinal-msm",
        "censored_regimen_projection",
        "canonical_longitudinal_msm.py:184",
        "censored_regimen_projection",
        400,
    )
    seeded(
        "G20",
        "cross-fitted-longitudinal-msm",
        "cross_fitted_regimen_projection",
        "canonical_crossfit_longitudinal_msm.py:207",
        "cross_fitted_regimen_projection",
        400,
    )
    seeded(
        "G21",
        "known-node-mechanisms",
        "smart_q_correct",
        "canonical_known_node_mechanisms.py:194",
        "smart_q_correct",
        400,
    )
    # The property fit: the primary fit passes the bound of R ``ltmle``, which no row covers.
    # On the 2,000 rows of the study's smallest cells: on 400 the few-events rule labels the fit.
    observed(
        "G27",
        "longitudinal-repeated-outcome",
        "interval_calibration",
        "ltmle_repeated_properties.py:618",
        lambda module: _study("canonical_ltmle_repeated").draw_from_seed(
            "censored_repeated_outcome", 2000, 0
        )[0],
        lambda module, frame: module.fit(frame),
    )

    # The repeated-outcome ``IPSI`` study: the property cells that license a configuration.
    ipsi_properties = "ipsi_repeated_properties.py:335"
    for row, configuration, n in (
        ("G37.in_sample", "in_sample", 400),
        ("G37.cross_fitted", "crossfit", 400),
        ("G37.bounded", "continuous", 400),
    ):
        observed(
            row,
            "longitudinal-repeated-ipsi",
            configuration,
            ipsi_properties,
            lambda study, configuration=configuration, n=n: study.sample(configuration, 0, n),
            lambda study, frame, configuration=configuration: study.fit(frame, configuration),
        )

    # ``SDR`` on a repeated outcome (X32b): the property study's own fit at 400 rows.
    sr, sr_slug = "sdr_repeated_properties.py:415", "longitudinal-repeated-sdr"
    for row, configuration, joint in (
        ("G38.in_sample", "in_sample", True),
        ("G38.cross_fitted", "crossfit", False),
        ("G38.continuous", "continuous", False),
    ):
        observed(
            row,
            sr_slug,
            "interval_calibration",
            sr,
            lambda study, configuration=configuration: study.sample(configuration, 0, 400),
            lambda study, frame, configuration=configuration, joint=joint: study.fit(
                frame, configuration, simultaneous=joint
            ),
        )

    # The structural nested mean study (X44): one primary scenario for each key it fits.
    for row, scenario in (
        ("G42.two_nodes", "s2"),
        ("G42.three_nodes", "s3"),
        ("G42.categorical", "k"),
        ("G42.dose", "c"),
        ("G42.covariate_feature", "l"),
        ("G42.weighted", "s2w"),
        ("G42.clustered", "s2c"),
    ):
        seeded(
            row,
            "structural-nested-mean",
            scenario,
            "canonical_structural_nested_mean.py:320",
            scenario,
            2000,
            lambda study, frame, scenario=scenario: study.fit(study.SETUP_OF[scenario], frame),
        )

    # The gated thin cells of the few-deciding-clusters study (X318) with equal clusters.
    for scenario in ("spread0", "spread1", "packed"):
        seeded(
            "G42.clustered",
            "snmm-clustered-thin",
            scenario,
            "snmm_clustered_thin.py:384",
            scenario,
            2000,
            lambda study, frame: study.fit(frame, 0),
        )

    # The repeated two-fold structural fits (X165-F10b): 2 x 11 at the rows' floor of 500 units.
    for row, scenario in (("G42.repeated", "s2"), ("G42.repeated_covariate_feature", "l")):
        seeded(
            row,
            "structural-nested-mean-repeated",
            scenario,
            "structural_nested_mean_repeated.py:265",
            scenario,
            500,
            lambda study, frame, scenario=scenario: study.fit(study.SETUP_OF[scenario], frame),
        )
    # Its single five-fold split (the ``_k5`` cells) on the base rows' keys.
    for row, scenario in (("G42.two_nodes", "s2"), ("G42.covariate_feature", "l")):
        seeded(
            row,
            "structural-nested-mean-repeated",
            f"{scenario}_k5",
            "structural_nested_mean_repeated.py:265",
            scenario,
            500,
            lambda study, frame, scenario=scenario: study.fit(
                study.SETUP_OF[scenario], frame, folds=5, repeats=1
            ),
        )

    # The blip projection (X99): the fit of each gated scene, on a small draw of its law.
    for row, scene in (
        ("G66.end_of_study.two_nodes", "p_cf"),
        ("G66.end_of_study.categorical", "k_cf"),
        ("G66.end_of_study.three_nodes", "s_cf"),
        ("G66.pre_node_censoring.three_nodes", "q_cf"),
        ("G66.pre_node_censoring.two_nodes", "n_sl"),
        ("G66.survival", "v_cf"),
    ):
        observed(
            row,
            "blip-projection",
            scene,
            "blip_projection.py:1017",
            lambda study, scene=scene: study.laws.draw(study.SCENES[scene].law, 400, 0),
            lambda study, frame, scene=scene: study.run_fit(
                study.FITS[scene], study.SCENES[scene].law, frame, 0
            ),
        )

    # The IS and cross-fitted fits of ``SDR``: the runner's scenarios and the property cells.
    sdr = "canonical_longitudinal_sdr.py:362"
    sdr_slug = "longitudinal-sdr"
    for row, scenario in (
        ("G23.in_sample", "sdr_end_of_study"),
        ("G23.cross_fitted", "sdr_end_of_study_crossfit"),
        ("G24.survival.in_sample", "sdr_survival"),
        ("G24.mtp.in_sample", "sdr_mtp"),
        ("G24.policy.in_sample", "sdr_policy"),
    ):
        seeded(
            row,
            sdr_slug,
            scenario,
            sdr,
            scenario,
            400,
            lambda study, frame, scenario=scenario: study.fit(frame, scenario),
        )
    properties = "longitudinal_sdr_properties.py"
    for row, law, fit_name, line, n in (
        ("G24.survival.cross_fitted", "survival", "survival_fit", 406, 2000),
        ("G24.competing", "competing", "competing_fit", 425, 2000),
        ("G24.policy.cross_fitted", "policy", "policy_fit", 445, 2000),
        ("G24.mtp.cross_fitted", "mtp", "mtp_fit", 456, 2000),
        ("G24.msm", "msm", "msm_fit", 475, 2000),
        ("G25", "weighted", "weighted_fit", 487, 2000),
        ("G26.clusters_200", "clusters_200", "clustered_fit", 505, 2000),
        ("G26.clusters_20", "clusters_20", "clustered_fit", 505, 2000),
    ):
        observed(
            row,
            sdr_slug,
            law,
            f"{properties}:{line}",
            lambda study, law=law, n=n: study._calibration_frame(law, n, 0)[0],
            lambda study, frame, fit_name=fit_name: getattr(study, fit_name)(frame),
        )

    # ``IPSI`` (X19): each property fit, on its own stream's draw at a small size.
    s1, s1_slug = "longitudinal_incremental_properties.py", "longitudinal-incremental"
    s1_cases: tuple[tuple[str, str, str, int, Callable[[Any, Any], Any]], ...] = (
        (
            "G33.cross_fitted",
            "contrast_x2",
            "law_a",
            505,
            lambda m, f: m._fit(f, m.law.LAW_A, m.PLANS),
        ),
        (
            "G33.in_sample",
            "contrast_x2_in_sample",
            "law_a",
            506,
            lambda m, f: m._fit(f, m.law.LAW_A, m.PLANS, n_folds=1),
        ),
        (
            "G33.known",
            "known_x2",
            "law_a",
            507,
            lambda m, f: m._fit(
                f,
                m.law.LAW_A,
                m.PLANS,
                treatment_probabilities=m.common.known_treatment(f, m.law.LAW_A),
            ),
        ),
        (
            "G33.two_nodes",
            "no_positivity",
            "law_ax",
            485,
            lambda m, f: m._fit(f, m.law.LAW_AX, m.AX_PLANS),
        ),
    )
    for row, cell, stream, line, fit in s1_cases:
        observed(
            row,
            s1_slug,
            cell,
            f"{s1}:{line}",
            lambda m, stream=stream: m._draw_fit_set(
                ("interval_calibration", stream, "calibration", 0, 2000, 1, stream)
            ),
            fit,
        )
    s2, s2_slug = (
        "longitudinal_incremental_dropout_properties.py",
        "longitudinal-incremental-dropout",
    )
    s2_cases: tuple[tuple[str, str, str, int, Callable[[Any, Any], Any]], ...] = (
        (
            "G34.cross_fitted",
            "dropout_contrast_x2",
            "law_c",
            478,
            lambda m, f: m._fit(f, m.law.LAW_C),
        ),
        (
            "G34.in_sample",
            "dropout_contrast_x2_in_sample",
            "law_c",
            481,
            lambda m, f: m._fit(f, m.law.LAW_C, n_folds=1),
        ),
        (
            "G34.msm",
            "msm_log_delta",
            "law_c",
            479,
            lambda m, f: m._fit(f, m.law.LAW_C, reference=None, msm=m.MSM_LOG_DELTA),
        ),
        (
            "G34.weighted",
            "weighted_contrast_x0_5",
            "law_c",
            480,
            lambda m, f: m._fit(f.assign(weight=m.weight(f)), m.law.LAW_C, weights="weight"),
        ),
        (
            "G34.competing",
            "competing_contrast_x2_h3",
            "law_dc",
            442,
            lambda m, f: m._fit(f, m.law.LAW_DC, horizons=[3]),
        ),
        (
            "G34.clustered",
            "mean_x2__cluster_robust",
            "law_ck",
            454,
            lambda m, f: m._fit(f, m.law.LAW_CK.marginal, id="id"),
        ),
    )
    for row, cell, stream, line, fit in s2_cases:
        # The clustered cell drew 800 clusters of 10 (CLUSTER_N), the count its row covers.
        n = 8000 if row == "G34.clustered" else 2000
        observed(
            row,
            s2_slug,
            cell,
            f"{s2}:{line}",
            lambda m, stream=stream, n=n: m._draw_fit_set(
                ("interval_calibration", stream, 0, n, 1)
            ),
            fit,
        )
    for row, folds, line in (
        ("G34.survival.cross_fitted", None, 525),
        ("G34.survival.in_sample", 1, 526),
    ):
        observed(
            row,
            s2_slug,
            "survival_grid" if folds is None else "survival_contrast_x2_h3_in_sample",
            f"{s2}:{line}",
            lambda m: m._draw_band((0, 1)),
            lambda m, f, folds=folds: m._fit(
                f, m.law.LAW_D, horizons=[3], **({} if folds is None else {"n_folds": folds})
            ),
        )

    # The sequential baselines: g-computation and inverse-probability weighting.
    baselines = "canonical_sequential_baselines.py:275"
    for scenario in ("d2_ice", "d2_hajek", "d2_ht", "g_ice", "g_hajek", "g_ht"):
        law, _, engine = scenario.partition("_")
        row = {"ice": "gcomp", "hajek": "ipw.hajek", "ht": "ipw.horvitz_thompson"}[engine]
        observed(
            f"G28.{law}.{row}",
            "sequential-baselines",
            scenario,
            baselines,
            lambda study, scenario=scenario: study.draw_from_seed(scenario, 600, 0)[0],
            lambda study, frame, law=law, engine=engine: study.fit(engine, law.upper(), frame),
        )

    # The parametric g-formula: the study's own fit of each law, at the size that keeps its
    # structure. ``G2`` and ``G5`` share one row.
    gformula = "canonical_parametric_gformula.py:285"
    for row, law in (
        ("G29.g1", "G1"),
        ("G29.g2_g5", "G2"),
        ("G29.g2_g5", "G5"),
        ("G29.g3", "G3"),
        ("G29.g4", "G4"),
    ):
        observed(
            row,
            "parametric-gformula",
            f"nice_{law.lower()}",
            gformula,
            lambda study, law=law: study.law_of(law).sample(400, 0),
            lambda study, frame, law=law: study.fit("nice", law, frame),
        )

    # The full-refit bootstrap study fits one sample per group, with its own folds and bootstrap.
    boot = "full_refit_bootstrap_properties.py:277"
    for row, label in (
        ("G01", "ratio_end_of_study"),
        ("G02", "boot_crossfit"),
        ("G05.in_sample", "boot_clustered"),
        ("G11.nodes4", "derived_survival"),
        ("G12.nodes4", "derived_crossfit"),
    ):
        observed(
            row,
            "full-refit-bootstrap-and-derived-contrasts",
            label,
            boot,
            lambda study, label=label: study._sample(label, study.GROUPS[label][0], 0),
            lambda study, frame, label=label: study._fit(label, study.GROUPS[label][0], 0, frame),
        )

    # Repeated cross-fitting: the study's declared fit of each primary scenario.
    repeated = "longitudinal_repeated_crossfit.py:450"
    for row, scenario, law, n in (
        ("G44.law_d.tmle", "law_d_ltmle", "d", 600),
        ("G44.law_d.sdr", "law_d_sdr", "d", 600),
        # On 600 rows the few-events rule labels most fits of this law.
        ("G44.law_s", "law_s", "s", 2000),
        # Law C's cells drew 800 clusters of 10, the count its row covers.
        ("G44.law_c", "law_c", "c", 8000),
        ("G44.law_m", "law_m", "m", 600),
        ("G44.law_i", "law_i", "i", 3000),
    ):
        observed(
            row,
            "longitudinal-repeated-crossfit",
            scenario,
            repeated,
            lambda study, law=law, n=n: study.sample(law, n, 0),
            lambda study, frame, scenario=scenario: study.fit_scenario(scenario, frame),
        )

    # Node bounds on a held survival fit: the study's declared fit of each model at 400 rows.
    bounded = "canonical_survival_node_bounds.py:208"
    for row, model in (
        ("G45.mean_model", "mean_model"),
        ("G45.hazard_model", "hazard_model"),
    ):
        observed(
            row,
            "survival-node-bounds",
            model,
            bounded,
            lambda study, model=model: study.draw_from_seed(model, 400, 0)[0],
            lambda study, frame, model=model: study.fit(model, frame),
        )
    return tuple(cases)


def _gap_cases() -> tuple[RowCase, ...]:
    """Point cases that run a study's own fit: the C-TMLE sequences, C06 cells and default bands."""
    cases: list[RowCase] = []
    slug = "ctmle-oat-per-arm-strata-missing"
    where = "ctmle_oat_per_arm_strata_missing_properties.py:249"
    for row, name in (
        ("C06.missing_outcome", "natural_course_insample"),
        ("C06.missing_outcome_stacked", "missing_outcome_crossfit"),
        ("C06.strata_missing_stacked", "strata_missing"),
        ("C06.weighted_strata_missing_stacked", "weighted_strata_missing"),
    ):
        cases.append(
            _observed(
                row,
                slug,
                name,
                where,
                "ctmle_oat_per_arm_strata_missing_properties",
                lambda study, name=name: study.CONFIGURATION_BY_NAME[name].law.sample(600, 0)[0],
                lambda study, frame, name=name: study.fit(study.CONFIGURATION_BY_NAME[name], frame),
            )
        )
    sequences = "canonical_ctmle_sequences.py:903"
    for scenario, size in (("binary_lasso", 400), ("binary_learners", 2000)):
        cases.append(
            _seeded(
                f"C09.{scenario.removeprefix('binary_')}",
                "canonical-ctmle-sequences",
                scenario,
                sequences,
                "canonical_ctmle_sequences",
                scenario,
                size,
                lambda study, frame, scenario=scenario: study.fit_cleverly(frame, scenario, 1),
            )
        )
    cases.append(
        _seeded(
            "T02.binary",
            "default-simultaneous-bands",
            "default_fit",
            "default_bands.py:343",
            "default_bands",
            "default_fit",
            400,
        )
    )
    # default_band_properties.SOURCES refits each source study's subject fit with the default
    # band; these two configurations classify onto rows that cite the study for a red reading.
    for row, setting, where, n in (
        ("T30", "cde_z0", "default_band_properties.py:149", 2000),
        ("G08.in_sample", "categorical_ltmle", "default_band_properties.py:110", 400),
    ):
        cases.append(
            _observed(
                row,
                "default-simultaneous-bands",
                setting,
                where,
                "default_band_properties",
                lambda study, setting=setting, n=n: study.SOURCES[setting].draw(n, 0)[0],
                lambda study, frame, setting=setting: study.SOURCES[setting].fit(frame),
            )
        )
    return tuple(cases)


def _band_t_reference_cases() -> tuple[RowCase, ...]:
    """The cases of ``band-t-reference`` (Fix-2): each cell's fit, for each row it licenses.

    Each cell refits its source shape with the default band and reads the ``t`` band from the
    same estimates, so the cell's fit classifies as its source fit does.
    """
    from tests.studies.band_t_reference import CELLS

    return tuple(
        _observed(
            row,
            "band-t-reference",
            cell.label,
            "band_t_reference_properties.py:221",
            "band_t_reference_properties",
            lambda study, cell=cell: study.shape(cell.source).draw(min(cell.n, 2_000), 0)[0],
            lambda study, frame, cell=cell: study.shape(cell.source).fit(frame),
        )
        for cell in CELLS
        for row in cell.rows
    )


def _vector_cases() -> tuple[RowCase, ...]:
    """The ``vector-mtp`` cases: a primary scenario fit, or a calibration cell's fit (X31)."""
    slug = "vector-mtp"
    primary = "canonical_vector_mtp.py:639"
    calibration = "vector_mtp_properties.py:317"
    cases: list[RowCase] = []
    for row, scenario in (
        ("T33.density", "point_vector_mixed"),
        ("T34", "point_vector_categorical"),
        ("G35.density", "longitudinal_vector_mixed"),
        ("G36.classifier", "longitudinal_vector_ordered_classifier"),
    ):
        cases.append(
            _seeded(
                row,
                slug,
                scenario,
                primary,
                "canonical_vector_mtp",
                scenario,
                400,
                lambda study, frame, scenario=scenario: study.fit(frame, scenario),
            )
        )
    for row, label, scenario in (
        ("T33.classifier", "point_vector_classifier", "point_vector_mixed"),
        ("G35.classifier", "longitudinal_vector_classifier", "longitudinal_vector_mixed"),
        (
            "G36.density",
            "longitudinal_vector_ordered_density",
            "longitudinal_vector_ordered_classifier",
        ),
    ):
        cases.append(
            _observed(
                row,
                slug,
                f"{label}__correctly_specified",
                calibration,
                "vector_mtp_properties",
                lambda module, scenario=scenario: module.study.draw_from_seed(scenario, 400, 0)[0],
                lambda module, frame, label=label: module.calibration_fit(label, frame),
            )
        )
    return tuple(cases)


def _categorical_incremental_cases() -> tuple[RowCase, ...]:
    """The cases of ``categorical-incremental`` (X43).

    Each runs the study's own fit on a small draw of its stream up to the classifier.
    """
    runner, slug = "canonical_categorical_incremental", "categorical-incremental"
    properties = "categorical_incremental_properties"

    def primary(row: str, scenario: str, line: int) -> RowCase:
        return _seeded(
            row,
            slug,
            scenario,
            f"{runner}.py:{line}",
            runner,
            scenario,
            400,
            lambda study, frame, scenario=scenario: study.fit(frame, scenario),
        )

    def point_draw(module: Any) -> Any:
        return module._draw_fit_set(("interval_calibration", "law_p", "calibration", 0, 400, 1))

    def long_draw(stream: str) -> Callable[[Any], Any]:
        return lambda module: module._draw_fit_set(
            ("interval_calibration", stream, "calibration", 0, 2000, 1)
        )

    return (
        primary("T35.in_sample", "point_in_sample", 235),
        primary("T35.cross_fitted", "point_crossfit", 235),
        _observed(
            "T35.known",
            slug,
            "point_known_t_a",
            f"{properties}.py:468",
            properties,
            point_draw,
            lambda m, f: m.common.fit_point(f.drop(columns="V"), cross_fit=True, known=True),
        ),
        _observed(
            "T35.strata",
            slug,
            "point_stratified_t_a_v1",
            f"{properties}.py:469",
            properties,
            point_draw,
            lambda m, f: m.common.fit_point(f, cross_fit=True, strata=True),
        ),
        _observed(
            "G43.cross_fitted",
            slug,
            "longitudinal_dropout_contrast_t_a",
            f"{properties}.py:497",
            properties,
            long_draw("law_l"),
            lambda m, f: m.common.fit_longitudinal(f, m.long_law.LAW_L, n_folds=m.common.N_FOLDS),
        ),
        _observed(
            "G43.complete",
            slug,
            "longitudinal_contrast_t_a",
            f"{properties}.py:517",
            properties,
            long_draw("law_l0"),
            lambda m, f: m.common.fit_longitudinal(f, m.long_law.LAW_L0, n_folds=m.common.N_FOLDS),
        ),
    )


def _learned_rule_composition_cases() -> tuple[RowCase, ...]:
    """The cases of ``learned-rule-compositions`` (X11 PR A).

    Each runs the study's own fit on a draw of its scenario at the declared size, up to the
    classifier, with the study's outcome learner.
    """
    module, slug = "_learned_rule_compositions_law", "learned-rule-compositions"

    def case(row: str, cell: str, scenario: str, n: int) -> RowCase:
        return _observed(
            row,
            slug,
            cell,
            f"{module}.py:148",
            module,
            lambda study: study.draw(scenario, n, 0),
            lambda study, frame: study.fit(frame, scenario, study.base.outcome_learner(), 0),
        )

    return (
        case("T37.fold_targeted", "fold_targeted", "fold_targeted", 2_000),
        case("T37.weighted", "weighted", "weighted", 2_000),
        case("T37.clustered", "clustered", "clustered", 2_000),
        case("T37.few_cluster", "clustered_few__declared", "clustered_few", 1_020),
    )


def _learned_rule_split_mean_cases() -> tuple[RowCase, ...]:
    """The cases of ``learned-rule-split-mean`` (X11 PR B).

    Each runs the study's own five-split fit on a draw of its scenario at the declared size, up to
    the classifier, with the study's outcome learner.
    """
    module, slug = "learned_rule_split_mean", "learned-rule-split-mean"

    def case(scenario: str) -> RowCase:
        return _observed(
            "T38.split_mean",
            slug,
            scenario,
            "_learned_rule_split_mean_law.py:85",
            module,
            lambda study: study.draw_from_seed(scenario, 2_000, 0)[0],
            lambda study, frame: study.law.fit(frame, study.base.outcome_learner(), 0),
        )

    return (case("non_exceptional"), case("misspecified_limit"))


def _learned_rule_learners_cases() -> tuple[RowCase, ...]:
    """The cases of ``learned-rule-learners`` (X11 PR C).

    Each runs the study's own declared fit of one rule learner on a draw of its scenario at the
    primary size, up to the classifier, with the study's outcome learner.
    """
    module, slug = "learned_rule_learners", "learned-rule-learners"

    def case(loss: str) -> RowCase:
        return _observed(
            f"T39.{loss}",
            slug,
            loss,
            "_learned_rule_law.py:285",
            module,
            lambda study: study.draw_from_seed(loss, 2_000, 0)[0],
            lambda study, frame: study.base.fit(
                frame, study.base.outcome_learner(), 0, rule=study.law.rule(loss)
            ),
        )

    return (case("blip"), case("weighted_classification"))


def _learned_rule_ep_cases() -> tuple[RowCase, ...]:
    """The cases of ``learned-rule-ep`` (P1 part (c)): ``T51`` and ``T51.optimal``.

    ``T51`` runs the study's own declared fit of the EP rule on a draw of each law at the
    primary size, and ``T51.optimal`` the study's optimal-value fit with ``g0`` supplied on a
    draw of ``non_exceptional``, each up to the classifier.
    """

    def case(scenario: str) -> RowCase:
        return _observed(
            "T51",
            "learned-rule-ep",
            scenario,
            "_learned_rule_law.py:358",
            "learned_rule_ep",
            lambda study: study.draw_from_seed(scenario, 2_000, 0)[0],
            lambda study, frame: study.base.fit(
                frame, study.base.outcome_learner(), 0, rule=study.law.rule()
            ),
        )

    optimal = _observed(
        "T51.optimal",
        "learned-rule-ep",
        "optimal_known_g__declared",
        "_learned_rule_ep_law.py:192",
        "_learned_rule_ep_law",
        lambda study: study.base.draw("non_exceptional", 2_000, 0),
        lambda study, frame: study.optimal_measured(frame, 0),
    )
    return (case("non_exceptional"), case("misspecified_limit"), optimal)


def _point_shift_learned_density_cases() -> tuple[RowCase, ...]:
    """The case of ``point-shift-learned-density`` (X121 b2): ``T-point-shift-learned-density``.

    The study's cross-fitted learned-density fit on a draw at the primary size, up to the
    classifier. One fit holds the three contrasts the row's cells name.
    """
    return (
        _observed(
            "T-point-shift-learned-density",
            "point-shift-learned-density",
            "crossfit_learned_capped",
            "_point_shift_learned_density_law.py:185",
            "_point_shift_learned_density_law",
            lambda law: law.draw(law.N, 0),
            lambda law, frame: law.fit("crossfit_learned", frame, 0),
        ),
    )


def _point_mtp_tuning_cases() -> tuple[RowCase, ...]:
    """The cases of ``point-mtp-tuning`` (X75 S2): one fit of each setting, up to the classifier.

    The strata and fitted cells draw at their declared sizes (the fitted row pins the bins that
    2,000 rows give); the others at 400.
    """
    cases = []
    for row, cell, label, n in (
        ("T-point-mtp-tuning", "base", "population_quantile_tau2", 400),
        ("T-point-mtp-tuning.strata", "strata", "population_quantile_stratum0_tau2", 6000),
        ("T-point-mtp-tuning.missing", "missing", "population_quantile_missing_tau2", 400),
        (
            "T-point-mtp-tuning.intermediate",
            "intermediate",
            "population_quantile_level0_tau2",
            400,
        ),
        ("T-point-mtp-tuning.atoms", "atoms", "population_quantile_atoms_tau2", 400),
        ("T-point-mtp-tuning.fitted", "fitted", "fold_average_fitted_tau2", 2000),
    ):
        cases.append(
            _observed(
                row,
                "point-mtp-tuning",
                f"interval_calibration/{label}__correctly_specified",
                "canonical_point_mtp_tuning.py:273",
                "canonical_point_mtp_tuning",
                lambda study, cell=cell, n=n: study.sample(cell, n, 0),
                lambda study, frame, cell=cell: study.fit(cell, frame),
            )
        )
    return tuple(cases)


def _learned_rule_ep_declared_cases() -> tuple[RowCase, ...]:
    """The cases of ``learned-rule-ep-declared`` (P1 PR 1): ``T51`` and ``T51.optimal``.

    ``T51`` runs the study's own fit of each declared curve (``S``, the declared sieve, and
    ``L``, the declared final learner) on a draw of each law at the primary size, and
    ``T51.optimal`` its optimal-value fit with the declared sieve and ``g0`` supplied, each up
    to the classifier. The optimal-value fit with the declared learner states no verdict, so it
    has no case.
    """
    module, slug = "learned_rule_ep_declared", "learned-rule-ep-declared"

    def case(cell: str) -> RowCase:
        return _observed(
            "T51",
            slug,
            cell,
            "learned_rule_ep_declared.py:419",
            module,
            lambda study: study.draw_from_seed(cell, 2_000, 0)[0],
            lambda study, frame: study.measured(frame, *study.scenario_of(cell), 0),
        )

    optimal = _observed(
        "T51.optimal",
        slug,
        "optimal__S",
        "learned_rule_ep_declared.py:419",
        module,
        lambda study: study.base.draw("non_exceptional", 2_000, 0),
        lambda study, frame: study.measured(frame, "S", "non_exceptional", 0, optimal=True),
    )
    return (
        *(case(cell) for cell in ("S_nonexc_2k", "S_misspec_2k", "L_nonexc_2k", "L_misspec_2k")),
        optimal,
    )


def _fold_evaluated_strata_cases() -> tuple[RowCase, ...]:
    """The cases of ``fold-evaluated-strata`` (X11 PR E1, X28).

    Each runs the study's own declared fit of one setting on a draw of that setting at the
    primary size, up to the classifier.
    """
    module, slug = "fold_evaluated_strata", "fold-evaluated-strata"
    rows = {
        "unweighted": "T40.continuous",
        "weighted": "T40.continuous_weighted",
        "binary_unweighted": "T40.binary",
        "binary_weighted": "T40.binary_weighted",
    }

    def case(scenario: str) -> RowCase:
        return _observed(
            rows[scenario],
            slug,
            scenario,
            "_fold_evaluated_strata_law.py:451",
            module,
            lambda study: study.draw_from_seed(scenario, 1_000, 0)[0],
            lambda study, frame: study.law.fit(frame, scenario, 0),
        )

    return tuple(case(scenario) for scenario in rows)


def _learned_rule_strata_cases() -> tuple[RowCase, ...]:
    """The cases of ``learned-rule-strata`` (X11 PR E2, X11 (m)).

    Each runs the study's own declared fit of one setting on a draw of that setting at the
    primary size, up to the classifier.
    """
    module, slug = "learned_rule_strata", "learned-rule-strata"
    rows = {
        "unweighted": "T41.continuous",
        "weighted": "T41.continuous_weighted",
        "binary_steep": "T41.binary",
        "binary_steep_weighted": "T41.binary_weighted",
    }

    def case(scenario: str) -> RowCase:
        return _observed(
            rows[scenario],
            slug,
            scenario,
            "_learned_rule_strata_law.py:356",
            module,
            lambda study: study.draw_from_seed(scenario, 1_000, 0)[0],
            lambda study, frame: study.law.fit(frame, scenario, 0),
        )

    return tuple(case(scenario) for scenario in rows)


def _learned_rule_stacked_cases() -> tuple[RowCase, ...]:
    """The cases of ``learned-rule-stacked`` (X11 PR F1, X11 (e)).

    Each runs the study's own stacked fit on a draw of its setting at the primary size, up to
    the classifier. ``T42.clustered_equal_sizes`` runs the same clustered fit on the
    ``learned-rule-compositions`` cluster draw, 200 clusters of 10 rows, because the study's own
    cluster law draws unequal sizes.
    """
    module, slug = "_learned_rule_stacked_law", "learned-rule-stacked"

    def case(row: str, scenario: str, draw: Callable[[Any], Any]) -> RowCase:
        return _observed(
            row,
            slug,
            scenario,
            f"{module}.py:233",
            module,
            draw,
            lambda study, frame: study.fit(frame, scenario, study.base.outcome_learner(), 0),
        )

    def own(scenario: str) -> Callable[[Any], Any]:
        return lambda study: study.draw(scenario, 2_000, 0)

    return (
        case("T42.rows", "rows", own("rows")),
        case("T42.weighted", "weighted", own("weighted")),
        case("T42.clustered", "clustered", own("clustered")),
        case(
            "T42.clustered_equal_sizes",
            "clustered",
            lambda study: study.compositions.draw("clustered", 2_000, 0),
        ),
    )


def _learned_rule_in_sample_cases() -> tuple[RowCase, ...]:
    """The cases of ``learned-rule-in-sample`` (X11 PR F2, X11 (a)).

    Each runs the study's own in-sample fit with its declared parametric outcome learner on a
    draw of its law at the primary size, up to the classifier.
    """
    module, slug = "learned_rule_in_sample", "learned-rule-in-sample"

    def case(scenario: str) -> RowCase:
        return _observed(
            "T43",
            slug,
            scenario,
            "_learned_rule_in_sample_law.py:258",
            module,
            lambda study: study.draw_from_seed(scenario, 2_000, 0)[0],
            lambda study, frame: study.law.fit(frame, study.law.InteractionLogistic(), 0),
        )

    return (case("non_exceptional"), case("misspecified_limit"))


def _learned_rule_contrast_cases() -> tuple[RowCase, ...]:
    """The cases of ``learned-rule-contrast`` (X11 PR G, X11 (c)).

    Each runs the study's own fit beside ``Static(1)`` and ``Static(0)`` under one report on a
    draw of its law at the primary size, up to the classifier.
    """
    module, slug = "_learned_rule_contrast_law", "learned-rule-contrast"

    def case(report: str, scenario: str) -> RowCase:
        return _observed(
            f"T44.{report}",
            slug,
            scenario,
            f"{module}.py:98",
            module,
            lambda study: study.base.draw(scenario, 2_000, 0),
            lambda study, frame: study.fit(
                frame,
                study.base.outcome_learner(),
                0,
                study.ARMS,
                cv_evaluation=study.REPORTS[report],
            ),
        )

    return (
        case("fold_evaluated", "non_exceptional"),
        case("stacked", "misspecified_limit"),
    )


def _learned_rule_contrast_comparators_cases() -> tuple[RowCase, ...]:
    """The cases of ``learned-rule-contrast-comparators`` (X123 (d)): ``T58``.

    Each runs the study's own fit, beside ``Static(0)``, two known stochastic regimes and the
    natural course (``combined``) or beside the natural course alone (``natural_course``), under
    one report on a draw of its law at the primary size, up to the classifier. The stochastic
    case drops the natural course from the combined fit's comparators.
    """
    module, slug = "_learned_rule_contrast_comparators_law", "learned-rule-contrast-comparators"

    def case(setting: str, report: str, scenario: str) -> RowCase:
        def fit(study: Any, frame: Any) -> Any:
            if setting != "stochastic":
                return study.fit_one(
                    frame,
                    study.base.outcome_learner(),
                    0,
                    setting,
                    cv_evaluation=study.REPORTS[report],
                )
            estimator = study.TMLE(
                learned_rule=study.LearnedRule(),
                interventions=study.regimes("combined")[:-1],
                n_folds=study.base.N_FOLDS,
                cv_evaluation=study.REPORTS[report],
                targeting_scheme="pooled",
                g_bounds="auto",
                outcome_learner=study.base.outcome_learner(),
                treatment_learner=study.base.treatment_learner(),
                random_state=0,
            )
            return estimator.fit(
                frame, outcome="Y", treatment="A", covariates=list(study.base.COVARIATES)
            ).single()

        return _observed(
            f"T58.{setting}.{report}",
            slug,
            scenario,
            f"{module}.py:165",
            module,
            lambda study: study.base.draw(scenario, 2_000, 0),
            fit,
        )

    return (
        case("combined", "fold_evaluated", "non_exceptional"),
        case("combined", "stacked", "misspecified_limit"),
        case("stochastic", "fold_evaluated", "misspecified_limit"),
        case("stochastic", "stacked", "non_exceptional"),
        case("natural_course", "fold_evaluated", "non_exceptional"),
        case("natural_course", "stacked", "misspecified_limit"),
    )


def _learned_rule_optimal_value_cases() -> tuple[RowCase, ...]:
    """The cases of ``learned-rule-optimal-value`` (X11 PR I, X11 (f)).

    Each runs the study's own fit of the value of the optimal rule with the known treatment
    mechanism on a draw of one gated law at its declared size, up to the classifier.
    """
    module, slug = "_learned_rule_optimal_law", "learned-rule-optimal-value"

    def case(scenario: str, n: int) -> RowCase:
        return _observed(
            "T46",
            slug,
            scenario,
            f"{module}.py:349",
            module,
            lambda study: study.draw(scenario, n, 0),
            lambda study, frame: study.fit(frame, study.LEARNERS[scenario](), 0, known_g=True),
        )

    return (case("non_exceptional", 2_000), case("wrong_limit", 2_500))


def _learned_rule_intermediate_cases() -> tuple[RowCase, ...]:
    """The cases of ``learned-rule-intermediate`` (X11 PR J, X11 (j)).

    Each runs the study's own fold-evaluated fit with the intermediate held at each level on a
    draw of its law at the declared size, up to the classifier: the learned rule (T47) and the
    known rule ``1{W1 > 0}`` through the same controlled-direct-effect path (T48).
    """
    module, slug = "_learned_rule_intermediate_law", "learned-rule-intermediate"

    def case(row: str, cell: str, known: bool) -> RowCase:
        return _observed(
            row,
            slug,
            cell,
            f"{module}.py:221",
            module,
            lambda study: study.draw(2_000, 0),
            lambda study, frame: study.fit(frame, study.declared_learner(), 0, known=known),
        )

    return (case("T47", "learned_z0", False), case("T48", "known_z0", True))


def _learned_rule_optimal_compositions_cases() -> tuple[RowCase, ...]:
    """The cases of ``learned-rule-optimal-compositions`` (X11 (f3)): ``T57``.

    Each runs the study's own fit of one setting with the known treatment mechanism on a draw of
    its law at the primary size, up to the classifier.
    """
    module, slug = "_learned_rule_optimal_compositions_law", "learned-rule-optimal-compositions"

    def case(setting: str) -> RowCase:
        return _observed(
            f"T57.{setting}",
            slug,
            setting,
            f"{module}.py:512",
            module,
            lambda study: study.draw(setting, 2_000, 0),
            lambda study, frame: study.fit(frame, setting, 0),
        )

    return tuple(
        case(setting)
        for setting in ("weighted", "strata", "known_regimes", "in_sample", "intermediate")
    )


def _learned_regimen_cases() -> tuple[RowCase, ...]:
    """The cases of ``learned-regimen-ltmle`` (X11 PR K, X11 (b)) and its three-node study.

    It runs the study's own declared fit, ``LTMLE(LearnedRegimen(), n_folds=10)`` with the
    declared learners, on a draw of its law at the declared size, up to the classifier (G47).
    """
    module = "_learned_regimen_law"
    return (
        _observed(
            "G47",
            "learned-regimen-ltmle",
            "two_node",
            f"{module}.py:345",
            module,
            lambda study: study.draw(2_000, 0),
            lambda study, frame: study.fit(frame, "declared", 0),
        ),
        _observed(
            "G47.three_node",
            "learned-regimen-ltmle-three-node",
            "three_node",
            "_learned_regimen_k3_law.py:532",
            "_learned_regimen_k3_law",
            lambda study: study.draw(3_200, 0),
            lambda study, frame: study.fit(frame, "declared", 0),
        ),
        _observed(
            "G47.three_node",
            "learned-regimen-ltmle-three-node-adaptive",
            "adaptive_three_node",
            "_learned_regimen_k3_law.py:532",
            "_learned_regimen_k3_law",
            lambda study: study.draw(3_200, 0),
            lambda study, frame: study.fit(frame, "adaptive", 0),
        ),
    )


def _eliminated_cases() -> tuple[RowCase, ...]:
    """The cases of ``eliminated-competing-events`` (X91 part A): ``G48``.

    Each runs the study's own fit of one scenario, on a draw of its law, up to the classifier.
    """
    module, slug = "eliminated_competing_events", "eliminated-competing-events"

    def case(row: str, scenario: str, held: bool) -> RowCase:
        return _observed(
            row,
            slug,
            scenario,
            f"{module}.py:203",
            module,
            lambda study: (study.law.hb_sample if held else study.law.tv_sample)(4_000, 0),
            lambda study, frame: study.fit(frame, scenario),
        )

    return (
        case("G48.in_sample", "ltmle_time_varying", False),
        case("G48.cross_fitted", "ltmle_time_varying_crossfit", False),
        case("G48.hazard", "hazard_held_baseline", True),
    )


def _separable_cases() -> tuple[RowCase, ...]:
    """The cases of ``separable-effects`` (X91 part D): ``G49``.

    Each runs the study's own fit of one scenario, on a draw of its law, up to the classifier.
    """
    module, slug = "separable_effects", "separable-effects"

    def case(row: str, scenario: str) -> RowCase:
        return _observed(
            row,
            slug,
            scenario,
            f"{module}.py:170",
            module,
            lambda study: study.law.sample(4_000, 0),
            lambda study, frame: study.fit(frame, scenario),
        )

    return (case("G49.in_sample", "in_sample"), case("G49.cross_fitted", "cross_fitted"))


def _survival_ctmle_cases() -> tuple[RowCase, ...]:
    """The cases of ``survival-ctmle`` (X91 part B): ``G50``.

    Each runs the study's own fit of one scenario, on a draw of its law, up to the classifier.
    """
    module, slug = "survival_ctmle", "survival-ctmle"

    def case(row: str, scenario: str) -> RowCase:
        return _observed(
            row,
            slug,
            scenario,
            f"{module}.py:427",
            module,
            lambda study: study.draw_from_seed(scenario, 1_000, 0)[0],
            lambda study, frame: study.fit(frame, scenario, study.CTMLE_ARM),
        )

    return (
        case("G50.in_sample", "or15_qcorrect"),
        case("G50.cross_fitted", "or10_qcorrect_crossfit"),
    )


def _survival_dr_tmle_cases() -> tuple[RowCase, ...]:
    """The cases of ``survival-dr-tmle`` (X91 part F): ``G51``.

    Each runs the study's own fit of one scenario, on a draw of its law, up to the classifier.
    """
    module, slug = "survival_dr_tmle", "survival-dr-tmle"

    def case(row: str, scenario: str) -> RowCase:
        return _observed(
            row,
            slug,
            scenario,
            f"{module}.py:226",
            module,
            lambda study: study.law.sample(1_000, 0, trial=scenario.startswith("known")),
            lambda study, frame: study.fit(frame, scenario),
        )

    return (case("G51.estimated", "both_1k"), case("G51.declared", "known_1k"))


def _hazard_msm_cases() -> tuple[RowCase, ...]:
    """The cases of ``hazard-msm`` (X70 part (d)): ``G60``.

    Each runs the study's own fit of one scenario, on a draw of its law, up to the classifier.
    """
    module, slug = "canonical_hazard_msm", "hazard-msm"

    def case(scenario: str) -> RowCase:
        return _observed(
            f"G60.{scenario}",
            slug,
            scenario,
            f"{module}.py:245",
            module,
            lambda study: study.SCENARIOS[scenario].draw(1_000, 0),
            lambda study, frame: study.fit(scenario, frame),
        )

    return (case("survival"), case("competing"))


def _hazard_mtp_cases() -> tuple[RowCase, ...]:
    """The cases of ``hazard-mtp`` (X70 part (c)): ``G61``.

    Each runs the study's own fit of one fit label, on a draw of its law, up to the classifier.
    """
    module, slug = "canonical_hazard_mtp", "hazard-mtp"

    def case(row: str, label: str) -> RowCase:
        return _observed(
            f"G61.{row}",
            slug,
            label,
            f"{module}.py:428",
            module,
            lambda study: study.law_of(label).draw(1_000, 0),
            lambda study, frame: study.fit(label, frame),
        )

    return (
        case("levels", "levels"),
        case("density", "gaussian_density"),
        case("classifier", "gaussian_classifier"),
        case("cross_fitted", "gaussian_crossfit"),
        case("vector", "vector"),
    )


def _known_sample_weights_cases() -> tuple[RowCase, ...]:
    """The cases of ``known-mechanism-sample-weights`` (Fix-16): ``T56`` and ``G64``.

    Each runs the study's own fit of the gated setting on a draw of its law.
    """
    module, slug = "known_sample_weights_law", "known-mechanism-sample-weights"
    return (
        _observed(
            "T56",
            slug,
            "sample_correct",
            f"{module}.py:459",
            module,
            lambda law: law.draw(400, 0),
            lambda law, frame: law.fit(frame, "sample_correct"),
        ),
        _observed(
            "G64",
            slug,
            "ltmle_sample",
            f"{module}.py:789",
            module,
            lambda law: law.draw_longitudinal(400, 0),
            lambda law, frame: law.fit_longitudinal(frame, "ltmle_sample"),
        ),
    )


def _replicate_weight_cases() -> tuple[RowCase, ...]:
    """The cases of ``replicate-weight-tmle`` (X2 S1): one per ``T59`` row.

    Each runs the study's own estimator (:func:`tests.studies.replicate_weight_tmle.estimator`) of the
    row's first cell, on a draw of that cell's layout, with the arm-mean and ATE estimands the
    property family reads.
    """
    module, slug = "replicate_weight_tmle", "replicate-weight-tmle"
    rows = importlib.import_module("cleverly._support_families._sampling")
    source = (pathlib.Path(__file__).parent / f"{module}.py").read_text(encoding="utf-8")
    line = next(
        i for i, text in enumerate(source.splitlines(), 1) if text.startswith("def estimator(")
    )
    where = f"{module}.py:{line}"

    def fit(cell: str, kind: str, refit: bool) -> Callable[[Any, Any], Any]:
        def run(study: Any, frame: Any) -> Any:
            declared = study.CELLS[cell]
            built = study.build_designs(declared, frame, 1)
            estimator = study.estimator(declared.config, 0, refit=refit)
            estimator.estimands = ("ey0", "ey1", "ate")
            return estimator.fit(study.causal_data(built, kind))

        return run

    def case(row: str, cell: str, kind: str, refit: bool) -> RowCase:
        return _observed(
            row,
            slug,
            cell,
            where,
            module,
            lambda study: study.draw(study.CELLS[cell], 0),
            fit(cell, kind, refit),
        )

    cases = [
        case(f"T59.{route}_{splitting}_{kind.lower()}", cells[0], kind, route == "refit")
        for (route, splitting, kind), cells in rows._REPLICATE_CELLS.items()
    ]
    return tuple(cases)


def _replicate_weight_long_cases() -> tuple[RowCase, ...]:
    """The cases of ``replicate-weight-ltmle`` (X2 S2): one per ``G67`` row.

    Each runs the study's own fit (:func:`tests.studies.replicate_weight_ltmle._fit`) on a draw
    of the L31 layout, read through the row's replicate type and route.
    """
    module, slug = "replicate_weight_ltmle", "replicate-weight-ltmle"

    def fit(kind: str, refit: bool) -> Callable[[Any, Any], Any]:
        def run(study: Any, frame: Any) -> Any:
            built = study.build_designs(frame)
            return study._fit(study.longitudinal_data(built, kind), 0, refit=refit)

        return run

    def case(route: str, kind: str) -> RowCase:
        return _observed(
            f"G67.{route}_in_sample_{kind.lower()}",
            slug,
            "L31",
            f"{module}.py:532",
            module,
            lambda study: study.draw(study.CELLS["L31"], study.draw_seed("L31", 0)),
            fit(kind, route == "refit"),
        )

    return tuple(case(route, kind) for route in ("linearized", "refit") for kind in ("BRR", "JKn"))


def _hazard_multinode_cases() -> tuple[RowCase, ...]:
    """The cases of ``hazard-multinode`` (X70 part (a)): ``G62``.

    Each runs the study's own fit of one fit label, on a draw of its law, up to the classifier.
    """
    module, slug = "canonical_hazard_multinode", "hazard-multinode"

    def case(row: str, label: str) -> RowCase:
        return _observed(
            f"G62.{row}",
            slug,
            label,
            f"{module}.py:508",
            module,
            lambda study: study.law_of(label).draw(1_000, 0),
            lambda study, frame: study.fit(label, frame),
        )

    return (
        case("three_node", "base"),
        case("four_node", "four"),
        case("msm", "msm"),
    )


def _hazard_time_varying_cases() -> tuple[RowCase, ...]:
    """The cases of ``hazard-time-varying`` (X70 part (b1)): ``G63.held``.

    Each runs the study's own fit of one fit label, on a draw of its law, up to the classifier.
    """
    module, slug = "canonical_hazard_time_varying", "hazard-time-varying"

    def case(row: str, label: str) -> RowCase:
        return _observed(
            f"G63.held.{row}",
            slug,
            label,
            f"{module}.py:539",
            module,
            lambda study: study.law_of(label).draw(1_000, 0),
            lambda study, frame: study.fit(label, frame),
        )

    return (
        case("in_sample", "one_cause"),
        case("competing", "competing"),
        case("mtp", "three_arm"),
        case("cross_fitted", "crossfit"),
    )


def _hazard_time_varying_multinode_cases() -> tuple[RowCase, ...]:
    """The cases of ``hazard-time-varying-multinode`` (X70 part (b2)): ``G63.multinode``.

    Each runs the study's own fit of one fit label, on a draw of its law, up to the classifier.
    """
    module, slug = "canonical_hazard_time_varying_multinode", "hazard-time-varying-multinode"

    def case(row: str, label: str) -> RowCase:
        return _observed(
            f"G63.multinode.{row}",
            slug,
            label,
            f"{module}.py:424",
            module,
            lambda study: study.law.LAW.draw(1_000, 0),
            lambda study, frame: study.fit(label, frame),
        )

    return (
        case("in_sample", "multinode"),
        case("cross_fitted", "crossfit"),
    )


def _projection_cases() -> tuple[RowCase, ...]:
    """The cases of ``conditional-projection`` (P1 part (a)): ``T49`` and ``T50``.

    Each runs the study's own fit of one calibration group, on a draw of its law at the
    group's size, up to the classifier.
    """
    module, slug = "conditional_projection", "conditional-projection"

    def case(row: str, label: str) -> RowCase:
        return _observed(
            row,
            slug,
            label,
            f"{module}.py:876",
            module,
            lambda study: study.draw_from_seed(label, study.GROUP_BY_LABEL[label].n, 0)[0],
            lambda study, frame: study._fit(study.GROUP_BY_LABEL[label], frame, 0),
        )

    return (
        case("T49", "obs_4k"),
        case("T49.known", "trial_2k"),
        _observed(
            "T49.known",
            "projection-thin-cells",
            "rows_binary",
            "projection_thin_cells_law.py:287",
            "projection_thin_cells",
            lambda study: study.draw_from_seed("rows_binary", 2000, 0)[0],
            lambda study, frame: study.laws.fit(study.CELLS["rows_binary"].law, frame),
        ),
        case("T49.arms3", "multi_4k"),
        case("T49.weighted", "weighted_sl_2k"),
        case("T49.clustered", "clustered_4k"),
        case("T49.missing", "obs_missing_4k"),
        case("T50", "crr_4k"),
        case("T50.missing", "obs_missing_crr_4k"),
    )


def _projection_composition_cases() -> tuple[RowCase, ...]:
    """The cases of ``projection-compositions`` (P1 part (a)): the ``T49`` and ``T50`` variants.

    Each runs the study's own fit of one calibration group, on a draw of its law at the
    group's size, up to the classifier.
    """
    module, slug = "projection_compositions", "projection-compositions"

    def case(row: str, label: str) -> RowCase:
        return _observed(
            row,
            slug,
            label,
            f"{module}.py:684",
            module,
            lambda study: study.draw_from_seed(label, study.GROUP_BY_LABEL[label].n, 0)[0],
            lambda study, frame: study._fit(study.GROUP_BY_LABEL[label], frame, 0),
        )

    return (
        case("T49.in_sample", "insample_2k"),
        case("T49.in_sample.missing_treatment", "mtreat_4k"),
        case("T49.in_sample.missing_both", "mtreat_both_4k"),
        case("T49.strata", "strata_4k"),
        case("T49.repeats", "rep3_obs_4k"),
        case("T50.in_sample", "insample_crr_2k"),
        case("T50.in_sample.missing_treatment", "mtreat_crr_4k"),
        case("T50.strata", "strata_crr_4k"),
        case("T50.repeats", "rep3_crr_4k"),
    )


def _projection_evidence_cases() -> tuple[RowCase, ...]:
    """The cases of ``projection-evidence`` (P1 PR 2): the CDE and pooled ``T49``/``T50`` rows.

    Each runs the study's own fit of one calibration group, on a draw of its law at the
    group's size, up to the classifier: the engine fit of the CDE projection at both levels,
    or the identified projection with one pooled outcome regression.
    """
    module, slug = "projection_evidence", "projection-evidence"

    def case(row: str, label: str, where: str, fit: str) -> RowCase:
        return _observed(
            row,
            slug,
            label,
            f"{module}.py:{where}",
            module,
            lambda study: study.draw_from_seed(label, study.GROUP_BY_LABEL[label].n, 0)[0],
            lambda study, frame: getattr(study, fit)(study.GROUP_BY_LABEL[label], frame, 0),
        )

    return (
        case("T49.intermediate", "cde_4k", "568", "fit_cde"),
        case("T50.intermediate", "cde_crr_4k", "568", "fit_cde"),
        case("T49.pooled", "pooled_4k", "600", "fit_projection"),
        case("T50.pooled", "pooled_crr_4k", "600", "fit_projection"),
        case("T49", "band_obs_4k", "600", "fit_projection"),
        case("T50", "band_crr_4k", "600", "fit_projection"),
        case("T49.clustered", "band_clustered_4k", "600", "fit_projection"),
        case("T49.repeats", "band_rep3_4k", "600", "fit_projection"),
    )


def _projection_method_cases() -> tuple[RowCase, ...]:
    """The cases of ``projection-methods`` (P1 PR 3): the DR-TMLE and per-arm C-TMLE ``T49`` rows.

    Each runs the study's own in-sample fit of one group, on a draw of law P at the group's size,
    up to the classifier: the DR-TMLE projection with the declared mechanism, with the correct
    logistic mechanism, and the per-arm outcome-adaptive C-TMLE projection.
    """
    module, slug = "projection_methods", "projection-methods"

    def case(row: str, label: str) -> RowCase:
        return _observed(
            row,
            slug,
            label,
            f"{module}.py:529",
            module,
            lambda study: study.draw_from_seed(label, study.GROUP_BY_LABEL[label].n, 0)[0],
            lambda study, frame: study.fit(study.GROUP_BY_LABEL[label], frame, 0),
        )

    return (
        case("T49.drtmle.known", "dr_known_4k"),
        case("T49.drtmle", "dr_both_4k"),
        case("T49.ctmle_oat", "ctmle_points_4k"),
    )


def _continuous_dose_cases() -> tuple[RowCase, ...]:
    """The continuous-policy cases (X40): the three studies' primary fits and calibration fits."""
    cases: list[RowCase] = []
    boundaries = "canonical_mtp_boundaries"
    for row, scenario in (
        ("G10.continuous", "boundaries_ltmle"),
        ("G24.mtp.in_sample", "boundaries_sdr"),
        ("G10.continuous_atoms", "atom_ltmle"),
        ("G24.mtp.in_sample_atoms", "atom_sdr"),
    ):
        cases.append(
            _seeded(
                row,
                "mtp-boundaries",
                scenario,
                f"{boundaries}.py:338",
                boundaries,
                scenario,
                400,
                lambda study, frame, scenario=scenario: study.fit_scenario(frame, scenario),
            )
        )
    pricing = "canonical_mtp_pricing"
    for row, scenario, tau, estimator in (
        ("G39.ltmle.tau2", "pricing_ltmle_tau2", 2, "ltmle"),
        ("G39.sdr.tau2", "pricing_sdr_tau2", 2, "sdr"),
        ("G39.ltmle.tau3", "pricing_ltmle_tau3", 3, "ltmle"),
        ("G39.sdr.tau3", "pricing_sdr_tau3", 3, "sdr"),
        ("G39.ltmle.tau5", "pricing_ltmle_tau5", 5, "ltmle"),
        ("G39.sdr.tau5", "pricing_sdr_tau5", 5, "sdr"),
    ):
        cases.append(
            _seeded(
                row,
                "mtp-pricing",
                scenario,
                f"{pricing}.py:245",
                pricing,
                scenario,
                400,
                lambda study, frame, tau=tau, estimator=estimator: study.fit(
                    frame, tau, estimator=estimator
                ),
            )
        )
    properties = "mtp_pricing_properties"
    for row, label in (
        ("G40.tau2", "up_learned_density_tau2"),
        ("G40.tau3", "up_learned_density_tau3"),
        ("G40.tau5", "up_learned_density_tau5"),
        ("G39.ltmle.tau3_cross_fitted", "crossfit_ltmle_learned_classifier_tau3"),
        ("G39.sdr.tau3_cross_fitted", "crossfit_sdr_learned_classifier_tau3"),
        ("G39.ltmle.tau3_revenue", "revenue_learned_classifier_tau3"),
    ):
        cases.append(
            _observed(
                row,
                "mtp-pricing",
                f"{label}__correctly_specified",
                f"{properties}.py:402",
                properties,
                lambda module, label=label: _study("mtp_pricing_common").sample(
                    400, 0, module.CELLS[label][0]
                ),
                lambda module, frame, label=label: module.calibration_fit(label, frame),
            )
        )
    # X77: the cross-fitted classifier fits of ``mtp-pricing-censored``, with censoring.
    censored = "mtp_pricing_censored_properties"
    for row, label in (
        ("G39.ltmle.tau3_cross_fitted_censored", "censored_crossfit_ltmle_tau3"),
        ("G39.sdr.tau3_cross_fitted_censored", "censored_crossfit_sdr_tau3"),
    ):
        cases.append(
            _observed(
                row,
                "mtp-pricing-censored",
                f"{label}__correctly_specified",
                f"{censored}.py:217",
                censored,
                lambda module: _study("mtp_pricing_censored_common").sample(400, 0),
                lambda module, frame, label=label: module.calibration_fit(label, frame),
            )
        )
    # Fix-5: the option fits of ``mtp-policy-variance`` that license ``wald_policy``.  Its LTMLE
    # price fits pass the bound of ``lmtp``, which no row covers, so these cases fit the same
    # model at ``"auto"``, as ``outcome-floor-targeting`` does.
    for tau, slug, cell in (
        (5, "mtp-policy-variance", "pricing_ltmle_tau5__option"),
        (5, "outcome-floor-targeting", "outcome_floor/pricing_5__ey__auto"),
        (2, "mtp-policy-variance", "pricing_ltmle_tau2__option"),
        (2, "outcome-floor-targeting", "outcome_floor/pricing_2__ey__auto"),
    ):
        cases.append(
            _observed(
                f"G39.ltmle.tau{tau}",
                slug,
                cell,
                "canonical_mtp_policy_variance.py:304",
                "canonical_mtp_policy_variance",
                lambda module, tau=tau: _study("mtp_pricing_common").sample(400, 0, tau),
                lambda module, frame, tau=tau: module.pricing_fit(
                    frame,
                    tau,
                    _study("mtp_pricing_common").LABELS,
                    "ltmle",
                    variance=module.OPTION,
                    alpha="auto",
                ),
            )
        )
    policy = "mtp_policy_variance_properties"
    for row, family, label in (
        ("G39.sdr.tau5", "policy_variance", "pricing_sdr_tau5"),
        ("G39.sdr.tau2", "policy_variance", "pricing_sdr_tau2"),
        ("G10.continuous", "policy_calibration", "p4_ltmle"),
        ("G24.mtp.in_sample", "policy_calibration", "p4_sdr"),
    ):
        cases.append(
            _observed(
                row,
                "mtp-policy-variance",
                f"{label}__option",
                f"{policy}.py:429",
                policy,
                lambda module, family=family, label=label: module.draw_frame(family, label, 400, 0),
                lambda module, frame, family=family, label=label: module.config_of(
                    family, label
                ).fit(frame, module.OPTION),
            )
        )
    tuning = "canonical_mtp_tuning"
    for row, scenario, estimator in (
        ("G41.ltmle", "population_quantile_ltmle", "ltmle"),
        ("G41.sdr", "population_quantile_sdr", "sdr"),
    ):
        cases.append(
            _seeded(
                row,
                "mtp-tuning",
                scenario,
                f"{tuning}.py:230",
                tuning,
                scenario,
                400,
                lambda study, frame, estimator=estimator: study.fit(
                    frame, "dose_quantile", "population", estimator=estimator
                ),
            )
        )
    extensions = "canonical_mtp_tuning_extensions"
    for row, label in (
        ("G41.ltmle_atoms", "population_quantile_atoms"),
        ("G41.ltmle_cross_fitted_atoms", "fold_average_quantile_atoms"),
        ("G41.ltmle_cross_fitted_fitted", "fold_average_fitted"),
        ("G41.ltmle_cross_fitted_stopping", "fold_average_stopping"),
        ("G41.ltmle_repeated_classifier", "population_quantile_repeats"),
    ):
        cases.append(
            _observed(
                row,
                "mtp-tuning-extensions",
                f"interval_calibration/{label}__correctly_specified",
                f"{extensions}.py:500",
                extensions,
                # The cross-fitted density key reads the bin count, oracle_bins(n): the study's
                # 320 at 2,000.
                lambda study, label=label, n=2000 if "cross_fitted" in row else 400: study.sample(
                    label, n, 0
                ),
                lambda study, frame, label=label: study.fit(frame, label),
            )
        )
    tuning_properties = "mtp_tuning_properties"
    for row, label in (
        ("G41.ltmle_cross_fitted", "population_dose_quantile_crossfit_tau2"),
        ("G41.ltmle_cross_fitted_classifier", "population_dose_quantile_crossfit_classifier_tau2"),
    ):
        cases.append(
            _observed(
                row,
                "mtp-tuning",
                f"{label}__correctly_specified",
                f"{tuning_properties}.py:133",
                tuning_properties,
                # The density key reads the bin count, oracle_bins(n): the study's 320 at 2,000.
                lambda module, n=2000 if row == "G41.ltmle_cross_fitted" else 400: _study(
                    tuning
                ).draw_from_seed("population_quantile_ltmle", n, 0)[0],
                lambda module, frame, label=label: module.calibration_fit(label, frame),
            )
        )
    return tuple(cases)


def _adaptive_iptw_cases() -> tuple[RowCase, ...]:
    """The cases of ``adaptive-iptw`` (X21).

    Each runs the study's own fit of one scene on a small draw of its law up to the classifier.
    """
    module, slug = "canonical_adaptive_iptw", "adaptive-iptw"

    def case(row: str, scene: str, fit: str, line: int) -> RowCase:
        def draw(study: Any) -> Any:
            declared = study.SCENES[scene]
            # The key reads structure only, so a clustered law keeps its declared cluster count.
            size = declared.n if declared.law == "cl" else min(declared.n, 600)
            return study.draw_frame(declared.law, size, 0)

        def run(study: Any, frame: Any) -> Any:
            return study.FITS[fit](frame, study.SCENES[scene].n, 0)

        return _observed(row, slug, fit, f"{module}.py:{line}", module, draw, run)

    return (
        case("AI.known_arms.targeted", "pd_known", "pd_arms", 390),
        case("AI.known_arms.one_step", "pd_known", "pd_arms_one_step", 390),
        case("AI.known_regimes.targeted", "pd_known", "pd_regimes", 413),
        case("AI.known_regimes.one_step", "pd_known", "pd_regimes_one_step", 413),
        case("AI.known_weighted", "wt_known", "wt_known", 476),
        case("AI.known_clustered", "cl_known", "cl_known", 495),
        case("AI.known_stratified", "st_known", "st_known", 514),
        case("AI.points.cross_fit", "p_rate", "p_rate", 373),
        case("AI.points.in_sample", "p_insample", "p_insample", 373),
        case("AI.points_three_arm", "m_rate", "m_rate", 434),
        case("AI.points_missing_outcome.cross_fit", "c_l1", "c_l1", 454),
        case("AI.points_missing_outcome.cross_fit", "cn", "cn", 539),
        case("AI.points_missing_outcome.in_sample", "c_l1_insample", "c_l1_insample", 454),
        case("AI.points_composite_three_arm.cross_fit", "c_l3", "c_l3", 454),
        case("AI.points_composite_three_arm.in_sample", "c_l3_insample", "c_l3_insample", 454),
        case("AI.points_weighted", "wt_known", "wt_estimated", 476),
        case("AI.points_clustered", "cl_known", "cl_estimated", 495),
        case("AI.points_stratified", "st_known", "st_estimated", 514),
        case("AI.points_regime", "pd_rate", "pd_regimes_estimated", 413),
        case("AI.points_regime_missing.in_sample", "rm", "rm", 559),
        case("AI.points_missing_treatment.cross_fit", "ma_crossfit", "ma_crossfit", 575),
        case("AI.points_missing_treatment.in_sample", "ma_insample", "ma_arms", 575),
        case("AI.points_missing_treatment.in_sample", "ma_insample", "ma_regime", 575),
    )


def _adaptive_iptw_regime_missing_crossfit_cases() -> tuple[RowCase, ...]:
    """The cases of ``adaptive-iptw-regime-missing-crossfit`` (X81 (b)).

    Each runs the study's own cross-fitted fit of one scene on a small draw of its law up to
    the classifier: the saturated fit of law C ``l1`` with the rule and the tilt, and law MA
    with the rule.
    """
    module = "adaptive_iptw_regime_missing_crossfit"
    slug = "adaptive-iptw-regime-missing-crossfit"

    def case(row: str, scene: str, fit: str, line: int) -> RowCase:
        def draw(study: Any) -> Any:
            declared = study.SCENES[scene]
            return study.gate.draw_frame(declared.law, min(declared.n, 1_200), 0)

        def run(study: Any, frame: Any) -> Any:
            return study.FITS[fit](frame, study.SCENES[scene].n, 0)

        return _observed(row, slug, fit, f"{module}.py:{line}", module, draw, run)

    return (
        case("AI.points_regime_missing.cross_fit", "rm_crossfit", "rm_cf", 152),
        case(
            "AI.points_regime_missing_treatment.cross_fit",
            "ma_regime_crossfit",
            "ma_regime_cf",
            176,
        ),
    )


def _adaptive_iptw_repeats_cases() -> tuple[RowCase, ...]:
    """The cases of ``adaptive-iptw-repeats`` (X81 (a)).

    Each runs the study's own five-draw fit of one scene on a small draw of its law up to the
    classifier: the four known-mechanism fits of law PD and the estimated-mechanism fit of law P.
    """
    module, slug = "adaptive_iptw_repeats", "adaptive-iptw-repeats"

    def case(row: str, scene: str, fit: str, line: int) -> RowCase:
        def draw(study: Any) -> Any:
            declared = study.SCENES[scene]
            return study.gate.draw_frame(declared.law, min(declared.n, 600), 0)

        def run(study: Any, frame: Any) -> Any:
            return study.FITS[fit](frame, study.SCENES[scene].n, 0)

        return _observed(row, slug, fit, f"{module}.py:{line}", module, draw, run)

    return (
        case("AI.known_arms.targeted.repeated", "pd_repeats", "pd_repeats_arms", 213),
        case("AI.known_arms.one_step.repeated", "pd_repeats", "pd_repeats_arms_one_step", 213),
        case("AI.known_regimes.targeted.repeated", "pd_repeats", "pd_repeats_regimes", 213),
        case(
            "AI.known_regimes.one_step.repeated",
            "pd_repeats",
            "pd_repeats_regimes_one_step",
            213,
        ),
        case("AI.points.cross_fit.repeated", "p_correct_repeats", "p_correct_repeats", 240),
    )


#: The sample a long-horizon case draws. The key reads the structure of a fit, not a value, and
#: 16,000 units pass the fit's preflight for every plan of every scenario.  The studies drew more.
#: On 4,000, arm "high" has so few events that the few-events rule labels the fit.
LONG_HORIZON_CASE_N = 16_000

#: Each long-horizon row to the primary scenarios whose fits it covers, as (study, scenario).
#: ``tests/unit/test_long_horizon_support.py`` requires every scenario of the three studies in
#: exactly one row.
LONG_HORIZON_MEMBERS: dict[str, tuple[tuple[str, str], ...]] = {
    "G46.tmle.binary_k3": (("S1", "binary_k3"),),
    "G46.tmle.binary_k4": (("S1", "binary_k4"),),
    "G46.tmle.binary_k5": (("S1", "binary_k5"),),
    "G46.tmle.binary_k5_msm": (("S1", "binary_k5_msm"),),
    "G46.tmle.categorical_k3": (("S2", "categorical_k3"),),
    "G46.tmle.categorical_k4": tuple(
        ("S2", name) for name in ("categorical_k4", "categorical_k4_high", "categorical_k4_static")
    ),
    "G46.tmle.categorical_k5": tuple(
        ("S2", name)
        for name in (
            "categorical_k5",
            "categorical_k5_mix",
            "categorical_k5_static",
            "categorical_k5_switch",
            "categorical_k5_high",
        )
    ),
    "G46.tmle.categorical_k5_crossfit": (("S2", "categorical_k5_crossfit"),),
    "G46.sdr.sdr_binary_k3": (("S3", "sdr_binary_k3"),),
    "G46.sdr.sdr_binary_k4": (("S3", "sdr_binary_k4"),),
    "G46.sdr.sdr_binary_k5": (("S3", "sdr_binary_k5"),),
    "G46.sdr.sdr_categorical_k5": tuple(
        ("S3", name)
        for name in (
            "sdr_categorical_k5",
            "sdr_categorical_k5_mix",
            "sdr_categorical_k5_static",
            "sdr_categorical_k5_switch",
            "sdr_categorical_k5_high",
            "sdr_policy_k5",
            "sdr_policy_k5_mix",
            "sdr_policy_k5_taper",
        )
    ),
    "G46.sdr.sdr_categorical_k5_crossfit": (("S3", "sdr_categorical_k5_crossfit"),),
    "G46.sdr.sdr_categorical_k3": (),
    "G46.sdr.sdr_categorical_k4": (),
    "G46.tmle.categorical_k5_learned": (),
    "G46.sdr.sdr_categorical_k5_learned": (),
}

_LONG_HORIZON_SLUG = {
    "S1": "long-horizon-ltmle",
    "S2": "long-horizon-categorical-ltmle",
    "S3": "long-horizon-sdr",
}

#: The rows that no primary scenario covers, each with the property cell its case stands on.
_LONG_HORIZON_CELL_ROWS: tuple[tuple[str, str, str], ...] = (
    ("G46.tmle.categorical_k5_learned", "S2", "third_arm__k5__binary_complement"),
    (
        "G46.sdr.sdr_categorical_k3",
        "S3",
        "categorical_respond_vs_ref__k3__known_mechanism",
    ),
    (
        "G46.sdr.sdr_categorical_k4",
        "S3",
        "categorical_respond_vs_ref__k4__known_mechanism",
    ),
    ("G46.sdr.sdr_categorical_k4", "S3", "respond_vs_ref__k4__n_4000"),
    ("G46.sdr.sdr_categorical_k5_learned", "S3", "third_arm__k5__binary_complement"),
)

#: The rows whose study gates a band, with the study that fits it.
_LONG_HORIZON_BAND_ROWS = (("G46.tmle.binary_k5", "S1"), ("G46.tmle.categorical_k5", "S2"))


def _long_horizon_primary_case(row: str, study: str, name: str) -> RowCase:
    """The study's own primary fit of one scenario, run up to the classifier."""

    def build() -> Observed:
        from tests import discrete_law_longitudinal_horizon as law_
        from tests import long_horizon_design as design
        from tests.studies import long_horizon_primary as primary

        module = design.STUDIES[study]
        scenario = next(s for s in module.SCENARIOS if s.name == name)
        frame = law_.draw(scenario.K, scenario.m, LONG_HORIZON_CASE_N, 0, scenario.law)
        return capture(lambda: primary.fit(frame, scenario, module.ESTIMATOR))

    return RowCase(
        row, _LONG_HORIZON_SLUG[study], name, "tests/studies/long_horizon_primary.py:177", build
    )


def _long_horizon_band_case(row: str, study: str) -> RowCase:
    """The study's own band fit, with the simultaneous band on, up to the classifier."""

    def build() -> Observed:
        from tests import discrete_law_longitudinal_horizon as law_
        from tests import long_horizon_design as design
        from tests.studies import long_horizon_properties as properties

        config, plans, _ = design.band_config(study)
        boot = study in design.BOOT_BAND_STUDIES
        arm = properties.Arm(
            "k5", "positive", config, read="boot_band" if boot else "band", plans=plans
        )
        extra = {"n_bootstrap": design.B_GATE} if boot else {}
        drawn = law_.draw(config.K, config.m, LONG_HORIZON_CASE_N, 0, config.law)
        return capture(
            lambda: properties._call(arm, drawn, plans, simultaneous=True, reference=None, **extra)
        )

    return RowCase(
        row,
        _LONG_HORIZON_SLUG[study],
        "k5__simultaneous_band",
        "tests/studies/long_horizon_properties.py:603",
        build,
    )


def _long_horizon_cell_case(row: str, study: str, cell: str) -> RowCase:
    """The study's own property fit of one cell, run up to the classifier."""

    def build() -> Observed:
        from tests import discrete_law_longitudinal_horizon as law_
        from tests.studies import long_horizon_properties as properties

        arm = next(
            arm
            for fit_set in properties.fit_sets(study)
            for arm in fit_set.arms
            if arm.cell == cell and not arm.joint
        )
        config = arm.config
        drawn = law_.draw(config.K, config.m, LONG_HORIZON_CASE_N, 0, config.law)
        return capture(lambda: config.fit_sample(drawn))

    return RowCase(row, _LONG_HORIZON_SLUG[study], cell, "tests/long_horizon_design.py:787", build)


def _long_horizon_cases() -> tuple[RowCase, ...]:
    """The cases of the three long-horizon studies (X39): one for each member scenario."""
    cases = [
        _long_horizon_primary_case(row, study, name)
        for row, members in LONG_HORIZON_MEMBERS.items()
        for study, name in members
    ]
    cases += [_long_horizon_band_case(row, study) for row, study in _LONG_HORIZON_BAND_ROWS]
    cases += [_long_horizon_cell_case(*item) for item in _LONG_HORIZON_CELL_ROWS]
    return tuple(cases)


# The cases of the X76 option studies' rows, one function per part beside its row function in
# cleverly._support_rows, each registered from its committed run.
def _x76_stopping_point_cases() -> tuple[RowCase, ...]:
    """The cases of ``option-stopping-point`` (X76 part (a)): ``T52``.

    Each runs the study's own fit of one rule and walk on a draw of the ``L1`` law of its
    outcome.
    """
    module, slug = "_option_stopping_laws", "option-stopping-point"

    def case(rule: str, label: str, targeting: str, walk: str, outcome: str) -> RowCase:
        return _observed(
            f"T52.{rule}.{walk}.{outcome}",
            slug,
            f"interval_calibration/{outcome}_{label}_{walk}__widened",
            f"{module}.py:176",
            module,
            lambda laws: laws.draw_l1(outcome, 400, 0)[0],
            lambda laws, frame: laws.fit_point(outcome, frame, stopping=rule, targeting=targeting),
        )

    return tuple(
        case(rule, label, targeting, walk, outcome)
        for rule, label in (("scaled_var", "sv"), ("sample_size", "ss"))
        for targeting, walk in (("iterative", "newton"), ("one_step", "one_step"))
        for outcome in ("binary", "continuous")
    )


def _x76_by_arm_cases() -> tuple[RowCase, ...]:
    """The cases of ``option-outcome-by-arm`` (X76 part (b)): ``T53``.

    Each runs the study's own fit of one calibration setting on a draw of its law.
    """
    module, slug = "_option_by_arm_law", "option-outcome-by-arm"

    def case(row: str, setting: str) -> RowCase:
        return _observed(
            row,
            slug,
            setting,
            f"{module}.py:357",
            module,
            lambda law: law.draw(law.SETTINGS[setting].law, 400, 0),
            lambda law, frame: law.fit(frame, setting),
        )

    return (
        case("T53.in_sample.binary", "binary_in_sample"),
        case("T53.in_sample.continuous", "continuous_in_sample"),
        case("T53.stacked.binary", "binary_stacked"),
        case("T53.stacked.bounded", "bounded_stacked"),
    )


def _x239_composite_cases() -> tuple[RowCase, ...]:
    """The cases of ``composite-tmle-targets`` (X239): three ``D10`` rows.

    Each runs the study's own fit of one setting on a draw of its law.
    """
    module = "_composite_targets_law"

    def case(row: str, scenario: str, setting: str, cell: str) -> RowCase:
        return _observed(
            row,
            "composite-tmle-targets",
            cell,
            f"{module}.py:196",
            module,
            lambda law: law.draw(scenario, 600, 0),
            lambda law, frame: law.fit(frame, law.LAWS[scenario], setting),
        )

    two, three = "binary_mar_outcome_and_treatment", "three_arm_mar_outcome_and_treatment"
    return (
        case("D10.tmle_outcome_treatment", two, "tables", two),
        case("D10.tmle_three_arm", three, "tables", three),
        case("D10.three_arm", three, "guarded", "guarded__three_arm"),
    )


def _x76_patience_cases() -> tuple[RowCase, ...]:
    """The case of ``option-patience`` (X76 part (c)): ``C12.greedy``.

    It runs the study's own greedy fit with patience on a draw of law ``LC1``.
    """
    module = "_option_patience_laws"
    return (
        _observed(
            "C12.greedy",
            "option-patience",
            "patience_bias/lc1_greedy",
            f"{module}.py:419",
            module,
            lambda law: law.draw("lc1", 400, 0),
            lambda law, frame: law.fit(frame, "lc1_greedy_patience"),
        ),
    )


def _x35_known_score_cases() -> tuple[RowCase, ...]:
    """The cases of ``known-score-att`` (X35): ``T55``.

    Each runs the study's own fit of one setting on a draw of its law.
    """
    module, slug = "known_score_att_law", "known-score-att"

    def case(row: str, setting: str) -> RowCase:
        return _observed(
            row,
            slug,
            setting,
            f"{module}.py:451",
            module,
            lambda law: law.sample(law.SETTINGS[setting], 400, 0),
            lambda law, frame: law.fit(frame, setting),
        )

    return (
        case("T55.in_sample", "s_known_score"),
        case("T55.stacked", "s_known_score_stacked"),
        case("T55.binary", "b2_wrong_known_score"),
        case("T55.arms3", "b3_wrong_known_score"),
    )


def _two_phase_cases() -> tuple[RowCase, ...]:
    """The cases of ``two-phase-tmle`` (X7 S1): ``T-two-phase-tmle``.

    Each runs the study's own augmented fit of one family and route on a draw of its law.
    """
    module, slug = "_two_phase_tmle_law", "two-phase-tmle"

    def case(family: str, route: str, arm: str) -> RowCase:
        return _observed(
            f"T-two-phase-tmle.{family.replace('_', '-')}.{route}",
            slug,
            f"augmented_{arm}_{family}",
            f"{module}.py:466",
            module,
            # 400 rows weigh as about 100, too few for four columns of an in-sample regression.
            lambda law: law.draw(family, 2_000, 0),
            lambda law, frame: law.fit(f"augmented_{arm}", family, frame, 0),
        )

    return tuple(
        case(family, route, arm)
        for family in ("shift", "case_cohort")
        for route, arm in (("declared", "declared"), ("fitted", "parametric"))
    )


def _case_control_cases() -> tuple[RowCase, ...]:
    """The cases of ``case-control-known-prevalence`` (X7 S2): ``T-case-control``.

    Each runs the study's primary fit of one design on a draw of its law.
    """
    module, slug = "_case_control_known_prevalence_law", "case-control-known-prevalence"

    def case(row: str, design: str) -> RowCase:
        return _observed(
            row,
            slug,
            f"case_control_{design}_ate",
            f"{module}.py:290",
            module,
            # 2,000 cases, as the cells drew: design II's row covers only fits with at least
            # the 2,000 matched sets its cells drew (X182-F14). (At 300 its matched sets also
            # weigh to fewer than 40 effective clusters, X151-F1.)
            lambda law: law.draw(design, 2000, 0),
            lambda law, frame: law.fit("case_control", design, frame, 0),
        )

    return (
        case("T-case-control.design-i", "design_i_j1"),
        case("T-case-control.design-ii", "design_ii_j2"),
    )


def _x76_adjustment_cases() -> tuple[RowCase, ...]:
    """The cases of ``option-treatment-adjustment`` (X76 part (d)): ``T54``.

    Each runs the study's own fit of one calibration setting on a draw of law ``LDA``.
    """
    module, slug = "_option_adjustment_laws", "option-treatment-adjustment"

    def case(row: str, setting: str) -> RowCase:
        return _observed(
            row,
            slug,
            setting,
            f"{module}.py:339",
            module,
            lambda law: law.draw("LDA", 400, 0),
            lambda law, frame: law.fit(frame, setting),
        )

    return (case("T54.in_sample", "lda_in_sample"), case("T54.stacked", "lda_stacked"))


def _x76_stopping_long_cases() -> tuple[RowCase, ...]:
    """The cases of ``option-stopping-ltmle`` (X76 part (a)): ``G55``.

    Each runs the study's own fit of one rule: the per-node Newton walk on a draw of ``L3``
    and the one-step hazard walk on a draw of ``L4``.
    """
    module, slug = "_option_stopping_laws", "option-stopping-ltmle"
    cases = []
    for rule, label in (("scaled_var", "sv"), ("sample_size", "ss")):
        cases.append(
            _observed(
                f"G55.{rule}.end_of_study",
                slug,
                f"interval_calibration/l3_{label}_newton__widened",
                f"{module}.py:308",
                module,
                lambda laws: laws.draw_l3(400, 0)[0],
                functools.partial(_stopping_fit, "fit_l3", rule),
            )
        )
        cases.append(
            _observed(
                f"G55.{rule}.survival",
                slug,
                f"interval_calibration/l4_{label}_one_step__widened",
                f"{module}.py:352",
                module,
                lambda laws: laws.draw_l4(400, 0)[0],
                functools.partial(_stopping_fit, "fit_l4", rule),
            )
        )
    return tuple(cases)


def _stopping_fit(name: str, rule: str, laws: Any, frame: Any) -> Any:
    """``laws.<name>(frame, stopping=rule)``, bound late so each case keeps its own rule."""
    return getattr(laws, name)(frame, stopping=rule)


def _x76_trim_cases() -> tuple[RowCase, ...]:
    """The cases of ``option-ratio-trim`` (X76 part (e)): ``G56``.

    Each runs the study's own trimmed fit with correct outcome regressions on a draw of law
    ``LE``.
    """
    module, slug = "_option_trim_law", "option-ratio-trim"

    def case(row: str, setting: str) -> RowCase:
        return _observed(
            row,
            slug,
            setting,
            f"{module}.py:398",
            module,
            lambda law: law.draw(400, 0),
            lambda law, frame: law.fit(frame, setting),
        )

    return (
        case("G56.ltmle.in_sample", "ltmle_in_sample_right_trim95"),
        case("G56.ltmle.cross_fitted", "ltmle_stacked_right_trim95"),
        case("G56.sdr.in_sample", "sdr_in_sample_right_trim95"),
        case("G56.sdr.cross_fitted", "sdr_stacked_right_trim95"),
    )


def _x80_trim_hazard_cases() -> tuple[RowCase, ...]:
    """The cases of ``option-ratio-trim-hazard`` (X80): ``G65``.

    Each runs the study's own trimmed fit with the correct hazards on a draw of law ``LH``.
    """
    module, slug = "_option_trim_hazard_law", "option-ratio-trim-hazard"

    def case(row: str, setting: str) -> RowCase:
        return _observed(
            row,
            slug,
            setting,
            f"{module}.py:474",
            module,
            lambda law: law.sample(400, 0),
            lambda law, frame: law.fit(frame, law.SETTINGS[setting]),
        )

    return tuple(
        case(f"G65.{targeting}.{splitting}", f"{targeting}_{cell}_right_trim95")
        for targeting in ("iterative", "one_step")
        for splitting, cell in (("in_sample", "in_sample"), ("cross_fitted", "stacked"))
    )


def _x76_markov_cases() -> tuple[RowCase, ...]:
    """The case of ``option-markov-order`` (X76 part (f)): ``G57``, the order-1 fit on ``LF1``."""
    module = "_option_markov_law"
    return (
        _observed(
            "G57",
            "option-markov-order",
            "lf1_order1",
            f"{module}.py:330",
            module,
            lambda law: law.draw("LF1", 400, 0),
            lambda law, frame: law.fit(frame, "lf1_order1"),
        ),
    )


def _x76_isotonic_cases() -> tuple[RowCase, ...]:
    """The case of ``isotonic-binding`` (X76 part (g)): ``G31.isotonic`` on law ``LG2``."""
    module = "_isotonic_binding_law"
    return (
        _observed(
            "G31.isotonic",
            "isotonic-binding",
            "interval_calibration/projected_t1__correctly_specified",
            f"{module}.py:252",
            module,
            lambda law: law.draw(2000, 0),
            lambda law, frame: law.fit(frame),
        ),
    )


# ----------------------------------------------------------------------------- R1: riesz_tmle


def _riesz_smooth_fit(study: Any, frame: pd.DataFrame) -> Any:
    """``riesz_study_tools.fit_dose`` with P-smooth alone, the policy ``RZ03`` covers.

    The study fits P-smooth beside P-cap in one fit, whose key reads ``policy_form="other"``
    for the cap; every other setting is the study's.
    """
    from cleverly.interventions import Support
    from cleverly.riesz.engine import RieszTMLE
    from tests.studies import _riesz_flex as flex
    from tests.studies import _riesz_laws as laws
    from tests.studies import riesz_study_tools as tools

    arm = study.ARMS["D-sieve"]
    return (
        RieszTMLE(
            representer=tools.representer_of(arm),
            outcome_learner=flex.declared(tools.training_size(len(frame)), binary=False),
            policies=[tools.smooth_policy()],
            q_bounds=laws.DOSE_Q_BOUNDS,
            n_folds=tools.N_FOLDS,
            random_state=0,
        )
        .fit(
            frame,
            outcome="Y",
            treatment="A",
            covariates=["W1", "W3"],
            treatment_kind="continuous",
            treatment_support=Support(0.0, 1.0),
        )
        .single()
    )


def _deep_ltmle_stack_cases() -> tuple[RowCase, ...]:
    """The case of ``deep-ltmle-stack`` (X94 part D): ``G68``.

    It runs the study's own ``JS`` arm, the stacked joint initial, on a draw of its law up to
    the classifier.
    """
    module = "deep_ltmle_stack"
    return (
        _observed(
            "G68",
            "deep-ltmle-stack",
            "risk_always_t5__stacked_initial",
            f"{module}.py:401",
            module,
            lambda study: study.draw_from_seed(study.SCENARIO, 400, 0)[0],
            lambda study, frame: study.fit_arm("JS", frame, 0),
        ),
    )


def _clustered_in_sample_cases() -> tuple[RowCase, ...]:
    """The case of ``clustered-in-sample-tmle`` (X182-F8): ``T12``.

    It runs the study's own fit, all five estimands, on a draw of 56 clusters of the primary
    law. Since X151-F1 the key reads the effective cluster count, the fewest in an arm, and the
    study's 40 drawn clusters weigh to about 32 there, the few-cluster t tier. 56 clusters
    weigh to 44, past the 40-cluster threshold where the interval takes the normal reference.
    The record measured that reference at 40 drawn clusters, fewer effective ones than any fit
    the row covers. Its rerun at the F1 count is an X151 post-release item.
    """
    module = "clustered_in_sample_tmle"
    return (
        _observed(
            "T12",
            "clustered-in-sample-tmle",
            "few_cluster_reference",
            f"{module}.py:324",
            module,
            lambda study: study.draw(study.PRIMARY_LAW, 56, 0),
            lambda study, frame: study.fit_result(frame),
        ),
    )


def _riesz_cases() -> tuple[RowCase, ...]:
    """The Riesz rows ``RZ01`` to ``RZ05`` (R1 plan 6.4).

    ``RZ01`` to ``RZ03`` stand for direct point fits, ``RZ04`` and ``RZ05`` for the analytic and
    direct regimen fits.

    Each runs the study's own fit of a gated direct cell on a draw of its law, up to the
    classifier.
    """
    tools = "riesz_study_tools.py"
    return (
        _observed(
            "RZ01",
            "riesz-point",
            "interval_calibration/D-both_ate_n2000__declared",
            f"{tools}:320",
            "riesz_point",
            lambda study: study.draw_from_seed(study.SCENARIO, 400, 0)[0],
            lambda study, frame: _study("riesz_study_tools").fit_arm(
                study.ARMS["D-both"], frame, 0
            ),
        ),
        _observed(
            "RZ01",
            "riesz-direct",
            "interval_calibration/dl_point__D-sieve_ate_n4000__declared",
            "riesz_direct.py:259",
            "riesz_direct",
            lambda study: study.draw("dl_point", 400, 0),
            lambda study, frame: study.fit("dl_point", "D-sieve", frame, 0),
        ),
        _observed(
            "RZ01",
            "riesz-weak-overlap",
            "coverage_floor/direct_moderate",
            "riesz_weak_overlap.py:179",
            "riesz_weak_overlap",
            lambda study: study.draw_from_seed(study.SCENARIO, 400, 0)[0],
            lambda study, frame: study.fit("direct", frame, 0),
        ),
        _observed(
            "RZ02",
            "riesz-direct",
            "interval_calibration/dl_mar__D-sieve_ate_n4000__declared",
            "riesz_direct.py:259",
            "riesz_direct",
            lambda study: study.draw("dl_mar", 400, 0),
            lambda study, frame: study.fit("dl_mar", "D-sieve", frame, 0),
        ),
        _observed(
            "RZ03",
            "riesz-direct",
            "interval_calibration/dl_mtp__D-sieve_smooth_n4000__declared",
            f"{tools}:363",
            "riesz_direct",
            lambda study: study.draw("dl_mtp", 400, 0),
            _riesz_smooth_fit,
        ),
        *(
            _observed(
                row,
                "riesz-regimen",
                f"interval_calibration/{arm}_contrast_n2000__declared",
                "riesz_regimen.py:316",
                "riesz_regimen",
                lambda study: study.draw_from_seed(study.SCENARIO, 1_000, 0)[0],
                lambda study, frame, arm=arm: study.fit_arm(study.ARMS[arm], frame, 0),
            )
            for row, arm in (("RZ04", "A-both"), ("RZ05", "D-both"))
        ),
    )


#: The point-treatment cases: ordinary TMLE, DR-TMLE and C-TMLE.
CASES: tuple[RowCase, ...] = (
    *_t_cases(),
    *_d_cases(),
    *_c_cases(),
    *_gap_cases(),
    *_band_t_reference_cases(),
    *_long_cases(),
    *_vector_cases(),
    *_categorical_incremental_cases(),
    *_learned_rule_composition_cases(),
    *_learned_rule_split_mean_cases(),
    *_learned_rule_learners_cases(),
    *_learned_rule_ep_cases(),
    *_learned_rule_ep_declared_cases(),
    *_point_shift_learned_density_cases(),
    *_point_mtp_tuning_cases(),
    *_fold_evaluated_strata_cases(),
    *_learned_rule_strata_cases(),
    *_learned_rule_stacked_cases(),
    *_learned_rule_in_sample_cases(),
    *_learned_rule_contrast_cases(),
    *_learned_rule_optimal_value_cases(),
    *_learned_rule_intermediate_cases(),
    *_learned_rule_optimal_compositions_cases(),
    *_learned_rule_contrast_comparators_cases(),
    *_learned_regimen_cases(),
    *_eliminated_cases(),
    *_separable_cases(),
    *_survival_ctmle_cases(),
    *_survival_dr_tmle_cases(),
    *_hazard_msm_cases(),
    *_hazard_mtp_cases(),
    *_known_sample_weights_cases(),
    *_replicate_weight_cases(),
    *_replicate_weight_long_cases(),
    *_hazard_multinode_cases(),
    *_hazard_time_varying_cases(),
    *_hazard_time_varying_multinode_cases(),
    *_projection_cases(),
    *_projection_composition_cases(),
    *_projection_evidence_cases(),
    *_projection_method_cases(),
    *_continuous_dose_cases(),
    *_adaptive_iptw_cases(),
    *_adaptive_iptw_regime_missing_crossfit_cases(),
    *_adaptive_iptw_repeats_cases(),
    *_long_horizon_cases(),
    *_x76_stopping_point_cases(),
    *_x76_by_arm_cases(),
    *_x239_composite_cases(),
    *_x76_patience_cases(),
    *_x76_adjustment_cases(),
    *_x35_known_score_cases(),
    *_x76_stopping_long_cases(),
    *_x76_trim_cases(),
    *_x80_trim_hazard_cases(),
    *_two_phase_cases(),
    *_case_control_cases(),
    *_x76_markov_cases(),
    *_x76_isotonic_cases(),
    *_riesz_cases(),
    *_deep_ltmle_stack_cases(),
    *_clustered_in_sample_cases(),
)


def _plan_cases() -> tuple[RowCase, ...]:
    """The study fits that hold a plan no case of :data:`CASES` holds."""
    folds = "population_quantile_ltmle"
    return (
        _observed(
            "G33.cross_fitted",
            "longitudinal-incremental",
            "per_node",
            "longitudinal_incremental_properties.py:215",
            "longitudinal_incremental_properties",
            lambda module: module._draw_fit_set(
                ("interval_calibration", "law_a_mixed", "calibration", 0, 2000, 1, "law_a_mixed")
            ),
            lambda module, frame: module._fit(frame, module.law.LAW_A, module.MIXED_PLANS),
        ),
        *(
            _observed(
                "G29.g2_g5",
                "parametric-gformula",
                f"nice_{law.lower()}_rule",
                "canonical_parametric_gformula.py:352",
                "canonical_parametric_gformula",
                lambda study, law=law: study.law_of(law).sample(400, 0),
                lambda study, frame, law=law: study.fit("nice", law, frame, rule_fit=True),
            )
            for law in ("G2", "G5")
        ),
        _observed(
            "G23.cross_fitted",
            "longitudinal-sdr",
            "dynamic__correctly_specified",
            "longitudinal_sdr_properties.py:427",
            "longitudinal_sdr_properties",
            lambda module: module._calibration_frame("discrete", 2000, 0)[0],
            lambda module, frame: module.discrete_fit(frame),
        ),
        _observed(
            "G36.classifier",
            "vector-mtp",
            "longitudinal_vector_ordered_classifier__correctly_specified",
            "vector_mtp_properties.py:317",
            "vector_mtp_properties",
            lambda module: module.study.draw_from_seed(
                "longitudinal_vector_ordered_classifier", 400, 0
            )[0],
            lambda module, frame: module.calibration_fit(
                "longitudinal_vector_ordered_classifier", frame
            ),
        ),
        *(
            _observed(
                "G41.ltmle_cross_fitted",
                "mtp-tuning",
                f"{label}__correctly_specified",
                "mtp_tuning_properties.py:133",
                "mtp_tuning_properties",
                lambda module: _study("canonical_mtp_tuning").draw_from_seed(folds, 2000, 0)[0],
                lambda module, frame, label=label: module.calibration_fit(label, frame),
            )
            for label in (
                "fold_average_dose_quantile_tau2",
                "fold_average_quantile_regression_tau2",
            )
        ),
        *(
            _long_horizon_cell_case(row, study, f"{cell}__known_mechanism")
            for row, study, cell in (
                ("G46.tmle.binary_k3", "S1", "policy_vs_policylast__k3"),
                ("G46.tmle.binary_k4", "S1", "policy_vs_policylast__k4"),
                ("G46.sdr.sdr_binary_k3", "S3", "binary_policy_vs_policylast__k3"),
                ("G46.sdr.sdr_binary_k4", "S3", "binary_policy_vs_policylast__k4"),
                ("G46.sdr.sdr_binary_k5", "S3", "binary_policy_vs_policylast__k5"),
                ("G46.sdr.sdr_categorical_k3", "S3", "categorical_policy_vs_policylast__k3"),
                ("G46.sdr.sdr_categorical_k3", "S3", "categorical_static_contrast__k3"),
                ("G46.sdr.sdr_categorical_k4", "S3", "categorical_policy_vs_policylast__k4"),
                ("G46.sdr.sdr_categorical_k4", "S3", "categorical_static_contrast__k4"),
            )
        ),
    )


#: Fits of rows that :data:`CASES` covers already, for :func:`resolved_plans` alone: each holds a
#: plan of a scored cell that no case above holds.
PLAN_CASES: tuple[RowCase, ...] = _plan_cases()
