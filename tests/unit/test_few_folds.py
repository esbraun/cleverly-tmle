"""One cross-fitted split of two to four folds is refused for the four measured estimators (X310)."""

from __future__ import annotations

import ast
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest
from scipy.linalg import hadamard

from cleverly import (
    CausalStudy,
    ConditionalContrast,
    PointTreatment,
    ReplicateDesign,
)
from cleverly._curve_assessment import targeting_curve_refusal
from cleverly.bases import Linear, Modifiers
from cleverly.data import CausalData
from cleverly.estimators import CTMLE, DRTMLE, TMLE
from cleverly.estimators.dose_response import DoseResponse, DoseResponseTMLE
from cleverly.estimators.iptw import AdaptiveIPTW
from cleverly.exceptions import CapabilityError, MethodConfigurationError
from cleverly.interventions import Incremental
from cleverly.learners import GLM, SplitPlan, crossfit, random_partition
from cleverly.learners.crossfit import _FitSplits, refuse_few_folds
from cleverly.longitudinal import (
    IPSI,
    LTMLE,
    SDR,
    BlipProjection,
    LongitudinalData,
    StructuralNestedMean,
)
from cleverly.longitudinal.collaborative import SurvivalCTMLE
from cleverly.longitudinal.drift import SurvivalDRTMLE
from cleverly.riesz.engine import RieszTMLE
from cleverly.riesz.longitudinal import RieszLTMLE
from cleverly.validation._learner_assessment import learner_assessment
from tests import few_folds
from tests.studies.fold_floor import few_folds_allowed

REFUSED = "cross-fits one split of {} folds"
ESTIMATORS = (TMLE, LTMLE, SDR, IPSI)


def _frame(n: int = 240) -> pd.DataFrame:
    rng = np.random.default_rng(3)
    w = rng.normal(size=n)
    a1 = rng.binomial(1, 0.5, n)
    l2 = w + a1 + rng.normal(size=n)
    a2 = rng.binomial(1, 0.5, n)
    y = rng.binomial(1, 1 / (1 + np.exp(-0.4 * l2 - 0.3 * a2)))
    frame = pd.DataFrame({"W": w, "A1": a1, "L2": l2, "A2": a2, "Y": y})
    return frame.assign(few=np.arange(n) % 3)


def _estimator(kind: Any, **settings: Any) -> Any:
    learners: dict[str, Any] = {
        "outcome_learner": GLM(),
        "treatment_learner": GLM(),
        "random_state": 0,
        "simultaneous": False,
    }
    if kind is TMLE:
        return TMLE(estimands=("ate",), **learners, **settings)
    learners["pseudo_learner"] = GLM()
    if kind is IPSI:
        return IPSI({"tilted": (Incremental(2.0),) * 2}, **learners, **settings)
    return kind({"always": 1}, **learners, **settings)


def _columns(kind: Any, **extra: Any) -> dict[str, Any]:
    if kind is TMLE:
        return {"outcome": "Y", "treatment": "A2", "covariates": ["W", "L2"], **extra}
    return {
        "outcome": "Y",
        "treatment": ["A1", "A2"],
        "baseline": ["W"],
        "time_varying": [[], ["L2"]],
        **extra,
    }


def _fit(kind: Any, cluster: str | None = None, **settings: Any) -> Any:
    extra = {} if cluster is None else {"id": cluster}
    result = _estimator(kind, **settings).fit(_frame(), **_columns(kind, **extra))
    return result.single() if kind is TMLE else result


@pytest.mark.parametrize("folds", [2, 3, 4])
@pytest.mark.parametrize("kind", ESTIMATORS)
def test_one_split_of_two_to_four_folds_is_refused(kind: Any, folds: int) -> None:
    with pytest.raises(MethodConfigurationError, match=REFUSED.format(folds)) as raised:
        _fit(kind, n_folds=folds)
    text = str(raised.value)
    assert text.startswith(kind.__name__)
    assert "n_folds >= 5" in text
    assert ("cross_fit=False" if kind is TMLE else "n_folds=1") in text


@pytest.mark.parametrize("kind", ESTIMATORS)
def test_five_folds_an_in_sample_fit_and_several_splits_run(kind: Any) -> None:
    in_sample = {"cross_fit": False} if kind is TMLE else {"n_folds": 1}
    settings: list[dict[str, Any]] = [{"n_folds": 5}, in_sample, {"n_folds": 2, "repeats": 3}]
    for options in settings:
        assert _fit(kind, **options).estimates


@pytest.mark.parametrize("kind", ESTIMATORS)
def test_the_realized_count_is_read(kind: Any) -> None:
    """Three clusters cap ten folds at three."""
    with pytest.raises(MethodConfigurationError, match=REFUSED.format(3)):
        _fit(kind, cluster="few", n_folds=10)


@pytest.mark.parametrize("kind", ESTIMATORS)
def test_a_refit_on_frozen_splits_is_refused(kind: Any) -> None:
    result = _fit(kind, n_folds=5)
    split = random_partition(240, 2, seed=1)
    with pytest.raises(MethodConfigurationError, match=REFUSED.format(2)):
        result.estimator.refit(result.data, frozen_folds=(split,), frozen_seeds=(1,))
    # The marker of a refuter's sliced splits passes, and the estimator of the fit is not changed.
    sliced = _FitSplits((split,))
    result.estimator.refit(result.data, frozen_folds=sliced, frozen_seeds=(1,))
    assert not result.estimator._exempt_fold_floor


@pytest.mark.parametrize("kind", ESTIMATORS)
def test_the_result_of_an_exempt_refit_meets_the_floor_again(kind: Any) -> None:
    result = _fit(kind, n_folds=5)
    split = random_partition(240, 2, seed=1)
    seeds = {"frozen_seeds": (1,)}
    refit = result.estimator.refit(result.data, frozen_folds=_FitSplits((split,)), **seeds)
    with pytest.raises(MethodConfigurationError, match=REFUSED.format(2)):
        refit.estimator.refit(result.data, frozen_folds=(split,), **seeds)


def test_a_supplied_plan_is_refused() -> None:
    plan = SplitPlan.from_folds([random_partition(240, 2, seed=1)])
    with pytest.raises(MethodConfigurationError, match=REFUSED.format(2)):
        _fit(TMLE, n_folds=2, split_plan=plan)


def test_copies_of_one_split_are_one_split() -> None:
    split = random_partition(12, 2, seed=1)
    swapped = crossfit.Folds(1 - np.asarray(split.assignment), 2)
    options = {"estimator": "TMLE", "in_sample": "fit in sample"}
    for splits in ([split], [split, split], [split, swapped]):
        with pytest.raises(MethodConfigurationError):
            refuse_few_folds(splits, **options)
    refuse_few_folds([split, random_partition(12, 2, seed=2)], **options)


def test_only_fold_targeting_with_fold_evaluation_runs_at_two_folds() -> None:
    """``fold-targeted-cvtmle`` measured the pair at two folds, and no study measured one alone."""
    assert _fit(TMLE, n_folds=2, cv_evaluation=True, targeting_scheme="fold").estimates
    for alone in ({"cv_evaluation": True}, {"targeting_scheme": "fold"}):
        with pytest.raises(MethodConfigurationError, match=REFUSED.format(2)):
            _fit(TMLE, n_folds=2, **alone)


ANOTHER_CORRECTION = (
    AdaptiveIPTW,
    CTMLE,
    DRTMLE,
    RieszLTMLE,
    RieszTMLE,
    SurvivalCTMLE,
    SurvivalDRTMLE,
)


def test_exactly_the_engines_with_another_correction_are_exempt() -> None:
    def below(kind: Any) -> set[Any]:
        return {kind}.union(*(below(child) for child in kind.__subclasses__()))

    shipped = {
        kind for base in ESTIMATORS for kind in below(base) if kind.__module__[:9] == "cleverly."
    }
    assert {kind for kind in shipped if kind._exempt_fold_floor} == set(ANOTHER_CORRECTION)


@pytest.mark.parametrize("kind", [AdaptiveIPTW, DRTMLE])
def test_a_point_engine_with_another_correction_runs_at_three_folds(kind: Any) -> None:
    engine = kind(
        estimands=("ate",),
        outcome_learner=GLM(),
        treatment_learner=GLM(),
        n_folds=3,
        random_state=0,
        simultaneous=False,
    )
    assert engine.fit(_frame(), **_columns(TMLE)).single().estimates


# ---- a count that the strata of a replicate design cap ------------------------------------------


def _paired_design() -> tuple[pd.DataFrame, ReplicateDesign]:
    """Eight strata of two PSUs with balanced repeated replicates: at most two folds."""
    frame = _frame(320)
    psu = np.arange(320) % 16
    stratum = psu // 2
    signs = hadamard(16)[:, 1:9]
    weights = 1.0 + signs[:, stratum].T * np.where(psu % 2 == 0, 1.0, -1.0)[:, None]
    names = [f"r{column}" for column in range(16)]
    frame = pd.concat([frame, pd.DataFrame(weights, columns=names)], axis=1)
    frame["psu"], frame["stratum"], frame["weight"] = psu, stratum, 1.0
    return frame, ReplicateDesign(names, type="BRR", strata="stratum")


def _design_fit(kind: Any, n_folds: int) -> Any:
    frame, design = _paired_design()
    columns = _columns(kind, id="psu", weights="weight")
    if kind is TMLE:
        columns["covariates"] = list(columns["covariates"])
        data = CausalData.from_frame(frame, replicates=design, **columns)
    else:
        data = LongitudinalData.from_frame(frame, replicates=design, **columns)
    return _estimator(kind, n_folds=n_folds).fit(data)


def test_the_design_cap_is_exempt_for_tmle_alone() -> None:
    """``replicate-weight-tmle`` measured the capped split. No longitudinal study did."""
    result = _design_fit(TMLE, 5).single()
    assert result.nuisance.folds.n_folds == 2
    with pytest.raises(MethodConfigurationError, match=REFUSED.format(2)):
        _design_fit(TMLE, 2)
    split = random_partition(320, 2, seed=1)
    with pytest.raises(MethodConfigurationError, match=REFUSED.format(2)):
        result.estimator.refit(result.data, frozen_folds=(split,), frozen_seeds=(1,))
    for kind in (LTMLE, SDR, IPSI):
        with pytest.raises(MethodConfigurationError, match=REFUSED.format(2)):
            _design_fit(kind, 5)


# ---- fits the library makes for itself, at the shipped floor ------------------------------------


def _structural(**settings: Any) -> Any:
    return StructuralNestedMean(
        {"always": 1, "never": 0},
        outcome_learner=GLM(family="binomial"),
        treatment_learner=GLM(family="binomial"),
        random_state=0,
        simultaneous=False,
        **settings,
    ).fit(_frame(), **_columns(LTMLE))


@pytest.mark.filterwarnings("ignore")
def test_the_drift_check_refits_a_fit_whose_split_the_design_caps() -> None:
    """Its refits reuse the two folds of the fit, which a study measured."""
    result = _design_fit(TMLE, 5).single()
    assert learner_assessment(result, checks=("drift",))["drift"].status == "ran"


@pytest.mark.filterwarnings("ignore")
def test_the_structural_model_check_runs_on_a_repeated_two_fold_fit() -> None:
    """The check reads every split, and it does not hand out the interval of one of them."""
    check = _structural(n_folds=2, repeats=11).check_model()
    assert check.n_splits == 11 and np.isfinite(check.pvalue)
    assert check.ltmle is None
    assert _structural(n_folds=5).check_model(n_splits=2).ltmle["ey_regimen[always]"].ci


@pytest.mark.parametrize("folds", [2, 3, 4])
def test_the_public_retarget_of_one_draw_meets_the_floor(folds: int) -> None:
    result = _fit(TMLE, n_folds=folds, repeats=3)
    with pytest.raises(MethodConfigurationError, match=REFUSED.format(folds)):
        result.estimator.retarget(result.data, result.nuisance, estimands=["ate"])


def test_the_public_retarget_of_one_draw_reads_the_label_of_one_split() -> None:
    """The row of the median over three splits does not cover one of them."""
    repeated, single = (_fit(TMLE, n_folds=5, repeats=count) for count in (3, 1))
    assert repeated["ate"].support.row == "T05.binary"
    draw, _ = repeated.estimator.retarget(repeated.data, repeated.nuisance, estimands=["ate"])
    assert draw["ate"].psi == repeated.repeats[0].psi["ate"]
    assert draw["ate"].support.row == single["ate"].support.row != "T05.binary"
    assert repeated.estimator.repeats == 3


def test_the_public_retarget_of_one_supplied_split_stays_experimental() -> None:
    """It reads the label of a fit on that split alone, supplied the same way."""
    folds = [random_partition(240, 5, seed=8 + index) for index in range(3)]
    repeated = _fit(TMLE, split_plan=SplitPlan.from_folds(folds), repeats=3, n_folds=5)
    conditions = repeated.config.support_conditions
    for index in (0, 1):
        single = _fit(TMLE, split_plan=SplitPlan.from_folds(folds[index : index + 1]), n_folds=5)
        assert single["ate"].support.label == "experimental"
        for given in ({}, {"conditions": conditions}):
            draw, _ = repeated.estimator.retarget(
                repeated.data, repeated.repeats[index].nuisance, estimands=["ate"], **given
            )
            assert draw["ate"].psi == pytest.approx(repeated.repeats[index].psi["ate"], abs=1e-12)
            assert draw["ate"].support.label == "experimental"
            assert draw["ate"].support.reason == single["ate"].support.reason
    assert repeated.estimator.split_plan.n_repeats == 3


@pytest.mark.parametrize(("folds", "repeats"), [(5, 1), (5, 3), (2, 3)])
def test_the_overfit_gap_of_a_supplied_plan_runs(folds: int, repeats: int) -> None:
    splits = [random_partition(240, folds, seed=8 + index) for index in range(repeats)]
    plan = SplitPlan.from_folds(splits)
    result = _fit(TMLE, split_plan=plan, n_folds=folds, repeats=repeats)
    gap = learner_assessment(result, checks=("overfit_gap",), random_state=0)["overfit_gap"]
    assert gap.status == "ran" and "in sample" in gap.reading
    assert result.estimator.split_plan is plan


@pytest.mark.parametrize("settings", [{"n_folds": 5}, {"n_folds": 2, "repeats": 3}])
def test_the_overfit_gap_of_a_refit_on_given_splits_is_the_gap_of_the_fit(settings: Any) -> None:
    result = _fit(TMLE, **settings)
    replay = result.estimator.refit(
        result.data, frozen_folds=tuple(draw.folds for draw in result.repeats)
    )
    first, second = (
        learner_assessment(fit, checks=("overfit_gap",), random_state=0)["overfit_gap"]
        for fit in (result, replay)
    )
    assert first.status == second.status == "ran"
    assert first.reading == second.reading


@pytest.mark.filterwarnings("ignore")
def test_the_future_treatment_control_of_a_two_fold_fit_has_five_folds() -> None:
    result = _fit(LTMLE, n_folds=2, repeats=3)
    control = np.random.default_rng(1).normal(size=240)
    report = result.diagnostics.refute(
        estimand="ey_regimen[always]", tests=("future_treatment",), future_treatment_control=control
    )
    assert "cross-fitted in 5 folds" in report["future_treatment"].detail


@pytest.mark.filterwarnings("ignore")
def test_the_future_treatment_control_of_three_clusters_is_a_named_refusal() -> None:
    result = _fit(LTMLE, cluster="few", n_folds=2, repeats=3)
    control = np.random.default_rng(1).normal(size=240)
    with pytest.raises(CapabilityError, match=r"needs 5 folds, .* hold 3 cluster"):
        result.diagnostics.refute(
            estimand="ey_regimen[always]",
            tests=("future_treatment",),
            future_treatment_control=control,
        )


def _curve(method: str, clusters: int | None = None, **settings: Any) -> Any:
    frame = _frame(300)
    if clusters is not None:
        frame["few"] = np.arange(300) % clusters
    design = PointTreatment(
        outcome="Y",
        treatment="A2",
        adjustment=("W", "L2"),
        cluster=None if clusters is None else "few",
    )
    contrast = ConditionalContrast(
        Modifiers(["W"], domains={"W": (-4.0, 4.0)}), model=Linear(["W"])
    )
    return (
        CausalStudy(frame, design=design)
        .identify(contrast)
        .estimate(
            method, outcome_learner=GLM(), treatment_learner=GLM(), random_state=0, **settings
        )
    )


@pytest.mark.filterwarnings("ignore")
def test_the_ep_curve_runs_at_three_folds() -> None:
    curve = _curve("ep", n_folds=3)
    assert curve.fitted_method == "ep"
    with pytest.raises(MethodConfigurationError, match=REFUSED.format(3)):
        curve.fit.nuisance_fit.estimator.refit(curve.fit.nuisance_fit.data)
    # The targeting curve reads a TMLE of its own, and the preflight states its refusal.
    assert REFUSED.format(3) in str(targeting_curve_refusal(curve))


@pytest.mark.filterwarnings("ignore")
@pytest.mark.parametrize("method", ["tmle", "ep"])
def test_the_curve_checks_refit_on_fewer_than_five_clusters(method: str) -> None:
    """Each refit of a five-cluster fit trains on four, and gives held-out predictions alone."""
    curve = _curve(method, clusters=5, n_folds=5)
    curve = curve.effect_curve() if method == "tmle" else curve
    assert curve.diagnostics.calibration() is not None


@pytest.mark.filterwarnings("ignore")
def test_the_dose_response_and_blip_nuisances_run_below_five_folds() -> None:
    frame = _frame().assign(D=lambda f: 2.0 + np.tanh(f["W"]) + 0.5 * f["A1"])
    DoseResponseTMLE(
        DoseResponse(doses=(2.0,), bandwidths=(0.8,), support=(1.2, 3.2)),
        outcome_learner=GLM(),
        treatment_learner=GLM(),
        n_folds=3,
        random_state=0,
    ).fit(frame, outcome="Y", treatment="D", covariates=["W"])
    BlipProjection(outcome_learner=GLM(), treatment_learner=GLM(), n_folds=2, random_state=0).fit(
        _frame(), **_columns(LTMLE)
    )


@pytest.mark.filterwarnings("ignore")
def test_the_refits_of_a_fit_that_passed_run() -> None:
    """A refuter slices the splits of a repeated fit, and the overfit gap caps at the clusters."""
    repeated = _fit(TMLE, n_folds=2, repeats=3)
    report = repeated.diagnostics.refute(tests=("subset", "placebo"), n_replicates=2)
    assert all(len(test.values) == 2 for test in report.tests)


@pytest.mark.filterwarnings("ignore")
@pytest.mark.parametrize("kind", [TMLE, LTMLE])
def test_the_overfit_gap_of_three_clusters_runs(kind: Any) -> None:
    settings = {"cross_fit": False} if kind is TMLE else {"n_folds": 1}
    in_sample = _fit(kind, cluster="few", **settings)
    gap = learner_assessment(in_sample, checks=("overfit_gap",))["overfit_gap"]
    assert gap.status == "ran"


#: Every place in ``src`` that builds one of the four engines or lifts its floor. A new one joins
#: with a test above that runs it at the shipped floor: the modules that lower the floor
#: (``tests/few-fold-modules.txt``) cannot see an internal fit that the refusal stops. The scan
#: reads names, so it misses an aliased import and a refit of a result on part of its rows.
INTERNAL_FITS = {
    "_curve_assessment.py:_subset_refitter": "exempt",
    "_curve_assessment.py:_targeting_ate": "the user's settings, held to the floor",
    "estimators/dose_response.py:_engine": "exempt",
    "estimators/ep.py:_nuisance_engine": "exempt",
    "estimators/tmle.py:_refit_estimator": "exempt on the splits a refuter sliced",
    "estimators/tmle.py:_replicate_refit": "exempt",
    "estimators/tmle.py:tmle": "the user's fit",
    "exposure_ranking.py:_checked_candidates": "the user's settings, held to the floor",
    "longitudinal/blip.py:_node_estimator": "exempt",
    "longitudinal/estimator.py:_refit_estimator": "exempt on the splits a refuter sliced",
    "longitudinal/estimator.py:_replicate_refit": "exempt",
    "longitudinal/estimator.py:ipsi": "the user's fit",
    "longitudinal/estimator.py:ltmle": "the user's fit",
    "longitudinal/estimator.py:sdr": "the user's fit",
    "longitudinal/structural.py:_nonparametric": "exempt",
    "longitudinal/structural.py:_refit_settings": "exempt on the splits a refuter sliced",
    "study.py:_assess_score_with_fit": "the user's settings, held to the floor",
    "study.py:_point_engine": "the user's fit",
    "study.py:targeting_curve": "the user's settings, held to the floor",
    "validation/_learner_assessment.py:_point_gap_estimator": "exempt",
    "validation/_learner_longitudinal.py:gap_estimator": "exempt",
    "validation/_level_placebo.py:level_reference_estimator": "exempt",
    "validation/refute.py:_future_treatment_fit": "raises its count to the floor",
}


def _internal_fits() -> set[str]:
    root = few_folds.ROOT / "src" / "cleverly"
    found: set[str] = set()

    def visit(node: ast.AST, where: str, path: str) -> None:
        for child in ast.iter_child_nodes(node):
            inner = child.name if isinstance(child, ast.FunctionDef) else where
            engine = isinstance(child, ast.Call) and ast.unparse(child.func).rpartition(".")[2] in {
                kind.__name__ for kind in ESTIMATORS
            }
            targets = child.targets if isinstance(child, ast.Assign) else []
            if isinstance(child, ast.AugAssign):
                targets = [child.target]
            lifted = (
                any(ast.unparse(target).endswith("._exempt_fold_floor") for target in targets)
                and ast.unparse(child.value) != "False"  # type: ignore[attr-defined]
            )
            if engine or lifted:
                found.add(f"{path}:{where}")
            visit(child, inner, path)

    for path in root.rglob("*.py"):
        source = path.read_text(encoding="utf-8")
        visit(ast.parse(source), "", path.relative_to(root).as_posix())
    return found


def test_every_internal_fit_of_the_four_engines_is_declared() -> None:
    assert _internal_fits() == set(INTERNAL_FITS)


@pytest.mark.parametrize("kind", ESTIMATORS)
def test_the_floor_is_the_only_refusal_of_two_folds(kind: Any) -> None:
    """The control: with the floor at two the same fit runs."""
    with few_folds_allowed():
        assert _fit(kind, n_folds=2).estimates
    assert crossfit.MIN_SINGLE_SPLIT_FOLDS == 5


def test_every_listed_module_exists() -> None:
    """And the helper that reads the list lowers the floor for no other module than its readers."""
    assert all((few_folds.ROOT / name).is_file() for name in few_folds.modules())
    assert not few_folds.allowed(Path(__file__).resolve())


def _check_split(view: Any, raw: Any) -> None:
    from dataclasses import fields

    assert view.context == "one split"
    assert not hasattr(view, "inference")
    assert list(view.estimates) == list(raw.estimates)
    for name, point in view.estimates.items():
        estimate = raw.estimates[name]
        assert {f.name for f in fields(point)} == {
            "context",
            "psi",
            "scale",
            "plugin_spread",
            "spread_scale",
        }
        assert np.float64(point.psi).tobytes() == np.float64(estimate.psi).tobytes()
        assert (
            np.float64(point.plugin_spread).tobytes()
            == np.float64(estimate.plugin_std_error).tobytes()
        )
        assert point.scale == estimate.scale
        for text in str(point), repr(point):
            assert "one split" in text and point.spread_scale in text
        for attr in (
            "ci",
            "plugin_interval",
            "pvalue",
            "support",
            "std_error",
            "summary",
            "test",
            "inference",
            "components",
            "label",
            "cautions",
            "assumptions",
        ):
            with pytest.raises(AttributeError):
                getattr(point, attr)


@pytest.mark.parametrize("kind", ESTIMATORS)
@pytest.mark.parametrize("k", [2, 3, 4, 5, 10])
def test_split_points(kind: Any, k: int) -> None:
    fit = _fit(kind, n_folds=k, repeats=3)
    for view, raw in zip(fit.repeats, fit._repeats, strict=True):
        _check_split(view, raw)
        assert view.folds is raw.folds
        view.estimates.clear()
    assert fit.repeats[0].estimates


@pytest.mark.parametrize("kind", ESTIMATORS)
def test_split_points_of_two_draws(kind: Any) -> None:
    fit = _fit(kind, n_folds=2, repeats=2)
    assert len(fit.repeats) == 2
    for view, raw in zip(fit.repeats, fit._repeats, strict=True):
        _check_split(view, raw)


def test_split_ratio_units() -> None:
    fit = (
        TMLE(
            estimands=("ate", "rr", "or"),
            outcome_learner=GLM(),
            treatment_learner=GLM(),
            random_state=0,
            simultaneous=False,
            n_folds=2,
            repeats=3,
        )
        .fit(_frame(), **_columns(TMLE))
        .single()
    )
    draw = fit.repeats[0]
    for name, spread in (("or", 0.2624374196550519), ("rr", 0.11814454672442563)):
        point = draw.estimates[name]
        assert point.scale == "ratio" and point.spread_scale == "log ratio"
        assert point.plugin_spread == pytest.approx(spread)
        assert draw.diagnostics[name].spread_scale == point.spread_scale
    assert draw.estimates["or"].psi == pytest.approx(1.2916362898022973)


@pytest.mark.parametrize("k", [1, 2, 4, 5])
def test_split_nodes(k: int) -> None:
    from cleverly.estimators.serialize import dumps, loads

    fit = BlipProjection(
        outcome_learner=GLM(), treatment_learner=GLM(), n_folds=k, random_state=0
    ).fit(_frame(), **_columns(LTMLE))
    for parent in fit, loads(dumps(fit)):
        assert not hasattr(parent.node_fits, "slim")
        node = parent.node_fit(1)
        assert node.data is parent.node_fits[:1][0].data
        assert node.data is parent.node_fit("A1").data
        assert tuple(parent.node_fits)[-1].folds is parent.node_fits[-1].folds
        if 2 <= k <= 4:
            _check_split(node, parent._node_fits[0])
            assert not hasattr(node, "estimator")
        else:
            assert node is parent._node_fits[0]


def test_split_identity(monkeypatch: pytest.MonkeyPatch) -> None:
    from dataclasses import replace

    from cleverly.sensitivity.omitted_variable import _bound_rows, _fold_norm_limit, axis_parameters
    from tests.unit.test_learned_rule_arms import arms_frame, fit

    result = fit(
        arms_frame().assign(wt=np.arange(1, 601)),
        fit_options={"weights": "wt"},
        cv_evaluation=False,
        repeats=3,
    )
    monkeypatch.setattr(type(result), "repeats", property(lambda _: pytest.fail("public read")))
    (parameter,) = axis_parameters(result).values()

    def read(draw: Any) -> tuple[float, float | None]:
        rows = _bound_rows(result, draw, parameter, False)
        return float(np.mean(rows.representer**2)), _fold_norm_limit(result, draw, parameter)[0]

    draw = result._repeats[2]
    pair = read(draw)
    assert pair == pytest.approx((2.119307559, 1.677363881))
    for other in result._repeats[0], replace(draw):
        values = read(other)
        assert pair[0] != values[0] and pair[1] != values[1]


def test_split_maps_and_transforms() -> None:
    from dataclasses import replace

    from cleverly.inference import Transform
    from cleverly.inference.results import split_points

    fit = _fit(TMLE, n_folds=5, repeats=2)
    raw = fit._repeats[0]
    for records in (), (raw,):
        assert replace(fit, _repeats=records).repeats is records
    empty = replace(raw, estimates=None)
    missing = replace(fit, _repeats=(empty, empty)).repeats[0]
    assert missing.estimates is None
    assert missing.diagnostics["ate"].spread_scale == "unknown"
    view = fit.repeats[0]
    view.psi.clear()
    view.diagnostics.clear()
    assert raw.psi and raw.inference
    for transform in (Transform.log(), Transform("double", lambda x: 2 * x, lambda x: x / 2)):
        estimate = replace(fit["ate"], transform=transform)
        object.__setattr__(transform, "forward", lambda _: pytest.fail("forward map called"))
        point = split_points({"a": estimate})["a"]
        assert point.spread_scale == "transform:" + transform.name
    for value in (-0.0, np.nan):
        estimate = replace(fit["ate"], psi=value)
        assert (
            np.float64(split_points({"a": estimate})["a"].psi).tobytes()
            == np.float64(value).tobytes()
        )


@pytest.mark.parametrize("kind", [AdaptiveIPTW, DRTMLE])
def test_split_other_corrections(kind: Any) -> None:
    fit = (
        kind(
            estimands=("ate",),
            outcome_learner=GLM(),
            treatment_learner=GLM(),
            n_folds=3,
            repeats=3,
            random_state=0,
            simultaneous=False,
        )
        .fit(_frame(), **_columns(TMLE))
        .single()
    )
    for view, raw in zip(fit.repeats, fit._repeats, strict=True):
        _check_split(view, raw)


def test_split_stacks() -> None:
    from tests.unit import test_oat_repeated_stack as oat

    fit = oat._fit(oat.laws.BINARY_ACTIVE.sample(1500, 71)[0], repeats=3)
    for view, raw in zip(fit.repeats, fit._repeats, strict=True):
        _check_split(view, raw)
        for name, item in raw.inference.items():
            diagnostic = view.diagnostics[name]
            assert diagnostic.source_status == item.status
            assert diagnostic.spread == item.se
            assert diagnostic.curve is item.curve
            assert diagnostic.uncorrected_spread == item.shipped_se


def test_split_structural() -> None:
    rng = np.random.default_rng(0)
    n = 2000
    w = rng.normal(size=n)
    a = rng.binomial(1, 0.5, n)
    l2 = w + a + rng.normal(size=n)
    b = rng.binomial(1, 0.5, n)
    frame = pd.DataFrame({"W": w, "A1": a, "L2": l2, "A2": b, "Y": l2 + b + rng.normal(size=n)})
    fit = StructuralNestedMean(
        {"always": 1, "never": 0},
        reference="never",
        outcome_learner=GLM(),
        treatment_learner=GLM(),
        random_state=0,
        n_folds=2,
        repeats=11,
    ).fit(frame, **_columns(LTMLE))
    for view, raw in zip(fit.repeats, fit._repeats, strict=True):
        _check_split(view, raw)
        assert view.redraws == raw.redraws
        assert not hasattr(view, "reference_design")


def test_split_plots() -> None:
    import matplotlib.pyplot as plt
    from sklearn.linear_model import LogisticRegression

    from cleverly import plotting
    from cleverly.learners import SuperLearner

    library = SuperLearner(
        library=[("first", LogisticRegression()), ("second", LogisticRegression(C=0.05))],
        task="classification",
        n_folds=3,
    )
    for learner in (library, GLM()):
        node = (
            BlipProjection(
                outcome_learner=GLM(), treatment_learner=learner, n_folds=2, random_state=0
            )
            .fit(_frame(), **_columns(LTMLE))
            .node_fit(2)
        )
        for plot in plotting.overlap, plotting.weights, plotting.calibration:
            plt.close(plot(node))
        if learner is library:
            plt.close(plotting.learners(node))
        else:
            with pytest.raises(ValueError, match="Super Learner"):
                plotting.learners(node)


@pytest.mark.parametrize("k", [2, 5])
def test_split_retarget(k: int) -> None:
    fit = _fit(TMLE, n_folds=k, repeats=3)
    if k == 2:
        with pytest.raises(MethodConfigurationError, match="one split"):
            fit.estimator.retarget(fit.data, fit.nuisance, estimands=["ate"])
    else:
        estimates, _ = fit.estimator.retarget(fit.data, fit.nuisance, estimands=["ate"])
        assert estimates["ate"].psi == fit.repeats[0].estimates["ate"].psi
