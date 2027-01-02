"""A policy map a row's studies never fitted makes a fit experimental (X156-F8).

Some point and longitudinal MTP rows rest on studies that fitted additive shifts only. A shift's
density ratio carries a Jacobian of one, so no cell of those rows measured the Jacobian term a
scale map adds, or the branch code of a piecewise or declared policy, while the support key has
no axis that reads the policy form. :data:`cleverly._support_rows.STUDIED_POLICY_MAPS` records
the kinds of map each such row's studies fitted, and a fit whose policies use any other kind
reads experimental with the policy-map condition and keeps its row. A
:class:`~cleverly.interventions.FittedPolicy` reads as the maps it returned: at a point fit once
the nuisances exist, at a longitudinal fit from the fold plans resolved before any learner.

The over-reach checks run each restricted row's own support case through the classifier: the
studies' own policies read no condition. The completeness pin lists every MTP row with a
density or classifier ratio either in the record or in a named exemption, so a new shift-only
row cannot slip through.
"""

from __future__ import annotations

import copy
import importlib
import warnings
from collections.abc import Callable, Iterator
from dataclasses import replace
from types import MappingProxyType, SimpleNamespace
from typing import Any, cast
from unittest import mock

import numpy as np
import pytest

from cleverly import _support, _support_rows
from cleverly._support import (
    POLICY_MAP_ALTERNATIVE,
    POLICY_MAP_OPENING,
    Classification,
    classify,
    is_policy_map_condition,
    longitudinal_policy_maps,
    policy_map_kind,
    policy_map_reason,
    registered_rows,
)
from cleverly._support_rows import STUDIED_POLICY_MAPS
from cleverly.estimators import TMLE
from cleverly.exceptions import PositivityWarning
from cleverly.inference.bootstrap import BootstrapResult
from cleverly.inference.results import attach_bootstrap
from cleverly.interventions import (
    FittedPolicy,
    ModifiedPolicy,
    Piece,
    Piecewise,
    Scale,
    Shift,
)
from cleverly.interventions.policy import JointPolicy
from cleverly.learners.density import bin_edges, default_density_bins
from cleverly.longitudinal import DynamicRegimen
from tests.studies import _point_shift_learned_density_law as learned
from tests.studies import canonical_shift_policies as known
from tests.studies import shift_policy_properties as prop
from tests.studies import support_cases

_LONGITUDINAL = importlib.import_module("cleverly.longitudinal.estimator")
_POINT = importlib.import_module("cleverly.estimators.tmle")

#: The kinds :func:`policy_map_kind` returns.
KINDS = frozenset({"shift", "scale", "piecewise", "modified", "fitted", "other"})

#: Every point (P7) or longitudinal MTP row with a density or classifier ratio that the record
#: leaves unrestricted, with what its studies fitted beside shifts.
EXEMPT: dict[str, str] = {
    "T22": "policy-point-mtp ran Scale(1.25), a Piecewise and a ModifiedPolicy",
    "T33.density": "vector-mtp ran vector policies",
    "T33.classifier": "vector-mtp ran vector policies",
    "T34": "vector-mtp ran categorical-component policies",
    "G10.continuous": "longitudinal-mtp ran Scale(1.25) and a ModifiedPolicy",
    "G10.continuous_cross_fitted": "longitudinal-mtp ran Scale(1.25) and a ModifiedPolicy",
    "G10.categorical": "categorical nodes, declared label maps",
    "G10.rr_tilt": "binary nodes, RiskRatioTilt",
    "G10.continuous_atoms": "mtp-boundaries ran Scale(0.9) and ModifiedPolicy maps",
    "G18.stochastic": "binary nodes, stochastic policies",
    "G18.policy": "categorical nodes, declared label maps",
    "G24.mtp.in_sample": "longitudinal-sdr and mtp-boundaries ran Scale and ModifiedPolicy maps",
    "G24.mtp.in_sample_atoms": "mtp-boundaries ran Scale(0.9) and ModifiedPolicy maps",
    "G24.mtp.cross_fitted": "longitudinal-sdr ran the longitudinal-mtp plans, Scale included",
    "G35.density": "mixed nodes, vector policies",
    "G35.classifier": "mixed nodes, vector policies",
    "G36.density": "mixed nodes, vector policies",
    "G36.classifier": "mixed nodes, vector policies",
    "G61.levels": "categorical nodes, a declared label map",
    "G61.vector": "mixed nodes, a JointPolicy",
    "G63.held.mtp": "categorical nodes, declared label maps",
    **{
        row.id: "mtp-pricing ran ModifiedPolicy pieces"
        for row in registered_rows()
        if row.id.startswith(("G39.", "G40."))
    },
}

_INF = np.inf
_DOUBLE = ModifiedPolicy(
    "double",
    pieces=(Piece(-_INF, _INF, lambda a, h: 2 * a, lambda b, h: b / 2, lambda b, h: 0.5),),
    policy_kind="known",
)
_NATURAL = ModifiedPolicy("natural", pieces=(Piece(-_INF, _INF),), policy_kind="known")

#: The maps no restricted row's studies fitted, with the kind each reads as.
UNSTUDIED: tuple[tuple[object, str], ...] = (
    (Scale(1.2, cap=None, name="x1.2"), "scale"),
    (Piecewise(((-_INF, 0.0, Shift(0.0, None)), (0.0, _INF, Shift(-0.3, None)))), "piecewise"),
    (Piecewise(((-_INF, 0.0, Shift(0.5, None)), (0.0, _INF, Scale(1.1, None)))), "piecewise"),
    (_DOUBLE, "modified"),
)

#: Shifts and natural maps share a kind. Two rows also check the shift and cap.
STUDIED: tuple[object, ...] = (
    Shift(-0.4, cap=None, name="-0.4"),
    Shift(0.3, cap=5.0, name="+0.3 capped"),
    Scale(1.0, cap=None, name="unit scale"),
    _NATURAL,
)


class _Reached(Exception):
    def __init__(self, reached: Any) -> None:
        self.reached = reached


def _classifying(run: Callable[[], Any]) -> Any:
    """Run a study's fit up to the classifier, and return what it reads.

    A point fit returns its ``(estimator, data, estimands)``; a longitudinal fit returns its
    classification, with every condition the real classifier adds.
    """
    real = _LONGITUDINAL.classify_longitudinal_fit

    def at_longitudinal(estimator: Any, data: Any, **settings: Any) -> None:
        raise _Reached(real(estimator, data, **settings))

    def at_point(estimator: Any, data: Any, estimands: Any, **_: Any) -> None:
        raise _Reached((estimator, data, tuple(estimands)))

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        with (
            mock.patch.object(_LONGITUDINAL, "classify_longitudinal_fit", at_longitudinal),
            mock.patch.object(_POINT, "classify_point_fit", at_point),
        ):
            try:
                run()
            except _Reached as reached:
                return reached.reached
    raise RuntimeError("the study's fit returned without reaching the support classifier")


def _case(row: str) -> Any:
    """The support case of ``row``, run to the classifier with every condition applied."""
    case = next(case for case in support_cases.CASES if case.row == row)
    with mock.patch.object(support_cases, "capture", _classifying):
        return case.build()


def _classified(built: Any) -> Classification:
    return built if isinstance(built, Classification) else classify(*built)


def _with_policy(built: tuple[Any, Any, tuple[str, ...]], policy: object) -> Classification:
    """The point fit's classification with ``policy`` added to its own policies."""
    estimator, data, estimands = built
    changed = copy.copy(estimator)
    changed.policies = (*estimator.policies, policy)
    return classify(changed, data, estimands)


def _policy_conditions(classification: Classification) -> list[Any]:
    return [c for c in classification.conditions if is_policy_map_condition(c)]


def _restricted(classification: Classification, row: str, *kinds: str) -> None:
    assert classification.row is not None and classification.row.id == row
    assert classification.label == "experimental"
    (condition,) = _policy_conditions(classification)
    assert condition.roadmap is None
    assert condition.alternative == POLICY_MAP_ALTERNATIVE
    for kind in kinds:
        assert f" {kind} map" in condition.condition


def _unrestricted(classification: Classification, row: str) -> None:
    assert classification.row is not None and classification.row.id == row
    assert not _policy_conditions(classification)
    assert classification.label == "supported"


# ------------------------------------------------------------------ the kinds


@pytest.mark.parametrize(("policy", "kind"), UNSTUDIED)
def test_a_non_shift_map_reads_its_kind(policy: object, kind: str) -> None:
    assert policy_map_kind(policy) == kind


@pytest.mark.parametrize("policy", STUDIED)
def test_shifts_and_the_natural_course_read_as_shift(policy: object) -> None:
    assert policy_map_kind(policy) == "shift"


def test_a_fitted_policy_reads_as_fitted_until_resolved() -> None:
    fitted = FittedPolicy("chosen", fit=lambda frame: Shift(0.5, cap=None), target="fold_average")
    assert policy_map_kind(fitted) == "fitted"
    assert policy_map_kind(JointPolicy("j", components={"A": Scale(1.2, cap=None)})) == "other"


def test_the_reason_names_each_unstudied_kind_once() -> None:
    reason = policy_map_reason(
        [
            ("the policy 'a'", "scale"),
            ("the policy 'b'", "scale"),
            ("the policy 'c'", "shift"),
            ("the policy 'd'", "modified"),
        ],
        frozenset({"shift"}),
    )
    assert reason is not None and reason.startswith(POLICY_MAP_OPENING)
    assert "the policy 'a' and the policy 'b' use scale maps" in reason
    assert "the policy 'd' uses a declared map" in reason
    assert "'c'" not in reason
    assert reason.endswith(POLICY_MAP_ALTERNATIVE)
    assert policy_map_reason([("the policy 'a'", "scale")], None) is None


# ------------------------------------------------------------------ point witnesses

#: A point row of each study, with its own study's fit up to the classifier.
POINT_ROWS = (
    "T21",
    "T-point-shift-learned-density",
    "T-point-mtp-tuning",
    "T-point-mtp-tuning.atoms",
    "T-two-phase-tmle.shift.declared",
)


@pytest.fixture(scope="module")
def point_cases() -> dict[str, Any]:
    return {row: _case(row) for row in POINT_ROWS}


@pytest.mark.parametrize("row", POINT_ROWS)
@pytest.mark.parametrize(("policy", "kind"), UNSTUDIED)
def test_an_unstudied_map_on_a_shift_only_row_reads_experimental(
    point_cases: dict[str, Any], row: str, policy: object, kind: str
) -> None:
    built = point_cases[row]
    _unrestricted(_classified(built), row)
    _restricted(_with_policy(built, policy), row, {"modified": "declared"}.get(kind, kind))


@pytest.mark.parametrize("row", POINT_ROWS)
@pytest.mark.parametrize("policy", STUDIED)
def test_a_shift_or_the_natural_course_reads_its_rows_limits(
    point_cases: dict[str, Any], row: str, policy: object
) -> None:
    built = point_cases[row]
    if row not in _CAPS:
        _unrestricted(_with_policy(built, policy), row)
    elif isinstance(policy, Shift):
        _restricted(_with_policy(built, policy), row)
    else:
        # Keep the identity first. Two identities would emit an unmeasured difference.
        estimator, data, estimands = built
        changed = copy.copy(estimator)
        changed.policies = (policy, *estimator.policies[1:])
        _unrestricted(classify(changed, data, estimands), row)


def test_a_scale_map_on_t22_stays_supported() -> None:
    """T22's study fitted Scale(1.25), a Piecewise and a ModifiedPolicy: no over-reach."""
    built = _case("T22")
    _unrestricted(_classified(built), "T22")
    for policy, _ in UNSTUDIED:
        _unrestricted(_with_policy(built, policy), "T22")


def test_an_emptied_record_reads_the_scale_fit_supported(
    point_cases: dict[str, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    """The mutation control: the condition comes from the record and from nothing else."""
    scale = UNSTUDIED[0][0]
    _restricted(_with_policy(point_cases["T21"], scale), "T21", "scale")
    monkeypatch.setattr(_support_rows, "STUDIED_POLICY_MAPS", MappingProxyType({}))
    _unrestricted(_with_policy(point_cases["T21"], scale), "T21")


def test_an_incoming_condition_is_replaced(point_cases: dict[str, Any]) -> None:
    """A retarget passes back the fit's conditions; a classification states the condition once."""
    estimator, data, estimands = point_cases["T21"]
    scaled = copy.copy(estimator)
    scaled.policies = (*estimator.policies, UNSTUDIED[0][0])
    first = classify(scaled, data, estimands)
    again = classify(scaled, data, estimands, first.conditions)
    assert len(_policy_conditions(again)) == 1
    assert not _policy_conditions(classify(estimator, data, estimands, first.conditions))


_KNOWN = "T21"
_LEARNED = "T-point-shift-learned-density"
_CAPS = {_KNOWN: 3.0, _LEARNED: 5.0}
_GRIDS = {
    _KNOWN: ((0.25, None), (0.5, 3.0)),
    _LEARNED: ((0.5, None), (1.0, None), (0.5, 5.0)),
}
_MEASURED = {
    _KNOWN: "+0.25 uncapped and +0.5 with cap 3",
    _LEARNED: "+0.5 uncapped, +1 uncapped and +0.5 with cap 5",
}


@pytest.mark.parametrize("row", _CAPS)
def test_shift_pairs_are_the_study_policies(row: str) -> None:
    declared = known.POLICIES if row == _KNOWN else learned.POLICIES
    assert declared[0][:2] == (0.0, None)
    assert {(d, cap) for d, cap, _ in declared[1:]} == set(_GRIDS[row])
    assert _support_rows.STUDIED_SHIFT_PAIRS == _GRIDS


@pytest.mark.parametrize("row", _CAPS)
def test_nearby_shifts_do_not_inherit_evidence(point_cases: dict[str, Any], row: str) -> None:
    estimator, data, estimands = point_cases[row]
    changed = copy.copy(estimator)
    cap = _CAPS[row]
    changed.policies = (
        *estimator.policies,
        Shift(float(np.nextafter(0.5, 1.0)), cap, name="near delta"),
        Shift(0.5, float(np.nextafter(cap, np.inf)), name="near cap"),
    )
    first = classify(changed, data, estimands)
    _restricted(first, row)
    again = classify(changed, data, estimands, first.conditions)
    _restricted(again, row)
    (reason,) = _policy_conditions(again)
    assert "'near delta' shifts by +0.5000000000000001" in reason.condition
    assert f"'near cap' shifts by +0.5 with cap {np.nextafter(cap, np.inf)}" in reason.condition
    _unrestricted(classify(estimator, data, estimands, again.conditions), row)


@pytest.mark.parametrize(
    "options", [{"density_bins": 20}, {"density_bins": None}, {"cross_fit": False}, {"repeats": 2}]
)
def test_shift_checks_stay_on_the_learned_row(
    point_cases: dict[str, Any], options: dict[str, Any]
) -> None:
    original, data, estimands = point_cases[_LEARNED]
    estimator = copy.copy(original)
    for name, value in options.items():
        setattr(estimator, name, value)
    estimator.policies = (*original.policies, Shift(1.0, 5.0, name="unmeasured"))
    classification = classify(estimator, data, estimands)
    assert classification.row is None and not _policy_conditions(classification)


def test_another_covered_fold_count_keeps_the_learned_shift_checks(
    point_cases: dict[str, Any],
) -> None:
    original, data, estimands = point_cases[_LEARNED]
    estimator = copy.copy(original)
    estimator.n_folds = 5  # the row measured three, and covers more
    _unrestricted(classify(estimator, data, estimands), _LEARNED)
    _restricted(
        _with_policy((estimator, data, estimands), Shift(1.0, 5.0, name="unmeasured")), _LEARNED
    )


def _density_fit(row: str, policies: tuple[Any, ...], **options: Any) -> Any:
    if row == _KNOWN:
        oracle_q = options.pop("oracle_q", False)
        dgp = (
            prop.policy_dgp(curvature=prop.PROPERTY_CURVATURE)
            if oracle_q
            else known.shift_dgp(curvature=known.PRIMARY_CURVATURE)
        )
        n = options.pop("n", 1400)
        frame, _ = dgp.sample(n, policies=known.POLICIES, seed=248899, backend="pandas")
        bins = options.pop("density_bins", 320)
        k = default_density_bins(n) if bins is None else bins
        tied = options.pop("tied", False)
        if tied:
            # A small tie spanning adjacent core quantiles on an otherwise continuous dose.
            middle = np.argsort(np.asarray(frame["A"]))[n // 2 - 1 : n // 2 + 3]
            frame.loc[middle, "A"] = frame["A"].median()
        edges = tuple(float(v) for v in bin_edges(np.asarray(frame["A"]), k))
        estimator = TMLE(
            policies=policies,
            outcome_learner=prop.OracleShiftOutcome(dgp)
            if oracle_q
            else known.QuadraticShiftOutcome(),
            treatment_learner=known.OracleShiftDensity(dgp, edges),
            cross_fit=False,
            simultaneous=False,
            ratio="density",
            density_bins=bins,
            max_iter=100,
            tol=1e-10,
            random_state=0,
            **options,
        )
    else:
        dgp = learned.DGP
        frame = learned.draw(options.pop("n", 3000), 248899)
        estimator = learned.estimator(
            "crossfit_learned", frame, 42, policies=policies, simultaneous=False, **options
        )
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", PositivityWarning)
        result = estimator.fit(
            frame,
            outcome="Y",
            treatment="A",
            covariates=list(dgp.covariate_names),
            treatment_kind="continuous",
        ).single()
    if row == _KNOWN:
        report = result.nuisance.diagnostics["density"]
        np.testing.assert_array_equal(result.nuisance.density.edges, edges)
        assert report.n_bins == len(edges) - 1
        assert report.core_bins == k
        if tied:
            assert report.realized_core_bins < k
        else:
            assert report.realized_core_bins == k
            if k == 20 and n == 1400 and not oracle_q:
                assert report.n_bins > k
    extrapolation = [
        str(w.message)
        for w in caught
        if issubclass(w.category, PositivityWarning) and "extrapolating" in str(w.message)
    ]
    for policy in policies:
        if isinstance(policy, Shift):
            if policy.cap is not None:
                assert np.any(np.asarray(frame["A"]) + policy.delta > policy.cap)
            assert any(repr(policy.name) in msg for msg in extrapolation) == (
                policy.delta != 0 and policy.cap is None
            )
    return result


def _numbers(estimate: Any) -> tuple[float, ...]:
    return estimate.psi, estimate.std_error, *estimate.ci


def _check_outputs(result: Any, row: str, names: set[str], failure: str = "") -> None:
    label = "experimental" if failure else "supported"
    assert set(result.estimates) == names
    assert "support" not in result.to_frame()
    record = next(record for record in registered_rows() if record.id == row)
    conditions = [c for c in result.config.support_conditions if is_policy_map_condition(c)]
    assert len(conditions) == int(bool(failure))
    if failure:
        assert failure in conditions[0].condition
    for estimate in result.estimates.values():
        psi, se, lo, hi = _numbers(estimate)
        assert estimate.inference == "influence_curve"
        assert np.isfinite([psi, se, lo, hi]).all()
        assert lo <= psi <= hi
        if se != 0:
            assert se > 0 and lo < psi < hi
        support = estimate.support
        assert support.row == row and support.label == label
        if failure:
            assert support.reason.count(POLICY_MAP_OPENING) == 1
            assert failure in support.reason
            assert support.evidence == ()
            assert _MEASURED[row] in support.reason
        else:
            assert support.reason.startswith(f"Row {row} covers this configuration.")
            assert support.evidence == (
                ("shift-policies",) if row == _KNOWN else ("point-shift-learned-density",)
            )
        assert support.limits == record.limits
        assert _MEASURED[row] in " ".join(support.limits)
        assert "any cap" not in " ".join(support.limits)


def _check_retarget(result: Any, row: str) -> None:
    """Only remove the new check, preserving the fit's folds, learners and maps."""
    settings = {
        "estimands": result.config.estimands,
        "conditions": result.config.support_conditions,
    }
    repeated, _ = result.estimator.retarget(result.data, result.nuisance, **settings)
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(_support_rows, "STUDIED_SHIFT_PAIRS", {})
        control, _ = result.estimator.retarget(result.data, result.nuisance, **settings)
    assert control.keys() == result.estimates.keys()
    for name, estimate in result.estimates.items():
        assert repeated[name].support == estimate.support
        other = control[name]
        assert other.support.row == row and other.support.label == "supported"
        assert other.inference == estimate.inference
        assert _numbers(other) == pytest.approx(_numbers(estimate))


@pytest.mark.parametrize(
    ("row", "delta", "cap", "failure"),
    [
        (_KNOWN, 0.5, 3.0, ""),
        (_KNOWN, 0.25, None, ""),
        (_KNOWN, 0.5, None, "'change' shifts by +0.5 uncapped"),
        (_KNOWN, 0.5, 1.5, "'change' shifts by +0.5 with cap 1.5"),
        (_KNOWN, 1.0, 3.0, "'change' shifts by +1 with cap 3"),
        (_LEARNED, 0.5, 5.0, ""),
        (_LEARNED, 0.5, 1.5, "'change' shifts by +0.5 with cap 1.5"),
        (_LEARNED, 0.5, None, ""),
        (_LEARNED, 1.0, None, ""),
        (_LEARNED, -0.5, None, "'change' shifts by -0.5 uncapped"),
        (_LEARNED, 3.0, None, "'change' shifts by +3 uncapped"),
        (_LEARNED, 1.0, 5.0, "'change' shifts by +1 with cap 5"),
    ],
)
def test_density_shift_and_cap(row: str, delta: float, cap: float | None, failure: str) -> None:
    policies = (Shift(0.0, None, name="base"), Shift(delta, cap, name="change"))
    result = _density_fit(row, policies)
    _check_retarget(result, row)
    for estimate in result.estimates.values():
        assert estimate.psi != 0 and estimate.std_error > 0
    _check_outputs(
        result, row, {"ey_policy[base]", "ey_policy[change]", "ate_policy[change vs base]"}, failure
    )


def test_known_shift_mixed_with_scale() -> None:
    policies = (Shift(0.0, None, name="A"), Scale(1.2, None, name="B"), Shift(0.5, 3.0, name="C"))
    result = _density_fit(_KNOWN, policies)
    _check_outputs(
        result,
        _KNOWN,
        {
            "ey_policy[A]",
            "ey_policy[B]",
            "ey_policy[C]",
            "ate_policy[B vs A]",
            "ate_policy[C vs A]",
        },
        "'B' uses a scale map",
    )


@pytest.mark.parametrize("row", _CAPS)
@pytest.mark.parametrize("two_active", [False, True])
def test_coverage_follows_each_emitted_comparison(row: str, two_active: bool) -> None:
    other = (
        Shift(0.25 if row == _KNOWN else 1.0, None, name="B")
        if two_active
        else Scale(1.0, None, name="B")
    )
    policies = (Shift(0.0, None, name="A"), other, Shift(0.5, _CAPS[row], name="C"))
    means = {"ey_policy[A]", "ey_policy[B]", "ey_policy[C]"}
    natural = _density_fit(row, policies, **({"reference": "A"} if two_active else {}))
    active = _density_fit(row, policies, reference="C")
    alone = _density_fit(row, policies, estimands=["ey_policy"])
    for fit in (natural, active, alone):
        _check_retarget(fit, row)
    if not two_active:
        assert _numbers(natural.estimates["ate_policy[B vs A]"]) == (0.0, 0.0, 0.0, 0.0)
    psi, se, lo, hi = _numbers(natural.estimates["ate_policy[C vs A]"])
    assert psi > 0 and se > 0
    for policy in ("A",) if two_active else ("A", "B"):
        reverse = active.estimates[f"ate_policy[{policy} vs C]"]
        assert _numbers(reverse) == pytest.approx((-psi, se, -hi, -lo))
    _check_outputs(
        natural,
        row,
        means | {"ate_policy[B vs A]", "ate_policy[C vs A]"},
        "" if two_active else "comparison 'B' vs 'A' was not measured",
    )
    _check_outputs(
        active,
        row,
        means | {"ate_policy[A vs C]", "ate_policy[B vs C]"},
        "comparison 'B' vs 'C' was not measured" if two_active else "",
    )
    _check_outputs(alone, row, means)
    if row == _LEARNED and two_active:
        for saved in (False, True):
            for fit, other, label in (
                (natural, "C", "supported"),
                (active, "A", "experimental"),
            ):
                replay = _replay(fit, saved=saved, reference=other)
                _same(fit.estimates, replay)
                assert all(e.support.label == label for e in replay.values())
            only = _replay(active, saved=saved, targets=("ey_policy",))
            _same({name: active.estimates[name] for name in means}, only)
            assert all(e.support.label == "supported" for e in only.values())


# ------------------------------------------------------------------ fitted policies


def _point_fitted(monkeypatch: pytest.MonkeyPatch, returned: Callable[[Any], object]) -> Any:
    study = importlib.import_module("tests.studies.canonical_point_mtp_tuning")
    monkeypatch.setattr(study, "root_shift", returned)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return study.fit("fitted", study.sample("fitted", 2000, 0))


def test_a_point_fitted_policy_returning_shifts_stays_supported(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    study = importlib.import_module("tests.studies.canonical_point_mtp_tuning")
    result = _point_fitted(monkeypatch, study.root_shift)
    supports = [estimate.support for estimate in result.estimates.values()]
    assert {s.row for s in supports} == {"T-point-mtp-tuning.fitted"}
    assert {s.label for s in supports} == {"supported"}
    assert not any(is_policy_map_condition(c) for c in result.config.support_conditions)


def test_a_point_fitted_policy_returning_a_scale_reads_experimental(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    study = importlib.import_module("tests.studies.canonical_point_mtp_tuning")
    cap = study.laws.FITTED_CAP
    result = _point_fitted(monkeypatch, lambda frame: Scale(1.1, cap=cap))
    supports = [estimate.support for estimate in result.estimates.values()]
    assert {s.row for s in supports} == {"T-point-mtp-tuning.fitted"}
    assert {s.label for s in supports} == {"experimental"}
    for support in supports:
        assert support.reason.count(POLICY_MAP_OPENING) == 1
        assert "uses a scale map" in support.reason
        assert support.evidence == ()
    (condition,) = [c for c in result.config.support_conditions if is_policy_map_condition(c)]
    assert condition.roadmap is None
    # A retarget passes the saved conditions back and resolves the fold maps again.
    retargeted, _ = result.estimator.retarget(
        result.data,
        result.nuisance,
        estimands=result.config.estimands,
        conditions=result.config.support_conditions,
    )
    assert {e.support.label for e in retargeted.values()} == {"experimental"}
    # A projection band classifies the fit again from its estimator and re-reads the fold maps.
    band = SimpleNamespace(kind="mammen", n_replicates=10_000)
    banded = result._projection_band_support(list(result.estimates), band, ())
    assert banded is not None and POLICY_MAP_OPENING in banded.reason


# ------------------------------------------------------------------ longitudinal witnesses


def _plan(regimen: object, folds: tuple[object, ...] = ()) -> Any:
    """A resolved plan as the policy-map condition reads it."""
    return SimpleNamespace(
        regimen=regimen,
        fold_plans=tuple(SimpleNamespace(regimen=fold) for fold in folds),
    )


@pytest.mark.parametrize("row", ["G41.ltmle", "G61.density", "G29.g4"])
@pytest.mark.parametrize(("policy", "kind"), UNSTUDIED)
def test_an_unstudied_map_on_a_longitudinal_shift_row_reads_experimental(
    row: str, policy: Any, kind: str
) -> None:
    own = _case(row)
    _unrestricted(own, row)
    plans = [_plan(DynamicRegimen("up", (Shift(1.0, cap=None), policy)))]
    _restricted(longitudinal_policy_maps(own, plans), row, {"modified": "declared"}.get(kind, kind))
    natural = [_plan(DynamicRegimen("natural", (_NATURAL, Shift(0.0, cap=None))))]
    _unrestricted(longitudinal_policy_maps(own, natural), row)


def test_a_longitudinal_fitted_policy_reads_its_fold_maps() -> None:
    own = _case("G41.ltmle_cross_fitted_fitted")
    _unrestricted(own, "G41.ltmle_cross_fitted_fitted")
    fitted = FittedPolicy("fitted shift", fit=lambda frame: None, target="fold_average")
    # The estimator accepts a fitted node; the regimen's annotation does not list it.
    declared = DynamicRegimen("plan", (Shift(0.0, cap=None), cast(Any, fitted)))

    def folds(second: Any) -> tuple[object, ...]:
        return tuple(DynamicRegimen("plan", (Shift(0.0, cap=None), second)) for _ in range(5))

    shifted = [_plan(declared, folds(Shift(0.5, cap=4.0)))]
    _unrestricted(longitudinal_policy_maps(own, shifted), "G41.ltmle_cross_fitted_fitted")
    scaled = [_plan(declared, folds(Scale(1.1, cap=4.0)))]
    _restricted(longitudinal_policy_maps(own, scaled), "G41.ltmle_cross_fitted_fitted", "scale")


def test_a_longitudinal_scale_fit_reads_experimental(monkeypatch: pytest.MonkeyPatch) -> None:
    """End to end on G61.density: the study's fit, with its shift replaced by a scale map."""
    study = importlib.import_module("tests.studies.canonical_hazard_mtp")
    shifted = study.regimens

    def scaled(law_name: str) -> dict[str, Any]:
        regimens = dict(shifted(law_name))
        regimens[study.SHIFT] = Scale(1.2, cap=study.law.LAWS[law_name].cap)
        return regimens

    monkeypatch.setattr(study, "regimens", scaled)
    _restricted(_case("G61.density"), "G61.density", "scale")


def test_a_longitudinal_fitted_scale_reads_experimental(monkeypatch: pytest.MonkeyPatch) -> None:
    """End to end on G41's fitted row: the fitting step returns a scale map on every fold."""
    study = importlib.import_module("tests.studies.canonical_mtp_tuning_extensions")
    monkeypatch.setattr(study.RootShift, "__call__", lambda self, frame: Scale(1.1, cap=self.cap))
    _restricted(_case("G41.ltmle_cross_fitted_fitted"), "G41.ltmle_cross_fitted_fitted", "scale")


# ------------------------------------------------------------------ the record


def _mtp_rows() -> Iterator[Any]:
    for row in registered_rows():
        family = row.key.family
        if "P7" not in family and "mtp" not in family:
            continue
        options = dict(row.key.options)
        # The parametric g-formula reads no ratio, but it simulates each policy node through
        # the branch code of its map, so its MTP rows count.
        if options.get("ratio") in ("density", "classifier") or row.key.engine == (
            "parametric_gformula",
        ):
            yield row


def test_every_recorded_row_is_a_shift_mtp_row() -> None:
    rows = {row.id: row for row in registered_rows()}
    for name, kinds in STUDIED_POLICY_MAPS.items():
        assert name in rows, name
        row = rows[name]
        assert "P7" in row.key.family if row.key.kind == "point" else "mtp" in row.key.family
        assert "shift" in kinds and kinds <= KINDS, name
        fitted = bool(dict(row.key.options).get("fitted_policy"))
        assert ("fitted" in kinds) == fitted, name
        if name in _CAPS:
            assert _support_rows._SHIFT_PAIR_LIMITS[name] in row.limits
            assert (
                f"{name} measured {_MEASURED[name]}, each against the natural course."
                in " ".join(row.limits)
            )
            assert "any cap" not in " ".join(row.limits)
        else:
            assert _support_rows._POLICY_MAP_LIMITS[kinds] in row.limits, name


def test_every_mtp_ratio_row_is_recorded_or_exempt() -> None:
    names = {row.id for row in _mtp_rows()}
    assert not set(STUDIED_POLICY_MAPS) & set(EXEMPT)
    assert set(STUDIED_POLICY_MAPS) <= names
    assert set(EXEMPT) <= names
    assert names == set(STUDIED_POLICY_MAPS) | set(EXEMPT), sorted(
        names - set(STUDIED_POLICY_MAPS) - set(EXEMPT)
    )


@pytest.mark.parametrize("row", sorted(STUDIED_POLICY_MAPS))
def test_each_restricted_rows_own_case_reads_no_condition(row: str) -> None:
    """The record does not over-reach: the studies' own policies read no condition."""
    _unrestricted(_classified(_case(row)), row)


def test_a_gformula_scale_fit_reads_experimental(monkeypatch: pytest.MonkeyPatch) -> None:
    """End to end on G29.g4: the g-formula simulates a scale map through its branch code."""
    study = importlib.import_module("tests.studies.canonical_parametric_gformula")
    shifted = study.regimens

    def scaled(law: str, **settings: Any) -> dict[str, Any]:
        plans = dict(shifted(law, **settings))
        if "shift_half" in plans:
            plans["shift_half"] = Scale(1.2, cap=None, name="shift_half")
        return plans

    _unrestricted(_case("G29.g4"), "G29.g4")
    monkeypatch.setattr(study, "regimens", scaled)
    _restricted(_case("G29.g4"), "G29.g4", "scale")


# ------------------------------------------------------------------ T21 grid and replay

_N = Shift(0.0, None, name="n")
_A = Shift(0.5, 3.0, name="a")
_B = Shift(0.25, None, name="b")
_PAIR = (_N, _A)
_DIFF = "ate_policy[a vs n]"
_MEANS = {"ey_policy[n]", "ey_policy[a]"}
_ALL = _MEANS | {_DIFF}
_PROPERTY_GAP = "T21 has no 20-core-bin calibration for this estimate."
_UNVERIFIED = "The fitted policies could not be verified against the request."


def _labels(estimates: Any, eligible: set[str], *reasons: str, property_only: bool = False) -> None:
    row = next(row for row in registered_rows() if row.id == _KNOWN)
    assert eligible <= estimates.keys() and estimates
    assert "320 core bins" in " ".join(row.limits)
    assert "20 core bins" in " ".join(row.limits)
    for name, e in estimates.items():
        s = e.support
        assert s.row == _KNOWN and s.limits == row.limits
        assert s.label == ("supported" if name in eligible else "experimental")
        assert s.evidence == (("shift-policies",) if name in eligible else ())
        assert e.inference == "influence_curve"
        assert np.isfinite(_numbers(e)).all()
        if property_only:
            if name in eligible:
                assert (
                    "Python property evidence only" in s.reason
                    and "both nuisances correct" in s.reason
                )
            else:
                assert s.reason.count(_PROPERTY_GAP) == 1
        for reason in reasons:
            assert s.reason.count(reason) == 1


def _same(original: Any, replay: Any) -> None:
    assert replay.keys() == original.keys()
    for name, e in replay.items():
        other = original[name]
        assert _numbers(other) == _numbers(e)
        assert e.inference == other.inference
        np.testing.assert_array_equal(e.influence_curve, other.influence_curve)


def _replay(
    result: Any, *, saved: bool = True, targets: tuple[str, ...] | None = None, **options: Any
) -> Any:
    receiver = copy.copy(result.estimator)
    for key, value in options.items():
        setattr(receiver, key, value)
    estimates, _ = receiver.retarget(
        result.data,
        result.nuisance,
        estimands=targets or result.config.estimands,
        conditions=result.config.support_conditions if saved else (),
    )
    return estimates


@pytest.mark.parametrize("bins", [3, 20, 320])
@pytest.mark.parametrize("targets", [("ey_policy",), ("ate_policy",), ("ey_policy", "ate_policy")])
def test_t21_grid_by_target(bins: int, targets: tuple[str, ...]) -> None:
    r = _density_fit(_KNOWN, _PAIR, density_bins=bins, estimands=targets)
    names = (_MEANS if "ey_policy" in targets else set()) | (
        {_DIFF} if "ate_policy" in targets else set()
    )
    assert set(r.estimates) == names
    eligible = names if bins == 320 else names & {_DIFF} if bins == 20 else set()
    reasons = ("T21 used 3 core bins",) if bins == 3 else ()
    _labels(r.estimates, eligible, *reasons, property_only=bins == 20)
    table = r.to_frame()
    assert {name: r.estimates[name].support.label for name in table["estimand"]} == {
        name: "supported" if name in eligible else "experimental" for name in names
    }
    replay = _replay(r, density_bins=320 if bins != 320 else 20)
    _same(r.estimates, replay)
    _labels(replay, eligible, *reasons, property_only=bins == 20)
    with mock.patch.object(_support, "_t21_grid", return_value=(320, 320)):
        control = _replay(r)
    _same(replay, control)
    _labels(control, names)


@pytest.mark.parametrize("order", [(320, 3, 20, 320), (320, 20, 3, 320)])
def test_t21_cache_keeps_the_grid_local(order: tuple[int, ...]) -> None:
    keys = []
    for k in order:
        r = _density_fit(_KNOWN, _PAIR, density_bins=k, n=400)
        keys.append(classify(r.estimator, r.data, r.config.estimands).key)
        _labels(
            r.estimates, _ALL if k == 320 else {_DIFF} if k == 20 else set(), property_only=k == 20
        )
    assert len(set(keys)) == 1


def test_t21_grid_boundaries(point_cases: dict[str, Any]) -> None:
    original, data, estimands = point_cases[_KNOWN]
    estimator = copy.copy(original)
    for k in (19, 21, 319, 321):
        estimator.density_bins = k
        support = _support.support_for(
            classify(estimator, data, estimands), "influence_curve", estimand=_DIFF
        )
        assert support.label == "experimental" and support.row == _KNOWN
        assert support.reason.count(f"T21 used {k} core bins") == 1


def test_t21_rule_ties_and_independent_map_failure() -> None:
    small = _density_fit(_KNOWN, _PAIR, n=400, density_bins=None)
    _labels(small.estimates, {_DIFF}, property_only=True)
    large = _density_fit(_KNOWN, _PAIR, density_bins=None)
    _labels(large.estimates, set(), "T21 used 23 core bins")
    tied = _density_fit(_KNOWN, _PAIR, density_bins=320, n=400, tied=True)
    _labels(tied.estimates, set(), "lost core bins to tied quantiles")
    bad = _density_fit(_KNOWN, (_N, Shift(0.49, 3.0, name="a")), density_bins=3)
    _labels(bad.estimates, set(), "T21 used 3 core bins", POLICY_MAP_OPENING)
    _labels(_replay(bad), set(), "T21 used 3 core bins", POLICY_MAP_OPENING)


def test_t21_evidence_and_renamed_arms() -> None:
    assert known.CONFIGURATION["density_bins"] == known.PRIMARY_DENSITY_BINS == 320
    assert (known.PRIMARY_N, known.PRIMARY_REPLICATES) == (2000, 800)
    assert (
        prop.DENSITY_BINS == 20
        and prop.TARGET == known.ESTIMANDS[-1] == "ate_policy[+0.5 capped vs natural course]"
    )
    assert {
        (p[1], p[3], p[4], p[6]) for (p,) in prop._payloads() if p[0] == "interval_calibration"
    } == {("correctly_specified", 2000, 4000, "both_correct")}
    policies = (_N, _A, Shift(0.25, None, name="+0.5 capped"))
    r = _density_fit(_KNOWN, policies, density_bins=20, oracle_q=True)
    assert set(r.estimates) == _ALL | {"ey_policy[+0.5 capped]", "ate_policy[+0.5 capped vs n]"}
    _labels(r.estimates, {_DIFF}, property_only=True)


@pytest.mark.parametrize("k", [20, 320])
@pytest.mark.parametrize("delta,cap", [(0.49, 3.0), (0.25, None), (0.5, 2.9)])
def test_t21_cached_shift_cannot_be_redeclared(k: int, delta: float, cap: float | None) -> None:
    r = _density_fit(_KNOWN, (_N, Shift(delta, cap, name="a")), density_bins=k)
    for saved in (False, True):
        replay = _replay(r, saved=saved, policies=_PAIR)
        _same(r.estimates, replay)
        _labels(replay, set(), _UNVERIFIED)
    if delta == 0.25 and k == 320:
        _labels(r.estimates, _ALL)
        with mock.patch.object(_support, "_shift_maps_match", return_value=True):
            control = _replay(r, policies=_PAIR)
        _same(r.estimates, control)
        _labels(control, _ALL)


@pytest.mark.parametrize("k", [20, 320])
def test_t21_cached_reference_and_true_reversal(k: int) -> None:
    forward = _density_fit(_KNOWN, _PAIR, density_bins=k, reference="n", oracle_q=k == 20)
    reverse = _density_fit(_KNOWN, _PAIR, density_bins=k, reference="a", oracle_q=k == 20)
    reversed_name = "ate_policy[n vs a]"
    for r, diff, other in ((forward, _DIFF, "a"), (reverse, reversed_name, "n")):
        assert r.estimates.keys() == _MEANS | {diff}
        eligible = _MEANS | {diff} if k == 320 else {diff}
        _labels(r.estimates, eligible, property_only=k == 20)
        replay = _replay(r, reference=other)
        _same(r.estimates, replay)
        _labels(replay, eligible, property_only=k == 20)
        swapped = _replay(r, policies=(Shift(0.5, 3.0, name="n"), Shift(0.0, None, name="a")))
        _same(r.estimates, swapped)
        _labels(swapped, set(), _UNVERIFIED)
    e = forward.estimates[_DIFF]
    rev = reverse.estimates[reversed_name]
    assert e.psi > 0 and e.std_error > 0
    assert _numbers(rev) == pytest.approx((-e.psi, e.std_error, -e.ci[1], -e.ci[0]))
    np.testing.assert_allclose(rev.influence_curve, -e.influence_curve, atol=1e-12)


@pytest.mark.parametrize("k,reference", [(320, "a"), (320, "n"), (20, "n")])
def test_t21_replay_checks_only_the_requested_cached_comparisons(k: int, reference: str) -> None:
    r = _density_fit(_KNOWN, (_N, _A, _B), density_bins=k, reference=reference)
    other = "a" if reference == "n" else "n"
    means = _MEANS | {"ey_policy[b]"}
    diffs = {f"ate_policy[{arm} vs {reference}]" for arm in (other, "b")}
    assert r.estimates.keys() == means | diffs
    for targets, names in (
        (("ate_policy",), diffs),
        (("ey_policy", "ate_policy"), means | diffs),
        (("ey_policy",), means),
    ):
        expected = {name: r.estimates[name] for name in names}
        for saved in (True, False):
            replay = _replay(r, reference=other, targets=targets, saved=saved)
            _same(expected, replay)
            if reference == "a" and names & diffs:
                _labels(replay, set(), POLICY_MAP_OPENING, "comparison 'b' vs 'a' was not measured")
                with mock.patch.object(_support, "_shift_reference", return_value=other):
                    control = _replay(r, reference=other, targets=targets, saved=saved)
                _same(expected, control)
                _labels(control, names)
            else:
                _labels(replay, names if k == 320 else names & {_DIFF}, property_only=k == 20)


@pytest.mark.parametrize("k", [20, 320])
def test_t21_requires_consistent_evidence_on_every_draw(k: int) -> None:
    r = _density_fit(_KNOWN, _PAIR, density_bins=k, n=400)
    n = r.nuisance
    p = n.policies
    density = n.diagnostics["density"]
    c = classify(r.estimator, r.data, r.config.estimands)

    def stamp(*draws: Any) -> Any:
        return _support.resolved_policy_maps(c, r.estimator, draws, r.config.estimands)

    def check(reason: str, *draws: Any) -> None:
        actual = stamp(*draws)
        for name in _ALL:
            support = _support.support_for(actual, "influence_curve", estimand=name)
            assert support.label == "experimental" and support.evidence == ()
            assert support.reason.count(reason) == 1

    def grid(**options: Any) -> Any:
        return replace(n, diagnostics={"density": replace(density, **options)})

    assert _support.support_for(stamp(n, n), "influence_curve", estimand=_DIFF).label == "supported"
    route_gap = "T21 requires a known density fitted in sample."
    assert p._density_route == ("known", ("in_sample",), k)
    for route in (None, ("learned", ("in_sample",), k), ("known", ("stacked",), k)):
        check(route_gap, n, replace(n, policies=replace(p, _density_route=route)))
    check(route_gap, n, replace(n, folds=SimpleNamespace(is_single=False)))
    unknown = "The fitted density core grid is unknown."
    check(unknown, replace(n, diagnostics={}))
    check(unknown, n, grid(realized_core_bins=None))
    check(unknown, n, grid(n_bins=density.n_bins + 1))
    check(unknown, n, grid(core_bins=3, realized_core_bins=3))
    check("T21 used 3 core bins", grid(core_bins=3, realized_core_bins=3, n_bins=k))
    check(_UNVERIFIED, replace(n, policies=replace(p, _map_records=p._map_records[:1])))
    for change in (
        {"pair": (0.25, None)},
        {"source": "fitted"},
        {"source": "tuned"},
        {"kind": "scale"},
        {"role": "natural"},
    ):
        records = (p._map_records[0], p._map_records[1]._replace(**change))
        check(_UNVERIFIED, n, replace(n, policies=replace(p, _map_records=records)))
    reason = "The fitted policy reference is missing, invalid or inconsistent across draws."
    check(reason, n, replace(n, policies=replace(p, reference=1)))
    for code in (None, -1, 2, 0.5, False, np.nan, np.inf, "0"):
        # PolicySet itself refuses invalid codes. Exercise classification of an incomplete cache.
        cached = SimpleNamespace(names=p.names, _map_records=p._map_records, reference=code)
        check(reason, replace(n, policies=cached))
    if k == 20:
        actual = stamp(n, n)
        assert _PROPERTY_GAP in _support.support_for(actual, "influence_curve").reason
        bootstrap = BootstrapResult(
            {name: np.arange(10, dtype=float) for name in _ALL}, 10, 0, "row"
        )
        rebuilt = attach_bootstrap(r, bootstrap, classification=actual)
        for name, e in rebuilt.estimates.items():
            support = e.bootstrap.support
            assert support.label == "experimental"
            assert (_PROPERTY_GAP in support.reason) == (name != _DIFF)


@pytest.mark.parametrize("k,reason", [(20, _PROPERTY_GAP), (3, "T21 used 3 core bins")])
def test_t21_rebuilt_band_keeps_the_grid_reason_once(k: int, reason: str) -> None:
    r = _density_fit(_KNOWN, _PAIR, density_bins=k, n=400)
    band = SimpleNamespace(kind="mammen", n_replicates=10000)
    combined = _support.combine_support(e.support for e in r.estimates.values())
    rebuilt = r._projection_band_support(sorted(_ALL), band, ())
    for s in (combined, rebuilt):
        assert s.label == "experimental" and s.reason.count(reason) == 1
    first = r._repeats[0]
    missing = replace(first, nuisance=replace(first.nuisance, diagnostics={}))
    repeated = replace(r, _repeats=(first, missing))
    actual = repeated._projection_band_support(sorted(_ALL), band, repeated.repeats)
    assert actual.label == "experimental"
    assert actual.reason.count("The fitted density core grid is unknown.") == 1


@pytest.mark.parametrize("k", [20, 320])
def test_t21_learned_family_remains_a_near_miss(k: int) -> None:
    from sklearn.linear_model import LogisticRegression

    r = _density_fit(
        _LEARNED,
        _PAIR,
        density_bins=k,
        cross_fit=False,
        n=400,
        q_bounds=None,
        treatment_learner=LogisticRegression(max_iter=1000),
    )
    assert set(r.estimates) == _ALL
    for e in r.estimates.values():
        assert e.support.label == "experimental" and e.support.row is None
        assert "Nearest row: T21" in e.support.reason
        assert "density_learner_family='donsker'" in e.support.reason
    oracle = _density_fit(_KNOWN, _PAIR, density_bins=k, n=400).estimator.treatment_learner
    for saved in (False, True):
        replay = _replay(r, saved=saved, treatment_learner=oracle)
        _same(r.estimates, replay)
        _labels(replay, set(), "T21 requires a known density fitted in sample.")


@pytest.mark.parametrize("k,cap", [(40, 3.0), (40, 5.0), (20, 5.0), (None, 5.0)])
def test_t21_stacked_learned_grid_and_map_are_separate(k: int | None, cap: float) -> None:
    assert learned.DENSITY_BINS == 40 and learned.SHIFT_OF["capped"] == (0.5, 5.0)
    r = _density_fit(_LEARNED, (_N, Shift(0.5, cap, name="a")), density_bins=k)
    if k == 40:
        _check_outputs(r, _LEARNED, _ALL, "'a' shifts by +0.5 with cap 3" if cap == 3 else "")
    else:
        assert set(r.estimates) == _ALL
        for e in r.estimates.values():
            assert e.support.label == "experimental" and e.support.row is None
            assert f"Nearest row: {_LEARNED}" in e.support.reason
            assert ("density_bins=20" if k == 20 else "density_bins='rule'") in e.support.reason
            assert POLICY_MAP_OPENING not in e.support.reason

    if cap == 5:
        for saved in (False, True):
            replay = _replay(r, saved=saved, density_bins=40)
            _same(r.estimates, replay)
            for estimate in replay.values():
                support = estimate.support
                assert support.row == _LEARNED
                assert support.label == ("supported" if k == 40 else "experimental")
                assert bool(support.evidence) == (k == 40)
                if k != 40:
                    assert "explicit 40-bin setting" in support.reason

    if k == 40 and cap == 5:
        n = r.nuisance
        p = n.policies
        assert p._density_route == ("learned", ("stacked",), 40)
        c = classify(r.estimator, r.data, r.config.estimands)
        for other in (
            replace(n, diagnostics={}),
            replace(n, diagnostics={"density": replace(n.diagnostics["density"], core_bins=20)}),
            replace(n, folds=SimpleNamespace(is_single=True)),
            *(
                replace(n, policies=replace(p, _density_route=route))
                for route in (
                    None,
                    ("learned", ("stacked",), "rule"),
                    ("learned", ("stacked", "repeated"), 40),
                    ("learned", ("stacked", "supplied_plan"), 40),
                    ("learned", ("in_sample",), 40),
                    ("known", ("stacked",), 40),
                )
            ),
        ):
            stamp = _support.resolved_policy_maps(c, r.estimator, (n, other), r.config.estimands)
            support = _support.support_for(stamp, "influence_curve", estimand=_DIFF)
            assert support.label == "experimental" and support.evidence == ()
            assert support.reason.count("explicit 40-bin setting") == 1

        first = r._repeats[0]
        missing = replace(first, nuisance=replace(n, diagnostics={}))
        repeated = replace(r, _repeats=(first, missing))
        band = SimpleNamespace(kind="mammen", n_replicates=10000)
        rebuilt = repeated._projection_band_support(sorted(_ALL), band, repeated.repeats)
        assert rebuilt.label == "experimental"
        assert rebuilt.reason.count("explicit 40-bin setting") == 1

        for saved in (False, True):
            changed = _replay(r, saved=saved, policies=(_N, Shift(1.0, None, name="a")))
            _same(r.estimates, changed)
            for e in changed.values():
                assert e.support.label == "experimental" and e.support.evidence == ()
                assert e.support.reason.count(_UNVERIFIED) == 1
