"""The arm leverage correction and label on the compositions that skipped them (X151-F5 0.2.12).

The plans repository's ``rows/X151/fixes/F5/v0212/plan.md``, section 2.1, states the rule. A
composition whose clever covariate is an arm indicator over a propensity (a deterministic
regime) is corrected on the rows that follow it. Elsewhere (a contrast of regimes that share
rows, an incremental tilt and the other compositions, the longitudinal engines) the estimate
takes the sparse-arm label where the smallest row count among the arms its clever covariate
divides by is under the floor, so a well-supported fit is unchanged. Each check pairs a sparse
fit with a balanced one, and the mutation that returns the report unchanged (the early return
these compositions had) fails it.
"""

from __future__ import annotations

import sys
import warnings
from typing import Any

import numpy as np
import pandas as pd
import pytest

from cleverly._inference_status import ARM_SUPPORT_FLOOR, SPARSE_ARM_STATUS
from cleverly.estimators import TMLE
from cleverly.interventions import Incremental, Rule, Static
from tests.conftest import FAST_KWARGS

TMLE_MODULE = sys.modules[TMLE.__module__]


def _frame(n: int, intercept: float, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    x = rng.normal(size=n)
    p1 = 1.0 / (1.0 + np.exp(-(intercept + 1.0 * x)))
    a = rng.binomial(1, p1)
    return pd.DataFrame({"x": x, "a": a, "y": rng.binomial(1, 0.3 + 0.2 * a)})


def _fit(frame: pd.DataFrame, **options: Any) -> Any:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        fitted = TMLE(**{**FAST_KWARGS, **options}).fit(
            frame, outcome="y", treatment="a", covariates=["x"]
        )
    return fitted.single() if hasattr(fitted, "single") else fitted


def _dynamic(threshold: float, name: str) -> Rule:
    return Rule(lambda w: np.where(w["x"] > threshold, 1, 0), name=name, rule_kind="known")


# A regime's curve reads the bounded fitted mechanism: the calibrated variance propensity
# (X151-F18) does not apply to regimes. The arm fit it is compared with turns the calibration off
# too, so both read the same weights.
@pytest.fixture(scope="module")
def plain() -> Any:
    return _fit(_frame(400, -1.2), estimands=("ey1", "ey0", "ate"), calibrate_propensity=False)


@pytest.fixture(scope="module")
def regimes() -> Any:
    return _fit(
        _frame(400, -1.2),
        interventions=[Static(1, name="treat"), Static(0, name="ctrl"), _dynamic(0.8, "dyn")],
    )


def test_a_static_regime_takes_the_arm_means_factor_and_label(plain: Any, regimes: Any) -> None:
    arm = plain.estimates["ey1"].leverage
    regime = regimes.estimates["ey_regime[treat]"].leverage
    assert arm is not None and regime is not None
    assert regime.label_count == pytest.approx(arm.label_count, rel=1e-10)
    assert regime.multiplier == pytest.approx(arm.multiplier, rel=1e-10)
    assert regime.df == pytest.approx(arm.df, rel=1e-10)
    assert regimes.estimates["ey_regime[treat]"].inference == plain.estimates["ey1"].inference


def test_two_static_regimes_give_the_ates_factor(plain: Any) -> None:
    """Two static regimes alone target the arm columns, so their residual shares are the ATE's."""
    statics = _fit(
        _frame(400, -1.2), interventions=[Static(1, name="treat"), Static(0, name="ctrl")]
    )
    ate = plain.estimates["ate"].leverage
    contrast = statics.estimates["ate_regime[ctrl vs treat]"].leverage
    assert ate is not None and contrast is not None
    assert len(contrast.arms) == 2
    assert contrast.multiplier == pytest.approx(ate.multiplier, rel=1e-6)
    assert contrast.label_count == pytest.approx(ate.label_count, rel=1e-10)
    assert sorted(contrast.shares) == pytest.approx(sorted(ate.shares), rel=1e-6)


def test_a_dynamic_regime_reads_its_own_followers(plain: Any, regimes: Any) -> None:
    dynamic = regimes.estimates["ey_regime[dyn]"].leverage
    one, zero = plain.estimates["ey1"].leverage, plain.estimates["ey0"].leverage
    assert dynamic is not None and one is not None and zero is not None
    assert not np.isclose(dynamic.multiplier, one.multiplier, rtol=1e-4)
    assert not np.isclose(dynamic.multiplier, zero.multiplier, rtol=1e-4)
    # The mutation: the early return leaves the regime mean uncorrected.
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(TMLE, "_leveraged", lambda self, estimates, *a, **k: dict(estimates))
        skipped = _fit(
            _frame(400, -1.2),
            interventions=[Static(1, name="treat"), Static(0, name="ctrl"), _dynamic(0.8, "dyn")],
        )
    assert skipped.estimates["ey_regime[dyn]"].leverage is None


def test_two_dynamic_regimes_that_share_rows_give_a_labelled_contrast(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A sparse treated arm (P(A = 1) about 0.08) and two rules that treat nearly everyone: the
    followers share most rows, so the contrast has no derived factor and is labelled."""
    # The check for a level with one outcome value comes first (test_constant_level.py).
    monkeypatch.setattr(TMLE, "_check_levels", False)
    fitted = _fit(
        _frame(300, -2.8, seed=2),
        interventions=[_dynamic(-2.5, "most"), _dynamic(-2.0, "nearly")],
    )
    contrast = fitted.estimates["ate_regime[nearly vs most]"]
    assert contrast.leverage is None
    assert contrast.inference == SPARSE_ARM_STATUS


def test_an_incremental_tilt_is_labelled_below_the_floor_only() -> None:
    sparse = _fit(_frame(250, -3.0, seed=1), incremental=[Incremental(2.0)])
    balanced = _fit(_frame(400, 0.0, seed=1), incremental=[Incremental(2.0)])
    assert {e.inference for e in sparse.estimates.values()} == {SPARSE_ARM_STATUS}
    assert SPARSE_ARM_STATUS not in {e.inference for e in balanced.estimates.values()}
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(TMLE, "_leveraged", lambda self, estimates, *a, **k: dict(estimates))
        skipped = _fit(_frame(250, -3.0, seed=1), incremental=[Incremental(2.0)])
    assert SPARSE_ARM_STATUS not in {e.inference for e in skipped.estimates.values()}


# ------------------------------------------------- baseline strata


def _sparse_stratum(n: int = 4000, n_sparse: int = 80, seed: int = 3) -> pd.DataFrame:
    """A stratum ``S = 1`` of 80 rows, about 12 of them treated, beside a balanced ``S = 0``.

    The weights of the two strata are of one size, so a count over the whole sample stays far
    above every floor and only the count inside ``S = 1`` is under one.
    """
    rng = np.random.default_rng(seed)
    s = (np.arange(n) >= n - n_sparse).astype(int)
    x = rng.uniform(size=n)
    a = rng.binomial(1, np.where(s == 1, 0.2, 0.5))
    y = rng.binomial(1, 0.3 + 0.2 * a)
    return pd.DataFrame({"x": x, "S": s, "a": a, "y": y})


def _stratified_fit(**options: Any) -> Any:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        fitted = TMLE(**{**FAST_KWARGS, **options}).fit(
            _sparse_stratum(), outcome="y", treatment="a", covariates=["x", "S"], strata=["S"]
        )
    return fitted.single()


def _by_stratum(result: Any) -> dict[str, set[str]]:
    """The statuses of the marginal estimates and of each stratum's."""
    out: dict[str, set[str]] = {"all": set(), "S=0": set(), "S=1": set()}
    for name, estimate in result.estimates.items():
        scope = next((s for s in ("S=0", "S=1") if name.endswith(f"[{s}]")), "all")
        out[scope].add(estimate.inference)
    assert all(out.values())
    return out


def _learned_rule() -> dict[str, Any]:
    from cleverly.bases import Modifiers
    from cleverly.interventions import LearnedRule

    modifiers = Modifiers(["S"], levels={"S": (0, 1)})
    rule = LearnedRule(loss="ep", modifiers=modifiers)
    return {"learned_rule": rule, "cv_evaluation": True, "n_folds": 2}


def _msm() -> dict[str, Any]:
    from cleverly.msm import MSM

    return {"msm": MSM.linear()}


def _policy() -> dict[str, Any]:
    from cleverly.interventions import RiskRatioTilt

    return {"policies": [RiskRatioTilt(2.0, name="tilt")]}


@pytest.mark.parametrize(
    "options",
    [
        pytest.param(lambda: {"incremental": [Incremental(2.0)], "cross_fit": False}, id="ipsi"),
        pytest.param(_learned_rule, id="learned_rule"),
        pytest.param(_msm, id="msm"),
        pytest.param(_policy, id="policy"),
    ],
)
def test_a_composition_counts_each_stratums_own_rows(options: Any) -> None:
    result = _stratified_fit(**options())
    statuses = _by_stratum(result)
    assert statuses["S=1"] == {SPARSE_ARM_STATUS}
    assert SPARSE_ARM_STATUS not in statuses["all"] | statuses["S=0"]
    for name, estimate in result.estimates.items():
        if name.endswith("[S=1]"):
            assert estimate.support.label == "experimental"


def test_a_static_regime_takes_the_arm_means_factor_in_every_stratum() -> None:
    """The regime that treats everyone is the treated arm, inside a stratum as on the sample."""
    arms = _stratified_fit(estimands=("ey1", "ey0", "ate"), calibrate_propensity=False)
    regimes = _stratified_fit(interventions=[Static(1, name="treat"), Static(0, name="ctrl")])
    names = {
        "ey1": "ey_regime[treat]",
        "ey0": "ey_regime[ctrl]",
        "ate": "ate_regime[ctrl vs treat]",
    }
    for suffix in ("", "[S=0]", "[S=1]"):
        for arm_name, regime_name in names.items():
            arm, regime = arms[arm_name + suffix], regimes[regime_name + suffix]
            assert regime.leverage is not None, regime_name + suffix
            assert regime.leverage.label_count == pytest.approx(arm.leverage.label_count, rel=1e-10)
            assert regime.leverage.multiplier == pytest.approx(arm.leverage.multiplier, rel=1e-6)
            assert regime.inference == arm.inference
    # The witnesses: the sparse stratum is labelled and corrected, and no other scope is.
    assert _by_stratum(regimes)["S=1"] >= {SPARSE_ARM_STATUS}
    assert regimes["ey_regime[treat][S=1]"].inference == SPARSE_ARM_STATUS
    assert regimes["ey_regime[treat][S=1]"].leverage.multiplier > 1.1
    assert SPARSE_ARM_STATUS not in _by_stratum(regimes)["all"] | _by_stratum(regimes)["S=0"]


def test_a_regime_no_row_of_a_stratum_follows_is_labelled_there() -> None:
    """An empty scope has no count to read, which must not pass for a large one."""
    frame = _sparse_stratum()
    against = frame.loc[(frame["S"] == 1) & (frame["a"] == 0), "x"].to_numpy()
    treated = frame.loc[(frame["S"] == 1) & (frame["a"] == 1), "x"].to_numpy()

    def opposite(w: Any) -> Any:
        # In S = 1 it assigns the arm each row did not take; in S = 0 it treats everyone.
        return np.where(np.isin(w["x"], treated) & ~np.isin(w["x"], against), 0, 1)

    result = _stratified_fit(
        interventions=[Static(0, name="ctrl"), Rule(opposite, name="none", rule_kind="known")]
    )
    lone = result["ey_regime[none][S=1]"]
    assert lone.inference == SPARSE_ARM_STATUS and lone.leverage is None
    assert result["ate_regime[none vs ctrl][S=1]"].inference == SPARSE_ARM_STATUS
    assert result["ey_regime[none][S=0]"].inference != SPARSE_ARM_STATUS


# ------------------------------------------------- the labelled compositions (review 1, M4)


def _composition_frame(n: int, intercept: float, seed: int = 1) -> pd.DataFrame:
    """A binary treatment with ``P(A = 1)`` set by ``intercept``, a binary modifier ``v``, a
    binary intermediate ``Z`` and a treatment-recording flag ``DeltaA`` (85% recorded)."""
    rng = np.random.default_rng(seed)
    x = rng.normal(size=n)
    v = rng.binomial(1, 0.5, n).astype(float)
    a = rng.binomial(1, 1.0 / (1.0 + np.exp(-(intercept + x))))
    z = rng.binomial(1, 0.5, n).astype(float)
    y = rng.binomial(1, 0.3 + 0.2 * a + 0.1 * z)
    return pd.DataFrame(
        {"x": x, "v": v, "a": a, "y": y, "Z": z, "DeltaA": rng.binomial(1, 0.85, n)}
    )


def _composition_fit(kind: str, frame: pd.DataFrame) -> Any:
    from sklearn.linear_model import LogisticRegression

    from cleverly.bases import Linear, Modifiers
    from cleverly.effect_modification import EffectModification
    from cleverly.interventions import LearnedRule, RiskRatioTilt
    from cleverly.msm import MSM

    options: dict[str, Any] = dict(FAST_KWARGS)
    keywords: dict[str, Any] = {"outcome": "y", "treatment": "a", "covariates": ["x", "v"]}
    if kind == "learned_rule":
        modifiers = Modifiers(["v"], levels={"v": (0.0, 1.0)})
        options["learned_rule"] = LearnedRule(loss="ep", modifiers=modifiers)
    elif kind == "policies":
        options["policies"] = [RiskRatioTilt(2.0, name="tilt")]
    elif kind == "msm":
        options["msm"] = MSM.linear()
    elif kind == "effect_modification":
        options["effect_modification"] = EffectModification(
            Linear(["v"]), Modifiers(["v"]), "difference"
        )
    elif kind == "treatment_observation":
        frame = frame.assign(a=frame["a"].where(frame["DeltaA"] == 1))
        options.update(
            missingness_learner=LogisticRegression(max_iter=1000),
            cross_fit=False,
            estimands=("ey1", "ey0", "ate"),
        )
        keywords["treatment_delta"] = "DeltaA"
    elif kind == "intermediate":
        keywords["intermediate"] = "Z"
    keep = {keywords.get("intermediate"), keywords.get("treatment_delta")}
    frame = frame.drop(columns=[c for c in ("Z", "DeltaA") if c not in keep])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        fitted = TMLE(**options).fit(frame, **keywords)
    if kind == "intermediate":
        fitted = fitted[0.0]
    return fitted.single() if hasattr(fitted, "single") else fitted


#: Each labelled composition and the size of its balanced frame: the treatment-observation fit
#: is in sample (floor ``ARM_SUPPORT_FLOOR_IN_SAMPLE``, 160) with 15% of treatments unrecorded,
#: and its smallest arm count reads about 155 at n = 1,600 and 420 at n = 4,000.
LABELLED = {
    "learned_rule": 500,
    "policies": 500,
    "msm": 500,
    "effect_modification": 500,
    "treatment_observation": 4000,
    "intermediate": 500,
}


@pytest.mark.parametrize("kind", list(LABELLED))
def test_a_labelled_composition_is_labelled_below_the_floor_only(kind: str) -> None:
    """A sparse treated arm (P(A = 1) about 0.08) labels every estimate of the composition with
    the reason that the correction is not derived for it; a balanced fit labels none. The
    mutation that returns the report unchanged for the composition (its old early return in
    ``_leveraged``) leaves the sparse fit unlabelled and fails."""
    sparse = _composition_fit(kind, _composition_frame(300, -2.9))
    assert {e.inference for e in sparse.estimates.values()} == {SPARSE_ARM_STATUS}, kind
    assert all(e.leverage is None for e in sparse.estimates.values())
    balanced = _composition_fit(kind, _composition_frame(LABELLED[kind], 0.0))
    assert SPARSE_ARM_STATUS not in {e.inference for e in balanced.estimates.values()}, kind
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(
            TMLE, "_composition_labelled", lambda self, estimates, *a, **k: dict(estimates)
        )
        skipped = _composition_fit(kind, _composition_frame(300, -2.9))
    assert SPARSE_ARM_STATUS not in {e.inference for e in skipped.estimates.values()}, kind


def _hand_count(
    a: np.ndarray, w: np.ndarray, prop: Any, mechanism: Any, scope: np.ndarray, extra: Any
) -> float:
    """The smallest arm share of ``w / (g d)`` over each arm's rows in ``scope``, by hand."""
    from cleverly.inference.influence import arm_variance_share

    out = np.inf
    for arm in (0.0, 1.0):
        mask = scope & (a == arm)
        j = prop.column_for(arm)
        d: Any = 1.0 if extra is None else (extra[mask] if extra.ndim == 1 else extra[mask, j])
        out = min(out, arm_variance_share(w[mask] / (mechanism[mask, j] * d)))
    return float(out)


@pytest.mark.parametrize("kind", ["treatment_observation", "intermediate"])
def test_a_divided_composition_counts_its_own_rows_and_divisor(kind: str) -> None:
    """The two compositions with a divisor read it and their rows (review 1, M4): the count is
    the smallest arm share of w / (g d) over the arm's rows in scope, with d = P(Delta_A = 1 | W)
    on the rows with a recorded treatment, or d = P(Z = z | A, W) on the rows at Z = z. The count
    without the divisor, or over every row of the arm, differs."""
    from cleverly.estimators import _arm_leverage

    calls: list[dict[str, Any]] = []
    mechanisms: list[Any] = []
    original_count, original_base = _arm_leverage.composition_count, _arm_leverage._base_mechanism

    def base(*args: Any, **kwargs: Any) -> Any:
        mechanisms.append(original_base(*args, **kwargs))
        return mechanisms[-1]

    def count(nuisance: Any, data: Any, config: Any, **kwargs: Any) -> float:
        value = original_count(nuisance, data, config, **kwargs)
        calls.append({**kwargs, "nuisance": nuisance, "data": data, "value": value})
        calls[-1]["mechanism"] = mechanisms[-1]
        return value

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(TMLE_MODULE, "composition_count", count)
        patch.setattr(_arm_leverage, "_base_mechanism", base)
        _composition_fit(kind, _composition_frame(600, -1.0))
    assert calls
    levels = set()
    for call in calls:
        data, nuisance = call["data"], call["nuisance"]
        divisor = np.asarray(call["divisor"], dtype=float)
        rows = np.asarray(call["rows"], dtype=bool)
        a = np.nan_to_num(np.asarray(data.treatment, dtype=float), nan=-1.0)
        if kind == "treatment_observation":
            assert np.array_equal(rows, np.asarray(data.treatment_recorded, bool))
            np.testing.assert_allclose(divisor, np.asarray(nuisance.treatment_observation, float))
        else:
            # One fit per level z of Z: its rows are the rows at Z = z.
            z = np.asarray(data.intermediate, dtype=float)
            (level,) = {float(v) for v in z[rows]}
            assert np.array_equal(rows, z == level)
            levels.add(level)
        w = np.asarray(data.weights, dtype=float)
        prop, mechanism = nuisance.propensity, call["mechanism"]

        assert call["value"] == pytest.approx(
            _hand_count(a, w, prop, mechanism, rows, divisor), rel=1e-10
        )
        assert not np.isclose(
            call["value"], _hand_count(a, w, prop, mechanism, rows, None), rtol=1e-6
        )
        if kind == "intermediate":
            # Every row of the arm, at either level of Z, is not the composition's scope.
            assert not np.isclose(
                call["value"], _hand_count(a, w, prop, mechanism, a >= 0.0, divisor), rtol=1e-6
            )
    if kind == "intermediate":
        assert levels == {0.0, 1.0}


def _plain_estimate(name: str = "ey1", n: int = 40) -> Any:
    from cleverly.inference import make_estimate

    t = np.arange(n, dtype=float)
    curve = np.sin(1.3 * t) + 0.2 * np.cos(0.7 * t)
    return make_estimate(name, 0.4, curve - curve.mean(), n=n, rule_widened=False)


def test_a_composition_without_a_count_is_labelled() -> None:
    """A composition whose draw exposes no fitted arm mechanism (a Riesz representer, an unfitted
    propensity) has no count: it reads ``nan`` and is labelled with the uncorrected reason, where
    it used to read ``inf`` and pass unlabelled (review 1, S1). ``inf``, no arm in scope, is
    unchanged."""
    from types import SimpleNamespace

    from cleverly.estimators._arm_leverage import composition_count, label_sparse_arms

    riesz = SimpleNamespace(riesz=object(), propensity=None)
    assert np.isnan(composition_count(riesz, None, None))  # type: ignore[arg-type]
    report = {"ey1": _plain_estimate()}
    labelled = label_sparse_arms(report, ("ey1",), float("nan"), 20.0, None, what="rows")
    assert labelled["ey1"].inference == SPARSE_ARM_STATUS
    unread = label_sparse_arms(report, ("ey1",), float("inf"), 20.0, None, what="rows")
    assert unread["ey1"].inference == report["ey1"].inference


@pytest.mark.parametrize("draws", [(500.0, float("nan")), (float("nan"), 500.0)])
def test_a_draw_without_a_count_labels_the_report(
    monkeypatch: pytest.MonkeyPatch, draws: tuple[float, float]
) -> None:
    """Of two draws, one with a count well above the floor and one without a count, the report
    is labelled whichever comes first (review 2, m-new-1). ``min()`` keeps a ``nan`` only when
    it comes first, so the mutation that drops the guard leaves the finite-first order
    unlabelled."""
    from types import SimpleNamespace

    module = sys.modules[TMLE.__module__]
    counts = iter(draws)
    monkeypatch.setattr(module, "composition_count", lambda *args, **kwargs: next(counts))
    monkeypatch.setattr(module, "_regime_rows", lambda nuisance, data, regime: None)
    draw = SimpleNamespace(treatment_observation=None, intermediate=None, regimes=None)
    report = {"ey1": _plain_estimate()}
    labelled = TMLE._composition_labelled(
        TMLE(**FAST_KWARGS),
        report,
        SimpleNamespace(strata=None, n=4),  # type: ignore[arg-type]
        SimpleNamespace(cross_fit=True),  # type: ignore[arg-type]
        [draw, draw],  # type: ignore[list-item]
        [None, None],
        None,
        None,
    )
    assert labelled["ey1"].inference == SPARSE_ARM_STATUS
    assert report["ey1"].inference != SPARSE_ARM_STATUS


@pytest.mark.parametrize("effective_n", [0.0, -1.0, float("nan")])
def test_a_history_no_row_follows_is_labelled(effective_n: float) -> None:
    """A regimen whose final-node count is 0 (no row follows it) is below the floor, and an
    undefined count is "no count"; both are labelled (review 1, S1). They used to be skipped."""
    from types import SimpleNamespace

    from cleverly.longitudinal.estimator import sparse_history_labels

    report = {"ey_regimen[never]": _plain_estimate("ey_regimen[never]")}
    followed = SimpleNamespace(effective_n=500.0)
    empty = SimpleNamespace(effective_n=effective_n)
    out = sparse_history_labels(report, [{"ey_regimen[never]": (followed, empty)}], None)
    assert out["ey_regimen[never]"].inference == SPARSE_ARM_STATUS
    kept = sparse_history_labels(report, [{"ey_regimen[never]": (followed,)}], None)
    assert kept["ey_regimen[never]"].inference == report["ey_regimen[never]"].inference


def test_a_policy_reads_only_the_arms_it_assigns() -> None:
    """A categorical policy's count reads the rows its clever covariate is nonzero on: an arm it
    never assigns (ratio 0 on that arm's rows) is out of scope (review 1, S2). A risk-ratio tilt
    of a binary treatment assigns both arms, so it reads every row."""
    from types import SimpleNamespace

    ratio = np.array([[0.0], [1.4], [0.8], [0.0], [2.0]])
    policy = SimpleNamespace(policies=SimpleNamespace(is_discrete=True, ratio=ratio), regimes=None)
    rows = TMLE_MODULE._regime_rows(policy, None)
    assert rows.tolist() == [False, True, True, False, True]
    from cleverly.interventions import RiskRatioTilt

    seen: list[Any] = []
    original = TMLE_MODULE._regime_rows

    def recording(nuisance: Any, data: Any, regime: int | None = None) -> Any:
        assert regime is None
        seen.append(original(nuisance, data))
        return seen[-1]

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(TMLE_MODULE, "_regime_rows", recording)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            TMLE(**FAST_KWARGS, policies=[RiskRatioTilt(2.0, name="tilt")]).fit(
                _composition_frame(300, -1.0).drop(columns=["Z", "DeltaA"]),
                outcome="y",
                treatment="a",
                covariates=["x", "v"],
            )
    assert seen and all(r is not None and r.all() for r in seen)


# ------------------------------------------------- the value of one rule is one block (X329)


def _follower_calls(fit: Any) -> tuple[Any, list[dict[str, Any]]]:
    """The result of ``fit()`` and every :func:`composition_count` call it made."""
    calls: list[dict[str, Any]] = []
    original = TMLE_MODULE.composition_count

    def count(nuisance: Any, data: Any, config: Any, **kwargs: Any) -> float:
        value = original(nuisance, data, config, **kwargs)
        calls.append(dict(kwargs, nuisance=nuisance, data=data, config=config, value=value))
        return value

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(TMLE_MODULE, "composition_count", count)
        return fit(), calls


def _by_arm(patch: pytest.MonkeyPatch) -> None:
    """The mutation: every estimate goes back to the smaller arm's count."""
    patch.setattr(TMLE_MODULE, "_own_regime", lambda *args, **kwargs: None)


def _learned_fit(kind: str) -> Any:
    """A cross-fitted learned-rule fit whose rule treats a minority, by the factor it adds."""
    from sklearn.linear_model import LogisticRegression

    from cleverly.interventions import LearnedRule

    rng = np.random.default_rng(11)
    n = 900
    x, s = rng.uniform(-1, 1, n), rng.binomial(1, 0.5, n)
    arms = 3 if kind == "three_arms" else 2
    a = np.where(rng.uniform(size=n) < 0.4 + 0.15 * x, 1, 0)
    if arms == 3:
        a = np.where(rng.uniform(size=n) < 0.3, 2, a)
    y = rng.binomial(1, 1 / (1 + np.exp(-(0.4 + (a == 1) * (2.5 * x - 1.2) - 0.5 * (a == 2)))))
    frame = pd.DataFrame({"x": x, "S": s, "a": a, "y": y})
    options: dict[str, Any] = {"n_folds": 3, "cv_evaluation": True}
    keywords: dict[str, Any] = {}
    if kind == "weights":
        keywords["weights"] = "w"
        frame["w"] = rng.uniform(0.3, 3.0, n)
    elif kind == "strata":
        keywords["strata"] = ["S"]
    elif kind == "optimal":
        options["estimands"] = ("ey_optimal_rule",)
    elif kind == "repeats":
        options["repeats"] = 2
    elif kind == "clusters":
        keywords["id"] = "g"
        frame["g"] = np.repeat(np.arange(n // 5), 5)
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import PolynomialFeatures

    options["outcome_learner"] = make_pipeline(
        PolynomialFeatures(2, include_bias=False), LogisticRegression(C=10.0, max_iter=2000)
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        fitted = TMLE(**{**FAST_KWARGS, **options}, learned_rule=LearnedRule()).fit(
            frame, outcome="y", treatment="a", covariates=["x", "S"], **keywords
        )
    return fitted.single()


@pytest.mark.parametrize(
    "kind", ["plain", "weights", "three_arms", "strata", "optimal", "repeats", "clusters"]
)
def test_a_learned_rules_value_counts_its_followers_as_a_known_rule_does(kind: str) -> None:
    """The count of a cross-fitted learned rule's value is the hand count of ``w / (g pi)`` over
    every row that follows the rule, with ``w`` the weight of the reported estimate. At equal
    fold masses it equals the label count that ``regime_counts`` gives the same rule declared as
    a known regime. The smaller arm's count differs on every case. With
    clusters the count is over clusters."""
    from cleverly.estimators import _arm_leverage
    from cleverly.inference.influence import arm_variance_share

    result, calls = _follower_calls(lambda: _learned_fit(kind))
    assert calls and all(call["one_block"] for call in calls)
    assert len(calls) == {"strata": 3, "repeats": 2}.get(kind, 1)
    for call in calls:
        nuisance, data, config = call["nuisance"], call["data"], call["config"]
        rows = np.asarray(call["rows"], dtype=bool)
        a = np.asarray(data.treatment, dtype=int)
        index = np.arange(data.n)
        follows = np.asarray(nuisance.regimes.values, dtype=float)[index, a, 0] == 1.0
        columns = np.array([nuisance.propensity.column_for(float(c)) for c in data.arm_codes])
        g = _arm_leverage._base_mechanism(nuisance, config, None)[index, columns[a]]
        # The report averages the folds equally, so a row's weight divides by its fold's mass, and
        # on a stratified fit by the mass of its fold in its stratum, times the stratum's share.
        w = np.asarray(data.weights, dtype=float)
        cells = np.zeros(data.n) if data.strata is None else np.asarray(data.strata)
        reported = w.copy()
        for _, test in nuisance.folds:
            for cell in set(cells[test].tolist()):
                inside = test[cells[test] == cell]
                reported[inside] *= w[cells == cell].sum() / w[inside].sum()
        h = reported / g
        block = rows
        if kind in ("weights", "strata"):
            assert call["value"] != pytest.approx(arm_variance_share((w / g)[block]), rel=1e-6)
        assert not np.any(rows & ~follows)
        if kind == "clusters":
            count = arm_variance_share(h[block], np.asarray(data.cluster)[block])
            assert call["value"] == pytest.approx(count, rel=1e-10)
            assert count < 0.9 * arm_variance_share(h[block])
            continue
        assert call["value"] == pytest.approx(arm_variance_share(h[block]), rel=1e-10)
        by_arm = min(arm_variance_share(h[block & (a == c)]) for c in set(a[block].tolist()))
        assert by_arm < 0.9 * call["value"]
        if rows.sum() == follows.sum() and kind not in ("weights", "strata"):
            known = _arm_leverage.regime_counts(nuisance, data, config)
            assert known is not None
            label = nuisance.regimes.labels[0.0]
            count = known[0][f"ey_regime[{label}]"].label_count
            assert call["value"] == pytest.approx(count, rel=1e-10)
    assert SPARSE_ARM_STATUS not in {e.inference for e in result.estimates.values()}


def _block_count(monkeypatch: pytest.MonkeyPatch, g: Any, **data: Any) -> float:
    """The one-block count over every row at the propensities ``g`` of a constant arm 0."""
    from types import SimpleNamespace

    from cleverly.estimators import _arm_leverage

    n = len(g)
    monkeypatch.setattr(_arm_leverage, "_base_mechanism", lambda *args: np.asarray(g)[:, None])
    nuisance = SimpleNamespace(
        riesz=None,
        propensity=SimpleNamespace(arms=(0.0,), column_for=lambda arm: 0),
        bounded_missingness=lambda bound: None,
    )
    weights = data.pop("weights", None)
    frame = SimpleNamespace(
        n=n, arm_codes=(0.0,), treatment=np.zeros(n), weights=np.ones(n), cluster=None
    )
    for name, value in data.items():
        setattr(frame, name, value)
    config = SimpleNamespace(missingness_bound=0.0)
    return _arm_leverage.composition_count(
        nuisance,  # type: ignore[arg-type]
        frame,  # type: ignore[arg-type]
        config,
        one_block=True,
        weights=weights,
    )


def test_a_small_fold_of_a_stratum_carries_its_weight(monkeypatch: pytest.MonkeyPatch) -> None:
    """Followers 2, 10, 10, 10, 10 of a stratum whose folds hold 4, 20, 20, 20, 20 rows. The two
    in the small fold weigh five times the others, so the 42 followers count for 8100 / 1290,
    under the floor. The observation weights alone read 42."""
    from cleverly.estimators._strata import fold_evaluated_stratum_weights
    from cleverly.inference.influence import arm_variance_share

    folds = np.repeat(np.arange(5), [4, 20, 20, 20, 20])
    data: Any = type("Data", (), {})()
    data.n, data.n_strata, data.strata = 84, 1, np.zeros(84, dtype=int)
    data.weights = np.ones(84)
    with pytest.MonkeyPatch.context() as patch:
        module = sys.modules[fold_evaluated_stratum_weights.__module__]
        patch.setattr(module, "stratum_probabilities", lambda data: np.array([1.0]))
        weights = fold_evaluated_stratum_weights(
            data, [np.flatnonzero(folds == v) for v in range(5)]
        )
    follows = np.arange(84) % 2 == 0
    count = _block_count(monkeypatch, np.full(42, 0.5), weights=weights[follows])
    assert count == pytest.approx(8100 / 1290)
    assert _block_count(monkeypatch, np.full(42, 0.5)) == pytest.approx(42.0)
    assert arm_variance_share(weights[follows]) == pytest.approx(count)


def test_a_clustered_block_counts_its_clusters(monkeypatch: pytest.MonkeyPatch) -> None:
    """Ten followers of one cluster weigh ten times the 990 others, five in each of 198 clusters.
    The rows count for 39.2 and the clusters for under 4. The same weights spread over clusters
    pass the floor."""
    g = np.repeat([0.05, 0.5], [10, 990])
    together = np.concatenate([np.zeros(10), 1 + np.repeat(np.arange(198), 5)])
    assert _block_count(monkeypatch, g) == pytest.approx(39.21, abs=0.01)
    assert _block_count(monkeypatch, g, cluster=together) < 4.0
    apart = np.concatenate([np.arange(10), 10 + np.repeat(np.arange(198), 5)])
    assert _block_count(monkeypatch, g, cluster=apart) > 20.0


@pytest.mark.parametrize("densities", [(0.5, 0.01), (0.01, 0.5)])
def test_each_draw_divides_by_its_own_intermediate_density(
    monkeypatch: pytest.MonkeyPatch, densities: tuple[float, float]
) -> None:
    """The draw with the small density labels the report whichever comes first."""
    from types import SimpleNamespace

    seen: list[float] = []

    def count(*args: Any, divisor: Any, **kwargs: Any) -> float:
        seen.append(float(divisor.min()))
        return 1000.0 * seen[-1]

    monkeypatch.setattr(TMLE_MODULE, "composition_count", count)
    monkeypatch.setattr(TMLE_MODULE, "_regime_rows", lambda nuisance, data, regime: None)
    draws = [
        SimpleNamespace(
            treatment_observation=None,
            regimes=None,
            intermediate_density=lambda value, lower, q=q: np.full((4, 2), q),
        )
        for q in densities
    ]
    labelled = TMLE._composition_labelled(
        TMLE(**FAST_KWARGS),
        {"ey1": _plain_estimate()},
        SimpleNamespace(strata=None, n=4, intermediate=np.ones(4)),  # type: ignore[arg-type]
        SimpleNamespace(cross_fit=True, missingness_bound=0.0),  # type: ignore[arg-type]
        draws,  # type: ignore[arg-type]
        [None, None],
        None,
        1.0,
    )
    assert seen == list(densities)
    assert labelled["ey1"].inference == SPARSE_ARM_STATUS


@pytest.mark.parametrize("kind", ["plain", "optimal", "strata", "repeats"])
@pytest.mark.parametrize("shares", [(0.05, 0.4), (0.4, 0.05), (0.0, 0.0), (0.06, 0.4)])
def test_the_share_a_learned_rule_leaves_sets_its_condition(
    monkeypatch: pytest.MonkeyPatch, kind: str, shares: tuple[float, float]
) -> None:
    """At most 5% in any draw gives the warning, none in every draw the note, and neither
    condition sets the label. A contrast carries none."""
    from itertools import cycle

    from cleverly._support import RULE_ONE_TREATMENT, RULE_SELECTION, rule_conditions

    plain = _learned_fit(kind)
    values = [n for n in plain.estimates if n.startswith(("ey_learned_rule", "ey_optimal_rule"))]
    assert values and not any(rule_conditions(plain[n].support.reason) for n in values)
    draws = cycle(shares if kind == "repeats" else shares[:1])
    monkeypatch.setattr(TMLE_MODULE, "_scarce_share", lambda *args: next(draws))
    marked = _learned_fit(kind)
    read = shares if kind == "repeats" else shares[:1]
    expected = () if min(read) > 0.05 else (RULE_SELECTION,) if max(read) else (RULE_ONE_TREATMENT,)
    for name in marked.estimates:
        found = rule_conditions(marked[name].support.reason)
        assert found == (expected if name in values else ()), name
        assert marked[name].support.label == plain[name].support.label
        assert marked[name].inference == plain[name].inference


def test_the_scarce_share_reads_what_the_rule_gives() -> None:
    """The share is of the rule's assignments in scope, weighted, not of a count of followers: a
    balanced rule on a small sample reads one half."""
    from types import SimpleNamespace

    assigned = np.array([1, 1, 0, 0, 0, 0, 0, 0])
    nuisance = SimpleNamespace(regimes=SimpleNamespace(values=np.eye(3)[assigned][:, :, None]))
    everyone, w = np.ones(8, dtype=bool), np.ones(8)
    share = TMLE_MODULE._scarce_share
    assert share(nuisance, 0, w, everyone) == pytest.approx(0.25)
    assert share(nuisance, 0, w, np.arange(8) < 4) == pytest.approx(0.5)
    assert share(nuisance, 0, np.where(assigned == 1, 3.0, 1.0), everyone) == pytest.approx(0.5)
    assert share(nuisance, 0, np.full(8, 0.1), assigned == 0) == 0.0
    # One row in twenty is 5% at every weight, whatever the rounding of the sums.
    one = SimpleNamespace(regimes=SimpleNamespace(values=np.eye(2)[[1] + [0] * 19][:, :, None]))
    for weight in (0.1, 0.3, 1.0, 1 / 3):
        read = share(one, 0, np.full(20, weight), np.ones(20, dtype=bool))
        assert read <= TMLE_MODULE.ONE_SIDED_SHARE + 1e-12
        assert read == pytest.approx(0.05, abs=1e-12)


def _level_frame(n: int = 800) -> pd.DataFrame:
    rng = np.random.default_rng(5)
    frame = pd.DataFrame({"x": rng.normal(size=n), "a": rng.binomial(1, 0.5, n)})
    frame["Z"] = rng.binomial(1, 0.5, n).astype(float)
    frame["y"] = rng.binomial(1, 0.3 + 0.2 * frame["a"])
    return frame


def _treating(count: int, name: str = "rule") -> Rule:
    """Treats ``count`` treated rows at Z = 0, and assigns arm 0 to every other row."""
    frame = _level_frame()
    chosen = frame.loc[(frame["a"] == 1) & (frame["Z"] == 0.0), "x"].to_numpy()[:count]
    return Rule(lambda w: np.isin(w["x"], chosen).astype(int), name=name, rule_kind="known")


def _following(count: int, name: str = "few") -> Rule:
    """Agrees with the treatment of ``count`` rows at Z = 0, and with no other row there."""
    frame = _level_frame()
    chosen = frame.loc[frame["Z"] == 0.0, "x"].to_numpy()[:count]
    treated = frame.loc[frame["a"] == 1, "x"].to_numpy()

    def assign(w: Any) -> Any:
        return (np.isin(w["x"], treated) == np.isin(w["x"], chosen)).astype(int)

    return Rule(assign, name=name, rule_kind="known")


def _level_fit(*rules: Any, **options: Any) -> Any:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return TMLE(**{**FAST_KWARGS, **options}, interventions=list(rules)).fit(
            _level_frame(), outcome="y", treatment="a", covariates=["x"], intermediate="Z"
        )[0.0]


def test_one_block_reads_the_intermediate_density() -> None:
    """At an intermediate level the block is ``w / (g q_z)`` over the followers at the level.
    A cross-fitted rule refuses missing outcomes, so no observation factor joins it."""
    from cleverly.estimators import _arm_leverage
    from cleverly.inference.influence import arm_variance_share

    _, calls = _follower_calls(lambda: _level_fit(_dynamic(0.3, "rule")))
    assert len(calls) == 2
    for call in calls:
        nuisance, data, config = call["nuisance"], call["data"], call["config"]
        a, index = np.asarray(data.treatment, dtype=int), np.arange(data.n)
        x = _level_frame()["x"].to_numpy()
        (level,) = set(np.asarray(data.intermediate, dtype=float)[call["rows"]].tolist())
        rows = (a == (x > 0.3)) & (np.asarray(data.intermediate) == level)
        assert np.array_equal(rows, call["rows"]) and call["one_block"]
        g = _arm_leverage._base_mechanism(nuisance, config, None)[index, a]
        q = np.asarray(call["divisor"], dtype=float)[index, a]
        assert call["value"] == pytest.approx(arm_variance_share((1 / (g * q))[rows]), rel=1e-10)
        assert not np.isclose(call["value"], arm_variance_share((1 / g)[rows]), rtol=1e-6)


def test_a_retarget_at_the_fits_bounds_keeps_the_rules_label(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The sweep's label step reads the same block, so it leaves a passing value unlabelled."""
    # The check for a level with one outcome value comes first (test_constant_level.py).
    monkeypatch.setattr(TMLE, "_check_levels", False)
    fitted = _level_fit(_treating(1))
    engine = TMLE(**FAST_KWARGS, interventions=[_treating(1)])
    again = engine._retarget_leverage(fitted, fitted.estimates)
    assert again["ey_regime[rule]"].inference == fitted["ey_regime[rule]"].inference
    with pytest.MonkeyPatch.context() as patch:
        _by_arm(patch)
        moved = engine._retarget_leverage(fitted, fitted.estimates)
    assert moved["ey_regime[rule]"].inference == SPARSE_ARM_STATUS


def test_a_rule_that_treats_a_row_or_two_reads_as_one_that_treats_none(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The count does not jump as the rule gains its first treated row. By arm, a rule with no
    treated follower passes and one with a single treated follower is labelled."""
    # The check for a level with one outcome value comes first (test_constant_level.py).
    monkeypatch.setattr(TMLE, "_check_levels", False)
    name = "ey_regime[rule]"
    for treated in (0, 1, 2):
        assert _level_fit(_treating(treated))[name].inference != SPARSE_ARM_STATUS, treated
    with pytest.MonkeyPatch.context() as patch:
        _by_arm(patch)
        assert _level_fit(_treating(0))[name].inference != SPARSE_ARM_STATUS
        assert _level_fit(_treating(1))[name].inference == SPARSE_ARM_STATUS


def test_a_declared_rule_carries_no_selection_caution() -> None:
    """The caution is on a rule the same sample learned. The declared rule treats one row too."""
    from cleverly._support import RULE_SELECTION

    assert RULE_SELECTION not in _level_fit(_treating(1))["ey_regime[rule]"].support.reason


def test_a_rule_few_rows_follow_is_labelled_on_its_own_followers(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Twelve rows follow the rule ``few`` at Z = 0 and none follows ``none``. Each is labelled
    beside ``Static(0)``, whose followers fill its own arm, and ``Static(0)`` is not. The rows
    that follow any rule of the fit would pass ``none``'s value unlabelled."""
    # The check for a level with one outcome value comes first (test_constant_level.py).
    monkeypatch.setattr(TMLE, "_check_levels", False)
    from cleverly._summary import vocabulary

    fit = _level_fit(_following(12), _following(0, "none"), Static(0, name="ctrl"))
    few = fit["ey_regime[few]"]
    assert few.inference == SPARSE_ARM_STATUS and few.support.label == "experimental"
    assert "rows that follow the rule at the intermediate level" in few.support.reason
    assert vocabulary.SPARSE_RULE_UNCORRECTED in fit.summary().note("experimental").text
    assert fit["ey_regime[none]"].inference == SPARSE_ARM_STATUS
    assert fit["ey_regime[ctrl]"].inference != SPARSE_ARM_STATUS


def test_an_in_sample_rule_keeps_the_count_by_arm() -> None:
    """The in-sample floor guards against nuisances that overfit a sparse arm, which the count of
    one weight does not see. The mutation that drops the condition passes the fit unlabelled."""
    rule = _treating(60)
    name = "ey_regime[rule]"
    assert _level_fit(rule, cross_fit=False)[name].inference == SPARSE_ARM_STATUS
    own = TMLE_MODULE._own_regime
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(
            TMLE_MODULE,
            "_own_regime",
            lambda name, stratum, nuisance, cross_fit: own(name, stratum, nuisance, cross_fit=True),
        )
        assert _level_fit(rule, cross_fit=False)[name].inference != SPARSE_ARM_STATUS


def test_contrasts_and_stochastic_regimes_keep_the_count_by_arm() -> None:
    from cleverly.interventions import Stochastic

    coin = Stochastic(lambda w: np.full((len(w["x"]), 2), 0.5), name="coin", density_kind="known")
    result, calls = _follower_calls(lambda: _level_fit(_treating(1), Static(0, name="ctrl"), coin))
    at_zero = [c for c in calls if np.asarray(c["data"].intermediate)[c["rows"]].max() == 0.0]
    assert [c["one_block"] for c in at_zero].count(True) == 2
    assert [c["one_block"] for c in at_zero].count(False) == 1
    nuisance = result.nuisance
    owned = {
        n
        for n in result.estimates
        if TMLE_MODULE._own_regime(n, None, nuisance, cross_fit=True) is not None
    }
    assert owned == {"ey_regime[rule]", "ey_regime[ctrl]"}


# ---------------------------------------------------------------------------- longitudinal


def _ltmle_fit(frame: pd.DataFrame) -> Any:
    from sklearn.linear_model import LinearRegression, LogisticRegression

    from cleverly.longitudinal import LTMLE

    estimator = LTMLE(
        {"always": 1, "never": 0},
        n_folds=1,
        random_state=3,
        g_bounds=0.001,
        outcome_learner=LinearRegression(),
        treatment_learner=LogisticRegression(max_iter=1000),
        censoring_learner=LogisticRegression(max_iter=1000),
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return estimator.fit(
            frame,
            outcome="Y",
            treatment=["A1", "A2"],
            baseline=["W1", "W2"],
            time_varying=[[], ["L2"]],
            censoring=["C1", "C2"],
        )


def _longitudinal(share_treated: float | None) -> pd.DataFrame:
    from cleverly.datasets import make_longitudinal

    frame = make_longitudinal(n=500, seed=0)[0]
    if share_treated is not None:
        flip = np.random.default_rng(1).uniform(size=len(frame)) < share_treated
        for column in ("A1", "A2"):
            frame.loc[flip & frame[column].notna(), column] = 1
    return frame


def test_a_sparse_ltmle_history_is_labelled_and_a_balanced_one_is_not() -> None:
    import cleverly.longitudinal.estimator as estimator_module

    sparse = _ltmle_fit(_longitudinal(0.8))
    assert sparse.fits["never"].effective_n < ARM_SUPPORT_FLOOR < sparse.fits["always"].effective_n
    assert sparse.estimates["ey_regimen[never]"].inference == SPARSE_ARM_STATUS
    assert sparse.estimates["ate_regimen[never vs always]"].inference == SPARSE_ARM_STATUS
    assert sparse.estimates["ey_regimen[always]"].inference != SPARSE_ARM_STATUS
    left, right = sparse.estimates["ate_regimen[never vs always]"].components
    assert left.support == sparse.estimates[left.name].support
    assert right.support == sparse.estimates[right.name].support
    assert left.support != right.support
    balanced = _ltmle_fit(_longitudinal(None))
    assert min(fit.effective_n for fit in balanced.fits.values()) > ARM_SUPPORT_FLOOR
    assert SPARSE_ARM_STATUS not in {e.inference for e in balanced.estimates.values()}
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(estimator_module, "_SPARSE_HISTORY_ENGINES", frozenset())
        skipped = _ltmle_fit(_longitudinal(0.8))
    assert skipped.estimates["ey_regimen[never]"].inference != SPARSE_ARM_STATUS


def _ipsi_fit() -> Any:
    from sklearn.linear_model import LinearRegression, LogisticRegression

    from cleverly.datasets import make_longitudinal
    from cleverly.longitudinal import IPSI

    frame = make_longitudinal(n=500, seed=0)[0]
    estimator = IPSI(
        [Incremental(1.0), Incremental(20.0)],
        n_folds=1,
        random_state=3,
        outcome_learner=LinearRegression(),
        treatment_learner=LogisticRegression(max_iter=1000),
        censoring_learner=LogisticRegression(max_iter=1000),
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return estimator.fit(
            frame,
            outcome="Y",
            treatment=["A1", "A2"],
            baseline=["W1", "W2"],
            time_varying=[[], ["L2"]],
            censoring=["C1", "C2"],
        )


def test_an_ipsi_history_is_labelled_below_the_floor_only() -> None:
    """Review 1, M5: the longitudinal IPSI divides by the cumulative mechanism through its
    incremental weights, so it reads the LTMLE count (the Kish count of ``w / prod g`` times the
    shift) and takes the label below the floor. The floor is read at call time, so lifting it
    between the two regimens' counts is the nonzero witness; dropping ``"ipsi"`` from the
    engines unlabels it."""
    import cleverly.longitudinal.estimator as estimator_module
    from cleverly.estimators import _arm_leverage

    fit = _ipsi_fit()
    counts = {name: f.effective_n for name, f in fit.fits.items()}
    assert counts["odds x20"] < 200.0 < counts["natural course"]
    assert min(counts.values()) > ARM_SUPPORT_FLOOR
    assert SPARSE_ARM_STATUS not in {e.inference for e in fit.estimates.values()}
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(_arm_leverage, "ARM_SUPPORT_FLOOR", 200.0)
        lifted = _ipsi_fit()
        patch.setattr(estimator_module, "_SPARSE_HISTORY_ENGINES", frozenset({"tmle", "sdr"}))
        skipped = _ipsi_fit()
    assert lifted.estimates["ey_regimen[odds x20]"].inference == SPARSE_ARM_STATUS
    assert (
        lifted.estimates["ate_regimen[odds x20 vs natural course]"].inference == SPARSE_ARM_STATUS
    )
    assert lifted.estimates["ey_regimen[natural course]"].inference != SPARSE_ARM_STATUS
    assert SPARSE_ARM_STATUS not in {e.inference for e in skipped.estimates.values()}


def test_a_density_ratio_estimand_has_no_arm_to_correct_or_label() -> None:
    """A shift of a continuous dose divides by no arm's propensity, so it takes neither the
    leverage factor nor the sparse-arm label. With the floor above every row count, the arm
    means of a binary fit take the label and the shift does not."""
    from cleverly.estimators import _arm_leverage
    from tests.unit._capability_sweep_support import fit_shift

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(_arm_leverage, "ARM_SUPPORT_FLOOR", 1e6)
        shift = fit_shift().estimates["ey_policy[+0.5]"]
        arm = _fit(_frame(400, 0.0), estimands=("ey1", "ey0")).estimates["ey1"]
    assert arm.inference == SPARSE_ARM_STATUS and arm.leverage is not None
    assert shift.leverage is None
    assert shift.inference == "influence_curve"


def test_a_sparse_copy_keeps_an_independent_reason() -> None:
    from dataclasses import replace

    from cleverly._inference_status import STATUS_RECORDS
    from cleverly.estimators._arm_leverage import uncorrected_arm_note
    from cleverly.longitudinal.estimator import _HISTORY_ROWS, _component_support

    result = _ltmle_fit(_longitudinal(0.8))
    name = "ate_regimen[never vs always]"
    estimates = dict(result.estimates)
    left, right = estimates[name].components
    prior = dict(estimates)
    prior[left.name] = replace(left, support=right.support)
    independent = replace(
        left.support, width=None, label="experimental", reason="Independent reason.", evidence=()
    )
    estimates[name] = replace(
        estimates[name], components=(replace(left, support=independent), right)
    )
    _component_support(prior, estimates, {left.name: 1.0})
    updated, dense = estimates[name].components
    assert independent.reason in updated.support.reason
    status = STATUS_RECORDS[SPARSE_ARM_STATUS]
    note = uncorrected_arm_note(1.0, ARM_SUPPORT_FLOOR, _HISTORY_ROWS)
    assert updated.support.evidence == (status.reopened_by,)
    assert updated.support.reason == f"{independent.reason} {status.shown_reason} {note}"
    assert dense.support == right.support
