"""``LTMLE(survival_model="hazard", ratio_trim=q)``: the trimmed hazard weight by hand (X80).

The hazard clever covariate's weight :math:`q_r / (g G_k)` is the product of the per-node
factors :math:`e_{r,s} = q_{r,s} / (g_s c_s)`.  The trim caps each factor at the regimen's
threshold, at every arm or treatment path, and composes the capped product with ``g_bounds``
as the iterated-mean trim does.  The checks run on the laws of
:mod:`tests.unit._hazard_ratio_trim_support`, whose mechanisms are declared, so every factor,
implied cumulative and weight is written out by hand there.

* Records: the hazard fit's trim, threshold and trimmed share are the iterated-mean fit's on
  the same panel, on every engine; its cumulative and clever weight describe the trimmed
  weight; the support frame reports the trimmed share per node.
* The observed-arm identity: at the observed arm the trimmed hazard weight is the iterated-mean
  trimmed weight, and on the path engine so is the sum over the slots of one prefix.
* The hand construction at both arms and every slot, with nonzero witnesses for the
  counterfactual cap, the lower-only bound of a policy and the future policy mass of a slot.
* The no-op: a trim that caps no factor returns the untrimmed fit bit for bit, and a trim that
  caps only a counterfactual factor keeps the interval.
* Mutation controls, one per step of the rule, each failing a hand check.
* Each regimen by its own walk: a joint trimmed fit's regimen equals that regimen fitted
  alone, on both algorithms, on the shared walk and the path engine, and a contrast is the
  difference of the two regimens' fits.
* The engines, the refusals, and what each operation does on a trimmed fit.
"""

from __future__ import annotations

import contextlib
import importlib
import inspect
import textwrap
from collections.abc import Iterator
from dataclasses import replace
from typing import Any

import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LinearRegression, LogisticRegression

from cleverly._inference_status import TRIMMED_RATIO_STATUS
from cleverly.exceptions import CapabilityError, RefusalReason
from cleverly.fluctuation._score import relative_score
from cleverly.interventions import ModifiedPolicy
from cleverly.longitudinal import LTMLE, Separable
from cleverly.longitudinal._memory_guard import LongitudinalMemoryError
from cleverly.longitudinal.ratio_trim import RatioTrim, path_densities
from cleverly.longitudinal.regimen import DynamicRegimen
from cleverly.longitudinal.separable import SEPARABLE_RATIO_TRIM_REFUSAL
from cleverly.msm import MSM
from tests.unit import _hazard_ratio_trim_support as law

estimator_module = importlib.import_module("cleverly.longitudinal.estimator")
hazard_module = importlib.import_module("cleverly.longitudinal.hazard")
backward_module = importlib.import_module("cleverly.longitudinal.hazard_backward")
trim_module = importlib.import_module("cleverly.longitudinal.ratio_trim")

ALGORITHMS = ("iterative", "one_step")
#: A relative tolerance of one or two units in the last place.
ULP = 1e-15


def mutated(owner: Any, name: str, old: str, new: str) -> Any:
    """``owner.name`` recompiled with ``old`` replaced by ``new`` once in its source."""
    source = textwrap.dedent(inspect.getsource(getattr(owner, name)))
    assert source.count(old) == 1, f"{name} no longer holds {old!r}"
    namespace: dict[str, Any] = {}
    exec(compile(source.replace(old, new), f"<mutated {name}>", "exec"), vars(owner), namespace)
    return namespace[name]


@pytest.fixture(scope="module")
def frame() -> pd.DataFrame:
    return law.held_frame()


@pytest.fixture(scope="module")
def paths() -> pd.DataFrame:
    return law.path_frame()


def _iterated(regimens: dict[str, Any], **settings: Any) -> LTMLE:
    """The iterated-mean fit of the same regimens and mechanism."""
    settings.setdefault("survival_model", "iterated_mean")
    settings.setdefault("pseudo_learner", LinearRegression())
    settings.setdefault("outcome_learner", LinearRegression())
    return law.estimator(regimens, **settings)


def _arms(frame: pd.DataFrame) -> np.ndarray:
    return frame["A"].to_numpy(dtype=np.int64)


# ------------------------------------------------------------------------ hand checks
@contextlib.contextmanager
def _captured_target() -> Iterator[list[tuple[Any, ...]]]:
    """Record each ``_target`` call as ``(data, labels, start, inputs, horizons)``.

    ``_target`` takes its start state from a one-element list that it empties, so the walk holds
    the only reference; the spy keeps the start state it was handed.
    """
    original = hazard_module._target
    calls: list[tuple[Any, ...]] = []

    def spy(
        data: Any, labels: Any, handoff: list[Any], inputs: Any, horizons: Any, **kw: Any
    ) -> Any:
        calls.append((data, labels, handoff[0], inputs, horizons))
        return original(data, labels, handoff, inputs, horizons, **kw)

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(hazard_module, "_target", spy)
        if hasattr(estimator_module, "_target"):
            patch.setattr(estimator_module, "_target", spy)
        yield calls


def check_held(frame: pd.DataFrame, bounds: tuple[float, float], targeting: str) -> None:
    """The held law's trimmed weight, records and clever covariates equal the hand construction.

    The weight is read at both arms from the inputs the targeting received, and the direction
    of every target at its unit coefficient is the weight times the bracket at every arm.
    """
    with _captured_target() as calls:
        result = law.fit_held(frame, g_bounds=bounds, targeting=targeting)
    # A binding trim targets each regimen by its own walk.
    assert [tuple(call[1]) for call in calls] == [(label,) for label in law.HELD_REGIMENS]
    for call in calls:
        _check_held_walk(frame, bounds, result, *call[1:5])


def _check_held_walk(
    frame: pd.DataFrame,
    bounds: tuple[float, float],
    result: Any,
    labels: Any,
    start: Any,
    inputs: Any,
    horizons: Any,
) -> None:
    """One walk's weight, records and clever covariates against the hand construction."""
    assert inputs.weight is not None
    risk = law.at_risk(frame, law.TIMES)
    arms = _arms(frame)
    for r, label in enumerate(labels):
        trim = result.repeats[0].mechanism.ratio_trims[label]
        entries = law.held_entries(frame, label)
        np.testing.assert_allclose(trim.entries, entries, rtol=ULP, atol=0.0)
        assert trim.threshold == pytest.approx(law.type7(entries, law.QUANTILE), rel=ULP, abs=0.0)
        hand = law.held_weights(frame, label, trim.threshold, bounds)
        np.testing.assert_allclose(inputs.weight[r], hand.weight, rtol=1e-14, atol=0.0)
        for t in horizons:
            fit = result.fits[f"{label} @ t={t}"]
            assert fit.ratio_trim is trim
            expected = np.where(risk[:, :t], hand.at(arms, hand.weight)[:, :t], 0.0)
            np.testing.assert_allclose(fit.hazard_clever, expected, rtol=1e-14, atol=0.0)
            implied = np.where(risk, fit.cumulative_unbounded - hand.at(arms, hand.implied), 0.0)
            bounded = np.where(risk, fit.cumulative - hand.at(arms, hand.bounded), 0.0)
            assert np.max(np.abs(implied)) < 1e-14 and np.max(np.abs(bounded)) < 1e-14
        survival, incidence = start.survival, start.incidence  # (n, T, L), (n, T, L, J)
        for h, t in enumerate(horizons):
            unit = np.zeros((len(labels), 1, len(horizons)))
            unit[r, 0, h] = 1.0
            move = hazard_module.direction(start, inputs, horizons, unit)[..., 0]
            spill = np.divide(
                incidence[:, t - 1, None, :, 0] - incidence[..., 0],
                survival,
                out=np.zeros(survival.shape),
                where=survival > 0.0,
            )
            nodes = (np.arange(law.TIMES) < t)[None, :, None]
            covariate = np.where(nodes, hand.weight * (1.0 - spill), 0.0)
            np.testing.assert_allclose(move, covariate, rtol=1e-12, atol=1e-14)


def check_path(paths: pd.DataFrame, bounds: tuple[float, float]) -> None:
    """The path law's slot weights, future mass included, equal the hand construction."""
    with law.captured("_target") as targeted, law.captured("path_slots") as enumerated:
        result = law.fit_path(paths, g_bounds=bounds)
    inputs = targeted[0][3]
    data, plans = enumerated[0][:2]
    slots = hazard_module.path_slots(data, plans, capped=False)
    trim = result.repeats[0].mechanism.ratio_trims["mix"]
    np.testing.assert_allclose(trim.entries, law.path_entries(paths), rtol=ULP, atol=0.0)
    hand = law.path_weights(paths, trim.threshold, bounds)
    for u, slot in enumerate(slots.plans):
        codes = np.asarray(slot.values, dtype=np.int64)
        assert np.all(codes[:, 0] == 1)
        second = int(codes[0, 1])
        density = path_densities(data, plans[0], codes)
        np.testing.assert_allclose(np.prod(density, axis=1), slots.q[0, :, u], rtol=ULP, atol=0.0)
        np.testing.assert_allclose(inputs.weight[0, :, :, u], hand[:, :, second], rtol=1e-14)
    risk = law.at_risk(paths, 2)
    a1 = paths["A1"].to_numpy(dtype=np.int64)
    a2 = np.nan_to_num(paths["A2"].to_numpy(dtype=float)).astype(np.int64)
    follow = a1 == 1
    summed = np.column_stack(
        [
            np.where(risk[:, 0] & follow, hand[:, 0, 0] + hand[:, 0, 1], 0.0),
            np.where(risk[:, 1] & follow, hand[np.arange(len(paths)), 1, a2], 0.0),
        ]
    )
    np.testing.assert_allclose(inputs.path_weight()[0], summed, rtol=1e-14, atol=0.0)
    fit = result.fits["mix @ t=2"]
    np.testing.assert_allclose(fit.hazard_clever, summed, rtol=1e-14)
    # The records: on the at-risk followers the cumulative mechanism and its bound are the
    # ones the trimmed ratio implies, the iterated-mean twin's, at the moved cells too.
    twin = _iterated({"mix": law.MIX}, g_bounds=bounds, ratio_trim=0.8)
    twin_fit = twin.fit(paths, **law.PATH_COLUMNS).fits["mix @ t=2"]
    followers = np.column_stack([risk[:, 0] & follow, risk[:, 1] & follow])
    assert np.any(followers & trim.trimmed)
    for mine, theirs in (
        (fit.cumulative_unbounded, twin_fit.cumulative_unbounded),
        (fit.cumulative, twin_fit.cumulative),
    ):
        np.testing.assert_allclose(mine[followers], theirs[followers], rtol=1e-14, atol=0.0)


BINDING_PAIRS = [(1e-8, 1.0), (0.01, 0.9)]


class TestTheHandConstruction:
    @pytest.mark.parametrize("targeting", ALGORITHMS)
    @pytest.mark.parametrize("bounds", BINDING_PAIRS)
    def test_the_held_weights_equal_the_hand_construction(
        self, frame: pd.DataFrame, bounds: tuple[float, float], targeting: str
    ) -> None:
        check_held(frame, bounds, targeting)

    @pytest.mark.parametrize("bounds", BINDING_PAIRS)
    def test_the_slot_weights_equal_the_hand_construction(
        self, paths: pd.DataFrame, bounds: tuple[float, float]
    ) -> None:
        check_path(paths, bounds)

    def test_the_hand_law_has_its_nonzero_witnesses(self, frame: pd.DataFrame) -> None:
        """A non-follower's counterfactual factor is capped, and a policy cell is above 0.9."""
        result = law.fit_held(frame)
        trims = result.repeats[0].mechanism.ratio_trims
        risk = law.at_risk(frame, law.TIMES)
        untreated = (_arms(frame) == 0) & risk[:, 0]
        always = law.held_weights(frame, "always", trims["always"].threshold, (0.01, 0.9))
        assert np.any(always.factor[untreated, 0, 1] > trims["always"].threshold)
        half = law.held_weights(frame, "half", trims["half"].threshold, (0.01, 0.9))
        lifted = half.touched & (half.implied > 0.9)
        assert lifted.any()
        # The lower-only bound keeps that cell's implied cumulative, so its weight is below
        # the one the full pair would give.
        assert np.all(half.weight[lifted] < 0.5 / 0.9)
        # An arm of zero mass has a zero weight, never 0/0.
        assert np.all(always.weight[:, :, 0] == 0.0)

    def test_the_path_law_has_its_nonzero_witnesses(self, paths: pd.DataFrame) -> None:
        """A touched node-1 cell carries the node-2 policy mass, and a slot's own weight differs
        from the prefix-class sum."""
        result = law.fit_path(paths, g_bounds=(0.01, 0.9))
        trim = result.repeats[0].mechanism.ratio_trims["mix"]
        assert trim.trimmed[:, 0].any()
        hand = law.path_weights(paths, trim.threshold, (0.01, 0.9))
        q2 = law.p_second(1.0)
        e1 = 1.0 / (law.p_treatment(paths["W"].to_numpy()) * law.p_retention(paths["W"], 1.0))
        touched = e1 > trim.threshold
        assert touched.any()
        own = hand[touched, 0, 1]
        np.testing.assert_allclose(own, (hand[touched, 0, 0] + own) * q2, rtol=1e-14)


class TestTheObservedArmIdentity:
    @pytest.mark.parametrize("bounds", [(1e-8, 1.0), (0.01, 1.0), (0.01, 0.9)])
    def test_the_hazard_weight_is_the_iterated_mean_weight(
        self, frame: pd.DataFrame, bounds: tuple[float, float]
    ) -> None:
        """``q_r(A) / B(c~)`` at the observed arm is ``pi_cum / bound`` of the iterated mean."""
        hazard = law.fit_held(frame, g_bounds=bounds)
        iterated = _iterated(law.HELD_REGIMENS, g_bounds=bounds).fit(frame, **law.HELD_COLUMNS)
        for label in law.HELD_REGIMENS:
            clever = hazard.fits[f"{label} @ t={law.TIMES}"].hazard_clever
            for step in iterated.fits[f"{label} @ t={law.TIMES}"].steps:
                rows = step.trained_on
                assert np.array_equal(rows, clever[:, step.time - 1] != 0.0)
                np.testing.assert_allclose(
                    clever[rows, step.time - 1], step.clever[rows], rtol=ULP, atol=0.0
                )

    def test_the_prefix_class_sum_is_the_iterated_mean_weight(self, paths: pd.DataFrame) -> None:
        """On the path engine the sum over one prefix's slots is the iterated-mean weight,
        while the observed slot's own node-1 weight is that weight times ``q_2(A_2 | 1)``."""
        bounds = (0.01, 0.9)
        with law.captured("_target") as targeted:
            law.fit_path(paths, g_bounds=bounds)
        iterated = _iterated({"mix": law.MIX}, g_bounds=bounds, ratio_trim=0.8)
        iterated_fit = iterated.fit(paths, **law.PATH_COLUMNS)
        inputs = targeted[0][3]
        summed = inputs.path_weight()[0]
        for step in iterated_fit.fits["mix @ t=2"].steps:
            rows = step.trained_on
            assert np.array_equal(rows, summed[:, step.time - 1] != 0.0)
            np.testing.assert_allclose(
                summed[rows, step.time - 1], step.clever[rows], rtol=ULP, atol=0.0
            )
        a2 = paths["A2"].to_numpy(dtype=float)
        assert inputs.observed_match is not None
        rows = (summed[:, 0] != 0.0) & inputs.observed_match[:, 1].any(axis=1)
        observed = inputs.observed_slot()[:, 1]
        own = inputs.weight[0, np.arange(len(paths)), 0, observed]
        q2 = np.where(a2 == 1.0, law.p_second(1.0), 1.0 - law.p_second(1.0))
        np.testing.assert_allclose(own[rows], summed[rows, 0] * q2[rows], rtol=1e-14)
        assert not np.allclose(own[rows], summed[rows, 0])


def _records(result: Any, iterated: Any) -> None:
    """Every hazard fit carries its plan's trim, equal to the iterated-mean fit's."""
    for fit in result.fits.values():
        label = fit.regimen.label
        twin = next(other for other in iterated.fits.values() if other.regimen.label == label)
        assert fit.ratio_trim is not None and twin.ratio_trim is not None
        assert fit.trim_threshold == twin.trim_threshold
        assert fit.trimmed_share == twin.trimmed_share
        assert np.array_equal(fit.ratio_trim.trimmed, twin.ratio_trim.trimmed)
        assert np.array_equal(fit.ratio_trim.entries, twin.ratio_trim.entries)


def _mtp() -> ModifiedPolicy:
    return ModifiedPolicy("treat", apply=lambda a, h: np.ones(len(a)), policy_kind="known")


def _msm() -> MSM:
    def design(label: object, horizon: int, frame: object) -> np.ndarray:
        return np.ones((len(frame), 1))  # type: ignore[arg-type]

    return MSM(design=design, terms=("intercept",), design_kind="known")


def _time_varying(frame: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, Any]]:
    """The held law with a covariate ``L2`` measured at node 2, for the backward pass."""
    out = frame.copy()
    rng = np.random.default_rng(5)
    l2 = rng.binomial(1, 0.3 + 0.3 * out["W"].to_numpy()).astype(float)
    out["L2"] = np.where(out["C1"].eq(1.0) & out["Y1"].eq(0.0), l2, np.nan)
    columns = {**law.HELD_COLUMNS, "time_varying": [[], ["L2"], []]}
    return out, columns


ESTIMATED = {
    "outcome_learner": LogisticRegression(max_iter=1000),
    "treatment_learner": LogisticRegression(max_iter=1000),
    "censoring_learner": LogisticRegression(max_iter=1000),
}


def _engine(name: str, frame: pd.DataFrame, paths: pd.DataFrame, **settings: Any) -> Any:
    """One engine's trimmed hazard fit, or with ``survival_model=`` its iterated-mean twin."""
    iterated = settings.get("survival_model") == "iterated_mean"
    if iterated:
        settings.setdefault("pseudo_learner", LinearRegression())
        settings.setdefault("outcome_learner", LinearRegression())
    if name == "path":
        settings.setdefault("ratio_trim", 0.8)
        return law.estimator({"mix": law.MIX}, **settings).fit(paths, **law.PATH_COLUMNS)
    if name == "mtp":
        return law.estimator({"treat": _mtp()}, **{**ESTIMATED, **settings}).fit(
            frame, **law.HELD_COLUMNS
        )
    if name == "backward":
        data, columns = _time_varying(frame)
        settings.setdefault("pseudo_learner", LinearRegression())
        if not iterated:
            settings.setdefault("targeting", "one_step")
        regimens = {**law.HELD_REGIMENS, "treat": _mtp()}
        return law.estimator(regimens, **{**ESTIMATED, **settings}).fit(data, **columns)
    if name == "msm":
        if not iterated:
            settings.setdefault("targeting", "one_step")
        settings.setdefault("msm", _msm())
        return law.estimator(law.HELD_REGIMENS, **settings).fit(frame, **law.HELD_COLUMNS)
    return law.fit_held(frame, **settings)


ENGINES = ("shared", "path", "mtp", "backward", "msm")


class TestTheRecords:
    @pytest.mark.parametrize("engine", ENGINES)
    def test_every_engine_files_the_iterated_mean_trim(
        self, frame: pd.DataFrame, paths: pd.DataFrame, engine: str
    ) -> None:
        result = _engine(engine, frame, paths)
        twin_settings: dict[str, Any] = {"survival_model": "iterated_mean"}
        if engine == "msm":
            twin_settings["msm"] = None
        iterated = _engine(engine, frame, paths, **twin_settings)
        _records(result, iterated)
        assert result.inference_status == TRIMMED_RATIO_STATUS

    @pytest.mark.parametrize("engine", ["mtp", "backward"])
    def test_the_trim_keeps_the_node_ratio(
        self, frame: pd.DataFrame, paths: pd.DataFrame, engine: str
    ) -> None:
        """The attachment keeps the raw per-node ratio a policy's walk or the pass files."""
        result = _engine(engine, frame, paths)
        plain = _engine(engine, frame, paths, ratio_trim=None)
        for key, fit in result.fits.items():
            assert fit.ratio_trim is not None
            if plain.fits[key].node_ratio is None:
                assert fit.node_ratio is None
            else:
                np.testing.assert_array_equal(fit.node_ratio, plain.fits[key].node_ratio)
        assert any(fit.node_ratio is not None for fit in result.fits.values())

    def test_the_support_frame_reports_the_trimmed_share_per_node(
        self, frame: pd.DataFrame
    ) -> None:
        """The hazard twin of the iterated-mean check, with the same shares as that fit."""
        plain = law.fit_held(frame, ratio_trim=None).diagnostics.support().to_frame()
        assert "share_trimmed" not in plain.columns
        result = law.fit_held(frame)
        support = result.diagnostics.support().to_frame()
        iterated = _iterated(law.HELD_REGIMENS).fit(frame, **law.HELD_COLUMNS)
        twin = iterated.diagnostics.support().to_frame()
        for row in support.itertuples():
            fit = result.fits[f"{row.regimen} @ t={row.horizon}"]
            node = fit.scored_nodes[row.time - 1]
            trim = fit.ratio_trim
            assert trim is not None
            expected = float(np.mean(trim.trimmed[node.trained_on, row.time - 1]))
            assert row.share_trimmed == pytest.approx(expected, rel=ULP)
            match = twin[
                (twin["regimen"] == row.regimen)
                & (twin["horizon"] == row.horizon)
                & (twin["time"] == row.time)
            ]
            assert row.share_trimmed == pytest.approx(float(match["share_trimmed"].iloc[0]))
        assert support["share_trimmed"].max() > 0.0

    def test_the_weight_diagnostics_describe_the_trimmed_weight(self, frame: pd.DataFrame) -> None:
        """``max_weight`` reads the trimmed clever weight, which the trim lowers."""
        result = law.fit_held(frame, g_bounds=(1e-8, 1.0))
        plain = law.fit_held(frame, g_bounds=(1e-8, 1.0), ratio_trim=None)
        trimmed = result.fits[f"always @ t={law.TIMES}"]
        untrimmed = plain.fits[f"always @ t={law.TIMES}"]
        assert trimmed.max_weight < untrimmed.max_weight
        assert trimmed.max_weight == pytest.approx(float(np.max(trimmed.hazard_clever[:, -1])))


# -------------------------------------------------------- each regimen by its own walk
#: Two regimens of the path law: the policy at node 2, and always-treat at both nodes.
PATH_REGIMENS: dict[str, Any] = {"mix": law.MIX, "always": DynamicRegimen("always", (1, 1))}


def _fit_regimens(
    engine: str,
    frame: pd.DataFrame,
    paths: pd.DataFrame,
    regimens: dict[str, Any],
    targeting: str,
) -> Any:
    if engine == "shared":
        return law.fit_held(frame, regimens=regimens, targeting=targeting)
    return law.estimator(regimens, ratio_trim=0.8, targeting=targeting).fit(
        paths, **law.PATH_COLUMNS
    )


def check_apart(engine: str, frame: pd.DataFrame, paths: pd.DataFrame, targeting: str) -> None:
    """Each regimen of a joint trimmed fit is that regimen's fit alone, bit for bit."""
    regimens = law.HELD_REGIMENS if engine == "shared" else PATH_REGIMENS
    joint = _fit_regimens(engine, frame, paths, regimens, targeting)
    assert joint.inference_status == TRIMMED_RATIO_STATUS
    for label, regimen in regimens.items():
        alone = _fit_regimens(engine, frame, paths, {label: regimen}, targeting)
        for name, estimate in alone.estimates.items():
            assert joint[name].psi == estimate.psi, name
            assert np.array_equal(joint[name].influence_curve, estimate.influence_curve), name
    first, second = regimens
    for t in range(1, (law.TIMES if engine == "shared" else 2) + 1):
        contrast = joint[f"ate_regimen[{second} vs {first} @ t={t}]"]
        own = joint[f"risk_regimen[{second} @ t={t}]"]
        other = joint[f"risk_regimen[{first} @ t={t}]"]
        assert contrast.psi == pytest.approx(own.psi - other.psi, abs=1e-15)
        np.testing.assert_allclose(
            contrast.influence_curve, own.influence_curve - other.influence_curve, atol=1e-15
        )


def _shared_walk() -> Any:
    """Mutation: a binding trim targets every regimen with one walk again."""
    return mutated(
        estimator_module,
        "_run_hazard",
        "        len(plans) > 1\n        and mechanism.ratio_trims\n",
        "        False\n        and mechanism.ratio_trims\n",
    )


@pytest.mark.parametrize("targeting", ALGORITHMS)
@pytest.mark.parametrize("engine", ["shared", "path"])
class TestTheRegimensApart:
    def test_a_joint_regimen_is_that_regimen_fitted_alone(
        self, frame: pd.DataFrame, paths: pd.DataFrame, engine: str, targeting: str
    ) -> None:
        check_apart(engine, frame, paths, targeting)

    def test_restoring_the_shared_walk_fails(
        self,
        frame: pd.DataFrame,
        paths: pd.DataFrame,
        monkeypatch: pytest.MonkeyPatch,
        engine: str,
        targeting: str,
    ) -> None:
        monkeypatch.setattr(estimator_module, "_run_hazard", _shared_walk())
        with pytest.raises(AssertionError):
            check_apart(engine, frame, paths, targeting)


# ---------------------------------------------------------------------------- the no-op
def _cells_all_observed(frame: pd.DataFrame) -> bool:
    risk = law.at_risk(frame, law.TIMES)[:, 0]
    w, a = frame["W"].to_numpy(), _arms(frame)
    return all(np.any(risk & (w == level) & (a == arm)) for level in law.LEVELS for arm in (0, 1))


class TestTheNoOp:
    QUANTILE = 0.999

    def test_a_trim_that_caps_no_factor_returns_the_untrimmed_fit(self) -> None:
        frame = law.held_frame(levels=law.LEVELS)
        assert _cells_all_observed(frame)
        for targeting in ALGORITHMS:
            trimmed = law.fit_held(frame, targeting=targeting, ratio_trim=self.QUANTILE)
            plain = law.fit_held(frame, targeting=targeting, ratio_trim=None)
            for label, trim in trimmed.repeats[0].mechanism.ratio_trims.items():
                hand = law.held_weights(frame, label, trim.threshold, (0.01, 0.9))
                assert not hand.touched.any(), label
                assert trim.trimmed_share == 0.0
            assert trimmed.inference_status == "influence_curve"
            for name, estimate in plain.estimates.items():
                assert trimmed[name].psi == estimate.psi
                assert np.array_equal(trimmed[name].influence_curve, estimate.influence_curve)

    def test_the_path_engine_no_op_returns_the_untrimmed_fit(self) -> None:
        paths = law.path_frame(levels=law.LEVELS)
        trimmed = law.fit_path(paths, ratio_trim=self.QUANTILE)
        plain = law.fit_path(paths, ratio_trim=None)
        trim = trimmed.repeats[0].mechanism.ratio_trims["mix"]
        w = paths["W"].to_numpy()
        for u2 in (0, 1):
            q2 = law.p_second(1.0) if u2 else 1.0 - law.p_second(1.0)
            g2 = law.p_treatment(w, 1.0) if u2 else 1.0 - law.p_treatment(w, 1.0)
            e1 = 1.0 / (law.p_treatment(w) * law.p_retention(w, 1.0))
            e2 = q2 / (g2 * law.p_retention(w, float(u2)))
            assert not np.any(e1 > trim.threshold) and not np.any(e2 > trim.threshold)
        assert trimmed.inference_status == "influence_curve"
        for name, estimate in plain.estimates.items():
            assert trimmed[name].psi == estimate.psi
            assert np.array_equal(trimmed[name].influence_curve, estimate.influence_curve)

    @pytest.mark.parametrize("engine", ["path_one_step", "mtp", "backward", "msm"])
    def test_every_other_engine_no_op_returns_the_untrimmed_fit(self, engine: str) -> None:
        """The engines the two checks above leave out, at a trim that moves no entry."""
        frame = law.held_frame(levels=law.LEVELS)
        paths = law.path_frame(levels=law.LEVELS)
        settings: dict[str, Any] = {"ratio_trim": self.QUANTILE}
        if engine == "path_one_step":
            engine, settings["targeting"] = "path", "one_step"
        trimmed = _engine(engine, frame, paths, **settings)
        plain = _engine(engine, frame, paths, **(settings | {"ratio_trim": None}))
        assert trimmed.repeats[0].mechanism.ratio_trims
        assert all(fit.ratio_trim is not None for fit in trimmed.fits.values())
        for trim in trimmed.repeats[0].mechanism.ratio_trims.values():
            assert trim.trimmed_share == 0.0
        assert trimmed.inference_status == plain.inference_status
        # Fewer than 40 rows decide a coefficient of the working model on this small sample.
        expected = "sparse_arm_plugin" if engine == "msm" else "influence_curve"
        assert trimmed.inference_status == expected
        for name, estimate in plain.estimates.items():
            assert trimmed[name].psi == estimate.psi
            assert np.array_equal(trimmed[name].influence_curve, estimate.influence_curve)

    def test_a_cap_at_a_counterfactual_arm_only_keeps_the_interval(self) -> None:
        """No unit with ``W = 0`` takes arm 1: always-treat's factor there is capped, unobserved."""
        frame = law.held_frame(levels=law.LEVELS)
        frame = frame[~((frame["W"] == 0.0) & (frame["A"] == 1.0))].reset_index(drop=True)
        with law.captured("influence") as calls:
            trimmed = law.fit_held(
                frame, regimens={"always": 1}, targeting="one_step", ratio_trim=self.QUANTILE
            )
        plain = law.fit_held(frame, regimens={"always": 1}, targeting="one_step", ratio_trim=None)
        trim = trimmed.repeats[0].mechanism.ratio_trims["always"]
        hand = law.held_weights(frame, "always", trim.threshold, (0.01, 0.9))
        untreated = frame["W"].to_numpy() == 0.0
        assert np.any(hand.touched[untreated, 0, 1])
        assert trim.trimmed_share == 0.0
        assert trimmed.inference_status == "influence_curve"
        name = f"risk_regimen[always @ t={law.TIMES}]"
        assert abs(trimmed[name].psi - plain[name].psi) > 1e-6
        assert np.isfinite(trimmed[name].std_error)
        state, inputs, horizons = calls[-1]
        assert inputs.weight is not None
        untrimmed = replace(inputs, weight=None)
        score, scale = hazard_module.scores(state, untrimmed, horizons)
        assert relative_score(score.reshape(-1), scale.reshape(-1)) <= 1e-7


# ---------------------------------------------------------------------- mutation controls
HELPER = (trim_module, "trimmed_level_weights")
RULE_MUTATIONS = {
    "cumulative_trim": (
        "capped = np.cumprod(np.minimum(factor, trim.threshold), axis=1)",
        "capped = np.minimum(np.cumprod(factor, axis=1), trim.threshold)",
    ),
    "not_carried": (
        "cell = np.logical_or.accumulate(factor > trim.threshold, axis=1) & (capped > 0.0)",
        "cell = (factor > trim.threshold) & (capped > 0.0)",
    ),
    "without_censoring": (
        "positive = (density > 0.0) & (denominator > 0.0)",
        "denominator = denominator.copy()\n"
        "            denominator[:, 0] = mechanism.treatment[0][slot.label]\n"
        "            positive = (density > 0.0) & (denominator > 0.0)",
    ),
    "split_caps": (
        "capped = np.cumprod(np.minimum(factor, trim.threshold), axis=1)",
        "treated = np.asarray(mechanism.treatment[0][slot.label], dtype=float)\n"
        "            first = np.minimum(np.where(positive[:, 0], density[:, 0] / treated, 0.0),"
        " trim.threshold) * np.minimum(treated / denominator[:, 0], trim.threshold)\n"
        "            capped = np.cumprod(np.column_stack([first, np.minimum(factor[:, 1:],"
        " trim.threshold)]), axis=1)",
    ),
    # The held law's threshold lies below one, so the trim caps every later factor 1 / c; a
    # rule that caps node 1 alone fails the hand check.  ``option-ratio-trim-hazard`` binds at
    # node 1 only, so this control is where the later-node cap is evidenced.
    "node_one_only": (
        "capped = np.cumprod(np.minimum(factor, trim.threshold), axis=1)",
        "kept = factor.copy()\n"
        "            kept[:, 0] = np.minimum(factor[:, 0], trim.threshold)\n"
        "            capped = np.cumprod(kept, axis=1)",
    ),
    "full_bound_on_a_policy": ("has_policy=plan.has_policy", "has_policy=False"),
    "policy_flag_of_the_slot": ("has_policy=plan.has_policy", "has_policy=slot.has_policy"),
}


def _observed_only(original: Any) -> Any:
    """Mutation: the trim caps the observed arm's weight and leaves every other arm's."""

    def trimmed_weights(data: Any, plans: Any, slots: Any, mechanism: Any, bounds: Any) -> Any:
        trimmed = original(data, plans, slots, mechanism, bounds)
        arm = np.asarray(np.nan_to_num(data.treatment[:, 0]), dtype=np.int64)
        inverse = np.stack([1.0 / mechanism.cumulative(data, slot, bounds) for slot in slots], 2)
        untrimmed = hazard_module.regimen_weights(data, plans)[:, :, None, :] * inverse[None]
        observed = np.zeros(untrimmed.shape, dtype=bool)
        observed[:, np.arange(data.n), :, arm] = True
        weight = np.where(observed, trimmed.weight, untrimmed)
        return trim_module.TrimmedWeights(
            weight, trimmed.implied, trimmed.bounded, trimmed.moved, trimmed.owner
        )

    return trimmed_weights


def _followers_only(data: Any, plans: Any, mechanism: Any, quantile: float) -> dict[str, Any]:
    """Mutation: the threshold reads the entries of the units with a positive node-1 entry."""
    trims = trim_module.trim_ratios(data, plans, mechanism, quantile)
    out = {}
    for label, trim in trims.items():
        rows = trim.entries[:, 0] > 0.0
        threshold = float(np.quantile(trim.entries[rows].ravel(), quantile))
        kept = np.minimum(trim.entries, threshold)
        out[label] = RatioTrim(
            quantile, threshold, trim.entries, np.cumprod(kept, axis=1), trim.entries > threshold
        )
    return out


def _positive_only(data: Any, plans: Any, mechanism: Any, quantile: float) -> dict[str, Any]:
    """Mutation: the threshold reads the positive entries only."""
    trims = trim_module.trim_ratios(data, plans, mechanism, quantile)
    out = {}
    for label, trim in trims.items():
        threshold = float(np.quantile(trim.entries[trim.entries > 0.0], quantile))
        kept = np.minimum(trim.entries, threshold)
        out[label] = RatioTrim(
            quantile, threshold, trim.entries, np.cumprod(kept, axis=1), trim.entries > threshold
        )
    return out


class TestMutationControls:
    @pytest.mark.parametrize("mutation", sorted(RULE_MUTATIONS))
    def test_a_mutated_rule_fails_the_held_hand_check(
        self, frame: pd.DataFrame, monkeypatch: pytest.MonkeyPatch, mutation: str
    ) -> None:
        check_held(frame, (0.01, 0.9), "iterative")
        old, new = RULE_MUTATIONS[mutation]
        monkeypatch.setattr(hazard_module, "trimmed_level_weights", mutated(*HELPER, old, new))
        with pytest.raises(AssertionError):
            check_held(frame, (0.01, 0.9), "iterative")

    @pytest.mark.parametrize("targeting", ALGORITHMS)
    def test_capping_node_1_alone_fails_for_both_algorithms(
        self, frame: pd.DataFrame, monkeypatch: pytest.MonkeyPatch, targeting: str
    ) -> None:
        """The later-node cap that ``option-ratio-trim-hazard`` rests on, for each algorithm."""
        check_held(frame, (0.01, 0.9), targeting)
        old, new = RULE_MUTATIONS["node_one_only"]
        monkeypatch.setattr(hazard_module, "trimmed_level_weights", mutated(*HELPER, old, new))
        with pytest.raises(AssertionError):
            check_held(frame, (0.01, 0.9), targeting)

    @pytest.mark.parametrize(
        "mutant", [_followers_only, _positive_only], ids=["followers", "zeros"]
    )
    def test_a_mutated_threshold_fails_the_held_hand_check(
        self, frame: pd.DataFrame, monkeypatch: pytest.MonkeyPatch, mutant: Any
    ) -> None:
        monkeypatch.setattr(estimator_module, "trim_ratios", mutant)
        with pytest.raises(AssertionError):
            check_held(frame, (0.01, 0.9), "iterative")

    def test_capping_only_the_observed_arm_fails_the_held_hand_check(
        self, frame: pd.DataFrame, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        mutant = _observed_only(estimator_module.trimmed_weights)
        monkeypatch.setattr(estimator_module, "trimmed_weights", mutant)
        with pytest.raises(AssertionError):
            check_held(frame, (0.01, 0.9), "iterative")

    def test_dropping_the_future_mass_fails_the_slot_hand_check(
        self, paths: pd.DataFrame, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        check_path(paths, (0.01, 0.9))
        mutant = mutated(*HELPER, "mass / composed * after", "mass / composed")
        monkeypatch.setattr(hazard_module, "trimmed_level_weights", mutant)
        with pytest.raises(AssertionError):
            check_path(paths, (0.01, 0.9))

    def test_untrimmed_path_records_fail_the_slot_hand_check(
        self, paths: pd.DataFrame, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """The path engine's records fall back to the untrimmed observed pair."""
        mutant = mutated(
            hazard_module,
            "_trimmed_observed",
            "moved = carried & trimmed.moved[regimen]",
            "moved = carried & False & trimmed.moved[regimen]",
        )
        monkeypatch.setattr(hazard_module, "_trimmed_observed", mutant)
        with pytest.raises(AssertionError):
            check_path(paths, (0.01, 0.9))


# ------------------------------------------------------------------------------ engines
def _moves(name: str, frame: pd.DataFrame, paths: pd.DataFrame) -> None:
    """A binding trim moves the engine's estimate and stamps the trimmed status."""
    trimmed = _engine(name, frame, paths)
    plain = _engine(name, frame, paths, ratio_trim=None)
    assert trimmed.inference_status == TRIMMED_RATIO_STATUS
    for estimate in trimmed.estimates.values():
        assert estimate.inference == TRIMMED_RATIO_STATUS
    moved = max(abs(trimmed[name].psi - plain[name].psi) for name in plain.estimates)
    assert moved > 1e-4


def _untrimmed_walk() -> Any:
    """Mutation: a policy's weighted walk reads the untrimmed cumulative mechanism."""
    return mutated(
        estimator_module,
        "_run_hazard",
        "cumulative = mechanism.cumulative_with_unbounded(data, plan, g_bounds)",
        "cumulative = type(mechanism)._cumulative_with_unbounded(mechanism, data, plan, g_bounds)",
    )


def _untrimmed_pass() -> Any:
    """Mutation: the backward pass weights by the untrimmed cumulative mechanism."""
    return mutated(
        backward_module,
        "clever_weights",
        "cumulative = mechanism.cumulative(data, plan, g_bounds)",
        "cumulative = type(mechanism)._cumulative_with_unbounded(mechanism, data, plan, g_bounds)[1]",
    )


ENGINE_MUTATIONS = {
    "path": (estimator_module, "trimmed_weights", lambda: lambda *args, **kwargs: None),
    "msm": (estimator_module, "trimmed_weights", lambda: lambda *args, **kwargs: None),
    "mtp": (estimator_module, "_run_hazard", _untrimmed_walk),
    "backward": (backward_module, "clever_weights", _untrimmed_pass),
}


class TestTheEngines:
    @pytest.mark.parametrize("engine", ["shared", "path", "mtp", "backward", "msm"])
    def test_a_binding_trim_moves_the_engine(
        self, frame: pd.DataFrame, paths: pd.DataFrame, engine: str
    ) -> None:
        _moves(engine, frame, paths)

    @pytest.mark.parametrize("engine", sorted(ENGINE_MUTATIONS))
    def test_dropping_the_trim_from_the_engine_fails(
        self,
        frame: pd.DataFrame,
        paths: pd.DataFrame,
        monkeypatch: pytest.MonkeyPatch,
        engine: str,
    ) -> None:
        owner, name, build = ENGINE_MUTATIONS[engine]
        monkeypatch.setattr(owner, name, build())
        with pytest.raises(AssertionError):
            _moves(engine, frame, paths)


# ----------------------------------------------------------------------------- refusals
class TestTheRefusals:
    def test_a_separable_regimen_refuses_the_trim(self, frame: pd.DataFrame) -> None:
        message = (
            "ratio_trim= trims each regimen's per-node density ratios at a quantile of their "
            "n x T matrix, as lmtp's .trim does. A separable regimen's weight reads two "
            "treatment arms and multiplies them by a ratio of survival and cause-specific "
            "hazard factors, so it has no single matrix of per-node density ratios whose "
            "quantile would set the threshold, and no result gives the remainder of a trimmed "
            "separable fit. Fit the separable regimen without ratio_trim= and bound the "
            "treatment mechanism with g_bounds=, or trim a static, rule or policy regimen."
        )
        refused = law.estimator(
            {"a0": 0, "split": Separable(arms={"one": 1, "two": 0}, first="one")},
            targeting="one_step",
            outcome_learner=_Unfitted(),
            treatment_learner=_Unfitted(),
            censoring_learner=_Unfitted(),
        )
        two = frame.copy()
        for k in range(1, law.TIMES + 1):
            two[f"D{k}"] = np.where(two[f"Y{k}"].isna(), np.nan, 0.0)
        columns = {
            **law.HELD_COLUMNS,
            "outcome": {
                "one": [f"Y{k}" for k in range(1, law.TIMES + 1)],
                "two": [f"D{k}" for k in range(1, law.TIMES + 1)],
            },
        }
        with pytest.raises(CapabilityError) as raised:
            refused.fit(two, **columns)
        assert str(raised.value) == message
        assert raised.value.refusal == SEPARABLE_RATIO_TRIM_REFUSAL
        assert raised.value.refusal.reason is RefusalReason.INVALID_DECLARATION
        assert raised.value.refusal.roadmap is None


class _Unfitted(LogisticRegression):
    """A learner that fails when fitted, so a refusal must come before any learner."""

    def fit(self, *args: Any, **kwargs: Any) -> Any:
        raise AssertionError("a learner ran")


# --------------------------------------------------------------------------- operations
class TestTheOperations:
    """What each operation does on a trimmed hazard fit, one test each; plots are elsewhere."""

    def test_the_truncation_curve_keeps_the_trim_at_every_point(self, frame: pd.DataFrame) -> None:
        """The curve reproduces the fit at its bounds and a trimmed refit at another pair."""
        result = law.fit_held(frame)
        wider = (0.001, 1.0)
        curve = result.diagnostics.truncation_curve([(0.01, 0.9), wider])
        fitted = curve[curve["is_fitted_bound"]]
        values = dict(zip(fitted["estimand"], fitted["psi"], strict=True))
        for name, estimate in result.estimates.items():
            assert values[name] == estimate.psi
        point = curve[curve["lower_bound"] == wider[0]]
        values = dict(zip(point["estimand"], point["psi"], strict=True))
        refit = law.fit_held(frame, g_bounds=wider)
        for name, estimate in refit.estimates.items():
            assert values[name] == pytest.approx(estimate.psi, rel=1e-12, abs=1e-15)
        plain = law.fit_held(frame, g_bounds=wider, ratio_trim=None)
        assert max(abs(values[n] - e.psi) for n, e in plain.estimates.items()) > 1e-3

    def test_each_bootstrap_resample_repeats_the_trim(self, frame: pd.DataFrame) -> None:
        """Every refit builds a trimmed weight; no band is formed over the trimmed estimates."""
        original = estimator_module.trimmed_weights
        built: list[bool] = []

        def recording(*args: Any, **kwargs: Any) -> Any:
            out = original(*args, **kwargs)
            built.append(out is not None)
            return out

        estimator_module.trimmed_weights = recording
        try:
            result = law.fit_held(frame, n_bootstrap=20, random_state=0, simultaneous=True)
        finally:
            estimator_module.trimmed_weights = original
        assert result.bootstrap is not None
        assert result.bootstrap.n_requested == 20 and result.bootstrap.n_failed == 0
        assert set(result.bootstrap.draws) == set(result.estimates)
        # Per fit: the check that the trim moves a weight, then one call per regimen's walk.
        assert len(built) == 21 * (1 + len(law.HELD_REGIMENS)) and all(built)
        assert result.inference_status == TRIMMED_RATIO_STATUS
        assert result.bootstrap_band is None and result.simultaneous is None
        plain = law.fit_held(
            frame, n_bootstrap=20, random_state=0, simultaneous=True, ratio_trim=None
        )
        assert plain.bootstrap_band is not None and plain.simultaneous is not None

    def test_the_covariance_is_the_plug_in_covariance_of_the_curves(
        self, frame: pd.DataFrame
    ) -> None:
        result = law.fit_held(frame)
        curves = np.column_stack([e.influence_curve for e in result.estimates.values()])
        expected = np.cov(curves, rowvar=False, ddof=1) / len(frame)
        np.testing.assert_allclose(result.covariance(), expected, rtol=1e-12, atol=1e-18)

    def test_the_influence_curves_are_the_hand_curves(self, frame: pd.DataFrame) -> None:
        """``D`` at the targeted hazards, with the hand trimmed weight at each unit's arm."""
        last: dict[str, Any] = {}
        walking: list[str] = []
        target, influence = hazard_module._target, hazard_module.influence

        def walk(data: Any, labels: Any, *args: Any, **kwargs: Any) -> Any:
            walking[:] = list(labels)
            return target(data, labels, *args, **kwargs)

        def recording(state: Any, *args: Any, **kwargs: Any) -> Any:
            (label,) = walking
            last[label] = state
            return influence(state, *args, **kwargs)

        hazard_module._target, hazard_module.influence = walk, recording
        try:
            result = law.fit_held(frame, targeting="one_step")
        finally:
            hazard_module._target, hazard_module.influence = target, influence
        # Each regimen is targeted by its own walk, which reports from its last call.
        assert list(last) == list(law.HELD_REGIMENS)
        arm = frame["A"].to_numpy(dtype=np.int64)
        rows = np.arange(len(frame))
        risk = law.at_risk(frame, law.TIMES)
        moved = 0.0
        for label, state in last.items():
            hazard = np.asarray(state.hazards)[rows, :, arm, 0]
            incidence = np.asarray(state.incidence)
            survival = np.asarray(state.survival)[rows, :, arm]
            own = incidence[rows, :, arm, 0]
            threshold = result.fits[f"{label} @ t={law.TIMES}"].trim_threshold
            hand = law.held_weights(frame, label, threshold, (0.01, 0.9))
            untrimmed = law.held_weights(frame, label, np.inf, (0.01, 0.9))
            for t in range(1, law.TIMES + 1):
                plug = sum(law.HELD_MASS[label][a] * incidence[:, t - 1, a, 0] for a in (0, 1))
                curves = []
                for weight in (hand.at(arm, hand.weight), untrimmed.at(arm, untrimmed.weight)):
                    term = np.zeros(len(frame))
                    for k in range(t):
                        events = np.nan_to_num(frame[f"Y{k + 1}"].to_numpy(dtype=float))
                        spill = (own[:, t - 1] - own[:, k]) / survival[:, k]
                        residual = (1.0 - spill) * (events - hazard[:, k])
                        term += np.where(risk[:, k], weight[:, k] * residual, 0.0)
                    curves.append(term + plug - plug.mean())
                estimate = result.estimates[f"risk_regimen[{label} @ t={t}]"]
                assert estimate.psi == pytest.approx(plug.mean(), abs=1e-14)
                np.testing.assert_allclose(estimate.influence_curve, curves[0], atol=1e-13)
                moved = max(moved, float(np.max(np.abs(curves[1] - curves[0]))))
        assert moved > 0.1


def test_the_path_cap_counts_the_trimmed_arrays(paths: pd.DataFrame) -> None:
    """H17's predicted peak adds the trimmed arrays and each regimen's copy of its hazards.

    Under a limit between the untrimmed and the trimmed prediction the trimmed fit is refused
    by the cap, and the untrimmed fit passes it (the memory guard of the whole call, whose
    prediction is larger, refuses it next).
    """
    n, n_times, slots, causes, columns = 400, 2, 2, 1, 3
    base = hazard_module.path_peak(n, n_times, slots, causes, columns)
    trimmed = hazard_module.path_peak(n, n_times, slots, causes, columns, trimmed=True)
    per_value = hazard_module.PATH_TRIM_BYTES + hazard_module.PATH_TRIM_STATE_BYTES * causes
    assert trimmed - base == pytest.approx(per_value * n * n_times * slots, rel=1e-15)
    limit = int((base + trimmed) / 2)
    with pytest.raises(CapabilityError, match="draws its treatment from a known policy"):
        law.fit_path(paths, max_memory_bytes=limit)
    with pytest.raises(LongitudinalMemoryError):
        law.fit_path(paths, ratio_trim=None, max_memory_bytes=limit)


def test_a_trimmed_held_fit_reads_its_support_row(frame: pd.DataFrame) -> None:
    """The held three-node fit is a composition ``option-ratio-trim-hazard`` gates: ``G65``.

    The study ran the default cumulative bound ``(0.01, 1.0)``. The fixture's ``(0.01, 0.9)``
    is narrower, so it keeps the row and reads experimental for the truncation (X182-F5).
    """
    result = law.fit_held(frame, g_bounds=(0.01, 1.0))
    # The study scored the two plans' risks at the last visit alone.
    supported = {n for n, e in result.estimates.items() if e.support.label == "supported"}
    assert supported == {"risk_regimen[always @ t=3]", "risk_regimen[half @ t=3]"}
    for estimate in result.estimates.values():
        assert "G65.iterative.in_sample" in estimate.support.reason
    for estimate in law.fit_held(frame).estimates.values():
        assert estimate.support.label == "experimental"
        assert estimate.support.row == "G65.iterative.in_sample"
        assert "g_bounds=(0.01, 0.9)" in estimate.support.reason


def test_a_trimmed_path_fit_reads_experimental(paths: pd.DataFrame) -> None:
    """No support row covers a trimmed fit with a treatment at several nodes."""
    result = law.fit_path(paths)
    for estimate in result.estimates.values():
        assert estimate.support.label == "experimental"
        assert "G65" in estimate.support.reason and "treatment" in estimate.support.reason
