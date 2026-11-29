"""Exact-law witnesses of the hazard ratio trim (X80): the limit and its mutation controls.

``LTMLE(survival_model="hazard", ratio_trim=q)`` caps every per-node factor of the hazard
clever covariate's weight at the regimen's threshold, at every arm.  The fit solves the trimmed
score, so with the true mechanism its limit is the truth plus
``sum_k P_0[(w~_k - w_k) R_k sum_l kappa_l (dN_l - lambda*_l)]``, which vanishes when every
hazard model is correct and not otherwise (:mod:`tests.studies._option_trim_hazard_law`).  The
witnesses fit the quadrature form of law ``LH`` with probability weights at the law's own
thresholds, so every fit returns its population limit:

* with the correct node-wise logistic hazards the trimmed fit returns the truth to ``1e-8``;
* with the W-blind hazards the trimmed fit misses it by more than ``0.01``, by the remainder
  computed from the law's weights at ``1e-8``, and by the declared limit at ``1e-8`` per
  horizon and ``2e-7`` in one step, whose value is fixed to its walk's step size
  (:data:`tests.studies._option_trim_hazard_law.DECLARED_TOLERANCE`);
* untrimmed, the W-blind fit returns the truth to ``1e-8`` (double robustness).

Both algorithms, always-treat and the known policy, one cause and two.  Under a binding trim
each regimen is targeted by its own walk, so a regimen's limit does not depend on the regimens
fitted with it: always-treat, the policy and never-treat fitted together reach the limits each
reaches alone, and never-treat's limit is declared too.  One walk over the three would not:
each extra target moves the limit at the arms the regimens share, and the trimmed static and
policy targets are nearly collinear, which stalled the one-step walk.  The joint one-step fit
converges without a warning on the law and on a sample of 2,000 with the correct hazards, and
so does a trimmed working model (``msm=``), which keeps one joint walk.

The mutation controls replace one step of the rule in
:func:`cleverly.longitudinal.ratio_trim.trimmed_level_weights`, or drop the trimmed weight, and
each fails a witness.
"""

from __future__ import annotations

import functools
import importlib
import inspect
import math
import textwrap
import warnings
from typing import Any

import numpy as np
import pytest

from cleverly._inference_status import TRIMMED_RATIO_STATUS
from cleverly.exceptions import ConvergenceWarning
from cleverly.msm import MSM
from tests.studies import _option_trim_hazard_law as law

estimator_module = importlib.import_module("cleverly.longitudinal.estimator")
hazard_module = importlib.import_module("cleverly.longitudinal.hazard")
trim_module = importlib.import_module("cleverly.longitudinal.ratio_trim")

EXACT = 1e-8
FLOOR = 0.01
ALGORITHMS = ("iterative", "one_step")
GATED = ("always", "policy")


@functools.cache
def cached(setting: law.Setting) -> law.LimitFit:
    return law.limit_fit(setting)


def _cause(setting: law.Setting, index: int) -> str | None:
    return None if setting.causes == 1 else ("one", "two")[index]


def miss(fitted: law.LimitFit, setting: law.Setting, regimen: str, index: int = 0) -> float:
    estimate = fitted.result.estimates[law.estimand(regimen, cause=_cause(setting, index))]
    return float(estimate.psi) - law.truth(regimen, setting.causes, cause=index)


def check_wrong_trimmed(setting: law.Setting, *, cache: bool = True) -> None:
    """The trimmed W-blind limit: the remainder, the declared value, beyond the floor."""
    (regimen,) = setting.regimens
    fitted = cached(setting) if cache else law.limit_fit(setting)
    for index in range(setting.causes):
        value = miss(fitted, setting, regimen, index)
        assert abs(value) > FLOOR
        assert value == pytest.approx(law.hazard_remainder(fitted, regimen, cause=index), abs=EXACT)
        key = (setting.targeting, regimen, setting.causes, index)
        declared = law.DECLARED_TOLERANCE[setting.targeting]
        assert value == pytest.approx(law.DECLARED_LIMIT[key], abs=declared)


def mutated(owner: Any, name: str, old: str, new: str) -> Any:
    """``owner.name`` recompiled with ``old`` replaced by ``new`` once in its source."""
    source = textwrap.dedent(inspect.getsource(getattr(owner, name)))
    assert source.count(old) == 1, f"{name} no longer holds {old!r}"
    namespace: dict[str, Any] = {}
    exec(compile(source.replace(old, new), f"<mutated {name}>", "exec"), vars(owner), namespace)
    return namespace[name]


class TestTheLaw:
    @pytest.mark.parametrize("causes", [1, 2])
    def test_the_weights_are_a_probability_law(self, causes: int) -> None:
        frame = law.quadrature_frame(causes)
        assert frame["weight"].sum() == pytest.approx(1.0, abs=1e-12)
        assert (frame["weight"] > 0).all()

    @pytest.mark.parametrize("causes", [1, 2])
    def test_the_truth_is_the_weighted_g_formula(self, causes: int) -> None:
        frame = law.quadrature_frame(causes)
        w = frame["W"].to_numpy()
        weight = frame["weight"].to_numpy()
        for regimen, mass in law.MASS.items():
            for index in range(causes):
                plug = sum(mass[a] * law.incidence(w, a, causes, law.T, index) for a in (0, 1))
                assert np.sum(weight * plug) == pytest.approx(
                    law.truth(regimen, causes, cause=index), abs=1e-13
                )

    def test_the_population_threshold_puts_the_declared_mass_above_it(self) -> None:
        """The weighted entries of the quadrature law put ``1 - q`` of their mass above ``Q``."""
        for regimen in law.MASS:
            threshold = law.population_threshold(regimen, law.TRIM)
            frame = law.quadrature_frame(cuts=law.cut_points({regimen: threshold}))
            w = frame["W"].to_numpy()
            arm = frame["A"].to_numpy(dtype=int)
            entries = np.zeros((len(frame), law.T))
            alive = np.ones(len(frame), dtype=bool)
            for k in range(law.T):
                risk = alive & (np.nan_to_num(frame[f"C{k + 1}"].to_numpy()) == 1.0)
                for a in (0, 1):
                    rows = risk & (arm == a)
                    entries[rows, k] = law.factors(w[rows], regimen, a)[k]
                alive = risk & (np.nan_to_num(frame[f"Y{k + 1}"].to_numpy()) == 0.0)
            weight = np.repeat(frame["weight"].to_numpy()[:, None], law.T, axis=1) / law.T
            assert weight[entries > threshold].sum() == pytest.approx(1.0 - law.TRIM, abs=1e-10)
        assert law.population_threshold("always", law.TRIM) == pytest.approx(2.13, abs=5e-3)


@pytest.mark.parametrize("causes", [1, 2])
@pytest.mark.parametrize("regimen", GATED)
@pytest.mark.parametrize("targeting", ALGORITHMS)
class TestTheLimit:
    def test_correct_hazards_return_the_truth_under_the_trim(
        self, targeting: str, regimen: str, causes: int
    ) -> None:
        setting = law.Setting(targeting, "right", law.TRIM, causes, (regimen,))
        fitted = cached(setting)
        for index in range(causes):
            assert abs(miss(fitted, setting, regimen, index)) < EXACT
        assert fitted.result.inference_status == TRIMMED_RATIO_STATUS

    def test_the_trimmed_w_blind_fit_misses_by_the_remainder(
        self, targeting: str, regimen: str, causes: int
    ) -> None:
        check_wrong_trimmed(law.Setting(targeting, "wrong", law.TRIM, causes, (regimen,)))

    def test_the_untrimmed_w_blind_fit_returns_the_truth(
        self, targeting: str, regimen: str, causes: int
    ) -> None:
        """The comparison: without the trim double robustness removes the hazard error."""
        setting = law.Setting(targeting, "wrong", None, causes, (regimen,))
        fitted = cached(setting)
        for index in range(causes):
            assert abs(miss(fitted, setting, regimen, index)) < EXACT
            assert law.hazard_remainder(fitted, regimen, cause=index) == 0.0
        assert fitted.result.inference_status == "influence_curve"


@pytest.mark.parametrize("causes", [1, 2])
@pytest.mark.parametrize("targeting", ALGORITHMS)
class TestTheRegimensTogether:
    """Always-treat, the policy and never-treat in one fit, each targeted by its own walk."""

    def test_each_regimen_reaches_its_declared_limit(self, targeting: str, causes: int) -> None:
        setting = law.Setting(targeting, "wrong", law.TRIM, causes)
        fitted = cached(setting)
        assert fitted.result.inference_status == TRIMMED_RATIO_STATUS
        assert all(fit.hazard.converged for fit in fitted.result.fits.values())
        for regimen in law.MASS:
            alone_setting = law.Setting(targeting, "wrong", law.TRIM, causes, (regimen,))
            alone = cached(alone_setting)
            for index in range(causes):
                value = miss(fitted, setting, regimen, index)
                key = (targeting, regimen, causes, index)
                declared = law.DECLARED_TOLERANCE[targeting]
                assert value == pytest.approx(law.DECLARED_LIMIT[key], abs=declared)
                assert value == pytest.approx(miss(alone, alone_setting, regimen, index), abs=EXACT)
                remainder = law.hazard_remainder(fitted, regimen, cause=index)
                assert value == pytest.approx(remainder, abs=EXACT)

    def test_correct_hazards_return_every_truth(self, targeting: str, causes: int) -> None:
        setting = law.Setting(targeting, "right", law.TRIM, causes)
        fitted = cached(setting)
        for regimen in law.MASS:
            for index in range(causes):
                assert abs(miss(fitted, setting, regimen, index)) < EXACT


@pytest.mark.parametrize("targeting", ALGORITHMS)
def test_a_regimen_whose_trim_moves_nothing_keeps_the_fits_apart(targeting: str) -> None:
    """Always-treat's trim moves a weight and the policy's moves none: each is its fit alone.

    The policy's threshold is ``inf``.  The fit targets each regimen by its own walk when the
    trim moves a weight of any regimen; were the switch to need every regimen's, this fit would
    keep one walk over both, and always-treat's trimmed limit would move with the policy's
    score at the treated arm the two share.  (Never-treat shares no arm with always-treat, so
    one walk over those two moves neither.)  The policy alone is then its untrimmed fit, which
    returns the truth.
    """
    override = {"policy": math.inf}
    both = law.Setting(targeting, "wrong", law.TRIM, 1, ("always", "policy"))
    joint = law.limit_fit(both, override=override)
    for regimen in both.regimens:
        setting = law.Setting(targeting, "wrong", law.TRIM, 1, (regimen,))
        alone = law.limit_fit(setting, override=override)
        value = miss(joint, both, regimen)
        assert value == pytest.approx(miss(alone, setting, regimen), abs=EXACT)
    assert abs(miss(joint, both, "always")) > FLOOR
    assert abs(miss(joint, both, "policy")) < EXACT


def _converges(fit: Any) -> Any:
    """The fit's result, with no ``ConvergenceWarning`` and every walk converged."""
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        result = fit()
    assert not [w for w in caught if issubclass(w.category, ConvergenceWarning)]
    records = [fit.hazard for fit in result.fits.values()]
    assert records and all(record.converged for record in records)
    return result


def _doses() -> MSM:
    """A working model in the regimen's probability of treatment and the horizon."""

    def design(label: object, horizon: int, frame: Any) -> np.ndarray:
        dose = law.MASS[str(label)][1]
        return np.column_stack(
            [np.ones(len(frame)), np.full(len(frame), dose), np.full(len(frame), float(horizon))]
        )

    return MSM(design=design, terms=("intercept", "dose", "time"), design_kind="known")


@pytest.mark.parametrize("hazard", ["right", "wrong"])
def test_the_joint_one_step_fit_converges_on_the_law(hazard: str) -> None:
    """The three regimens' one-step trimmed fit, which stalled as one walk, converges."""
    setting = law.Setting("one_step", hazard, law.TRIM, 1)
    result = _converges(lambda: law.limit_fit(setting, quiet=False).result)
    assert result.inference_status == TRIMMED_RATIO_STATUS


@pytest.mark.parametrize("msm", [False, True], ids=["regimens", "msm"])
def test_the_joint_one_step_fit_converges_on_a_sample(msm: bool) -> None:
    """At n = 2,000 with the correct hazards and the default tolerance, as one walk stalled."""
    frame = law.sample(2000, 7)
    setting = law.Setting("one_step", "right", law.TRIM, 1)
    overrides = {"msm": _doses()} if msm else {}
    result = _converges(lambda: law.fit(frame, setting, quiet=False, **overrides))
    assert result.inference_status == TRIMMED_RATIO_STATUS


def test_a_trimmed_working_model_converges_on_the_law() -> None:
    """``msm=`` keeps one walk over its coefficients; trimmed, it converges on the law."""
    thresholds = {label: law.population_threshold(label, law.TRIM) for label in law.MASS}
    frame = law.quadrature_frame(cuts=law.cut_points(thresholds))
    setting = law.Setting("one_step", "wrong", law.TRIM, 1)

    def fit() -> Any:
        with law.fixed_thresholds(thresholds):
            return law.fit(frame, setting, weights="weight", quiet=False, msm=_doses())

    assert _converges(fit).inference_status == TRIMMED_RATIO_STATUS


def test_the_trim_moves_a_counterfactual_arm_s_weight() -> None:
    """Never-treat's units at low ``W`` read always-treat's capped factor at arm 1."""
    setting = law.Setting("iterative", "right", law.TRIM, 1, ("always",))
    threshold = law.population_threshold("always", law.TRIM)
    frame = cached(setting).frame
    w = frame["W"].to_numpy()
    untreated = frame["A"].to_numpy() == 0.0
    assert np.any(law.factors(w[untreated], "always", 1)[0] > threshold)


WITNESS = law.Setting("iterative", "wrong", law.TRIM, 1, ("always",))
ONE_STEP_POLICY = law.Setting("one_step", "wrong", law.TRIM, 1, ("policy",))


class TestMutationControls:
    """Each mutation of the trimmed weight fails the exact-limit witness."""

    @pytest.mark.parametrize(
        ("old", "new"),
        [
            (
                "capped = np.cumprod(np.minimum(factor, trim.threshold), axis=1)",
                "capped = np.minimum(np.cumprod(factor, axis=1), trim.threshold)",
            ),
            (
                "cell = np.logical_or.accumulate(factor > trim.threshold, axis=1) & (capped > 0.0)",
                "cell = (factor > trim.threshold) & (capped > 0.0)",
            ),
        ],
        ids=["cumulative_trim", "not_carried"],
    )
    def test_a_mutated_rule_fails(
        self, monkeypatch: pytest.MonkeyPatch, old: str, new: str
    ) -> None:
        check_wrong_trimmed(WITNESS, cache=False)
        mutant = mutated(trim_module, "trimmed_level_weights", old, new)
        monkeypatch.setattr(hazard_module, "trimmed_level_weights", mutant)
        with pytest.raises(AssertionError):
            check_wrong_trimmed(WITNESS, cache=False)

    def test_dropping_the_trimmed_weight_fails(self, monkeypatch: pytest.MonkeyPatch) -> None:
        check_wrong_trimmed(WITNESS, cache=False)
        monkeypatch.setattr(estimator_module, "trimmed_weights", lambda *args, **kwargs: None)
        with pytest.raises(AssertionError):
            check_wrong_trimmed(WITNESS, cache=False)

    @pytest.mark.parametrize("setting", [WITNESS, ONE_STEP_POLICY], ids=["static", "policy"])
    def test_capping_only_the_observed_arm_fails(
        self, monkeypatch: pytest.MonkeyPatch, setting: law.Setting
    ) -> None:
        """The counterfactual arm's weight stays untrimmed: the score is the same, the limit not."""
        original = estimator_module.trimmed_weights

        def observed_only(data: Any, plans: Any, slots: Any, mechanism: Any, bounds: Any) -> Any:
            trimmed = original(data, plans, slots, mechanism, bounds)
            if trimmed is None:
                return None
            arm = np.asarray(np.nan_to_num(data.treatment[:, 0]), dtype=np.int64)
            inverse = np.stack(
                [1.0 / mechanism.cumulative(data, slot, bounds) for slot in slots], axis=2
            )
            q = hazard_module.regimen_weights(data, plans)
            untrimmed = q[:, :, None, :] * inverse[None]
            observed = np.zeros(untrimmed.shape, dtype=bool)
            observed[:, np.arange(data.n), :, arm] = True
            weight = np.where(observed, trimmed.weight, untrimmed)
            return trim_module.TrimmedWeights(
                weight, trimmed.implied, trimmed.bounded, trimmed.moved, trimmed.owner
            )

        check_wrong_trimmed(setting, cache=False)
        monkeypatch.setattr(estimator_module, "trimmed_weights", observed_only)
        with pytest.raises(AssertionError):
            check_wrong_trimmed(setting, cache=False)
