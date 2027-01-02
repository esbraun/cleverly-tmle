"""Repeated cross-fitting: robust aggregation over fold draws.

``repeats=R`` runs the whole construction over ``R`` independent splits and reports
``median_r psi_r`` with within-plus-between variance. What is checked here is what can
be checked *exactly*, which is nearly all of it:

* ``repeats=1`` is bit-for-bit an ordinary fit -- the regression guard;
* the median rule itself, on hand-built estimates, including the log scale for ratios;
* the draws differ at *every* stage of the split, and are reproducible given a seed;
* the reported variance includes within-draw uncertainty and between-draw displacement;
* under ``cv_evaluation`` the same rule reads each draw's cross-validated variance;
* the refused combinations, and why.

The registered ``repeat_stability`` property tests the repeated-sampling claim on one fixed
binary sample. It compares 400 paired fold seeds for one and three draws, and reads a second
single draw as its control. These unit tests
instead keep the exact structural guarantees close to the implementation.
"""

from __future__ import annotations

import pickle
import re
import warnings
from dataclasses import replace
from importlib import import_module
from typing import Any

import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LogisticRegression

from cleverly._inference_status import NO_REPEATED_BANDS
from cleverly._summary import vocabulary
from cleverly.data.weighting import REPORTED_DRAW
from cleverly.datasets import make_binary_outcome
from cleverly.estimators.serialize import dumps, loads
from cleverly.exceptions import CapabilityError
from cleverly.inference.cluster import cross_validated_variance, influence_variance
from cleverly.inference.influence import ParameterEstimate, make_estimate, median_estimates
from cleverly.inference.results import estimate_covariance, leverage_scaled
from cleverly.provenance import fingerprint_array
from cleverly.sensitivity import positivity_report, truncation_curve
from cleverly.targets import parameter_stem
from cleverly.utils.bounds import expit
from cleverly.validation import score_check
from cleverly.validation.nuisance import (
    SPREAD_NO_PARAMETERS,
    SPREAD_NOT_FINITE,
    SPREAD_SINGLE_DRAW,
    SPREAD_UNAVAILABLE_DRAWS,
)
from tests.conftest import FAST_KWARGS, fast_tmle, uncorrected_variance

COLUMNS: dict[str, Any] = {"outcome": "Y", "treatment": "A", "covariates": ["W1", "W2", "W3"]}

#: Small and parametric: every assertion below is exact or structural, so the sample only
#: has to be large enough to fit five folds of a GLM.  Three repeats rather than two, so a
#: median is distinguishable from a first-or-last.
N = 400
REPEATS = 3

#: The canonical construction includes ATT, whose fold-specific conditioning population
#: makes fold-wise evaluation differ from pooled. Ratio parameters are deliberately absent:
#: their fold-varying gradient needs a separate canonical targeting score.
CANONICAL: dict[str, Any] = {
    "cv_evaluation": True,
    "estimands": ["ate", "att"],
}


def split_spread(result: Any, name: str) -> float:
    """Recompute one parameter's between-draw spread from the retained draws.

    Written out here rather than read off ``repeat_spread`` so that every assertion below
    has an independently computed expected value.  It follows the rule the estimator
    states: the spread lives on the **inference scale**, which is the scale ``std_error``
    is on.  That is the log scale for a ratio and the reported scale otherwise.  A spread
    taken on ``psi`` itself is not comparable with the standard error of an ``rr`` or an
    ``or``, and is wrong there by roughly the estimate's own magnitude.
    """
    values = np.asarray([draw.psi[name] for draw in result._repeats], dtype=float)
    if result.estimates[name].scale == "ratio":
        values = np.log(values)
    return float(np.std(values, ddof=1))


def _binary_outcome_with_an_omitted_covariate(n: int, seed: int) -> Any:
    """A binary-outcome law fitted on three of its four covariates, on purpose.

    ``TestVariantsInheritRepeats.test_ctmle_repeats_its_selection_per_draw`` needs the two
    ``selection_folds=2`` draws to disagree about which covariate the propensity search
    keeps, which is what makes the retained candidate traceable to one draw rather than
    the other. :func:`~cleverly.datasets.binary_outcome_dgp` has no such margin: every
    covariate it draws is also in the fit's covariate list, so the search sees a fully
    specified model and settles the same way on both draws. Withholding ``W4`` from the
    fit here -- as this module's covariate list already withholds it from
    :func:`~cleverly.datasets.linear_dgp` -- reintroduces the misspecification the search
    result depends on, on a binary outcome instead of a Gaussian one.
    """
    rng = np.random.default_rng(seed)
    w1, w2, w3, w4 = rng.normal(size=(4, n))
    a = rng.binomial(1, expit(0.3 * w1 - 0.2 * w2 + 0.1 * w3)).astype(float)
    linear = 2.0 + 1.5 * a + w1 + 0.5 * w2 - 0.8 * w3 + 0.4 * w4
    y = rng.binomial(1, expit(linear)).astype(float)
    return pd.DataFrame({"Y": y, "A": a, "W1": w1, "W2": w2, "W3": w3, "W4": w4})


@pytest.fixture(scope="module")
def frame() -> Any:
    """The shared law for every ``repeats`` test whose subject is cross-fitting itself.

    A binary outcome rather than :func:`~cleverly.datasets.make_linear_ate`'s Gaussian
    one: this module's fits are cross-fitted (``repeats`` above one needs it), and a
    cross-fitted continuous fit needs a declared ``q_bounds`` that a Gaussian law cannot
    truthfully state. A binary outcome needs no ``q_bounds`` at all.
    """
    return make_binary_outcome(n=N, seed=11)[0]


@pytest.fixture(scope="module")
def binary_frame() -> Any:
    return make_binary_outcome(n=N, seed=17)[0]


@pytest.fixture(scope="module")
def canonical(binary_frame: Any) -> Any:
    """One repeated fold-evaluated CV-TMLE, shared by everything that reads one."""
    return fast_tmle(repeats=REPEATS, **CANONICAL).fit(binary_frame, **COLUMNS).single()


@pytest.fixture(scope="module")
def once(frame: Any) -> Any:
    return fast_tmle().fit(frame, **COLUMNS).single()


#: The five difference/level estimands a continuous outcome resolves by default. Named
#: explicitly on the binary ``frame`` fixture below so this fit keeps reporting five
#: parameters rather than the seven a binary outcome's default adds (``rr`` and ``or``),
#: which :class:`TestTheSpreadAcrossDraws`'s widest-vs-narrowest test needs held at five.
DIFFERENCE_ESTIMANDS = ["ate", "att", "atc", "ey1", "ey0"]


@pytest.fixture(scope="module")
def repeated(frame: Any) -> Any:
    """One repeated fit, shared by every test that only needs to read one."""
    return fast_tmle(repeats=REPEATS, estimands=DIFFERENCE_ESTIMANDS).fit(frame, **COLUMNS).single()


@pytest.fixture(scope="module")
def ratio_repeated(binary_frame: Any) -> Any:
    """One repeated fit reporting both inference scales, for the spread that reads them.

    ``rr`` and ``or`` report a standard error for ``log psi``, and ``ate`` one for ``psi``.
    A single fit carrying all three is what makes the scale rule falsifiable: one scale
    alone cannot distinguish the corrected spread from the naive one.
    """
    estimator = fast_tmle(repeats=REPEATS, estimands=("ate", "rr", "or"))
    return estimator.fit(binary_frame, **COLUMNS).single()


def spread_lines(result: Any) -> list[str]:
    """The Settings lines of the full summary that report the spread across splits."""
    lines = result.summary(detail="full").section("Settings").lines
    return [line for line in lines if "splits" in line or "no spread" in line]


def _spread_omission(report: Any) -> str:
    """The reason the model check's full detail gives for a missing split spread."""
    lines = report.summary(detail="full").section(vocabulary.SECTION_DETAILS).lines
    prefix, _, _ = vocabulary.MODEL_OMISSIONS["spread"].partition("{reason}")
    (line,) = [line for line in lines if line.startswith(prefix)]
    return line[len(prefix) :].removesuffix(".")


class TestOneRepeatIsAnOrdinaryFit:
    """The regression guard.

    Repeated cross-fitting is a new path through ``_fit_single``, and the cheapest way to
    know it did not disturb the old one is to require that ``repeats=1`` produces the same
    bits -- not the same numbers to a tolerance, the same bits.
    """

    def test_an_explicit_single_repeat_changes_nothing(self, frame: Any, once: Any) -> None:
        explicit = fast_tmle(repeats=1).fit(frame, **COLUMNS).single()
        for name in once.estimates:
            assert explicit.psi(name) == once.psi(name)
            np.testing.assert_array_equal(
                explicit[name].influence_curve, once[name].influence_curve
            )
        # Not implied by the estimates agreeing -- it is what makes them agree, and it is
        # the thing a spawned per-repeat seed would silently break.
        np.testing.assert_array_equal(
            explicit.nuisance.folds.assignment, once.nuisance.folds.assignment
        )
        assert explicit.provenance.fold_fingerprint == once.provenance.fold_fingerprint

    def test_an_ordinary_fit_holds_exactly_one_repeat(self, once: Any) -> None:
        assert once.n_repeats == 1
        assert once.repeats[0].nuisance is once.nuisance
        assert once.repeats[0].fluctuations is once.fluctuations

        diagnostics = once.diagnostics.nuisance_models()
        assert diagnostics.treatment_role == "estimated_treatment_law"
        assert diagnostics.selection is None
        assert diagnostics.selection_omission is None
        assert "C-TMLE" not in diagnostics.summary()


class TestTheMedianRule:
    """``median_estimates`` on hand-built inputs, where the right answer is arithmetic."""

    @staticmethod
    def _estimate(name: str, psi: float, ic: Any, scale: str = "difference") -> ParameterEstimate:
        log_psi = float(np.log(psi)) if scale == "ratio" else None
        return make_estimate(
            name,
            psi,
            np.asarray(ic, dtype=float),
            n=len(ic),
            scale=scale,  # type: ignore[arg-type]
            log_psi=log_psi,
            rule_widened=False,
        )

    def test_one_repeat_returns_its_input_untouched(self) -> None:
        report = {"ate": self._estimate("ate", 1.0, [0.5, -0.5, 1.0, -1.0])}
        assert median_estimates([report]) is not None
        assert median_estimates([report])["ate"] is report["ate"]

    def test_the_point_estimate_is_the_median(self) -> None:
        reports = [
            {"ate": self._estimate("ate", psi, np.full(6, psi - 2.0))} for psi in (1.0, 2.0, 6.0)
        ]
        assert median_estimates(reports)["ate"].psi == pytest.approx(2.0)

    def test_the_curve_comes_from_the_draw_at_the_median_point(self) -> None:
        curves = [np.full(4, value) for value in (1.0, 2.0, 3.0)]
        reports = [
            {"ate": self._estimate("ate", point, curve)}
            for point, curve in zip((1.0, 5.0, 2.0), curves, strict=True)
        ]
        np.testing.assert_array_equal(median_estimates(reports)["ate"].influence_curve, curves[2])

    def test_even_repeats_average_the_two_central_curves(self) -> None:
        curves = [np.full(4, value) for value in (1.0, 3.0)]
        reports = [
            {"ate": self._estimate("ate", point, curve)}
            for point, curve in zip((1.0, 3.0), curves, strict=True)
        ]
        np.testing.assert_array_equal(
            median_estimates(reports)["ate"].influence_curve, np.full(4, 2.0)
        )

    def test_the_variance_is_the_median_within_plus_between_quantity(self) -> None:
        reports = [
            {"ate": self._estimate("ate", point, curve)}
            for point, curve in zip(
                (1.0, 2.0, 6.0),
                (
                    np.array([2.0, -2.0, 1.0, -1.0]),
                    np.array([1.0, -1.0, 0.5, -0.5]),
                    np.array([3.0, -3.0, 1.5, -1.5]),
                ),
                strict=True,
            )
        ]
        combined = median_estimates(reports)["ate"]
        expected = np.median(
            [report["ate"].variance + (report["ate"].psi - 2.0) ** 2 for report in reports]
        )
        assert combined.variance == pytest.approx(float(expected))

    def test_a_ratio_uses_the_median_on_the_log_scale(self) -> None:
        # Deliberately not a geometric triple.  On (2, 8, 32) the median of the logs, the
        # mean of the logs and the median of the raw points all return 8, so that triple
        # cannot see the rule at all.  Here the mean of the logs returns 4.16 instead.
        reports = [
            {"rr": self._estimate("rr", psi, np.zeros(4), scale="ratio")}
            for psi in (2.0, 3.0, 12.0)
        ]
        combined = median_estimates(reports)["rr"]
        assert combined.psi == pytest.approx(3.0)
        assert combined.log_psi is not None
        assert combined.log_psi == pytest.approx(float(np.log(3.0)))
        assert combined.psi == pytest.approx(float(np.exp(combined.log_psi)))

    def test_a_ratio_displaces_its_variance_on_the_log_scale_too(self) -> None:
        """The one place the reporting scale of a ratio is observable.

        The *point* cannot show it.  For an odd draw count the median commutes with the
        log, so ``exp(median(log psi_r))`` and ``median(psi_r)`` agree for every input.
        The displacement term is where the two scales come apart, and nothing else in this
        file reads a ratio's ``.variance``: the existing within-plus-between test builds
        difference-scale estimates only.

        Curves are nonzero and unequal so each draw carries its own within-draw variance,
        which pins the pairing as well as the rule.
        """
        curves = (
            np.array([2.0, -2.0, 1.0, -1.0]),
            np.array([1.0, -1.0, 0.5, -0.5]),
            np.array([3.0, -3.0, 1.5, -1.5]),
        )
        reports = [
            {"rr": self._estimate("rr", psi, curve, scale="ratio")}
            for psi, curve in zip((2.0, 3.0, 12.0), curves, strict=True)
        ]
        combined = median_estimates(reports)["rr"]
        expected = np.median(
            [
                report["rr"].variance + (np.log(report["rr"].psi) - np.log(3.0)) ** 2
                for report in reports
            ]
        )
        assert combined.variance == pytest.approx(float(expected))
        # The witness, written out: a mean of the logs gives 1.3698 and a raw-scale
        # displacement gives 1.8333, so neither can pass this line by accident.
        assert combined.variance == pytest.approx(0.997735, abs=1e-6)

    def test_an_estimand_missing_from_a_draw_is_dropped_loudly(self) -> None:
        reports = [
            {
                "ate": self._estimate("ate", 1.0, np.zeros(4)),
                "att": self._estimate("att", 2.0, np.zeros(4)),
            },
            {"ate": self._estimate("ate", 3.0, np.zeros(4))},
        ]
        with pytest.warns(UserWarning, match="some cross-fitting repeats but not"):
            combined = median_estimates(reports)
        assert "att" not in combined
        assert combined["ate"].psi == pytest.approx(2.0)

    def test_no_repeats_is_an_error_rather_than_an_empty_report(self) -> None:
        with pytest.raises(ValueError, match="at least one repeat"):
            median_estimates([])


class TestTheDrawsAreDistinctAndReproducible:
    def test_every_draw_gets_its_own_split(self, repeated: Any) -> None:
        assignments = {tuple(repeat.nuisance.folds.assignment) for repeat in repeated._repeats}
        assert len(assignments) == REPEATS

    def test_a_draw_carries_the_split_that_made_it(self, repeated: Any) -> None:
        for repeat in repeated._repeats:
            assert repeat.folds is repeat.nuisance.folds

    def test_the_first_draw_is_exactly_its_one_repeat_fit(self, frame: Any, repeated: Any) -> None:
        first_seed = fast_tmle(repeats=REPEATS).crossfit_plan(repeated.data).seeds()[0]
        assert first_seed is not None
        one = fast_tmle(repeats=1, random_state=first_seed).fit(frame, **COLUMNS).single()
        np.testing.assert_array_equal(
            repeated.repeats[0].nuisance.folds.assignment,
            one.nuisance.folds.assignment,
        )
        assert repeated.repeats[0].psi["ate"] == one.psi("ate")

    def test_the_second_draw_is_exactly_its_one_repeat_fit(self, frame: Any, repeated: Any) -> None:
        """The registered ``second_draw_control`` refits draw 1 alone at the plan's second seed.

        The refit must equal draw 1 and differ from draw 0, or the control would read the first
        draw again.
        """
        seeds = fast_tmle(repeats=REPEATS).crossfit_plan(repeated.data).seeds()
        assert seeds[1] is not None and seeds[1] != seeds[0]
        one = fast_tmle(repeats=1, random_state=seeds[1]).fit(frame, **COLUMNS).single()
        np.testing.assert_array_equal(
            repeated.repeats[1].nuisance.folds.assignment,
            one.nuisance.folds.assignment,
        )
        assert repeated.repeats[1].psi["ate"] == one.psi("ate")
        assert repeated.repeats[1].psi["ate"] != repeated.repeats[0].psi["ate"]
        assert not np.array_equal(
            repeated.repeats[1].nuisance.folds.assignment,
            repeated.repeats[0].nuisance.folds.assignment,
        )

    def test_the_same_seed_gives_the_same_draws(self, frame: Any, repeated: Any) -> None:
        again = fast_tmle(repeats=REPEATS).fit(frame, **COLUMNS).single()
        for first, second in zip(repeated._repeats, again._repeats, strict=True):
            np.testing.assert_array_equal(
                first.nuisance.folds.assignment, second.nuisance.folds.assignment
            )
        assert again.psi("ate") == repeated.psi("ate")

    def test_a_different_seed_gives_different_draws(self, frame: Any, repeated: Any) -> None:
        other = fast_tmle(repeats=REPEATS, random_state=99).fit(frame, **COLUMNS).single()
        assert not np.array_equal(
            other.repeats[0].nuisance.folds.assignment,
            repeated.repeats[0].nuisance.folds.assignment,
        )

    def test_the_provenance_fingerprint_covers_every_draw(self, repeated: Any) -> None:
        # A repeated fit is reproducible only if *all* R splits are, so a digest of one
        # of them would state a guarantee the fit does not make.
        assignments = [repeat.nuisance.folds.assignment for repeat in repeated._repeats]
        assert repeated.provenance.fold_fingerprint == fingerprint_array(*assignments)
        assert repeated.provenance.fold_fingerprint != fingerprint_array(assignments[0])


class TestTheMedianReportStaysCoherent:
    """The median point, adjusted variance, and per-draw score checks agree."""

    def test_the_reported_estimate_is_the_median_of_the_draws(
        self, frame: Any, repeated: Any
    ) -> None:
        estimator = fast_tmle(repeats=REPEATS)
        per_draw = [
            estimator.retarget(
                repeated.data,
                repeat.nuisance,
                estimands=("ate",),
                g_bounds=repeated.config.g_bounds,
                g_bounds_conditional=repeated.config.g_bounds_conditional,
            )[0]["ate"].psi
            for repeat in repeated._repeats
        ]
        assert repeated.psi("ate") == pytest.approx(float(np.median(per_draw)))

    def test_the_variance_uses_every_draw(self, repeated: Any) -> None:
        reports = []
        for repeat in repeated._repeats:
            reports.append(
                repeated.estimator.retarget(
                    repeated.data,
                    repeat.nuisance,
                    estimands=("ate",),
                    g_bounds=repeated.config.g_bounds,
                    g_bounds_conditional=repeated.config.g_bounds_conditional,
                )[0]["ate"]
            )
        assert all(report.leverage is not None for report in reports)
        centre = float(np.median([report.psi for report in reports]))
        expected = float(
            np.median(
                [uncorrected_variance(report) + (report.psi - centre) ** 2 for report in reports]
            )
        )
        # The median rule runs before the arm leverage multiplier (X151-F5).
        assert uncorrected_variance(repeated["ate"]) == pytest.approx(expected)

    def test_the_score_equation_is_still_solved(self, repeated: Any) -> None:
        check = score_check(repeated)
        assert check.passed, check.summary()

    def test_the_score_check_examines_every_draw(self, repeated: Any, once: Any) -> None:
        # A draw whose targeting step failed contributes to the reported estimate exactly
        # as the others do, so checking one of R would let that failure through.
        names = [row.name for row in score_check(repeated).rows if row.kind == "fluctuation"]
        assert len(names) == REPEATS * len(repeated.fluctuations)
        assert "mean[draw 2]" in names
        # An ordinary fit's rows keep their plain group names, unsuffixed.
        plain = [row.name for row in score_check(once).rows if row.kind == "fluctuation"]
        assert plain == list(once.fluctuations)
        assert not any("[draw" in name for name in plain)


def _per_draw_detail(result: Any) -> list[Any]:
    """Each draw's own ``CVTargeting``, re-solved from its cached nuisance fits.

    Cheap -- ``_retarget_detailed`` re-runs the targeting step only -- and it is the only
    way to recover the per-draw reports behind the median result, since the
    result keeps the fold-level detail of the first draw alone.
    """
    estimands = tuple(dict.fromkeys(parameter_stem(name) for name in result.estimates))
    details = []
    for repeat in result._repeats:
        _, _, detail = result.estimator._retarget_detailed(
            result.data,
            repeat.nuisance,
            estimands=estimands,
            g_bounds=result.config.g_bounds,
            g_bounds_conditional=result.config.g_bounds_conditional,
        )
        details.append(detail)
    return details


class TestRepeatedCanonicalCVTMLE:
    """``repeats=R`` with ``cv_evaluation=True``: median-combine fold-evaluated fits.

    Each draw contributes its canonical point and cross-validated variance. The repeated
    report applies the same median within-plus-between rule as the stacked path.
    """

    def test_one_repeat_is_bit_for_bit_an_ordinary_canonical_fit(self, binary_frame: Any) -> None:
        # The regression guard, as for the pooled path: repeats=1 must not merely agree
        # with the old code path, it must be it.
        plain = fast_tmle(**CANONICAL).fit(binary_frame, **COLUMNS).single()
        explicit = fast_tmle(repeats=1, **CANONICAL).fit(binary_frame, **COLUMNS).single()
        for name in plain.estimates:
            assert explicit[name].psi == plain[name].psi
            assert explicit[name].variance == plain[name].variance
            np.testing.assert_array_equal(
                explicit[name].influence_curve, plain[name].influence_curve
            )

    def test_the_estimate_is_the_median_of_the_draws_canonical_estimates(
        self, canonical: Any
    ) -> None:
        details = _per_draw_detail(canonical)
        for name, estimate in canonical.estimates.items():
            parts = [detail.fold_evaluated[name] for detail in details]
            expected = (
                float(np.exp(np.median([part.log_psi for part in parts])))
                if estimate.scale == "ratio"
                else float(np.median([part.psi for part in parts]))
            )
            assert estimate.psi == pytest.approx(expected, rel=1e-12)

    def test_the_variance_is_the_median_within_plus_between_quantity(self, canonical: Any) -> None:
        details = _per_draw_detail(canonical)
        for name, estimate in canonical.estimates.items():
            points = np.asarray([detail.fold_evaluated[name].psi for detail in details])
            centre = float(np.median(points))
            expected = float(
                np.median(
                    [
                        detail.variance[name] + (point - centre) ** 2
                        for detail, point in zip(details, points, strict=True)
                    ]
                )
            )
            assert uncorrected_variance(estimate) == pytest.approx(expected)

    def test_it_is_not_the_variance_of_the_median_draw_curve(self, canonical: Any) -> None:
        for name, estimate in canonical.estimates.items():
            from_curve = influence_variance(estimate.influence_curve)
            assert estimate.variance != pytest.approx(from_curve, rel=1e-6), name

    def test_the_canonical_report_is_the_one_the_fit_headlines(self, canonical: Any) -> None:
        detail = canonical.cv_targeting
        assert detail.repeats == REPEATS
        for name, estimate in canonical.estimates.items():
            assert detail.fold_evaluated[name].psi == estimate.psi
            # The headline takes the arm leverage multiplier (X151-F5); the detail does not.
            assert detail.fold_evaluated[name].variance == pytest.approx(
                uncorrected_variance(estimate), rel=1e-12
            )

    def test_the_pooled_report_stitches_the_same_fold_weighted_update(
        self, binary_frame: Any, canonical: Any
    ) -> None:
        # ``detail.pooled`` changes only the evaluation of the fold-evaluated fit; it
        # deliberately does not rerun Levy's default row-weighted targeting loss. The
        # standalone default below is therefore close under balanced folds, but need not
        # be identical. Both pooled reports use the median within-plus-between rule.
        settings = {**CANONICAL, "cv_evaluation": False}
        levy = fast_tmle(repeats=REPEATS, **settings).fit(binary_frame, **COLUMNS).single()
        differs = []
        for name, estimate in levy.estimates.items():
            comparison = canonical.cv_targeting.pooled[name]
            assert np.isfinite(comparison.variance)
            assert abs(comparison.psi - estimate.psi) < 0.1 * estimate.std_error
            differs.append(comparison.psi != estimate.psi)
        assert any(differs)

    def test_the_two_reports_still_diverge_on_att(self, canonical: Any) -> None:
        # The pooled ATT conditions under the whole-sample arm share; canonical ATT
        # averages the fold-specific conditioning populations.
        detail = canonical.cv_targeting
        assert detail.fold_evaluated["ate"].psi == pytest.approx(detail.pooled["ate"].psi, rel=1e-9)
        assert detail.fold_evaluated["att"].psi != pytest.approx(detail.pooled["att"].psi, rel=1e-9)

    def test_the_fold_level_detail_describes_the_first_draw(self, canonical: Any) -> None:
        # Fold 3 of one draw is not fold 3 of another, so these are the only fields with
        # nothing to average along -- and a reader has to be able to tell which they are.
        first = _per_draw_detail(canonical)[0]
        assert canonical.cv_targeting.fold_epsilon == first.fold_epsilon
        assert canonical.cv_targeting.fold_estimates == first.fold_estimates
        note = canonical.cv_targeting.summary().note("cv_first_split")
        assert "the fold columns describe the first split only" in note.text

    def test_the_score_equation_is_still_solved(self, canonical: Any) -> None:
        check = score_check(canonical)
        assert check.passed, check.summary()

    def test_the_summary_names_the_estimator_and_the_variance_rule(self, canonical: Any) -> None:
        settings = canonical.summary(detail="full").section("Settings").lines
        assert vocabulary.CROSS_FIT_EVALUATION[True] in " ".join(settings)
        repeated = canonical.summary().note("repeated_splits").text
        assert "median over 3 random splits" in repeated
        assert "includes the spread between splits" in repeated


class TestTheRejectedVarianceRule:
    """Why a combined curve gets no cross-validated variance of its own.

    Not merely that the partition would be an arbitrary pick among the ``R``: with equal
    fold sizes the partition makes no difference at all, so the number would be the pooled
    uncentred second moment wearing a cross-validated name.  On arrays, where it is
    arithmetic.
    """

    def test_equal_folds_make_the_partition_carry_no_information(self) -> None:
        curve = np.random.default_rng(0).normal(size=60)
        pooled = float(np.mean(curve**2)) / curve.size
        for seed in range(4):
            order = np.random.default_rng(seed).permutation(curve.size)
            partition = [order[start::4] for start in range(4)]
            assert {index.size for index in partition} == {15}
            assert cross_validated_variance(curve, partition) == pytest.approx(pooled, rel=1e-12)


class TestEveryStageOfTheSplitIsRedrawn:
    """A draw redraws the nested cross-validation too, not only the outer folds.

    Averaging over one stage of a randomised procedure while pinning the rest would leave
    every draw scoring its Super Learner candidates -- and, for C-TMLE, choosing where to
    stop -- against one fixed partition.
    """

    @staticmethod
    def _seeds_seen(where: str, name: str, monkeypatch: Any, key: str) -> list[Any]:
        # import_module rather than ``from cleverly.estimators import tmle``: the package
        # re-exports the *function* of that name, which shadows the module.
        module = import_module(where)
        seen: list[Any] = []
        original = getattr(module, name)

        def spy(*args: Any, **kwargs: Any) -> Any:
            seen.append(kwargs.get(key))
            return original(*args, **kwargs)

        monkeypatch.setattr(module, name, spy)
        return seen

    def test_every_draw_resolves_its_learners_at_its_own_seed(
        self, frame: Any, monkeypatch: Any
    ) -> None:
        seen = self._seeds_seen(
            "cleverly.estimators.tmle", "resolve_learner", monkeypatch, "random_state"
        )
        estimator = fast_tmle(repeats=REPEATS, estimands=["ate"])
        result = estimator.fit(frame, **COLUMNS).single()
        # The generic point-treatment preflight (the fold and outcome-scale rules) resolves each
        # package Super Learner role once, at the estimator's own random_state, to read
        # its task -- before any split-specific draw and outside the per-repeat loop.
        # Every per-repeat resolution still lands on that repeat's own seed; the
        # preflight's fixed seed is the one addition to the set below.
        assert set(seen) == set(estimator.crossfit_plan(result.data).seeds()) | {
            estimator.random_state
        }
        assert len(set(seen)) == REPEATS + 1

    def test_an_ordinary_fit_still_uses_the_estimators_own_random_state(
        self, frame: Any, monkeypatch: Any
    ) -> None:
        seen = self._seeds_seen(
            "cleverly.estimators.tmle", "resolve_learner", monkeypatch, "random_state"
        )
        fast_tmle(estimands=["ate"]).fit(frame, **COLUMNS)
        assert set(seen) == {FAST_KWARGS["random_state"]}

    def test_the_ctmle_selection_folds_follow_the_draw(self, frame: Any, monkeypatch: Any) -> None:
        from cleverly.estimators import CTMLE

        seen = self._seeds_seen(
            "cleverly.estimators.ctmle", "make_folds", monkeypatch, "random_state"
        )
        estimator = CTMLE(**{**FAST_KWARGS, "repeats": 2, "estimands": ["ate"]})
        result = estimator.fit(frame, **COLUMNS).single()
        assert set(seen) == set(estimator.crossfit_plan(result.data).seeds())


class TestTheSpreadAcrossDraws:
    """``repeat_spread`` -- how far the fold assignment moved the answer."""

    def test_it_is_the_standard_deviation_of_the_draws(self, repeated: Any) -> None:
        spread = repeated.repeat_spread()
        assert set(spread) == set(repeated.estimates)
        for name, value in spread.items():
            assert value == pytest.approx(split_spread(repeated, name))
        # And the draws it is the spread of are the ones the report takes the median of.
        assert repeated.psi("ate") == pytest.approx(
            float(np.median([repeat.psi["ate"] for repeat in repeated._repeats]))
        )

    def test_a_ratio_takes_its_spread_on_the_scale_its_standard_error_lives_on(
        self, ratio_repeated: Any
    ) -> None:
        """The headline of the correction: ``sd/se`` has to compare two like quantities.

        ``std_error`` for ``rr`` and ``or`` is the standard error of ``log psi`` -- the
        interval is exponentiated back. A spread taken on ``psi`` itself is larger by
        roughly ``psi``, so the printed ratio for an ``or`` near two was inflated by about
        a factor of two while the ``ate`` beside it was right. The difference-scale
        parameters must be untouched by the same rule.
        """
        spread = ratio_repeated.repeat_spread()
        assert set(spread) == {"ate", "rr", "or"}

        for name in ("rr", "or"):
            draws = [draw.psi[name] for draw in ratio_repeated._repeats]
            assert ratio_repeated.estimates[name].scale == "ratio"
            assert spread[name] == pytest.approx(float(np.std(np.log(draws), ddof=1)))
            # And it is not the naive spread, which is what the correction replaced.
            assert spread[name] != pytest.approx(float(np.std(draws, ddof=1)), rel=1e-3)

        ate_draws = [draw.psi["ate"] for draw in ratio_repeated._repeats]
        assert ratio_repeated.estimates["ate"].scale == "difference"
        assert spread["ate"] == pytest.approx(float(np.std(ate_draws, ddof=1)))

    def test_the_summary_says_which_scale_the_split_noise_is_on(self, ratio_repeated: Any) -> None:
        (line,) = spread_lines(ratio_repeated)
        assert "on the scale the interval is computed on" in line
        assert "spread_scale" in ratio_repeated.summary().note_codes

    def test_one_draw_has_no_spread_to_report(self, once: Any) -> None:
        """And the ordinary reason for it never reaches an ordinary reader.

        ``SPREAD_SINGLE_DRAW`` is the state of nearly every fit this package produces, so
        printing it would put an "unavailable" line under every summary. The reason is
        retained for a caller that asks, and the renderers gate on the draw count.
        """
        with pytest.raises(ValueError, match="moved between draws"):
            once.repeat_spread()

        diagnostics = once.diagnostics.nuisance_models()
        assert diagnostics.repeat_spread == ()
        assert diagnostics.repeat_spread_omission == SPREAD_SINGLE_DRAW
        assert "split spread unavailable" not in diagnostics.summary()
        assert SPREAD_SINGLE_DRAW not in diagnostics.summary()
        assert (
            "split spread unavailable" not in once.diagnostics.run_all()["nuisance_models"].detail
        )

    def test_the_nuisance_report_pairs_split_spread_with_the_reported_error(
        self, repeated: Any
    ) -> None:
        diagnostics = repeated.diagnostics.nuisance_models()

        assert diagnostics.repeat_spread_omission is None
        assert {row.estimand for row in diagnostics.repeat_spread} == set(repeated.estimates)
        for row in diagnostics.repeat_spread:
            expected = split_spread(repeated, row.estimand)
            assert row.n_repeats == REPEATS
            assert row.standard_deviation == pytest.approx(expected)
            assert row.reported_standard_error == repeated[row.estimand].std_error
            assert row.ratio_to_standard_error == pytest.approx(
                expected / repeated[row.estimand].std_error
            )
        (spread,) = [
            table
            for table in diagnostics.summary().tables
            if table.title == vocabulary.SPREAD_TABLE
        ]
        assert [row[0].value for row in spread.rows] == [
            row.estimand for row in diagnostics.repeat_spread
        ]
        assert "split spread" in repeated.diagnostics.run_all()["nuisance_models"].detail

    def test_the_combined_row_names_the_widest_parameter_and_not_the_narrowest(
        self, repeated: Any
    ) -> None:
        """``max`` over the rows, and the five-parameter fit that can tell it from ``min``.

        Every other report here carries one finite row, where a selection rule cannot be
        wrong.  This fit reports five, so the winner is pinned by both its value and its
        name, and the losing extreme is required to be absent.
        """
        report = repeated.diagnostics.nuisance_models()
        ratios = {row.estimand: row.ratio_to_standard_error for row in report.repeat_spread}
        assert len(ratios) == 5
        widest = max(ratios, key=lambda name: ratios[name])
        narrowest = min(ratios, key=lambda name: ratios[name])
        assert widest != narrowest

        detail = repeated.diagnostics.run_all()["nuisance_models"].detail
        assert f"split spread for 5 parameter(s) across {REPEATS} draws" in detail
        assert f"largest sd/se {ratios[widest]:.3g} for {widest}" in detail
        assert f"for {narrowest}" not in detail
        assert f"{ratios[narrowest]:.3g}" not in detail

    def test_a_draw_specific_mutation_moves_the_retained_spread(self, repeated: Any) -> None:
        before = repeated.diagnostics.nuisance_models().repeat_spread[0]
        draws = list(repeated._repeats)
        changed = dict(draws[-1].psi)
        changed[before.estimand] += 0.5
        draws[-1] = replace(draws[-1], psi=changed)
        mutated = replace(repeated, _repeats=tuple(draws))

        after = mutated.diagnostics.nuisance_models().repeat_spread[0]
        assert after.standard_deviation == pytest.approx(split_spread(mutated, before.estimand))
        assert after.standard_deviation != pytest.approx(before.standard_deviation)

    def test_a_missing_draw_value_retains_the_parameter_and_an_omission(
        self, repeated: Any
    ) -> None:
        draws = list(repeated._repeats)
        missing = next(iter(repeated.estimates))
        changed = dict(draws[-1].psi)
        del changed[missing]
        draws[-1] = replace(draws[-1], psi=changed)
        mutated = replace(repeated, _repeats=tuple(draws))

        report = mutated.diagnostics.nuisance_models()
        assert [row.estimand for row in report.repeat_spread] == list(repeated.estimates)
        row = next(item for item in report.repeat_spread if item.estimand == missing)
        assert np.isnan(row.standard_deviation)
        assert np.isnan(row.ratio_to_standard_error)
        assert report.repeat_spread_omission == SPREAD_UNAVAILABLE_DRAWS + missing
        assert _spread_omission(report) == f"{SPREAD_UNAVAILABLE_DRAWS}{missing}"
        assert f"split spread unavailable: {SPREAD_UNAVAILABLE_DRAWS}{missing}" in (
            mutated.diagnostics.run_all()["nuisance_models"].detail
        )

    def test_a_spread_with_no_finite_value_gets_its_own_reason(self, ratio_repeated: Any) -> None:
        """A ``nan`` spread and an uncomputed spread are different states, and say so.

        A ratio draw at or below zero has no inference-scale value at all, so the spread
        it produces is ``nan`` rather than a number.  The row stays -- the parameter was
        reported and a reader still wants its standard error -- and the reason names the
        parameter rather than leaving the reader to find the ``nan`` cell.
        """
        draws = list(ratio_repeated._repeats)
        draws[-1] = replace(draws[-1], psi={**draws[-1].psi, "rr": -0.5})
        mutated = replace(ratio_repeated, _repeats=tuple(draws))

        assert np.isnan(mutated.repeat_spread()["rr"])
        report = mutated.diagnostics.nuisance_models()
        row = next(item for item in report.repeat_spread if item.estimand == "rr")
        assert np.isnan(row.standard_deviation)
        assert np.isnan(row.ratio_to_standard_error)
        assert row.reported_standard_error == ratio_repeated["rr"].std_error
        assert report.repeat_spread_omission == SPREAD_NOT_FINITE + "rr"
        assert _spread_omission(report) == f"{SPREAD_NOT_FINITE}rr"
        assert f"split spread unavailable: {SPREAD_NOT_FINITE}rr" in (
            mutated.diagnostics.run_all()["nuisance_models"].detail
        )
        # The other parameters are unaffected, which is why the whole call does not raise.
        assert np.isfinite(mutated.repeat_spread()["ate"])

    @pytest.mark.parametrize("value", [float("nan"), float("inf")])
    def test_a_non_finite_psi_is_not_finite_on_any_scale(self, repeated: Any, value: float) -> None:
        """The guard has to sit outside the ratio branch, and ``inf`` is what proves it.

        ``nan`` alone cannot: it reaches ``np.std`` without complaint and propagates to the
        same answer either way.  An infinite draw is the falsifying input.  ``np.std`` warns
        on it, and this project turns a ``RuntimeWarning`` into an error, so a guard scoped
        to ratios raises here instead of reporting the ``nan`` the docstring promises.
        """
        draws = list(repeated._repeats)
        draws[-1] = replace(draws[-1], psi={**draws[-1].psi, "ate": value})
        mutated = replace(repeated, _repeats=tuple(draws))

        assert mutated["ate"].scale != "ratio"
        assert np.isnan(mutated.repeat_spread()["ate"])
        report = mutated.diagnostics.nuisance_models()
        assert np.isnan(report.repeat_spread[0].standard_deviation)
        assert report.repeat_spread[0].estimand == "ate"
        assert report.repeat_spread_omission == SPREAD_NOT_FINITE + "ate"

    def test_the_estimator_summary_prints_a_dash_for_a_spread_it_does_not_have(
        self, ratio_repeated: Any
    ) -> None:
        """The other renderer of this quantity, held to the same rule as the report table.

        ``RepeatSpreadRow.row`` prints ``-`` for a cell with no finite value.  This block
        printed ``nan (nan% of std_err)`` for the identical state, one call away.
        """
        draws = list(ratio_repeated._repeats)
        draws[-1] = replace(draws[-1], psi={**draws[-1].psi, "rr": -0.5})
        mutated = replace(ratio_repeated, _repeats=tuple(draws))

        summary = mutated.summary(detail="full")
        assert "rr has no spread on that scale" in str(summary)
        assert "nan" not in str(summary)
        # The finite parameters still report their spread, so the line is not a blanket.
        (line,) = [line for line in spread_lines(mutated) if line.startswith("Spread")]
        assert "ate " in line
        assert "rr " not in line

    def test_no_reported_parameter_leaves_a_reason_and_no_row(self, repeated: Any) -> None:
        """The last omission reason, and the only one no fitted result reaches.

        A fit always reports at least one estimand, so this state is constructed rather
        than fitted.  It is still the documented contract of the field: a caller that
        receives no row receives a cause, never an unexplained empty tuple.
        """
        mutated = replace(repeated, estimates={})

        report = mutated.diagnostics.nuisance_models()
        assert report.repeat_spread == ()
        assert report.repeat_spread_omission == SPREAD_NO_PARAMETERS
        assert _spread_omission(report) == SPREAD_NO_PARAMETERS

    @pytest.mark.parametrize("variance", [0.0, float("nan")])
    def test_a_row_survives_a_standard_error_it_cannot_divide_by(
        self, repeated: Any, variance: float
    ) -> None:
        """The ratio is the only cell that needs the standard error, so only it goes.

        Both guards are dropped terms under every other test here, because a real fit
        reports a positive finite standard error for every parameter.  A zero divisor
        would return an infinity, and a ``nan`` one would propagate silently; the row that
        carries the spread the reader asked for must survive either.
        """
        estimates = dict(repeated.estimates)
        estimates["ate"] = replace(estimates["ate"], variance=variance)
        mutated = replace(repeated, estimates=estimates)
        assert not mutated["ate"].std_error > 0.0

        report = mutated.diagnostics.nuisance_models()
        assert [row.estimand for row in report.repeat_spread] == list(repeated.estimates)
        row = next(item for item in report.repeat_spread if item.estimand == "ate")
        assert row.standard_deviation == pytest.approx(split_spread(repeated, "ate"))
        assert np.isnan(row.ratio_to_standard_error)
        # The spread itself is available, so this is not an omission.
        assert report.repeat_spread_omission is None
        # And the combined row still names a finite winner rather than this row.
        detail = mutated.diagnostics.run_all()["nuisance_models"].detail
        assert "largest sd/se" in detail
        assert "for ate" not in detail
        from tests.unit.test_outcome_tail import BINARY

        assert BINARY in detail
        assert not re.search(r"\b(?:nan|inf(?:inity)?)\b", detail, re.IGNORECASE)

    def test_a_cell_with_no_finite_value_prints_a_dash(self) -> None:
        """The table renders the ``nan`` states above the way every other table does."""
        from cleverly.validation import RepeatSpreadRow

        assert RepeatSpreadRow("rr", 3, float("nan"), 0.25, float("nan")).row() == [
            "rr",
            "3",
            "-",
            "0.25",
            "-",
        ]
        assert RepeatSpreadRow("ate", 3, 0.5, 0.25, 2.0).row() == ["ate", "3", "0.5", "0.25", "2"]

    def test_the_spread_frame_uses_the_fit_backend(self, repeated: Any) -> None:
        frame = repeated.diagnostics.nuisance_models().repeat_spread_frame()
        assert list(frame.columns) == [
            "estimand",
            "n_repeats",
            "standard_deviation",
            "reported_standard_error",
            "ratio_to_standard_error",
        ]
        assert frame["estimand"].to_list() == list(repeated.estimates)

    def test_the_summary_shows_it_beside_the_standard_error(self, repeated: Any, once: Any) -> None:
        assert any(
            line.startswith("Spread of each row across the 3 splits")
            for line in spread_lines(repeated)
        )
        assert spread_lines(once) == []
        assert once.summary(detail="full").section("Settings").lines

    def test_it_survives_the_round_trip(self, repeated: Any) -> None:
        report = repeated.diagnostics.nuisance_models()
        combined = repeated.diagnostics.run_all()
        reloaded = loads(dumps(repeated))
        assert reloaded.repeat_spread() == repeated.repeat_spread()
        restored = reloaded.diagnostics.nuisance_models()
        assert restored.repeat_spread == report.repeat_spread
        assert restored.repeat_spread_frame().to_dict(
            orient="list"
        ) == report.repeat_spread_frame().to_dict(orient="list")
        assert (
            reloaded.diagnostics.run_all()["nuisance_models"].detail
            == combined["nuisance_models"].detail
        )

    def test_nan_rows_keep_equality_and_hashing_across_pickle(self, repeated: Any) -> None:
        from cleverly.validation import RepeatSpreadRow

        row = RepeatSpreadRow("ate", repeated.n_repeats, 0.0, 0.0, float("nan"))
        restored = pickle.loads(pickle.dumps(row))
        assert restored == row
        assert hash(restored) == hash(row)


class TestWhatTheResultExposes:
    def test_nuisance_and_fluctuations_read_through_to_the_first_draw(self, repeated: Any) -> None:
        assert repeated.nuisance is repeated.repeats[0].nuisance
        assert repeated.fluctuations is repeated.repeats[0].fluctuations
        assert repeated.nuisances == tuple(r.nuisance for r in repeated._repeats)
        assert repeated.n_repeats == REPEATS

    def test_the_summary_says_the_fit_was_repeated(self, repeated: Any, once: Any) -> None:
        text = repeated.summary().note("repeated_splits").text
        assert "median over 3 random splits" in text
        # A coordinatewise median breaks the identities between rows, which is why
        # ``contrast()`` combines per-draw contrasts.  A reader who subtracts two rows of the
        # printed table works on the medians by hand, so the table has to say so.
        assert "a difference of two rows need not equal a third" in text
        assert "repeated_splits" not in once.summary().note_codes
        assert once.summary().table("estimates").rows

    def test_the_declared_plan_records_the_count(self, repeated: Any) -> None:
        assert repeated.config.crossfit.repeats == REPEATS
        assert repeated.config.crossfit.repeated
        assert "median over 3 draws" in repeated.config.crossfit.describe()


class TestRefusedCombinations:
    def test_repeats_must_be_positive(self) -> None:
        with pytest.raises(ValueError, match="repeats must be at least 1"):
            fast_tmle(repeats=0)

    def test_repeats_needs_a_split_to_draw(self) -> None:
        with pytest.raises(ValueError, match="no split to draw"):
            fast_tmle(repeats=3, cross_fit=False)

    def test_fold_targeting_without_cv_evaluation_is_allowed(self, frame: Any) -> None:
        result = fast_tmle(repeats=2, targeting_scheme="fold").fit(frame, **COLUMNS).single()
        assert result.n_repeats == 2
        assert np.isfinite(result["ate"].std_error)

    def test_cv_evaluation_needs_cross_fitted_predictions(self) -> None:
        with pytest.raises(ValueError, match="cross_fit=True"):
            fast_tmle(repeats=3, cv_evaluation=True, cross_fit=False)

    def test_multiplier_bands_do_not_represent_the_median_estimator(self, frame: Any) -> None:
        with pytest.raises(CapabilityError, match="simultaneous=True is not defined"):
            fast_tmle(repeats=3, simultaneous=True, estimands=["ey1", "ey0"]).fit(frame, **COLUMNS)

    def test_one_estimand_builds_no_band_so_there_is_nothing_to_refuse(self, frame: Any) -> None:
        # ``simultaneous`` defaults to True and a band needs two estimates, so refusing on
        # the flag alone killed every single-estimand repeated fit over a band the fit
        # would never have built.
        result = (
            fast_tmle(repeats=2, simultaneous=True, estimands=["ate"])
            .fit(frame, **COLUMNS)
            .single()
        )
        assert result.n_repeats == 2
        assert result.simultaneous is None

    def test_an_explicit_band_over_an_expanding_target_refuses_before_any_learner(
        self, frame: Any
    ) -> None:
        # One target that expands into two estimates (``ey`` over the arms) passed a
        # ``len(estimands)`` guard and was refused at the band only after every repeat had
        # fit (X150-F3). The learner records each fit, so the refusal must come at zero.
        fits: list[int] = []

        class Counting(LogisticRegression):
            def fit(self, X: Any, y: Any, sample_weight: Any = None) -> Any:
                fits.append(1)
                return super().fit(X, y, sample_weight=sample_weight)

        estimator = fast_tmle(
            repeats=2,
            simultaneous=True,
            estimands=["ey"],
            outcome_learner=Counting(),
            treatment_learner=Counting(),
        )
        with pytest.raises(CapabilityError, match="simultaneous=True is not defined"):
            estimator.fit(frame, **COLUMNS)
        assert fits == []

    def test_the_default_skips_the_band_of_a_repeated_fit_and_says_why(self, frame: Any) -> None:
        # ``simultaneous`` unset asks for a band wherever the fit defines one; the median
        # rule defines none, so the repeated fit reports pointwise intervals (X150-F3).
        result = (
            fast_tmle(repeats=2, simultaneous=None, estimands=["ey"]).fit(frame, **COLUMNS).single()
        )
        assert result.n_repeats == 2
        assert result.simultaneous is None
        assert NO_REPEATED_BANDS in " ".join(str(result.summary(detail="full")).split())


class TestTheSensitivityLayerFollowsTheDraws:
    def test_the_truncation_curve_combines_all_draws(self, repeated: Any) -> None:
        # At the bound the fit used, the swept estimate must reproduce the reported one.
        # It does only if the sweep combines the same way the fit did.
        curve = truncation_curve(repeated, bounds=[repeated.config.g_bounds[0]], estimands=["ate"])
        assert float(curve["psi"][0]) == pytest.approx(repeated.psi("ate"), rel=1e-9)
        assert bool(curve["is_fitted_bound"][0])
        assert float(curve["fitted_psi"][0]) == repeated.psi("ate")
        assert float(curve["delta_from_fitted"][0]) == pytest.approx(0.0, abs=1e-12)

    def test_a_swept_bound_moves_all_the_draws(self, frame: Any, repeated: Any) -> None:
        """At a bound that binds, the sweep equals the median of a repeated fit at that bound."""
        bound = 0.2
        curve = truncation_curve(repeated, bounds=[bound], estimands=["ate"])
        refit = (
            fast_tmle(
                repeats=REPEATS, estimands=DIFFERENCE_ESTIMANDS, g_bounds=(bound, 1.0 - bound)
            )
            .fit(frame, **COLUMNS)
            .single()
        )
        assert float(curve["psi"][0]) == pytest.approx(refit.psi("ate"), rel=1e-9)
        assert abs(refit.psi("ate") - repeated.psi("ate")) > 5e-4
        # The median of the draws is not the first draw's value, so a sweep of one draw fails.
        assert abs(refit._repeats[0].estimates["ate"].psi - refit.psi("ate")) > 1e-3

    def test_the_positivity_report_says_which_draw_it_describes(
        self, repeated: Any, once: Any
    ) -> None:
        assert positivity_report(repeated).n_repeats == REPEATS
        split = vocabulary.SPLIT_SHOWN
        summary = positivity_report(repeated).summary()
        assert summary.facts[split] == "split 1 of 3"
        assert "first_split" in summary.note_codes
        assert split not in positivity_report(once).summary().facts
        assert "first_split" not in positivity_report(once).summary().note_codes

    def test_the_nuisance_diagnostics_say_so_too(self, repeated: Any) -> None:
        report = repeated.diagnostics.nuisance_models()
        assert report.n_repeats == REPEATS
        split = vocabulary.SPLIT_SHOWN
        assert dict(report.summary().header)[split] == "split 1 of 3"
        assert dict(replace(report, reported_repeat=2).summary().header)[split] == "split 2 of 3"
        assert split not in dict(replace(report, n_repeats=1).summary().header)

    def test_the_group_load_row_counts_the_same_draws_the_report_does(
        self, repeated: Any, once: Any
    ) -> None:
        """The assessment row and the report it was built from have to agree on the total.

        A target-group score-load row records no draw count of its own, deliberately: the
        count belongs to the whole fit and a second copy on every row is a second place for
        it to disagree with the first. The row's own count was read anyway, and a
        ``GroupScoreLoadRow`` has none, so every repeated arm-level fit printed a total of
        one draw beside a summary that printed three.

        A fit with one draw prints ``of 01`` either way, which is why the pair is here.
        """
        detail = repeated.diagnostics.run_all()["support"].detail
        assert f"draw {REPORTED_DRAW:02d} of {REPEATS:02d}" in detail
        assert detail == repeated.assess().diagnostics["support"].detail
        assert positivity_report(repeated).summary().facts[vocabulary.SPLIT_SHOWN] == (
            f"split {REPORTED_DRAW} of {REPEATS}"
        )

        assert f"draw {REPORTED_DRAW:02d} of 01" in once.diagnostics.run_all()["support"].detail


class TestTheOmittedVariableBoundNeedsItsOwnMedianInfluenceFunction:
    @pytest.fixture(scope="class")
    def binary_fit(self) -> Any:
        frame, _ = make_binary_outcome(n=N, seed=17)
        return fast_tmle(repeats=2, estimands=["ate"]).fit(frame, **COLUMNS).single()

    def test_the_elements_name_a_draw_instead_of_combining_influence_terms(
        self, binary_fit: Any
    ) -> None:
        """Each draw has its own elements, and a bare request does not pick one silently.

        The bound itself combines the draws by the median rule
        (``tests/unit/test_omitted_variable_repeats.py``).
        """
        from cleverly.sensitivity.omitted_variable import sensitivity_elements

        with pytest.raises(CapabilityError, match="describe one draw"):
            sensitivity_elements(binary_fit, "ate")
        draws = [sensitivity_elements(binary_fit, "ate", repeat=r) for r in range(2)]
        assert draws[0].max_bias != draws[1].max_bias


class TestSerialization:
    def test_every_draw_survives_the_round_trip(self, repeated: Any) -> None:
        reloaded = loads(dumps(repeated))
        assert reloaded.n_repeats == REPEATS
        assert reloaded.config.crossfit.repeats == REPEATS
        for original, restored in zip(repeated._repeats, reloaded._repeats, strict=True):
            np.testing.assert_array_equal(
                original.nuisance.propensity.values, restored.nuisance.propensity.values
            )
            np.testing.assert_array_equal(
                original.nuisance.folds.assignment, restored.nuisance.folds.assignment
            )
            np.testing.assert_array_equal(
                original.fluctuations["mean"].epsilon, restored.fluctuations["mean"].epsilon
            )

    def test_the_live_estimator_carries_the_repeat_count(self, repeated: Any) -> None:
        reloaded = loads(dumps(repeated))
        assert reloaded.estimator.repeats == REPEATS

    def test_a_reloaded_fit_reproduces_its_own_report(self, repeated: Any) -> None:
        reloaded = loads(dumps(repeated))
        assert reloaded.psi("ate") == repeated.psi("ate")
        curve = truncation_curve(reloaded, bounds=[reloaded.config.g_bounds[0]], estimands=["ate"])
        assert float(curve["psi"][0]) == pytest.approx(reloaded.psi("ate"), rel=1e-9)
        assert bool(curve["is_fitted_bound"][0])
        assert float(curve["fitted_psi"][0]) == reloaded.psi("ate")


class TestVariantsInheritRepeats:
    def test_ctmle_repeats_its_selection_per_draw(self) -> None:
        """Each draw selects for itself, and the retained artifact is draw one's.

        ``selection_folds=2`` rather than the default is what makes this falsifiable. At
        the default the search cuts at the intercept-only candidate in *both* draws, so
        the retained selection is the empty tuple, and an implementation that attributed
        it to the last draw -- or to no draw -- would pass every assertion here. With two
        selection folds the draws disagree, so the artifact can be traced to one of them.

        This module's shared ``frame`` fixture cannot supply that margin: its law fits
        every covariate it draws, so the search settles the same way on both draws (see
        :func:`_binary_outcome_with_an_omitted_covariate`). This test draws its own frame
        with a covariate withheld from the fit instead.
        """
        # CTMLE overrides _nuisances alone, and the repeat loop sits around that method,
        # so this works without estimators/ctmle.py knowing repeats exist.
        from cleverly.estimators import CTMLE

        frame = _binary_outcome_with_an_omitted_covariate(n=N, seed=11)
        kwargs = {**FAST_KWARGS, "repeats": 2, "estimands": ["ate"], "selection_folds": 2}
        result = CTMLE(**kwargs).fit(frame, **COLUMNS).single()
        assert result.n_repeats == 2
        per_draw = [tuple(repeat.nuisance.treatment_covariates) for repeat in result._repeats]
        assert len(set(per_draw)) == 2, "the draws must disagree for the attribution to bite"
        assert np.isfinite(result["ate"].plugin_std_error)

        report = result.diagnostics.nuisance_models()
        assert report.selection is result.extra["ctmle"]
        selected = tuple(report.selection.selected_covariates)
        assert selected, "the retained selection must name a covariate"
        assert selected == per_draw[0]
        assert selected != per_draw[1]
        assert set(selected) <= set(COLUMNS["covariates"])

        assert report.n_repeats == 2
        assert dict(report.summary().header)[vocabulary.SPLIT_SHOWN] == "split 1 of 2"
        assert "on draw 1 of 2" in result.diagnostics.run_all()["nuisance_models"].detail
        spread = next(row for row in report.repeat_spread if row.estimand == "ate")
        assert spread.standard_deviation == pytest.approx(split_spread(result, "ate"))

    def test_the_bootstrap_repeats_the_draws(self, frame: Any) -> None:
        # A replicate must resample the estimator that was reported -- the median of R
        # draws -- rather than a single draw, whose fold noise the report does not carry.
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            result = (
                fast_tmle(repeats=2, n_bootstrap=4, estimands=["ate"])
                .fit(frame, **COLUMNS)
                .single()
            )
        assert result["ate"].bootstrap is not None
        assert np.isfinite(result["ate"].bootstrap.std_error)


def _difference(point: Any) -> float:
    return float(point[0] - point[1])


def _difference_gradient(point: Any) -> Any:
    return np.array([1.0, -1.0])


class TestJointOperationsReadTheDraws:
    """``covariance()``, ``contrast()``, ``ratio()`` of a median-combined fit (X148-F7).

    Each reads every draw's own estimates: the matrix rule of Chernozhukov et al. (2018,
    equation 3.14) for the covariance, and equation 3.13 per draw for a derived value, the
    median of the per-draw values with the displacement added to each draw's variance.
    """

    def test_every_draw_keeps_its_estimates(self, repeated: Any) -> None:
        for repeat in repeated._repeats:
            assert repeat.estimates is not None
            assert set(repeated.estimates) <= set(repeat.estimates)
            assert repeat.estimates["ate"].psi == repeat.psi["ate"]
        # The projection-only readings stay gated on the projection.
        assert repeated.se_without_displacement == {}

    def test_the_covariance_is_the_matrix_rule(self, repeated: Any) -> None:
        names = ["ey1", "ey0"]
        draws = [repeat.estimates for repeat in repeated._repeats]
        matrix = repeated.covariance(names)
        values = np.array([[draw[name].psi for name in names] for draw in draws])
        offsets = values - np.median(values, axis=0)
        candidates = [
            estimate_covariance(draw, names) + np.outer(offset, offset)
            for draw, offset in zip(draws, offsets, strict=True)
        ]
        norms = [float(np.linalg.eigvalsh(candidate)[-1]) for candidate in candidates]
        # The matrix rule runs before the arm leverage scaling (X151-F5).
        expected = leverage_scaled(
            candidates[int(np.argsort(norms, kind="stable")[1])], repeated.estimates, names
        )
        np.testing.assert_allclose(matrix, expected, rtol=1e-12)
        for name in names:
            # Equal up to rounding: the scaling multiplies by the square root of the
            # multiplier twice, where the variance takes the multiplier once.
            assert repeated.covariance([name])[0, 0] == pytest.approx(
                repeated[name].variance, rel=1e-14
            )
        # Mutation control: the rule without the displacement is another matrix.
        bare = [estimate_covariance(draw, names) for draw in draws]
        bare_norms = [float(np.linalg.eigvalsh(candidate)[-1]) for candidate in bare]
        without = leverage_scaled(
            bare[int(np.argsort(bare_norms, kind="stable")[1])], repeated.estimates, names
        )
        assert np.max(np.abs(without - matrix)) > 1e-10

    def test_a_contrast_is_the_median_of_the_draws_contrasts(self, repeated: Any) -> None:
        draws = [repeat.estimates for repeat in repeated._repeats]
        derived = repeated.contrast(_difference, ["att", "atc"], gradient=_difference_gradient)
        per_draw = [draw["att"].psi - draw["atc"].psi for draw in draws]
        assert derived.psi == pytest.approx(float(np.median(per_draw)), abs=1e-14)
        variances = [
            influence_variance(draw["att"].influence_curve - draw["atc"].influence_curve, None)
            for draw in draws
        ]
        middle = float(np.median(per_draw))
        expected = float(
            np.median([v + (t - middle) ** 2 for v, t in zip(variances, per_draw, strict=True)])
        )
        # The median then takes the one leverage correction of its draws (X313).
        assert derived.leverage is not None and derived.leverage.multiplier > 1.0
        assert derived.leverage.total_variance == pytest.approx(expected, rel=1e-12)
        assert derived.variance == pytest.approx(expected * derived.leverage.multiplier, rel=1e-12)
        assert derived.bootstrap is None
        # Mutation controls: the function of the medians, and the rule without displacement
        # (on this fixture the displacement moves the att - atc median by about 19 %).
        at_medians = repeated["att"].psi - repeated["atc"].psi
        assert abs(at_medians - derived.psi) > 1e-12
        assert abs(float(np.median(variances)) - expected) > 1e-12 * expected

    def test_a_ratio_is_the_median_of_the_draws_ratios(self, repeated: Any) -> None:
        draws = [repeat.estimates for repeat in repeated._repeats]
        ratio = repeated.ratio("ey1", "ey0")
        per_draw = [float(np.log(draw["ey1"].psi / draw["ey0"].psi)) for draw in draws]
        assert ratio.log_psi == pytest.approx(float(np.median(per_draw)), abs=1e-14)
        assert ratio.scale == "ratio"
        assert ratio.bootstrap is None

    def test_the_draws_survive_a_round_trip(self, repeated: Any) -> None:
        restored = loads(dumps(repeated))
        np.testing.assert_array_equal(
            restored.covariance(["ey1", "ey0"]), repeated.covariance(["ey1", "ey0"])
        )


def test_a_continuous_contrast_reads_the_central_draws_curve() -> None:
    """The skew-widened t of a repeated contrast reads the central draw's derived curve."""
    from cleverly.datasets import make_linear_ate
    from cleverly.inference.influence import curve_acceleration, satterthwaite_df

    data = make_linear_ate(n=300, seed=5)[0]
    fit = (
        fast_tmle(repeats=REPEATS, estimands=["ey1", "ey0"], q_bounds=(-60.0, 60.0))
        .fit(data, outcome="Y", treatment="A", covariates=["W1", "W2"])
        .single()
    )
    draws = [repeat.estimates for repeat in fit._repeats]
    derived = fit.contrast(_difference, ["ey1", "ey0"], gradient=_difference_gradient)
    per_draw = [draw["ey1"].psi - draw["ey0"].psi for draw in draws]
    central = draws[int(np.argsort(per_draw, kind="stable")[1])]
    curve = central["ey1"].influence_curve - central["ey0"].influence_curve
    rows = curve != 0.0
    assert derived.outcome_family == "gaussian"
    assert derived.small_sample_df == pytest.approx(satterthwaite_df(curve, rows=rows), rel=1e-12)
    assert derived.acceleration == pytest.approx(curve_acceleration(curve, rows=rows), rel=1e-12)
