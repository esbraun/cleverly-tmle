"""Exact-law witnesses of ``option-treatment-adjustment`` (X76 part (d), Fix-8 plan section 4).

The study sizes its control from :func:`tests.studies._option_adjustment_laws.targeted_limit`,
the population targeting step on a weighted finite set of points.  These tests run that
function on an exact finite law, whose empirical law is the law, and check it against the
package fit with the study's own learners at ``1e-10``:

* the constructed-error outcome learner on a law whose instrument ``Z`` is left out of the
  mechanism reproduces the remainder ``P_0[(1 - g_0/gbar)(Q* - Q_0)]`` at the targeted ``Q*``
  under the default logistic fluctuation, and ``P_0[(1 - g_0/gbar)(Q_n - Q_0)]`` at the initial
  ``Q_n`` under ``fluctuation="linear"``, where the targeting update is a function of ``W_g``
  that the factor annihilates (``docs/technical-reference/point-treatment-tmle.md``);
* the term is nonzero (above ``1e-3``), and it vanishes when the mechanism is fitted on the
  whole set, which is the mutation control;
* a confounder left out of ``adjustment=`` biases the fit while an instrument left out does
  not, and a confounder left out of the mechanism alone does no harm when the outcome
  regression is correct.

The exact law draws ``W1``, ``W2`` and ``Z`` as independent Bernoulli(1/2) variables,
``g_0 = 0.25 + 0.25 W1 + 0.25 Z`` and ``Q_0(a, x) = expit(-log 3 + log 3 (a + x))`` in
quarters, with ``x = W1`` (``Z`` an instrument) or ``x = Z`` (``Z`` a confounder).  Every cell
probability is a multiple of 1/64 and each ``(W1, W2, Z)`` cell holds ``8 m`` rows, so ``P_n``
equals ``P_0``.  The logistic GLM on ``(W1, W2)`` is saturated for ``gbar = 0.375 + 0.25 W1``
and the outcome GLM is correct, so both return the law's values to Newton's tolerance.
"""

from __future__ import annotations

import warnings
from typing import Any, Literal

import numpy as np
import pandas as pd
import pytest
from scipy.special import expit, logit

import cleverly._support as support_module
from cleverly._support import MeasuredTarget
from cleverly.data import CausalData
from cleverly.estimators import TMLE
from tests.studies import _option_adjustment_laws as laws
from tests.unit.test_outcome_tail import BINARY, BOUNDED

#: Rows per ``(W1, W2, Z)`` cell are ``8 M``.
M = 8
#: The constructed error's coefficient on this law, a fixed number rather than ``k n^(-1/4)``.
DELTA = 0.7
#: ``E[Z | W1, W2]`` on this law.
CENTRE = 0.5
#: Nonzero floor of a witness, and the tolerance of an exact identity.
FLOOR = 1e-3
EXACT = 1e-10

Role = Literal["instrument", "confounder"]


def g_true(w1: Any, z: Any) -> np.ndarray:
    return np.asarray(0.25 + 0.25 * np.asarray(w1) + 0.25 * np.asarray(z), dtype=float)


def q_true(a: Any, x: Any) -> np.ndarray:
    return np.asarray(0.25 + 0.25 * np.asarray(a) + 0.25 * np.asarray(x), dtype=float)


def exact_frame(role: Role = "instrument") -> pd.DataFrame:
    """The exact law: ``Q_0`` reads ``W1`` when ``Z`` is an instrument and ``Z`` otherwise."""
    rows: list[tuple[float, ...]] = []
    for w1 in (0.0, 1.0):
        for w2 in (0.0, 1.0):
            for z in (0.0, 1.0):
                total = 8 * M
                treated = round(total * float(g_true(w1, z)))
                x = w1 if role == "instrument" else z
                for a, count in ((1.0, treated), (0.0, total - treated)):
                    events = round(count * float(q_true(a, x)))
                    rows += [(1.0, a, w1, w2, z)] * events + [(0.0, a, w1, w2, z)] * (
                        count - events
                    )
    return pd.DataFrame(rows, columns=["Y", "A", "W1", "W2", "Z"])


def points() -> laws.Points:
    cells = np.array([(w1, w2, z) for w1 in (0, 1) for w2 in (0, 1) for z in (0, 1)], float)
    return laws.Points(cells[:, 0], cells[:, 1], cells[:, 2], np.full(8, 1.0 / 8.0))


def truth(role: Role = "instrument") -> dict[str, float]:
    at = points()
    x = at.w1 if role == "instrument" else at.z
    one, zero = at.mean(q_true(1.0, x)), at.mean(q_true(0.0, x))
    return {"ey1": one, "ey0": zero, "ate": one - zero}


#: The adjustment set in an order where the declared subset ``(W1, W2)`` is not its prefix, so a
#: column selection that takes the first columns, not the named ones, misses the witness.
WITNESS_COVARIATES = ("Z", "W1", "W2")


def fit(
    frame: pd.DataFrame,
    *,
    delta: float = DELTA,
    treatment_covariates: list[str] | None = None,
    covariates: tuple[str, ...] = WITNESS_COVARIATES,
    fluctuation: Literal["logistic", "linear"] = "logistic",
) -> Any:
    """A fit with the study's learners: the constructed-error outcome GLM, the mechanism GLM."""
    estimator = TMLE(
        outcome_learner=laws.PerturbedLogistic(
            offset=delta,
            offset_column=1 + covariates.index("Z") if "Z" in covariates else 1,
            centre=CENTRE,
        ),
        treatment_learner=laws.PerturbedLogistic(),
        cross_fit=False,
        estimands=("ey1", "ey0", "ate"),
        simultaneous=False,
        g_bounds=laws.G_BOUNDS,
        max_iter=laws.MAX_ITER,
        tol=laws.TOL,
        random_state=0,
        fluctuation=fluctuation,
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return estimator.fit(
            frame,
            outcome="Y",
            treatment="A",
            covariates=list(covariates),
            treatment_covariates=treatment_covariates,
        ).single()


def error(result: Any, role: Role = "instrument", name: str = "ate") -> float:
    return float(result[name].psi) - truth(role)[name]


def limit(
    *, role: Role = "instrument", subset: bool = True, fluctuation: str = "logistic"
) -> laws.TargetedLimit:
    """:func:`~tests.studies._option_adjustment_laws.targeted_limit` on the exact law."""
    at = points()
    g = g_true(at.w1, at.z)
    g_fit = 0.375 + 0.25 * at.w1 if subset else g
    x = at.w1 if role == "instrument" else at.z
    return laws.targeted_limit(
        at,
        g_true=g,
        g_fit=g_fit,
        q0=lambda arm: q_true(arm, x),
        initial=lambda arm: np.asarray(expit(logit(q_true(arm, x)) + DELTA * (at.z - CENTRE))),
        fluctuation=fluctuation,
    )


def rows_formula(frame: pd.DataFrame, result: Any, *, targeted: bool) -> float:
    """``P_0[(1 - pi_a/gbar_a)(Q_a - Q_0a)]`` over the rows, arm 1 minus arm 0.

    ``targeted`` reads the fit's targeted regressions, else its initial ones.
    """
    w1, z = frame["W1"].to_numpy(), frame["Z"].to_numpy()
    g, gbar = g_true(w1, z), 0.375 + 0.25 * w1
    source = (result.fluctuations["mean"].targeted if targeted else result.nuisance.outcome).arms
    total = 0.0
    for arm, sign in ((1.0, 1.0), (0.0, -1.0)):
        pi, fitted = (g, gbar) if arm == 1.0 else (1.0 - g, 1.0 - gbar)
        q = np.asarray(source[arm], dtype=float)
        total += sign * float(np.mean((1.0 - pi / fitted) * (q - q_true(arm, w1))))
    return total


def check_logistic_witness() -> None:
    frame = exact_frame()
    result = fit(frame, treatment_covariates=list(laws.SUBSET))
    expected = limit().ate_remainder
    assert abs(error(result) - expected) < EXACT
    assert abs(error(result) - rows_formula(frame, result, targeted=True)) < EXACT
    assert abs(error(result)) > FLOOR


def check_linear_witness() -> None:
    frame = exact_frame()
    result = fit(frame, treatment_covariates=list(laws.SUBSET), fluctuation="linear")
    assert abs(error(result) - limit(fluctuation="linear").ate_remainder) < EXACT
    assert abs(error(result) - rows_formula(frame, result, targeted=False)) < EXACT
    assert abs(error(result)) > FLOOR


class TestTheExactLaw:
    def test_the_empirical_law_is_the_law(self) -> None:
        frame = exact_frame()
        assert len(frame) == 64 * M
        cells = frame.groupby(["W1", "Z"])["A"].mean()
        for (w1, z), value in cells.items():
            assert value == pytest.approx(float(g_true(w1, z)), abs=1e-15)
        assert frame.groupby(["A", "W1"])["Y"].mean().to_numpy() == pytest.approx(
            [0.25, 0.5, 0.5, 0.75], abs=1e-15
        )

    def test_the_study_glms_return_the_law_s_values(self) -> None:
        frame = exact_frame()
        outcome = laws.PerturbedLogistic().fit(frame[["A", "W1", "W2", "Z"]], frame["Y"])
        assert outcome.beta_ == pytest.approx([-np.log(3), np.log(3), np.log(3), 0, 0], abs=1e-9)
        mechanism = laws.PerturbedLogistic().fit(frame[list(laws.SUBSET)], frame["A"])
        fitted = mechanism.predict_proba(frame[list(laws.SUBSET)])[:, 1]
        assert fitted == pytest.approx(0.375 + 0.25 * frame["W1"].to_numpy(), abs=1e-12)

    def test_the_constructed_error_reaches_the_prediction(self) -> None:
        frame = exact_frame()
        design = frame[["A", "W1", "W2", "Z"]]
        plain = laws.PerturbedLogistic().fit(design, frame["Y"])
        perturbed = laws.PerturbedLogistic(offset=DELTA, centre=CENTRE).fit(design, frame["Y"])
        moved = perturbed.decision_function(design) - plain.decision_function(design)
        assert moved == pytest.approx(DELTA * (frame["Z"].to_numpy() - CENTRE), abs=1e-12)
        assert perturbed.get_params()["offset"] == DELTA


class TestTheRemainderWitness:
    def test_logistic_fluctuation_reproduces_the_targeted_remainder(self) -> None:
        check_logistic_witness()

    def test_linear_fluctuation_reproduces_the_initial_remainder(self) -> None:
        check_linear_witness()

    def test_each_arm_matches_the_limit(self) -> None:
        frame = exact_frame()
        result = fit(frame, treatment_covariates=list(laws.SUBSET))
        expected = limit()
        assert abs(error(result, name="ey1") - expected.remainder[1.0]) < EXACT
        assert abs(error(result, name="ey0") - expected.remainder[0.0]) < EXACT

    def test_the_initial_formula_holds_only_for_the_linear_fluctuation(self) -> None:
        """Under the logistic update the error differs from the initial-``Q`` formula."""
        frame = exact_frame()
        result = fit(frame, treatment_covariates=list(laws.SUBSET))
        assert abs(error(result) - rows_formula(frame, result, targeted=False)) > 1e-4

    def test_mutation_fitting_the_mechanism_on_the_full_set_fails_the_witness(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        check_logistic_witness()
        check_linear_witness()
        monkeypatch.setattr(
            CausalData, "mechanism_covariates", property(lambda self: self.covariates)
        )
        # The mechanism GLM now returns g_0, the term vanishes, and the nonzero floor fails.
        with pytest.raises(AssertionError):
            check_logistic_witness()
        with pytest.raises(AssertionError):
            check_linear_witness()

    def test_without_the_declaration_the_term_vanishes(self) -> None:
        frame = exact_frame()
        result = fit(frame, treatment_covariates=None)
        assert abs(error(result)) < EXACT
        assert abs(limit(subset=False).ate_remainder) < EXACT


class TestDroppedConfounderAgainstDroppedInstrument:
    def test_an_instrument_left_out_of_adjustment_does_no_harm(self) -> None:
        result = fit(exact_frame("instrument"), delta=0.0, covariates=("W1", "W2"))
        assert abs(error(result, "instrument")) < EXACT

    def test_a_confounder_left_out_of_adjustment_biases_the_fit(self) -> None:
        result = fit(exact_frame("confounder"), delta=0.0, covariates=("W1", "W2"))
        assert abs(error(result, "confounder")) > FLOOR

    def test_a_confounder_left_out_of_the_mechanism_alone_needs_a_correct_outcome_fit(
        self,
    ) -> None:
        frame = exact_frame("confounder")
        correct = fit(frame, delta=0.0, treatment_covariates=list(laws.SUBSET))
        assert abs(error(correct, "confounder")) < EXACT
        perturbed = fit(frame, treatment_covariates=list(laws.SUBSET))
        expected = limit(role="confounder").ate_remainder
        assert abs(error(perturbed, "confounder") - expected) < EXACT
        assert abs(expected) > FLOOR


@pytest.mark.usefixtures("without_sparse_arm_label")
class TestTheStudyFits:
    def test_the_declared_fits_hand_the_mechanism_the_subset(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        widths: list[int] = []
        original = laws.PerturbedLogistic.fit

        def spy(self: Any, design: Any, target: Any, sample_weight: Any = None) -> Any:
            widths.append(np.asarray(design).shape[1])
            return original(self, design, target, sample_weight)

        monkeypatch.setattr(laws.PerturbedLogistic, "fit", spy)
        frame = laws.draw("LDB", 400, 0)
        laws.fit(frame, "ldb_slow")
        assert sorted(widths) == [2, 4]
        widths.clear()
        laws.fit(frame, "ldb_slow_full")
        assert sorted(widths) == [3, 4]

    def test_the_constructed_error_shrinks_like_n_to_the_minus_quarter(self) -> None:
        learner = laws.outcome_learner(laws.SETTINGS["ldb_slow"], 16_000)
        assert learner.offset == pytest.approx(laws.SLOW_OFFSET / 16_000**0.25, rel=1e-15)
        assert laws.outcome_learner(laws.SETTINGS["ldb_parametric"], 16_000).offset == 0.0

    def test_the_same_fit_without_the_declaration_reads_t01(self) -> None:
        frame = laws.draw("LDA", 400, 0)
        free = (
            laws.estimator(laws.SETTINGS["lda_in_sample"], 400)
            .fit(frame, outcome="Y", treatment="A", covariates=list(laws.COVARIATES))
            .single()["ate"]
            .support
        )
        assert (free.label, free.row) == ("supported", "T01.binary")

    def test_without_t54_a_declared_fit_matches_no_row(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        rows = support_module.registered_rows()
        monkeypatch.setattr(
            support_module,
            "registered_rows",
            lambda: tuple(row for row in rows if not row.id.startswith("T54")),
        )
        declared = laws.fit(laws.draw("LDA", 400, 0), "lda_in_sample")["ate"].support
        assert (declared.label, declared.row) == ("experimental", None)
        assert "treatment_adjustment" in declared.reason


#: The sentence of the stacked row for an estimate it did not measure, without the row id.
ATE_ONLY = 'measured only the difference between arms "1" and "0", not this estimate.'
MODES = ("in_sample", "stacked")


def _regular_fit(mode: str, names: tuple[str, ...], **options: Any) -> Any:
    return laws.fit(
        laws.draw("LDA", 2000, 712),
        f"lda_{mode}",
        estimands=names,
        random_state=712,
        n_jobs=1,
        **options,
    )


def _check_interval(estimate: Any) -> None:
    assert estimate.inference == "influence_curve"
    assert 0 < estimate.std_error < np.inf
    lower, upper = estimate.ci
    assert -np.inf < lower < estimate.psi < upper < np.inf


def _check_report(result: Any, names: tuple[str, ...]) -> None:
    assert set(result.estimates) == set(names)
    table = result.to_frame().set_index("estimand")
    for name, estimate in result.estimates.items():
        _check_interval(estimate)
        assert table.loc[name, "support"] == estimate.support.label
        assert table.loc[name, "support_reason"] == estimate.support.reason
    summary = result.summary().table("estimates")
    if "experimental" in table.support.values:
        assert [cell.value for cell in summary.column("support")] == list(table.support)
    else:
        assert "support" not in summary.columns


def _check_unmatched(support: Any, condition: str = BINARY) -> None:
    assert (support.label, support.row, support.evidence) == ("experimental", None, ())
    assert support.reason.startswith("No registered study covers this configuration. Nearest row:")
    assert support.reason.count(condition) == 1
    assert ATE_ONLY not in support.reason


class TestIntervalEvidence:
    @pytest.mark.parametrize("mode", MODES)
    @pytest.mark.parametrize(
        "names",
        [
            ("rr",),
            ("or",),
            ("ate", "rr"),
            ("ate", "or"),
            ("rr", "or"),
            ("ate", "rr", "or"),
            ("att",),
            ("atc",),
        ],
    )
    def test_outside_measured_families(self, mode: str, names: tuple[str, ...]) -> None:
        result = _regular_fit(mode, names)
        _check_report(result, names)
        retargeted, _ = result.estimator.retarget(result.data, result.nuisance, estimands=names)
        for name in names:
            support = result[name].support
            _check_unmatched(support)
            assert result.repeats[0].estimates[name].support == retargeted[name].support == support

    @pytest.mark.parametrize("mode", MODES)
    @pytest.mark.parametrize("names", [("ate",), ("ey1",), ("ey0",), ("ey1", "ey0", "ate")])
    def test_ate_and_means(self, mode: str, names: tuple[str, ...]) -> None:
        result = _regular_fit(mode, names)
        _check_report(result, names)
        row = next(r for r in support_module.registered_rows() if r.id == f"T54.{mode}")
        retargeted, _ = result.estimator.retarget(result.data, result.nuisance, estimands=names)
        for name in names:
            support = result[name].support
            restricted = mode == "stacked" and name != "ate"
            assert support.row == row.id
            assert support.label == ("experimental" if restricted else "supported")
            assert support.evidence == (() if restricted else ("option-treatment-adjustment",))
            assert support.reason.count(BINARY) == 1
            assert support.reason.count(ATE_ONLY) == int(restricted)
            assert support.limits == row.limits
            assert any("instrument_slow_outcome" in limit for limit in support.limits)
            assert result.repeats[0].estimates[name].support == retargeted[name].support == support

    @pytest.mark.parametrize("options", [{"repeats": 2}, {"cv_evaluation": True}])
    def test_other_splitting_keys(self, options: dict[str, Any]) -> None:
        result = _regular_fit("stacked", laws.ESTIMANDS, **options)
        _check_report(result, laws.ESTIMANDS)
        reports = [result.estimates, *(r.estimates for r in result._repeats)]
        if "cv_evaluation" in options:
            cv = result.extra["cv_tmle"]
            reports.extend([cv.pooled, cv.fold_evaluated])
        for report in reports:
            for name in laws.ESTIMANDS:
                _check_unmatched(report[name].support)

    @pytest.mark.parametrize("mode", MODES)
    def test_continuous_outcome(self, mode: str) -> None:
        frame = laws.draw("LDA", 2000, 712)
        frame["Y"] = (frame["Y"] + np.random.default_rng(712).uniform(size=len(frame))) / 2
        result = laws.fit(frame, f"lda_{mode}", outcome_learner=None, q_bounds=(0.0, 1.0), n_jobs=1)
        for estimate in result.estimates.values():
            _check_unmatched(estimate.support, BOUNDED)

    @pytest.mark.parametrize(
        ("mode", "row"), [("in_sample", "T01.binary"), ("stacked", "T02.binary")]
    )
    def test_unrestricted_ratios(self, mode: str, row: str) -> None:
        frame = laws.draw("LDA", 2000, 712)
        names = ("ate", "rr", "or")
        result = (
            laws.estimator(laws.SETTINGS[f"lda_{mode}"], len(frame), estimands=names, n_jobs=1)
            .fit(frame, outcome="Y", treatment="A", covariates=list(laws.COVARIATES))
            .single()
        )
        _check_report(result, names)
        for name in names:
            support = result[name].support
            assert (support.label, support.row) == ("supported", row)

    @pytest.mark.parametrize("mode", MODES)
    def test_derived_intervals(self, mode: str) -> None:
        names = ("ey1", "ey0")
        result = _regular_fit(mode, names)
        one, zero = (result[name].psi for name in names)
        assert 0 < zero < one < 1
        odds = one * (1 - zero) / (zero * (1 - one))
        parents = tuple(result[name].support for name in names)
        stacked = mode == "stacked"
        assert all(p.label == ("experimental" if stacked else "supported") for p in parents)
        for estimate, expected in (
            (result.ratio(*names, kind="rr"), one / zero),
            (result.ratio(*names, kind="or"), odds),
            (result.contrast(lambda p: p[0] - p[1], names), one - zero),
            (result.contrast(lambda p: p[0] / p[1], names), one / zero),
            (result.contrast(lambda p: p[0] * (1 - p[1]) / (p[1] * (1 - p[0])), names), odds),
        ):
            assert estimate.psi == pytest.approx(expected)
            _check_interval(estimate)
            assert tuple(result[name].support for name in names) == parents
            support = estimate.support
            assert (support.label, support.evidence) == ("experimental", ())
            assert support.reason.count(BINARY) == 1
            reason = f"Row T54.{mode} licenses no derived estimate for this estimate."
            assert support.reason.count(reason) == 1
            assert support.reason.count(ATE_ONLY) == int(stacked)

    def test_registered_cells(self) -> None:
        rows = {r.id: r for r in support_module.registered_rows() if r.id.startswith("T54.")}
        assert set(rows) == {"T54.in_sample", "T54.stacked"}
        for mode in MODES:
            row = rows[f"T54.{mode}"]
            assert row.key.family == {"P1"}
            assert row.key.outcome == ("binomial",)
            assert row.key.splitting == (mode,)
            assert dict(row.key.options)["treatment_adjustment"] is True
            assert row.kinds == {"point", "wald"}
            ate = MeasuredTarget("difference", ("1", "0"), None)
            assert row.targets == ((ate,) if mode == "stacked" else None)
            cells = [f"interval_calibration/{mode}__correctly_specified"]
            if mode == "in_sample":
                cells.extend(["double_robustness/treatment_correct", "ey1", "ey0"])
            assert sorted(row.cells) == sorted(cells)
