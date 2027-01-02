"""Exact-law witnesses of ``option-outcome-by-arm`` (X76 part (b), Fix-8 plan section 4).

``outcome_by_arm=True`` fits one outcome regression per arm on the arm's rows and the
covariates alone.  On an exact finite law with an arm-by-covariate interaction, a per-arm
logistic GLM is correct and a pooled main-terms GLM is not.  With an intercept-only mechanism
only the outcome regression can remove the confounding, so

* the per-arm fit returns the truth to ``1e-10``;
* the pooled fit misses it by more than ``1e-3``, by exactly the amount that
  :func:`tests.studies._option_by_arm_law.targeted_limit` predicts at the pooled GLM's limit;
* with the correct mechanism both fits return the truth, which is double robustness, and the
  reason the witness needs the wrong mechanism.

The mutation controls ignore the option inside the nuisance fit, and read each row's prediction
from the other arm's model.  Each makes the per-arm witness fail.

The exact law draws ``W1`` and ``W2`` as independent Bernoulli(1/2) variables, with
``logit g_0 = log 3 W1``, ``logit Q_0(1, W) = log 3 (W1 + W2 - 1)`` and
``logit Q_0(0, W) = log 3 (W2 - W1)``: every probability is a quarter, a half or three
quarters, and each ``(W1, W2)`` cell holds ``16 M`` rows, so ``P_n`` equals ``P_0``.  The
mechanism is not symmetric in ``W1`` and ``W2``: on the symmetric law ``logit g_0 = log 3 (W1 -
W2)`` the pooled fit's two arm errors cancel, and the witness would read zero.

The support tests read the rows: each setting lands on its ``T53`` row, only measured targets
can read supported, the same fit without the option lands on ``T01``, and without ``T53`` in the table
the per-arm fit matches no row.  On the effect-modification axis the reversal holds, so the
measured projection fit is the per-arm one (``T49``) and a pooled projection matches no row.
No preflight condition remains for the option; the key decides.
"""

from __future__ import annotations

import importlib
import warnings
from typing import Any

import numpy as np
import pandas as pd
import pytest
from scipy.special import expit

from cleverly._support import MeasuredTarget
from cleverly.estimators import TMLE
from tests.studies import _option_by_arm_law as law
from tests.unit.test_outcome_tail import BINARY, BOUNDED, UNBOUNDED

nuisance_module = importlib.import_module("cleverly.estimators._nuisance")
tmle_module = importlib.import_module("cleverly.estimators.tmle")
support_module = importlib.import_module("cleverly._support")

#: Rows per ``(W1, W2)`` cell are ``16 M``.
M = 2
FLOOR = 1e-3
EXACT = 1e-10
LOG3 = float(np.log(3.0))


def g_true(w1: Any, w2: Any) -> np.ndarray:
    """``P(A = 1 | W)``: it reads ``W1`` alone, and ``w2`` only sets the shape."""
    return np.asarray(
        expit(LOG3 * np.asarray(w1, dtype=float)) * np.ones_like(np.asarray(w2, dtype=float))
    )


def q_true(a: float, w1: Any, w2: Any) -> np.ndarray:
    w1, w2 = np.asarray(w1, dtype=float), np.asarray(w2, dtype=float)
    eta = LOG3 * (w1 + w2 - 1.0) if a == 1.0 else LOG3 * (w2 - w1)
    return np.asarray(expit(eta), dtype=float)


def exact_frame() -> pd.DataFrame:
    """The exact law, ``16 M`` rows per covariate cell."""
    rows: list[tuple[float, ...]] = []
    for w1 in (0.0, 1.0):
        for w2 in (0.0, 1.0):
            total = 16 * M
            treated = round(total * float(g_true(w1, w2)))
            for a, count in ((1.0, treated), (0.0, total - treated)):
                events = round(count * float(q_true(a, w1, w2)))
                rows += [(1.0, a, w1, w2)] * events + [(0.0, a, w1, w2)] * (count - events)
    return pd.DataFrame(rows, columns=["Y", "A", "W1", "W2"])


def points() -> law.Points:
    cells = np.array([(w1, w2) for w1 in (0, 1) for w2 in (0, 1)], float)
    return law.Points(cells[:, 0], cells[:, 1], np.full(4, 0.25))


def truth() -> dict[str, float]:
    at = points()
    one, zero = at.mean(q_true(1.0, at.w1, at.w2)), at.mean(q_true(0.0, at.w1, at.w2))
    return {"ey1": one, "ey0": zero, "ate": one - zero}


def fit(frame: pd.DataFrame, *, by_arm: bool, mechanism: str = "intercept") -> Any:
    """A fit with the study's own Newton logistic learners."""
    estimator = TMLE(
        outcome_learner=law.Logistic(),
        treatment_learner=law.Logistic(columns=() if mechanism == "intercept" else None),
        outcome_by_arm=by_arm,
        cross_fit=False,
        estimands=("ey1", "ey0", "ate"),
        simultaneous=False,
        g_bounds=law.G_BOUNDS,
        max_iter=law.MAX_ITER,
        tol=law.TOL,
        random_state=0,
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return estimator.fit(frame, outcome="Y", treatment="A", covariates=["W1", "W2"]).single()


def error(result: Any, name: str = "ate") -> float:
    return float(result[name].psi) - truth()[name]


def pooled_limit() -> law.TargetedLimit:
    """The targeting limit of the pooled main-terms GLM with the intercept-only mechanism."""
    at = points()
    g = g_true(at.w1, at.w2)
    design = np.vstack([np.column_stack([np.full(4, a), at.w1, at.w2]) for a in (1.0, 0.0)])
    target = np.concatenate([q_true(1.0, at.w1, at.w2), q_true(0.0, at.w1, at.w2)])
    weight = np.concatenate([at.weight * g, at.weight * (1.0 - g)])
    beta = law.newton_logistic(design, target, weight)

    def initial(a: float) -> np.ndarray:
        return np.asarray(expit(beta[0] + beta[1] * a + beta[2] * at.w1 + beta[3] * at.w2))

    return law.targeted_limit(
        at,
        g_true=g,
        g_fit=np.full(4, at.mean(g)),
        q0=lambda a: q_true(a, at.w1, at.w2),
        initial=initial,
    )


def check_by_arm_witness() -> None:
    result = fit(exact_frame(), by_arm=True)
    for name in ("ey1", "ey0", "ate"):
        assert abs(error(result, name)) < EXACT


class TestTheExactLaw:
    def test_the_empirical_law_is_the_law(self) -> None:
        frame = exact_frame()
        assert len(frame) == 64 * M
        for (w1, w2), value in frame.groupby(["W1", "W2"])["A"].mean().items():
            assert value == pytest.approx(float(g_true(w1, w2)), abs=1e-15)
        for (a, w1, w2), value in frame.groupby(["A", "W1", "W2"])["Y"].mean().items():
            assert value == pytest.approx(float(q_true(a, w1, w2)), abs=1e-15)

    def test_the_per_arm_glm_is_correct_and_the_pooled_glm_is_not(self) -> None:
        frame = exact_frame()
        for a, expected in ((1.0, [-LOG3, LOG3, LOG3]), (0.0, [0.0, -LOG3, LOG3])):
            rows = frame["A"] == a
            model = law.Logistic().fit(frame.loc[rows, ["W1", "W2"]], frame.loc[rows, "Y"])
            assert model.beta_ == pytest.approx(expected, abs=1e-9)
        pooled = law.Logistic().fit(frame[["A", "W1", "W2"]], frame["Y"])
        fitted = pooled.predict_proba(frame[["A", "W1", "W2"]])[:, 1]
        exact = np.where(
            frame["A"] == 1.0,
            q_true(1.0, frame["W1"], frame["W2"]),
            q_true(0.0, frame["W1"], frame["W2"]),
        )
        assert np.max(np.abs(fitted - exact)) > 0.05

    def test_the_intercept_mechanism_is_wrong(self) -> None:
        at = points()
        g = g_true(at.w1, at.w2)
        assert np.max(np.abs(g - at.mean(g))) == pytest.approx(0.125)


class TestTheOutcomeWitness:
    def test_the_per_arm_fit_returns_the_truth_under_a_wrong_mechanism(self) -> None:
        check_by_arm_witness()

    def test_the_pooled_fit_misses_by_the_predicted_remainder(self) -> None:
        result = fit(exact_frame(), by_arm=False)
        expected = pooled_limit()
        reference = truth()
        assert abs(error(result) - (expected.ate - reference["ate"])) < EXACT
        assert abs(error(result, "ey1") - (expected.means[1.0] - reference["ey1"])) < EXACT
        assert abs(error(result, "ey0") - (expected.means[0.0] - reference["ey0"])) < EXACT
        assert abs(error(result)) > FLOOR

    def test_the_correct_mechanism_rescues_the_pooled_fit(self) -> None:
        frame = exact_frame()
        for by_arm in (True, False):
            assert abs(error(fit(frame, by_arm=by_arm, mechanism="glm"))) < EXACT

    def test_the_per_arm_regressions_are_the_targeting_start(self) -> None:
        frame = exact_frame()
        result = fit(frame, by_arm=True)
        for a in (1.0, 0.0):
            initial = np.asarray(result.nuisance.outcome.arms[a], dtype=float)
            assert initial == pytest.approx(q_true(a, frame["W1"], frame["W2"]), abs=1e-12)

    def test_mutation_ignoring_the_option_fails_the_witness(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        original = tmle_module.fit_nuisances

        def pooled(*args: Any, **kwargs: Any) -> Any:
            return original(*args, **{**kwargs, "outcome_by_arm": False})

        monkeypatch.setattr(tmle_module, "fit_nuisances", pooled)
        with pytest.raises(AssertionError):
            check_by_arm_witness()

    def test_mutation_reading_the_other_arm_s_model_fails_the_witness(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        original = nuisance_module._gather_by_arm

        def swapped(data: Any, arm: Any, table: Any) -> Any:
            return original(data, 1.0 - np.asarray(arm, dtype=float), table)

        monkeypatch.setattr(nuisance_module, "_gather_by_arm", swapped)
        with pytest.raises(AssertionError):
            check_by_arm_witness()


class TestTheStudyFits:
    def test_each_arm_learner_reads_the_arm_s_rows_and_the_covariates(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        calls: list[tuple[int, int, float]] = []
        original = law.Logistic.fit

        def spy(self: Any, design: Any, target: Any, sample_weight: Any = None) -> Any:
            values = np.asarray(design)
            calls.append((values.shape[0], values.shape[1], float(np.mean(target))))
            return original(self, design, target, sample_weight)

        monkeypatch.setattr(law.Logistic, "fit", spy)
        frame = law.draw("LB", 400, 0)
        law.fit(frame, "binary_in_sample")
        treated = int(frame["A"].sum())
        outcome_calls = sorted(c for c in calls if c[1] == 2 and c[0] < len(frame))
        assert outcome_calls == sorted(
            [
                (treated, 2, float(frame.loc[frame["A"] == 1, "Y"].mean())),
                (len(frame) - treated, 2, float(frame.loc[frame["A"] == 0, "Y"].mean())),
            ]
        )
        calls.clear()
        law.fit(frame, "pooled_binary_in_sample")
        assert sorted(c[:2] for c in calls) == [(len(frame), 2), (len(frame), 3)]

    def test_the_bounded_cell_declares_its_support(self) -> None:
        frame = law.draw("LB-b", 400, 0)
        assert frame["Y"].between(0.0, 1.0, inclusive="neither").all()
        assert law.estimator(law.SETTINGS["bounded_stacked"]).q_bounds == law.Q_BOUNDS
        assert law.estimator(law.SETTINGS["continuous_in_sample"]).q_bounds is None


def _without_rows(monkeypatch: pytest.MonkeyPatch, prefix: str) -> None:
    """Drop every registered row whose id starts with ``prefix`` from the support table."""
    rows = support_module.registered_rows()
    monkeypatch.setattr(
        support_module,
        "registered_rows",
        lambda: tuple(row for row in rows if not row.id.startswith(prefix)),
    )


#: The sentence of a stacked row for an estimate it did not measure, without the row id.
ATE_ONLY = 'measured only the difference between arms "1" and "0", not this estimate.'
BINARY_SETTINGS = ("binary_in_sample", "binary_stacked")
# Setting, row, outcome qualification and estimates with interval support.
STUDY_SUPPORT = (
    ("binary_in_sample", "T53.in_sample.binary", BINARY, {"ate", "ey1", "ey0"}),
    ("continuous_in_sample", "T53.in_sample.continuous", UNBOUNDED, set()),
    ("binary_stacked", "T53.stacked.binary", BINARY, {"ate"}),
    ("bounded_stacked", "T53.stacked.bounded", BOUNDED, {"ate"}),
)


def _regular_fit(setting: str, names: tuple[str, ...], **kwargs: Any) -> Any:
    frame = law.draw(law.SETTINGS[setting].law, 2000, 712)
    return law.fit(frame, setting, estimands=names, random_state=712, n_jobs=1, **kwargs)


def _check_report(result: Any, names: tuple[str, ...]) -> None:
    assert set(result.estimates) == set(names)
    table = result.to_frame().set_index("estimand")
    for name, estimate in result.estimates.items():
        assert estimate.inference == "influence_curve"
        assert 0 < estimate.std_error < np.inf
        lower, upper = estimate.ci
        assert -np.inf < lower < estimate.psi < upper < np.inf
        assert table.loc[name, "support"] == estimate.support.label
        assert table.loc[name, "support_reason"] == estimate.support.reason
    summary = result.summary().table("estimates")
    if "experimental" in table.support.values:
        assert [cell.value for cell in summary.column("support")] == list(table.support)
    else:
        assert "support" not in summary.columns


class TestIntervalEvidence:
    @pytest.mark.parametrize("setting", BINARY_SETTINGS)
    @pytest.mark.parametrize(
        "names",
        [
            ("ate",),
            ("rr",),
            ("or",),
            ("att",),
            ("atc",),
            ("ate", "rr"),
            ("ate", "or"),
            ("ate", "rr", "or"),
        ],
    )
    def test_direct_requests(self, setting: str, names: tuple[str, ...]) -> None:
        result = _regular_fit(setting, names)
        _check_report(result, names)
        for estimate in result.estimates.values():
            support = estimate.support
            assert support.reason.count(BINARY) == 1
            if names == ("ate",):
                mode = "stacked" if setting == "binary_stacked" else "in_sample"
                assert (support.label, support.row) == ("supported", f"T53.{mode}.binary")
                assert support.evidence == ("option-outcome-by-arm",)
            else:
                assert (support.label, support.row, support.evidence) == ("experimental", None, ())
                assert support.reason.startswith(
                    "No registered study covers this configuration. Nearest row:"
                )

    @pytest.mark.parametrize(("setting", "row", "condition", "supported"), STUDY_SUPPORT)
    @pytest.mark.parametrize("names", [("ey1",), ("ey0",), ("ey1", "ey0", "ate")])
    def test_means_and_retarget(
        self, setting: str, row: str, condition: str, supported: set[str], names: tuple[str, ...]
    ) -> None:
        result = _regular_fit(setting, names)
        _check_report(result, names)
        retargeted, _ = result.estimator.retarget(result.data, result.nuisance, estimands=names)
        for name in names:
            support = result[name].support
            assert support.row == row
            assert support.label == ("supported" if name in supported else "experimental")
            assert support.reason.count(condition) == 1
            restricted = "stacked" in row and name != "ate"
            assert support.reason.count(ATE_ONLY) == int(restricted)
            assert support.evidence == (("option-outcome-by-arm",) if name in supported else ())
            assert result.repeats[0].estimates[name].support == support
            assert retargeted[name].support == support

    @pytest.mark.parametrize("options", [{"repeats": 2}, {"cv_evaluation": True}])
    def test_other_splitting_keys(self, options: dict[str, Any]) -> None:
        result = _regular_fit("binary_stacked", law.ESTIMANDS, **options)
        reports = [result.estimates, *(r.estimates for r in result._repeats)]
        if "cv_evaluation" in options:
            cv = result.extra["cv_tmle"]
            reports.extend([cv.pooled, cv.fold_evaluated])
        for report in reports:
            for name in law.ESTIMANDS:
                support = report[name].support
                assert (support.label, support.row) == ("experimental", None)
                assert support.reason.count(BINARY) == 1
                assert ATE_ONLY not in support.reason

    @pytest.mark.parametrize("setting", (*BINARY_SETTINGS, "pooled_binary_in_sample"))
    def test_derived_intervals(self, setting: str) -> None:
        names = ("ey1", "ey0")
        result = _regular_fit(setting, names)
        one, zero = (result[name].psi for name in names)
        assert 0 < zero < one < 1
        parents = tuple(result[name].support for name in names)
        stacked = setting == "binary_stacked"
        assert all(p.label == ("experimental" if stacked else "supported") for p in parents)
        for operation, compute, expected in (
            ("rr", lambda: result.ratio(*names, kind="rr"), one / zero),
            ("or", lambda: result.ratio(*names, kind="or"), one * (1 - zero) / (zero * (1 - one))),
            ("callback", lambda: result.contrast(lambda p: p[0] - p[1], names), one - zero),
            ("callback", lambda: result.contrast(lambda p: p[0] / p[1], names), one / zero),
        ):
            estimate = compute()
            assert estimate.psi == pytest.approx(expected)
            assert 0 < estimate.std_error < np.inf
            assert tuple(result[name].support for name in names) == parents
            support = estimate.support
            assert support.reason.count(BINARY) == 1
            if operation == "callback":
                assert (support.label, support.row, support.evidence) == ("experimental", None, ())
                assert "A custom function cannot establish a match" in support.reason
                assert "No registered study checks this point contrast" in support.reason
            if setting == "pooled_binary_in_sample":
                if operation != "callback":
                    assert (support.label, support.row) == ("supported", "T01.binary")
                    assert support.evidence == ("canonical-tmle",)
                    assert support.limits == parents[0].limits
                else:
                    assert "T01.binary" in support.reason
                    assert "licenses no derived estimate" not in support.reason
            else:
                assert (support.label, support.evidence) == ("experimental", ())
                assert support.reason.count("licenses no derived estimate") == 1
                assert support.reason.count(ATE_ONLY) == int(stacked)

    def test_registered_cells(self) -> None:
        rows = {r.id: r for r in support_module.registered_rows() if r.id.startswith("T53.")}
        assert set(rows) == {entry[1] for entry in STUDY_SUPPORT}
        for key, row in rows.items():
            _, mode, outcome = key.split(".")
            assert row.key.family == {"P1"}
            assert row.key.splitting == (mode,)
            assert dict(row.key.options)["outcome_by_arm"] is True
            assert row.kinds == {"point", "wald"}
            ate = MeasuredTarget("difference", ("1", "0"), None)
            assert row.targets == ((ate,) if mode == "stacked" else None)
            cells = [f"interval_calibration/{mode}_{outcome}__correctly_specified"]
            if key == "T53.in_sample.binary":
                cells.extend(["double_robustness/treatment_correct", "ey1", "ey0"])
            assert sorted(row.cells) == sorted(cells)

    def test_missing_name_and_sparse_restamp(self) -> None:
        from cleverly._inference_status import SPARSE_ARM_STATUS, STATUS_RECORDS
        from cleverly.estimators._arm_leverage import _sparse_support

        row = next(r for r in support_module.registered_rows() if r.id == "T53.stacked.binary")
        result = _regular_fit("binary_stacked", law.ESTIMANDS)
        classification = support_module.Classification(
            row.key, row=row, arms=support_module.arm_targets(result.data, 0.0)
        )
        missing = support_module.support_for(classification, "influence_curve")
        assert missing.label == "experimental" and ATE_ONLY in missing.reason
        # A withheld interval leaves the point estimate, and an error common to both arms, which
        # cancels in the difference the study checked, is a fault of a mean's point estimate.
        for name in law.ESTIMANDS:
            point = support_module.support_for(
                classification, "influence_curve", kind="point", estimand=name
            )
            assert point.label == ("supported" if name == "ate" else "experimental")
            assert (ATE_ONLY in point.reason) == (name != "ate")
        record = STATUS_RECORDS[SPARSE_ARM_STATUS]
        assert record.shown_reason is not None
        for name in law.ESTIMANDS:
            sparse = _sparse_support(
                result[name], SPARSE_ARM_STATUS, classification, "Sparse note."
            )
            assert (sparse.label, sparse.row, sparse.limits) == ("experimental", row.id, row.limits)
            assert sparse.reason.count(ATE_ONLY) == int(name != "ate")
            for text in (record.shown_reason, BINARY, "Sparse note."):
                assert sparse.reason.count(text) == 1
            assert sparse.evidence == (record.reopened_by,)


@pytest.mark.usefixtures("without_sparse_arm_label")
class TestTheSupportRow:
    @pytest.mark.parametrize(("setting", "row", "condition", "supported"), STUDY_SUPPORT)
    def test_a_per_arm_fit_reads_its_t53_row(
        self, setting: str, row: str, condition: str, supported: set[str]
    ) -> None:
        frame = law.draw(law.SETTINGS[setting].law, 400, 0)
        estimates = law.fit(frame, setting).estimates
        assert set(estimates) == {"ate", "ey1", "ey0"}
        for name, estimate in estimates.items():
            expected = "supported" if name in supported else "experimental"
            assert (estimate.support.label, estimate.support.row) == (expected, row)
            assert estimate.support.reason.count(condition) == 1
            assert estimate.support.limits == next(
                r.limits for r in support_module.registered_rows() if r.id == row
            )
            assert any("option-outcome-by-arm" in limit for limit in estimate.support.limits)

    def test_the_same_fit_without_the_option_reads_t01(self) -> None:
        frame = law.draw("LB", 400, 0)
        support = law.fit(frame, "pooled_binary_in_sample")["ate"].support
        assert (support.label, support.row) == ("supported", "T01.binary")

    def test_without_t53_a_per_arm_fit_matches_no_row(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """The key, not a fit condition, routes the fit: without ``T53`` it is experimental."""
        _without_rows(monkeypatch, "T53")
        support = law.fit(law.draw("LB", 400, 0), "binary_in_sample")["ate"].support
        assert (support.label, support.row) == ("experimental", None)
        assert "outcome_by_arm=True" in support.reason
        assert BINARY in support.reason
        continuous = law.fit(
            law.draw(law.SETTINGS["continuous_in_sample"].law, 400, 0), "continuous_in_sample"
        )["ate"].support
        assert (continuous.label, continuous.row) == ("experimental", None)
        assert "outcome_by_arm=True" in continuous.reason
        assert continuous.reason.startswith("No registered study covers this configuration.")
        assert continuous.reason.count(UNBOUNDED) == 1

    def test_the_effect_modification_axis_measures_the_per_arm_fit(self) -> None:
        """The reversal: ``T49`` is the per-arm projection, and a pooled one has its own row.

        The key holds the option, so the pooled fit matches only ``T49.pooled``, which the
        ``projection-evidence`` study measured, and never the per-arm ``T49``.
        """
        from cleverly import CausalStudy
        from tests.studies import conditional_projection as projection

        group = projection.GROUP_BY_LABEL["obs_4k"]
        frame = projection.draw_from_seed("obs_4k", 800, 0)[0]
        effect = CausalStudy(frame, design=projection.design(group)).identify(
            projection.estimand(group)
        )
        settings = {**projection.learners(group), "random_state": 0}
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            by_arm = effect.estimate(**settings)
            pooled = effect.estimate(**{**settings, "outcome_by_arm": False})
        assert settings["outcome_by_arm"] is True
        assert {e.support.row for e in by_arm.estimates.values()} == {"T49"}
        for estimate in pooled.estimates.values():
            assert (estimate.support.label, estimate.support.row) == ("supported", "T49.pooled")
            assert "projection-evidence" in estimate.support.evidence
        # Witness: in sample the pooled fit matches neither row.
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            in_sample = effect.estimate(**{**settings, "outcome_by_arm": False, "cross_fit": False})
        for estimate in in_sample.estimates.values():
            assert estimate.support.label == "experimental"
            assert estimate.support.row is None
            assert "No registered study covers this configuration" in estimate.support.reason
            assert "pools the arms" not in estimate.support.reason
