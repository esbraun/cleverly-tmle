"""The at-risk positivity check of a longitudinal fit (X163-F4).

A plan arm that almost no unit at risk could take is invisible to the followers, who took
an arm they were likely to take.  These tests pin that the check reads the units *at risk*
at a node, the probability of the *plan's* arm there, and the retention factor too, and
that it stays out of the fits it does not cover.
"""

from __future__ import annotations

import warnings
from dataclasses import replace
from typing import Any

import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LinearRegression, LogisticRegression

from cleverly import CausalStudy, LongitudinalTreatment, RegimeContrast
from cleverly.assessment import AssessmentStatus
from cleverly.datasets import make_longitudinal, make_longitudinal_survival
from cleverly.exceptions import PositivityWarning
from cleverly.longitudinal import LTMLE, DynamicRegimen
from cleverly.longitudinal.sequential import at_risk_positivity

LOWER = 0.01
SPEC = {
    "outcome": "Y",
    "treatment": ["A1", "A2"],
    "baseline": ["W"],
    "time_varying": [[], ["L2"]],
    "censoring": ["C1", "C2"],
    "treatment_probabilities": {"A1": {0: "a1_0", 1: "a1_1"}, "A2": {0: "a2_0", 1: "a2_1"}},
    "censoring_probabilities": {"C1": "stay1", "C2": "stay2"},
}
LEARNED = {
    "outcome_learner": LogisticRegression(max_iter=1000),
    "pseudo_learner": LinearRegression(),
    "treatment_learner": LogisticRegression(max_iter=1000),
    "censoring_learner": LogisticRegression(max_iter=1000),
}
MAKE_SPEC = {
    "outcome": "Y",
    "treatment": ["A1", "A2"],
    "baseline": ["W1", "W2"],
    "time_varying": [[], ["L2"]],
    "censoring": ["C1", "C2"],
}
MESSAGE = "almost no chance of doing what the plan asks"


def _known_frame(*, treat_small: str = "high", n: int = 3000, seed: int = 0) -> pd.DataFrame:
    """Two nodes with a declared mechanism whose node-2 factors are tiny on known subgroups.

    ``treat_small="high"``: the probability of treating at node 2 is 0.004 where ``L2 > 1``.
    ``"low"``: it is 0.004 where ``L2 < -1``.  Either way nobody in that subgroup is
    treated there, so no follower of a treating plan carries the tiny factor.  Retention
    after node 2 is 0.003 where ``W < -1``, and everybody there is censored.
    """
    rng = np.random.default_rng(seed)
    w = rng.normal(size=n)
    a1 = rng.binomial(1, 0.5, n).astype(float)
    c1 = rng.binomial(1, 0.9, n).astype(float)
    l2 = rng.normal(size=n) + 0.3 * a1
    small = l2 > 1 if treat_small == "high" else l2 < -1
    p2 = np.where(small, 0.004, 0.5)
    a2 = np.where(small, 0.0, rng.binomial(1, 0.5, n)).astype(float)
    stay2 = np.where(w < -1, 0.003, 0.9)
    c2 = np.where(w < -1, 0.0, rng.binomial(1, 0.9, n)).astype(float)
    y = rng.binomial(1, 1 / (1 + np.exp(-(0.3 * w + 0.4 * a2 + 0.2 * l2)))).astype(float)
    frame = pd.DataFrame(
        {
            "W": w,
            "A1": a1,
            "C1": c1,
            "L2": l2,
            "A2": a2,
            "C2": c2,
            "Y": y,
            "a1_0": 0.5,
            "a1_1": 0.5,
            "a2_0": 1 - p2,
            "a2_1": p2,
            "stay1": 0.9,
            "stay2": stay2,
        }
    )
    frame.loc[c1 == 0, ["L2", "A2", "C2", "Y"]] = np.nan
    frame.loc[(c1 == 1) & (c2 == 0), "Y"] = np.nan
    return frame


def _known_fit(frame: pd.DataFrame, regimens: Any, reference: str) -> tuple[Any, list[Any]]:
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        result = LTMLE(
            regimens,
            reference=reference,
            n_folds=1,
            random_state=0,
            outcome_learner=LogisticRegression(max_iter=1000),
            pseudo_learner=LinearRegression(),
        ).fit(frame, **SPEC)
    return result, [w for w in caught if MESSAGE in str(w.message)]


def _record(result: Any, label: str, time: int) -> Any:
    records = at_risk_positivity(result.fits[label], result.mechanism, LOWER)
    assert records is not None
    return next(record for record in records if record.time == time)


def test_the_share_reads_the_units_at_risk_and_both_factors() -> None:
    frame = _known_frame()
    result, caught = _known_fit(frame, {"always": 1, "never": 0}, "never")

    # The units at risk at node 2 of "always": uncensored after node 1 and treated there.
    at_risk = (frame["C1"] == 1) & (frame["A1"] == 1)
    np.testing.assert_array_equal(result.fits["always"].steps[1].at_risk, at_risk.to_numpy())
    treat_small = frame["L2"] > 1
    stay_small = frame["W"] < -1
    record = _record(result, "always", 2)
    assert record.n_at_risk == int(at_risk.sum())
    assert record.treatment == pytest.approx(treat_small[at_risk].mean(), abs=1e-12)
    assert record.censoring == pytest.approx(stay_small[at_risk].mean(), abs=1e-12)
    assert record.treatment_known and record.censoring_known

    # Neither another population nor the observed arm gives the same share, so a mask
    # swap to the rows, the followers or the observed arm would fail the line above.
    followers = at_risk & (frame["A2"] == 1)
    assert record.treatment != pytest.approx(treat_small.mean(), abs=1e-3)
    assert treat_small[followers].mean() == 0.0
    assert record.treatment > 0.2
    assert record.censoring != pytest.approx(stay_small.mean(), abs=1e-3)

    # "never" plans the arm the subgroup took, so only its retention factor is small.
    never = _record(result, "never", 2)
    assert never.treatment == 0.0
    never_at_risk = (frame["C1"] == 1) & (frame["A1"] == 0)
    assert never.censoring == pytest.approx(stay_small[never_at_risk].mean(), abs=1e-12)

    assert len(caught) == 1
    text = " ".join(str(caught[0].message).split())
    assert isinstance(caught[0].message, PositivityWarning)
    assert (
        f"plan 'always' at t=2: {record.treatment:.1%} have a known probability of the plan's treatment"
        in text
    )
    assert (
        f"plan 'always' at t=2: {record.censoring:.1%} have a known probability of staying uncensored"
        in text
    )
    assert (
        f"plan 'never' at t=2: {never.censoring:.1%} have a known probability of staying uncensored"
        in text
    )
    assert "plan 'never' at t=2: 0.0%" not in text

    column = result.diagnostics.support().to_frame()
    row = column[(column["regimen"] == "always") & (column["time"] == 2)]
    assert float(row["share_at_risk_below_bound"].iloc[0]) == pytest.approx(
        max(record.treatment, record.censoring)
    )


def test_a_rule_is_read_at_the_arm_it_plans() -> None:
    frame = _known_frame(treat_small="low")
    frame["C2"] = np.where(frame["C1"] == 1, 1.0, np.nan)
    frame["stay2"] = 1.0
    frame.loc[frame["C1"] == 1, "Y"] = frame.loc[frame["C1"] == 1, "Y"].fillna(0.0)

    def low_treats(history: pd.DataFrame) -> np.ndarray:
        return (np.asarray(history["L2"], dtype=float) < 0).astype(float)

    rule = DynamicRegimen("rule", (1, low_treats), rule_kind="known")
    result, caught = _known_fit(frame, {"rule": rule, "never": 0}, "never")

    at_risk = (frame["C1"] == 1) & (frame["A1"] == 1)
    record = _record(result, "rule", 2)
    # The plan treats where L2 < 0, so its factor is 0.004 on L2 < -1.  The arm those
    # units took has probability 0.996: reading it would report nothing.
    assert record.treatment == pytest.approx((frame["L2"] < -1)[at_risk].mean(), abs=1e-12)
    assert record.treatment > 0.05
    assert record.censoring == 0.0
    assert _record(result, "never", 2).treatment == 0.0
    assert len(caught) == 1
    assert "plan 'rule' at t=2" in str(caught[0].message)


@pytest.fixture(scope="module")
def separated() -> pd.DataFrame:
    frame, _ = make_longitudinal(n=2000, seed=3)
    frame["A1"] = (frame["W1"] > 0).astype(float)
    return frame


@pytest.mark.parametrize("n_folds", [1, 2])
def test_a_separated_first_node_warns_and_assess_flags_it(
    separated: pd.DataFrame, n_folds: int
) -> None:
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        result = LTMLE(
            {"always": 1, "never": 0}, reference="never", n_folds=n_folds, random_state=0, **LEARNED
        ).fit(separated, **MAKE_SPEC)
    found = [w for w in caught if MESSAGE in str(w.message)]
    assert len(found) == 1
    assert "plan 'always' at t=1" in str(found[0].message)
    assert "an estimated probability of the plan's treatment" in str(found[0].message)
    if n_folds == 2:
        items = {item.name: item for item in result.assess().diagnostics.items}
        assert items["support"].status is AssessmentStatus.WARNING
        assert "almost no chance of following the plan" in items["support"].detail
        result.assess().summary()  # X163-F6: two inverse-weight notes used to collide here


def test_no_false_alarm_with_overlap() -> None:
    frame, _ = make_longitudinal(n=1500, seed=1)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        result = LTMLE(
            {"always": 1, "never": 0}, reference="never", n_folds=2, random_state=0, **LEARNED
        ).fit(frame, **MAKE_SPEC)
    assert not [w for w in caught if MESSAGE in str(w.message)]
    shares = result.diagnostics.support().to_frame()["share_at_risk_below_bound"]
    assert shares.notna().all() and (shares <= 0.05).all()


def test_no_false_alarm_from_depth_alone() -> None:
    # Five nodes randomized at 0.35: the cumulative factor of "always" falls to about 0.005,
    # below the bound, while every node factor stays far above it.
    rng = np.random.default_rng(4)
    n, horizon = 2000, 5
    columns: dict[str, Any] = {"W": rng.normal(size=n)}
    for t in range(1, horizon + 1):
        columns[f"A{t}"] = rng.binomial(1, 0.35, n).astype(float)
    columns["Y"] = rng.binomial(1, 0.4 + 0.05 * columns["A1"]).astype(float)
    frame = pd.DataFrame(columns)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        result = LTMLE(
            {"always": 1, "never": 0},
            reference="never",
            n_folds=1,
            random_state=0,
            outcome_learner=LogisticRegression(max_iter=1000),
            pseudo_learner=LinearRegression(),
            treatment_learner=LogisticRegression(max_iter=1000),
        ).fit(
            frame,
            outcome="Y",
            treatment=[f"A{t}" for t in range(1, horizon + 1)],
            baseline=["W"],
        )
    assert not [w for w in caught if MESSAGE in str(w.message)]
    assert (result.diagnostics.support().to_frame()["share_at_risk_below_bound"] == 0.0).all()


def test_a_known_mechanism_with_overlap_is_quiet() -> None:
    frame = _known_frame()
    frame["a2_0"] = frame["a2_1"] = frame["stay2"] = 0.5
    frame["stay2"] = 0.9
    _result, caught = _known_fit(frame, {"always": 1, "never": 0}, "never")
    assert not caught


def test_a_hazard_fit_is_out_of_scope() -> None:
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        frame, _ = make_longitudinal_survival(n=600, seed=12)
        design = LongitudinalTreatment(
            outcome=["Y1", "Y2"],
            treatment=["A1", "A2"],
            baseline=["W1", "W2"],
            censoring=["C1", "C2"],
        )
        result = (
            CausalStudy(frame.drop(columns=["L2"]), design=design)
            .identify(RegimeContrast(regimens={"a1": 1, "a0": 0}, reference="a0"))
            .estimate(
                outcome_learner=LogisticRegression(max_iter=1000),
                treatment_learner=LogisticRegression(max_iter=1000),
                censoring_learner=LogisticRegression(max_iter=1000),
                survival_model="hazard",
                targeting="iterative",
                random_state=5,
                simultaneous=False,
                cross_fit=False,
            )
        )
    assert not [w for w in caught if MESSAGE in str(w.message)]
    for fit in result.fits.values():
        assert at_risk_positivity(fit, result.mechanism, LOWER) is None
    shares = result.diagnostics.support().to_frame()["share_at_risk_below_bound"]
    assert shares.isna().all()


@pytest.mark.filterwarnings("ignore::cleverly.exceptions.PositivityWarning")
def test_a_fit_with_no_backward_recursion_is_out_of_scope(separated: pd.DataFrame) -> None:
    result = LTMLE(
        {"always": 1, "never": 0}, reference="never", n_folds=1, random_state=0, **LEARNED
    ).fit(separated, **MAKE_SPEC)
    fit = result.fits["always"]
    assert at_risk_positivity(fit, result.mechanism, LOWER) is not None
    assert at_risk_positivity(replace(fit, steps=()), result.mechanism, LOWER) is None


def test_g_computation_warns_too(separated: pd.DataFrame) -> None:
    from cleverly.longitudinal import SequentialGComputation

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        SequentialGComputation(
            {"always": 1, "never": 0}, reference="never", n_folds=1, random_state=0, **LEARNED
        ).fit(separated, **MAKE_SPEC)
    assert [w for w in caught if MESSAGE in str(w.message)]


def test_the_overlap_reading_leads_with_the_share(separated: pd.DataFrame) -> None:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        result = LTMLE(
            {"always": 1, "never": 0}, reference="never", n_folds=1, random_state=0, **LEARNED
        ).fit(separated, **MAKE_SPEC)
    support = result.diagnostics.support()
    worst = max(support.rows, key=lambda row: row.share_at_risk_below_bound or 0.0)
    reading = " ".join(str(support.summary()).split())
    assert f"For {worst.regimen} at time {worst.time}, " in reading
    assert f"{worst.share_at_risk_below_bound:.0%} of the units still following" in reading


def test_two_inverse_weight_findings_share_one_note(separated: pd.DataFrame) -> None:
    """X163-F6: one note per breached test raised "two notes share a code"."""
    from cleverly.validation._nuisance_summary import _weight_notes

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        result = LTMLE(
            {"always": 1, "never": 0}, reference="never", n_folds=2, random_state=0, **LEARNED
        ).fit(separated, **MAKE_SPEC)
    reading = result.diagnostics.nuisance_models().weight_calibration
    breached = [test for test in reading.tests if test.finding]
    assert breached
    doubled = replace(reading, tests=(breached[0], breached[0]))
    codes = [item.code for item in _weight_notes(doubled)]
    assert codes.count("inverse_weight_finding") == 1


def test_the_threshold_is_the_point_familys_automatic_bound_when_larger() -> None:
    """A factor just above the fixed 0.01 limit is still counted (X168's penalized floor)."""
    from cleverly.longitudinal.sequential import at_risk_threshold

    assert at_risk_threshold(0.01, 3000) == pytest.approx(5 / (np.sqrt(3000) * np.log(3000)))
    assert at_risk_threshold(0.05, 3000) == 0.05
    frame = _known_frame()
    small = frame["a2_1"] < 0.01
    frame.loc[small, "a2_1"] = 0.0105
    frame.loc[small, "a2_0"] = 1 - 0.0105
    frame["stay2"] = np.where(frame["stay2"] < 0.01, 0.0105, frame["stay2"])
    result, caught = _known_fit(frame, {"always": 1, "never": 0}, "never")
    assert _record(result, "always", 2).treatment == 0.0  # nothing below the fixed limit
    assert len(caught) == 1
    assert "plan 'always' at t=2" in str(caught[0].message)
    shares = result.diagnostics.support().to_frame()
    row = shares[(shares["regimen"] == "always") & (shares["time"] == 2)]
    assert float(row["share_at_risk_below_bound"].iloc[0]) > 0.2


def test_a_weighted_fit_reads_the_threshold_at_its_effective_sample_size() -> None:
    """As in the point family, the automatic term is resolved at the Kish effective size.

    The weights are independent of everything, so the declared probabilities hold in the
    population they restore (``mechanism_law="target"``).
    """
    frame = _known_frame()
    small = frame["a2_1"] < 0.01
    frame.loc[small, "a2_1"] = 0.02  # above the bound at n = 3000, below it at n_eff ~ 700
    frame.loc[small, "a2_0"] = 1 - 0.02
    frame["stay2"] = np.where(frame["stay2"] < 0.01, 0.5, frame["stay2"])
    frame["wt"] = np.random.default_rng(5).lognormal(0.0, 1.2, len(frame))
    unweighted, quiet = _known_fit(frame, {"always": 1, "never": 0}, "never")
    assert not quiet
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        weighted = LTMLE(
            {"always": 1, "never": 0},
            reference="never",
            n_folds=1,
            random_state=0,
            outcome_learner=LogisticRegression(max_iter=1000),
            pseudo_learner=LinearRegression(),
        ).fit(frame, weights="wt", mechanism_law="target", **SPEC)
    assert weighted.data.effective_n < 1000
    assert [w for w in caught if MESSAGE in str(w.message)]
    shares = weighted.diagnostics.support().to_frame()
    row = shares[(shares["regimen"] == "always") & (shares["time"] == 2)]
    assert float(row["share_at_risk_below_bound"].iloc[0]) > 0.1
