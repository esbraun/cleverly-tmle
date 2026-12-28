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
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.linear_model import LinearRegression, LogisticRegression

import cleverly.longitudinal.collaborative as collaborative
import cleverly.longitudinal.sequential as sequential
from cleverly import CausalStudy, LongitudinalTreatment, RegimeContrast, TimeToEvent
from cleverly.assessment import AssessmentStatus
from cleverly.datasets import make_longitudinal, make_longitudinal_survival, make_point_survival
from cleverly.exceptions import PositivityWarning
from cleverly.interventions import ModifiedPolicy, Stochastic
from cleverly.longitudinal import LTMLE, DynamicRegimen
from cleverly.longitudinal.sequential import at_risk_positivity, at_risk_threshold
from cleverly.methods import CollaborativeTMLEMethod, DRTMLEMethod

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
#: The same warning where a plan draws its treatment.
DRAWN_MESSAGE = "almost no counterpart to a part of what a plan does"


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
    records = at_risk_positivity(result.fits[label], result.mechanism, LOWER, result.data)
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


@pytest.mark.filterwarnings("ignore::cleverly.exceptions.PositivityWarning")
def test_a_fit_with_no_backward_recursion_is_out_of_scope(separated: pd.DataFrame) -> None:
    result = LTMLE(
        {"always": 1, "never": 0}, reference="never", n_folds=1, random_state=0, **LEARNED
    ).fit(separated, **MAKE_SPEC)
    fit = result.fits["always"]
    assert at_risk_positivity(fit, result.mechanism, LOWER, result.data) is not None
    assert at_risk_positivity(replace(fit, steps=()), result.mechanism, LOWER, result.data) is None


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
    _, quiet = _known_fit(frame, {"always": 1, "never": 0}, "never")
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


# ------------------------------------------------------------------ hazard fits (X168-F4)
#
# A hazard fit scores followers only, so the check reads the panel's rows at risk instead:
# uncensored, consistent with the plan and event-free through t - 1.

LR = LogisticRegression(max_iter=1000)
P03_DESIGN = TimeToEvent(
    time="time", event="event", treatment="A", baseline=("W1", "W2"), grid=(1, 2, 3, 4)
)
P03_ARMS = {"arm1": 1, "arm0": 0}
HAZARD = {
    "treatment_learner": LR,
    "censoring_learner": LR,
    "survival_model": "hazard",
    "targeting": "one_step",
}


@pytest.fixture(scope="module")
def p03() -> pd.DataFrame:
    """``make_point_survival(n=1500, seed=1)`` with ``A = W1``: each arm is unseen on half."""
    frame, _ = make_point_survival(n=1500, seed=1, n_times=4)
    return frame.assign(A=frame["W1"])


@pytest.fixture(scope="module")
def p03_overlap() -> pd.DataFrame:
    frame, _ = make_point_survival(n=1500, seed=1, n_times=4)
    return frame


def _p03_fit(frame: pd.DataFrame, **settings: Any) -> tuple[Any, list[Any]]:
    """The p03 contrast at t=4 and the at-risk positivity warnings it raised."""
    settings = {"cross_fit": False, "random_state": 0, **settings}
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        estimated = CausalStudy(frame, design=P03_DESIGN).estimate(
            RegimeContrast(P03_ARMS, reference="arm0", horizons=(4,)),
            outcome_learner=LR,
            **settings,
        )
    return getattr(estimated, "result", estimated), [w for w in caught if MESSAGE in str(w.message)]


def _lower(result: Any) -> float:
    return at_risk_threshold(float(result.config.g_bounds[0]), result.data.effective_n)


def _records(result: Any, label: str, mechanism: Any = None) -> dict[int, Any]:
    """The records of the longest fit of ``label``, by node."""
    fit = max(
        (fit for fit in result.fits.values() if fit.regimen.label == label),
        key=lambda fit: fit.horizon,
    )
    records = at_risk_positivity(
        fit, result.mechanism if mechanism is None else mechanism, _lower(result), result.data
    )
    assert records is not None
    return {record.time: record for record in records}


def _hazard_rows_of_followers(fit: Any, data: Any, time: int, *args: Any, **kwargs: Any) -> Any:
    """Mutation: the rows a hazard fit scores, the followers at node ``time``."""
    return np.asarray(fit.scored_nodes[time - 1].trained_on, dtype=bool)


def _hazard_rows_of_everyone(fit: Any, data: Any, time: int, *args: Any, **kwargs: Any) -> Any:
    """Mutation: every row of the panel."""
    return np.ones(data.n, dtype=bool)


@pytest.mark.parametrize("cross_fit", [False, True])
def test_a_hazard_fit_counts_the_rows_at_risk_off_the_followers(
    p03: pd.DataFrame, cross_fit: bool
) -> None:
    result, caught = _p03_fit(p03, cross_fit=cross_fit, **HAZARD)
    assert len(caught) == 1
    text = " ".join(str(caught[0].message).split())
    assert "plan 'arm1' at t=1" in text and "plan 'arm0' at t=1" in text
    assert "an estimated probability of the plan's treatment" in text
    reference, _ = _p03_fit(
        p03,
        cross_fit=cross_fit,
        pseudo_learner=LinearRegression(),
        **{**HAZARD, "survival_model": "iterated_mean", "targeting": "iterative"},
    )
    for label, arm in P03_ARMS.items():
        first = _records(result, label)[1]
        # Every unit is at risk at node 1, and the arm is unseen exactly where W1 differs.
        assert first.n_at_risk == len(p03)
        assert first.treatment == float(np.mean(p03["W1"] != arm))
        assert first.treatment == _records(reference, label)[1].treatment
    frame = result.diagnostics.support().to_frame()
    assert frame["share_at_risk_below_bound"].notna().all()
    assert frame["share_at_risk_below_bound"].max() > 0.4
    items = {item.name: item for item in result.assess().diagnostics.items}
    assert items["support"].status is AssessmentStatus.WARNING
    assert "almost no chance of following the plan" in items["support"].detail


def test_reading_the_followers_hides_the_violation(
    p03: pd.DataFrame, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Deliberate mutation: the rows a hazard fit scores never carry the unseen arm."""
    real, caught = _p03_fit(p03, **HAZARD)
    assert caught and _records(real, "arm1")[1].treatment > 0.4
    monkeypatch.setattr(sequential, "_hazard_rows", _hazard_rows_of_followers)
    mutated, quiet = _p03_fit(p03, **HAZARD)
    assert not quiet
    assert _records(mutated, "arm1")[1].treatment == 0.0


@pytest.mark.parametrize("cross_fit", [False, True])
def test_a_hazard_fit_with_overlap_is_quiet(p03_overlap: pd.DataFrame, cross_fit: bool) -> None:
    result, caught = _p03_fit(p03_overlap, cross_fit=cross_fit, **HAZARD)
    assert not caught
    shares = result.diagnostics.support().to_frame()["share_at_risk_below_bound"]
    assert shares.notna().all() and (shares == 0.0).all()


def test_make_longitudinal_survival_under_hazard_is_quiet() -> None:
    frame, _ = make_longitudinal_survival(n=600, seed=12)
    design = LongitudinalTreatment(
        outcome=["Y1", "Y2"],
        treatment=["A1", "A2"],
        baseline=["W1", "W2"],
        censoring=["C1", "C2"],
    )
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        result = (
            CausalStudy(frame.drop(columns=["L2"]), design=design)
            .identify(RegimeContrast(regimens={"a1": 1, "a0": 0}, reference="a0"))
            .estimate(
                outcome_learner=LR,
                treatment_learner=LR,
                censoring_learner=LR,
                survival_model="hazard",
                targeting="iterative",
                random_state=5,
                simultaneous=False,
                cross_fit=False,
            )
        )
    assert not [w for w in caught if MESSAGE in str(w.message)]
    shares = result.diagnostics.support().to_frame()["share_at_risk_below_bound"]
    assert shares.notna().all() and (shares <= 0.05).all()


def test_survival_drtmle_warns_and_stays_quiet_with_overlap(
    p03: pd.DataFrame, p03_overlap: pd.DataFrame
) -> None:
    settings = {"treatment_learner": LR, "censoring_learner": LR, "method": DRTMLEMethod()}
    result, caught = _p03_fit(p03, **settings)
    assert len(caught) == 1
    assert _records(result, "arm1")[1].treatment == float(np.mean(p03["W1"] != 1))
    _, quiet = _p03_fit(p03_overlap, **settings)
    assert not quiet


def test_survival_ctmle_reads_the_full_set_mechanism(
    p03: pd.DataFrame, p03_overlap: pd.DataFrame, monkeypatch: pytest.MonkeyPatch
) -> None:
    """C-TMLE selects an intercept-only g on p03, yet its estimate rests on the same rows.

    The check reads the full-set candidate; every other diagnostic keeps reading the
    selected mechanism.  Each arm is unseen on half of p03, so the full-set candidate and the
    hazard LTMLE mechanism, penalized here, put the same units below the threshold.  The
    candidate's own terms are checked in ``test_survival_ctmle.py``.
    """
    result, caught = _p03_fit(p03, method=CollaborativeTMLEMethod())
    assert len(caught) == 1
    assert "plan 'arm1' at t=1" in str(caught[0].message)
    draw = result.repeats[0]
    assert draw.at_risk_mechanism is not None and draw.mechanism is result.mechanism
    hazard, _ = _p03_fit(p03, **HAZARD)
    for label in P03_ARMS:
        assert _records(result, label, draw.at_risk_mechanism) == _records(hazard, label)
        # The selected mechanism alone would report nothing.
        assert all(r.treatment == 0.0 for r in _records(result, label).values())

    # share_truncated and max_weight still read the selected mechanism's factors.
    frame = result.diagnostics.support().to_frame()
    for label in P03_ARMS:
        fit = max(
            (f for f in result.fits.values() if f.regimen.label == label),
            key=lambda f: f.horizon,
        )
        row = frame[frame["regimen"] == label]
        weights = [
            1.0 / np.asarray(fit.cumulative_unbounded)[node.trained_on, node.time - 1]
            for node in fit.scored_nodes
            if np.any(node.trained_on)
        ]
        assert float(row["max_weight"].max()) == pytest.approx(max(w.max() for w in weights))
        assert float(row["max_weight"].max()) < 3.0
        assert float(row["share_truncated"].max()) == 0.0

    # Mutation: handing the at-risk reader the selected mechanism hides the violation.
    monkeypatch.setattr(collaborative, "full_set_mechanism", lambda data, plans, sel: None)
    mutated, quiet = _p03_fit(p03, method=CollaborativeTMLEMethod())
    assert mutated.repeats[0].at_risk_mechanism is None
    assert not quiet

    monkeypatch.undo()
    _, calm = _p03_fit(p03_overlap, method=CollaborativeTMLEMethod())
    assert not calm


def test_a_trimmed_hazard_fit_reads_the_raw_factors(p03: pd.DataFrame) -> None:
    """Smoke: ``ratio_trim=`` trims the clever covariates, not the factors the check reads."""
    result, caught = _p03_fit(p03, ratio_trim=0.5, **HAZARD)
    assert len(caught) == 1
    for label, arm in P03_ARMS.items():
        assert label in result.mechanism.treatment[0]
        assert _records(result, label)[1].treatment == float(np.mean(p03["W1"] != arm))
    shares = result.diagnostics.support().to_frame()["share_at_risk_below_bound"]
    assert shares.notna().all()


def test_a_hazard_msm_cell_fills_the_share() -> None:
    """Smoke: an MSM cell reads the rows at risk of its own plan at a mechanism key."""
    from tests.unit.test_hazard_msm import LAW, _msm
    from tests.unit.test_hazard_msm import _fit as fit_msm

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        result = fit_msm(LAW, _msm())
    fit = result.fits["a1 @ t=2"]
    assert "a1" in result.mechanism.censoring[1]
    retention = np.asarray(result.mechanism.censoring[1]["a1"], dtype=float)
    rows = result.data.at_risk(np.full(result.data.n_times, 1.0), 2)
    assert 0 < rows.sum() < result.data.n
    lower = float(np.median(retention[rows])) + 1e-9
    records = at_risk_positivity(fit, result.mechanism, lower, result.data)
    assert records is not None
    second = next(record for record in records if record.time == 2)
    assert second.n_at_risk == int(rows.sum())
    assert second.censoring == float(np.mean(retention[rows] < lower))
    assert 0.0 < second.censoring < 1.0
    shares = result.diagnostics.support().to_frame()["share_at_risk_below_bound"]
    assert shares.notna().all()


def _declared_survival(n: int = 4000, seed: int = 0) -> tuple[pd.DataFrame, dict[str, Any]]:
    """A held treatment and three nodes with a declared mechanism tiny on known subgroups.

    ``P(A = 1 | W) = 0.004`` where ``W < -1``, and nobody there is treated.  Retention at
    node 2 is 0.003 where ``W3 = 1``, and everybody there is censored at node 2.  ``W3`` also
    raises the node-1 event hazard from 0.05 to 0.4, so the rows at risk at node 2 hold fewer
    ``W3 = 1`` units than the panel does, and the followers (uncensored after node 2) none.
    """
    rng = np.random.default_rng(seed)
    w = rng.normal(size=n)
    w3 = rng.binomial(1, 0.3, n).astype(float)
    small = w < -1
    p1 = np.where(small, 0.004, 0.5)
    a = np.where(small, 0.0, rng.binomial(1, 0.5, n)).astype(float)
    stay = np.column_stack([np.full(n, 0.95), np.where(w3 == 1, 0.003, 0.9), np.full(n, 0.9)])
    columns: dict[str, Any] = {"W": w, "W3": w3, "A": a, "p0": 1 - p1, "p1": p1}
    alive = np.ones(n, dtype=bool)
    for k in range(3):
        kept = (stay[:, k] >= 0.01) & (rng.random(n) < stay[:, k])
        columns[f"C{k + 1}"] = np.where(alive, kept.astype(float), np.nan)
        alive &= kept
        hazard = (
            np.where(w3 == 1, 0.4, 0.05) if k == 0 else 1 / (1 + np.exp(2.0 - 0.3 * w + 0.4 * a))
        )
        event = rng.random(n) < hazard
        columns[f"Y{k + 1}"] = np.where(alive, event.astype(float), np.nan)
        alive &= ~event
    spec = {
        "outcome": ["Y1", "Y2", "Y3"],
        "treatment": "A",
        "baseline": ["W", "W3"],
        "censoring": ["C1", "C2", "C3"],
        "treatment_probabilities": {"A": {0: "p0", 1: "p1"}},
        "censoring_probabilities": stay,
    }
    return pd.DataFrame(columns), spec


def _declared_fit(frame: pd.DataFrame, spec: dict[str, Any]) -> tuple[Any, list[Any]]:
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        result = LTMLE(
            {"a1": 1, "a0": 0},
            reference="a0",
            n_folds=1,
            random_state=0,
            survival_model="hazard",
            targeting="one_step",
            outcome_learner=LR,
        ).fit(frame, **spec)
    return result, [w for w in caught if MESSAGE in str(w.message)]


def test_a_declared_hazard_mechanism_gives_the_exact_shares(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    frame, spec = _declared_survival()
    result, caught = _declared_fit(frame, spec)
    small, w3 = (frame["W"] < -1).to_numpy(), (frame["W3"] == 1).to_numpy()
    records = _records(result, "a1")
    first, second = records[1], records[2]

    # Node 1: every row is at risk, and the plan's arm is unseen where W < -1.
    assert first.n_at_risk == len(frame)
    assert first.treatment == float(np.mean(small))
    followers = (frame["A"] == 1).to_numpy()
    assert not np.any(small[followers])

    # Node 2: uncensored at node 1, treated, event-free at node 1 -- by hand.
    at_risk = ((frame["C1"] == 1) & (frame["A"] == 1) & (frame["Y1"] == 0)).to_numpy()
    np.testing.assert_array_equal(result.data.at_risk(np.ones(3), 2), at_risk)
    assert second.n_at_risk == int(at_risk.sum())
    assert second.censoring == float(np.mean(w3[at_risk]))
    assert first.treatment_known and second.censoring_known
    # The followers at node 2 (uncensored after it) hold no W3 = 1 unit, and the panel holds
    # more of them than the rows at risk do: the three populations give three shares.
    trained = np.asarray(result.fits["a1 @ t=3"].scored_nodes[1].trained_on, dtype=bool)
    assert not np.any(w3[trained])
    assert np.mean(w3) - second.censoring >= 0.02

    text = " ".join(str(caught[0].message).split())
    assert len(caught) == 1
    assert (
        f"plan 'a1' at t=1: {first.treatment:.1%} have a known probability of the plan's "
        "treatment" in text
    )
    assert (
        f"plan 'a1' at t=2: {second.censoring:.1%} have a known probability of staying "
        "uncensored" in text
    )

    # Deliberate mutations: every row, the followers, and a reader without the retention
    # factor each miss an exact share above.
    with monkeypatch.context() as patch:
        patch.setattr(sequential, "_hazard_rows", _hazard_rows_of_everyone)
        everyone = _records(result, "a1")[2]
        assert everyone.censoring == float(np.mean(w3))
        assert abs(everyone.censoring - second.censoring) >= 0.02
        patch.setattr(sequential, "_hazard_rows", _hazard_rows_of_followers)
        assert _records(result, "a1")[2].censoring == 0.0
        assert _records(result, "a1")[1].treatment == 0.0
    blind = replace(result.mechanism, censoring=())
    assert _records(result, "a1", blind)[2].censoring == 0.0
    with monkeypatch.context() as patch:
        _, quiet = _fit_without_censoring_factor(frame, spec, patch)
    assert "staying uncensored" not in " ".join(str(w.message) for w in quiet)
    assert quiet  # the treatment line alone remains


def _fit_without_censoring_factor(
    frame: pd.DataFrame, spec: dict[str, Any], patch: pytest.MonkeyPatch
) -> tuple[Any, list[Any]]:
    """Mutation: an at-risk reader that never sees the retention factor."""
    original = sequential.at_risk_positivity

    def blind(fit: Any, mechanism: Any, *args: Any, **kwargs: Any) -> Any:
        return original(fit, replace(mechanism, censoring=()), *args, **kwargs)

    import cleverly.longitudinal.estimator as estimator

    patch.setattr(estimator, "at_risk_positivity", blind)
    return _declared_fit(frame, spec)


def test_a_declared_hazard_mechanism_with_overlap_is_quiet() -> None:
    frame, spec = _declared_survival()
    frame["p0"] = frame["p1"] = 0.5
    spec["censoring_probabilities"] = np.full_like(spec["censoring_probabilities"], 0.9)
    _, caught = _declared_fit(frame, spec)
    assert not caught


# ------------------------------------------------------------------- separable runs
#
# Every fit of a separable run carries the observed arm as its assignment, so the rows come
# from the static plan of each treatment level the target reads.


@pytest.fixture(scope="module")
def separable_fit() -> Any:
    from tests.unit.test_separable_effects_law import _fit

    return _fit()


#: Between the two retention values of the separable law at node 2 (0.5 and 0.75).
SEPARABLE_LOWER = 0.6


def _separable_records(result: Any, label: str) -> list[Any]:
    fit = max(
        (fit for fit in result.fits.values() if fit.regimen.label == label),
        key=lambda fit: fit.horizon,
    )
    records = at_risk_positivity(fit, result.mechanism, SEPARABLE_LOWER, result.data)
    assert records is not None
    return list(records)


def _level_retention(result: Any, level: int, time: int) -> np.ndarray:
    from cleverly.longitudinal.hazard import level_label

    return np.asarray(result.mechanism.censoring[time - 1][level_label(level)], dtype=float)


@pytest.mark.parametrize("level", [0, 1])
def test_a_static_arm_of_a_separable_run_reads_its_level_plan(
    separable_fit: Any, level: int
) -> None:
    data = separable_fit.data
    fit = separable_fit.fits[f"a{level}, death @ t=3"]
    assert fit.at_risk_levels == (level,)
    rows = data.at_risk(np.full(data.n_times, float(level)), 2)
    retention = _level_retention(separable_fit, level, 2)
    second = next(r for r in _separable_records(separable_fit, f"a{level}") if r.time == 2)
    assert second.level == level
    assert second.n_at_risk == int(rows.sum())
    assert second.censoring == float(np.mean(retention[rows] < SEPARABLE_LOWER))
    assert 0.0 < second.censoring < 1.0


def test_a_separable_mixed_target_reads_both_levels(separable_fit: Any) -> None:
    mixed = _separable_records(separable_fit, "sep")
    arms = _separable_records(separable_fit, "a0") + _separable_records(separable_fit, "a1")
    assert sorted(mixed, key=lambda r: (r.time, r.level)) == sorted(
        arms, key=lambda r: (r.time, r.level)
    )
    assert {r.level for r in mixed} == {0, 1}


def test_reading_the_assignment_of_a_separable_fit_counts_units_off_the_plan(
    separable_fit: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Deliberate mutation: ``fit.assignment`` is the observed arm on a separable run."""
    data = separable_fit.data
    fit = separable_fit.fits["a0, death @ t=3"]
    observed = data.at_risk(fit.assignment, 2)
    planned = data.at_risk(np.zeros(data.n_times), 2)
    assert observed.sum() > planned.sum()
    retention = _level_retention(separable_fit, 0, 2)
    real = next(r for r in _separable_records(separable_fit, "a0") if r.time == 2)
    original = sequential._hazard_rows

    def assignment_rows(fit: Any, data: Any, time: int, level: Any = None, memo: Any = None) -> Any:
        return original(fit, data, time, None, None)

    monkeypatch.setattr(sequential, "_hazard_rows", assignment_rows)
    mutated = next(r for r in _separable_records(separable_fit, "a0") if r.time == 2)
    assert mutated.n_at_risk == int(observed.sum())
    assert mutated.censoring == float(np.mean(retention[observed] < SEPARABLE_LOWER))
    assert mutated.censoring != real.censoring


def test_a_separable_run_on_p03_warns_under_each_arm() -> None:
    from cleverly import RegimeMean
    from cleverly.longitudinal import Separable

    frame, _ = make_point_survival(n=1500, seed=1, n_times=4, causes=2)
    frame = frame.assign(A=frame["W1"])
    design = replace(P03_DESIGN, causes={1: "relapse", 2: "death"})
    regimens = {**P03_ARMS, "sep": Separable(arms={"death": 0, "relapse": 1}, first="death")}
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        estimated = CausalStudy(frame, design=design).estimate(
            RegimeMean(regimens, horizons=(4,)),
            outcome_learner=LR,
            cross_fit=False,
            random_state=0,
            **HAZARD,
        )
    result = getattr(estimated, "result", estimated)
    found = [w for w in caught if MESSAGE in str(w.message)]
    assert len(found) == 1
    text = " ".join(str(found[0].message).split())
    assert "plan 'sep' at t=1 under its arm A=0" in text
    assert "plan 'sep' at t=1 under its arm A=1" in text
    lower = _lower(result)
    fit = next(f for f in result.fits.values() if f.regimen.label == "sep")
    records = at_risk_positivity(fit, result.mechanism, lower, result.data)
    assert records is not None
    firsts = {r.level: r for r in records if r.time == 1}
    for level in (0, 1):
        assert firsts[level].treatment == float(np.mean(frame["W1"] != level))


# ------------------------------------------------------- several treatment nodes


def _panel(*, later: bool, hole: bool, n: int = 3000) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Three nodes.  Without ``hole`` the node-2 treatment is ``A2 = W2``, so a plan's arm at
    node 2 is unseen where ``W2`` differs.  With ``hole`` it is a fair coin and nobody with
    ``W3 = 1`` stays uncensored at node 2.  ``later`` adds a covariate after baseline at each
    later node, which moves the fit from the path engine to the backward engine.
    """
    rng = np.random.default_rng(0)
    w1, w2, w3 = rng.normal(size=n), rng.integers(0, 2, n), rng.integers(0, 2, n)
    columns: dict[str, Any] = {"W1": w1, "W2": w2.astype(float), "W3": w3.astype(float)}
    alive = np.ones(n, dtype=bool)
    covariate = rng.normal(size=n)
    for k in range(1, 4):
        if later and k > 1:
            covariate = 0.5 * covariate + rng.normal(size=n)
            columns[f"L{k}"] = np.where(alive, covariate, np.nan)
        coin = k != 2 or hole
        arm = (rng.random(n) < 0.5).astype(float) if coin else w2.astype(float)
        columns[f"A{k}"] = np.where(alive, arm, np.nan)
        keep = np.where((w3 == 1) & hole & (k == 2), 0.0, 0.95)
        kept = rng.random(n) < keep
        columns[f"C{k}"] = np.where(alive, kept.astype(float), np.nan)
        alive &= kept
        event = rng.random(n) < 1 / (1 + np.exp(2.5 - 0.3 * w1 + 0.4 * arm))
        columns[f"Y{k}"] = np.where(alive, event.astype(float), np.nan)
        alive &= ~event
    spec: dict[str, Any] = {
        "treatment": ["A1", "A2", "A3"],
        "outcome": ["Y1", "Y2", "Y3"],
        "censoring": ["C1", "C2", "C3"],
        "baseline": ["W1", "W2", "W3"],
    }
    if later:
        spec["time_varying"] = [[], ["L2"], ["L3"]]
    return pd.DataFrame(columns), spec


def _w3_rule(history: pd.DataFrame) -> np.ndarray:
    return (np.asarray(history["W3"], dtype=float) == 1).astype(float)


def _panel_fit(
    frame: pd.DataFrame, spec: dict[str, Any], n_folds: int, regimens: dict[str, Any]
) -> tuple[Any, list[Any]]:
    extra = {"pseudo_learner": LinearRegression()} if "time_varying" in spec else {}
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        result = LTMLE(
            regimens,
            n_folds=n_folds,
            random_state=0,
            outcome_learner=LR,
            **HAZARD,
            **extra,
        ).fit(frame, **spec)
    return result, [w for w in caught if MESSAGE in str(w.message)]


@pytest.mark.parametrize("n_folds", [1, 5])
@pytest.mark.parametrize("later", [False, True], ids=["path", "backward"])
def test_a_later_treatment_node_reads_the_plans_arm(later: bool, n_folds: int) -> None:
    frame, spec = _panel(later=later, hole=False)
    rule = DynamicRegimen("rule", (1, _w3_rule, 1), rule_kind="known")
    result, caught = _panel_fit(frame, spec, n_folds, {"always": 1, "never": 0, "rule": rule})
    w2, w3 = frame["W2"].to_numpy(), frame["W3"].to_numpy()
    first_followers = ((frame["C1"] == 1) & (frame["Y1"] == 0)).to_numpy()
    for label, arm in (("always", 1.0), ("never", 0.0)):
        rows = first_followers & (frame["A1"] == arm).to_numpy()
        second = _records(result, label)[2]
        assert second.n_at_risk == int(rows.sum())
        assert second.treatment == float(np.mean(w2[rows] != arm))
    assert len(caught) == 1
    assert "plan 'always' at t=2" in str(caught[0].message)

    # The rule plans A2 = 1{W3 = 1}, unseen wherever W3 differs from W2.
    rows = first_followers & (frame["A1"] == 1).to_numpy()
    rule_second = _records(result, "rule")[2]
    assert rule_second.n_at_risk == int(rows.sum())
    assert rule_second.treatment == float(np.mean(w3[rows] != w2[rows]))
    # Deliberate mutation: the probability of the observed arm, which every unit took with
    # probability near one, reports nothing.
    planned = result.mechanism.treatment[1]["rule"]
    observed = np.where(frame["A2"].to_numpy() == _w3_rule(frame), planned, 1.0 - planned)
    treatment = list(result.mechanism.treatment)
    treatment[1] = {**treatment[1], "rule": observed}
    mutated = replace(result.mechanism, treatment=tuple(treatment))
    assert _records(result, "rule", mutated)[2].treatment == 0.0


@pytest.mark.parametrize("n_folds", [1, 5])
@pytest.mark.parametrize("later", [False, True], ids=["path", "backward"])
def test_a_censoring_hole_at_a_later_node_is_counted(later: bool, n_folds: int) -> None:
    frame, spec = _panel(later=later, hole=True)
    result, caught = _panel_fit(frame, spec, n_folds, {"always": 1, "never": 0})
    w3 = frame["W3"].to_numpy() == 1
    for label, arm in (("always", 1.0), ("never", 0.0)):
        rows = ((frame["C1"] == 1) & (frame["Y1"] == 0) & (frame["A1"] == arm)).to_numpy()
        second = _records(result, label)[2]
        assert second.n_at_risk == int(rows.sum())
        exact = float(np.mean(w3[rows]))
        if n_folds == 1:
            assert second.censoring == exact
        else:
            # Out of fold, a few W3 = 1 units can sit just above the bound: measured, 2 of
            # the 695 W3 = 1 units at risk keep an out-of-fold retention of 0.01216 against
            # a threshold of 0.0114, a gap of at most 0.0015.
            assert exact - 0.003 <= second.censoring <= exact
        assert second.treatment == 0.0
    assert len(caught) == 1
    assert "probability of staying uncensored" in str(caught[0].message)


def _certain_if_w3(history: pd.DataFrame) -> np.ndarray:
    """``q(1 | W3 = 1) = 1`` and a fair coin otherwise: arm 0 is outside the policy's support
    exactly where ``W3 = 1``."""
    treat = np.where(np.asarray(history["W3"], dtype=float) == 1, 1.0, 0.5)
    return np.column_stack([1.0 - treat, treat])


@pytest.mark.parametrize("later", [False, True], ids=["path", "backward"])
def test_a_policy_node_keeps_the_rows_its_policy_can_draw(later: bool) -> None:
    """A unit with ``A1 = 0`` and ``W3 = 1`` took an arm the node-1 policy never draws, so it
    is not at risk at node 2.  Those are the units the node-2 censoring hole holds, so reading
    them would raise the share from 0.35 to 0.51.  The path engine files no ratio numerator,
    so the rows are read off the plan's support, on both engines."""
    frame, spec = _panel(later=later, hole=True)
    policy = Stochastic(_certain_if_w3, "q", density_kind="known")
    regimen = DynamicRegimen("mix", (policy, 1, 1))
    result, _ = _panel_fit(frame, spec, 1, {"mix": regimen, "always": 1})
    w3 = frame["W3"].to_numpy() == 1
    first = frame["A1"].to_numpy()
    drawn = (first == 1) | ((first == 0) & ~w3)
    rows = ((frame["C1"] == 1) & (frame["Y1"] == 0)).to_numpy() & drawn
    second = _records(result, "mix")[2]
    assert second.n_at_risk == int(rows.sum()) == 2000
    assert second.censoring == float(np.mean(w3[rows]))
    assert second.censoring < 0.4


def test_a_modified_policy_node_keeps_every_row_with_a_treatment() -> None:
    """A modified treatment policy reads the unit's own arm, so no row leaves the plan at its
    node, and a row whose ratio numerator is zero stays at risk with a zero term
    (:meth:`~cleverly.longitudinal.regimen.Plan.support`).  "Set the arm to 1" has a zero
    numerator at every ``A = 0``, so reading the numerator would halve the rows.  The hazard
    engine builds such a policy on a baseline treatment held over every node, and its rows
    are the iterated-mean fit's ``step.at_risk``."""
    frame, spec = _panel(later=False, hole=True)
    frame = frame.drop(columns=["A2", "A3"])
    spec = {**spec, "treatment": "A1"}
    policy = ModifiedPolicy(
        "up", apply=lambda a, h: np.ones_like(np.asarray(a, dtype=float)), policy_kind="known"
    )
    fits = {}
    for model, extra in (
        ("hazard", {}),
        (
            "iterated_mean",
            {
                "survival_model": "iterated_mean",
                "targeting": "iterative",
                "pseudo_learner": LinearRegression(),
            },
        ),
    ):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            result = LTMLE(
                {"up": policy},
                n_folds=1,
                random_state=0,
                outcome_learner=LR,
                **{**HAZARD, **extra},
            ).fit(frame, **spec)
        fits[model] = (result, result.fits["up @ t=3"])
    (result, hazard), (_, iterated) = fits["hazard"], fits["iterated_mean"]
    assert np.mean(np.asarray(hazard.cumulative_numerator)[:, 0] > 0.0) < 0.6
    for step in iterated.steps:
        rows = sequential._hazard_rows(hazard, result.data, step.time)
        np.testing.assert_array_equal(rows, np.asarray(step.at_risk, dtype=bool))
    assert int(sequential._hazard_rows(hazard, result.data, 2).sum()) == int(
        ((frame["C1"] == 1) & (frame["Y1"] == 0)).sum()
    )


# ------------------------------------------------------------------ nodes that draw (X355)


class _RareLearner(ClassifierMixin, BaseEstimator):
    """Probability .5 of treatment, and ``p`` at visit 2 where ``W = 1``."""

    def __init__(self, p: float = 0.001) -> None:
        self.p = p

    def fit(self, x: Any, y: Any, sample_weight: Any = None) -> _RareLearner:
        self.classes_ = np.array([0, 1])
        return self

    def predict_proba(self, x: Any) -> np.ndarray:
        x = np.asarray(x, dtype=float)
        later = x.shape[1] > 1
        treat = np.where(later & (x[:, 0] == 1), self.p, 0.5)
        return np.column_stack([1.0 - treat, treat])


def _rare_level(n: int = 2000, held: bool = False) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Two visits.  Nobody with ``W = 1``, half the units, is treated at visit 2.

    Every pair of rows is one unit of each group, so shares are exact.  With ``held`` the
    treatment is given once and visit 2 repeats it.
    """
    rng = np.random.default_rng(3)
    w = np.arange(n) % 2
    first = np.arange(n) // 2 % 2
    y1 = np.zeros(n)
    frame = pd.DataFrame({"W": w, "A1": first, "C1": 1.0, "Y1": y1})
    if not held:
        frame["A2"] = np.where(w == 1, 0, np.arange(n) // 4 % 2)
    frame["C2"] = 1.0
    if held:
        frame.loc[w == 1, "C2"] = 0.0
    frame["Y2"] = np.where(frame["C2"] == 1, rng.binomial(1, 0.3, n), np.nan)
    frame["one"], frame["stay"] = 1.0, np.where(w == 1, 0.002, 1.0)
    return frame, {
        "outcome": ["Y1", "Y2"],
        "treatment": "A1" if held else ["A1", "A2"],
        "baseline": ["W"],
        "censoring": ["C1", "C2"],
        **({"censoring_probabilities": {"C1": "one", "C2": "stay"}} if held else {}),
    }


def _draw(p: Any, name: str = "draw") -> Stochastic:
    def density(history: Any) -> np.ndarray:
        q = np.broadcast_to(np.asarray(p(history), dtype=float), (len(history),))
        return np.column_stack([1.0 - q, q])

    return Stochastic(density, name, density_kind="known")


ENGINES: dict[str, dict[str, Any]] = {
    "hazard": {"survival_model": "hazard", "targeting": "iterative"},
    "iterated mean": {"pseudo_learner": LinearRegression()},
}


def _rare_fit(
    second: Any,
    engine: str = "iterated mean",
    *,
    frame: Any = None,
    p: float = 0.001,
    **options: Any,
) -> tuple[Any, list[str], Any]:
    """The fit of "half, then ``second``", its at-risk warnings and its records at visit 2."""
    built, spec = _rare_level()
    frame = built if frame is None else frame
    weights = {"weights": options.pop("weights")} if "weights" in options else {}
    half = _draw(lambda h: 0.5, "half")
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        result = LTMLE(
            {"q": DynamicRegimen("q", (half, second), rule_kind="known")},
            n_folds=1,
            random_state=0,
            horizons=[2],
            simultaneous=False,
            outcome_learner=LogisticRegression(max_iter=1000),
            treatment_learner=_RareLearner(p),
            **ENGINES[engine],
            **options,
        ).fit(frame, **spec, **weights)
    fit = next(iter(result.fits.values()))
    lower = at_risk_threshold(0.01, result.data.effective_n)
    records = at_risk_positivity(fit, result.mechanism, lower, result.data)
    return result, [str(w.message) for w in caught if DRAWN_MESSAGE in str(w.message)], records


@pytest.mark.parametrize("engine", ENGINES)
def test_a_policy_node_counts_each_level_by_its_draws(engine: str) -> None:
    """Half the units have probability .001 of the level the policy gives .3: a share of .15."""
    result, messages, records = _rare_fit(_draw(lambda h: 0.3), engine)
    first, second = records
    assert (first.treatment, first.drawn) == (0.0, True)
    assert (second.treatment, second.drawn) == (pytest.approx(0.15, abs=1e-12), True)
    assert len(messages) == 1
    assert "15.0% of the treatments it gives by chance there have an estimated" in messages[0]
    frame = result.diagnostics.support().to_frame()
    np.testing.assert_allclose(frame["share_at_risk_below_bound"], [0.0, 0.15], atol=1e-12)
    items = {item.name: item for item in result.assess().diagnostics.items}
    assert items["support"].status is AssessmentStatus.WARNING


@pytest.mark.parametrize("engine", ENGINES)
def test_a_policy_that_gives_the_rare_level_nothing_is_silent(engine: str) -> None:
    _, messages, records = _rare_fit(_draw(lambda h: 0.3 * (np.asarray(h["W"]) == 0)), engine)
    assert not messages
    assert records[1].treatment == 0.0


def test_a_policy_that_is_nearly_a_rule_has_the_rule_s_share() -> None:
    frame, _ = _rare_level()
    far = 0

    def almost(h: Any) -> np.ndarray:
        q = np.ones(len(h))
        q[far] = 0.5  # one unit without the rare probability keeps the node a policy node
        return q

    _, _, drawn = _rare_fit(_draw(almost), frame=frame)
    _, _, rule = _rare_fit(1, frame=frame)
    assert drawn[1].drawn
    assert not rule[1].drawn
    assert rule[1].treatment == pytest.approx(0.5, abs=1e-12)
    assert drawn[1].treatment == pytest.approx(0.5, abs=1e-12)


def test_an_explicit_bound_and_the_effective_size_set_the_policy_threshold() -> None:
    frame, _ = _rare_level()
    policy = _draw(lambda h: 0.3)
    assert not _rare_fit(policy, p=0.03)[1]
    assert len(_rare_fit(policy, p=0.03, g_bounds=(0.05, 1.0))[1]) == 1
    # Very unequal weights leave few effective units, which raises the automatic threshold.
    frame["wt"] = np.where(np.arange(len(frame)) % 40 < 2, 1.0, 1e-3)
    assert len(_rare_fit(policy, frame=frame, p=0.03, weights="wt")[1]) == 1


@pytest.mark.parametrize("engine", ENGINES)
def test_a_held_visit_after_a_policy_reads_censoring(engine: str) -> None:
    """Visit 2 decides nothing, and half the units are nearly all lost there."""
    frame, spec = _rare_level(held=True)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        result = LTMLE(
            {"q": DynamicRegimen("q", (_draw(lambda h: 0.5),))},
            n_folds=1,
            random_state=0,
            horizons=[2],
            simultaneous=False,
            outcome_learner=LogisticRegression(max_iter=1000),
            **ENGINES[engine],
        ).fit(frame, **spec)
    fit = next(iter(result.fits.values()))
    records = at_risk_positivity(fit, result.mechanism, LOWER, result.data)
    assert records is not None
    assert [(r.time, r.treatment, r.drawn) for r in records] == [(1, 0.0, True), (2, 0.0, False)]
    assert records[1].censoring == pytest.approx(0.5, abs=1e-12)
    messages = [str(w.message) for w in caught if MESSAGE in str(w.message)]
    assert len(messages) == 1
    assert "staying uncensored" in messages[0]


def test_a_modified_policy_counts_the_levels_it_sends_units_to() -> None:
    """The policy treats everybody at visit 2, whatever they took: the static arm's share."""
    up = ModifiedPolicy(
        "up", apply=lambda a, h: np.ones_like(np.asarray(a, dtype=float)), policy_kind="known"
    )
    _, messages, records = _rare_fit(up)
    assert records[1].treatment == pytest.approx(0.5, abs=1e-12)
    assert len(messages) == 1


def test_a_tilt_node_stays_out_of_the_check() -> None:
    from cleverly.interventions import Incremental
    from cleverly.longitudinal import IPSI

    frame, spec = _rare_level()
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        result = IPSI(
            {"t": DynamicRegimen("t", (Incremental(2.0), Incremental(2.0)))},
            n_folds=1,
            random_state=0,
            horizons=[2],
            simultaneous=False,
            outcome_learner=LogisticRegression(max_iter=1000),
            pseudo_learner=LinearRegression(),
        ).fit(frame, **spec)
    assert not [w for w in caught if DRAWN_MESSAGE in str(w.message)]
    assert result.diagnostics.support().to_frame()["share_at_risk_below_bound"].isna().all()
