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

import cleverly.longitudinal.collaborative as collaborative
import cleverly.longitudinal.sequential as sequential
from cleverly import CausalStudy, LongitudinalTreatment, RegimeContrast, TimeToEvent
from cleverly.assessment import AssessmentStatus
from cleverly.datasets import make_longitudinal, make_longitudinal_survival, make_point_survival
from cleverly.exceptions import PositivityWarning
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
    return getattr(estimated, "result", estimated), [
        w for w in caught if MESSAGE in str(w.message)
    ]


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

    The check reads the full-set candidate, which is the hazard LTMLE mechanism with these
    learners; every other diagnostic keeps reading the selected mechanism.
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
