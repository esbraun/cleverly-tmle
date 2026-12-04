"""The inverse-weight calibration of longitudinal fits (roadmap X132, Part B).

Each test that can be blind at the truth carries an exact enumerated value: the review's
two-node law (plan B sec. 4, ``review-B1/witness_cumulative.py``) is enumerated as one unit per
path with the path's probability as its observation weight, so a weighted group sum of the
pairs is the exact expected moment.
"""

from __future__ import annotations

import itertools
import warnings
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
from sklearn.linear_model import LinearRegression, LogisticRegression

from cleverly import CausalStudy, LongitudinalTreatment, RegimeMean
from cleverly._refusal import RefusalReason
from cleverly.datasets import make_longitudinal
from cleverly.exceptions import CapabilityError
from cleverly.validation import _weight_longitudinal as wl
from cleverly.validation import inverse_weight_calibration
from cleverly.validation._weight_calibration import member

# ---------------------------------------------------------------------- enumerated laws

G1 = {0: 0.3, 1: 0.7}
G2 = {0: 0.2, 1: 0.8}


def _paths(g2: dict[int, float] = G2) -> list[tuple[float, int, int, int]]:
    """``(probability, L, A1, A2)`` per path of the review's law; non-followers stop."""
    out = []
    for level, a1, a2 in itertools.product((0, 1), (0, 1), (0, 1)):
        p = 0.5 * (G1[level] if a1 else 1 - G1[level])
        if a1:
            p *= g2[level] if a2 else 1 - g2[level]
        elif a2:
            continue
        out.append((p, level, a1, a2))
    return out


def _pairs(s2: dict[int, float], g2: dict[int, float] = G2) -> tuple[Any, Any]:
    """The always regimen's cumulative pairs on the enumerated law, and its paths."""
    paths = _paths(g2)
    weight = np.array([p for p, *_ in paths])
    level = np.array([row[1] for row in paths])
    a1 = np.array([row[2] for row in paths])
    a2 = np.array([row[3] for row in paths])
    builder = wl.PairBuilder(weight, None, np.zeros((weight.size, 2), dtype=bool))
    p, r = wl.bernoulli_law(np.array([G1[v] for v in level]))
    builder.step(np.ones(weight.size, dtype=bool), a1, p, r, 1)
    p, r = wl.bernoulli_law(np.array([s2[v] for v in level]))
    builder.step(a1 == 1, a2, p, r, 2)
    return builder.rows(), (weight, level, a1, a2)


def _moments(rows: Any, key: Any, weight: Any) -> dict[float, float]:
    """Exact group moments: the pairs' weighted ``rho - 1`` summed by ``key``."""
    rho, *_ = wl._ratio_parts(rows)
    out: dict[float, float] = {}
    for k, w, x in zip(np.round(key, 9), weight, rho - 1.0, strict=True):
        out[float(k)] = out.get(float(k), 0.0) + float(w * x)
    return dict(sorted(out.items()))


FOLLOWER_MEAN = (0.5 * 0.3 * 0.2 + 0.5 * 0.7 * 0.8) / (0.5 * 0.3 + 0.5 * 0.7)
COARSE = {0: FOLLOWER_MEAN, 1: FOLLOWER_MEAN}


def test_4_1_per_node_member_is_zero_on_a_coarsened_score() -> None:
    """The node-2 score is the follower mean of the propensity: calibrated on its followers,
    so the per-node member's exact mean is 0 although the score is wrong."""
    _, (weight, _level, a1, a2) = _pairs(COARSE)
    followers = a1 == 1
    mean = np.sum(weight[followers] * (a2[followers] / FOLLOWER_MEAN - 1.0))
    assert abs(mean) < 1e-12


def test_4_6a_cumulative_moments_are_nonzero_where_each_node_is_calibrated() -> None:
    rows, _ = _pairs(COARSE)
    found = _moments(rows, rows.stratifier, rows.weights)
    assert list(found) == pytest.approx([1.428571429, 2.304147465, 3.333333333, 5.376344086])
    assert list(found.values()) == pytest.approx([0.0, 0.145161, 0.0, -0.33871], abs=1e-6)


def test_4_6b_within_unit_cross_term_vanishes_only_under_the_pre_label_stratifier() -> None:
    """``E[Delta_1 1_1 Delta_2 1_2]`` is 0 at the truth with the pre-label stratifier, and
    not 0 when the group of step 2 reads its own label."""
    rows, (weight, *_rest) = _pairs(G2)
    rho, *_ = wl._ratio_parts(rows)
    delta = rows.weights / weight[rows.unit] * (rho - 1.0)
    n_first = weight.size
    one, two = slice(0, n_first), slice(n_first, None)
    units_two = rows.unit[two]
    # Pre-label: the indicator of each step's group reads Omega only.
    for g1 in np.unique(rows.stratifier[one]):
        for g2 in np.unique(rows.stratifier[two]):
            in1 = rows.stratifier[one] == g1
            in2 = rows.stratifier[two] == g2
            term = np.zeros(n_first)
            term += np.where(in1, delta[one], 0.0)
            pair = np.zeros(n_first)
            np.add.at(pair, units_two, np.where(in2, delta[two], 0.0))
            assert abs(np.sum(weight * term * pair)) < 1e-12
    # Post-label: step 2's group reads M_2 after its own label, so E[Delta_2 1_2 | F_2] is
    # not 0 and the cross term with step 1 is not either.
    post = rows.stratifier[two] / np.max(rows.ratios[two], axis=1) * rho[two]
    total = 0.0
    for g2 in np.unique(post):
        pair = np.zeros(n_first)
        np.add.at(pair, units_two, np.where(post == g2, delta[two], 0.0))
        total += abs(float(np.sum(weight * delta[one] * pair)))
    assert total > 1e-3


def test_4_6d_mutations_have_exact_moments_that_differ() -> None:
    rows, (weight, *_rest) = _pairs(COARSE)
    shipped = list(_moments(rows, rows.stratifier, rows.weights).values())
    unit = list(_moments(rows, rows.stratifier, weight[rows.unit]).values())
    assert unit == pytest.approx([0.0, 0.101613, 0.0, -0.101613], abs=1e-6)
    node_score = list(_moments(rows, rows.probabilities[:, 1], rows.weights).values())
    assert node_score != pytest.approx(shipped, abs=1e-4)
    # The bounded prefix at a lower bound of 0.25 binds on the L = 0 path (0.3 * 0.62): the
    # increment then reads min(M_k, 4) - M_{k-1} in place of M_k - M_{k-1}.
    rho, *_ = wl._ratio_parts(rows)
    earlier = rows.weights / weight[rows.unit]
    increment = np.minimum(earlier * rho, 1 / 0.25) - earlier
    clipped_moments: dict[float, float] = {}
    for k, p_, x in zip(np.round(rows.stratifier, 9), weight[rows.unit], increment, strict=True):
        clipped_moments[float(k)] = clipped_moments.get(float(k), 0.0) + float(p_ * x)
    clipped = list(dict(sorted(clipped_moments.items())).values())
    assert clipped != pytest.approx(shipped, abs=1e-4)
    # At the truth the shipped form is 0 and the post-label stratifier is not.
    truth, _ = _pairs(G2)
    assert list(_moments(truth, truth.stratifier, truth.weights).values()) == pytest.approx(
        [0.0, 0.0, 0.0, 0.0], abs=1e-12
    )
    rho, *_ = wl._ratio_parts(truth)
    post = truth.stratifier / np.max(truth.ratios, axis=1) * rho
    assert list(_moments(truth, post, truth.weights).values()) == pytest.approx(
        [-1.0, 0.15, 0.10, 0.35, 0.40], abs=1e-9
    )


def test_4_2_follower_rows_make_the_member_nonzero_and_all_rows_do_not() -> None:
    """The true node-2 propensity reads ``A1``; the learner reads ``L`` alone and is calibrated
    over every row at risk. On the followers the exact mean is not 0; on every row it is."""
    g2 = {(0, 0): 0.2, (0, 1): 0.6, (1, 0): 0.4, (1, 1): 0.8}
    rows_ = []
    for level, a1, a2 in itertools.product((0, 1), (0, 1), (0, 1)):
        p = 0.5 * (G1[level] if a1 else 1 - G1[level])
        p *= g2[(level, a1)] if a2 else 1 - g2[(level, a1)]
        rows_.append((p, level, a1, a2))
    p = np.array([r[0] for r in rows_])
    level = np.array([r[1] for r in rows_])
    a1 = np.array([r[2] for r in rows_])
    a2 = np.array([r[3] for r in rows_]).astype(float)

    def pooled(value: int) -> float:
        weights = [0.5 * (G1[value] if a else 1 - G1[value]) for a in (0, 1)]
        return float(np.dot(weights, [g2[(value, a)] for a in (0, 1)]) / sum(weights))

    s = np.array([pooled(v) for v in level])
    followers = a1 == 1
    on_followers = float(np.sum(p[followers] * (a2[followers] / s[followers] - 1.0)))
    everywhere = {v: float(np.sum((p * (a2 / s - 1.0))[level == v])) for v in (0, 1)}
    assert abs(on_followers) > 0.01
    assert everywhere == pytest.approx({0: 0.0, 1: 0.0}, abs=1e-12)


def test_4_4_policy_weight_changes_the_exact_moment() -> None:
    """A miscalibrated binary node whose policy probability of arm 1 varies within the one
    group of the score: the weighted arm member and the mutation dropping ``q`` differ."""
    # Two strata with one score 0.5; true propensities 0.3 and 0.7; q = (0.9, 0.1).
    p_stratum, truth, q = np.array([0.5, 0.5]), np.array([0.3, 0.7]), np.array([0.9, 0.1])
    s = 0.5
    weighted = float(np.sum(p_stratum * q * (truth / s - 1.0)))
    unweighted = float(np.sum(p_stratum * (truth / s - 1.0)))
    assert weighted == pytest.approx(-0.16)
    assert unweighted == pytest.approx(0.0)
    assert weighted != pytest.approx(unweighted)


def test_4_5_tilt_member_mean_variance_and_its_mutation() -> None:
    """The tilt ``delta_A / (delta g + 1 - g)`` on a miscalibrated node, its exact mean
    against the mutation ``D / g``, and the null variances on a correct node."""
    delta = 2.0
    g_hat, g_true = 0.5, 0.7
    s_tilde = delta * g_hat + 1 - g_hat
    tilt = g_true * delta / s_tilde + (1 - g_true) / s_tilde - 1.0
    plain = g_true / g_hat - 1.0
    assert tilt == pytest.approx((delta - 1) * (g_true - g_hat) / s_tilde)
    assert tilt != pytest.approx(plain)
    g = np.array([0.2, 0.5, 0.9])
    rows = wl.RatioRows(
        label=np.zeros(3, dtype=np.int64),
        probabilities=np.column_stack([1 - g, g]),
        ratios=np.column_stack([1.0, delta])[None, 0, :]
        / (delta * g + 1 - g)[:, None]
        * np.ones((3, 2)),
        weights=np.ones(3),
        stratifier=delta * g + 1 - g,
        unit=np.arange(3),
        cluster=None,
        clipped=np.zeros(3, dtype=bool),
    )
    _, variance, _, _ = wl._ratio_parts(rows)
    expected = (delta - 1) ** 2 * g * (1 - g) / (delta * g + 1 - g) ** 2
    assert variance == pytest.approx(expected)
    plain_rows = wl.RatioRows(
        label=np.zeros(3, dtype=np.int64),
        probabilities=np.column_stack([1 - g, g]),
        ratios=wl.bernoulli_law(g)[1],
        weights=np.ones(3),
        stratifier=g,
        unit=np.arange(3),
        cluster=None,
        clipped=np.zeros(3, dtype=bool),
    )
    assert wl._ratio_parts(plain_rows)[1] == pytest.approx((1 - g) / g)


def test_4_7_composite_factor_mutation_differs_with_a_competing_hazard() -> None:
    """On eliminating data the censoring member reads the censoring factor alone. With a
    nonzero competing hazard, reading the composite (censoring times competing) as the score
    of the retention label has a different exact mean."""
    c, k = 0.8, 0.9  # P(retained), P(no competing event | retained)
    alone = c / c - 1.0
    composite = c / (c * k) - 1.0
    assert alone == 0.0 and composite == pytest.approx(1 / 0.9 - 1)


def test_ratio_member_matches_part_a_on_bernoulli_rows() -> None:
    """The general ratio member on ``D / s`` reads Part A's statistic and variance."""
    rng = np.random.default_rng(3)
    s = rng.uniform(0.1, 0.9, 600)
    d = (rng.random(600) < s).astype(float)
    p, r = wl.bernoulli_law(s)
    rows = wl.RatioRows(
        label=d.astype(np.int64),
        probabilities=p,
        ratios=r,
        weights=np.ones(600),
        stratifier=s,
        unit=np.arange(600),
        cluster=None,
        clipped=np.zeros(600, dtype=bool),
    )
    general = wl.ratio_member("x", "propensity", "1", "declared", rows, bound=(0, 1), seed=1)
    part_a = member(
        "x", "propensity", "1", "declared", d, s, np.ones(600), None, bound=(0, 1),
        clipped=np.zeros(600, dtype=bool), seed=1,
    )  # fmt: skip
    assert general.statistic == pytest.approx(part_a.statistic, rel=0.2)
    assert general.tested and part_a.tested
    assert 0.0 < general.p_value <= 1.0


def test_ratio_member_redraw_has_its_nominal_size_on_a_declared_law() -> None:
    """The independent redraw on a correct categorical law: p-values are roughly uniform."""
    rng = np.random.default_rng(11)
    p_values = []
    for _ in range(60):
        g = rng.dirichlet([2.0, 2.0, 2.0], size=300)
        cum = np.cumsum(g, axis=1)
        label = np.sum(rng.random(300)[:, None] >= cum[:, :-1], axis=1)
        factors = np.array([1.0, 2.0, 0.5])
        denominator = g @ factors
        rows = wl.RatioRows(
            label=label.astype(np.int64),
            probabilities=g,
            ratios=factors[None, :] / denominator[:, None],
            weights=np.ones(300),
            stratifier=denominator,
            unit=np.arange(300),
            cluster=None,
            clipped=np.zeros(300, dtype=bool),
        )
        test = wl.ratio_member(
            "t", "propensity", "tilt", "declared", rows, bound=(0, 1), seed=int(rng.integers(1e9)),
            draws=200,
        )  # fmt: skip
        p_values.append(test.p_value)
    assert 0.2 < float(np.mean(p_values)) < 0.8


def test_a_contradicted_label_is_a_finding_with_p_zero() -> None:
    s = np.full(200, 0.5)
    s[0] = 0.0
    d = np.zeros(200, dtype=np.int64)
    d[0] = 1
    d[1:100] = 1
    p, r = wl.bernoulli_law(s)
    rows = wl.RatioRows(
        label=d, probabilities=p, ratios=r, weights=np.ones(200), stratifier=s,
        unit=np.arange(200), cluster=None, clipped=np.zeros(200, dtype=bool),
    )  # fmt: skip
    test = wl.ratio_member("x", "cumulative", "r", "declared", rows, bound=(0, 1), seed=1)
    assert test.contradictions == 1 and test.p_value == 0.0 and test.finding


# ---------------------------------------------------------------------- real fits


def _study(**design: Any) -> CausalStudy:
    frame, _ = make_longitudinal(n=400, seed=12)
    return CausalStudy(
        frame,
        design=LongitudinalTreatment(
            outcome="Y",
            treatment=["A1", "A2"],
            baseline=["W1", "W2"],
            time_varying=[[], ["L2"]],
            censoring=["C1", "C2"],
            **design,
        ),
    )


_SETTINGS: dict[str, Any] = {
    "outcome_learner": LogisticRegression(max_iter=1000),
    "pseudo_learner": LinearRegression(),
    "treatment_learner": LogisticRegression(max_iter=1000),
    "censoring_learner": LogisticRegression(max_iter=1000),
    "n_folds": 2,
    "random_state": 5,
    "simultaneous": False,
}

_CACHE: dict[str, Any] = {}


def _fit(name: str) -> Any:
    if name in _CACHE:
        return _CACHE[name]
    from cleverly.longitudinal import DynamicRegimen

    plans: dict[str, Any] = {"always": 1, "never": 0}
    options = dict(_SETTINGS)
    if name == "dynamic":
        plans["rule"] = DynamicRegimen(
            "rule",
            (1, lambda history: (np.asarray(history["L2"], dtype=float) > 0).astype(int)),
            rule_kind="known",
        )
    elif name == "sdr":
        options["method"] = "sdr"
    elif name == "in_sample":
        options["cross_fit"] = False
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        _CACHE[name] = _study().identify(RegimeMean(plans)).estimate(**options)
    return _CACHE[name]


def test_4_3_dynamic_arms_partition_the_followers_and_identical_rows_share_a_member() -> None:
    fit = _fit("dynamic")
    reading = inverse_weight_calibration(fit, random_state=1)
    names = [test.name for test in reading.tests]
    assert "treatment[1] arm 1 (always, rule)" in names
    assert "treatment[1] arm 0 (never)" in names
    rule = [n for n in names if n.startswith("treatment[2]") and "rule" in n]
    assert len(rule) >= 1
    # The rule's arm members at node 2 partition its followers.
    from cleverly.validation._weight_longitudinal import _plans

    plan = next(p for p in _plans(fit) if p.label == "rule")
    at_risk = plan.masks(fit.data).at_risk(2) & (np.asarray(fit.data.weights) > 0)
    tested = sum(
        sum(g.n for g in test.groups) + test.boundary
        for test in reading.tests
        if test.name.startswith("treatment[2] arm") and "rule" in test.name
    )
    assert tested == int(at_risk.sum())


def test_4_6c_cumulative_weight_matches_the_fit_on_followers() -> None:
    """``M`` after each node equals ``numerator / cumulative_unbounded`` on the followers of an
    untrimmed, non-tilt fit."""
    fit = _fit("dynamic")
    for plan in wl._plans(fit):
        rows, _, _ = wl.cumulative_rows(fit, plan)
        rebuilt = np.ones(fit.data.n)
        rho, *_ = wl._ratio_parts(rows)
        for unit, value in zip(rows.unit, rho, strict=True):
            rebuilt[unit] *= value
        record = next(f for f in fit.fits.values() if f.regimen.label == plan.label)
        masks = plan.masks(fit.data)
        last = fit.data.n_times
        followers = (
            masks.followed[:, last] & masks.uncensored[:, last] & masks.event_free[:, last - 1]
        )
        expected = 1.0 / np.asarray(record.cumulative_unbounded)[:, last - 1]
        assert rebuilt[followers] == pytest.approx(expected[followers], rel=1e-10)


def test_4_9_family_is_label_free_and_excludes_untested_members() -> None:
    fit = _fit("sdr")
    statistics = wl.longitudinal_members(fit, slopes=3, seed=1)
    eligibility = wl.longitudinal_members(fit, slopes=3, statistics=False)
    assert statistics.family_size == eligibility.family_size
    assert statistics.family_size == 3 + len(statistics.tested)
    in_sample = wl.longitudinal_members(_fit("in_sample"), slopes=0, statistics=False)
    assert not in_sample.tested
    assert all(test.omission == wl.IW_LONGITUDINAL_IN_SAMPLE for test in in_sample.tests)


def test_learners_and_nuisance_models_share_the_reading_and_family() -> None:
    fit = _fit("sdr")
    report = fit.diagnostics.nuisance_models()
    reading = report.weight_calibration
    assert reading is not None and reading.tested
    check = next(
        c for c in fit.diagnostics.learners(checks=("calibration",)).checks
        if c.name == "calibration"
    )  # fmt: skip
    assert check.values["family_size"] == reading.family_size
    first = reading.tested[0]
    assert check.values[f"{first.name}_iw_p"] == first.p_value
    standalone = inverse_weight_calibration(fit)
    assert [t.p_value for t in standalone.tests] == [t.p_value for t in reading.tests]


def test_4_11_sdr_members_read_the_fold_mechanisms_on_held_out_rows() -> None:
    fit = _fit("sdr")
    scores = wl._Scores(fit)
    assert scores.folds
    altered = []
    for fold in fit.fold_mechanisms:
        mechanism = SimpleNamespace(
            treatment=tuple(
                {k: np.full(fit.data.n, 0.123) for k in node} for node in fold.mechanism.treatment
            )
        )
        altered.append(SimpleNamespace(mechanism=mechanism))
    scores.folds = tuple(altered)
    assert np.all(scores.arm(1, "always") == 0.123)


def test_4_8_refusals() -> None:
    from cleverly.validation._weight_refusals import weight_tools_refusal

    def stand_in(method: str) -> Any:
        return SimpleNamespace(
            assessment_family="longitudinal",
            fitted_method=method,
            config=SimpleNamespace(estimator=method, parameter_axis=None),
            data=SimpleNamespace(),
            nuisance=SimpleNamespace(riesz=None),
        )

    assert weight_tools_refusal(stand_in("tmle")) is None
    gcomp = weight_tools_refusal(stand_in("gcomp"))
    assert gcomp is not None and gcomp.reason is RefusalReason.INVALID_DECLARATION
    ipw = weight_tools_refusal(stand_in("ipw"))
    assert ipw is not None and ipw.reason is RefusalReason.API_REDIRECTION


def test_4_8_direct_riesz_longitudinal_fit_is_redirected() -> None:
    from tests.unit._capability_sweep_support import KINDS

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        fit = KINDS["riesz:direct-regimen-dynamic"].build()
    with pytest.raises(CapabilityError) as caught:
        inverse_weight_calibration(fit)
    assert caught.value.refusal.reason is RefusalReason.API_REDIRECTION
    assert "representer_frame()" in caught.value.refusal.alternative
    report = fit.diagnostics.nuisance_models()
    assert report.weight_calibration is None
    assert "direct riesz_tmle" in (report.weight_calibration_omission or "")
