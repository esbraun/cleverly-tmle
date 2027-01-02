"""The inverse-weight calibration of longitudinal fits (roadmap X132, Part B).

Each test that can be blind at the truth carries an exact enumerated value: the review's
two-node law (plan B sec. 4, ``review-B1/witness_cumulative.py``) is enumerated as one unit per
path with the path's probability as its observation weight, so a weighted group sum of the
pairs is the exact expected moment.
"""

from __future__ import annotations

import itertools
import warnings
from dataclasses import replace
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


@pytest.mark.parametrize("name", ["dynamic", "sdr"])
def test_4_6c_cumulative_weight_matches_the_fit_on_followers(name: str) -> None:
    """``M`` after each node equals ``numerator / cumulative_unbounded`` on the followers of an
    untrimmed, non-tilt fit, LTMLE's and SDR's."""
    fit = _fit(name)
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


def _family_with_labels(monkeypatch: pytest.MonkeyPatch, fit: Any, relabel: Any) -> int:
    """The family size when every member's labels are replaced by ``relabel(labels)``."""
    real_member, real_ratio = wl.member, wl.ratio_member

    def spy_member(name: str, mechanism: str, level: str, role: str, d: Any, *rest: Any,
                   **options: Any) -> Any:  # fmt: skip
        return real_member(name, mechanism, level, role, relabel(np.asarray(d)), *rest, **options)

    def spy_ratio(name: str, mechanism: str, level: str, role: str, rows: Any,
                  **options: Any) -> Any:  # fmt: skip
        labels = relabel(np.asarray(rows.label)).astype(np.int64)
        labels = np.minimum(labels, rows.probabilities.shape[1] - 1)
        return real_ratio(name, mechanism, level, role, replace(rows, label=labels), **options)

    with monkeypatch.context() as patch:
        patch.setattr(wl, "member", spy_member)
        patch.setattr(wl, "ratio_member", spy_ratio)
        return int(wl.longitudinal_members(fit, slopes=3, statistics=False).family_size)


def test_4_9_family_is_label_free_and_excludes_untested_members(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fit = _fit("sdr")
    statistics = wl.longitudinal_members(fit, slopes=3, seed=1)
    assert statistics.family_size == 3 + len(statistics.tested)
    # The family does not read the labels: permuted, all-zero or all-one labels (scores fixed)
    # leave its size unchanged.
    rng = np.random.default_rng(0)
    for relabel in (rng.permutation, np.zeros_like, np.ones_like):
        assert _family_with_labels(monkeypatch, fit, relabel) == statistics.family_size
    in_sample = wl.longitudinal_members(_fit("in_sample"), slopes=0, statistics=False)
    assert not in_sample.tested
    assert all(test.omission == wl.IW_LONGITUDINAL_IN_SAMPLE for test in in_sample.tests)


def test_4_9_in_sample_fit_tests_its_declared_nodes() -> None:
    """In sample, a declared treatment mechanism is tested; the learned censoring is not."""
    from cleverly.longitudinal import LTMLE

    frame, _ = make_longitudinal(n=400, seed=12)
    declared = np.full((len(frame), 2), 0.5)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        fit = LTMLE(
            {"always": 1, "never": 0},
            outcome_learner=LinearRegression(),
            censoring_learner=LogisticRegression(max_iter=1000),
            n_folds=1,
            random_state=5,
        ).fit(
            frame,
            outcome="Y",
            treatment=["A1", "A2"],
            baseline=["W1", "W2"],
            time_varying=[[], ["L2"]],
            censoring=["C1", "C2"],
            treatment_probabilities=declared,
        )
    reading = wl.longitudinal_members(fit, slopes=0, seed=1)
    treatment = [t for t in reading.tests if t.name.startswith("treatment[")]
    censoring = [t for t in reading.tests if t.name.startswith("censoring[")]
    assert treatment and all(t.tested and t.role == "declared" for t in treatment)
    assert censoring and not any(t.tested for t in censoring)
    assert reading.family_size == len(treatment)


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
    """Each outer fold's own mechanism is read on that fold's held-out rows: a distinct
    constant per fold lands on exactly that fold's rows."""
    fit = _fit("sdr")
    scores = wl._Scores(fit)
    assert len(scores.folds) > 1
    constants = [0.1 + 0.1 * k for k in range(len(scores.folds))]
    altered = []
    for fold, value in zip(fit.fold_mechanisms, constants, strict=True):
        mechanism = SimpleNamespace(
            treatment=tuple(
                {k: np.full(fit.data.n, value) for k in node} for node in fold.mechanism.treatment
            )
        )
        altered.append(SimpleNamespace(mechanism=mechanism))
    scores.folds = tuple(altered)
    stitched = scores.arm(1, "always")
    covered = np.zeros(fit.data.n, dtype=bool)
    for (_, held), value in zip(fit.folds, constants, strict=True):
        held = np.asarray(held)
        assert np.all(stitched[held] == value)
        covered[held] = True
    assert covered.all()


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


# ------------------------------------------------- each path's member inputs (plan B sec. 4.7)

_KIND_FITS: dict[str, Any] = {}


def _kind_fit(kind: str) -> Any:
    from tests.unit._capability_sweep_support import KINDS

    if kind not in _KIND_FITS:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            _KIND_FITS[kind] = KINDS[kind].build()
    return _KIND_FITS[kind]


def _captured(monkeypatch: pytest.MonkeyPatch, fit: Any) -> tuple[Any, dict[str, Any]]:
    """The reading of ``fit``, and the inputs each member was built from, by member name."""
    calls: dict[str, Any] = {}
    real_member, real_ratio = wl.member, wl.ratio_member

    def spy_member(name: str, mechanism: str, level: str, role: str, d: Any, s: Any, w: Any,
                   *rest: Any, **options: Any) -> Any:  # fmt: skip
        calls[name] = SimpleNamespace(
            mechanism=mechanism, role=role, d=np.asarray(d, dtype=float),
            s=np.asarray(s, dtype=float), w=np.asarray(w, dtype=float),
        )  # fmt: skip
        return real_member(name, mechanism, level, role, d, s, w, *rest, **options)

    def spy_ratio(name: str, mechanism: str, level: str, role: str, rows: Any,
                  **options: Any) -> Any:  # fmt: skip
        calls[name] = SimpleNamespace(mechanism=mechanism, role=role, rows=rows)
        return real_ratio(name, mechanism, level, role, rows, **options)

    with monkeypatch.context() as patch:
        patch.setattr(wl, "member", spy_member)
        patch.setattr(wl, "ratio_member", spy_ratio)
        reading = wl.longitudinal_members(fit, slopes=0, seed=1)
    return reading, calls


def _node_model(fit: Any, name: str) -> tuple[Any, Any, Any]:
    """The history test's ``(rows, labels, probabilities)`` of ``name``, each on its rows."""
    from cleverly.validation._learner_longitudinal import node_models

    (model,) = [m for m in node_models(fit) if m.name == name]
    rows = np.asarray(model.rows, dtype=bool)
    labels, probabilities = np.asarray(model.labels), np.asarray(model.probabilities, dtype=float)
    if labels.shape[0] == rows.size:
        labels = labels[rows]
    if probabilities.shape[0] == rows.size:
        probabilities = probabilities[rows]
    return rows, labels, probabilities


def test_4_4_policy_members_carry_the_policy_weight(monkeypatch: pytest.MonkeyPatch) -> None:
    """A known stochastic policy (0.2, 0.3, 0.5) over three arms: each arm member's weight is
    the policy's probability of that arm (the mutation dropping it gives 1), its labels and
    scores the node's own, on every row at risk; the static plan reads its followers."""
    from tests.unit._capability_sweep_support import _categorical_frame

    fit = _kind_fit("stochastic_categorical")
    frame = _categorical_frame(3)
    a1, a2 = frame["A1"].to_numpy(), frame["A2"].to_numpy()
    _, calls = _captured(monkeypatch, fit)
    policy = (0.2, 0.3, 0.5)
    for t, codes in ((1, a1), (2, a2)):
        _, _, g = _node_model(fit, f"treatment[t={t}]")
        assert g.shape == (len(frame), 3)
        for arm in range(3):
            built = calls[f"treatment[{t}] arm {arm} (tilted)"]
            np.testing.assert_allclose(built.w, policy[arm])
            np.testing.assert_array_equal(built.d, (codes == arm).astype(float))
            np.testing.assert_allclose(built.s, g[:, arm], rtol=1e-12)
    low_1 = calls["treatment[1] arm 0 (low)"]
    np.testing.assert_allclose(low_1.w, 1.0)
    np.testing.assert_array_equal(low_1.d, (a1 == 0).astype(float))
    low_2 = calls["treatment[2] arm 0 (low)"]
    followers = a1 == 0
    np.testing.assert_array_equal(low_2.d, (a2[followers] == 0).astype(float))
    _, _, g2 = _node_model(fit, "treatment[t=2]")
    np.testing.assert_allclose(low_2.s, g2[followers, 0], rtol=1e-12)


def test_4_5_tilt_members_read_the_fitted_mechanism(monkeypatch: pytest.MonkeyPatch) -> None:
    """IPSI's odds tilt of 2: ratios ``(1, 2) / (2 g + 1 - g)`` on the node's labels and
    scores; the natural course's tilt of 1 is omitted with its reason (R-B11)."""
    fit = _kind_fit("ipsi")
    reading, calls = _captured(monkeypatch, fit)
    frame, _ = make_longitudinal(n=400, seed=12)
    rows1, labels1, g1 = _node_model(fit, "treatment[t=1]")
    built = calls["treatment[1] tilt (odds x2)"].rows
    assert rows1.all() and built.label.size == len(frame)
    np.testing.assert_array_equal(built.label, frame["A1"].to_numpy().astype(np.int64))
    np.testing.assert_array_equal(built.label, labels1)
    np.testing.assert_allclose(built.probabilities, g1, rtol=1e-12)
    expected = np.array([1.0, 2.0])[None, :] / (1.0 + g1[:, 1])[:, None]
    np.testing.assert_allclose(built.ratios, expected, rtol=1e-12)
    # The mutation D / g: its ratios differ from the tilt's on every row.
    assert not np.allclose(built.ratios[:, 1], 1.0 / g1[:, 1])
    assert any(wl.IW_TILT_ONE in text and "natural course" in text for text in reading.omissions)


def test_4_7_eliminating_fit_reads_the_censoring_factor_alone(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Death eliminated: the censoring member's score is the censoring factor alone, not the
    composite with the competing factor, and the competing member reads the competing labels
    and factor on the rows retained."""
    fit = _kind_fit("eliminated")
    _, calls = _captured(monkeypatch, fit)
    rows_c, labels_c, p_c = _node_model(fit, "censoring[t=1]")
    censoring = calls["censoring[1] retention"]
    assert rows_c.all()
    np.testing.assert_array_equal(censoring.d, labels_c.astype(float))
    np.testing.assert_allclose(censoring.s, p_c[:, 1], rtol=1e-12)
    composite = np.asarray(fit.mechanism.censoring_observed[0], dtype=float)
    assert np.max(np.abs(composite - censoring.s)) > 0.01
    rows_k, labels_k, p_k = _node_model(fit, "competing[t=1]")
    competing = calls["competing[1] retention"]
    assert competing.d.size == int(rows_k.sum()) < fit.data.n
    np.testing.assert_array_equal(competing.d, labels_k.astype(float))
    np.testing.assert_allclose(competing.s, p_k[:, 1], rtol=1e-12)
    # The swapped label (the retention indicator in place of the competing one) differs.
    assert not np.array_equal(competing.d, np.ones_like(competing.d))


def test_4_7_competing_members_stay_when_no_unit_is_censored(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """An eliminating fit with no loss to follow-up still divides by the competing factor, so
    each node keeps its competing member and the cumulative member steps through it, though
    every censoring factor is constant and has no member."""
    from cleverly.datasets import make_longitudinal_competing
    from cleverly.longitudinal import LTMLE
    from tests.unit._capability_sweep_support import LONGITUDINAL_COLUMNS, _longitudinal_settings

    frame, _ = make_longitudinal_competing(n=400, seed=5)
    stayed = (frame["C1"] == 1) & (frame["C2"].isna() | (frame["C2"] == 1))
    frame = frame.loc[stayed].reset_index(drop=True)
    columns = {**LONGITUDINAL_COLUMNS, "outcome": {"relapse": ("R1", "R2"), "death": ("D1", "D2")}}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        fit = LTMLE({"always": 1, "never": 0}, reference="never", **_longitudinal_settings()).fit(
            frame, eliminate=["death"], **columns
        )
    assert tuple(fit.mechanism.no_censoring_nodes) == (1, 2)
    _, calls = _captured(monkeypatch, fit)
    assert not any(name.startswith("censoring[") for name in calls)
    for t in (1, 2):
        rows_k, labels_k, p_k = _node_model(fit, f"competing[t={t}]")
        competing = calls[f"competing[{t}] retention"]
        # The member reads the regimens' followers through node t (always or never), the
        # history test every row at risk.
        treated = frame[[f"A{s}" for s in range(1, t + 1)]].to_numpy()
        follows = (treated == treated[:, :1]).all(axis=1)[rows_k]
        assert 0 < competing.d.size == int(follows.sum())
        np.testing.assert_array_equal(competing.d, labels_k[follows].astype(float))
        np.testing.assert_allclose(competing.s, p_k[follows, 1], rtol=1e-12)
        assert competing.d.min() == 0.0  # deaths at the node: a nonzero witness
    # Each regimen's cumulative member steps through treatment and competing at both nodes.
    steps: list[int] = []
    real_step = wl.PairBuilder.step

    def spy_step(self: Any, rows: Any, label: Any, p: Any, r: Any, t: int) -> None:
        steps.append(t)
        real_step(self, rows, label, p, r, t)

    with monkeypatch.context() as patch:
        patch.setattr(wl.PairBuilder, "step", spy_step)
        reading = wl.longitudinal_members(fit, slopes=0, seed=1)
    assert sorted(steps) == [1, 1, 1, 1, 2, 2, 2, 2]
    assert sum(test.name.startswith("cumulative") for test in reading.tests) == 2


def test_4_8_collaborative_members_read_each_arms_selection(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A collaborative fit's members read each arm's selected model (never the stitched
    ``treatment_observed``), carry numbers only, and name the horizon they read (R-B4)."""
    fit = _kind_fit("survival_ctmle")
    assert fit.selection is not None
    reading, calls = _captured(monkeypatch, fit)
    horizon = max(fit.config.horizons) if fit.config.horizons else fit.data.n_times
    assert reading.tests and not reading.tested
    assert all(test.name.endswith(f" at horizon {horizon}") for test in reading.tests)
    assert all(test.role == "collaborative_working_model" for test in reading.tests)
    for arm, label in ((0, "a0"), (1, "a1")):
        built = calls[f"treatment[1] arm {arm} ({label}) at horizon {horizon}"]
        selected = np.asarray(fit.mechanism.treatment[0][label], dtype=float)
        np.testing.assert_allclose(built.s, selected, rtol=1e-12)
    stitched = np.asarray(fit.mechanism.treatment_observed[0], dtype=float)
    a0 = calls[f"treatment[1] arm 0 (a0) at horizon {horizon}"]
    assert np.max(np.abs(a0.s - stitched[:, 0])) > 0.01


def test_clustered_cumulative_variance_adds_only_cross_unit_products() -> None:
    """Two units of one cluster, two steps each, one group: the clustered term is the products
    of the two units' terms, without either unit's own cross-step product, which the null leaves
    out because a unit's steps are martingale differences. Keeping it (the mutation) differs."""
    x = np.array([0.9, 0.8, 0.7, -0.4])  # unit 0's two steps, then unit 1's
    code = np.zeros(4, dtype=np.int64)
    clusters = np.zeros(4, dtype=np.int64)
    units = np.array([0, 0, 1, 1])
    term = wl.cluster_cross_products(x, code, clusters, units, 1)
    a, b = x[:2].sum(), x[2:].sum()
    np.testing.assert_allclose(term, [[2.0 * a * b]], rtol=1e-12)
    kept = x.sum() ** 2 - np.sum(x**2)  # the mutation: each unit's own cross-step product kept
    assert abs(kept - term[0, 0]) > 0.1
    # Two clusters of one unit each: no cross-unit product at all.
    alone = wl.cluster_cross_products(x, code, units, units, 1)
    np.testing.assert_allclose(alone, [[0.0]], atol=1e-15)


def test_a_cross_fitted_fit_cuts_every_learned_group_within_folds(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Every estimated member of a 2-fold fit keys its bins on a fold, and the per-node
    members' folds are the units' own: a reading that drops or misaligns them fails here."""
    from cleverly.validation import _weight_calibration as iw
    from cleverly.validation import _weight_longitudinal as wl

    fit = _fit("static")
    seen: list[Any] = []
    original = iw.fold_key

    def spy(value: Any, fold: Any) -> Any:
        seen.append(fold)
        return original(value, fold)

    monkeypatch.setattr(iw, "fold_key", spy)
    monkeypatch.setattr(wl, "fold_key", spy)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        reading = inverse_weight_calibration(fit)
    assert reading.evaluation != "in_sample"
    assert seen and all(fold is not None for fold in seen)
    units = set(np.unique(np.asarray(fit.folds.assignment)))
    assert all(set(np.unique(fold)) <= units for fold in seen)


def _visit_fit(method: str, folds: int, case: str) -> Any:
    import pandas as pd

    from cleverly.interventions import JointPolicy, ModifiedPolicy, Shift, Stochastic
    from cleverly.longitudinal import LTMLE, SDR, DynamicRegimen

    rng = np.random.default_rng(0)
    n = 180
    d = pd.DataFrame(
        {"W": rng.normal(size=n), "A": rng.integers(0, 2, n), "F": rng.integers(0, 2, n)}
    )
    d["D"] = rng.normal(size=n) + 0.3 * d.W
    d["Y"] = d.A + d.D + rng.normal(size=n)
    d["E"] = rng.normal(size=n)
    keep = ModifiedPolicy("keep", apply=lambda a, h: np.asarray(a), policy_kind="known")
    zero = ModifiedPolicy("zero", apply=lambda a, h: np.zeros_like(a), policy_kind="known")
    draw = Stochastic(lambda h: np.tile([0.5, 0.5], (len(h), 1)), "draw", density_kind="known")
    shift = Shift(0.2, cap=None)
    joint = JointPolicy("joint", {"D": shift}, policy_kind="known")
    cases: dict[str, Any] = {
        "dose": ((shift,), ["D"]),
        "move": ((zero, keep), ["A", "F"]),
        "map": ((keep, shift), ["A", "D"]),
        "draw": ((draw, shift), ["A", "D"]),
        "fixed": ((1, shift), ["A", "D"]),
        "reverse": ((shift, keep), ["D", "A"]),
        "density": ((keep, joint), ["A", ["F", "D"]]),
        "classifier": ((keep, joint), ["A", ["F", "D"]]),
        "identity": ((keep, keep), ["A", "F"]),
        "zero": ((keep, zero), ["A", "F"]),
        "cells_first": ((joint, keep, shift), [["F", "D"], "A", "E"]),
    }
    plan, treatment = cases[case]
    dose = case not in ("identity", "zero", "move")
    classifier = case == "classifier"
    estimator = LTMLE if method == "ltmle" else SDR
    return estimator(
        [DynamicRegimen("q", plan)],
        outcome_learner=LinearRegression(),
        pseudo_learner=LinearRegression(),
        treatment_learner=LogisticRegression(),
        n_folds=folds,
        q_bounds=(-8.0, 9.0),
        random_state=0,
        simultaneous=False,
        ratio="classifier" if classifier else "density",
        density_bins=8 if dose and not classifier else None,
    ).fit(
        d,
        outcome="Y",
        treatment=treatment,
        baseline=["W"],
        continuous_treatment=(["D", "E"] if "E" in treatment else ["D"]) if dose else [],
    )


@pytest.mark.parametrize("method", ["ltmle", "sdr"])
@pytest.mark.parametrize("folds", [1, 4])
@pytest.mark.parametrize(
    "case", ["map", "draw", "fixed", "reverse", "density", "classifier", "identity", "zero"]
)
def test_cumulative_visits(
    monkeypatch: pytest.MonkeyPatch, method: str, folds: int, case: str
) -> None:
    result = _visit_fit(method, folds, case)
    categorical = case in ("identity", "zero")
    if not categorical:
        monkeypatch.setattr(wl, "cumulative_rows", lambda *args: pytest.fail("missing law"))
    reading = wl.longitudinal_members(result, slopes=0, statistics=categorical)
    (cumulative,) = (x for x in reading.tests if x.mechanism == "cumulative")
    cells = [x.level for x in reading.tests if x.level.startswith("cell ")]
    assert sorted(cells) == (["cell 0", "cell 1"] if case == "density" else [])
    if categorical:
        assert cumulative.omission == wl.IW_MTP
        if case == "identity":
            assert not cumulative.groups
        else:
            assert any(abs(g.moment) > 1e-8 for g in cumulative.groups)
    else:
        assert cumulative.omission == (wl.IW_MIXED_NODE if cells else wl.IW_CONTINUOUS_NODE)
        assert not cumulative.groups
    if case == "map":
        result.diagnostics.learners(checks=("calibration",))
        result.diagnostics.nuisance_models()
        result.diagnostics.run_all()


@pytest.mark.parametrize("tilt", [True, False])
def test_missing_matrix_after_map(monkeypatch: pytest.MonkeyPatch, tilt: bool) -> None:
    result = _visit_fit("ltmle", 1, "identity")
    plan = wl._plans(result)[0]
    if tilt:
        monkeypatch.setattr(type(plan), "is_tilt_node", lambda self, t: t == 2)
        monkeypatch.setattr(type(plan), "tilt_factors", lambda self, t: np.array([1.0, 2.0]))
    original = wl._Scores.matrix
    monkeypatch.setattr(
        wl._Scores,
        "matrix",
        lambda self, t: original(self, t) if t == 1 else np.empty((result.data.n, 0)),
    )
    monkeypatch.setattr(wl, "cumulative_rows", lambda *args: pytest.fail("missing matrix"))
    reading = wl.longitudinal_members(result, slopes=0, statistics=False)
    (cumulative,) = (x for x in reading.tests if x.mechanism == "cumulative")
    assert cumulative.omission == wl.IW_NO_LEVELS


@pytest.mark.parametrize("method", ["ltmle", "sdr"])
def test_one_dose_has_no_arm_member(method: str) -> None:
    result = _visit_fit(method, 1, "dose")
    reading = wl.longitudinal_members(result, slopes=0, statistics=False)
    (reason,) = (s for s in reading.omissions if "cumulative" in s)
    assert wl.IW_CONTINUOUS_NODE in reason


def test_identity_tilt_needs_no_matrix(monkeypatch: pytest.MonkeyPatch) -> None:
    result = _visit_fit("ltmle", 1, "move")
    plan = wl._plans(result)[0]
    monkeypatch.setattr(type(plan), "is_tilt_node", lambda self, t: t == 2)
    monkeypatch.setattr(type(plan), "tilt_factors", lambda self, t: np.ones(2))
    original = wl._Scores.matrix
    monkeypatch.setattr(
        wl._Scores,
        "matrix",
        lambda self, t: original(self, t) if t == 1 else np.empty((result.data.n, 0)),
    )
    reading = wl.longitudinal_members(result, slopes=0, statistics=True)
    assert any(wl.IW_TILT_ONE in reason for reason in reading.omissions)
    (product,) = (x for x in reading.tests if x.mechanism == "cumulative")
    assert product.omission == wl.IW_MTP
    assert any(abs(g.moment) > 1e-8 for g in product.groups)


def test_held_mixed_visit(monkeypatch: pytest.MonkeyPatch) -> None:
    # Isolate the reader's held branch on a visit with fitted, positive-mass cells.
    result = _visit_fit("ltmle", 1, "density")
    monkeypatch.setattr(type(result.data), "is_held_node", lambda self, t: t == 2)
    monkeypatch.setattr(wl, "_mixed_members", lambda *args: pytest.fail("held cell"))
    reading = wl.longitudinal_members(result, slopes=0, statistics=False)
    assert any(f"treatment[2] {wl.IW_HELD}" in reason for reason in reading.omissions)
    assert not any(x.level.startswith("cell ") for x in reading.tests)
    (product,) = (x for x in reading.tests if x.mechanism == "cumulative")
    assert product.omission == wl.IW_MTP


def test_the_first_missing_factor_gives_the_reason() -> None:
    result = _visit_fit("ltmle", 1, "cells_first")
    reading = wl.longitudinal_members(result, slopes=0, statistics=False)
    (cumulative,) = (x for x in reading.tests if x.mechanism == "cumulative")
    assert cumulative.omission == wl.IW_MIXED_NODE


@pytest.mark.parametrize("engine", ["LTMLE", "SDR"])
@pytest.mark.parametrize("cells", [2, 3])
def test_calibration_reads_the_cells_that_rows_with_weight_hold(
    monkeypatch: pytest.MonkeyPatch, engine: str, cells: int
) -> None:
    from tests.unit.test_learner_assessment_longitudinal import weightless_cell

    result = weightless_cell(engine, cells)
    rows = result.data.weights > 0
    flag = result.data.node_values(2)[rows, 0]
    # Cell 1 has no row with weight, so the fit gives it no column.
    held = [cell for cell in range(cells) if cell != 1]
    scores = result.mechanism.treatment_observed[1][rows]
    seen = []
    original = wl.member

    def capture(
        name: str,
        mechanism: str,
        level: str,
        role: str,
        d: Any,
        s: Any,
        w: Any,
        *args: Any,
        **kw: Any,
    ) -> Any:
        if "treatment[2] cell" in name:
            column = int(level.split()[-1])
            seen.append(column)
            np.testing.assert_array_equal(d, flag == held[column])
            np.testing.assert_array_equal(s, scores[:, column])
            np.testing.assert_array_equal(w, result.data.weights[rows])
        return original(name, mechanism, level, role, d, s, w, *args, **kw)

    monkeypatch.setattr(wl, "member", capture)
    reading = wl.longitudinal_members(result, slopes=2, statistics=False)
    members = [item for item in reading.tests if item.name.startswith("treatment[2] cell")]
    if cells == 2:
        # One cell is left: its probability is 1, and there is no factor to check.
        assert scores.shape[1] == 1
        assert seen == []
        assert members == []
        return
    assert seen == [0, 1]
    assert [item.name for item in members] == ["treatment[2] cell 0", "treatment[2] cell 1"]
    for column, item in enumerate(members):
        expected = np.sum(result.data.weights[rows] * scores[:, column])
        assert sum(group.n for group in item.groups) == rows.sum()
        assert sum(group.expected for group in item.groups) == pytest.approx(expected, rel=1e-12)
