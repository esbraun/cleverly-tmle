"""The null bands and p-values of ``covariate_balance`` on point fits (roadmap X132, Part A).

Each weighted SMD is tested against the null that the score is the treatment's law given the
covariates, by redraws of every row's treatment from the unclipped score (or a normal
reference centred at the plug-in null mean on clustered fits and above the work cap). This
module pins, by the numbers of X132 plan sec. 4:

* the influence curve against a numerical derivative (22), the spread term (23), the clustered
  form (24), the null-form scale by hand (28) and the clip (29), each with a nonzero witness
  and a deliberate-mutation control;
* the family, the level and the argument checks (25), the notes (26), the plot (27) and the
  declared functions (30);
* the redraw reference: exactness on an enumerated law, the p-value, the seeds, the draw and
  weight laws, the integer rule's agreement with the band, the memory budget, the work cap,
  the large-call fallback with its centre witness, and the stream tags (31).

Exact laws compare at ``ATOL = 1e-12`` relative to the law's scale, never at 0.
"""

from __future__ import annotations

import functools
import itertools
import tracemalloc
import warnings
from dataclasses import replace
from typing import Any

import numpy as np
import pandas as pd
import pytest
from scipy import stats
from sklearn.linear_model import LinearRegression, LogisticRegression

from cleverly.data import CausalData
from cleverly.datasets import make_binary_outcome, make_linear_ate, make_multi_arm
from cleverly.estimators import CTMLE, TMLE
from cleverly.sensitivity import CovariateBalance, covariate_balance
from cleverly.sensitivity import _balance_bands as bb
from cleverly.sensitivity import balance as balance_module
from cleverly.utils.random import recording_marks
from cleverly.validation import _weight_calibration as iw
from cleverly.validation._weight_refusals import weight_tools_refusal

#: Absolute tolerance of an exact identity, relative to the law's scale.
ATOL = 1e-12

#: How far dropping the spread term must move the null-form scale of the row with the
#: largest SMD on test 23's law (it moves it by about 0.0037 there).
SPREAD_FLOOR = 1e-3


# ---------------------------------------------------------------------------- helpers


def _logistic() -> LogisticRegression:
    return LogisticRegression(C=np.inf, solver="newton-cholesky", max_iter=1000, tol=1e-12)


def _quiet(build: Any) -> Any:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return build()


def _contrasts(arms: int, estimand: str) -> tuple[bb.Contrast, ...]:
    every = tuple(range(arms))
    if estimand == "ate":
        if arms == 2:
            return (bb.Contrast(1, (0,), None, every),)
        return tuple(bb.Contrast(a, tuple(b for b in every if b != a), None, every) for a in every)
    return tuple(
        bb.Contrast(a, (0,), a if estimand == "att" else 0, (a if estimand == "att" else 0,))
        for a in range(1, arms)
    )


def _random_law(
    n: int,
    arms: int,
    estimand: str = "ate",
    *,
    seed: int = 0,
    clip: tuple[float, float] | None = None,
    weighted: bool = True,
) -> tuple[bb.BalanceLayout, np.ndarray]:
    """A random layout whose treatment is drawn from its score, and the drawn treatment."""
    rng = np.random.default_rng(seed)
    w = rng.normal(size=(n, 2))
    linear = np.column_stack(
        [np.zeros(n)] + [0.6 * k * w[:, 0] + 0.4 * w[:, 1] for k in range(1, arms)]
    )
    score = np.exp(linear)
    score /= score.sum(axis=1, keepdims=True)
    clipped = score if clip is None else np.clip(score, *clip)
    base = rng.uniform(0.5, 2.0, n) if weighted else np.ones(n)
    treatment = (rng.random(n)[:, None] >= np.cumsum(score, axis=1)[:, :-1]).sum(axis=1)
    matrix = np.column_stack([w, w[:, 0] * w[:, 1]])
    lay = bb.layout(score, clipped, base, matrix, _contrasts(arms, estimand))
    return lay, treatment.astype(np.int8)


def _weight(lay: bb.BalanceLayout, i: int, a: int, focal: int | None) -> float:
    if focal is None:
        return float(lay.base[i] / lay.clipped[i, a])
    if a == focal:
        return float(lay.base[i])
    return float(lay.base[i] * lay.clipped[i, focal] / lay.clipped[i, a])


def _hand_smd(
    lay: bb.BalanceLayout,
    treatment: np.ndarray,
    contrast: bb.Contrast,
    *,
    spread: np.ndarray | None = None,
    weights: np.ndarray | None = None,
) -> np.ndarray:
    """One contrast's SMDs by plain sums; ``spread`` or ``weights`` held fixed when given."""
    x = lay.matrix
    omega = (
        np.array([_weight(lay, i, treatment[i], contrast.focal) for i in range(lay.n)])
        if weights is None
        else weights
    )
    group = treatment == contrast.group
    rest = np.isin(treatment, contrast.rest)
    mu_g = (omega[group] @ x[group]) / omega[group].sum()
    mu_r = (omega[rest] @ x[rest]) / omega[rest].sum()
    if spread is None:
        variances = []
        for arm in contrast.spread:
            b = lay.base[treatment == arm]
            v = x[treatment == arm]
            mean = (b @ v) / b.sum()
            variances.append((b @ (v - mean) ** 2) / (b.sum() - (b**2).sum() / b.sum()))
        spread = np.sqrt(np.mean(variances, axis=0))
    return (mu_g - mu_r) / spread


def _hand_influence(
    lay: bb.BalanceLayout,
    treatment: np.ndarray,
    contrast: bb.Contrast,
    *,
    spread_term: bool = True,
) -> np.ndarray:
    """``IF_i(a)`` for every row and arm, ``(n, K, p)``, the plug-in quantities held observed."""
    n, x, base = lay.n, lay.matrix, lay.base
    omega = np.array([_weight(lay, i, treatment[i], contrast.focal) for i in range(n)])
    group = treatment == contrast.group
    rest = np.isin(treatment, contrast.rest)
    d_g, d_r = omega[group].sum(), omega[rest].sum()
    mu_g = (omega[group] @ x[group]) / d_g
    mu_r = (omega[rest] @ x[rest]) / d_r
    parts = {}
    for arm in contrast.spread:
        b = base[treatment == arm]
        s1, s2 = b.sum(), (b**2).sum()
        mean = (b @ x[treatment == arm]) / s1
        variance = (b @ (x[treatment == arm] - mean) ** 2) / (s1 - s2 / s1)
        parts[arm] = (s1, s2, mean, variance)
    s = np.sqrt(np.mean([parts[arm][3] for arm in contrast.spread], axis=0))
    smd = (mu_g - mu_r) / s
    out = np.zeros((n, lay.arms, x.shape[1]))
    for i in range(n):
        for a in range(lay.arms):
            w = _weight(lay, i, a, contrast.focal)
            value = np.zeros(x.shape[1])
            if a == contrast.group:
                value += n * w * (x[i] - mu_g) / d_g
            if a in contrast.rest:
                value -= n * w * (x[i] - mu_r) / d_r
            value = value / s
            if spread_term and a in contrast.spread:
                s1, s2, mean, variance = parts[a]
                factor = 1.0 - 2.0 * base[i] / s1 + s2 / s1**2
                psi = n * base[i] * ((x[i] - mean) ** 2 - variance * factor) / (s1 - s2 / s1)
                value -= smd * (psi / (2.0 * s * len(contrast.spread))) / s
            out[i, a] = value
    return out


def _hand_se(lay: bb.BalanceLayout, influence: np.ndarray, cluster: Any = None) -> np.ndarray:
    """``sqrt(sum_i sum_a s_a (IF_i(a) - c_i)^2 [+ cross]) / n`` from an ``(n, K, p)`` IF."""
    n = lay.n
    centre = np.einsum("ia,iap->ip", lay.score, influence)
    total = np.einsum("ia,iap->p", lay.score, (influence - centre[:, None, :]) ** 2)
    return np.sqrt(total) / n, centre


def _fit(frame: pd.DataFrame | None = None, *, estimator: Any = None, **fit: Any) -> Any:
    frame = make_binary_outcome(n=600, seed=3)[0] if frame is None else frame
    estimator = (
        TMLE(
            outcome_learner=_logistic(),
            treatment_learner=_logistic(),
            n_folds=3,
            simultaneous=False,
            estimands=("ate",),
            random_state=0,
        )
        if estimator is None
        else estimator
    )
    return _quiet(lambda: estimator.fit(frame, outcome="Y", treatment="A", **fit).single())


def _linear(*, g_bounds: Any = "auto", estimands: tuple[str, ...] = ("ate",), **kw: Any) -> Any:
    return TMLE(
        outcome_learner=LinearRegression(),
        treatment_learner=_logistic(),
        n_folds=3,
        q_bounds=(-30.0, 30.0),
        g_bounds=g_bounds,
        simultaneous=False,
        estimands=estimands,
        random_state=kw.pop("random_state", 0),
        **kw,
    )


@functools.cache
def _binary_fit() -> Any:
    return _fit()


@functools.cache
def _clustered_fit(size: int = 10) -> Any:
    frame = make_binary_outcome(n=600, seed=3)[0]
    frame["team"] = np.arange(len(frame)) // size
    return _fit(frame, id="team")


@functools.cache
def _clipped_fit() -> Any:
    """Two arms with a bound that moves about a third of the rows."""
    frame = make_linear_ate(n=400, seed=2)[0]
    return _quiet(
        lambda: _linear(g_bounds=(0.4, 0.6)).fit(frame, outcome="Y", treatment="A").single()
    )


@functools.cache
def _weighted_clipped_fit() -> Any:
    frame = make_linear_ate(n=400, seed=2)[0]
    frame["w"] = np.random.default_rng(1).uniform(0.5, 2.0, len(frame))
    return _quiet(
        lambda: (
            _linear(g_bounds=(0.4, 0.6))
            .fit(frame, outcome="Y", treatment="A", weights="w")
            .single()
        )
    )


@functools.cache
def _three_arm_att_fit(bounds: Any = (0.25, 0.75)) -> Any:
    frame = make_multi_arm(n=400, seed=5)[0]
    return _quiet(
        lambda: (
            _linear(g_bounds=bounds, estimands=("att",))
            .fit(frame, outcome="Y", treatment="A")
            .single()
        )
    )


@functools.cache
def _declared_fit(wrong: bool = False) -> Any:
    """A fixed score: the data declare the treatment probabilities (a constant half when
    ``wrong``, while the treatment depends on the covariates)."""
    rng = np.random.default_rng(11)
    n = 500
    w1, w2 = rng.normal(size=n), rng.normal(size=n)
    p1 = 1.0 / (1.0 + np.exp(-(0.5 * w1 - 0.4 * w2)))
    frame = pd.DataFrame(
        {
            "W1": w1,
            "W2": w2,
            "A": (rng.random(n) < p1).astype(float),
            "p0": 0.5 if wrong else 1.0 - p1,
            "p1": 0.5 if wrong else p1,
        }
    )
    frame["Y"] = (rng.random(n) < 0.3 + 0.2 * frame["A"]).astype(float)
    estimator = TMLE(
        outcome_learner=_logistic(), cross_fit=False, estimands=("ate",), random_state=0
    )
    return _quiet(
        lambda: estimator.fit(
            frame,
            outcome="Y",
            treatment="A",
            covariates=["W1", "W2"],
            treatment_probabilities={0: "p0", 1: "p1"},
        ).single()
    )


def _row_ends(table: CovariateBalance) -> np.ndarray:
    return np.array([[row.smd_null_low, row.smd_null_high] for row in table.rows])


# ------------------------------------------------------------------ 22. the influence curve


@pytest.mark.parametrize(
    ("arms", "estimand"), [(2, "ate"), (3, "ate"), (2, "att"), (3, "att"), (2, "atc"), (3, "atc")]
)
def test_the_influence_curve_is_the_numerical_derivative(arms: int, estimand: str) -> None:
    """``IF_SMD`` equals ``n d SMD / d eps_i`` for a multiplicative perturbation of row ``i``'s
    data weight, by central differences, on a law with a nonzero SMD."""
    lay, treatment = _random_law(240, arms, estimand, seed=arms, clip=(0.1, 0.9))
    observed = bb.smd(lay, treatment)[0]
    assert np.max(np.abs(observed)) > 0.05
    influence = bb.influence(lay, treatment)
    eps = 1e-6
    for i in range(0, lay.n, 23):
        up, down = lay.base.copy(), lay.base.copy()
        up[i] *= 1 + eps
        down[i] *= 1 - eps
        plus = bb.smd(replace(lay, base=up), treatment)[0]
        minus = bb.smd(replace(lay, base=down), treatment)[0]
        derivative = lay.n * (plus - minus) / (2 * eps)
        np.testing.assert_allclose(influence[i], derivative, rtol=1e-5, atol=1e-6)


# ------------------------------------------------------------------ 23. the spread term


def test_the_spread_term_moves_the_scale_and_the_draws_recompute_the_spread() -> None:
    """The spread term vanishes at ``SMD = 0``; on a law with ``SMD != 0`` dropping it moves
    the null-form ``se``, and fixing the spread at its observed value in the draws moves the
    band (both deliberate-mutation controls)."""
    lay, treatment = _random_law(200, 2, seed=7, clip=(0.1, 0.9))
    contrast = lay.contrasts[0]
    observed = bb.smd(lay, treatment)[0]
    assert np.max(np.abs(observed)) > 0.1
    with_term = _hand_se(lay, _hand_influence(lay, treatment, contrast))[0]
    without = _hand_se(lay, _hand_influence(lay, treatment, contrast, spread_term=False))[0]
    form = bb.null_form(lay, treatment)
    np.testing.assert_allclose(form.se, with_term, rtol=1e-10)
    largest = int(np.argmax(np.abs(observed)))
    assert abs(without[largest] - with_term[largest]) > SPREAD_FLOOR

    draws = 400
    drawn = bb._smd_null_draws(lay, draws, bb.balance_stream(5))
    replay = bb._drawn_treatments(np.cumsum(lay.score, axis=1), draws, bb.balance_stream(5))
    spread = np.sqrt(
        np.mean(
            [
                (
                    lambda b, v: (
                        (b @ (v - (b @ v) / b.sum()) ** 2) / (b.sum() - (b**2).sum() / b.sum())
                    )
                )(lay.base[treatment == arm], lay.matrix[treatment == arm])
                for arm in contrast.spread
            ],
            axis=0,
        )
    )
    recomputed = np.array([_hand_smd(lay, t, contrast) for t in replay])
    fixed = np.array([_hand_smd(lay, t, contrast, spread=spread) for t in replay])
    np.testing.assert_allclose(drawn, recomputed, rtol=1e-9, atol=ATOL)
    rank = bb.band_rank(draws, 1)
    low, high = bb.band(drawn, rank)
    fixed_low, fixed_high = bb.band(fixed, rank)
    assert np.max(np.abs(low - fixed_low) + np.abs(high - fixed_high)) > 1e-4


# ------------------------------------------------------------------ 24. clustered reference


def test_the_clustered_variance_adds_the_within_cluster_products() -> None:
    """``se^2`` is the enumerated diagonal plus the cross-products of ``IF_i - c_i`` within
    clusters; dropping the products (the mutation) changes it where clusters correlate."""
    lay, treatment = _random_law(240, 2, seed=3, clip=(0.1, 0.9))
    contrast = lay.contrasts[0]
    cluster = np.arange(lay.n) // 6
    # Correlate treatment within clusters: every row takes its cluster's first arm.
    treatment = treatment[(cluster * 6)].astype(np.int8)
    influence = _hand_influence(lay, treatment, contrast)
    diagonal, centre = _hand_se(lay, influence)
    residual = influence[np.arange(lay.n), treatment] - centre
    cross = np.zeros(residual.shape[1])
    for c in np.unique(cluster):
        members = np.flatnonzero(cluster == c)
        for i, j in itertools.permutations(members, 2):
            cross += residual[i] * residual[j]
    expected = np.sqrt((diagonal * lay.n) ** 2 + cross) / lay.n
    form = bb.null_form(lay, treatment, cluster)
    np.testing.assert_allclose(form.se, expected, rtol=1e-10)
    assert np.all(np.abs(form.se - diagonal) > 1e-3 * diagonal)


def test_a_clustered_fit_uses_the_normal_reference_around_the_plug_in_centre() -> None:
    table = covariate_balance(_clustered_fit())
    assert table.reference == "normal_clustered"
    assert table.draws is None and table.seed is None and table.resolution is None
    z = stats.norm.isf(0.05 / (2 * table.family_size))
    for row in table.rows:
        # No bound moves a row here, so the plug-in centre is exactly 0.
        assert abs(row.smd_null_low + row.smd_null_high) < 1e-10
        np.testing.assert_allclose(row.smd_null_high, z * row.smd_weighted_se, rtol=1e-12)
        np.testing.assert_allclose(
            row.smd_weighted_p, 2 * stats.norm.sf(abs(row.smd_weighted) / row.smd_weighted_se)
        )
    with pytest.raises(ValueError, match="clustered fit uses the normal reference"):
        covariate_balance(_clustered_fit(), draws=4000)


def test_a_clustered_fit_passes_its_clusters_to_the_null_form(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Witness for the cluster products on the shipped path: the table's se is the clustered
    null form of the fit's own layout, which differs from the independent-row form when the
    treatment is constant within teams."""
    frame = make_binary_outcome(n=600, seed=3)[0]
    frame["team"] = np.arange(len(frame)) // 10
    frame["A"] = frame.groupby("team")["A"].transform("first")
    fit = _fit(frame, id="team")
    calls: list[tuple[Any, Any, Any]] = []
    original = bb.null_form

    def spy(lay: Any, treatment: Any, cluster: Any = None) -> Any:
        calls.append((lay, treatment, cluster))
        return original(lay, treatment, cluster)

    monkeypatch.setattr(bb, "null_form", spy)
    table = covariate_balance(fit)
    assert table.reference == "normal_clustered" and len(calls) == 1
    lay, treatment, cluster = calls[0]
    assert cluster is not None
    clustered = original(lay, treatment, cluster).se
    independent = original(lay, treatment, None).se
    se = np.array([row.smd_weighted_se for row in table.rows])
    np.testing.assert_allclose(se, clustered, rtol=1e-12)
    assert np.all(np.abs(clustered - independent) > 0.02 * independent)


def test_fewer_than_40_clusters_leave_the_bands_empty() -> None:
    table = covariate_balance(_clustered_fit(20))
    assert table.reference is None and table.family_size == 0
    assert iw.IW_FEW_CLUSTERS in str(table.band_note)
    assert all(np.isnan(row.smd_null_low) for row in table.rows)


# ------------------------------------------------------------------ 25. family and arguments


def test_the_family_counts_declared_functions_and_leaves_out_rows_with_no_spread() -> None:
    result = _binary_fit()
    n = result.data.n
    table = covariate_balance(
        result,
        functions={"W1*W2": lambda f: f["W1"] * f["W2"], "one": lambda f: np.ones(n)},
    )
    assert table.functions == ("W1*W2", "one")
    assert [row.covariate for row in table.rows] == ["W1", "W2", "W3", "W1*W2", "one"]
    assert table.family_size == 4
    assert table.band_level == "98.8%"
    constant = table.rows[-1]
    assert np.isnan(constant.smd_weighted) and np.isnan(constant.smd_null_low)
    assert "one: no finite difference after weighting" in str(table.band_note)
    cut = 0.05 / table.family_size
    for row in table.rows[:-1]:
        assert (row in table.findings) == (row.smd_weighted_p < cut)


def test_the_arguments_are_checked() -> None:
    result = _binary_fit()
    with pytest.raises(ValueError, match="at least 120"):
        covariate_balance(result, draws=119)
    with pytest.raises(ValueError, match="whole number"):
        covariate_balance(result, draws=True)
    with pytest.raises(ValueError, match="at least 0"):
        covariate_balance(result, draws=-1)
    assert covariate_balance(result, draws=120).draws == 120
    with pytest.raises(ValueError, match="returned 3 values"):
        covariate_balance(result, functions={"short": lambda f: [1.0, 2.0, 3.0]})
    with pytest.raises(ValueError, match="not finite"):
        covariate_balance(result, functions={"bad": lambda f: np.where(f["W1"] > 0, np.inf, 0.0)})
    with pytest.raises(ValueError, match="name of another row"):
        covariate_balance(result, functions={"W1": lambda f: f["W1"]})


# ------------------------------------------------------------------ 26. notes


def _empty_bands(table: CovariateBalance) -> None:
    frame = table.to_frame()
    for column in ("smd_weighted_se", "smd_null_low", "smd_null_high", "smd_weighted_p"):
        assert frame[column].isna().all(), column
    assert table.reference is None and table.band_level is None
    assert table.passed is None and table.findings == ()


def test_fits_the_bands_do_not_cover_carry_the_reason() -> None:
    from tests.unit import _riesz_kinds
    from tests.unit._capability_sweep_support import fit_iptw

    iptw = _quiet(fit_iptw)
    table = covariate_balance(iptw)
    _empty_bands(table)
    expected = weight_tools_refusal(iptw, "the balance tests")
    assert expected is not None and expected.reason.name == "API_REDIRECTION"
    assert expected.condition.rstrip(".")[1:] in str(table.band_note)
    assert "Fit the same estimand with TMLE" in str(table.band_note)

    riesz = _quiet(_riesz_kinds.fit_direct_ate)
    table = covariate_balance(riesz)
    _empty_bands(table)
    assert "direct riesz_tmle fit learns its representer without one" in str(table.band_note)

    in_sample = _fit(
        estimator=TMLE(
            outcome_learner=_logistic(),
            treatment_learner=_logistic(),
            cross_fit=False,
            estimands=("ate",),
            random_state=0,
        )
    )
    table = covariate_balance(in_sample)
    _empty_bands(table)
    assert iw.IW_IN_SAMPLE in str(table.band_note)

    collaborative = _fit(
        estimator=CTMLE(
            outcome_learner=_logistic(),
            treatment_learner=_logistic(),
            n_folds=3,
            estimands=("ate",),
            random_state=0,
        )
    )
    table = covariate_balance(collaborative)
    _empty_bands(table)
    assert iw.IW_SELECTED in str(table.band_note)
    assert balance_module.WORKING_MECHANISM in str(table.band_note)
    text = " ".join(str(table.summary()).split())
    assert "carry no interval or test" in text


@pytest.mark.parametrize("builder", ["fit_tmle_two_phase", "fit_tmle_case_control"])
def test_an_in_sample_sampling_design_carries_the_in_sample_note(builder: str) -> None:
    # A cross-fitted design fit carries design bands (test_balance_bands_designs); an
    # in-sample one is refused for its shrunk residuals before the design is read.
    from tests.unit import _capability_sweep_support as support

    result = _quiet(getattr(support, builder))
    table = covariate_balance(result)
    _empty_bands(table)
    assert iw.IW_IN_SAMPLE in str(table.band_note)
    assert "X132" not in str(table.summary())


def test_the_clip_note_appears_exactly_when_the_bound_moves_rows() -> None:
    clipped = covariate_balance(_clipped_fit())
    assert clipped.reference == "randomization"
    assert "already accounts for the clip" in str(clipped.band_note)
    assert "The weights are clipped to [0.4, 0.6] for" in str(clipped.band_note)
    share = float(np.mean(_clipped_fit().nuisance.propensity.truncate((0.4, 0.6)).units))
    assert f"{100 * share:.0f}% of rows" in str(clipped.band_note)
    plain = covariate_balance(_binary_fit())
    assert plain.band_note is None
    clustered = _quiet(lambda: covariate_balance(_clustered_with_bound()))
    assert clustered.reference == "normal_clustered"
    assert "already accounts for the clip" in str(clustered.band_note)


@functools.cache
def _clustered_with_bound() -> Any:
    frame = make_linear_ate(n=400, seed=2)[0]
    frame["team"] = np.arange(len(frame)) // 5
    return _quiet(
        lambda: (
            _linear(g_bounds=(0.4, 0.6)).fit(frame, outcome="Y", treatment="A", id="team").single()
        )
    )


def test_a_score_off_the_simplex_leaves_the_bands_empty() -> None:
    fresh = _quiet(
        lambda: (
            _linear(estimands=("att",))
            .fit(make_multi_arm(n=300, seed=5)[0], outcome="Y", treatment="A")
            .single()
        )
    )
    nuisance = fresh.repeats[0].nuisance
    original = nuisance.propensity
    try:
        object.__setattr__(nuisance, "propensity", replace(original, simplex=False))
        table = covariate_balance(fresh)
        _empty_bands(table)
        assert balance_module.NOT_ON_SIMPLEX in str(table.band_note)
        values = np.asarray(original.values, dtype=float).copy()
        values[0, 0] += 1e-6
        object.__setattr__(nuisance, "propensity", replace(original, values=values))
        table = covariate_balance(fresh)
        _empty_bands(table)
        assert balance_module.NOT_ON_SIMPLEX in str(table.band_note)
    finally:
        object.__setattr__(nuisance, "propensity", original)
    assert covariate_balance(fresh).reference == "randomization"


def test_a_table_with_bands_prints_what_it_cannot_show() -> None:
    table = covariate_balance(_binary_fit())
    text = " ".join(str(table.summary()).split())
    for sentence in iw.iw_cannot_show(groups=False):
        assert " ".join(sentence.split()) in text
    # The table runs no calibration test within groups of the score, so that sentence is left
    # out (X177-F3); the inverse-weight readings still print it.
    groups = " ".join(iw._IW_CANNOT_SHOW[iw._IW_GROUPS_INDEX].split())
    assert groups.startswith("The calibration test reads the calibration of the fitted score")
    assert groups not in text
    assert groups in " ".join(" ".join(iw.iw_cannot_show(("redraw",))).split())
    # Every sentence the table keeps names what it is about: no pronoun is left pointing at the
    # dropped calibration-test sentence.
    assert "can fail the balance bands" in text
    assert "can fail it" not in text
    assert "on learned scores the balance bands are conservative" in text
    # The balance table prints its own reference sentence and none of the inverse-weight ones.
    for sentence in (iw.IW_REDRAW, iw.IW_CLUSTERED, iw.iw_large_note(None)):
        assert " ".join(sentence.split()) not in text
    assert "carry no interval or test" not in text
    assert "not an interval for the difference" in text
    assert repr(table).endswith("findings=0)")


# ------------------------------------------------------------------ 27. the plot


def _band_segments(fig: Any) -> list[np.ndarray]:
    found = []
    for axis in fig.axes:
        for item in axis.collections:
            if item.get_gid() == "cleverly-balance-band":
                found.extend(np.asarray(segment) for segment in item.get_segments())
    return found


def test_the_plot_draws_each_band_and_reuses_a_passed_table(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from cleverly import plotting

    result = _binary_fit()
    n = result.data.n
    table = covariate_balance(result, functions={"one": lambda f: np.ones(n)})
    calls = []
    original = balance_module.covariate_balance

    def spy(*args: Any, **kwargs: Any) -> Any:
        calls.append(args)
        return original(*args, **kwargs)

    monkeypatch.setattr(balance_module, "covariate_balance", spy)
    fig = plotting.balance(table)
    assert calls == []
    segments = _band_segments(fig)
    banded = [row for row in table.rows if np.isfinite(row.smd_null_low)]
    # The constant row has no band, and no line is drawn for it.
    assert len(segments) == len(banded) == len(table.rows) - 1
    shown = [label.get_text() for label in fig.axes[1].get_yticklabels()]
    heights = fig.axes[1].get_yticks()
    for segment in segments:
        name = shown[int(np.argmin(np.abs(heights - (segment[0, 1] - 0.24))))]
        row = next(r for r in table.rows if r.covariate == name)
        sign = -1.0 if row.smd_weighted < 0 else 1.0
        ends = sorted((sign * row.smd_null_low, sign * row.smd_null_high))
        np.testing.assert_allclose(sorted(segment[:, 0]), ends)
        outside = abs(row.smd_weighted) < ends[0] or abs(row.smd_weighted) > ends[1]
        assert outside == (row in table.findings)
    plt.close(fig)

    in_sample = covariate_balance(
        _fit(
            estimator=TMLE(
                outcome_learner=_logistic(),
                treatment_learner=_logistic(),
                cross_fit=False,
                estimands=("ate",),
                random_state=0,
            )
        )
    )
    fig = plotting.balance(in_sample)
    assert _band_segments(fig) == []
    plt.close(fig)


# ------------------------------------------------------------------ 28. the null-form scale


def test_the_null_form_scale_by_hand() -> None:
    """``smd_weighted_se`` is ``sqrt(sum_i sum_a s_a (IF_i(a) - c_i)^2) / n``, with ``IF_i(a)``
    equal at the observed arm to test 22's numerical derivative. The empirical form and a
    second division by ``sqrt(n)`` (the mutations) differ."""
    for arms, estimand in ((2, "ate"), (3, "att")):
        lay, treatment = _random_law(150, arms, estimand, seed=13, clip=(0.1, 0.9))
        form = bb.null_form(lay, treatment)
        code = bb.influence(lay, treatment)
        columns = lay.matrix.shape[1]
        for index, contrast in enumerate(lay.contrasts):
            hand = _hand_influence(lay, treatment, contrast)
            part = slice(index * columns, (index + 1) * columns)
            np.testing.assert_allclose(
                hand[np.arange(lay.n), treatment], code[:, part], rtol=1e-10, atol=1e-10
            )
            se, _ = _hand_se(lay, hand)
            np.testing.assert_allclose(form.se[part], se, rtol=1e-10)
            empirical = np.std(code[:, part], axis=0, ddof=1) / np.sqrt(lay.n)
            assert np.all(np.abs(empirical - se) > 1e-6)
            np.testing.assert_allclose(se / np.sqrt(lay.n) * np.sqrt(lay.n), se)
            assert np.all(np.abs(se / np.sqrt(lay.n) - form.se[part]) > 0.5 * form.se[part])


# ------------------------------------------------------------------ 29. the clip


def test_the_clipped_smd_of_a_correct_score_has_its_closed_form() -> None:
    """On an exact law with the true score and a bound that binds where the covariate differs,
    the population clipped SMD equals its closed form and is nonzero; without the clip (the
    mutation) it is 0."""
    x = np.array([-1.0, 0.0, 1.0, 2.0])
    p = np.array([0.25, 0.25, 0.25, 0.25])
    s1 = np.array([0.05, 0.4, 0.6, 0.95])
    bound = (0.1, 0.9)
    scale = 40_000
    cells, arms = [], []
    for cell in range(4):
        for arm, prob in ((0, 1 - s1[cell]), (1, s1[cell])):
            count = round(scale * p[cell] * prob)
            assert abs(count - scale * p[cell] * prob) < 1e-6
            cells.extend([cell] * count)
            arms.extend([arm] * count)
    cells_a, arms_a = np.array(cells), np.array(arms, dtype=np.int8)
    score = np.column_stack([1 - s1[cells_a], s1[cells_a]])
    c1 = np.clip(s1, *bound)
    clipped = np.column_stack([1 - c1[cells_a], c1[cells_a]])
    contrasts = _contrasts(2, "ate")
    base = np.ones(cells_a.size)
    lay = bb.layout(score, clipped, base, x[cells_a][:, None], contrasts)
    value = bb.smd(lay, arms_a)[0, 0]
    # Closed form: Hajek means over the cells, the arm variances with the n - 1 divisor.
    mass1, mass0 = p * s1, p * (1 - s1)
    mu1 = np.sum(mass1 / c1 * x) / np.sum(mass1 / c1)
    mu0 = np.sum(mass0 / (1 - c1) * x) / np.sum(mass0 / (1 - c1))
    variances = []
    for mass in (mass0, mass1):
        count = scale * mass.sum()
        mean = np.sum(mass * x) / mass.sum()
        variances.append(np.sum(mass * (x - mean) ** 2) / mass.sum() * count / (count - 1))
    closed = (mu1 - mu0) / np.sqrt(np.mean(variances))
    assert abs(value - closed) < ATOL * 10
    assert abs(closed) > 0.01
    unclipped = bb.smd(replace(lay, clipped=score), arms_a)[0, 0]
    assert abs(unclipped) < ATOL * 10


# ------------------------------------------------------------------ 30. declared functions


def test_a_declared_function_reads_the_rebuilt_frame_over_every_row() -> None:
    frame = make_binary_outcome(n=600, seed=3)[0]
    rng = np.random.default_rng(0)
    frame["site"] = rng.choice(["north", "south", "west"], len(frame))
    recorded = (rng.random(len(frame)) < 0.85).astype(int)
    frame["R"] = recorded
    frame.loc[recorded == 0, "A"] = np.nan
    estimator = TMLE(
        outcome_learner=_logistic(),
        treatment_learner=_logistic(),
        cross_fit=False,
        estimands=("ate",),
        random_state=0,
    )
    result = _fit(frame, estimator=estimator, treatment_delta="R")
    seen: dict[str, Any] = {}

    def north(f: Any) -> Any:
        seen["frame"] = f
        return (f["site"] == "north").astype(float)

    table = covariate_balance(result, functions={"north": north})
    got = seen["frame"]
    assert len(got) == len(frame)
    assert list(got.columns) == ["W1", "W2", "W3", "site"]
    assert list(got["site"]) == list(frame["site"])
    np.testing.assert_allclose(got["W1"], frame["W1"])
    row = next(r for r in table.rows if r.covariate == "north")
    by_hand = next(r for r in table.rows if r.covariate == "site = north")
    # The mask is applied after the call: the declared row equals the covariate's own row.
    assert table.n == int(recorded.sum())
    np.testing.assert_allclose(row.mean_group, by_hand.mean_group, rtol=1e-12)
    np.testing.assert_allclose(row.smd_weighted, by_hand.smd_weighted, rtol=1e-10)
    assert iw.IW_IN_SAMPLE in str(table.band_note)


def test_a_from_arrays_fit_gives_the_retained_columns() -> None:
    frame = make_binary_outcome(n=400, seed=5)[0]
    data = CausalData.from_arrays(
        frame["Y"].to_numpy(),
        frame["A"].to_numpy(),
        frame[["W1", "W2"]].to_numpy(),
        covariate_names=("W1", "W2"),
    )
    estimator = TMLE(
        outcome_learner=_logistic(),
        treatment_learner=_logistic(),
        n_folds=3,
        estimands=("ate",),
        random_state=0,
    )
    result = _quiet(lambda: estimator.fit(data).single())
    seen: dict[str, Any] = {}

    def read(f: Any) -> Any:
        seen["columns"] = list(f.columns)
        return f["W1"] - f["W2"]

    covariate_balance(result, functions={"gap": read})
    assert seen["columns"] == ["W1", "W2"]


def test_a_dropped_column_and_a_broken_categorical_are_refused() -> None:
    frame = make_binary_outcome(n=600, seed=3)[0]
    rng = np.random.default_rng(0)
    frame["site"] = rng.choice(["north", "south", "west"], len(frame))
    frame["K"] = 1.0
    frame["dup"] = (frame["site"] == "south").astype(float)
    result = _fit(frame)
    with pytest.raises(ValueError, match="reads 'K', which was dropped"):
        covariate_balance(result, functions={"k": lambda f: f["K"]})
    with pytest.raises(ValueError, match="reads 'site', a categorical covariate that lost"):
        covariate_balance(result, functions={"s": lambda f: (f["site"] == "west") * 1.0})


def test_functions_on_a_fit_over_time_raise() -> None:
    """X132 Part B: functions= stays refused over time; draws= is checked as on a point fit."""
    from tests.unit._capability_sweep_support import fit_ltmle

    result = _quiet(fit_ltmle)
    with pytest.raises(ValueError, match="compares the covariates recorded up to each node"):
        covariate_balance(result, functions={"a": lambda f: f})
    with pytest.raises(ValueError, match="at least 0"):
        covariate_balance(result, draws=-1)


def test_declared_rows_appear_on_an_uncovered_fit() -> None:
    from tests.unit._capability_sweep_support import fit_iptw

    iptw = _quiet(fit_iptw)
    names = list(iptw.data.covariate_names)
    table = covariate_balance(iptw, functions={"sq": lambda f: f[names[0]] ** 2})
    row = table.rows[-1]
    assert row.covariate == "sq" and np.isfinite(row.smd_weighted)
    assert np.isnan(row.smd_null_low) and table.functions == ("sq",)


# ------------------------------------------------------------------ 31. the redraw reference


def test_the_redraw_p_value_matches_the_enumerated_null() -> None:
    """(a) On six rows the 64 treatment vectors give the exact conditional null law; the Monte
    Carlo ``p`` at ``B = 200,000`` lies within four binomial standard errors of it."""
    score1 = np.array([0.2, 0.35, 0.5, 0.6, 0.7, 0.85])
    x = np.array([[-1.2], [0.3], [-0.4], [1.1], [0.6], [2.0]])
    score = np.column_stack([1 - score1, score1])
    lay = bb.layout(score, score, np.ones(6), x, _contrasts(2, "ate"))
    observed_t = np.array([0, 0, 1, 0, 1, 1], dtype=np.int8)
    observed = bb.smd(lay, observed_t)[0]
    vectors = np.array(list(itertools.product((0, 1), repeat=6)), dtype=np.int8)
    probability = np.prod(np.where(vectors == 1, score1, 1 - score1), axis=1)
    values = bb.smd(lay, vectors)[:, 0]
    empty = ~np.isfinite(values)
    with np.errstate(invalid="ignore"):
        upper = probability[(values >= observed[0]) | empty].sum()
        lower = probability[(values <= observed[0]) | empty].sum()
    exact = min(1.0, 2 * min(upper, lower))
    draws = 200_000
    drawn = bb._smd_null_draws(lay, draws, bb.balance_stream(1))
    high, low = bb.tail_counts(observed, drawn)
    p = bb.randomization_p(int(high[0]), int(low[0]), draws)
    tail = min(upper, lower)
    assert abs(p - exact) <= 4 * 2 * np.sqrt(tail * (1 - tail) / draws) + 2 / draws


def test_the_p_value_counts_an_empty_arm_draw_in_both_tails() -> None:
    """(b) ``p = min(1, 2 min((1 + k_hi)/(B + 1), (1 + k_lo)/(B + 1)))`` on fixed draws."""
    drawn = np.array([[0.5], [-0.2], [np.nan], [0.1], [0.3], [0.0], [0.25]])
    high, low = bb.tail_counts(np.array([0.25]), drawn)
    assert (int(high[0]), int(low[0])) == (4, 5)
    assert bb.randomization_p(4, 5, 7) == min(1.0, 2 * 5 / 8)
    assert bb.randomization_p(0, 7, 7) == 2 / 8


def test_the_seed_rule_and_replay() -> None:
    """(c) An explicit seed wins, then the fit's; an unseeded fit records one, notes fresh
    entropy, and that seed replays the same bands."""
    result = _binary_fit()
    explicit = covariate_balance(result, random_state=123)
    assert explicit.seed == 123 and explicit.resolution == 1 / (explicit.draws + 1)
    assert covariate_balance(result).seed == 0
    unseeded = _fit(
        estimator=TMLE(
            outcome_learner=_logistic(),
            treatment_learner=_logistic(),
            n_folds=3,
            estimands=("ate",),
            random_state=None,
        )
    )
    with recording_marks() as marks:
        first = covariate_balance(unseeded)
    assert "entropy" in marks and first.seed is not None
    again = covariate_balance(unseeded, random_state=first.seed)
    np.testing.assert_array_equal(_row_ends(first), _row_ends(again))
    assert [r.smd_weighted_p for r in first.rows] == [r.smd_weighted_p for r in again.rows]
    other = covariate_balance(unseeded, random_state=first.seed + 1)
    assert not np.array_equal(_row_ends(first), _row_ends(other))


def test_treatments_are_drawn_from_the_unclipped_score() -> None:
    """(d) Drawing from the clipped score (the mutation) changes the band where it binds."""
    lay, _ = _random_law(300, 2, seed=21, clip=(0.3, 0.7), weighted=False)
    draws = 2000
    rank = bb.band_rank(draws, lay.rows)
    right = bb.band(bb._smd_null_draws(lay, draws, bb.balance_stream(2)), rank)
    wrong = bb.band(
        bb._smd_null_draws(replace(lay, score=lay.clipped), draws, bb.balance_stream(2)), rank
    )
    assert np.max(np.abs(right[0] - wrong[0]) + np.abs(right[1] - wrong[1])) > 1e-3


def test_a_three_arm_att_recomputes_the_tilted_weights_in_every_draw() -> None:
    """(e) The draws are categorical over the arms' simplex and each recomputes the tilted
    weights; holding the weights at the observed arms (the mutation) changes the band."""
    lay, treatment = _random_law(240, 3, "att", seed=4, clip=(0.1, 0.9))
    draws = 400
    drawn = bb._smd_null_draws(lay, draws, bb.balance_stream(9))
    replay = bb._drawn_treatments(np.cumsum(lay.score, axis=1), draws, bb.balance_stream(9))
    assert set(np.unique(replay)) == {0, 1, 2}
    np.testing.assert_allclose(replay.mean(axis=0), lay.score @ np.arange(3), atol=0.15)
    columns = lay.matrix.shape[1]
    rank = bb.band_rank(draws, 1)
    for index, contrast in enumerate(lay.contrasts):
        part = slice(index * columns, (index + 1) * columns)
        held = np.array([_weight(lay, i, treatment[i], contrast.focal) for i in range(lay.n)])
        recomputed = np.array([_hand_smd(lay, t, contrast) for t in replay])
        frozen = np.array([_hand_smd(lay, t, contrast, weights=held) for t in replay])
        np.testing.assert_allclose(drawn[:, part], recomputed, rtol=1e-9, atol=ATOL)
        low, high = bb.band(drawn[:, part], rank)
        frozen_low, frozen_high = bb.band(frozen, rank)
        assert np.max(np.abs(low - frozen_low) + np.abs(high - frozen_high)) > 1e-3


def test_a_row_is_a_finding_exactly_when_it_lies_outside_its_band() -> None:
    """(f) Over many draw sets with ties and empty-arm draws, the integer rule and the band
    agree, including ``m = 11, B = 3079``, where the floating-point rule disagrees."""
    rng = np.random.default_rng(0)
    cases = [(11, 3079)] + [
        (int(m), int(b))
        for m, b in zip(rng.integers(1, 15, 60), rng.integers(40, 900, 60), strict=True)
    ]
    for family, draws in cases:
        draws = max(draws, 40 * family)
        drawn = np.round(rng.normal(size=(draws, 5)), 1)
        drawn[rng.random(drawn.shape) < 0.03] = np.nan
        observed = np.concatenate([np.round(rng.normal(scale=2.0, size=4), 1), [drawn[0, 4]]])
        if not np.isfinite(observed[-1]):
            observed[-1] = 0.0
        high, low = bb.tail_counts(observed, drawn)
        band_low, band_high = bb.band(drawn, bb.band_rank(draws, family))
        for row in range(5):
            rule = bb.is_finding(int(high[row]), int(low[row]), draws, family)
            outside = observed[row] < band_low[row] or observed[row] > band_high[row]
            assert rule == outside, (family, draws, row)
    k = 6
    assert not bb.is_finding(k, 3079, 3079, 11)
    assert 2 * (1 + k) / (3079 + 1) < 0.05 / 11  # the float rule calls it a finding
    assert bb.band_rank(3079, 11) == k


def test_a_row_without_a_finite_smd_leaves_the_family() -> None:
    """(g) The family drops by one, with the note."""
    result = _binary_fit()
    n = result.data.n
    with_row = covariate_balance(result, functions={"one": lambda f: np.ones(n)})
    without = covariate_balance(result)
    assert with_row.family_size == without.family_size == 3
    assert "no finite difference after weighting" in str(with_row.band_note)


def test_the_draws_stay_within_the_memory_budget() -> None:
    """(h) At ``n = 200,000`` the draws keep their peak traced allocation within 256 MB plus a
    margin."""
    n = 200_000
    lay, _ = _random_law(n, 2, seed=1, clip=(0.05, 0.95))
    draws = 40 * lay.rows
    tracemalloc.start()
    try:
        tracemalloc.reset_peak()
        bb._smd_null_draws(lay, draws, bb.balance_stream(0))
        _, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    assert peak < 2**28 + 64 * 2**20, peak / 2**20


def _hand_centre(result: Any, table: CovariateBalance) -> np.ndarray:
    """2.7's arm-expectation form of the plug-in centre, by plain sums over the fit."""
    data = result.data
    propensity = result.repeats[0].nuisance.propensity
    bounds = (
        result.config.g_bounds if table.estimand == "ate" else result.config.g_bounds_conditional
    )
    score = np.asarray(propensity.values, dtype=float)
    clipped = np.asarray(propensity.truncate(tuple(bounds)).values, dtype=float)
    base = np.asarray(data.weights, dtype=float)
    _, matrix = balance_module._covariate_columns(data)
    arms = list(propensity.arms)
    held = np.asarray(data.treatment, dtype=float)
    reference = arms[0] if result.config.reference_arm not in arms else result.config.reference_arm
    out = []
    for contrast in table.contrasts:
        if table.estimand == "ate":
            group = next(a for a in arms if f"= {data.arm_label(a)} vs" in contrast)
            rest = [a for a in arms if a != group]
            focal = None
        else:
            group = next(a for a in arms if contrast.startswith(f"A = {data.arm_label(a)} vs"))
            rest = [reference]
            focal = group if table.estimand == "att" else reference

        def mean(members: list[float], focal: float | None = focal) -> np.ndarray:
            num, den = np.zeros(matrix.shape[1]), 0.0
            for a in members:
                j = propensity.column_for(a)
                if focal is None:
                    omega = base / clipped[:, j]
                elif a == focal:
                    omega = base
                else:
                    omega = base * clipped[:, propensity.column_for(focal)] / clipped[:, j]
                num += (score[:, j] * omega) @ matrix
                den += float(np.sum(score[:, j] * omega))
            return num / den

        spreads = np.array([row.spread for row in table.rows_of(contrast)])
        out.extend((mean([group]) - mean(rest)) / spreads)
        assert np.all(np.isfinite(held))
    return np.array(out)


@pytest.mark.parametrize("kind", ["two_arm", "three_arm_att", "weighted"])
def test_the_large_call_fallback_and_its_centre(kind: str, monkeypatch: pytest.MonkeyPatch) -> None:
    """(i) Above a monkeypatched work cap: the reduced draws, then the normal fallback, whose
    band is the plug-in centre ``+- z se``. The centre equals the hand arm-expectation form,
    sits at least ``0.5 se`` from 0 on a binding bound, and equals the mean of forced redraws
    within four Monte Carlo errors plus ``5/n``. Centring at 0 (the mutation) fails."""
    result = {
        "two_arm": _clipped_fit,
        "three_arm_att": _three_arm_att_fit,
        "weighted": _weighted_clipped_fit,
    }[kind]()
    prices: list[int] = []
    price_of = bb.draw_price
    monkeypatch.setattr(bb, "draw_price", lambda lay: prices.append(price_of(lay)) or prices[-1])
    reference = covariate_balance(result)
    price = prices[-1]
    n = reference.n
    family = reference.family_size
    wanted = max(2000, 800 * family)
    # Reduced: the cap allows 300 m draws, which is at least 200 m.
    monkeypatch.setattr(bb, "_POINT_WORK_CAP", price * 300 * family)
    reduced = covariate_balance(result)
    assert reduced.reference == "randomization" and reduced.draws == 300 * family < wanted
    assert f"steps of {1 / (reduced.draws + 1):.2g}" in str(reduced.summary())
    # Fallback: the cap allows fewer than 200 m draws.
    monkeypatch.setattr(bb, "_POINT_WORK_CAP", price * (200 * family - 1))
    with recording_marks() as marks:
        large = covariate_balance(result, random_state=None)
    assert "entropy" not in marks
    assert large.reference == "normal_large"
    assert (large.draws, large.resolution, large.seed) == (None, None, None)
    assert "above the work cap for redraws" in str(large.band_note)
    assert "pass draws= to force redraws" in str(large.band_note)
    z = stats.norm.isf(0.05 / (2 * large.family_size))
    centre = np.array([(r.smd_null_low + r.smd_null_high) / 2 for r in large.rows])
    se = np.array([r.smd_weighted_se for r in large.rows])
    np.testing.assert_allclose(centre, _hand_centre(result, large), rtol=1e-9, atol=1e-12)
    assert np.max(np.abs(centre) / se) >= 0.5
    for row, c in zip(large.rows, centre, strict=True):
        np.testing.assert_allclose(row.smd_null_high - c, z * row.smd_weighted_se, rtol=1e-12)
        np.testing.assert_allclose(
            row.smd_weighted_p, 2 * stats.norm.sf(abs(row.smd_weighted - c) / row.smd_weighted_se)
        )
        outside = row.smd_weighted < row.smd_null_low or row.smd_weighted > row.smd_null_high
        assert outside == (abs(row.smd_weighted - c) > z * row.smd_weighted_se)
        assert outside == (row in large.findings)
    # The H0 law itself: forced redraws past the cap centre on the plug-in.
    recorded: dict[str, np.ndarray] = {}
    original = bb._smd_null_draws

    def keep(*args: Any) -> np.ndarray:
        recorded["draws"] = original(*args)
        return recorded["draws"]

    monkeypatch.setattr(bb, "_smd_null_draws", keep)
    forced = covariate_balance(result, draws=4000)
    assert forced.reference == "randomization" and forced.draws == 4000
    drawn = recorded["draws"]
    finite = np.isfinite(drawn).all(axis=1)
    mean = drawn[finite].mean(axis=0)
    error = drawn[finite].std(axis=0) / np.sqrt(finite.sum())
    assert np.all(np.abs(mean - centre) <= 4 * error + 5 / n), (mean - centre) / error
    # Mutation: centring at 0 moves the band off the hand centre.
    monkeypatch.setattr(bb, "_smd_null_draws", original)
    monkeypatch.setattr(bb, "_centre", lambda lay, contrast, moments: np.zeros_like(moments.smd))
    zeroed = covariate_balance(result)
    moved = np.array([(r.smd_null_low + r.smd_null_high) / 2 for r in zeroed.rows])
    assert np.max(np.abs(moved - centre)) >= 0.5 * np.min(se)


def test_the_clustered_centre_is_the_plug_in(monkeypatch: pytest.MonkeyPatch) -> None:
    """(i) The same centre witness on a clustered fit whose bound binds."""
    result = _clustered_with_bound()
    table = covariate_balance(result)
    assert table.reference == "normal_clustered"
    centre = np.array([(r.smd_null_low + r.smd_null_high) / 2 for r in table.rows])
    np.testing.assert_allclose(centre, _hand_centre(result, table), rtol=1e-9, atol=1e-12)
    se = np.array([r.smd_weighted_se for r in table.rows])
    assert np.max(np.abs(centre) / se) >= 0.5
    monkeypatch.setattr(bb, "_centre", lambda lay, contrast, moments: np.zeros_like(moments.smd))
    zeroed = covariate_balance(result)
    moved = np.array([(r.smd_null_low + r.smd_null_high) / 2 for r in zeroed.rows])
    assert np.max(np.abs(moved - centre)) >= 0.5 * np.min(se)


def test_draws_override_and_draws_zero(monkeypatch: pytest.MonkeyPatch) -> None:
    result = _binary_fit()
    monkeypatch.setattr(bb, "_POINT_WORK_CAP", 1)
    assert covariate_balance(result).reference == "normal_large"
    assert covariate_balance(result, draws=200).reference == "randomization"
    table = covariate_balance(result, draws=0)
    _empty_bands(table)
    assert balance_module.NO_DRAWS in str(table.band_note)
    assert table.family_size == 0


def test_the_shipped_draws_use_the_tagged_stream(monkeypatch: pytest.MonkeyPatch) -> None:
    """Witness for the stream on the shipped path: the table's band is the band of draws from
    ``balance_stream(seed)``, and not of draws from ``default_rng(seed)``."""
    layouts: list[Any] = []
    original = bb.null_form

    def spy(lay: Any, treatment: Any, cluster: Any = None) -> Any:
        layouts.append(lay)
        return original(lay, treatment, cluster)

    monkeypatch.setattr(bb, "null_form", spy)
    table = covariate_balance(_binary_fit(), random_state=11)
    assert table.reference == "randomization" and table.seed is not None and len(layouts) == 1
    lay, draws = layouts[0], int(table.draws)
    rank = bb.band_rank(draws, table.family_size)
    low = np.array([row.smd_null_low for row in table.rows])
    tagged = bb.band(bb._smd_null_draws(lay, draws, bb.balance_stream(table.seed)), rank)[0]
    np.testing.assert_allclose(low, tagged, rtol=1e-12)
    untagged = bb.band(bb._smd_null_draws(lay, draws, np.random.default_rng(table.seed)), rank)
    assert not np.allclose(low, untagged[0], rtol=1e-9)


def test_the_balance_stream_aliases_no_other_stream() -> None:
    """(j) The balance stream differs from ``default_rng(root)``, from refute's child seeds,
    and from the latent, coupling, collision and simulation seeds."""
    from cleverly.longitudinal.estimator import _SIMULATION_SEED_TAG
    from cleverly.sensitivity._simulated_confounding_survival import (
        COUPLING_SEED_TAG,
        coupling_seed,
    )
    from cleverly.sensitivity.simulated_confounding import _LATENT_SEED_TAG
    from cleverly.validation._seeds import _COLLISION_TAG
    from cleverly.validation.refute import _CHILD_SEED_TAGS, _generated_child_seeds

    def child(root: int, tag: int) -> int:
        return int(np.random.SeedSequence([root, tag]).generate_state(1)[0])

    for root in (0, 7, 19, 41, 2**31 - 1):
        balance = child(root, bb.BALANCE_TAG)
        first = bb.balance_stream(root).random(4)
        assert not np.allclose(first, np.random.default_rng(root).random(4))
        assert balance != root
        for name in _CHILD_SEED_TAGS:
            assert balance not in _generated_child_seeds(root, name, 4)
        for tag in (_LATENT_SEED_TAG, COUPLING_SEED_TAG, _COLLISION_TAG, _SIMULATION_SEED_TAG):
            assert balance != child(root, tag)
        assert balance != coupling_seed(root)
    named = {*_CHILD_SEED_TAGS.values(), _LATENT_SEED_TAG, COUPLING_SEED_TAG}
    named |= {_COLLISION_TAG, _SIMULATION_SEED_TAG}
    assert bb.BALANCE_TAG not in named and bb.BALANCE_TAG != 0


# ------------------------------------------------------------------ fixed scores and verdicts


def test_a_declared_score_gets_redraw_bands_and_says_the_p_value_is_exact() -> None:
    table = covariate_balance(_declared_fit())
    assert table.declared and table.reference == "randomization"
    assert "the p-value is exact" in str(table.summary())
    assert table.passed is None or table.passed is False


def test_a_wrong_declaration_is_a_finding_with_its_warning() -> None:
    table = covariate_balance(_declared_fit(wrong=True))
    assert table.reference == "randomization" and table.passed is False
    names = {row.covariate for row in table.findings}
    assert "W1" in names
    summary = table.summary()
    assert summary.notes[0].code == "balance_finding"
    text = " ".join(summary.notes[0].text.split())
    assert "W1: the difference after weighting" in text
    assert "weighting by the declared probabilities has not made the groups alike" in text


def test_passed_is_never_true() -> None:
    tables = [
        covariate_balance(_declared_fit(wrong=True)),
        covariate_balance(_binary_fit()),
        covariate_balance(_clipped_fit()),
        covariate_balance(_declared_fit()),
        covariate_balance(_binary_fit(), draws=0),
    ]
    seen = set()
    for table in tables:
        assert table.passed is not True
        assert table.passed is (False if table.findings else None)
        seen.add(table.passed)
    assert seen == {False, None}
