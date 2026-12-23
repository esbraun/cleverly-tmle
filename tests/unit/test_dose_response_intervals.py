"""The interval of a dose-response pair, and what a fit says about it near the support floor.

EFA-107 (X290): supported pairs near the floor took the normal Wald interval, which covered
93.3% to 94.0% on the audited law. Every pair now takes the skew-widened t of its own influence
curve. The three audited inputs are replayed here: the estimates and standard errors must not
move, and the interval, the few-rows limit and the band's shortfall must reach the result, its
frame, both summaries, the support report, a saved copy and the plot.
"""

from __future__ import annotations

import dataclasses
import functools
import warnings
from typing import Any

import matplotlib
import numpy as np
import pandas as pd
import pytest
from scipy import stats
from scipy.special import expit
from scipy.stats import norm
from sklearn.base import BaseEstimator, ClassifierMixin, RegressorMixin
from sklearn.linear_model import LogisticRegression

from cleverly._summary._estimates import DF_SHOWN_BELOW
from cleverly.dose_response import DoseResponse, pair_name
from cleverly.estimators import DoseResponseTMLE
from cleverly.estimators import dose_response as engine
from cleverly.estimators.serialize import dumps, loads
from cleverly.learners.density import bin_edges, default_density_bins
from cleverly.plotting import curve as plot_curve
from cleverly.plotting import notes as plot_notes
from tests.studies import dose_response_law as law

matplotlib.use("Agg")

COVARIATES = ["W1", "W2", "W3"]
FEW_ROWS = "A few rows carry most of this interval's uncertainty"
PAST_BAND = "own interval reaches past this band on at least one side"

# ------------------------------------------------------------------------ the audited law


class OracleOutcome(ClassifierMixin, BaseEstimator):
    """The law's true binary regression, on design columns ``A, W1, W2, W3``.

    ``flip`` gives the regression of ``1 - Y``.
    """

    def __init__(self, flip: bool = False) -> None:
        self.flip = flip

    def fit(self, X: Any, y: Any, sample_weight: Any = None) -> OracleOutcome:
        self.classes_ = np.array([0.0, 1.0])
        return self

    def predict_proba(self, X: Any) -> np.ndarray:
        design = np.asarray(X, dtype=float)
        p = law.q_bar(design[:, 0], design[:, 1:4])
        p = 1.0 - p if self.flip else p
        return np.column_stack([1.0 - p, p])


class OracleMean(RegressorMixin, BaseEstimator):
    """The law's true Gaussian regression."""

    def fit(self, X: Any, y: Any, sample_weight: Any = None) -> OracleMean:
        self.fitted_ = True
        return self

    def predict(self, X: Any) -> np.ndarray:
        design = np.asarray(X, dtype=float)
        return law.q_bar(design[:, 0], design[:, 1:4], gaussian=True)


class OracleHazard(ClassifierMixin, BaseEstimator):
    """The law's true bin hazards on the fit's own edges, on columns ``W1, W2, W3, bin``."""

    def __init__(self, edges: Any = None) -> None:
        self.edges = edges

    def fit(self, X: Any, y: Any, sample_weight: Any = None) -> OracleHazard:
        self.classes_ = np.array([0.0, 1.0])
        return self

    def predict_proba(self, X: Any) -> np.ndarray:
        design = np.asarray(X, dtype=float)
        edges = np.asarray(self.edges)
        k = design[:, 3].astype(int)
        mean = law.dose_mean(design[:, :3])
        low = np.where(k == 0, -np.inf, edges[k])
        hazard = -np.expm1(
            norm.logsf((edges[k + 1] - mean) / law.SIGMA) - norm.logsf((low - mean) / law.SIGMA)
        )
        return np.column_stack([1.0 - hazard, hazard])


GRID = DoseResponse(
    doses=(0.1, 0.25, 0.5, 4.5, 4.75, 4.9), bandwidths=(0.4, 0.5, 1.0), support=law.SUPPORT
)
#: The two audited supported pairs, and the four pairs of the grid below the floor.
TARGETS = ((0.5, 0.25), (1.0, 0.1))
BELOW = tuple(pair_name(*GRID.pairs[j]) for j in (0, 5, 6, 11))
N = 2_000

#: ``(psi, std_error)`` of the two targets, from the audit's public replay of its archived fits
#: (cleverly-beta-plans, external-follow-up-audit/runs/R-dose/witness.jsonl).
AUDITED = {
    60000: (
        (0.2746496625177713, 0.05049420008398314),
        (0.26488106918161747, 0.062320760451598546),
    ),
    62000: ((0.30434716762325703, 0.05120556977666401), (0.2661940419142283, 0.06319374009579873)),
    63999: ((0.34095011038843553, 0.05172956179454037), (0.3598570197575587, 0.06976006722037317)),
}


def _fit(
    frame: pd.DataFrame, curve: DoseResponse, seed: int, *, outcome: Any = None, **options: Any
) -> Any:
    edges = bin_edges(frame["A"].to_numpy(), default_density_bins(len(frame)))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return DoseResponseTMLE(
            curve,
            outcome_learner=OracleOutcome() if outcome is None else outcome,
            treatment_learner=OracleHazard(edges),
            random_state=seed,
            **options,
        ).fit(frame, outcome="Y", treatment="A", covariates=COVARIATES)


@functools.cache
def audited(seed: int) -> Any:
    return _fit(law.sample(N, seed), GRID, seed)


@functools.cache
def gaussian() -> Any:
    curve = DoseResponse(doses=(0.1, 4.9), bandwidths=(1.0,), support=law.SUPPORT)
    frame = law.sample(N, 60001, gaussian=True)
    return _fit(
        frame, curve, 60001, outcome=OracleMean(), fluctuation="linear", q_bounds=(-15.0, 15.0)
    )


def by_hand(estimate: Any, alpha: float = 0.05) -> tuple[tuple[float, float], float]:
    """The skew-widened limits and the acceleration, from the stored curve alone."""
    curve = np.asarray(estimate.influence_curve, dtype=float)
    n = curve.size
    d = curve[curve != 0.0]
    d = d - d.mean()
    squares = d**2
    df = max(2.0 * squares.sum() ** 2 / ((squares - squares.mean()) ** 2).sum(), 5.0)
    a = float((d**3).sum() / (6.0 * squares.sum() ** 1.5))
    se = float(np.sqrt(((curve - curve.mean()) ** 2).sum() / (n - 1) / n))
    t = float(stats.t.ppf(1.0 - alpha / 2.0, df))
    k = 2.0 * float(norm.ppf(1.0 - alpha / 2.0)) ** 2 + 1.0
    limits = (estimate.psi - se * max(t, t - a * k), estimate.psi + se * max(t, t + a * k))
    return limits, a


# ---------------------------------------------------------------------------- the interval


@pytest.mark.parametrize("seed", sorted(AUDITED))
def test_the_audited_pairs_keep_their_estimates_and_gain_the_interval_and_limit(seed: int) -> None:
    result = audited(seed)
    for (h, a0), (psi, std_error) in zip(TARGETS, AUDITED[seed], strict=True):
        pair = result.estimate(h, a0)
        assert pair.psi == pytest.approx(psi, abs=1e-7)
        assert pair.std_error == pytest.approx(std_error, rel=1e-6)
        assert pair.support.label == "supported"
        assert pair.interval_scale == "skew_t"
        limits, acceleration = by_hand(pair)
        assert pair.ci == pytest.approx(limits, rel=1e-9)
        # The audit's misses fell above the interval: the curve's long side is the upper one.
        assert acceleration > 0.01
        z = float(norm.ppf(0.975))
        assert pair.ci[0] < pair.psi - z * pair.std_error
        assert pair.ci[1] > pair.psi + (z + acceleration) * pair.std_error
        assert any(limit.startswith(FEW_ROWS) for limit in pair.support.limits)
    labels = {name: result[name].support.label for name in GRID.names}
    assert {name for name, label in labels.items() if label == "experimental"} == set(BELOW)


def test_only_the_interval_moved(monkeypatch: pytest.MonkeyPatch) -> None:
    """Estimates, curves, standard errors and the band are those of a fit without the flag."""
    seed = 60000
    # Before the patch: the cached fit must be the shipped one.
    result = audited(seed)
    build = engine.make_estimate

    def without(*args: Any, **words: Any) -> Any:
        assert words.pop("skew_interval") is True
        return build(*args, **words)

    monkeypatch.setattr(engine, "make_estimate", without)
    plain = _fit(law.sample(N, seed), GRID, seed)
    for name in GRID.names:
        now, before = result[name], plain[name]
        assert (now.psi, now.variance, now.std_error) == (
            before.psi,
            before.variance,
            before.std_error,
        )
        np.testing.assert_array_equal(now.influence_curve, before.influence_curve)
        assert (before.interval_scale, now.interval_scale) == ("identity", "skew_t")
        assert now.ci[0] < before.ci[0] and before.ci[1] < now.ci[1]
    assert result.band.bands == plain.band.bands
    assert result.band.critical_value == plain.band.critical_value


def test_a_gaussian_pair_takes_the_same_rule() -> None:
    for estimate in gaussian().estimates.values():
        limits, acceleration = by_hand(estimate)
        assert estimate.interval_scale == "skew_t"
        assert estimate.ci == pytest.approx(limits, rel=1e-9)
        assert abs(acceleration) > 1e-4
        assert estimate.support.evidence[-1] == engine.DOSE_RESPONSE_NEAR_FLOOR_STUDY


def test_the_wider_side_follows_the_skew() -> None:
    """The fit of ``1 - Y`` reflects each limit about one half, so the wider side swaps."""
    seed = 60000
    curve = DoseResponse(doses=(0.1,), bandwidths=(1.0,), support=law.SUPPORT)
    frame = law.sample(N, seed)
    up = _fit(frame, curve, seed)[curve.names[0]]
    flipped = frame.assign(Y=1.0 - frame["Y"])
    down = _fit(flipped, curve, seed, outcome=OracleOutcome(flip=True))[curve.names[0]]
    assert down.psi == pytest.approx(1.0 - up.psi, abs=1e-8)
    assert down.ci == pytest.approx((1.0 - up.ci[1], 1.0 - up.ci[0]), abs=1e-8)
    assert up.ci[1] - up.psi > up.psi - up.ci[0] + 1e-3
    assert down.psi - down.ci[0] > down.ci[1] - down.psi + 1e-3


def test_the_other_points_of_the_grid_do_not_move_a_pair() -> None:
    seed = 60000
    grid = audited(seed)
    for h, a0 in TARGETS:
        curve = DoseResponse(doses=(a0,), bandwidths=(h,), support=law.SUPPORT)
        alone = _fit(law.sample(N, seed), curve, seed)
        one, many = alone.estimate(h, a0), grid.estimate(h, a0)
        assert one.support == many.support
        assert one.psi == pytest.approx(many.psi, abs=1e-6)
        assert one.ci == pytest.approx(many.ci, abs=1e-6)
        # One pair's band is a pointwise normal interval, so the pair's own reaches past it.
        assert alone.band.critical_value < grid.band.critical_value
        assert alone.band_shortfalls == (one.name,)


# --------------------------------------------------------------------- the few-rows limit


def _with_df(result: Any, name: str, df: float) -> Any:
    """A copy of the pair with its df set, as a curve with that moment df would have it."""
    estimate = dataclasses.replace(result[name])
    object.__setattr__(estimate, "small_sample_df", df)
    assert estimate.effective_df == df
    return estimate


def test_the_few_rows_limit_starts_just_below_its_df() -> None:
    result = audited(60000)
    name = pair_name(1.0, 0.1)
    assert engine._few_rows(_with_df(result, name, np.nextafter(DF_SHOWN_BELOW, 0.0)))
    assert not engine._few_rows(_with_df(result, name, DF_SHOWN_BELOW))
    text = engine._few_rows_limit(_with_df(result, name, 249.99))
    # It names no side, no floor and no measured coverage.
    assert "df 249.99)" in text
    for word in ("above", "upper", "lower", "floor", "0.9", "%"):
        assert word not in text


def test_a_pair_below_the_floor_keeps_its_own_reason() -> None:
    result = audited(60000)
    for name in BELOW:
        estimate = result[name]
        assert estimate.effective_df < DF_SHOWN_BELOW
        assert "below the declared floor" in estimate.support.reason
        assert not any(limit.startswith(FEW_ROWS) for limit in estimate.support.limits)
    assert not set(BELOW) & set(result.few_rows_pairs)


def _interior(rare: bool, *, doses: tuple[float, ...] = (2.0, 2.5, 3.0)) -> Any:
    rng = np.random.default_rng(12)
    n = 3_000
    w = rng.normal(size=n)
    a = rng.normal(2.5 + 0.4 * w, 1.2)
    y = rng.binomial(1, expit((-4.6 if rare else 0.0) + 0.3 * w + 0.1 * a))
    frame = pd.DataFrame({"Y": y, "A": a, "W": w})
    curve = DoseResponse(doses=doses, bandwidths=(1.0,), support=(0.5, 4.5))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return DoseResponseTMLE(
            curve,
            outcome_learner=LogisticRegression(max_iter=1000),
            treatment_learner=LogisticRegression(max_iter=1000),
            random_state=0,
            n_folds=3,
        ).fit(frame, outcome="Y", treatment="A", covariates=["W"])


@functools.cache
def common_interior() -> Any:
    return _interior(False)


@functools.cache
def rare_interior() -> Any:
    return _interior(True)


def test_an_interior_pair_gets_the_limit_when_its_outcome_is_rare() -> None:
    common, rare = common_interior(), rare_interior()
    assert common.few_rows_pairs == ()
    assert rare.few_rows_pairs == tuple(rare.curve.names)
    assert min(cell.kish for cell in rare.pair_support) > 500


def test_the_few_rows_limit_leaves_the_bands_label_alone() -> None:
    """The records are combined before the limit joins them; see ``_fit_prepared``."""
    rare = rare_interior()
    assert rare.few_rows_pairs
    band, plain = rare.band.support, common_interior().band.support
    assert (band.label, band.reason, band.evidence) == ("supported", plain.reason, plain.evidence)
    assert band.evidence == (engine.DOSE_RESPONSE_STUDY,)
    # One pair below the floor still makes the band experimental.
    assert audited(60000).band.support.label == "experimental"


# ------------------------------------------------------------------------ the band shortfall


def _reaches_past(result: Any) -> list[str]:
    out = []
    for cell in result.pair_support:
        low, high = result[cell.name].ci
        band_low, band_high = result.band.bands[cell.name]
        if low < band_low or high > band_high:
            out.append(cell.name)
    return out


def test_an_interior_grid_lists_no_shortfall() -> None:
    result = common_interior()
    assert result.band_shortfalls == ()
    assert not any(PAST_BAND in limit for limit in result.band.support.limits)
    assert not any(result.to_frame()["past_band"])
    assert "dose_past_band" not in result.summary().note_codes


def test_a_pair_that_passes_on_one_side_is_listed_even_when_its_slice_is_wider() -> None:
    result = audited(60000)
    name = pair_name(1.0, 2.5)
    estimate = dataclasses.replace(result[pair_name(1.0, 0.1)])
    low, high = estimate.ci
    band = dataclasses.replace(result.band, bands={name: (low - 0.2, high - 1e-6)})
    assert engine._past_band({name: estimate}, band, [name]) == (name,)
    contained = dataclasses.replace(result.band, bands={name: (low, high)})
    assert engine._past_band({name: estimate}, contained, [name]) == ()


# ------------------------------------------------------------------------------- the surfaces


def _named(notes: Any, start: str) -> list[str]:
    return [line for line in notes if start in line]


@pytest.mark.parametrize("copied", [False, True], ids=["fresh", "saved"])
def test_every_surface_names_the_same_pairs(copied: bool) -> None:
    import matplotlib.pyplot as plt

    source = audited(63999)
    result = loads(dumps(source)) if copied else source
    few, past = result.few_rows_pairs, result.band_shortfalls
    assert few == source.few_rows_pairs and set(few) >= {pair_name(*p) for p in TARGETS}
    assert past and list(past) == _reaches_past(source)
    frame = result.to_frame()
    names = [cell.name for cell in result.pair_support]
    assert [n for n, flag in zip(names, frame["past_band"], strict=True) if flag] == list(past)
    limited = [
        n for n, text in zip(names, frame["support_limits"], strict=True) if FEW_ROWS in text
    ]
    assert limited == list(few)
    assert list(frame["effective_df"]) == [result[n].effective_df for n in names]
    report = result.diagnostics.support()
    assert list(report.effective_df) == [result[n].effective_df for n in names]
    shortfall = [text for text in result.band.support.limits if PAST_BAND in text]
    assert len(shortfall) == 1
    assert shortfall[0].startswith(f"At {', '.join(past)} the pair's own interval")
    for detail in ("short", "full"):
        summary = result.summary(detail=detail)
        text = " ".join(str(summary).split())
        assert {"dose_few_rows", "dose_past_band", "skew_widened"} <= set(summary.note_codes)
        assert f"the interval of {', '.join(few)}, because of a large dose weight" in text
        assert f"At {', '.join(past)} the row's own interval reaches past" in text
        assert "a large dose weight or an uncommon or extreme outcome makes misses" in text
        assert "a skewed outcome" not in text
    for band in (None, "none"):
        fig = plot_curve(result, band=band)
        notes = plot_notes(fig)
        plt.close(fig)
        assert _named(notes, f"the interval at {', '.join(few)}, so")
        drawn = _named(notes, "take the further limit on each side")
        assert len(drawn) == (0 if band == "none" else 1)
        if drawn:
            assert f"at {', '.join(past)}: there" in drawn[0]
            # One figure gives one reading of the band.
            assert len(_named(notes, "built to cover every declared pair at once")) == 1


def test_one_pair_prints_no_band_note() -> None:
    seed = 60000
    curve = DoseResponse(doses=(0.1,), bandwidths=(1.0,), support=law.SUPPORT)
    result = _fit(law.sample(N, seed), curve, seed)
    assert result.band_shortfalls == (curve.names[0],)
    assert list(result.to_frame()["past_band"]) == [True]
    codes = set(result.summary().note_codes)
    assert not codes & {"simultaneous_bands", "dose_past_band"}
    assert "dose_few_rows" in codes


def test_a_stratified_plot_names_the_pairs_of_its_own_stratum() -> None:
    import matplotlib.pyplot as plt

    rng = np.random.default_rng(3)
    n = 2_400
    v = rng.binomial(1, 0.5, n)
    a = rng.normal(2.5, 1.2, n)
    # A rare outcome in one stratum only, so only its pairs rest on few rows.
    y = rng.binomial(1, np.where(v == 1, 0.02, 0.5))
    frame = pd.DataFrame({"Y": y, "A": a, "V": v})
    curve = DoseResponse(doses=(2.0, 3.0), bandwidths=(1.0,), support=(0.5, 4.5))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        result = DoseResponseTMLE(
            curve,
            outcome_learner=LogisticRegression(max_iter=1000),
            treatment_learner=LogisticRegression(max_iter=1000),
            random_state=0,
            n_folds=3,
        ).fit(frame, outcome="Y", treatment="A", covariates=["V"], strata=["V"])
    assert result.few_rows_pairs
    assert all(name.endswith("[V=1]") for name in result.few_rows_pairs)
    for name in result.few_rows_pairs:
        assert result[name].support.evidence == (engine.DOSE_RESPONSE_STUDY,)
    seen = {}
    for stratum in ("V=0", "V=1"):
        fig = plot_curve(result, by=stratum)
        seen[stratum] = " ".join(plot_notes(fig))
        plt.close(fig)
        past = [name for name in result.band_shortfalls if name.endswith(f"[{stratum}]")]
        assert ("take the further limit" in seen[stratum]) == bool(past)
    assert "A few rows carry" not in seen["V=0"]
    assert ", ".join(result.few_rows_pairs) in seen["V=1"]


# ----------------------------------------------------------------------- the measured cells


@pytest.mark.parametrize(
    ("outcome", "fluctuation", "strata", "near"),
    [
        ("binary", "logistic", False, True),
        ("binary", "logistic", True, False),
        ("continuous", "linear", False, True),
    ],
)
def test_the_limits_state_each_configurations_own_cells(
    outcome: str, fluctuation: str, strata: bool, near: bool
) -> None:
    pairs, band = engine.dose_response_support(
        outcome=outcome, fluctuation=fluctuation, strata=strata, cross_fitted=True, weighted=False
    )
    text = " ".join(pairs.limits)
    for name, (_, n) in engine.DOSE_RESPONSE_SCENARIO_SIZES.items():
        mine = name in engine.DOSE_RESPONSE_MEASURED[outcome, fluctuation, strata].split(", ")
        assert not mine or f"n = {n:,}" in text
    assert "1,000 to 8,000" not in text
    assert "Another size or pair extrapolates from those cells." in pairs.limits
    assert (engine.DOSE_RESPONSE_NEAR_FLOOR_STUDY in pairs.evidence) == near
    assert (f"n = {engine.DOSE_RESPONSE_NEAR_FLOOR_ROWS:,}" in text) == near
    assert ("No registered cell measures a stratified pair near" in text) == strata
    assert engine.DOSE_RESPONSE_NEAR_FLOOR_STUDY not in band.evidence


def test_an_unmeasured_configuration_claims_no_cell() -> None:
    pairs, _ = engine.dose_response_support(
        outcome="continuous",
        fluctuation="logistic",
        strata=False,
        cross_fitted=True,
        weighted=False,
    )
    assert pairs.label == "experimental"
    assert len(pairs.limits) == 1 and "n = " not in pairs.limits[0]
