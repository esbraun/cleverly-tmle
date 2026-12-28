"""The null bands of the per-stratum rows of a balance-over-time table (X132 Part B, test 4.10).

A two-node panel with declared (fixed) laws: the node-2 stratum ``A1 = 1`` holds 18 rows, so
its ``2^18`` label assignments can be enumerated and the exact conditional law of each weighted
SMD computed. The Monte Carlo bands must match that law; three mutations of the redraw, each a
way the construction can go wrong, must not.
"""

from __future__ import annotations

import warnings
from dataclasses import replace
from typing import Any

import numpy as np
import pandas as pd
import pytest
from scipy.special import expit

from cleverly.longitudinal.data import LongitudinalData
from cleverly.longitudinal.sequential import Mechanism
from cleverly.sensitivity import BalanceOverTime, covariate_balance
from cleverly.sensitivity import _balance_time_bands as tb
from cleverly.sensitivity import balance_time as bt
from cleverly.sensitivity._balance_bands import (
    BALANCE_TAG,
    Contrast,
    balance_stream,
    band_rank,
    layout,
    smd,
)

DRAWS = 20_000
ROWS = 18
BOUNDS = (0.01, 1.0)


def _panel() -> dict[str, Any]:
    """The fixed-score two-node case: 18 rows with ``A1 = 1``, 4 with ``A1 = 0``."""
    rng = np.random.default_rng(3)
    n0 = 4
    n = ROWS + n0
    w = np.r_[np.linspace(-1.5, 1.5, ROWS), np.full(n0, 3.0)]
    l1 = rng.normal(size=n)
    p1 = np.r_[np.full(ROWS, 0.6), np.full(n0, 0.2)]
    a1 = np.r_[np.ones(ROWS), np.zeros(n0)]
    l2 = rng.normal(size=n) + 0.5 * w
    p2 = expit(1.2 * w)
    # The observed labels split the stratum at W = 0, so the observed groups' spread of W is
    # small: the witness of the held-spread mutation.
    a2 = (w > 0).astype(float)
    a2[ROWS:] = [0, 1, 0, 1]
    frame = pd.DataFrame({"W": w, "L1": l1, "A1": a1, "L2": l2, "A2": a2, "Y": rng.normal(size=n)})
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        data = LongitudinalData.from_frame(
            frame,
            outcome="Y",
            treatment=["A1", "A2"],
            baseline=["W"],
            time_varying=[["L1"], ["L2"]],
        )
    mechanism = Mechanism(
        treatment=({}, {}),
        censoring=({}, {}),
        treatment_observed=(np.column_stack([1 - p1, p1]), np.column_stack([1 - p2, p2])),
        censoring_observed=(),
    )
    exposures, _ = bt.longitudinal_exposures(data, mechanism, BOUNDS, feedback=True)
    base = np.ones(n)
    rows: list[bt.TimeBalanceRow] = []
    for exposure in exposures:
        rows.extend(bt._cells(exposure, base)[0])
    return {
        "exposures": exposures,
        "rows": rows,
        "base": base,
        "w": w,
        "l1": l1,
        "l2": l2,
        "p1": p1,
        "p2": p2,
        "n": n,
    }


@pytest.fixture(scope="module")
def panel() -> dict[str, Any]:
    return _panel()


@pytest.fixture(scope="module")
def enumerated(panel: dict[str, Any]) -> dict[str, Any]:
    """The seam: the stratum's layer and the exact law of its SMDs over every assignment."""
    sources, _, _ = tb._sources(panel["exposures"], panel["rows"], panel["base"], None, {})
    (source,) = [s for s in sources if s.diagnostic == "confounding" and s.exposure == "A2"]
    (stratum,) = [s for s in source.strata if s.layers[0].n == ROWS]
    (layer,) = stratum.layers
    labels = ((np.arange(2**ROWS)[:, None] >> np.arange(ROWS)) & 1).astype(np.int8)
    # The exact law comes from the panel's declared node-2 score, not from the code: the
    # stratum A1 = 1 is the panel's first ROWS rows.
    law = np.column_stack([1 - panel["p2"], panel["p2"]])[:ROWS]
    probability = np.prod(np.where(labels == 1, law[:, 1], law[:, 0]), axis=1)
    return {
        "stratum": stratum,
        "layer": layer,
        "labels": labels,
        "probability": probability,
        "exact": smd(layer.layout(), labels),
    }


def _exact_p(values: np.ndarray, probability: np.ndarray, observed: np.ndarray) -> np.ndarray:
    out = []
    for column, value in enumerate(observed):
        drawn = values[:, column]
        empty = ~np.isfinite(drawn)
        high = probability[(drawn >= value) | empty].sum()
        low = probability[(drawn <= value) | empty].sum()
        out.append(min(1.0, 2.0 * min(high, low)))
    return np.array(out)


def _quantile(values: np.ndarray, probability: np.ndarray, level: float) -> np.ndarray:
    out = []
    for column in range(values.shape[1]):
        drawn = np.where(np.isfinite(values[:, column]), values[:, column], np.inf)
        order = np.argsort(drawn)
        out.append(drawn[order][np.searchsorted(np.cumsum(probability[order]), level)])
    return np.array(out)


def _observed(panel: dict[str, Any], layer: Any) -> np.ndarray:
    return np.array([panel["rows"][key].smd_weighted for key in layer.keys])


def test_the_stratum_reads_the_declared_law(
    panel: dict[str, Any], enumerated: dict[str, Any]
) -> None:
    """The redraw law, the bounded denominators and the covariates are the panel's own."""
    stratum, layer = enumerated["stratum"], enumerated["layer"]
    law = np.column_stack([1 - panel["p2"], panel["p2"]])[:ROWS]
    np.testing.assert_allclose(stratum.law, law, rtol=1e-12)
    np.testing.assert_allclose(layer.layout().score, law, rtol=1e-12)
    # Node 2's confounding denominator: the bounded product of the node-1 factor and g_2(a).
    expected = np.clip(panel["p1"][:ROWS, None] * law, *BOUNDS)
    np.testing.assert_allclose(layer.layout().clipped, expected, rtol=1e-12)
    # The covariates up to node 2, each up to a shift (an SMD does not see one).
    matrix = np.asarray(layer.layout().matrix)
    for column, name in enumerate(("w", "l1", "l2")):
        shift = matrix[:, column] - panel[name][:ROWS]
        np.testing.assert_allclose(shift, shift[0], atol=1e-12)


def test_the_layout_reproduces_the_table(panel: dict[str, Any], enumerated: dict[str, Any]) -> None:
    """The stratum's layout at the observed labels gives the table's weighted SMDs."""
    layer = enumerated["layer"]
    np.testing.assert_allclose(
        smd(layer.layout(), layer.treatment[None, :])[0], _observed(panel, layer), rtol=1e-12
    )


def test_monte_carlo_bands_match_the_exact_law(
    panel: dict[str, Any], enumerated: dict[str, Any]
) -> None:
    bands = tb.time_bands(
        panel["exposures"],
        panel["rows"],
        base=panel["base"],
        cluster=None,
        draws=DRAWS,
        seed_of=lambda: 7,
        omitted={},
    )
    assert bands.reference == "randomization" and bands.draws == DRAWS and bands.seed == 7
    layer = enumerated["layer"]
    observed = _observed(panel, layer)
    exact_p = _exact_p(enumerated["exact"], enumerated["probability"], observed)
    for column, key in enumerate(layer.keys):
        tail = exact_p[column] / 2
        tolerance = 5 * 2 * np.sqrt(tail * (1 - tail) / DRAWS) + 4 / DRAWS
        assert abs(bands.p[key] - exact_p[column]) <= tolerance
    # The band's ends sit at the exact law's rank / B quantiles, within Monte Carlo error.
    level = band_rank(DRAWS, bands.family) / DRAWS
    tolerance = 5 * np.sqrt(level * (1 - level) / DRAWS)
    exact = enumerated["exact"]
    probability = enumerated["probability"]
    for column, key in enumerate(layer.keys):
        drawn = exact[:, column]
        low, high = bands.low[key], bands.high[key]
        below = np.where(np.isfinite(drawn), drawn, -np.inf)
        above = np.where(np.isfinite(drawn), drawn, np.inf)
        assert probability[below < low].sum() <= level + tolerance
        assert probability[below <= low].sum() >= level - tolerance
        assert probability[above > high].sum() <= level + tolerance
        assert probability[above >= high].sum() >= level - tolerance
        assert bands.finding[key] == (observed[column] < low or observed[column] > high)


def test_the_redraw_matches_the_exact_moments(enumerated: dict[str, Any]) -> None:
    """The seam's draws have the exact law's mean and 2.5% / 97.5% quantiles."""
    drawn = tb.stratum_null_draws(enumerated["stratum"], DRAWS, np.random.default_rng(1))[0]
    exact, probability = enumerated["exact"], enumerated["probability"]
    finite = np.where(np.isfinite(exact), exact, 0.0)
    mean = probability @ finite
    sd = np.sqrt(probability @ finite**2 - mean**2)
    assert np.all(np.abs(np.nanmean(drawn, axis=0) - mean) <= 5 * sd / np.sqrt(DRAWS))
    # The draws' 2.5% and 97.5% quantiles sit at those levels of the exact law (an empty
    # group ranks last), within Monte Carlo error; the law has atoms, so read its CDF.
    ranked = np.where(np.isfinite(drawn), drawn, np.inf)
    exact_ranked = np.where(np.isfinite(exact), exact, np.inf)
    for level in (0.025, 0.975):
        tolerance = 5 * np.sqrt(level * (1 - level) / DRAWS)
        quantile = np.quantile(ranked, level, axis=0, method="inverted_cdf")
        for column, value in enumerate(quantile):
            assert probability[exact_ranked[:, column] < value].sum() <= level + tolerance
            assert probability[exact_ranked[:, column] <= value].sum() >= level - tolerance


def _wide_gap(mutant: np.ndarray, exact: np.ndarray, probability: np.ndarray) -> float:
    """The largest gap between the mutant's and the exact law's 2.5% or 97.5% quantiles."""
    return float(
        max(
            np.max(
                np.abs(_quantile(mutant, probability, level) - _quantile(exact, probability, level))
            )
            for level in (0.025, 0.975)
        )
    )


def test_holding_the_observed_own_factor_moves_the_band(enumerated: dict[str, Any]) -> None:
    """Mutation: the bounded weight is not recomputed at each draw's label."""
    layer = enumerated["layer"]
    own = layer.layout().clipped[np.arange(ROWS), layer.treatment]
    held = replace(layer.layout(), clipped=np.column_stack([own, own]))
    mutant = smd(held, enumerated["labels"])
    assert _wide_gap(mutant, enumerated["exact"], enumerated["probability"]) > 0.5


def test_holding_the_observed_spread_moves_the_band(
    panel: dict[str, Any], enumerated: dict[str, Any]
) -> None:
    """Mutation: the spread is the observed groups', not each draw's."""
    layer = enumerated["layer"]
    lay = layer.layout()
    labels = enumerated["labels"]
    variance = []
    with np.errstate(divide="ignore", invalid="ignore"):
        for arm in (0, 1):
            weight = np.where(labels == arm, lay.base, 0.0)
            total = weight.sum(axis=1)
            first = weight @ lay.matrix
            second = weight @ lay.matrix**2
            effective = total - (weight @ lay.base) / total
            variance.append((second - first * (first / total[:, None])) / effective[:, None])
        drawn_spread = np.sqrt((variance[0] + variance[1]) / 2)
        observed_spread = np.array([panel["rows"][key].spread for key in layer.keys])
        mutant = enumerated["exact"] * drawn_spread / observed_spread
    assert _wide_gap(mutant, enumerated["exact"], enumerated["probability"]) > 0.5


def test_redrawing_an_earlier_node_moves_the_band(
    panel: dict[str, Any], enumerated: dict[str, Any]
) -> None:
    """Mutation: the earlier node is redrawn too, so the stratum and the prefix are not held."""
    rng = np.random.default_rng(2)
    covariates = np.column_stack([panel["w"], panel["l1"], panel["l2"]])
    p1, p2 = panel["p1"], panel["p2"]
    law = np.column_stack([1 - p2, p2])
    drawn = []
    for _ in range(4000):
        stratum = rng.random(panel["n"]) < p1
        if stratum.sum() < 4:
            continue
        lay = layout(
            law[stratum],
            np.clip(p1[stratum, None] * law[stratum], *BOUNDS),
            np.ones(int(stratum.sum())),
            covariates[stratum],
            (Contrast(1, (0,), None, (1, 0)),),
        )
        labels = (rng.random(int(stratum.sum())) < p2[stratum]).astype(np.int8)
        drawn.append(smd(lay, labels[None, :])[0])
    mutant_sd = np.nanstd(np.array(drawn), axis=0)
    exact, probability = enumerated["exact"], enumerated["probability"]
    finite = np.where(np.isfinite(exact), exact, 0.0)
    exact_sd = np.sqrt(probability @ finite**2 - (probability @ finite) ** 2)
    assert np.max(mutant_sd / exact_sd) > 1.25


def test_feedback_rows_and_small_strata_carry_no_band(panel: dict[str, Any]) -> None:
    bands = tb.time_bands(
        panel["exposures"],
        panel["rows"],
        base=panel["base"],
        cluster=None,
        draws=DRAWS,
        seed_of=lambda: 7,
        omitted={},
    )
    for index, row in enumerate(panel["rows"]):
        if row.diagnostic == "feedback" or row.history == "A1 = 0":
            assert index not in bands.low
    # The A1 = 0 stratum expects fewer than e_min rows in a group; W is constant there.
    assert any(tb.SMALL_STRATUM in note for note in bands.notes)
    assert bands.family == 5


def test_seed_replay_and_exposure_streams(panel: dict[str, Any]) -> None:
    def call(seed: int, omitted: dict[int, str]) -> tb.TimeBands:
        return tb.time_bands(
            panel["exposures"],
            panel["rows"],
            base=panel["base"],
            cluster=None,
            draws=DRAWS,
            seed_of=lambda: seed,
            omitted=omitted,
        )

    first, again, other = call(11, {}), call(11, {}), call(12, {})
    assert first.low == again.low and first.p == again.p
    assert first.p != other.p
    # A row's draws do not depend on which other exposures the call bands.
    alone = call(11, {0: "left out"})
    for key, value in alone.p.items():
        assert value == first.p[key]
    # The point table's stream is unchanged; an exposure's stream is a different one.
    point = np.random.default_rng(np.random.SeedSequence([11, BALANCE_TAG])).random(4)
    np.testing.assert_array_equal(balance_stream(11).random(4), point)
    assert not np.array_equal(tb.exposure_stream(11, "confounding", "A2").random(4), point)


@pytest.mark.parametrize("family", [1, 200])
def test_minimum_expected_count(family: int) -> None:
    e_min = tb.minimum_expected(family)
    target = 0.05 / (4 * family)
    assert np.exp(-e_min) * (1 + e_min) < target
    assert np.exp(-(e_min - 1e-6)) * (1 + e_min - 1e-6) >= target - 1e-12
    if family == 200:
        assert 12 <= e_min <= 15


def test_draws_below_the_family_floor_and_clusters_raise(panel: dict[str, Any]) -> None:
    kwargs: dict[str, Any] = {"base": panel["base"], "seed_of": lambda: 1, "omitted": {}}
    with pytest.raises(ValueError, match="at least 200"):
        tb.time_bands(panel["exposures"], panel["rows"], cluster=None, draws=100, **kwargs)
    cluster = np.arange(panel["n"]) // 2
    with pytest.raises(ValueError, match="clustered fit"):
        tb.time_bands(panel["exposures"], panel["rows"], cluster=cluster, draws=1000, **kwargs)
    clustered = tb.time_bands(
        panel["exposures"], panel["rows"], cluster=cluster, draws=None, **kwargs
    )
    # The normal reference over time is descriptive: null-form SEs, no band or finding.
    assert clustered.reference is None and clustered.draws is None and clustered.family == 0
    assert clustered.se and not clustered.low and not clustered.p and not clustered.finding
    assert any(tb.NORMAL_UNCALIBRATED in note for note in clustered.notes)


def test_the_gated_normal_form_bands_a_clustered_call(
    panel: dict[str, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    """The form the study reads: the normal bands and findings the descriptive form withholds."""
    monkeypatch.setattr(tb, "_NORMAL_FORM", "gated")
    cluster = np.arange(panel["n"]) // 2
    clustered = tb.time_bands(
        panel["exposures"], panel["rows"], base=panel["base"], cluster=cluster, draws=None,
        seed_of=lambda: 1, omitted={},
    )  # fmt: skip
    assert clustered.reference == "normal_clustered" and clustered.family > 0
    banded = [key for key, value in clustered.low.items() if np.isfinite(value)]
    assert banded and all(clustered.high[key] > clustered.low[key] for key in banded)


def test_above_the_work_cap_the_band_is_normal(
    panel: dict[str, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(tb, "_WORK_CAP", 10)
    bands = tb.time_bands(
        panel["exposures"],
        panel["rows"],
        base=panel["base"],
        cluster=None,
        draws=None,
        seed_of=lambda: 1,
        omitted={},
    )
    assert bands.reference is None and bands.seed is None and not bands.finding
    assert any("work cap" in note and "draws=" in note for note in bands.notes)


@pytest.mark.parametrize("above", [False, True])
def test_the_shipped_work_cap_reduces_the_default_draws(
    panel: dict[str, Any], monkeypatch: pytest.MonkeyPatch, above: bool
) -> None:
    """Up to 6e10 multiply-adds a default call keeps every draw; past that it takes fewer."""
    _, every, _ = tb._sources(panel["exposures"], panel["rows"], panel["base"], None, {})
    cells = sum(layer.n * max(layer.rows, 1) for layer, _ in every)
    chosen: list[tuple[int, int]] = []

    def record(sources: Any, observed: Any, family: int, draws: int, seed: int) -> Any:
        chosen.append((family, draws))
        return tb._empty_columns()

    monkeypatch.setattr(tb, "_redraws", record)
    call: dict[str, Any] = {"cluster": None, "draws": None, "seed_of": lambda: 1, "omitted": {}}
    tb.time_bands(panel["exposures"], panel["rows"], base=panel["base"], **call)
    ((family, wanted),) = chosen
    assert wanted == max(2000, 800 * family)
    price = 6 * 10**10 // (wanted * cells) + above
    monkeypatch.setattr(tb, "_WORK_PER_DRAW", price)
    tb.time_bands(panel["exposures"], panel["rows"], base=panel["base"], **call)
    assert chosen[1] == (family, 6 * 10**10 // (price * cells) if above else wanted)
    assert (chosen[1][1] < wanted) is above


# ------------------------------------------------------------------ on a fit


@pytest.fixture(scope="module")
def fitted() -> Any:
    from sklearn.linear_model import LinearRegression, LogisticRegression

    from cleverly import CausalStudy, LongitudinalTreatment, RegimeMean
    from cleverly.datasets import make_longitudinal

    frame, _ = make_longitudinal(n=600, seed=0)
    study = CausalStudy(
        frame,
        design=LongitudinalTreatment(
            outcome="Y",
            treatment=["A1", "A2"],
            baseline=["W1", "W2"],
            time_varying=[[], ["L2"]],
            censoring=["C1", "C2"],
        ),
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return study.identify(RegimeMean({"always": 1, "never": 0})).estimate(
            outcome_learner=LinearRegression(),
            treatment_learner=LogisticRegression(max_iter=1000),
            censoring_learner=LogisticRegression(max_iter=1000),
            n_folds=3,
            random_state=0,
        )


def test_a_cross_fitted_fit_carries_bands(fitted: Any) -> None:
    balance = covariate_balance(fitted)
    assert isinstance(balance, BalanceOverTime)
    assert balance.reference == "randomization" and balance.seed == 0
    assert balance.family_size > 0 and balance.band_level is not None
    assert balance.draws == max(2000, 800 * balance.family_size)
    banded = {r.diagnostic for r in balance.rows if np.isfinite(r.smd_null_low)}
    assert banded == {"confounding", "censoring"}
    assert all(np.isnan(r.smd_null_low) for r in balance.rows if r.diagnostic == "feedback")
    assert balance.band_note is not None and "Feedback rows carry no band" in balance.band_note
    frame = balance.to_frame()
    assert {"smd_null_low", "smd_null_high", "smd_weighted_p", "finding"} <= set(frame.columns)
    # The point columns do not move with the bands, and the seed replays them.
    bare = covariate_balance(fitted, draws=0)
    assert bare.reference is None and bare.band_note is not None and "draws=0" in bare.band_note
    for banded_row, row in zip(balance.rows, bare.rows, strict=True):
        assert banded_row.smd_weighted == row.smd_weighted
        assert banded_row.smd_unweighted == row.smd_unweighted
    replay = covariate_balance(fitted, random_state=balance.seed)
    assert [r.smd_weighted_p for r in replay.rows] == pytest.approx(
        [r.smd_weighted_p for r in balance.rows], nan_ok=True
    )
    assert len(balance.findings) == sum(r.finding for r in balance.rows)


def test_an_in_sample_fit_names_why_it_has_no_band() -> None:
    from tests.unit._capability_sweep_support import fit_ltmle

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        balance = covariate_balance(fit_ltmle())
    assert balance.reference is None and balance.family_size == 0
    assert balance.band_note is not None
    assert "fitted on the rows it is read on" in balance.band_note
