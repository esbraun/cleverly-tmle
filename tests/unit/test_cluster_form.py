"""The clustered arm correction as a quadratic form, against dense matrices (X313).

Each oracle here is built from the shipped variance functions and from the rows. The matrix ``H`` of
the variance terms is read off :func:`~cleverly.inference.cluster.cluster_terms` one cluster at a
time. The working covariance of an arm's fitted totals is that of ``w h (e - h eps)`` with
independent unit-variance ``e`` and ``eps`` its weighted fit, built from an ``n`` by ``n``
projection. So no formula of the library's ``O(J)`` form is reused, and each mutation below drops
one term of it.
"""

from __future__ import annotations

import dataclasses
import math
from typing import Any

import numpy as np
import pytest
from scipy import stats

from cleverly.inference import cluster as module
from cleverly.inference.cluster import (
    ArmTotals,
    ClusterForm,
    ClusterInput,
    cluster_reads,
    cluster_sums,
    cluster_terms,
    cross_validated_variance,
    deciding_clusters_df,
    fold_cluster_terms,
    fold_codes,
    fold_scales,
    influence_variance,
)
from cleverly.inference.influence import ArmLeverage


@dataclasses.dataclass
class Design:
    """The rows of one estimate: its arms' masks and weights, its centring mass and its folds."""

    cluster: np.ndarray
    weights: np.ndarray
    arms: list[tuple[float, np.ndarray, np.ndarray]]  # gradient, mask, clever covariate
    mass: np.ndarray
    folds: list[np.ndarray] | None = None

    @property
    def codes(self) -> np.ndarray | None:
        return None if self.folds is None else fold_codes(self.cluster, self.folds)


def _rows(sizes: np.ndarray) -> np.ndarray:
    return np.repeat(np.arange(sizes.size), sizes)


def _design(kind: str) -> Design:
    rng = np.random.default_rng(17)
    sizes = rng.integers(3, 14, 18)
    sizes[0] = 40
    cluster = _rows(sizes)
    n = cluster.size
    x = rng.normal(size=n)
    p = np.clip(1.0 / (1.0 + np.exp(0.4 - 0.9 * x)), 0.05, 0.95)
    a = rng.binomial(1, p)
    w = np.ones(n)
    folds = None
    if kind == "by_cluster":
        a = (np.arange(18) % 3 == 0).astype(int)[cluster]
    if kind in ("weighted", "folds_weighted"):
        w = np.exp(rng.normal(size=n))
    mass = w.copy()
    scope = np.ones(n, bool)
    if kind == "stratum":
        scope = rng.binomial(1, 0.4, n).astype(bool) & (cluster != 5)
        mass = w * scope
    if kind.startswith("folds"):
        folds = [np.flatnonzero(cluster % 3 == v) for v in range(3)]
    one, zero = scope & (a == 1), scope & (a == 0)
    arms = [(1.0, one, 1.0 / p), (-1.0, zero, 1.0 / (1.0 - p))]
    if kind == "att":
        # Clusters 3 and 9 hold no treated row: their centring share is 0 and they are read.
        a = np.where(np.isin(cluster, (3, 9)), 0, a)
        one, zero = a == 1, a == 0
        arms = [(1.0, one, np.ones(n)), (-1.0, zero, p / (1.0 - p))]
        mass = w * one
    return Design(cluster, w, arms, mass, folds)


KINDS = ["unit", "weighted", "by_cluster", "stratum", "att", "folds", "folds_weighted"]


def _pieces(design: Design, seed: int = 0) -> tuple[ClusterForm, dict[str, Any]]:
    """The library's form on a drawn curve, and the row-level pieces of the oracle."""
    rng = np.random.default_rng(seed)
    n, j = design.cluster.size, int(design.cluster.max()) + 1
    codes = design.codes
    whole = design.mass.sum()
    row_scale = np.full(n, n / whole)
    if design.folds is not None:
        for index in design.folds:
            row_scale[index] = n / (len(design.folds) * design.mass[index].sum())
    placed = design.mass * rng.normal(size=n)
    plug = placed - design.mass * placed.sum() / whole
    curve = row_scale * plug
    fitted = []
    for gradient, mask, h in design.arms:
        wh = design.weights * h * mask
        e = rng.normal(size=n)
        residual = wh * (e - h * (wh @ e) / (wh @ (h * mask)))
        curve = curve + gradient * row_scale * residual
        fitted.append(residual)
    shares, read = cluster_reads(curve, design.cluster, design.mass, codes)
    totals = []
    for (gradient, mask, h), residual in zip(design.arms, fitted, strict=True):
        wh = design.weights * h * mask
        mass = np.bincount(design.cluster, weights=wh * h, minlength=j)
        square = np.bincount(design.cluster, weights=wh**2, minlength=j)
        totals.append(
            (
                gradient,
                ArmTotals(
                    mass / mass.sum(),
                    square / square.sum(),
                    cluster_sums(row_scale * residual, design.cluster),
                    shares,
                    read,
                ),
            )
        )
    item = ClusterInput(1.0, shares, read, totals=cluster_sums(curve, design.cluster))
    form = ClusterForm([item], totals, codes)
    return form, {"curve": curve, "scale": row_scale, "arms": totals, "input": item}


def _terms(design: Design, curve: np.ndarray) -> np.ndarray:
    if design.folds is None:
        return cluster_terms(curve, design.cluster, design.mass).variance
    return fold_cluster_terms(curve, design.folds, design.cluster, design.mass).variance


def _dense_h(design: Design, curve: np.ndarray) -> np.ndarray:
    """``H`` by columns: the shipped terms' change when one cluster's total moves by 1."""
    j = int(design.cluster.max()) + 1
    first = np.array([np.flatnonzero(design.cluster == g)[0] for g in range(j)])
    base = _terms(design, curve)
    columns = []
    for g in range(j):
        read = design.mass[design.cluster == g].sum() > 0 or np.any(curve[design.cluster == g])
        if not read:
            columns.append(np.zeros(j))
            continue
        moved = curve.copy()
        moved[first[g]] += 1.0
        columns.append(_terms(design, moved) - base)
    return np.column_stack(columns)


def _dense_arm(design: Design, scale: np.ndarray, index: int) -> np.ndarray:
    """The covariance of one arm's fitted totals, in units of the variance of its unfitted sum.

    ``scale`` is the row scale of the curve over that of the whole mass (1 without folds).
    """
    _, mask, h = design.arms[index]
    wh = design.weights * h * mask
    fit = np.diag(wh) - np.outer(wh * h, wh) / (wh @ h)
    indicator = np.equal.outer(np.arange(design.cluster.max() + 1), design.cluster).astype(float)
    totals = indicator @ (np.diag(scale) @ fit)
    return totals @ totals.T / float(np.sum(wh**2))


def _oracle(design: Design, pieces: dict[str, Any], corrected: bool = True) -> dict[str, Any]:
    n = design.cluster.size
    curve = pieces["curve"]
    h = _dense_h(design, curve)
    relative = pieces["scale"] * design.mass.sum() / n
    c = np.array([relative[design.cluster == g][0] for g in range(h.shape[0])])
    terms = h @ cluster_sums(curve, design.cluster)
    base = float(terms @ terms)
    levels, blocks, parts, decided = [], [], [], np.zeros(h.shape[0])
    plug = terms.copy()
    for index, (gradient, arm) in enumerate(pieces["arms"]):
        covariance = _dense_arm(design, relative, index)
        levels.append(float(np.trace(h @ covariance @ h.T)))
        _, mask, clever = design.arms[index]
        wh = design.weights * clever * mask
        q = np.bincount(design.cluster, weights=wh**2, minlength=h.shape[0]) / np.sum(wh**2)
        unit = max(float(np.trace(covariance)), 0.5 * float(np.sum(c**2 * q)))
        variance = gradient**2 * float(arm.total @ arm.total) / unit
        blocks.append(variance * h @ covariance @ h.T)
        own = gradient * h @ arm.total
        parts.append(float(own @ own))
        plug = plug - own
        decided += variance * c**2 * q
    share = np.bincount(design.cluster, weights=design.mass) / design.mass.sum()
    rest = h @ np.diag(c**2 * share**2) @ h.T
    v_p = float(plug @ plug) / float(np.trace(rest))
    blocks.append(v_p * rest)
    decided += v_p * c**2 * share**2
    factors = [min(max(1.0 / level, 1.0), 2.0) for level in levels]
    total = min(
        base + sum((m - 1.0) * part for m, part in zip(factors, parts, strict=True)),
        max(factors) * base,
    )
    m = [*factors, 1.0] if corrected else [1.0] * (len(factors) + 1)
    spread = sum(
        (m[i] ** 2 if i == k else 1.0) * float(np.sum(first * second))
        for i, first in enumerate(blocks)
        for k, second in enumerate(blocks)
    )
    mean = sum(m_i * float(np.trace(block)) for m_i, block in zip(m, blocks, strict=True))
    return {
        "base": base,
        "levels": levels,
        "multiplier": total / base,
        "d1": mean**2 / spread,
        "d2": deciding_clusters_df(decided),
    }


@pytest.mark.parametrize("kind", KINDS)
def test_the_form_is_the_dense_one(kind: str) -> None:
    design = _design(kind)
    form, pieces = _pieces(design)
    exact = _oracle(design, pieces)
    n = design.cluster.size
    shipped = (
        influence_variance(pieces["curve"], design.cluster, design.mass)
        if design.folds is None
        else float(np.sum(_terms(design, pieces["curve"]) ** 2)) / n**2
    )
    assert form.base / n**2 == pytest.approx(shipped, rel=1e-12)
    assert form.base == pytest.approx(exact["base"], rel=1e-10)
    assert form.levels == pytest.approx(exact["levels"], rel=1e-10)
    assert form.multiplier == pytest.approx(exact["multiplier"], rel=1e-10)
    assert form.reference_df == pytest.approx(exact["d1"], rel=1e-9)
    assert form.deciding_df == pytest.approx(exact["d2"], rel=1e-9)
    refit = ClusterForm([pieces["input"]], pieces["arms"], design.codes, corrected=False)
    plain = _oracle(design, pieces, corrected=False)
    assert refit.reference_df == pytest.approx(plain["d1"], rel=1e-9)


def test_the_fold_terms_are_the_cross_validated_variance() -> None:
    design = _design("folds_weighted")
    form, pieces = _pieces(design)
    n = design.cluster.size
    assert design.folds is not None
    raw = pieces["curve"].copy()
    for index in design.folds:
        raw[index] *= len(design.folds) * index.size / n
    shipped = cross_validated_variance(raw, design.folds, design.cluster, design.mass)
    assert form.base / n**2 == pytest.approx(shipped, rel=1e-12)


@pytest.mark.parametrize("kind", ["unit", "weighted", "att", "folds_weighted"])
def test_the_level_is_the_expectation_of_the_shipped_variance(kind: str) -> None:
    """A Monte Carlo mean of the shipped variance over fitted residual totals, so the oracle's own
    matrix is checked too: within four standard errors on 20,000 draws."""
    design = _design(kind)
    form, pieces = _pieces(design)
    h = _dense_h(design, pieces["curve"])
    relative = pieces["scale"] * design.mass.sum() / design.cluster.size
    rng = np.random.default_rng(5)
    for index, level in enumerate(form.levels):
        _, mask, clever = design.arms[index]
        rows = np.flatnonzero(mask)
        wh, own = design.weights[rows] * clever[rows], clever[rows]
        e = rng.normal(size=(20_000, rows.size))
        fitted = relative[rows] * wh * (e - np.outer(e @ wh, own) / (wh @ own))
        indicator = np.equal.outer(design.cluster[rows], np.arange(h.shape[0])).astype(float)
        drawn = np.sum(((fitted @ indicator) @ h.T) ** 2, axis=1) / np.sum(wh**2)
        error = drawn.std(ddof=1) / math.sqrt(drawn.size)
        assert abs(drawn.mean() - level) < 4.0 * error


def _mutated(monkeypatch: pytest.MonkeyPatch, name: str) -> None:
    """One term of the form dropped or read wrongly."""
    centred, covariance = module._Centred, module._WorkingCovariance
    original = covariance.__init__
    if name == "s = 0":
        plain = centred.__init__

        def uncentred(self: Any, centring: Any, read: Any, folds: Any) -> None:
            plain(self, centring, read, folds)
            self.share = np.zeros_like(self.share)
            held = self.sums(read.astype(float))[self.block]
            self.scale = np.where(read, np.sqrt((held - 1.0) / held), 0.0)

        monkeypatch.setattr(centred, "__init__", uncentred)
        return
    if name == "folds read as one":
        plain = centred.__init__
        monkeypatch.setattr(
            centred,
            "__init__",
            lambda self, centring, read, folds: plain(self, centring, read, None),
        )
        return
    if name == "D_c dropped":
        monkeypatch.setattr(module, "fold_scales", lambda centring, folds: np.ones(centring.size))
        return

    def changed(self: Any, own: Any, kappa: Any, x: Any, y: Any) -> None:
        if name == "l for q":
            kappa, x = y, y
        elif name == "cross terms dropped":
            x = np.zeros_like(x)
        elif name == "arms centred together":
            y = np.zeros_like(y)
        original(self, own, kappa, x, y)

    monkeypatch.setattr(covariance, "__init__", changed)


MUTATIONS = [
    ("s = 0", "by_cluster"),
    ("l for q", "weighted"),
    ("cross terms dropped", "unit"),
    ("arms centred together", "unit"),
    ("folds read as one", "folds"),
    ("D_c dropped", "folds_weighted"),
]


@pytest.mark.parametrize(("name", "kind"), MUTATIONS)
def test_each_term_of_the_form_is_needed(
    monkeypatch: pytest.MonkeyPatch, name: str, kind: str
) -> None:
    design = _design(kind)
    form, pieces = _pieces(design)
    exact = _oracle(design, pieces)
    _mutated(monkeypatch, name)
    wrong = ClusterForm([pieces["input"]], pieces["arms"], design.codes)
    assert max(abs(a / b - 1.0) for a, b in zip(wrong.levels, exact["levels"], strict=True)) > 1e-4
    assert abs(wrong.reference_df / exact["d1"] - 1.0) > 1e-3
    assert form.reference_df == pytest.approx(exact["d1"], rel=1e-9)


def test_the_diagonal_reads_the_fold_scale_squared(monkeypatch: pytest.MonkeyPatch) -> None:
    """The mutation: ``c`` in place of ``c ** 2`` on the diagonal of the working covariance."""
    design = _design("folds_weighted")
    _, pieces = _pieces(design)
    exact = _oracle(design, pieces)
    original = module._WorkingCovariance.__init__
    scale = fold_scales(pieces["input"].centring, design.codes)
    monkeypatch.setattr(
        module._WorkingCovariance,
        "__init__",
        lambda self, own, kappa, x, y: original(self, own, kappa / scale, x, y),
    )
    wrong = ClusterForm([pieces["input"]], pieces["arms"], design.codes)
    assert max(abs(a / b - 1.0) for a, b in zip(wrong.levels, exact["levels"], strict=True)) > 1e-3


def _strata(monkeypatch: pytest.MonkeyPatch, name: str) -> tuple[float, float]:
    """The ``d_1`` of a difference of two strata that split 8 and 16 clusters, and a misreading.

    It is the ``d_1`` of a refit variance, whose factors are 1. In a corrected one the factor of an
    arm that is the whole stratum undoes a common scale of its terms.
    """
    rng = np.random.default_rng(9)
    inside = [np.r_[np.full(8, 1.0 / 8.0), np.zeros(16)], np.r_[np.zeros(8), np.full(16, 1 / 16)]]
    items, arms = [], []
    for sign, share in zip((1.0, -1.0), inside, strict=True):
        total = np.sqrt(share) * rng.normal(size=24)
        total -= share * total.sum()
        items.append(ClusterInput(sign, share, share > 0, totals=total))
        arms.append((sign, ArmTotals(share, share, total, share, share > 0)))
    exact = ClusterForm(items, arms, corrected=False).reference_df
    if name == "one centring for all inputs":
        whole, read = np.full(24, 1.0 / 24.0), np.ones(24, bool)
        items = [dataclasses.replace(item, centring=whole, read=read) for item in items]
        arms = [(g, dataclasses.replace(arm, centring=whole, read=read)) for g, arm in arms]
    else:
        plain = module._Centred.__init__

        def common(self: Any, centring: Any, read: Any, folds: Any) -> None:
            plain(self, centring, read, folds)
            self.scale = np.where(
                read, math.sqrt(23.0 / 24.0) / (1.0 - np.asarray(centring, dtype=float)), 0.0
            )

        monkeypatch.setattr(module._Centred, "__init__", common)
    return exact, ClusterForm(items, arms, corrected=False).reference_df


@pytest.mark.parametrize("name", ["one centring for all inputs", "one common (J - 1) / J"])
def test_a_difference_of_strata_reads_each_centring(
    monkeypatch: pytest.MonkeyPatch, name: str
) -> None:
    exact, wrong = _strata(monkeypatch, name)
    # Two arms of 8 and 16 equal clusters whose variances weigh v1 and v2.
    assert 7.0 < exact < 22.0
    assert abs(wrong / exact - 1.0) > 5e-4


@pytest.mark.parametrize("name", ["plug-in dropped", "every m = 1", "shares by row"])
def test_the_reference_df_reads_every_part(name: str) -> None:
    """Three misreadings of ``d_1``: without the plug-in block, at factors of 1 for a corrected
    variance, and with an arm's rows counted in place of its variance shares."""
    design = _design("by_cluster")
    form, pieces = _pieces(design)
    exact = _oracle(design, pieces)["d1"]
    assert form.reference_df == pytest.approx(exact, rel=1e-9)
    assert max(form.factors) > 1.05
    item, arms = pieces["input"], pieces["arms"]
    if name == "every m = 1":
        wrong = ClusterForm([item], arms, corrected=False).reference_df
    elif name == "plug-in dropped":
        silent = np.sum([gradient * arm.total for gradient, arm in arms], axis=0)
        wrong = ClusterForm([dataclasses.replace(item, totals=silent)], arms).reference_df
    else:
        counted = []
        for (gradient, arm), (_, mask, _) in zip(arms, design.arms, strict=True):
            rows = np.bincount(design.cluster, weights=mask, minlength=arm.share.size)
            rows = rows / rows.sum()
            counted.append((gradient, dataclasses.replace(arm, share=rows, mass=rows)))
        wrong = ClusterForm([item], counted).reference_df
    assert abs(wrong / exact - 1.0) > 5e-3


def test_the_plug_in_block_reads_the_fold_scale(monkeypatch: pytest.MonkeyPatch) -> None:
    """The mutation drops ``D_c`` from the plug-in block alone, the third read of the scale."""
    design = _design("folds_weighted")
    _, pieces = _pieces(design)
    exact = _oracle(design, pieces)
    original, calls = module.fold_scales, []

    def arms_only(centring: Any, folds: Any) -> Any:
        calls.append(1)
        value = original(centring, folds)
        return value if len(calls) <= len(pieces["arms"]) else np.ones_like(value)

    monkeypatch.setattr(module, "fold_scales", arms_only)
    wrong = ClusterForm([pieces["input"]], pieces["arms"], design.codes)
    assert len(calls) == len(pieces["arms"]) + 1
    assert abs(wrong.reference_df / exact["d1"] - 1.0) > 1e-3


# --------------------------------------------------------------------- exact values


def _balanced(j: int, arms: int, held: int, *, plug_in: float = 0.0) -> ClusterForm:
    """``arms`` arms of ``held`` clusters each among ``j`` equal ones, one unit of mass a cluster."""
    rng = np.random.default_rng(2)
    share = np.full(j, 1.0 / j)
    read = np.ones(j, bool)
    pieces = []
    curve = plug_in * rng.normal(size=j)
    curve -= curve.mean()
    for index in range(arms):
        inside = np.zeros(j)
        inside[index * held : (index + 1) * held] = 1.0 / held
        total = inside * held * rng.normal(size=j)
        total -= inside * total.sum()
        # Every arm at the same residual size, so that the parts weigh alike.
        total /= math.sqrt(total @ total)
        gradient = 1.0 if index == 0 else -1.0
        curve = curve + gradient * total
        pieces.append((gradient, ArmTotals(inside, inside, total, share, read)))
    return ClusterForm([ClusterInput(1.0, share, read, totals=curve)], pieces)


def test_the_level_is_one_when_every_equal_cluster_holds_the_arm() -> None:
    form = _balanced(12, 1, 12)
    assert form.levels[0] == pytest.approx(1.0, rel=1e-12)
    assert form.multiplier == pytest.approx(1.0, rel=1e-12)
    # The mutation, the factor of independent rows at 12 clusters, multiplies it by 13 / 11.
    assert ArmLeverage.unit(12.0).factor(0.0) == pytest.approx(13.0 / 11.0)


def test_the_factor_of_an_arm_in_half_the_clusters() -> None:
    form = _balanced(12, 2, 6)
    assert form.factors == pytest.approx((11.0 / 10.0,) * 2, rel=1e-12)
    assert form.multiplier == pytest.approx(11.0 / 10.0, rel=1e-12)
    assert ArmLeverage.unit(6.0).factor(0.0) == pytest.approx(7.0 / 5.0)


@pytest.mark.parametrize("k", [3, 5, 8])
def test_the_degrees_of_freedom_of_one_and_two_arms(k: int) -> None:
    """``K - 1`` for one arm of ``K`` equal clusters and ``2K - 2`` for two, among many clusters.
    The deciding-clusters df counts ``2K - 1`` for two arms: they are centred together there."""
    one = _balanced(3 * k, 1, k)
    # Among finitely many clusters the shared centring moves the match in the second digit.
    many = _balanced(400 * k, 1, k)
    assert many.reference_df == pytest.approx(k - 1.0, rel=2e-3)
    assert one.deciding_df == pytest.approx(k - 1.0, rel=1e-12)
    pair = _balanced(400 * k, 2, k)
    assert pair.reference_df == pytest.approx(2.0 * k - 2.0, rel=2e-3)
    assert pair.deciding_df == pytest.approx(2.0 * k - 1.0, rel=1e-12)


def test_the_plug_in_part_takes_no_factor() -> None:
    """With the arm residuals at 0 the variance is the base one. The mutation multiplies the whole."""
    j = 12
    form = _balanced(j, 1, 6, plug_in=1.0)
    share, read = np.full(j, 1.0 / j), np.ones(j, bool)
    rng = np.random.default_rng(3)
    curve = rng.normal(size=j)
    inside = np.r_[np.full(6, 1.0 / 6.0), np.zeros(6)]
    silent = ClusterForm(
        [ClusterInput(1.0, share, read, totals=curve - curve.mean())],
        [(1.0, ArmTotals(inside, inside, np.zeros(j), share, read))],
    )
    assert silent.factors[0] == pytest.approx(1.1)
    assert silent.multiplier == 1.0
    assert 1.0 < form.multiplier <= form.factors[0]


# --------------------------------------------------------------------- continuity


def _dominated(leading: float, others: int = 40, plug: float = 0.02) -> ClusterForm:
    """One arm whose largest cluster holds the share ``leading``, the rest alike."""
    j = 2 * others
    inside = np.r_[leading, np.full(others - 1, (1.0 - leading) / (others - 1)), np.zeros(others)]
    share, read = np.full(j, 1.0 / j), np.ones(j, bool)
    rng = np.random.default_rng(4)
    shape = rng.normal(size=j)
    total = np.sqrt(inside) * shape
    total -= inside * total.sum()
    curve = total + plug * (shape[::-1] - shape.mean())
    arm = ArmTotals(inside, inside, total, share, read)
    return ClusterForm([ClusterInput(1.0, share, read, totals=curve)], [(1.0, arm)])


def _half_width(form: ClusterForm) -> float:
    df = max(min(form.reference_df, form.deciding_df), 1.0)
    return float(stats.t.ppf(0.975, df) * math.sqrt(form.multiplier * form.base))


def test_the_interval_is_continuous_through_the_count_floor() -> None:
    """The count ``1 / sum(q ** 2)`` runs from 1.3 to 4 in steps of 0.01. The factor, the df and
    the half-width move by under 2% a step. The replaced rule holds the factor at 3 and the df at 1
    below a count of 2, and jumps there."""
    counts = np.arange(1.3, 4.0, 0.01)
    rest = 39.0
    # sum(q ** 2) = p ** 2 + (1 - p) ** 2 / 39 solved for the leading share p.
    leading = [
        (1.0 + math.sqrt(1.0 - (1.0 + rest) * (1.0 - rest / c))) / (1.0 + rest) for c in counts
    ]
    forms = [_dominated(p) for p in leading]
    for read in (
        lambda form: form.multiplier,
        lambda form: max(min(form.reference_df, form.deciding_df), 1.0),
        _half_width,
    ):
        values = np.array([read(form) for form in forms])
        assert np.max(np.abs(values[1:] / values[:-1] - 1.0)) < 0.02
    replaced = []
    for p in leading:
        square = p * p + (1.0 - p) ** 2 / rest
        arm = ArmLeverage(square, square, 1.0 / square, 1.0)
        df = 1.0 if arm.concentrated else 60.0
        replaced.append(stats.t.ppf(0.975, df) * math.sqrt(arm.factor(0.0)))
    steps = np.abs(np.array(replaced[1:]) / np.array(replaced[:-1]) - 1.0)
    assert steps.max() > 0.5


def test_one_cluster_that_holds_the_arm_is_capped() -> None:
    # No plug-in part: a cluster that holds the arm leaves it almost no residual of its own, so any
    # plug-in part would decide the df in its place.
    form = _dominated(0.97, plug=0.0)
    assert form.levels[0] < 0.5
    assert form.factors == (2.0,)
    assert form.multiplier <= 2.0
    assert 1.0 <= form.deciding_df < 1.5


# --------------------------------------------------------------------- invariance


def test_a_relabelled_and_rescaled_curve_gives_the_same_form() -> None:
    design = _design("att")
    form, pieces = _pieces(design)
    order = np.random.default_rng(8).permutation(form_size := pieces["input"].centring.size)
    assert form_size == design.cluster.max() + 1

    def moved(arm: ArmTotals) -> ArmTotals:
        return ArmTotals(
            arm.mass[order],
            arm.share[order],
            7.0 * arm.total[order],
            arm.centring[order],  # type: ignore[index]
            arm.read[order],  # type: ignore[index]
        )

    item = pieces["input"]
    other = ClusterForm(
        [
            ClusterInput(
                1.0, item.centring[order], item.read[order], totals=7.0 * item.totals[order]
            )
        ],
        [(gradient, moved(arm)) for gradient, arm in pieces["arms"]],
    )
    assert other.multiplier == pytest.approx(form.multiplier, rel=1e-12)
    assert other.reference_df == pytest.approx(form.reference_df, rel=1e-10)
    assert other.deciding_df == pytest.approx(form.deciding_df, rel=1e-10)
