"""Fixed terminal partitions and the independent-ranking control for X315."""

from __future__ import annotations

from dataclasses import dataclass
from itertools import combinations

import numpy as np

from cleverly.estimators._propensity_calibration import _truncated, calibrate


def membership(ids, carriers):
    """Canonical partition of original positive carrier rows, ignoring label numbers."""
    rows = np.flatnonzero(carriers)
    return frozenset(tuple(rows[ids[rows] == level]) for level in np.unique(ids[rows]))


@dataclass
class Blocks:
    score: np.ndarray
    shape: np.ndarray
    indicator: np.ndarray
    w: np.ndarray
    ids: np.ndarray
    bounds: tuple | None

    def total(self, x):
        return np.bincount(self.ids, weights=x)

    @property
    def carriers(self):
        return (self.w > 0) & (self.indicator == 1)

    @property
    def valid(self):
        return (self.total(self.w) > 0) & (self.total(self.carriers) > 0)

    def screen(self):
        if self.carriers.sum() < 160:
            return "few_carriers"
        if not self.valid.all():
            return "empty_level"
        frequency = self.total(self.indicator * self.w) / self.total(self.w)
        if frequency.min() < (self.w * self.indicator).sum() / self.w.sum() / 8:
            return "rare_level"
        return None

    def factor(self, z):
        # Slice first. The fitted shapes cover filled cohort rows but their truths do not.
        use = self.w > 0
        inverse = np.zeros_like(self.w, dtype=float)
        inverse[use] = self.w[use] * z[use] / self.shape[use]
        mass = self.total(self.w)
        return np.divide(self.total(inverse), mass, out=np.ones_like(mass), where=self.valid)[
            self.ids
        ]

    def calibrated(self, z):
        return _truncated(self.shape * self.factor(z), self.bounds)

    def pieces(self, p, q):
        i, b, a = (self.factor(z) for z in (self.indicator, q, p))
        parts = {"assignment": i - b, "composition": b - a, "shape": a - 1, "observed": i - 1}
        np.testing.assert_allclose(sum(list(parts.values())[:3]), i - 1, rtol=1e-9, atol=1e-10)
        return parts

    def summary(self, p, q, z):
        mass = self.total(self.w)
        measured = self.w > 0
        carrier_mass = self.total(self.indicator * self.w)
        square = self.total(self.indicator * self.w**2)
        effective = np.divide(carrier_mass**2, square, out=np.zeros_like(square), where=square > 0)
        count = self.total(measured)
        cv2 = (
            np.divide(
                count * self.total(self.w**2), mass**2, out=np.zeros_like(mass), where=mass > 0
            )
            - 1
        )
        spans = np.zeros_like(mass)
        for j in np.flatnonzero(mass > 0):
            spans[j] = np.ptp(p[measured & (self.ids == j)])
        before = self.shape * self.factor(z)
        hits = int(((before != _truncated(before, self.bounds)) & measured).sum())
        return dict(
            blocks=len(mass),
            unsupported_blocks=int((~self.valid).sum()),
            unsupported_rows=int((measured & ~self.valid[self.ids]).sum()),
            first_mass_share=float(mass[0] / mass.sum()),
            bound_hits=hits if self.bounds is not None else 0,
            cap_hits=hits if self.bounds is None else 0,
            shape_hits=int(((self.score != self.shape) & measured).sum()),
            min_true=float(p[measured].min()),
            min_raw=float(self.score[measured].min()),
            factors=moments(self.w, self.valid[self.ids], self.pieces(p, q)),
            **{
                key: float(np.average(values, weights=mass))
                for key, values in {
                    "mass": mass,
                    "carrier_mass": carrier_mass,
                    "effective_carriers": effective,
                    "positive_carriers": self.total(self.carriers),
                    "true_range": spans,
                    "weight_cv": np.sqrt(np.maximum(cv2, 0)),
                }.items()
            },
        )


def moments(w, valid, parts):
    """One draw, weighted by row mass on the supported intersection."""

    def avg(values):
        return float(np.average(values[valid], weights=w[valid])) if w[valid].sum() else None

    out = {"included_mass": float(w[valid].sum()), "excluded_mass": float(w[~valid].sum())}
    for key, value in parts.items():
        out["mean_" + key] = avg(value)
        square = avg(value**2)
        out["rms_" + key] = None if square is None else square**0.5
    for a, b in combinations(parts, 2):
        out[a + "_x_" + b] = avg(parts[a] * parts[b])
    return out


def difference(first, second, p, q):
    """Both inputs are in the same original row order within the same arm or pair."""
    left, right = first.pieces(p, q), second.pieces(p, q)
    valid = first.valid[first.ids] & second.valid[second.ids]
    return moments(first.w, valid, {key: left[key] - right[key] for key in left})


def h_statistic(ids, u, i, q):
    # Empty transferred levels contribute zero. Zero-carrier levels still contribute.
    residual = np.bincount(ids, weights=u * (i - q))
    return float(((residual**2).sum() - (u**2 * q * (1 - q)).sum()) / (u**2).sum())


def transfer(score, train, ids):
    cuts = [(train[ids == j].max() + train[ids == j + 1].min()) / 2 for j in range(int(ids.max()))]
    return np.searchsorted(cuts, score, side="left")


def selection(p0, q0, i0, w, p0_train, i0_train, w_train, k):
    """Design I EY0 only. Rank both samples on the true untreated probability."""
    _, own = calibrate(p0, i0, w, k)
    _, trained = calibrate(p0_train, i0_train, w_train, k)
    transferred = transfer(p0, p0_train, trained)
    return {
        name: h_statistic(ids, w / p0, i0, q0)
        for name, ids in (("own", own), ("transfer", transferred))
    }
