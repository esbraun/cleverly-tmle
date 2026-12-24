"""Fixed-entry displacement diagnostics for one required treatment population."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from .._typing import FloatArray, IntArray
from ._treatment_certificate import _dot, _integers, _interval_available
from ._treatment_certificate import _sum as _outward_sum
from ._treatment_fit import TreatmentFailure

_PERCENTILES = (5, 10, 25, 50, 75, 90)


def _cutoffs(sorted_p: FloatArray, weights: FloatArray) -> dict[str, float | None]:
    """Cross each fraction using exact integer mass units, even at a tiny tie."""
    result: dict[str, float | None] = {f"q{k:02}": None for k in _PERCENTILES}
    if not weights.any():
        return result
    units, _ = _integers(weights)
    total = sum(units)
    cumulative = index = 0
    for p, weight in zip(sorted_p, units, strict=True):
        cumulative += weight
        while cumulative * 100 >= total * _PERCENTILES[index]:
            result[f"q{_PERCENTILES[index]:02}"] = float(p)
            index += 1
            if index == len(_PERCENTILES):
                return result
    return result


def _sum(values: FloatArray) -> float:
    try:
        return math.fsum(values.tolist())
    except OverflowError:
        return math.inf


def _expected_mass(w: FloatArray, p: FloatArray, mass: float) -> float:
    # Round a subnormal total only after summing all contributions.
    if mass < 1:
        return _sum((w * 2.0**900) * p) / 2.0**900
    return _sum(w * p)


def _bounds(products: FloatArray) -> tuple[float, float]:
    """Enclose exact products and their sum, including rounding to zero."""
    low = _outward_sum(np.nextafter(products, -np.inf), -np.inf)
    high = _outward_sum(np.nextafter(products, np.inf), np.inf)
    return float(low), float(high)


def _displacement(
    weights: FloatArray,
    entry: FloatArray,
    current: FloatArray,
    baseline: float,
    expected: float,
) -> tuple[float, str | None]:
    """Screen only an unambiguous pass. Resolve boundaries in common integer units."""
    if _interval_available() and min(baseline, expected) >= 2.0**-900:
        a, b = _bounds(weights * entry)
        c, d = _bounds(weights * current)
        if d <= math.nextafter(3 * a, -math.inf) and b <= math.nextafter(3 * c, -math.inf):
            return expected / baseline, None

    w, _ = _integers(weights)
    p, dp = _integers(entry)
    q, dq = _integers(current)
    before = _dot(w, p) * dq
    after = _dot(w, q) * dp
    if not before:
        return math.nan, "nonfinite_path_statistic"
    failure = None
    if after > 3 * before:
        failure = "treatment_ratio_high"
    elif before > 3 * after:
        failure = "treatment_ratio_low"
    return after / before, failure


@dataclass(frozen=True)
class _Group:
    column: int
    indices: IntArray
    info: dict[str, object]
    mass: float
    baseline: float


class TreatmentPath:
    """Compare each endpoint with one copied entry, independently of check order.

    Pass required rows only, with their own fitting or evaluation weights. The caller
    checks numerical admissibility before use. Binary carriers store the upper arm.
    """

    def __init__(
        self,
        entry: FloatArray,
        weights: FloatArray,
        arms: tuple[float, ...],
        reference: tuple[float, float] | None,
        *,
        strata: IntArray | None = None,
        n_strata: int | None = None,
        treatment: FloatArray | None = None,
    ) -> None:
        self._weights = weights.copy()
        self._reference = reference
        self._arms = arms
        self._entry = self._columns(entry.copy())
        self._treatment = None if treatment is None else treatment.copy()
        populations: dict[int | None, IntArray] = {None: np.arange(len(weights), dtype=np.int64)}
        if strata is not None:
            if n_strata is not None and np.any((strata < 0) | (strata >= n_strata)):
                raise ValueError("Treatment path stratum outside fitted codes.")
            for value in np.unique(strata) if n_strata is None else range(n_strata):
                populations[int(value)] = np.flatnonzero(strata == value)
        self._groups: list[_Group] = []
        for column, arm in enumerate(arms):
            p = self._entry[column]
            for stratum, rows in populations.items():
                order = rows[np.argsort(p[rows], kind="stable")]
                sorted_p = p[order]
                cuts = _cutoffs(sorted_p, weights[order])
                cuts = {
                    "all": None,
                    "reference_lower": None if reference is None else reference[0],
                    **cuts,
                }
                for name, cutoff in cuts.items():
                    if name == "all":
                        idx = order
                    elif cutoff is None:
                        idx = order[:0]
                    else:
                        idx = order[: sorted_p.searchsorted(cutoff, side="right")]
                    mass = _sum(weights[idx])
                    with np.errstate(under="ignore"):
                        baseline = _expected_mass(weights[idx], p[idx], mass)
                    info: dict[str, object] = {
                        "arm": float(arm),
                        "stratum": stratum,
                        "group": name,
                        "cutoff": cutoff,
                        "n": len(idx),
                        "mass": mass,
                        "arm_count": None
                        if treatment is None
                        else int((treatment[idx] == arm).sum()),
                        "entry_expected_mass": baseline,
                    }
                    self._groups.append(_Group(column, idx, info, mass, baseline))

    def _columns(self, values: FloatArray) -> tuple[FloatArray, ...]:
        if values.ndim == 1 and len(self._arms) == 2 and values.shape == self._weights.shape:
            return 1.0 - values, values
        if values.shape != (len(self._weights), len(self._arms)):
            raise ValueError("Treatment path needs one probability per row and arm.")
        return tuple(values.T)

    def former_groups(self, former: FloatArray) -> tuple[dict[str, object], ...]:
        """Read the old ratio test without vetoing an endpoint or pricing unused rows."""
        columns = self._columns(former)
        records = []
        with np.errstate(over="ignore", divide="ignore", invalid="ignore", under="ignore"):
            for group in self._groups:
                p = columns[group.column][group.indices]
                record = dict(group.info, evaluable=False, R=None, failure=None)
                if group.mass == 0:
                    record["unavailable"] = "zero_mass"
                elif not np.isfinite(p).all():
                    record["unavailable"] = "unformed_proposal"
                elif np.any((p <= 0) | (p >= 1)):
                    record["unavailable"] = "saturated_proposal"
                else:
                    w = self._weights[group.indices]
                    expected = _expected_mass(w, p, group.mass)
                    entry = self._entry[group.column][group.indices]
                    ratio, failure = _displacement(w, entry, p, group.baseline, expected)
                    if math.isfinite(ratio):
                        record.update(evaluable=True, R=ratio, failure=failure)
                    else:
                        record["unavailable"] = "nonfinite_ratio"
                records.append(record)
        return tuple(records)

    def realized_groups(self, current: FloatArray) -> tuple[dict[str, object], ...]:
        """Report realized ratios after a separate per-row envelope check."""
        columns = self._columns(current)
        with np.errstate(over="ignore", divide="ignore", invalid="ignore", under="ignore"):
            return tuple(self._record(g, columns[g.column]) for g in self._groups)

    def check(self, current: FloatArray) -> tuple[dict[str, object], ...]:
        """Return every group, retaining the entire proposed state on a veto."""
        records = self.realized_groups(current)
        for record in records:
            if record["failure"]:
                raise TreatmentFailure(
                    str(record["failure"]),
                    "path",
                    arm=record["arm"],
                    stratum=record["stratum"],
                    group=record["group"],
                    groups=records,
                )
        return records

    def _record(self, group: _Group, column: FloatArray) -> dict[str, object]:
        idx = group.indices
        p = column[idx]
        w = self._weights[idx]
        expected = _expected_mass(w, p, group.mass)
        record = {
            **group.info,
            "expected_mass": expected,
            "lower_contacts": None
            if self._reference is None
            else int((p <= self._reference[0]).sum()),
            "upper_contacts": None
            if self._reference is None
            else int((p >= self._reference[1]).sum()),
            "evaluable": group.mass > 0,
            "R": None,
            "K": None,
            "max_abs_log_ratio": None,
            "failure": None,
        }
        if group.mass == 0:
            return record

        entry = self._entry[group.column][idx]
        change = float(np.max(np.abs(np.log(p) - np.log(entry))))
        ratio = math.nan
        if all(map(math.isfinite, (group.mass, group.baseline, expected, change))):
            ratio, record["failure"] = _displacement(w, entry, p, group.baseline, expected)
        k = None
        if self._treatment is not None:
            observed = self._treatment[idx] == self._arms[group.column]
            # Raise tiny weights by an exact power of two before division. Even the
            # least subnormal then has normal precision, with ample headroom for 1/p.
            scale = 2.0**900 if group.mass < 1 else 1.0
            k = _sum((w[observed] * scale) / p[observed]) / (group.mass * scale)
        values = (group.mass, group.baseline, expected, change, ratio)
        if not all(map(math.isfinite, values)) or (k is not None and not math.isfinite(k)):
            record["failure"] = "nonfinite_path_statistic"
            # Keep invalid numbers out of saved diagnostics.
            for key, value in record.items():
                if isinstance(value, float) and not math.isfinite(value):
                    record[key] = None
            return record

        record.update(R=ratio, K=k, max_abs_log_ratio=change)
        return record
