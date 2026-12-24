"""Fixed-entry displacement diagnostics for one required treatment population."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from .._typing import FloatArray, IntArray
from ._treatment_fit import TreatmentFailure

_PERCENTILES = (5, 10, 25, 50, 75, 90)


def _cutoffs(sorted_p: FloatArray, weights: FloatArray) -> dict[str, float | None]:
    """Cross each fraction using exact integer mass units, even at a tiny tie."""
    result: dict[str, float | None] = {f"q{k:02}": None for k in _PERCENTILES}
    if not weights.any():
        return result
    ratios = [float(w).as_integer_ratio() for w in weights]
    scale = max(d for _, d in ratios)  # denominators are powers of two
    units = [n * (scale // d) for n, d in ratios]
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
        reference: tuple[float, float],
        *,
        strata: IntArray | None = None,
        treatment: FloatArray | None = None,
    ) -> None:
        self._weights = weights.copy()
        self._reference = reference
        self._arms = arms
        self._entry = self._columns(entry.copy())
        self._treatment = None if treatment is None else treatment.copy()
        populations: dict[int | None, IntArray] = {None: np.arange(len(weights), dtype=np.int64)}
        if strata is not None:
            for value in np.unique(strata):
                populations[int(value)] = np.flatnonzero(strata == value)
        self._groups: list[_Group] = []
        for column, arm in enumerate(arms):
            p = self._entry[column]
            for stratum, rows in populations.items():
                order = rows[np.argsort(p[rows], kind="stable")]
                sorted_p = p[order]
                cuts = _cutoffs(sorted_p, weights[order])
                cuts = {"all": None, "reference_lower": reference[0], **cuts}
                for name, cutoff in cuts.items():
                    if name == "all":
                        idx = order
                    elif cutoff is None:
                        idx = order[:0]
                    else:
                        idx = order[: sorted_p.searchsorted(cutoff, side="right")]
                    mass = _sum(weights[idx])
                    baseline = _sum(weights[idx] * p[idx])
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

    def check(self, current: FloatArray) -> tuple[dict[str, object], ...]:
        """Return every group, retaining the entire proposed state on a veto."""
        columns = self._columns(current)
        with np.errstate(over="ignore", divide="ignore", invalid="ignore", under="ignore"):
            records = tuple(self._record(g, columns[g.column]) for g in self._groups)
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
        expected = _sum(w * p)
        record = {
            **group.info,
            "expected_mass": expected,
            "lower_contacts": int((p <= self._reference[0]).sum()),
            "upper_contacts": int((p >= self._reference[1]).sum()),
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
        ratio = expected / group.baseline if group.baseline > 0 else math.nan
        k = None
        if self._treatment is not None:
            observed = self._treatment[idx] == self._arms[group.column]
            k = _sum(w[observed] / p[observed]) / group.mass
        values = (group.mass, group.baseline, expected, change, ratio)
        if not all(map(math.isfinite, values)) or (k is not None and not math.isfinite(k)):
            record["failure"] = "nonfinite_path_statistic"
            # Keep invalid numbers out of saved diagnostics.
            for key, value in record.items():
                if isinstance(value, float) and not math.isfinite(value):
                    record[key] = None
            return record

        record.update(R=ratio, K=k, max_abs_log_ratio=change)
        if expected > 3 * group.baseline:
            record["failure"] = "treatment_ratio_high"
        elif group.baseline > 3 * expected:
            record["failure"] = "treatment_ratio_low"
        return record
