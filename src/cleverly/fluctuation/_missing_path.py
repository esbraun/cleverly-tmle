"""Entry-relative checks for the moving denominators of missing-data DR-TMLE."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .._typing import BoolArray, FloatArray, IntArray
from ._treatment_fit import TreatmentFailure
from ._treatment_path import TreatmentPath

_Bounds = tuple[float, float]
_Record = dict[str, object]


@dataclass(frozen=True)
class _Comparison:
    component: str
    population: str
    rows: IntArray
    path: TreatmentPath


def _validate(p: FloatArray, component: str, arm: float) -> None:
    with np.errstate(over="ignore", divide="ignore", invalid="ignore"):
        if not (np.all((p > 0) & (p <= 1)) and np.isfinite(1.0 / p).all()):
            raise TreatmentFailure(
                "invalid effective probability or reciprocal",
                "path",
                component=component,
                arm=arm,
            )


class MissingPath:
    """Freeze each effective (n, K) column before the first update.

    Supply required rows only. For composite, use the masked composite view's
    treatment codes and the composite bounds. For randomized missing outcomes,
    pass bounded treatment and observation matrices and their separate limits.
    Group records carry component "composite" or "treatment" on population
    "all", plus "observation" and "joint_product" on both "all" and
    "within_arm" for the randomized construction. Within-arm groups retain
    missed outcomes. Call check at entry, after each component (arm= for a
    single changed column), at each commit and at final readout. The caller
    records each returned tuple at its own transaction boundary.
    """

    def __init__(
        self,
        entry: FloatArray,
        weights: FloatArray,
        arms: tuple[float, ...],
        bounds: _Bounds,
        *,
        treatment: FloatArray,
        observation: FloatArray | None = None,
        observed: BoolArray | None = None,
        nuisance_bound: float | None = None,
        strata: IntArray | None = None,
        n_strata: int | None = None,
    ) -> None:
        self._arms = arms
        self._shape = (len(weights), len(arms))
        self._randomized = observation is not None
        self._layout(entry, observation)
        self._paths: dict[float, list[_Comparison]] = {}
        all_rows = np.arange(len(weights), dtype=np.int64)
        if strata is not None and n_strata is None:
            # Keep a fitted stratum even if this arm has no rows there.
            n_strata = int(strata.max()) + 1 if strata.size else 0

        def freeze(
            arm: float,
            component: str,
            p: FloatArray,
            limits: _Bounds,
            codes: FloatArray | None,
            rows: IntArray,
            population: str,
        ) -> None:
            _validate(p[rows], component, arm)
            path = TreatmentPath(
                p[rows, None],
                weights[rows],
                (arm,),
                limits,
                treatment=None if codes is None else codes[rows],
                strata=None if strata is None else strata[rows],
                n_strata=n_strata,
            )
            self._paths[arm].append(_Comparison(component, population, rows, path))

        for j, arm in enumerate(arms):
            self._paths[arm] = []
            g = entry[:, j]
            if observation is None:
                freeze(arm, "composite", g, bounds, treatment, all_rows, "all")
                continue
            if observed is None or nuisance_bound is None:
                raise ValueError("Observation paths need outcome indicators and a floor.")
            lower, upper = bounds
            if len(arms) == 2 and j == 0:
                lower, upper = 1.0 - upper, 1.0 - lower
            freeze(arm, "treatment", g, (lower, upper), treatment, all_rows, "all")
            m = observation[:, j]
            complete = np.where(observed, treatment, np.nan)
            within = np.flatnonzero(treatment == arm)
            with np.errstate(under="ignore", invalid="ignore"):
                joint = g * m
            for population, rows in (("all", all_rows), ("within_arm", within)):
                # Off arm we have a prediction of response under a, but no
                # indicator for it. I(A=a) D, by contrast, is always known.
                codes = None if population == "all" else complete
                freeze(
                    arm,
                    "observation",
                    m,
                    (nuisance_bound, float(np.nextafter(1.0, 0.0))),
                    codes,
                    rows,
                    population,
                )
                freeze(
                    arm,
                    "joint_product",
                    joint,
                    (lower * nuisance_bound, upper),
                    complete,
                    rows,
                    population,
                )

    def _layout(self, g: FloatArray, m: FloatArray | None) -> None:
        if (
            g.shape != self._shape
            or (m is not None) != self._randomized
            or (m is not None and m.shape != self._shape)
        ):
            raise ValueError("Expected effective missing-data matrices with one column per arm.")

    def check(
        self,
        current: FloatArray,
        observation: FloatArray | None = None,
        *,
        arm: float | None = None,
    ) -> tuple[_Record, ...]:
        """Check a changed arm, or all arms at entry, shared updates, commit and readout."""
        self._layout(current, observation)
        records: list[_Record] = []
        for a in self._arms if arm is None else (arm,):
            j = self._arms.index(a)
            g = current[:, j]
            columns = {"composite": g}
            if observation is not None:
                m = observation[:, j]
                with np.errstate(under="ignore", invalid="ignore", over="ignore"):
                    columns = {"treatment": g, "observation": m, "joint_product": g * m}
            for comparison in self._paths[a]:
                component = comparison.component
                p = columns[component][comparison.rows]
                _validate(p, component, a)
                try:
                    groups = comparison.path.check(p[:, None])
                except TreatmentFailure as exc:
                    # Keep every proposed group for this comparison, including
                    # ties and empty strata, without consuming another update.
                    failed = exc.detail["groups"]
                    assert isinstance(failed, tuple)

                    exc.detail.update(component=component, population=comparison.population)
                    exc.detail["groups"] = tuple(records) + tuple(
                        dict(group, component=component, population=comparison.population)
                        for group in failed
                    )
                    raise
                records.extend(
                    dict(group, component=component, population=comparison.population)
                    for group in groups
                )
        return tuple(records)
