"""Fit adapters for the three new declarations. The registered drivers retain their own seeds."""

from __future__ import annotations

from collections.abc import Iterator
from copy import copy
from dataclasses import dataclass, replace
from itertools import product
from typing import Any

import numpy as np
import pandas as pd
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import PolynomialFeatures

from cleverly.inference.multiplier import simultaneous_bands
from tests.studies import canonical_hazard_time_varying_multinode as h
from tests.studies import canonical_mtp_policy_variance as m
from tests.studies import correlated_contrast_interval as c
from tests.studies import hazard_time_varying_multinode_properties as hp
from tests.studies import mtp_policy_variance_properties as mp
from tests.studies import x334_parts as parts
from tests.studies.evidence.seeds import stream_seed

LAWS = {
    "half_hidden": ([0.3, 0.2], [0.3, 0.3], [0.7, 0.5], [0.007, 0.004, 0.001, 0.006]),
    "none_hidden": (
        [0.7, 0.7, 0.7],
        [0.7, 0.6, 0.9],
        [0.3, 0.7, 0.4],
        [0.005, 0.164, 0.004, 0.018, 0.001, 0.031, 0.039, 0.03],
    ),
}


def sample(cell: str, seed: int, n: int = 3000) -> tuple[Any, ...]:
    g, p, q, risk = LAWS[cell]
    rng = np.random.default_rng(seed)
    k = len(g)
    a = rng.binomial(1, g, (n, k))
    prob = np.array(risk)[a @ (2 ** np.arange(k)[::-1])]
    d = pd.DataFrame(a, columns=[f"A{j + 1}" for j in range(k)]).assign(
        W=rng.normal(size=n), Y=rng.binomial(1, prob)
    )

    def probability(value: float) -> Any:
        def constant(frame: Any) -> np.ndarray:
            return np.tile([1 - value, value], (len(frame), 1))

        return constant

    def plan(name: str, u: list[float]) -> Any:
        return c.DynamicRegimen(
            name,
            tuple(
                c.Stochastic(
                    probability(v),
                    f"{name}{j}",
                    density_kind="known",
                )
                for j, v in enumerate(u)
            ),
            rule_kind="known",
        )

    def mean(u: list[float]) -> float:
        return sum(
            r * np.prod(np.where(path, u, 1 - np.array(u)))
            for path, r in zip(product((0, 1), repeat=k), risk, strict=True)
        )

    def poly(m: Any) -> Any:
        return make_pipeline(PolynomialFeatures(k, interaction_only=True, include_bias=False), m)

    return (
        d,
        mean(p) - mean(q),
        {"one": plan("one", p), "zero": plan("zero", q)},
        poly(c._logistic()),
        poly(c.LinearRegression()),
        c.DummyClassifier(),
    )


def fitted(
    frame: pd.DataFrame, truth: float, plans: Any, outcome: Any, pseudo: Any, treatment: Any
) -> tuple[Any, ...]:
    cols = tuple(x for x in frame if x.startswith("A"))
    fit = c.LTMLE(
        plans,
        reference="zero",
        n_folds=1,
        simultaneous=False,
        random_state=0,
        outcome_learner=outcome,
        pseudo_learner=pseudo,
        treatment_learner=treatment,
    ).fit(frame, outcome="Y", treatment=cols, baseline=("W",), time_varying=((),) * len(cols))
    return next(e for k, e in fit.estimates.items() if k.startswith("ate")), truth


SIZES = {**c.SIZES, **dict.fromkeys(LAWS, 3000)}
MULTI = {"policy_pair", "none_hidden", "two_stochastic", "half_hidden"}
LENGTH = {
    "none_hidden": 1.25,
    "policy_pair": 1.10,
    "multinode_rule": 1.50,
    "multinode_policy": 1.35,
    "crossfit_policy": 1.40,
    **{x + "__ate__option": 1.35 for x in mp.NOMINAL_SETS},
    **{x + "__ate__option": 1.10 for x in mp.RMS_SETS},
}
CONDITIONAL = (set(LENGTH) | {"half_hidden"}) - {"two_stochastic"}
RECORDS = {}
for module, seed in [(c, 33419501), (h, 33419503), (m, 33419505)]:
    old = module.STUDY
    extra = tuple(f"tests/studies/x334_{name}.py" for name in ("driver", "parts", "fits", "gates"))
    RECORDS[old.slug] = replace(
        old,
        seed=seed,
        resampling_seed=seed + 1,
        modules=tuple(
            dict.fromkeys((*c.STUDY.modules, *h.STUDY.modules, *m.STUDY.modules, *extra))
        ),
        properties_module=old.properties_module,
        property_cells={"contrast_interval": tuple(k for k in SIZES if k != "primary")}
        if module is c
        else old.property_cells,
    )


@dataclass(frozen=True)
class Cell:
    study: str
    family: str
    label: str
    n: int
    count: int
    config: str = ""
    fit: str = ""

    @property
    def key(self) -> str:
        return self.family + "-" + self.label

    def seed(self, i: int, smoke: bool = False) -> int:
        record = RECORDS[self.study]
        if self.family == "primary" and not smoke:
            record = replace(record, resampling_seed=None)
        value = stream_seed(record, "smoke" if smoke else "sample", self.family, self.label, i)
        # Reserve all 32-bit integers for historical and diagnostic streams.
        return value if smoke else ((i + 1) << 32) | value


def cells(slug: str) -> Iterator[Cell]:
    if slug == c.STUDY.slug:
        for k, n in SIZES.items():
            yield Cell(slug, "primary" if k == "primary" else "contrast_interval", k, n, 4000)
    elif slug == h.STUDY.slug:
        yield Cell(slug, "primary", "multinode", h.PRIMARY_N, h.PRIMARY_REPLICATES)
        for family, stream, config, n, count, fit in hp.FIT_SETS:
            yield Cell(slug, family, stream, n, count, config, fit)
    elif slug == m.STUDY.slug:
        for twin in m.TWINS:
            yield Cell(slug, "primary", twin, m.SCENARIO_N[twin], m.PRIMARY_REPLICATES)
        for family, label, n in mp.FIT_SETS:
            yield Cell(slug, family, label, n, mp.REPLICATES[label])
    else:
        raise ValueError(slug)


def bare(e: Any) -> Any:
    value = copy(e)
    object.__setattr__(value, "_added", 0.0)
    return value


def detail(e: Any, truth: float, cell: str, i: int, check: bool) -> dict[str, Any]:
    b = bare(e)
    kept = e.supplies_inference and np.isfinite(e.ci).all()
    return {
        "cell": cell,
        "rep": i,
        "estimate": e.psi,
        "truth": truth,
        "se": b.std_error if kept else np.nan,
        "reported": e.std_error if kept else np.nan,
        "T": e._hidden,
        "applied": e._added,
        "flag": bool(e._flag),
        "reason": e._flag,
        "label": e.support.label if kept else None,
        "lower": b.ci[0] if kept else np.nan,
        "upper": b.ci[1] if kept else np.nan,
        "lo": e.ci[0] if kept else np.nan,
        "hi": e.ci[1] if kept else np.nan,
        "scale": e.interval_scale,
        "lost": int(not kept),
        "parts": parts.verify(e) if check and kept and i < 200 else None,
    }


def correlated(spec: Cell, i: int, seed: int) -> tuple[Any, ...]:
    k = spec.label
    if k in LAWS:
        d = sample(k, seed)
        e, t = fitted(*d)
    else:
        d = c._sample(k, spec.n, seed)
        e, t = (c._fit_longitudinal if k in MULTI else c._fit_point)(*d)
    row = c.measure(k, i, d, e, t)
    x = detail(e, t, k, i, e.interval_scale == "skew_t" and e.components is not None)
    if e.interval_scale == "mover" and i < 200:
        x["parts"] = e._hidden == 0 and e._added == 0 and not e._flag
    return [row], [x]


class Family:
    """Same fits for both band readings, including the same multiplier seed."""

    def __init__(self, result: Any) -> None:
        self.estimates = {k: bare(e) for k, e in result.estimates.items()}
        band = result.simultaneous
        self.simultaneous = (
            None
            if band is None
            else simultaneous_bands(
                self.estimates,
                random_state=0,
                kind=band.kind,
                n_replicates=band.n_replicates,
                band_scale=band.band_scale,
            )
        )

    def __getitem__(self, k: Any) -> Any:
        return self.estimates[k]


class HazardRecords(hp.FitRecords):
    def __init__(self, base: bool) -> None:
        super().__init__()
        self.base = base
        self.original = None
        self.plain: Family | None = None

    def hazard(self, label: str, frame: pd.DataFrame, **settings: Any) -> Any:
        if self.original is None:
            self.original = super().hazard(label, frame, **settings)
            self.plain = Family(self.original)
        return self.plain if self.base else self.original


def hazard(spec: Cell, i: int, seed: int) -> tuple[Any, ...]:
    family, k = spec.family, spec.label
    truth = h.TRUTH["multinode"]
    if family == "primary":
        d, truth = h.draw_from_seed(k, spec.n, seed)
        result = h.fit(k, d)
        base = Family(result)
        shown = h.subject_rows(result, truth, k, i, spec.n)
        rows = [dict(x) for x in shown]
        for row in rows:
            e = base[row["estimand"]]
            lo, hi = e.ci
            row.update(
                std_error=e.std_error,
                ci_lower=lo,
                ci_upper=hi,
                covered=int(lo <= row["truth"] <= hi),
            )
        labels = {name: "primary_" + key for key, name in h.ARMS.items()}
    else:
        d = hp.draw(spec.fit, spec.n, seed)
        payload = (family, k, spec.config, i, spec.n, spec.count, spec.fit)
        records = HazardRecords(True)
        rows = hp._fit_drawn(payload, d, records)
        result = records.original
        if result is None or family == hp.DIFFERENCE_FAMILY:
            both = [dict(x, **records.columns()) for x in rows]
            return both, both, []
        base = records.plain
        labels = {name: cell for cell, name in hp.COEFFICIENTS[spec.fit]}
        shown = [dict(x) for x in rows]
        if family == "interval_calibration":
            records.base = False
            shown = hp._fit_drawn(payload, d, records)
        else:
            for r in shown:
                cell = r["cell"].split("__")[0]
                if cell in hp.ESTIMAND and "untargeted" not in r["cell"]:
                    e = result[hp.ESTIMAND[cell]]
                    lo, hi = e.plugin_interval
                    r.update(
                        std_error=e.plugin_std_error,
                        covered=int(lo <= r["truth"] <= hi),
                        rejected=int(lo > 0 or hi < 0),
                    )
        for x in rows + shown:
            x.update(records.columns())
    details = []
    for name, e in result.estimates.items():
        if not name.startswith("ate"):
            continue
        cell = labels.get(name, name)
        if name not in labels or family not in ("primary", "interval_calibration"):
            cell = spec.key + "__" + cell
        details.append(
            detail(
                e,
                truth[name],
                cell,
                i,
                cell in CONDITIONAL or cell in ("primary_rule", "primary_policy"),
            )
        )
    if family == "interval_calibration" and k == "multinode":

        def covers(b: Any) -> Any:
            return b is not None and all(
                lo <= truth[name] <= hi for name, (lo, hi) in b.bands.items()
            )

        b = result.simultaneous
        details.append(
            {
                "cell": "simultaneous_coverage",
                "rep": i,
                "base": covers(base.simultaneous),
                "shown": covers(b),
                "label": b.support.label if b else None,
                "lost": int(b is None),
            }
        )
    return rows, shown, details


def mtp(spec: Cell, i: int, seed: int) -> tuple[Any, ...]:
    family, k = spec.family, spec.label
    if family == "primary":
        rows = m._replicate((k, i, spec.n), m.draw_from_seed(k, spec.n, seed))
        return rows, rows, []
    config = mp.config_of(family, k)
    d = mp.draw_frame(family, k, spec.n, seed)
    result = config.fit(
        d, mp.DEFAULT if family in ("interval_calibration", "reporting_calibration") else mp.OPTION
    )
    rows = mp.fit_rows(family, k, i, spec.n, spec.count, d, result=result)
    shown = [dict(row) for row in rows]
    details = []
    if family in ("policy_variance", "policy_calibration"):
        for row, previous in zip(rows, shown, strict=True):
            if not row["cell"].endswith("__option"):
                continue
            name = mp._quantity_name(config, row["cell"].split("__")[1])
            e = result[name]
            if not name.startswith("ate"):
                continue
            cell = row["cell"]
            x = detail(e, row["truth"], cell, i, cell in CONDITIONAL)
            x["curve"] = np.sqrt(e.policy.influence_variance) if e.policy else x["se"]
            details.append(x)
            if not x["lost"]:
                previous.update(
                    covered=int(x["lo"] <= row["truth"] <= x["hi"]),
                    rejected=int(x["lo"] > 0 or x["hi"] < 0),
                )
            row["std_error"] = x["se"]
            delta = mp.CRITICAL * x["se"]
            row.update(
                covered=int(abs(e.psi - row["truth"]) <= delta), rejected=int(abs(e.psi) > delta)
            )
    return rows, shown, details


def fit_one(key: tuple[Cell, int], seed: int) -> tuple[Any, ...]:
    spec, i = key
    if spec.study == c.STUDY.slug:
        rows, details = correlated(spec, i, seed)
        shown = [dict(row) for row in rows]
        if spec.label in MULTI:
            row = rows[0]
            detail_row = details[0]
            if not detail_row["lost"]:
                row.update(
                    std_error=detail_row["se"],
                    ci_lower=detail_row["lower"],
                    ci_upper=detail_row["upper"],
                )
                for field in ("above", "below", "length", "covered"):
                    row[field] = row["none_" + field]
        return rows, shown, details
    return (hazard if spec.study == h.STUDY.slug else mtp)(spec, i, seed)
