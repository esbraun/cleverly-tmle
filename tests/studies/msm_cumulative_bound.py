"""Selection and coverage of the joint rule on working-model and blip coefficients (X338).

One stream of :data:`tests.studies._msm_cumulative_bound_law.STREAMS` is one law, fit and bound with
one gated coefficient.  :func:`pair` fits a draw at the bound of its stream and again at
:data:`REFERENCE_BOUND`, and refuses a draw whose diagnostics differ from an independent calculation.
:func:`arm_rows` keeps what the gates read, one row for each of the two fits.

The gates (:func:`gates`) read these claims:

* ``C`` and ``I8``: the rule withholds the interval in nearly every draw, the small-bound fit of the
  same draws covers, and the withheld interval does not.
* ``S``, ``N`` and ``O``: the rule keeps the interval in nearly every draw, and it covers.  Only
  ``O`` also bounds the hits lost against the small bound: in the other streams the bound does not
  touch the gated coefficient, so both fits give one interval.
* ``E1``, ``E2`` and ``Mix``: draws fall on both sides of the rule, and the shown intervals cover at
  least .90.  That is the whole claim.  The loss against the small bound is reported beside it.
* ``Rare`` carries no gate.
"""

from __future__ import annotations

import json
import warnings
from collections.abc import Mapping
from contextlib import ExitStack
from dataclasses import dataclass
from itertools import combinations
from typing import Any, Final
from unittest.mock import patch

import numpy as np
import pandas as pd
from scipy.stats import betabinom, binom

from cleverly.longitudinal import blip, estimator
from cleverly.longitudinal.msm import cell_terms
from tests.studies import _msm_cumulative_bound_law as law

TRUNCATED: Final = "truncated_cumulative_plugin"
RATIO_CUT: Final = 0.95
REACH_CUT: Final = 0.65
REFERENCE_BOUND: Final = 1e-6
ARMS: Final = ("bounded", "open")

#: The phases of the seeds: the draws of the build probes, the pilot, the declared run, a diagnosis
#: and a smoke never meet.
PILOT: Final = 1
DECLARED: Final = 2
SMOKE: Final = 4

_PILOT_DRAWS: Final[Mapping[str, int]] = {
    "Mix": 150_000,
    "E1": 30_000,
    "E2": 20_000,
    "O": 16_000,
    "N1": 16_000,
    "C1": 12_000,
    "C7": 12_000,
    "I8": 12_000,
    "Rare": 0,
}
_DECLARED_DRAWS: Final[Mapping[str, int]] = {
    "Mix": 80_000,
    "E1": 30_000,
    "E2": 30_000,
    "Rare": 4_000,
}


def draws(key: str, phase: int = DECLARED) -> int:
    """The draws of a stream in the pilot or in the declared run."""
    if phase == PILOT:
        return _PILOT_DRAWS.get(key, 6_000)
    if phase == DECLARED:
        return _DECLARED_DRAWS.get(key, 16_000)
    raise ValueError(phase)


@dataclass(frozen=True)
class Gate:
    """A count of ``event`` among the first ``n`` draws of ``group``, in the order of the stream."""

    name: str
    #: The fit whose property cell carries the gate.
    arm: str
    group: str
    event: str
    n: int
    minimum: int
    #: The rate that the design expects, and one that the gate must refuse.
    design: float
    adverse: float
    #: The rate that a pass excludes at .005, or ``None`` for a gate on a number of draws.
    null: float | None = None

    def read(self, frame: pd.DataFrame) -> dict[str, Any]:
        chosen = frame if self.group == "all" else frame.loc[frame[self.group]]
        events = chosen[self.event].to_numpy(bool)
        eligible, hits = len(events), int(events.sum())
        first = int(events[: self.n].sum())
        # All draws of the group must not contradict the first ones.
        conflict = self.null is not None and hits <= self.null * eligible
        passed = eligible >= self.n and first >= self.minimum and not conflict
        rate = hits / eligible if eligible else np.nan
        return {
            "gate": self.name,
            "arm": self.arm,
            "group": self.group,
            "event": self.event,
            "eligible": eligible,
            "hits": hits,
            "rate": rate,
            "quota": self.n,
            "first": first,
            "required": self.minimum,
            "conflict": conflict,
            "verdict": "pass" if passed else "red",
            "plug_in": float(binom.sf(self.minimum - 1, self.n, rate)) if eligible else 0.0,
            "predictive": float(
                betabinom.sf(self.minimum - 1, self.n, hits + 0.5, eligible - hits + 0.5)
            )
            if eligible
            else 0.0,
        }


def gates(key: str) -> list[Gate]:
    """The gates of a stream.  Each lower limit is an exact one-sided .995 limit."""
    if key == "Rare":
        return []
    if key == "Mix":
        return [
            Gate("withheld", "bounded", "all", "caught", 80000, 12000, 0.62, 0.10),
            Gate("shown", "bounded", "all", "shown", 80000, 29000, 0.375, 0.20),
            Gate("added", "bounded", "all", "added", 80000, 27000, 0.350, 0.20),
            Gate("shown_coverage", "bounded", "shown", "hit", 29000, 26232, 0.9133, 0.89, 0.90),
            Gate("added_coverage", "bounded", "added", "hit", 27000, 24427, 0.9118, 0.89, 0.90),
        ]
    if key.startswith("E"):
        return [
            Gate("shown", "bounded", "all", "shown", 30000, 12000, 0.42, 0.25),
            Gate("withheld", "bounded", "all", "caught", 30000, 4500, 0.35, 0.10),
            Gate("coverage", "bounded", "shown", "hit", 12000, 10885, 0.9346, 0.88, 0.90),
            Gate("reference", "open", "shown", "reference", 12000, 11175, 0.9418, 0.91, 0.925),
        ]
    if key.startswith(("C", "I")):
        return [
            Gate("withheld", "bounded", "all", "caught", 16000, 15872, 0.999, 0.98, 0.99),
            Gate("reference", "open", "caught", "reference", 15000, 13958, 0.941, 0.91, 0.925),
            Gate("miss", "bounded", "caught", "miss", 15000, 1673, 0.14, 0.08, 0.105),
        ]
    out = [
        Gate("shown", "bounded", "all", "shown", 16000, 15872, 0.999, 0.98, 0.99),
        Gate("coverage", "bounded", "shown", "hit", 15000, 13958, 0.942, 0.91, 0.925),
    ]
    if key == "O":
        out.append(
            Gate("retained", "bounded", "shown", "retained", 15000, 14813, 0.998, 0.975, 0.985)
        )
    return out


# ---- the tables ---------------------------------------------------------------------------------

#: What a row holds beside its key, the truth, the estimate, its error and its coverage.
RECORD_COLUMNS: Final = (
    "phase",
    "low",
    "high",
    "ratio",
    "reach",
    "status",
    "before",
    "eligible",
    "shown",
    "zeros",
    "clipped",
    "followers",
    "converged",
    "warned",
    "terms",
    "seconds",
)


def pairs(rows: pd.DataFrame, key: str) -> pd.DataFrame:
    """The draws of a stream with both fits side by side, in the order of the stream.

    Raises
    ------
    ValueError
        When the rows mix phases, repeat a draw, miss a fit, or show an interval against the rule.
    """
    own = rows.loc[rows["stream"] == key]
    if own["phase"].nunique() > 1:
        raise ValueError(f"{key} mixes phases")
    parts = {arm: own.loc[own["arm"] == arm].set_index("replicate") for arm in ARMS}
    bounded, opened = (parts[arm].sort_index() for arm in ARMS)
    if not bounded.index.is_unique or not bounded.index.equals(opened.index):
        raise ValueError(f"{key} repeats a draw or misses a fit")
    shown, eligible = bounded["shown"].astype(bool), bounded["eligible"].astype(bool)
    low, high = bounded["ratio"] < RATIO_CUT, bounded["reach"] >= REACH_CUT
    caught = eligible & (bounded["status"] == TRUNCATED)
    if (caught != (eligible & low & high)).any() or (shown != (eligible & ~(low & high))).any():
        raise ValueError(f"{key} holds a status that its ratio and reach do not give")
    hit, reference = bounded["covered"].astype(bool), opened["covered"].astype(bool)
    return pd.DataFrame(
        {
            "shown": shown,
            "caught": caught,
            "low": low,
            "high_reach": high,
            "added": shown & low,
            "reach_only": shown & high,
            "neither": shown & ~low & ~high,
            "hit": hit,
            "miss": ~hit,
            "reference": reference,
            "retained": hit | ~reference,
            "reference_shown": opened["shown"].astype(bool),
            "psi": bounded["psi"],
            "se": bounded["se"],
            "reference_psi": opened["psi"],
            "reference_se": opened["se"],
            "truth": bounded["truth"],
            "terms": bounded["terms"],
        }
    )


def gate_table(rows: pd.DataFrame) -> pd.DataFrame:
    """Every gate of the streams in ``rows``."""
    out = []
    for key in _streams(rows):
        if chosen := gates(key):
            frame = pairs(rows, key)
            out += [{"stream": key, **gate.read(frame)} for gate in chosen]
    return pd.DataFrame(out)


def _streams(rows: pd.DataFrame) -> list[str]:
    held = set(rows["stream"]) if len(rows) else set()
    return [key for key in law.STREAMS if key in held]


GROUPS: Final = ("all", "caught", "shown", "added", "reach_only", "neither")


def _summary(frame: pd.DataFrame) -> dict[str, Any]:
    """Coverage, paired discordance and calibration of a group of draws."""

    def spread(column: str) -> float:
        return float(frame[column].std(ddof=1)) if len(frame) > 1 else np.nan

    def rms(column: str) -> float:
        return float(np.sqrt(np.mean(frame[column] ** 2))) if len(frame) else np.nan

    truth = frame["truth"].iloc[0] if len(frame) else np.nan
    hit, reference = frame["hit"], frame["reference"]
    out = {"draws": len(frame)}
    for name, covers, psi, se in (
        ("bounded", hit, "psi", "se"),
        ("open", reference, "reference_psi", "reference_se"),
    ):
        out |= {
            f"{name}_hits": int(covers.sum()),
            f"{name}_coverage": float(covers.mean()) if len(frame) else np.nan,
            f"{name}_bias": float(frame[psi].mean() - truth) if len(frame) else np.nan,
            f"{name}_sd": spread(psi),
            f"{name}_rms_se": rms(se),
        }
    return out | {
        "both": int((hit & reference).sum()),
        "gained": int((hit & ~reference).sum()),
        "lost": int((~hit & reference).sum()),
        "net_loss": float(reference.mean() - hit.mean()) if len(frame) else np.nan,
        "open_shown": int(frame["reference_shown"].sum()),
    }


def reading_table(rows: pd.DataFrame) -> pd.DataFrame:
    """Every group of each stream, and the first draws that a gate counts."""
    out = []
    for key in _streams(rows):
        frame = pairs(rows, key)
        for group in GROUPS:
            chosen = frame if group == "all" else frame.loc[frame[group]]
            out.append({"stream": key, "group": group, "part": "all", **_summary(chosen)})
        quotas = {(gate.group, gate.n) for gate in gates(key) if gate.group != "all"}
        for group, n in sorted(quotas):
            chosen = frame.loc[frame[group]].iloc[:n]
            out.append({"stream": key, "group": group, "part": f"first {n}", **_summary(chosen)})
    return pd.DataFrame(out)


#: The facts of one coefficient in one draw, each a character of its code in the column ``terms``:
#: ``1``, ``0``, or ``-`` where the fact has no meaning.
FACTS: Final = (
    "eligible",
    "shown",
    "low",
    "high_reach",
    "hit",
    "reference",
    "plan_withheld",
    "supported_before",
    "supported",
)


def term_table(rows: pd.DataFrame) -> pd.DataFrame:
    """Every coefficient of each stream, with the draws that lose its interval or its label.

    A loss is ``shared`` when a plan mean or contrast that the coefficient reads is withheld too,
    and ``chargeable`` otherwise.  Only ``O`` and ``Rare`` fit the plans.
    """
    out = []
    for key in _streams(rows):
        counts = pairs(rows, key)["terms"].value_counts()
        cells: dict[str, dict[str, int]] = {}
        for text, times in counts.items():
            for name, code in json.loads(str(text)).items():
                fact = dict(zip(FACTS, code, strict=True))
                shown, eligible = fact["shown"] == "1", fact["eligible"] == "1"
                lost = eligible and not shown
                unlabelled = fact["supported_before"] == "1" and fact["supported"] == "0"
                shared = fact["plan_withheld"] == "1"
                known = fact["hit"] != "-"
                adds = {
                    "draws": 1,
                    "eligible": eligible,
                    "shown": shown,
                    "known": known,
                    "bounded_hits": known and fact["hit"] == "1",
                    "open_hits": known and fact["reference"] == "1",
                    "shown_hits": known and shown and fact["hit"] == "1",
                    "shown_open_hits": known and shown and fact["reference"] == "1",
                    "withheld_hits": known and lost and fact["hit"] == "1",
                    "withheld_open_hits": known and lost and fact["reference"] == "1",
                    "interval_lost": lost,
                    "interval_chargeable": lost and not shared,
                    "supported_before": fact["supported_before"] == "1",
                    "support_lost": unlabelled,
                    "support_chargeable": unlabelled and not shared,
                }
                cell = cells.setdefault(name, dict.fromkeys(adds, 0))
                for column, add in adds.items():
                    cell[column] += int(add) * int(times)
        out += [{"stream": key, "term": name, **cell} for name, cell in sorted(cells.items())]
    return pd.DataFrame(out)


def ordinary(rows: pd.DataFrame, key: str = "O") -> dict[str, str]:
    """The stop on losses in an ordinary design: ``clear``, ``stop`` or ``unassessed``.

    ``interval`` and ``support`` stop above 1% of chargeable losses.  ``review`` stops when any
    coefficient loses more than 1% of its intervals, shared losses included.  A label that no draw
    held before the rule cannot be lost, so its reading is ``unassessed`` and supports no claim.
    """
    table = term_table(rows.loc[rows["stream"] == key])
    out = {}
    for kind, base in (("interval", "eligible"), ("support", "supported_before")):
        held = int(table[base].sum()) if len(table) else 0
        lost = int(table[f"{kind}_chargeable"].sum()) if len(table) else 0
        out[kind] = "unassessed" if not held else "stop" if 100 * lost > held else "clear"
    if not len(table) or not table["eligible"].sum():
        return out | {"review": "unassessed"}
    gross = (100 * table["interval_lost"] > table["eligible"]).any()
    return out | {"review": "stop" if gross else "clear"}


# ---- one draw -----------------------------------------------------------------------------------


def _history(cell):
    return [
        {
            "time": step.time,
            "followers": int(step.trained_on.sum()),
            "zeros": int((raw == 0).sum()),
            "minimum": float(raw.min()) if raw.size else None,
            "clipped": int(np.sum(raw != cell.cumulative[step.trained_on, step.time - 1])),
        }
        for step in cell.steps
        for raw in [cell.cumulative_unbounded[step.trained_on, step.time - 1]]
    ]


def _size(residual, h, raw, bounded, observed):
    clipped = (raw < bounded) & observed
    positive = clipped & (raw > 0)
    values = []
    for mask, mass in (
        (observed, h),
        (positive, h * (bounded / np.where(positive, raw, 1.0) - 1)),
        (clipped & (raw == 0), h * bounded),
        (clipped, h * bounded),
    ):
        if mass[mask].sum() > 0:
            values.append(np.sqrt(np.average(residual[mask] ** 2, weights=mass[mask])))
    return max(values, default=0.0)


def _cell(f, cell, mass, n, multiplier=1.0):
    """Independent static-plan calculation for these unweighted binary histories."""
    raw, b = cell.cumulative_unbounded, cell.cumulative
    total = np.zeros(len(mass))
    error = suffix = 0.0
    for step in reversed(cell.steps):
        j = step.time - 1
        r = raw[:, j]
        observed = step.trained_on
        read = observed & (step.clever != 0)
        residual = (step.pseudo_outcome - step.targeted) * f.scaler.range
        positive = read & (r > 0)
        total[positive] += (
            step.clever[positive] * residual[positive] * (b[positive, j] / r[positive] - 1)
        )
        total[read & (r == 0)] = np.inf
        suffix += _size(residual * multiplier, mass * step.clever, r, b[:, j], observed)
        incoming = f.data.at_risk(cell.assignment, step.time)
        previous = 1.0 if not j else 1 / b[:, j - 1]
        error += suffix * np.sum((mass * previous * np.maximum(0, 1 - r / b[:, j]))[incoming]) / n
    return total, error, suffix


def _check(item, d, o, error):
    np.testing.assert_allclose(item.first_order_curve, d, rtol=1e-9, atol=1e-11)
    np.testing.assert_allclose(
        0 if item.omitted_curve is None else item.omitted_curve, o, rtol=1e-9, atol=1e-11
    )
    se = np.std(d, ddof=1) / np.sqrt(len(d))
    denom = (
        np.sqrt(np.var(d + o, ddof=1) / len(d) + o.mean() ** 2) if np.isfinite(o).all() else np.inf
    )
    ratio = se / denom if denom else 1.0
    reach = error / se if se else (np.inf if error else 0.0)
    np.testing.assert_allclose(
        [item.omission_error, item.bound_ratio, item.omission_reach],
        [error, ratio, reach],
        atol=1e-11,
        rtol=1e-9,
    )


def _verify(f, ratio=None):
    m = f.msm_fits[0]
    n = f.data.n
    a = m.model.weighted_design
    x = m.model.design
    q, u = cell_terms(f.data, [cell.steps for cell in m.fits], f.scaler)
    z = q - m.model.fitted(m.beta)
    loads = a @ np.linalg.inv(m.projection.jacobian).T
    rotated = loads
    if ratio is not None and np.ptp(ratio):
        jr = np.einsum("i,icj,ick->jk", ratio, a, x) / n
        rotated = (a @ np.linalg.inv(jr).T) * ratio[:, None, None]
    for j, item in enumerate(f.estimates.values()):
        d = m.influence_curves[:, j]
        error = 0.0
        o = np.zeros(n)
        for c, cell in enumerate(m.fits):
            l = loads[:, c, j]
            l = np.where(abs(l) < 1e-9 * abs(loads[:, :, j]).max(), 0, l)
            part, b, _ = _cell(f, cell, abs(l), n)
            error += b
            restored = rotated[:, c, j] if rotated is not loads else l
            if rotated is not loads:
                delta = restored - l
                o += delta * (z[:, c] + u[:, c])
                error += (
                    np.mean(abs(delta * z[:, c]))
                    + np.mean(abs(delta)) * _cell(f, cell, abs(delta), n)[2]
                )
            used = restored != 0
            o[used] += restored[used] * part[used]
        _check(item, d, o, error)


def _verify_blip(f):
    rows = f.data.uncensored_through(1)
    n = f.data.n
    raw = f.retention.factors[:, 0]
    b = f.retention.cumulative[:, 0]
    r = b[rows] / raw[rows]
    inner = f.node_fit(2)
    _verify(inner, r)
    _verify(f.node_fit(1))
    m = inner.msm_fits[0]
    stage = f.prefix_fits[1]
    gram = stage.means[[2, 3, 3, 4]].reshape(2, 2)
    beta = np.linalg.solve(gram, stage.means[:2])

    def project(v):
        return np.linalg.solve(gram, (v[:, :2] - v[:, [2, 3, 3, 4]].reshape(-1, 2, 2) @ beta).T).T

    residual = stage.target - stage.targeted[0]
    residual[:, stage.constant] = 0
    pre = project(residual)
    loads = np.linalg.solve(gram, m.model.design[:, 0, :2].T).T
    _, u = cell_terms(inner.data, [c.steps for c in m.fits], inner.scaler)
    k = 1 / b[rows]
    for j, name in enumerate(f.blip(2)["name"]):
        l = loads[:, j]
        d = project(stage.curve)[:, j]
        d[rows] += k * l * (u[:, 1] - u[:, 0])
        post = 0.0
        parts = []
        size = _size(pre[:, j], 1 / b, raw, b, rows)
        for cell in m.fits:
            part, error, _ = _cell(inner, cell, k * abs(l), n)
            post += error
            size += _cell(inner, cell, k, n, l)[2]
            parts.append(part)
        o = np.zeros(n)
        o[rows] = k * (
            (r - 1) * pre[rows, j] + l * ((r - 1) * (u[:, 1] - u[:, 0]) + r * (parts[1] - parts[0]))
        )
        _check(f[name], d, o, post + size * np.mean(1 - raw / b))


def _reading(e, previous):
    if not np.isfinite(e.psi) or e.bound_ratio is None or e.omission_reach is None:
        raise ValueError(e.name)
    hit = e.bound_ratio < RATIO_CUT and e.omission_reach >= REACH_CUT
    if previous.supplies_inference and (e.inference == TRUNCATED) != hit:
        raise AssertionError(e.name)
    return {
        "psi": float(e.psi),
        "se": float(e.plugin_std_error),
        "limits": list(e.plugin_interval),
        "public": list(e.ci) if e.supplies_inference else None,
        "status": e.inference,
        "label": e.support.label,
        "before": previous.inference,
        "before_limits": list(previous.plugin_interval),
        "before_label": previous.support.label,
        "eligible": previous.supplies_inference,
        "R": e.bound_ratio,
        "H": e.omission_reach,
        "mean": 0.0 if e.omitted_curve is None else float(e.omitted_curve.mean()),
    }


def _one(key, frame, bound, split, learner):
    """Run the original labelling on identical fitted objects, without fitting another learner."""
    old = {}
    msm = estimator._msm_estimates
    sparse = estimator.sparse_history_labels

    def labels(items, contributors, classification):
        previous = sparse(old, contributors, classification)
        old.update(previous)
        return sparse(items, contributors, classification)

    outer = blip.BlipProjection._estimates
    finish = estimator._finish_inner

    def record(*args, **kwargs):
        if key not in law.BLIP:
            previous = msm(*args, **(kwargs | {"diagnostic": None}))
            old.update(previous.estimates)
        return msm(*args, **kwargs)

    def inner(items, data):
        old.update({f"node{len(stages)}:" + name: e for name, e in items.items()})
        stages.append(items)
        return finish(items, data)

    def projection(*args, **kwargs):
        with patch.object(blip, "_coefficient_status", lambda status, *a: status):
            old.update(outer(*args, **kwargs))
        return outer(*args, **kwargs)

    stages = []
    with ExitStack() as stack, warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        if key not in law.BLIP:
            stack.enter_context(patch.object(estimator, "sparse_history_labels", labels))
        stack.enter_context(patch.object(estimator, "_msm_estimates", record))
        stack.enter_context(patch.object(estimator, "_finish_inner", inner))
        stack.enter_context(patch.object(blip.BlipProjection, "_estimates", projection))
        f = law.fit(key, frame, bound, split, learner)
    values = {name: _reading(e, old[name]) for name, e in f.estimates.items()}
    if key in law.BLIP:
        _verify_blip(f)
        models = []
        for j, node in enumerate(f.node_fits):
            values.update(
                {
                    f"node{j + 1}:" + name: _reading(e, stages[2 * j][name])
                    for name, e in node.estimates.items()
                }
            )
            models.extend(node.msm_fits)
        target = next(
            name
            for name in values
            if (
                name.startswith("node2:msm_regimen[1.")
                if key == "I8"
                else name.startswith("blip_projection[A2")
            )
            and name.endswith(":" + law.TERMS[key] + "]")
        )
    else:
        _verify(f)
        target = f"msm_regimen[{law.TERMS[key]}]"
        models = f.msm_fits
    if key in {"Rare", "O"}:
        fit = models[0]
        loads = fit.model.weighted_design @ np.linalg.inv(fit.projection.jacobian).T
        for j, row in enumerate(values.values()):
            use = np.abs(loads[:, :, j]).max(axis=0)
            row["plans"] = [
                cell.regimen.label
                for cell, size in zip(fit.fits, use, strict=True)
                if size and size >= use.max() * 1e-9
            ]
    return {
        "values": values,
        "target": target,
        "history": [_history(cell) for m in models for cell in m.fits],
        "converged": [m.converged for m in models],
        "warnings": [str(w.message) for w in caught],
        "bounds": f.config.g_bounds,
    }


def sample(key, index, phase):
    """The data of a draw."""
    return law.draw(key, np.random.default_rng(law.seeds(key, phase, index)[0]))


def _read_plans(key, frame, split, learner, out):
    """Fit the unprojected plans and mark the coefficients that read a withheld one."""
    plans = law.fit(key, frame, "auto", split, learner, plans_only=True)
    out["plans"] = {name: _reading(e, e) for name, e in plans.estimates.items()}
    names = {
        index[0]: name
        for name, index in plans.parameter_index.items()
        if name.startswith("ey_regimen[")
    }
    if set(names) != set(law.ARMS):
        raise ValueError(names)
    for row in out["bounded"]["values"].values():
        terms = [names[p] for p in row["plans"]]
        for left, right in combinations(terms.copy(), 2):
            k = left + " - " + right
            if k not in out["plans"]:
                e = plans.contrast(
                    lambda v: v[0] - v[1],
                    [left, right],
                    gradient=lambda v: np.array([1.0, -1.0]),
                )
                out["plans"][k] = _reading(e, e)
            terms.append(k)
        row["shared"] = any(
            out["plans"][k]["status"] == TRUNCATED
            and out["plans"][k]["R"] < RATIO_CUT
            and out["plans"][k]["H"] >= REACH_CUT
            for k in terms
        )


def pair(key, index, phase, frame=None):
    """Both fits of a draw, on the same data, split and learner seeds."""
    split, learner = (int(s.generate_state(1)[0]) for s in law.seeds(key, phase, index)[1:])
    frame = sample(key, index, phase) if frame is None else frame
    ref = _one(key, frame, REFERENCE_BOUND, split, learner)
    current = _one(key, frame, law.BOUNDS[key], split, learner)
    out = {"id": index, "key": key, "phase": phase, "bounded": current, "reference": ref}
    if key in {"Rare", "O"}:
        with warnings.catch_warnings():
            # The statuses of the plans are read below, so their warnings add nothing.
            warnings.simplefilter("ignore")
            _read_plans(key, frame, split, learner, out)
    return out


def truth_of(key, name):
    """The truth of a coefficient by its reported name, or ``None`` where the law gives none.

    The outer blip of the second visit and the inner fit of its treated plan share a target.
    """
    truths = law.truth(key)
    if key in law.BLIP:
        if not name.startswith(("blip_projection[A2", "node2:msm_regimen[1.")):
            return None
        return truths[name[:-1].rsplit(":", 1)[1]]
    return truths[name.removeprefix("msm_regimen[")[:-1]]


def _covers(limits, truth):
    return bool(limits[0] <= truth <= limits[1])


def _limits(row):
    """The reported interval, or where none is shown the one from before the rule."""
    return row["before_limits"] if row["public"] is None else row["public"]


def _code(key, name, row, reference):
    """The characters of :data:`FACTS`."""
    truth = truth_of(key, name)
    facts = {
        "eligible": row["eligible"],
        "shown": row["public"] is not None,
        "low": row["R"] < RATIO_CUT,
        "high_reach": row["H"] >= REACH_CUT,
        "hit": None if truth is None else _covers(_limits(row), truth),
        "reference": None if truth is None else _covers(reference["limits"], truth),
        "plan_withheld": row.get("shared"),
        "supported_before": row["before_label"] == "supported",
        "supported": row["label"] == "supported",
    }
    return "".join("-" if facts[fact] is None else str(int(facts[fact])) for fact in FACTS)


def arm_rows(draw, seconds=0.0):
    """The two rows of a draw from :func:`pair`.

    The small-bound row is read by its plug-in interval, whatever its own status.
    """
    key, target = draw["key"], draw["bounded"]["target"]
    values, reference = draw["bounded"]["values"], draw["reference"]["values"]
    terms = json.dumps(
        {name: _code(key, name, row, reference[name]) for name, row in values.items()}
    )
    truth = truth_of(key, target)
    out = []
    for arm, fit in zip(ARMS, (draw["bounded"], draw["reference"]), strict=True):
        row = fit["values"][target]
        low, high = _limits(row) if arm == "bounded" else row["limits"]
        steps = [step for cell in fit["history"] for step in cell]
        out.append(
            {
                "stream": key,
                "arm": arm,
                "replicate": draw["id"],
                "n": law.size(key),
                "truth": float(truth),
                "psi": row["psi"],
                "se": row["se"],
                "covered": int(low <= truth <= high),
                "phase": draw["phase"],
                "low": float(low),
                "high": float(high),
                "ratio": float(row["R"]),
                "reach": float(row["H"]),
                "status": row["status"],
                "before": row["before"],
                "eligible": int(row["eligible"]),
                "shown": int(row["public"] is not None),
                "zeros": sum(step["zeros"] for step in steps),
                "clipped": sum(step["clipped"] for step in steps),
                "followers": min(step["followers"] for step in steps),
                "converged": int(all(fit["converged"])),
                "warned": len(fit["warnings"]),
                "terms": terms if arm == "bounded" else "{}",
                "seconds": float(seconds),
            }
        )
    return out
