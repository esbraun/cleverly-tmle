"""Paired selection experiment. No declaration, registration or pilot data."""

from __future__ import annotations

import hashlib
import json
import time
import warnings
from contextlib import ExitStack
from dataclasses import dataclass
from itertools import combinations
from pathlib import Path
from unittest.mock import patch

import numpy as np
from scipy.stats import betabinom, binom

from cleverly.longitudinal import blip, estimator
from cleverly.longitudinal.msm import cell_terms
from tests.studies import _msm_cumulative_bound_law as law

TRUNCATED = "truncated_cumulative_plugin"


def sizes(key):
    return {
        "Mix": (30000, 80000),
        "Rare": (0, 4000),
        "E1": (12000, 30000),
        "E2": (12000, 30000),
    }.get(key, (6000, 16000))


def block(key, phase, shard, count=None):
    """Half-open contiguous ID range for one zero-based shard."""
    if phase not in (1, 2) or (key == "Rare" and phase == 1):
        raise ValueError((key, phase))
    n = sizes(key)[phase - 1]
    if count is None:
        count = 2 if phase == 2 and key in {"C2", "C3", "C6", "S2", "S3", "N2", "E2"} else 1
    if not 0 <= shard < count:
        raise ValueError(shard)
    q, r = divmod(n, count)
    start = q * shard + min(shard, r)
    return range(start, start + q + (shard < r))


@dataclass(frozen=True)
class Gate:
    name: str
    group: str
    event: str
    n: int
    minimum: int
    design: float
    adverse: float
    null: float | None = None

    def read(self, draws):
        chosen = [d for d in draws if self.group == "all" or d[self.group]]
        hits = [d[self.event] for d in chosen]
        m = len(hits)
        h = int(sum(hits))
        fixed = int(sum(hits[: self.n]))
        p = h / m if m else np.nan
        return {
            "eligible": m,
            "hits": h,
            "first": fixed,
            "required": self.minimum,
            "quota": self.n,
            "passed": m >= self.n and fixed >= self.minimum,
            "plug_in": float(binom.sf(self.minimum - 1, self.n, p)),
            "predictive": float(betabinom.sf(self.minimum - 1, self.n, h + 0.5, m - h + 0.5))
            if m
            else np.nan,
            "scenario": float(binom.sf(self.minimum - 1, self.n, self.design)),
            "adverse": float(binom.sf(self.minimum - 1, self.n, self.adverse)),
        }


def gates(key):
    if key == "Rare":
        return []
    if key == "Mix":
        return [
            Gate("withheld", "all", "caught", 80000, 12000, 0.60, 0.10),
            *[Gate(g, "all", g, 80000, 20000, 0.31, 0.20) for g in ("shown", "added")],
            *[
                Gate(g + "_coverage", g, "hit", 20000, 18110, 0.915, 0.89, 0.90)
                for g in ("shown", "added")
            ],
        ]
    if key.startswith("E"):
        return [
            Gate("shown", "all", "shown", 30000, 9000, 0.43, 0.25),
            Gate("withheld", "all", "caught", 30000, 4500, 0.35, 0.10),
            Gate("coverage", "shown", "hit", 9000, 8174, 0.93, 0.88, 0.90),
            Gate("reference", "shown", "reference", 9000, 8390, 0.945, 0.91, 0.925),
        ]
    harmful = key.startswith(("C", "I"))
    chosen = "caught" if harmful else "shown"
    return [
        Gate("available", "all", chosen, 16000, 15872, 0.999, 0.98, 0.99),
        Gate(
            "coverage", chosen, "reference" if harmful else "hit", 15000, 13958, 0.942, 0.91, 0.925
        ),
        Gate("miss", chosen, "miss", 15000, 1673, 0.14, 0.08, 0.105)
        if harmful
        else Gate("retained", chosen, "retained", 15000, 14813, 0.997, 0.975, 0.985),
    ]


def summarize(rows):
    """Coverage, paired discordance and calibration for all qualifying IDs."""
    if not rows:
        return {"n": 0}
    estimates = np.array([r["psi"] for r in rows])
    se = np.sqrt(np.mean([r["se"] ** 2 for r in rows]))
    spread = np.std(estimates, ddof=1) if len(rows) > 1 else None
    ref = np.array([r["reference_psi"] for r in rows])
    ref_sd = np.std(ref, ddof=1) if len(rows) > 1 else None
    ref_rms = np.sqrt(np.mean([r["reference_se"] ** 2 for r in rows]))
    return {
        "n": len(rows),
        "mean": float(estimates.mean()),
        "bias": float(estimates.mean() - rows[0]["truth"]),
        "sd": spread,
        "rms": se,
        "ratio": se / spread if spread else None,
        "reference_mean": float(ref.mean()),
        "reference_bias": float(ref.mean() - rows[0]["truth"]),
        "reference_sd": ref_sd,
        "reference_rms": ref_rms,
        "reference_ratio": ref_rms / ref_sd if ref_sd else None,
        "bounded_rate": float(np.mean([r["hit"] for r in rows])),
        "reference_rate": float(np.mean([r["reference"] for r in rows])),
        "bounded": sum(r["hit"] for r in rows),
        "reference": sum(r["reference"] for r in rows),
        "reference_shown": sum(r["ref_public"] for r in rows),
        "reference_public_hits": sum(r["ref_public"] and r["ref_hit"] for r in rows),
        "paired": [
            sum((r["hit"], r["reference"]) == (i, j) for r in rows)
            for i in (False, True)
            for j in (False, True)
        ],
    }


def report(key, draws):
    ordered = sorted(draws, key=lambda d: d["id"])
    ids = [d["id"] for d in ordered]
    if ids != list(range(len(ids))):
        raise ValueError("duplicate or missing draw")
    if any(d["key"] != key for d in ordered) or len({d["phase"] for d in ordered}) != 1:
        raise ValueError("mixed or empty streams")
    rows = []
    for draw in ordered:
        item = draw["reference"]["values"][draw["bounded"]["target"]]
        rows.append(draw["selection"] | {"reference_psi": item["psi"], "reference_se": item["se"]})
    results = {gate.name: gate.read(rows) for gate in gates(key)}
    groups = {"all": summarize(rows)}
    for group in ("caught", "shown", "added", "low", "high_reach"):
        for value in (True, False):
            groups[group if value else "other_" + group] = summarize(
                [r for r in rows if r[group] == value]
            )
    fixed = {}
    for gate in gates(key):
        if gate.group != "all":
            take = [i for i, r in enumerate(rows) if r[gate.group]][: gate.n]
            fixed[gate.name] = {
                "last_id": take[-1] if take else None,
                "summary": summarize([rows[i] for i in take]),
            }
    result = {"gates": results, "groups": groups, "fixed": fixed}
    if key == "O":
        result["ordinary"] = ordinary(ordered)
    return result


def risk(reports):
    """Union bounds without assuming independence across nested selections."""

    def combine(tables):
        return {
            k: max(
                0.0,
                1
                - sum(
                    1 - g[k] if np.isfinite(g[k]) else 1.0
                    for table in tables
                    for g in table["gates"].values()
                ),
            )
            for k in ("plug_in", "predictive", "scenario")
        }

    return {key: combine([table]) for key, table in reports.items()} | {
        "whole": combine(reports.values())
    }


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
    hit = e.bound_ratio < 0.95 and e.omission_reach >= 0.65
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


def pair(key, index, phase=0):
    data, split, learner = law.seeds(key, phase, index)
    split, learner = (int(seed.generate_state(1)[0]) for seed in (split, learner))
    frame = law.draw(key, np.random.default_rng(data))
    ref = _one(key, frame, 1e-6, split, learner)
    current = _one(key, frame, law.BOUNDS[key], split, learner)
    name = current["target"]
    truth = law.truth(key)[law.TERMS[key]]
    a, b = current["values"][name], ref["values"][name]

    def covers(limits):
        return bool(limits is not None and limits[0] <= truth <= limits[1])

    shown = a["public"] is not None
    hit = covers(a["public"] if shown else a["before_limits"])
    reference = covers(b["limits"])
    caught = a["eligible"] and a["R"] < 0.95 and a["H"] >= 0.65 and a["status"] == TRUNCATED
    selection = {
        "shown": shown,
        "caught": caught,
        "low": a["R"] < 0.95,
        "high_reach": a["H"] >= 0.65,
        "added": shown and a["R"] < 0.95,
        "hit": hit,
        "miss": not hit,
        "reference": reference,
        "retained": hit or not reference,
        "ref_public": b["public"] is not None,
        "ref_hit": covers(b["public"]),
        "psi": a["psi"],
        "se": a["se"],
        "truth": truth,
    }
    out = {
        "id": index,
        "key": key,
        "phase": phase,
        "split": split,
        "learner": learner,
        "selection": selection,
        "bounded": current,
        "reference": ref,
        "truth": law.truth(key),
    }
    if key in {"Rare", "O"}:
        plans = law.fit(key, frame, "auto", split, learner, plans_only=True)
        out["plans"] = {name: _reading(e, e) for name, e in plans.estimates.items()}
        names = {
            index[0]: name
            for name, index in plans.parameter_index.items()
            if name.startswith("ey_regimen[")
        }
        if set(names) != set(law.ARMS):
            raise ValueError(names)
        for row in current["values"].values():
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
                and out["plans"][k]["R"] < 0.95
                and out["plans"][k]["H"] >= 0.65
                for k in terms
            )
    return out


def ordinary(draws):
    """Assess each denominator separately, keeping gross term losses visible."""
    terms = {}
    for d in draws:
        for name, row in d["bounded"]["values"].items():
            for kind, before, after in (
                ("interval", row["eligible"], row["public"] is not None),
                ("support", row["before_label"] == "supported", row["label"] == "supported"),
            ):
                counts = terms.setdefault(
                    (name, kind), {"eligible": 0, "gross": 0, "shared": 0, "chargeable": 0}
                )
                counts["eligible"] += int(before)
                if before and not after:
                    counts["gross"] += 1
                    counts["shared" if row["shared"] else "chargeable"] += 1
    result = {}
    for kind in ("interval", "support"):
        by_term = {k: v for (k, type_), v in terms.items() if type_ == kind}
        n = sum(r["eligible"] for r in by_term.values())
        charge = sum(r["chargeable"] for r in by_term.values())
        result[kind] = {
            "terms": by_term,
            "eligible": n,
            "chargeable": charge,
            "stop": 100 * charge > n if n else None,
        }
    result["review"] = [
        k for k, r in result["interval"]["terms"].items() if 100 * r["gross"] > r["eligible"]
    ]
    return result


def pilot_review(reports):
    """A missing stream or unassessed risk cannot authorize declaration."""
    expected = {k for k in law.STREAMS if sizes(k)[0]}
    if reports.keys() != expected or any(
        row["groups"]["all"]["n"] != sizes(key)[0]
        or row["gates"].keys() != {g.name for g in gates(key)}
        for key, row in reports.items()
    ):
        raise ValueError("incomplete pilot")
    risks = risk(reports)
    losses = reports["O"]["ordinary"]
    review = bool(losses["review"]) or any(losses[k]["stop"] for k in ("interval", "support"))
    for key, row in reports.items():
        shown = row["groups"]["shown"]
        if shown["n"] and shown["bounded"] < 0.90 * shown["n"]:
            review = True
        if key.startswith(("C", "I")):
            caught = row["groups"]["caught"]
            if not caught["n"] or caught["reference"] - caught["bounded"] <= 0.03 * caught["n"]:
                review = True
    return {
        "risk": risks,
        "stop": review or any(min(values.values()) < 0.90 for values in risks.values()),
    }


def run_shard(folder, key, phase, shard, *, declaration, code, count=None, clock=time.monotonic):
    """One serial shard inside the externally metered study job.

    The launcher supplies the frozen declaration bytes and library digest, limits
    workers and enforces the wall and memory caps. Keep failed IDs for diagnosis.
    """
    if not declaration or not code:
        raise ValueError("missing frozen inputs")
    stamp = hashlib.sha256(declaration)
    stamp.update(code.encode())
    for source in (__file__, law.__file__):
        stamp.update(Path(source).read_bytes())
    stamp.update(json.dumps([key, phase, [s.entropy for s in law.seeds(key, phase, 0)]]).encode())
    path = Path(folder) / ("pilot" if phase == 1 else "declared") / key / stamp.hexdigest()
    ids = block(key, phase, shard, count)
    path.mkdir(exist_ok=True, parents=True)
    start = clock()
    longest = 0.0
    for index in ids:
        target = path / f"{index}.json"
        if target.exists():
            row = json.loads(target.read_text(encoding="utf8"))
            if (row["id"], row["key"], row["phase"]) != (index, key, phase):
                raise ValueError("checkpoint mismatch")
            longest = max(longest, row["elapsed"])
            continue
        failure = target.with_suffix(".failure")
        if failure.exists():
            raise RuntimeError(f"unresolved failed draw {key} {index}")
        if clock() - start + longest >= 7 * 3600:
            return index
        begin, cpu = clock(), time.process_time()
        try:
            row = pair(key, index, phase)
            row.update(elapsed=clock() - begin, cpu=time.process_time() - cpu)
            longest = max(longest, row["elapsed"])
            temp = target.with_suffix(".partial")
            temp.write_text(json.dumps(row, default=lambda x: x.item()), encoding="utf8")
            temp.replace(target)
        except Exception as exc:
            failure.write_text(repr(exc), encoding="utf8")
            raise
    return ids.stop
