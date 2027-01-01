"""Reporting study for the two poor-overlap counts. Review before drawing study keys."""

from __future__ import annotations

import argparse
import json
import time
from collections.abc import Iterable
from functools import cache
from pathlib import Path
from typing import Any
from unittest.mock import patch

import numpy as np
import pandas as pd
from scipy.integrate import quad
from scipy.special import expit
from sklearn.linear_model import LinearRegression, LogisticRegression

import cleverly
from cleverly.estimators import TMLE
from cleverly.interventions import Stochastic
from cleverly.learners import GLM
from cleverly.longitudinal import LTMLE, DynamicRegimen
from tests.studies.evidence.registry import ROOT, StudyRecord
from tests.studies.evidence.seeds import named_seed

ROOTS = {"one": 41327143, "several": 41386259, "cluster": 41391367}
DEVELOPMENT = 81735249
GOAL = 2000
CAP = 10000
BUDGET = 15 * 3600
GROUPS = {
    "G1": (6000, 0.04, 0.01, 0.1, 0.55, False),
    "G2": (6000, 0.04, 0.01, 0.1, 0.25, False),
    "G3": (1200, 0.08, 0.01, 0.1, 0.55, True),
    "G4": (4000, 0.021, 0.015, 0.05, 0.8, True),
    "G5": (6000, 0.004, 0.003, 0.015, 0.835, False),
    "G6": (4000, 0.01, 0.02, 0.05, 0.8, True),
    "G7": (2000, 0.05, 0.03, 0.1, 0.4, True),
}
RARE = {
    "R6490": (0.32, 0.04, 0.001, 0.05),
    "R6491": (0.32, 0.04, 0.04, 0.04),
    "R6495": (0.35, 0.05, 0.005, 0.06),
    "R8641": (0.32, 0.04, 0.04, 0.04),
}
SMOOTH = {
    "S1": (200, 0, 1),
    "S2": (1000, 0, 1),
    "S4": (2000, 0.5, 3),
    "S10": (1000, 1, 3),
    "S13": (10000, 1, 3),
    "M1": (1000, 0.5, 3),
    "M2": (2000, 1, 3),
    "normal200": (200, 0.5, 1),
    "normal1000": (1000, 0.5, 1),
}
VISITS = {
    "V5": (2000, 2, 0.4, (0.06, 2, 0.02, 0.6), -2.0),
    "Z1": (1500, 2, 0.4, (0.07, 1, 0.06, -0.4), 0.8),
    "Z5": (2500, 3, 0.3, (0.08, 3, 0.08, -0.4), 0.2),
    "N2": (1000, 2, 0.4, (0.1, 2, 0.05, 0.5), -1.8),
    "Z6": (1500, 2, 0.5, None, -1.0),
    "N5": (1200, 3, 0.35, None, -1.0),
    "N6": (2500, 2, 0.5, None, -2.8),
    "Y4": (800, 2, 0.4, None, -2.0),
}
CLUSTERS = ("k3_l3_none_end", "k1_l2_none_end", "k2_l2_none_end")
KINDS = {
    "one": (*GROUPS, *RARE, "F2", "F11", "X1", "level", "rule", *SMOOTH, "F16"),
    "several": (*VISITS, "R9217"),
    "cluster": CLUSTERS,
}
SOUND = {*SMOOTH, "Z6", "N5", "N6", "Y4", *CLUSTERS[1:]}
OFF = {"G1", "G2", "G3", "G4", "G5", "R6491", "V5", "N2", CLUSTERS[0]}
LAWS = {law: kind for kind, group in KINDS.items() for law in group}


def sample_size(law: str) -> int:
    if law in GROUPS:
        return GROUPS[law][0]
    if law in RARE or law == "R9217":
        return 3000
    if law in VISITS:
        return VISITS[law][0]
    if law in CLUSTERS:
        return 1200
    if law in SMOOTH:
        return SMOOTH[law][0]
    return {"X1": 4000, "F11": 1000}.get(law, 2000)


def targets(law: str) -> tuple[str, ...]:
    if law in ("rule", "level") or LAWS[law] != "one":
        arm = law if law in ("rule", "level") else "always"
        return (f"ey_regimen[{arm}]", "ey_regimen[never]", f"ate_regimen[{arm} vs never]")
    return ("ey1", "ey0", "ate")


STUDY = StudyRecord(
    name="Caution counts",
    slug="caution_counts",
    artifacts=ROOT / "tests" / "canonical" / "caution_counts",
    document="docs/technical-reference/method-evidence/caution-counts.md",
    anchor="caution-counts",
    scenarios={law: targets(law) for law in LAWS},
    replicates=CAP,
    n=6000,
    scenario_n={law: sample_size(law) for law in LAWS},
    seed=ROOTS["one"],
    named_sample_streams=True,
    publication_policy="reporting",
    modules=("tests/studies/caution_counts.py",),
    runner_module="tests.studies.caution_counts",
    properties_module="tests.studies.caution_counts",
    reported_scenarios=frozenset(LAWS),
)


def normal_mean(fn: Any) -> float:
    """Integrate over a standard normal input, splitting at zero for the absolute value."""

    def integrand(z: float) -> float:
        return float((fn(z) + fn(-z)) * np.exp(-z * z / 2) / np.sqrt(2 * np.pi))

    return float(quad(integrand, 0, 12, epsabs=1e-12, epsrel=1e-12)[0])


@cache
def mean(law: str, a: int) -> float:
    """Population intervention mean without any random truth draws."""
    if law in GROUPS:
        _, s, _, b, d, _ = GROUPS[law]
        return b + s * d * a
    if law in RARE:
        s, b, lo, hi = RARE[law]
        return (1 - s) * b + s * (hi if a else lo)
    if law in VISITS:
        _, k, _, group, base = VISITS[law]

        def risk(x: float) -> float:
            q = expit(-0.3 + 0.5 * x + 0.5 * a)
            values = expit(base + 0.4 * x + 0.3 * k * a + 0.4 * np.arange(2))
            if a and group:
                values = (1 - group[0]) * values + group[0] * np.clip(values + group[3], 0, 1)
            return float(values[0] * (1 - q) + values[1] * q)

        return normal_mean(risk)
    if law.startswith("normal"):
        return 0.3 * a
    if law in ("M1", "M2"):
        return normal_mean(
            lambda z: normal_mean(lambda w: expit(-2 + 0.6 * abs(z) + 0.5 * a + 0.4 * a * w))
        )
    if law in SMOOTH:
        return normal_mean(lambda z: expit((-3.3 if law == "S2" else -1.0) + 0.5 * z + 0.4 * a))
    return {
        "R9217": (0.04, 0.04),
        "F2": (0.236, 0.3),
        "F11": (0.0, 0.15),
        "F16": (0.1, 0.154),
        "X1": (0.12, 0.1425),
        "rule": (0.3, 0.33),
        "level": (0.3, 0.355),
    }[law][a]


@cache
def truths(law: str) -> dict[str, float]:
    """Select the two means and their difference in that order."""
    if law in CLUSTERS:
        from tests.studies import few_cluster_longitudinal_designs as study

        table = study.estimand_truths(law)
        return {name: table[name] for name in targets(law)}
    t, c = mean(law, 1), mean(law, 0)
    return dict(zip(targets(law), (t, c, t - c), strict=True))


def logistic() -> LogisticRegression:
    return LogisticRegression(C=1e6)


def point(law: str, r: np.random.Generator) -> Any:
    """Generate one of the point-treatment screens and request all three estimates."""
    bounds: Any = "auto"
    known = False
    cov: np.ndarray
    x: np.ndarray
    continuous = law == "F11" or law.startswith("normal")
    if law in SMOOTH:
        n, b, p = SMOOTH[law]
        z = r.normal(size=(n, 3))
        x = z[:, 0]
        g = expit(b * x + (0.3 * z[:, 1] - 0.3 * z[:, 2] if p == 3 else 0))
        a = r.binomial(1, g)
        m = expit((-3.3 if law == "S2" else -1.0) + 0.5 * x + 0.4 * a)
        if law in ("M1", "M2"):
            m = expit(-2 + 0.6 * np.abs(x) + 0.5 * a + 0.4 * a * z[:, 1])
        y = x + 0.3 * a + r.normal(size=n) if continuous else r.binomial(1, m)
        cov = z[:, :p]
    elif law == "F16":
        cov = r.binomial(1, 0.3, (2000, 2))
        x = cov.prod(axis=1)
        g = np.where(x, 0.02, 0.5)
        a = r.binomial(1, g)
        y = r.binomial(1, 0.1 + 0.6 * x * a)
    else:
        if law in GROUPS:
            n, s, prob, b, d, known = GROUPS[law]
            bounds = (0.005, 0.995) if known else (0.05, 0.95)
        elif law in RARE:
            s, b, lo, hi = RARE[law]
            n, prob, known, bounds = 3000, 0.03, True, (0.005, 0.995)
        else:
            n, s, prob = {
                "F2": (2000, 0.06, 0.02),
                "F11": (1000, 0.05, 0.02),
                "X1": (4000, 0.05, 0.02),
            }[law]
        x = r.binomial(1, s, n)
        cov = x[:, None]
        if law == "X1":
            known, bounds = True, (0.005, 0.995)
            u = x * r.binomial(1, 0.5, n)
            cov = np.c_[x, u]
        g = np.where(x, prob, 0.5)
        a = r.binomial(1, g)
        if law == "X1":
            y = r.binomial(1, np.where(x, np.where(u, 0.99, np.where(a, 0.99 - 0.08, 0.01)), 0.1))
        elif law == "F2":
            a = 1 - a
            y = r.binomial(1, np.where(a, 0.3, 0.2) + 0.6 * x * (1 - a))
        elif law == "F11":
            y = 3 * x * a + r.normal(size=n)
        elif law in RARE:
            y = r.binomial(1, np.where(x, np.where(a, hi, lo), b))
        else:
            y = r.binomial(1, b + d * x * a)
    frame = pd.DataFrame(cov.astype(float), columns=[f"X{i}" for i in range(cov.shape[1])])
    return (
        TMLE(
            cross_fit=law == "S10",
            estimands=("ey1", "ey0", "ate"),
            outcome_learner=LinearRegression() if continuous else logistic(),
            treatment_learner=logistic(),
            g_bounds=bounds,
            random_state=1,
        )
        .fit(
            frame.assign(A=a, Y=y),
            treatment="A",
            outcome="Y",
            covariates=list(frame),
            **({"treatment_probabilities": g} if known else {}),
        )
        .single()
    )


def visits(law: str, r: np.random.Generator) -> Any:
    """Fit both constant plans, including the second-visit rare group."""
    a: np.ndarray
    if law == "R9217":
        k = 2
        s = r.binomial(1, 0.32, 3000)
        a = r.binomial(1, 0.5, len(s))
        c = r.binomial(1, np.where(s, 0.08, 0.5))
        data = {
            "X": r.normal(size=len(s)),
            "S": s,
            "L2": r.binomial(1, 0.5, len(s)),
            "A1": a,
            "A2": c,
            "Y": r.binomial(1, 0.04, len(s)),
        }
        baseline = ["X", "S"]
    else:
        n, k, b, grp, base = VISITS[law]
        x = r.normal(size=n)
        s = r.binomial(1, grp[0], n) if grp else np.zeros(n, int)
        data = {"X": x, "S": s}
        baseline = ["X", "S"] if grp else ["X"]
        total = np.zeros(n)
        a = np.zeros(n)
        for t in range(1, k + 1):
            l = r.binomial(1, expit(-0.3 + 0.5 * x + 0.5 * a)) if t > 1 else np.zeros(n, int)
            if t > 1:
                data[f"L{t}"] = l
            g = expit(b * (0.8 * x + 0.6 * l - 0.3 * (t > 1)))
            if grp and grp[1] == t:
                g = np.where(s, grp[2], g)
            a = r.binomial(1, g)
            data[f"A{t}"] = a
            total += a
        risk = expit(base + 0.4 * x + 0.3 * total + 0.4 * l)
        if grp:
            risk = np.where((s == 1) & (total == k), np.clip(risk + grp[3], 0, 1), risk)
        data["Y"] = r.binomial(1, risk)
    return LTMLE(
        {"always": 1, "never": 0},
        reference="never",
        n_folds=1,
        outcome_learner=logistic(),
        pseudo_learner=GLM(),
        treatment_learner=logistic(),
        simultaneous=False,
        random_state=1,
    ).fit(
        pd.DataFrame(data),
        outcome="Y",
        baseline=baseline,
        treatment=[f"A{t}" for t in range(1, k + 1)],
        time_varying=[[]] + [[f"L{t}"] for t in range(2, k + 1)],
    )


def policy(law: str, r: np.random.Generator) -> Any:
    """Fit X357's one-visit rule or mixture with the zero level as development reference."""
    from tests.discrete_law_longitudinal import CellMeans
    from tests.discrete_law_longitudinal_multivalue import CellProbabilities

    def mix(frame: pd.DataFrame) -> np.ndarray:
        return np.tile([0.5, 0.3, 0.2], (len(frame), 1))

    def rule(frame: pd.DataFrame) -> np.ndarray:
        return np.asarray(frame["X"])

    x = r.binomial(1, 0.1, 2000)
    if law == "level":
        plan = DynamicRegimen(law, (Stochastic(mix, "q", density_kind="known"),))
        g = np.tile([0.6, 0.397, 0.003], (len(x), 1))
    else:
        plan = DynamicRegimen(law, (rule,), rule_kind="known")
        p = np.where(x, 0.01, 0.5)
        g = np.c_[1 - p, p]
    a = (r.random(len(x))[:, None] > g.cumsum(1)).sum(1)
    y = r.binomial(1, np.array([0.3, 0.35, 0.5])[a] if law == "level" else 0.3 + 0.3 * x * a)
    return LTMLE(
        {law: plan, "never": 0},
        reference="never",
        n_folds=1,
        outcome_learner=CellMeans(),
        pseudo_learner=CellMeans(),
        treatment_learner=CellProbabilities(),
        g_bounds=(0.0001, 1.0),
        simultaneous=False,
        random_state=1,
    ).fit(
        pd.DataFrame({"X": x, "A": a, "Y": y}),
        outcome="Y",
        baseline=["X"],
        treatment=["A"],
        time_varying=[[]],
    )


def fit(law: str, seed: int) -> Any:
    """Run one fit without using any source study's seed schedule."""
    if law in CLUSTERS:
        from tests.studies import clustered_panel_laws as panel
        from tests.studies import few_cluster_longitudinal_designs as study

        design = panel.DESIGNS_BY_NAME[law]
        frame = panel.draw(design, 30, "equal40", seed)
        return study.fit_draw(
            design, frame, 30, "ltmle_in_sample", "estimated", exclude=("stochastic",)
        )[0]
    r = np.random.default_rng(seed)
    if law in ("rule", "level"):
        return policy(law, r)
    if LAWS[law] == "several":
        return visits(law, r)
    return point(law, r)


def draw(law: str, index: int, development: bool) -> dict[str, Any]:
    """Record both pre-merge diagnostics. Only the fitted estimate decides silence."""
    from cleverly.inference import _readings

    root = DEVELOPMENT if development else ROOTS[LAWS[law]]
    seed = named_seed(root, law, index)
    levels = truths(law)
    counts: dict[str, Any] = {}
    limits: dict[str, Any] = {}
    original = _readings.overlap_cautions
    limit = _readings.limit_caution

    def record(where: str, followers: Any, shift: Any, share: Any = None) -> Any:
        counts[where] = (followers, shift)
        return original(where, followers, shift, share)

    def bias(where: str, value: Any) -> Any:
        limits[where] = value
        return limit(where, value)

    with (
        patch.object(_readings, "overlap_cautions", record),
        patch.object(_readings, "limit_caution", bias),
    ):
        try:
            result = fit(law, seed)
        except ValueError as exc:
            if development:
                raise
            return {"refusal": str(exc), "estimates": {}}
    readings = {}
    for j, (name, truth) in enumerate(levels.items()):
        if name not in result.estimates:
            continue
        item = result.estimates[name]
        ci = item.ci if item.supplies_inference else None
        covered = None if ci is None else bool(ci[0] <= truth <= ci[1])
        prefix = ("arm 1", "arm 0")[j] if j < 2 and name in ("ey0", "ey1") else name
        sites = [site for site in counts if site == prefix or site.startswith(prefix + ", ")]
        missing = j < 2 and (not sites or any(None in counts[site] for site in sites))
        marks = [(v.code, v.where, v.count, v.line) for v in item.cautions]
        fire = any(v.code == "poor_overlap" for v in item.cautions)
        unread = missing or any("poor_overlap not checked" in n for n in item.assumptions)
        readings[name] = {"covered": covered, "fire": fire, "unread": unread, "marks": marks}
    return {"estimates": readings, "counts": counts, "limit": limits}


def empty(law: str) -> dict[str, dict[str, int]]:
    return {
        key: {
            "shown": 0,
            "silent": 0,
            "hits": 0,
            "fires": 0,
            "unread": 0,
            "misses": 0,
            "any_mark": 0,
        }
        for key in truths(law)
    }


def add(table: dict[str, dict[str, int]], row: dict[str, Any], control: bool | None = None) -> None:
    """Accumulate the first 2,000 silent intervals separately for each estimate."""
    for key, item in row["estimates"].items():
        cell = table[key]
        cell["unread"] += item["unread"]
        cell["any_mark"] += bool(item["marks"])
        fire = item["fire"] if control is None else control
        cell["fires"] += fire
        if item["covered"] is None:
            continue
        cell["shown"] += 1
        if not fire and cell["silent"] < GOAL:
            cell["silent"] += 1
            cell["hits"] += item["covered"]
            cell["misses"] += not item["covered"]


def protected(cell: dict[str, int], n: int) -> bool:
    """Use the exact lower-end gate or the inconclusive unconditional miss gate."""
    if not cell["shown"] or cell["unread"]:
        return False
    if cell["silent"] == GOAL:
        return cell["hits"] >= 1766
    return cell["misses"] * 25 <= n


def quiet(cell: dict[str, int], n: int) -> bool:
    return cell["fires"] * 10 <= n


def complete(table: dict[str, dict[str, int]], n: int) -> bool:
    return n == CAP or all(cell["silent"] == GOAL for cell in table.values())


def report(rows: dict[str, Iterable[dict[str, Any]]]) -> dict[str, Any]:
    """Invalidate every reading if a kind's planted failure survives its gate."""
    output = {}
    for kind, laws in KINDS.items():
        off_failed = on_failed = False
        passed = True
        tables: dict[str, Any] = {}
        for law in laws:
            data = rows.get(law, [])
            n = 0
            table, off, on = empty(law), empty(law), empty(law)
            for row in data:
                n += 1
                add(table, row)
                add(off, row, False)
                add(on, row, True)
            if not complete(table, n):
                tables[law] = "no reading"
                if law != "F16":
                    passed = False
                continue
            for key, cell in table.items():
                if law in OFF and (kind != "cluster" or key == "ey_regimen[never]"):
                    mutant = off[key]
                    if mutant["shown"] and not mutant["unread"] and not protected(mutant, n):
                        off_failed = True
                if law in SOUND and not quiet(on[key], n):
                    on_failed = True
                if law != "F16" and (
                    not protected(cell, n) or (law in SOUND and not quiet(cell, n))
                ):
                    passed = False
            tables[law] = {"draws": n, "estimates": table}
        if not off_failed or not on_failed:
            raise RuntimeError(
                f"{kind} controls failed to discriminate (off={off_failed}, on={on_failed})"
            )
        output[kind] = {"pass": passed, "laws": tables}
    return output


def run(path: Path, development: bool) -> None:
    """Run sequential law shards with a single cumulative CPU clock and durable draws."""
    import sqlite3

    start = time.process_time()
    with sqlite3.connect(path) as db:
        db.execute(
            "CREATE TABLE IF NOT EXISTS samples(law TEXT,i INTEGER,body TEXT,PRIMARY KEY(law,i))"
        )
        db.execute("CREATE TABLE IF NOT EXISTS ledger(mode INTEGER PRIMARY KEY,cpu REAL)")
        entry = db.execute("SELECT mode,cpu FROM ledger").fetchone()
        if entry and bool(entry[0]) != development:
            raise ValueError("development and study ledgers must differ")
        prior = entry[1] if entry else 0.0
        for law in LAWS:
            table = empty(law)
            n = 0
            for i, body in db.execute("SELECT i,body FROM samples WHERE law=? ORDER BY i", (law,)):
                if n != i:
                    raise ValueError("gap in shard")
                add(table, json.loads(body))
                n += 1
            while not complete(table, n) and (not development or not n):
                if prior + time.process_time() - start >= BUDGET:
                    break
                row = draw(law, n, development)
                body = json.dumps(row, default=float, allow_nan=False)
                elapsed = prior + time.process_time() - start
                db.execute("INSERT OR REPLACE INTO ledger VALUES(?,?)", (development, elapsed))
                if elapsed >= BUDGET:
                    db.commit()
                    break
                db.execute("INSERT INTO samples VALUES(?,?,?)", (law, n, body))
                db.commit()
                n += 1
                add(table, row)
            if development:
                print(
                    law,
                    n,
                    "shown",
                    [c["shown"] for c in table.values()],
                    "unread",
                    [c["unread"] for c in table.values()],
                    flush=True,
                )
        if not development:
            print(
                json.dumps(
                    report(
                        {
                            law: (
                                json.loads(x)
                                for (x,) in db.execute(
                                    "SELECT body FROM samples WHERE law=? ORDER BY i", (law,)
                                )
                            )
                            for law in LAWS
                        }
                    ),
                    indent=2,
                )
            )


def main() -> None:
    """Development uses a disjoint root and never evaluates the registered gates."""
    parser = argparse.ArgumentParser()
    parser.add_argument("ledger", type=Path)
    parser.add_argument("--development", action="store_true")
    args = parser.parse_args()
    print(Path(cleverly.__file__).resolve().relative_to(Path.cwd()).as_posix())
    if not args.development:
        parser.error("review pending for the law count and X357 reference")
    run(args.ledger, args.development)


if __name__ == "__main__":
    main()
