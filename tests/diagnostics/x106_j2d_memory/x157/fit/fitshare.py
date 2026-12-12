"""Refit the IPSI and SDR worker share ``(F, w, m, c)`` of the longitudinal memory guard (X157-F7).

The guard's worker term is ``(m - 1) d + min(j, F) w d + c + j WORKER + HELPER``, so the
unmargined footprint of a parallel cold run is ``U = (m + min(j, F) w) d + c + j WORKER + HELPER
+ band``.  ``w`` and ``m`` are multiples of the predicted draw ``d`` (``draw_bytes``); ``c`` is a
fixed per-call term in bytes, which a pure per-draw share absorbs at small n and then inflates at
large n (cause 6).

Rows: every parallel (j >= 2) run of the X157 run 2 records (``records.jsonl``: G is the adjusted
footprint, P the PSS rise) and the archived cold rows of X106 J2d rev 9 (``archived/``, G only,
with ``d`` recomputed by the current ``draw_bytes`` in ``archived/draw.json``).  An archived row is
superseded when run 2 measured its family, fold count and n again, whatever the shape: the archived
rows ran on pre-X137 code, and at the one re-measured shape (IPSI T8, F 10, 100k, j 4) current code
uses about 35% less.  That drops four archived IPSI T8 rows (F 10 and 20, 20k, j 2 and 4) whose
shape run 2 measured only at T5; at the installed points they would read 1.50 to 1.85.

Per family and fold count of the grid {3, 5, 10, 20}, a two-stage linear program:
  safety     M U >= max(FLOOR G, P, G) on every row of that fold count;
  growth     M (m + k w) >= the conservative slope of G in d on every shape measured at two n;
  stage 1    minimise the largest M U / G over the rows (the 200k linearity cell excepted);
  then       at that largest ratio, minimise c (the term that does not grow with n), then m, then w;
with m >= 1 and w, c >= 0.  w and m are then rounded up to three decimals and c up to a whole MiB,
less a tolerance for solver noise (1e-7 and 10 KiB), and ``main()`` checks the floor again on the
rounded points.  Rows at fold counts off the grid (SDR 7) are checked through
``share()``'s interpolation, not fitted.

Usage: ``python fitshare.py [records.jsonl ...]`` (default: run 2 and run 3's current-code records); prints the fit and every row's ratio, and the JSON
points to stdout's last line.
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np
from scipy.optimize import linprog

HERE = Path(__file__).resolve().parent
WORKER = 251658240
HELPER = 67108864
MARGIN = 1.35
FLOOR = 1.29  # the lowest documented parallel ratio
GRID = (3, 5, 10, 20)
MIB = 2**20
GIB = 2**30
FAMILIES = ("ipsi", "sdr")


def rows(records: list[Path]) -> list[dict]:
    """Every parallel row, new and (not superseded) archived."""
    out = []
    for line in (line for path in records for line in path.read_text().splitlines()):
        r = json.loads(line)
        p = r["prediction"]
        if r["status"] != "ok" or p["jobs"] < 2 or p["family"] not in FAMILIES:
            continue
        out.append(
            {
                "family": p["family"],
                "folds": p["folds"],
                "n": r["cell"]["n"],
                "jobs": p["jobs"],
                "draw": p["draw"],
                "band": p["band"],
                "G": r["adjusted"],
                "P": r["pss_rise_peak"],
                "source": "run2",
                "label": json.dumps(r["cell"].get("case", "audit"), sort_keys=True),
                # The 200k linearity cell checks growth above the fitted range: it is held to
                # the safety rule but does not enter the sharpness objective.
                "check": r["cell"].get("tag") == "linearity",
            }
        )
    measured = {(r["family"], r["folds"], r["n"]) for r in out}
    draws = json.loads((HERE / "archived" / "draw.json").read_text())
    november = {}
    for path in sorted((HERE / "archived").glob("coldworkers*.jsonl")):
        for line in path.read_text().splitlines():
            r = json.loads(line)
            case = json.loads(r["case"])
            if r["status"] == "ok":
                november[(json.dumps(case, sort_keys=True), r["n"], r["n_jobs"])] = r["adjusted"]
            if (
                r["status"] != "ok"
                or r["n_jobs"] < 2
                or case.get("boot")
                or case["est"] not in FAMILIES
                or (case["est"], case["folds"], r["n"]) in measured
            ):
                continue
            out.append(
                {
                    "family": case["est"],
                    "folds": case["folds"],
                    "n": r["n"],
                    "jobs": r["n_jobs"],
                    "draw": draws[f"{r['case']}|{r['n']}"],
                    "band": 0.0,
                    "G": r["adjusted"],
                    "P": 0,
                    "source": "J2d-rev9",
                    "label": r["case"],
                }
            )
    out.extend(drift(out, november))
    return out


def drift(out: list[dict], november: dict) -> list[dict]:
    """Rows for the environment part of the drift from the superseded archived rows.

    The drift anchors (``../records-run3/pre-x137.jsonl``) rerun archived cells on the pre-X137
    code (``86cadf0c``, the parent of X137 part 2a) with today's libraries and box.  The part of
    the drop that is code is what supersedes the archived rows; the part that is not (November
    over today, on the same code) could come back with another library or box, so every run 2 row
    at an anchor shape is held to the safety rule again with G scaled by the largest parallel
    environment ratio.
    """
    anchors = HERE.parent / "records-run3" / "pre-x137.jsonl"
    ratios = []
    for line in anchors.read_text().splitlines():
        r = json.loads(line)
        cell = r["cell"]
        key = (json.dumps(cell["case"], sort_keys=True), cell["n"], cell["jobs"])
        if r["status"] == "ok" and cell["jobs"] >= 2 and key in november:
            ratios.append(november[key] / r["adjusted"])
    env = max(ratios)
    shapes = {(k[0], k[1]) for k in november}
    return [
        dict(r, G=r["G"] * env, P=0, source="drift")
        for r in out
        if r["source"] == "run2"
        and (json.loads(r["label"]) if r["label"] != '"audit"' else None)
        and (json.dumps(json.loads(r["label"]), sort_keys=True), r["n"]) in shapes
    ]


def unmargined(point: tuple[float, float, float], row: dict) -> float:
    w, m, c = point
    k = min(row["jobs"], row["folds"])
    return (m + k * w) * row["draw"] + c + row["jobs"] * WORKER + HELPER + row["band"]


def slopes(group: list[dict]) -> list[tuple[int, float]]:
    """Conservative growth per draw byte, ``(k, slope)``, for every shape measured at two n.

    For one shape (label and j) the slope is (largest G at the largest n - smallest G at the
    smallest n) / (difference of the draws).  The prediction must grow at least that fast in d,
    or the margin decays above the measured range.
    """
    out = []
    shapes: dict[tuple[str, int], list[dict]] = {}
    for r in group:
        shapes.setdefault((r["label"], r["jobs"]), []).append(r)
    for (_, jobs), rs in shapes.items():
        lo, hi = min(r["n"] for r in rs), max(r["n"] for r in rs)
        if lo == hi:
            continue
        small = [r for r in rs if r["n"] == lo]
        large = [r for r in rs if r["n"] == hi]
        d_small = min(r["draw"] for r in small)
        d_large = max(r["draw"] for r in large)
        rise = max(r["G"] for r in large) - min(r["G"] for r in small)
        out.append((min(jobs, small[0]["folds"]), rise / (d_large - d_small)))
    return out


def fit(group: list[dict], folds: int, *, fixed_term: bool = True) -> tuple[float, float, float]:
    """``(w, m, c)`` at one fold count, rounded up.

    ``fixed_term=False`` holds ``c`` at zero, the pure per-draw share that the guard carried
    before X157-F7; the guard's tests use it as a control.
    """
    # Every row is divided by its G and c is in GiB, so the program is well scaled.
    a_safe, b_safe, a_ratio, b_ratio = [], [], [], []
    for r in group:
        k = min(r["jobs"], folds)
        coef = np.array([k * r["draw"], r["draw"], GIB]) / r["G"]
        fixed = (r["jobs"] * WORKER + HELPER + r["band"]) / r["G"]
        a_safe.append(np.r_[-coef, 0.0])
        b_safe.append(fixed - max(FLOOR * r["G"], r["P"], r["G"]) / MARGIN / r["G"])
        if not r.get("check"):
            a_ratio.append(np.r_[MARGIN * coef, -1.0])
            b_ratio.append(-MARGIN * fixed)
    # Growth: MARGIN (m + k w) >= slope on every shape measured at two n (review 3, finding 1).
    for k, slope in slopes(group):
        a_safe.append(np.array([-MARGIN * k, -MARGIN, 0.0, 0.0]))
        b_safe.append(-slope)
    a, b = np.array(a_safe + a_ratio), np.array(b_safe + b_ratio)
    bounds = [(0, None), (1.0, None), (0, None if fixed_term else 0), (0, None)]
    first = linprog([0, 0, 0, 1], A_ub=a, b_ub=b, bounds=bounds)
    assert first.status == 0, first.message
    # Then, at that largest ratio, the smallest c, then the smallest m, then the smallest w, so
    # the point is unique and a rerun reproduces it.
    bounds[3] = (0, first.x[3] * (1 + 1e-9))
    x = first.x
    for i in (2, 1, 0):
        objective = [0.0] * 4
        objective[i] = 1.0
        step = linprog(objective, A_ub=a, b_ub=b, bounds=bounds)
        assert step.status == 0, step.message
        x = step.x
        bounds[i] = (bounds[i][0], x[i] * (1 + 1e-9) + 1e-12)
    w, m, c, _ = x
    c *= GIB
    return (
        math.ceil(w * 1000 - 1e-4) / 1000,
        math.ceil(m * 1000 - 1e-4) / 1000,
        math.ceil(c / MIB - 1e-2) * MIB,
    )


def share(points: list[tuple[int, float, float, int]], folds: int) -> tuple[float, float, float]:
    """``share()`` of the guard, with ``c``."""
    measured = [p[0] for p in points]
    if len(points) > 1 and folds > measured[-1]:
        (f0, *a), (f1, *b) = points[-2], points[-1]
        step = (folds - f1) / (f1 - f0)
        return tuple(
            max(max(p[i + 1] for p in points), b[i] + (b[i] - a[i]) * step) for i in range(3)
        )
    return tuple(float(np.interp(folds, measured, [p[i] for p in points])) for i in (1, 2, 3))


def main(records: list[Path]) -> dict[str, list[list[float]]]:
    every = rows(records)
    points: dict[str, list] = {}
    for family in FAMILIES:
        points[family] = []
        for folds in GRID:
            group = [r for r in every if r["family"] == family and r["folds"] == folds]
            if group:
                points[family].append([folds, *fit(group, folds)])
    print("family folds  w     m     c (MiB)")
    for family, pts in points.items():
        for f, w, m, c in pts:
            print(f"{family:5} {f:5} {w:6.3f} {m:6.3f} {c // MIB:6d}")
    print("\nfamily F  source    n       j  predict/G  predict/P  label")
    low = math.inf
    for r in sorted(every, key=lambda r: (r["family"], r["folds"], r["source"], r["n"], r["jobs"])):
        predicted = MARGIN * unmargined(share(points[r["family"]], r["folds"]), r)
        ratio = predicted / r["G"]
        low = min(low, ratio)
        assert predicted >= r["P"] and ratio >= FLOOR - 1e-9, (r, ratio)
        p = f"{predicted / r['P']:9.2f}" if r["P"] else "        -"
        print(
            f"{r['family']:5} {r['folds']:2} {r['source']:9} {r['n']:6} {r['jobs']}"
            f"  {ratio:9.3f}  {p}  {r['label']}"
        )
    print(f"\nlowest predict/G {low:.3f}")
    print(json.dumps(points))
    return points


if __name__ == "__main__":
    main(
        [Path(a) for a in sys.argv[1:]]
        or [
            HERE.parent / "records" / "records.jsonl",
            HERE.parent / "records-run3" / "current.jsonl",
        ]
    )
