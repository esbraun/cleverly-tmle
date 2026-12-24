"""Supported-only F18 readings, paired diagnostics and full-size count sensitivities."""

from collections import Counter
from unittest.mock import patch

import numpy as np

from tests.studies import sparse_arm_support as s

from .wald_reader import adjacent


def _side(cell, est, draws):
    ok = np.array([not x["error"] for x in draws])
    z = {k: np.array([x["rows"][est][k] for x in draws if not x["error"]], float) for k in s.FIELDS}
    z.update(s.derived(z))
    sup = s.supported(z)
    errors = len(draws) - len(sup)
    masks = {"lost": ~ok}

    def add(name, mask):
        full = np.zeros(len(draws), bool)
        full[ok] = mask
        masks[name] = full

    add("withheld", ~sup)
    add("labelled", z["lab"] == 1)
    add("outranked", z["outranked"] == 1)
    add("concentrated", s.count_floor(z))
    for band in s.BANDS:
        if band.name != "stratum" or cell.clustered:
            within = band.mask(z, cell.floor(est))
            add(band.name, within)
            add(band.name + "_shown", within & sup)
    for prefix in ("", "raw_", *(v + "_" for v in s.VARIANTS + s.DERIVED)):
        shown = s.supported(z, prefix)
        add(prefix + "shown", shown)
        add(prefix + "hits", shown & s.covers(z, prefix))

    stats = {
        "errors": errors,
        "flagged": errors > s.ERROR_FLAG * len(draws),
        "attempted": len(draws),
        "R": len(sup),
        "finite_counts": int((np.isfinite(z["c_lab"]) & np.isfinite(z["c_fac"])).sum()),
        "safety": s.safety(cell, est, z),
        "two_part": s.two_part_safety(cell, est, z),
        "status": dict(Counter(x["rows"][est]["status"] for x in draws if not x["error"])),
    }
    return stats, masks, z


def _switch(old, new):
    def change(mask):
        count = int(mask.sum())
        return {"count": count, "exact": list(s.cp(count, len(mask)))}

    return {
        "before": int(old.sum()),
        "head": int(new.sum()),
        "overlap": int((old & new).sum()),
        "up": change(new & ~old),
        "down": change(old & ~new),
    }


def _counts(masks):
    counts = Counter({k: int(masks[k].sum()) for k in ("lost", "withheld", "hits")})
    counts["misses"] = int(masks["shown"].sum()) - counts["hits"]
    return counts


def _sensitivity(anchor, left, right):
    counts = Counter(
        lost=anchor["errors"],
        withheld=anchor["R"] - anchor["n"],
        hits=anchor["hits"],
        misses=anchor["n"] - anchor["hits"],
    )
    cases = []
    for table in adjacent(counts, _counts(left), _counts(right)):
        n = table["hits"] + table["misses"]
        interval = list(s.cp(table["hits"], n)) if n else None
        cases.append(
            {
                "counts": dict(table),
                "n": n,
                "cov_ci": interval,
                "passed": interval[0] >= s.COVERAGE_BAR if interval else None,
            }
        )
    return cases


def _endpoints(name, est, z):
    sup = s.supported(z)
    row = s.coverage(sup, s.covers(z))
    mask = sup & np.isfinite(s.half_width(z))
    seed = s.boot_seed(name, est)
    # Capture the original multinomials for the paired smooth shift only.
    counts = []
    original = s.boot_counts

    def capture(n, seed):
        counts.append(original(n, seed))
        return counts[-1]

    with patch.object(s, "boot_counts", capture):
        ratio = s.se_ratio(z, mask, seed)
    ratio["ratio_above_bar"] = ratio.pop("ratio_pass")
    return s._jsonable(row | ratio), mask, counts[0] if counts else None


def _paired_ratio(left, right, mask, counts):
    if counts is None:
        return None
    psi = left["psi"][mask]
    n = len(psi)
    change = (s.half_width(right) - s.half_width(left))[mask]
    with np.errstate(invalid="ignore", divide="ignore"):
        sd = np.sqrt((counts @ (psi * psi) - (counts @ psi) ** 2 / n) / (n - 1))
        shift = (counts @ change / n) / sd
    if not np.isfinite(shift).all():
        return None
    a = (1 - s.CONFIDENCE) / 2
    return np.quantile(shift, [a, 1 - a]).tolist()


def _translate(anchor, a, b):
    def move(x, y, z):
        return x + (z - y) if y is not None and z is not None else None

    out = {k: move(anchor[k], a[k], b[k]) for k in ("coverage", "ratio")}
    for key in ("cov_ci", "ratio_ci"):
        out[key] = [move(x, y, z) for x, y, z in zip(anchor[key], a[key], b[key], strict=True)]
    lo = out["cov_ci"][0]
    out.update(
        slack=lo - s.COVERAGE_BAR if lo is not None else None,
        passed=lo >= s.COVERAGE_BAR if lo is not None else None,
        ratio_gated=False,
    )
    return out


def _reading(cell, est, pairs, anchor):
    old, left, z = _side(cell, est, [p.before for p in pairs])
    new, right, w = _side(cell, est, [p.head for p in pairs])
    result = {
        "before": old,
        "head": new,
        "switches": {k: _switch(v, right[k]) for k, v in left.items()},
    }
    if anchor is None:
        return result
    a, mask, counts = _endpoints(cell.name, est, z)
    b, other, _ = _endpoints(cell.name, est, w)
    if not np.array_equal(mask, other) or not np.array_equal(left["lost"], right["lost"]):
        raise ValueError("unaligned sparse bootstrap keys")
    old.update(a)
    new.update(b)
    projected = _translate(anchor, a, b)
    cases = _sensitivity(anchor, left, right)
    conflict = not cases or any(x["passed"] != projected["passed"] for x in cases)
    return result | {
        "projected": projected,
        "adjacent": cases,
        "review_count_conflict": conflict,
        "inconclusive": projected["passed"] is None
        or not cases
        or any(x["passed"] is None for x in cases),
        "ratio_shift_ci": _paired_ratio(z, w, mask, counts),
        "nonlinear_uncertainty": "unresolved",
    }


def summarize(anchors, pairs):
    from .sparse import NAMES

    rows = {}
    for name in NAMES:
        cell = s.BY_NAME[name]
        group = [p for p in pairs if p.key.route == name]
        if not group or [p.key.replicate for p in group] != list(range(len(group))):
            raise ValueError("missing sparse key")
        for est in cell.estimands:
            key = f"{name}/{est}"
            rows[key] = _reading(cell, est, group, anchors.get(key))
    return {
        "rows": rows,
        "projected_fail": [k for k in anchors if rows[k]["projected"]["passed"] is False],
        "inconclusive": [k for k in anchors if rows[k]["inconclusive"]],
        "review_count_conflict": [k for k in anchors if rows[k]["review_count_conflict"]],
        "flagged": [k for k, r in rows.items() if r["before"]["flagged"] or r["head"]["flagged"]],
    }
