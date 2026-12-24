"""Pre-compaction checks of every nuisance, guard and interval on a stored draw."""

import math

from cleverly._inference_status import supplies_inference
from tests.diagnostics.x315_block_noise.records import finite, parity, require

from .run import compact


def observe(report, name, value, key):
    """Retain first keyed witness at either extreme, including fold or level."""
    require(finite(value), name)
    table = report.setdefault("ranges", {}).setdefault(name, {"n": 0})
    for label, better in (("min", float.__lt__), ("max", float.__gt__)):
        if not table["n"] or better(float(value), float(table[label])):
            table[label] = value
            table[label + "_key"] = key
    table["n"] += 1


def count(report, name, n=1):
    counts = report.setdefault("counts", {})
    counts[name] = counts.get(name, 0) + n


def flag(report, name, key, condition):
    if condition:
        report.setdefault("review", {}).setdefault(name, []).append(key)


def size(row, report, key, n, train):
    for field in ("n", "groups", "events"):
        value = row[field]
        require(type(value) is int and 0 <= value <= n, field)
        observe(report, field, value, key)
        count(report, field, value)
    require(
        row["events"] <= row["n"]
        and (0 < row["groups"] <= row["n"] if row["n"] else row["groups"] == 0),
        "cell size",
    )
    count(report, "empty", int(not row["n"]))
    flag(report, "empty_training_category", key, train and row["events"] in (0, row["n"]))
    if row["n"]:
        require(
            0 < row["weight_min"] <= row["weight_max"] and 0 < row["weight_ess"] <= row["n"] + 1e-9,
            "weights",
        )
        for field in ("weight_min", "weight_max", "weight_ess"):
            observe(report, field, row[field], key)


def predictions(row, report, key, n):
    if not n:
        require("g_min" not in row, "empty region")
        return
    for name in ("g", "q"):
        lo, hi = row[name + "_min"], row[name + "_max"]
        require(0 <= lo <= hi <= 1, "prediction")
        flag(report, name + "_boundary", key, lo == 0 or hi == 1)
        observe(report, name + "_min", lo, key)
        observe(report, name + "_max", hi, key)
    for field in ("g_rmse", "q_rmse", "bounded_rmse", "conditional_rmse"):
        require(row[field] >= 0, field)
        observe(report, field, row[field], key)
    for field in ("truncated_rows", "conditional_truncated_rows"):
        require(type(row[field]) is int and 0 <= row[field] <= n, field)
        count(report, field, row[field])
        observe(report, field, row[field], key)


def group_bounds(law, row, role, arms):
    """A group can span arms but belongs to exactly one region."""
    cells = row["cells"]
    if law == 22:
        for cell in [row, *cells.values()]:
            require(cell["groups"] == cell["n"], "one group per row")
        return

    groups = {14: 200, 17: 100, 21: 100}.get(law, 400)
    require(row["n"] <= 20 * row["groups"] <= 20 * groups, "sample group capacity")
    whole = role == "full" or law >= 15
    if whole:
        require(row["n"] == 20 * row["groups"], "whole groups")
    for cell in cells.values():
        require(
            cell["n"] <= 20 * cell["groups"] and cell["groups"] <= row["groups"],
            "cell group capacity",
        )

    # Each region's distinct count is bounded by its largest arm, the
    # row capacity and the sum over arms. Row-wise folds can split groups.
    lower = upper = 0
    for region, limit in (("low", groups * 7 // 10), ("high", groups * 3 // 10)):
        parts = [cells[f"{region}:{j}"] for j in arms]
        total = sum(c["n"] for c in parts)
        lo = max((total + 19) // 20, max(c["groups"] for c in parts))
        hi = min(limit, sum(c["groups"] for c in parts))
        if whole:
            hi = min(hi, total // 20)
        require(lo <= hi, "region group capacity")
        lower += lo
        upper += hi
    require(lower <= row["groups"] <= upper, "sample region groups")


def population(law, row, report, key, n, role):
    arms = range(3 if law in (17, 21) else 2)
    regions = ("all",) if law == 22 else ("all", "low", "high")
    cells = row["cells"]
    require(set(cells) == {f"{r}:{j}" for r in regions for j in arms}, "regions")
    require(row["n"] == n, "fold size")
    size(row, report, key, n, False)
    group_bounds(law, row, role, arms)
    predictions(row, report, key, n)
    for field in ("n", "events", "groups"):
        if field != "groups":
            require(sum(cells[f"all:{j}"][field] for j in arms) == row[field], field)
        if law != 22:
            for j in arms:
                require(
                    cells[f"all:{j}"][field]
                    == cells[f"low:{j}"][field] + cells[f"high:{j}"][field],
                    "region partition",
                )
    for region in regions:
        total = sum(cells[f"{region}:{j}"]["n"] for j in arms)
        if role == "full" and region == "high":
            require(total * 10 == 3 * n, "high region")
        for arm in arms:
            name = f"{region}:{arm}"
            cell = cells[name]
            out = report.setdefault(name, {})
            size(cell, out, key, total, role == "training")
            predictions(cell, out, key, total)
            predictions(cell["carrier_errors"], out.setdefault("carrier", {}), key, cell["n"])
    empty = sum(c["n"] == 0 for c in cells.values())
    if role != "full":
        require(empty == row["empty_cells"], "empty inventory")
    return empty


def nuisance(law, version, fit, report, key):
    nu = fit["nuisance"]
    groups = {17: ["att"], 22: ["atc", "att"]}.get(law, ["mean"])
    require(sorted(nu["targeting"]) == groups, "target groups")
    if version != "uncal":
        require(
            fit["calibrated_groups"] == ([] if version == "M1" else groups), "calibrated groups"
        )
    for group in groups:
        require(nu["targeting"][group] is True, "targeting convergence")
        count(report, "converged/" + group)
    n = {14: 4000, 17: 2000, 21: 2000, 22: 1120}.get(law, 8000)
    k = 10 if law <= 15 else 1
    require(
        len(nu["folds"]) == k and nu["arm_design_columns"] == 1 + int(law in (17, 21)),
        "fold inventory",
    )
    empty = population(law, nu, report.setdefault("full", {}), key, n, "full")
    for i, fold in enumerate(nu["folds"]):
        where = f"{key}/fold-{i + 1}"
        for role, features in (
            ("g", {13: 37, 22: 2}.get(law, 7)),
            ("q", {12: 8, 17: 45, 21: 45, 22: 3}.get(law, 36)),
        ):
            model = fold[role]
            require(model["errors"] == [] and model["features"] == features, "learner diagnostics")
            count(report, role + "_warnings", len(model["errors"]))
            (iterations,) = model["iterations"]
            require(type(iterations) is int and iterations >= 0, "iterations")
            observe(report, role + "_iterations", iterations, where)
            flag(report, role + "_limit", where, iterations >= 2000)
        train, test = fold["training"], fold["validation"]
        for name, sample, length in (
            ("training", train, n if k == 1 else n - n // k),
            ("validation", test, n // k),
        ):
            empty += population(law, sample, report.setdefault(name, {}), where, length, name)
        if k == 1:
            parity(train, test, "single fold")
            # The complete record counts empty cells across all three populations.
            original = {field: nu[field] for field in test}
            original["empty_cells"] = sum(cell["n"] == 0 for cell in nu["cells"].values())
            parity(test, original, "full fold")
        else:
            for name, full in nu["cells"].items():
                for field in ("n", "events"):
                    require(
                        train["cells"][name][field] + test["cells"][name][field] == full[field],
                        "train/validation totals",
                    )
    require(empty == nu["empty_cells"], "empty cells")
    for name, full in nu["cells"].items():
        for field in ("n", "events"):
            require(
                sum(f["validation"]["cells"][name][field] for f in nu["folds"]) == full[field],
                "validation totals",
            )


def screen(row, report, key, law):
    total = math.fsum(row["mass"])
    carriers = math.fsum(row["carrier_mass"])
    require(total > 0 and carriers > 0, "screen totals")
    threshold = carriers / total / 8
    parity(threshold, row["threshold"], "one-eighth threshold")
    reason = "few_carriers" if row["positive"] < 160 else None
    for i, (m, c, p) in enumerate(
        zip(row["mass"], row["carrier_mass"], row["positive_per_level"], strict=True)
    ):
        require(
            0 <= c <= m and m > 0 and p >= 0 and int(p) == p and (p == 0) == (c == 0),
            "level masses",
        )
        if law != 22:
            require(c == p and int(m) == m, "unit mass")
        margin = c / m - threshold
        where = f"{key}/level-{i + 1}"
        observe(report, "margin", margin, where)
        observe(report, "absolute_margin", abs(margin), where)
        count(report, "levels")
        if not c and reason != "few_carriers":
            reason = "empty_level"
        elif margin < 0 and reason is None:
            reason = "rare_level"
    require(reason == row["reason"], "screen reason")
    count(report, str(reason))
    return reason


def guard16(fit, report, key):
    guard = fit["guard"]
    cells = fit["nuisance"]["cells"]
    lo, hi = cells["low:1"]["g_max"], cells["high:1"]["g_min"]
    gap = hi - lo
    order = "tie" if gap == 0 else "reversal" if gap < 0 else "ordered"
    for field, value in (("max_low", lo), ("min_high", hi), ("gap", gap)):
        observe(report, field, value, key)
    flag(report, "overlap", key, gap <= 0)
    for label in ("tie", "reversal", "ordered"):
        count(report, label, int(order == label))
    expected = None
    for name, row in sorted(guard["screens"].items()):
        require(
            sum(row["mass"]) == 8000 and row["positive"] == cells["all:" + name.split(":")[1]]["n"],
            "screen population",
        )
        reason = screen(row, report.setdefault(name, {}), key, 16)
        if reason and expected is None:
            expected = reason + ":" + name
    require(
        expected is not None
        and guard["reason"] == expected
        and fit["branch"] == "20"
        and not guard["undefined_rank"],
        "law 16 veto",
    )
    separated = guard["separated_low"]
    require(type(separated) is bool, "separation")
    count(report, "separated_low", int(separated))
    count(report, "vetoes")
    count(report, f"{order}/{separated}/{expected}/{fit['branch']}")


def target(version, row, report, key):
    require(row["two_part_mismatch"] is False and row["label_mismatch"] is False, "label mismatch")
    require(row["raw_inference"] is supplies_inference(row["raw_status"]), "raw status")
    count(report, "refusal/" + str(row["refusal"]))
    count(report, "raw_status/" + str(row["raw_status"]))
    count(report, "status/" + str(row["status"]))
    count(report, "infinite_df", 0)
    for field in (
        "shift",
        "uncalibrated_variance",
        "se",
        "raw_se",
        "correction",
        "df",
        "factor_count",
        "carrier_count",
        "label_count",
    ):
        value = row[field]
        if field == "df" and value == "inf":
            count(report, "infinite_df")
            continue
        if field in ("shift", "uncalibrated_variance") and version == "M1":
            require(value is None, "M1 bypass")
            continue
        if (field == "se" and not row["supplies_inference"]) or (
            field in ("raw_se", "correction") and not row["raw_inference"]
        ):
            require(value is None, "unavailable")
            continue
        require(finite(value) and value > 0, field)
        observe(report, field, value, key)
    if row["raw_inference"]:
        require(
            finite(row["raw_lower"])
            and finite(row["raw_upper"])
            and row["raw_lower"] < row["raw_upper"],
            "raw interval",
        )


def inspect(reports, law, key, draw):
    for version, fit in draw.items():
        report = reports.setdefault(str(law), {}).setdefault(version, {})
        count(report, "records")
        count(report, "errors", len(fit["errors"]))
        require(finite(fit["wall_seconds"]) and fit["wall_seconds"] >= 0, "wall time")
        nuisance(law, version, fit, report, key)
        if law == 16:
            guard16(fit, report.setdefault("ordering", {}), key)
        if law <= 15:
            expected = "calibration_off" if version == "M1" else "cross_fit"
            require(
                fit["branch"] == "20"
                and fit["guard"]["reason"] == expected
                and fit["eligible"] is False,
                "cross-fit route",
            )
        if version != "guarded":
            parity(fit["nuisance"], draw["guarded"]["nuisance"], "paired nuisance")
            if law > 15:
                parity(fit["guard"], draw["guarded"]["guard"], "guard copy")
        for name, row in fit["targets"].items():
            target(version, row, report.setdefault("targets", {}).setdefault(name, {}), key)
    return compact(draw)
