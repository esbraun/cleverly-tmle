"""X314 development diagnostics. The selected pilot and pool never size D or W."""

from __future__ import annotations

from collections import Counter, defaultdict

import numpy as np

from tests.studies.drtmle_sparse_support import EXTENSION_CELLS
from tests.studies.drtmle_sparse_support_metrics import (
    REGISTERED,
    TARGETS,
    Record,
    _rate,
    gates,
    summarize,
)
from tests.studies.drtmle_sparse_support_sizing import power


def _quantiles(values: list | np.ndarray) -> list[float]:
    return np.quantile(values, [0, 0.025, 0.5, 0.975, 1]).tolist()


def _conditional(target: str, rows: list[Record], maxima: dict[str, np.ndarray]) -> Record:
    """Original-scale errors. Score/SE is a magnitude comparison, not a stopping test."""
    reports = [row[target] for row in rows]
    errors = np.array([r["point"] - r["truth"] for r in reports])
    se = np.array([r["se"] for r in reports])
    return {
        "coverage": _rate(sum(r["lower"] <= r["truth"] <= r["upper"] for r in reports), len(rows)),
        "bias": float(errors.mean()),
        "sd": float(errors.std(ddof=1)) if len(rows) > 1 else None,
        "error_quantiles": _quantiles(errors),
        "se_quantiles": _quantiles(se),
        "width_quantiles": _quantiles([r["upper"] - r["lower"] for r in reports]),
        "score_over_se_quantiles": {k: _quantiles(v / se) for k, v in maxima.items()},
    }


def _exit_strata(rows: list[Record]) -> list[Record]:
    """Cross outer exits with returned convergence, retaining even singleton strata."""
    strata: dict[tuple[str, bool], list[Record]] = defaultdict(list)
    names = {"mean", "reduction"}
    if rows[0]["setting"] not in ("W", "SW"):
        names.add("mechanism")
    for row in rows:
        d = row["diagnostics"]
        if set(d["scores"]) != names:
            raise ValueError("missing or unexpected returned scores")
        strata[d["exit_reason"], d["converged"]].append(row)
    result = []
    for (reason, converged), subset in sorted(strata.items()):
        diagnostics = [row["diagnostics"] for row in subset]
        maxima = {}
        for name in sorted(names):
            scores = np.asarray([d["scores"][name] for d in diagnostics], dtype=float)
            if scores.shape != (len(subset), 2) or not np.isfinite(scores).all():
                raise ValueError("invalid returned scores")
            maxima[name] = np.abs(scores).max(axis=1)
        result.append(
            {
                "exit_reason": reason,
                "converged": converged,
                "draws": len(subset),
                "share": _rate(len(subset), len(rows)),
                "rounds_quantiles": _quantiles([d["rounds"] for d in diagnostics]),
                "warnings": dict(Counter(w for d in diagnostics for w in d["warnings"])),
                "warned": _rate(sum(bool(d["warnings"]) for d in diagnostics), len(subset)),
                "crossings": sum(len(d["crossings"]) for d in diagnostics),
                "fallbacks": sum(len(d["fallbacks"]) for d in diagnostics),
                "scores": {k: _quantiles(v) for k, v in maxima.items()},
                **{target: _conditional(target, subset, maxima) for target in TARGETS},
            }
        )
    return result


def _leg(group: Record, name: str) -> Record:
    if name == "coverage":
        value = group["coverage"]["fraction"]
        ci = group["coverage"]["ci"]
        reference = 0.95
    else:
        inference = group["inference"]
        value = inference.get(name)
        ci = inference.get("bootstrap", {}).get(name, {}).get("ci")
        reference = 1.0
    return {
        "value": value,
        "ci": ci,
        "direction": None if value is None else int(np.sign(value - reference)),
        "excludes_reference": None if ci is None else not ci[0] <= reference <= ci[1],
    }


def _diagnostic(old: Record, new: Record, plugin: float, checks: dict[str, bool]) -> Record:
    flags = []
    if not checks["yield"]:
        flags.append("inadequate_yield")
    if plugin < 0.90:
        flags.append("plugin_below_90")
    n = new["share"]["count"]
    if n < 3000:
        flags.append("fewer_than_3000")
    legs = {}
    for name in ("mean", "median", "coverage", "rms"):
        before, after = _leg(old, name), _leg(new, name)
        same = after["direction"] in (-1, 1) and before["direction"] == after["direction"]
        if after["ci"] is None:
            flags.append(f"{name}_unresolved")
        elif after["excludes_reference"]:
            flags.append(f"{name}_excludes_reference")
        legs[name] = {
            "original": before,
            "fresh": after,
            "same_direction": same,
            "fresh_exclusion_in_original_direction": same and after["excludes_reference"] is True,
        }
    return {
        "flags": flags,
        "legs": legs,
        "eligible": n,
        "plugin_lower": plugin,
        "descriptive_checks": checks,
    }


def extension_report(
    prior_rows: dict[str, list[Record]],
    prior_summary: Record,
    fresh_rows: dict[str, list[Record]],
    boot: dict[str, int],
) -> Record:
    """Combine manifest-verified evidence once. Preserve the frozen readings verbatim."""
    original = prior_summary["summaries"]
    if prior_rows.keys() != REGISTERED.keys() or original.keys() != REGISTERED.keys():
        raise ValueError("incomplete original settings")
    if fresh_rows.keys() != set(EXTENSION_CELLS) or boot.keys() != {"D", "W", "pool_D", "pool_W"}:
        raise ValueError("unexpected extension settings or streams")
    seeds = [*boot.values(), *(report["bootstrap_seed"] for report in original.values())]
    if len(set(seeds)) != len(seeds) or not all(seeds):
        raise ValueError("invalid bootstrap streams")
    combined = {k: prior_rows[k] + fresh_rows[k] for k in EXTENSION_CELLS}
    fresh = {
        k: summarize(k, rows, phase="extension", bootstrap_seed=boot[k])
        for k, rows in fresh_rows.items()
    }
    pooled = {
        k: summarize(k, rows, phase="pooled", bootstrap_seed=boot[f"pool_{k}"])
        for k, rows in combined.items()
    }
    projection = power({**original, **fresh}, extension=True)
    diagnostics = {}
    for law in EXTENSION_CELLS:
        for target in TARGETS:
            report = fresh[law][target]
            checks = gates(law, target, report)
            for group in ("all", "final_unlabelled"):
                key = f"{law}/{target}/{group}"
                diagnostics[key] = _diagnostic(
                    original[law][target]["groups"][group],
                    report["groups"][group],
                    projection["plugin"]["cells"][key]["pass_lower"],
                    checks,
                )
    return {
        "original": original,
        "fresh": fresh,
        "pooled": pooled,
        "power": projection,
        "diagnostics": diagnostics,
        "exit_strata": {
            block: {k: _exit_strata(rows) for k, rows in cells.items()}
            for block, cells in (
                ("original", prior_rows),
                ("fresh", fresh_rows),
                ("pooled", combined),
            )
        },
    }
