"""Registered ordinary and option property readers for the X315 impact ledger."""

import hashlib
import io
import itertools
import json
import math
import operator
from dataclasses import asdict

import numpy as np
import pandas as pd

from tests.studies.evidence import properties as prop
from tests.studies.evidence import property_failures as pf
from tests.studies.evidence import property_verdicts as pv
from tests.studies.evidence.seeds import stream_seed

K = "interval_calibration"
D = "double_robustness"
LADDER = "root_n_and_efficiency"
RATE = "root_n_rate"
INDEX = ["property", "cell"]
_COMPARE = {">": operator.gt, "<": operator.lt, ">=": operator.ge, "<=": operator.le}
VALUES = (
    "targeting_displacement",
    "necessity_displacement",
    "alternative_bias_margin",
    "alternative_bias_ci_lower",
    "alternative_bias_ci_upper",
    "bias",
    "bias_ci_lower",
    "bias_ci_upper",
    "bias_margin",
    "se_ratio",
    "se_ratio_ci_lower",
    "se_ratio_ci_upper",
    "efficiency_empirical_ratio",
    "efficiency_empirical_ci_lower",
    "efficiency_empirical_ci_upper",
    "efficiency_reported_ratio",
    "efficiency_reported_ci_lower",
    "efficiency_reported_ci_upper",
    "coverage",
    "coverage_ci_lower",
    "coverage_ci_upper",
    "rejection_rate",
    "rejection_ci_lower",
    "rejection_ci_upper",
    "slope",
    "slope_ci_lower",
    "slope_ci_upper",
)


def _values(row):
    return {
        key: float(row[key]) for key in VALUES if pd.notna(row.get(key)) and math.isfinite(row[key])
    }


def _bootstrap_limit(family, field):
    """Identical resampled estimates can make a ratio or log spread undefined."""
    return (family == K and field.startswith("se_ratio_ci_")) or (
        family == RATE and field.startswith("slope_ci_")
    )


def _boundaries(module, row, *, partial=False):
    """Expose both ends even when a registered clause stores only its minimum slack."""
    margins = module.STUDY.margins
    family, role = row["property"], row["role"]
    tests = []

    def add(name, op, bound, either=None):
        value = float(row[name])
        if not math.isfinite(value) or not math.isfinite(bound):
            if partial and math.isfinite(bound) and _bootstrap_limit(family, name):
                tests.append(
                    {
                        "endpoint": name,
                        "op": op,
                        "boundary": float(bound),
                        "value": None,
                        "slack": None,
                        "passed": None,
                        "or_group": either,
                    }
                )
                return
            raise ValueError(f"undefined property endpoint {name}")
        tests.append(
            {
                "endpoint": name,
                "op": op,
                "boundary": float(bound),
                "value": value,
                "slack": float(value - bound if op.startswith(">") else bound - value),
                "passed": bool(_COMPARE[op](value, bound)),
                "or_group": either,
            }
        )

    def band(name, bounds):
        add(name + "_ci_lower", ">=", bounds[0])
        add(name + "_ci_upper", "<=", bounds[1])

    if role == pv.DIAGNOSTIC_ROLE:
        return []
    if (
        family
        in (
            D,
            "instrument_slow_outcome",
            "weight_necessity",
            "targeting_necessity",
            "learner_weight_necessity",
        )
        or (family == LADDER and role == "positive")
        or (family == K and hasattr(module, "SHARE_FLOOR"))
    ):
        margin = row["bias_margin"]
        if role == "positive":
            band("bias", (-margin, margin))
        else:
            add("bias_ci_lower", ">", margin, "discrimination")
            add("bias_ci_upper", "<", -margin, "discrimination")
    for name in ("TARGETING_NECESSITY", "WEIGHT_NECESSITY", "LEARNER_WEIGHT_NECESSITY"):
        spec = getattr(module, name, None)
        if spec and spec.family == family:
            add(spec.column, ">=", spec.threshold)
            tests[-1]["target"] = "property_passed"
            if role == "control" and spec.alternative_truths is not None:
                band(
                    "alternative_bias", (-row.alternative_bias_margin, row.alternative_bias_margin)
                )
    if family == D or (family == LADDER and role == "positive"):
        low, high = pv.UNION_MODEL_SE_BAND if family == D else margins.se_ratio_sanity
        add("se_ratio", ">=", low)
        add("se_ratio", "<=", high)
    if family == K:
        efficiency = getattr(module, "EFFICIENCY_RATIO_BAND", None)
        kind = pv._calibration_kind(row)
        if kind == "positive":
            band("se_ratio", margins.calibration_se_ratio)
            band("coverage", margins.calibration_coverage)
            if efficiency is not None:
                band("efficiency_empirical", efficiency)
                band("efficiency_reported", efficiency)
        elif kind == "noise_control" and efficiency is not None:
            add("efficiency_empirical_ci_lower", ">", efficiency[1])
        elif kind == "noise_control" or pv.SE_CONTROL_SIDES[kind] == "below":
            add("se_ratio_ci_upper", "<", margins.calibration_se_ratio[0])
        else:
            add("se_ratio_ci_lower", ">", margins.calibration_se_ratio[1])
    if family == RATE:
        band(
            "slope",
            (pv.ROOT_N_SLOPE - pv.ROOT_N_SLOPE_MARGIN, pv.ROOT_N_SLOPE + pv.ROOT_N_SLOPE_MARGIN),
        )
        add("slope_ci_upper", "<", pv.EXCLUDED_SLOPE, "exclusion")
        add("slope_ci_lower", ">", pv.EXCLUDED_SLOPE, "exclusion")
    if family in (LADDER, "type_i_error"):
        if role == "control":
            add("coverage_ci_upper", "<", 1 - margins.alpha, "resolution")
            add("coverage_ci_lower", ">=", margins.coverage_floor, "resolution")
        else:
            add("coverage_ci_lower", ">=", margins.coverage_floor)
    if family == "type_i_error":
        add("rejection_ci_upper", "<=", margins.alpha + margins.type_i_margin)
    if family == "fwer_calibration":
        alpha = module.cell_alpha(row["cell"])
        band("rejection", (alpha * (1 - module.study.DELTA), module.ceiling(row["cell"])))
    if family == "family_wise_error":
        ceiling = module.ceiling(row["cell"])
        if role == "positive":
            add("rejection_ci_upper", "<=", ceiling)
        else:
            add("rejection_ci_lower", ">", ceiling)
    if family == "power":
        if role == "control" and module.STUDY.slug == "variable-importance":
            add("rejection_ci_upper", "<", pv.MINIMUM_POWER)
        else:
            add("rejection_ci_lower", ">=", pv.MINIMUM_POWER)
    if family in ("inside_limit", "label_supported"):
        add("coverage_ci_lower", ">=", module.SHARE_FLOOR)
    if family == "residual_witness":
        add("coverage_ci_lower", ">=", module.study.WITNESS_SHARE)
    if family == "residual_necessity":
        if role == "positive":
            add("coverage_ci_lower", ">=", module.study.NECESSITY_FLOOR)
        else:
            add("coverage_ci_upper", "<", module.study.NECESSITY_CEILING)
    if not tests:
        raise ValueError(f"unmapped property family {family}")
    return tests


def _read(module, summary, *, partial=False):
    """Use the original registered clause trees and family grouping."""
    ctx = pf.module_context(module.STUDY, pd.DataFrame(), summary, {}, module)
    result = {}
    for family in summary.property.unique():
        rule = pf.rule_for(family, module)
        if rule is None:
            continue
        judged = pf._judged(rule, family, summary, ctx)
        for _, cell, own, joint in pf._combined(rule, family, judged, summary, ctx):
            result[family, cell] = {
                "passed": bool(own),
                "property_passed": bool(joint),
                "clauses": {
                    c.name: {"slack": float(v.slack), "passed": bool(v.passed)}
                    for c, v in judged[cell]
                },
            }
    for _, row in summary.iterrows():
        if row.role == pv.DIAGNOSTIC_ROLE:
            continue
        key = row.property, row.cell
        boundaries = _boundaries(module, row, partial=partial)
        tests = [t for t in boundaries if "target" not in t]
        groups = {t["or_group"] for t in tests if t["or_group"]}
        # An undefined slope limit can leave one arm of the exclusion
        # unresolved. A false arm alone never disproves the disjunction.
        checks = [t["passed"] for t in tests if not t["or_group"]]
        for group in groups:
            arms = [t["passed"] for t in tests if t["or_group"] == group]
            checks.append(True if True in arms else None if None in arms else False)
        passed = _conjoin(checks)
        if any(t["passed"] is None for t in tests):
            decision = result[key]
            decision["passed"] = decision["property_passed"] = passed
            for clause, value in decision["clauses"].items():
                if row.property == RATE or "se ratio" in clause:
                    value.update(slack=None, passed=None)
            decision["boundaries"] = boundaries
            continue
        if key not in result or result[key]["passed"] != passed:
            raise ValueError(f"unmatched registered clauses for {key}")
        result[key]["boundaries"] = boundaries
    return result


def _exact(k, n, level):
    return {
        "hits": int(k),
        "trials": int(n),
        "interval": asdict(prop.clopper_pearson(int(k), int(n), confidence_level=level))
        if n
        else None,
    }


def _adjacent(totals, changes, n, requested):
    """Round one joint category table, preserving its registered total."""
    choices = []
    for count, delta in zip(totals, changes, strict=True):
        low, remainder = divmod(int(delta) * requested, n)
        choices.append(range(count + low, count + low + 1 + bool(remainder)))
    return [
        case for case in itertools.product(*choices) if min(case) >= 0 and sum(case) == requested
    ]


def _switches(left, right, anchor, bound, level):
    requested = int(anchor.replicates)
    n = len(left)
    out = {}
    lost = int(right.failure.sum() - left.failure.sum())
    allowance = pf.allowed(bound, requested)
    out["loss"] = {
        "gain": _exact((~left.failure & right.failure).sum(), n, level),
        "drop": _exact((left.failure & ~right.failure).sum(), n, level),
        "adjacent": [
            {
                "lost": k,
                "slack": allowance - k,
                "passed": k <= allowance,
                **_exact(k, requested, level),
            }
            for k, _ in _adjacent([0, requested], [lost, -lost], n, requested)
        ],
    }
    for column, endpoint in (("covered", "coverage"), ("rejected", "rejection_rate")):
        a, b = (np.where(x.failure, -1, x[column]).astype(int) for x in (left, right))
        hits = round(float(anchor[endpoint]) * requested)
        changes = [int((b == i).sum() - (a == i).sum()) for i in (-1, 0, 1)]
        cases = _adjacent([0, requested - hits, hits], changes, n, requested)
        out[column] = {
            "transitions": {
                f"{i}->{j}": _exact(((a == i) & (b == j)).sum(), n, level)
                for i in (-1, 0, 1)
                for j in (-1, 0, 1)
            },
            "lost_code": -1,
            "overlap": int(((a >= 0) & (b >= 0)).sum()),
            "adjacent": [
                {
                    "lost": lost,
                    "allowed": pf.allowed(bound, requested),
                    "within_bound": lost <= pf.allowed(bound, requested),
                    "shown": _exact(hit, hit + miss, level),
                    "filled_low": _exact(hit, requested, level),
                    "filled_high": _exact(hit + lost, requested, level),
                }
                for lost, miss, hit in cases
            ],
        }
    return out


def _count_conflicts(decision, switches):
    """Flag endpoint disagreements without substituting a count-based verdict.

    Compare each registered inequality separately, including each arm of an OR.
    Both extreme fills suffice for each monotone exact endpoint. A conflict on
    one inequality need not change the combined decision.
    """
    conflicts = {}
    for leg in decision["boundaries"]:
        endpoint = leg["endpoint"]
        statistic, _, side = endpoint.partition("_ci_")
        if statistic not in ("coverage", "rejection") or side not in ("lower", "upper"):
            continue
        column = "covered" if statistic == "coverage" else "rejected"
        cases = switches[column]["adjacent"]
        if not cases:
            conflicts[endpoint] = ["no feasible adjacent counts"]
            continue
        limit = "low" if side == "lower" else "high"
        for i, case in enumerate(cases):
            for view in ("shown", "filled_low", "filled_high"):
                interval = case[view]["interval"]
                if interval is None or (
                    _COMPARE[leg["op"]](interval[limit], leg["boundary"]) != leg["passed"]
                ):
                    conflicts.setdefault(endpoint, []).append(f"{i}/{view}")
    return conflicts


class PropertyReader:
    """Read a declared subset, carrying fixed members of the original joint rules.

    Pass both sides as canonical property frames, one row per attempted key.
    Stamp a lost attempt with property, cell, replicate and failure=True.
    """

    def __init__(self, module, cells):
        self.module = module
        self.record = module.STUDY
        self.margins = module.STUDY.margins
        self.cells = set(cells)
        if not self.cells:
            raise ValueError("empty property selection")
        families = {f for f, _ in self.cells}
        if LADDER in families:
            families.add(RATE)
        raw = self.record.artifact("properties.csv").read_bytes()
        self.table_hash = hashlib.sha256(raw).hexdigest()
        frame = pd.read_csv(io.BytesIO(raw), float_precision="round_trip")
        families.update(
            set(frame.property)
            & {"weight_necessity", "targeting_necessity", "learner_weight_necessity"}
        )
        self.frame = frame.loc[frame.property.isin(families)].reset_index(drop=True)
        self.rows = self.frame.set_index(INDEX, verify_integrity=True)
        if not self.cells.issubset(self.rows.index) or self.frame.failed_replicates.any():
            raise ValueError("unregistered cell or unexpected historical property losses")
        self.active = self.cells | {k for k in self.rows.index if k[0] == RATE}
        if any(k[0] == LADDER and k not in self.cells for k in self.rows.index):
            raise ValueError("incomplete registered ladder")
        self.bound = module.FAILURE_BOUND

    def anchors(self):
        raw = self.record.artifact("manifest.json").read_bytes()
        manifest = json.loads(raw)
        if self.table_hash != manifest["sha256"]["properties.csv"]:
            raise ValueError("registered properties.csv hash mismatch")
        config = manifest["configuration"]
        m = self.margins
        checks = {
            "bootstrap_replicates": m.bootstrap_replicates,
            "confidence_level": m.confidence_level,
            "alpha": m.alpha,
            "standardized_bias_margin": m.standardized_bias,
            "coverage_floor": m.coverage_floor,
            "se_ratio_sanity_band": list(m.se_ratio_sanity),
            "calibration_se_ratio_band": list(m.calibration_se_ratio),
            "calibration_coverage_band": list(m.calibration_coverage),
            "type_i_margin": m.type_i_margin,
        }
        if (
            config["seed"] != self.record.seed
            or config.get("resampling_seed") != self.record.resampling_seed
            or config["property_failure_bound"] != self.bound
            or any(config["margins"][key] != value for key, value in checks.items())
        ):
            raise ValueError("registered property configuration changed")
        result = {}
        decisions = _read(self.module, self.frame)
        for key, row in self.rows.iterrows():
            decision = decisions.get(key)
            if decision and any(decision[k] != row[k] for k in ("passed", "property_passed")):
                raise ValueError(f"registered property verdict changed for {key}")
            result["/".join(key)] = {
                "decision": decision,
                "values": _values(row),
                "role": row.role,
                "requested": int(row.replicates),
                "allowed": pf.allowed(self.bound, int(row.replicates)) if key[0] != RATE else None,
                "n": int(row.n),
                "moving": key in self.active,
                "truth": float(row.truth) if pd.notna(row.truth) else None,
                "seed": stream_seed(self.record, *key) if key[0] in (RATE, K) else None,
            }
        return {
            "manifest_sha256": hashlib.sha256(raw).hexdigest(),
            "margins": checks,
            "seed": self.record.seed,
            "failure_bound": self.bound,
            "cells": result,
        }

    def _groups(self, frame):
        frame = frame.copy()
        frame["failure"] = frame.failure.eq(True) if "failure" in frame else False
        groups = {}
        for key, group in frame.groupby(INDEX, sort=True):
            if key not in self.cells:
                raise ValueError(f"unregistered property attempt {key}")
            anchor = self.rows.loc[key]
            group = group.sort_values("replicate").reset_index(drop=True)
            if list(group.replicate) != list(range(len(group))) or len(group) > anchor.replicates:
                raise ValueError(f"not a registered prefix for {key}")
            shown = group.loc[~group.failure]
            if len(shown):
                if not (shown.n.eq(anchor.n) & shown.role.eq(anchor.role)).all():
                    raise ValueError(f"changed property protocol for {key}")
                if not shown[["covered", "rejected"]].isin([0, 1]).all().all():
                    raise ValueError("missing or invalid property indicator")
            else:
                group[["covered", "rejected"]] = 0
            groups[key] = group
        if set(groups) != self.cells:
            raise ValueError("incomplete property round")
        return groups

    def _side(self, groups, active):
        if not groups:
            return {}
        records, frames = [], []
        for key, group in groups.items():
            for i in group.loc[group.failure, "replicate"]:
                records.append(
                    {
                        "group_id": f"{'/'.join(key)}/{i}",
                        "scenarios": "/".join(key),
                        "replicates": str(i),
                    }
                )
            frames.append(
                group.loc[~group.failure].assign(
                    requested_replicates=len(group), failed_replicates=0
                )
            )
        lost = pd.DataFrame(records) if records else None
        frame = pf.stamp(pd.concat(frames, ignore_index=True), lost)
        # Use only the moving rows. For example, applying a module's top-level
        # reader to a subset would also fit its unrelated diagnostic ladders.
        bounds = (
            {self.module.TARGET: self.module.EFFICIENCY_SD}
            if hasattr(self.module, "EFFICIENCY_RATIO_BAND")
            else None
        )
        summary, rates = pv.apply_shared_verdicts(
            frame,
            self.record,
            rate_labels=("",) if any(k[0] == RATE for k in active) else (),
            efficiency_bounds=bounds,
        )
        summary = pv.finish(summary, rates)
        decisions = _read(self.module, summary, partial=True)
        for i, row in summary.iterrows():
            decision = decisions.get((row.property, row.cell))
            for field in ("passed", "property_passed"):
                summary.at[i, field] = decision[field] is not False if decision else True
        accounting = pf.property_accounting(
            frame, lost, summary, record=self.record, module=self.module
        )
        corrected = pf.correct_properties(summary, accounting, module=self.module)
        result = {}
        for _, row in corrected.iterrows():
            key = row.property, row.cell
            entries = accounting.loc[accounting.property.eq(key[0]) & accounting.cell.eq(key[1])]
            result[key] = {
                "values": _values(row),
                "shown": int(row.replicates),
                "lost": int(row.failed_replicates),
                "complete": decisions.get(key),
                "passed": decisions[key]["passed"]
                if key in decisions and decisions[key]["passed"] is None
                else bool(row.passed),
                "property_passed": decisions[key]["property_passed"]
                if key in decisions and decisions[key]["property_passed"] is None
                else bool(row.property_passed),
                "accounting": entries.replace([np.inf, -np.inf], np.nan)
                .astype(object)
                .where(lambda df: df.notna(), None)
                .to_dict("records"),
            }
        if set(result) != active:
            raise ValueError("incomplete property summary")
        return result

    def _smooth(self, left, right, active):
        """Matched whole-key draws only. A changed survivor set has no such shift."""
        m = self.margins
        varies = self.record.truth_varies_by_replicate

        def interval(draws):
            limits = asdict(prop.percentile_interval(draws, confidence_level=m.confidence_level))
            return limits if all(map(math.isfinite, limits.values())) else None

        result = {}
        for key in sorted(active):
            if key[0] not in (K, D, LADDER):
                continue
            name = "/".join(key)
            if not left[key].failure.equals(right[key].failure):
                result[name] = None
                continue
            groups = [g[key].loc[~g[key].failure] for g in (left, right)]
            a, b = prop.ratio_draws_each(
                groups,
                replicates=m.bootstrap_replicates,
                seed=stream_seed(self.record, *key),
                bound=getattr(self.module, "EFFICIENCY_SD", None)
                if key[0] == K and hasattr(self.module, "EFFICIENCY_RATIO_BAND")
                else None,
                truth_varies=varies,
            )
            with np.errstate(invalid="ignore"):
                result[name] = {k: interval(b[k] - a[k]) for k in a}
        ladder = sorted(
            (key for key in self.cells if key[0] == LADDER), key=lambda k: self.rows.loc[k, "n"]
        )
        for key in sorted(active - self.cells):
            name = "/".join(key)
            if any(result["/".join(k)] is None for k in ladder):
                result[name] = None
                continue
            sizes = np.array([self.rows.loc[k, "n"] for k in ladder], dtype=float)
            statistic = "spread" if key[1] == "empirical_sd" else "reported"
            draws = []
            for side in (left, right):
                groups = [side[k].loc[~side[k].failure] for k in ladder]
                values, truths = prop.rate_samples(groups, statistic, varies)
                children = np.random.SeedSequence(stream_seed(self.record, *key)).spawn(len(groups))
                logs = np.column_stack(
                    [
                        prop.rate_draws(x, t, statistic, replicates=m.bootstrap_replicates, seed=s)
                        for x, t, s in zip(values, truths, children, strict=True)
                    ]
                )
                draws.append(prop.log_slope(sizes, logs))
            result[name] = {"slope": interval(draws[1] - draws[0])}
        return result

    def summarize(self, before, head):
        anchors = self.anchors()["cells"]
        out = {"nonlinear_uncertainty": "unresolved", "status": "inconclusive"}
        if before.empty and head.empty:
            return {**out, "reason": "no complete round"}
        left, right = self._groups(before), self._groups(head)
        switches = {}
        missing = {}
        for key in sorted(self.cells):
            a, b = left[key], right[key]
            if len(a) != len(b):
                raise ValueError("missing partner")
            overlap = ~(a.failure | b.failure)
            if overlap.any() and not np.array_equal(
                a.loc[overlap, "truth"], b.loc[overlap, "truth"]
            ):
                raise ValueError("unpaired property truths")
            if int(overlap.sum()) < 2:
                missing[key] = "insufficient paired survivors"
            switches["/".join(key)] = _switches(
                a, b, self.rows.loc[key], self.bound, self.margins.confidence_level
            )
        out["switches"] = switches
        if any(key[0] == LADDER for key in missing):
            missing.update({key: "incomplete ladder" for key in self.active if key[0] == RATE})
        active = self.active - missing.keys()
        with np.errstate(divide="ignore", invalid="ignore"):
            first, second = (
                self._side({k: g for k, g in side.items() if k in active}, active)
                for side in (left, right)
            )
        projected = self.rows.drop(index=list(missing))
        for key in sorted(active):
            a, b = first[key]["values"], second[key]["values"]
            fields = _values(self.rows.loc[key])
            for field in fields:
                if field not in a or field not in b:
                    if _bootstrap_limit(key[0], field):
                        projected.loc[key, field] = np.nan
                        continue
                    raise ValueError(f"undefined paired endpoint {key}/{field}")
                projected.loc[key, field] += b[field] - a[field]
        decisions = _read(self.module, projected.reset_index(), partial=True)
        with np.errstate(divide="ignore", invalid="ignore"):
            out["smooth_shift_intervals"] = self._smooth(left, right, active)
        results = {}
        for key in sorted(self.active):
            name = "/".join(key)
            if key in missing:
                results[name] = {"decision": None, "projected": {}, "reason": missing[key]}
                continue
            decision = decisions.get(key)
            item = {
                "before": first[key],
                "head": second[key],
                "projected": _values(projected.loc[key]),
                "decision": decision,
            }
            if decision:
                # The accounting reader returns the minimum signed slack over
                # candidate fills, separately from the complete-case endpoint.
                worst = {}
                for clause, registered in anchors[name]["decision"]["clauses"].items():
                    shifts = []
                    for side in (first, second):
                        row = side[key]
                        shifts.append(
                            next(
                                (
                                    leg["worst_case"]
                                    for leg in row["accounting"]
                                    if leg["leg"] == clause
                                ),
                                row["complete"]["clauses"][clause]["slack"],
                            )
                        )
                    if None in shifts or decision["clauses"][clause]["slack"] is None:
                        worst[clause] = None
                    elif first[key]["accounting"] or second[key]["accounting"]:
                        worst[clause] = registered["slack"] + (shifts[1] - shifts[0])
                    else:
                        worst[clause] = decision["clauses"][clause]["slack"]
                item["worst_slack"] = worst
            results[name] = item
        out["cells"] = results
        self._corrections(out, anchors)
        out["review_count_conflicts"] = {}
        for name, item in results.items():
            if name in switches and item["decision"] is not None:
                conflicts = _count_conflicts(item["decision"], switches[name])
                if conflicts:
                    out["review_count_conflicts"][name] = conflicts
        return out

    def _corrections(self, out, anchors):
        """Propagate loss limits and worst fills through each original joint rule.

        Use both feasible adjacent outcomes. A zero projected slack at an
        ambiguous strict boundary needs review, as does an impossible count.
        """
        results = out["cells"]
        flags = {}
        for key in sorted(self.active):
            name = "/".join(key)
            item = results[name]
            if anchors[name]["decision"] is None:
                continue
            # The attempted-key loss bound is independent of overlap. Even
            # with no estimable shift, a failed bound still defeats the gate.
            sources = [k for k in self.cells if k[0] == LADDER] if key[0] == RATE else [key]
            loss_checks = []
            for source in sources:
                cases = out["switches"]["/".join(source)]["loss"]["adjacent"]
                possible = {x["passed"] for x in cases}
                loss_checks.append(next(iter(possible)) if len(possible) == 1 else None)
            item["loss_bound_passed"] = _conjoin(loss_checks)
            checks = [
                item["loss_bound_passed"],
                item["decision"]["passed"] if item["decision"] else None,
            ]
            if item["decision"] and (item["before"]["accounting"] or item["head"]["accounting"]):
                for slack in item["worst_slack"].values():
                    checks.append(slack > 0 if slack else None)
            flags[name] = _conjoin(checks)
        failed, unresolved = [], []
        for key in sorted(self.active):
            name = "/".join(key)
            item = results[name]
            if name not in flags:
                continue
            rule = pf.rule_for(key[0], self.module)
            members = pf.group_members(self.frame, pf.module_groups(self.module), *key, rule.group)
            joint = _conjoin(
                [
                    item["decision"]["property_passed"] if item["decision"] else None,
                    *[flags[f"{key[0]}/{cell}"] for cell in members if f"{key[0]}/{cell}" in flags],
                ]
            )
            if item["decision"] and joint is None:
                item["decision"]["property_passed"] = None
            item["corrected_projection"] = {"passed": flags[name], "property_passed": joint}
            for field, value in item["corrected_projection"].items():
                if value is None:
                    unresolved.append(f"{name}/{field}")
                elif not value and anchors[name]["decision"][field]:
                    failed.append(f"{name}/{field}")
        out["projected_failures"] = failed
        out["unresolved"] = unresolved
        out["status"] = (
            "projected failure" if failed else "inconclusive" if unresolved else "projected"
        )


def _conjoin(checks):
    return False if False in checks else None if None in checks else True
