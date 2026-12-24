"""Read and translate the originally published primary decision endpoints."""

from __future__ import annotations

import math
from itertools import product

from tests.studies.evidence import comparison, failures

TRUTH = (
    "bias",
    "bias_ci_lower",
    "bias_ci_upper",
    "bias_margin",
    "standardized_bias",
    "coverage",
    "coverage_ci_lower",
    "coverage_ci_upper",
    "se_ratio",
    "se_ratio_ci_lower",
    "se_ratio_ci_upper",
    "se_ratio_resolution",
)
PAIRED = (
    "mean_difference",
    "paired_se",
    "paired_ci_lower",
    "paired_ci_upper",
    "mean_margin",
    "rmse_ratio",
    "rmse_ratio_upper",
    "coverage_difference",
    "coverage_difference_lower",
    "subject_coverage_shortfall",
)
CALIBRATION = (
    "se_ratio_difference",
    "subject_calibration_excess",
    "calibration_excess_upper",
    "calibration_excess_resolution",
)


def projected(anchor, before, head, names):
    """Translate numeric endpoints, leaving registered margins alone."""
    return anchor | {k: anchor[k] + (head[k] - before[k]) for k in names}


def require_all(values):
    """One known failure settles a conjunction even with unknown siblings."""
    states = set(values)
    if False in states:
        return False
    return None if None in states else True


def common(values):
    states = set(values)
    return states.pop() if len(states) == 1 else None


def options(value):
    return (False, True) if value is None else (value,)


def _leg(value, op, boundary):
    slack = (value - boundary) if op.startswith(">") else (boundary - value)
    return {
        "value": value,
        "op": op,
        "boundary": boundary,
        "slack": slack,
        "held": None if not math.isfinite(slack) else (slack > 0 if op == ">" else slack >= 0),
    }


def _interval(row, name, low, high):
    return {
        name + "_lower": _leg(row[name + "_lower"], ">=", low),
        name + "_upper": _leg(row[name + "_upper"], "<=", high),
    }


def truth(row, ceiling):
    margin = row["bias_margin"]
    legs = {
        **_interval(row, "bias_ci", -margin, margin),
        "coverage": _leg(row["coverage_ci_lower"], ">=", row["coverage_floor"]),
        **_interval(row, "se_ratio_ci", row["se_ratio_margin_lower"], row["se_ratio_margin_upper"]),
    }
    screen = _leg(row["coverage_ci_lower"], "<=", ceiling)
    return {
        "legs": legs,
        "overcoverage_screen": screen,
        "bias_equivalent": require_all(
            (legs["bias_ci_lower"]["held"], legs["bias_ci_upper"]["held"])
        ),
        "se_calibrated": require_all(
            (legs["se_ratio_ci_lower"]["held"], legs["se_ratio_ci_upper"]["held"])
        ),
        "coverage_valid": legs["coverage"]["held"],
        "over_covered": None if screen["held"] is None else not screen["held"],
        "passed": require_all(v["held"] for v in legs.values()),
    }


def routes(legs, subject_valid):
    """Possible original verdicts. Resolution affects the name of a failure only."""
    held = {k: v["held"] for k, v in legs.items()}
    similar = require_all((held["paired_ci_lower"], held["paired_ci_upper"]))
    calibrated = held.get("calibration_excess_upper", True)
    resolved = held.get("calibration_excess_resolution", True)
    shared = require_all((held["rmse ratio"], calibrated))
    states = (
        similar,
        shared,
        held["coverage difference"],
        held["coverage superiority"],
        subject_valid,
        resolved,
    )
    for sim, ok, coverage, positive, valid, res in product(*(options(state) for state in states)):
        if positive and not coverage:
            continue
        ni = ok and coverage
        superior = positive and valid and ok
        conclusion, passed = comparison.comparison_conclusion(
            similar=sim, not_inferior=ni, coverage_superior=superior, resolved=res
        )
        yield {
            "paired_similarity": sim,
            "calibration_resolved": res,
            "subject_not_inferior": ni,
            "coverage_superior": superior,
            "comparison_conclusion": conclusion,
            "passed": passed,
        }


def paired(row, subject_valid):
    margin = row["mean_margin"]
    legs = {
        **_interval(row, "paired_ci", -margin, margin),
        "rmse ratio": _leg(row["rmse_ratio_upper"], "<=", row["rmse_noninferiority_margin"]),
        "coverage difference": _leg(
            row["coverage_difference_lower"], ">=", row["coverage_noninferiority_margin"]
        ),
        "coverage superiority": _leg(row["coverage_difference_lower"], ">", 0),
    }
    if row["se_comparable"]:
        for name in ("calibration_excess_upper", "calibration_excess_resolution"):
            legs[name] = _leg(row[name], "<=", row["calibration_noninferiority_margin"])
    result = {
        "legs": legs,
        "subject_valid": subject_valid,
        "rmse_screen": _leg(row["rmse_ratio"], "<=", comparison.RMSE_SCREEN)["held"],
        "coverage_shortfall_screen": _leg(
            row["subject_coverage_shortfall"], "<=", comparison.COVERAGE_SHORTFALL_SCREEN
        )["held"],
    }
    if subject_valid is None or any(v["held"] is None for v in legs.values()):
        choices = list(routes(legs, subject_valid))
        return result | {key: common(c[key] for c in choices) for key in choices[0]}
    verdict = comparison.comparison_verdict(
        paired_ci_lower=row["paired_ci_lower"],
        paired_ci_upper=row["paired_ci_upper"],
        mean_margin=margin,
        rmse_ratio_upper=row["rmse_ratio_upper"],
        rmse_noninferiority_margin=row["rmse_noninferiority_margin"],
        coverage_difference_lower=row["coverage_difference_lower"],
        coverage_noninferiority_margin=row["coverage_noninferiority_margin"],
        se_comparable=row["se_comparable"],
        calibration_excess_upper=row["calibration_excess_upper"],
        calibration_excess_resolution=row["calibration_excess_resolution"],
        calibration_noninferiority_margin=row["calibration_noninferiority_margin"],
        subject_valid=subject_valid,
    )
    return result | {
        "paired_similarity": verdict.similar,
        "calibration_resolved": verdict.resolved,
        "subject_not_inferior": verdict.rmse and verdict.coverage and verdict.calibration,
        "coverage_superior": verdict.superior,
        "comparison_conclusion": verdict.conclusion,
        "passed": verdict.passed,
    }


def verify(row, reading, fields):
    if not all(math.isfinite(row[name]) for name in fields):
        raise ValueError("undefined registered primary endpoint")
    for name, value in reading.items():
        if name in row and value != row[name]:
            raise ValueError(f"primary anchor mismatch in {name}: {row[name]} vs {value}")


def failure_leg(study, implementation, scenario, lost=0):
    return _leg(lost, "<=", failures.allowed(study, implementation, scenario))


def read_anchors(study, scenarios, perf, equiv):
    """The seven reviewed records have no registered primary losses or partial arms."""
    result = {}
    for scenario in scenarios:
        if scenario in study.reported_scenarios or scenario in study.point_only_scenarios:
            raise ValueError("expected binding primary truth gates")
        for name in study.scenarios[scenario]:
            key = f"{scenario}/{name}"
            cell = result[key] = {}
            for impl in study.implementations:
                row = perf.loc[(impl, scenario, name)].to_dict()
                if row["replicates"] != study.replicates:
                    raise ValueError("unexpected historical primary loss")
                reading = truth(row, study.margins.over_coverage_ceiling)
                verify(row, reading, TRUTH)
                cell["truth" if impl == study.implementation else "reference"] = {
                    "row": row,
                    "decision": reading,
                    "loss": failure_leg(study, impl, scenario),
                }
            if study.reference:
                row = equiv.loc[(scenario, name)].to_dict()
                if (
                    row["paired_replicates"] != study.replicates
                    or row["dropped_replications"]
                    or row["subject"] != study.implementation
                    or row["reference"] != study.reference
                    or row["reference_valid"] != cell["reference"]["decision"]["passed"]
                    or row["se_comparable"] != study.se_comparable(scenario, name)
                ):
                    raise ValueError("incompatible registered paired cell")
                reading = paired(row, cell["truth"]["decision"]["passed"])
                verify(row, reading, PAIRED + (CALIBRATION if row["se_comparable"] else ()))
                cell["paired"] = {
                    "row": row,
                    "decision": reading,
                    "comparison": study.comparison_kind(scenario, name),
                }
    return result
