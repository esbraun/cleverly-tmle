"""Declaration of learned-regimen-fold-covariance, sized by the pilot of 2026-12-29.

Draw and partition streams are disjoint by mode, cell and replicate. The ordinary
coverage gate includes pair fallbacks. Every red leg requires diagnosis. A defect
requires repair and a fresh declaration. Dispositions assume no defect was found.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import partial
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from cleverly.exceptions import DataError
from tests.parallel import STUDY_JOBS
from tests.studies.evidence import replication
from tests.studies.evidence.inference import Interval, clopper_pearson, standardized_bias_verdict
from tests.studies.evidence.performance import se_ratio_interval
from tests.studies.evidence.property_verdicts import calibration_reading
from tests.studies.evidence.registry import StudyRecord
from tests.studies.evidence.seeds import draw_replicate, replicate_seed, stream_seed


@dataclass(frozen=True)
class Cell:
    draws: int
    n: int = 2000
    folds: int = 10
    first: tuple[float, float] = (0.0, 0.0)
    second: tuple[float, float, float] = (0.0, 0.0, 0.0)
    learner: str = "declared"


CELLS = {
    "primary": Cell(2000),
    "P1": Cell(16000),
    "P2": Cell(32000, 3200),
    "U1": Cell(8000),
    "U2": Cell(8000, first=(0, 0.15), second=(0, 0.15, 0)),
    "U3": Cell(8000, first=(0.05, 0), second=(0.05, 0, 0)),
    "U4": Cell(16000, first=(0.3, 1.2)),
    "U5": Cell(16000, second=(-0.1, 1.2, 0)),
    "U6": Cell(20000, 3200),
    "U7": Cell(16000, folds=5),
    "U8": Cell(8000, 500, 5),
    "U9": Cell(26000, 3200),
    "U10": Cell(4000, 3200, learner="adaptive"),
    "R1": Cell(64000),
    "O1": Cell(8000, learner="quadratic"),
    "O2": Cell(12000),
    "O3": Cell(11000),
    "S1": Cell(4000, first=(0.05, 0), second=(0.05, 0, 0), learner="mean"),
    "S2": Cell(4000, folds=5, first=(0.05, 0), second=(0.05, 0, 0), learner="mean"),
    "S3": Cell(4000, learner="binary"),
    "S4": Cell(4000, learner="bic"),
    "S5": Cell(4000, first=(0.2, 0), second=(0.2, 0, 0), learner="bic"),
    "S6": Cell(1000, 1000, 5, learner="boost"),
    "S7": Cell(4000),
    "N1": Cell(8000),
    "N2": Cell(2000),
}
GATED = tuple(k for k in CELLS if k[0] in "PURO")
#: Red legs that the pilot forecasts. The limits stay, so these rows read red, and the study
#: publishes under ``reporting``. A row whose red legs are exactly these ends as a published limit
#: with an owner (:func:`declared_limit`). Every other red leg keeps its action.
#:
#: R1: the omission reach withholds the interval of 11% of its fits. It gives the same status
#: without the covariance term, and the fits it withholds cover 0.868 where the shown ones cover
#: 0.940.
#:
#: U10: the standard error reads about 1.1 times the spread of the estimates. One possible reason,
#: which no check has tested, is that the added term is not centred where the rules settle.
EXPECTED_RED = {"R1": ("without interval",), "U10": ("SE ratio",)}
#: The one status that R1's declared leg covers.
WITHHELD = "truncated_cumulative_plugin"
SLUG = "learned-regimen-fold-covariance"
PRIMARY_SCENARIO = "primary"
PRIMARY_N = CELLS[PRIMARY_SCENARIO].n
PRIMARY_REPLICATES = CELLS[PRIMARY_SCENARIO].draws
DECLARATION_PENDING = ""
CONFIGURATION = {"settings": {name: repr(cell) for name, cell in CELLS.items()}}
STUDY = StudyRecord(
    runner_module="tests.studies.learned_regimen_fold_covariance",
    properties_module="tests.studies.learned_regimen_fold_covariance_properties",
    name="Covariance between folds of a learned regimen",
    slug=SLUG,
    artifacts=Path(__file__).resolve().parents[1] / "canonical" / SLUG.replace("-", "_"),
    document=f"docs/technical-reference/method-evidence/{SLUG}.md",
    anchor="covariance-between-folds-of-a-learned-regimen",
    scenarios={"primary": ("ey_regimen[learned regimen]",)},
    replicates=PRIMARY_REPLICATES,
    n=PRIMARY_N,
    seed=335,
    implementation="cleverly-" + SLUG,
    # The bound of the next run. This run stated none, which is a bound of 0, and lost no replicate.
    failure_bound={"cleverly-" + SLUG: 0.01},
    truth_varies_by_replicate=True,
    property_cells={
        "primary": (PRIMARY_SCENARIO,),
        "calibration": ("P1", "P2"),
        "coverage": GATED[2:],
        "limits": tuple(k for k in CELLS if k.startswith("S")),
        "controls": ("N1", "N2"),
    },
    publication_policy="reporting",
    modules=(
        "tests/studies/learned_regimen_fold_covariance.py",
        "tests/studies/_learned_regimen_fold_covariance_law.py",
        "tests/studies/learned_regimen_fold_covariance_properties.py",
        "tests/studies/_learned_rule_law.py",
        "tests/studies/_learned_regimen_law.py",
        "tests/studies/_learned_regimen_k3_law.py",
        "tests/studies/_learned_regimen_k.py",
        "src/cleverly/longitudinal/learned.py",
        "src/cleverly/longitudinal/sequential.py",
        "src/cleverly/longitudinal/estimator.py",
        "src/cleverly/inference/fold_covariance.py",
        "src/cleverly/inference/influence.py",
    ),
)


def disposition(
    name: str,
    coverage: Interval,
    ratio: Interval,
    bias_ok: bool,
    *,
    missing: float,
    fallback: float,
    second: bool = False,
) -> dict[str, Any]:
    """Return all red legs and the strictest action after diagnosis."""
    if name.startswith("S"):
        # A reported cell gates nothing. Its counts stand beside its readings.
        return {"red": [], "diagnose_first": False, "after_diagnosis": "reported"}
    red = []
    actions = []
    if missing > 0.02:
        red.append("without interval")
        actions.append("wait")
    if fallback > 0.02:
        red.append("pair fallback")
        actions.append("wait")
    if name.startswith("N"):
        if not (coverage.high < 0.92 if name == "N1" else ratio.low > 1.07):
            red.append("control")
            actions.append("void and redesign")
    elif name == "primary":
        if coverage.low < 0.90:
            red.append("coverage")
        if not bias_ok:
            red.append("bias")
        if not ratio.within(*STUDY.margins.se_ratio_sanity):
            red.append("SE sanity")
        if any(x in red for x in ("coverage", "bias", "SE sanity")):
            actions.append("revert term")
    elif name in GATED:
        calibration = name.startswith("P")
        limited = name in ("R1", "U8", "O1", "O2", "O3")
        if coverage.low < 0.92 or (calibration and coverage.high > 0.98):
            red.append("coverage")
            actions.append("limit with owner" if limited else "revert term")
        if name != "U8" and not ratio.within(0.93, 1.07):
            if limited:
                red.append("SE ratio")
                actions.append("limit with owner")
            elif (
                calibration
                and coverage.high <= 0.98
                and calibration_reading(
                    ratio,
                    coverage,
                    se_band=STUDY.margins.calibration_se_ratio,
                    coverage_band=STUDY.margins.calibration_coverage,
                    nominal=1 - STUDY.margins.alpha,
                )
                == "conservative"
            ):
                # The band rule keeps the verdict, so a conservative row is a listed red cell.
                red.append("SE ratio")
                actions.append("conservative by up to about 10%, shortfall with owner")
            else:
                red.append("SE ratio")
                if ratio.outside(0.93, 1.07):
                    actions.append("revert term")
                elif not second:
                    actions.append("fresh cell on new seeds sized from both runs")
                elif ratio.low < 0.93:
                    actions.append("revert term")
                else:
                    actions.append("limit with owner")
        if limited and (coverage.low < 0.90 or (name != "U8" and not ratio.within(0.90, 1.07))):
            actions.append("wait")
    priority = (
        "void and redesign",
        "revert term",
        "wait",
        "fresh cell on new seeds sized from both runs",
        "limit with owner",
        "conservative by up to about 10%, shortfall with owner",
    )
    action = next((x for x in priority if x in actions), "pass")
    return {"red": red, "diagnose_first": bool(red), "after_diagnosis": action}


def declared_limit(name: str, red: list[str], causes: set[str], ratio: Interval) -> bool:
    """Whether the red legs are the declared ones, for the declared reason."""
    if tuple(red) != EXPECTED_RED.get(name):
        return False
    if name == "R1":
        return causes == {WITHHELD}
    return ratio.low > 0.93 and ratio.high < STUDY.margins.se_ratio_sanity[1]


def counts(rows: list[dict[str, Any]] | pd.DataFrame) -> dict[str, Any]:
    """Account for every attempt in study, sizing and smoke streams."""
    group = pd.DataFrame(rows)
    # A missing hit would leave the count of hits and stay in the number of intervals.
    if not pd.api.types.is_bool_dtype(group.shown):
        raise ValueError("an attempt does not say whether its interval is shown")
    if not group.loc[group.shown, "covered"].isin([0, 1]).all():
        raise ValueError("a shown interval does not say whether it covers")
    completed = group[group.status != "refused"]
    shown = group[group.shown]
    n = len(shown)
    fallback = int(shown.fallback.sum())
    return {
        "attempts": len(group),
        "intervals": n,
        "corrected": int(shown.corrected.sum()),
        "pair_fallbacks": int(group.fallback.sum()),
        "shown_fallbacks": fallback,
        "withheld": len(completed) - n,
        "refused": len(group) - len(completed),
        "causes": group.loc[~group.shown, "cause"].value_counts().to_dict(),
        "plugin_coverage": float(completed.plugin.mean()) if len(completed) else None,
        "plugin_ratio": (
            float(completed.se.mean() / (completed.estimate - completed.truth).std(ddof=1))
            if len(completed) > 1
            else None
        ),
    }


def summarize(
    name: str, rows: list[dict[str, Any]] | pd.DataFrame, *, second: bool = False
) -> dict[str, Any]:
    """Judge only the intervals the package supplies."""
    out = counts(rows)
    group = pd.DataFrame(rows)
    shown = group[group.shown]
    n = len(shown)
    fallback = out["shown_fallbacks"]
    if n < 2:
        return dict(
            out, diagnose_first=True, after_diagnosis="wait", red=["insufficient intervals"]
        )
    err = (shown.estimate - shown.truth).to_numpy()
    se = shown.se.to_numpy()
    if np.ptp(err) == 0:
        return dict(out, diagnose_first=True, after_diagnosis="wait", red=["zero spread"])
    confidence = STUDY.margins.confidence_level
    coverage = clopper_pearson(int(shown.covered.sum()), n, confidence_level=confidence)
    bias = standardized_bias_verdict(err, margin=0.25, confidence_level=confidence)
    ratio = se_ratio_interval(err, se, record=STUDY, seed=stream_seed(STUDY, "ratio", name, second))
    out.update(
        coverage=float(shown.covered.mean()),
        coverage_interval=(coverage.low, coverage.high),
        ratio=float(se.mean() / err.std(ddof=1)),
        ratio_interval=(ratio.low, ratio.high),
        bias=float(bias.standardized),
    )
    verdict = disposition(
        name,
        coverage,
        ratio,
        bias.equivalent,
        missing=(len(group) - n) / len(group),
        fallback=fallback / n,
        second=second,
    )
    if declared_limit(name, verdict["red"], set(out["causes"]), ratio):
        verdict["after_diagnosis"] = "declared limit with owner"
    return out | verdict


def draw_from_seed(scenario: str, n: int, seed: int) -> tuple[pd.DataFrame, dict[str, float]]:
    from tests.studies import _learned_regimen_fold_covariance_law as law

    if scenario != PRIMARY_SCENARIO or n != PRIMARY_N:
        raise KeyError((scenario, n))
    return law.sample(scenario, seed), {}


def draw_scenario(scenario: str, n: int, replicate: int) -> tuple[pd.DataFrame, dict[str, float]]:
    return draw_replicate(STUDY, draw_from_seed, scenario, n, replicate)


def _sample(record: StudyRecord, key: tuple[str, int, int]) -> pd.DataFrame:
    scenario, replicate, n = key
    return draw_from_seed(scenario, n, replicate_seed(record, scenario, replicate))[0]


def primary_seeds(record: StudyRecord, replicate: int) -> list[int]:
    from tests.studies import _learned_regimen_fold_covariance_law as law

    seeds = law.seeds_for(PRIMARY_SCENARIO, "study", replicate, record)
    seeds[0] = replicate_seed(record, PRIMARY_SCENARIO, replicate)
    return seeds


def _primary(
    record: StudyRecord, key: tuple[str, int, int], frame: pd.DataFrame
) -> list[dict[str, Any]]:
    from tests.studies import _learned_regimen_fold_covariance_law as law

    scenario, replicate, n = key
    row = law.draw(
        scenario, "study", replicate, frame=frame, seeds=primary_seeds(record, replicate)
    )
    if row["status"] == "refused":
        # The primary schema requires a finite estimate. The paired property
        # attempt retains the refusal, including its original cause.
        raise DataError(row["cause"])
    return [
        dict(
            row,
            implementation=record.implementation,
            scenario=scenario,
            n=n,
            estimand=law.two.ESTIMAND,
            inference_estimate=row["estimate"],
            inference_scale="identity",
            std_error=row["se"],
            ci_lower=row["low"] if row["shown"] else np.nan,
            ci_upper=row["high"] if row["shown"] else np.nan,
            covered=int(bool(row["covered"])),
            withheld=int(not row["shown"]),
        )
    ]


def draw_and_fit(
    *, replicates: int, n: int, n_jobs: int = STUDY_JOBS, record: StudyRecord = STUDY
) -> replication.PhaseResult:
    outcomes = replication.fit_primary(
        [(scenario, i, n) for scenario in record.scenarios for i in range(replicates)],
        partial(_primary, record),
        draw=partial(_sample, record),
        rows_at=None,
        n_jobs=n_jobs,
        implementation=record.implementation,
        seed_of=lambda key: replicate_seed(record, key[0], key[1]),
    )
    rows = pd.DataFrame([row for fitted in outcomes.kept for row in fitted])
    return replication.result(outcomes, rows.drop(columns="seeds"))
