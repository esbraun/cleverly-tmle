"""Provisional declaration of learned-regimen-fold-covariance, before sizing.

Draw and partition streams are disjoint by mode, cell and replicate. The ordinary
coverage gate includes pair fallbacks. Every red leg requires diagnosis. A defect
requires repair and a fresh declaration. Dispositions assume no defect was found.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from tests.studies.evidence.inference import clopper_pearson, standardized_bias_verdict
from tests.studies.evidence.performance import se_ratio_interval
from tests.studies.evidence.registry import StudyRecord
from tests.studies.evidence.seeds import stream_seed


@dataclass(frozen=True)
class Cell:
    provisional: int
    n: int = 2000
    folds: int = 10
    first: tuple[float, float] = (0.0, 0.0)
    second: tuple[float, float, float] = (0.0, 0.0, 0.0)
    learner: str = "declared"


CELLS = {
    "primary": Cell(2000),
    "P1": Cell(16000),
    "P2": Cell(16000, 3200),
    "U1": Cell(8000),
    "U2": Cell(8000, first=(0, 0.15), second=(0, 0.15, 0)),
    "U3": Cell(8000, first=(0.05, 0), second=(0.05, 0, 0)),
    "U4": Cell(16000, first=(0.3, 1.2)),
    "U5": Cell(16000, second=(-0.1, 1.2, 0)),
    "U6": Cell(16000, 3200),
    "U7": Cell(16000, folds=5),
    "U8": Cell(8000, 500, 5),
    "U9": Cell(16000, 3200),
    "R1": Cell(64000),
    "O1": Cell(8000, learner="quadratic"),
    "O2": Cell(8000),
    "O3": Cell(8000),
    "S1": Cell(4000, first=(0.05, 0), second=(0.05, 0, 0), learner="mean"),
    "S2": Cell(4000, folds=5, first=(0.05, 0), second=(0.05, 0, 0), learner="mean"),
    "S3": Cell(4000, learner="binary"),
    "S4": Cell(4000, learner="bic"),
    "S5": Cell(4000, first=(0.2, 0), second=(0.2, 0, 0), learner="bic"),
    "S6": Cell(1000, 1000, 5, learner="boost"),
    "S7": Cell(4000),
    "N1": Cell(2000),
    "N2": Cell(2000),
}
GATED = tuple(k for k in CELLS if k[0] in "PURO")
SLUG = "learned-regimen-fold-covariance"
STUDY = StudyRecord(
    name="Covariance between folds of a learned regimen",
    slug=SLUG,
    artifacts=Path(__file__).resolve().parents[1] / "canonical" / SLUG.replace("-", "_"),
    document=f"docs/technical-reference/{SLUG}.md",
    anchor="covariance-between-folds-of-a-learned-regimen",
    scenarios={"primary": ("ey_regimen[learned regimen]",)},
    replicates=2000,
    n=2000,
    seed=335,
    implementation="cleverly-" + SLUG,
    truth_varies_by_replicate=True,
    property_cells={
        "calibration": ("P1", "P2"),
        "coverage": GATED[2:],
        "limits": tuple(k for k in CELLS if k.startswith("S")),
        "controls": ("N1", "N2"),
    },
    publication_policy="gated",
    modules=(
        "tests/studies/learned_regimen_fold_covariance.py",
        "tests/diagnostics/x335_fold_covariance/run.py",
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


def disposition(name, coverage, ratio, bias_ok, *, missing, fallback, second=False):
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
            elif calibration and 1 < ratio.low <= 1.07 and coverage.within(0.92, 0.98):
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


def counts(rows):
    """Account for every attempt in study, sizing and smoke streams."""
    group = pd.DataFrame(rows)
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
    }


def summarize(name, rows, *, second=False):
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
    return out | disposition(
        name,
        coverage,
        ratio,
        bias.equivalent,
        missing=(len(group) - n) / len(group),
        fallback=fallback / n,
        second=second,
    )
