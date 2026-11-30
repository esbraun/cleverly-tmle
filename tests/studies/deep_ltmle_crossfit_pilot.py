r"""The pilot of ``deep-ltmle-crossfit`` (X94 plan 5.1, "Size"), and its timing smoke.

The pilot fits every arm of :data:`~tests.studies.deep_ltmle_crossfit.ARMS` on
:data:`~tests.studies.deep_ltmle_crossfit.PILOT_DRAWS` fresh draws at n = 2,000, from the stream
``stream_seed(STUDY, "pilot", r)``, which neither the property phase nor the primary reads.  It
writes one row per draw, arm and target (estimate, SE, interval, coverage, seconds) to resumable
parts, and :func:`declare` reads them:

* **Mutation gates** (:func:`select_gates`).  For each X arm and target, the paired difference
  ``X - M`` over the draws.  The declared contrast is the lower 99% bound of ``|mean|`` in the
  pilot's sign, floored at 0, and the declared SD is the pilot's paired SD; the power of the
  shift ``|mean| > c * MCSE`` at ``R`` is ``Phi(sqrt(R) * bound / sd - c)`` with
  :data:`SHIFT_C`.  A target is shift-powered when that power reaches 0.99.  It is gated when
  it is shift-powered and the upper 99% Clopper-Pearson bound of the pilot's X coverage is
  below :data:`COVERAGE_SELECTION`.  The design test fails when no target of either mutation is
  shift-powered.
* **Sizing** (:func:`sizing`).  The twelve gated calibration rows (J and K at six targets).  The
  arm-pooled rule of :func:`tests.studies.mtp_study_tools.replicates_from_pilot` applies when no
  arm is screened out and the family is not a defect suspect; otherwise each row at its own
  pilot ratio (:func:`~tests.studies.mtp_study_tools.per_arm_replicates`).  ``R`` then rises in
  steps of 400 until the product over the calibration rows and the gated X coverage controls
  reaches 0.95.

``python -m tests.studies.deep_ltmle_crossfit_pilot --draws 400 --parts DIR --jobs N`` runs the
pilot; ``--time K`` fits ``K`` draws and prints each arm's seconds instead.
"""

from __future__ import annotations

import argparse
import json
import os
import time
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import beta, norm

from tests.studies import deep_ltmle_crossfit as study
from tests.studies import mtp_study_tools as tools
from tests.studies.evidence.seeds import stream_seed

STUDY = study.STUDY
#: The paired-shift gate's multiple of its Monte Carlo SE.
SHIFT_C = float(norm.ppf(0.995))
#: The power a shift needs at the declared ``R`` before its target is gated.
SHIFT_POWER = 0.99
#: A target's X coverage is gated only where the pilot's upper 99% bound is below this.
COVERAGE_SELECTION = 0.75
#: The coverage control's band floor: the shared rule reads ``coverage.high < 0.92``.
COVERAGE_FLOOR = STUDY.margins.calibration_coverage[0]
Z = float(norm.ppf(0.995))


def pilot_seed(replicate: int) -> int:
    return stream_seed(STUDY, "pilot", "sample", replicate)


def pilot_fit_seed(replicate: int) -> int:
    return stream_seed(STUDY, "pilot", "fit", replicate) % (2**31 - 1)


def timed_fits(frame: pd.DataFrame, seed: int, network: Any = None) -> tuple[dict, dict]:
    """Every arm of one draw, and each arm's wall seconds (J's include the networks)."""
    fits: dict[str, Any] = {}
    seconds: dict[str, float] = {}
    with study.shared_networks():
        for label in study.ARMS:
            started = time.perf_counter()
            fits[label] = study.fit_arm(label, frame, seed, network=network)
            seconds[label] = time.perf_counter() - started
    return fits, seconds


def draw_rows(replicate: int, n: int = study.PRIMARY_N, network: Any = None) -> list[dict]:
    """One pilot draw's rows: each arm at each target."""
    frame = study.sample(n, pilot_seed(replicate))
    fits, seconds = timed_fits(frame, pilot_fit_seed(replicate), network)
    rows = []
    for target, estimand in study.TARGETS.items():
        truth = study.TRUTH[estimand]
        for arm, result in fits.items():
            estimate = result[estimand]
            low, high = estimate.ci
            rows.append(
                {
                    "replicate": replicate,
                    "n": n,
                    "arm": arm,
                    "target": target,
                    "truth": truth,
                    "estimate": float(estimate.psi),
                    "std_error": float(estimate.std_error),
                    "ci_lower": float(low),
                    "ci_upper": float(high),
                    "covered": int(low <= truth <= high),
                    "seconds": seconds[arm],
                }
            )
    return rows


def pilot(
    draws: int = study.PILOT_DRAWS,
    *,
    start: int = 0,
    parts: Path | None,
    n_jobs: int = 1,
    n: int = study.PRIMARY_N,
) -> pd.DataFrame:
    """The pilot's rows, resumable from ``parts``; ``n`` other than 2,000 is a smoke."""
    keys = [(replicate, n) for replicate in range(start, start + draws)]
    return tools.run_in_parts(draw_rows, keys, label="pilot", root=parts, n_jobs=n_jobs)


# --------------------------------------------------------------------------------- readings


def upper_coverage(covered: int, trials: int, level: float = 0.99) -> float:
    """The upper two-sided ``level`` Clopper-Pearson bound of a coverage."""
    if covered >= trials:
        return 1.0
    return float(beta.ppf(1.0 - (1.0 - level) / 2.0, covered + 1, trials - covered))


def shift_power(bound: float, sd: float, replicates: int, c: float = SHIFT_C) -> float:
    """The probability that ``|mean(X - M)| > c * sd / sqrt(R)`` at a true shift ``bound``."""
    if sd <= 0.0:
        return 1.0 if bound > 0.0 else 0.0
    return float(norm.cdf(np.sqrt(replicates) * bound / sd - c))


def coverage_pass(coverage: float, replicates: int, floor: float = COVERAGE_FLOOR) -> float:
    """The probability that a control's upper 99% coverage bound lies below ``floor`` at ``R``."""
    sd = np.sqrt(max(coverage * (1.0 - coverage), 1e-12) / replicates)
    return float(norm.cdf((floor - coverage) / sd - Z))


def select_gates(rows: pd.DataFrame, replicates: int) -> pd.DataFrame:
    """Each X arm and target: the paired shift, its power at ``replicates``, the coverage
    bound, and whether the target is gated."""
    wide = rows.pivot_table(index=["replicate", "target"], columns="arm", values="estimate")
    out = []
    for arm in study.CONTROL_ARMS:
        for target in study.TARGETS:
            paired = (wide[arm] - wide["M"]).xs(target, level="target").dropna()
            draws = int(paired.size)
            mean = float(paired.mean())
            sd = float(paired.std(ddof=1))
            lower = abs(mean) - Z * sd / np.sqrt(draws)
            bound = max(lower, 0.0)
            arm_rows = rows[(rows["arm"] == arm) & (rows["target"] == target)]
            covered = int(arm_rows["covered"].sum())
            upper = upper_coverage(covered, len(arm_rows))
            power = shift_power(bound, sd, replicates)
            out.append(
                {
                    "arm": arm,
                    "target": target,
                    "draws": draws,
                    "shift_mean": mean,
                    "shift_sd": sd,
                    "shift_bound": bound,
                    "shift_power": power,
                    "coverage": covered / max(len(arm_rows), 1),
                    "coverage_upper": upper,
                    "coverage_pass": coverage_pass(covered / max(len(arm_rows), 1), replicates),
                    "gated": bool(power >= SHIFT_POWER and upper < COVERAGE_SELECTION),
                }
            )
    return pd.DataFrame(out)


def se_ratios(rows: pd.DataFrame) -> pd.DataFrame:
    """Each arm and target's pilot SE ratio, coverage and bias."""
    grouped = rows.groupby(["arm", "target"])
    return pd.DataFrame(
        {
            "se_ratio": grouped["std_error"].mean() / grouped["estimate"].std(ddof=1),
            "coverage": grouped["covered"].mean(),
            "bias": grouped["estimate"].mean() - grouped["truth"].first(),
            "draws": grouped.size(),
        }
    ).reset_index()


def sizing(rows: pd.DataFrame) -> dict[str, Any]:
    """``R`` for the twelve gated calibration rows and the gated X controls, by the declared
    rule; see the module docstring."""
    ratios = se_ratios(rows)
    gated = ratios[ratios["arm"].isin(study.GATED_ARMS)]
    draws = int(gated["draws"].min())
    values = gated["se_ratio"].to_numpy()
    pooled = tools.replicates_from_pilot(values, draws)
    pooled_ok = bool(all(pooled["screened"]) and not pooled["suspect"])
    rule = "arm_pooled" if pooled_ok else "per_arm"
    base = pooled if pooled_ok else tools.per_arm_replicates(values, draws)
    sigma = tools.pilot_sigma(draws)
    start = base["R"] or tools.R_MAX
    for replicates in range(start, tools.R_MAX + 1, tools.R_STEP):
        if pooled_ok:
            cell, calibration = tools.pass_probabilities(
                replicates,
                pooled["mean"],
                sigma**2 / len(values),
                pooled["tau"],
                len(values),
                tools.C_FIT,
            )
            cells = [float(cell)] * len(values)
        else:
            cells = [float(value) for value in tools.per_arm_pass(values, draws, replicates)]
            calibration = float(np.prod(cells))
        gates = select_gates(rows, replicates)
        chosen = gates[gates["gated"]]
        family = float(calibration * np.prod(chosen["coverage_pass"]))
        if family >= tools.FAMILY_TARGET and min(cells) >= tools.CELL_TARGET:
            return {
                "rule": rule,
                "R": replicates,
                "calibration_pass": cells,
                "calibration_family": float(calibration),
                "x_gated": [(row.arm, row.target) for row in chosen.itertuples()],
                "x_coverage_pass": [float(value) for value in chosen["coverage_pass"]],
                "family_wise": family,
                "pooled": {key: value for key, value in pooled.items() if key != "screened"},
            }
    return {"rule": rule, "R": None, "pooled": pooled}


def declare(rows: pd.DataFrame) -> dict[str, Any]:
    """The declaration the pilot supports: ``R``, the gated X targets, and the readings.

    Raises when neither mutation is shift-powered at any target, as plan 5.1 requires.
    """
    size = sizing(rows)
    replicates = size["R"] or tools.R_MAX
    gates = select_gates(rows, replicates)
    if not bool((gates["shift_power"] >= SHIFT_POWER).any()):
        raise RuntimeError("neither X1 nor X2 reaches the paired-shift floor on any target")
    return {
        "sizing": size,
        "gates": gates.to_dict(orient="records"),
        "arms": se_ratios(rows).to_dict(orient="records"),
        "seconds": rows.groupby("arm")["seconds"].mean().to_dict(),
    }


# ------------------------------------------------------------------------------------ timing


def time_arms(draws: int, n: int = study.PRIMARY_N) -> dict[str, Any]:
    """Each arm's mean and maximum wall seconds over ``draws`` pilot-stream draws."""
    seconds: dict[str, list[float]] = {label: [] for label in study.ARMS}
    for replicate in range(draws):
        frame = study.sample(n, pilot_seed(10_000 + replicate))
        _, measured = timed_fits(frame, pilot_fit_seed(10_000 + replicate))
        for label, value in measured.items():
            seconds[label].append(value)
    return {
        label: {"mean": float(np.mean(values)), "max": float(np.max(values))}
        for label, values in seconds.items()
    }


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n", 1)[0])
    parser.add_argument("--draws", type=int, default=study.PILOT_DRAWS)
    parser.add_argument("--start", type=int, default=0)
    parser.add_argument("--parts", type=Path, default=None)
    parser.add_argument("--jobs", type=int, default=1)
    parser.add_argument("--n", type=int, default=study.PRIMARY_N)
    parser.add_argument("--time", type=int, default=None, help="time K draws and stop")
    parser.add_argument("--report", type=Path, default=None)
    known = parser.parse_args(argv)
    if known.time is not None:
        report: Mapping[str, Any] = time_arms(known.time, known.n)
    else:
        rows = pilot(
            known.draws, start=known.start, parts=known.parts, n_jobs=known.jobs, n=known.n
        )
        report = declare(rows)
    text = json.dumps(report, indent=2, default=str)
    if known.report is not None:
        known.report.write_text(text + os.linesep)
    print(text)


if __name__ == "__main__":
    main()
