"""One sample of each cell of the X130 Part A study (``learner-assessment-point``).

Plan section 5, "Cells" (X130 rev 32, plans repository). Each function runs the tool under
test on one sample and returns plain numbers, so the study's driver can pool them and the
pilot can time them:

- :func:`subsample_sample`, cell 2: the subsample ladder (0.7 and the small rung) on one data
  set, ``rho`` at each rung with its p-value, and the same with the stored SE scaled by 0.8.
- :func:`drift_sample`, cell 3: the training-size drift check on one data set, its flag and
  its ``Delta(1/2)``, with the base fit's estimate and SE.
- :func:`study_delta`, cell 3: the study code's own ``Delta(1/2)`` on one data set, computed
  without the tool's refit path, for P-slow's entry (ii) and the slope rule.
- :func:`direct_sample`: one direct-simulation draw, the fit's estimate and reported SE.
"""

from __future__ import annotations

import time
import warnings
from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np
import pandas as pd

from tests.studies import _learner_assessment_laws as laws

#: Refits per rung of the subsample ladder (plan section 2.2 and cell 2).
LADDER_REFITS = 120
#: The ladder of cell 2 at n = 1000: the top rung and the small rung b = 200.
LADDER = (0.7, 0.2)
#: The SE scale of cell 2's arithmetic check.
SE_SCALE = 0.8
ESTIMAND = "ate"
#: Share draws per data set of the study code's own ``Delta(1/2)`` (plan section 5, P-slow).
STUDY_DELTA_DRAWS = 20


def _quiet() -> warnings.catch_warnings:  # type: ignore[type-arg]
    caught = warnings.catch_warnings()
    caught.__enter__()
    warnings.simplefilter("ignore")
    return caught


def direct_sample(
    law: str,
    pipeline: str,
    n: int,
    seed: int,
    *,
    slope: float | None = None,
    frame: pd.DataFrame | None = None,
) -> dict[str, float]:
    """One direct-simulation draw: the estimate and reported SE on a fresh sample."""
    start = time.perf_counter()
    row = laws.direct_row(law, pipeline, n, seed, slope=slope, frame=frame)
    return {**row, "seconds": time.perf_counter() - start}


def _rung_readings(extras: tuple[tuple[str, float], ...]) -> dict[float, dict[str, float]]:
    """``rho``, its interval and p-value at each rung, from the ladder's extras."""
    rungs: dict[float, dict[str, float]] = {}
    for name, value in extras:
        if not name.startswith("rho at fraction "):
            continue
        fraction = float(name.removeprefix("rho at fraction ").split(" ")[0])
        key = (
            "pvalue"
            if name.endswith("p-value")
            else "lower"
            if name.endswith("95% lower")
            else "upper"
            if name.endswith("95% upper")
            else "rho"
        )
        rungs.setdefault(fraction, {})[key] = float(value)
    return rungs


def subsample_sample(
    law: str, pipeline: str, n: int, seed: int, *, frame: pd.DataFrame | None = None
) -> dict[str, Any]:
    """Cell 2 on one data set: the ladder's ``rho`` at each rung, and the scaled-SE check.

    The scaled-SE check reads the same refits: ``rho`` scales exactly with the reported SE, so
    the check recomputes each rung from the refits with the SE scaled by :data:`SE_SCALE`.
    """
    from cleverly.validation import refute
    from cleverly.validation._readings import subset_reading

    start = time.perf_counter()
    frame = laws.draw_law(law, n, seed) if frame is None else frame
    result = laws.fit(law, pipeline, frame, seed)
    caught = _quiet()
    try:
        test = refute(
            result,
            estimand=ESTIMAND,
            tests=("subset",),
            subset_fraction=LADDER,
            n_replicates=LADDER_REFITS,
            random_state=seed,
        ).tests[0]
    finally:
        caught.__exit__(None, None, None)
    rungs = _rung_readings(test.extras)
    std_error = float(result[ESTIMAND].std_error)
    top = max(rungs)
    size = int(min(n, max(20, int(top * n))))
    scaled = subset_reading(np.asarray(test.values), std_error=SE_SCALE * std_error, n=n, m=size)
    return {
        "law": law,
        "pipeline": pipeline,
        "n": n,
        "seed": seed,
        "rungs": {f"{fraction:g}": values for fraction, values in rungs.items()},
        "std_error": std_error,
        "scaled_top_rho": float(scaled.rho),
        "passed": test.passed,
        "seconds": time.perf_counter() - start,
    }


def drift_sample(
    law: str,
    pipeline: str,
    n: int,
    seed: int,
    *,
    tool_seed: int | None = None,
    frame: pd.DataFrame | None = None,
) -> dict[str, Any]:
    """Cell 3 on one data set: whether the drift check flags it, its readings, and the base fit.

    ``tool_seed`` is the check's ``random_state`` (the data set's seed when omitted).
    """
    start = time.perf_counter()
    frame = laws.draw_law(law, n, seed) if frame is None else frame
    result = laws.fit(law, pipeline, frame, seed)
    caught = _quiet()
    try:
        assessment = result.diagnostics.learners(
            checks=("drift",), random_state=seed if tool_seed is None else tool_seed
        )
    finally:
        caught.__exit__(None, None, None)
    check = next(item for item in assessment.checks if item.name == "drift")
    estimate = result[ESTIMAND]
    return {
        "law": law,
        "pipeline": pipeline,
        "n": n,
        "seed": seed,
        "psi": float(estimate.psi),
        "se": float(estimate.std_error),
        "flagged": check.flagged,
        "values": dict(check.values),
        "reading": check.reading,
        "cannot_show": check.cannot_show,
        "refits": check.refits,
        "seconds": time.perf_counter() - start,
    }


def study_delta(
    law: str,
    pipeline: str,
    n: int,
    seed: int,
    share_seeds: Sequence[int],
    *,
    frame: pd.DataFrame | None = None,
) -> dict[str, Any]:
    """The study code's own ``Delta(1/2)`` on one data set (plan section 5, P-slow).

    The pipeline's learners are built at the full ``n``, as the tool builds them, and each is
    wrapped in :class:`~cleverly.learners._training_share._TrainingShare` at share 1/2 with one
    study seed shared by both roles on a refit. Every refit repeats the base fit's own seed, so
    only the share draw varies. ``Delta`` is the mean share-refit estimate less the base
    estimate, over the base fit's plug-in SE, as the tool reads it, but it runs through the
    public fitting path and never through the tool's refit code.
    """
    from cleverly.learners._training_share import _TrainingShare

    start = time.perf_counter()
    frame = laws.draw_law(law, n, seed) if frame is None else frame
    base = laws.fit(law, pipeline, frame, seed)[ESTIMAND]
    psi1, se = float(base.psi), float(base.plugin_std_error)
    binary = law == "L2"
    values = []
    for share_seed in share_seeds:

        def wrap(outcome: Any, treatment: Any, share_seed: int = share_seed) -> tuple[Any, Any]:
            return (
                _TrainingShare(outcome, share=0.5, seed=share_seed, classification=binary),
                _TrainingShare(treatment, share=0.5, seed=share_seed, classification=True),
            )

        values.append(float(laws.fit(law, pipeline, frame, seed, wrap=wrap)[ESTIMAND].psi) / se)
    draws = np.asarray(values)
    return {
        "law": law,
        "pipeline": pipeline,
        "n": n,
        "seed": seed,
        "delta": float(draws.mean() - psi1 / se),
        "draw_sd": float(draws.std(ddof=1)),
        "draws": int(draws.size),
        "seconds": time.perf_counter() - start,
    }


def summary(rows: Mapping[str, Any]) -> str:
    """One line per row for a pilot log."""
    return ", ".join(f"{key}={value}" for key, value in rows.items() if key != "readings")
