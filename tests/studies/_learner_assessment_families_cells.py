"""One sample of each cell of the X130 Part D study (``learner-assessment-families``).

Plan-D section 5.3 (X130 rev D3, plans repository). Each function fits one data set through the
library and runs the tool under test through ``diagnostics.learners()``, so every reading goes
through Part D's extraction (M1 of review D1), and returns plain numbers the study's runner pools
and a smoke times:

- :func:`history_sample`, cells C-M1, C-S1 and C-P1: the history test and the calibration check
  of one fit, the measured nuisance error of the roles its label asserts, and on the reduced
  pipelines the controls K1 to K6 (and K5') on the same fit.
- :func:`oracle_sample`: the oracle pipeline of a law (the true mechanisms fitted as learners),
  read through the same check (G1, G5, G8).
- :func:`ladder_sample`, cells C-M2 and C-S3: the subsample ladder's 0.7 rung (120 refits) and
  G4' or G9' on the same refits.
- :func:`drift_sample`, cells C-M3 and C-S2: the drift check's readings.
- :func:`direct_sample`: one direct-simulation draw, with the nuisance errors (M2).
"""

from __future__ import annotations

import contextlib
import time
import warnings
from collections.abc import Iterator, Mapping
from typing import Any

import numpy as np

from tests.studies import _learner_assessment_families_laws as laws

#: Refits of the ladder's one rung, and the rung (plan 5.3, C-M2 and C-S3).
LADDER_REFITS = 120
LADDER = (0.7,)
#: The SE scale of G4' and G9'.
SE_SCALE = 0.8
#: The unadjusted level of the oracle's count.
LEVEL = 0.05
#: The mechanism each law's level and detection gates read.
TARGET: Mapping[str, str] = {"S": "h", "CS": "propensity", "L1": "propensity"}
#: Each law's oracle pipeline.
ORACLES: Mapping[str, str] = {"S": "oracle-M", "CS": "oracle-CS", "L1": "oracle-L1"}
#: The controls each reduced pipeline carries, with their bases (plan 5.3).
CONTROLS: Mapping[str, Mapping[str, Any]] = {
    "P-hdrop": {"K1": laws.mediation_own_input_basis, "K2": laws.intercept_basis},
    "P-gdrop-CS": {"K3": laws.cs_own_input_basis, "K4": laws.intercept_basis},
    "P-gdrop-L1": {
        "K5": laws.l1_own_input_basis,
        "K5'": laws.l1_own_design_basis,
        "K6": laws.intercept_basis,
    },
}


def _learners(result: Any, seed: int, **options: Any) -> Any:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return result.diagnostics.learners(random_state=seed, **options)


def _estimate(pipeline: str, result: Any) -> dict[str, float]:
    estimate = result[laws.estimand(pipeline)]
    return {"psi": float(estimate.psi), "se": float(estimate.std_error)}


def _values(check: Any, prefix: str) -> dict[str, float]:
    return {
        key[len(prefix) + 1 : -1]: float(value)
        for key, value in dict(check.values).items()
        if key.startswith(prefix + "[")
    }


def history_reading(check: Any) -> dict[str, Any]:
    """The history check's status, flag and per-mechanism p-values, adjusted p-values and
    ``S / S*``."""
    return {
        "status": check.status,
        "flagged": bool(check.flagged),
        "pvalue": _values(check, "history_pvalue"),
        "adjusted": _values(check, "history_adjusted"),
        "ratio": _values(check, "history_ratio"),
        "draws": float(dict(check.values).get("max_draws", np.nan)),
    }


def slope_reading(check: Any) -> dict[str, Any]:
    """Each tested calibration slope and SE, the Bonferroni critical value, and the flagged
    models (``|slope - 1| > critical SE``)."""
    from cleverly.validation.nuisance import _critical_value

    values = dict(check.values)
    slopes = {k[: -len("_slope")]: float(v) for k, v in values.items() if k.endswith("_slope")}
    ses = {k[: -len("_slope_se")]: float(v) for k, v in values.items() if k.endswith("_slope_se")}
    # The family the check tests in: the slopes and the inverse-weight members together
    # (X132), read from the check rather than recounted.
    family = int(values.get("family_size", len(slopes)))
    critical = float(_critical_value(family)) if slopes else float("nan")
    flagged = sorted(
        name for name in slopes if abs(slopes[name] - 1.0) > critical * ses.get(name, np.inf)
    )
    return {
        "slopes": slopes,
        "ses": ses,
        "family": family,
        "critical": critical,
        "flagged": flagged,
    }


def _fit(pipeline: str, seed: int, n: int | None = None) -> tuple[Any, Any]:
    frame = laws.draw(laws.law_of(pipeline), seed, n)
    return frame, laws.fit(pipeline, frame, seed)


def history_sample(
    pipeline: str, seed: int, *, tool_seed: int, n: int | None = None
) -> dict[str, Any]:
    """C-M1, C-S1 or C-P1 on one data set (``n`` other than the law's for the printed n = 1000
    line of P-hdrop)."""
    start = time.process_time()
    frame, result = _fit(pipeline, seed, n)
    tool = _learners(result, tool_seed, checks=("history", "calibration"))
    row: dict[str, Any] = {
        **_estimate(pipeline, result),
        "history": history_reading(tool["history"]),
        "calibration": slope_reading(tool["calibration"]),
        "errors": laws.nuisance_errors(pipeline, result, frame),
    }
    target = TARGET[laws.law_of(pipeline)]
    for name, basis in CONTROLS.get(pipeline, {}).items():
        check = _learners(result, tool_seed, checks=("history",), history_basis=basis)["history"]
        reading = history_reading(check)
        row[name] = {**reading, "target_flagged": reading["adjusted"].get(target, 1.0) <= LEVEL}
    row["cpu_seconds"] = time.process_time() - start
    return row


def target_flagged(row: Mapping[str, Any], law: str) -> bool:
    """Whether the history test flags the law's target mechanism at the family threshold."""
    return bool(row["history"]["adjusted"].get(TARGET[law], 1.0) <= LEVEL)


def oracle_sample(law: str, seed: int, *, tool_seed: int) -> dict[str, Any]:
    """The oracle of ``law`` on one data set: the true mechanisms fitted as learners and read
    through ``learners(checks=("history",))``."""
    start = time.process_time()
    pipeline = ORACLES[law]
    _, result = _fit(pipeline, seed)
    reading = history_reading(_learners(result, tool_seed, checks=("history",))["history"])
    target = TARGET[law]
    return {
        "history": reading,
        "target_rejected": bool(reading["pvalue"].get(target, 1.0) <= LEVEL),
        "family_rejected": bool(reading["flagged"]),
        "models": len(reading["pvalue"]),
        "cpu_seconds": time.process_time() - start,
    }


@contextlib.contextmanager
def one_rung(se_factor: float = 1.0) -> Iterator[list[dict[str, Any]]]:
    """Run the shipped ladder at the 0.7 rung only, and record every rung's refit estimates.

    The ladder of a mediation or continuous-survival fit reads ``ladder_fractions(n)``, which at
    the study's sizes adds a small rung; the cells read the 0.7 rung only (plan 5.3), so this
    replaces the fractions with ``(0.7,)`` and wraps ``subset_reading`` to keep the refits'
    values, ``n``, ``m`` and the SE, which G4' and G9' rescale. Both are read when the ladder
    runs, so the refits, the draws and the reading are the shipped code's. ``se_factor`` other
    than 1 hands the shipped reading a wrong SE, for the design test's mutation witness of G4'.
    """
    from cleverly.validation import _readings, _subsample_ladder

    recorded: list[dict[str, Any]] = []
    fractions, reading = _subsample_ladder.ladder_fractions, _readings.subset_reading

    def recording(values: Any, **options: Any) -> Any:
        shipped = dict(options)
        if se_factor != 1.0:
            shipped["std_error"] = se_factor * shipped["std_error"]
        found = reading(values, **shipped)
        recorded.append({"values": [float(v) for v in values], **options, "reading": found})
        return found

    _subsample_ladder.ladder_fractions = lambda n: LADDER
    _readings.subset_reading = recording
    try:
        yield recorded
    finally:
        _subsample_ladder.ladder_fractions = fractions
        _readings.subset_reading = reading


def ladder_sample(
    pipeline: str, seed: int, *, tool_seed: int, n: int | None = None
) -> dict[str, Any]:
    """C-M2 or C-S3 on one data set: ``rho`` at the 0.7 rung and G4' (G9') on its refits.

    The exact-scaling reading recomputes ``rho`` on the recorded refits at the fit's own plug-in
    SE, read from the result and not from the tool, once as is (``rho``) and once scaled by 0.8
    (``scaled_rho``). G4' and G9' then compare the first with the shipped rung's ``rho``, so a
    tool that read a wrong SE, or a rung that is not the recomputed one, shows (as in Parts B
    and C). ``n`` other than the law's is for the design test's witness only.
    """
    from cleverly.validation._readings import subset_reading

    start = time.process_time()
    _, result = _fit(pipeline, seed, n)
    estimand = laws.estimand(pipeline)
    fit_se = float(result[estimand].plugin_std_error)
    with one_rung() as recorded:
        check = _learners(result, tool_seed, checks=("subsample",), estimand=estimand)["subsample"]
    values = dict(check.values)
    key = f"rho at {LADDER[0]:.3g}"
    rung = {
        "rho": values.get(key, np.nan),
        "lower": values.get(key + ", 95% lower", np.nan),
        "upper": values.get(key + ", 95% upper", np.nan),
        "pvalue": values.get(key + ", p-value", np.nan),
        "failed": values.get(f"failed at {LADDER[0]:.3g}", np.nan),
    }
    scaled = float("nan")
    honest = float("nan")
    recorded_se = float("nan")
    if recorded:
        last = recorded[-1]
        recorded_se = float(last["std_error"])
        options = {k: last[k] for k in ("n", "m")}
        honest = float(subset_reading(last["values"], std_error=fit_se, **options).rho)
        scaled = float(subset_reading(last["values"], std_error=SE_SCALE * fit_se, **options).rho)
    return {
        **_estimate(pipeline, result),
        "status": check.status,
        "rung": rung,
        "rho": honest,
        "scaled_rho": scaled,
        "fit_se": fit_se,
        "recorded_se": recorded_se,
        "readings": len(recorded),
        "refits": len(recorded[-1]["values"]) if recorded else 0,
        "cpu_seconds": time.process_time() - start,
    }


def drift_sample(pipeline: str, seed: int, *, tool_seed: int) -> dict[str, Any]:
    """C-M3 or C-S2 on one data set: the drift check's readings."""
    start = time.process_time()
    _, result = _fit(pipeline, seed)
    check = _learners(result, tool_seed, checks=("drift",))["drift"]
    return {
        **_estimate(pipeline, result),
        "status": check.status,
        "flagged": check.flagged,
        "values": {k: float(v) for k, v in dict(check.values).items()},
        "refits": check.refits,
        "detail": list(check.detail),
        "cpu_seconds": time.process_time() - start,
    }


def direct_sample(pipeline: str, seed: int, n: int | None = None) -> dict[str, Any]:
    """One direct-simulation draw: the estimate, its SE and the nuisance errors."""
    start = time.process_time()
    frame, result = _fit(pipeline, seed, n)
    return {
        **_estimate(pipeline, result),
        "errors": laws.nuisance_errors(pipeline, result, frame),
        "cpu_seconds": time.process_time() - start,
    }


__all__ = [
    "CONTROLS",
    "LADDER",
    "LADDER_REFITS",
    "ORACLES",
    "SE_SCALE",
    "TARGET",
    "direct_sample",
    "drift_sample",
    "history_reading",
    "history_sample",
    "ladder_sample",
    "one_rung",
    "oracle_sample",
    "slope_reading",
    "target_flagged",
]
