"""One sample of each cell of the X130 Part B study (``learner-assessment-dose``).

Plan-B section 5.3 (X130 rev B3, plans repository). Each function runs the tool under test on
one sample and returns plain numbers, so the study's driver can pool them and a smoke can time
them:

- :func:`density_sample`, cells B1 and B2: the coverage tests and the balance check of one
  density-route fit through ``learners()``, with the intercept-only basis (control C1) and the
  regression restricted to the declared ``W_g`` (control C2) on the same PITs.
- :func:`balance_sample`, cell B2: the balance check of one classifier-route fit, with ``H``
  built on ``W_g`` alone (control C4).
- :func:`oracle_coverage` and :func:`oracle_balance`, cells B1, B2 and B4: the tests on the
  true conditional CDF and ratio, fed to ``_density_checks`` directly, with controls C3, C5 and
  C6.
- :func:`ladder_sample`, cells B3 to B5: the subsample ladder at ``(0.7, 0.2005)`` and the
  scaled-SE arithmetic check (G5').
- :func:`drift_sample`, cell B3: the drift check's readings.
- :func:`direct_sample`: one direct-simulation draw.
- :func:`tail_sample`: the tail-index warning and the balance flag on a true ratio, the rates
  the design test recomputes (plan-B 2.3, "Moment condition").
"""

from __future__ import annotations

import time
import warnings
from typing import Any

import numpy as np
import pandas as pd

from cleverly.validation import _density_checks as dc
from tests.studies import _learner_assessment_dose_laws as laws

#: Refits per rung of the subsample ladder.
LADDER_REFITS = 120
#: The ladder at ``n = 1000``: the top rung and the small rung (``b`` about 200).
LADDER = (0.7, 0.2005)
#: The SE scale of the arithmetic check G5'.
SE_SCALE = 0.8
#: The column of ``W2`` in the scalar regressor set ``(W1, W2, W3, W4, B1)``.
W2_COLUMN = 1


def _learners(result: Any, seed: int, **options: Any) -> Any:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return result.diagnostics.learners(random_state=seed, **options)


def _fit(pipeline: str, n: int, seed: int, frame: pd.DataFrame | None) -> tuple[Any, float]:
    start = time.perf_counter()
    sample = laws.draw_law(laws.PIPELINES[pipeline].law, n, seed) if frame is None else frame
    return laws.fit(pipeline, sample, seed), start


def _estimate(result: Any) -> dict[str, float]:
    estimate = result.estimates[laws.estimand(result)]
    return {"psi": float(estimate.psi), "se": float(estimate.std_error)}


def _balance_reading(check: Any) -> dict[str, Any]:
    values = dict(check.values)
    tails = {key: value for key, value in values.items() if key.startswith("tail_index")}
    warned = any(np.isfinite(v) and v < dc.BALANCE_TAIL_INDEX for v in tails.values())
    return {
        "flagged": bool(check.flagged),
        "max_abs_z": float(values.get("max_abs_z", np.nan)),
        "critical": float(values.get("critical", np.nan)),
        "tail_warning": bool(warned),
        "status": check.status,
    }


def restricted_basis(x: np.ndarray, indicator: list[bool]) -> Any:
    """The coverage basis of the declared ``W_g`` alone, fixed on the sample's ``x``.

    The default basis built on ``x`` without ``W2``, as a map of the full regressor set; it reads
    ``x`` only, never the PITs, so the null stays exact (control C2).
    """
    kept = [j for j in range(x.shape[1]) if j != W2_COLUMN]
    basis = dc.coverage_basis(x[:, kept], [indicator[j] for j in kept])
    return lambda rows: basis.transform(np.asarray(rows, dtype=float)[:, kept])


def _intercept(rows: np.ndarray) -> np.ndarray:
    return np.ones((len(rows), 1))


def density_sample(
    pipeline: str,
    n: int,
    seed: int,
    *,
    tool_seed: int,
    frame: pd.DataFrame | None = None,
) -> dict[str, Any]:
    """Cells B1 and B2 on one density-route fit: the coverage tests and the balance check.

    The coverage test runs three times on the same out-of-fold PITs: with the default basis
    (the tool), the intercept-only basis (C1) and the restricted basis (C2).
    """
    result, start = _fit(pipeline, n, seed, frame)
    x = np.asarray(result.data.covariates, dtype=float)
    flags = [bool(np.isin(np.unique(x[:, j]), (0.0, 1.0)).all()) for j in range(x.shape[1])]
    tool = _learners(result, tool_seed, checks=("density", "ratio_balance"))
    density, balance = tool["density"], tool["ratio_balance"]
    controls = {}
    for name, basis in (("intercept", _intercept), ("restricted", restricted_basis(x, flags))):
        check = _learners(result, tool_seed, checks=("density",), coverage_basis=basis)["density"]
        controls[name] = bool(check.flagged)
    values = dict(density.values)
    return {
        "pipeline": pipeline,
        "n": n,
        "seed": seed,
        **_estimate(result),
        "flagged": bool(density.flagged),
        "status": density.status,
        "pvalue": float(values.get("coverage_pvalue[A]", np.nan)),
        "statistic": float(values.get("coverage_statistic[A]", np.nan)),
        "local": {k: float(v) for k, v in values.items() if k.startswith("local_pvalue")},
        "histogram": [float(values[k]) for k in sorted(values) if k.startswith("pit_bin_")],
        "intercept_flagged": controls["intercept"],
        "restricted_flagged": controls["restricted"],
        "balance": _balance_reading(balance),
        "seconds": time.perf_counter() - start,
    }


def balance_sample(
    pipeline: str,
    n: int,
    seed: int,
    *,
    tool_seed: int,
    frame: pd.DataFrame | None = None,
) -> dict[str, Any]:
    """Cell B2 on one classifier-route fit, with ``H`` on ``W_g`` alone (C4) on the same ratio."""
    from cleverly.validation import _learner_assessment as la

    result, start = _fit(pipeline, n, seed, frame)
    check = _learners(result, tool_seed, checks=("ratio_balance",))["ratio_balance"]
    components = []
    for name, ratio, columns, rows in la._balance_inputs(result, None):
        kept = [j for j, label in enumerate(columns.names) if "W2" not in label]
        narrowed = dc.BalanceColumns(
            tuple(columns.names[j] for j in kept), columns.left[:, kept], columns.right[:, kept]
        )
        components.append((name, ratio, narrowed, rows))
    narrow = dc.balance_test(components, weights=result.data.weights, cluster=result.data.cluster)
    return {
        "pipeline": pipeline,
        "n": n,
        "seed": seed,
        **_estimate(result),
        "balance": _balance_reading(check),
        "narrow_flagged": bool(narrow.flagged),
        "seconds": time.perf_counter() - start,
    }


def _oracle_columns(frame: pd.DataFrame, covariates: tuple[str, ...], *, right_at_a: bool) -> Any:
    a = frame["A"].to_numpy(dtype=float)
    x = frame.loc[:, list(covariates)].to_numpy(dtype=float)
    flags = [name.startswith("B") for name in covariates]
    assigned = a if right_at_a else a + laws.DELTA
    return dc.balance_columns({"A": (a, assigned)}, x, list(covariates), flags)


def oracle_coverage(law: str, n: int, seed: int, test_seed: int) -> dict[str, Any]:
    """The coverage test on the true conditional CDF (G1, G7) and the all-rows null (C5)."""
    frame = laws.draw_law(law, n, seed)
    covariates = laws.covariates_of(law)
    u = laws.oracle_pit(law, frame)
    x = frame.loc[:, list(covariates)].to_numpy(dtype=float)
    flags = [name.startswith("B") for name in covariates]
    rng = np.random.default_rng(test_seed)
    if law == "D1-C":
        rows = dc.one_row_per_cluster(frame["c"].to_numpy(), rng)
        clustered = dc.coverage_test(u[rows], x[rows], flags, rng)
        every = dc.coverage_test(u, x, flags, rng)
        return {
            "law": law,
            "seed": seed,
            "rejected": bool(clustered.rejected),
            "pvalue": clustered.pvalue,
            "all_rows_rejected": bool(every.rejected),
        }
    test = dc.coverage_test(u, x, flags, rng)
    return {"law": law, "seed": seed, "rejected": bool(test.rejected), "pvalue": test.pvalue}


def oracle_balance(law: str, n: int, seed: int) -> dict[str, Any]:
    """The balance test on the true ratio (G3, G8), with controls C3 and C6."""
    frame = laws.draw_law(law, n, seed)
    covariates = laws.covariates_of(law)
    ratio = laws.oracle_ratio(law, frame)
    columns = _oracle_columns(frame, covariates, right_at_a=False)
    if law == "D1-C":
        cluster = frame["c"].to_numpy()
        sandwich = dc.balance_test([("shift", ratio, columns, None)], cluster=cluster)
        rows = dc.balance_test([("shift", ratio, columns, None)])
        return {
            "law": law,
            "seed": seed,
            "flagged": bool(sandwich.flagged),
            "row_sandwich_flagged": bool(rows.flagged),
        }
    test = dc.balance_test([("shift", ratio, columns, None)])
    wrong = _oracle_columns(frame, covariates, right_at_a=True)
    mutated = dc.balance_test([("shift", ratio, wrong, None)])
    return {
        "law": law,
        "seed": seed,
        "flagged": bool(test.flagged),
        "right_at_a_flagged": bool(mutated.flagged),
    }


def ladder_sample(
    pipeline: str, n: int, seed: int, *, tool_seed: int, frame: pd.DataFrame | None = None
) -> dict[str, Any]:
    """Cells B3 to B5 on one data set: ``rho`` at each rung, and the scaled-SE check (G5').

    ``seed`` draws the data set and fits it; ``tool_seed`` is the ladder's own
    ``random_state``, so the subsamples never reuse the fit's stream.
    """
    from cleverly.validation import refute
    from cleverly.validation._readings import subset_reading
    from tests.studies._learner_assessment_cells import _rung_readings

    result, start = _fit(pipeline, n, seed, frame)
    name = laws.estimand(result)
    clustered = laws.PIPELINES[pipeline].law == "D1-C"
    # D1-C reads the top rung only: its small rung would hold 40 of the 200 clusters.
    fractions = LADDER[:1] if clustered else LADDER
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        test = refute(
            result,
            estimand=name,
            tests=("subset",),
            subset_fraction=fractions,
            n_replicates=LADDER_REFITS,
            random_state=tool_seed,
        ).tests[0]
    parsed = _rung_readings(test.extras)
    # The reading labels each rung to three significant digits (0.2005 reads "0.201"), so each
    # declared fraction takes the nearest label.
    rungs = {
        fraction: parsed[min(parsed, key=lambda label: abs(label - fraction))]
        for fraction in fractions
        if parsed and min(abs(label - fraction) for label in parsed) < 1e-3
    }
    std_error = float(result.estimates[name].std_error)
    units = n // laws.CLUSTER_SIZE if clustered else n
    top = max(rungs)
    size = int(min(units, max(20, int(top * units))))
    scaled = subset_reading(
        np.asarray(test.values), std_error=SE_SCALE * std_error, n=units, m=size
    )
    return {
        "pipeline": pipeline,
        "n": n,
        "seed": seed,
        "tool_seed": tool_seed,
        "rungs": {f"{fraction:g}": values for fraction, values in rungs.items()},
        "std_error": std_error,
        "scaled_top_rho": float(scaled.rho),
        "seconds": time.perf_counter() - start,
    }


def drift_sample(
    pipeline: str, n: int, seed: int, *, tool_seed: int, frame: pd.DataFrame | None = None
) -> dict[str, Any]:
    """Cell B3's drift readings on one data set, with the base fit."""
    result, start = _fit(pipeline, n, seed, frame)
    check = _learners(result, tool_seed, checks=("drift",))["drift"]
    return {
        "pipeline": pipeline,
        "n": n,
        "seed": seed,
        **_estimate(result),
        "flagged": check.flagged,
        "values": dict(check.values),
        "refits": check.refits,
        "seconds": time.perf_counter() - start,
    }


def observation_readings(
    pipeline: str, n: int, seed: int, *, tool_seed: int, frame: pd.DataFrame | None = None
) -> dict[str, Any]:
    """Cell B5's printed readings on one in-sample D1-M fit: drift and the overfit gap.

    The overfit gap's cross-fitted refit of a dose fit with missing outcomes is refused by the
    estimator (R-B9), so the reading records whether the check said so with no refit.
    """
    result, start = _fit(pipeline, n, seed, frame)
    tool = _learners(result, tool_seed, checks=("drift", "overfit_gap"))
    drift, gap = tool["drift"], tool["overfit_gap"]
    return {
        "delta_half": float(drift.values.get("delta_0.5", np.nan)),
        "halfwidth_half": float(drift.values.get("halfwidth_0.5", np.nan)),
        "drift_flagged": drift.flagged,
        "overfit_refused": bool(gap.status == "refused" and gap.refits == 0),
        "overfit_reading": gap.reading,
        "seconds": time.perf_counter() - start,
    }


def direct_sample(
    pipeline: str, n: int, seed: int, *, frame: pd.DataFrame | None = None
) -> dict[str, float]:
    """One direct-simulation draw: the estimate and reported SE on a fresh sample."""
    result, start = _fit(pipeline, n, seed, frame)
    return {**_estimate(result), "seconds": time.perf_counter() - start}


def tail_sample(scale: float | None, n: int, seed: int) -> dict[str, Any]:
    """The tail-index warning and the balance flag on a true ratio.

    ``scale=None`` reads D1's shift ratio on D1. A number reads ``Scale(scale)`` on
    ``A ~ N(0.5 W1, 1)`` with ``W1`` the one covariate: the policy ``d(a) = scale a`` has ratio
    ``phi(a / s - mu) / (s phi(a - mu))`` and tail index ``s^2 / (s^2 - 1)``.
    """
    if scale is None:
        frame = laws.draw_law("D1", n, seed)
        ratio = laws.oracle_ratio("D1", frame)
        columns = _oracle_columns(frame, laws.COVARIATES, right_at_a=False)
    else:
        rng = np.random.default_rng(seed)
        w = rng.standard_normal(n)
        mu = 0.5 * w
        a = mu + rng.standard_normal(n)
        ratio = np.exp(-0.5 * (a / scale - mu) ** 2 + 0.5 * (a - mu) ** 2) / scale
        columns = dc.balance_columns({"A": (a, scale * a)}, w[:, None], ["W1"], [False])
    test = dc.balance_test([("policy", ratio, columns, None)])
    index = test.tail_index.get("policy")
    return {
        "flagged": bool(test.flagged),
        "warned": bool(index is not None and index < dc.BALANCE_TAIL_INDEX),
    }


__all__ = [
    "LADDER",
    "LADDER_REFITS",
    "SE_SCALE",
    "balance_sample",
    "density_sample",
    "direct_sample",
    "drift_sample",
    "ladder_sample",
    "observation_readings",
    "oracle_balance",
    "oracle_coverage",
    "restricted_basis",
    "tail_sample",
]
