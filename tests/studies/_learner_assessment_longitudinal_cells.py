"""One sample of each cell of the X130 Part C study (``learner-assessment-longitudinal``).

Plan-C section 5.3 (X130 rev C4, plans repository). Each function runs the tool under test on
one sample and returns plain numbers, so the study's runner can pool them and a smoke can time
them:

- :func:`history_sample`, cell C1: the history test and the calibration check of one LC fit
  through ``learners()``, with the own-input basis (K1) and the intercept-only basis (K2) on the
  same fit, the residual statistic's ``S / S*``, and the randomized-PIT alternative.
- :func:`history_oracle`, cell C1: the history test of LC's six node models on their true
  probabilities (G1).
- :func:`slope_sample`, cell C2: the sequential-regression slopes of one fit, and
  :func:`recalibration_sample`, K3's companion fit on an independent draw.
- :func:`density_sample` and :func:`balance_sample`, cell C3: the coverage tests of one LM
  density-route fit (with K4's basis) and the balance check of one LM fit (with K5's columns).
- :func:`coverage_oracle` and :func:`balance_oracle`, cell C3: the tests on LM's true PITs and
  ratios (G6, G8), with K6's right side read at ``h(A, H)``.
- :func:`ladder_sample`, cell C4: the subsample ladder's 0.7 rung and G10' on the same refits.
- :func:`drift_sample`, cell C5: the drift check's readings.
- :func:`direct_sample`: one direct-simulation draw.
"""

from __future__ import annotations

import time
import warnings
from collections.abc import Mapping
from typing import Any

import numpy as np
import pandas as pd

from cleverly.validation import _density_checks as dc
from tests.studies import _learner_assessment_longitudinal_laws as laws

#: Refits of the ladder's one rung.
LADDER_REFITS = 120
#: The ladder's rung at ``n = 1000``.
LADDER = (0.7,)
#: The SE scale of G10'.
SE_SCALE = 0.8
#: The unadjusted level of G1 and G6's per-node counts.
NODE_LEVEL = 0.05
#: The node of G1 (LC treatment) and G6 (LM coverage).
G1_NODE = "treatment[t=2]"
G6_NODE = 2


def _indicators(x: np.ndarray) -> list[bool]:
    from cleverly.validation._learner_assessment import _indicator_flags

    return list(_indicator_flags(x)) if x.size else []


def _learners(result: Any, seed: int, **options: Any) -> Any:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return result.diagnostics.learners(random_state=seed, **options)


def _fit(pipeline: str, n: int, seed: int, frame: pd.DataFrame | None = None) -> Any:
    sample = laws.draw(laws.PIPELINES[pipeline].law, n, seed) if frame is None else frame
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return laws.fit(pipeline, sample, seed)


def _estimate(pipeline: str, result: Any) -> dict[str, float]:
    estimate = result.estimates[laws.estimand(pipeline, result)]
    return {"psi": float(estimate.psi), "se": float(estimate.std_error)}


def _history_reading(check: Any) -> dict[str, Any]:
    values = dict(check.values)
    return {
        "status": check.status,
        "flagged": bool(check.flagged),
        "adjusted": {
            key[len("history_adjusted[") : -1]: float(v)
            for key, v in values.items()
            if key.startswith("history_adjusted[")
        },
        "ratio": {
            key[len("history_ratio[") : -1]: float(v)
            for key, v in values.items()
            if key.startswith("history_ratio[")
        },
        "draws": {
            key[len("history_draws[") : -1]: float(v)
            for key, v in values.items()
            if key.startswith("history_draws[")
        },
    }


def _slope_reading(check: Any) -> dict[str, Any]:
    """Each tested slope and SE, and whether any sequential-regression slope is flagged."""
    from cleverly.validation.nuisance import _critical_value

    values = dict(check.values)
    slopes = {k[: -len("_slope")]: float(v) for k, v in values.items() if k.endswith("_slope")}
    ses = {k[: -len("_slope_se")]: float(v) for k, v in values.items() if k.endswith("_slope_se")}
    # The family the check tests in: the slopes and the inverse-weight members together
    # (X132), read from the check rather than recounted.
    family = int(values.get("family_size", len(slopes)))
    critical = float(_critical_value(family)) if slopes else float("nan")

    def flagged(names: list[str]) -> bool:
        return any(abs(slopes[name] - 1.0) > critical * ses[name] for name in names)

    regression = [name for name in slopes if name.startswith("regression")]
    mechanism = [name for name in slopes if not name.startswith("regression")]
    return {
        "slopes": slopes,
        "ses": ses,
        "family": family,
        "critical": critical,
        "regression_flagged": flagged(regression),
        "mechanism_flagged": flagged(mechanism),
    }


def randomized_pit(labels: np.ndarray, probability: np.ndarray, rng: np.random.Generator) -> Any:
    """The randomized PIT of a binary label: uniform on its CDF jump (5.4's alternative)."""
    p1 = np.asarray(probability, dtype=float)
    u = rng.random(labels.size)
    return np.where(labels == 1, (1.0 - p1) + u * p1, u * (1.0 - p1))


def _pit_alternative(result: Any, rng: np.random.Generator) -> dict[str, float]:
    from cleverly.validation import _learner_longitudinal as ll

    found = {}
    for model in ll.node_models(result):
        if model.omission is not None or model.probabilities is None:
            continue
        if model.probabilities.shape[1] != 2:
            continue
        assert model.labels is not None and model.x is not None
        rows = model.rows
        x = model.x[rows]
        u = randomized_pit(model.labels[rows], model.probabilities[rows, 1], rng)
        found[model.name] = float(dc.coverage_test(u, x, _indicators(x), rng).pvalue)
    return found


def history_sample(pipeline: str, n: int, seed: int, *, tool_seed: int) -> dict[str, Any]:
    """Cell C1 on one data set (and C2 on P-ok and P-gSL, whose calibration it reads)."""
    start = time.process_time()
    result = _fit(pipeline, n, seed)
    tool = _learners(result, tool_seed, checks=("history", "calibration"))
    row: dict[str, Any] = {
        **_estimate(pipeline, result),
        "history": _history_reading(tool["history"]),
        "calibration": _slope_reading(tool["calibration"]),
        "pit_alternative": _pit_alternative(result, np.random.default_rng(tool_seed + 1)),
    }
    if pipeline == "P-gdrop":
        own = laws.own_input_basis(laws.dropped_index)
        for name, basis in (("K1", own), ("K2", laws.intercept_basis)):
            check = _learners(result, tool_seed, checks=("history",), history_basis=basis)
            row[name] = _history_reading(check["history"])
    row["cpu_seconds"] = time.process_time() - start
    return row


def _lc_oracle_models(frame: pd.DataFrame) -> dict[str, dict[str, Any]]:
    models = {}
    for t in range(1, laws.LC_NODES + 1):
        models[f"treatment[t={t}]"] = laws.lc_oracle_node(frame, t, "treatment")
        models[f"censoring[t={t}]"] = laws.lc_oracle_node(frame, t, "censoring")
    return models


def history_oracle(n: int, seed: int, *, tool_seed: int) -> dict[str, Any]:
    """Cell C1's oracle: the six node models on their true probabilities (G1)."""
    start = time.process_time()
    frame = laws.draw("LC", n, seed)
    models = _lc_oracle_models(frame)
    draws = dc.family_draws(len(models))
    rng = np.random.default_rng(tool_seed)
    pvalues, ratios = {}, {}
    for name, model in models.items():
        x = model["x"]
        test = dc.history_test(
            model["labels"], model["probabilities"], x, _indicators(x), rng, draws=draws
        )
        pvalues[name] = test.pvalue
        ratios[name] = test.statistic / test.null_mean if test.null_mean > 0 else float("nan")
    return {
        "pvalues": pvalues,
        "ratio": ratios,
        "node_rejected": bool(pvalues[G1_NODE] <= NODE_LEVEL),
        "family_rejected": bool(min(pvalues.values()) * len(pvalues) <= NODE_LEVEL),
        "draws": draws,
        "cpu_seconds": time.process_time() - start,
    }


def slope_sample(pipeline: str, n: int, seed: int, *, tool_seed: int) -> dict[str, Any]:
    """Cell C2 on one data set: the sequential-regression slopes."""
    start = time.process_time()
    result = _fit(pipeline, n, seed)
    tool = _learners(result, tool_seed, checks=("calibration",))
    return {
        **_estimate(pipeline, result),
        "calibration": _slope_reading(tool["calibration"]),
        "cpu_seconds": time.process_time() - start,
    }


def recalibration_sample(n: int, seed: int) -> dict[str, Any]:
    """K3's companion: P-overfit on an independent LC draw (stream ``k3``), its per-node slopes.

    A linear recalibration ``a_k + b p`` with one intercept per fold divides the study fit's
    slope and SE by ``b``, so K3 reads the study rows' slopes against these ``b``.
    """
    start = time.process_time()
    result = _fit("P-overfit", n, seed)
    tool = _learners(result, seed, checks=("calibration",))
    reading = _slope_reading(tool["calibration"])
    return {"b": reading["slopes"], "cpu_seconds": time.process_time() - start}


def k3_flagged(row: Mapping[str, Any], companion: Mapping[str, Any]) -> bool:
    """K3: whether the recalibrated P-overfit fit still flags a sequential-regression slope."""
    calibration = row["calibration"]
    critical = float(calibration["critical"])
    for name, slope in calibration["slopes"].items():
        if not name.startswith("regression"):
            continue
        b = float(companion["b"].get(name, np.nan))
        if not np.isfinite(b) or b == 0.0:
            continue
        if abs(slope / b - 1.0) > critical * calibration["ses"][name] / abs(b):
            return True
    return False


def _lm_reduced(x: np.ndarray) -> np.ndarray:
    """The LM history window less ``L2`` at node 2 (``[W1, W2, L2, A1]``)."""
    return np.delete(x, 2, axis=1) if x.shape[1] == 4 else x


class RestrictedBasis:
    """K4: the default coverage basis built on the reduced density's inputs alone.

    The basis is fixed on each node's sample (the first call at a design width) and then maps
    any rows of that width, so the local tests' points read the same knots. It reads ``x``
    only, never the PITs, so the null stays exact.
    """

    def __init__(self) -> None:
        self.fixed: dict[int, Any] = {}

    def __call__(self, x: np.ndarray) -> np.ndarray:
        matrix = np.asarray(x, dtype=float)
        width = matrix.shape[1]
        if width not in self.fixed:
            reduced = _lm_reduced(matrix)
            self.fixed[width] = dc.coverage_basis(reduced, _indicators(reduced)).transform
        return np.asarray(self.fixed[width](_lm_reduced(matrix)), dtype=float)


def density_sample(pipeline: str, n: int, seed: int, *, tool_seed: int) -> dict[str, Any]:
    """Cell C3, density route: the coverage tests (and K4 on P-ddrop), with the balance of
    P-dok's density-route ratios."""
    start = time.process_time()
    result = _fit(pipeline, n, seed)
    tool = _learners(result, tool_seed, checks=("density", "ratio_balance"))
    density, balance = tool["density"], tool["ratio_balance"]
    row: dict[str, Any] = {
        **_estimate(pipeline, result),
        "flagged": bool(density.flagged),
        "values": {k: float(v) for k, v in density.values.items()},
        "balance_flagged": bool(balance.flagged),
        "balance_values": {k: float(v) for k, v in balance.values.items()},
        "detail": list(density.detail),
    }
    if pipeline == "P-ddrop":
        check = _learners(result, tool_seed, checks=("density",), coverage_basis=RestrictedBasis())
        row["K4"] = bool(check["density"].flagged)
    row["cpu_seconds"] = time.process_time() - start
    return row


def node_balance(result: Any, *, reduced: bool) -> Any:
    """The per-node balance test of one LM fit, on the full or (K5) reduced window."""
    from cleverly.validation import _learner_longitudinal as ll

    components = []
    data = result.data
    for name, ratio, columns, rows in ll.balance_components(result):
        if reduced:
            t = int(name.rsplit("t=", 1)[1])
            window = _lm_reduced(np.asarray(data.history_design(t), dtype=float))
            observed = np.asarray(data.node_codes(t), dtype=float)
            plan = next(p for p in ll._plans(result) if name.startswith(p.label))
            assigned = np.asarray(plan.carry_targets(t)[0], dtype=float)
            built = dc.balance_columns(
                {f"A{t}": (observed[rows], assigned[rows])},
                window[rows],
                [f"H{j}" for j in range(window.shape[1])],
                _indicators(window[rows]),
            )
            left = np.zeros((data.n, built.left.shape[1]))
            right = np.zeros((data.n, built.right.shape[1]))
            left[rows], right[rows] = built.left, built.right
            columns = dc.BalanceColumns(built.names, left, right)
        components.append((name, ratio, columns, rows))
    return dc.balance_test(components)


def balance_sample(pipeline: str, n: int, seed: int, *, tool_seed: int) -> dict[str, Any]:
    """Cell C3, classifier route: the balance check (and K5 on P-rdrop)."""
    start = time.process_time()
    result = _fit(pipeline, n, seed)
    check = _learners(result, tool_seed, checks=("ratio_balance",))["ratio_balance"]
    row: dict[str, Any] = {
        **_estimate(pipeline, result),
        "flagged": bool(check.flagged),
        "values": {k: float(v) for k, v in check.values.items()},
    }
    if pipeline == "P-rdrop":
        row["K5"] = bool(node_balance(result, reduced=True).flagged)
    row["cpu_seconds"] = time.process_time() - start
    return row


def coverage_oracle(n: int, seed: int, *, tool_seed: int) -> dict[str, Any]:
    """Cell C3's coverage oracle: LM's true PITs at both nodes (G6)."""
    start = time.process_time()
    frame = laws.draw("LM", n, seed)
    rng = np.random.default_rng(tool_seed)
    draws = dc.family_draws(laws.LM_NODES)
    pvalues = {}
    for t in range(1, laws.LM_NODES + 1):
        x = laws.lm_history(frame, t)
        u = laws.lm_oracle_pit(frame, t)
        pvalues[t] = float(dc.coverage_test(u, x, _indicators(x), rng, draws=draws).pvalue)
    return {
        "pvalues": {str(t): p for t, p in pvalues.items()},
        "node_rejected": bool(pvalues[G6_NODE] <= NODE_LEVEL),
        "family_rejected": bool(min(pvalues.values()) * len(pvalues) <= NODE_LEVEL),
        "cpu_seconds": time.process_time() - start,
    }


def _oracle_balance_components(frame: pd.DataFrame, *, right_at_a: bool) -> list[Any]:
    components = []
    for t in range(1, laws.LM_NODES + 1):
        x = laws.lm_history(frame, t)
        a = frame[f"A{t}"].to_numpy(dtype=float)
        assigned = a if right_at_a else a + laws.LM_SHIFT
        columns = dc.balance_columns(
            {f"A{t}": (a, assigned)}, x, [f"H{j}" for j in range(x.shape[1])], _indicators(x)
        )
        components.append((f"shift t={t}", laws.lm_oracle_ratio(frame, t), columns, None))
    return components


def balance_oracle(n: int, seed: int) -> dict[str, Any]:
    """Cell C3's balance oracle: LM's true ratios at both nodes (G8), and K6."""
    start = time.process_time()
    frame = laws.draw("LM", n, seed)
    test = dc.balance_test(_oracle_balance_components(frame, right_at_a=False))
    mutated = dc.balance_test(_oracle_balance_components(frame, right_at_a=True))
    return {
        "flagged": bool(test.flagged),
        "right_at_a_flagged": bool(mutated.flagged),
        "cpu_seconds": time.process_time() - start,
    }


def ladder_sample(pipeline: str, n: int, seed: int, *, tool_seed: int) -> dict[str, Any]:
    """Cell C4 on one data set: ``rho`` at the 0.7 rung, and G10' on the same refits."""
    from cleverly.validation import refute
    from cleverly.validation._readings import subset_reading
    from tests.studies._learner_assessment_cells import _rung_readings

    start = time.process_time()
    result = _fit(pipeline, n, seed)
    name = laws.estimand(pipeline, result)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        test = refute(
            result,
            estimand=name,
            tests=("subset",),
            subset_fraction=LADDER,
            n_replicates=LADDER_REFITS,
            random_state=tool_seed,
        ).tests[0]
    parsed = _rung_readings(test.extras)
    rung = parsed[min(parsed, key=lambda label: abs(label - LADDER[0]))] if parsed else {}
    std_error = float(result.estimates[name].std_error)
    size = int(min(n, max(20, int(LADDER[0] * n))))
    values = np.asarray(test.values, dtype=float)
    honest = subset_reading(values, std_error=std_error, n=n, m=size)
    scaled = subset_reading(values, std_error=SE_SCALE * std_error, n=n, m=size)
    return {
        **_estimate(pipeline, result),
        "rung": rung,
        "rho": float(honest.rho),
        "scaled_rho": float(scaled.rho),
        "cpu_seconds": time.process_time() - start,
    }


def drift_sample(pipeline: str, n: int, seed: int, *, tool_seed: int) -> dict[str, Any]:
    """Cell C5's drift readings on one data set."""
    start = time.process_time()
    result = _fit(pipeline, n, seed)
    check = _learners(result, tool_seed, checks=("drift",))["drift"]
    return {
        **_estimate(pipeline, result),
        "status": check.status,
        "flagged": check.flagged,
        "values": {k: float(v) for k, v in check.values.items()},
        "refits": check.refits,
        "detail": list(check.detail),
        "cpu_seconds": time.process_time() - start,
    }


def direct_sample(pipeline: str, n: int, seed: int) -> dict[str, float]:
    """One direct-simulation draw: the estimate and reported SE on a fresh sample."""
    start = time.process_time()
    result = _fit(pipeline, n, seed)
    return {**_estimate(pipeline, result), "cpu_seconds": time.process_time() - start}


def primary_sample(n: int, seed: int) -> dict[str, float]:
    """The primary phase: P-ok's ``always`` against ``never`` on one LC draw."""
    start = time.process_time()
    result = _fit("P-ok", n, seed)
    estimate = result.contrast(
        lambda v: float(v[0] - v[1]), ["ey_regimen[always]", "ey_regimen[never]"]
    )
    return {
        "psi": float(estimate.psi),
        "se": float(estimate.std_error),
        "cpu_seconds": time.process_time() - start,
    }
