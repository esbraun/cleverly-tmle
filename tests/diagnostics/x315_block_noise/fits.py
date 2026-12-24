"""Paired refits for the X315 development diagnostic. No registry seed lookups."""

from __future__ import annotations

from typing import Any
from unittest.mock import patch

import numpy as np

from cleverly.estimators import two_phase
from tests.studies import _case_control_known_prevalence_law as cc
from tests.studies import _two_phase_tmle_law as cohort
from tests.studies import canonical_multi_arm_tmle as multi
from tests.studies import multi_arm_common as common
from tests.studies import omitted_variable_bound_plugin as ovb

from .fits_laws import Sample, draw
from .fits_readings import bounds, reading
from .mechanism import override, selection
from .records import MULTI, OVB, PRIMARY, ROUTES, Record, components, parity, require, versions


def _same(a: Any, b: Any, name: str) -> None:
    np.testing.assert_allclose(a, b, atol=1e-10, rtol=1e-9, equal_nan=False, err_msg=name)


def check_weights(sample: Sample, weights: np.ndarray, sampling: np.ndarray | None) -> None:
    """Compare the engine's normalized weights to a construction from the design."""
    np.testing.assert_array_equal(weights > 0, sample.measured)
    if sampling is not None:
        expected = sample.measured.astype(float) / sampling
    elif "w" in sample.frame:
        y = sample.frame["Y"].to_numpy()
        expected = np.where(y == 1, 0.1 / (y == 1).sum(), 0.9 / (y == 0).sum())
        _same(sample.frame["w"].to_numpy(), expected, "case-control weights")
    else:
        expected = np.ones(len(sample.frame))
    _same(weights, expected / expected.mean(), "normalized design weights")


def check_invariants(current: Record, reference: Record) -> None:
    require(current.keys() == reference.keys(), "invariant keys")
    for key, value in current.items():
        if isinstance(value, np.ndarray):
            _same(value, reference[key], key)
        else:
            parity(value, reference[key], key)


def check_design_variance(before: np.ndarray, after: np.ndarray, case: np.ndarray) -> None:
    """The weighted input already carries n times each design row's probability."""
    expected = (
        sum(rows.sum() * np.var(before[rows], ddof=1) for rows in (case, ~case)) / len(case) ** 2
    )
    _same(np.var(after, ddof=1) / len(case), expected, "design-I conditional variance")


def _fit(route: str, sample: Sample, seed: int, stable: Record) -> tuple[Any, Record]:
    frame = sample.frame
    if route in ROUTES[3]:
        first = two_phase._first_pass

        def observe(engine: Any, data: Any) -> Any:
            require(not engine._calibrates_variance, "calibration enabled on first pass")
            fit = first(engine, data)
            for entry in two_phase._entries(fit.estimates):
                stable[f"first_curve/{entry}"] = two_phase._curve(fit.estimates, entry).copy()
            return fit

        with patch.object(two_phase, "_first_pass", observe):
            result, harness = cohort.fit(route, "case_cohort", frame, seed)
        require(bool(stable), "missing first pass")
        state = result.nuisance.design
        np.testing.assert_array_equal(state.phase_two, sample.measured)
        for name in ("initial", "sampling", "targets", "phase_one_fit"):
            stable[name] = np.asarray(getattr(state, name)).copy()
        stable["basis"] = state.basis
        stable["first_centers"] = result.extra["two_phase"]["first_pass"]
        controls = frame["Y"].to_numpy() == 0
        pi = frame["pi"].to_numpy()[controls]
        for key, values in (("initial", state.initial), ("tilted", state.sampling)):
            fitted = values[controls]
            ratio = fitted / pi
            harness[f"{key}_pi_rmse"] = float(np.sqrt(np.mean((fitted - pi) ** 2)))
            harness[f"{key}_pi_ratio_min"] = float(ratio.min())
            harness[f"{key}_pi_ratio_max"] = float(ratio.max())
        return result, harness
    if route == MULTI:
        return multi.fit_cleverly(frame, route), {}
    if route == OVB:
        return ovb.fit(frame, route), {}
    mapping = two_phase.case_control_estimates

    def check_mapping(estimates: Record, data: Any) -> Record:
        mapped = mapping(estimates, data)
        case = frame["Y"].to_numpy() == 1
        for name, estimate in estimates.items():
            check_design_variance(estimate.influence_curve, mapped[name].influence_curve, case)
        return mapped

    with patch.object(two_phase, "case_control_estimates", check_mapping):
        return cc.fit("case_control", route, frame, seed), {}


def _audit(route: str, result: Any, sample: Sample, trace: Any, stable: Record) -> Record:
    nuisance = result.nuisance
    prop = nuisance.propensity
    require(len(result.repeats) == 1 and not result.config.cross_fit, "unexpected folds or repeats")
    labels = tuple(result.data.arm_label(a) for a in prop.arms)
    require(labels == (common.LABELS if route == MULTI else (0, 1)), "propensity column order")
    weights = np.asarray(result.data.weights)
    check_weights(sample, weights, stable.get("sampling"))
    _same(trace.weights, weights, "calibration weights")
    _same(trace.raw, prop.values, "calibration rank")
    mask = sample.measured
    initial = nuisance.scaler.unscale_levels(
        np.column_stack([nuisance.outcome.arms[a] for a in prop.arms])
    )
    stable.update(
        weights=weights.copy(),
        raw=prop.values.copy(),
        initial_q=initial.copy(),
        centers={k: float(e.psi) for k, e in result.estimates.items()},
        g_bounds=result.config.g_bounds,
        conditional_bounds=result.config.g_bounds_conditional,
    )
    w = weights[mask]
    g = prop.values[mask]
    expected = sample.p[mask]
    observed = prop.columns_for(result.data.treatment)[mask]
    np.testing.assert_array_equal(
        np.asarray(labels)[observed], sample.frame.loc[mask, "A"].to_numpy()
    )
    truncated = prop.truncate(result.config.g_bounds)
    return {
        "n_measured": int(mask.sum()),
        "weight_min": float(w.min()),
        "weight_max": float(w.max()),
        "weight_ess": float(w.sum() ** 2 / (w @ w)),
        "weight_sum": float(w.sum()),
        "weight_zero": int((~mask).sum()),
        "g_min": float(g.min()),
        "p_min": float(expected.min()),
        "q_min": float(sample.q[mask].min()),
        "truncated_rows": int(truncated.units[mask].sum()),
        "conditional_truncated_rows": int(
            prop.truncate(result.config.g_bounds_conditional).units[mask].sum()
        ),
        "arms": {
            str(label): {
                "rows": int((observed == j).sum()),
                "g_rmse": float(np.sqrt(np.mean((g[:, j] - expected[:, j]) ** 2))),
                "outcome_rmse": float(
                    np.sqrt(np.mean((initial[mask, j] - sample.outcome[mask, j]) ** 2))
                ),
                "p_min": float(expected[:, j].min()),
                "g_min": float(g[:, j].min()),
            }
            for j, label in enumerate(labels)
        },
    }


def run_draw(
    law: int, data_seed: int, fit_seed: int, independent_seed: int | None, smoke: bool
) -> Record:
    """One draw shared by every route and every full refit of the law."""
    sample = draw(law, data_seed)
    output: Record = {}
    for route in ROUTES[law]:
        fits: Record = {}
        reference: Record = {}
        for variant in versions(route, smoke):
            stable: Record = {}
            with override(variant, sample.p, sample.q) as trace:
                result, harness = _fit(route, sample, fit_seed, stable)
            audit = _audit(route, result, sample, trace, stable)
            if not reference:
                reference = stable
            check_invariants(stable, reference)
            row = trace.record()
            row["nuisance"] = {**harness, **audit}
            if route == OVB:
                row["base"] = {
                    token: reading(result[token], 1.5) for token in ovb.BINARY_PARAMETERS
                }
                row["targets"] = {
                    key: value
                    for token, base in row["base"].items()
                    for key, value in bounds(result, sample.truth, token, base).items()
                }
            else:
                row["targets"] = {
                    name: reading(result[name], float(sample.truth[name]))
                    for name in components(route)
                }
            fits[variant] = row
        if route in ROUTES[3]:
            # Invariant across all settings, including the independent smoke replay.
            fits["20"]["second_pass_weights"] = reference["weights"].tolist()
        if route == PRIMARY:
            if independent_seed is None or independent_seed == data_seed:
                raise ValueError("independent design-I partition requires its own key")
            training = draw(law, independent_seed)
            p, i, w = sample.selection_inputs()
            for k in (20, 160):
                fits[str(k)]["selection"] = selection(
                    p, sample.q[:, 0], i, w, *training.selection_inputs(), k
                )
        if route == OVB:
            parity(fits["guarded"]["base"], fits[fits["guarded"]["branch"]]["base"], "guarded base")
            if smoke:
                parity(fits["override20"]["base"], fits["20"]["base"], "smoke base")
        output[route] = fits
    return output
