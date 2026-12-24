"""Study-specific inference scales, package limits and leverage decomposition."""

from __future__ import annotations

import math
from typing import Any

import numpy as np

from cleverly._inference_status import SPARSE_ARM_STATUS
from cleverly.exceptions import DataError
from cleverly.inference import interval_reference, reference_quantile
from tests.studies import omitted_variable_bound_plugin as ovb
from tests.studies.evidence.schema import reported_inference

from .records import OVB, Record, parity, require


def curve_variance(curve: np.ndarray) -> float:
    return float(np.var(curve, ddof=1) / len(curve))


def reading(estimate: Any, truth: float) -> Record:
    """Read a log ratio's SE directly and check it against its inference curve."""
    se, low, high = reported_inference(estimate)
    ratio = estimate.name.split("[")[0] in ("rr", "or")
    require((estimate.scale == "ratio") == ratio, "target scale")
    point = float(estimate.psi)
    if ratio:
        parity(float(estimate.log_psi), math.log(point), "ratio center")
    leverage = estimate.leverage
    factor = (
        float(leverage.multiplier) if leverage is not None and leverage.scales_variance else 1.0
    )
    pre = curve_variance(estimate.influence_curve)
    parity(se, math.sqrt(pre * factor), "reported SE on inference scale")
    calibration = estimate.propensity_calibration
    ref = interval_reference(estimate, margin=estimate.residual_margin)
    components: Record = {}
    if ref.interval_scale == "mover":
        parts = dict(zip(("minuend", "subtrahend"), estimate.components, strict=True))
        dfs = {k: estimate._mover_arm_df(v) for k, v in parts.items()}
        components = {
            "component_df": dfs,
            "component_criticals": {
                k: reference_quantile(estimate.alpha, df) for k, df in dfs.items()
            },
        }
    return {
        "estimate": math.log(point) if ratio else point,
        "truth": math.log(truth) if ratio else truth,
        "natural_estimate": point,
        "natural_truth": truth,
        "inference_scale": "log" if ratio else "identity",
        "coverage": bool(low <= truth <= high),
        "lower": low,
        "upper": high,
        "se": se,
        "log_se": math.log(se),
        "pre_variance": pre,
        "pre_se": math.sqrt(pre),
        "multiplier": math.sqrt(factor),
        "variance_factor": factor,
        "critical": None if components else reference_quantile(estimate.alpha, ref.df),
        "interval_scale": ref.interval_scale,
        "df": ref.df,
        "acceleration": ref.acceleration,
        "margin": float(estimate.residual_margin),
        "calibration_shift": None if calibration is None else float(calibration.shift),
        "max_weight_ratio": None if calibration is None else float(calibration.max_weight_ratio),
        "factor_count": None if leverage is None else float(leverage.factor_count),
        "label_count": None if leverage is None else float(leverage.label_count),
        "status": estimate.inference,
        "supported": bool(estimate.supplies_inference and estimate.inference != SPARSE_ARM_STATUS),
        "refusal": None,
        **components,
    }


def bounds(result: Any, truths: dict[str, float], token: str, base: Record) -> Record:
    """Keep the two signed curves, and account only for declared study refusals."""
    try:
        values = ovb.parameter_rows(result, OVB, token)
    except DataError as exc:
        key = ovb.refusal_key(str(exc))
        if (
            key not in ovb.REFUSAL_KEYS
            or str(exc) != f"the plug-in bound of {token!r} refused: {key}"
        ):
            raise
        return {
            f"{token}_{end}": {
                "refusal": key,
                "supported": False,
                **dict.fromkeys(
                    ("estimate", "coverage", "se", "pre_se", "multiplier", "critical", "status")
                ),
            }
            for end in ovb.CLAIM_ROWS
        }

    module = ovb.omitted_variable_module
    package = module.omitted_variable_bounds(
        result, token, cf_y=ovb.CF_Y, cf_d=ovb.CF_D, rho=ovb.RHO, nu2_estimator="plugin"
    )
    elements = module.sensitivity_elements(result, token, nu2_estimator="plugin")
    target = result[token]
    bias = np.asarray(elements.psi_max_bias) * package.confounding_strength
    rows: Record = {}
    for end, sign in (("lower", -1), ("upper", 1)):
        bound = values.bounds[end]
        point, se = bound.estimate, bound.std_error
        curve = target.influence_curve + sign * bias
        variance = curve_variance(curve)
        parity(se, math.sqrt(variance), f"{token}/{end}/full bound SE")
        reference = interval_reference(
            target,
            level=package.level,
            sided="one",
            psi=point,
            std_error=se * base["multiplier"],
            influence_curve=curve,
        )
        limit = float(getattr(package, "ci_" + end))
        parity(float(getattr(reference, end)), limit, "package one-sided limit")
        truth = float(truths[ovb.estimand_key(token, end)])
        half = ovb.TWO_SIDED * se
        rows[f"{token}_{end}"] = {
            "estimate": point,
            "truth": truth,
            "inference_scale": "identity",
            "natural_estimate": point,
            "natural_truth": truth,
            "coverage": bool(point - half <= truth <= point + half),
            "lower": point - half,
            "upper": point + half,
            "critical": float(ovb.TWO_SIDED),
            "se": se,
            "log_se": math.log(se),
            "pre_se": math.sqrt(variance),
            "pre_variance": variance,
            "multiplier": 1.0,
            "status": base["status"],
            "supported": base["supported"],
            "refusal": None,
            "package_limit": limit,
            "package_se": se * base["multiplier"],
            "package_df": reference.df,
            "package_critical": reference_quantile(2 * (1 - package.level), reference.df),
            "package_acceleration": reference.acceleration,
        }
    return rows
