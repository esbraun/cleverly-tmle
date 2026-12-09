"""The ``repeats=1`` records of ``tests/unit/test_adaptive_iptw_repeats.py``.

:func:`golden_records` reads the floats and texts of every fit of
``tests/unit/test_adaptive_iptw_surface.py``: each estimate, two projections of its curve, the
targeting record and the planned fit count. ``tests/unit/_adaptive_iptw_repeats_golden.py``
holds them as recorded before ``repeats`` above 1 was admitted, and the test compares a fit of
today with them.

Regenerate only on a change that is meant to move a ``repeats=1`` fit::

    python -c "from tests.unit._adaptive_iptw_repeats_support import write_golden; write_golden()"
"""

from __future__ import annotations

import copy
import pprint
import warnings
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np

from tests.unit import _capability_sweep_support as sweep

#: The fits of ``tests/unit/test_adaptive_iptw_surface.py`` that hold one draw.
FITS: dict[str, Callable[[], Any]] = {
    "estimated": sweep.fit_iptw,
    "known": sweep.fit_iptw_known,
    "regime": sweep.fit_iptw_regime,
    "stochastic": sweep.fit_iptw_stochastic,
    "natural_course": sweep.fit_iptw_natural_course,
    "missing_outcome": sweep.fit_iptw_missing,
    "missing_treatment": sweep.fit_iptw_missing_treatment,
    "missing_treatment_crossfit": sweep.fit_iptw_missing_treatment_crossfit,
    "regime_missing": sweep.fit_iptw_regime_missing,
    "regime_missing_crossfit": sweep.fit_iptw_regime_missing_crossfit,
    "regime_missing_treatment_crossfit": sweep.fit_iptw_regime_missing_treatment_crossfit,
}

GOLDEN_PATH = Path(__file__).with_name("_adaptive_iptw_repeats_golden.py")


def fit(name: str) -> Any:
    """The fit ``name`` of :data:`FITS`, with its warnings silenced."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return FITS[name]()


def planned_fits(result: Any) -> int:
    """The planned learner fits of the estimator that made ``result``, on its prepared data."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return int(copy.copy(result.estimator)._plan_prepared(result.data).total_fits)


def numbers(result: Any) -> dict[str, float]:
    """The floats a record pins: each estimate, its curve, the targeting record, the plan."""
    probe = np.random.default_rng(0).normal(size=result.data.n)
    out: dict[str, float] = {}
    for name, estimate in result.estimates.items():
        curve = np.asarray(estimate.influence_curve, dtype=float)
        out[f"{name}|psi"] = float(estimate.psi)
        # The record predates the arm leverage correction (X151-F5), so it pins the standard
        # error of the curve, before the correction's multiplier.
        multiplier = 1.0 if estimate.leverage is None else estimate.leverage.multiplier
        out[f"{name}|se"] = float(estimate.plugin_std_error / np.sqrt(multiplier))
        out[f"{name}|square"] = float(np.mean(curve**2))
        out[f"{name}|probe"] = float(curve @ probe)
    record = result.extra["adaptive_iptw"]
    for key, value in record.untargeted.items():
        out[f"record|untargeted|{key}"] = float(value)
    for form in ("targeted", "one_step"):
        for key, (point, spread) in getattr(record, form).items():
            out[f"record|{form}|{key}|psi"] = float(point)
            out[f"record|{form}|{key}|se"] = float(spread)
    for key, steps in record.epsilon.items():
        out[f"record|epsilon|{key}"] = float(np.sum(steps))
    for key, value in record.score.items():
        out[f"record|score|{key}"] = float(value)
    out["record|rounds"] = float(record.rounds)
    out["plan|total_fits"] = float(planned_fits(result))
    return out


def texts(result: Any) -> dict[str, Any]:
    """The text a record pins: statuses, the record's labels and the fold digest."""
    record = result.extra["adaptive_iptw"]
    return {
        "inference": {name: str(value.inference) for name, value in result.estimates.items()},
        "describe": record.describe(),
        "keys": list(record.keys),
        "stop": record.stop,
        "regime_route": dict(record.regime_route),
        "constant_design": list(record.constant_design),
        "bound_active": {key: int(value) for key, value in record.bound_active.items()},
        "missing_data": record.missing_data,
        "fold_fingerprint": result.provenance.fold_fingerprint,
        "n_repeats": len(result.repeats),
    }


def golden_records() -> dict[str, dict[str, Any]]:
    """The record of every fit of :data:`FITS`."""
    out: dict[str, dict[str, Any]] = {}
    for name in FITS:
        result = fit(name)
        out[name] = {"numbers": numbers(result), "texts": texts(result)}
    return out


def write_golden(commit: str) -> None:
    """Write :func:`golden_records` to ``_adaptive_iptw_repeats_golden.py``, naming ``commit``."""
    body = pprint.pformat(golden_records(), width=96, sort_dicts=True)
    GOLDEN_PATH.write_text(
        '"""Records of ``repeats=1`` for ``tests/unit/test_adaptive_iptw_repeats.py``.\n\n'
        "Generated by ``tests.unit._adaptive_iptw_repeats_support.write_golden`` at "
        f"``{commit}``,\nbefore ``AdaptiveIPTW`` admitted ``repeats`` above 1.  Do not edit by "
        'hand.\n"""\n\nfrom typing import Any\n\n'
        f"GOLDEN: dict[str, dict[str, Any]] = {body}\n"
    )
