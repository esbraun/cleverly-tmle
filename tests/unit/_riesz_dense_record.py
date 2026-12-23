"""Write the golden records of the dense direct-representer solver (X141 part 2).

Run once with cleverly-tmle main ``f1be1d38`` on the path, before the streamed solver landed::

    PYTHONPATH=<main checkout>/src:. python -m tests.unit._riesz_dense_record

It fits every fixture of :mod:`tests.unit._riesz_stream_fixtures` with main's
``fit_direct`` and writes ``_riesz_dense_golden.npz`` beside this file.
``test_riesz_streamed.py`` checks :mod:`tests.unit._riesz_dense` against it with rounding
bounds and checks the policy-theorem sweep count against the live first eligible stop.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from tests.unit._riesz_stream_fixtures import fixtures

GOLDEN = Path(__file__).with_name("_riesz_dense_golden.npz")

#: The ``DirectFit`` fields recorded.
FIELDS = (
    "scales",
    "rho",
    "c1",
    "level",
    "passes",
    "sweeps",
    "converged",
    "selection_converged",
    "losses",
    "inner_sizes",
)


def record(fit_direct: object) -> dict[str, np.ndarray]:
    """Every fixture's fit by ``fit_direct``, flattened to arrays keyed ``<fixture>/<field>``."""
    out: dict[str, np.ndarray] = {}
    for name, fixture in fixtures().items():
        fit = fit_direct(  # type: ignore[operator]
            fixture.observed,
            fixture.intervened,
            fixture.weights,
            fixture.units,
            low=fixture.low,
            **fixture.kwargs(),
        )
        for field in FIELDS:
            out[f"{name}/{field}"] = np.asarray(getattr(fit, field))
        out[f"{name}/inner_folds"] = np.asarray([] if fit.inner_folds is None else fit.inner_folds)
        alpha = (fixture.observed / fit.scales) @ fit.rho
        out[f"{name}/alpha"] = alpha
        out[f"{name}/alpha_star"] = (fixture.intervened / fit.scales) @ fit.rho
    return out


if __name__ == "__main__":
    from cleverly.riesz.min_distance import fit_direct

    np.savez_compressed(GOLDEN, **record(fit_direct))
    print(f"wrote {GOLDEN}")
