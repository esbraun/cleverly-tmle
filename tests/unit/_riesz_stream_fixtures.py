"""Fixtures of the direct representer's solver for the streamed-against-dense checks (X141 part 2).

Each fixture is the training rows of one outer fold as :func:`cleverly.riesz.direct.fit_point`
hands them to the solver: the default dictionary at the observed state (cell included) and at
the intervention state, weights that are not uniform and do not average one on the fold,
clusters larger than one, and under the appendix tuning the start columns. Every term the
solver reads is nonzero somewhere: a missing outcome puts the observation indicator in the cell,
the default dictionary repeats its cell column (so ``G`` is singular), and the appendix fixture
holds a categorical column
beside two continuous ones, so the start basis is no prefix of the main one.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from typing import Any

import numpy as np

from cleverly.riesz.dictionary import fit_dictionary
from cleverly.riesz.min_distance import low_size

__all__ = ["Fixture", "edge_fixtures", "fixtures"]


@dataclass(frozen=True)
class Fixture:
    """One solver input: columns, weights, units, start columns and the solver settings."""

    observed: np.ndarray
    intervened: np.ndarray
    weights: np.ndarray
    units: np.ndarray
    low: tuple[np.ndarray, np.ndarray] | None
    settings: dict[str, Any] = field(default_factory=dict)

    def kwargs(self) -> dict[str, Any]:
        """The solver's keyword arguments, with a fresh generator."""
        settings = dict(self.settings)
        seed = settings.pop("seed")
        return {
            "c2": 0.1,
            "c3": 0.1,
            "max_iter": 10,
            "inner_folds": 5,
            **settings,
            "rng": np.random.default_rng(seed),
        }


def _law(n: int, seed: int, *, categorical: bool, policy: bool) -> dict[str, Any]:
    rng = np.random.default_rng(seed)
    w1, w2 = rng.uniform(-1, 1, n), rng.normal(0, 1, n)
    columns = [w1, w2]
    continuous = [True, True]
    if categorical:
        columns.insert(0, rng.integers(0, 3, n).astype(float))
        continuous.insert(0, False)
    a = (rng.uniform(size=n) < 1 / (1 + np.exp(-(0.6 * w1 - 0.4 * w2)))).astype(float)
    seen = (rng.uniform(size=n) < 0.9).astype(float)
    # Mean one over a larger sample, as ``fit_point`` normalizes over every row, so the
    # training fold's ``W`` is not its row count.
    weights = rng.gamma(2.0, 0.5, n + n // 4)
    weights = weights[:n] / weights.mean()
    sizes = rng.integers(1, 4, n)
    units = np.repeat(np.arange(n), sizes)[:n]
    history = np.column_stack(columns)
    state = history
    if policy:
        dose = rng.normal(0.3 * w1, 1.0)
        history = np.column_stack([history, dose])
        state = np.column_stack([np.column_stack(columns), dose + 0.5])
        continuous.append(True)
        cell = seen
    else:
        cell = a * seen
    return {
        "history": history,
        "state": state,
        "continuous": tuple(continuous),
        "cell": cell,
        "weights": weights,
        "units": units,
    }


def _build(
    n: int, seed: int, *, categorical: bool = False, policy: bool = False, low: bool
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, tuple[np.ndarray, np.ndarray] | None]:
    law = _law(n, seed, categorical=categorical, policy=policy)
    history, state, cell = law["history"], law["state"], law["cell"]
    names = tuple(f"H{c}" for c in range(history.shape[1]))
    dictionary = fit_dictionary(
        None,
        history,
        np.ones(n, dtype=bool),
        names=names,
        declared_continuous=law["continuous"],
        n_max=n,
    )
    observed = dictionary.evaluate(history) * cell[:, None]
    intervened = dictionary.evaluate(state)
    start = None
    if low:
        keep = low_size(dictionary.n_columns)
        start = (
            dictionary.low_columns(history)[:, :keep] * cell[:, None],
            dictionary.low_columns(state)[:, :keep],
        )
    return observed, intervened, law["weights"], law["units"], start


def fixtures() -> dict[str, Fixture]:
    """Every fixture, by name.

    Returns
    -------
    dict of str to Fixture
        The arm and policy fixtures under both tunings, cross-validated and fixed penalties.
    """
    out: dict[str, Fixture] = {}
    for name, n, seed, options, settings in (
        ("arm-theorem", 1_200, 1, {}, {"penalty": "cv", "tuning": "theorem", "seed": 11}),
        ("arm-fixed", 900, 2, {}, {"penalty": 0.75, "tuning": "theorem", "seed": 12}),
        (
            "policy-theorem",
            1_000,
            3,
            {"policy": True},
            {"penalty": "cv", "tuning": "theorem", "seed": 13},
        ),
        ("arm-appendix", 1_000, 4, {}, {"penalty": "cv", "tuning": "appendix", "seed": 14}),
        (
            "categorical-appendix",
            1_100,
            5,
            {"categorical": True},
            {"penalty": "cv", "tuning": "appendix", "seed": 15},
        ),
        ("arm-fixed-appendix", 800, 6, {}, {"penalty": 1.0, "tuning": "appendix", "seed": 16}),
    ):
        observed, intervened, weights, units, start = _build(
            n, seed, low=settings["tuning"] == "appendix", **options
        )
        out[name] = Fixture(observed, intervened, weights, units, start, settings)
    return out


def edge_fixtures() -> dict[str, Fixture]:
    """Inputs at the solver's edges, checked against the dense solver live (not in the records).

    Returns
    -------
    dict of str to Fixture
        A wide dictionary whose losses run to infinity under the theorem tuning (the appendix
        tuning reaches an all-zero fit on it), an appendix run cut
        short by ``max_iter`` (2 and 0), zero weights beside an all-zero column, negative
        weights (the full-product Gram update), a categorical appendix with zero weights, and a
        tiny fixed penalty on a policy.
    """
    base = fixtures()
    out: dict[str, Fixture] = {}
    rng = np.random.default_rng(5)
    p, rows = 120, 60
    observed = rng.standard_normal((4 * rows, p))
    observed[rows:] = 0.0
    intervened = rng.standard_normal((4 * rows, p))
    ones, units = np.ones(4 * rows), np.arange(4 * rows)
    for tuning in ("theorem", "appendix"):
        low = (observed[:, :3].copy(), intervened[:, :3].copy()) if tuning == "appendix" else None
        out[f"wide-{tuning}"] = Fixture(
            observed, intervened, ones, units, low, {"penalty": "cv", "tuning": tuning, "seed": 1}
        )
    arm = base["arm-appendix"]
    out["appendix-max-iter-2"] = replace(
        arm, settings={"penalty": "cv", "tuning": "appendix", "max_iter": 2, "seed": 1}
    )
    out["appendix-max-iter-0"] = replace(
        arm, settings={"penalty": 1.0, "tuning": "appendix", "max_iter": 0, "seed": 1}
    )
    arm = base["arm-theorem"]
    weights = arm.weights.copy()
    weights[::7] = 0.0
    observed = arm.observed.copy()
    observed[:, 5] = 0.0
    out["zero-weights-zero-column"] = replace(
        arm,
        observed=observed,
        weights=weights,
        settings={"penalty": "cv", "tuning": "theorem", "seed": 1},
    )
    weights = arm.weights.copy()
    weights[::11] *= -0.3
    out["negative-weights"] = replace(
        arm, weights=weights, settings={"penalty": "cv", "tuning": "theorem", "seed": 1}
    )
    categorical = base["categorical-appendix"]
    weights = categorical.weights.copy()
    weights[::5] = 0.0
    out["categorical-appendix-zero-weights"] = replace(
        categorical, weights=weights, settings={"penalty": "cv", "tuning": "appendix", "seed": 1}
    )
    out["policy-tiny-penalty"] = replace(
        base["policy-theorem"], settings={"penalty": 0.05, "tuning": "theorem", "seed": 1}
    )
    return out
