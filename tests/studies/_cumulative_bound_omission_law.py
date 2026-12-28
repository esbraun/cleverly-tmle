r"""Laws and exact truths of ``cumulative-bound-omission``.

Each law has the regimens ``always`` and ``never``, except ``random``, which has one random plan
and is the only one that censors a row.  The first six but ``region`` have two visits and a
covariate ``L2`` between them.

=========  =================================================================================
law        what it is
=========  =================================================================================
``thin``   a stratum ``S`` holds a share ``p`` of the rows, and is treated with probability
           ``g`` at both visits.  The other rows are treated with probability .6
``grid``   ``W`` on -1, 0 and 1, and a stratum ``S`` with a larger outcome
``square`` normal ``V`` and ``W``.  The outcome holds ``q`` times ``V`` squared, which a
           learner that is linear in ``V`` leaves out
``hazard`` ``thin`` with an event at each visit
``region`` one visit.  ``W`` is uniform on (0, 1), and the rows with ``W`` below .15 are treated
           with probability .02 and have a larger outcome.  The others are treated with .4
``shared`` ``thin`` with a continuous outcome and a covariate ``Z`` that drives it in both arms
``stay``   two visits.  A stratum ``S`` of 3.5% starts treatment with probability .01 and has a
           larger outcome, and nearly every row that started stays treated
``random`` one visit.  2% of the rows are treated and a fifth of those stay in the study.  The
           plan treats with probability .2.  ``W`` has no effect
``mix``    one visit.  A group of .1% is treated with probability .396, and one of 1.2% with .2,
           whose normal outcome has mean 2 and not 0
=========  =================================================================================

On ``thin``, ``grid``, ``hazard`` and ``shared`` each conditional mean is a cell mean, so a
saturated learner has no model error.  Every truth but that of ``square`` is a finite sum.  The
truth of ``square`` is an integral over ``(V, W)`` by a Gauss-Hermite product rule.
"""

from __future__ import annotations

import functools
import itertools
from collections.abc import Callable, Mapping
from typing import Any, Final

import numpy as np
import pandas as pd
from scipy.special import expit

LAWS: Final = ("thin", "grid", "square", "hazard", "region", "shared", "stay", "random", "mix")

#: The parameters each law takes.
PARAMETERS: Final[Mapping[str, tuple[str, ...]]] = {
    "thin": ("p", "g"),
    "grid": ("intercept", "shift"),
    "square": ("intercept", "slope", "square"),
    "hazard": ("p", "g"),
    "region": (),
    "shared": ("p", "g", "amplitude"),
    "stay": (),
    "random": (),
    "mix": (),
}

#: Probability of treatment in the large stratum of ``thin``, ``hazard`` and ``shared``.
COMMON_TREATED: Final = 0.6
#: ``region``: the share of thin rows, and the treatment probability there and elsewhere.
REGION_SHARE: Final = 0.15
REGION_TREATED: Final = (0.02, 0.4)
#: ``stay``: the share of ``S``, the first treatment probability by ``S``, the second one by the
#: first treatment, and the outcome probability by ``S``.
STAY_SHARE: Final = 0.035
STAY_STARTS: Final = (0.6, 0.01)
STAY_STAYS: Final = (0.3, 0.95)
STAY_OUTCOME: Final = (0.35, 0.75)
#: ``random``: the treatment probability, the retention by arm, the outcome probability, and the
#: probability of treatment under the plan.
RANDOM_TREATED: Final = 0.02
RANDOM_RETAINED: Final = (1.0, 0.2)
RANDOM_OUTCOME: Final = 0.5
RANDOM_PLAN: Final = 0.2
#: ``mix``: by group, its share, its treatment probability and its mean outcome.
MIX_SHARES: Final = (0.987, 0.001, 0.012)
MIX_TREATED: Final = (0.6, 0.396, 0.2)
MIX_MEANS: Final = (0.0, 0.0, 2.0)


def _late(s: Any, a: Any) -> Any:
    """``P(L2 = 1 | S, A1)`` of ``thin``, ``hazard`` and ``shared``."""
    return expit(-0.2 + 0.6 * s + 0.8 * a)


def _outcome(s: Any, a: Any, late: Any, b: Any) -> Any:
    """``P(Y = 1 | S, A1, L2, A2)`` of ``thin``."""
    return expit(-0.5 + 0.5 * s + 0.4 * a + 0.5 * b + 0.6 * late)


def _first_hazard(s: Any, a: Any) -> Any:
    """``P(Y1 = 1 | S, A1)`` of ``hazard``."""
    return expit(-1.8 + 0.5 * s + 0.4 * a)


def _second_hazard(s: Any, a: Any, late: Any, b: Any) -> Any:
    """``P(Y2 = 1 | S, A1, L2, A2, Y1 = 0)`` of ``hazard``."""
    return expit(-1.2 + 0.5 * s + 0.4 * a + 0.5 * b + 0.6 * late)


def _shared_outcome(s: Any, z: Any, a: Any, late: Any, b: Any, amplitude: float) -> Any:
    """The mean of the normal outcome of ``shared``."""
    return amplitude * z + 0.4 * a + 0.5 * b + 0.6 * late + 0.5 * s


def _grid_late(w: Any, a: Any) -> Any:
    return expit(-0.2 + 0.6 * w + 0.8 * a)


def _grid_outcome(s: Any, w: Any, a: Any, late: Any, b: Any) -> Any:
    return expit(-0.5 + 0.7 * w + 0.4 * a + 0.5 * b + 0.6 * late + 0.3 * s)


def _square_outcome(v: Any, w: Any, a: Any, late: Any, b: Any, square: float) -> Any:
    linear = -0.5 + 0.5 * w + 0.4 * a + 0.5 * b + 0.6 * late + 0.3 * v
    return expit(linear + square * v * v)


def _region_outcome(thin: Any, a: Any) -> Any:
    return 0.25 + 0.3 * thin + 0.1 * a


def draw(law: str, n: int, rng: np.random.Generator, **parameters: float) -> pd.DataFrame:
    """One sample of ``n`` rows of ``law``.

    Parameters
    ----------
    law : str
        A name in :data:`LAWS`.
    n : int
        The number of rows.
    rng : numpy.random.Generator
        The generator that every column reads.
    **parameters : float
        The law's own parameters, as :data:`PARAMETERS` lists them.

    Returns
    -------
    pandas.DataFrame
        The baseline columns, then ``A1``, ``L2`` and ``A2`` with the outcome columns.
    """
    if tuple(parameters) != PARAMETERS[law]:
        raise ValueError(f"{law} takes {PARAMETERS[law]}, not {tuple(parameters)}")

    def flip(probability: Any) -> np.ndarray:
        return (rng.random(n) < probability).astype(int)

    if law in ("thin", "hazard", "shared"):
        s = flip(parameters["p"])
        treated = np.where(s == 1, parameters["g"], COMMON_TREATED)
        if law == "shared":
            z = flip(0.5)
        a = flip(treated)
        if law == "hazard":
            first = flip(_first_hazard(s, a))
            late, b = flip(_late(s, a)), flip(treated)
            second = np.maximum(first, flip(_second_hazard(s, a, late, b)))
            gone = first == 1
            return pd.DataFrame(
                {
                    "S": s,
                    "A1": a,
                    "Y1": first.astype(float),
                    "L2": np.where(gone, np.nan, late),
                    "A2": np.where(gone, np.nan, b),
                    "Y2": second.astype(float),
                }
            )
        late, b = flip(_late(s, a)), flip(treated)
        frame = pd.DataFrame({"S": s, "A1": a, "L2": late, "A2": b})
        if law == "thin":
            return frame.assign(Y=flip(_outcome(s, a, late, b)))
        mean = _shared_outcome(s, z, a, late, b, parameters["amplitude"])
        return frame.assign(Z=z, Y=mean + rng.normal(size=n))
    if law == "grid":
        s, w = flip(0.2), rng.integers(-1, 2, n)
        odds = parameters["intercept"] + parameters["shift"] * s + 0.6 * w
        a = flip(expit(odds))
        late = flip(_grid_late(w, a))
        b = flip(expit(odds + 0.6 * late))
        y = flip(_grid_outcome(s, w, a, late, b))
        return pd.DataFrame({"S": s, "W": w, "A1": a, "L2": late, "A2": b, "Y": y})
    if law == "square":
        v, w = rng.normal(size=n), rng.normal(size=n)
        odds = parameters["intercept"] + parameters["slope"] * v + 0.4 * w
        a = flip(expit(odds))
        late = flip(_grid_late(w, a))
        b = flip(expit(odds + 0.4 * late))
        y = flip(_square_outcome(v, w, a, late, b, parameters["square"]))
        return pd.DataFrame({"V": v, "W": w, "A1": a, "L2": late, "A2": b, "Y": y})
    if law == "stay":
        s = flip(STAY_SHARE)
        a = flip(np.array(STAY_STARTS)[s])
        b = flip(np.array(STAY_STAYS)[a])
        return pd.DataFrame({"S": s, "A1": a, "A2": b, "Y": flip(np.array(STAY_OUTCOME)[s])})
    if law == "random":
        w, a = flip(0.5), flip(RANDOM_TREATED)
        kept = flip(np.array(RANDOM_RETAINED)[a])
        y = np.where(kept == 1, flip(RANDOM_OUTCOME), np.nan)
        return pd.DataFrame({"W": w, "A1": a, "C1": kept, "Y": y})
    if law == "mix":
        s = rng.choice(3, n, p=MIX_SHARES)
        a = flip(np.array(MIX_TREATED)[s])
        return pd.DataFrame({"S": s, "A1": a, "Y": np.array(MIX_MEANS)[s] + rng.normal(size=n)})
    w = rng.random(n)
    thin = w < REGION_SHARE
    a = flip(np.where(thin, *REGION_TREATED))
    return pd.DataFrame({"W": w, "A1": a, "Y": flip(_region_outcome(thin, a))})


def roles(law: str) -> dict[str, Any]:
    """The column roles of :func:`draw`'s frame, as ``fit`` takes them."""
    if law == "region":
        return {"outcome": "Y", "treatment": ["A1"], "baseline": ["W"], "time_varying": [[]]}
    if law == "mix":
        return {"outcome": "Y", "treatment": ["A1"], "baseline": ["S"], "time_varying": [[]]}
    if law == "random":
        one = {"outcome": "Y", "treatment": ["A1"], "baseline": ["W"], "time_varying": [[]]}
        return {**one, "censoring": ["C1"]}
    if law == "stay":
        two = {"outcome": "Y", "treatment": ["A1", "A2"], "baseline": ["S"]}
        return {**two, "time_varying": [[], []]}
    baseline = {"grid": ["S", "W"], "square": ["V", "W"], "shared": ["S", "Z"]}
    return {
        "outcome": ["Y1", "Y2"] if law == "hazard" else "Y",
        "treatment": ["A1", "A2"],
        "baseline": baseline.get(law, ["S"]),
        "time_varying": [[], ["L2"]],
    }


def _over_late(late: Callable[[Any], Any], outcome: Callable[[int], Any]) -> Any:
    """``outcome`` averaged over ``L2``, whose probability is ``late``."""
    one = late(None)
    return one * outcome(1) + (1.0 - one) * outcome(0)


def _level(law: str, a: int, parameters: Mapping[str, float]) -> float:
    """The mean outcome, or the risk at visit 2, when every visit is set to ``a``."""
    if law == "stay":
        return (1.0 - STAY_SHARE) * STAY_OUTCOME[0] + STAY_SHARE * STAY_OUTCOME[1]
    if law == "mix":
        return float(np.dot(MIX_SHARES, MIX_MEANS))
    if law in ("thin", "hazard", "shared"):
        p = parameters["p"]
        total = 0.0
        for s, z in itertools.product((0, 1), (0, 1)):
            weight = (p if s else 1.0 - p) * 0.5

            def outcome(late: int, s: int = s, z: int = z) -> float:
                if law == "thin":
                    return float(_outcome(s, a, late, a))
                if law == "hazard":
                    return float(_second_hazard(s, a, late, a))
                return float(_shared_outcome(s, z, a, late, a, parameters["amplitude"]))

            mean = _over_late(lambda _, s=s: _late(s, a), outcome)
            if law == "hazard":
                first = _first_hazard(s, a)
                mean = first + (1.0 - first) * mean
            total += weight * float(mean)
        return total
    if law == "grid":
        cells = [
            (0.2 if s else 0.8)
            / 3.0
            * _over_late(
                lambda _, w=w: _grid_late(w, a),
                lambda late, s=s, w=w: _grid_outcome(s, w, a, late, a),
            )
            for s, w in itertools.product((0, 1), (-1, 0, 1))
        ]
        return float(np.sum(cells))
    if law == "square":
        nodes, weights = np.polynomial.hermite_e.hermegauss(80)
        weights = weights / weights.sum()
        v, w = np.meshgrid(nodes, nodes, indexing="ij")
        mean = _over_late(
            lambda _: _grid_late(w, a),
            lambda late: _square_outcome(v, w, a, late, a, parameters["square"]),
        )
        return float(np.sum(np.outer(weights, weights) * mean))
    return float(
        REGION_SHARE * _region_outcome(1, a) + (1.0 - REGION_SHARE) * _region_outcome(0, a)
    )


@functools.cache
def _truths(law: str, parameters: tuple[tuple[str, float], ...]) -> tuple[float, float]:
    given = dict(parameters)
    return _level(law, 0, given), _level(law, 1, given)


def truths(law: str, **parameters: float) -> dict[str, float]:
    """The exact value of ``never``, of ``always``, and of ``contrast``, their difference.

    On the law ``random`` it is that of its one plan, ``random``.
    """
    if law == "random":
        return {"random": RANDOM_OUTCOME}
    never, always = _truths(law, tuple(parameters.items()))
    return {"never": never, "always": always, "contrast": always - never}
