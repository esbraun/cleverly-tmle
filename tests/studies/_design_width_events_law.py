r"""The laws and designs of the ``in-sample-design-width-events`` study (X237).

A logistic outcome regression learns from its events.  Support of an in-sample point fit stops at
``d / (4 E) = .02``, one column for 12.5 effective events, where ``E`` is the Kish size of the
events or of the non-events, whichever is smaller (``docs/technical-reference/inference.md``).
Every design here is far inside the limit of .02 column per row, so only its events govern.

Every covariate vector is ``W ~ N(0, I_p)``, ``S = sum(W) / sqrt(p)`` and ``A ~ B(.5)``.

===========  =====================================================================================
law          ``Y ~ B(expit(b + s S + .4 A))``
===========  =====================================================================================
``uneven``   ``b = -5``, ``s = 2.5``: about 6% of rows have the event, and few rows hold most of
             the residual variance
``rare``     ``b = -4.5``, ``s = 1``: about 2% of rows have the event, and the risks differ little
===========  =====================================================================================

The fits are those of :mod:`tests.studies._design_width_law`.
"""

from __future__ import annotations

import functools
from collections.abc import Mapping
from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.special import expit

from tests.studies import _design_width_law as point

#: The treatment coefficient of the outcome index.
EFFECT = 0.4


@dataclass(frozen=True)
class EventDesign(point.Design):
    """One law, size and width, fitted with a logistic regression and the observed treated share.

    Parameters
    ----------
    intercept, spread : float
        The intercept of the outcome index and the SD of its covariate part.
    """

    intercept: float = -5.0
    spread: float = 2.5


def _uneven(units: int, covariates: int, columns: int, law: str = "logistic") -> EventDesign:
    return EventDesign(law, units, covariates, columns, "logistic", by_arm=columns == covariates)


def _rare(units: int, covariates: int) -> EventDesign:
    return EventDesign(
        "logistic", units, covariates, covariates + 1, "logistic", intercept=-4.5, spread=1.0
    )


#: The designs at the limit: the largest width at which at least 99.5% of draws stay inside it.
AT_LIMIT: Mapping[str, EventDesign] = {
    "uneven_4k": _uneven(4_000, 15, 16),
    "rare_4k": _rare(4_000, 4),
    "by_arm_8k": _uneven(8_000, 13, 13),
    "weighted_4k": _uneven(4_000, 11, 12, law="weighted"),
}

#: The designs past the limit on events, each at the limit of .02 column per row.
PAST_LIMIT: Mapping[str, EventDesign] = {
    "uneven_wide": _uneven(4_000, 79, 80),
    "rare_wide": _rare(4_000, 79),
}

DESIGNS: Mapping[str, EventDesign] = {**AT_LIMIT, **PAST_LIMIT}


@functools.cache
def arm_means(design: EventDesign) -> tuple[float, float]:
    """``E Y^0`` and ``E Y^1`` of a design's law, by quadrature."""
    zero, one = (
        point.gaussian_mean(expit(design.intercept + design.spread * point._NODES + EFFECT * a))
        for a in (0.0, 1.0)
    )
    return zero, one


def truth(design: EventDesign) -> float:
    """The average treatment effect of a design's law."""
    zero, one = arm_means(design)
    return one - zero


def draw(design: EventDesign, seed: int) -> pd.DataFrame:
    """One sample of a design: ``W0``, ``W1``, and so on, ``A``, ``Y`` and any ``weight``."""
    rng = np.random.default_rng(seed)
    n, p = design.units, design.covariates
    w = rng.normal(size=(n, p))
    a = (rng.random(n) < design.treated).astype(int)
    index = design.intercept + design.spread * w.sum(axis=1) / np.sqrt(p) + EFFECT * a
    frame = pd.DataFrame(w, columns=point.covariate_names(design))
    frame["A"] = a
    frame["Y"] = (rng.random(n) < expit(index)).astype(float)
    if design.law == "weighted":
        weight = np.exp(point.LOG_WEIGHT_SD * rng.normal(size=n))
        frame["weight"] = weight / weight.mean()
    return frame


def effective_events(design: EventDesign, frame: pd.DataFrame) -> float:
    """The least Kish size of a class of the outcome, over the regressions of one fit."""
    weight = frame.get("weight", pd.Series(1.0, index=frame.index)).to_numpy()
    y, a = frame["Y"].to_numpy(), frame["A"].to_numpy()
    groups = [a == 0, a == 1] if design.by_arm else [np.ones(len(a), dtype=bool)]
    classes = [weight[group & (y == value)] for group in groups for value in (0.0, 1.0)]
    return float(min(part.sum() ** 2 / (part**2).sum() for part in classes))
