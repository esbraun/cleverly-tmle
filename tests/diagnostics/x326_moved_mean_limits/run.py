r"""Seven rules for the limits of a moved binary mean, from common to rare outcomes (X326).

The end of an omitted-variable bound of a binary mean is the estimate moved by a bias term. The
package read the estimate's logit rule at that end, where the sampling error does not shrink as
the end nears 0 or 1, and the limits covered too little. This diagnostic compares the old rule
with six others.

The laws have in-sample logistic nuisances that hold them (:data:`LAWS`). They move the outcome from
common to rare, and in the last three the two arms differ strongly. There one arm can hold nearly
all the outcomes, and the mean and the bias term nearly cancel at one end. Each row of
``reading.csv`` is one end of the bound of ``ey1`` or ``ey0`` at one bias multiplier.
``draws`` counts the draws that report an interval: a mean whose arm has a constant outcome
withholds its own, so it is left out. Over these draws, ``events`` is the mean count of the rarer
outcome value in the arm of that mean, and ``other_events`` the count in the other arm. A column ``<rule>_<level>`` is
the one-sided coverage of the end's outer limit, and ``length_<rule>_<level>`` its mean distance
from the end over that of the normal limit.

``logit_at_end``
    The estimate's logit rule read at the moved end, which the package shipped before.
``normal``
    The end plus or minus z of its own standard errors.
``carried``
    The estimate's own multiples of its standard error, carried to the end.
``mover``
    The estimate's own interval joined with a symmetric one for the bias term, by the root of
    correlated MOVER.
``root``
    The same, with the interval of the bias term on the log scale. It loses its half-width where
    the two parts cancel, and there a higher level can give a shorter limit.
``root_floor``
    The larger of ``root`` and ``carried``.
``shipped``
    The farthest move of the end over the ellipse of the two parts, and at least ``carried``
    (:func:`~cleverly.sensitivity._limits.moved_mean_half_width`).

Over all the laws together, ``shipped`` has the highest lowest coverage. ``normal`` covers more in an
arm with about 1 outcome, where the estimate's own interval covers too little, and far less
elsewhere. ``root_floor`` covers a little more in some cells, but a higher level can still give it a
shorter limit. No rule is exact when an arm has few outcomes.

``tests/unit/test_x326_moved_mean_limits_reading.py`` reads the committed file.

The ``paired-*.csv`` files hold another reading. They refit committed draws of the two registered
studies whose limits the shipped rule moves. Each row is one cell and one coverage column: ``N``
committed draws with coverage ``old``, ``D`` refitted ones, the draws ``gained`` and ``lost``, and
the coverage ``new`` with its 99% interval, read against ``gate``, the gate of the study.

    python -m tests.diagnostics.x326_moved_mean_limits.run --jobs 3 OUT.csv
"""

from __future__ import annotations

import argparse
import math
import warnings
from pathlib import Path
from typing import Any, NamedTuple

import numpy as np
import pandas as pd
from scipy.special import expit
from scipy.stats import norm, t
from sklearn.linear_model import LogisticRegression

from cleverly._inference_status import UNREPORTED_INTERVAL_STATUSES
from cleverly.estimators import TMLE
from cleverly.inference.cluster import influence_variance
from cleverly.sensitivity import omitted_variable as ov
from cleverly.sensitivity._limits import bound_limits, moved_mean_half_width
from cleverly.utils.parallel import map_parallel

HERE = Path(__file__).resolve().parent


class Law(NamedTuple):
    """The logit of the outcome in arm 0, what arm 1 adds, and the scale of the covariates."""

    intercept: float
    effect: float
    slope: float
    n: int
    draws: int


#: The seeds of each law run from 0 to ``draws - 1``.
LAWS = (
    Law(-0.5, 0.8, 1.0, 2000, 3160),
    Law(-3.4, 0.8, 1.0, 2000, 2800),
    Law(-2.6, 0.8, 1.0, 1000, 3840),
    Law(-4.6, 0.8, 1.0, 1000, 3680),
    Law(2.0, 2.4, 1.0, 1000, 3000),
    Law(-6.3, 3.1, 0.0, 5000, 2000),
    Law(-6.2, 2.3, 0.0, 1000, 3000),
)
LEVELS = (0.95, 0.975)
STRENGTHS = (0.0305, 0.1054, 0.2, 0.2739, 0.35, 0.4629, 0.7071)
RULES = ("logit_at_end", "normal", "carried", "mover", "root", "root_floor", "shipped")
KEYS = ["law", "n", "mean", "estimand", "strength", "end"]


def chances(w1: Any, w2: Any, law: Law) -> tuple[Any, Any, Any]:
    """The treatment chance and the two arms' outcome chances."""
    index = law.intercept + law.slope * (0.5 * w1 + 0.4 * w2)
    return expit(law.slope * (0.5 * w1 - 0.3 * w2)), expit(index + law.effect), expit(index)


def truth(law: Law) -> dict[str, tuple[float, float]]:
    """Each arm mean and its bias scale, by quadrature."""
    x, w = np.polynomial.hermite_e.hermegauss(80)
    w = w / w.sum()
    u, v = np.meshgrid(x, x, indexing="ij")
    o = np.outer(w, w).ravel()
    g, q1, q0 = chances(u.ravel(), v.ravel(), law)
    s2 = o @ (g * q1 * (1 - q1) + (1 - g) * q0 * (1 - q0))
    return {
        "ey1": (float(o @ q1), float(np.sqrt(s2 * (o @ (1 / g))))),
        "ey0": (float(o @ q0), float(np.sqrt(s2 * (o @ (1 / (1 - g)))))),
    }


def fit(seed: int, law: Law) -> tuple[Any, dict[str, float]]:
    """The fit of one draw, and the count of the rarer outcome value in each arm."""
    n = law.n
    entropy = [3263, seed, n, int(100 * law.intercept) + 10_000]
    if law.effect != 0.8:
        entropy.append(int(100 * law.effect))
    rng = np.random.default_rng(entropy)
    w = rng.normal(size=(n, 2))
    g, q1, q0 = chances(w[:, 0], w[:, 1], law)
    a = rng.binomial(1, g)
    y = rng.binomial(1, np.where(a == 1, q1, q0)).astype(float)
    frame = pd.DataFrame(w, columns=["W1", "W2"]).assign(A=a.astype(float), Y=y)
    learner = LogisticRegression(C=np.inf, max_iter=2000)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        result = (
            TMLE(
                outcome_learner=learner,
                treatment_learner=learner,
                cross_fit=False,
                simultaneous=False,
                estimands=("ey1", "ey0"),
                random_state=0,
            )
            .fit(frame, outcome="Y", treatment="A")
            .single()
        )
    arms = {"ey1": y[a == 1], "ey0": y[a == 0]}
    return result, {name: float(min(x.sum(), (1 - x).sum())) for name, x in arms.items()}


def half_widths(result: Any, name: str, strength: float, side: int, level: float) -> dict[str, Any]:
    """The distance of the outer limit from one end under each rule, and the end's own error."""
    estimate, elements = result[name], ov.sensitivity_elements(result, name)
    own, unit = np.asarray(estimate.influence_curve), np.asarray(elements.psi_max_bias)
    lever = estimate.leverage
    factor = 1.0 if lever is None or not lever.scales_variance else lever.multiplier
    se_own, se_unit, se = (
        math.sqrt(influence_variance(curve, None) * factor)
        for curve in (own, strength * unit, own + side * strength * unit)
    )
    bias, z = strength * elements.max_bias, float(norm.ppf(level))

    # The quantile of the reference that the estimate's own interval reads.
    df = bound_limits(estimate, level=level, sided="one", std_error=se_own).df
    reference = z if df is None else float(t.ppf(level, df))

    def distance(point: float, error: float) -> float:
        read = bound_limits(estimate, level=level, sided="one", psi=point, std_error=error)
        return read.lower_half_width if side < 0 else read.upper_half_width

    d = distance(estimate.psi, se_own)
    r = (se_own**2 + se_unit**2 - se**2) / (2 * se_own * se_unit)
    out = {
        "logit_at_end": distance(estimate.psi + side * bias, se),
        "normal": z * se,
        "carried": d / se_own * se,
        "std_error": se,
        "end": estimate.psi + side * bias,
    }
    # Both ends move outward when the bias term is larger, so both read its upper side.
    upper = reference * se_unit
    # Past a relative error of 1 the exponential goes on along its tangent.
    scaled = upper / bias
    log_distance = bias * (math.expm1(scaled) if scaled <= 1.0 else math.e * scaled - 1.0)
    for rule, q in (("mover", upper), ("root", log_distance)):
        out[rule] = math.sqrt(max(0.0, d**2 + q**2 - 2 * r * d * q))
    out["root_floor"] = max(out["root"], out["carried"])
    out["shipped"] = moved_mean_half_width(
        estimate,
        level=level,
        std_error=se_own,
        bias=bias,
        bias_std_error=se_unit,
        end_std_error=se,
        end=float(side),
        side=float(side),
    )
    return out


def one(seed: int, at: int) -> list[dict[str, Any]]:
    """The rows of one draw of ``LAWS[at]``."""
    law = LAWS[at]
    result, events = fit(seed, law)
    rows = []
    for name, (psi, scale) in truth(law).items():
        if result[name].inference in UNREPORTED_INTERVAL_STATUSES:
            continue
        counts = {"events": events[name], "other_events": events["ey0" if name == "ey1" else "ey1"]}
        for strength in STRENGTHS:
            for side in (-1, 1):
                target = psi + side * strength * scale
                row = {"law": at, "n": law.n, "mean": psi, "estimand": name}
                row |= {"strength": strength, "end": side, **counts}
                row |= {"supported": result[name].support.label == "supported"}
                for level in LEVELS:
                    read = half_widths(result, name, strength, side, level)
                    row |= {"error": read["end"] - target, "se": read["std_error"]}
                    for rule in RULES:
                        row[f"{rule}_{level}"] = side * (target - read["end"]) <= read[rule]
                        row[f"length_{rule}_{level}"] = read[rule] / read["normal"]
                rows.append(row)
    return rows


def reading(rows: pd.DataFrame) -> pd.DataFrame:
    """One row per law, end and strength, in the columns of ``reading.csv``."""
    grouped = rows.groupby(KEYS)
    out = grouped.mean()
    spread = grouped["error"].std()
    out.insert(0, "se_ratio", out["se"] / spread)
    out.insert(0, "bias_sd", out["error"] / spread)
    out.insert(0, "draws", grouped.size())
    out = out.drop(columns=["error", "se"]).round(4).reset_index()
    out["mean"] = out["mean"].round(4)
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--jobs", type=int, default=1)
    parser.add_argument("out", type=Path)
    options = parser.parse_args()
    parts = []
    for at, law in enumerate(LAWS):
        payloads = [(seed, at) for seed in range(law.draws)]
        found = map_parallel(one, payloads, n_jobs=options.jobs)
        rows = pd.DataFrame([row for part in found for row in part])
        parts.append(reading(rows))
    pd.concat(parts).to_csv(options.out, index=False, lineterminator="\n")


if __name__ == "__main__":
    main()
