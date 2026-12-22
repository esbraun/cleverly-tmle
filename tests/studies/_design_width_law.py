r"""The laws, learners and fits of the ``in-sample-design-width`` study (X237).

An in-sample fit evaluates its outcome regression on the rows it was fitted to.  With ``d``
columns beside the intercept and ``m`` effective units, the training residuals shrink and the
estimate spreads, so the reported standard error over the empirical SD is about ``1 - d / m``
(``docs/technical-reference/inference.md``).  Support stops at ``d / m = .02``, or at .20 columns
per cluster when treatment does not vary between clusters.

A :class:`Design` is one law, size, width and pair of learners.  :data:`AT_LIMIT` holds the
designs at the widest width that keeps its label, :data:`PAST_LIMIT` the designs beyond it, and
:data:`PENALTY` two ridge fits that show the effect of a penalty at one width.  Every covariate
vector is ``W ~ N(0, I_p)`` unless a law says otherwise, and ``S = sum(W) / sqrt(p)``, which is
standard normal at any ``p``, so a law's truth does not move with the width.

===============  =================================================================================
law              one draw
===============  =================================================================================
``linear``       ``A ~ B(.5)``, ``Y = S + .25 A + N(0, 1)``, no declared bounds
``spectrum``     ``W_j`` has SD ``25 / (25 + j)``; ``Y = W_0 + .25 A + N(0, 1)``
``skedastic``    ``W_1 = 1{W_0 > 1}``, ``A ~ B(.2)`` where ``W_1 = 1`` and ``B(.5)`` elsewhere,
                 ``Y = .1 A + exp(W_0 / 2) N(0, 1)``
``logistic``     ``A ~ B(pi)``, ``Y ~ B(expit(-.5 + S + .6 A))``
``confounded``   the same outcome, ``A ~ B(expit(.5 S))``
``weighted``     ``logistic``, with independent lognormal weights whose Kish size is about ``.8 n``
``missing``      ``logistic``, with each outcome observed with probability .6
``flat``         ``A ~ B(.5)``, ``Y ~ B(.35 + .1 A)``: no covariate matters
``whole``        clusters of 20 with cluster-level ``W``; half of the clusters are treated;
                 ``Y ~ B(U_c + .1 A)`` with ``U_c ~ U(.15, .65)``
``by_row``       clusters of 20 with cluster-level ``W``, ``A ~ B(.5)`` by row,
                 ``Y ~ B(U_c^A)`` with ``U_c^0 ~ U(.1, .7)`` and ``U_c^1 ~ U(.2, .8)`` independent
``site``         ``by_row`` with ``A ~ B(p_c)``, ``p_c ~ U(.38, .62)``, given that the library's
                 test of the treatment shares is silent.  A draw repeats until it is
``blip``         ``A ~ B(.5)``, ``Y ~ B(expit(-.3 + .3 W_0 + A (.1 + .4 W_0)))``
===============  =================================================================================
"""

from __future__ import annotations

import functools
import warnings
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from scipy.special import expit
from scipy.stats import norm
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import PolynomialFeatures

from cleverly._design_width import states_unread_width, states_wide_design
from cleverly.estimators import TMLE
from cleverly.inference.cluster import arms_vary_by_cluster
from cleverly.interventions import LearnedRule
from cleverly.learners import GLM
from cleverly.learners.parametric import ParametricOutcome

#: The rows of every cluster.
CLUSTER_ROWS = 20
#: The SD of the log weight that gives a Kish size of ``.8 n`` in the limit.
LOG_WEIGHT_SD = float(np.sqrt(np.log(1.25)))
#: The probability that an outcome is observed in the ``missing`` law.
OBSERVED = 0.6
#: The outcome index's intercept and treatment coefficient in the logistic laws.
INTERCEPT, EFFECT = -0.5, 0.6
#: The declining spectrum: covariate ``j`` has SD ``SPECTRUM / (SPECTRUM + j)``.
SPECTRUM = 25.0
#: The laws whose units are clusters.
CLUSTERED = ("whole", "by_row", "site")
#: The most times a ``site`` draw may repeat; the gate is silent in about 77% of draws.
MAX_REDRAWS = 200


@dataclass(frozen=True)
class Design:
    """One law, size, width and pair of learners.

    Parameters
    ----------
    law : str
        A law of the module's table.
    units : int
        The rows, or the clusters of a law in :data:`CLUSTERED`.
    covariates : int
        The columns of ``W``.
    columns : int
        The columns that the width condition counts and the governing ratio reads.
    outcome : str
        A key of :data:`OUTCOME_LEARNERS`.
    mechanism : str
        ``"prior"``, the observed share, or ``"logit"``, main terms in every covariate.
    treated : float
        The treatment probability of a randomized law.
    by_arm : bool
        Whether the outcome is regressed within each arm (``outcome_by_arm=True``).
    """

    law: str
    units: int
    covariates: int
    columns: int
    outcome: str
    mechanism: str = "prior"
    treated: float = 0.5
    by_arm: bool = False

    @property
    def rows(self) -> int:
        """The rows of one draw."""
        return self.units * CLUSTER_ROWS if self.law in CLUSTERED else self.units


#: The outcome learners by name; each takes the rows, which scale the ridge penalty.
OUTCOME_LEARNERS: Mapping[str, Any] = {
    "ols": lambda rows: LinearRegression(),
    "ridge": lambda rows: Ridge(alpha=ridge_penalty(rows)),
    "ridge_strong": lambda rows: Ridge(alpha=50.0 * ridge_penalty(rows)),
    "logistic": lambda rows: GLM(),
    "quadratic": lambda rows: make_pipeline(
        PolynomialFeatures(degree=2, include_bias=False), GLM()
    ),
    "products": lambda rows: ParametricOutcome(features="arm_interactions"),
    "constant": lambda rows: DummyClassifier(strategy="prior"),
}


def ridge_penalty(rows: int) -> float:
    """The audited study's penalty, ``(n / 500)^.75``."""
    return float((rows / 500.0) ** 0.75)


#: The designs at the limit.  Where the units are random, the width is the largest at which at
#: least 99.5% of draws stay inside it; the design test recomputes each one.
AT_LIMIT: Mapping[str, Design] = {
    "ols_1k": Design("linear", 1_000, 19, 20, "ols"),
    "ols_4k": Design("linear", 4_000, 79, 80, "ols"),
    "ridge_1k": Design("spectrum", 1_000, 19, 20, "ridge"),
    "logistic_1k": Design("logistic", 1_000, 19, 20, "logistic"),
    "logistic_4k": Design("logistic", 4_000, 79, 80, "logistic"),
    "logistic_8k": Design("logistic", 8_000, 159, 160, "logistic"),
    "confounded_4k": Design("confounded", 4_000, 79, 80, "logistic", "logit"),
    "confounded_8k": Design("confounded", 8_000, 159, 160, "logistic", "logit"),
    "skedastic_4k": Design("skedastic", 4_000, 79, 80, "ols", "logit"),
    "quadratic_4k": Design("logistic", 4_000, 7, 35, "quadratic"),
    "weighted_2k": Design("weighted", 2_000, 30, 31, "logistic"),
    "missing_2k": Design("missing", 2_000, 21, 22, "logistic"),
    "by_arm_2k": Design("logistic", 2_000, 18, 18, "logistic", by_arm=True),
    "products_4k": Design("logistic", 4_000, 7, 7, "products", treated=0.1),
    "whole_200": Design("whole", 200, 3, 4, "logistic", "logit"),
    "mechanism_4k": Design("flat", 4_000, 200, 0, "constant", "logit"),
    "narrow_ols_1k": Design("linear", 1_000, 2, 3, "ols"),
    "narrow_logistic_1k": Design("logistic", 1_000, 2, 3, "logistic"),
    "whole_40": Design("whole", 40, 2, 3, "logistic", "logit"),
    "whole_80": Design("whole", 80, 2, 3, "logistic", "logit"),
    "by_row_100": Design("by_row", 100, 19, 20, "logistic", "logit"),
    "site_100": Design("site", 100, 19, 20, "logistic", "logit"),
}

#: The designs past the limit.
PAST_LIMIT: Mapping[str, Design] = {
    "ols_tenth": Design("linear", 1_000, 99, 100, "ols"),
    "logistic_tenth": Design("logistic", 1_000, 99, 100, "logistic"),
    "ols_quarter": Design("linear", 1_000, 249, 250, "ols"),
    "logistic_quarter": Design("logistic", 1_000, 249, 250, "logistic"),
    "rare_products": Design("logistic", 4_000, 39, 39, "products", treated=0.05),
    "whole_60": Design("whole", 60, 10, 11, "logistic"),
    "learned_rule": Design("blip", 2_000, 19, 39, "products", "logit"),
}

#: A quarter of a column per row, at the audited penalty and at 50 times it.
PENALTY: Mapping[str, Design] = {
    "ridge_quarter": Design("spectrum", 1_000, 249, 250, "ridge"),
    "ridge_strong_quarter": Design("spectrum", 1_000, 249, 250, "ridge_strong"),
}

DESIGNS: Mapping[str, Design] = {**AT_LIMIT, **PAST_LIMIT, **PENALTY}

_NODES, _WEIGHTS = np.polynomial.hermite_e.hermegauss(80)
_WEIGHTS = _WEIGHTS / _WEIGHTS.sum()


def gaussian_mean(values: Any) -> float:
    """``E f(Z)`` for a standard normal ``Z``, from ``f`` at the quadrature nodes."""
    return float(_WEIGHTS @ values)


@functools.cache
def arm_means(law: str) -> tuple[float, float]:
    """``E Y^0`` and ``E Y^1`` of a law, exactly or by quadrature."""
    if law in {"linear", "spectrum"}:
        return 0.0, 0.25
    if law == "skedastic":
        return 0.0, 0.1
    if law == "flat":
        return 0.35, 0.45
    if law in CLUSTERED:
        return 0.4, 0.5
    if law == "blip":
        return gaussian_mean(blip_mean(0.0, _NODES)), gaussian_mean(blip_mean(1.0, _NODES))
    zero, one = (gaussian_mean(expit(INTERCEPT + _NODES + EFFECT * a)) for a in (0.0, 1.0))
    return zero, one


def truth(design: Design) -> float:
    """The average treatment effect of a design's law."""
    zero, one = arm_means(design.law)
    return one - zero


def blip_mean(a: Any, w: Any) -> Any:
    """``P(Y = 1 | A = a, W_0 = w)`` of the ``blip`` law."""
    return expit(-0.3 + 0.3 * w + a * (0.1 + 0.4 * w))


def draw(design: Design, seed: int) -> pd.DataFrame:
    """One sample of a design: ``W0``, ``W1``, and so on, ``A``, ``Y`` and any design column."""
    rng = np.random.default_rng(seed)
    if design.law == "site":
        for _ in range(MAX_REDRAWS):
            frame = _clustered(design, rng)
            if not shares_vary(frame):
                return frame
        raise RuntimeError(f"no silent draw in {MAX_REDRAWS} attempts")
    if design.law in CLUSTERED:
        return _clustered(design, rng)
    return _independent(design, rng)


def shares_vary(frame: pd.DataFrame) -> bool:
    """Whether the library reads the treatment shares of a clustered draw as varying."""
    treatment = frame["A"].to_numpy()
    codes = frame["cluster"].to_numpy()
    sizes = np.bincount(codes).astype(float)
    return bool(arms_vary_by_cluster([treatment == 0, treatment == 1], codes, sizes))


def _covariate_frame(w: np.ndarray) -> pd.DataFrame:
    return pd.DataFrame(w, columns=[f"W{j}" for j in range(w.shape[1])])


def _independent(design: Design, rng: np.random.Generator) -> pd.DataFrame:
    n, p, law = design.units, design.covariates, design.law
    w = rng.normal(size=(n, p))
    index = w.sum(axis=1) / np.sqrt(p)
    propensity: Any = design.treated
    if law == "spectrum":
        w = w * (SPECTRUM / (SPECTRUM + np.arange(p)))
    elif law == "skedastic":
        w[:, 1] = w[:, 0] > 1.0
        propensity = np.where(w[:, 1] == 1.0, 0.2, 0.5)
    elif law == "confounded":
        propensity = expit(0.5 * index)
    a = (rng.random(n) < propensity).astype(int)
    if law in {"linear", "spectrum"}:
        signal = index if law == "linear" else w[:, 0]
        y = signal + 0.25 * a + rng.normal(size=n)
    elif law == "skedastic":
        y = 0.1 * a + np.exp(0.5 * w[:, 0]) * rng.normal(size=n)
    else:
        if law == "flat":
            mean = 0.35 + 0.1 * a
        elif law == "blip":
            mean = blip_mean(a, w[:, 0])
        else:
            mean = expit(INTERCEPT + index + EFFECT * a)
        y = (rng.random(n) < mean).astype(float)
    frame = _covariate_frame(w)
    frame["A"] = a
    frame["Y"] = y
    if law == "weighted":
        weight = np.exp(LOG_WEIGHT_SD * rng.normal(size=n))
        frame["weight"] = weight / weight.mean()
    if law == "missing":
        frame["observed"] = (rng.random(n) < OBSERVED).astype(int)
        frame.loc[frame["observed"] == 0, "Y"] = np.nan
    return frame


def _clustered(design: Design, rng: np.random.Generator) -> pd.DataFrame:
    clusters = design.units
    codes = np.repeat(np.arange(clusters), CLUSTER_ROWS)
    n = codes.size
    w = rng.normal(size=(clusters, design.covariates))[codes]
    if design.law == "whole":
        a = (rng.permutation(clusters) % 2)[codes]
        mean = rng.uniform(0.15, 0.65, clusters)[codes] + 0.1 * a
    else:
        share = (
            rng.uniform(0.38, 0.62, clusters)[codes]
            if design.law == "site"
            else np.full(n, design.treated)
        )
        a = (rng.random(n) < share).astype(int)
        zero = rng.uniform(0.1, 0.7, clusters)[codes]
        one = rng.uniform(0.2, 0.8, clusters)[codes]
        mean = np.where(a == 1, one, zero)
    frame = _covariate_frame(w)
    frame["A"] = a
    frame["Y"] = (rng.random(n) < mean).astype(float)
    frame["cluster"] = codes
    return frame


def covariate_names(design: Design) -> list[str]:
    """The names of a design's covariates."""
    return [f"W{j}" for j in range(design.covariates)]


def outcome_learner(design: Design) -> Any:
    """A fresh outcome learner of a design."""
    return OUTCOME_LEARNERS[design.outcome](design.rows)


def fit(design: Design, frame: pd.DataFrame) -> Any:
    """The in-sample fit of one draw; every option a user would not set keeps its default."""
    prior = DummyClassifier(strategy="prior")
    settings: dict[str, Any] = {}
    data: dict[str, Any] = {}
    if design.law == "missing":
        settings["missingness_learner"] = prior
        data["delta"] = "observed"
    if design.law == "weighted":
        data["weights"] = "weight"
    if design.law in CLUSTERED:
        data["id"] = "cluster"
    if design.law == "blip":
        settings["learned_rule"] = LearnedRule()
    else:
        settings |= {"estimands": ("ate", "ey1", "ey0"), "reference": 0}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return (
            TMLE(
                outcome_learner=outcome_learner(design),
                treatment_learner=GLM() if design.mechanism == "logit" else prior,
                outcome_by_arm=design.by_arm,
                cross_fit=False,
                simultaneous=False,
                random_state=0,
                n_jobs=1,
                **settings,
            )
            .fit(frame, outcome="Y", treatment="A", covariates=covariate_names(design), **data)
            .single()
        )


#: The estimand of the learned-rule design; every other design reads the ATE.
RULE_ESTIMAND = "ey_learned_rule[learned rule]"


def target(design: Design) -> str:
    """The estimand a design reads."""
    return RULE_ESTIMAND if design.law == "blip" else "ate"


#: How the support reason of a learned rule past its studied width begins its sentence.
RULE_WIDTH_SENTENCE = "The rule was learned and evaluated on the same"


def names_width(estimate: Any) -> bool:
    """Whether an estimate's support reason says that its outcome model is too wide."""
    reason = estimate.support.reason
    return states_wide_design(reason) or RULE_WIDTH_SENTENCE in reason


def is_inside(estimate: Any) -> bool:
    """Whether an estimate's reason names neither a width past its limit nor an unread width.

    The design test checks that the library reads a width for every design.
    """
    return not (names_width(estimate) or states_unread_width(estimate.support.reason))


def is_supported(estimate: Any) -> bool:
    """Whether an estimate's interval reads supported."""
    return bool(estimate.support.label == "supported")


def replicate_truth(design: Design, frame: pd.DataFrame) -> float:
    """The truth one draw's fit is read against.

    The learned rule's target is the value of the rule learned from this draw.  The outcome model
    is refitted, and its rule treats where ``b_0 + b'W > 0``.  Given ``W_0``, the rest of the
    index is normal, so the value is one quadrature over ``W_0``.
    """
    if design.law != "blip":
        return truth(design)
    x = np.column_stack([frame["A"], frame[covariate_names(design)]])
    model = outcome_learner(design).fit(x, frame["Y"].to_numpy())
    return rule_value(np.asarray(model.diagnostics_.coef, dtype=float), design.covariates)


def rule_value(coefficients: np.ndarray, covariates: int) -> float:
    """The value of the rule of a fit on ``(1, A, W, A W)``, in the ``blip`` law."""
    shift = coefficients[1]
    slopes = coefficients[2 + covariates :]
    treats = norm.cdf((shift + slopes[0] * _NODES) / np.linalg.norm(slopes[1:]))
    values = treats * blip_mean(1.0, _NODES) + (1.0 - treats) * blip_mean(0.0, _NODES)
    return gaussian_mean(values)
