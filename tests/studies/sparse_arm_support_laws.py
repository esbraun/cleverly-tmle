r"""Laws, truths and fits of the ``sparse-arm-support`` study.

X151-F5 plan section 7 reruns development studies D5 and D6 (plans repository,
``rows/X151/fixes/F5/``: ``d3/d3laws.py``, ``d3/d3.py``, ``d5/d5cells.py``, ``d6/d6cells.py``)
on the study's own seed streams. This module ports D3's laws and fit settings unchanged and adds
the scale law (plan rev 4.1) and control 4's law; :mod:`tests.studies.sparse_arm_support`
declares the cells, the readings and the gates.

**Laws.** :math:`W \sim N(0, I_6)` and D2's outcome
:math:`Y \sim \mathrm{Bernoulli}(\mathrm{expit}(-0.4 + 0.7a + 0.8W_0 - 0.5W_1 + 0.4aW_3))`
(:func:`~tests.studies.cluster_mass_concentration_laws.q_bin`), no cluster effect, on ``J``
clusters of ``M`` rows (100 of 20 unless the law says otherwise):

- ``mix`` (``k``, ``hi``, ``lo``): ``k`` clusters drawn at random get propensity ``hi``, the rest
  ``lo``; the high-cluster indicator is the covariate ``v``.
- ``smooth`` (``gmin``, ``b``): :math:`\mathrm{logit}\,g = \mathrm{logit}(g_{min}) + b\Phi(W_0)`;
  the mirror :math:`\mathrm{logit}(1 - g_{min}) - b\Phi(W_0)`. No ``v``.
- ``weighted``: ``mix`` with sampling weights :math:`e^{\sigma z}` times ``fac`` in the low
  clusters, :math:`z \sim N(0, 1)`, normalised to mean 1. The weights are independent of
  :math:`(W, Y^a)`, so the truths are ``mix``'s. With ``wclust`` true, :math:`z` is drawn once
  per cluster, so the weights are constant in a cluster: a clustered fit's cluster count
  :math:`c_S` then reads the clusters' weights while the row count :math:`c_{lab}` reads about
  ``M`` times as many rows (the 0.2.12 plan's ``W_heavy_cl``).
- ``arm3``: arm 2 at ``p_high`` in the ``k`` high clusters and ``p_low`` elsewhere, arms 0 and 1
  split the rest; the outcome reads :math:`\min(A, 1)` and adds ``shift`` on arm 2.
- ``d2``: D2's ``iid_equal100`` or ``ct_equal100``, drawn by
  :func:`~tests.studies.cluster_mass_concentration_laws.point_draw`.

A law with ``noise`` (revision F18, ``scale_noise30``) appends that many :math:`N(0, 1)` columns
``z0, z1, ...``, drawn after the rest of the replicate, to the covariates: the propensity reads
them and the outcome model drops them (:func:`fit`), so the truths are the law's without them.

**Fit modifiers** (revision F18, :func:`fit`'s ``modifier``): ``rigid_q``, P04's arm a6 outcome
model (a logistic regression on ``A``, :math:`W_0, \dots, W_5` and :math:`AW_3`, without ``v``),
which misses the cluster structure the propensity reads; ``v_only``, the correct parametric
propensity (an unpenalized logistic regression on ``v`` alone), the control M-null; ``drtmle``,
:class:`~cleverly.estimators.DRTMLE` in place of TMLE at the same learners, its reduced
regressions by least squares.

**Truths.** :func:`law_truths` integrates by Gauss-Hermite quadrature, 120 nodes in each of
:math:`W_0, W_1, W_3`, the only covariates the outcome and the propensity read; the ``d2`` laws
take D2's truths. ``sparse_arm_support_inputs.json`` records D5's values, which the ``truths``
command and the design test recompute.
"""

from __future__ import annotations

import warnings
from typing import Any, Final

import numpy as np
import pandas as pd
from scipy.special import expit, logit
from scipy.stats import norm

from tests.studies import cluster_mass_concentration_laws as d2

#: Clusters and rows per cluster of a law that names none (n = 2,000).
J: Final[int] = 100
M: Final[int] = 20
#: The covariate names (S1's).
COV: Final[tuple[str, ...]] = d2.COV
#: Gauss-Hermite nodes per integrated covariate.
NODES: Final[int] = 120
#: The fit modifiers :func:`fit` takes.
MODIFIERS: Final[tuple[str, ...]] = ("none", "rigid_q", "v_only", "drtmle")


def _lq(a: Any, W: np.ndarray) -> np.ndarray:
    p = d2.q_bin(a, W)
    return np.log(p / (1 - p))


def _smooth(law: dict[str, Any], s: Any) -> Any:
    if law["mirror"]:
        return expit(logit(1 - law["gmin"]) - law["b"] * s)
    return expit(logit(law["gmin"]) + law["b"] * s)


def draw(law: dict[str, Any], rng: np.random.Generator) -> tuple[pd.DataFrame, list[str]]:
    """One replicate of ``law``: the frame (``A``, ``Y``, ``cl``, ``w``) and the covariates."""
    t = law["type"]
    if t == "d2":
        d2_law = law["d2"].split("_")[0]
        d, cov, _cl, _w = d2.point_draw({"law": d2_law, "design": "equal100"}, rng)
        return d, cov
    n_clusters, size = int(law.get("J", J)), int(law.get("M", M))
    cl = np.repeat(np.arange(n_clusters), size)
    n = cl.size
    W = rng.normal(size=(n, 6))
    d = pd.DataFrame(W, columns=list(COV))
    cov = list(COV)
    hv = np.zeros(n, bool)
    if t in ("mix", "weighted", "arm3"):
        high = np.zeros(n_clusters, bool)
        high[rng.permutation(n_clusters)[: law["k"]]] = True
        hv = high[cl]
        d["v"] = hv.astype(float)
        cov.append("v")
    if t in ("mix", "weighted"):
        A = rng.binomial(1, np.where(hv, law["hi"], law["lo"]))
        lq = _lq(A, W)
    elif t == "smooth":
        A = rng.binomial(1, _smooth(law, norm.cdf(W[:, 0])))
        lq = _lq(A, W)
    elif t == "arm3":
        p2 = np.where(hv, law["p_high"], law["p_low"])
        p1 = (1 - p2) / 2
        u = rng.random(n)
        A = np.where(u < p2, 2, np.where(u < p2 + p1, 1, 0))
        lq = np.where(A == 0, _lq(0, W), _lq(1, W)) + law["shift"] * (A == 2)
    else:
        raise ValueError(f"unknown law type {t!r}")
    d["A"] = A
    d["Y"] = rng.binomial(1, expit(lq)).astype(float)
    d["cl"] = cl
    if t == "weighted":
        z = rng.normal(size=n_clusters)[cl] if law.get("wclust") else rng.normal(size=n)
        w = np.exp(law["sig"] * z) * np.where(hv, 1.0, law["fac"])
        d["w"] = w / w.mean()
    else:
        d["w"] = 1.0
    for k in range(int(law.get("noise", 0))):
        d[f"z{k}"] = rng.standard_normal(n)
        cov.append(f"z{k}")
    return d, cov


def law_truths(law: dict[str, Any], d2_truths: dict[str, dict[str, float]]) -> dict[str, float]:
    """The truths of ``law`` keyed by the library's estimand names.

    ``d2_truths`` are D2's recorded truths by law (``iid``, ``ct``), which the ``d2`` laws
    (``iid_equal100``, ``ct_equal100``) take.
    """
    if law["type"] == "d2":
        return dict(d2_truths[law["d2"].split("_")[0]])
    pts, wts = np.polynomial.hermite_e.hermegauss(NODES)
    wts = wts / np.sqrt(2 * np.pi)
    w0, w1, w3 = pts[:, None, None], pts[None, :, None], pts[None, None, :]
    m = wts[:, None, None] * wts[None, :, None] * wts[None, None, :]

    def q(a: float, shift: float = 0.0) -> Any:
        return expit(-0.4 + 0.7 * a + 0.8 * w0 - 0.5 * w1 + 0.4 * a * w3 + shift)

    p1, p0 = q(1.0), q(0.0)
    ey1, ey0 = float((m * p1).sum()), float((m * p0).sum())
    out = {"ate": ey1 - ey0, "ey1": ey1, "ey0": ey0}
    if law["type"] in ("mix", "weighted"):
        out["att"] = out["ate"]  # the propensity reads only the cluster, independent of W
    elif law["type"] == "smooth":
        g = _smooth(law, norm.cdf(w0))
        out["att"] = float((m * g * (p1 - p0)).sum() / (m * g).sum())
    elif law["type"] == "arm3":
        ey2 = float((m * q(1.0, law["shift"])).sum())
        # The propensity reads the cluster only, independent of W, so the ATT of each arm
        # against 0 is its ATE, as on the mix laws.
        out = {
            "ey[0.0]": ey0,
            "ey[1.0]": ey1,
            "ey[2.0]": ey2,
            "ate[1.0 vs 0.0]": ey1 - ey0,
            "ate[2.0 vs 0.0]": ey2 - ey0,
            "att[1.0 vs 0.0]": ey1 - ey0,
            "att[2.0 vs 0.0]": ey2 - ey0,
        }
    return out


def _rigid_q() -> Any:
    """P04 a6's outcome model: a logistic regression on ``A``, ``W0``-``W5`` and ``A W3``.

    The outcome design is ``[A, W0, ..., W5, v, ...]``, so the first seven columns and the
    product of the first and fifth.
    """
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import FunctionTransformer

    def features(x: Any) -> np.ndarray:
        x = np.asarray(x, dtype=float)
        return np.column_stack([x[:, 0:7], x[:, 0] * x[:, 4]])

    return Pipeline(
        [("f", FunctionTransformer(features)), ("m", LogisticRegression(max_iter=2000))]
    )


def _first_columns(k: int, learner: Any) -> Any:
    """``learner`` on the first ``k`` columns of its design (a noise law's ``z`` columns dropped)."""
    from sklearn.compose import ColumnTransformer
    from sklearn.pipeline import Pipeline

    keep = ColumnTransformer([("keep", "passthrough", list(range(k)))], remainder="drop")
    return Pipeline([("keep", keep), *learner.steps])


def _v_only(cov: list[str]) -> Any:
    """The correct parametric propensity: an unpenalized logistic regression on ``v`` alone."""
    from sklearn.compose import ColumnTransformer
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import Pipeline

    keep = ColumnTransformer([("v", "passthrough", [cov.index("v")])], remainder="drop")
    # ``C=inf`` is "no penalty" under every scikit-learn release (1.10 removed ``penalty=None``).
    return Pipeline([("v", keep), ("m", LogisticRegression(C=np.inf, max_iter=2000))])


def fit(
    law: dict[str, Any],
    d: pd.DataFrame,
    cov: list[str],
    *,
    estimands: tuple[str, ...],
    cross_fit: bool,
    clustered: bool,
    learner: str,
    random_state: int,
    modifier: str = "none",
) -> Any:
    """D3's fit: TMLE at the cell's settings, D2's learners unless ``learner`` is ``default``.

    A three-arm law takes the default estimands (``ey[a]`` and ``ate[a vs 0.0]``) unless the cell
    reads the ATT, which it requests as ``att`` (one ``att[a vs 0.0]`` per arm); a weighted law
    passes its sampling weights; ``clustered`` passes the cluster column as ``id``; a noise law's
    outcome model drops its noise columns; ``modifier`` is one of :data:`MODIFIERS`.
    """
    from cleverly.estimators import DRTMLE, TMLE

    if modifier not in MODIFIERS:
        raise ValueError(f"unknown modifier {modifier!r}")
    kw: dict[str, Any] = {"random_state": random_state, "cross_fit": cross_fit}
    if law["type"] != "arm3":
        kw["estimands"] = estimands
    elif any(e.split("[", 1)[0] == "att" for e in estimands):
        kw["estimands"] = ("att",)
    if learner == "c1":
        q, g = d2.learners()
        if modifier == "rigid_q":
            q = _rigid_q()
        elif modifier == "v_only":
            g = _v_only(cov)
        noise = int(law.get("noise", 0))
        if noise:
            q = _first_columns(1 + len(cov) - noise, q)
        kw.update(outcome_learner=q, treatment_learner=g)
    elif learner != "default" or modifier != "none" or law.get("noise"):
        raise ValueError(f"unknown learner {learner!r} or a modifier on the default learner")
    fk: dict[str, Any] = {"outcome": "Y", "treatment": "A", "covariates": cov}
    if clustered:
        fk["id"] = "cl"
    if law["type"] == "weighted":
        fk["weights"] = "w"
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        if modifier == "drtmle":
            from sklearn.linear_model import LinearRegression

            # The reduced regressions have signed targets, so they take least squares (the
            # canonical DR-TMLE studies' choice); the reduced treatment regression takes g's.
            kw.update(
                reduced_outcome_learner=LinearRegression(),
                reduced_mechanism_residual_learner=LinearRegression(),
            )
            return DRTMLE(**kw).fit(d, **fk).single()
        return TMLE(**kw).fit(d, **fk).single()
