r"""The laws and designs of the ``in-sample-design-width-clusters`` study (X342).

Support row ``T12`` answers for an outcome model of 3 columns on as few as 40 clusters, a width
past the limit of .02 column per cluster (``StudiedDesign(3, 40, "clusters")``).  Where treatment
shares differ between clusters, the row counts effective clusters in the smaller arm.  For an arm
whose cluster shares have squared coefficient of variation ``v``, that count is about
``J / (1 + v)`` of ``J`` clusters, so the edge of the row starts at 40 clusters with nearly equal
shares and goes on past 80 clusters treated whole.  Each design at the edge has about 40 effective
clusters.

Every law has ``J`` clusters of equal size, independent cluster-level ``W ~ N(0, I_p)`` that moves
neither treatment nor outcome, and a binary outcome with ``E Y^0 = .4`` and ``E Y^1 = .5``.

==========  ======================================================================================
law         one draw
==========  ======================================================================================
``by_row``  ``A ~ B(p_c)`` by row, with ``p_c`` uniform or beta; ``Y ~ B(U_c^A)`` with independent
            ``U_c^0 ~ U(.1, .7)`` and ``U_c^1 ~ U(.2, .8)``
``whole``   a fixed number of clusters is treated; ``Y ~ B(U_c + .1 A)``, ``U_c ~ U(.15, .65)``
==========  ======================================================================================

**Conditioning.**  A conditioned ``by_row`` draw repeats its treatment until :func:`qualifies`:
the library's test reads the shares as different, and the effective count keeps the fit in the
normal-reference tier of ``T12``.  The loop draws treatment alone, before any covariate or
outcome exists, and treatment shares are independent of the outcome risks.  So the truth does not
move, and the draws are the population that ``T12`` labels.
"""

from __future__ import annotations

import warnings
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any, Literal

import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier

from cleverly._inference_status import FEW_CLUSTER_THRESHOLD
from cleverly.estimators import TMLE
from cleverly.inference.cluster import arms_vary_by_cluster, effective_clusters
from cleverly.learners import GLM

#: The targets of every fit, with their exact truths.
TRUTH: Mapping[str, float] = {"ate": 0.1, "ey1": 0.5, "ey0": 0.4, "rr": 1.25, "or": 1.5}
TARGETS = tuple(TRUTH)
#: The targets read on the log scale, where their standard error and interval are built.
RATIOS = ("rr", "or")
#: The most times a conditioned draw may repeat; the rarest design qualifies in 31% of draws.
MAX_REDRAWS = 400


@dataclass(frozen=True)
class ClusterDesign:
    """One law, size and width.

    Parameters
    ----------
    law : {"by_row", "whole"}
        A law of the module's table.
    clusters, cluster_rows : int
        The clusters, and the rows of each one.
    treatment : tuple
        ``("uniform", low, high)`` or ``("beta", a, b)``, the law of the cluster shares, or
        ``("fixed", treated)``, the number of treated clusters.
    covariates : int
        The cluster-level covariates; the outcome model has one more column, for treatment.
    mechanism : {"logit", "prior"}
        A logistic GLM in every covariate, or the observed share.
    conditioned : bool
        Whether a draw repeats until it :func:`qualifies`.
    """

    law: Literal["by_row", "whole"]
    clusters: int
    cluster_rows: int
    treatment: tuple[Any, ...]
    covariates: int = 2
    mechanism: Literal["logit", "prior"] = "logit"
    conditioned: bool = False

    @property
    def rows(self) -> int:
        """The rows of one draw."""
        return self.clusters * self.cluster_rows

    @property
    def columns(self) -> int:
        """The columns of the outcome model beside its intercept."""
        return self.covariates + 1


#: The designs at the edge of ``T12``, from the fewest clusters to the most.
EDGE: Mapping[str, ClusterDesign] = {
    "j40": ClusterDesign("by_row", 40, 200, ("uniform", 0.42, 0.58), conditioned=True),
    "j50": ClusterDesign("by_row", 50, 20, ("uniform", 0.1, 0.9), conditioned=True),
    "j68": ClusterDesign("by_row", 68, 20, ("beta", 0.25, 0.25), conditioned=True),
    "j80": ClusterDesign("whole", 80, 20, ("fixed", 40)),
    "j110": ClusterDesign("whole", 110, 20, ("fixed", 41)),
}
#: The clusters of ``j68`` with 21 columns.  It also differs in the constant propensity and in
#: drawing once.  Its low SE ratio needs both the width and the constant propensity.  On the same
#: clusters, 3 columns with the constant propensity read .98 and .99 (3,000 and 6,000 draws,
#: after the run), and 21 columns with the logistic propensity read .93, with redraws (8,000 draws)
#: and without (5,000).
WIDE: Mapping[str, ClusterDesign] = {
    "j68_wide": ClusterDesign(
        "by_row", 68, 20, ("beta", 0.25, 0.25), covariates=20, mechanism="prior"
    )
}
DESIGNS: Mapping[str, ClusterDesign] = {**EDGE, **WIDE}


def cluster_codes(design: ClusterDesign) -> np.ndarray:
    """The cluster of each row."""
    return np.repeat(np.arange(design.clusters), design.cluster_rows)


def qualifies(treatment: np.ndarray, codes: np.ndarray) -> bool:
    """Whether ``T12`` holds the fit of a draw whose treatment shares differ between clusters.

    It reads the treatment and the clusters, never the outcome.
    """
    arms = [treatment == 0, treatment == 1]
    if not arms_vary_by_cluster(arms, codes, np.bincount(codes).astype(float)):
        return False
    return effective_clusters(codes, arms=arms).rounded >= FEW_CLUSTER_THRESHOLD


def _treatment(design: ClusterDesign, rng: np.random.Generator) -> np.ndarray:
    kind, *values = design.treatment
    if kind == "fixed":
        treated = rng.permutation(design.clusters) < values[0]
        return treated.astype(int)[cluster_codes(design)]
    shares = getattr(rng, kind)(*values, design.clusters)[cluster_codes(design)]
    return (rng.random(design.rows) < shares).astype(int)


def draw_treatment(design: ClusterDesign, rng: np.random.Generator) -> tuple[np.ndarray, int]:
    """The treatment of one draw, and the attempts that it took."""
    codes = cluster_codes(design)
    for attempt in range(1, MAX_REDRAWS + 1):
        treatment = _treatment(design, rng)
        if not design.conditioned or qualifies(treatment, codes):
            return treatment, attempt
    raise RuntimeError(f"no qualifying draw in {MAX_REDRAWS} attempts")


def draw(design: ClusterDesign, seed: int) -> pd.DataFrame:
    """One sample of a design: ``W0``, ``W1``, and so on, ``A``, ``Y`` and ``cluster``."""
    rng = np.random.default_rng(seed)
    codes = cluster_codes(design)
    a, _ = draw_treatment(design, rng)
    w = rng.normal(size=(design.clusters, design.covariates))[codes]
    if design.law == "whole":
        mean = rng.uniform(0.15, 0.65, design.clusters)[codes] + 0.1 * a
    else:
        zero = rng.uniform(0.1, 0.7, design.clusters)[codes]
        one = rng.uniform(0.2, 0.8, design.clusters)[codes]
        mean = np.where(a == 1, one, zero)
    frame = pd.DataFrame(w, columns=covariate_names(design))
    frame["A"] = a
    frame["Y"] = (rng.random(design.rows) < mean).astype(float)
    frame["cluster"] = codes
    return frame


def covariate_names(design: ClusterDesign) -> list[str]:
    """The names of a design's covariates."""
    return [f"W{j}" for j in range(design.covariates)]


def fit(design: ClusterDesign, frame: pd.DataFrame) -> Any:
    """The in-sample fit of one draw, with every other option at its default."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return (
            TMLE(
                outcome_learner=GLM(),
                treatment_learner=(
                    GLM() if design.mechanism == "logit" else DummyClassifier(strategy="prior")
                ),
                cross_fit=False,
                simultaneous=False,
                random_state=0,
                n_jobs=1,
                estimands=TARGETS,
                reference=0,
            )
            .fit(
                frame,
                outcome="Y",
                treatment="A",
                covariates=covariate_names(design),
                id="cluster",
            )
            .single()
        )


def scaled_truth(target: str) -> float:
    """The truth of a target on the scale of its standard error: the log scale of a ratio."""
    return float(np.log(TRUTH[target])) if target in RATIOS else TRUTH[target]


def reading(estimate: Any, target: str) -> tuple[float, float]:
    """The estimate and the truth on the scale of its standard error."""
    value = estimate.log_psi if target in RATIOS else estimate.psi
    return float(value), scaled_truth(target)


def is_supported(result: Any) -> bool:
    """Whether every target of a fit reads supported under ``T12``."""
    return all(
        result[target].support.label == "supported" and result[target].support.row == "T12"
        for target in TARGETS
    )
