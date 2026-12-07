r"""The ``few_cluster_reference`` family of ``clustered-in-sample-tmle``.

Each draw holds ``J`` clusters, ``J`` in 40, 60 and 100, of one of two laws
(:data:`~tests.studies.clustered_in_sample_tmle.LAWS`). One in-sample fit per draw
(:func:`~tests.studies.clustered_in_sample_tmle.fit_result`) reports five estimands, and each
estimand writes three arms against its exact truth. The stream is
``stream_seed(record, stream, f"{law}/J{J}", replicate)`` with ``stream`` ``"property"`` for the
declared run and ``"smoke"`` for a smoke, which a declared run never draws.

======================  ==========  ==============================================================
arm                     role        construction
======================  ==========  ==============================================================
``normal_reference``    positive    the reported interval: the cluster-robust SE, normal quantile
``iid_normal_control``  control     the same point and quantile, the IID row SE
``t_reference``         diagnostic  the same point and SE, t with ``J - 2`` degrees of freedom
======================  ==========  ==============================================================

The risk ratio and the odds ratio are recorded on the log scale, the scale of their interval:
the estimate is the log of the reported ratio, the truth the log of the true ratio, the SE the
reported (log-scale) SE, and ``covered`` reads the reported interval.

**Gated rule** (declared before any run): the registered two-clause rule of the clustered
interval, :func:`~tests.studies.evidence.property_verdicts.few_cluster_reference_verdicts`, the
rule ``T11`` rests on below 40 clusters. On each positive: G1, the exact 99% lower end of
coverage at least ``margins.coverage_floor`` (0.90); G2, the bias inside 0.25 empirical SD. On
each control: the 99% upper end of the paired ratio (mean IID SE over mean cluster SE of the
same fits) below 0.80, and the paired positive's SE-ratio upper end at most 1.20. A diagnostic
arm states no verdict. The control can fail on every gated cell: the law's IID-to-cluster ratio
is 0.41 to 0.75 (:data:`~tests.studies.clustered_in_sample_tmle.LAW_IID_RATIOS`), so a variance
that ignored the clustering would read that ratio, and the design test shows its 99% upper end
clears 0.80 at the declared R.

**Reported calibration reading** (declared, not gated). Every positive also publishes its 99%
SE-ratio interval and its exact coverage interval. The row thread reads each against the
calibration band (SE ratio in 0.93 to 1.07, coverage in 0.92 to 0.98) and publishes the reading
of ``guide/studies.md`` "Red cells": *calibrated* when both lie inside; *finite-sample* when the
SE-ratio interval contains 1, the coverage upper end is at least 0.95 and no defect is found;
*conservative* as that guide defines it; otherwise *defect suspect*, diagnosed first. The
committed ``J = 39`` normal-reference readings of the same fit on the same laws
(``few-cluster-arm-means`` and ``few-cluster-floor-tmle``: SE ratio 0.969 to 0.982, coverage
0.930 to 0.940) predict that some ``J = 40`` cells read finite-sample, the reason the t reference
exists below 40. A finite-sample calibration reading does not block the support row, which rests
on the gated rule, as ``T11`` does.

**Red-cell readings of the gated rule** (declared before any run). The policy is
``reporting``. A red positive or control is a defect suspect and is diagnosed before anything
else (paired arms on fresh seeds, the curve and the cluster sums first). A positive red on G1
whose SE-ratio interval contains 1, whose coverage interval reaches 0.95 at its upper end, and
whose diagnosis finds no defect reads *finite-sample*; it is published red and the support row
for its law, count and family is not added (the row covers only counts at or above the largest
count with a red, or none). A red control means the cell cannot see the clustering, which the
law-level ratio excludes; it is a study defect, repaired under a fresh declaration. No cell is
re-sized, re-drawn, dropped or relabelled after a verdict is seen.

A fit that raises a recordable error, or returns a non-finite estimate or SE, is a failed
replication of every cell of its draw (one key per draw). The draw is made outside the fit, so a
sampler error stops the run.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any, Final

import numpy as np
import pandas as pd
from scipy.stats import norm, t

from cleverly.inference import influence_variance
from tests.parallel import STUDY_JOBS
from tests.studies.clustered_in_sample_tmle import (
    ARMS,
    CLUSTER_COUNTS,
    CLUSTER_ROWS,
    ESTIMANDS,
    FAMILY,
    LAWS,
    LOG_SCALE,
    PROPERTY_REPLICATES,
    STUDY,
    TAGS,
    cell_name,
    draw,
    fit_result,
    law_truth,
)
from tests.studies.evidence import property_verdicts
from tests.studies.evidence.properties import PropertyCell, control_row, replicate_row
from tests.studies.evidence.property_verdicts import (
    FEW_CLUSTER_COLUMNS,
    apply_shared_verdicts,
    few_cluster_reference_verdicts,
    finish,
)
from tests.studies.evidence.replication import fit_properties
from tests.studies.evidence.schema import reported_pvalue
from tests.studies.evidence.seeds import stream_seed

NORMAL_CRITICAL: Final[float] = float(norm.ppf(1.0 - STUDY.margins.alpha / 2.0))
#: The stream of the declared run, and the stream of a smoke, which a declared run never draws.
PROPERTY_STREAM: Final[str] = "property"
SMOKE_STREAM: Final[str] = "smoke"


def t_critical(df: int) -> float:
    """The two-sided t quantile with ``df`` degrees of freedom."""
    return float(t.ppf(1.0 - STUDY.margins.alpha / 2.0, df))


@dataclass(frozen=True)
class DeclaredLaw:
    """The law one cell reads, by name, with its exact truth under each tag.

    Parameters
    ----------
    name : str
        One of :data:`~tests.studies.clustered_in_sample_tmle.LAWS`, with ``/J<count>`` after it.
    """

    name: str

    def truth(self) -> dict[str, float]:
        """The exact truth of every tag of the law; the ratios on the log scale."""
        return law_truth(self.name.split("/", 1)[0])


def sample_seed(stream: str, law: str, clusters: int, replicate: int) -> int:
    """The seed of one draw: every cell of ``(law, clusters)`` reads the same sample."""
    return stream_seed(STUDY, stream, f"{law}/J{clusters}", replicate)


def declared_cells() -> tuple[PropertyCell, ...]:
    """Every published cell, with its law, its estimand tag and the root of its stream."""
    return tuple(
        PropertyCell(
            property=FAMILY,
            cell=cell_name(law, clusters, estimand, arm),
            dgp=DeclaredLaw(f"{law}/J{clusters}"),
            outcome_learner=lambda: None,
            treatment_learner=lambda: None,
            n=CLUSTER_ROWS * clusters,
            replicates=PROPERTY_REPLICATES,
            seed=sample_seed(PROPERTY_STREAM, law, clusters, 0),
            role=role,
            estimand=TAGS[estimand],
        )
        for law in LAWS
        for clusters in CLUSTER_COUNTS
        for estimand in ESTIMANDS
        for arm, role in ARMS
    )


#: The arms of one law, count and estimand: each control with its positive and diagnostic.
PROPERTY_GROUPS: Final[Mapping[str, tuple[tuple[str, ...], ...]]] = {
    FAMILY: tuple(
        tuple(cell_name(law, clusters, estimand, arm) for arm, _ in ARMS)
        for law in LAWS
        for clusters in CLUSTER_COUNTS
        for estimand in ESTIMANDS
    )
}


def published_cells() -> tuple[str, ...]:
    """The cell names, in the order :func:`declared_cells` declares them."""
    return tuple(cell.cell for cell in declared_cells())


def _positive_row(
    estimand: str, estimate: Any, truth: float, common: Mapping[str, Any]
) -> dict[str, Any]:
    """The reported interval of one estimate, on the scale its interval is formed on."""
    if estimand not in LOG_SCALE:
        return replicate_row(
            truth=truth, estimate=estimate, alpha=STUDY.margins.alpha, role="positive", **common
        )
    low, high = estimate.plugin_interval
    return {
        "property": common["property_name"],
        "cell": common["cell"],
        "role": "positive",
        "replicate": common["replicate"],
        "n": common["n"],
        "requested_replicates": common["requested"],
        "failed_replicates": 0,
        "truth": truth,
        "estimate": float(math.log(float(estimate.psi))),
        "std_error": float(estimate.plugin_std_error),
        "covered": int(float(low) <= math.exp(truth) <= float(high)),
        "rejected": int(reported_pvalue(estimate) < STUDY.margins.alpha),
    }


#: One key per draw: ``(stream, law, J, replicate, requested)``.
_Key = tuple[str, str, int, int, int]


def _draw(key: _Key) -> pd.DataFrame:
    stream, law, clusters, replicate, _ = key
    return draw(law, clusters, sample_seed(stream, law, clusters, replicate))


def _cells_of(key: _Key) -> list[str]:
    """The ``family/cell`` names one draw's fit fills."""
    _, law, clusters, _, _ = key
    return [
        f"{FAMILY}/{cell_name(law, clusters, estimand, arm)}"
        for estimand in ESTIMANDS
        for arm, _ in ARMS
    ]


def _cell_of(key: _Key) -> str:
    _, law, clusters, _, _ = key
    return f"{FAMILY}/{cell_name(law, clusters, ESTIMANDS[0], ARMS[0][0])}"


def _replicate_of(key: _Key) -> int:
    return key[3]


def _cell_rows(key: _Key, frame: pd.DataFrame) -> list[dict[str, Any]]:
    """The three arms of each estimand of one draw's fit."""
    _, law, clusters, replicate, requested = key
    truths = law_truth(law)
    result = fit_result(frame)
    cluster = frame["cluster"].to_numpy()
    n = CLUSTER_ROWS * clusters
    rows: list[dict[str, Any]] = []
    for estimand in ESTIMANDS:
        estimate = result[estimand]
        if estimate.reference_df is not None:
            raise AssertionError(
                f"{estimand} at J = {clusters} reports reference_df {estimate.reference_df}"
            )
        truth = truths[TAGS[estimand]]
        cells = {arm: cell_name(law, clusters, estimand, arm) for arm, _ in ARMS}
        common: dict[str, Any] = {
            "property_name": FAMILY,
            "replicate": replicate,
            "n": n,
            "requested": requested,
        }
        positive = _positive_row(
            estimand, estimate, truth, {**common, "cell": cells["normal_reference"]}
        )
        point, standard_error = float(positive["estimate"]), float(positive["std_error"])
        curve = np.asarray(estimate.influence_curve, dtype=float)
        if not math.isclose(
            float(np.sqrt(influence_variance(curve, cluster))), standard_error, rel_tol=1e-9
        ):
            raise AssertionError(f"{estimand}: the curve does not give the reported SE")
        rows.append(positive)
        rows.append(
            control_row(
                cell=cells["iid_normal_control"],
                truth=truth,
                estimate=point,
                standard_error=float(np.sqrt(influence_variance(curve))),
                critical=NORMAL_CRITICAL,
                **common,
            )
        )
        rows.append(
            control_row(
                cell=cells["t_reference"],
                truth=truth,
                estimate=point,
                standard_error=standard_error,
                critical=t_critical(clusters - 2),
                role=property_verdicts.DIAGNOSTIC_ROLE,
                **common,
            )
        )
    return rows


#: The share of a cell's requested replications that the accounting lets a run lose. Up to
#: ``floor(0.01 R)`` lost replicates are judged by the worst case of each clause; one more is
#: ``bound exceeded``.
FAILURE_BOUND: Final[float] = 0.01

#: The draw-level statistic the accounting reports for each lost replicate.
PROPERTY_WITNESS = property_verdicts.SAMPLE_WITNESS


def keys(budget: int | None = None, *, stream: str = PROPERTY_STREAM) -> list[_Key]:
    """Every key of a run: one per law, count and replicate."""
    replicates = PROPERTY_REPLICATES if budget is None else budget
    return [
        (stream, law, clusters, replicate, replicates)
        for law in LAWS
        for clusters in CLUSTER_COUNTS
        for replicate in range(replicates)
    ]


def generate_property_rows(
    *, n_jobs: int = STUDY_JOBS, budget: int | None = None, stream: str = PROPERTY_STREAM
) -> pd.DataFrame:
    """Fit every replication; ``budget`` caps each cell and ``stream`` names a smoke's draws."""
    outcomes = fit_properties(
        keys(budget, stream=stream),
        _cell_rows,
        cells_of=_cells_of,
        cell_of=_cell_of,
        replicate_of=_replicate_of,
        n_jobs=n_jobs,
        draw=_draw,
    )
    return pd.DataFrame([row for result in outcomes for row in result])


def summarize_properties(rows: pd.DataFrame) -> pd.DataFrame:
    """Apply the declared rule; the policy is ``reporting``, so red cells are published."""
    summary, rates = apply_shared_verdicts(
        rows, STUDY, extra_columns=FEW_CLUSTER_COLUMNS, rate_labels=()
    )
    few_cluster_reference_verdicts(summary, rows, STUDY, PROPERTY_GROUPS[FAMILY])
    return finish(summary, rates)
