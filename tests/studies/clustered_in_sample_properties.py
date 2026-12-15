r"""The ``few_cluster_reference`` family of ``clustered-in-sample-tmle``.

Each draw holds ``J`` clusters, ``J`` in 40, 60 and 100, of one of three laws
(:data:`~tests.studies.clustered_in_sample_tmle.LAWS`: equal clusters, informative unequal
sizes, and the informative law cluster-randomized). One in-sample fit per draw
(:func:`~tests.studies.clustered_in_sample_tmle.fit_result`) reports five estimands, and each
estimand writes three arms against its exact truth. The stream is
``stream_seed(record, stream, f"{law}/J{J}", replicate)`` with ``stream`` ``"property"`` for the
declared run, ``"pilot"`` for the pre-declaration pilot (:func:`pilot_summary`) and ``"smoke"``
for a smoke; a declared run draws neither of the last two.

======================  ==========  ==============================================================
arm                     role        construction
======================  ==========  ==============================================================
``normal_reference``    positive    the reported interval (normal in the original record)
``iid_normal_control``  control     the same point with the IID row SE and normal quantile
``t_reference``         diagnostic  the same point and SE, t with ``J - 2`` degrees of freedom
======================  ==========  ==============================================================

The risk ratio and the odds ratio are recorded on the log scale, the scale of their interval:
the estimate is the log of the reported ratio, the truth the log of the true ratio, the SE the
reported (log-scale) SE, and ``covered`` reads the reported interval.

**Gated rule** (declared before any run).

* At every count, the registered two-clause rule of the clustered interval,
  :func:`~tests.studies.evidence.property_verdicts.few_cluster_reference_verdicts`, the rule
  ``T11`` rests on below 40 clusters. On each positive: G1, the exact 99% lower end of coverage
  at least ``margins.coverage_floor`` (0.90); G2, the bias inside 0.25 empirical SD. On each
  control: the 99% upper end of the paired ratio (mean IID SE over mean cluster SE of the same
  fits) below 0.80, and the paired positive's SE-ratio upper end at most 1.20. A diagnostic arm
  states no verdict. The control can fail on every gated cell: the law's IID-to-cluster ratio
  is 0.41 to 0.75 (:data:`~tests.studies.clustered_in_sample_tmle.LAW_IID_RATIOS`), and the
  design test shows its 99% upper end clears 0.80 at the declared R, and that G1 rejects the IID
  arm.
* At :data:`~tests.studies.clustered_in_sample_tmle.BAND_COUNTS` (100) each positive also
  answers to the calibration band of ``clustered-tmle`` and ``clustered-unequal-cvtmle`` (the
  positive rule of ``clustered_inference_verdicts``): the 99% SE-ratio interval inside
  ``margins.calibration_se_ratio`` (0.93 to 1.07) and the exact 99% coverage interval inside
  ``margins.calibration_coverage`` (0.92 to 0.98). :data:`PROPERTY_RULES` declares both clauses
  for the failure accounting.

**Reported band at 40 and 60** (declared before any run). Every positive at 40 and 60 also
publishes its 99% SE-ratio interval and its exact coverage interval. They are read against the
same band and reported only: a miss there is no red, takes no route and moves no row; the
support row's limits quote the measured readings.

**Red-cell readings** (declared before any run). The policy is ``reporting``. Every red cell is
a defect suspect and is diagnosed before anything else (paired arms on fresh seeds; the curve
and the cluster sums first). A red G1 or G2 at any count, a red control at any count, or a red
band at 100 means no support row is registered from this run, and X182-F8 stays open. A band
red at 100 is then routed by ``guide/studies.md`` "Red cells" (finite-sample, conservative or
defect suspect, by its declared intervals and the diagnosis).

One reading is declared for the cluster-randomized law. If every red cell is an
``unequal_crt`` cell, the diagnosis finds no defect, and the same cell's ``t_reference`` arm
also reads low (coverage below 0.95), the shortfall is read as the normal reference's, at the
number of clusters per arm (about ``J / 2``), not as a defect of the fit. X182-F8 then stays
open, and a roadmap item covers the reference interval for cluster-randomized arm means
(clusters per arm). No row is registered from this run in that case either.

No cell is re-sized, re-drawn, dropped or relabelled after a verdict is seen.

A fit that raises a recordable error, or returns a non-finite estimate or SE, is a failed
replication of every cell of its draw (one key per draw). The draw is made outside the fit, so a
sampler error stops the run.
"""

from __future__ import annotations

import dataclasses
import math
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any, Final

import numpy as np
import pandas as pd
from scipy.stats import kurtosis, norm, t

from cleverly.inference import influence_variance
from cleverly.inference.cluster import cluster_reference_df, effective_clusters
from tests.parallel import STUDY_JOBS
from tests.studies.clustered_in_sample_tmle import (
    ARMS,
    BAND_COUNTS,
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
from tests.studies.evidence import property_failures, property_verdicts
from tests.studies.evidence.inference import Interval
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


#: The relative tolerance between the reported SE and :func:`cluster_robust_se`.
CLUSTER_SE_TOLERANCE: Final[float] = 1e-9


def cluster_robust_se(curve: np.ndarray, cluster: np.ndarray) -> float:
    r"""The cluster-robust SE of a curve, computed here from the drawn labels.

    Delete one cluster at a time from the linearised mean, centring each cluster
    total by its share of the overall total. This check uses the drawn labels and
    no package cluster code. The separate arm multiplier applies after this step.
    """
    codes = np.unique(np.asarray(cluster), return_inverse=True)[1]
    sums = np.bincount(codes, weights=np.asarray(curve, dtype=float))
    shares = np.bincount(codes) / curve.size
    deleted = (sums - shares * sums.sum()) / (1.0 - shares)
    return float(np.sqrt((sums.size - 1) / sums.size * (deleted @ deleted)) / curve.size)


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
        leverage = estimate.leverage
        multiplier = (
            1.0 if leverage is None or not leverage.scales_variance else leverage.multiplier
        )
        hand = cluster_robust_se(curve, cluster) * math.sqrt(multiplier)
        if not math.isclose(hand, standard_error, rel_tol=CLUSTER_SE_TOLERANCE):
            raise AssertionError(
                f"{estimand}: the reported SE {standard_error!r} is not the cluster-robust SE "
                f"{hand!r} of the drawn clusters"
            )
        # The registered arm name predates X151. Effective cluster counts can now
        # require a t reference even with at least 40 distinct cluster labels.
        arms = tuple(frame["A"].to_numpy() == a for a in (0, 1))
        expected = cluster_reference_df(effective_clusters(cluster, curve=curve, arms=arms))
        if estimate.reference_df != expected:
            raise AssertionError(
                f"{estimand} at J = {clusters} reports reference_df {estimate.reference_df}, "
                f"expected {expected}"
            )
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
    band_verdicts(summary)
    return finish(summary, rates)


def band_count(cell: str) -> bool:
    """Whether ``cell`` is at a count where the positive answers to the calibration band."""
    return any(f"__j{clusters}__" in cell for clusters in BAND_COUNTS)


def band_verdicts(summary: pd.DataFrame) -> None:
    """At :data:`BAND_COUNTS`, a positive passes only inside the calibration band as well.

    The SE-ratio interval is the one ``few_cluster_reference_verdicts`` published on the cell's
    own seed; the coverage interval is the exact interval of the shared summary.
    """
    margins = STUDY.margins
    rows = (
        (summary["property"] == FAMILY)
        & (summary["role"] == "positive")
        & summary["cell"].map(band_count)
    )
    for index in summary.index[rows.to_numpy()]:
        ratio = Interval(
            float(summary.loc[index, "se_ratio_ci_lower"]),
            float(summary.loc[index, "se_ratio_ci_upper"]),
        )
        coverage = Interval(
            float(summary.loc[index, "coverage_ci_lower"]),
            float(summary.loc[index, "coverage_ci_upper"]),
        )
        inside = bool(
            ratio.within(*margins.calibration_se_ratio)
            and coverage.within(*margins.calibration_coverage)
        )
        passed = bool(summary.loc[index, "passed"]) and inside
        summary.loc[index, "passed"] = passed
        summary.loc[index, "property_passed"] = passed


def _band_applies(ctx: Any, row: pd.Series) -> bool:
    return str(row["role"]) == "positive" and band_count(str(row["cell"]))


#: The registered rule with the two band clauses on the positives at :data:`BAND_COUNTS`, so the
#: failure accounting judges a lost draw by what the verdict reads.
PROPERTY_RULES = (
    dataclasses.replace(
        property_verdicts.few_cluster_rule(),
        clauses=(
            *property_verdicts.few_cluster_rule().clauses,
            property_failures.se_interval_clause(
                "se ratio in calibration band at the band counts",
                which="se_ratio",
                judge=property_failures.band_judge(lambda ctx: ctx.margins.calibration_se_ratio),
                seed=lambda ctx, row: stream_seed(ctx.record, FAMILY, str(row["cell"])),
                applies=_band_applies,
            ),
            property_failures.proportion_clause(
                "coverage in calibration band at the band counts",
                statistic="S2",
                judge=property_failures.band_judge(lambda ctx: ctx.margins.calibration_coverage),
                applies=_band_applies,
            ),
        ),
    ),
)


#: The pilot: draws per cell, and the counts it reads. Every law at every declared count, at
#: the size of a committed ``J = 39`` cell, so that every gated cell is sized at its own reading
#: and the pilot's own uncertainty is small enough for the predictive sizing.
PILOT_STREAM: Final[str] = "pilot"
PILOT_REPLICATES: Final[int] = 6_000
PILOT_COUNTS: Final[tuple[int, ...]] = CLUSTER_COUNTS


def pilot_summary(*, n_jobs: int = STUDY_JOBS, replicates: int = PILOT_REPLICATES) -> pd.DataFrame:
    """Coverage, SE ratio, standardized bias and kurtosis of every arm, on the pilot stream.

    One row per ``(law, J, estimand, arm)`` at :data:`PILOT_COUNTS`; the design test sizes every
    gated cell at its own reading, with the pilot's uncertainty propagated. The pilot stream is not the declared stream, so the declared run
    never reads a pilot draw.
    """
    keys = [
        (PILOT_STREAM, law, clusters, replicate, replicates)
        for law in LAWS
        for clusters in PILOT_COUNTS
        for replicate in range(replicates)
    ]
    outcomes = fit_properties(
        keys,
        _cell_rows,
        cells_of=_cells_of,
        cell_of=_cell_of,
        replicate_of=_replicate_of,
        n_jobs=n_jobs,
        draw=_draw,
        checkpoint=None,
    )
    rows = pd.DataFrame([row for result in outcomes for row in result])
    out = []
    for cell, group in rows.groupby("cell", sort=False):
        head, law, count, arm = str(cell).split("__")
        errors = group["estimate"].to_numpy() - group["truth"].to_numpy()
        spread = float(np.std(group["estimate"].to_numpy(), ddof=1))
        out.append(
            {
                "law": law,
                "clusters": int(count[1:]),
                "estimand": head.split("-", 1)[1],
                "arm": arm,
                "replicates": len(group),
                "coverage": float(group["covered"].mean()),
                "se_ratio": float(group["std_error"].mean()) / spread,
                "standardized_bias": float(errors.mean()) / spread,
                "kurtosis": float(kurtosis(group["estimate"].to_numpy(), fisher=False)),
            }
        )
    return pd.DataFrame(out)
