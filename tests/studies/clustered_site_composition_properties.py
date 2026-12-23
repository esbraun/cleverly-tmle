r"""The ``few_cluster_reference`` family of ``clustered-site-composition``.

Each draw is one design of :data:`~tests.studies.clustered_site_composition.DESIGNS`: a way of
fitting, a law, the cluster sizes and the cluster count. One fit per draw reports three
estimands, and each estimand writes one or two arms against its exact truth.

=====================  ========  ================================================================
arm                    role      construction
=====================  ========  ================================================================
``reported_interval``  positive  the reported interval
``iid_control``        control   the same point and degrees of freedom with the row-level SE, on ``ate`` and ``ey1`` of the ``rare`` and ``common`` laws
=====================  ========  ================================================================

**Gated rule** (declared before any run).

* The registered rule of the clustered interval
  (:func:`~tests.studies.evidence.property_verdicts.few_cluster_reference_verdicts`). Each
  positive: the exact 99% lower end of coverage at least 0.90, and the bias inside 0.25
  empirical SD. Each control: the 99% upper end of the paired ratio, mean row-level SE over mean
  reported SE, below 0.80, and the positive's SE-ratio upper end at most 1.20.
* The nine positives at 104 equal clusters also answer to the calibration band that the support
  row ``T12`` was gated on at 100 clusters: the 99% SE-ratio interval inside 0.93 to 1.07 and
  the exact 99% coverage interval inside 0.92 to 0.98. Elsewhere the SE ratio is published with
  no gate.

**Declared reading of a red cell** (:func:`readings`, declared before any run). In the ``rare``
law the study expects some positives to miss the coverage floor, because a sample holds few or
none of the clusters that respond. :data:`DECLARED` says for each ``rare`` cell of ``ate`` and
``ey1`` whether the pilots predict a red. That cause is tested on each red cell. The shortfall
reading holds only if all of these hold:

1. ``split``: coverage among the draws with fewer responding clusters than expected is below
   coverage among the other draws, with disjoint exact 99% intervals, and the other draws
   reach 0.95;
2. ``se_not_short``: the upper end of the 99% interval of the root-mean-square SE over the
   empirical SD (:func:`rms_se_ratio`) is at least 1. The gated SE ratio reads the mean SE. In
   these cells the SE varies much from draw to draw, so its mean lies up to a tenth below the
   empirical SD even where the variance estimate is right on average;
3. ``as_predicted``: coverage is not below the pilots' 99% predictive interval;
4. ``control``: both clauses of the cell's control pass;
5. ``bias_small``: the 99% interval of the standardized bias lies inside
   :data:`READING_BIAS`. The gate allows 0.25 SD, and a bias of 0.1 SD could by itself turn a
   cell of this grid red;
6. ``se_corrected``: the mean leverage factor of the reported variances is within
   :data:`CORRECTION_TOLERANCE` of its value for whole clusters (:func:`leverage_factor`), so a
   lost small-sample correction is not read as the shortfall;
7. ``other_laws``: every ``common`` and ``constant`` cell of the same sizes, count and way of
   fitting passes.

The reference needs no clause. A row stops the run when its degrees of freedom are not the ones
the package's rule gives for the drawn clusters, or when its interval is not the SE times the
critical value at those degrees and the leverage cap (:func:`_checked_inference`). The design
test holds the rule itself to values worked out without the package.

On the pilots alone a correct estimator ends the run with no defect suspect with probability
about 0.89 or more, a bound over every cell and clause. The largest parts are the predictive intervals of
``as_predicted`` (0.055) and the cells declared green (0.055).

A red cell that is not a ``rare`` ``ate`` or ``ey1`` cell, a red in a cell declared ``green``,
and a red whose shortfall reading fails are each a defect suspect, and nothing is registered
until it is diagnosed. So is a cell that only the failure accounting turns red, which
``readings.csv`` cannot see because it is built first. A red that holds the reading stays gated and red, owned by the roadmap
row ``X238-rare-clusters``. No cell is re-sized, dropped or relabelled after a verdict.

``composition.csv`` reports, for each positive, the attempts, failed fits, issued, supported and
experimental intervals, the draws with each warning, the mean leverage factor, and coverage
overall, among supported intervals, and by the number of responding clusters. A cell is put on
``convergence_hold`` when more than :data:`HOLD_SHARE` of its draws raised ``ConvergenceWarning``:
no conclusion is then drawn on it, whatever ``readings.csv`` says of it. Fewer are solver stops within rounding of the optimum in the
pilots, and the count is published. ``readings.csv`` holds the clauses above
for each ``rare`` cell of ``ate`` and ``ey1``.

A fit that raises a recordable error, or returns a non-finite estimate or SE, is a failed
replication of every cell of its draw. The draw is made outside the fit, so a sampler error
stops the run.
"""

from __future__ import annotations

import dataclasses
import math
import warnings
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Final

import numpy as np
import pandas as pd
from scipy.stats import norm, t

from cleverly.inference import influence_variance
from cleverly.inference.cluster import cluster_reference_df, effective_clusters
from tests.parallel import STUDY_JOBS
from tests.studies.clustered_in_sample_properties import CLUSTER_SE_TOLERANCE, cluster_robust_se
from tests.studies.clustered_site_composition import (
    CLUSTER_ROWS,
    CONTROL,
    CONTROLLED_ESTIMANDS,
    DESIGNS,
    ESTIMANDS,
    FAMILY,
    POSITIVE,
    STUDY,
    Design,
    cluster_sizes,
    draw,
    fit_result,
    law_truth,
)
from tests.studies.evidence import property_failures, property_verdicts
from tests.studies.evidence.inference import Interval, clopper_pearson
from tests.studies.evidence.properties import PropertyCell, control_row, replicate_row
from tests.studies.evidence.property_verdicts import (
    FEW_CLUSTER_COLUMNS,
    apply_shared_verdicts,
    few_cluster_reference_verdicts,
    finish,
)
from tests.studies.evidence.replication import fit_properties
from tests.studies.evidence.seeds import stream_seed

#: The stream of the declared run, and the stream of a smoke, which a declared run never draws.
PROPERTY_STREAM: Final[str] = "property"
SMOKE_STREAM: Final[str] = "smoke"


@dataclass(frozen=True)
class Prediction:
    """What the pilots predict for one ``rare`` cell.

    Parameters
    ----------
    declared : str
        ``"red"`` below a 0.10 chance to pass the gates, ``"green"`` above 0.95, and
        ``"not predictable"`` between.
    lowest : float
        The lower end of the 99% predictive interval of the study's coverage.
    """

    declared: str
    lowest: float


def _predictions(
    splitting: str, sizes: str, clusters: int, ate: tuple[str, float], ey1: tuple[str, float]
) -> dict[str, Prediction]:
    design = Design(splitting, "rare", sizes, clusters)
    return {design.cell("ate"): Prediction(*ate), design.cell("ey1"): Prediction(*ey1)}


#: The prediction of every ``rare`` cell of ``ate`` and ``ey1``, which
#: ``tests/unit/test_clustered_site_composition_design.py`` recomputes from the committed pilots.
DECLARED: Final[Mapping[str, Prediction]] = {
    **_predictions("in_sample", "unequal", 26, ("red", 0.886), ("red", 0.866)),
    **_predictions("stacked", "unequal", 26, ("red", 0.864), ("red", 0.844)),
    **_predictions("in_sample", "equal", 26, ("not predictable", 0.902), ("red", 0.886)),
    **_predictions("stacked", "equal", 26, ("not predictable", 0.890), ("red", 0.876)),
    **_predictions("in_sample", "unequal", 52, ("red", 0.877), ("red", 0.869)),
    **_predictions("in_sample", "equal", 52, ("green", 0.915), ("green", 0.907)),
    **_predictions("in_sample", "unequal", 104, ("green", 0.913), ("not predictable", 0.902)),
    **_predictions("in_sample", "equal", 104, ("green", 0.933), ("green", 0.925)),
}


@dataclass(frozen=True)
class DeclaredLaw:
    """The law one cell reads, by name, with its exact truths."""

    name: str

    def truth(self) -> dict[str, float]:
        """The exact truth of every estimand of the law."""
        return law_truth(self.name.split("/", 1)[0])


def sample_seed(stream: str, design: Design, replicate: int) -> int:
    """The seed of one draw: every cell of a design reads the same sample."""
    label = f"{design.splitting}/{design.law}/{design.sizes}/J{design.clusters}"
    return stream_seed(STUDY, stream, label, replicate)


def declared_cells() -> tuple[PropertyCell, ...]:
    """Every published cell, with its law, its estimand and the root of its stream."""
    return tuple(
        PropertyCell(
            property=FAMILY,
            cell=design.cell(estimand, arm),
            dgp=DeclaredLaw(f"{design.law}/{design.sizes}/J{design.clusters}"),
            outcome_learner=lambda: None,
            treatment_learner=lambda: None,
            n=CLUSTER_ROWS * design.clusters,
            replicates=design.replicates,
            seed=sample_seed(PROPERTY_STREAM, design, 0),
            role=role,
            estimand=estimand,
        )
        for design in DESIGNS
        for estimand in ESTIMANDS
        for arm, role in design.arms(estimand)
    )


#: The arms of one design and estimand: a control sits with its positive.
PROPERTY_GROUPS: Final[Mapping[str, tuple[tuple[str, ...], ...]]] = {
    FAMILY: tuple(
        tuple(design.cell(estimand, arm) for arm, _ in design.arms(estimand))
        for design in DESIGNS
        for estimand in ESTIMANDS
    )
}


def published_cells() -> tuple[str, ...]:
    """The cell names, in the order :func:`declared_cells` declares them."""
    return tuple(cell.cell for cell in declared_cells())


#: The limit of the standardized bias in the reading of a red cell.
READING_BIAS: Final[float] = 0.10
#: How far the mean leverage factor may lie from :func:`leverage_factor`, relatively. The cell
#: means lie within 0.007 (a single fit within about 0.02), and dropping the factor moves it by 0.019 or more in every design.
CORRECTION_TOLERANCE: Final[float] = 0.012
#: The share of draws with a ``ConvergenceWarning`` above which a cell is on hold.
HOLD_SHARE: Final[float] = 0.01


def leverage_factor(design: Design) -> float:
    r"""The leverage factor of the variance when each arm holds its share of every cluster.

    :math:`1 / (1 - 2\sum_j s_j^2)`, with :math:`s_j` the cluster's share of the rows.
    """
    sizes = cluster_sizes(design.sizes, design.clusters)
    return float(1.0 / (1.0 - 2.0 * np.sum((sizes / sizes.sum()) ** 2)))


#: One key per draw: ``(stream, design, replicate, requested)``.
_Key = tuple[str, Design, int, int]


def _draw(key: _Key) -> pd.DataFrame:
    stream, design, replicate, _ = key
    return draw(design.law, design.sizes, design.clusters, sample_seed(stream, design, replicate))


def _cells_of(key: _Key) -> list[str]:
    """The ``family/cell`` names one draw's fit fills."""
    design = key[1]
    return [
        f"{FAMILY}/{design.cell(estimand, arm)}"
        for estimand in ESTIMANDS
        for arm, _ in design.arms(estimand)
    ]


def _cell_of(key: _Key) -> str:
    return f"{FAMILY}/{key[1].cell(ESTIMANDS[0])}"


def _replicate_of(key: _Key) -> int:
    return key[2]


def _support(estimate: Any) -> str:
    """The label, the registry row and the inference status of one estimate."""
    support = estimate.support
    return f"{support.label}/{support.row or 'none'}/{estimate.inference}"


def _multiplier(estimate: Any) -> float:
    """The leverage factor the reported variance carries, or 1."""
    record = estimate.leverage
    return 1.0 if record is None or not record.scales_variance else float(record.multiplier)


def _checked_inference(estimate: Any, frame: pd.DataFrame) -> None:
    """Stop the run unless the SE, the reference and the interval are the drawn clusters'.

    The SE is recomputed here from the drawn labels. The degrees of freedom are the ones the
    package's rule gives for them. The interval must be the SE times the t quantile at those
    degrees, or at the leverage record's when it has fewer. A fit whose estimate or SE is not finite is left to the
    row validator, which records a failed replication.
    """
    reported = float(estimate.plugin_std_error)
    if not (math.isfinite(float(estimate.psi)) and math.isfinite(reported)):
        return
    cluster = frame["cluster"].to_numpy()
    curve = np.asarray(estimate.influence_curve, dtype=float)
    hand = cluster_robust_se(curve, cluster) * math.sqrt(_multiplier(estimate))
    if not math.isclose(hand, reported, rel_tol=CLUSTER_SE_TOLERANCE):
        raise AssertionError(
            f"the reported SE {reported!r} is not the cluster-robust SE {hand!r} of the drawn "
            "clusters"
        )
    arms = tuple(frame["A"].to_numpy() == arm for arm in (0, 1))
    expected = cluster_reference_df(effective_clusters(cluster, curve=curve, arms=arms))
    if estimate.reference_df != expected:
        raise AssertionError(
            f"the fit reports reference_df {estimate.reference_df}, expected {expected}"
        )
    record = estimate.leverage
    degrees = min(
        math.inf if expected is None else float(expected),
        math.inf if record is None else float(record.df),
    )
    low, high = estimate.ci
    used = (high - low) / 2.0 / reported
    critical = float(t.ppf(1.0 - estimate.alpha / 2.0, degrees))
    if not math.isclose(used, critical, rel_tol=1e-9):
        raise AssertionError(
            f"the interval uses the critical value {used!r}, expected {critical!r} at "
            f"{degrees} degrees of freedom"
        )


def _cell_rows(key: _Key, frame: pd.DataFrame) -> list[dict[str, Any]]:
    """The arms of each estimand of one draw's fit."""
    _, design, replicate, requested = key
    truths = law_truth(design.law)
    with warnings.catch_warnings(record=True) as raised:
        warnings.simplefilter("always")
        result = fit_result(frame, design.splitting, fold_seed=replicate)
    warned = "+".join(sorted({entry.category.__name__ for entry in raised})) or "none"
    responding = int(frame.groupby("cluster")["responds"].first().sum())
    alpha = STUDY.margins.alpha
    rows: list[dict[str, Any]] = []
    for estimand in ESTIMANDS:
        estimate = result[estimand]
        common: dict[str, Any] = {
            "property_name": FAMILY,
            "replicate": replicate,
            "n": CLUSTER_ROWS * design.clusters,
            "requested": requested,
            "truth": truths[estimand],
        }
        drawn = {
            "responding_clusters": responding,
            "issued": estimate.std_error is not None and math.isfinite(estimate.std_error),
            "support": _support(estimate),
            "warned": warned,
            "reference_df": math.inf if estimate.reference_df is None else estimate.reference_df,
            "leverage_multiplier": _multiplier(estimate),
        }
        _checked_inference(estimate, frame)
        positive = replicate_row(
            cell=design.cell(estimand), role="positive", estimate=estimate, alpha=alpha, **common
        )
        rows.append({**positive, **drawn})
        if len(design.arms(estimand)) == 1:
            continue
        df = estimate.reference_df
        critical = norm.ppf(1.0 - alpha / 2.0) if df is None else t.ppf(1.0 - alpha / 2.0, df)
        curve = np.asarray(estimate.influence_curve, dtype=float)
        control = control_row(
            cell=design.cell(estimand, CONTROL),
            estimate=float(estimate.psi),
            standard_error=float(np.sqrt(influence_variance(curve))),
            critical=float(critical),
            **common,
        )
        rows.append({**control, **drawn})
    return rows


#: The share of a cell's requested replications that the accounting lets a run lose.
FAILURE_BOUND: Final[float] = 0.01
#: The draw-level statistic the accounting reports for each lost replicate.
PROPERTY_WITNESS = property_verdicts.SAMPLE_WITNESS


def keys(
    budget: int | None = None,
    *,
    stream: str = PROPERTY_STREAM,
    designs: Sequence[Design] = DESIGNS,
) -> list[_Key]:
    """Every key of a run: one per design and replicate."""
    return [
        (stream, design, replicate, budget or design.replicates)
        for design in designs
        for replicate in range(budget or design.replicates)
    ]


def generate_property_rows(
    *,
    n_jobs: int = STUDY_JOBS,
    budget: int | None = None,
    stream: str = PROPERTY_STREAM,
    designs: Sequence[Design] = DESIGNS,
) -> pd.DataFrame:
    """Fit every replication; ``budget`` caps each design and ``stream`` names a smoke's draws."""
    outcomes = fit_properties(
        keys(budget, stream=stream, designs=designs),
        _cell_rows,
        cells_of=_cells_of,
        cell_of=_cell_of,
        replicate_of=_replicate_of,
        n_jobs=n_jobs,
        draw=_draw,
    )
    return pd.DataFrame([row for result in outcomes for row in result])


def generate_property_artifacts(
    *,
    n_jobs: int = STUDY_JOBS,
    budget: int | None = None,
    stream: str = PROPERTY_STREAM,
) -> tuple[pd.DataFrame, dict[str, pd.DataFrame]]:
    """The property rows of every draw, with the two descriptive tables built from them."""
    rows = generate_property_rows(n_jobs=n_jobs, budget=budget, stream=stream)
    return rows, descriptive_tables(rows)


def descriptive_tables(rows: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """``composition.csv`` and ``readings.csv``, from the rows alone.

    The driver stamps ``failed_replicates`` from its failure records after this runs. A cell's
    missing rows are the same count, so they are stamped here first.
    """
    stamped = rows.copy()
    kept = stamped.groupby(["property", "cell"])["replicate"].transform("size")
    stamped["failed_replicates"] = stamped["requested_replicates"] - kept
    return {
        "composition.csv": composition(stamped),
        "readings.csv": readings(summarize_properties(stamped), stamped),
    }


def summarize_properties(rows: pd.DataFrame) -> pd.DataFrame:
    """Apply the declared rule; the policy is ``reporting``, so red cells are published."""
    summary, rates = apply_shared_verdicts(
        rows, STUDY, extra_columns=FEW_CLUSTER_COLUMNS, rate_labels=()
    )
    few_cluster_reference_verdicts(summary, rows, STUDY, PROPERTY_GROUPS[FAMILY])
    band_verdicts(summary)
    return finish(summary, rates)


_BAND_CELLS: Final[frozenset[str]] = frozenset(
    design.cell(estimand) for design in DESIGNS if design.band for estimand in ESTIMANDS
)


def band_verdicts(summary: pd.DataFrame) -> None:
    """At 104 equal clusters, a positive passes only inside the calibration band as well."""
    margins = STUDY.margins
    rows = (summary["property"] == FAMILY) & summary["cell"].isin(_BAND_CELLS)
    for index in summary.index[rows.to_numpy()]:
        ratio, coverage = (
            Interval(
                float(summary.loc[index, f"{prefix}_ci_lower"]),
                float(summary.loc[index, f"{prefix}_ci_upper"]),
            )
            for prefix in ("se_ratio", "coverage")
        )
        passed = bool(
            summary.loc[index, "passed"]
            and ratio.within(*margins.calibration_se_ratio)
            and coverage.within(*margins.calibration_coverage)
        )
        summary.loc[index, "passed"] = passed
        summary.loc[index, "property_passed"] = passed


def _band_applies(ctx: Any, row: pd.Series) -> bool:
    return str(row["cell"]) in _BAND_CELLS


#: The registered rule with the two band clauses at 104 equal clusters, so the failure
#: accounting judges a lost draw by what the verdict reads.
PROPERTY_RULES = (
    dataclasses.replace(
        property_verdicts.few_cluster_rule(),
        clauses=(
            *property_verdicts.few_cluster_rule().clauses,
            property_failures.se_interval_clause(
                "se ratio in calibration band at 104 equal clusters",
                which="se_ratio",
                judge=property_failures.band_judge(lambda ctx: ctx.margins.calibration_se_ratio),
                seed=lambda ctx, row: stream_seed(ctx.record, FAMILY, str(row["cell"])),
                applies=_band_applies,
            ),
            property_failures.proportion_clause(
                "coverage in calibration band at 104 equal clusters",
                statistic="S2",
                judge=property_failures.band_judge(lambda ctx: ctx.margins.calibration_coverage),
                applies=_band_applies,
            ),
        ),
    ),
)


def _coverage(rows: pd.DataFrame) -> tuple[int, float, Interval]:
    """The draws, the coverage and its exact 99% interval; no draw gives ``nan``."""
    draws, hits = len(rows), int(rows["covered"].sum())
    if draws == 0:
        return 0, math.nan, Interval(math.nan, math.nan)
    interval = clopper_pearson(hits, draws, confidence_level=STUDY.margins.confidence_level)
    return draws, hits / draws, interval


def composition(rows: pd.DataFrame) -> pd.DataFrame:
    """How each reported interval was issued, labelled and covered, one row per reading.

    ``among`` is ``all``, ``supported``, or ``responding=<count>``. The counts of attempts,
    failures, labels and warnings describe the whole cell and sit on its ``all`` row.
    """
    out: list[dict[str, Any]] = []
    frames = {str(name): group for name, group in rows.groupby("cell", sort=False)}
    for design in DESIGNS:
        for estimand in ESTIMANDS:
            cell = design.cell(estimand)
            if cell not in frames:
                continue
            frame = frames[cell]
            attempts = int(frame["requested_replicates"].iloc[0])
            supported = frame["support"].str.startswith("supported/") & frame["issued"]
            experimental = frame["support"].str.startswith("experimental/") & frame["issued"]
            warned = Counter(name for names in frame["warned"] for name in names.split("+"))
            warned.pop("none", None)
            whole = {
                "attempts": attempts,
                "failed_fits": attempts - len(frame),
                "issued": int(frame["issued"].sum()),
                "supported": int(supported.sum()),
                "experimental": int(experimental.sum()),
                "draws_warned": "; ".join(f"{k}: {v}" for k, v in sorted(warned.items())),
                "convergence_hold": warned["ConvergenceWarning"] > HOLD_SHARE * attempts,
                "mean_leverage_multiplier": float(frame["leverage_multiplier"].mean()),
                "leverage_factor": leverage_factor(design),
            }
            groups = [("all", frame, whole), ("supported", frame.loc[supported], {})]
            groups += [
                (f"responding={count}", group, {})
                for count, group in frame.groupby("responding_clusters")
                if design.law != "constant"
            ]
            for among, group, extra in groups:
                draws, coverage, interval = _coverage(group)
                out.append(
                    {
                        "cell": cell,
                        "among": among,
                        "draws": draws,
                        "coverage": coverage,
                        "coverage_ci_lower": interval.low,
                        "coverage_ci_upper": interval.high,
                        **extra,
                    }
                )
    counts = ["attempts", "failed_fits", "issued", "supported", "experimental"]
    return pd.DataFrame(out).astype(dict.fromkeys(counts, "Int64"))


def split_clause(frame: pd.DataFrame, expected: float) -> dict[str, Any]:
    """Coverage by whether fewer clusters responded than expected, and the ``split`` clause."""
    fewer = frame["responding_clusters"] < expected
    _, low, low_interval = _coverage(frame.loc[fewer])
    _, rest, rest_interval = _coverage(frame.loc[~fewer])
    return {
        "coverage_fewer": low,
        "coverage_rest": rest,
        "split": bool(low_interval.high < rest_interval.low and rest >= 0.95),
    }


def rms_se_ratio(frame: pd.DataFrame) -> tuple[float, Interval]:
    """The root-mean-square SE over the empirical SD, with its 99% delta-method interval.

    It is 1 where the variance estimate is unbiased, however much it varies. The interval is
    normal on the log scale and counts the dependence between a draw's estimate and its SE.
    """
    estimate = frame["estimate"].to_numpy(dtype=float)
    squared_se = frame["std_error"].to_numpy(dtype=float) ** 2
    squared_error = (estimate - estimate.mean()) ** 2
    ratio = math.sqrt(squared_se.mean() / squared_error.mean())
    curve = 0.5 * (squared_se / squared_se.mean() - squared_error / squared_error.mean())
    level = STUDY.margins.confidence_level
    half = float(norm.ppf(0.5 + level / 2.0) * curve.std(ddof=1) / math.sqrt(len(frame)))
    return ratio, Interval(ratio * math.exp(-half), ratio * math.exp(half))


def cell_reading(
    design: Design, estimand: str, table: pd.DataFrame, frame: pd.DataFrame
) -> dict[str, Any]:
    """The clauses of the declared shortfall reading of one ``rare`` cell.

    ``reading`` is ``green`` for a cell that passed, ``predicted shortfall`` for a red cell that
    holds every clause and was not declared green, and ``defect suspect`` for any other red.

    Parameters
    ----------
    design : Design
        A design of the ``rare`` law.
    estimand : str
        ``"ate"`` or ``"ey1"``.
    table : pandas.DataFrame
        The property summary indexed by cell, with every cell of the design's sizes, count and
        way of fitting.
    frame : pandas.DataFrame
        The rows of the reported interval.
    """
    cell = design.cell(estimand)
    row, control = table.loc[cell], table.loc[design.cell(estimand, CONTROL)]
    prediction = DECLARED[cell]
    others = [
        other.cell(name, arm)
        for other in (dataclasses.replace(design, law=law) for law in ("common", "constant"))
        for name in ESTIMANDS
        for arm, _ in other.arms(name)
    ]
    split = split_clause(frame, design.expected_responsive)
    ratio, ratio_interval = rms_se_ratio(frame)
    clauses = {
        "split": split.pop("split"),
        "se_not_short": ratio_interval.high >= 1.0,
        "as_predicted": bool(row["coverage"] >= prediction.lowest),
        "control": bool(control["passed"]),
        "bias_small": bool(
            abs(row["standardized_bias"]) + norm.ppf(0.995) / math.sqrt(len(frame)) <= READING_BIAS
        ),
        "se_corrected": math.isclose(
            float(frame["leverage_multiplier"].mean()),
            leverage_factor(design),
            rel_tol=CORRECTION_TOLERANCE,
        ),
        "other_laws": bool(table.loc[others, "passed"].astype(bool).all()),
    }
    if row["passed"]:
        reading = "green"
    elif all(clauses.values()) and prediction.declared != "green":
        reading = "predicted shortfall"
    else:
        reading = "defect suspect"
    return {
        "cell": cell,
        "declared": prediction.declared,
        "passed": bool(row["passed"]),
        "coverage": float(row["coverage"]),
        "lowest_predicted": prediction.lowest,
        "rms_se_ratio": ratio,
        "rms_se_ratio_ci_upper": ratio_interval.high,
        **split,
        **clauses,
        "reading": reading,
    }


def readings(summary: pd.DataFrame, rows: pd.DataFrame) -> pd.DataFrame:
    """:func:`cell_reading` of each ``rare`` ``ate`` and ``ey1`` cell."""
    table = summary.loc[summary["property"] == FAMILY].set_index("cell")
    frames = {str(name): group for name, group in rows.groupby("cell", sort=False)}
    return pd.DataFrame(
        [
            cell_reading(design, estimand, table, frames[design.cell(estimand)])
            for design in DESIGNS
            if design.law == "rare"
            for estimand in CONTROLLED_ESTIMANDS
        ]
    )


__all__ = [
    "DECLARED",
    "FAILURE_BOUND",
    "POSITIVE",
    "PROPERTY_GROUPS",
    "PROPERTY_RULES",
    "PROPERTY_WITNESS",
    "cell_reading",
    "composition",
    "declared_cells",
    "generate_property_artifacts",
    "generate_property_rows",
    "keys",
    "published_cells",
    "readings",
    "rms_se_ratio",
    "summarize_properties",
]
