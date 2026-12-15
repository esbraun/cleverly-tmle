r"""The confirmation of X54 part (l): does the shipped point floor hold on the share laws?

Plan rev 5, 5.1 ("Confirmation first"), declared before any run. Part (k)'s pilot found the
in-sample ATE short of 0.90 at 10 clusters on a law with a cluster-level observed covariate, a
law no registered cell reads. Before S-l1 measures the other estimates, this run asks whether the
shipped labels hold there, on draws disjoint from every pilot and property stream.

**Laws.** ``equal10_share`` and ``unequal_share`` (:data:`LAWS`): the informative law of
:mod:`tests.studies.clustered_unequal_laws` with the latent coefficients of ``equal10_arms``
(:math:`c = -4`, :math:`m = 8`, so both arms and the contrast carry the cluster latent), the size
terms of ``equal10`` (none) or ``unequal_informative``, and the share keywords :data:`SHARE`: a
cluster-level observed covariate :math:`V_j \sim N(0, 1)` entering the propensity logit with 0.8
and the outcome logit with :math:`0.5V + 0.8aV`. The fit reads :math:`(W_1, W_2, V)`
(:data:`COVARIATES`); the known configurations declare the propensity with :math:`V`.

**Cells.** In-sample and stacked TMLE, each with the known and the estimated mechanism
(:data:`FITS`, built by :func:`tests.studies.few_cluster_floor_tmle.point_result`); the ATE,
``ey0``, ``ey1`` and the ATT from one fit per draw; 6, 8, 10, 12, 15 and 20 clusters;
:data:`REPLICATES` disjoint draws per cell. The gating cells are the ATE at or above its family
floor (6) and ``ey0``, ``ey1`` at or above the arm-mean floor (10) (:data:`GATED_FLOORS`):
48 plus 64, 112 cells. A draw covers when the shown interval contains the exact truth.
A withheld interval misses. The original record used the design reference. The current fit
can cap its degrees of freedom for arm leverage, so the harness reads the reported interval
and records both the design and effective degrees of freedom.

**Readings** (:func:`readings`). Per gating cell the exact one-sided p-value of coverage at least
0.90, :math:`P\{\mathrm{Bin}(R, 0.90) \le \text{hits}\}`, the 99% Clopper-Pearson upper-end
test. A cell reads ``fail`` when its Holm-adjusted p-value over the gating cells is at most
:data:`FAMILY_WISE_ALPHA`, ``adequate`` when its 99% Clopper-Pearson lower end is at least 0.90,
and ``inconclusive`` otherwise. The confirmation reads ``confirmed`` when at least one cell fails.

**Diagnosis**, on the same draws, every cell (:func:`summarize`): (i) the oracle curve, the
cluster sums of the efficient influence curve at the true :math:`\bar Q`, :math:`g` and
:math:`\psi` (:func:`oracle_curves`), and its interval on :math:`t_{J-2}`; (ii) the package's SE
against the oracle SE and the empirical SD; (iii) stacked against in-sample on the same draws;
(iv) at :data:`ROW_LEVEL_COUNT` clusters only, the law with :math:`V` drawn per row
(``share_level="row"``), whose population truths are the cluster-level law's; and, reported only,
(v) the interval on :math:`t_{J-2-p_c}` with :math:`p_c` = :data:`CLUSTER_TERMS`.

**Defect** (:func:`defect`). The cluster sandwich recomputed from the stored influence curve
(:func:`cluster_sandwich_se`, independent of :mod:`cleverly.inference.cluster`) differing from
the package SE before arm leverage scaling beyond :data:`DEFECT_RTOL` relative on any row. The plan's second criterion, a
refit with the true nuisances reproducing the oracle estimate and SE to ``1e-8``, is not computed:
at the true nuisances the targeting step still solves its score equation with a nonzero
fluctuation, so the refit's estimate differs from the oracle one-step by :math:`O_p(1/n)` and the
criterion would flag every draw. The oracle SE of (i) is reported beside the package SE instead.
An SE shortfall without a discrepancy is finite-sample and goes to S-l1's transfer cells, not to
a fix.

.. code-block:: bash

    OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \\
      python -m tests.studies.few_cluster_confirm run --output <dir> --jobs 4
    python -m tests.studies.few_cluster_confirm summarize --output <dir>
"""

from __future__ import annotations

import argparse
import hashlib
import math
import os
import time
import traceback
from collections.abc import Iterable, Mapping, Sequence
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any, Final

import numpy as np
import pandas as pd
from scipy import stats
from scipy.special import expit

from cleverly.utils.quantiles import beta_quantile
from tests.studies import clustered_unequal_laws as laws
from tests.studies import few_cluster_floor as floor
from tests.studies import few_cluster_floor_tmle as source

#: The confirmation's own seed (plan 5.1): every draw is a child of it, so no draw is a pilot,
#: property or primary draw of a registered study (``tests/unit/test_few_cluster_confirm.py``).
CONFIRM_SEED: Final[int] = 20265470
#: Draws per cell.
REPLICATES: Final[int] = 3_000
#: The cluster counts.
COUNTS: Final[tuple[int, ...]] = (6, 8, 10, 12, 15, 20)
#: The count of the row-level arm of the diagnosis, (iv).
ROW_LEVEL_COUNT: Final[int] = 10
#: The share keywords of both laws.
SHARE: Final[dict[str, float]] = {
    "share_propensity": 0.8,
    "share_outcome": 0.5,
    "share_modifier": 0.8,
}
#: The keywords of each law besides :data:`SHARE`.
LAWS: Final[dict[str, dict[str, float]]] = {
    "equal10_share": {"delta": 0.0, "gamma": 0.0, "effect_modifier": 8.0, "latent": -4.0},
    "unequal_share": {
        "delta": laws.DELTA,
        "gamma": laws.GAMMA,
        "effect_modifier": 8.0,
        "latent": -4.0,
    },
}
#: The rows per cluster of the equal-size law.
EQUAL_ROWS: Final[int] = 10
#: The configurations, by their ``few_cluster_floor_tmle`` names.
FITS: Final[tuple[str, ...]] = (
    "tmle_in_sample_known",
    "tmle_in_sample_estimated",
    "tmle_stacked_known",
    "tmle_stacked_estimated",
)
#: The fit's covariates.
COVARIATES: Final[tuple[str, ...]] = ("W1", "W2", "V")
#: The estimates each fit reports.
ESTIMANDS: Final[tuple[str, ...]] = ("ate", "ey0", "ey1", "att")
#: The smallest count at which each gated estimate is gated: the ATE's family floor and the
#: arm-mean floor of the two families. The ATT is read, not gated.
GATED_FLOORS: Final[dict[str, int]] = {"ate": 6, "ey0": 10, "ey1": 10}
#: The ``g_bounds`` of each mechanism (``few-cluster-arm-means``).
MECHANISM_BOUNDS: Final[dict[str, Any]] = {"known": source.G_BOUNDS, "estimated": "auto"}
#: The coverage the floor claims.
NOMINAL: Final[float] = 0.90
#: The family-wise level of the fail reading.
FAMILY_WISE_ALPHA: Final[float] = 0.005
#: The two-sided level of the Clopper-Pearson interval whose lower end reads adequate.
ADEQUATE_CONFIDENCE: Final[float] = 0.99
#: The cluster-level terms of the outcome and propensity models, for reading (v).
CLUSTER_TERMS: Final[int] = 1
#: The relative tolerance of the defect check.
DEFECT_RTOL: Final[float] = 1e-8
#: The nodes of the Gauss-Legendre rule of the oracle regression's latent mean.
ORACLE_NODES: Final[int] = 200
#: The interval level of every reading.
LEVEL: Final[float] = 0.95
#: Output file names.
ROWS_FILE: Final[str] = "rows-{shard}.csv.gz"
CELLS_FILE: Final[str] = "cells.csv"
READINGS_FILE: Final[str] = "readings.csv"
PAIRED_FILE: Final[str] = "paired.csv"
VERDICT_FILE: Final[str] = "verdict.txt"


# --------------------------------------------------------------------------------------- laws


def law_keywords(law: str) -> dict[str, float]:
    """Every keyword of :func:`~tests.studies.clustered_unequal_laws.draw_informative` for ``law``."""
    return {**LAWS[law], **SHARE}


def law_truth(law: str) -> dict[str, float]:
    """The exact ATE, ``ey0``, ``ey1`` and ATT of ``law``."""
    keywords = law_keywords(law)
    margins = laws.informative_truth(
        delta=keywords["delta"],
        gamma=keywords["gamma"],
        effect_modifier=keywords["effect_modifier"],
        latent=keywords["latent"],
        share_outcome=keywords["share_outcome"],
        share_modifier=keywords["share_modifier"],
    )
    treated = laws.treated_truth(**keywords)
    return {
        "ate": margins["ate"],
        "ey0": margins["ey0"],
        "ey1": margins["ey1"],
        "att": treated["att"],
    }


def treated_share() -> float:
    """The population treated share :math:`E\\{g\\}` of both laws."""
    scale = math.sqrt(0.3**2 + 0.6**2 + SHARE["share_propensity"] ** 2)
    return laws.logistic_normal_mean(0.0, scale)


def draw_seed(law: str, level: str, clusters: int, replicate: int) -> int:
    """The seed of one draw: a child of :data:`CONFIRM_SEED` keyed on the hashed labels."""
    joined = "\x1f".join(("confirm", law, level, str(clusters), str(replicate)))
    digest = hashlib.blake2b(joined.encode("utf-8"), digest_size=8).digest()
    sequence = np.random.SeedSequence(
        entropy=CONFIRM_SEED, spawn_key=(int.from_bytes(digest, "big"),)
    )
    return int(sequence.generate_state(1)[0])


def draw(law: str, clusters: int, replicate: int, level: str = "cluster") -> pd.DataFrame:
    """One draw, with the exact propensity columns ``g1`` and ``g0`` (which read :math:`V`)."""
    keywords = law_keywords(law)
    sizes = np.full(clusters, EQUAL_ROWS) if law.startswith("equal") else None
    rng = np.random.default_rng(draw_seed(law, level, clusters, replicate))
    frame = laws.draw_informative(clusters, rng, sizes=sizes, share_level=level, **keywords)
    p = laws.informative_propensity(
        frame["W1"].to_numpy(),
        frame["W2"].to_numpy(),
        frame["V"].to_numpy(),
        share_propensity=keywords["share_propensity"],
    )
    return frame.assign(g1=p, g0=1.0 - p)


def oracle_regression(frame: pd.DataFrame, law: str) -> tuple[np.ndarray, np.ndarray]:
    r"""The true :math:`\bar Q(0, x)` and :math:`\bar Q(1, x)` given the fit's covariates.

    The fit reads :math:`(W_1, W_2, V)`, not the size or the latent, so the regression averages
    the latent :math:`W_3 \sim N(0, 1)` and, on the unequal law, the size of a row's cluster,
    which is size-biased (:math:`P(N) \propto N` over :data:`~clustered_unequal_laws.SIZES`) and
    independent of the covariates.
    """
    keywords = law_keywords(law)
    if law.startswith("equal"):
        sizes = np.array([float(EQUAL_ROWS)])
        weights = np.array([1.0])
    else:
        sizes = laws.SIZES.astype(float)
        weights = sizes / sizes.sum()
    z, w = laws._legendre_rule(ORACLE_NODES, laws.TREATED_HALF_WIDTH)
    w1, w2, v = (frame[name].to_numpy() for name in COVARIATES)
    out = []
    for arm in (0.0, 1.0):
        base = (
            -0.4
            + 0.8 * arm
            + 0.5 * w1
            + 0.3 * w2
            + (keywords["share_outcome"] + keywords["share_modifier"] * arm) * v
        )
        latent = keywords["latent"] + keywords["effect_modifier"] * arm
        mean = np.zeros(len(frame))
        for size, weight in zip(sizes, weights, strict=True):
            shift = (keywords["delta"] + keywords["gamma"] * arm) * laws.size_score(size)
            mean += weight * (expit((base + shift)[:, None] + latent * z[None, :]) @ w)
        out.append(mean)
    return out[0], out[1]


def oracle_curves(frame: pd.DataFrame, law: str) -> dict[str, np.ndarray]:
    """The efficient influence curve of each estimate at the true regression, propensity and truth."""
    truth = law_truth(law)
    q0, q1 = oracle_regression(frame, law)
    a = frame["A"].to_numpy()
    y = frame["Y"].to_numpy()
    g = frame["g1"].to_numpy()
    d1 = a / g * (y - q1) + q1 - truth["ey1"]
    d0 = (1.0 - a) / (1.0 - g) * (y - q0) + q0 - truth["ey0"]
    p = treated_share()
    att = (
        a / p * (y - q1)
        - (1.0 - a) * g / ((1.0 - g) * p) * (y - q0)
        + a / p * (q1 - q0 - truth["att"])
    )
    return {"ate": d1 - d0, "ey0": d0, "ey1": d1, "att": att}


def cluster_sandwich_se(
    curve: np.ndarray, cluster: np.ndarray, centring: np.ndarray | None = None
) -> float:
    r"""The cluster sandwich SE of a curve, computed here, not by the package.

    The delete-one-cluster jackknife of the linearised estimate,
    :math:`\{(J-1)/J\sum_j T_j^2\}^{1/2}/n` with
    :math:`T_j = (S_j - s_j\sum_h S_h)/(1 - s_j)`, :math:`S_j` the curve's sum over cluster
    :math:`j`, :math:`s_j` the cluster's share of the centring mass (one per row, or the treated
    indicator for the ATT), :math:`J` the clusters and :math:`n` the rows. At equal shares it is
    :math:`\{J/(J-1)\sum_j (S_j - \bar S)^2\}^{1/2}/n`, the form this study's record was run
    with (X151-F1 moved the package's variance to the jackknife at unequal shares).
    """
    curve = np.asarray(curve, dtype=float)
    _, codes = np.unique(np.asarray(cluster), return_inverse=True)
    sums = np.bincount(codes, weights=curve)
    count = sums.size
    mass = np.ones(curve.size) if centring is None else np.asarray(centring, dtype=float)
    shares = np.bincount(codes, weights=mass, minlength=count) / mass.sum()
    leveraged = (sums - shares * sums.sum()) / (1.0 - shares)
    return float(math.sqrt((count - 1) / count * float(leveraged @ leveraged)) / curve.size)


# --------------------------------------------------------------------------------------- fits


def mechanism(fit: str) -> str:
    """``"known"`` or ``"estimated"``."""
    return "estimated" if fit.endswith("_estimated") else "known"


def family(fit: str) -> str:
    """``"tmle_in_sample"`` or ``"tmle_stacked"``."""
    return source.FITS[fit]


def fit_result(fit: str, frame: pd.DataFrame, clusters: int) -> Any:
    """One fit of one draw, every estimate of :data:`ESTIMANDS`."""
    return source.point_result(
        fit,
        frame,
        clusters,
        covariate_columns=COVARIATES,
        estimands=ESTIMANDS,
        g_bounds=MECHANISM_BOUNDS[mechanism(fit)],
    )


def t_critical(df: float) -> float:
    """The two-sided :data:`LEVEL` quantile on ``df`` degrees of freedom."""
    return float(stats.t.ppf(0.5 + LEVEL / 2.0, df))


def draw_rows(law: str, level: str, clusters: int, replicate: int) -> list[dict[str, Any]]:
    """Every row of one draw: one per fit and estimate, or one lost row per fit that raised."""
    frame = draw(law, clusters, replicate, level)
    truth = law_truth(law)
    oracle = oracle_curves(frame, law)
    cluster = frame["cluster"].to_numpy()
    treated = frame["A"].to_numpy(dtype=float)
    base = {"law": law, "level": level, "clusters": clusters, "replicate": replicate}
    rows: list[dict[str, Any]] = []
    for fit in FITS:
        started = time.process_time()
        try:
            result = fit_result(fit, frame, clusters)
        except Exception as error:  # a lost key is recorded, never a stop
            rows.append(
                {
                    **base,
                    "fit": fit,
                    "estimand": "",
                    "lost": True,
                    "error": f"{type(error).__name__}: {error}"[:300],
                    "trace": traceback.format_exc(limit=2)[-300:],
                }
            )
            continue
        seconds = time.process_time() - started
        for name in ESTIMANDS:
            estimate = result[name]
            psi = float(estimate.psi)
            se = float(estimate.plugin_std_error)
            # X151-F5 scales variance. Compare the raw sandwich independently of that
            # finite-sample correction, retaining the shipped SE and df for coverage.
            leverage = estimate.leverage
            multiplier = (
                1.0 if leverage is None or not leverage.scales_variance else leverage.multiplier
            )
            raw_se = se / math.sqrt(multiplier)
            df = float(estimate.reference_df) if estimate.reference_df is not None else math.inf
            trigger = floor.trigger_of(estimate)
            shown = trigger == ""
            centring = treated if name == "att" else None
            sandwich = cluster_sandwich_se(np.asarray(estimate.influence_curve), cluster, centring)
            oracle_se = cluster_sandwich_se(oracle[name], cluster, centring)
            # Diagnostic (v) keeps its declared nominal J - 2 - p_c reference.
            reduced_df = clusters - 2 - CLUSTER_TERMS
            rows.append(
                {
                    **base,
                    "fit": fit,
                    "estimand": name,
                    "lost": False,
                    "error": "",
                    "trace": "",
                    "psi": psi,
                    "truth": truth[name],
                    "std_error": se,
                    "reference_df": df,
                    "effective_df": estimate.effective_df,
                    "trigger": trigger,
                    "status": str(estimate.inference),
                    "covered": bool(shown and estimate.ci[0] <= truth[name] <= estimate.ci[1]),
                    "covered_reduced_df": bool(
                        shown
                        and reduced_df >= 1
                        and abs(psi - truth[name]) <= t_critical(reduced_df) * se
                    ),
                    "oracle_se": oracle_se,
                    "oracle_covered": bool(
                        abs(psi - truth[name]) <= t_critical(clusters - 2) * oracle_se
                    ),
                    "sandwich_se": sandwich,
                    "variance_multiplier": multiplier,
                    "sandwich_gap": abs(sandwich - raw_se) / raw_se if raw_se > 0 else math.nan,
                    "fit_seconds": seconds,
                }
            )
    return rows


def units(replicates: int = REPLICATES) -> list[tuple[str, str, int, int]]:
    """Every draw of the run: the cluster-level cells, then the row-level arm at its count."""
    out = [
        (law, "cluster", clusters, r)
        for law in LAWS
        for clusters in COUNTS
        for r in range(replicates)
    ]
    out += [(law, "row", ROW_LEVEL_COUNT, r) for law in LAWS for r in range(replicates)]
    return out


def _run_chunk(chunk: Sequence[tuple[str, str, int, int]]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for law, level, clusters, replicate in chunk:
        rows += draw_rows(law, level, clusters, replicate)
    return rows


def run(
    output: Path,
    *,
    replicates: int = REPLICATES,
    shard: int = 0,
    shards: int = 1,
    jobs: int = 1,
    chunk: int = 25,
) -> Path:
    """Fit this shard's draws and write their rows; returns the file written."""
    mine = [unit for i, unit in enumerate(units(replicates)) if i % shards == shard]
    chunks = [mine[i : i + chunk] for i in range(0, len(mine), chunk)]
    rows: list[dict[str, Any]] = []
    if jobs == 1:
        for part in chunks:
            rows += _run_chunk(part)
    else:
        with ProcessPoolExecutor(max_workers=jobs) as pool:
            for part_rows in pool.map(_run_chunk, chunks):
                rows += part_rows
    output.mkdir(parents=True, exist_ok=True)
    path = output / ROWS_FILE.format(shard=shard)
    pd.DataFrame(rows).to_csv(path, index=False)
    return path


# ----------------------------------------------------------------------------------- readings


def gated(estimand: str, clusters: int, level: str = "cluster") -> bool:
    """Whether a cell gates: a cluster-level ATE, ``ey0`` or ``ey1`` cell at or above its floor."""
    return level == "cluster" and estimand in GATED_FLOORS and clusters >= GATED_FLOORS[estimand]


def upper_test_p(hits: int, draws: int) -> float:
    """The exact one-sided p-value of coverage at least :data:`NOMINAL`."""
    return float(stats.binom.cdf(hits, draws, NOMINAL))


def lower_end(hits: int, draws: int) -> float:
    """The lower end of the two-sided :data:`ADEQUATE_CONFIDENCE` Clopper-Pearson interval."""
    if hits == 0:
        return 0.0
    return float(beta_quantile((1.0 - ADEQUATE_CONFIDENCE) / 2.0, hits, draws - hits + 1))


def holm_adjusted(pvalues: Sequence[float]) -> np.ndarray:
    """Holm's step-down adjusted p-values, in the input order."""
    p = np.asarray(pvalues, dtype=float)
    m = p.size
    order = np.argsort(p, kind="stable")
    adjusted = np.empty(m)
    running = 0.0
    for rank, index in enumerate(order):
        running = max(running, min(1.0, (m - rank) * p[index]))
        adjusted[index] = running
    return adjusted


def readings(hits: Mapping[str, int], draws: Mapping[str, int]) -> pd.DataFrame:
    """Each gating cell's p-value, Holm-adjusted p-value, lower end and reading."""
    cells = sorted(hits)
    p = [upper_test_p(hits[c], draws[c]) for c in cells]
    adjusted = holm_adjusted(p)
    rows = []
    for cell, raw, adj in zip(cells, p, adjusted, strict=True):
        low = lower_end(hits[cell], draws[cell])
        if adj <= FAMILY_WISE_ALPHA:
            reading = "fail"
        elif low >= NOMINAL:
            reading = "adequate"
        else:
            reading = "inconclusive"
        rows.append(
            {
                "cell": cell,
                "draws": draws[cell],
                "hits": hits[cell],
                "coverage": hits[cell] / draws[cell],
                "p_value": raw,
                "holm_p_value": float(adj),
                "lower_end": low,
                "reading": reading,
            }
        )
    return pd.DataFrame(rows)


def verdict(table: pd.DataFrame) -> str:
    """``"confirmed"`` when any gating cell fails, else ``"not confirmed"``."""
    return "confirmed" if bool((table["reading"] == "fail").any()) else "not confirmed"


def defect(rows: pd.DataFrame) -> pd.DataFrame:
    """The rows whose recomputed cluster sandwich differs from the package SE before arm leverage scaling beyond tolerance."""
    kept = rows[~rows["lost"].astype(bool)]
    return kept[kept["sandwich_gap"] > DEFECT_RTOL]


def cell_name(law: str, level: str, clusters: int, fit: str, estimand: str) -> str:
    """The name of one cell."""
    return f"{fit}-{estimand}__{law}__{level}__j{clusters}"


def summarize(rows: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """The per-cell diagnosis, the readings of the gating cells, and the paired comparison."""
    lost = rows[rows["lost"].astype(bool)]
    kept = rows[~rows["lost"].astype(bool)].copy()
    keys = ["law", "level", "clusters", "fit", "estimand"]
    cells = []
    for (law, level, clusters, fit, estimand), group in kept.groupby(keys, sort=True):
        lost_here = int(
            (
                (lost["law"] == law)
                & (lost["level"] == level)
                & (lost["clusters"] == clusters)
                & (lost["fit"] == fit)
            ).sum()
        )
        draws = len(group) + lost_here
        sd = float(group["psi"].std(ddof=1))
        cells.append(
            {
                "cell": cell_name(law, level, int(clusters), fit, estimand),
                "law": law,
                "level": level,
                "clusters": int(clusters),
                "fit": fit,
                "estimand": estimand,
                "gated": gated(estimand, int(clusters), level),
                "draws": draws,
                "lost": lost_here,
                "hits": int(group["covered"].sum()),
                "coverage": float(group["covered"].sum()) / draws,
                "withheld": float((group["trigger"].fillna("") != "").mean()),
                "bias_over_sd": float((group["psi"] - group["truth"]).mean()) / sd,
                "se_over_sd": float(group["std_error"].mean()) / sd,
                "oracle_se_over_sd": float(group["oracle_se"].mean()) / sd,
                "se_over_oracle_se": float((group["std_error"] / group["oracle_se"]).mean()),
                "oracle_coverage": float(group["oracle_covered"].mean()),
                "reduced_df_coverage": float(group["covered_reduced_df"].sum()) / draws,
                "max_sandwich_gap": float(group["sandwich_gap"].max()),
                "mean_fit_seconds": float(group["fit_seconds"].mean()),
            }
        )
    cell_table = pd.DataFrame(cells)
    gate = cell_table[cell_table["gated"]]
    table = readings(
        dict(zip(gate["cell"], gate["hits"].astype(int), strict=True)),
        dict(zip(gate["cell"], gate["draws"].astype(int), strict=True)),
    )
    paired = []
    for (law, level, clusters, estimand), group in kept.groupby(
        ["law", "level", "clusters", "estimand"], sort=True
    ):
        for kind in ("known", "estimated"):
            a = group[group["fit"] == f"tmle_in_sample_{kind}"].set_index("replicate")
            b = group[group["fit"] == f"tmle_stacked_{kind}"].set_index("replicate")
            both = a.index.intersection(b.index)
            if len(both) < 2:
                continue
            a, b = a.loc[both], b.loc[both]
            paired.append(
                {
                    "law": law,
                    "level": level,
                    "clusters": int(clusters),
                    "estimand": estimand,
                    "mechanism": kind,
                    "draws": len(both),
                    "psi_correlation": float(np.corrcoef(a["psi"], b["psi"])[0, 1]),
                    "in_sample_only": int((a["covered"] & ~b["covered"]).sum()),
                    "stacked_only": int((~a["covered"] & b["covered"]).sum()),
                    "se_ratio_stacked_over_in_sample": float(
                        (b["std_error"] / a["std_error"]).mean()
                    ),
                }
            )
    return cell_table, table, pd.DataFrame(paired)


def read_rows(output: Path) -> pd.DataFrame:
    """Every shard's rows under ``output``."""
    parts = sorted(output.glob(ROWS_FILE.format(shard="*")))
    if not parts:
        raise FileNotFoundError(f"no rows under {output}")
    return pd.concat(
        [pd.read_csv(part, keep_default_na=False, na_values=[""]) for part in parts],
        ignore_index=True,
    )


def write_summary(output: Path) -> str:
    """Summarize the rows under ``output``; returns the verdict line."""
    rows = read_rows(output)
    for column in ("lost", "covered", "covered_reduced_df", "oracle_covered"):
        rows[column] = rows[column].astype(str).str.lower().eq("true")
    rows["trigger"] = rows["trigger"].fillna("")
    cells, table, paired = summarize(rows)
    cells.to_csv(output / CELLS_FILE, index=False)
    table.to_csv(output / READINGS_FILE, index=False)
    paired.to_csv(output / PAIRED_FILE, index=False)
    flagged = defect(rows)
    counts = table["reading"].value_counts().to_dict()
    line = (
        f"{verdict(table)}; readings {counts}; gating cells {len(table)}; "
        f"defect rows {len(flagged)} (max sandwich gap "
        f"{float(rows.loc[~rows['lost'], 'sandwich_gap'].max()):.3g}); "
        f"lost fits {int(rows['lost'].sum())}"
    )
    (output / VERDICT_FILE).write_text(line + "\n")
    return line


def main(argv: Iterable[str] | None = None) -> None:
    """The command line: ``run`` a shard, or ``summarize`` the rows."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("command", choices=("run", "summarize"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--replicates", type=int, default=REPLICATES)
    parser.add_argument("--shard", type=int, default=0)
    parser.add_argument("--shards", type=int, default=1)
    parser.add_argument("--jobs", type=int, default=os.cpu_count() or 1)
    args = parser.parse_args(None if argv is None else list(argv))
    if args.command == "run":
        print(
            run(
                args.output,
                replicates=args.replicates,
                shard=args.shard,
                shards=args.shards,
                jobs=args.jobs,
            )
        )
    else:
        print(write_summary(args.output))


if __name__ == "__main__":
    main()
