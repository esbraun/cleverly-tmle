r"""The declared readings of ``continuous-survival-early-interval``: variants, ship rule, floor.

Every reading is computed by code from the committed primary rows, which carry, for each target
of each fit, the standardized statistic :math:`z = (f(\hat\psi) - f(\psi_0)) / u` on the
target's inference scale and the curve's df :math:`\nu` floored at 5
(:mod:`tests.studies.continuous_survival_early_interval`).  An interval with critical value
:math:`q` at the switched standard error covers iff :math:`|z| \le q`, so each variant is a rule
for :math:`q` on the same fits (X6 plan-a2 rev 5, section 4, declared before any run):

* ``t`` (the candidate): :math:`q = t_{\nu, 0.975}`;
* ``shipped``: the normal reference, :math:`q = z_{0.975}`;
* ``comparator``: :math:`q = k z_{0.975}`, :math:`k` the pilot's mean :math:`t_\nu / z` over the
  benefit family (every gated risk and difference at all three times;
  :data:`~tests.studies.continuous_survival_early_interval.COMPARATOR_FACTOR`);
* ``placebo``: the t's critical values permuted, with :func:`placebo_seed`, across the fits and
  rows of the benefit family within each cell: the same widths in each cell, no allocation
  within it (a permutation across cells would also credit the t for widening by sample size);
* reported: ``time_comparator`` (the run's mean :math:`t_\nu / z` per quartile over the benefit
  family), ``placebo_cell_time`` (the permutation within each cell and target time), ``ic_t``
  (the t at the influence-curve standard error) and ``global_110`` (the normal reference times
  1.10, an instrument reading of the later-row clause that decides nothing);
* controls: ``t_shrunk`` (the t at 0.70 times the standard error) and ``t_harm_row`` (the t times
  :data:`~tests.studies.continuous_survival_early_interval.HARM_FACTOR`, read at
  :data:`~tests.studies.continuous_survival_early_interval.HARM_ROW` only).

Three changes from plan-a2 4.2, declared before any run: "the placebo fails the benefit clause"
is reported, "the t beats the placebo" is a clause of the rule, and the harm clause on ratios and
restricted means sits in the functionals rule, since they ship the t only through it (a harm
there keeps them on the normal reference and does not block the risks).

:math:`E(\cdot)` is the mean of :math:`|\mathrm{cov} - 0.95|` over a family's rows and
:math:`D(\cdot)` the debiased mean squared deviation (:func:`msd`); paired intervals resample fits
within each cell, every row of a fit together (:func:`family_draws`).  The clauses that need a
gain above 0 read :math:`D`, by its point and bootstrap standard error, and the harm margins read
:math:`E` (a declared change from plan-a2 4.2, before any run): :math:`E` of a row at 0.95 is
about :math:`\sigma_R\sqrt{2/\pi}`, the size of the gains being tested, so its intervals and its
power depend on how the rows sit around 0.95 and on the count, while :math:`D` reads the same
target at every count.  The margin of 0.005 stays on :math:`E`, where it was declared; the noise
term is shared by the paired variants there.  The gain clauses on :math:`E` are reported.  The
claim is a gain in :math:`D`, which weights the worst rows: on the fits that chose the candidate
:math:`D(\text{comparator}) - D(t) = 2.9 \times 10^{-5}`, :math:`D(\text{placebo}) - D(t) =
3.0 \times 10^{-5}` and, at the first quartile, :math:`D(\text{shipped}) - D(t) = 1.6 \times
10^{-4}`.  With no true gain, the point-and-standard-error interval passes a clause with
probability about 0.008, not 0.005 (5,400 simulated runs at 4,000 fits per cell; its far tail is
a little heavier than normal); the bootstrap resamples fits within cells, which is valid because
the cells are independent draws.  The ship rule (:func:`ship_rule`) and the share floor
(:func:`share_floor`) read the gated cells only; the reported cell's rows are published.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from typing import Any

import numpy as np
import pandas as pd
from scipy.special import expit
from scipy.stats import norm

from tests.studies import continuous_survival_early_interval as study
from tests.studies import continuous_survival_early_interval_law as laws
from tests.studies.evidence.inference import bootstrap, clopper_pearson, percentile_interval
from tests.studies.evidence.seeds import stream_seed

MARGINS = study.MARGINS
Z = study.Z
LEVEL = MARGINS.confidence_level
TARGET = 1.0 - MARGINS.alpha
#: The bootstrap draws of every interval: the record's own count.
BOOTSTRAP = MARGINS.bootstrap_replicates
#: Resamples per batch of the family bootstrap.
BATCH = 500
#: The one-sided 0.995 normal quantile of the "above" clauses' 99% intervals.
Z995 = float(norm.ppf(1.0 - (1.0 - LEVEL) / 2.0))
#: The coverage control's shrinkage of the standard error.  0.70, not plan-a2's 0.85: at 0.85 a
#: correct t's shrunken coverage (0.904 to 0.914) sits within the pilot's noise of the clause's
#: 0.92 edge, so the control's power falls with the count; at 0.70 it is 0.85 to 0.89 and the
#: control fires up to a t coverage of 0.97 at every count to the cap (declared before any run).
SHRUNKEN_SE_FACTOR = 0.70
GLOBAL_FACTOR = 1.10
#: The harm clause's ceiling on a row's coverage interval, and on the later rows' excess.
HARM_COVERAGE = 0.98
HARM_EXCESS = 0.005
#: The rows of the coverage control: the t at 0.70 times the SE must fail the coverage clause.
COVERAGE_CONTROL_ROWS = (
    ("w1_rare_cause1", "cif_regimen[control, cause1 @ t=0.7]"),
    ("w2_weibull_admin", "cif_regimen[treated, cause2 @ t=0.12]"),
)
RISKS = ("risk", "difference")
FUNCTIONAL_KINDS = ("ratio", "rmtl", "rmst")


# ------------------------------------------------------------------------- the rows


def long_rows(rows: pd.DataFrame) -> pd.DataFrame:
    """One row per cell, replicate and target, every target of a fit included."""
    gap = float(rows["interval_gap"].max())
    if not gap <= study.INTERVAL_GAP:
        raise ValueError(
            f"a shipped interval differs from its rebuilt one by {gap:.3g}; the statistic does "
            "not represent the interval, so no variant is read"
        )
    head = ["scenario", "replicate"]
    fields = ["estimand", "truth", "estimate", "std_error", "initial_estimate"]
    gated = rows.loc[:, [*head, *fields, *study.TARGET_FIELDS]]
    parts = [gated]
    fits = rows.drop_duplicates(head)
    for scenario, group in fits.groupby("scenario", sort=True):
        law = study.CELLS[str(scenario)][0]
        truth = laws.all_truths(law)
        replicate = group["replicate"].to_numpy()
        for index, name in enumerate(laws.first_quartile(law)):
            columns = {
                field: group[f"early{index}_{field}"].to_numpy(dtype=float)
                for field in study.EARLY_FIELDS
            }
            parts.append(
                pd.DataFrame(
                    {
                        "scenario": scenario,
                        "replicate": replicate,
                        "estimand": name,
                        "truth": truth[name],
                        **columns,
                    }
                )
            )
        for index, name in enumerate(study.functionals(law)):
            columns = {
                field: group[f"functional{index}_{field}"].to_numpy(dtype=float)
                for field in study.FUNCTIONAL_FIELDS
            }
            parts.append(
                pd.DataFrame(
                    {
                        "scenario": scenario,
                        "replicate": replicate,
                        "estimand": name,
                        "truth": truth[name],
                        "estimate": np.nan,
                        **columns,
                    }
                )
            )
    out = pd.concat(parts, ignore_index=True)
    if out["curve_df"].isna().any():
        bad = out.loc[out["curve_df"].isna(), ["scenario", "estimand"]].drop_duplicates()
        raise ValueError(f"a df is not a number at {bad.to_records(index=False).tolist()[:5]}")
    return annotate(out)


def annotate(long: pd.DataFrame) -> pd.DataFrame:
    """``long`` with each target's kind, time index and whether the cell is gated."""
    law = long["scenario"].map(lambda cell: study.CELLS[str(cell)][0])
    pairs = pd.DataFrame({"law": law, "estimand": long["estimand"]}).drop_duplicates()
    index = {
        (a, b): laws.time_index(a, b) for a, b in zip(pairs["law"], pairs["estimand"], strict=True)
    }
    out = long.assign(
        kind=long["estimand"].map(laws.kind),
        time_index=[index[(a, b)] for a, b in zip(law, long["estimand"], strict=True)],
        gated_cell=~long["scenario"].isin(study.REPORTED_CELLS),
    )
    return out.sort_values(["scenario", "estimand", "replicate"], ignore_index=True)


# --------------------------------------------------------------------- the variants


def t_quantile(df: np.ndarray) -> np.ndarray:
    """The candidate's critical value at each row's floored df."""
    return study.critical_value(np.asarray(df, dtype=float))


def benefit_family(long: pd.DataFrame) -> pd.Series:
    """The rows of the benefit family: every gated cell's risks and differences, all times."""
    return long["gated_cell"].astype(bool) & long["kind"].isin(RISKS)


def placebo_seed(*, by_time: bool = False) -> int:
    """The placebo's permutation seed, from its own label of the study's resampling stream."""
    return stream_seed(study.STUDY, "placebo", "cell_time" if by_time else "cell")


def placebo_quantiles(long: pd.DataFrame, *, by_time: bool = False) -> np.ndarray:
    """The t's critical values permuted within each cell's benefit family (and within each
    target time with ``by_time``); the t's elsewhere."""
    q = t_quantile(long["curve_df"].to_numpy())
    family = benefit_family(long).to_numpy()
    rng = np.random.default_rng(placebo_seed(by_time=by_time))
    out = q.copy()
    keys = ["scenario", "time_index"] if by_time else ["scenario"]
    for _, group in long.loc[family].groupby(keys, sort=True):
        index = group.index.to_numpy()
        out[index] = rng.permutation(q[index])
    return out


def time_factors(long: pd.DataFrame) -> dict[int, float]:
    """The run's mean :math:`t_\\nu / z` per target time over the benefit family (reported)."""
    family = long.loc[benefit_family(long)]
    ratio = t_quantile(family["curve_df"].to_numpy()) / Z
    return {
        int(k): float(v)
        for k, v in pd.Series(ratio, index=family.index)
        .groupby(family["time_index"])
        .mean()
        .items()
    }


def _declared(name: str) -> Any:
    value = getattr(study, name)
    if value is None:
        raise RuntimeError(f"{name} is read from the committed pilot and is not yet declared")
    return value


def covered(
    long: pd.DataFrame,
    *,
    comparator_factor: float | None = None,
    harm_row: tuple[str, str] | None = None,
    harm_factor: float | None = None,
) -> dict[str, np.ndarray]:
    """Each variant's coverage indicator on every row of ``long``.

    The comparator and the harm control read the declared pilot values
    (:data:`~tests.studies.continuous_survival_early_interval.COMPARATOR_FACTOR`,
    :data:`~tests.studies.continuous_survival_early_interval.HARM_ROW`,
    :data:`~tests.studies.continuous_survival_early_interval.HARM_FACTOR`) unless given; a
    variant whose value is still undeclared is left out, as it is when the pilot reads its rows.
    """
    comparator_factor = comparator_factor or study.COMPARATOR_FACTOR
    harm_row = harm_row or study.HARM_ROW
    harm_factor = harm_factor or study.HARM_FACTOR
    z = np.abs(long["statistic"].to_numpy(dtype=float))
    q = t_quantile(long["curve_df"].to_numpy())
    se = long["std_error"].to_numpy(dtype=float)
    ic = long["ic_std_error"].to_numpy(dtype=float)
    factors = time_factors(long)
    time_q = Z * long["time_index"].map(factors).fillna(1.0).to_numpy(dtype=float)
    with np.errstate(invalid="ignore", divide="ignore"):
        ic_z = np.where(np.isfinite(ic), z * se / ic, np.nan)
    out = {"t": z <= q, "shipped": z <= Z}
    if comparator_factor is not None:
        out["comparator"] = z <= float(comparator_factor) * Z
    out.update(
        placebo=z <= placebo_quantiles(long),
        placebo_cell_time=z <= placebo_quantiles(long, by_time=True),
        time_comparator=z <= time_q,
        ic_t=ic_z <= q,
        t_shrunk=z / SHRUNKEN_SE_FACTOR <= q,
    )
    if harm_row is not None and harm_factor is not None:
        at = (long["scenario"] == harm_row[0]).to_numpy() & (
            long["estimand"] == harm_row[1]
        ).to_numpy()
        out["t_harm_row"] = np.where(at, z <= float(harm_factor) * q, z <= q)
    out["global_110"] = z <= GLOBAL_FACTOR * Z
    return out


VARIANTS = (
    "t",
    "shipped",
    "comparator",
    "placebo",
    "placebo_cell_time",
    "time_comparator",
    "ic_t",
    "t_shrunk",
    "t_harm_row",
    "global_110",
)


def _width_ratio(group: pd.DataFrame, q: np.ndarray) -> float:
    r"""The mean ratio of the t's width to the shipped width on the reported scale.

    A difference is on the identity scale, so the ratio is :math:`q / z`; a risk inside its
    range is on the range logit, :math:`\operatorname{expit}(c \pm q u)` with :math:`c` the
    estimate's logit and :math:`u` its unit there.  ``nan`` for a ratio or a restricted mean.
    """
    kind = group["kind"].iloc[0]
    if kind == "difference":
        return float(np.mean(q / Z))
    if kind != "risk":
        return float("nan")
    psi = group["estimate"].to_numpy(dtype=float)
    inside = (psi > 0.0) & (psi < 1.0)
    if not inside.any():
        return float("nan")
    psi, q = psi[inside], q[inside]
    unit = group["std_error"].to_numpy(dtype=float)[inside] / (psi * (1.0 - psi))
    centre = np.log(psi / (1.0 - psi))

    def width(k: np.ndarray | float) -> np.ndarray:
        return expit(centre + k * unit) - expit(centre - k * unit)

    return float(np.mean(width(q) / width(Z)))


def _seed(*parts: int) -> int:
    sequence = np.random.SeedSequence([study.RESAMPLING_SEED, *parts])
    return int(sequence.generate_state(1)[0])


def variant_readings(
    long: pd.DataFrame, *, replicates: int = BOOTSTRAP, **declared: Any
) -> pd.DataFrame:
    """Per cell, target and variant: coverage with its 99% interval, and each risk's SE ratio.

    The SE ratio (the mean switched standard error over the estimates' spread, with its 99%
    percentile bootstrap interval) is the calibration rule's other clause; the share floor reads
    it on the first-quartile risks and differences.  A ratio, an RMTL and an RMST carry no
    estimate column and no SE ratio.
    """
    hits = covered(long, **declared)
    q = t_quantile(long["curve_df"].to_numpy())
    records: list[dict[str, Any]] = []
    cells = list(study.CELLS)
    for (scenario, estimand), group in long.groupby(["scenario", "estimand"], sort=True):
        index = group.index.to_numpy()
        fits = len(index)
        first = group.iloc[0]
        ratio: dict[str, float] = {}
        width_ratio = _width_ratio(group, q[index])
        if first["kind"] in RISKS:
            estimate = group["estimate"].to_numpy(dtype=float)
            se = group["std_error"].to_numpy(dtype=float)
            names = list(laws.all_truths(study.CELLS[str(scenario)][0]))
            # A resample of identical fits has no spread (only at smoke counts): its ratio is inf.
            with np.errstate(divide="ignore", invalid="ignore"):
                draws = bootstrap(
                    {"estimate": estimate, "se": se},
                    {"ratio": lambda d: d["se"].mean(axis=1) / d["estimate"].std(axis=1, ddof=1)},
                    replicates=replicates,
                    seed=_seed(cells.index(str(scenario)), names.index(str(estimand))),
                    batch_size=250,
                )
            interval = percentile_interval(draws["ratio"], confidence_level=LEVEL)
            spread = float(np.std(estimate, ddof=1))
            law, n = study.CELLS[str(scenario)]
            oracle = laws.efficiency(law)[str(estimand)] / np.sqrt(n)
            initial = group["initial_estimate"].to_numpy(dtype=float)
            plugin = initial - float(first["truth"])
            ratio = {
                "empirical_se": spread,
                "se_ratio": float(se.mean() / spread),
                "se_ratio_low": interval.low,
                "se_ratio_high": interval.high,
                # The efficient SD over root n: how far the estimate's spread is from the bound.
                "oracle_std_error": float(oracle),
                "spread_over_oracle": float(spread / oracle),
                # The nuisance error the targeting corrects: the plug-in's standardized bias,
                # read on the gated rows (the riding first-quartile rows carry no plug-in).
                "plugin_standardized_bias": float(plugin.mean() / plugin.std(ddof=1))
                if np.isfinite(initial).all()
                else np.nan,
            }
        for variant in hits:
            count = int(hits[variant][index].sum())
            coverage = clopper_pearson(count, fits, confidence_level=LEVEL)
            records.append(
                {
                    "scenario": scenario,
                    "estimand": estimand,
                    "kind": first["kind"],
                    "time_index": int(first["time_index"]),
                    "gated_cell": bool(first["gated_cell"]),
                    "variant": variant,
                    "fits": fits,
                    "coverage": count / fits,
                    "coverage_low": coverage.low,
                    "coverage_high": coverage.high,
                    "critical_ratio": float(np.mean(q[index]) / Z),
                    "width_ratio": width_ratio,
                    "median_df": float(np.median(group["curve_df"])),
                    **ratio,
                }
            )
    return pd.DataFrame.from_records(records)


# --------------------------------------------------------------- the family bootstrap


def family_draws(
    long: pd.DataFrame,
    family: pd.Series,
    statistics: Mapping[str, Callable[[Mapping[str, np.ndarray]], np.ndarray]],
    *,
    replicates: int = BOOTSTRAP,
    seed: int,
    sample_size: int | None = None,
    declared: Mapping[str, Any] | None = None,
) -> dict[str, np.ndarray]:
    """Paired draws of statistics of the family's row coverages, resampling fits per cell.

    Each statistic maps ``{variant: (B, rows)}`` coverages to ``(B,)``; the rows are the
    family's (cell, target) rows in a fixed order, and every row of a resampled fit moves
    together.  Each cell draws ``sample_size`` fits (its own count by default: the bootstrap);
    the pilot draws the declared run's count, so the draws are pseudo-runs at that size.  The
    point value is the statistic at the observed coverages (:func:`family_point`).
    """
    hits = covered(long, **(declared or {}))
    chosen = long.loc[family]
    blocks = []
    for scenario, group in chosen.groupby("scenario", sort=True):
        wide = {
            variant: pd.DataFrame(
                {
                    "replicate": group["replicate"].to_numpy(),
                    "estimand": group["estimand"].to_numpy(),
                    "hit": hits[variant][group.index.to_numpy()].astype(float),
                }
            )
            .pivot(index="replicate", columns="estimand", values="hit")
            .sort_index(axis=1)
            for variant in hits
        }
        if any(frame.isna().to_numpy().any() for frame in wide.values()):
            raise ValueError(f"{scenario}: a fit lacks a family row")
        blocks.append({variant: frame.to_numpy() for variant, frame in wide.items()})
    rng = np.random.default_rng(seed)
    out = {name: np.empty(replicates, dtype=float) for name in statistics}
    for start in range(0, replicates, BATCH):
        stop = min(start + BATCH, replicates)
        size = stop - start
        parts: dict[str, list[np.ndarray]] = {variant: [] for variant in hits}
        sizes = []
        for block in blocks:
            fits, rows = next(iter(block.values())).shape
            draws = fits if sample_size is None else sample_size
            counts = rng.multinomial(draws, np.full(fits, 1.0 / fits), size=size)
            for variant, matrix in block.items():
                parts[variant].append(counts @ matrix / draws)
            sizes.append(np.full(rows, float(draws)))
        coverages = {variant: np.concatenate(p, axis=1) for variant, p in parts.items()}
        coverages[FITS] = np.concatenate(sizes)[None, :]
        for name, statistic in statistics.items():
            out[name][start:stop] = statistic(coverages)
    return out


def family_point(
    long: pd.DataFrame,
    family: pd.Series,
    statistics: Mapping[str, Callable[[Mapping[str, np.ndarray]], np.ndarray]],
    declared: Mapping[str, Any] | None = None,
) -> dict[str, float]:
    """Each statistic at the observed row coverages of the family."""
    hits = covered(long, **(declared or {}))
    chosen = long.loc[family]
    keys = [chosen["scenario"], chosen["estimand"]]
    coverages = {
        variant: pd.Series(hits[variant][chosen.index.to_numpy()].astype(float))
        .groupby([k.to_numpy() for k in keys])
        .mean()
        .to_numpy()[None, :]
        for variant in hits
    }
    coverages[FITS] = (
        pd.Series(np.ones(len(chosen))).groupby([k.to_numpy() for k in keys]).sum().to_numpy()
    )[None, :]
    return {name: float(statistic(coverages)[0]) for name, statistic in statistics.items()}


#: The key under which a family's coverages carry each row's count of fits.
FITS = "__fits__"


def msd(variant: str) -> Callable[[Mapping[str, np.ndarray]], np.ndarray]:
    r""":math:`D(\text{variant})`: the debiased mean squared deviation of the rows from 0.95.

    Each row adds :math:`(\hat c - 0.95)^2 - \hat c (1 - \hat c) / (R - 1)`, unbiased for
    :math:`(c - 0.95)^2` at the row's :math:`R` fits, so :math:`D` reads the same target at
    every count and its spread falls at least as fast as :math:`1/\sqrt{R}`.
    """
    return lambda c: (
        (c[variant] - TARGET) ** 2 - c[variant] * (1.0 - c[variant]) / (c[FITS] - 1.0)
    ).mean(axis=1)


def msd_gap(worse: str, better: str) -> Callable[[Mapping[str, np.ndarray]], np.ndarray]:
    r""":math:`D(\text{worse}) - D(\text{better})`."""
    return lambda c: msd(worse)(c) - msd(better)(c)


def excess(variant: str) -> Callable[[Mapping[str, np.ndarray]], np.ndarray]:
    """:math:`E(\\text{variant})`: the mean over the family's rows of :math:`|cov - 0.95|`."""
    return lambda c: np.abs(c[variant] - TARGET).mean(axis=1)


def gap(worse: str, better: str) -> Callable[[Mapping[str, np.ndarray]], np.ndarray]:
    """:math:`E(\\text{worse}) - E(\\text{better})`."""
    return lambda c: excess(worse)(c) - excess(better)(c)


# ------------------------------------------------------------------------ the rule


def _families(long: pd.DataFrame) -> dict[str, pd.Series]:
    gated = long["gated_cell"].astype(bool)
    risks = long["kind"].isin(RISKS)
    return {
        "benefit": gated & risks,
        "first_quartile": gated & risks & (long["time_index"] == 0),
        "later": gated & risks & (long["time_index"] > 0),
        "functionals": gated & long["kind"].isin(FUNCTIONAL_KINDS),
    }


#: ``clause -> (family, worse, better, side)``.  An ``"above"`` clause passes when the 99%
#: interval of :math:`D(\text{worse}) - D(\text{better})` (:func:`msd_gap`), the point plus or
#: minus :math:`z_{0.995}` bootstrap standard errors, lies above 0; a ``"below"`` clause when the
#: 99% percentile interval of :math:`E(\text{worse}) - E(\text{better})` (:func:`gap`) has its
#: upper bound at most :data:`HARM_EXCESS`.
CLAUSES: dict[str, tuple[str, str, str, str]] = {
    "benefit_comparator": ("benefit", "comparator", "t", "above"),
    "benefit_shipped": ("first_quartile", "shipped", "t", "above"),
    "harm_later": ("later", "t", "shipped", "below"),
    "functionals_excess": ("functionals", "t", "shipped", "below"),
    "placebo_benefit": ("benefit", "comparator", "placebo", "above"),
    "placebo_beaten": ("benefit", "placebo", "t", "above"),
    "global_110_later": ("later", "global_110", "shipped", "below"),
    "time_comparator_benefit": ("benefit", "time_comparator", "t", "above"),
    "placebo_cell_time_beaten": ("benefit", "placebo_cell_time", "t", "above"),
    # The rule's gain clauses on E, reported (plan-a2 rev 5 quoted E; the rule reads D).
    "benefit_comparator_e": ("benefit", "comparator", "t", "reported_e"),
    "benefit_shipped_e": ("first_quartile", "shipped", "t", "reported_e"),
    "placebo_beaten_e": ("benefit", "placebo", "t", "reported_e"),
}


def harm_rows(variants: pd.DataFrame, kinds: tuple[str, ...], variant: str = "t") -> list[str]:
    """``cell/target`` of each gated row whose ``variant`` coverage interval lies wholly above
    0.98 while the shipped interval's does not."""
    keys = ["scenario", "estimand"]
    chosen = variants.loc[variants["gated_cell"].astype(bool) & variants["kind"].isin(kinds)]
    candidate = chosen.loc[chosen["variant"] == variant].set_index(keys)
    shipped = chosen.loc[chosen["variant"] == "shipped"].set_index(keys).loc[candidate.index]
    fires = (candidate["coverage_low"] > HARM_COVERAGE) & ~(shipped["coverage_low"] > HARM_COVERAGE)
    return [f"{c}/{e}" for c, e in fires.index[fires.to_numpy()]]


def clause_statistic(clause: str) -> Callable[[Mapping[str, np.ndarray]], np.ndarray]:
    """The statistic a clause reads: :func:`msd_gap` above 0, :func:`gap` below the margin."""
    _, worse, better, side = CLAUSES[clause]
    return msd_gap(worse, better) if side == "above" else gap(worse, better)


def clause_readings(long: pd.DataFrame, *, replicates: int = BOOTSTRAP) -> pd.DataFrame:
    """Each clause's point value, 99% interval and whether it passes.

    An ``"above"`` clause reads :math:`D`, which is smooth and unbiased, by its point and
    bootstrap standard error (the percentile interval of a debiased statistic is centred on the
    plug-in, not on the point); a ``"below"`` clause reads :math:`E` by its percentile interval.
    """
    families = _families(long)
    records = []
    for number, (clause, (family, worse, better, side)) in enumerate(CLAUSES.items()):
        statistic = {clause: clause_statistic(clause)}
        point = family_point(long, families[family], statistic)[clause]
        draws = family_draws(
            long, families[family], statistic, replicates=replicates, seed=_seed(100, number)
        )[clause]
        if side == "above":
            spread = float(np.std(draws, ddof=1))
            low, high = point - Z995 * spread, point + Z995 * spread
            passed = low > 0.0
        else:
            interval = percentile_interval(draws, confidence_level=LEVEL)
            low, high = interval.low, interval.high
            passed = high <= HARM_EXCESS if side == "below" else low > 0.0
        records.append(
            {
                "clause": clause,
                "family": family,
                "worse": worse,
                "better": better,
                "side": side,
                "statistic": "msd" if side == "above" else "excess",
                "value": point,
                "low": float(low),
                "high": float(high),
                "passed": bool(passed),
            }
        )
    return pd.DataFrame.from_records(records)


def ship_rule(
    long: pd.DataFrame, variants: pd.DataFrame, *, replicates: int = BOOTSTRAP
) -> pd.DataFrame:
    """The ship rule, the functionals rule and every control, one row each, with the reading.

    ``ships`` is the t's verdict for risks and differences; ``functionals`` whether ratios and
    restricted means take it (:data:`cleverly.survival.result.CURVE_T_FUNCTIONALS`);
    ``instrument_ok`` is False when a control misbehaves, which voids the run.  ``variants``
    is :func:`variant_readings` of ``long``.  A clause row carries its clause's statistic, point
    and 99% bounds; ``placebo_fails_benefit`` and ``global_110_fires`` are the negations of the
    clauses whose bounds they show.
    """
    table = clause_readings(long, replicates=replicates).set_index("clause")
    clauses = table["passed"]
    harm = harm_rows(variants, RISKS)
    functional_harm = harm_rows(variants, FUNCTIONAL_KINDS)
    harm_cell, harm_name = _declared("HARM_ROW")
    control_harm = harm_rows(
        variants.loc[(variants["scenario"] == harm_cell) & (variants["estimand"] == harm_name)],
        RISKS + FUNCTIONAL_KINDS,
        variant="t_harm_row",
    )
    keyed = variants.set_index(["scenario", "estimand", "variant"])
    shrunk_fails = [
        not (
            keyed.loc[(cell, name, "t_shrunk"), "coverage_low"] >= MARGINS.calibration_coverage[0]
            and keyed.loc[(cell, name, "t_shrunk"), "coverage_high"]
            <= MARGINS.calibration_coverage[1]
        )
        for cell, name in COVERAGE_CONTROL_ROWS
    ]
    rows = [
        ("benefit_comparator", "rule", bool(clauses["benefit_comparator"]), ""),
        ("benefit_shipped", "rule", bool(clauses["benefit_shipped"]), ""),
        ("harm_rows", "rule", not harm, ";".join(harm)),
        ("harm_later", "rule", bool(clauses["harm_later"]), ""),
        ("functionals_rows", "functionals", not functional_harm, ";".join(functional_harm)),
        ("functionals_excess", "functionals", bool(clauses["functionals_excess"]), ""),
        ("functionals_power", "functionals", bool(_declared("FUNCTIONAL_POWER_OK")), ""),
        # Reported, not a control (a declared change from plan-a2 4.2, before any run): the
        # same widths allocated at random cover a little closer to 0.95 than one constant width,
        # by Jensen's inequality where most rows over-cover at the constant (0.0075 against
        # 0.0076 on the committed fits), so a large run can resolve the placebo past the
        # comparator.  ``placebo_beaten`` carries the allocation test.
        ("placebo_fails_benefit", "reported", not bool(clauses["placebo_benefit"]), ""),
        # A clause of the rule, not a control (a declared change from plan-a2 4.2, before any
        # run): the benefit against the comparator alone is passed by the same widths shuffled
        # across rows, through the Jensen gain above, so only beating the placebo shows that the
        # t's allocation of width carries information.
        ("placebo_beaten", "rule", bool(clauses["placebo_beaten"]), ""),
        ("coverage_control", "control", all(shrunk_fails), ""),
        ("harm_row_control", "control", bool(control_harm), ";".join(control_harm)),
        ("global_110_fires", "reported", not bool(clauses["global_110_later"]), ""),
        (
            "placebo_cell_time_beaten",
            "reported",
            bool(clauses["placebo_cell_time_beaten"]),
            "",
        ),
        (
            "time_comparator_benefit",
            "reported",
            bool(clauses["time_comparator_benefit"]),
            "",
        ),
        *(
            (clause, "reported", bool(clauses[clause]), "")
            for clause in ("benefit_comparator_e", "benefit_shipped_e", "placebo_beaten_e")
        ),
    ]
    frame = pd.DataFrame(rows, columns=["reading", "role", "passed", "where"])
    # Each clause row carries its statistic, point and 99% bounds, so a verdict shows why.
    source = frame["reading"].map(lambda name: _CLAUSE_OF.get(name, name))
    for column in ("statistic", "value", "low", "high"):
        frame[column] = source.map(
            lambda name, column=column: (
                table[column].get(name, np.nan)
                if name in table.index
                else (np.nan if column != "statistic" else "")
            )
        )
    rule = frame.loc[frame["role"] == "rule", "passed"].all()
    instruments = frame.loc[frame["role"] == "control", "passed"].all()
    functional = rule and frame.loc[frame["role"] == "functionals", "passed"].all()
    summary = pd.DataFrame(
        [
            ("ships", "verdict", bool(rule), ""),
            ("functionals", "verdict", bool(functional), ""),
            ("instrument_ok", "verdict", bool(instruments), ""),
        ],
        columns=["reading", "role", "passed", "where"],
    )
    return pd.concat([frame, summary], ignore_index=True)


#: The ship-rule readings whose clause has another name in :data:`CLAUSES`.
_CLAUSE_OF = {"placebo_fails_benefit": "placebo_benefit", "global_110_fires": "global_110_later"}


def verdict(rule: pd.DataFrame, reading: str) -> bool:
    """One verdict row of a committed ``ship-rule.csv``."""
    return bool(rule.set_index("reading").loc[reading, "passed"])


# ------------------------------------------------------------------------ the floor


def calibration_pass(frame: pd.DataFrame) -> pd.Series:
    """The calibration rule: the t's coverage interval in (0.92, 0.98), the SE ratio's in
    (0.93, 1.07); a row conservative on coverage fails."""
    low, high = MARGINS.calibration_se_ratio
    coverage_low, coverage_high = MARGINS.calibration_coverage
    return (
        (frame["se_ratio_low"] >= low)
        & (frame["se_ratio_high"] <= high)
        & (frame["coverage_low"] >= coverage_low)
        & (frame["coverage_high"] <= coverage_high)
    )


def share_floor(variants: pd.DataFrame) -> pd.DataFrame:
    """Each gated first-quartile risk and difference under the calibration rule, and the floor.

    ``SHARE_FLOOR_DEFAULT`` falls from 0.40 to 0.25, and no lower, only if every row passes
    (plan-a2 4.3).
    """
    chosen = variants.loc[
        (variants["variant"] == "t")
        & variants["gated_cell"].astype(bool)
        & variants["kind"].isin(RISKS)
        & (variants["time_index"] == 0)
    ].copy()
    chosen["rule_passed"] = calibration_pass(chosen)
    floor = 0.25 if bool(chosen["rule_passed"].all()) else 0.40
    chosen["share_floor"] = floor
    return chosen.loc[
        :,
        [
            "scenario",
            "estimand",
            "coverage",
            "coverage_low",
            "coverage_high",
            "se_ratio",
            "se_ratio_low",
            "se_ratio_high",
            "rule_passed",
            "share_floor",
        ],
    ].reset_index(drop=True)
