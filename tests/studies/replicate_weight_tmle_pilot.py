r"""The pilot of ``replicate-weight-tmle`` (X2 S1): levers, R, the withheld-refit rule, timings.

Run it from the repository root, single-threaded, into a scratch directory::

    OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
        python -m tests.studies.replicate_weight_tmle_pilot --output DIR --jobs J

It fits the declared pilot plan on the ``"pilot"`` stream: every part of every cell to
:data:`~tests.studies.replicate_weight_tmle.PILOT_DRAWS` draws, and the parts of
:data:`~tests.studies.replicate_weight_tmle.PILOT_PLAN` further (``--draws`` scales the whole
plan for a smoke, ``--cells`` narrows it, ``--stream`` keeps a smoke apart). It then runs the
oracle Monte Carlo (:data:`~tests.studies.replicate_weight_tmle.ORACLE_DRAWS` draws per layout,
no fits, on ``"<stream>-oracle"``; ``--oracle-draws`` narrows it). ``--extend DIR --cells C``
continues the pilot in ``DIR`` for cells ``C`` (:func:`extend_pilot`, the declared
:data:`~tests.studies.replicate_weight_tmle.PILOT_ROUTE`) into a new ``--output``.
A pilot stopped by a restart resumes when run again with the same arguments, at the same
commit, into the same ``--output``: it keeps each finished key under ``checkpoints/`` and each
oracle chunk under ``oracle-chunks/`` there, and ``pilot-run.json`` pins the arguments
(:func:`resume_guard`).
It writes:

============================  ================================================================
file                          contents
============================  ================================================================
``pilot-rows.csv.gz``         every property row, with each key's CPU seconds and, on a gated
                              arm's row, the oracle point and SE on the same draw
``pilot-failures.csv``        the recorded failures of lost keys (only when a key raised)
``pilot-summary.csv``         the family's summary and verdicts on the pilot draws
``pilot-levers.csv``          the three lever targets at :math:`L = 31` and whether each is met
``pilot-withheld.csv``        each (R) arm's draws with a withheld refit, its allowance, and
                              whether the arm stays a declared positive
``pilot-oracle-moments.csv``  the oracle Monte Carlo's raw moments per 2,000-draw chunk
``pilot-oracle.csv``          each layout and type's oracle SE ratio, its SE and influence SD,
                              rebuilt from the moments
``pilot-centres.csv``         each gated positive's plug-in centre and SE, its fit factor and
                              whether that factor lies outside its class allowance
``pilot-plan.csv``            each part's planned, fitted and capped draws
``pilot-sizing.csv``          each gated cell's R, predictive G0 pass and status (``sized``,
                              ``extend``, ``power_fallback`` or ``diagnose``), each
                              counted arm's predictive pass, each reporting-only positive
                              (design review 5), the family's predictive false red with
                              every cell at its count, each shard's work, G1 and each
                              control's power
``pilot-timing.csv``          mean CPU seconds per key, and the declared run's property-phase
                              CPU-hours at the sized counts
============================  ================================================================

**What the pilot decides** (plan rev 6 section 5.1; design reviews 1 and 2). The levers stay at
:data:`~tests.studies.replicate_weight_laws.LEVERS` when ``pilot-levers.csv`` meets every
target; otherwise the declaration moves them and the pilot runs again. Each gated cell's R is
:func:`~tests.studies.replicate_weight_tmle.size_cells` on the predictive pass at the plug-in
centres and their SEs. A cell whose status is ``extend`` is extended; one whose status is
``power_fallback`` runs at its count with its gate kept and its designed pass stated; and one
whose status is ``diagnose`` stops the declaration for diagnosis (design review 3, S1). An (R) arm whose withheld count exceeds its
allowance leaves that cell's positives. The commit that reads the pilot copies these files into
``tests/canonical/replicate_weight_tmle/``, sets the levers,
:data:`~tests.studies.replicate_weight_tmle.SIZED_REPLICATES` and
:data:`~tests.studies.replicate_weight_tmle.PILOT_READ`, and the design test recomputes every
decision from the committed files.
"""

from __future__ import annotations

import argparse
import json
import math
import pickle
import subprocess
from collections.abc import Sequence
from pathlib import Path
from typing import Any, Final

import numpy as np
import pandas as pd
from scipy import stats

from tests.parallel import available_cores
from tests.studies import replicate_weight_laws as laws
from tests.studies import replicate_weight_tmle as study
from tests.studies import replicate_weight_tmle_properties as properties
from tests.studies.evidence import property_failures, replication
from tests.studies.evidence.inference import clopper_pearson

#: The files the pilot writes.
PILOT_FILES: Final[tuple[str, ...]] = (
    "pilot-rows.csv.gz",
    "pilot-summary.csv",
    "pilot-levers.csv",
    "pilot-withheld.csv",
    "pilot-oracle-moments.csv",
    "pilot-oracle.csv",
    "pilot-centres.csv",
    "pilot-plan.csv",
    "pilot-sizing.csv",
    "pilot-timing.csv",
    "pilot-run.json",
    "pilot-failures.csv",
)
#: The cells the lever targets read.
LEVER_CELLS: Final[tuple[str, ...]] = ("A31", "B31")


def _summary_row(summary: pd.DataFrame, cell: str) -> pd.Series | None:
    found = summary.loc[summary["cell"] == cell]
    return None if found.empty else found.iloc[0]


def levers(summary: pd.DataFrame) -> pd.DataFrame:
    """The lever targets (:data:`~tests.studies.replicate_weight_laws.LEVER_TARGETS`) on the pilot."""
    targets = laws.LEVER_TARGETS
    out = []
    for name in LEVER_CELLS:
        for arm, target, side in (
            ("iid_control", targets["iid_over_brr_at_most"], "at_most"),
            ("cluster_ic_witness", targets["cluster_over_brr_at_least"], "at_least"),
        ):
            row = _summary_row(summary, study.cell_name(name, arm))
            value = math.nan if row is None else float(row["paired_se_ratio"])
            met = value <= target if side == "at_most" else value >= target
            out.append(
                {
                    "target": f"{name} {arm} paired ratio",
                    "value": value,
                    "threshold": target,
                    "side": side,
                    "met": bool(met),
                }
            )
    row = _summary_row(summary, study.cell_name("UW", study.UNWEIGHTED_ARM))
    value = math.nan if row is None else abs(float(row["standardized_bias"]))
    target = targets["unweighted_bias_sd_at_least"]
    out.append(
        {
            "target": "UW |bias|/SD",
            "value": value,
            "threshold": target,
            "side": "at_least",
            "met": bool(value >= target),
        }
    )
    frame = pd.DataFrame(out)
    return frame


def withheld(rows: pd.DataFrame) -> pd.DataFrame:
    """Each (R) arm's draws with a withheld refit, and the declared-positive rule (review S3).

    An arm stays a positive unless its count exceeds
    :func:`~tests.studies.replicate_weight_tmle.withheld_allowance` at its draws: the one-sided
    99% binomial quantile at :data:`~tests.studies.replicate_weight_tmle.WITHHELD_RATE`.
    """
    out = []
    refits = rows.loc[rows["cell"].str.contains("__refit_")]
    for cell, group in refits.groupby("cell", sort=True):
        draws = len(group)
        hit = int(((group["withheld"] == 1) | (group["failed_refits"] > 0)).sum())
        allowance = study.withheld_allowance(draws)
        out.append(
            {
                "cell": cell,
                "draws": draws,
                "draws_with_withheld_refit": hit,
                "withheld_refits": int(group["failed_refits"].sum()),
                "share": hit / draws,
                "share_ci_upper": clopper_pearson(hit, draws, confidence_level=0.99).high,
                "allowance": allowance,
                "declared_positive": bool(hit <= allowance),
            }
        )
    return pd.DataFrame(out)


def kurtosis(rows: pd.DataFrame) -> dict[str, float]:
    """Each gated cell's largest Pearson kurtosis of a positive arm's estimate."""
    out: dict[str, float] = {}
    positives = rows.loc[rows["role"] == study.POSITIVE]
    for cell, group in positives.groupby("cell"):
        name = str(cell).split("__", 1)[0]
        value = float(stats.kurtosis(group["estimate"].to_numpy(), fisher=False))
        out[name] = max(out.get(name, -math.inf), value)
    return out


def _control_power(row: pd.Series, draws: int, replicates: int) -> float:
    """A paired control's power at ``replicates``: the pilot's ratio and its CI scaled by root R."""
    arm = properties.arm_of(str(row["cell"]))
    _, side, threshold = study.CONTROLS[arm]
    z = stats.norm.ppf(0.995)
    ratio = float(row["paired_se_ratio"])
    sd = (float(row["paired_se_ratio_ci_upper"]) - float(row["paired_se_ratio_ci_lower"])) / (2 * z)
    sd *= math.sqrt(draws / replicates)
    if not math.isfinite(ratio):
        return math.nan
    if sd == 0:
        # A deterministic mutation (Fay or JKn constants) has the same ratio on every draw.
        return float(ratio < threshold if side == "below" else ratio > threshold)
    if not (math.isfinite(sd) and sd > 0):
        return math.nan
    if side == "below":
        return float(stats.norm.cdf((threshold - z * sd - ratio) / sd))
    return float(stats.norm.sf((threshold + z * sd - ratio) / sd))


# ------------------------------------------------------------------------------ the plan


#: A part's draw range in the pilot: ``(cell, part) -> (start, stop)``.
Plan = dict[tuple[str, str], tuple[int, int]]


def pilot_plan(base: int = study.PILOT_DRAWS, cells: Sequence[str] | None = None) -> Plan:
    """Every part's draws: :func:`~tests.studies.replicate_weight_tmle.pilot_count` from 0."""
    names = list(study.CELLS) if cells is None else list(cells)
    return {
        (name, part): (0, study.pilot_count(name, part, base))
        for name in names
        for part in study.parts(study.CELLS[name])
    }


def fitted_counts(rows: pd.DataFrame) -> dict[tuple[str, str], int]:
    """Each part's fitted draws in a pilot's rows, checked to be the indices 0 to n - 1."""
    keyed = rows.loc[rows["cpu_seconds"] > 0]
    out: dict[tuple[str, str], int] = {}
    names = keyed["cell"].str.split("__").str[0]
    for (name, part), group in keyed.groupby([names, keyed["part"]]):
        replicates = np.sort(group["replicate"].to_numpy(dtype=int))
        if not np.array_equal(replicates, np.arange(len(replicates))):
            raise ValueError(f"{name}/{part}: the pilot's draws are not 0 to {len(replicates) - 1}")
        out[(str(name), str(part))] = len(replicates)
    return out


def extension_plan(
    rows: pd.DataFrame, cells: Sequence[str], factor: int, base: int = study.PILOT_DRAWS
) -> Plan:
    """The declared extension (:data:`~tests.studies.replicate_weight_tmle.PILOT_ROUTE`).

    Each part of ``cells`` continues the pilot stream's draw indices from its fitted count to
    ``factor`` times it, capped at
    :data:`~tests.studies.replicate_weight_tmle.EXTENSION_FACTOR_CAP` times its planned count,
    so no index is fitted twice and the merged rows are one draw sequence per part.
    """
    fitted = fitted_counts(rows)
    out: Plan = {}
    for name in cells:
        for part in study.parts(study.CELLS[name]):
            start = fitted[(name, part)]
            cap = study.EXTENSION_FACTOR_CAP * study.pilot_count(name, part, base)
            stop = min(start * factor, cap)
            if stop > start:
                out[(name, part)] = (start, stop)
    return out


def plan_table(rows: pd.DataFrame, base: int) -> pd.DataFrame:
    """Each part's planned, fitted and capped pilot draws."""
    fitted = fitted_counts(rows)
    out = []
    for (name, part), count in sorted(fitted.items()):
        planned = study.pilot_count(name, part, base)
        out.append(
            {
                "cell": name,
                "part": part,
                "planned": planned,
                "fitted": count,
                "cap": study.EXTENSION_FACTOR_CAP * planned,
                "base": base,
            }
        )
    return pd.DataFrame(out)


# ------------------------------------------------------------------------------ oracle


def _oracle_chunk(
    layout: str, start: int, stop: int, stream: str, keep: Path | None = None
) -> dict[str, Any]:
    path = None if keep is None else keep / f"{layout}-{start}-{stop}.pkl"
    if path is not None and path.exists():
        with path.open("rb") as handle:
            kept: dict[str, Any] = pickle.load(handle)
        return kept
    np.seterr(all="ignore")
    moments = study.oracle_moments(study.oracle_draws(layout, start, stop, stream), layout, start)
    if path is not None:
        partial = path.with_suffix(".partial")
        with partial.open("wb") as handle:
            pickle.dump(moments, handle)
        partial.replace(path)
    return moments


def oracle_monte_carlo(
    draws: int = study.ORACLE_DRAWS,
    n_jobs: int = 1,
    stream: str = "pilot-oracle",
    chunk: int = study.ORACLE_CHUNK,
    keep: Path | None = None,
) -> pd.DataFrame:
    """Every layout's oracle Monte Carlo (no fits), one row of raw moments per chunk.

    With ``keep``, each finished chunk's moments are kept there and reused on a rerun, so a
    stopped pilot resumes without redrawing them; a chunk's draws are a function of its
    layout, start, stop and stream, so a reused chunk equals a redrawn one.
    """
    from joblib import Parallel, delayed

    if keep is not None:
        keep.mkdir(parents=True, exist_ok=True)

    tasks = [
        (layout, start, min(start + chunk, draws))
        for layout in study.LAYOUTS
        for start in range(0, draws, chunk)
    ]
    parts = Parallel(n_jobs=n_jobs)(
        delayed(_oracle_chunk)(layout, start, stop, stream, keep) for layout, start, stop in tasks
    )
    return pd.DataFrame(parts)


#: The arms whose rows carry the oracle on their draw: the gated positives, and A31m's (L)
#: control, whose draws are that cell's shared point.
def _oracle_arm(name: str, arm: str, role: str) -> bool:
    return name in study.GATED_CELLS and (
        role == study.POSITIVE or arm == "linearized_under_misspecification"
    )


def with_oracle(rows: pd.DataFrame, stream: str) -> pd.DataFrame:
    """The pilot rows with the oracle point and SE of each gated arm's own draw.

    The oracle reads the same frame and, for a bootstrap arm, the same Rao-Wu seed as the fit,
    so the paired fit factors of :func:`centres` hold the draw's noise in common.
    """
    out = rows.copy()
    out["oracle_estimate"] = math.nan
    out["oracle_std_error"] = math.nan
    names = out["cell"].str.split("__").str[0]
    arms = out["cell"].str.split("__").str[1]
    mask = np.array(
        [_oracle_arm(n, a, r) for n, a, r in zip(names, arms, out["role"], strict=True)],
        dtype=bool,
    )
    for name in study.GATED_CELLS:
        here = mask & (names == name).to_numpy()
        if not here.any():
            continue
        cell = study.CELLS[name]
        types = tuple(
            sorted({study.arm_type(arm) for arm, role in cell.arms if _oracle_arm(name, arm, role)})
        )
        templates = study._templates(cell, types)
        values: dict[int, tuple[float, dict[str, float]]] = {}
        for replicate in sorted(set(out.loc[here, "replicate"].astype(int))):
            frame = study.draw(cell, study.draw_seed(name, replicate, stream))
            seed = study.stream_seed(study.STUDY, stream, name, replicate, "bootstrap")
            values[replicate] = study.oracle_values(cell, frame, seed, types, templates)
        for index in out.index[here]:
            psi, ses = values[int(out.at[index, "replicate"])]
            arm = properties.arm_of(str(out.at[index, "cell"]))
            out.at[index, "oracle_estimate"] = psi
            out.at[index, "oracle_std_error"] = ses[study.arm_type(arm)]
    return out


# ------------------------------------------------------------------------------ centres


def point_arm(name: str) -> str | None:
    """The arm whose draws carry an in-sample cell's shared point, or ``None`` (cross-fit).

    In configs A and A_mis every fit of a draw is the same in-sample fit, so (L) and (R) share
    the point estimate; the variance factor then reads the cell's ``linearized`` draws.
    """
    cell = study.CELLS[name]
    if cell.config == "A":
        return "linearized_brr"
    if cell.config == "A_mis":
        return "linearized_under_misspecification"
    return None


def _se_factor(group: pd.DataFrame) -> float:
    return float(group["std_error"].mean() / group["oracle_std_error"].mean())


def _var_factor(group: pd.DataFrame) -> float:
    return float(group["estimate"].var(ddof=1) / group["oracle_estimate"].var(ddof=1))


def _boot_sd(
    frame: pd.DataFrame, statistic: Any, rng: np.random.Generator, resamples: int
) -> float:
    values = frame.reset_index(drop=True)
    draws = [
        statistic(values.iloc[rng.integers(0, len(values), len(values))]) for _ in range(resamples)
    ]
    return float(np.std(draws, ddof=1))


def _joint_relative(
    group: pd.DataFrame, point: pd.DataFrame, rng: np.random.Generator, resamples: int
) -> float:
    """The fit factor's relative bootstrap SD, resampling the shared-point draws jointly.

    The SE factor reads the arm's draws and the variance factor the cell's shared-point draws,
    which include them (design review 3, N3). Each resample draws the shared-point draws with
    replacement; its variance factor reads them, and its SE factor the arm's rows among them,
    with their multiplicity, so the two factors' covariance enters the SD.
    """
    replicates = point["replicate"].to_numpy()
    estimate = point["estimate"].to_numpy(dtype=float)
    oracle_estimate = point["oracle_estimate"].to_numpy(dtype=float)
    arm = group.drop_duplicates("replicate").set_index("replicate")
    held = np.isin(replicates, arm.index.to_numpy())
    se = np.zeros(len(replicates))
    oracle_se = np.zeros(len(replicates))
    se[held] = arm.loc[replicates[held], "std_error"].to_numpy(dtype=float)
    oracle_se[held] = arm.loc[replicates[held], "oracle_std_error"].to_numpy(dtype=float)

    def factor(index: np.ndarray) -> float:
        mine = index[held[index]]
        ratio = se[mine].mean() / oracle_se[mine].mean()
        return float(
            ratio / math.sqrt(estimate[index].var(ddof=1) / oracle_estimate[index].var(ddof=1))
        )

    count = len(replicates)
    base = factor(np.arange(count))
    draws = [factor(rng.integers(0, count, count)) for _ in range(resamples)]
    return float(np.std(draws, ddof=1)) / base


def centres(rows: pd.DataFrame, oracle: pd.DataFrame, resamples: int = 500) -> pd.DataFrame:
    """Each gated positive's plug-in centre, its SE, and its fit factor against its allowance.

    The centre is the oracle ratio of the arm's layout and type times the fit factor
    ``mean(SE) / mean(SE_oracle) / sqrt(Var psi / Var psi_oracle)``. The SE factor reads the
    arm's own shown draws; the variance factor reads the cell's shared-point draws in an
    in-sample cell (:func:`point_arm`; the points are checked equal on common draws) and the
    arm's own draws otherwise. The SEs are bootstraps of the pilot draws, jointly over the
    shared-point draws in an in-sample cell (:func:`_joint_relative`), combined with the oracle
    ratio's own SE. An arm whose
    fit factor's 99% interval lies wholly outside ``1 +- a`` (its class's allowance) is out.
    """
    rng = np.random.default_rng(study.RESAMPLING_SEED)
    z = float(stats.norm.ppf(0.995))
    table = oracle.set_index(["layout", "type"])
    shown = rows.loc[np.isfinite(rows["std_error"]) & np.isfinite(rows["oracle_std_error"])]
    by_cell = {str(c): g for c, g in shown.groupby("cell")}
    out = []
    for name in study.GATED_CELLS:
        cell = study.CELLS[name]
        anchor = point_arm(name)
        point = by_cell.get(study.cell_name(name, anchor)) if anchor else None
        for arm in cell.arm_names(study.POSITIVE):
            group = by_cell.get(study.cell_name(name, arm))
            if group is None or len(group) < 2:
                continue
            entry = table.loc[(study.layout_of(name), study.arm_type(arm))]
            se_factor = _se_factor(group)
            if point is not None:
                common = group.merge(point, on="replicate", suffixes=("", "_point"))
                gap = float((common["estimate"] - common["estimate_point"]).abs().max())
                if not gap <= 1e-8:
                    raise ValueError(f"{name}__{arm} does not share its cell's point: {gap}")
                var_factor = _var_factor(point)
                relative = _joint_relative(group, point, rng, resamples)
                variance_draws = len(point)
            else:
                var_factor = _var_factor(group)

                def joint(frame: pd.DataFrame) -> float:
                    return _se_factor(frame) / math.sqrt(_var_factor(frame))

                factor0 = se_factor / math.sqrt(var_factor)
                relative = _boot_sd(group, joint, rng, resamples) / factor0
                variance_draws = len(group)
            factor = se_factor / math.sqrt(var_factor)
            ratio = float(entry["ratio"])
            centre = ratio * factor
            centre_se = centre * math.hypot(relative, float(entry["ratio_se"]) / ratio)
            allowance = study.FIT_ALLOWANCES[study.arm_class(cell, arm)]
            factor_se = factor * relative
            outside = factor - z * factor_se > 1.0 + allowance or (
                factor + z * factor_se < 1.0 - allowance
            )
            out.append(
                {
                    "cell": name,
                    "arm": arm,
                    "type": study.arm_type(arm),
                    "draws": len(group),
                    "variance_draws": variance_draws,
                    "oracle_ratio": ratio,
                    "oracle_ratio_se": float(entry["ratio_se"]),
                    "se_factor": se_factor,
                    "var_factor": var_factor,
                    "fit_factor": factor,
                    "fit_factor_se": factor_se,
                    "allowance": allowance,
                    "outside_allowance": bool(outside),
                    "centre": centre,
                    "centre_se": centre_se,
                    "influence_sd": float(entry["influence_sd"]),
                    "identity_of": study.identical_to(cell, arm) or "",
                }
            )
    return pd.DataFrame(out)


def _nested(frame: pd.DataFrame, column: str) -> dict[str, dict[str, float]]:
    out: dict[str, dict[str, float]] = {}
    for _, row in frame.iterrows():
        out.setdefault(str(row["cell"]), {})[str(row["arm"])] = float(row[column])
    return out


Sizing = tuple[
    dict[str, int],
    dict[str, dict[str, float]],
    dict[str, dict[str, float]],
    dict[str, dict[str, float]],
    dict[str, float],
]


def sized_from(
    rows: pd.DataFrame, centre_table: pd.DataFrame, withheld_table: pd.DataFrame
) -> Sizing:
    """The sizing the pilot reads: R per cell, the centres, their SEs, influence SDs, kurtoses.

    An (R) arm the withheld rule withdraws leaves its cell's sizing, as it leaves its positives.
    A cell the pilot did not fit (a smoke's ``--cells``) keeps its planned centres and SEs.
    """
    withdrawn = set(withheld_table.loc[~withheld_table["declared_positive"].astype(bool), "cell"])
    kept = centre_table.loc[
        [
            f"{c}__{a}" not in withdrawn
            for c, a in zip(centre_table["cell"], centre_table["arm"], strict=True)
        ]
    ]
    measured = kurtosis(rows)
    kurt = {name: measured.get(name, 3.5) for name in study.GATED_CELLS}
    centre_map = _nested(kept, "centre")
    centre_ses = _nested(kept, "centre_se")
    spread = _nested(kept, "influence_sd")
    present = set(rows["cell"].str.split("__").str[0])
    planned_ses = study.planned_centre_ses()
    for name in study.GATED_CELLS:
        cell = study.CELLS[name]
        if name not in present:
            centre_map[name] = dict(study.PLANNED_CENTRES[name])
            centre_ses[name] = dict(planned_ses[name])
            continue
        for arm in study.sized_arms(cell):
            if arm in centre_map.get(name, {}):
                continue
            if f"{name}__{arm}" not in withdrawn:
                raise ValueError(f"the pilot has no centre for {name}__{arm}")
            # A withdrawn arm is not gated: it passes vacuously.
            centre_map.setdefault(name, {})[arm] = 1.0
            centre_ses.setdefault(name, {})[arm] = 0.0
    sized = study.size_cells(centre_map, kurt, spread, centre_ses)
    return sized, centre_map, centre_ses, spread, kurt


def statuses(
    sizing: Sizing, centre_table: pd.DataFrame, plan: pd.DataFrame
) -> dict[str, tuple[str, str]]:
    """Each gated cell's status and its reason (:data:`~study.PILOT_ROUTE`, design review 3).

    ``diagnose`` has a fit factor outside its allowance. ``extend`` has an arm whose centre SE
    exceeds :data:`~study.EXTENSION_SE_TOLERANCE` times its cell's planned SE, with a part below
    its extension cap; the trigger reads the SE alone, whether or not the cell is sized.
    ``sized`` meets the rule. ``power_fallback`` misses it with every fit factor inside its
    allowance: the cell runs at its count with its gate kept and its designed pass stated; its
    arms below :data:`~study.POWER_FALLBACK_FLOOR` are :func:`reporting_only` (design review 5).
    """
    sized, centre_map, centre_ses, spread, kurt = sizing
    unsized = set(study.unsized_cells(sized, centre_map, kurt, spread, centre_ses))
    below_cap = {
        str(row["cell"]) for _, row in plan.iterrows() if int(row["fitted"]) < int(row["cap"])
    }
    out: dict[str, tuple[str, str]] = {}
    for name in study.GATED_CELLS:
        mine = centre_table.loc[centre_table["cell"] == name]
        limit = study.EXTENSION_SE_TOLERANCE * study.PLANNED_CENTRE_SES[name]
        if bool(mine["outside_allowance"].astype(bool).any()):
            arms = ", ".join(mine.loc[mine["outside_allowance"].astype(bool), "arm"])
            out[name] = ("diagnose", f"fit factor outside its allowance: {arms}")
        elif max(centre_ses[name].values(), default=0.0) > limit and name in below_cap:
            out[name] = ("extend", f"a centre SE above {limit:.4f} with draws below the cap")
        elif name not in unsized:
            out[name] = ("sized", "")
        else:
            out[name] = ("power_fallback", "misses the sizing rule on power alone")
    return out


def reporting_only(sizing: Sizing, status: dict[str, tuple[str, str]]) -> dict[str, float]:
    """The reporting-only positives of the fallback cells, with their own designed pass."""
    sized, centre_map, centre_ses, spread, kurt = sizing
    fallback = [name for name, (state, _) in status.items() if state == "power_fallback"]
    return study.reporting_only_arms(fallback, sized, centre_map, kurt, spread, centre_ses)


def sizing(
    rows: pd.DataFrame,
    summary: pd.DataFrame,
    centre_table: pd.DataFrame,
    withheld_table: pd.DataFrame,
    plan: pd.DataFrame,
) -> pd.DataFrame:
    """Each cell's R, predictive pass and status, the family's false red, G1 and control power."""
    result = sized_from(rows, centre_table, withheld_table)
    sized, centre_map, centre_ses, spread, kurt = result
    status = statuses(result, centre_table, plan)
    reported = reporting_only(result, status)
    out: list[dict[str, Any]] = []
    for name in study.GATED_CELLS:
        cell = study.CELLS[name]
        value = study.cell_pass(
            cell, sized[name], centre_map[name], kurt[name], spread.get(name), centre_ses[name]
        )
        out.append(
            {
                "kind": "cell",
                "item": name,
                "replicates": sized[name],
                "value": value,
                "kurtosis": kurt[name],
                "status": status[name][0],
                "reason": status[name][1],
            }
        )
        for arm in study.sized_arms(cell):
            sd = study.arm_sd(
                cell, arm, sized[name], kurt[name], spread.get(name, {}).get(arm, math.nan)
            )
            out.append(
                {
                    "kind": "g0_predictive",
                    "item": study.cell_name(name, arm),
                    "replicates": sized[name],
                    "value": study.g0_pass_at(centre_map[name][arm], sd, centre_ses[name][arm]),
                }
            )
    out.append(
        {
            "kind": "family_false_red",
            "item": "family of ten",
            "replicates": sum(sized.values()),
            "value": study.family_false_red(
                sized,
                centre_map,
                kurt,
                spread,
                centre_ses,
                reporting_only=reported,
            ),
        }
    )
    for label, designed in reported.items():
        out.append(
            {
                "kind": "reporting_only",
                "item": label,
                "replicates": sized[label.split("__", 1)[0]],
                "value": designed,
            }
        )
    for index in range(1, study.SHARDS + 1):
        out.append(
            {
                "kind": "shard_work",
                "item": f"shard {index}/{study.SHARDS}",
                "replicates": sum(sized.get(name, 0) for name in study.shard_cells(index)),
                "value": study.shard_work(sized, index),
            }
        )
    family = summary.loc[summary["property"] == properties.FAMILY]
    for _, row in family.iterrows():
        label = str(row["cell"])
        name = label.split("__", 1)[0]
        draws = int(row["replicates"])
        r = sized.get(name, study.CELLS[name].replicates)
        if row["role"] == study.POSITIVE and name in sized:
            out.append(
                {
                    "kind": "g1",
                    "item": label,
                    "replicates": r,
                    "value": study.g1_pass(r, float(row["coverage"])),
                }
            )
        elif row["role"] == study.CONTROL and properties.arm_of(label) in study.CONTROLS:
            out.append(
                {
                    "kind": "control_power",
                    "item": label,
                    "replicates": r,
                    "value": _control_power(row, draws, r),
                }
            )
    return pd.DataFrame(out)


def timing(rows: pd.DataFrame, sized: dict[str, int] | None = None) -> pd.DataFrame:
    """Mean CPU seconds per key by cell and part, and the declared run's CPU-hours at ``sized``.

    The total is the declared run's property phase at the sized counts (each other cell at its
    declared count), without the pilot or the margin (review N3).
    """
    sized = {} if sized is None else sized
    keyed = rows.loc[rows["cpu_seconds"] > 0]
    out = []
    total = 0.0
    for (cell, part), group in keyed.groupby([keyed["cell"].str.split("__").str[0], "part"]):
        seconds = float(group["cpu_seconds"].mean())
        spec = study.CELLS[str(cell)]
        replicates = sized.get(str(cell), spec.replicates)
        hours = seconds * replicates / 3600.0
        total += hours
        out.append(
            {
                "cell": cell,
                "part": part,
                "keys": len(group),
                "mean_seconds": seconds,
                "replicates": replicates,
                "run_cpu_hours": hours,
            }
        )
    out.append(
        {
            "cell": "all",
            "part": "property phase",
            "keys": len(keyed),
            "mean_seconds": math.nan,
            "replicates": math.nan,
            "run_cpu_hours": total,
        }
    )
    return pd.DataFrame(out)


#: Where a pilot keeps its finished keys and oracle chunks inside its ``--output``, so a pilot
#: stopped by a restart resumes when run again with the same arguments into the same
#: ``--output``. Neither is a pilot file; the commit that reads the pilot copies only
#: :data:`PILOT_FILES`.
CHECKPOINTS: Final[str] = "checkpoints"
ORACLE_CHUNKS: Final[str] = "oracle-chunks"
#: The arguments and commit a pilot's ``--output`` was started with.
RUN_FILE: Final[str] = "pilot-run.json"


def _commit() -> str | None:
    try:
        found = subprocess.run(
            ["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=True
        )
    except (OSError, subprocess.CalledProcessError):
        return None
    return found.stdout.strip()


def resume_guard(output: Path, arguments: dict[str, Any]) -> None:
    """Pin ``output`` to its first run's arguments and commit; refuse a rerun that differs.

    A checkpoint is keyed by cell and replicate, not by stream or plan, so a resume into an
    ``--output`` started with other arguments, or at another commit, would mix two pilots.
    """
    pinned = {**arguments, "commit": _commit()}
    path = output / RUN_FILE
    if path.exists():
        started = json.loads(path.read_text(encoding="utf-8"))
        if started != pinned:
            raise SystemExit(
                f"refused: {output} was started with {started}, not {pinned}; resume with the "
                "same arguments at the same commit, or use a new --output"
            )
        return
    path.write_text(json.dumps(pinned, sort_keys=True) + "\n", encoding="utf-8")


def _fit(plan: Plan, n_jobs: int, stream: str, output: Path) -> pd.DataFrame:
    with (
        replication.checkpoints(output / CHECKPOINTS),
        replication.recording(
            study.IMPLEMENTATION, witness=properties.PROPERTY_WITNESS
        ) as recorded,
    ):
        rows = properties.generate_property_rows(
            n_jobs=n_jobs, stream=stream, timed=True, plan=plan
        )
    records = property_failures.frame(recorded)
    if records is not None:
        records.to_csv(output / "pilot-failures.csv", index=False)
    return property_failures.stamp(rows, records)


def analyse(
    output: Path, rows: pd.DataFrame, moments: pd.DataFrame, base: int
) -> dict[str, pd.DataFrame]:
    """Every pilot file from its rows and oracle moments, written into ``output``."""
    oracle = study.summary_from_moments(moments)
    summary = properties.summarize_properties(rows)
    withheld_table = withheld(rows)
    centre_table = centres(rows, oracle)
    plan = plan_table(rows, base)
    sizing_table = sizing(rows, summary, centre_table, withheld_table, plan)
    cells_sized = sizing_table.loc[sizing_table["kind"] == "cell"]
    sized = dict(zip(cells_sized["item"], cells_sized["replicates"].astype(int), strict=True))
    tables = {
        "pilot-rows.csv.gz": rows,
        "pilot-summary.csv": summary,
        "pilot-levers.csv": levers(summary),
        "pilot-withheld.csv": withheld_table,
        "pilot-oracle-moments.csv": moments,
        "pilot-oracle.csv": oracle,
        "pilot-centres.csv": centre_table,
        "pilot-plan.csv": plan,
        "pilot-sizing.csv": sizing_table,
        "pilot-timing.csv": timing(rows, sized),
    }
    for name, frame in tables.items():
        frame.to_csv(output / name, index=False)
    return tables


def run_pilot(
    output: Path,
    *,
    draws: int = study.PILOT_DRAWS,
    n_jobs: int = 1,
    cells: Sequence[str] | None = None,
    stream: str = "pilot",
    oracle_draws: int = study.ORACLE_DRAWS,
) -> dict[str, pd.DataFrame]:
    """Fit the pilot plan, run the oracle Monte Carlo, and write the pilot's files.

    Run again with the same arguments into the same ``output``, it reuses every finished key
    and oracle chunk (:func:`resume_guard`).
    """
    output.mkdir(parents=True, exist_ok=True)
    resume_guard(
        output,
        {
            "mode": "pilot",
            "draws": draws,
            "cells": None if cells is None else list(cells),
            "stream": stream,
            "oracle_draws": oracle_draws,
        },
    )
    rows = with_oracle(_fit(pilot_plan(draws, cells), n_jobs, stream, output), stream)
    moments = oracle_monte_carlo(
        oracle_draws, n_jobs, f"{stream}-oracle", keep=output / ORACLE_CHUNKS
    )
    return analyse(output, rows, moments, draws)


def extend_pilot(
    source: Path,
    output: Path,
    cells: Sequence[str],
    *,
    factor: int = 2,
    n_jobs: int = 1,
    stream: str = "pilot",
) -> dict[str, pd.DataFrame]:
    """Extend ``cells`` of the pilot in ``source`` by :func:`extension_plan` into ``output``.

    The extension continues each part's draw indices on the same stream and keeps the source's
    oracle moments; the merged rows are analysed as one pilot.
    """
    output.mkdir(parents=True, exist_ok=True)
    resume_guard(
        output,
        {
            "mode": "extend",
            "source": str(source.resolve()),
            "cells": list(cells),
            "factor": factor,
            "stream": stream,
        },
    )
    rows = pd.read_csv(source / "pilot-rows.csv.gz")
    moments = pd.read_csv(source / "pilot-oracle-moments.csv")
    base = int(pd.read_csv(source / "pilot-plan.csv")["base"].iloc[0])
    plan = extension_plan(rows, cells, factor, base)
    if not plan:
        raise SystemExit("refused: every part of these cells is at its extension cap")
    added = with_oracle(_fit(plan, n_jobs, stream, output), stream)
    for (name, part), (_, stop) in plan.items():
        arms = [study.cell_name(name, arm) for arm, _ in study.part_arms(study.CELLS[name], part)]
        rows.loc[rows["cell"].isin(arms), "requested_replicates"] = stop
    merged = pd.concat([rows, added], ignore_index=True).sort_values(
        ["property", "cell", "replicate"], ignore_index=True
    )
    return analyse(output, merged, moments, base)


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--draws", type=int, default=study.PILOT_DRAWS)
    parser.add_argument("--jobs", type=int, default=available_cores())
    parser.add_argument("--cells", type=lambda text: tuple(text.split(",")), default=None)
    parser.add_argument("--stream", default="pilot")
    parser.add_argument("--oracle-draws", type=int, default=study.ORACLE_DRAWS)
    parser.add_argument("--extend", type=Path, default=None)
    parser.add_argument("--factor", type=int, default=2)
    arguments = parser.parse_args(argv)
    if arguments.stream == "property":
        raise SystemExit("refused: the pilot never reads the declared run's property stream")
    if arguments.extend is not None:
        if not arguments.cells:
            raise SystemExit("refused: --extend names the cells it extends with --cells")
        tables = extend_pilot(
            arguments.extend,
            arguments.output,
            arguments.cells,
            factor=arguments.factor,
            n_jobs=arguments.jobs,
            stream=arguments.stream,
        )
    else:
        tables = run_pilot(
            arguments.output,
            draws=arguments.draws,
            n_jobs=arguments.jobs,
            cells=arguments.cells,
            stream=arguments.stream,
            oracle_draws=arguments.oracle_draws,
        )
    sized = tables["pilot-sizing.csv"]
    per_cell = sized.loc[sized["kind"] == "cell"]
    false_red = float(sized.loc[sized["kind"] == "family_false_red", "value"].iloc[0])
    hours = float(tables["pilot-timing.csv"]["run_cpu_hours"].iloc[-1])
    levers_met = bool(tables["pilot-levers.csv"]["met"].all())
    counts = ", ".join(
        f"{c} {int(r)} {s}"
        for c, r, s in zip(
            per_cell["item"], per_cell["replicates"], per_cell["status"], strict=True
        )
    )
    print(
        f"pilot written to {arguments.output}: {counts}; family false red {false_red:.3f}; "
        f"levers met {levers_met}; property phase {hours:.1f} CPU-h at the sized counts"
    )


if __name__ == "__main__":
    np.seterr(all="ignore")
    main()
