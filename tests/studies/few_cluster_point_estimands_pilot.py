r"""The pilot reading of S-l1 ``few-cluster-point-estimands`` (X54 (l), plan 5.0 and test 13).

The pilot (400 draws per cell at every ladder count, ``--stream pilot``) writes one directory per
draw key (plan 5.7). :func:`compact` reduces it to the committed pilot tables, and
:func:`sizing` reads them into the declared design, which test 13
(``tests/unit/test_few_cluster_point_estimands_design.py``) recomputes:

- each key's **predicted floor** (:func:`tests.studies.few_cluster_floor.predicted_floor`, with
  the learned-rule witness and the failure bound folded in) and its cells at or above it, each
  key's **boundary pass probability** at the study R and the worst-case expected chance raises;
- the **clause-1 laws** of each key: a law gates clause 1 when every pilot cell of the key on it
  reads a paired IID-to-cluster ratio of at most :data:`~tests.studies.few_cluster_floor.ADEQUATE_RATIO`
  at every ladder count;
- the **follow-share bounds** :math:`f_{min}` of the regime and learned-rule keys
  (:func:`tests.studies.few_cluster_floor.follow_share_bound`) and their noise readings, and the
  **shift bounds** :math:`b_{shift}` (plan 1.2);
- the **learned-rule witness** per pilot cell;
- the **primary** pick and the **budget** projection.

The data-only readings (the neutral rule's and the doubled-index witness's follow shares, the
shift ratio) read the pilot's own draws, regenerated from their seeds, with no fit.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from pathlib import Path
from typing import Any, Final

import numpy as np
import pandas as pd
from scipy import stats
from scipy.special import expit

from cleverly.utils.quantiles import beta_quantile
from tests.studies import few_cluster_floor as floor
from tests.studies import few_cluster_point_estimands as study
from tests.studies import few_cluster_point_laws as laws
from tests.studies.evidence.seeds import stream_seed

#: The committed pilot tables (in ``STUDY.artifacts``).
CELLS: Final[str] = "pilot-cells.csv.gz"
TIMING: Final[str] = "pilot-timing.csv"
FOLLOW: Final[str] = "pilot-follow.csv"
WITNESS: Final[str] = "pilot-witness.csv"
DATA: Final[str] = "pilot-data-readings.csv.gz"
SIZING: Final[str] = "pilot-sizing.csv"
CLAUSE_ONE: Final[str] = "pilot-clause-one.csv"
STEPS: Final[str] = "pilot-steps.csv"
MUTATION: Final[str] = "pilot-witness-mutation.csv"
#: The cells at or above their key's predicted floor whose predictive chance of a G1 red or a
#: failure-bound red at the study R exceeds :data:`RISKY_CHANCE` (design review M3, reported).
RISKY: Final[str] = "pilot-risky-cells.csv"
RISKY_CHANCE: Final[float] = 0.05
RISKY_COLUMNS: Final[tuple[str, ...]] = (
    "estimate_cell",
    "family",
    "kind",
    "clusters",
    "draws",
    "hits",
    "lost",
    "g1_red",
    "bound_red",
)

#: The keys of the three part (l) studies (plan 5.0): the per-key target bounds the expected
#: chance raises over all of them by :data:`~tests.studies.few_cluster_floor.CHANCE_RAISES`.
PART_L_KEYS: Final[int] = 740
#: The study's declared property CPU-hours (plan 5.1, rev 6.1) and the tolerance of the
#: pilot's projection against it.
DECLARED_PROPERTY_CPU_HOURS: Final[float] = 935.0
BUDGET_TOLERANCE: Final[float] = 1.25

#: The learned-rule witness (test 13): the treated share inside :data:`WITNESS_INSIDE` on at
#: least :data:`WITNESS_INSIDE_SHARE` of a cell's draws, its median inside
#: :data:`WITNESS_MEDIAN`, and a constant rule on at most :data:`WITNESS_CONSTANT_SHARE`.
WITNESS_INSIDE: Final[tuple[float, float]] = (0.05, 0.95)
WITNESS_INSIDE_SHARE: Final[float] = 0.90
WITNESS_MEDIAN: Final[tuple[float, float]] = (0.25, 0.75)
WITNESS_CONSTANT_SHARE: Final[float] = 0.05
#: The learned-rule kinds the witness gates.
WITNESS_KINDS: Final[frozenset[str]] = frozenset(
    {"learned_rule_mean", "learned_rule_contrast_static", "learned_rule_contrast_natural"}
)

#: The regime fit's measured regimens whose own draws must clear :math:`f_{min}` (gated), the
#: one whose noise at the bound is reported, and the gated share (test 13).
FAVOURABLE: Final[tuple[str, ...]] = (
    *(f"w1 > {t:.4f}" for t in laws.RULE_THRESHOLDS),
    *(f"q {b:g}" for b in laws.STOCHASTIC_INTERCEPTS),
    "w1 < 0",
)
ADVERSE: Final[str] = "index < 0"
FOLLOW_NOISE_BOUND: Final[float] = 0.01
#: The regime keys' kinds and the shift keys' kinds.
REGIME_KINDS: Final[tuple[str, ...]] = ("regime_mean", "regime_contrast")
SHIFT_KINDS: Final[tuple[str, ...]] = ("shift_mean", "shift_contrast")
#: The shift bound's quantile of the realized ratio (plan 1.2).
SHIFT_QUANTILE: Final[float] = 0.95
#: The seed name of the data-only readings' extra draws (the coin and the doubled-index
#: treatment), a stream of their own.
DATA_FAMILY: Final[str] = "pilot-data-readings"
#: The pilot paired ratio above which a cell's SEs are flagged heavy-tailed (reported).
HEAVY_RATIO: Final[float] = 2.0


def _predictive(cells: pd.DataFrame, replicates: int) -> pd.DataFrame:
    """Per pilot cell, the predictive chances at ``replicates`` draws (design review M2, M3),
    each pilot proportion's Jeffreys posterior integrated out: ``g1_red`` that G1 fails, and
    ``bound_red`` that the lost draws exceed the failure bound; with ``coverage_median``, the
    posterior median all-draw coverage."""
    from tests.studies import few_cluster_point_estimands_properties as properties

    threshold = floor.g1_threshold(replicates)
    allowed = math.floor(properties.FAILURE_BOUND * replicates)
    hits, draws, lost = (cells[c].to_numpy(dtype=float) for c in ("hits", "draws", "lost"))
    g1_pass = stats.betabinom.sf(threshold - 1, replicates, hits + 0.5, draws - hits + 0.5)
    bound = stats.betabinom.sf(allowed, replicates, lost + 0.5, draws - lost + 0.5)
    return pd.DataFrame(
        {
            "g1_red": 1.0 - g1_pass,
            "bound_red": bound,
            "coverage_median": stats.beta.median(hits + 0.5, draws - hits + 0.5),
        },
        index=cells.index,
    )


def distinct(cells: pd.DataFrame) -> pd.DataFrame:
    """The cells of one key counted once where configurations read identically (the natural
    course of a known and an estimated mechanism, design review m4): one row per law, count,
    estimand and reading."""
    frame = cells.assign(estimand=estimand_of(cells["estimate_cell"]))
    return frame.drop_duplicates(
        ["law", "clusters", "estimand", "hits", "lost", "se_ratio", "paired_ratio"]
    )


# ----------------------------------------------------------------------------- the keys


def package_family(family: str) -> str:
    """The package's floor family of a study family."""
    return study.PACKAGE_FAMILIES[family]


def shipped_floor(family: str, kind: str) -> int | None:
    """The shipped floor of a transfer key (plan 5.4) when S-l1 was declared: the family's
    contrast floor for the ATE, the part (k) entry for ``arm_mean``; ``None`` for a new key."""
    package = package_family(family)
    if kind == "ate":
        return floor.POINT_CONTRAST_FLOORS_BEFORE_L[package]
    if kind == "arm_mean":
        return floor.POINT_ARM_MEAN_FLOORS_BEFORE_L[package]
    return None


def contrast_floor(family: str, kind: str) -> int:
    """The lowest count a key's floor can take: the family's contrast floor, or the shipped
    entry of a transfer key when higher."""
    shipped = shipped_floor(family, kind)
    base = floor.POINT_CONTRAST_FLOORS_BEFORE_L[package_family(family)]
    return base if shipped is None else max(base, shipped)


def parse(cells: pd.Series) -> pd.DataFrame:
    """``fit``, ``option``, ``estimand``, ``law`` and ``clusters`` of estimate-cell names."""
    parts = cells.str.split("__")
    head = parts.str[0].str.split("-", n=2)
    return pd.DataFrame(
        {
            "fit": head.str[0],
            "option": head.str[1],
            "estimand": head.str[2],
            "law": parts.str[1],
            "clusters": parts.str[2].str.removeprefix("j").astype(int),
        },
        index=cells.index,
    )


def regimen(estimand: pd.Series) -> pd.Series:
    """The measured regimen of a regime or learned-rule estimand: its bracket's first side."""
    inside = estimand.str.extract(r"\[(.*)\]", expand=False).fillna("")
    return inside.str.split(" vs ").str[0]


# --------------------------------------------------------------------------- compaction


def _read(directory: Path, name: str) -> pd.DataFrame:
    frames = [pd.read_csv(path) for path in sorted(directory.glob(f"*/{name}"))]
    return pd.concat(frames, ignore_index=True)


def cell_table(properties: pd.DataFrame) -> pd.DataFrame:
    """One row per estimate cell: its key, the positive's all-draw hits, draws, lost draws and
    SE ratio, and the control's paired ratio."""
    arm = properties["cell"].str.rsplit("__", n=1).str[1]
    stem = properties["cell"].str.rsplit("__", n=1).str[0]
    positive = properties.loc[arm == floor.REFERENCE_ARM].assign(estimate_cell=stem)
    control = properties.loc[properties["role"] == floor.CONTROL].assign(estimate_cell=stem)
    out = positive[["estimate_cell"]].copy()
    out["draws"] = positive["requested_draws"].astype(int).to_numpy()
    out["hits"] = np.rint(positive["all_draw_coverage"] * positive["requested_draws"]).astype(int)
    out["lost"] = positive["failed_replicates"].fillna(0).astype(int).to_numpy()
    out["shown"] = positive["shown_draws"].fillna(0).astype(int).to_numpy()
    out["se_ratio"] = positive["shown_se_ratio"].to_numpy()
    out["standardized_bias"] = positive["standardized_bias"].to_numpy()
    paired = control.set_index("estimate_cell")["paired_se_ratio"]
    out["paired_ratio"] = out["estimate_cell"].map(paired)
    keys = parse(out["estimate_cell"])
    declared = study.declared_cells().set_index(["fit", "option", "law", "clusters", "estimand"])
    index = pd.MultiIndex.from_frame(keys[["fit", "option", "law", "clusters", "estimand"]])
    out["kind"] = declared["kind"].reindex(index).to_numpy()
    out["family"] = keys["fit"].map(study.family_of).to_numpy()
    out = pd.concat([out, keys.drop(columns=["estimand"])], axis=1)
    columns = [
        "estimate_cell",
        "family",
        "kind",
        "fit",
        "option",
        "law",
        "clusters",
        "draws",
        "hits",
        "lost",
        "shown",
        "se_ratio",
        "standardized_bias",
        "paired_ratio",
    ]
    return out[columns].sort_values("estimate_cell", ignore_index=True)


def draw_table(directory: Path) -> pd.DataFrame:
    """The regime and learned-rule per-draw pilot rows, keyed."""
    frames = [pd.read_parquet(path) for path in sorted(directory.glob("*/pilot-draws.parquet"))]
    rows = pd.concat(frames, ignore_index=True)
    for column in ("follow_share", "treated_share"):
        if column in rows:
            rows[column] = pd.to_numeric(rows[column], errors="coerce")
    keys = parse(rows["estimate_cell"])
    rows = pd.concat([rows, keys], axis=1)
    rows["family"] = rows["fit"].map(study.family_of)
    rows["regimen"] = regimen(rows["estimand"])
    return rows


def follow_table(draws: pd.DataFrame) -> tuple[pd.DataFrame, dict[tuple[str, str], float]]:
    """``pilot-follow.csv`` and the declared :math:`f_{min}` of every regime and learned-rule
    key.

    The bound of ``(family, regime_*)`` reads the non-static regimens of that kind's cells;
    the learned-rule kinds share one bound, read from ``learned_rule_mean`` (the follow share
    is the realized rule's, the same in every learned-rule estimate of a fit). Per key, per
    measured regimen (the fit configuration for a learned rule) and count, the table holds
    the 5th percentile per law, and the share of the regimen's own draws, pooled over its
    laws, below the key's bound.
    """
    bounds: dict[tuple[str, str], float] = {}
    out: list[pd.DataFrame] = []
    sources = {kind: kind for kind in REGIME_KINDS} | dict.fromkeys(
        WITNESS_KINDS, "learned_rule_mean"
    )
    pairs = [(family, item) for family in study.LADDERS for item in sources.items()]
    for family, (kind, source) in pairs:
        rows = draws.loc[
            (draws["family"] == family) & (draws["kind"] == source) & draws["follow_share"].notna()
        ]
        if rows.empty:
            continue
        rows = rows.assign(
            regimen=rows["fit"] if source == "learned_rule_mean" else rows["regimen"]
        )
        ladder = study.LADDERS[family]
        bound = floor.follow_share_bound(rows, ladder=ladder)
        bounds[(family, kind)] = bound
        quantiles = (
            rows.groupby(["regimen", "clusters", "law"])["follow_share"]
            .quantile(floor.FOLLOW_SHARE_QUANTILE)
            .rename("q05")
            .reset_index()
        )
        below = (
            rows.assign(below=rows["follow_share"] < bound)
            .groupby(["regimen", "clusters"])["below"]
            .mean()
            .rename("share_below")
            .reset_index()
        )
        table = quantiles.merge(below, on=["regimen", "clusters"])
        out.append(table.assign(family=family, kind=kind, bound=bound))
    columns = ["family", "kind", "regimen", "clusters", "law", "q05", "share_below", "bound"]
    table = pd.concat(out, ignore_index=True)[columns]
    return table.sort_values(columns[:5], ignore_index=True), bounds


def witness_table(
    draws: pd.DataFrame, by: tuple[str, ...] = ("family", "fit", "law", "clusters")
) -> pd.DataFrame:
    """``pilot-witness.csv``: the learned-rule witness per pilot cell (each configuration, rule
    law and count, grouped ``by``) on the ``learned_rule_mean`` estimate's draws."""
    rows = draws.loc[draws["kind"] == "learned_rule_mean"]
    share = rows["treated_share"]
    low, high = WITNESS_INSIDE
    rows = rows.assign(
        inside=(share > low) & (share < high),
        constant=(share <= 0.0) | (share >= 1.0),
    )
    table = (
        rows.groupby(list(by))
        .agg(
            draws=("treated_share", "size"),
            inside_share=("inside", "mean"),
            median=("treated_share", "median"),
            constant_share=("constant", "mean"),
            zero_se_share=("zero_se", "mean"),
        )
        .reset_index()
    )
    median_low, median_high = WITNESS_MEDIAN
    table["passed"] = (
        (table["inside_share"] >= WITNESS_INSIDE_SHARE)
        & table["median"].between(median_low, median_high)
        & (table["constant_share"] <= WITNESS_CONSTANT_SHARE)
    )
    return table


def _data_draw(name: str, clusters: int, replicate: int) -> dict[str, float]:
    """The data-only readings of one pilot draw: the neutral rule's follow share (a fair coin
    per row), the doubled-index witness's (the rule :math:`1\\{\\text{index} < 0\\}` under a
    treatment redrawn at twice the law's propensity index) and, on a dose law, the shift ratio
    :math:`0.5 / \\mathrm{sd}(A)`."""
    spec = study.law(name)
    option = "shift" if spec.treatment == "dose" else "regime"
    frame = laws.draw(name, clusters, study.draw_seed(name, option, clusters, replicate, "pilot"))
    if spec.treatment == "dose":
        sd = float(np.std(frame["A"].to_numpy(dtype=float), ddof=1))
        return {"shift_ratio": abs(study.SHIFTS[1]) / sd}
    rng = np.random.default_rng(
        stream_seed(study.STUDY, DATA_FAMILY, f"{name}__j{clusters}__{replicate}")
    )
    a = frame["A"].to_numpy(dtype=float)
    coin = rng.random(len(frame)) < 0.5
    out = {"neutral": float(np.mean(coin == (a == 1.0)))}
    if spec.treatment == "binary":
        covariates = frame[["W1", "W2", "V"]].to_numpy(dtype=float)
        index = covariates @ spec.propensity
        doubled = rng.random(len(frame)) < expit(2.0 * index)
        out["witness"] = float(np.mean(doubled == (index < 0.0)))
    return out


def data_table(replicates: int = study.PILOT_REPLICATES) -> pd.DataFrame:
    """``pilot-data-readings.csv``: the data-only readings of every pilot draw of the regime,
    learned-rule and dose laws, at every count of the widest ladder."""
    counts = sorted({count for ladder in study.LADDERS.values() for count in ladder})
    rows = []
    for name in (*study.BINARY_LAWS, *study.RULE_LAWS, *study.DOSE_LAWS):
        for clusters in counts:
            for replicate in range(replicates):
                for reading, value in _data_draw(name, clusters, replicate).items():
                    rows.append(
                        {
                            "law": name,
                            "clusters": clusters,
                            "replicate": replicate,
                            "reading": reading,
                            "value": value,
                        }
                    )
    return pd.DataFrame(rows)


def step_table(directory: Path) -> pd.DataFrame:
    """``pilot-steps.csv``: the clause-1 step pilot's cells (``diag/l-steps``), keyed, with each
    step law's base law and step."""
    frames = [pd.read_csv(path) for path in sorted(directory.glob("*/step-cells.csv"))]
    table = pd.concat(frames, ignore_index=True)
    keys = parse(table["estimate_cell"])
    table = pd.concat([table, keys.drop(columns=["estimand"])], axis=1)
    table["family"] = table["fit"].map(study.family_of)
    table["base"] = table["law"].map(laws.STEP_LAWS)
    table["step"] = table["law"].str[-1].astype(int)
    return table.sort_values("estimate_cell", ignore_index=True)


#: The keys that take plan 5.0's terminal clause-1 rule without a step pilot, because the
#: cluster latent cancels in the estimate (design review point 2): a natural-course mixture or
#: contrast on laws whose arm latents have opposite signs, which a latent step keeps.
STRUCTURAL_KINDS: Final[frozenset[str]] = frozenset(
    {"learned_rule_contrast_natural", "stratum_ey_obs"}
)
TERMINAL: Final[str] = "terminal"


def step_dispositions(
    steps: pd.DataFrame, missing: Mapping[tuple[str, str], tuple[str, ...]]
) -> dict[tuple[str, str], str]:
    """Per key, how plan 5.0's clause-1 rule ends (design review M1): ``""`` when the key
    licenses an estimate on every size type it has; ``"step N"`` when the first step whose
    pilot licenses an estimate of the key on each missing size type is N (its step laws then
    join the study for that key only); :data:`TERMINAL` otherwise (structural kinds, and keys
    no step licenses: clause 1 reported only on the missing size types)."""
    out: dict[tuple[str, str], str] = {}
    tables = {
        int(step): size_types_missing(clause_one_table(steps.loc[steps["step"] == step]))
        for step in sorted(steps["step"].unique())
    }
    licensed = {
        int(step): clause_one_table(steps.loc[steps["step"] == step])
        for step in sorted(steps["step"].unique())
    }
    unstepped = []
    for key, types in missing.items():
        if not types:
            out[key] = ""
            continue
        out[key] = TERMINAL
        if key[1] in STRUCTURAL_KINDS:
            continue
        piloted: set[str] = set()
        for step, table in licensed.items():
            rows = table.loc[(table["family"] == key[0]) & (table["kind"] == key[1])]
            if rows.empty or key not in tables[step]:
                continue
            piloted |= set(rows["size"])
            have = set(rows.loc[rows["licensed"], "size"])
            if set(types) <= have:
                out[key] = f"step {step}"
                break
        else:
            if not set(types) <= piloted:
                unstepped.append(f"{key} on {sorted(set(types) - piloted)}")
    if unstepped:
        # A key reaches the terminal rule only after its declared steps ran (re-review 2).
        raise ValueError(f"no step pilot for {len(unstepped)} missing size types: {unstepped}")
    return out


def timing_table(directory: Path, steps: Path) -> pd.DataFrame:
    """``pilot-timing.csv``: each property key's pilot CPU seconds. A clause-1 step key that
    joins the study (``CLAUSE_ONE_STEP_CELLS``) takes its step-pilot timing, which fitted every
    configuration of the key where the property run fits only the declared ones: an upper
    bound on its cost."""
    keys = set(study.keys())
    step = _read(steps, "key.csv")
    step = step.loc[
        [
            (str(r.law), str(r.option), int(r.clusters)) in keys
            and r.law in laws.CLAUSE_ONE_STEP_LAWS
            for r in step.itertuples()
        ]
    ]
    return pd.concat([_read(directory, "key.csv"), step], ignore_index=True).sort_values(
        ["law", "option", "clusters"], ignore_index=True
    )


def joining_step_cells(
    steps: pd.DataFrame,
    dispositions: Mapping[tuple[str, str], str],
    missing: Mapping[tuple[str, str], tuple[str, ...]],
) -> dict[tuple[str, str], tuple[tuple[str, str], ...]]:
    """The step-law cells that join the study (``study.CLAUSE_ONE_STEP_CELLS``): per key whose
    disposition is ``"step N"``, the step-N ``(law, estimate)`` pairs that license clause 1 on
    a size type the key misses."""
    out: dict[tuple[str, str], tuple[tuple[str, str], ...]] = {}
    for key, disposition in sorted(dispositions.items()):
        if not disposition.startswith("step "):
            continue
        step = int(disposition.split()[1])
        table = clause_one_table(steps.loc[steps["step"] == step])
        chosen = table.loc[
            (table["family"] == key[0])
            & (table["kind"] == key[1])
            & table["licensed"]
            & table["size"].isin(missing[key])
        ]
        out[key] = tuple(sorted(zip(chosen["law"], chosen["estimand"], strict=True)))
    return out


def clause_one_licensing(
    clause_one: pd.DataFrame,
) -> dict[tuple[str, str], tuple[tuple[str, str], ...]]:
    """The ``(law, estimate)`` pairs on which each key's control gates clause 1 at
    registration (design review M4): the committed pilot's licensing
    (:func:`clause_one_laws` of ``pilot-clause-one.csv``) and the joining step cells."""
    out = dict(clause_one_laws(clause_one))
    for key, pairs in study.CLAUSE_ONE_STEP_CELLS.items():
        out[key] = tuple(sorted({*out.get(key, ()), *pairs}))
    return out


def compact(directory: Path, steps: Path, mutation: Path) -> dict[str, pd.DataFrame]:
    """The committed pilot tables off a pilot directory (plan 5.7's ``diag/l-pilot2``), the
    clause-1 step pilot (``diag/l-steps``) and the witness mutation (``diag/l-witness-mutation``)."""
    missing = [
        study.key_label(key)
        for key in study.keys()  # noqa: SIM118 (a function, not a dict)
        if key[0] not in laws.CLAUSE_ONE_STEP_LAWS
        and not (directory / study.key_label(key) / "done").exists()
    ]
    if missing:
        raise ValueError(f"{len(missing)} pilot keys are not done, e.g. {missing[:3]}")
    draws = draw_table(directory)
    follow, _ = follow_table(draws)
    cells = cell_table(_read(directory, "properties.csv"))
    return {
        CELLS: cells,
        CLAUSE_ONE: clause_one_table(cells),
        STEPS: step_table(steps),
        MUTATION: pd.read_csv(mutation / "witness-mutation.csv"),
        TIMING: timing_table(directory, steps),
        FOLLOW: follow,
        WITNESS: witness_table(draws),
        DATA: data_table(),
    }


# -------------------------------------------------------------------------------- sizing


def _jeffreys_median(successes: int, trials: int) -> float:
    return float(stats.beta.median(successes + 0.5, trials - successes + 0.5))


def predicted_red(row: Any) -> str:
    """Why a pilot cell is a predicted red, or ``""``: G1 (its Jeffreys 99% upper end is below
    :data:`~tests.studies.few_cluster_floor.G1_FLOOR`) or the failure bound (its posterior
    median lost share exceeds the study's bound, so the run more likely than not reads it red
    in every role)."""
    from tests.studies import few_cluster_point_estimands_properties as properties

    upper = float(
        beta_quantile(1.0 - (1.0 - floor.LEVEL) / 2, row.hits + 0.5, row.draws - row.hits + 0.5)
    )
    if upper < floor.G1_FLOOR:
        return "coverage"
    if _jeffreys_median(int(row.lost), int(row.draws)) > properties.FAILURE_BOUND:
        return "failure bound"
    return ""


def witness_floors(witness: pd.DataFrame) -> dict[str, int]:
    """Per family, the smallest ladder count from which every learned-rule pilot cell passes
    the witness (:data:`~cleverly._inference_status.FEW_CLUSTER_THRESHOLD` when the top count
    fails)."""
    out = {}
    for family, rows in witness.groupby("family"):
        floor_ = floor.FEW_CLUSTER_THRESHOLD
        for count in sorted(study.LADDERS[str(family)], reverse=True):
            if not rows.loc[rows["clusters"] == count, "passed"].all():
                break
            floor_ = count
        out[str(family)] = floor_
    return out


def estimand_of(cells: pd.Series) -> pd.Series:
    """The estimand of estimate-cell names."""
    return cells.str.split("__").str[0].str.split("-", n=2).str[2]


def clause_one_table(cells: pd.DataFrame) -> pd.DataFrame:
    """``pilot-clause-one.csv``: per key, law and estimate, the largest pilot paired ratio over
    the configurations and ladder counts, and whether it licenses clause 1 there.

    Plan 5.0 licenses a law for a kind when the kind's paired ratio is at most
    :data:`~tests.studies.few_cluster_floor.ADEQUATE_RATIO` at every pilot count. A kind with
    several estimates per law (a working model's coefficients, the regime fit's ten regimes)
    is read per estimate: the estimate's clause 1 gates on the laws where its own ratio is at
    most the bound. On a law where every estimate's ratio is, this gates the same cells as the
    per-law reading; where only some are, it gates those, where the per-law maximum would gate
    none. It never gates an estimate whose IID SE is close to its cluster SE, where clause 1
    cannot show its target failure.
    """
    frame = cells.assign(estimand=estimand_of(cells["estimate_cell"]))
    worst = (
        frame.groupby(["family", "kind", "law", "estimand"])["paired_ratio"]
        .max()
        .rename("worst_ratio")
        .reset_index()
    )
    worst["licensed"] = worst["worst_ratio"] <= floor.ADEQUATE_RATIO
    # A ratio far above 1 is a heavy-tailed SE (a few draws dominate a mean SE), reported
    # (design review m5); it never licenses.
    worst["heavy_tailed"] = worst["worst_ratio"] > HEAVY_RATIO
    worst["size"] = worst["law"].map(lambda name: "equal" if study.law(name).equal else "unequal")
    return worst


def clause_one_laws(table: pd.DataFrame) -> dict[tuple[str, str], tuple[tuple[str, str], ...]]:
    """The ``(law, estimand)`` pairs that gate clause 1 for each key, as
    :func:`tests.studies.few_cluster_floor.kind_floor` reads them."""
    out: dict[tuple[str, str], tuple[tuple[str, str], ...]] = {}
    for (family, kind), group in table.groupby(["family", "kind"], sort=True):
        chosen = group.loc[group["licensed"]]
        out[(str(family), str(kind))] = tuple(
            sorted(zip(chosen["law"], chosen["estimand"], strict=True))
        )
    return out


def size_types_missing(table: pd.DataFrame) -> dict[tuple[str, str], tuple[str, ...]]:
    """Per key, the law size types (``equal``, ``unequal``) on which it has cells but no
    licensed estimate (plan 5.0's step and terminal rules apply there)."""
    out = {}
    for (family, kind), group in table.groupby(["family", "kind"], sort=True):
        need = set(group["size"])
        have = set(group.loc[group["licensed"], "size"])
        out[(str(family), str(kind))] = tuple(sorted(need - have))
    return out


def shift_bounds(data: pd.DataFrame) -> dict[tuple[str, str], float]:
    """The declared :math:`b_{shift}` of every shift key: the smallest, over the ladder, of the
    95th percentile of the realized shift ratio of the dose laws' pilot draws (plan 1.2)."""
    ratios = data.loc[data["reading"] == "shift_ratio"]
    out = {}
    for family, ladder in study.LADDERS.items():
        if family == "drtmle_known":
            continue
        rows = ratios.loc[ratios["clusters"].isin(ladder)]
        if family == "tmle_fold_evaluated":
            rows = rows.loc[rows["law"].map(lambda name: study.law(name).equal)]
        bound = float(rows.groupby("clusters")["value"].quantile(SHIFT_QUANTILE).min())
        out.update({(family, kind): bound for kind in SHIFT_KINDS})
    return out


def primary_pick(cells: pd.DataFrame) -> int:
    """The first :data:`~tests.studies.few_cluster_point_estimands.PRIMARY_CANDIDATES` count
    whose pilot predictive G1 pass probability at the primary R reaches 0.90 (plan 5.0)."""
    for clusters in study.PRIMARY_CANDIDATES:
        row = cells.loc[
            (cells["fit"] == study.PRIMARY_FIT)
            & (cells["option"] == "plain")
            & (cells["law"] == study.PRIMARY_LAW)
            & (cells["clusters"] == clusters)
            & (estimand_of(cells["estimate_cell"]) == study.PRIMARY_ESTIMAND)
        ].iloc[0]
        if floor.predictive_g1(int(row.hits), int(row.draws), study.PRIMARY_REPLICATES) >= 0.90:
            return clusters
    raise ValueError("no primary candidate reaches the pass probability")


def sizing(tables: Mapping[str, pd.DataFrame]) -> pd.DataFrame:
    """``pilot-sizing.csv``: one row per key (its predicted floor, the reds below it, its cells
    at or above it and their boundary pass probability at the study R, its clause-1 laws and
    bound), then the study rows (worst-case chance raises, primary, budget)."""
    cells = tables[CELLS].copy()
    cells["red"] = [predicted_red(row) for row in cells.itertuples()]
    cells = cells.join(_predictive(cells, study.PROPERTY_REPLICATES))
    witness = witness_floors(tables[WITNESS])
    _, follow = follow_table_bounds(tables[FOLLOW])
    shifts = shift_bounds(tables[DATA])
    clause_one = clause_one_table(cells)
    licensed = clause_one_laws(clause_one)
    missing = size_types_missing(clause_one)
    dispositions = step_dispositions(tables[STEPS], missing)
    replicates = study.PROPERTY_REPLICATES
    cell_pass = floor.boundary_pass_probability(replicates)
    target = floor.key_target(PART_L_KEYS)
    rows: list[dict[str, Any]] = []
    risky: list[pd.DataFrame] = []
    counts: dict[tuple[str, str], int] = {}
    for (family, kind), group in cells.groupby(["family", "kind"], sort=True):
        family, kind = str(family), str(kind)
        ladder = study.LADDERS[family]
        pilot_cells = {
            count: [
                (0, int(row.draws))
                if row.red == "failure bound"
                else (int(row.hits), int(row.draws))
                for row in group.loc[group["clusters"] == count].itertuples()
            ]
            for count in ladder
        }
        predicted = floor.predicted_floor(
            pilot_cells, ladder=ladder, contrast_floor=contrast_floor(family, kind)
        )
        if kind in WITNESS_KINDS:
            predicted = max(predicted, witness.get(family, floor.FEW_CLUSTER_THRESHOLD))
        at = distinct(group.loc[group["clusters"] >= predicted])
        risky.append(at.loc[(at["g1_red"] > RISKY_CHANCE) | (at["bound_red"] > RISKY_CHANCE)])
        above = len(at)
        counts[(family, kind)] = above
        reds = group.loc[(group["red"] != "") & (group["clusters"] < predicted)]
        rows.append(
            {
                "row": "key",
                "family": family,
                "kind": kind,
                "contrast_floor": contrast_floor(family, kind),
                "shipped": shipped_floor(family, kind),
                "predicted_floor": predicted,
                "cells": len(group),
                "cells_at_or_above": above,
                "predicted_reds": len(reds),
                "reds_at_or_above": int(
                    ((group["red"] != "") & (group["clusters"] >= predicted)).sum()
                ),
                "boundary_pass": cell_pass**above,
                "target": target,
                "clause_one_estimates": len(licensed[(family, kind)]),
                "missing_size_types": ";".join(missing[(family, kind)]),
                "disposition": dispositions[(family, kind)],
                "below_resolution": int((at["coverage_median"] < floor.ADEQUATE_COVERAGE).sum()),
                "likely_red": int((at["coverage_median"] < floor.G1_FLOOR).sum()),
                "g1_raise_chance": float(1.0 - np.prod(1.0 - at["g1_red"])),
                "bound_raise_chance": float(1.0 - np.prod(1.0 - at["bound_red"])),
                "bound": follow.get((family, kind), shifts.get((family, kind), math.nan)),
            }
        )
    timing = tables[TIMING]
    per_draw = timing["cpu_seconds"] / timing["replicates"]
    projected = float(per_draw.sum() * replicates / 3600.0)
    rows += [
        {
            "row": "chance raises",
            "value": floor.worst_case_chance_raises(counts, replicates),
        },
        {"row": "primary", "value": primary_pick(cells)},
        {
            "row": "expected keys raised by g1",
            "value": float(sum(r["g1_raise_chance"] for r in rows)),
        },
        {
            "row": "expected keys raised by bound",
            "value": float(sum(r["bound_raise_chance"] for r in rows)),
        },
        {"row": "property cpu hours", "value": projected},
        {"row": "keys below target", "value": sum(cell_pass**n < target for n in counts.values())},
    ]
    out = pd.DataFrame(rows)
    out.attrs["risky"] = pd.concat(risky, ignore_index=True)[list(RISKY_COLUMNS)]
    return out


def follow_table_bounds(follow: pd.DataFrame) -> tuple[pd.DataFrame, dict[tuple[str, str], float]]:
    """The :math:`f_{min}` of each key recomputed off ``pilot-follow.csv``: per count the
    smallest per-(regimen, law) 5th percentile, the largest of those over the ladder."""
    bounds = (
        follow.groupby(["family", "kind", "clusters"])["q05"]
        .min()
        .groupby(["family", "kind"])
        .max()
    )
    return follow, {(str(f), str(k)): float(v) for (f, k), v in bounds.items()}


def write(directory: Path, steps: Path, mutation: Path, output: Path | None = None) -> None:
    """Compact the pilot at ``directory`` (the step pilot at ``steps``, the witness mutation at
    ``mutation``) and write the committed pilot tables and sizing."""
    output = output or study.STUDY.artifacts
    output.mkdir(parents=True, exist_ok=True)
    tables = compact(directory, steps, mutation)
    for name, table in tables.items():
        table.to_csv(output / name, index=False)
    sized = sizing(tables)
    sized.to_csv(output / SIZING, index=False)
    sized.attrs["risky"].to_csv(output / RISKY, index=False)


def main() -> None:
    """``python -m tests.studies.few_cluster_point_estimands_pilot PILOT_DIR STEPS_DIR MUTATION_DIR``."""
    import argparse

    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("pilot", type=Path)
    parser.add_argument("steps", type=Path)
    parser.add_argument("mutation", type=Path)
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args()
    write(args.pilot, args.steps, args.mutation, args.output)


if __name__ == "__main__":
    main()
