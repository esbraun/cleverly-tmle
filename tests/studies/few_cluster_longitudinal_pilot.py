r"""The pilot reading of S-l2 and S-l3 (X54 (l), plan 5.0, 5.2, 5.8 and 5.9).

The pilots (400 draws per cell at every ladder count, ``--stream pilot``) write one directory
per draw key. :func:`compact` reduces them to the committed pilot tables, and :func:`sizing`
reads those into the declared design:

- the **gates** of every estimate cell, the table the property command reads
  (:func:`~tests.studies.few_cluster_longitudinal_looks.gates_of`): whether the cell is in the
  study, whether clause 1 gates, and whether its standard errors read heavy-tailed;
- the **licensing** of clause 1 per ``(fit, design, sizes, estimand)`` behind it, and the size
  types a key misses, which take the latent step pilot and then the terminal rule;
- each key's **predicted floor**, its cells at or above it, and a lower bound on its pass
  probability at the adequacy boundary under the sequential looks;
- the **follow-share bounds** :math:`f_{min}` of the rule and stochastic kinds and the shift
  bounds :math:`b_{policy}`, per family and design, from every draw (lost fits included);
- the designs whose **adverse rule** leaves the rule kinds (plan 5.9);
- the **lost fits** by cause, the **primary** pick and the **budget** projection.

A key is one ``(family, design, kind)``: the unit that takes a floor entry.
"""

from __future__ import annotations

import functools
import math
from collections.abc import Mapping
from pathlib import Path
from typing import Any, Final

import numpy as np
import pandas as pd
from scipy import stats

from cleverly._inference_status import cluster_interval_floor
from tests.studies import clustered_panel_laws as law
from tests.studies import few_cluster_floor as floor
from tests.studies import few_cluster_longitudinal_designs as designs
from tests.studies import few_cluster_longitudinal_looks as looks
from tests.studies import few_cluster_moments as fm
from tests.studies import few_cluster_sequential as seq

#: The committed pilot tables (in the study's ``artifacts``).
CELLS: Final = "pilot-cells.csv.gz"
TIMING: Final = "pilot-timing.csv"
FOLLOW: Final = "pilot-follow.csv"
LOST: Final = "pilot-lost.csv"
LICENSING: Final = "pilot-licensing.csv"
GATES: Final = "pilot-gates.csv.gz"
WITHHELD: Final = "pilot-withheld.csv"
SIZING: Final = "pilot-sizing.csv"

#: The most a study may risk of any false red when the method holds (plan 5.0, rev 7.6), over
#: its primary and every property key together, and the primary's share of it.
STUDY_ERROR: Final[float] = 0.10
PRIMARY_ERROR: Final[float] = 0.05
#: The largest over mean SE above which a pilot cell's SEs read heavy-tailed, beside
#: :data:`~tests.studies.few_cluster_sequential.HEAVY_KURTOSIS`.
HEAVY_SPREAD: Final[float] = 10.0
#: The ladder steps below a count whose tails still speak for it.
HEAVY_STEPS: Final[int] = 2
#: The posterior probability that removes a design's adverse rule (plan 5.9), at this count.
ADVERSE_PROBABILITY: Final[float] = 0.90
ADVERSE_COUNT: Final[int] = 39
#: The quantile of the realized shift ratio the policy bound reads (plan 1.2).
SHIFT_QUANTILE: Final[float] = 0.95


def declared(spec: designs.Spec) -> pd.DataFrame:
    """Every declared estimate cell with its family, kind and regimens."""
    msm = spec.slug == "few-cluster-longitudinal-msm"
    rows = [
        {
            "estimate_cell": looks.stem_of(fit, name, e.name, sizes, clusters),
            "family": spec.family_of(fit),
            "fit": fit,
            "design": name,
            "sizes": sizes,
            "clusters": clusters,
            "estimand": e.name,
            # An MSM coefficient's kind is its fit's link.
            "kind": f"msm_{fit.rsplit('_', 1)[1]}" if msm else e.kind,
            "regimen": e.regimen,
        }
        for fit, name, sizes, clusters, e in designs.declared_cells(spec)
    ]
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- compaction


def cell_table(moments: pd.DataFrame, table: pd.DataFrame, draws: int) -> pd.DataFrame:
    """One row per declared estimate cell: all-draw hits, lost and withheld draws, standardized
    bias, SE ratio and paired ratio. A cell with no kept draw has every draw lost."""
    whole = fm.combine([moments], blocks=False).set_index("cell")
    unknown = set(whole.index) - set(table["estimate_cell"])
    if unknown:
        raise ValueError(f"{len(unknown)} undeclared pilot cells, e.g. {sorted(unknown)[:3]}")
    readings = []
    for row in whole.reset_index().to_dict("records"):
        bias = fm.bias_reading(row, margin=seq.BIAS_MARGIN, level=floor.LEVEL)
        readings.append(
            {
                "estimate_cell": row["cell"],
                "hits": round(row[f"hits__{fm.POSITIVE_ARM}"]),
                "lost": draws - round(row["present"]),
                "withheld": round(row["withheld"]),
                "standardized_bias": bias.get("standardized_bias", math.nan),
                "se_ratio": fm.se_ratio(row, floor.LEVEL).ratio,
                "paired_ratio": fm.paired_ratio(row, floor.LEVEL).ratio,
                "se_kurtosis": seq.se_kurtosis(row),
                "se_spread": row["scmax"] * row["np"] / row["ps1"] if row["np"] else math.nan,
            }
        )
    out = table.merge(pd.DataFrame(readings), on="estimate_cell", how="left")
    out["draws"] = draws
    out["lost"] = out["lost"].fillna(draws).astype(int)
    for column in ("hits", "withheld"):
        out[column] = out[column].fillna(0).astype(int)
    return out


def follow_table(follow: pd.DataFrame) -> pd.DataFrame:
    """Per design, size law, count and regimen, the 5th percentile of the realized follow share,
    and the 95th percentile of a continuous design's shift ratio."""
    grouped = follow.groupby(["design", "sizes", "clusters", "regimen"])["follow_share"]
    return pd.DataFrame(
        {
            "draws": grouped.size(),
            "q05": grouped.quantile(floor.FOLLOW_SHARE_QUANTILE),
            "q95": grouped.quantile(SHIFT_QUANTILE),
        }
    ).reset_index()


def lost_table(lost: pd.DataFrame) -> pd.DataFrame:
    """The lost draws by configuration, key and cause: the error's class and its message with
    the regimen, node and number details removed."""
    columns = ["fit", "design", "sizes", "clusters", "cause"]
    if lost.empty:
        return pd.DataFrame(columns=[*columns, "whole_fits", "estimates"])
    cause = (
        lost["error"]
        .str.replace(r"'[^']*'", "'.'", regex=True)
        .str.replace(r"\d+(\.\d+)?", "#", regex=True)
        .str.replace(r"(the fit did not report) .*", r"\1 an estimate", regex=True)
        .str.slice(0, 120)
    )
    whole = lost["estimand"].fillna("") == ""
    table = lost.assign(cause=cause, whole_fits=whole, estimates=~whole)
    return table.groupby(columns)[["whole_fits", "estimates"]].sum().reset_index()


def withheld_table(cells: pd.DataFrame) -> pd.DataFrame:
    """The lost and withheld shares by mechanism, design, size law, count and regimen, over the
    regimen's cells (mean and largest). A withheld interval is a coverage miss; on the
    estimated mechanism it is mostly the package's truncation status, which reads positivity."""
    frame = cells.assign(
        mechanism=np.where(cells["fit"].str.contains("_known"), "known", "estimated"),
        withheld_share=cells["withheld"] / cells["draws"],
        lost_share=cells["lost"] / cells["draws"],
    )
    group = ["family", "mechanism", "design", "sizes", "clusters", "regimen"]
    out = frame.groupby(group, dropna=False)[["withheld_share", "lost_share"]].agg(["mean", "max"])
    out.columns = [f"{name}_{how}" for name, how in out.columns]
    return out.reset_index()


def compact(directory: Path, spec: designs.Spec) -> dict[str, pd.DataFrame]:
    """The pilot tables off a pilot directory; every key must be done."""
    labels = [designs.key_label(key) for key in designs.keys(spec)]
    missing = [label for label in labels if not (directory / label / "done").exists()]
    if missing:
        raise ValueError(f"{len(missing)} pilot keys are not done, e.g. {missing[:3]}")

    def read(name: str) -> pd.DataFrame:
        frames = [pd.read_csv(directory / label / name) for label in labels]
        return pd.concat([f for f in frames if len(f)] or frames[:1], ignore_index=True)

    parts = [directory / label / "property-moments.parquet" for label in labels]
    moments = pd.concat([pd.read_parquet(p) for p in parts if p.exists()], ignore_index=True)
    timing = read("key.csv")
    designs.check_bounds(timing, str(directory))
    draws = timing["replicates"].unique()
    if len(draws) != 1:
        raise ValueError(f"the pilot keys ran {sorted(draws)} draws")
    cells = cell_table(moments, declared(spec), int(draws[0]))
    gates = gates_table(cells)
    share = expected_share(cells, gates)
    return {
        CELLS: cells,
        GATES: gates,
        TIMING: timing.merge(
            share, on=["fit", "design", "sizes", "clusters"], how="left", validate="one_to_one"
        ).fillna({"share": 0.0}),
        FOLLOW: follow_table(read("pilot-follow.csv")),
        LOST: lost_table(read("property-lost.csv")),
        LICENSING: licensing_table(cells),
        WITHHELD: withheld_table(cells),
    }


# ----------------------------------------------------------------------------- readings


def licensing_table(cells: pd.DataFrame) -> pd.DataFrame:
    """Clause 1's licensing per ``(fit, design, sizes, estimand)`` (plan 5.0): the estimate's
    largest pilot paired ratio over the ladder counts and over the known and estimated
    mechanisms, which gate together, is at most the adequacy ratio. A cell with no paired ratio
    says nothing; an estimate with none at any count is not licensed."""
    group = ["family", "kind", "design", "sizes", "estimand"]
    worst = cells.groupby(group)["paired_ratio"].max().rename("worst_ratio").reset_index()
    worst["licensed"] = worst["worst_ratio"] <= floor.ADEQUATE_RATIO
    fits = cells[["fit", *group]].drop_duplicates()
    return fits.merge(worst, on=group).sort_values(["fit", *group[2:]], ignore_index=True)


def size_types_missing(licensing: pd.DataFrame) -> dict[tuple[str, str, str], tuple[str, ...]]:
    """Per key, the size laws on which it licenses no estimate."""
    out = {}
    for (family, design, kind), group in licensing.groupby(["family", "design", "kind"]):
        have = set(group.loc[group["licensed"], "sizes"])
        out[(str(family), str(design), str(kind))] = tuple(sorted(set(group["sizes"]) - have))
    return out


def heavy_flags(cells: pd.DataFrame) -> pd.Series:
    """Whether each cell's SEs read heavy-tailed (plan 5.9): the pilot cell itself, one of the
    same estimate at a larger count, or one at most :data:`HEAVY_STEPS` ladder steps below, on
    either size law and under either mechanism of the family, has
    an SE kurtosis above the sequential rule's bound or a largest SE above :data:`HEAVY_SPREAD`
    means. Rare large SEs thin out with the count, so one seen at a larger count speaks for
    the smaller ones; 400 draws alone would miss them."""
    own = (cells["se_kurtosis"] > seq.HEAVY_KURTOSIS) | (cells["se_spread"] > HEAVY_SPREAD)
    out = pd.Series(False, index=cells.index)
    estimate = ["family", "design", "kind", "estimand"]
    for (family, *_), group in cells.assign(own=own).groupby(estimate):
        if not group["own"].any():
            continue
        ladder = designs.LADDERS[str(family)]
        step = group["clusters"].map(ladder.index)
        top = int(step[group["own"]].max())
        out.loc[group.index[(step <= top + HEAVY_STEPS).to_numpy()]] = True
    return out


def removed_rules(cells: pd.DataFrame) -> dict[tuple[str, str], bool]:
    """The ``(family, design)`` pairs whose adverse rule leaves the study."""
    adverse = adverse_table(cells)
    return {(str(r.family), str(r.design)): True for r in adverse.itertuples() if r.removed}


def gates_table(cells: pd.DataFrame) -> pd.DataFrame:
    """The property command's declaration of every cell (:class:`~.looks.Gate`)."""
    names = ["fit", "design", "sizes", "clusters", "estimand"]
    removed = removed_rules(cells)
    gone = [
        regimen == "adverse" and removed.get((str(family), str(design)), False)
        for family, design, regimen in zip(
            cells["family"], cells["design"], cells["regimen"], strict=True
        )
    ]
    out = cells[names].assign(gated=~np.array(gone, dtype=bool), heavy=heavy_flags(cells))
    licensed = licensing_table(cells)[["fit", "design", "sizes", "estimand", "licensed"]]
    return out.merge(licensed, how="left", validate="many_to_one")


def adverse_table(cells: pd.DataFrame) -> pd.DataFrame:
    """Per family and design, the largest posterior probability over the adverse rule's cells at
    39 clusters that the lost-plus-withheld share exceeds the failure bound (Jeffreys), and
    whether the rule leaves the design's rule kinds."""
    rows = cells.loc[(cells["regimen"] == "adverse") & (cells["clusters"] == ADVERSE_COUNT)].copy()
    missed = (rows["lost"] + rows["withheld"]).to_numpy(dtype=float)
    kept = rows["draws"].to_numpy(dtype=float) - missed
    rows["probability"] = stats.beta.sf(seq.LOST_SHARE, missed + 0.5, kept + 0.5)
    out = rows.groupby(["family", "design"])["probability"].max().reset_index()
    out["removed"] = out["probability"] >= ADVERSE_PROBABILITY
    return out


def follow_bounds(
    follow: pd.DataFrame, removed: Mapping[tuple[str, str], bool]
) -> dict[tuple[str, str, str], float]:
    """The declared bound of each ``(family, design, class)``: for ``rule`` and ``stochastic``,
    per count the smallest 5th percentile over the regimens and size laws, the largest of those
    over the family's ladder; for ``policy``, per count the smallest 95th percentile of the
    shift ratio over the size laws, the smallest over the ladder (plan 1.2 item 3)."""
    out: dict[tuple[str, str, str], float] = {}
    for family, ladder in designs.LADDERS.items():
        rows = follow.loc[follow["clusters"].isin(ladder)]
        for name, group in rows.groupby("design"):
            design = str(name)
            if law.DESIGNS_BY_NAME[design].continuous:
                counts = group.groupby("clusters")["q95"].min()
                out[(family, design, "policy")] = float(counts.min())
                continue
            rules = ["rule"] if removed.get((family, design), False) else ["rule", "adverse"]
            for klass, regimens in (("rule", rules), ("stochastic", ["stochastic"])):
                chosen = group.loc[group["regimen"].isin(regimens)]
                if len(chosen):
                    counts = chosen.groupby("clusters")["q05"].min()
                    out[(family, design, klass)] = float(counts.max())
    return out


def boundary_pass(*, licensed: bool = True) -> float:
    """A lower bound on one cell's pass probability with every component on the adequacy
    boundary, under the sequential looks (plan 5.8, "Sizing (5.0) under the rule")."""
    coverage = floor.ADEQUATE_COVERAGE
    drifts = [
        (coverage - seq.COVERAGE_FLOOR) / math.sqrt(coverage * (1.0 - coverage)),
        seq.BIAS_MARGIN - floor.ADEQUATE_BIAS,
        seq.BIAS_MARGIN + floor.ADEQUATE_BIAS,
        math.log(seq.SE_CEILING / floor.ADEQUATE_SE_RATIO)
        * floor.ADEQUATE_SE_RATIO
        / floor.BOUNDARY_SE_RATIO_SD,
    ]
    if licensed:
        drifts.append(
            math.log(seq.IID_CEILING / floor.ADEQUATE_RATIO)
            * floor.ADEQUATE_RATIO
            / floor.BOUNDARY_RATIO_SD
        )
    return seq.cell_pass_bound([d * math.sqrt(seq.LOOKS[0]) for d in drifts])


def expected_share(cells: pd.DataFrame, gates: pd.DataFrame) -> pd.DataFrame:
    """Each configuration's expected draws over the cap, by a plug-in of its pilot readings.

    A component's standardized distance at a look is its pilot distance times :math:`\\sqrt n`;
    a cell is decided by a look when all components clear the pass bound there or, from the 3,000
    look, one is past its fail bound, its losses included; a heavy-tailed cell passes at the cap
    only, and a cell outside the study is not read. Cells and components
    are taken independent, which overstates how often a configuration continues. This prices
    the run and gates nothing."""
    names = ["fit", "design", "sizes", "clusters", "estimand"]
    frame = cells.merge(gates, on=names, validate="one_to_one")
    frame = frame.loc[frame["gated"].astype(bool)].reset_index(drop=True)
    heavy = frame["heavy"].to_numpy(dtype=bool)
    hits, draws = frame["hits"].to_numpy(dtype=float), frame["draws"].to_numpy(dtype=float)
    cover = (hits + 0.5) / (draws + 1.0)
    bias = frame["standardized_bias"].to_numpy(dtype=float)
    with np.errstate(divide="ignore", invalid="ignore"):
        se = np.log(seq.SE_CEILING / frame["se_ratio"].to_numpy(dtype=float))
        paired = np.log(seq.IID_CEILING / frame["paired_ratio"].to_numpy(dtype=float))
    drifts = [
        (cover - seq.COVERAGE_FLOOR) / np.sqrt(cover * (1.0 - cover)),
        seq.BIAS_MARGIN - bias,
        seq.BIAS_MARGIN + bias,
        se * floor.ADEQUATE_SE_RATIO / floor.BOUNDARY_SE_RATIO_SD,
        np.where(
            frame["licensed"], paired * floor.ADEQUATE_RATIO / floor.BOUNDARY_RATIO_SD, np.inf
        ),
    ]
    lost_share = frame["lost"].to_numpy(dtype=float) / draws
    undecided = np.ones(len(frame))
    configuration = ["fit", "design", "sizes", "clusters"]
    codes = frame.groupby(configuration, sort=True).ngroup().to_numpy()
    out = frame[configuration].assign(code=codes).drop_duplicates("code").sort_values("code")
    open_share = np.ones(len(out))
    spent = np.zeros(len(out))
    previous = 0
    for n in seq.LOOKS:
        spent += open_share * (n - previous)
        previous = n
        clears, holds = np.ones(len(frame)), np.ones(len(frame))
        for drift in drifts:
            # An unreadable component neither clears nor fails: its cell runs to the cap.
            unread, z = np.isnan(drift), drift * math.sqrt(n)
            clears *= np.where(unread, 0.0, stats.norm.cdf(z - seq.Z_INTERIM))
            holds *= np.where(unread, 1.0, stats.norm.cdf(z + seq.Z_FAIL))
        most, least = lost_limits(n)
        few = stats.binom.cdf(most, n, lost_share)
        decided = np.where(heavy, 0.0, clears * few)
        if n >= seq.FIRST_FAIL_LOOK:
            under = stats.binom.cdf(least - 1, n, lost_share)
            decided = np.minimum(decided + 1.0 - holds * under, 1.0)
        undecided = np.minimum(undecided, 1.0 - decided)
        with np.errstate(divide="ignore"):
            logs = np.bincount(codes, weights=np.log1p(-undecided))
        open_share = 1.0 - np.exp(logs)
    return out.drop(columns="code").assign(share=spent / seq.LOOKS[-1]).reset_index(drop=True)


@functools.cache
def lost_limits(look: int) -> tuple[int, int]:
    """The most lost draws a pass at an interim ``look`` allows and the fewest that fail it."""
    counts = range(look)
    most = max(k for k in counts[:200] if seq.lost_bounds(k, look)[1] <= seq.LOST_SHARE)
    least = next(k for k in counts if seq.lost_bounds(k, look)[0] > seq.LOST_SHARE)
    return most, least


def predicted_floor(group: pd.DataFrame, family: str) -> int:
    """A key's predicted floor (plan 5.0): a cell whose posterior median lost share exceeds the
    failure bound is a predicted red at any coverage."""
    median = stats.beta.median(group["lost"] + 0.5, group["draws"] - group["lost"] + 0.5)
    hits = np.where(median > seq.LOST_SHARE, 0, group["hits"])
    ladder = designs.LADDERS[family]
    pilot = {
        count: [
            (int(h), int(d))
            for h, d, c in zip(hits, group["draws"], group["clusters"], strict=True)
            if c == count
        ]
        for count in ladder
    }
    return floor.predicted_floor(
        pilot, ladder=ladder, contrast_floor=cluster_interval_floor(family, longitudinal=True)
    )


def primary_pick(cells: pd.DataFrame, spec: designs.Spec) -> tuple[int, float]:
    """The first candidate count whose pilot predictive G1 pass probability at the primary's
    replications reaches one minus :data:`PRIMARY_ERROR` (plan 5.0), and that probability."""
    from tests.studies import few_cluster_longitudinal_msm as msm

    module: Any = designs if spec.slug == designs.S_L2.slug else msm
    rows = cells.loc[
        (cells["fit"] == module.PRIMARY_FIT)
        & (cells["design"] == module.PRIMARY_DESIGN)
        & (cells["sizes"] == designs.PRIMARY_SIZES)
        & (cells["estimand"] == module.PRIMARY_ESTIMAND)
    ].set_index("clusters")
    for clusters in module.PRIMARY_CANDIDATES:
        row = rows.loc[clusters]
        chance = floor.predictive_g1(int(row.hits), int(row.draws), module.PRIMARY_REPLICATES)
        if chance >= 1.0 - PRIMARY_ERROR:
            return int(clusters), chance
    raise ValueError("no primary candidate reaches the pass probability")


def sizing(tables: Mapping[str, pd.DataFrame], spec: designs.Spec) -> pd.DataFrame:
    """One row per key, then the study rows (chance raises, primary, CPU hours)."""
    cells, licensing = tables[CELLS], tables[LICENSING]
    missing = size_types_missing(licensing)
    gates = tables[GATES]
    removed = removed_rules(cells)
    bounds = follow_bounds(tables[FOLLOW], removed)
    names = ["fit", "design", "sizes", "clusters", "estimand"]
    kept = cells.merge(gates[[*names, "gated", "heavy"]], on=names, validate="one_to_one")
    kept = kept.loc[kept["gated"].astype(bool)]
    passes = boundary_pass()
    keys = kept.groupby(["family", "design", "kind"]).ngroups
    target = 1.0 - (STUDY_ERROR - PRIMARY_ERROR) / keys
    primary, chance = primary_pick(cells, spec)
    rows: list[dict[str, Any]] = []
    for (family, design, kind), group in kept.groupby(["family", "design", "kind"], sort=True):
        key = (str(family), str(design), str(kind))
        predicted = predicted_floor(group, key[0])
        known = group.loc[group["fit"].str.contains("_known")]
        above = int((group["clusters"] >= predicted).sum())
        klass = key[2].split("_")[0]
        rows.append(
            {
                "row": "key",
                "family": key[0],
                "design": key[1],
                "kind": key[2],
                "predicted_floor": predicted,
                # An ungated reading: what the known mechanism's cells alone would give.
                "known_only_floor": predicted_floor(known, key[0]) if len(known) else math.nan,
                "cells": len(group),
                "cells_at_or_above": above,
                "boundary_pass": passes**above,
                "target": target,
                "heavy_cells": int(group["heavy"].sum()),
                "missing_size_types": ";".join(missing[key]),
                "adverse_removed": removed.get(key[:2], False) and klass == "rule",
                "bound": bounds.get((key[0], key[1], klass), math.nan),
            }
        )
    timing = tables[TIMING]
    per_draw = timing["cpu_seconds"] / timing["replicates"]
    cap = seq.LOOKS[-1] / 3600.0
    raises = sum(1.0 - r["boundary_pass"] for r in rows)
    below = sum(r["boundary_pass"] < target for r in rows)
    fits = ["fit", "design", "sizes", "clusters"]
    worst = (kept["lost"] / kept["draws"]).groupby([kept[name] for name in fits]).max()
    near = worst.between(seq.LOST_SHARE / 2, seq.LOST_SHARE).sum()
    rows += [
        # At a true lost share near the bound availability is close to a coin flip at any design.
        {"row": "configurations losing 0.5% to 1%", "value": float(near)},
        {"row": "worst-case chance raises", "value": raises},
        {"row": "keys below target", "value": below},
        {"row": "primary", "value": primary},
        {"row": "primary pass probability", "value": chance},
        # A union bound: the primary's predictive miss and every property cell on its boundary.
        {"row": "chance of any false red", "value": 1.0 - chance + raises},
        {"row": "cpu hours at the cap", "value": float(per_draw.sum() * cap)},
        {
            "row": "expected cpu hours",
            "value": float((per_draw * timing["share"]).sum() * cap),
        },
    ]
    return pd.DataFrame(rows)


def main() -> None:
    """``python -m tests.studies.few_cluster_longitudinal_pilot {s-l2,s-l3} PILOT --output DIR``."""
    import argparse

    from tests.studies import few_cluster_longitudinal_msm as msm

    specs = {"s-l2": designs.S_L2, "s-l3": msm.S_L3}
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("study", choices=sorted(specs))
    parser.add_argument("pilot", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    spec = specs[args.study]
    args.output.mkdir(parents=True, exist_ok=True)
    tables = compact(args.pilot, spec)
    tables[SIZING] = sizing(tables, spec)
    for name, table in tables.items():
        table.to_csv(args.output / name, index=False)


if __name__ == "__main__":
    main()
