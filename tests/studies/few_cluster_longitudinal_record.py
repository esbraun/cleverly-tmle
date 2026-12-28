r"""The committed record of S-l2 and S-l3 (X54 (l), plan 5.7 to 5.9): the rule and the combine step.

The property driver (:mod:`~tests.studies.few_cluster_longitudinal_looks`) publishes one directory
per draw key. :func:`write_record` checks them and writes one record per study:

- ``properties.csv``: the positive and the control row of every decided estimate cell. Each row's
  verdict is the one of its cell's first deciding look, with the bounds that decided it. Its
  figures (coverage, bias, ratios) are read at the configuration's final count, because a figure
  read at the deciding look is biased away from the threshold it crossed (plan 5.8, "Published
  figures"). Both counts are published;
- ``property-not-decided.csv``: the gated cells the run left without a verdict, because a red of
  their key at the same or a larger count already decides its floor (plan 5.8, "Deferred cells"):
  each with its draws, that red and the red's count. Such a cell is neither a pass nor a red;
- ``property-unreadable.csv``: the rows that kept fewer than two draws, which are red in every role;
- ``point-floors.csv``: each ``(family, design, kind)`` key's floor, route and red count;
- the per-look decisions, the lost draws, the moments, the audit rows, the timing and the run's
  stamp, from which :func:`record_differences` recomputes all of the above.

A resolution run (:func:`~tests.studies.few_cluster_longitudinal_looks.run_resolution`) decides the
cells that the first run left with neither a verdict nor such a red. Its configurations replace the
first run's (``property-timing.csv`` holds the CPU of the runs the record keeps), and the stamp
names the cells it was for (``resolved``).

A later run of some configurations on another commit (:func:`add_rerun`) replaces them the same way.
The stamp's ``reruns`` holds the commit, versions and configurations of each such run, and every
other configuration rests on the first commit.

The verdict rule is the sequential one of plan 5.8 (:func:`~tests.studies.few_cluster_sequential.decide`):
clauses 1 and 2 are normal bounds on the log ratio with the moments' delta-method standard error,
where S-l1 bootstraps. :data:`SEQUENTIAL_RULE` declares it for both studies' ``PROPERTY_RULES``. A
row passes when each of its components clears its threshold at the deciding look with the lost
draws imputed, and the look may pass a cell at all: the lost share is within its bound, every kept
estimate is finite, and an interim look does not pass heavy-tailed standard errors. The control
row reads clause 1 on every law, as S-l1's does; ``gated_decision`` reads it on licensed laws only,
and the floors do too.

A cell can fail early on one row while the other row has neither passed nor failed. That other row
is red, since no look passed it, but its ``gated_decision`` is ``open``: it shows no failure of its
own. ``point-floors.csv`` counts these rows apart (``undecided``), and in ``not_decided`` the cells
of ``property-not-decided.csv``. Likewise the red of an unlicensed
clause 1 says only that the control had not cleared its ceiling when its cell was decided.
"""

from __future__ import annotations

import functools
import json
import math
from collections.abc import Callable, Iterable, Mapping, Sequence
from pathlib import Path
from types import MappingProxyType
from typing import Any, Final

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.compute as compute
from pyarrow import parquet

from tests.studies import few_cluster_floor as floor
from tests.studies import few_cluster_longitudinal_designs as designs
from tests.studies import few_cluster_longitudinal_looks as looks_
from tests.studies import few_cluster_longitudinal_pilot as pilot
from tests.studies import few_cluster_moments as fm
from tests.studies import few_cluster_sequential as seq
from tests.studies.evidence import property_failures as pf
from tests.studies.evidence.inference import clopper_pearson
from tests.studies.evidence.manifest import (
    csv_text,
    read_rows,
    row_parts,
    write_csv,
    write_rows,
    write_spooled_rows,
)

FAMILY: Final[str] = designs.FAMILY
#: The property cells' failure bound (plan 5.0).
FAILURE_BOUND: Final[float] = seq.LOST_SHARE
#: The published arms of an estimate cell and their roles; the moments hold every arm.
ROLES: Final[Mapping[str, str]] = MappingProxyType(
    {fm.POSITIVE_ARM: "positive", fm.CONTROL_ARM: "control"}
)
#: The components each role's row reads, clause 1 on every law.
ROLE_COMPONENTS: Final[Mapping[str, tuple[str, ...]]] = MappingProxyType(
    {"positive": ("G1", "G2-", "G2+"), "control": ("C1", "C2")}
)
#: The published column of each component's bound at the deciding look, lost draws imputed.
BOUND_COLUMNS: Final[Mapping[str, str]] = MappingProxyType(
    {
        "G1": "coverage_bound",
        "G2-": "bias_lower_bound",
        "G2+": "bias_upper_bound",
        "C1": "paired_ratio_bound",
        "C2": "se_ratio_bound",
    }
)

PROPERTIES: Final = "properties.csv"
NOT_DECIDED: Final = "property-not-decided.csv"
UNREADABLE: Final = "property-unreadable.csv"
FLOORS: Final = "point-floors.csv"
LOOKS: Final = "property-looks.parquet"
LOST: Final = "property-lost.parquet"
MOMENTS: Final = "property-moments.parquet"
AUDIT: Final = "property-audit-rows.parquet"
TIMING: Final = "property-timing.csv"
RUN: Final = "property-run.json"
#: Every file :func:`write_record` writes.
FILES: Final[tuple[str, ...]] = (
    PROPERTIES,
    NOT_DECIDED,
    UNREADABLE,
    FLOORS,
    LOOKS,
    LOST,
    MOMENTS,
    AUDIT,
    TIMING,
    RUN,
)
#: Those files beside ``properties.csv``: the studies' ``StudyRecord.moment_files``.
MOMENT_FILES: Final[tuple[str, ...]] = tuple(name for name in FILES if name != PROPERTIES)
#: The significant digits of a published figure and of a published bound, which hold S-l2's 300,000
#: rows under GitHub's 100 MB. A verdict is read before the rounding, and
#: :func:`verdict_differences` checks that the rounded bounds give it too.
FIGURE_DIGITS: Final[int] = 5
BOUND_DIGITS: Final[int] = 8
#: GitHub's limit on one file.
FILE_BYTES: Final[int] = 100_000_000
#: The columns published at :data:`BOUND_DIGITS`.
BOUNDS: Final[frozenset[str]] = frozenset({*BOUND_COLUMNS.values(), "lost_share_bound"})

#: The floor each family shipped for its measured contrast before S-l2 and S-l3 registered: the
#: lowest count a key's floor can take.
CONTRAST_FLOORS_BEFORE: Final[Mapping[str, int]] = MappingProxyType(
    {"ltmle_in_sample": 6, "ltmle_cross_fitted": 5}
)
#: The transfer keys (plan 5.4): S-l2's kinds on the design each family's floor study measured,
#: with the entry shipped before S-l2 registered.
SHIPPED_BEFORE: Final[Mapping[tuple[str, str, str], int]] = MappingProxyType(
    {
        ("ltmle_in_sample", "k1_l2_none_end", "contrast_always_never"): 6,
        ("ltmle_in_sample", "k1_l2_none_end", "arm_mean_always_never"): 12,
        ("ltmle_cross_fitted", "k2_l2_censored_end", "contrast_always_never"): 5,
        ("ltmle_cross_fitted", "k2_l2_censored_end", "arm_mean_always_never"): 5,
    }
)


# ----------------------------------------------------------------------------------- the rule


def _judge(slack: float, *, strict: bool = False) -> pf.Judged:
    return pf.Judged(slack, bool(slack > 0 if strict else slack >= 0))


def _clause(
    name: str,
    statistic: str,
    read: Callable[[Mapping[str, Any]], pf.Judged],
    *names: str,
    imputation: str = pf.RANGE,
) -> pf.Clause:
    """A clause read off published columns. Its bound already takes the lost draws at their least
    favourable candidate, so the verdict's value is also its only candidate."""

    def value(ctx: pf.Context, row: pd.Series) -> pf.Judged:
        return read(row)

    return pf.Clause(
        name,
        statistic,
        pf.roles(*names),
        value,
        lambda ctx, row: [("lost draws at their least favourable candidate", read(row))],
        imputation=imputation,
    )


def _lost_share(row: Mapping[str, Any]) -> pf.Judged:
    if row["final_look"]:
        return _judge(float(row["allowance"]) - float(row["decision_lost"]))
    return _judge(seq.LOST_SHARE - float(row["lost_share_bound"]))


def _holds(value: bool) -> pf.Judged:
    return pf.Judged(0.0 if value else -1.0, bool(value))


#: The clauses that hold for either role: whether the deciding look may pass the cell at all.
AVAILABILITY: Final[tuple[pf.Clause, ...]] = (
    _clause("lost share within its bound", "S16", _lost_share, *ROLE_COMPONENTS),
    _clause(
        "no early pass on heavy-tailed standard errors",
        "S16",
        lambda row: _holds(bool(row["final_look"]) or not row["heavy"]),
        *ROLE_COMPONENTS,
    ),
    _clause(
        "every kept estimate finite",
        "S16",
        lambda row: _judge(-float(row["nonfinite"])),
        *ROLE_COMPONENTS,
    ),
)
#: The rule of plan 5.8 read off ``properties.csv``: one-sided bounds at the deciding look, clauses
#: 1 and 2 by the delta method on the log ratio.
SEQUENTIAL_RULE: Final[pf.FamilyRule] = pf.FamilyRule(
    families=frozenset({FAMILY}),
    shared="tests.studies.few_cluster_sequential.decide",
    clauses=(
        _clause(
            "coverage floor",
            "S2",
            lambda row: _judge(float(row["coverage_bound"]) - seq.COVERAGE_FLOOR),
            "positive",
            imputation=pf.SUPPORT,
        ),
        _clause(
            "bias above its lower margin",
            "S1",
            lambda row: _judge(float(row["bias_lower_bound"]) + seq.BIAS_MARGIN),
            "positive",
        ),
        _clause(
            "bias below its upper margin",
            "S1",
            lambda row: _judge(seq.BIAS_MARGIN - float(row["bias_upper_bound"])),
            "positive",
        ),
        _clause(
            "paired iid/cluster se ratio under its ceiling, delta method",
            "S9m",
            lambda row: _judge(seq.IID_CEILING - float(row["paired_ratio_bound"]), strict=True),
            "control",
        ),
        _clause(
            "positive se ratio at most its ceiling, delta method",
            "S5",
            lambda row: _judge(seq.SE_CEILING - float(row["se_ratio_bound"])),
            "control",
        ),
        *AVAILABILITY,
    ),
)


# ------------------------------------------------------------------------------ declared cells


def gates_path(spec: designs.Spec) -> Path:
    """The study's declared gates table, committed beside its pilot."""
    from tests.studies.evidence.registry import ROOT

    return ROOT / "tests" / "canonical" / spec.slug.replace("-", "_") / pilot.GATES


@functools.cache
def gated_cells(spec: designs.Spec) -> tuple[str, ...]:
    """The estimate cells the study publishes verdicts of: every declared one until its gates table
    is committed, then the cells that table gates (plan 5.2, 5.9), less the ones that the committed
    record lists as not decided."""
    path = gates_path(spec)
    if not path.exists():
        return tuple(looks_.declared(spec)["estimate_cell"])
    table = pd.read_csv(path)
    looks_.gates_of(table, spec)  # refuses a malformed table
    cells = looks_.study_cells(spec, table)["estimate_cell"]
    listed = path.parent / NOT_DECIDED
    gone = set(pd.read_csv(listed)["cell"]) if listed.exists() else set()
    return tuple(cell for cell in cells if cell not in gone)


def groups(spec: designs.Spec) -> tuple[tuple[str, ...], ...]:
    """The published rows of each of :func:`gated_cells`: its positive and its control."""
    return tuple(tuple(f"{stem}__{arm}" for arm in ROLES) for stem in gated_cells(spec))


class Groups(dict[str, tuple[tuple[str, ...], ...]]):
    """A study's ``PROPERTY_GROUPS`` (:func:`groups`), built on first use: S-l2 declares about
    150,000 estimate cells."""

    def __init__(self, spec: designs.Spec) -> None:
        super().__init__()
        self._spec = spec

    def __missing__(self, key: str) -> tuple[tuple[str, ...], ...]:
        if key != FAMILY:
            raise KeyError(key)
        self[key] = groups(self._spec)
        return self[key]


def published_cells(spec: designs.Spec) -> tuple[str, ...]:
    """Every row of the study's ``properties.csv``."""
    return tuple(cell for group in groups(spec) for cell in group)


# --------------------------------------------------------------------------------- the summary


def _figures(row: Mapping[str, float], role: str, requested: int) -> dict[str, Any]:
    """A row's figures at its configuration's final count, with their Monte Carlo errors: the
    binomial standard error of the coverage, the bias's, and 99% intervals of the ratios."""
    arm = {name: key for key, name in ROLES.items()}[role]
    kept = round(float(row["present"]))
    hits, shown = round(float(row[f"hits__{arm}"])), round(float(row[f"shown__{arm}"]))
    coverage = hits / requested
    out: dict[str, Any] = {
        "requested_draws": requested,
        "failed_replicates": requested - kept,
        "replicates": kept,
        "withheld_draws": round(float(row["withheld"])),
        "all_draw_coverage": coverage,
        "all_draw_coverage_se": math.sqrt(coverage * (1.0 - coverage) / requested),
    }
    if role == "positive":
        interval = (
            clopper_pearson(min(hits, shown), shown, confidence_level=floor.LEVEL)
            if shown
            else None
        )
        n = float(row["nb"])
        mean = row["be1"] / n if n else math.nan
        sd = math.sqrt(max(row["be2"] - n * mean**2, 0.0) / (n - 1)) if n > 1 else math.nan
        ratio = fm.se_ratio(row, floor.LEVEL)
        out |= {
            "shown_ci_lower": interval.low if interval else math.nan,
            "shown_ci_upper": interval.high if interval else math.nan,
            "bias": mean,
            "bias_se": sd / math.sqrt(n) if n else math.nan,
            "empirical_se": sd,
            "se_ratio": ratio.ratio,
            "se_ratio_ci_lower": ratio.low,
            "se_ratio_ci_upper": ratio.high,
        }
    else:
        ratio = fm.paired_ratio(row, floor.LEVEL)
        out |= {
            "paired_se_ratio": ratio.ratio,
            "paired_se_ratio_ci_lower": ratio.low,
            "paired_se_ratio_ci_upper": ratio.high,
        }
    return out


def _verdict(
    row: Mapping[str, float], role: str, decided: Mapping[str, Any], *, final: bool
) -> dict[str, Any]:
    """A row's verdict at its cell's deciding look and everything :data:`SEQUENTIAL_RULE` reads."""
    look, lost, licensed = int(decided["look"]), int(decided["lost"]), bool(decided["licensed"])
    settings: dict[str, Any] = {
        "look": look,
        "lost": lost,
        "licensed": licensed,
        "heavy": bool(decided["heavy"]),
        "final": final,
    }
    components = ROLE_COMPONENTS[role]
    z = seq.Z_FINAL if final else seq.Z_INTERIM
    bounds = seq.imputed_bounds(row, look, lost, z, components)
    gated = tuple(c for c in components if c in seq.components_of(licensed=licensed))
    passed = seq.decide(row, components=components, **settings).decision == seq.PASS
    return {
        "decision_look": look,
        "decision_lost": lost,
        "allowance": seq.allowance(look),
        "final_look": final,
        "lost_share_bound": seq.lost_bounds(lost, look)[1],
        "heavy": bool(decided["heavy"]) or seq.heavy_tailed(row),
        "nonfinite": round(float(row.get("nonfinite", 0.0))),
        **{BOUND_COLUMNS[name]: value for name, value in bounds.items()},
        "licensed": licensed,
        "gated_decision": seq.decide(row, components=gated, **settings).decision,
        "passed": passed,
        # Each row stands alone (the rule's group is the row).
        "property_passed": passed,
    }


def _rounded(value: float, digits: int) -> float:
    return float(f"{value:.{digits}g}") if math.isfinite(value) else math.nan


def key_summary(files: looks_.KeyFiles, *, looks: Sequence[int] = seq.LOOKS) -> pd.DataFrame:
    """The ``properties.csv`` rows of one key, from its moments and its looks' decisions, which
    :func:`~tests.studies.few_cluster_longitudinal_looks.key_differences` has checked. A cell that no
    look decided has none (:func:`not_decided_table`).

    Raises
    ------
    ValueError
        When a cell's two rows do not combine to the decision its looks record.
    """
    moments = files.moments
    cumulative = [
        fm.combine([block], blocks=False).set_index("cell").to_dict("index") if len(block) else {}
        for block in (moments.loc[moments["block"] <= i + 1] for i in range(len(looks)))
    ]
    draws = files.timing.set_index("fit")["replicates"].to_dict()
    # A cell's looks end at its deciding one.
    decided = files.looks.loc[files.looks["decision"] != seq.OPEN]
    out = []
    for record in decided.sort_values("cell").to_dict("records"):
        cell, index = str(record["cell"]), list(looks).index(int(record["look"]))
        requested = int(draws[record["fit"]])
        at_look = cumulative[index].get(cell) or looks_.empty_row()
        at_end = cumulative[list(looks).index(requested)].get(cell) or looks_.empty_row()
        rows = [
            {
                "property": FAMILY,
                "cell": f"{cell}__{arm}",
                "role": role,
                **_figures(at_end, role, requested),
                **_verdict(at_look, role, record, final=index == len(looks) - 1),
            }
            for arm, role in ROLES.items()
        ]
        both = all(row["gated_decision"] == seq.PASS for row in rows)
        if both != (record["decision"] == seq.PASS):
            raise ValueError(f"{cell}: its rows read {both}, its look {record['decision']}")
        out += rows
    return pd.DataFrame(
        [
            {
                name: _rounded(value, BOUND_DIGITS if name in BOUNDS else FIGURE_DIGITS)
                if isinstance(value, float)
                else value
                for name, value in row.items()
            }
            for row in out
        ]
    )


def not_decided_table(
    cells: pd.DataFrame, verdicts: Mapping[str, str], timing: pd.DataFrame
) -> pd.DataFrame:
    """The gated ``cells`` (:func:`~.few_cluster_longitudinal_looks.study_cells`) without a verdict:
    the draws their configuration ran, and the red of their key that decides its floor.

    Raises
    ------
    ValueError
        When a cell without a verdict is not deferred, or has no red of its key at its own or a
        larger count.
    """
    held = cells.loc[~cells["deferred"], "estimate_cell"]
    if lost := sorted(set(held) - set(verdicts)):
        raise ValueError(f"{len(lost)} cells have no verdict and are not deferred, e.g. {lost[:3]}")
    if loose := looks_.unresolved(cells, verdicts):
        raise ValueError(
            f"{len(loose)} cells have neither a verdict nor a standing red, e.g. "
            f"{sorted(loose)[:3]}; a resolution run must decide them"
        )
    names = ["fit", "design", "sizes", "clusters"]
    out = looks_.undecided(cells, verdicts).merge(
        timing[[*names, "replicates"]], on=names, how="left", validate="many_to_one"
    )
    out["draws"] = out["replicates"].fillna(0).astype(int)
    out = out.rename(columns={"estimate_cell": "cell"}).sort_values("cell", ignore_index=True)
    return out[["cell", "draws", "red_cell", "red_clusters"]]


def unreadable_rows(summary: pd.DataFrame) -> pd.DataFrame:
    """The rows of ``summary`` that kept fewer than two draws at their configuration's final
    count (plan 5.9, "Unreadable cells")."""
    rows = summary.loc[summary["replicates"] < 2]
    out = rows[["property", "cell", "requested_draws", "replicates"]]
    return out.set_axis(["property", "cell", "requested", "kept"], axis=1).reset_index(drop=True)


# ---------------------------------------------------------------------------------- the floors


def _blank_verdicts(summary: pd.DataFrame) -> list[str]:
    """The rows whose verdict is no flag. A blank reads as ``nan``, whose truth value is ``True``."""
    return [
        str(row.cell)
        for row in summary[["cell", "passed", "property_passed"]].itertuples()
        if not all(isinstance(v, bool | np.bool_) for v in (row.passed, row.property_passed))
    ]


def routes(
    summary: pd.DataFrame,
    spec: designs.Spec,
    table: pd.DataFrame,
    not_decided: Iterable[str] = (),
) -> dict[tuple[str, str, str], floor.Route]:
    """Every ``(family, design, kind)`` key's floor, route and red owners (plan 5.0, 5.4).

    A transfer key (:data:`SHIPPED_BEFORE`) reads
    :func:`~tests.studies.few_cluster_floor.transfer_floor` against its shipped entry; every other
    key reads :func:`~tests.studies.few_cluster_floor.kind_floor` from its family's contrast floor,
    over both size laws, both latents and every mechanism of the family. Clause 1 gates where the
    gates license it, and a key with no licensed estimate gates it nowhere.

    ``not_decided`` names the gated cells without a verdict (:func:`not_decided_table`).

    Raises
    ------
    ValueError
        When a gated cell is in neither ``summary`` nor ``not_decided``, or in both; when a verdict
        is blank; or when no red stands for a cell of ``not_decided``.
    """
    open_cells = set(not_decided)
    rows = summary.loc[summary["property"] == FAMILY].set_index("cell", drop=False)
    records = dict(zip(rows.index, rows.to_dict("records"), strict=True))
    barred = {
        cell
        for cell, row in records.items()
        if not all(clause.read(None, row).passed for clause in AVAILABILITY)  # type: ignore[arg-type]
    }
    out: dict[tuple[str, str, str], floor.Route] = {}
    study = looks_.study_cells(spec, table)
    if unknown := open_cells - set(study["estimate_cell"]):
        raise ValueError(f"cells not decided that the study does not gate: {sorted(unknown)[:3]}")
    grouped = study.groupby(list(looks_.FLOOR_KEY), sort=True)
    for (family, design, kind), group in grouped:
        cells = {}
        undecided = set()
        licensed: dict[tuple[str, str], set[bool]] = {}
        for cell in group.itertuples():
            place = (str(cell.sizes), str(cell.estimand))
            licensed.setdefault(place, set()).add(bool(cell.licensed))
            own = (str(cell.fit), *place, int(cell.clusters))
            names = [f"{cell.estimate_cell}__{arm}" for arm in (fm.POSITIVE_ARM, fm.CONTROL_ARM)]
            have = [name in records for name in names]
            listed = cell.estimate_cell in open_cells
            if have != [not listed] * 2:
                raise ValueError(
                    f"{cell.estimate_cell}: a gated cell has a verdict or is listed as not decided, "
                    f"never both or neither (rows {have}, listed {listed})"
                )
            if listed:
                undecided.add(own)
                continue
            positive, control = (records[name] for name in names)
            # ``control_verdict`` reads the two clauses under the bootstrap summary's names.
            read = {
                "cell": control["cell"],
                "passed": control["passed"],
                "paired_se_ratio_ci_upper": control[BOUND_COLUMNS["C1"]],
                "paired_positive_se_ratio_ci_upper": control[BOUND_COLUMNS["C2"]],
            }
            cells[own] = (positive, read)
        mixed = [place for place, values in licensed.items() if len(values) > 1]
        if mixed:
            raise ValueError(f"{family} {design} {kind}: clause 1 is licensed in part on {mixed}")
        base = CONTRAST_FLOORS_BEFORE[str(family)]
        settings: dict[str, Any] = {
            "family": str(family),
            "kind": str(kind),
            "contrast_floor": base,
            "ladder": designs.LADDERS[str(family)],
            "owner": designs.RED_OWNER,
            "prefix": FAMILY,
            "clause_one_laws": {
                str(kind): [p for p, values in licensed.items() if values == {True}]
            },
            "lost": barred,
            "undecided": undecided,
        }
        key = (str(family), str(design), str(kind))
        shipped = SHIPPED_BEFORE.get(key)
        out[key] = (
            floor.kind_floor(cells, anchor=base, **settings)
            if shipped is None
            else floor.transfer_floor(cells, shipped=shipped, **settings)
        )
    return out


def floor_table(
    routes_: Mapping[tuple[str, str, str], floor.Route],
    summary: pd.DataFrame,
    not_decided: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """``point-floors.csv``: each key's floor, route, shipped entry and reds, how many of the
    reds were undecided when their cell failed on its other row, and how many of its cells the run
    did not decide (``not_decided``, :func:`not_decided_table`)."""
    # Every such cell names its key's highest red, so that red names the key.
    apart = {} if not_decided is None else dict(not_decided["red_cell"].value_counts())
    undecided = {
        f"{FAMILY}/{cell}" for cell in summary.loc[summary["gated_decision"] == seq.OPEN, "cell"]
    }
    return pd.DataFrame(
        [
            {
                "family": family,
                "design": design,
                "package_family": floor.PACKAGE_FAMILIES[family],
                "kind": kind,
                "floor": route.floor,
                "route": route.route,
                "shipped": SHIPPED_BEFORE.get((family, design, kind)),
                "reds": len(route.owners),
                "undecided": len(undecided & route.owners.keys()),
                "not_decided": sum(
                    count
                    for red, count in apart.items()
                    if any(f"{FAMILY}/{red}__{arm}" in route.owners for arm in ROLES)
                ),
                "unowned": len(route.defect_suspects),
            }
            for (family, design, kind), route in sorted(routes_.items())
        ]
    ).astype({"shipped": "Int64"})


# --------------------------------------------------------------------------------- the combine


def _shared_stamp(
    directory: Path,
    key: tuple[str, str, int],
    *,
    spec: designs.Spec,
    gates: looks_.Gates,
    looks: Sequence[int],
) -> dict[str, Any]:
    """The part of a finished key's stamp that every key of the record shares.

    Raises
    ------
    ValueError
        When the stamp names another key, study, stream, look sequence or gates table, or a checkout
        with changes.
    """
    stamp = json.loads((directory / looks_.STATE).read_text()).get("stamp") or {}
    own = {
        "study": spec.slug,
        "key": list(key),
        "stream": looks_.stream_of(key),
        "looks": list(looks),
        "gates": looks_.gates_digest(key, spec, gates),
    }
    wrong = [name for name, value in own.items() if stamp.get(name) != value]
    if wrong:
        raise ValueError(f"{directory} ran under another declaration ({', '.join(wrong)} differ)")
    if str(stamp.get("commit", "+changes")).endswith("+changes"):
        raise ValueError(f"{directory} ran on a checkout that differs from its commit")
    return {name: value for name, value in stamp.items() if name not in ("key", "gates", "stream")}


def _streams(keys: Iterable[tuple[str, str, int]]) -> list[str]:
    """The streams ``keys`` draw on."""
    return sorted({looks_.stream_of(key) for key in keys})


def _check_cells(summary: pd.DataFrame, declared: set[str]) -> None:
    cells = summary["cell"]
    if cells.duplicated().any() or set(cells) != declared:
        raise ValueError(
            f"summary rows: {int(cells.duplicated().sum())} repeated, "
            f"{len(declared - set(cells))} missing, {len(set(cells) - declared)} undeclared"
        )


def _decided_rows(cells: pd.DataFrame, not_decided: pd.DataFrame) -> set[str]:
    """The rows ``properties.csv`` must hold: both arms of every gated cell with a verdict."""
    stems = set(cells["estimate_cell"]) - set(not_decided["cell"])
    return {f"{stem}__{arm}" for stem in stems for arm in ROLES}


def combine(
    output: Path,
    *,
    spec: designs.Spec,
    table: pd.DataFrame,
    looks: Sequence[int] = seq.LOOKS,
    keys: Sequence[tuple[str, str, int]] | None = None,
    resolution: Path | None = None,
) -> tuple[dict[str, pd.DataFrame], dict[str, Any]]:
    """The record of the finished property run at ``output``, one directory per key, and the run's
    stamp. ``table`` is the declared gates, ``keys`` defaults to every key of the study, and
    ``resolution`` is the output of its resolution run, when it needed one.

    The audit rows are left to :func:`write_record`, which never holds them all.

    Raises
    ------
    RuntimeError
        When a key is unfinished or unknown.
    ValueError
        When the keys' stamps differ (:func:`_shared_stamp`), a key's stored decisions are not its
        moments', a cell has neither a verdict nor a standing red, a declared row is missing or
        repeated, or a verdict is not :data:`SEQUENTIAL_RULE`'s reading of its row.
    """
    wanted = list(keys or looks_.property_keys(spec, table))
    stamps: dict[Path, dict[str, Any]] = {}
    files: dict[str, looks_.KeyFiles] = {}
    replaced: set[str] = set()

    def read(root: Path, key: tuple[str, str, int], gates: looks_.Gates) -> dict[str, str]:
        label = designs.key_label(key)
        shared = _shared_stamp(root / label, key, spec=spec, gates=gates, looks=looks)
        first = next(iter(stamps), root / label)
        reference = stamps.setdefault(first, shared)
        if shared != reference:
            names = sorted(
                name
                for name in shared.keys() | reference.keys()
                if shared.get(name) != reference.get(name)
            )
            raise ValueError(f"{root / label} and {first} ran under different {', '.join(names)}")
        wrong = looks_.replay_differences(key, root / label, spec=spec, gates=gates, looks=looks)
        if wrong:
            raise ValueError(f"{label}: {'; '.join(wrong)}")
        own = looks_.key_files(root / label)
        if label in files:
            replaced.add(label)
            files[label] = looks_.merged(files[label], own)
        else:
            files[label] = own
        return looks_.verdicts_of(own.looks)

    verdicts, left = looks_.read_runs(output, resolution, read, spec=spec, table=table, keys=wanted)
    released = left if resolution is not None else frozenset()
    if not stamps:
        raise ValueError("the run has no key")
    final = looks_.released_gates(looks_.gates_of(table, spec), released)
    parts: dict[str, list[pd.DataFrame]] = {
        name: [] for name in (PROPERTIES, LOOKS, LOST, MOMENTS, TIMING)
    }
    for label, key in sorted((designs.key_label(key), key) for key in wanted):
        own = files[label]
        if label in replaced and (
            wrong := looks_.key_differences(key, own, spec=spec, gates=final, looks=looks)
        ):
            raise ValueError(f"{label}, resolved: {'; '.join(wrong)}")
        for name, frame in (
            (PROPERTIES, key_summary(own, looks=looks)),
            (LOOKS, own.looks),
            (LOST, own.lost),
            (MOMENTS, own.moments),
            (TIMING, own.timing),
        ):
            if len(frame):
                parts[name].append(frame)
    out = _tables(parts, looks_.study_cells(spec, table, wanted), verdicts)
    (stamp,) = stamps.values()
    return out, stamp | {"streams": _streams(wanted), "resolved": sorted(released)}


#: The order of the rows of each table that the keys' files give.
ROW_ORDER: Final[Mapping[str, list[str]]] = MappingProxyType(
    {
        PROPERTIES: ["property", "cell"],
        LOOKS: ["cell", "look"],
        LOST: ["design", "sizes", "clusters", "fit", "replicate", "estimand"],
        MOMENTS: ["cell", "block"],
        TIMING: ["design", "sizes", "clusters", "fit"],
    }
)


def _tables(
    parts: Mapping[str, list[pd.DataFrame]], cells: pd.DataFrame, verdicts: Mapping[str, str]
) -> dict[str, pd.DataFrame]:
    """The record's tables but the floors: the ``parts`` of each table of :data:`ROW_ORDER`, and
    the tables that follow from them, checked."""
    if not parts[MOMENTS]:
        raise ValueError("the run kept no draw")
    empty = {LOST: pd.DataFrame(columns=list(designs.LOST_COLUMNS))}
    out = {
        name: pd.concat(frames, ignore_index=True).sort_values(ROW_ORDER[name], ignore_index=True)
        if frames
        else empty[name]
        for name, frames in parts.items()
    }
    summary = out[PROPERTIES]
    if out[MOMENTS].duplicated(["cell", "block"]).any():
        raise ValueError("the moments hold a block of a cell twice")
    out[NOT_DECIDED] = not_decided_table(cells, verdicts, out[TIMING])
    _check_cells(summary, _decided_rows(cells, out[NOT_DECIDED]))
    if wrong := verdict_differences(summary):
        raise ValueError(wrong[0])
    out[UNREADABLE] = unreadable_rows(summary)
    return out


def _key_audit(roots: Sequence[Path], label: str) -> pd.DataFrame | None:
    """One key's audit rows, each configuration's from the last of ``roots`` that ran it."""
    frames: list[pd.DataFrame] = []
    for root in roots:
        source = root / label / AUDIT
        if not (root / label / "done").exists():
            continue
        ran = set(pd.read_csv(root / label / "key.csv")["fit"])
        frames = [f.loc[~looks_.fit_of(f["estimate_cell"]).isin(ran)] for f in frames]
        if source.exists():  # a key that kept no draw has none
            frames.append(pd.read_parquet(source))
    frames = [frame for frame in frames if len(frame)]
    return pd.concat(frames, ignore_index=True) if frames else None


def _write_audit(keys: Iterable[tuple[str, pd.DataFrame | None]], path: Path) -> None:
    """The audit rows of ``keys``, by label, in one file, sorted within a key: about 15 million rows
    for S-l2, so they go through the disk key by key."""
    spool = path.with_suffix(".spool")
    with spool.open("wb") as sink:
        columns: list[str] | None = None
        for label, frame in keys:
            if frame is None:
                continue
            frame = frame.sort_values(["estimate_cell", "replicate"], ignore_index=True)
            text = csv_text(frame)
            if columns is None:
                columns = list(frame.columns)
            else:
                if list(frame.columns) != columns:
                    raise ValueError(f"{label}: its audit rows have other columns")
                text = text.split(b"\n", 1)[1]
            sink.write(text)
    write_spooled_rows(spool, path)


def _floors(
    summary: pd.DataFrame, not_decided: pd.DataFrame, spec: designs.Spec, table: pd.DataFrame
) -> pd.DataFrame:
    """``point-floors.csv`` of a summary and its cells not decided."""
    return floor_table(routes(summary, spec, table, not_decided["cell"]), summary, not_decided)


def write_record(
    output: Path,
    artifacts: Path,
    *,
    spec: designs.Spec,
    table: pd.DataFrame,
    looks: Sequence[int] = seq.LOOKS,
    keys: Sequence[tuple[str, str, int]] | None = None,
    resolution: Path | None = None,
) -> None:
    """Combine the finished property run at ``output`` with its ``resolution`` (:func:`combine`)
    and write the committed record, :data:`FILES`, into ``artifacts``."""
    here = Path(artifacts)
    record, stamp = combine(
        output, spec=spec, table=table, looks=looks, keys=keys, resolution=resolution
    )
    _write_tables(record, stamp, here, spec=spec, table=table)
    roots = [Path(root) for root in (output, resolution) if root is not None]
    labels = sorted(designs.key_label(key) for key in keys or looks_.property_keys(spec, table))
    _write_audit(((label, _key_audit(roots, label)) for label in labels), here / AUDIT)


def _write_tables(
    record: Mapping[str, pd.DataFrame],
    stamp: Mapping[str, Any],
    here: Path,
    *,
    spec: designs.Spec,
    table: pd.DataFrame,
) -> None:
    """Write every file of the record but the audit rows into ``here``."""
    floors = _floors(record[PROPERTIES], record[NOT_DECIDED], spec, table)
    here.mkdir(parents=True, exist_ok=True)
    for name in (PROPERTIES, NOT_DECIDED, UNREADABLE, TIMING):
        write_csv(record[name], here / name)
        if (size := (here / name).stat().st_size) > FILE_BYTES:
            raise ValueError(f"{name} takes {size} bytes, over the limit of {FILE_BYTES}")
    write_csv(floors, here / FLOORS)
    for name in (LOOKS, LOST, MOMENTS):
        # A run that lost no estimate alone holds no name there, and one that lost none no row.
        dtype = {"estimand": str, "error": str} if name == LOST else None
        write_rows(record[name], here / name, dtype)
    (here / RUN).write_text(json.dumps(stamp, indent=2, sort_keys=True) + "\n")


# ----------------------------------------------------------------------------------- the rerun

#: The columns that name a configuration.
CONFIGURATION: Final[tuple[str, ...]] = ("fit", "design", "sizes", "clusters")


def _configurations(frame: pd.DataFrame) -> pd.Series:
    """The name of each row's configuration, as the stamp's ``reruns`` list it."""
    fit, design, sizes, clusters = (frame[name].astype(str) for name in CONFIGURATION)
    return fit + "-" + design + "__" + sizes + "__j" + clusters


def _cell_configurations(cells: pd.Series) -> pd.Series:
    """The configuration of each estimate cell name, gated or not, as :func:`_configurations`
    spells it. A cell has a row per block, look or draw, so its name is split once."""
    codes, names = pd.factorize(cells)
    parts = pd.Series(names, dtype=object).str.rsplit("__", n=2, expand=True)
    place = parts[0].str.split("-", n=2)
    found = place.str[0] + "-" + place.str[1] + "__" + parts[1] + "__" + parts[2]
    return pd.Series(found.to_numpy()[codes], index=cells.index)


def add_rerun(
    artifacts: Path,
    rerun: Path,
    output: Path,
    *,
    spec: designs.Spec,
    table: pd.DataFrame,
    held: frozenset[str],
    looks: Sequence[int] = seq.LOOKS,
    keys: Sequence[tuple[str, str, int]] | None = None,
) -> None:
    """Write into ``output`` the committed record at ``artifacts`` with every configuration that
    ``rerun`` ran taken from there. ``table`` is the declared gates of the record.

    ``rerun`` holds one directory for every key, as the first run did; one with no configuration to
    run holds no draw. It may run on another commit and other library versions, on the same draws,
    looks and gates. ``held`` names the estimate cells
    that its declaration held open: every gated cell of each configuration it ran, none of them
    deferred in ``table``.

    Raises
    ------
    RuntimeError
        When the rerun lacks a key, or holds an unknown one.
    ValueError
        When ``held`` names a deferred or unknown cell, a configuration in part, or one that an
        earlier rerun ran; when the rerun's keys ran under different stamps, or under another
        study, look sequence, propensity bound or declaration; when a key's stored decisions are not
        its moments'; or when its verdicts change which cells the first run left to its resolution.
        Also as :func:`combine` does.
    """
    here = Path(artifacts)
    stamp = json.loads((here / RUN).read_text())
    everything = list(keys or looks_.property_keys(spec, table))
    cells = looks_.study_cells(spec, table, everything)
    mine = cells.loc[cells["estimate_cell"].isin(held)]
    configurations = set(_configurations(mine))
    whole = cells.loc[_configurations(cells).isin(configurations), "estimate_cell"]
    if not held or set(whole) != held or mine["deferred"].any():
        raise ValueError("the rerun must hold open whole configurations with no deferred cell")
    earlier = stamp.get("reruns", [])
    if again := configurations.intersection(_named(earlier)):
        raise ValueError(f"an earlier rerun ran {len(again)} of them, e.g. {min(again)}")
    known = {designs.key_label(key): key for key in everything}
    labels = sorted(path.parent.name for path in Path(rerun).glob("*/done"))
    if labels != sorted(known):
        raise RuntimeError(
            f"{rerun}: unfinished keys {sorted(set(known) - set(labels))[:5]}; "
            f"unknown {sorted(set(labels) - set(known))[:5]}"
        )
    files = {label: looks_.key_files(Path(rerun) / label) for label in labels}

    gates = looks_.resolution_gates(looks_.gates_of(table, spec), held)
    shared: dict[str, Any] = {}
    for label in labels:
        key, directory = known[label], Path(rerun) / label
        own_stamp = _shared_stamp(directory, key, spec=spec, gates=gates, looks=looks)
        if own_stamp != (shared := shared or own_stamp):
            raise ValueError(f"{directory} ran under another stamp than the rerun's other keys")
        if wrong := looks_.replay_differences(key, directory, spec=spec, gates=gates, looks=looks):
            raise ValueError(f"{label}: {'; '.join(wrong)}")
    later = {name: shared.pop(name) for name in ("commit", "versions")}
    if differ := sorted(name for name, value in shared.items() if stamp.get(name) != value):
        raise ValueError(f"the rerun and the record ran under different {', '.join(differ)}")

    lost = read_rows(here / LOST)
    first = {
        PROPERTIES: pd.read_csv(here / PROPERTIES),
        LOOKS: read_rows(here / LOOKS),
        LOST: lost.assign(estimand=lost["estimand"].fillna("")),
        MOMENTS: read_rows(here / MOMENTS),
        TIMING: pd.read_csv(here / TIMING),
    }
    # A step key's fits write the moments and audit rows of cells it does not gate, so the rows go
    # by configuration.
    stems = first[PROPERTIES]["cell"].str.rsplit("__", n=1).str[0]
    owners = {
        PROPERTIES: _cell_configurations(stems),
        LOOKS: _cell_configurations(first[LOOKS]["cell"]),
        LOST: _configurations(first[LOST]),
        MOMENTS: _cell_configurations(first[MOMENTS]["cell"]),
        TIMING: _configurations(first[TIMING]),
    }
    second = {
        PROPERTIES: [key_summary(own, looks=looks) for own in files.values()],
        LOOKS: [own.looks for own in files.values()],
        LOST: [own.lost for own in files.values()],
        MOMENTS: [own.moments for own in files.values()],
        TIMING: [own.timing for own in files.values()],
    }
    parts = {
        name: [
            part
            for part in (frame.loc[~owners[name].isin(configurations)], *second[name])
            if len(part)
        ]
        for name, frame in first.items()
    }
    out = _tables(parts, cells, looks_.verdicts_of(pd.concat(parts[LOOKS], ignore_index=True)))
    if looks_.left_by_run(cells, out[LOOKS]) != set(stamp["resolved"]):
        raise ValueError("the rerun's verdicts change which cells the first run left unresolved")
    stamp["reruns"] = [*earlier, later | {"configurations": sorted(configurations)}]
    there = Path(output)
    _write_tables(out, stamp, there, spec=spec, table=table)
    del first, parts, out  # the audit rows need the memory

    rows = read_rows(here / AUDIT)
    kept = ~_cell_configurations(rows["estimate_cell"]).isin(configurations)
    old = _by_key(rows.loc[kept], "estimate_cell")
    del rows

    def audit(label: str) -> pd.DataFrame | None:
        frames = [old.pop(known[label], None), _key_audit([Path(rerun)], label)]
        present = [frame for frame in frames if frame is not None]
        return pd.concat(present, ignore_index=True) if present else None

    _write_audit(((label, audit(label)) for label in sorted(known)), there / AUDIT)


def _named(reruns: Iterable[Mapping[str, Any]]) -> list[str]:
    """Every configuration that ``reruns`` name, once for each that names it."""
    return [name for rerun in reruns for name in rerun.get("configurations") or []]


def _rerun_differences(stamp: Mapping[str, Any], timing: pd.DataFrame) -> list[str]:
    """What is wrong with the stamp's ``reruns``, if it names any."""
    reruns = stamp.get("reruns", [])
    held = set(_configurations(timing))
    out = []
    for rerun in reruns:
        if str(rerun.get("commit", "+changes")).endswith("+changes") or not rerun.get("versions"):
            out.append("a rerun names no clean commit or no versions")
        named = rerun.get("configurations") or []
        if not named or named != sorted(set(named)) or set(named) - held:
            out.append("a rerun names no configurations, or some that the record does not hold")
    if len(every := _named(reruns)) != len(set(every)):
        out.append("two reruns name one configuration")
    return out


# ------------------------------------------------------------------------------ the record test


def _by_key(
    frame: pd.DataFrame,
    cells: str | None,
    keys: Iterable[tuple[str, str, int]] | None = None,
) -> dict[tuple[str, str, int], pd.DataFrame]:
    """``frame`` split by draw key, read off its ``cells`` column or its own key columns. ``keys``
    names the ones to keep, every one by default."""
    if cells is None:
        names = [frame["design"], frame["sizes"], frame["clusters"]]
    else:
        # A cell has a row per block or look, so its name is split once.
        codes, cell_names = pd.factorize(frame[cells])
        parts = pd.Series(cell_names, dtype=object).str.rsplit("__", n=2, expand=True)
        names = [
            pd.Series(column.to_numpy()[codes], index=frame.index)
            for column in (
                parts[0].str.split("-", n=2).str[1],
                parts[1],
                parts[2].str.removeprefix("j").astype(int),
            )
        ]
    if keys is not None:  # grouping copies the frame, so drop the other keys first
        wanted = set(keys)
        mine = np.fromiter(
            ((str(d), str(s), int(c)) in wanted for d, s, c in zip(*names, strict=True)), bool
        )
        frame, names = frame.loc[mine], [name.loc[mine] for name in names]
    return {
        (str(d), str(s), int(c)): part.reset_index(drop=True)
        for (d, s, c), part in frame.groupby([n.rename(i) for i, n in enumerate(names)])
    }


def _frames_differ(left: pd.DataFrame, right: pd.DataFrame, by: list[str]) -> list[str]:
    """The columns on which two tables differ beyond rounding, matched on ``by``."""
    left, right = left.set_index(by).sort_index(), right.set_index(by).sort_index()
    if not left.index.equals(right.index):
        gap = left.index.symmetric_difference(right.index)
        return [f"{len(gap)} rows differ, e.g. {list(gap[:3])}"]
    if set(left) != set(right):
        return [f"columns differ: {sorted(set(left) ^ set(right))}"]
    out = []
    for column in left:
        a, b = left[column], right[column]
        if pd.api.types.is_float_dtype(a) or pd.api.types.is_float_dtype(b):
            digits = BOUND_DIGITS if column in BOUNDS else FIGURE_DIGITS
            same = np.isclose(
                pd.to_numeric(a).to_numpy(dtype=float, na_value=math.nan),
                pd.to_numeric(b).to_numpy(dtype=float, na_value=math.nan),
                rtol=2.0 * 10.0 ** (1 - digits), atol=1e-9, equal_nan=True,
            )  # fmt: skip
        else:
            same = (a == b).to_numpy()
        if not same.all():
            out.append(f"{column}: {int((~same).sum())} rows differ, e.g. {left.index[~same][0]}")
    return out


def record_differences(
    artifacts: Path,
    *,
    spec: designs.Spec,
    table: pd.DataFrame,
    looks: Sequence[int] = seq.LOOKS,
    keys: Sequence[tuple[str, str, int]] | None = None,
    replayed: Sequence[tuple[str, str, int]] | None = None,
) -> list[str]:
    """What a committed record holds that its moments, lost draws and gates do not reproduce.

    Each key of ``replayed`` (every one of ``keys`` by default) is replayed look by look
    (:func:`~tests.studies.few_cluster_longitudinal_looks.key_differences`) and its summary rows
    are rebuilt. Over the whole record:

    - the resolved cells must be those the looks show the first run left
      (:func:`~tests.studies.few_cluster_longitudinal_looks.left_by_run`);
    - every gated cell must have its rows, or be deferred and listed as not decided with the red
      that stands for it;
    - the summary and the timing must give the verdicts, deciding looks and draws of the looks;
    - every verdict must be :data:`SEQUENTIAL_RULE`'s reading of its row;
    - every cell's kept and lost draws must be the draws its configuration ran, each once;
    - every key must have audit rows of each cell its first draws kept;
    - the unreadable table and the floors must follow from the summary."""
    here = Path(artifacts)
    missing = [name for name in FILES if not row_parts(here / name)[0].exists()]
    if missing:
        return [f"{', '.join(missing)} missing"]
    declared = looks_.gates_of(table, spec)
    everything = list(keys or looks_.property_keys(spec, table))
    cells = looks_.study_cells(spec, table, everything)
    summary = pd.read_csv(here / PROPERTIES)
    stamp = json.loads((here / RUN).read_text())
    all_looks = read_rows(here / LOOKS)
    released = looks_.left_by_run(cells, all_looks)
    if released != set(stamp.get("resolved", ())):
        return [f"the run names other resolved cells than its looks: {sorted(released)[:3]}"]
    if loose := sorted(released - set(looks_.verdicts_of(all_looks))):
        return [f"{len(loose)} resolved cells have no verdict, e.g. {loose[:3]}"]
    gates = looks_.released_gates(declared, released)
    timing = pd.read_csv(here / TIMING)
    not_decided = pd.read_csv(here / NOT_DECIDED)
    try:
        listed = not_decided_table(cells, looks_.verdicts_of(all_looks), timing)
        _check_cells(summary, _decided_rows(cells, listed))
    except ValueError as error:
        return [str(error)]
    out = _looks_differences(all_looks, summary, timing)
    out += [f"{NOT_DECIDED}: {text}" for text in _frames_differ(not_decided, listed, ["cell"])]
    out += [
        f"the run's {name} is {stamp.get(name)}"
        for name, value in (
            ("study", spec.slug),
            ("streams", _streams(everything)),
            ("looks", list(looks)),
        )
        if stamp.get(name) != value
    ]
    if str(stamp.get("commit", "+changes")).endswith("+changes") or not stamp.get("versions"):
        out.append("the run names no clean commit or no versions")
    if stamp.get("g_bounds") != {name: str(value) for name, value in designs.G_BOUNDS.items()}:
        out.append(f"the run's g_bounds is {stamp.get('g_bounds')}")
    out += _rerun_differences(stamp, timing)
    lost = read_rows(here / LOST)
    lost = lost.assign(estimand=lost["estimand"].fillna(""))
    chosen = everything if replayed is None else list(replayed)
    moments = read_rows(here / MOMENTS)
    out += _draw_differences(moments, all_looks["cell"], lost, timing)
    split = {
        PROPERTIES: _by_key(
            summary.assign(stem=summary["cell"].str.rsplit("__", n=1).str[0]), "stem"
        ),
        LOOKS: _by_key(all_looks, "cell"),
        LOST: _by_key(lost, None) if len(lost) else {},
        MOMENTS: _by_key(moments, "cell", chosen),
        TIMING: _by_key(timing, None),
    }
    for key in chosen:
        files = looks_.KeyFiles(
            looks=split[LOOKS].get(key, all_looks.iloc[:0]),
            lost=split[LOST].get(key, lost.iloc[:0]),
            moments=split[MOMENTS].get(key, moments.iloc[:0]),
            timing=split[TIMING].get(key, timing.iloc[:0]),
        )
        wrong = looks_.key_differences(key, files, spec=spec, gates=gates, looks=looks)
        if not wrong:
            again = key_summary(files, looks=looks)
            published = split[PROPERTIES].get(key, summary.iloc[:0])
            if len(again) or len(published):  # a key can have no decided cell
                wrong = _frames_differ(
                    published.drop(columns="stem", errors="ignore"), again, ["property", "cell"]
                )
        out += [f"{designs.key_label(key)}: {text}" for text in wrong]
    verdicts = verdict_differences(summary)
    out += verdicts
    out += _audit_differences(here / AUDIT, moments.loc[moments["block"] == 0], chosen)
    del moments, split, all_looks  # the floors below need the memory and none of these
    unreadable = pd.read_csv(here / UNREADABLE)
    out += [
        f"{UNREADABLE}: {text}"
        for text in _frames_differ(unreadable, unreadable_rows(summary), ["property", "cell"])
    ]
    if verdicts:  # the floors read the verdicts
        return out
    floors = _floors(summary, listed, spec, table)
    published = pd.read_csv(here / FLOORS).astype({"shipped": "Int64"})
    if not published.equals(floors.astype(published.dtypes.to_dict())):
        out.append(f"{FLOORS} is not the summary's")
    return out


def _looks_differences(
    all_looks: pd.DataFrame, summary: pd.DataFrame, timing: pd.DataFrame
) -> list[str]:
    """Where the summary's verdicts or the timing's draws are not those of the looks. A
    configuration stops at the last look of its cells, and a cell passes when both its rows do."""
    out = []
    decided = all_looks.loc[all_looks["decision"] != seq.OPEN].set_index("cell")
    rows = summary.assign(
        cell=summary["cell"].str.rsplit("__", n=1).str[0],
        ok=summary["gated_decision"] == seq.PASS,
    ).groupby("cell")
    read = pd.DataFrame(
        {
            "ok": rows["ok"].all(),
            "first": rows["decision_look"].min(),
            "last": rows["decision_look"].max(),
        }
    ).reindex(decided.index)
    wrong = (
        (read["ok"] != (decided["decision"] == seq.PASS))
        | (read["first"] != decided["look"])
        | (read["last"] != decided["look"])
    )
    if wrong.any():
        out.append(f"{int(wrong.sum())} verdicts are not their looks', e.g. {wrong.idxmax()}")
    ran = {
        (fit, *key): int(part["look"].max())
        for key, frame in _by_key(all_looks, "cell").items()
        for fit, part in frame.groupby("fit")
    }
    names = ["fit", "design", "sizes", "clusters", "replicates"]
    spent = {tuple(row[:-1]): int(row[-1]) for row in timing[names].itertuples(index=False)}
    if gap := sorted(set(ran.items()) ^ set(spent.items())):
        out.append(f"{len(gap)} configurations ran other draws than their looks, e.g. {gap[0]}")
    return out


def _draw_differences(
    moments: pd.DataFrame, looked: pd.Series, lost: pd.DataFrame, timing: pd.DataFrame
) -> list[str]:
    """The cells, of the moments and of those ``looked`` at, whose kept and lost draws are not the
    draws ``timing`` holds for their configuration: the count, and the sums of the replicate ids and
    of their squares. A key's replay reads the same of its own cells; this reads the whole record."""
    ids = ["present", "rid1", "rid2"]
    kept = moments.groupby("cell")[ids].sum()
    kept = kept.reindex(kept.index.union(looked.unique()), fill_value=0.0)
    names = pd.Series(kept.index, index=kept.index)
    configurations = _cell_configurations(names)
    # ``<fit>-<design>-<estimand>__<sizes>__j<clusters>``
    estimands = names.str.rsplit("__", n=2).str[0].str.split("-", n=2).str[2]
    replicate = lost["replicate"].astype(float)
    gone = pd.DataFrame(
        {
            "configuration": _configurations(lost),
            "estimand": lost["estimand"],
            "present": 1.0,
            "rid1": replicate,
            "rid2": replicate**2,
        }
    )
    gone = gone.groupby(["configuration", "estimand"])[ids].sum()
    whole = pd.MultiIndex.from_arrays([configurations, [""] * len(names)])
    alone = pd.MultiIndex.from_arrays([configurations, estimands])
    n = configurations.map(timing.set_index(_configurations(timing))["replicates"]).to_numpy(float)
    want = np.column_stack([n, n * (n - 1) / 2, (n - 1) * n * (2 * n - 1) / 6])
    have = kept.to_numpy(float)
    for own in (whole, alone):
        have = have + gone.reindex(own, fill_value=0.0).to_numpy(float)
    wrong = names[~(np.round(have) == want).all(axis=1)]
    if not len(wrong):
        return []
    return [
        f"{len(wrong)} cells hold other draws than their configuration ran, e.g. {wrong.iloc[0]}"
    ]


def _audit_differences(
    path: Path, block: pd.DataFrame, keys: Sequence[tuple[str, str, int]]
) -> list[str]:
    """What the audit rows do not support of ``block``, the moments of the first draws: the cells,
    and each moment of ``keys`` recomputed from every arm row the audit rows rebuild. The file is
    read in batches and once, keeping the rows of ``keys``: S-l2's holds about 12 million rows, and a
    dataset scan reads gigabytes of them ahead."""
    by_key = _by_key(block, "cell", keys)
    mine = pa.array([cell for part in by_key.values() for cell in part["cell"]], pa.string())
    audited: set[str] = set()
    kept = []
    for part in row_parts(path):
        file = parquet.ParquetFile(part, pre_buffer=False)
        for batch in file.iter_batches(batch_size=1 << 17):
            cells = batch.column("estimate_cell")
            audited.update(cells.unique().to_pylist())
            kept.append(batch.filter(compute.is_in(cells, value_set=mine)))
    if audited != set(block["cell"]):
        gap = audited ^ set(block["cell"])
        return [f"{len(gap)} cells differ between the audit rows and block 0"]
    rows = pa.Table.from_batches(kept)
    out = []
    for key in keys:
        if key not in by_key:
            continue
        stored = by_key[key].set_index("cell").sort_index()
        own = compute.is_in(rows["estimate_cell"], value_set=pa.array(stored.index, pa.string()))
        rebuilt = designs.rebuild_rows(rows.filter(own).to_pandas())
        again = fm.from_rows(rebuilt, arms=looks_.ARM_NAMES, audit=designs.AUDIT_REPLICATES)
        # Every audit draw is block 0's, so a cell has one row.
        if sorted(again["cell"]) != list(stored.index):
            out.append(f"{designs.key_label(key)}: block 0 holds other draws than its audit rows")
            continue
        again = again.set_index("cell").sort_index()
        wrong = [
            column
            for column in stored
            if not np.allclose(
                stored[column].to_numpy(dtype=float),
                again[column].to_numpy(dtype=float),
                rtol=1e-8, atol=1e-9, equal_nan=True,
            )
        ]  # fmt: skip
        if wrong:
            out.append(f"{designs.key_label(key)}: block 0 is not its audit rows' ({wrong[:5]})")
    return out


def verdict_differences(summary: pd.DataFrame) -> list[str]:
    """The rows whose verdict is not :data:`SEQUENTIAL_RULE`'s reading of their own columns, a
    blank verdict included."""
    if blank := _blank_verdicts(summary):
        return [f"{len(blank)} rows have no verdict, e.g. {blank[:3]}"]
    wrong = []
    # In pieces, since the rows as dictionaries take several times the table's memory.
    pieces = (summary.iloc[start : start + 10_000] for start in range(0, len(summary), 10_000))
    for row in (row for piece in pieces for row in piece.to_dict("records")):
        clauses = [c for c in SEQUENTIAL_RULE.clauses if c.applies(None, row)]  # type: ignore[arg-type]
        reading = all(c.read(None, row).passed for c in clauses)  # type: ignore[arg-type]
        if not (reading == bool(row["passed"]) == bool(row["property_passed"])):
            wrong.append(row["cell"])
    return [f"{len(wrong)} rows do not read as the rule, e.g. {wrong[:3]}"] if wrong else []


# -------------------------------------------------------------------------------- the command


def main() -> None:
    """Write one study's committed record from its finished property run, or add a rerun to it."""
    import argparse

    from tests.studies import few_cluster_longitudinal_msm as msm

    specs = {"s-l2": designs.S_L2, "s-l3": msm.S_L3}
    parser = argparse.ArgumentParser(description="Combine a finished property run.")
    parser.add_argument("study", choices=sorted(specs))
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--run", type=Path, help="one directory per draw key")
    source.add_argument(
        "--rerun",
        type=Path,
        help="a later run whose configurations replace those of the committed record",
    )
    parser.add_argument(
        "--rerun-gates", type=Path, help="the rerun's gates, which defer every cell it did not run"
    )
    parser.add_argument("--gates", type=Path, required=True, help="the declared gates")
    parser.add_argument(
        "--resolution",
        type=Path,
        default=None,
        help="the output of the run's resolution, when it needed one",
    )
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    spec, table = specs[args.study], pd.read_csv(args.gates)
    if args.rerun is None:
        write_record(args.run, args.output, spec=spec, table=table, resolution=args.resolution)
        return
    if args.resolution is not None or args.rerun_gates is None:
        parser.error("a rerun takes its own gates and has no resolution")
    declared = looks_.study_cells(spec, pd.read_csv(args.rerun_gates))
    add_rerun(
        gates_path(spec).parent,
        args.rerun,
        args.output,
        spec=spec,
        table=table,
        held=frozenset(declared.loc[~declared["deferred"], "estimate_cell"]),
    )


__all__ = [
    "FAILURE_BOUND",
    "FAMILY",
    "FILES",
    "SEQUENTIAL_RULE",
    "Groups",
    "add_rerun",
    "combine",
    "floor_table",
    "gated_cells",
    "groups",
    "key_summary",
    "not_decided_table",
    "published_cells",
    "record_differences",
    "routes",
    "unreadable_rows",
    "verdict_differences",
    "write_record",
]


if __name__ == "__main__":
    main()
