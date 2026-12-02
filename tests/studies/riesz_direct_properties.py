"""Repeated-sampling properties of the ``riesz-direct`` study (R1 plan 5.3).

Draw groups, each on its own named stream (``stream_seed(record, "property_sample", law, n,
replicate)``, fit seed under ``"fit_seed"``): one per law and rung, whose draw fits every arm of
:data:`~tests.studies.riesz_direct.LAW_ARMS`, and C-invalid's own (DL-point, n = 4,000).

Each row carries the draw's representer readings beside the shared schema: the relative error
of each member's fitted representer (``representer_error_a`` for arm 1 or P-smooth,
``representer_error_b`` for arm 0 or P-cap), and the outcome-limit statistic of the gated
estimand against ``FLEX``'s declared limit (``limit_statistic``, SD units).

Verdicts (:func:`summarize_properties`):

- ``interval_calibration``: the control-variate leg (plan rev 8, 5.1;
  :func:`~tests.studies.riesz_sizing.cv_verdicts`) on the four positives, the empirical
  verdict kept beside it as ``empirical_passed``; C-invalid's control-variate interval wholly
  below the band. ``oracle_condition`` rows re-run the leg's condition on the run's rows, and
  every cell reports its control-variate ratio (at n = 1,000 and 2,000 the n trend);
- ``root_n_and_efficiency`` (DL-point, DL-mar, DL-na) and ``ladder_bias`` (DL-mtp P-smooth):
  the standardized-bias interval inside 0.25 at every rung; the shared rate rows give the
  root-n spread slope of the three arm laws;
- ``representer_level`` (summary rows, :data:`~tests.studies.riesz_direct.LEVEL_CELLS`):
  D-sieve's mean relative error plus ``2.576 sd / sqrt(R)`` below 0.20 for each DL-na arm;
  R-additive must fail it;
- ``representer_rate`` and ``outcome_limit`` (diagnostic summary rows): the least-squares slope
  of the log mean error against ``log n`` per law and member, and the mean outcome-limit
  statistic per law and rung;
- ``reported`` rows state no verdict.

Failure accounting (:data:`PROPERTY_RULES`, design review B1): ``ladder_bias`` reads the shared
bias-role rule; ``interval_calibration`` the control-variate rule, whose lost draws' ``L`` is
regenerated from their seeds (:func:`oracle_of`); ``root_n_and_efficiency`` its bias clause
alone; ``representer_level`` :func:`level_rule`; the shared rate rule covers ``root_n_rate``.
"""

from __future__ import annotations

from typing import Any, Final

import numpy as np
import pandas as pd

from tests.parallel import STUDY_JOBS
from tests.studies import riesz_direct as study
from tests.studies import riesz_sizing as sizing
from tests.studies import riesz_study_tools as tools
from tests.studies.evidence import property_failures as pf
from tests.studies.evidence import property_verdicts
from tests.studies.evidence.properties import REPLICATE_COLUMNS, payload_cell, payload_replicate
from tests.studies.evidence.property_verdicts import (
    apply_shared_verdicts,
    bias_role_rule,
    bias_role_verdicts,
    finish,
)
from tests.studies.evidence.registry import StudyRecord
from tests.studies.evidence.replication import fit_properties
from tests.studies.evidence.seeds import stream_seed

STUDY: Final = study.STUDY
PROPERTY_CELLS: Final = study.PROPERTY_CELLS
REPLICATES: Final = study.PROPERTY_REPLICATES
FAILURE_BOUND: Final = study.FAILURE_BOUND
PROPERTY_WITNESS: Final = property_verdicts.SAMPLE_WITNESS
ROW_COLUMNS: Final[tuple[str, ...]] = (
    "representer_error_a",
    "representer_error_b",
    "limit_statistic",
    *tools.ORACLE_COLUMNS,
    *tools.EDGE_COLUMNS,
)

GROUPS: Final[tuple[tuple[str, int], ...]] = (
    *((law, n) for law in study.LAWS for n in study.LADDER),
    ("invalid", study.CALIBRATION_N),
)

_Key = tuple[tuple[str, str, int, int, int, int, int]]


def _members(law: str) -> tuple[str, str]:
    return ("smooth", "cap") if law == "dl_mtp" else ("1", "0")


def _cells(group: str, n: int) -> list[tuple[str, str, str, str, str, str]]:
    """``(family, cell, role, law, arm, estimand)`` of every row a draw writes."""
    if group == "invalid":
        name = study.cell("dl_point", "C-invalid", "ate", n, "plugin_only_control")
        return [("interval_calibration", name, "control", "dl_point", "D-sieve", "ate")]
    law = group
    out = []
    gated = study.GATED[law]
    family = "ladder_bias" if law == "dl_mtp" else "root_n_and_efficiency"
    out.append((family, study.cell(law, "D-sieve", gated, n), "positive", law, "D-sieve", gated))
    if n == study.CALIBRATION_N:
        name = study.cell(law, "D-sieve", gated, n, "declared")
        out.append(("interval_calibration", name, "positive", law, "D-sieve", gated))
    if law == "dl_mtp":
        out.append(
            ("reported", study.cell(law, "D-sieve", "cap", n), "diagnostic", law, "D-sieve", "cap")
        )
    for arm in study.LAW_ARMS[law][1:]:
        out.append(("reported", study.cell(law, arm, "ate", n), "diagnostic", law, arm, "ate"))
    return out


def _label(group: str, n: int) -> str:
    return f"{group}_n{n}"


def _group(label: str) -> str:
    return label.rsplit("_n", 1)[0]


def _draw(key: _Key) -> pd.DataFrame:
    _, label, _, n, _, sample_seed, _ = key[0]
    group = _group(label)
    return study.draw("dl_point" if group == "invalid" else group, n, sample_seed)


def _cells_of(key: _Key) -> list[str]:
    _, label, _, n, _, _, _ = key[0]
    return [f"{family}/{name}" for family, name, *_ in _cells(_group(label), n)]


def _replication(key: _Key, frame: pd.DataFrame) -> list[dict[str, Any]]:
    _, label, replicate, n, requested, _, fit_seed = key[0]
    group = _group(label)
    law = "dl_point" if group == "invalid" else group
    arms = ("D-sieve",) if group == "invalid" else study.LAW_ARMS[law]
    fits = {arm: study.fit(law, arm, frame, fit_seed) for arm in arms}
    readings = {arm: study.read(law, result) for arm, result in fits.items()}
    phi = study.phi(law, frame)
    edges = {arm: tools.c1_edges(result) for arm, result in fits.items()}
    a, b = _members(law)
    rows = []
    for family, name, role, _, arm, estimand in _cells(group, n):
        result = fits[arm]
        if group == "invalid":
            reading = tools.plugin_only_row(result, estimand, study.truth(law, estimand))
        else:
            reading = tools.inference_row(
                study.estimate_of(law, result, estimand), study.truth(law, estimand), False
            )
        direct = readings[arm]
        rows.append(
            {
                "property": family,
                "cell": name,
                "role": role,
                "replicate": replicate,
                "n": n,
                "requested_replicates": requested,
                "failed_replicates": 0,
                **reading,
                "representer_error_a": direct.errors[a],
                "representer_error_b": direct.errors[b],
                "limit_statistic": direct.statistic["declared"][study.GATED[law]],
                **tools.oracle_columns(phi[estimand], study.truth(law, estimand)),
                **edges[arm],
            }
        )
    return rows


def _payloads(record: StudyRecord, replicates: int) -> list[_Key]:
    out = []
    for group, n in GROUPS:
        family = _cells(group, n)[0][0]
        for replicate in range(replicates):
            sample_seed, fit_seed = (
                stream_seed(record, stream, group, n, replicate)
                for stream in ("property_sample", "fit_seed")
            )
            out.append(
                ((family, _label(group, n), replicate, n, replicates, sample_seed, fit_seed),)
            )
    return out


def generate_property_rows(
    *, n_jobs: int = STUDY_JOBS, record: StudyRecord = STUDY, cap: int | None = None
) -> pd.DataFrame:
    """Fit every property draw and return one row per cell and draw, with its readings."""
    replicates = REPLICATES if cap is None else min(cap, REPLICATES)
    outcomes = fit_properties(
        _payloads(record, replicates),
        _replication,
        cells_of=_cells_of,
        cell_of=payload_cell,
        replicate_of=payload_replicate,
        n_jobs=n_jobs,
        draw=_draw,
    )
    rows = pd.DataFrame([row for records in outcomes for row in records])
    declared = {(f, c) for f, cells in PROPERTY_CELLS.items() for c in cells}
    written = set(zip(rows["property"], rows["cell"], strict=True))
    if written != declared:
        raise RuntimeError(f"cells {sorted(written ^ declared)} differ from the declaration")
    return rows.loc[:, [*REPLICATE_COLUMNS, *ROW_COLUMNS]]


def _extra(rows: list[dict[str, Any]], columns: Any) -> pd.DataFrame:
    frame = pd.DataFrame(rows)
    for column in columns:
        if column not in frame:
            frame[column] = np.nan
    return frame.loc[:, list(columns)]


def level_upper(values: np.ndarray) -> float:
    """The level gate's statistic: the mean relative error plus ``2.576 sd / sqrt(R)``."""
    return float(values.mean() + sizing.Z99 * values.std(ddof=1) / np.sqrt(len(values)))


def representer_rows(rows: pd.DataFrame, columns: Any) -> pd.DataFrame:
    """The level gate, the representer-error slopes and the outcome-limit means."""
    out = []
    replicates = 0
    for law in study.LAWS:
        a, b = _members(law)
        means: dict[str, list[float]] = {a: [], b: []}
        for n in study.LADDER:
            family = "ladder_bias" if law == "dl_mtp" else "root_n_and_efficiency"
            name = study.cell(law, "D-sieve", study.GATED[law], n)
            group = rows.loc[(rows["property"] == family) & (rows["cell"] == name)]
            replicates = len(group)
            for member, column in ((a, "representer_error_a"), (b, "representer_error_b")):
                means[member].append(float(group[column].mean()))
            statistic = group["limit_statistic"].to_numpy(float)
            out.append(
                {
                    "property": "outcome_limit",
                    "cell": f"{law}__D-sieve_n{n}",
                    "role": "diagnostic",
                    "replicates": replicates,
                    "mean": float(statistic.mean()),
                    "passed": True,
                }
            )
        for member in (a, b):
            slope = float(np.polyfit(np.log(study.LADDER), np.log(means[member]), 1)[0])
            out.append(
                {
                    "property": "representer_rate",
                    "cell": f"{law}__D-sieve_{member}",
                    "role": "diagnostic",
                    "slope": slope,
                    "passed": True,
                }
            )
    for arm, role in (("D-sieve", "positive"), ("R-additive", "control")):
        family = "root_n_and_efficiency" if arm == "D-sieve" else "reported"
        name = study.cell("dl_na", arm, "ate", study.CALIBRATION_N)
        group = rows.loc[(rows["property"] == family) & (rows["cell"] == name)]
        for a, column in (("1", "representer_error_a"), ("0", "representer_error_b")):
            values = group[column].to_numpy(float)
            upper = level_upper(values)
            below = upper < study.LEVEL_THRESHOLD
            out.append(
                {
                    "property": "representer_level",
                    "cell": f"dl_na__{arm}_arm{a}_n{study.CALIBRATION_N}",
                    "role": role,
                    "replicates": len(values),
                    "failed_replicates": int(group["failed_replicates"].max()),
                    "mean": float(values.mean()),
                    "upper": upper,
                    "passed": bool(below if role == "positive" else not below),
                }
            )
    extended = [*columns, *(c for c in ("mean", "upper", "slope") if c not in columns)]
    return _extra(out, extended)


def var_eff_of_cells() -> dict[str, float]:
    """Each declared cell's efficient variance."""
    out = {}
    for group, n in GROUPS:
        for _, name, _, law, _, estimand in _cells(group, n):
            out[name] = study.variance(law, estimand)
    return out


def edge_rows(rows: pd.DataFrame) -> pd.DataFrame:
    """The reported ``c1`` edge shares of every direct cell."""
    out = [
        {
            "property": "c1_edges",
            "cell": cell,
            "role": "diagnostic",
            "mean": float(group["c1_low_edge"].mean()),
            "upper": float(group["c1_high_edge"].mean()),
            "passed": True,
        }
        for cell, group in rows.groupby("cell")
    ]
    return pd.DataFrame(out)


def summarize_properties(rows: pd.DataFrame) -> pd.DataFrame:
    """Every cell's verdict (calibration on the control-variate leg, C-invalid included), the
    oracle condition, the representer summary rows and the ``c1`` edge shares.

    Every cell also reports its control-variate ratio, which at n = 1,000 and 2,000 is the
    reported n trend of the direct shortfall (plan rev 8, 5.3).
    """
    summary, rates = apply_shared_verdicts(rows, STUDY, rate_labels=("dl_point", "dl_mar", "dl_na"))
    margins = STUDY.margins
    conditions = sizing.cv_verdicts(
        summary,
        rows,
        var_eff=var_eff_of_cells(),
        seed_of=lambda cell: stream_seed(STUDY, "cv_calibration", cell),
        coverage_band=margins.calibration_coverage,
        se_band=margins.calibration_se_ratio,
    )
    ladder = summary["property"] == "root_n_and_efficiency"
    summary.loc[ladder, "passed"] = summary.loc[ladder, "bias_equivalent"]
    bias_role_verdicts(summary, families=["ladder_bias"])
    summary.loc[summary["property"] == "reported", "passed"] = True
    summary = sizing.with_extra_rows(summary, [conditions, edge_rows(rows)])
    extra = representer_rows(rows, summary.columns)
    extra["property_passed"] = None
    summary = pd.concat([summary, extra], ignore_index=True)
    return finish(summary, rates)


#: Each declared cell's draw group, rung, law and estimand, for regenerating a lost draw's ``L``.
_CELL_DRAWS: Final[dict[str, tuple[str, int, str, str]]] = {
    name: (group, n, law, estimand)
    for group, n in GROUPS
    for _, name, _, law, _, estimand in _cells(group, n)
}
#: Each representer-level row's replication cell and error column.
_LEVEL_SOURCES: Final[dict[str, tuple[str, str, str]]] = {
    f"dl_na__{arm}_arm{a}_n{study.CALIBRATION_N}": (
        "root_n_and_efficiency" if arm == "D-sieve" else "reported",
        study.cell("dl_na", arm, "ate", study.CALIBRATION_N),
        column,
    )
    for arm in ("D-sieve", "R-additive")
    for a, column in (("1", "representer_error_a"), ("0", "representer_error_b"))
}


def oracle_of(record: StudyRecord, cell: str, replicate: int) -> dict[str, float]:
    """A property draw's oracle columns for ``cell`` (``L`` and the moments of ``phi``),
    regenerated from its sample seed (no fit)."""
    group, n, law, estimand = _CELL_DRAWS[cell]
    frame = study.draw(law, n, stream_seed(record, "property_sample", group, n, replicate))
    return tools.oracle_columns(study.phi(law, frame)[estimand], study.truth(law, estimand))


def level_rule() -> pf.FamilyRule:
    """The ``representer_level`` rule of :func:`representer_rows` (design review B1): the
    positive's :func:`level_upper` below the threshold, the control's at or above it, with the
    lost draws' errors at each vertex split of the survivors' range and at their mean."""

    def sources(row: pd.Series, rows: pd.DataFrame) -> list[tuple[str, str]]:
        family, cell, _ = _LEVEL_SOURCES[str(row["cell"])]
        return [(family, cell)]

    def judge(row: pd.Series, upper: float) -> pf.Judged:
        slack = study.LEVEL_THRESHOLD - upper
        if str(row["role"]) == "positive":
            return pf.Judged(slack, bool(slack > 0.0))
        return pf.Judged(-slack, bool(slack <= 0.0))

    def read(ctx: pf.Context, row: pd.Series) -> pf.Judged:
        return judge(row, float(row["upper"]))

    def candidates(ctx: pf.Context, row: pd.Series) -> list[tuple[str, pf.Judged]]:
        family, cell, column = _LEVEL_SOURCES[str(row["cell"])]
        values = ctx.cell(family, cell)[column].to_numpy(float)
        return [
            (label, judge(row, level_upper(filled_values)))
            for label, filled_values in sizing.raw_bias_options(values, ctx.k(row))
        ]

    return pf.FamilyRule(
        families=frozenset({"representer_level"}),
        shared="representer_rows",
        clauses=(pf.Clause("representer level", "S1f", pf.every, read, candidates),),
        sources=sources,
    )


#: The failure accounting (design review B1): every family this module computes declares its
#: rule, so a lost draw is accounted on the statistic its verdict reads.
#: ``root_n_and_efficiency`` gates the bias interval alone, so its rule drops the shared
#: coverage-floor and SE-sanity clauses.
PROPERTY_RULES: Final = (
    bias_role_rule(["ladder_bias"]),
    sizing.cv_calibration_rule(var_eff=var_eff_of_cells(), oracle_of=oracle_of),
    sizing.oracle_condition_rule(
        var_eff=var_eff_of_cells(), oracle_of=oracle_of, families=("interval_calibration",)
    ),
    sizing.bias_only_rule("root_n_and_efficiency"),
    level_rule(),
)

#: The property differential's declared size (``docs/development/method-benchmarking.md``, "The
#: property differential"): each cell capped at this many replicates, on
#: :func:`differential_cells` only. Result-neutral: the study reads none of it.
DIFFERENTIAL_BUDGET: Final[int] = 800


def differential_cells() -> frozenset[str]:
    """The ``family/cell`` names the differential reads: every gated group, one reported cell.

    The summary reads every ladder cell (the shared rate rows and the representer slopes), the
    five calibration cells, and R-additive's DL-na cell at n = 4,000 (the level control); the
    other reported cells feed no verdict and are left out.
    """
    return frozenset(
        {
            *(
                f"{family}/{name}"
                for family, names in PROPERTY_CELLS.items()
                if family != "reported"
                for name in names
            ),
            f"reported/{study.cell('dl_na', 'R-additive', 'ate', study.CALIBRATION_N)}",
        }
    )


__all__ = [
    "DIFFERENTIAL_BUDGET",
    "FAILURE_BOUND",
    "PROPERTY_RULES",
    "PROPERTY_WITNESS",
    "REPLICATES",
    "differential_cells",
    "generate_property_rows",
    "summarize_properties",
]
