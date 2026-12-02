"""The property families of the X130 Part A study (``learner-assessment-point``).

Four families, each read in :func:`summarize_properties` by the declared rules of
:mod:`tests.studies._learner_assessment_rules` (X130 plan rev 32, section 5):

- ``learner_ladder`` (cell 2): one row per data set and rung, ``estimate`` = ``rho``, ``rejected``
  = the rung's two-sided 5% test. ``P-ins__top`` carries the separation rule and
  ``P-ok__scaled_top`` the arithmetic check; the other cells are recorded readings.
- ``learner_drift`` (cell 3): one row per data set, ``estimate`` = the tool's ``Delta(1/2)`` in
  SE, ``std_error`` = its 95% half-width, ``rejected`` = the interval lies beyond ``tau``. The
  ``__base`` cells hold the base fit's estimate and SE (the SE ratio printed beside the counts),
  and ``P-mis__blind_spot`` whether the record stated the blind spot (``estimate`` 1 or 0), a
  recorded declaration check: the tool sets that sentence on every path.
- ``learner_drift_tuning``: the tool's and the study code's ``Delta(1/2)`` on the same tuning
  data sets, paired by ``replicate``. The family carries the within-pipeline slope rule and its
  mutation control: the rule may pass at most 10% of 200 within-pipeline permutations of the
  tool's readings.
- ``learner_slow_status``: P-slow's direct simulation at each ``n``. Recorded; P-slow's entry
  rule (i) is printed from it.

A key is ``(family, pipeline, index, requested, stream)``, or
``(family, "P-slow", n, index, requested, stream)`` for the direct simulation, where ``requested``
is the cell's count (smaller in a smoke) and ``stream`` the seed stream (``"smoke"`` in a smoke). Each key draws its own data set from
:func:`~tests.studies.learner_assessment_point.sample_seed`, so a key's rows are a function of
the key alone and the run resumes from checkpoints.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from tests.parallel import STUDY_JOBS
from tests.studies import _learner_assessment_rules as rules
from tests.studies import learner_assessment_point as study
from tests.studies.evidence import property_failures as pf
from tests.studies.evidence import property_verdicts
from tests.studies.evidence.properties import REPLICATE_COLUMNS
from tests.studies.evidence.property_verdicts import (
    DIAGNOSTIC_ROLE,
    apply_shared_verdicts,
    finish,
)
from tests.studies.evidence.replication import fit_properties
from tests.studies.learner_assessment_point import (
    DRIFT_FAMILY,
    DRIFT_SETS,
    LADDER_FAMILY,
    LADDER_SETS,
    PROPERTY_CELLS,
    STATUS_DRAWS,
    STATUS_FAMILY,
    STUDY,
    TUNING_FAMILY,
    TUNING_SETS,
)

#: A lost fit is not expected on any family; the accounting reads any loss as a red cell.
FAILURE_BOUND = 0.0
#: The draw-level statistic the accounting reports for each lost key.
PROPERTY_WITNESS = property_verdicts.SAMPLE_WITNESS

_TRUTH = 1.25


def _row(
    family: str,
    cell: str,
    role: str,
    replicate: int,
    requested: int,
    *,
    truth: float,
    estimate: float,
    std_error: float,
    rejected: bool,
    n: int = study.N,
) -> dict[str, Any]:
    return {
        "property": family,
        "cell": cell,
        "role": role,
        "replicate": replicate,
        "n": n,
        "requested_replicates": requested,
        "failed_replicates": 0,
        "truth": truth,
        "estimate": float(estimate),
        "std_error": float(std_error),
        "covered": int(not rejected),
        "rejected": int(rejected),
    }


def _ladder_rows(
    pipeline: str, index: int, requested: int, stream: str, frame: pd.DataFrame
) -> list[dict[str, Any]]:
    sample = study.ladder_set(pipeline, index, stream, frame=frame)
    rows = []
    for name, fraction in study.RUNGS.items():
        rung = sample["rungs"][f"{fraction:g}"]
        role = "positive" if (pipeline, name) == ("P-ins", "top") else DIAGNOSTIC_ROLE
        rows.append(
            _row(
                LADDER_FAMILY,
                f"{pipeline}__{name}",
                role,
                index,
                requested,
                truth=1.0,
                estimate=rung["rho"],
                std_error=1.0,
                rejected=rung["pvalue"] < study.LEVEL,
            )
        )
    if pipeline == "P-ok":
        rows.append(
            _row(
                LADDER_FAMILY,
                "P-ok__scaled_top",
                "positive",
                index,
                requested,
                truth=1.0,
                estimate=sample["scaled_top_rho"],
                std_error=1.0,
                rejected=False,
            )
        )
    return rows


def _drift_rows(
    pipeline: str, index: int, requested: int, stream: str, frame: pd.DataFrame
) -> list[dict[str, Any]]:
    sample = study.drift_set(DRIFT_FAMILY, pipeline, index, stream, frame=frame)
    delta, half = sample["values"]["delta_0.5"], sample["values"]["halfwidth_0.5"]
    counted = study.DRIFT_SHIPS_AS == "flag" and pipeline in ("P-slow", "P-ok")
    rows = [
        _row(
            DRIFT_FAMILY,
            f"{pipeline}__delta_half",
            "positive" if counted else DIAGNOSTIC_ROLE,
            index,
            requested,
            truth=0.0,
            estimate=delta,
            std_error=half,
            rejected=study.flagged(delta, half),
        )
    ]
    if pipeline in ("P-slow", "P-ok"):
        rows.append(
            _row(
                DRIFT_FAMILY,
                f"{pipeline}__base",
                DIAGNOSTIC_ROLE,
                index,
                requested,
                truth=_TRUTH,
                estimate=sample["psi"],
                std_error=sample["se"],
                rejected=abs(sample["psi"] - _TRUTH) > 1.959963984540054 * sample["se"],
            )
        )
    if pipeline == "P-mis":
        printed = study.blind_spot_printed(sample["cannot_show"])
        rows.append(
            _row(
                DRIFT_FAMILY,
                "P-mis__blind_spot",
                DIAGNOSTIC_ROLE,
                index,
                requested,
                truth=1.0,
                estimate=float(printed),
                std_error=1.0,
                rejected=not printed,
            )
        )
    return rows


def _tuning_rows(
    pipeline: str, index: int, requested: int, stream: str, frame: pd.DataFrame
) -> list[dict[str, Any]]:
    tool = study.drift_set(TUNING_FAMILY, pipeline, index, stream, frame=frame)
    own = study.study_set(pipeline, index, stream, frame=frame)
    delta, half = tool["values"]["delta_0.5"], tool["values"]["halfwidth_0.5"]
    return [
        _row(
            TUNING_FAMILY,
            f"{pipeline}__tool",
            "positive",
            index,
            requested,
            truth=0.0,
            estimate=delta,
            std_error=half,
            rejected=study.flagged(delta, half),
        ),
        _row(
            TUNING_FAMILY,
            f"{pipeline}__study",
            DIAGNOSTIC_ROLE,
            index,
            requested,
            truth=0.0,
            estimate=own["delta"],
            std_error=own["draw_sd"] / np.sqrt(own["draws"]),
            rejected=False,
        ),
    ]


def _status_rows(
    n: int, index: int, requested: int, stream: str, frame: pd.DataFrame
) -> list[dict[str, Any]]:
    draw = study.status_draw(n, index, stream, frame=frame)
    return [
        _row(
            STATUS_FAMILY,
            f"P-slow__n{n}",
            DIAGNOSTIC_ROLE,
            index,
            requested,
            truth=_TRUTH,
            estimate=draw["psi"],
            std_error=draw["se"],
            rejected=abs(draw["psi"] - _TRUTH) > 1.959963984540054 * draw["se"],
            n=n,
        )
    ]


def _draw(key: tuple[Any, ...]) -> pd.DataFrame:
    """A key's data set, drawn outside the fit so that a draw error stops the run (F5)."""
    if key[0] == STATUS_FAMILY:
        return study.property_sample(STATUS_FAMILY, "P-slow", key[3], key[2], key[5])
    return study.property_sample(key[0], key[1], key[2], stream=key[4])


def _fit_key(key: tuple[Any, ...], frame: pd.DataFrame) -> list[dict[str, Any]]:
    family = key[0]
    if family == LADDER_FAMILY:
        return _ladder_rows(key[1], key[2], key[3], key[4], frame)
    if family == DRIFT_FAMILY:
        return _drift_rows(key[1], key[2], key[3], key[4], frame)
    if family == TUNING_FAMILY:
        return _tuning_rows(key[1], key[2], key[3], key[4], frame)
    return _status_rows(key[2], key[3], key[4], key[5], frame)


def _cells_of(key: tuple[Any, ...]) -> list[str]:
    family, pipeline = key[0], key[1]
    if family == STATUS_FAMILY:
        return [f"{family}/P-slow__n{key[2]}"]
    return [
        f"{family}/{cell}" for cell in PROPERTY_CELLS[family] if cell.split("__")[0] == pipeline
    ]


def _cell_of(key: tuple[Any, ...]) -> str:
    return _cells_of(key)[0]


def _replicate_of(key: tuple[Any, ...]) -> int:
    return int(key[-3])


def payloads(scale: float = 1.0, stream: str = study.DECLARED) -> list[tuple[Any, ...]]:
    """Every property key, family-major. A smoke passes ``scale < 1`` and ``stream=study.SMOKE``."""

    def count(declared: int) -> int:
        return max(2, round(declared * scale)) if scale < 1.0 else declared

    keys: list[tuple[Any, ...]] = []
    for family, sets in (
        (LADDER_FAMILY, LADDER_SETS),
        (DRIFT_FAMILY, DRIFT_SETS),
        (TUNING_FAMILY, TUNING_SETS),
    ):
        for pipeline, total in sets.items():
            keys += [(family, pipeline, i, count(total), stream) for i in range(count(total))]
    for n, total in STATUS_DRAWS.items():
        keys += [(STATUS_FAMILY, "P-slow", n, i, count(total), stream) for i in range(count(total))]
    return keys


def generate_property_rows(
    *, n_jobs: int = STUDY_JOBS, scale: float = 1.0, stream: str = study.DECLARED
) -> pd.DataFrame:
    """Fit every key and return one row per cell and data set.

    Parameters
    ----------
    n_jobs : int
        Worker processes.
    scale : float
        Share of every declared count to run, for a smoke; 1 is the declared run.
    stream : str
        The seed stream: :data:`~tests.studies.learner_assessment_point.DECLARED`, or ``SMOKE``
        for a smoke, which never fits a declared data set.

    Returns
    -------
    pandas.DataFrame
        The property rows.
    """
    outcomes = fit_properties(
        payloads(scale, stream),
        _fit_key,
        draw=_draw,
        cells_of=_cells_of,
        cell_of=_cell_of,
        replicate_of=_replicate_of,
        n_jobs=n_jobs,
    )
    rows = pd.DataFrame([row for records in outcomes for row in records])
    for family, declared in PROPERTY_CELLS.items():
        cells = set(rows.loc[rows["property"] == family, "cell"])
        if cells != set(declared):
            raise RuntimeError(f"{family} cells {sorted(cells ^ set(declared))} differ")
    return rows.loc[:, list(REPLICATE_COLUMNS)]


# ---- the verdicts -----------------------------------------------------------------------------


def _cell(rows: pd.DataFrame, family: str, cell: str) -> pd.DataFrame:
    selected = rows.loc[(rows["property"] == family) & (rows["cell"] == cell)]
    return selected.sort_values("replicate")


def separation_holds(rows: pd.DataFrame) -> bool:
    """Cell 2's rule on the committed rows."""
    ok = _cell(rows, LADDER_FAMILY, "P-ok__top")
    ins = _cell(rows, LADDER_FAMILY, "P-ins__top")

    def upward(cell: pd.DataFrame) -> int:
        return int(((cell["rejected"] == 1) & (cell["estimate"] > 1.0)).sum())

    return rules.separation(upward(ok), len(ok), upward(ins), len(ins))


def scaled_holds(rows: pd.DataFrame) -> bool:
    """Cell 2's arithmetic check on the committed rows."""
    top = _cell(rows, LADDER_FAMILY, "P-ok__top")
    scaled = _cell(rows, LADDER_FAMILY, "P-ok__scaled_top")
    if top.empty or list(top["replicate"]) != list(scaled["replicate"]):
        return False
    return rules.scaled_matches(top["estimate"], scaled["estimate"], study.cells.SE_SCALE)


def _paired(rows: pd.DataFrame) -> tuple[list[float], list[float], list[str]]:
    tool: list[float] = []
    own: list[float] = []
    groups: list[str] = []
    for pipeline in TUNING_SETS:
        left = _cell(rows, TUNING_FAMILY, f"{pipeline}__tool").set_index("replicate")["estimate"]
        right = _cell(rows, TUNING_FAMILY, f"{pipeline}__study").set_index("replicate")["estimate"]
        joined = pd.concat([left, right], axis=1, join="inner")
        tool += list(joined.iloc[:, 0])
        own += list(joined.iloc[:, 1])
        groups += [pipeline] * len(joined)
    return tool, own, groups


def slope_readings(rows: pd.DataFrame) -> dict[str, float | bool]:
    """The within-pipeline slope of the tool's ``Delta(1/2)`` on the study code's, and its control.

    ``passed`` is the rule; ``permuted_share`` is the share of within-pipeline permutations of the
    tool's readings that the rule passes, which must be at most ``PERMUTED_PASS_MAX``.
    """
    tool, own, groups = _paired(rows)
    if len(tool) < len(TUNING_SETS) + 3:
        nan = float("nan")
        return {"slope": nan, "lower": nan, "upper": nan, "passed": False, "permuted_share": nan}
    reading = dict(rules.slope_rule(tool, own, groups))
    reading["permuted_share"] = rules.permuted_pass_share(tool, own, groups)
    return reading


def drift_counts(rows: pd.DataFrame) -> dict[str, int]:
    """Cell 3's flag counts by pipeline at ``tau``."""
    return {
        pipeline: int(_cell(rows, DRIFT_FAMILY, f"{pipeline}__delta_half")["rejected"].sum())
        for pipeline in DRIFT_SETS
    }


def summarize_properties(rows: pd.DataFrame) -> pd.DataFrame:
    """Each cell's verdict: the declared rules on their cells, recorded readings elsewhere."""
    summary, rates = apply_shared_verdicts(rows, STUDY, rate_labels=())
    summary["passed"] = True

    def mark(family: str, cell: str, passed: bool) -> None:
        where = (summary["property"] == family) & (summary["cell"] == cell)
        summary.loc[where, "passed"] = bool(passed)

    mark(LADDER_FAMILY, "P-ins__top", separation_holds(rows))
    mark(LADDER_FAMILY, "P-ok__scaled_top", scaled_holds(rows))
    if study.DRIFT_SHIPS_AS == "flag":
        counts = drift_counts(rows)
        verdicts = rules.drift_rules(counts["P-slow"], counts["P-ok"])
        mark(DRIFT_FAMILY, "P-slow__delta_half", bool(verdicts["P-slow"]))
        mark(DRIFT_FAMILY, "P-ok__delta_half", bool(verdicts["P-ok"]))
    reading = slope_readings(rows)
    slope = bool(reading["passed"]) and float(reading["permuted_share"]) <= rules.PERMUTED_PASS_MAX
    for pipeline in TUNING_SETS:
        mark(TUNING_FAMILY, f"{pipeline}__tool", slope)
    return finish(summary, rates)


# ---- the declared rules of the failure accounting --------------------------------------------


def _verdict_read(ctx: Any, row: pd.Series) -> pf.Judged:
    passed = bool(row["passed"])
    return pf.Judged(0.0 if passed else -1.0, passed)


def _reads(*cells: tuple[str, str]) -> pf.Reads:
    return lambda ctx, row: list(cells)


def _rules() -> tuple[pf.FamilyRule, ...]:
    # Not accountable (rev 3 section 2): each gated row reads a rule across cells (a pair of
    # Clopper-Pearson intervals, an exact arithmetic identity, a paired slope), and a lost data
    # set has no candidate value the study can defend, so a row whose cells lost one is red at
    # any bound. ``FAILURE_BOUND`` is 0 in any case.
    ladder = pf.FamilyRule(
        families=frozenset({LADDER_FAMILY}),
        shared="summarize_properties",
        clauses=(
            pf.unaccountable_clause(
                "separation of P-ins from P-ok at the top rung",
                statistic="two Clopper-Pearson rejection intervals and a floor",
                read=_verdict_read,
                applies=pf.cells("P-ins__top"),
                reads=_reads((LADDER_FAMILY, "P-ok__top"), (LADDER_FAMILY, "P-ins__top")),
            ),
            pf.unaccountable_clause(
                "scaled-SE arithmetic",
                statistic="an exact identity at rounding",
                read=_verdict_read,
                applies=pf.cells("P-ok__scaled_top"),
                reads=_reads((LADDER_FAMILY, "P-ok__top"), (LADDER_FAMILY, "P-ok__scaled_top")),
            ),
        ),
    )
    tuning_cells = tuple(
        (TUNING_FAMILY, f"{pipeline}__{reader}")
        for pipeline in TUNING_SETS
        for reader in ("tool", "study")
    )
    tuning = pf.FamilyRule(
        families=frozenset({TUNING_FAMILY}),
        shared="summarize_properties",
        clauses=(
            pf.unaccountable_clause(
                "within-pipeline slope of the tool's Delta(1/2) on the study code's",
                statistic="a least-squares slope interval and a permutation share",
                read=_verdict_read,
                applies=pf.cells(*(f"{pipeline}__tool" for pipeline in TUNING_SETS)),
                reads=_reads(*tuning_cells),
            ),
        ),
    )
    return (ladder, tuning)


#: The failure accounting's declared rules.
PROPERTY_RULES = _rules()


__all__ = [
    "FAILURE_BOUND",
    "PROPERTY_RULES",
    "PROPERTY_WITNESS",
    "drift_counts",
    "generate_property_rows",
    "payloads",
    "scaled_holds",
    "separation_holds",
    "slope_readings",
    "summarize_properties",
]
