"""The property families of the X130 Part B study (``learner-assessment-dose``).

Six families, each read in :func:`summarize_properties` by the declared rules of
:mod:`tests.studies._learner_assessment_dose_rules` (X130 plan-B rev B3, section 5.3). Every
row's ``rejected`` is the tool's flag on that data set, and ``estimate`` the reading behind it:

- ``dose_coverage`` (B1): the coverage test's global p-value on Q-ok and Q-drop, with Q-drop's
  intercept-only (C1) and restricted (C2) bases on the same PITs, and the balance check's
  largest ``|z|`` on both (B2's readings of B1's fits, printed).
- ``dose_balance`` (B2): the balance check's largest ``|z|`` on the three classifier-route
  pipelines, and Q-ratio-mis with ``H`` on ``W_g`` alone (C4).
- ``dose_oracle``: the oracle's p-value (coverage) or flag (balance) per data set, with the
  mutated tests C3, C5 and C6.
- ``dose_ladder`` (B3 to B5): ``rho`` at each rung with its two-sided 5% test; Q-ok's scaled top
  rung (G5'); Q-ok-M's drift and overfit-gap readings (printed).
- ``dose_drift`` (B3): the drift check's ``Delta(1/2)`` and the base fit. Recorded.
- ``dose_status``: each pipeline's direct simulation. Recorded.

A key is ``(family, pipeline, index, requested, stream)``; an oracle key's ``pipeline`` is
``"<law>/<test>"`` and a status key's is ``"<pipeline>/<n>"``. Each key draws its own data set
from :func:`~tests.studies.learner_assessment_dose.sample_seed`, so a key's rows are a function
of the key alone and the run resumes from checkpoints.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import pandas as pd

from tests.parallel import STUDY_JOBS
from tests.studies import _learner_assessment_dose_laws as laws
from tests.studies import _learner_assessment_dose_rules as rules
from tests.studies import learner_assessment_dose as study
from tests.studies.evidence import property_failures as pf
from tests.studies.evidence import property_verdicts
from tests.studies.evidence.properties import REPLICATE_COLUMNS, PropertyCell
from tests.studies.evidence.property_verdicts import (
    DIAGNOSTIC_ROLE,
    apply_shared_verdicts,
    finish,
)
from tests.studies.evidence.replication import fit_properties
from tests.studies.learner_assessment_dose import (
    BALANCE_FAMILY,
    BALANCE_SETS,
    COVERAGE_FAMILY,
    COVERAGE_SETS,
    DRIFT_FAMILY,
    DRIFT_SETS,
    LADDER_FAMILY,
    LADDER_PAIRS,
    LADDER_SETS,
    ORACLE_FAMILY,
    ORACLE_SETS,
    PROPERTY_CELLS,
    STATUS_DRAWS,
    STATUS_FAMILY,
    STUDY,
)

#: A lost fit is not expected on any family; the accounting reads any loss as a red cell.
FAILURE_BOUND = 0.0
#: The draw-level statistic the accounting reports for each lost key.
PROPERTY_WITNESS = property_verdicts.SAMPLE_WITNESS
_Z = 1.959963984540054


def role_of(family: str, cell: str) -> str:
    """A cell's role: ``positive`` where a declared rule reads it, the diagnostic role elsewhere.

    The row builders and :func:`declared_cells` both read it, so the two cannot disagree.
    """
    pipeline, name = cell.split("__", 1)
    # Both sides of a ladder pair are read by its rule, as Q-ok's coverage and Q-ratio-ok's
    # balance are by G2 and G4.
    gated = {pipeline for pair in LADDER_PAIRS.values() for pipeline in pair}
    if family == ORACLE_FAMILY:
        return "positive"
    if family == COVERAGE_FAMILY:
        return DIAGNOSTIC_ROLE if name == "balance" else "positive"
    if family == BALANCE_FAMILY:
        return DIAGNOSTIC_ROLE if pipeline == "Q-ratio-int" else "positive"
    if family == LADDER_FAMILY:
        if cell == "Q-ok__scaled_top" or (pipeline in gated and name == "top"):
            return "positive"
        return DIAGNOSTIC_ROLE
    return DIAGNOSTIC_ROLE


def _row(
    family: str,
    cell: str,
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
        "role": role_of(family, cell),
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


def _coverage_rows(
    pipeline: str, index: int, requested: int, stream: str, frame: pd.DataFrame
) -> list[dict[str, Any]]:
    sample = study.coverage_set(pipeline, index, stream, frame=frame)
    balance = sample["balance"]

    def row(cell: str, estimate: float, rejected: bool) -> dict[str, Any]:
        return _row(
            COVERAGE_FAMILY,
            f"{pipeline}__{cell}",
            index,
            requested,
            truth=0.0,
            estimate=estimate,
            std_error=1.0,
            rejected=rejected,
        )

    rows = [
        row("coverage", sample["pvalue"], sample["flagged"]),
        row("balance", balance["max_abs_z"], balance["flagged"]),
    ]
    if pipeline == "Q-drop":
        rows += [
            row(
                "intercept",
                float(sample["intercept_flagged"]),
                sample["intercept_flagged"],
            ),
            row(
                "restricted",
                float(sample["restricted_flagged"]),
                sample["restricted_flagged"],
            ),
        ]
    return rows


def _balance_rows(
    pipeline: str, index: int, requested: int, stream: str, frame: pd.DataFrame
) -> list[dict[str, Any]]:
    sample = study.balance_set(pipeline, index, stream, frame=frame)
    balance = sample["balance"]
    rows = [
        _row(
            BALANCE_FAMILY,
            f"{pipeline}__balance",
            index,
            requested,
            truth=0.0,
            estimate=balance["max_abs_z"],
            std_error=balance["critical"],
            rejected=balance["flagged"],
        )
    ]
    if pipeline == "Q-ratio-mis":
        rows.append(
            _row(
                BALANCE_FAMILY,
                "Q-ratio-mis__narrow",
                index,
                requested,
                truth=0.0,
                estimate=float(sample["narrow_flagged"]),
                std_error=1.0,
                rejected=sample["narrow_flagged"],
            )
        )
    return rows


def _oracle_rows(
    which: str, index: int, requested: int, stream: str, frame: pd.DataFrame | None
) -> list[dict[str, Any]]:
    law, test = which.split("/")
    sample = study.oracle_set(law, test, index, stream)

    def row(cell: str, rejected: bool, estimate: float | None = None) -> dict[str, Any]:
        return _row(
            ORACLE_FAMILY,
            f"{law}__{cell}",
            index,
            requested,
            truth=0.0,
            estimate=float(rejected) if estimate is None else estimate,
            std_error=1.0,
            rejected=rejected,
        )

    if test == "coverage":
        rows = [row("coverage", sample["rejected"], sample["pvalue"])]
        if law == "D1-C":
            rows.append(row("coverage_all_rows", sample["all_rows_rejected"]))
        return rows
    if law == "D1-C":
        return [
            row("balance", sample["flagged"]),
            row("balance_rows", sample["row_sandwich_flagged"]),
        ]
    return [
        row("balance", sample["flagged"]),
        row("balance_right_at_a", sample["right_at_a_flagged"]),
    ]


def _ladder_rows(
    pipeline: str, index: int, requested: int, stream: str, frame: pd.DataFrame
) -> list[dict[str, Any]]:
    sample = study.ladder_set(pipeline, index, stream, frame=frame)
    rows = []
    for name, fraction in study.rungs_of(pipeline).items():
        rung = sample["rungs"][f"{fraction:g}"]
        rows.append(
            _row(
                LADDER_FAMILY,
                f"{pipeline}__{name}",
                index,
                requested,
                truth=1.0,
                estimate=rung["rho"],
                std_error=1.0,
                rejected=rung["pvalue"] < study.LEVEL,
            )
        )
    if pipeline == "Q-ok":
        rows.append(
            _row(
                LADDER_FAMILY,
                "Q-ok__scaled_top",
                index,
                requested,
                truth=1.0,
                estimate=sample["scaled_top_rho"],
                std_error=1.0,
                rejected=False,
            )
        )
    if pipeline == "Q-ok-M":
        extra = sample["extra"]
        rows += [
            _row(
                LADDER_FAMILY,
                "Q-ok-M__drift",
                index,
                requested,
                truth=0.0,
                estimate=extra["delta_half"],
                std_error=extra["halfwidth_half"],
                rejected=bool(extra["drift_flagged"]),
            ),
            _row(
                LADDER_FAMILY,
                "Q-ok-M__overfit_refused",
                index,
                requested,
                truth=1.0,
                estimate=float(extra["overfit_refused"]),
                std_error=1.0,
                rejected=not extra["overfit_refused"],
            ),
        ]
    return rows


def _drift_rows(
    pipeline: str, index: int, requested: int, stream: str, frame: pd.DataFrame
) -> list[dict[str, Any]]:
    sample = study.drift_set(pipeline, index, stream, frame=frame)
    delta = sample["values"].get("delta_0.5", float("nan"))
    half = sample["values"].get("halfwidth_0.5", float("nan"))
    truth = laws.truth(laws.PIPELINES[pipeline].law)
    return [
        _row(
            DRIFT_FAMILY,
            f"{pipeline}__delta_half",
            index,
            requested,
            truth=0.0,
            estimate=delta,
            std_error=half,
            rejected=bool(sample["flagged"]),
        ),
        _row(
            DRIFT_FAMILY,
            f"{pipeline}__base",
            index,
            requested,
            truth=truth,
            estimate=sample["psi"],
            std_error=sample["se"],
            rejected=abs(sample["psi"] - truth) > _Z * sample["se"],
        ),
    ]


def _status_rows(
    which: str, index: int, requested: int, stream: str, frame: pd.DataFrame
) -> list[dict[str, Any]]:
    pipeline, size = which.split("/")
    n = int(size)
    draw = study.status_draw(pipeline, n, index, stream, frame=frame)
    truth = laws.truth(laws.PIPELINES[pipeline].law)
    return [
        _row(
            STATUS_FAMILY,
            f"{pipeline}__n{n}",
            index,
            requested,
            truth=truth,
            estimate=draw["psi"],
            std_error=draw["se"],
            rejected=abs(draw["psi"] - truth) > _Z * draw["se"],
            n=n,
        )
    ]


_FITS: dict[str, Callable[..., list[dict[str, Any]]]] = {
    COVERAGE_FAMILY: _coverage_rows,
    BALANCE_FAMILY: _balance_rows,
    ORACLE_FAMILY: _oracle_rows,
    LADDER_FAMILY: _ladder_rows,
    DRIFT_FAMILY: _drift_rows,
    STATUS_FAMILY: _status_rows,
}


def _draw(key: tuple[Any, ...]) -> pd.DataFrame | None:
    """A key's data set, drawn outside the fit so that a draw error stops the run.

    An oracle key fits nothing and draws inside its cell, so it has no frame here.
    """
    family, pipeline, index, _, stream = key
    if family == ORACLE_FAMILY:
        return None
    if family == STATUS_FAMILY:
        name, size = pipeline.split("/")
        return study.property_sample(family, name, index, int(size), stream)
    return study.property_sample(family, pipeline, index, stream=stream)


def _fit_key(key: tuple[Any, ...], frame: pd.DataFrame | None) -> list[dict[str, Any]]:
    family, pipeline, index, requested, stream = key
    return _FITS[family](pipeline, index, requested, stream, frame)


def _cells_of(key: tuple[Any, ...]) -> list[str]:
    family, pipeline = key[0], key[1]
    if family == STATUS_FAMILY:
        name, size = pipeline.split("/")
        return [f"{family}/{name}__n{size}"]
    if family == ORACLE_FAMILY:
        law, test = pipeline.split("/")
        return [
            f"{family}/{cell}"
            for cell in PROPERTY_CELLS[family]
            if cell.split("__")[0] == law and cell.split("__")[1].startswith(test)
        ]
    return [
        f"{family}/{cell}" for cell in PROPERTY_CELLS[family] if cell.split("__")[0] == pipeline
    ]


def _cell_of(key: tuple[Any, ...]) -> str:
    return _cells_of(key)[0]


def _replicate_of(key: tuple[Any, ...]) -> int:
    return int(key[2])


def payloads(scale: float = 1.0, stream: str = study.DECLARED) -> list[tuple[Any, ...]]:
    """Every property key, family-major. A smoke passes ``scale < 1`` and ``stream=study.SMOKE``."""

    def count(declared: int) -> int:
        return max(2, round(declared * scale)) if scale < 1.0 else declared

    keys: list[tuple[Any, ...]] = []
    for family, sets in (
        (COVERAGE_FAMILY, COVERAGE_SETS),
        (BALANCE_FAMILY, BALANCE_SETS),
        (LADDER_FAMILY, LADDER_SETS),
        (DRIFT_FAMILY, DRIFT_SETS),
    ):
        for pipeline, total in sets.items():
            keys += [(family, pipeline, i, count(total), stream) for i in range(count(total))]
    for (law, test), total in ORACLE_SETS.items():
        keys += [
            (ORACLE_FAMILY, f"{law}/{test}", i, count(total), stream) for i in range(count(total))
        ]
    for (pipeline, n), total in STATUS_DRAWS.items():
        keys += [
            (STATUS_FAMILY, f"{pipeline}/{n}", i, count(total), stream) for i in range(count(total))
        ]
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
        The seed stream: :data:`~tests.studies.learner_assessment_dose.DECLARED`, or ``SMOKE``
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


def declared_cells() -> tuple[PropertyCell, ...]:
    """Every cell, with its role, its size and its declared count of data sets.

    The property differential (:mod:`tests.canonical.property_differential`) builds synthetic
    rows from these while the study has no committed rows. A cell's ``dgp`` names its law
    only: no cell is fitted from it.
    """
    counts: dict[str, int] = {}
    sizes: dict[str, int] = {}
    for key in payloads():
        for name in _cells_of(key):
            counts[name] = counts.get(name, 0) + 1
            sizes[name] = int(key[1].split("/")[1]) if key[0] == STATUS_FAMILY else study.N
    out = []
    for name, count in counts.items():
        family, cell = name.split("/", 1)
        out.append(
            PropertyCell(
                property=family,
                cell=cell,
                dgp=study.LAW,
                outcome_learner=lambda: None,
                treatment_learner=lambda: None,
                n=sizes[name],
                replicates=count,
                seed=study.SEED,
                role=role_of(family, cell),
                estimand="rejection_rate",
            )
        )
    return tuple(out)


# ---- the verdicts -----------------------------------------------------------------------------


def _cell(rows: pd.DataFrame, family: str, cell: str) -> pd.DataFrame:
    selected = rows.loc[(rows["property"] == family) & (rows["cell"] == cell)]
    return selected.sort_values("replicate")


def _count(rows: pd.DataFrame, family: str, cell: str) -> tuple[int, int]:
    selected = _cell(rows, family, cell)
    return int(selected["rejected"].sum()), len(selected)


def _upward(rows: pd.DataFrame, cell: str) -> tuple[int, int]:
    selected = _cell(rows, LADDER_FAMILY, cell)
    return int(((selected["rejected"] == 1) & (selected["estimate"] > 1.0)).sum()), len(selected)


def rule_verdicts(rows: pd.DataFrame) -> dict[str, bool]:
    """Each gated rule and control on the committed rows, ``True`` when it holds as declared.

    A gated-to-fail control holds when the mutated reading fails its rule.
    """
    valid = _count(rows, COVERAGE_FAMILY, "Q-ok__coverage")
    ratio_ok = _count(rows, BALANCE_FAMILY, "Q-ratio-ok__balance")
    verdicts = {
        "G1": rules.two_sided_level(_count(rows, ORACLE_FAMILY, "D1__coverage")[0]),
        "G3": rules.one_sided_level(_count(rows, ORACLE_FAMILY, "D1__balance")[0]),
        "G7": rules.two_sided_level(_count(rows, ORACLE_FAMILY, "D1-C__coverage")[0]),
        "G8": rules.one_sided_level(_count(rows, ORACLE_FAMILY, "D1-C__balance")[0]),
        "C3": rules.exceeds_level(_count(rows, ORACLE_FAMILY, "D1__balance_right_at_a")[0]),
        "C5": rules.exceeds_level(_count(rows, ORACLE_FAMILY, "D1-C__coverage_all_rows")[0]),
        "C6": rules.exceeds_level(_count(rows, ORACLE_FAMILY, "D1-C__balance_rows")[0]),
        "G2": rules.detects(*valid, *_count(rows, COVERAGE_FAMILY, "Q-drop__coverage")),
        "C1": not rules.detects(*valid, *_count(rows, COVERAGE_FAMILY, "Q-drop__intercept")),
        "C2": not rules.detects(*valid, *_count(rows, COVERAGE_FAMILY, "Q-drop__restricted")),
        "G4": rules.detects(*ratio_ok, *_count(rows, BALANCE_FAMILY, "Q-ratio-mis__balance")),
        "C4": not rules.detects(*ratio_ok, *_count(rows, BALANCE_FAMILY, "Q-ratio-mis__narrow")),
        "G5'": scaled_holds(rows),
    }
    for rule, (ok, ins) in LADDER_PAIRS.items():
        verdicts[rule] = rules.separates(
            *_upward(rows, f"{ok}__top"), *_upward(rows, f"{ins}__top")
        )
    return verdicts


def scaled_holds(rows: pd.DataFrame) -> bool:
    """G5' on the committed rows."""
    top = _cell(rows, LADDER_FAMILY, "Q-ok__top")
    scaled = _cell(rows, LADDER_FAMILY, "Q-ok__scaled_top")
    if top.empty or list(top["replicate"]) != list(scaled["replicate"]):
        return False
    return rules.scaled_matches(top["estimate"], scaled["estimate"], study.cells.SE_SCALE)


#: The cell each rule's verdict is written on.
RULE_CELLS: dict[str, tuple[str, str]] = {
    "G1": (ORACLE_FAMILY, "D1__coverage"),
    "G3": (ORACLE_FAMILY, "D1__balance"),
    "G7": (ORACLE_FAMILY, "D1-C__coverage"),
    "G8": (ORACLE_FAMILY, "D1-C__balance"),
    "C3": (ORACLE_FAMILY, "D1__balance_right_at_a"),
    "C5": (ORACLE_FAMILY, "D1-C__coverage_all_rows"),
    "C6": (ORACLE_FAMILY, "D1-C__balance_rows"),
    "G2": (COVERAGE_FAMILY, "Q-drop__coverage"),
    "C1": (COVERAGE_FAMILY, "Q-drop__intercept"),
    "C2": (COVERAGE_FAMILY, "Q-drop__restricted"),
    "G4": (BALANCE_FAMILY, "Q-ratio-mis__balance"),
    "C4": (BALANCE_FAMILY, "Q-ratio-mis__narrow"),
    "G5'": (LADDER_FAMILY, "Q-ok__scaled_top"),
    **{rule: (LADDER_FAMILY, f"{ins}__top") for rule, (_, ins) in LADDER_PAIRS.items()},
}


def summarize_properties(rows: pd.DataFrame) -> pd.DataFrame:
    """Each cell's verdict: the declared rules on their cells, recorded readings elsewhere."""
    summary, rates = apply_shared_verdicts(rows, STUDY, rate_labels=())
    summary["passed"] = True
    verdicts = rule_verdicts(rows)
    for rule, (family, cell) in RULE_CELLS.items():
        where = (summary["property"] == family) & (summary["cell"] == cell)
        summary.loc[where, "passed"] = bool(verdicts[rule])
    return finish(summary, rates)


# ---- the declared rules of the failure accounting --------------------------------------------


def _verdict_read(ctx: Any, row: pd.Series) -> pf.Judged:
    passed = bool(row["passed"])
    return pf.Judged(0.0 if passed else -1.0, passed)


def _reads(*cells: tuple[str, str]) -> pf.Reads:
    return lambda ctx, row: list(cells)


def _rules() -> tuple[pf.FamilyRule, ...]:
    # Not accountable: each gated row reads a rule across cells (a binomial count against a
    # declared range, a pair of Clopper-Pearson intervals, an exact identity), and a lost data
    # set has no candidate value the study can defend, so a row whose cells lost one is red at
    # any bound. ``FAILURE_BOUND`` is 0 in any case.
    by_family: dict[str, list[Any]] = {}
    for rule, (family, cell) in RULE_CELLS.items():
        reads: list[tuple[str, str]] = [(family, cell)]
        if rule in LADDER_PAIRS:
            reads.insert(0, (LADDER_FAMILY, f"{LADDER_PAIRS[rule][0]}__top"))
        elif rule in ("G2", "C1", "C2"):
            reads.insert(0, (COVERAGE_FAMILY, "Q-ok__coverage"))
        elif rule in ("G4", "C4"):
            reads.insert(0, (BALANCE_FAMILY, "Q-ratio-ok__balance"))
        elif rule == "G5'":
            reads.insert(0, (LADDER_FAMILY, "Q-ok__top"))
        by_family.setdefault(family, []).append(
            pf.unaccountable_clause(
                f"{rule} on {cell}",
                statistic="a binomial count or a pair of Clopper-Pearson intervals",
                read=_verdict_read,
                applies=pf.cells(cell),
                reads=_reads(*reads),
            )
        )
    return tuple(
        pf.FamilyRule(
            families=frozenset({family}), shared="summarize_properties", clauses=tuple(clauses)
        )
        for family, clauses in by_family.items()
    )


#: The failure accounting's declared rules.
PROPERTY_RULES = _rules()


__all__ = [
    "FAILURE_BOUND",
    "PROPERTY_RULES",
    "PROPERTY_WITNESS",
    "RULE_CELLS",
    "declared_cells",
    "generate_property_rows",
    "payloads",
    "role_of",
    "rule_verdicts",
    "scaled_holds",
    "summarize_properties",
]
