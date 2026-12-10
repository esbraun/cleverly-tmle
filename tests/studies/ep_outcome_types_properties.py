"""The property families of the ``ep-outcome-types`` study, and their verdicts.

Every group of :data:`tests.studies.ep_outcome_types.GROUPS` is one draw per replication:

- ``oracle_comparison`` (groups (A) and (C)): one row per replicate and estimator, the paired
  log ISE ratio against the oracle.  The EP row at 4,000 is a positive gate (upper bound below
  ``log 1.5``), and on a rescue law EP at each wrong learner too; the T-learner at a wrong
  learner is a control (lower bound above ``log 1.5``); the other rows are diagnostic.  Each
  law adds a growth row per EP estimator (upper bound of the 1k-to-4k change below
  ``log 1.25``), the offset learner's reported, not gated;
- ``oracle_hessian`` (group (C)): 1 when the oracle's Hessian is positive definite at its
  solution, else 0 (diagnostic).  A replicate with a 0 is excluded from every comparison of
  its group, and a gated row is red when its group excluded more than ``floor(0.01 R)``;
- ``nuisance_error``: the L2 errors of ``mu`` and ``pi``, their product, and on (C) the share
  of outcome predictions clipped at the floor (diagnostic);
- ``bias`` (group (B)): each EP coefficient's standardized bias inside ``+-0.25``, on the
  spline GLM and on the rescue learner, and the plug-in's ``W3`` on the rescue learner wholly
  outside it (control); ``diagnostic``: the plug-in's unmoved intercept and ``W1``, and the
  paired EP-minus-TMLE differences.
"""

from __future__ import annotations

import math
from typing import Any

import pandas as pd

from tests.parallel import STUDY_JOBS
from tests.studies import conditional_projection as projection
from tests.studies import ep_outcome_types as study
from tests.studies.ep_cate_properties import ORACLE_COLUMNS, _oracle_read, comparison_verdicts
from tests.studies.evidence import property_failures as pf
from tests.studies.evidence import property_verdicts
from tests.studies.evidence.properties import REPLICATE_COLUMNS, control_row
from tests.studies.evidence.property_verdicts import (
    apply_shared_verdicts,
    bias_role_rule,
    bias_role_verdicts,
    finish,
)
from tests.studies.evidence.replication import fit_properties, splat_draw, splat_drawn
from tests.studies.evidence.seeds import stream_seed

STUDY = study.STUDY
PROPERTY_CELLS = study.PROPERTY_CELLS
FAILURE_BOUND = study.FAILURE_BOUND
PROPERTY_WITNESS = property_verdicts.SAMPLE_WITNESS
STREAM = "property_sample"

__all__ = [
    "FAILURE_BOUND",
    "ORACLE_COLUMNS",
    "PROPERTY_RULES",
    "PROPERTY_WITNESS",
    "generate_property_rows",
    "generate_shard_rows",
    "shard_checkpoints",
    "shard_payloads",
    "summarize_properties",
]


def _draw(label: str, replicate: int) -> Any:
    group = study.GROUP_BY_LABEL[label]
    return study.draw_from_seed(label, group.n, stream_seed(STUDY, STREAM, label, replicate))


def _row(
    family: str,
    cell: str,
    role: str,
    group: Any,
    replicate: int,
    value: float,
    *,
    truth: float = 0.0,
) -> dict[str, Any]:
    return control_row(
        property_name=family,
        cell=cell,
        replicate=replicate,
        n=group.n,
        requested=group.replicates,
        truth=truth,
        estimate=float(value),
        standard_error=1.0,
        critical=projection.CRITICAL,
        role=role,
    )


def oracle_values(group: Any, fitted: dict[str, Any]) -> dict[str, float]:
    """Each ``oracle_comparison`` cell's log ISE ratio in one replicate."""
    ensemble = fitted["ensemble"]
    out = {f"{group.label}__ep": math.log(ensemble["ep"] / ensemble["oracle"])}
    out[f"{group.label}__t_learner"] = math.log(ensemble["t_learner"] / ensemble["oracle"])
    if "dr_learner" in ensemble:
        out[f"{group.label}__dr_learner"] = math.log(ensemble["dr_learner"] / ensemble["oracle"])
    for learner in study.learners_of(group)[1:]:
        wrong = fitted[learner]
        out[f"{group.label}__ep_{learner}"] = math.log(wrong["ep"] / wrong["oracle"])
        out[f"{group.label}__t_{learner}"] = math.log(wrong["t_learner"] / wrong["oracle"])
    return out


def _fixed_rows(group: Any, replicate: int, frame: pd.DataFrame) -> list[dict[str, Any]]:
    fitted = study.fit_fixed(frame, replicate)
    truth = study.fixed_truth()
    roles = study.fixed_roles()
    rows = []
    for term in projection.TERMS:
        label = projection.TERM_LABELS[term]
        for estimator, prefix in (
            ("ep", study.FIXED_LABEL),
            ("ep_rescue", f"{study.FIXED_LABEL}_rescue"),
            ("plug_in_rescue", f"{study.FIXED_LABEL}_plug_in"),
        ):
            cell = f"{prefix}_{label}"
            family, role = roles[cell]
            rows.append(
                _row(
                    family, cell, role, group, replicate, fitted[estimator][term], truth=truth[term]
                )
            )
        cell = f"{study.FIXED_LABEL}_{label}__ep_minus_tmle"
        family, role = roles[cell]
        rows.append(
            _row(family, cell, role, group, replicate, fitted["ep"][term] - fitted["tmle"][term])
        )
    return rows


def _replicate(label: str, replicate: int, drawn: Any) -> list[dict[str, Any]]:
    group = study.GROUP_BY_LABEL[label]
    frame, _ = drawn
    if group.kind == "fixed":
        return _fixed_rows(group, replicate, frame)
    law = study.LAW_BY_LABEL[group.law]
    fitted = study.fit_replicate(law, group.n, frame, replicate)
    roles = study.oracle_cells(group)
    rows = [
        _row(study.ORACLE, cell, roles[cell], group, replicate, value)
        for cell, value in oracle_values(group, fitted).items()
    ]
    for cell in study.hessian_cells(group):
        rows.append(
            _row(
                study.HESSIAN,
                cell,
                property_verdicts.DIAGNOSTIC_ROLE,
                group,
                replicate,
                fitted["ensemble"]["oracle_pd"],
            )
        )
    for learner in study.learners_of(group):
        errors = fitted[learner]
        values = {
            "mu_l2": errors["mu_l2"],
            "pi_l2": errors["pi_l2"],
            "product": errors["mu_l2"] * errors["pi_l2"],
        }
        if "clipped" in errors:
            values["clipped"] = errors["clipped"]
        for name, value in values.items():
            rows.append(
                _row(
                    study.NUISANCE,
                    f"{group.label}__{learner}_{name}",
                    property_verdicts.DIAGNOSTIC_ROLE,
                    group,
                    replicate,
                    value,
                )
            )
    return rows


def _cells_of(key: tuple[str, int]) -> list[str]:
    cells = study.group_cells(study.GROUP_BY_LABEL[key[0]])
    return [f"{family}/{cell}" for family, names in cells.items() for cell in names]


def payloads(budget: int | None = None) -> list[tuple[str, int]]:
    return [
        (group.label, index)
        for group in study.GROUPS
        for index in range(group.replicates if budget is None else min(budget, group.replicates))
    ]


def shard_payloads(shard: tuple[int, int], budget: int | None = None) -> list[tuple[str, int]]:
    """Shard ``(index, total)`` of the run: the ``index``-th contiguous replicate block of every
    group, so each shard carries its share of every group's cost.

    Raises
    ------
    ValueError
        When ``shard`` is not one of ``1/k`` to ``k/k``.
    """
    index, total = shard
    if not 1 <= index <= total:
        raise ValueError(f"shard {index}/{total} is not one of 1/{total} to {total}/{total}")
    out = []
    for label, replicate in payloads(budget):
        group = study.GROUP_BY_LABEL[label]
        count = group.replicates if budget is None else min(budget, group.replicates)
        if replicate * total // count == index - 1:
            out.append((label, replicate))
    return out


def _fit(keys: list[tuple[str, int]], n_jobs: int) -> list[Any]:
    return fit_properties(
        keys,
        splat_drawn(_replicate),
        draw=splat_draw(_draw),
        cells_of=_cells_of,
        cell_of=lambda key: f"group/{key[0]}",
        replicate_of=lambda key: key[1],
        n_jobs=n_jobs,
        seed_of=lambda key: stream_seed(STUDY, STREAM, key[0], key[1]),
    )


def generate_shard_rows(
    shard: tuple[int, int], *, n_jobs: int = STUDY_JOBS, budget: int | None = None
) -> pd.DataFrame:
    """Fit one shard's property replications (:func:`shard_payloads`), for a split run."""
    outcomes = _fit(shard_payloads(shard, budget), n_jobs)
    return pd.DataFrame([row for records in outcomes for row in records])


def shard_checkpoints(
    shard: tuple[int, int] | None, budget: int | None = None
) -> list[tuple[str, str, int]]:
    """The ``(label, cell, replicate)`` of every property checkpoint of one shard, or the run."""
    keys = payloads(budget) if shard is None else shard_payloads(shard, budget)
    return [("properties", f"group/{label}", replicate) for label, replicate in keys]


def generate_property_rows(*, n_jobs: int = STUDY_JOBS, budget: int | None = None) -> pd.DataFrame:
    """Fit every property replication; ``budget`` caps each group for a pre-run check."""
    outcomes = _fit(payloads(budget), n_jobs)
    rows = pd.DataFrame([row for records in outcomes for row in records])
    if budget is not None:
        rows["requested_replicates"] = rows["requested_replicates"].clip(upper=budget)
    declared = {(family, cell) for family, cells in PROPERTY_CELLS.items() for cell in cells}
    found = set(zip(rows["property"], rows["cell"], strict=True))
    if found != declared:
        raise RuntimeError(f"cells {sorted(found ^ declared)} differ from the declaration")
    return rows.loc[:, list(REPLICATE_COLUMNS)]


# ---------------------------------------------------------------- the verdicts


def margin_of(cell: str) -> tuple[float, str]:
    for learner in ("offset", "misspecified"):
        if cell.endswith(f"__t_{learner}"):
            return study.RESCUE_MARGIN, "above"
        if cell.endswith(f"__ep_{learner}"):
            return study.RESCUE_MARGIN, "below"
    return study.THM5_MARGIN, "below"


def excluded_replicates(rows: pd.DataFrame) -> dict[str, set[int]]:
    """Group label -> the replicates whose oracle Hessian was not PD."""
    hessian = rows.loc[(rows["property"] == study.HESSIAN) & (rows["estimate"] < 0.5)]
    out: dict[str, set[int]] = {}
    for cell, replicate in zip(hessian["cell"], hessian["replicate"], strict=True):
        out.setdefault(str(cell).split("__", 1)[0], set()).add(int(replicate))
    return out


def oracle_verdicts(summary: pd.DataFrame, rows: pd.DataFrame) -> list[dict[str, Any]]:
    """The comparisons without (C)'s non-PD replicates, and the growth rows."""
    allowed = {
        group.label: pf.allowed(FAILURE_BOUND, group.replicates)
        for group in study.GROUPS
        if group.kind != "fixed"
    }
    return comparison_verdicts(
        summary,
        rows,
        margin_of=margin_of,
        growth=study.growth_rows(),
        excluded=excluded_replicates(rows),
        allowed=allowed,
        reported=study.REPORTED_GROWTH_CELLS,
    )


def summarize_properties(rows: pd.DataFrame) -> pd.DataFrame:
    """The shared summary, (B)'s bias rows, the oracle comparisons and the growth rows."""
    summary, rates = apply_shared_verdicts(rows, STUDY, rate_labels=())
    for family in (study.NUISANCE, study.HESSIAN, study.DIAGNOSTIC):
        summary.loc[summary["property"] == family, "passed"] = True
    bias_role_verdicts(summary, families=(study.BIAS,))
    growth = oracle_verdicts(summary, rows)
    return finish(summary, [*rates, *growth])


def growth_sources(row: pd.Series, rows: pd.DataFrame) -> list[tuple[str, str]]:
    """The cells an ``oracle_comparison`` summary row reads: its own, or a growth row's two."""
    cell = str(row["cell"])
    if not cell.endswith("_growth"):
        return [(str(row["property"]), cell)]
    label, estimator = cell.removesuffix("_growth").split("__")
    law = study.LAW_BY_LABEL[label]
    return [(study.ORACLE, f"{study.group_label(label, n)}__{estimator}") for n in law.gated_n]


def _oracle_rule() -> pf.FamilyRule:
    # Not accountable, as in ep-cate and ep-crr: a lost replicate of an ISE comparison has no
    # candidate value.  The oracle's non-PD Hessians are recorded rows, excluded and bounded
    # by the verdict itself.
    return pf.FamilyRule(
        families=frozenset({study.ORACLE}),
        shared="oracle_verdicts",
        clauses=(
            pf.unaccountable_clause(
                "oracle comparison bound",
                statistic="one-sided mean bound",
                read=_oracle_read,
                applies=pf.roles("positive", "control"),
            ),
        ),
        sources=growth_sources,
    )


PROPERTY_RULES = (_oracle_rule(), bias_role_rule((study.BIAS,)))
