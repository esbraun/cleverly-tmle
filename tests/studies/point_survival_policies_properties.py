"""Property families of ``point-treatment-survival-policies``.

==========================  ===============================================================
family                      cells, replications and size
==========================  ===============================================================
``interval_calibration``    ``policy_t5`` (the known policy against the natural course at
                            visit 5) and ``mtp_t5`` (the modified treatment policy against
                            the natural course at visit 5); 1,600 each at n = 2,000, with the
                            two derived controls of each
==========================  ===============================================================

The positive cells fit the saturated cell means for every nuisance, which are correct on these
finite laws, so the mechanism and the ratio numerator are estimated.  Each efficiency bound is
the exact standard deviation of the efficient influence function, summed over the law's
support: for the natural course and the MTP the treatment mechanism is part of the parameter,
and the bound carries its term.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import norm

from cleverly.longitudinal import LTMLE
from cleverly.utils.parallel import map_parallel
from tests.parallel import STUDY_JOBS
from tests.studies import canonical_point_survival_policies as study
from tests.studies import point_survival_common as common
from tests.studies.evidence import property_verdicts
from tests.studies.evidence.properties import REPLICATE_COLUMNS, PropertyCell, replicate_row
from tests.studies.evidence.property_verdicts import (
    apply_shared_verdicts,
    calibration_controls,
    calibration_derived,
    calibration_verdicts,
    finish,
)
from tests.studies.evidence.replication import fit_properties
from tests.studies.evidence.seeds import stream_seed

STUDY = study.STUDY
CALIBRATION_N = 2_000
CALIBRATION_REPLICATES = 1_600
CALIBRATION_LABELS = ("policy_t5", "mtp_t5")
SCENARIO_OF = {"policy_t5": "policy", "mtp_t5": "mtp"}
EFFICIENCY_RATIO_BAND = (0.90, 1.10)
SHRUNKEN_SE_FACTOR = 0.70
CRITICAL = float(norm.ppf(1.0 - STUDY.margins.alpha / 2.0))
ESTIMAND = {
    label: common.contrast_name(study.PLAN[scenario], study.REFERENCE, 5)
    for label, scenario in SCENARIO_OF.items()
}


def _targets(label: str) -> list[common.Target]:
    scenario = SCENARIO_OF[label]
    natural = common.Target(-1.0, "mtp", lambda a: a, 5)
    if scenario == "policy":
        return [common.Target(1.0, "policy", common.known_policy, 5), natural]
    return [common.Target(1.0, "mtp", common.minus_one, 5), natural]


def efficiency_bound(label: str) -> float:
    """The exact efficiency bound of a label's contrast, as a standard deviation."""
    return common.efficiency_sd(study.SCENARIOS[SCENARIO_OF[label]], _targets(label))


#: Pinned from :func:`efficiency_bound`; the design test recomputes them.
EFFICIENCY_SD: dict[str, float] = {"policy_t5": 0.30868872551941806, "mtp_t5": 0.4088910040631876}


def fit_label(label: str, frame: pd.DataFrame) -> Any:
    scenario = SCENARIO_OF[label]
    law = study.SCENARIOS[scenario]
    return LTMLE(
        study.REGIMENS[scenario],
        reference=study.REFERENCE,
        n_folds=1,
        simultaneous=False,
        max_iter=100,
        tol=1e-10,
        random_state=0,
        outcome_learner=common.CellMeans("policy", law),
        pseudo_learner=common.CellMeans("policy", law),
        treatment_learner=common.CellProbabilities(),
        censoring_learner=common.CellMeans("retention", law),
    ).fit(law.container(frame))


FIT_SETS: tuple[tuple[str, str, str, int, int, str], ...] = tuple(
    (
        "interval_calibration",
        label,
        "both_correct",
        CALIBRATION_N,
        CALIBRATION_REPLICATES,
        label,
    )
    for label in CALIBRATION_LABELS
)


def _seed(family: str, label: str, replicate: int) -> int:
    return stream_seed(STUDY, "property_sample", family, label, replicate)


class DeclaredLaw:
    """The law a declared cell reads, with its exact truths.

    Parameters
    ----------
    label : str
        A calibration label.
    """

    def __init__(self, label: str) -> None:
        self.label = label
        self.name = f"point_survival_policies__{label}"

    def truth(self) -> dict[str, float]:
        return dict(study.TRUTH[SCENARIO_OF[self.label]])


def declared_cells() -> tuple[PropertyCell, ...]:
    """Every sampled cell, with the law it reads, its estimand, its size and its stream."""
    return tuple(
        PropertyCell(
            property="interval_calibration",
            cell=f"{label}__{cell}",
            dgp=DeclaredLaw(label),
            outcome_learner=lambda: None,
            treatment_learner=lambda: None,
            n=CALIBRATION_N,
            replicates=CALIBRATION_REPLICATES,
            seed=_seed("interval_calibration", label, 0),
            role=role,
            estimand=ESTIMAND[label],
        )
        for label in CALIBRATION_LABELS
        for cell, role in (
            ("correctly_specified", "positive"),
            ("shrunken_se_control", "control"),
            ("noise_control", "control"),
        )
    )


#: The calibration positive arm of each label to the controls derived from it.
DERIVED_CELLS = calibration_derived(CALIBRATION_LABELS)

_Payload = tuple[str, str, str, int, int, int, str]
_Key = tuple[_Payload]


def _draw(key: _Key) -> pd.DataFrame:
    """The sample a key fits, a function of the key alone."""
    family, stream, _, replicate, n, _, label = key[0]
    return study.SCENARIOS[SCENARIO_OF[label]].draw(n, _seed(family, stream, replicate))


def _cells_of(key: _Key) -> list[str]:
    """The ``family/cell`` names the fit set's row and derived controls fill."""
    family, _, _, _, _, _, label = key[0]
    name = f"{family}/{label}__correctly_specified"
    return [name, *DERIVED_CELLS[name]]


def _cell_of(key: _Key) -> str:
    return f"{key[0][0]}/{key[0][1]}"


def _replicate_of(key: _Key) -> int:
    return key[0][3]


def _fit_set_rows(payload: _Payload) -> list[dict[str, Any]]:
    """The rows of a payload, drawn and fitted in one call, for the failure probe."""
    return _fit_drawn(payload, _draw((payload,)))


def _fit_key(key: _Key, frame: pd.DataFrame) -> list[dict[str, Any]]:
    return _fit_drawn(key[0], frame)


def _fit_drawn(payload: _Payload, frame: pd.DataFrame) -> list[dict[str, Any]]:
    family, _, _, replicate, n, requested, label = payload
    scenario = SCENARIO_OF[label]
    result = fit_label(label, frame)
    return [
        replicate_row(
            property_name=family,
            cell=f"{label}__correctly_specified",
            role="positive",
            replicate=replicate,
            n=n,
            requested=requested,
            truth=study.TRUTH[scenario][ESTIMAND[label]],
            estimate=result[ESTIMAND[label]],
            alpha=STUDY.margins.alpha,
        )
    ]


def _payloads(budget: int | None) -> list[_Key]:
    out: list[_Key] = []
    for family, stream, configuration, n, replicates, label in FIT_SETS:
        requested = replicates if budget is None else budget
        out.extend(
            ((family, stream, configuration, r, n, requested, label),) for r in range(requested)
        )
    return out


#: The share of a cell's requested replications that the accounting lets a run lose, declared
#: for the study's next property run (RM39b2 rev 3 section 6, confirmed 2026-10-14).  Up to
#: ``floor(0.01 R)`` lost replicates are judged by the worst case of each clause; one more is
#: ``bound exceeded``.
FAILURE_BOUND = 0.01

#: The draw-level statistic the accounting reports for each lost replicate (rev 3 D3'f).
PROPERTY_WITNESS = property_verdicts.SAMPLE_WITNESS


def generate_property_rows(*, n_jobs: int = STUDY_JOBS, budget: int | None = None) -> pd.DataFrame:
    """Fit every property replication; ``budget`` caps each fit set for a pre-run check."""
    outcomes = fit_properties(
        _payloads(budget),
        _fit_key,
        cells_of=_cells_of,
        cell_of=_cell_of,
        replicate_of=_replicate_of,
        n_jobs=n_jobs,
        draw=_draw,
        derived=DERIVED_CELLS,
    )
    rows = pd.DataFrame([row for result in outcomes for row in result])
    rows = pd.concat(
        [
            rows,
            calibration_controls(
                rows,
                STUDY,
                labels=CALIBRATION_LABELS,
                efficiency_bounds=EFFICIENCY_SD,
                calibration_n=CALIBRATION_N,
                shrunken_se_factor=SHRUNKEN_SE_FACTOR,
                critical=CRITICAL,
            ),
        ],
        ignore_index=True,
    )
    return rows.loc[:, list(REPLICATE_COLUMNS)].sort_values(
        ["property", "cell", "replicate"], ignore_index=True
    )


def failure_probe(draws: int, *, n_jobs: int = 1, start: int = 0) -> dict[str, int]:
    """Failed fits per fit set over streams ``start`` to ``start + draws - 1``."""
    payloads = [
        ((family, stream, configuration, r, n, draws, label),)
        for family, stream, configuration, n, _, label in FIT_SETS
        for r in range(start, start + draws)
    ]
    outcomes = map_parallel(_probe_one, payloads, n_jobs=n_jobs)
    counts = {f"{family}/{stream}": 0 for family, stream, *_ in FIT_SETS}
    for (payload,), failed in zip(payloads, outcomes, strict=True):
        counts[f"{payload[0]}/{payload[1]}"] += int(failed)
    return counts


def _probe_one(payload: tuple[str, str, str, int, int, int, str]) -> bool:
    try:
        rows = _fit_set_rows(payload)
    except Exception:
        return True
    return not all(np.isfinite(row["estimate"]) and np.isfinite(row["std_error"]) for row in rows)


def summarize_properties(rows: pd.DataFrame) -> pd.DataFrame:
    """The shared verdicts and the study's own declared rules."""
    summary, rates = apply_shared_verdicts(
        rows, STUDY, rate_labels=(), efficiency_bounds=EFFICIENCY_SD
    )
    calibration_verdicts(summary, margins=STUDY.margins, efficiency_band=EFFICIENCY_RATIO_BAND)
    return finish(summary, rates)


#: The failure accounting's declared rules (RM39b2 rev 3, D3'a).  The calibration rule takes
#: this study's efficiency band as an explicit argument (D3'd).
PROPERTY_RULES = (property_verdicts.calibration_rule(efficiency_band=EFFICIENCY_RATIO_BAND),)
