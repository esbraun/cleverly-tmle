"""Repeated-sampling properties of ``mediation-incremental`` (plan X5 5.4).

One key is one draw, and its fit writes every row that draw serves:

- ``calibration``: the truth cell on ``S`` or ``S0``; the law's 11 ``interval_calibration``
  positives (five blocks, six effects), from which the shared controls are derived;
- ``robustness``: one robustness cell on ``S`` or ``S0``; its six effect rows, gated or read by
  :func:`~tests.studies.mediation_incremental.robustness_role`.  The ``b3`` cell's fit also
  writes the ``targeting_necessity`` pairs: its untargeted plug-in on the same fits;
- ``g_tilt``: ``g1`` on its own stream (``x5i-gtilt``); the shipped fit's six rows, a reading,
  and M12's untilted re-targeting of the same fits, whose ``te[0.5]`` row is the control
  (``g_targeting_necessity``);
- ``type_i``: the truth cell on a null law; ``power``: the truth cell on ``S`` or ``S0``.

Every fit uses the study's correctly specified learners
(:func:`~tests.studies._mediation_incremental_law.learners`), with a robustness cell's declared
wrong versions in place of their correct ones.

A draw's sample seed is ``stream_seed(record, stream, law, cell, replicate)`` on the stream
:data:`~tests.studies.mediation_incremental.STREAMS` names for its group, and its fit seed the
same labels under ``"<stream>-fit"``.  A replication that refuses (a loop left unsolved at its
pass cap) is not redrawn; the failure accounting applies at :data:`FAILURE_BOUND`.  A cell and
its second arm are one key, so a draw either refuses is lost to both.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import norm

from tests.parallel import STUDY_JOBS
from tests.studies import _mediation_incremental_law as law
from tests.studies import _mediation_static_law as static
from tests.studies import mediation_incremental as study
from tests.studies import mediation_incremental_sizing as sizing
from tests.studies.evidence import property_verdicts
from tests.studies.evidence.inference import clopper_pearson
from tests.studies.evidence.properties import (
    REPLICATE_COLUMNS,
    PropertyCell,
    control_row,
    replicate_row,
    summary_interval,
)
from tests.studies.evidence.property_verdicts import (
    apply_shared_verdicts,
    calibration_controls,
    calibration_derived,
    calibration_reading_verdicts,
    calibration_verdicts,
    finish,
    necessity_verdicts,
    reported_verdicts,
    signed_bias_rule,
    signed_bias_verdicts,
)
from tests.studies.evidence.registry import StudyRecord
from tests.studies.evidence.replication import fit_properties

STUDY = study.STUDY
PROPERTY_CELLS = study.PROPERTY_CELLS
FAILURE_BOUND = study.FAILURE_BOUND
PROPERTY_WITNESS = property_verdicts.SAMPLE_WITNESS
SHRUNKEN_SE_FACTOR = 0.70
CRITICAL = float(norm.ppf(1.0 - STUDY.margins.alpha / 2.0))
ROBUSTNESS = "mediation_robustness"
READING = "mediation_robustness_reading"
G_TILT = "g_targeting_necessity"
G_TILT_READING = "g_targeting_necessity_reading"
#: The families whose controls are read on their declared side (a must-fail cell, M12).
SIGNED = (ROBUSTNESS, G_TILT)
DIAGNOSTIC = property_verdicts.DIAGNOSTIC_ROLE
#: The calibration rows publish their ratio to the exact efficiency bound as a reading, with
#: no band, as the static study's do.
EFFICIENCY_COLUMNS_ARE_READINGS = True
#: The shared targeting-displacement threshold, in the targeted arm's empirical SD.
TARGETING_DISPLACEMENT = 0.25

DERIVED_CELLS = calibration_derived(study.CALIBRATION_LABELS, positive_suffix=study.POSITIVE)

TARGETING_NECESSITY = property_verdicts.Necessity(
    family="targeting_necessity",
    labels=study.NECESSITY_LABELS,
    arms=("targeted", "untargeted"),
    column="targeting_displacement",
    threshold=TARGETING_DISPLACEMENT,
)

#: One draw: ``(group, law, cell, replicate, n, requested, sample seed, fit seed)``.
_Key = tuple[tuple[str, str, str, int, int, int, int, int]]

GROUP_STREAMS = {
    "calibration": "calibration",
    "robustness": "robustness",
    "g_tilt": "g_targeting",
    "type_i": "type_i",
    "power": "power",
    "reading": "calibration_reading",
}


def replicates_of(name: str, cell: str) -> int:
    """The declared draws of one robustness cell."""
    if cell in study.CONSISTENT[name]:
        return study.CONSISTENT_REPLICATES
    return study.ROBUSTNESS_REPLICATES


def _group(
    record: StudyRecord, group: str, name: str, cell: str, n: int, replicates: int
) -> list[_Key]:
    stream = study.STREAMS[GROUP_STREAMS[group]]
    out = []
    for replicate in range(replicates):
        sample = study.stream_seed(record, stream, name, cell, replicate)
        fit = study.stream_seed(record, f"{stream}-fit", name, cell, replicate) % (2**31)
        out.append(((group, name, cell, replicate, n, replicates, sample, fit),))
    return out


def payloads(record: StudyRecord = STUDY, cap: int | None = None) -> list[_Key]:
    """Every property draw of ``record``; ``cap`` bounds each group's draws for a smoke."""

    def count(declared: int) -> int:
        return declared if cap is None else min(cap, declared)

    out: list[_Key] = []
    for name in study.LAWS:
        out += _group(
            record, "calibration", name, "truth", study.N, count(study.CALIBRATION_REPLICATES)
        )
    for name in study.LAWS:
        for cell in study.CELLS[name]:
            out += _group(
                record, "robustness", name, cell, study.N, count(replicates_of(name, cell))
            )
    for name in study.LAWS:
        out += _group(
            record, "g_tilt", name, study.G_TILT_CELL, study.N, count(study.G_TARGETING_REPLICATES)
        )
    for name in study.TYPE_I:
        out += _group(record, "type_i", name, "truth", study.N, count(study.NULL_REPLICATES))
    for name in study.POWER:
        out += _group(record, "power", name, "truth", study.N, count(study.POWER_REPLICATES))
    out += _group(
        record,
        "reading",
        "S",
        "truth",
        study.CALIBRATION_READING_N,
        count(study.CALIBRATION_READING_REPLICATES),
    )
    return out


def _robustness_family(role: str) -> str:
    return ROBUSTNESS if role != DIAGNOSTIC else READING


def _g_tilt_family(role: str) -> str:
    return G_TILT if role != DIAGNOSTIC else G_TILT_READING


def _cells_of(key: _Key) -> list[str]:
    """Every ``property/cell`` one draw writes, derived controls included."""
    group, name, cell, *_ = key[0]
    if group == "calibration":
        cells = [f"interval_calibration/{label}__{study.POSITIVE}" for label in study.labels(name)]
        return [*cells, *(c for base in cells for c in DERIVED_CELLS[base])]
    if group == "robustness":
        out = [
            f"{_robustness_family(study.robustness_role(name, cell, effect))}/"
            f"{study.robustness_cell(name, cell, effect)}"
            for effect in study.EFFECT_LABELS
        ]
        if cell == study.NECESSITY_CELL:
            for effect in study.necessity_effects(name):
                label = f"{name}_{study.EFFECT_SHORT[effect]}"
                out += [
                    f"targeting_necessity/{label}__targeted",
                    f"targeting_necessity/{label}__untargeted",
                ]
        return out
    if group == "g_tilt":
        control = study.CONTROLS[name][study.G_TILT_CONTROL]
        return [
            *(
                f"{_g_tilt_family(study.g_tilt_role(name, arm, effect))}/"
                f"{study.g_tilt_cell(name, arm, effect)}"
                for arm in study.G_TILT_ARMS
                for effect in study.EFFECT_LABELS
            ),
            f"{G_TILT_READING}/{study.g_tilt_cell(name, 'displacement', control)}",
        ]
    if group == "reading":
        return [
            f"{study.CALIBRATION_READING}/{label}__{study.S_READING}"
            for label in study.labels(name)
        ]
    if group == "type_i":
        return [
            f"type_i_error/{name}_{study.EFFECT_SHORT[effect]}__sharp_null"
            for effect in study.TYPE_I[name]
        ]
    return [
        f"power/{name}_{study.EFFECT_SHORT[effect]}__alternative" for effect in study.POWER[name]
    ]


def _replicate_of(key: _Key) -> int:
    return int(key[0][3])


def _cell_of(key: _Key) -> str:
    group, name, cell, _, n, _, _, _ = key[0]
    return f"{group}/{name}/{cell}/{n}"


def _draw(key: _Key) -> pd.DataFrame:
    _, name, _, _, n, _, sample, _ = key[0]
    return law.LAWS[name].draw(n, sample)


def _row(
    family: str, cell: str, role: str, key: _Key, truth: float, estimate: Any
) -> dict[str, Any]:
    _, _, _, replicate, n, requested, _, _ = key[0]
    return replicate_row(
        property_name=family,
        cell=cell,
        role=role,
        replicate=replicate,
        n=n,
        requested=requested,
        truth=truth,
        estimate=estimate,
        alpha=STUDY.margins.alpha,
    )


def _bias_row(
    family: str, cell: str, role: str, key: _Key, truth: float, value: float, scale: float
) -> dict[str, Any]:
    _, _, _, replicate, n, requested, _, _ = key[0]
    return control_row(
        property_name=family,
        cell=cell,
        replicate=replicate,
        n=n,
        requested=requested,
        truth=truth,
        estimate=float(value),
        standard_error=float(scale),
        critical=CRITICAL,
        role=role,
    )


def _second_arm(result: Any, estimator: Any, **kwargs: Any) -> dict[str, tuple[float, float]]:
    """A second estimator's effects on the fit's own initial fits: label to (estimate, SE)."""
    targeting = law.retarget(result, estimator, **kwargs)
    estimates, errors = law.readings(targeting)
    names = (*law.block_names(), *law.effect_names())
    out = dict(zip(names, zip(estimates.tolist(), errors.tolist(), strict=True), strict=True))
    return {label: out[engine] for label, engine in study.EFFECT_ENGINE.items()}


def _replication(key: _Key, frame: pd.DataFrame) -> list[dict[str, Any]]:
    group, name, cell, _, _, _, _, seed = key[0]
    model = law.LAWS[name]
    truths = study.truths(name)
    n = key[0][4]
    # Every fit takes the bound 5 / (sqrt(n) log n) at its own n (the n = 8000 readings).
    estimator = law.engine(model, cell, seed=seed, bound=law.bound_at(n))
    result = estimator.fit(static.mediation_data(model, frame))
    rows: list[dict[str, Any]] = []
    if group == "calibration":
        for label in study.labels(name):
            engine = study.ENGINE[label[len(name) + 1 :]]
            rows.append(
                _row(
                    "interval_calibration",
                    f"{label}__{study.POSITIVE}",
                    "positive",
                    key,
                    truths[engine],
                    result[engine],
                )
            )
        return rows
    if group == "robustness":
        for effect in study.EFFECT_LABELS:
            engine = study.EFFECT_ENGINE[effect]
            role = study.robustness_role(name, cell, effect)
            rows.append(
                _row(
                    _robustness_family(role),
                    study.robustness_cell(name, cell, effect),
                    role,
                    key,
                    truths[engine],
                    result[engine],
                )
            )
        if cell == study.NECESSITY_CELL:
            plug_in = _second_arm(result, estimator, targeted=False)
            for effect in study.necessity_effects(name):
                engine = study.EFFECT_ENGINE[effect]
                label = f"{name}_{study.EFFECT_SHORT[effect]}"
                rows.append(
                    _row(
                        "targeting_necessity",
                        f"{label}__targeted",
                        "positive",
                        key,
                        truths[engine],
                        result[engine],
                    )
                )
                rows.append(
                    _bias_row(
                        "targeting_necessity",
                        f"{label}__untargeted",
                        "control",
                        key,
                        truths[engine],
                        plug_in[effect][0],
                        result[engine].std_error,
                    )
                )
        return rows
    if group == "g_tilt":
        untilted = _second_arm(result, estimator, mutation="no_g_tilt")
        for effect in study.EFFECT_LABELS:
            engine = study.EFFECT_ENGINE[effect]
            role = study.g_tilt_role(name, "tilted", effect)
            rows.append(
                _row(
                    _g_tilt_family(role),
                    study.g_tilt_cell(name, "tilted", effect),
                    role,
                    key,
                    truths[engine],
                    result[engine],
                )
            )
        for effect in study.EFFECT_LABELS:
            engine = study.EFFECT_ENGINE[effect]
            role = study.g_tilt_role(name, "untilted", effect)
            value, error = untilted[effect]
            rows.append(
                _bias_row(
                    _g_tilt_family(role),
                    study.g_tilt_cell(name, "untilted", effect),
                    role,
                    key,
                    truths[engine],
                    value,
                    error,
                )
            )
        # m3 of design review ipsi-1: the paired displacement the tilt removes, untilted minus
        # tilted, on the control's effect; a reading with the tilted fit's SE as its scale.
        control = study.CONTROLS[name][study.G_TILT_CONTROL]
        engine = study.EFFECT_ENGINE[control]
        rows.append(
            _bias_row(
                G_TILT_READING,
                study.g_tilt_cell(name, "displacement", control),
                DIAGNOSTIC,
                key,
                0.0,
                untilted[control][0] - float(result[engine].psi),
                result[engine].std_error,
            )
        )
        return rows
    if group == "reading":
        for label in study.labels(name):
            engine = study.ENGINE[label[len(name) + 1 :]]
            rows.append(
                _row(
                    study.CALIBRATION_READING,
                    f"{label}__{study.S_READING}",
                    DIAGNOSTIC,
                    key,
                    truths[engine],
                    result[engine],
                )
            )
        return rows
    family, suffix, effects = (
        ("type_i_error", "sharp_null", study.TYPE_I[name])
        if group == "type_i"
        else ("power", "alternative", study.POWER[name])
    )
    return [
        _row(
            family,
            f"{name}_{study.EFFECT_SHORT[effect]}__{suffix}",
            "positive",
            key,
            truths[study.EFFECT_ENGINE[effect]],
            result[study.EFFECT_ENGINE[effect]],
        )
        for effect in effects
    ]


def generate_property_rows(
    *, n_jobs: int = STUDY_JOBS, record: StudyRecord = STUDY, budget: int | None = None
) -> pd.DataFrame:
    """Fit every property draw and return one row per cell and replication.

    ``record`` and ``budget`` (each group's draws, at most) exist for a smoke on a throwaway
    record; the declared run passes neither.
    """
    keys = payloads(record, budget)
    outcomes = fit_properties(
        keys,
        _replication,
        cells_of=_cells_of,
        cell_of=_cell_of,
        replicate_of=_replicate_of,
        n_jobs=n_jobs,
        draw=_draw,
        derived=DERIVED_CELLS,
    )
    rows = pd.DataFrame([row for records in outcomes for row in records])
    positives = set(rows.loc[rows["property"] == "interval_calibration", "cell"])
    controls = calibration_controls(
        rows,
        record,
        labels=tuple(
            label for label in study.CALIBRATION_LABELS if f"{label}__{study.POSITIVE}" in positives
        ),
        efficiency_bounds=study.EFFICIENCY_BOUNDS,
        calibration_n=study.N,
        shrunken_se_factor=SHRUNKEN_SE_FACTOR,
        critical=CRITICAL,
        positive_suffix=study.POSITIVE,
    )
    rows = pd.concat([rows, controls], ignore_index=True)
    for family, cells in PROPERTY_CELLS.items():
        found = set(rows.loc[rows["property"] == family, "cell"])
        if found != set(cells):
            raise RuntimeError(f"{family} cells {sorted(found ^ set(cells))} differ")
    return rows.loc[:, list(REPLICATE_COLUMNS)]


def role_of(family: str, cell: str) -> str:
    """The role of one ``family/cell``, as :func:`_replication` writes it."""
    if family == "interval_calibration":
        return "positive" if cell.endswith(f"__{study.POSITIVE}") else "control"
    if family in (ROBUSTNESS, READING):
        name, arm, effect = _robustness_parts(cell)
        return study.robustness_role(name, arm, effect)
    if family in (G_TILT, G_TILT_READING):
        name, arm, effect = _g_tilt_parts(cell)
        return study.g_tilt_role(name, arm, effect)
    if family == "targeting_necessity":
        return "positive" if cell.endswith("__targeted") else "control"
    if family == study.CALIBRATION_READING:
        return DIAGNOSTIC
    return "positive"


_EFFECT_OF_SHORT = {short: label for label, short in study.EFFECT_SHORT.items()}


def _split_law(head: str) -> tuple[str, str]:
    name = next(n for n in sorted(law.LAWS, key=len, reverse=True) if head.startswith(f"{n}_"))
    return name, head[len(name) + 1 :]


def _robustness_parts(cell: str) -> tuple[str, str, str]:
    head, short = cell.split("__")
    name, arm = _split_law(head)
    return name, arm, _EFFECT_OF_SHORT[short]


def _g_tilt_parts(cell: str) -> tuple[str, str, str]:
    head, arm = cell.split("__")
    name, short = _split_law(head)
    return name, arm, _EFFECT_OF_SHORT[short]


def _declared_replicates(key: _Key) -> int:
    group, name, cell, *_ = key[0]
    if group == "robustness":
        return replicates_of(name, cell)
    return {
        "reading": study.CALIBRATION_READING_REPLICATES,
        "calibration": study.CALIBRATION_REPLICATES,
        "g_tilt": study.G_TARGETING_REPLICATES,
        "type_i": study.NULL_REPLICATES,
        "power": study.POWER_REPLICATES,
    }[group]


def declared_cells() -> tuple[PropertyCell, ...]:
    """Every cell of the study, with its law, its size, its declared draws and its stream."""
    out: dict[tuple[str, str], PropertyCell] = {}
    for key in payloads(cap=1):
        _, name, _, _, n, _, sample, _ = key[0]
        for full in _cells_of(key):
            family, cell = full.split("/", 1)
            out.setdefault(
                (family, cell),
                PropertyCell(
                    property=family,
                    cell=cell,
                    dgp=law.LAWS[name],
                    outcome_learner=lambda: None,
                    treatment_learner=lambda: None,
                    n=n,
                    replicates=_declared_replicates(key),
                    seed=sample,
                    role=role_of(family, cell),
                    estimand=cell.split("__", 1)[0],
                ),
            )
    return tuple(out.values())


def synthetic_scale(cell: PropertyCell) -> float:
    """A cell's synthetic SD in a differential: its efficient SD where the study has one."""
    stem = cell.cell.split("__", 1)[0]
    if stem in study.EFFICIENCY_BOUNDS:
        return study.efficient_sd(stem, cell.n)
    return float(cell.n) ** -0.5


def control_side(cell: str, family: str = ROBUSTNESS) -> int:
    """The declared direction of a control row: the sign of its large-n limit."""
    if family == G_TILT:
        name, _, effect = _g_tilt_parts(cell)
        limit = study.CONTROL_LIMITS[name][study.G_TILT_CONTROL][study.EFFECT_LABELS.index(effect)]
    else:
        name, arm, effect = _robustness_parts(cell)
        limit = study.LIMITS[name][arm][study.EFFECT_LABELS.index(effect)]
    return 1 if limit > 0 else -1


def _side(family: str, cell: str) -> int:
    return control_side(cell, family)


def calibration_route(summary: pd.DataFrame) -> None:
    """Write each gated calibration row's ``calibration_route`` (``study.CALIBRATION_ROUTE``).

    A red S de or ie row (``study.ROUTE_LABELS``) reads ``study.ROUTE_TAKEN`` when its SE-ratio
    interval fails the band only at its lower end and does not lie wholly below
    ``sizing.ROUTE_BOUNDARY``, and its coverage interval lies inside the band, both the
    summary's own (on the surviving draws, as the verdict reads it) and at both extreme splits of
    its lost draws; any other red gated row reads ``defect_suspect``.  For a taken row it
    overrides the shared ``calibration_reading``, which reads ``defect_suspect`` because the
    SE-ratio interval cannot contain 1.  A green row,
    and every row outside the gated calibration family, stays missing.  The verdict is the band
    rule's either way: the column only says which route a red row takes.
    """
    margins = STUDY.margins
    low, high = margins.calibration_se_ratio
    floor, ceiling = margins.calibration_coverage
    summary["calibration_route"] = pd.Series(
        [np.nan] * len(summary), dtype=object, index=summary.index
    )
    gated = (summary["property"] == "interval_calibration") & summary["cell"].astype(
        str
    ).str.endswith(f"__{study.POSITIVE}")
    for index in summary.index[gated & ~summary["passed"].astype(bool)]:
        label = str(summary.loc[index, "cell"]).rsplit("__", 1)[0]
        ratio = summary_interval(summary, index, "se_ratio")
        survivors = int(summary.loc[index, "replicates"])
        lost = int(summary.loc[index, "failed_replicates"])
        covered = round(float(summary.loc[index, "coverage"]) * survivors)
        coverage_inside = summary_interval(summary, index, "coverage").within(
            floor, ceiling
        ) and all(
            clopper_pearson(
                covered + j, survivors + lost, confidence_level=margins.confidence_level
            ).within(floor, ceiling)
            for j in sorted({0, lost})
        )
        taken = (
            label in study.ROUTE_LABELS
            and ratio.low < low
            and ratio.high <= high
            and ratio.high >= sizing.ROUTE_BOUNDARY
            and coverage_inside
        )
        summary.at[index, "calibration_route"] = study.ROUTE_TAKEN if taken else "defect_suspect"


def summarize_properties(rows: pd.DataFrame) -> pd.DataFrame:
    """Every family's verdicts, and the readings published without one.

    Each gated calibration row also carries its ``calibration_reading`` (plan 5.1 at IPSI's R):
    calibrated, conservative, a finite-sample red or a defect suspect, and a red one its
    ``calibration_route`` (:func:`calibration_route`).  Its verdict stays the band rule's.
    """
    summary, rates = apply_shared_verdicts(
        rows,
        STUDY,
        extra_columns=("targeting_displacement",),
        rate_labels=(),
        efficiency_bounds=study.EFFICIENCY_BOUNDS,
    )
    signed_bias_verdicts(summary, families=SIGNED, side=_side)
    calibration_verdicts(
        summary, margins=STUDY.margins, efficiency_band=None, positive_suffix=study.POSITIVE
    )
    calibration_reading_verdicts(
        summary,
        rows,
        STUDY,
        positive_suffix=study.POSITIVE,
        families=(study.CALIBRATION_READING,),
        efficiency_bounds=study.EFFICIENCY_BOUNDS,
    )
    calibration_route(summary)
    necessity_verdicts(summary, rows, TARGETING_NECESSITY)
    reported_verdicts(summary, families=(READING, G_TILT_READING, study.CALIBRATION_READING))
    return finish(summary, rates)


#: The declared rules of the failure accounting.
PROPERTY_RULES = (
    property_verdicts.calibration_rule(efficiency_band=None),
    *(signed_bias_rule(family, _side) for family in SIGNED),
    *property_verdicts.necessity_rules(TARGETING_NECESSITY),
)

__all__ = [
    "DERIVED_CELLS",
    "FAILURE_BOUND",
    "PROPERTY_RULES",
    "PROPERTY_WITNESS",
    "declared_cells",
    "generate_property_rows",
    "summarize_properties",
]
