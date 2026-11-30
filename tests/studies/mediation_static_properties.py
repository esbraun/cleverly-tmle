"""Repeated-sampling properties of ``mediation-static`` (plan X5 5.3).

One key is one draw, and its fit writes every row that draw serves:

- ``calibration``: the truth cell on ``S``, ``Sv``, ``S0`` or ``S_cont``, with the correctly
  specified ``h`` and ``r``; the law's ``interval_calibration`` positives, from which the shared
  controls are derived;
- ``calibration_spline``: the first
  :data:`~tests.studies.mediation_static.CALIBRATION_SPLINE_REPLICATES` of those draws, refitted
  with the spline ``h`` and ``r``; the law's ``calibration_reading`` rows (``__spline``);
- ``robustness``: one robustness cell on ``S`` or ``S0``; its effect rows, gated or read by
  :func:`~tests.studies.mediation_static.robustness_role`.  The ``q3`` cell's fit also writes
  the Lemma-1 ``u`` arm (``q3+L1u``) and the ``b3`` cell's fit the ``targeting_necessity``
  pair, each a second estimator on the same draws;
- ``witness``: law ``S`` with oracle ``h`` and ``r``; the fit's ``iie`` under the shipped
  submodel and, re-targeted on the same fits, under the pooled one (``submodel_witness``);
- ``rate``: the truth cell on ``S`` at one size of the ladder, with the correctly specified
  ``h`` and ``r``; at n = 8000 the fit also writes the ``S`` calibration readings
  (``__n_8000_correct``);
- ``rate_spline``: the same draws refitted with the spline ``h`` and ``r``; the
  ``root_n_and_efficiency_reading`` rows, and at n = 8000 the ``S`` calibration readings
  (``__n_8000_spline``);
- ``type_i``: the truth cell on a null law; ``power``: the truth cell on ``S`` or ``S0``; both
  with the spline ``h`` and ``r``.

A draw's sample seed is ``stream_seed(record, stream, law, cell, replicate)`` on the stream
:data:`~tests.studies.mediation_static.STREAMS` names for its group, and its fit seed the same
labels under ``"<stream>-fit"``.  A spline refit (:data:`SPLINE_GROUPS`) uses its gated group's
stream, so it refits the same sample on the same folds; it is its own key, so a refit that
raises costs only its readings.  A replication that raises (an unsolved tilt) is not redrawn;
the failure accounting applies at :data:`FAILURE_BOUND`.
"""

from __future__ import annotations

import math
from typing import Any

import pandas as pd
from scipy.stats import norm

from cleverly.exceptions import DataError
from tests.parallel import STUDY_JOBS
from tests.studies import _mediation_static_law as law
from tests.studies import mediation_static as study
from tests.studies import mediation_static_sizing as sizing
from tests.studies.evidence import property_failures as pf
from tests.studies.evidence import property_verdicts
from tests.studies.evidence.properties import (
    REPLICATE_COLUMNS,
    PropertyCell,
    control_row,
    replicate_row,
)
from tests.studies.evidence.property_verdicts import (
    apply_shared_verdicts,
    bias_role_verdicts,
    calibration_controls,
    calibration_derived,
    calibration_reading_verdicts,
    calibration_verdicts,
    coverage_witness_verdicts,
    finish,
    necessity_verdicts,
    reported_verdicts,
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
WITNESS = "submodel_witness"
DIAGNOSTIC = property_verdicts.DIAGNOSTIC_ROLE
#: The reading families of the spline arm and of ``S`` at n = 8000, published without a verdict.
READING_FAMILIES = (study.CALIBRATION_READING, study.EFFICIENCY_READING)
#: The shared targeting-displacement threshold, in the targeted arm's empirical SD.
TARGETING_DISPLACEMENT = 0.25
#: Each spline refit group and the gated group whose draws it refits.
SPLINE_GROUPS = {"calibration_spline": "calibration", "rate_spline": "rate"}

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


def replicates_of(name: str, cell: str) -> int:
    """The declared draws of one robustness cell."""
    if cell in study.CONSISTENT[name]:
        if study.CONSISTENT_REPLICATES is None:
            raise RuntimeError(
                "the consistent family's count is set from the committed engine pilot by the "
                "declaration commit (mediation_static.CONSISTENT_REPLICATES); run "
                "tests.studies.mediation_static_pilot first"
            )
        return study.CONSISTENT_REPLICATES
    return study.ROBUSTNESS_REPLICATES


def _group(
    record: StudyRecord, group: str, name: str, cell: str, n: int, replicates: int
) -> list[_Key]:
    base = SPLINE_GROUPS.get(group, group)
    stream = study.STREAMS[base]
    tag = cell if base != "rate" else f"{cell}_n{n}"
    out = []
    for replicate in range(replicates):
        sample = study.stream_seed(record, stream, name, tag, replicate)
        fit = study.stream_seed(record, f"{stream}-fit", name, tag, replicate) % (2**31)
        out.append(((group, name, cell, replicate, n, replicates, sample, fit),))
    return out


def payloads(record: StudyRecord = STUDY, cap: int | None = None) -> list[_Key]:
    """Every property draw of ``record``; ``cap`` bounds each group's draws for a smoke."""

    def count(declared: int) -> int:
        return declared if cap is None else min(cap, declared)

    out: list[_Key] = []
    for name in study.CALIBRATION_LAWS:
        replicates = count(study.CALIBRATION_REPLICATES)
        out += _group(record, "calibration", name, "truth", study.N, replicates)
        spline = count(study.CALIBRATION_SPLINE_REPLICATES)
        out += _group(record, "calibration_spline", name, "truth", study.N, spline)
    for name in ("S", "S0"):
        for cell in study.CELLS[name]:
            if cell in study.SHARED_FITS:
                continue
            gated = cell in study.CONSISTENT[name] and study.CONSISTENT_REPLICATES is None
            replicates = cap if gated and cap is not None else count(replicates_of(name, cell))
            out += _group(record, "robustness", name, cell, study.N, replicates)
    witness = count(study.WITNESS_REPLICATES)
    out += _group(record, "witness", "S", law.WITNESS_CELL, study.N, witness)
    for size in study.RATE_SIZES:
        for group in ("rate", "rate_spline"):
            out += _group(record, group, "S", "truth", size, count(study.RATE_REPLICATES))
    for name in study.TYPE_I:
        out += _group(record, "type_i", name, "truth", study.N, count(study.NULL_REPLICATES))
    for name in study.POWER:
        out += _group(record, "power", name, "truth", study.N, count(study.POWER_REPLICATES))
    return out


def _cells_of(key: _Key) -> list[str]:
    """Every ``property/cell`` one draw writes, derived controls included."""
    group, name, cell, _, n, _, _, _ = key[0]
    model = law.LAWS[name]
    effects = law.effect_names(model)
    if group == "calibration":
        cells = [f"interval_calibration/{label}__{study.POSITIVE}" for label in study.labels(name)]
        return [*cells, *(c for base in cells for c in DERIVED_CELLS[base])]
    if group == "calibration_spline":
        return [
            f"{study.CALIBRATION_READING}/{label}__{study.SPLINE}" for label in study.labels(name)
        ]
    if group == "robustness":
        out = []
        arms = [cell] + [shared for shared, parent in study.SHARED_FITS.items() if parent == cell]
        for arm in arms:
            for effect in effects:
                family = (
                    ROBUSTNESS
                    if study.robustness_role(name, arm, effect) != "diagnostic"
                    else READING
                )
                out.append(f"{family}/{name}_{arm}__{effect}")
        if cell == study.NECESSITY_CELL:
            for effect in study.necessity_effects(name):
                out += [
                    f"targeting_necessity/{name}_{effect}__targeted",
                    f"targeting_necessity/{name}_{effect}__untargeted",
                ]
        return out
    if group == "witness":
        return [f"{WITNESS}/{cell}" for cell in study.PROPERTY_CELLS[WITNESS]]
    if group in ("rate", "rate_spline"):
        hr = law.CORRECT_HR if group == "rate" else law.SPLINE_HR
        if group == "rate":
            cells = [f"root_n_and_efficiency/{label}__n_{n}" for label in study.RATE_LABELS]
        else:
            cells = [
                f"{study.EFFICIENCY_READING}/{label}__n_{n}__{study.SPLINE}"
                for label in study.RATE_LABELS
            ]
        if n == study.CALIBRATION_READING_N:
            arm = study.S_READING_ARMS[hr]
            cells += [
                f"{study.CALIBRATION_READING}/{label}__{arm}" for label in study.S_READING_LABELS
            ]
        return cells
    if group == "type_i":
        return [f"type_i_error/{name}_{study.TYPE_I[name]}__sharp_null"]
    return [f"power/{name}_{effect}__alternative" for effect in study.POWER[name]]


def _replicate_of(key: _Key) -> int:
    return int(key[0][3])


def _cell_of(key: _Key) -> str:
    group, name, cell, _, n, _, _, _ = key[0]
    return f"{group}/{name}/{cell}/{n}"


def _draw(key: _Key) -> pd.DataFrame:
    _, name, _, _, n, _, sample, _ = key[0]
    return law.LAWS[name].draw(n, sample)


def _estimate(result: Any, label: str) -> Any:
    names = dict(zip(study.BLOCK_LABELS, law.block_names(), strict=True))
    if label in law.RATIOS:
        i, j = law.RATIOS[label]
        blocks = law.block_names()
        return result.ratio(blocks[i], blocks[j])
    return result[names.get(label, label)]


def calibration_row(
    cell: str,
    key: _Key,
    short: str,
    truth: float,
    result: Any,
    family: str = "interval_calibration",
    role: str = "positive",
) -> dict[str, Any]:
    """One calibration row; a ratio row reads its log, on the scale of its SE.

    A ratio's reported SE and interval are on the log scale, so its row carries
    ``log psi`` against ``log truth``, as ``adaptive_iptw_properties`` does, and its
    efficiency bound is the log-scale one
    (:data:`~tests.studies.mediation_static.EFFICIENCY_BOUNDS`).
    """
    estimate = _estimate(result, short)
    row = _row(family, cell, role, key, truth, estimate)
    if short in law.RATIOS:
        row["estimate"] = float(estimate.inference_value)
        row["truth"] = math.log(truth)
    return row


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


def _replication(key: _Key, frame: pd.DataFrame) -> list[dict[str, Any]]:
    group, name, cell, _, _, _, _, seed = key[0]
    model = law.LAWS[name]
    truths = study.truths(name)
    correct = group in ("calibration", "rate")
    hr = law.CORRECT_HR if correct else law.SPLINE_HR
    estimator = law.engine(model, cell, seed=seed, hr=hr)
    result = estimator.fit(law.mediation_data(model, frame))
    effects = law.effect_names(model)
    rows: list[dict[str, Any]] = []
    if group == "calibration":
        for label in study.labels(name):
            short = label[len(name) + 1 :]
            rows.append(
                calibration_row(f"{label}__{study.POSITIVE}", key, short, truths[short], result)
            )
        return rows
    if group == "calibration_spline":
        for label in study.labels(name):
            short = label[len(name) + 1 :]
            rows.append(
                calibration_row(
                    f"{label}__{study.SPLINE}",
                    key,
                    short,
                    truths[short],
                    result,
                    family=study.CALIBRATION_READING,
                    role=DIAGNOSTIC,
                )
            )
        return rows
    if group == "robustness":
        for effect in effects:
            role = study.robustness_role(name, cell, effect)
            family = ROBUSTNESS if role != "diagnostic" else READING
            rows.append(
                _row(family, f"{name}_{cell}__{effect}", role, key, truths[effect], result[effect])
            )
        for shared, parent in study.SHARED_FITS.items():
            if parent != cell:
                continue
            blocks, relative = law.lemma1_blocks(result, estimator)
            if not relative <= estimator.tol:
                raise DataError(
                    f"the Lemma-1 u arm's tilts were not solved (relative score {relative:.3g})"
                )
            for effect, value in zip(effects, law.effects(blocks), strict=True):
                role = study.robustness_role(name, shared, effect)
                family = ROBUSTNESS if role != "diagnostic" else READING
                rows.append(
                    _bias_row(
                        family,
                        f"{name}_{shared}__{effect}",
                        role,
                        key,
                        truths[effect],
                        value,
                        result[effect].std_error,
                    )
                )
        if cell == study.NECESSITY_CELL:
            plug_in = dict(zip(effects, law.effects(law.plug_in(result, estimator)), strict=True))
            for effect in study.necessity_effects(name):
                label = f"{name}_{effect}"
                rows.append(
                    _row(
                        "targeting_necessity",
                        f"{label}__targeted",
                        "positive",
                        key,
                        truths[effect],
                        result[effect],
                    )
                )
                rows.append(
                    _bias_row(
                        "targeting_necessity",
                        f"{label}__untargeted",
                        "control",
                        key,
                        truths[effect],
                        plug_in[effect],
                        result[effect].std_error,
                    )
                )
        return rows
    if group == "witness":
        effect = study.WITNESS_LABEL[len(name) + 1 :]
        arms = {"shipped": result, "pooled": law.pooled_arm(result, estimator)}
        return [
            _row(
                WITNESS,
                f"{study.WITNESS_LABEL}__{arm}",
                "positive" if arm == "shipped" else "control",
                key,
                truths[effect],
                arms[arm][effect],
            )
            for arm in study.WITNESS_ARMS
        ]
    if group in ("rate", "rate_spline"):
        _, _, _, _, n, _, _, _ = key[0]
        if correct:
            family, suffix = "root_n_and_efficiency", ""
            role = "control" if n == min(study.RATE_SIZES) else "positive"
        else:
            family, suffix, role = study.EFFICIENCY_READING, f"__{study.SPLINE}", DIAGNOSTIC
        for label in study.RATE_LABELS:
            effect = label[len("S_") :]
            rows.append(
                _row(family, f"{label}__n_{n}{suffix}", role, key, truths[effect], result[effect])
            )
        if n == study.CALIBRATION_READING_N:
            arm = study.S_READING_ARMS[hr]
            for label in study.S_READING_LABELS:
                short = label[len(name) + 1 :]
                rows.append(
                    calibration_row(
                        f"{label}__{arm}",
                        key,
                        short,
                        truths[short],
                        result,
                        family=study.CALIBRATION_READING,
                        role=DIAGNOSTIC,
                    )
                )
        return rows
    if group == "type_i":
        effect = study.TYPE_I[name]
        return [
            _row(
                "type_i_error",
                f"{name}_{effect}__sharp_null",
                "positive",
                key,
                truths[effect],
                result[effect],
            )
        ]
    return [
        _row(
            "power",
            f"{name}_{effect}__alternative",
            "positive",
            key,
            truths[effect],
            result[effect],
        )
        for effect in study.POWER[name]
    ]


def generate_property_rows(
    *, n_jobs: int = STUDY_JOBS, record: StudyRecord = STUDY, budget: int | None = None
) -> pd.DataFrame:
    """Fit every property draw and return one row per cell and replication.

    ``record`` and ``budget`` (each group's draws, at most) exist for a smoke on a throwaway
    record and for the property differential (:data:`DIFFERENTIAL_BUDGET`); the declared run
    passes neither, and refuses until the consistent family's count is declared.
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
    # A budgeted run may hold only the differential's cells, which its synthetic fit returns.
    needed = differential_cells() if budget is not None else None
    for family, cells in PROPERTY_CELLS.items():
        if family == "root_n_rate":
            continue
        found = set(rows.loc[rows["property"] == family, "cell"])
        expected = set(cells)
        if needed is not None:
            least = {cell for cell in cells if f"{family}/{cell}" in needed}
            if least <= found <= expected:
                continue
        if found != expected:
            raise RuntimeError(f"{family} cells {sorted(found ^ expected)} differ")
    return rows.loc[:, list(REPLICATE_COLUMNS)]


#: The property differential's draws per group: enough for a calibration row's 99% SE-ratio
#: interval (half-width about 0.06 at c = 0.572) and coverage interval to fit their bands, so
#: that each band clause can decide a verdict alone.
DIFFERENTIAL_BUDGET = 1_000


def differential_cells() -> frozenset[str]:
    """The ``property/cell`` names the differential reads, in whole groups of their rules.

    Law ``S``'s calibration rows with their derived controls, one consistent and one must-fail
    robustness cell and a reading cell, the ``b3`` cells and so every ``targeting_necessity``
    pair, the witness pair,
    the rate ladder, the null and power rows, and ``S`` iie's readings: every rule and reading
    family the study publishes, at a size the differential can afford.
    """
    robustness = {"S": (study.CONSISTENT["S"][0], next(iter(study.MUST_FAIL["S"])))}
    reading = {"S": study.READING["S"][0]}
    out = set()
    for key in payloads(cap=1):
        group, name, cell = key[0][:3]
        names = _cells_of(key)
        if group == "calibration" and name == "S":
            out.update(names)
        elif group == "robustness" and name == "S":
            if cell in (*robustness["S"], reading["S"], study.NECESSITY_CELL):
                out.update(names)
        elif group == "robustness" and cell == study.NECESSITY_CELL:
            out.update(names)  # every law's necessity pairs, which the family reads together
        elif group in ("witness", "rate", "type_i", "power"):
            out.update(names)
        elif group in SPLINE_GROUPS and name == "S":
            out.update(n for n in names if "S_iie__" in n)
    return frozenset(out)


def role_of(family: str, cell: str) -> str:
    """The role of one ``family/cell``, as :func:`_replication` writes it."""
    if family in READING_FAMILIES:
        return DIAGNOSTIC
    if family == "interval_calibration":
        return "positive" if cell.endswith(f"__{study.POSITIVE}") else "control"
    if family in (ROBUSTNESS, READING):
        head, effect = cell.split("__")
        name, arm = head.split("_", 1)
        return study.robustness_role(name, arm, effect)
    if family == "targeting_necessity":
        return "positive" if cell.endswith("__targeted") else "control"
    if family == WITNESS:
        return "positive" if cell.endswith("__shipped") else "control"
    if family == "root_n_and_efficiency":
        return "control" if cell.endswith(f"__n_{min(study.RATE_SIZES)}") else "positive"
    return "positive"


def _declared_replicates(key: _Key) -> int:
    group, name, cell, *_ = key[0]
    if group == "robustness" and cell in study.CONSISTENT[name]:
        return study.CONSISTENT_REPLICATES or sizing.R_FLOOR
    if group == "robustness":
        return study.ROBUSTNESS_REPLICATES
    return {
        "calibration": study.CALIBRATION_REPLICATES,
        "calibration_spline": study.CALIBRATION_SPLINE_REPLICATES,
        "witness": study.WITNESS_REPLICATES,
        "rate": study.RATE_REPLICATES,
        "rate_spline": study.RATE_REPLICATES,
        "type_i": study.NULL_REPLICATES,
        "power": study.POWER_REPLICATES,
    }[group]


def declared_cells() -> tuple[PropertyCell, ...]:
    """Every cell of the study, with its law, its size, its declared draws and its stream.

    Before the declaration the consistent family carries the floor of its R rule.
    """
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
    """A cell's synthetic SD in the differential: its efficient SD where the study has one."""
    stem = cell.cell.split("__", 1)[0]
    if stem in study.EFFICIENCY_BOUNDS:
        return study.efficient_sd(stem, cell.n)
    return float(cell.n) ** -0.5


def control_side(cell: str) -> int:
    """The declared direction of a must-fail control row: the sign of its limit."""
    head, effect = cell.split("__")
    name, arm = head.split("_", 1)
    limit = study.LIMITS[name][arm][law.effect_names(law.LAWS[name]).index(effect)]
    return 1 if limit > 0 else -1


def signed_robustness_verdicts(summary: pd.DataFrame) -> None:
    """The shared bias-role rule, with each control read on its declared side.

    A must-fail control passes only when its 99% bias interval lies wholly beyond the margin
    in the direction of its limit: a control beyond the margin on the other side is an engine
    sign or mask defect to diagnose, not a detected failure.
    """
    bias_role_verdicts(summary, families=(ROBUSTNESS,))
    control = (summary["property"] == ROBUSTNESS) & (summary["role"] == "control")
    for index in summary.index[control]:
        row = summary.loc[index]
        if control_side(str(row["cell"])) > 0:
            beyond = row["bias_ci_lower"] > row["bias_margin"]
        else:
            beyond = row["bias_ci_upper"] < -row["bias_margin"]
        summary.loc[index, "passed"] = bool(row["passed"]) and bool(beyond)


def summarize_properties(rows: pd.DataFrame) -> pd.DataFrame:
    """Every family's verdicts, and the readings published without one.

    Each gated calibration row and each row of :data:`READING_FAMILIES` also carries its
    ``calibration_reading`` (plan 5.1): calibrated, conservative, a finite-sample red or a
    defect suspect.  The gated row's verdict stays the band rule's.
    """
    summary, rates = apply_shared_verdicts(
        rows,
        STUDY,
        extra_columns=("targeting_displacement",),
        rate_labels=study.RATE_LABELS,
        efficiency_bounds=study.EFFICIENCY_BOUNDS,
    )
    signed_robustness_verdicts(summary)
    calibration_verdicts(
        summary, margins=STUDY.margins, efficiency_band=None, positive_suffix=study.POSITIVE
    )
    calibration_reading_verdicts(
        summary,
        rows,
        STUDY,
        positive_suffix=study.POSITIVE,
        families=READING_FAMILIES,
        efficiency_bounds=study.EFFICIENCY_BOUNDS,
    )
    necessity_verdicts(summary, rows, TARGETING_NECESSITY)
    coverage_witness_verdicts(summary, family=WITNESS, margins=STUDY.margins)
    reported_verdicts(summary, families=(READING, *READING_FAMILIES))
    return finish(summary, rates)


#: The declared rules of the failure accounting.
PROPERTY_RULES = (
    property_verdicts.calibration_rule(efficiency_band=None),
    pf.FamilyRule(
        families=frozenset({ROBUSTNESS}),
        shared="signed_robustness_verdicts",
        clauses=(
            pf.bias_clause("bias equivalent", kind="equivalent", applies=pf.roles("positive")),
            pf.bias_clause(
                "bias discriminated on the declared side",
                kind="beyond",
                applies=pf.roles("control"),
                side=lambda ctx, row: control_side(str(row["cell"])),
            ),
        ),
    ),
    *property_verdicts.necessity_rules(TARGETING_NECESSITY),
    property_verdicts.coverage_witness_rule(WITNESS),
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
