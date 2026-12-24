r"""Registered evidence for the omitted-variable limits at the level the package reports.

``omitted_variable_bounds`` reports one-sided limits, at ``level=0.95`` unless the caller names
another. The two studies behind the ``ovb_limit`` rows, ``ovb-limit-coverage`` and
``learned-rule-ovb-limits``, measured each limit at a one-sided level of 0.975, the half of a
two-sided 95% interval, so their rows license that level only. This study measures the default
level, at the default strengths and at the strengths those studies used.

The laws, fits and targets are theirs, imported and not copied:

====  ============================================================  ===================
cell  fit                                                           bound ends
====  ============================================================  ===================
O1    :mod:`~tests.studies.ovb_limit_coverage`, a response           4
O2    the CDE at ``Z = 0``, and at ``Z = 1`` as a diagnostic         2, and 2 diagnostic
O3    a stochastic regime                                           4
O4    an MSM                                                        4
O5    a shift                                                       4
S1    :mod:`~tests.studies._learned_rule_ovb_limits_law`, V = 10     2
S2    the stacked report                                            2
S3    the mean over five splits                                     2
S4    three strata and the marginal                                 8
S5    both levels of an intermediate variable                       4
S6    the value and two contrasts                                   6
S7    the value of the optimal rule, known ``g``                     2
====  ============================================================  ===================

The two ends of O2's CDE at ``Z = 1`` state no verdict: the package marks that estimate's
interval experimental on almost every draw.

The property phase is the gate (:mod:`tests.studies.ovb_limit_default_level_properties`). Each
draw reads the package's own limit of each end, at each strength and level of :data:`READS`. The
primary phase reads each gated end outside S5 at the default strengths, which no study had
measured, under the shared performance tests. A primary row holds both 0.975 limits about
**one end's center**. Its far side is not a number the package reports: the pair is the two-sided
95% interval that the shared tests read. S5 has no primary row, because a primary row has no
form for a refused limit and S5 at ``z = 0`` refuses about 5% of them.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from cleverly.inference.cluster import influence_variance
from cleverly.sensitivity import omitted_variable as ov
from tests.parallel import STUDY_JOBS
from tests.studies import _learned_rule_ovb_limits_law as rules
from tests.studies import ovb_limit_coverage as regimes
from tests.studies.evidence import replication
from tests.studies.evidence.registry import ROOT, Margins, StudyRecord
from tests.studies.evidence.schema import REPLICATE_COLUMNS
from tests.studies.evidence.seeds import draw_replicate, replicate_seed, stream_seed

PRIMARY_REPLICATES = 4_000
PRIMARY_N = rules.N

#: The first even root from 20900000 at which no sample of one law is read twice: not by two of
#: this study's cells or phases, nor by its pilot, nor again after the study that drew it before
#: (:func:`tests.studies.ovb_limit_default_level_pilot.repeated_law`). The root was searched for on
#: seeds alone, before any draw.
SEED = 20901082
RESAMPLING_SEED = 20901083

#: The strengths ``(cf_y, cf_d, rho)``: the package's defaults, and those of the two studies.
STRENGTHS = {"default": (0.03, 0.03, 1.0), "measured": (0.3, 0.2, 1.0)}

#: The level the package reports by default, and the level the two studies measured.
DEFAULT_LEVEL = 0.95
MEASURED_LEVEL = 0.975
#: The levels of the controls: each fails the gate it is read against.
LOW_LEVEL = 0.85
HIGH_LEVEL = 0.995

#: The levels each strength is read at.
READS: Mapping[str, tuple[float, ...]] = {
    "default": (DEFAULT_LEVEL, MEASURED_LEVEL),
    "measured": (DEFAULT_LEVEL, MEASURED_LEVEL, LOW_LEVEL, HIGH_LEVEL),
}

#: The strength the primary phase reads.
PRIMARY_STRENGTH = "default"

RULE_CELLS = rules.GATED
CELLS = (*regimes.CELLS, *RULE_CELLS)

#: The parameters that state no verdict.
DIAGNOSTIC = (("O2", "cde_z1"),)

ENDS = rules.ENDS


def labels(cell: str) -> tuple[str, ...]:
    """The parameters of ``cell``, in row order."""
    if cell in RULE_CELLS:
        return tuple(parameter.label for parameter in rules.PARAMETERS[cell])
    return tuple(regimes.CELLS[cell].parameters)


def gated(cell: str, label: str) -> bool:
    """Whether the ends of ``label`` state a verdict."""
    return (cell, label) not in DIAGNOSTIC


def feature_rule(cell: str, label: str) -> tuple[str, ...]:
    """The bound features the parameter must read: its ``ovb_limit`` rule."""
    if cell in RULE_CELLS:
        return rules.FEATURES[cell][label]
    return (regimes.CELLS[cell].rule,)


#: Every bound end, ``<cell>_<parameter>_<end>``, and the gated ones.
END_NAMES = tuple(
    f"{cell}_{label}_{end}" for cell in CELLS for label in labels(cell) for end in ENDS
)
GATED_ENDS = tuple(
    f"{cell}_{label}_{end}"
    for cell in CELLS
    for label in labels(cell)
    for end in ENDS
    if gated(cell, label)
)

#: The property families.
DEFAULT_FAMILY = "default_level_coverage"
UPPER_FAMILY = "upper_level_coverage"
LOW_FAMILY = "level_control"
HIGH_FAMILY = "wide_level_control"
FAMILIES = (DEFAULT_FAMILY, UPPER_FAMILY, LOW_FAMILY, HIGH_FAMILY)

PROPERTY_CELLS = {
    DEFAULT_FAMILY: tuple(f"{end}__{strength}" for end in END_NAMES for strength in STRENGTHS),
    UPPER_FAMILY: tuple(f"{end}__{strength}" for end in END_NAMES for strength in STRENGTHS),
    LOW_FAMILY: tuple(f"{end}__measured" for end in GATED_ENDS),
    HIGH_FAMILY: tuple(f"{end}__measured" for end in GATED_ENDS),
}

#: The primary cells: S5's refusals have no primary row.
SCENARIOS = {
    cell: tuple(f"{label}_{end}" for label in labels(cell) if gated(cell, label) for end in ENDS)
    for cell in CELLS
    if cell != "S5"
}
#: What a sharded run's last shard fits (:mod:`tests.canonical.sharded_run`).
PRIMARY_SCENARIOS = tuple(SCENARIOS)

#: How each red cell is read, declared before the run.
RED_CELL_READINGS = {
    DEFAULT_FAMILY: (
        "a defect suspect, diagnosed first: at this size no red cell's interval reaches 0.95, so "
        "none has a finite-sample reading. The evidence page reports the cell's standardized "
        "bias and SE ratio and says whether they explain its coverage. The rule's row names "
        "0.975 only, for every estimand of the rule, until a fix and a fresh declaration pass"
    ),
    "refusals": (
        "a cell whose refusal rate reaches its bound is red with no finite-sample reading, and "
        "its rule gains nothing from this study"
    ),
    "in-scope share": "a design defect: the rule gains nothing from this study",
    "paired levels": "a harness defect: the study did not tell the two levels apart",
    UPPER_FAMILY: (
        "removes 0.975 from the rule's row as well, because the study behind the row gated the "
        "two-sided interval and not each side; a row with no level left is deleted"
    ),
    LOW_FAMILY: "a harness defect: fix it and run again under a fresh declaration",
    HIGH_FAMILY: "a harness defect: fix it and run again under a fresh declaration",
    "primary phase": (
        "a red row is a defect suspect at the default strengths, diagnosed before its rule's "
        "row changes; it withholds 0.95 from the rule. The phase reads 0.975 limits, so the rule "
        "keeps 0.975 only if the diagnosis finds no defect in them and its "
        "upper_level_coverage cells pass"
    ),
}

#: The two ends that cover least at 0.95, with their coverage at the measured strengths, pooled over
#: the pilot and the stored draws and declared before any run. Other upper ends, such as S5's at
#: ``z = 1`` (0.943), also cover a little less than 0.95. No defect is visible in any. The logit
#: interval of a value lowers the coverage of each upper end. The upper end of S7 also targets the
#: value of the true optimal rule, so the regret of the estimated rule biases it by -0.075 SD. Its
#: SE ratio of 0.985 accounts for the rest.
EXPECTED_SHORT = {"S7_optimal_upper": 0.933, "S5_z0_upper": 0.938}

#: What a passing cell whose 99% interval lies wholly below 0.95 means, declared before any run.
GREEN_CELL_READING = (
    "passes, because the band starts at 0.92, but shows coverage inside the band and not coverage "
    "of 0.95. The evidence page names the cell with its coverage, and the sentence of the rule's "
    "row gives the lowest coverage of its cells. The same holds for a 0.975 cell wholly below "
    "0.975, whose floor is 0.955"
)

STUDY = StudyRecord(
    name="omitted-variable bound limits at the default level",
    slug="ovb-limit-default-level",
    artifacts=ROOT / "tests" / "canonical" / "ovb_limit_default_level",
    document="docs/technical-reference/method-evidence/ovb-limit-default-level.md",
    anchor="omitted-variable-bound-limits-at-the-default-level",
    scenarios=SCENARIOS,
    replicates=PRIMARY_REPLICATES,
    n=PRIMARY_N,
    seed=SEED,
    resampling_seed=RESAMPLING_SEED,
    margins=Margins(),
    implementation="cleverly-ovb-limit-default-level",
    reference=None,
    failure_bound={"cleverly-ovb-limit-default-level": 0.01},
    modules=(
        "tests/studies/ovb_limit_default_level.py",
        "tests/studies/ovb_limit_default_level_properties.py",
        "tests/studies/ovb_limit_coverage.py",
        "tests/studies/sensitivity_limit_laws.py",
        "tests/discrete_law_shift.py",
        "tests/studies/learned_rule_ovb_limits.py",
        "tests/studies/learned_rule_ovb_limits_properties.py",
        "tests/studies/_learned_rule_ovb_limits_law.py",
        "tests/studies/_learned_rule_law.py",
        "tests/studies/_learned_rule_stacked_law.py",
        "tests/studies/_learned_rule_compositions_law.py",
        "tests/studies/_learned_rule_split_mean_law.py",
        "tests/studies/_learned_rule_strata_law.py",
        "tests/studies/_fold_evaluated_strata_law.py",
        "tests/studies/_learned_rule_intermediate_law.py",
        "tests/studies/_learned_rule_optimal_law.py",
        "tests/studies/_learned_rule_arms_law.py",
        "tests/studies/fractional_glm.py",
        "src/cleverly/sensitivity/omitted_variable.py",
        "src/cleverly/sensitivity/_rule_bound.py",
        "src/cleverly/sensitivity/_limits.py",
        "src/cleverly/inference/influence.py",
        "src/cleverly/validation/_interpretation.py",
        "tests/studies/evidence/performance.py",
        "tests/studies/evidence/properties.py",
        "tests/studies/evidence/property_verdicts.py",
        "tests/studies/evidence/schema.py",
        "tests/studies/evidence/seeds.py",
    ),
    runner_module="tests.studies.ovb_limit_default_level",
    properties_module="tests.studies.ovb_limit_default_level_properties",
    property_cells=PROPERTY_CELLS,
    publication_policy="gated",
    truth_varies_by_replicate=True,
)

CONFIGURATION = {
    "fits": "O1 to O5 from ovb_limit_coverage.fit, S1 to S7 from _learned_rule_ovb_limits_law.fit",
    "strengths": {
        name: dict(zip(("cf_y", "cf_d", "rho"), value, strict=True))
        for name, value in STRENGTHS.items()
    },
    "levels": {name: list(levels) for name, levels in READS.items()},
    "limit": "omitted_variable_bounds(..., level=level).ci_lower or .ci_upper",
    "target": "O: the bound's end, a closed form of the law's tables. S: the fold-norm end at "
    "the fit's own fold rules, refit and checked on every row",
    "primary_row": "estimate = one end's center at the default strengths; std_error = the "
    "standard error the limit reads; interval = both one-sided 0.975 limits about that center",
    "refusals": "a withheld property row, gated by each cell's bound; a recorded failure in the "
    "primary phase",
    "refusal_bounds": {cell: rules.REFUSAL_BOUNDS.get(cell, 0.015) for cell in CELLS},
    "in_scope": "the cell's ovb_limit row covers the fit and its estimate, whatever the level "
    "and the strength (the causes of SensitivityBounds.limit_reading)",
    "fold_seed": "stream_seed(record, 'fold_partition', phase, cell, replicate)",
}


# ------------------------------------------------------------------------------ the readings


@dataclass(frozen=True)
class End:
    """One end of one bound at one strength.

    Parameters
    ----------
    target : float
        What the end's limits must cover.
    exact : float
        The exact end. It equals ``target`` in the O cells.
    center : float
        What the limits are centered on.
    std_error : float
        The standard error the limits read.
    limits : dict
        The package's limit at each level read.
    interval : tuple of float
        Both one-sided limits at :data:`MEASURED_LEVEL` about ``center``.
    """

    target: float
    exact: float
    center: float
    std_error: float
    limits: dict[float, float]
    interval: tuple[float, float]


@dataclass(frozen=True)
class Reading:
    """One parameter of one draw.

    Parameters
    ----------
    ends : dict
        ``(strength, end)`` to its :class:`End`.
    refusal : str or None
        The key of the bound's limit refusal.
    scope_fault : str
        Why no row covers the fit apart from its level and strength; empty when one does.
    status : str
        The inference status of the estimate behind the limits.
    """

    ends: dict[tuple[str, str], End]
    refusal: str | None
    scope_fault: str
    status: str


def package_limit(result: Any, name: str, strength: str, level: float) -> Any:
    """The package's bound of ``name`` at a named strength and one level."""
    cf_y, cf_d, rho = STRENGTHS[strength]
    return ov.omitted_variable_bounds(result, name, cf_y=cf_y, cf_d=cf_d, rho=rho, level=level)


def scope_fault(bounds: Any) -> str:
    """Why the parameter's row does not cover this fit, apart from its level and strength.

    The reading of the limits names every cause of a missing license. The level and the
    strength are what this study measures, so the other causes say whether a draw is one the
    row will speak for.
    """
    reading = bounds.limit_reading
    causes = None if reading is None else reading.causes
    if reading is None:
        return "no row"
    if causes is None:
        return ""
    faults = []
    if causes.configuration:
        faults.append("configuration")
    if causes.width is not None:
        faults.append(f"width {causes.width}")
    if causes.estimate:
        faults.append("estimate")
    return "+".join(faults)


def _regime_end(
    result: Any, name: str, elements: Any, bounds: Any, side: float
) -> tuple[float, float, tuple[float, float]]:
    """The center, standard error and both limits of one end of an O cell, rebuilt.

    The end's curve is the estimate's plus the signed strength times that of the maximal bias
    (:func:`tests.studies.ovb_limit_coverage.end_standard_errors`). Its standard error here
    includes the estimate's arm leverage factor, because the limits do.
    """
    estimate = result[name]
    leverage = estimate.leverage
    factor = 1.0 if leverage is None or not leverage.scales_variance else leverage.multiplier
    bias = bounds.confounding_strength * np.asarray(elements.psi_max_bias, dtype=float)

    def variance(curve: Any) -> float:
        return float(influence_variance(curve, result.data.cluster)) * factor

    curve = np.asarray(estimate.influence_curve, dtype=float) + side * bias
    center = float(bounds.lower if side < 0 else bounds.upper)
    interval = regimes.end_interval(
        estimate,
        level=bounds.level,
        end=side,
        center=center,
        bias=bounds.confounding_strength * elements.max_bias,
        bias_curve=bias,
        variance=variance,
    )
    return center, math.sqrt(variance(curve)), interval


def _check_limit(where: str, rebuilt: float, reported: float) -> None:
    if not abs(rebuilt - reported) <= rules.LIMIT_TOLERANCE * max(1.0, abs(reported)):
        raise rules.HarnessMismatch(
            f"{where}: the rebuilt limit is {rebuilt!r}, not the reported {reported!r}"
        )


def read_parameter(
    cell: str,
    label: str,
    result: Any,
    name: str,
    targets: Mapping[tuple[str, str], tuple[float, float]],
    reads: Mapping[str, Sequence[float]],
) -> Reading:
    """Read every limit of one parameter, and check each against a rebuilt one.

    Parameters
    ----------
    cell, label : str
        The cell and its parameter.
    result : TMLEResult
        The result that reports the parameter.
    name : str
        The package's name of the parameter.
    targets : mapping
        ``(strength, end)`` to its target and its exact end.
    reads : mapping
        The levels to read at each strength.

    Returns
    -------
    Reading
        The parameter's reading. A refused one holds the point bound's ends and no limit.

    Raises
    ------
    HarnessMismatch
        When a bound is not read at the level asked, when a reported limit is not the one
        rebuilt at that level, when the bound does not read the cell's rule, or when limits refuse at some levels or strengths only.
    """
    where = f"{cell} {label}"
    bounds = {
        (strength, level): package_limit(result, name, strength, level)
        for strength, levels in reads.items()
        for level in levels
    }
    for (_, level), item in bounds.items():
        if item.level != level:
            raise rules.HarnessMismatch(f"{where}: a limit asked at {level} reads {item.level}")
        if tuple(item.features) != feature_rule(cell, label):
            raise rules.HarnessMismatch(f"{where}: the bound reads {item.features}")
    keys = {rules.refusal_key(item) for item in bounds.values()}
    faults = {scope_fault(item) for item in bounds.values()}
    if len(keys) != 1 or len(faults) != 1:
        raise rules.HarnessMismatch(f"{where}: the reads disagree on {keys} or {faults}")
    refusal, fault = keys.pop(), faults.pop()
    elements = None if refusal is not None else ov.sensitivity_elements(result, name)
    parameter = rules.parameter(cell, label) if cell in RULE_CELLS else None
    ends: dict[tuple[str, str], End] = {}
    for strength, levels in reads.items():
        for end, side in ENDS.items():
            target, exact = targets[strength, end]
            if refusal is not None:
                point = bounds[strength, levels[0]]
                center = float(point.lower if side < 0 else point.upper)
                ends[strength, end] = End(target, exact, center, math.nan, {}, (math.nan, math.nan))
                continue
            limits: dict[float, float] = {}
            shape: dict[float, tuple[float, float, tuple[float, float]]] = {}
            for level in levels:
                item = bounds[strength, level]
                reported = float(item.ci_lower if side < 0 else item.ci_upper)
                if parameter is None:
                    center, std_error, interval = _regime_end(result, name, elements, item, side)
                    _check_limit(f"{where} {end}", interval[0 if side < 0 else 1], reported)
                else:
                    read = rules.end_reading(cell, result, parameter, elements, item, end)
                    center, std_error, interval = read.center, read.std_error, read.interval
                limits[level] = reported
                shape[level] = (center, std_error, interval)
            center, std_error, interval = shape[MEASURED_LEVEL]
            ends[strength, end] = End(target, exact, center, std_error, limits, interval)
    return Reading(ends, refusal, fault, str(result[name].inference))


def _regime_targets(
    cell: str, label: str, reads: Mapping[str, Sequence[float]]
) -> dict[tuple[str, str], tuple[float, float]]:
    psi, sigma2, nu2 = regimes.population_terms(cell, label)
    out = {}
    for strength in reads:
        bias = rules.strength_of(*STRENGTHS[strength]) * math.sqrt(sigma2 * nu2)
        for end, side in ENDS.items():
            out[strength, end] = (psi + side * bias, psi + side * bias)
    return out


def measured(
    cell: str, frame: pd.DataFrame, fold_seed: int, reads: Mapping[str, Sequence[float]] = READS
) -> dict[str, Reading]:
    """Fit one draw of ``cell`` and read every limit of every parameter.

    Parameters
    ----------
    cell : str
        One of :data:`CELLS`.
    frame : pandas.DataFrame
        The sample.
    fold_seed : int
        The seed of an S cell's folds. The O cells fit in sample.
    reads : mapping
        The levels to read at each strength.

    Returns
    -------
    dict
        Each parameter's :class:`Reading`.
    """
    readings: dict[str, Reading] = {}
    if cell not in RULE_CELLS:
        fitted = regimes.fit(cell, frame)
        for label in labels(cell):
            result, name = regimes.parameter_result(cell, fitted, label)
            targets = _regime_targets(cell, label, reads)
            readings[label] = read_parameter(cell, label, result, name, targets, reads)
        return readings
    with rules.base.solver_warning_count():
        fitted = rules.fit(cell, frame, fold_seed)
        splits: dict[float | None, list[rules.SplitRules]] = {}
        for parameter in rules.PARAMETERS[cell]:
            if parameter.level not in splits:
                splits[parameter.level] = rules.split_rules(cell, fitted, parameter.level)
            truth = rules.parameter_truth(cell, parameter, splits[parameter.level])
            targets = {}
            for strength in reads:
                value = rules.strength_of(*STRENGTHS[strength])
                for end in ENDS:
                    targets[strength, end] = (truth.target(end, value), truth.exact(end, value))
            result = rules.result_of(fitted, cell, parameter)
            readings[parameter.label] = read_parameter(
                cell, parameter.label, result, parameter.name, targets, reads
            )
    return readings


def draw(cell: str, n: int, seed: int) -> pd.DataFrame:
    """One sample of ``cell``'s law."""
    if cell in RULE_CELLS:
        return rules.draw(cell, n, seed)
    if cell in regimes.CELLS:
        return regimes.draw_from_seed(cell, n, seed)[0]
    raise KeyError(f"{STUDY.slug} has no scenario {cell!r}")


# ------------------------------------------------------------------------- the primary phase


def draw_from_seed(scenario: str, n: int, seed: int) -> tuple[pd.DataFrame, dict[str, float]]:
    """One primary sample from an explicit seed; an S cell's truth depends on its fit."""
    return draw(scenario, n, seed), {}


def draw_scenario(scenario: str, n: int, replicate: int) -> tuple[pd.DataFrame, dict[str, float]]:
    """Replication ``replicate`` of ``scenario``, from this study's declared seed."""
    return draw_replicate(STUDY, draw_from_seed, scenario, n, replicate)


def _primary(key: tuple[str, int, int], frame: pd.DataFrame) -> list[dict[str, Any]]:
    cell, replicate, n = key
    fold_seed = stream_seed(STUDY, "fold_partition", "primary", cell, replicate)
    readings = measured(cell, frame, fold_seed, {PRIMARY_STRENGTH: (MEASURED_LEVEL,)})
    refused = {
        label: reading.refusal
        for label, reading in readings.items()
        if reading.refusal is not None and gated(cell, label)
    }
    if refused:
        raise rules.LimitRefused(cell, refused)
    rows = []
    for label, reading in readings.items():
        if not gated(cell, label):
            continue
        for end in ENDS:
            read = reading.ends[PRIMARY_STRENGTH, end]
            low, high = read.interval
            rows.append(
                {
                    "implementation": STUDY.implementation,
                    "scenario": cell,
                    "replicate": replicate,
                    "n": n,
                    "estimand": f"{label}_{end}",
                    "truth": read.target,
                    "estimate": read.center,
                    "inference_estimate": read.center,
                    "std_error": read.std_error,
                    "ci_lower": low,
                    "ci_upper": high,
                    "inference_scale": "identity",
                    "covered": int(low <= read.target <= high),
                    "initial_estimate": math.nan,
                }
            )
    return rows


def _sample(key: tuple[str, int, int]) -> pd.DataFrame:
    cell, replicate, n = key
    return draw(cell, n, replicate_seed(STUDY, cell, replicate))


def draw_and_fit(*, replicates: int, n: int, n_jobs: int = STUDY_JOBS) -> replication.PhaseResult:
    """Draw and fit every primary replication."""
    outcomes = replication.fit_primary(
        [(cell, replicate, n) for cell in STUDY.scenarios for replicate in range(replicates)],
        _primary,
        draw=_sample,
        rows_at=None,
        n_jobs=n_jobs,
        implementation=STUDY.implementation,
        seed_of=lambda key: replicate_seed(STUDY, key[0], key[1]),
    )
    rows = pd.DataFrame([row for fitted in outcomes.kept for row in fitted])
    return replication.result(outcomes, rows.loc[:, list(REPLICATE_COLUMNS)])
