r"""Declared evidence for every arm functional of the composite TMLE (``composite-tmle-targets``).

The composite TMLE handles a missing treatment and a missing outcome with one indicator,
:math:`\Delta_A \Delta 1\{A = a\}`.  ``composite-missing-drtmle`` scored one difference of it on
each law, and evidence for a difference does not carry to the means or to the ratios: an error
common to two arms cancels in their difference.  This study scores each arm mean, and the
difference, the risk ratio and the odds ratio of each pair of arms (X239 plan section 5).  It
also scores the pair ``low`` and ``mid`` of the guarded ``DRTMLE``, the one three-arm pair that no
earlier cell read.  Laws, targets and fits are :mod:`tests.studies._composite_targets_law`, and
the property families are :mod:`tests.studies.composite_tmle_targets_properties`:

============================  ================================================================
family                        cells
============================  ================================================================
``interval_calibration``      54 gated positives: 17 targets under each of three TMLE settings,
                              and 3 targets of the guarded fit; the untargeted plug-in of each
                              ``tables`` target, and four shrunken-SE and four noise controls
``target_bias``               the bias of the same 54 positives, on the same draws; the
                              untargeted plug-in of each ``drift`` target
``corrected_mar_inference``   the guarded pair with one wrong nuisance (6 positives) and with
                              both wrong (3 controls)
``common_error`` (reported)   one SD added to both means of the two-arm law
============================  ================================================================

Ratios are read on the log scale, the scale of their intervals.  Every fit is scored, whatever its
support label: conditioning on the label would select draws.

**No comparator.**  R ``drtmle``'s ``out$tmle`` agrees with this fit on the two contrasts that
``composite-missing-drtmle`` paired.  The study reads every cell against its exact truth.

**Publication policy** is ``reporting``.  The red-cell reading is declared in
``tests/canonical/composite_tmle_targets/regenerate.py`` before any run.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import pandas as pd

from tests.parallel import STUDY_JOBS
from tests.studies import _composite_targets_law as law
from tests.studies import canonical_composite_drtmle as parent
from tests.studies.evidence import replication
from tests.studies.evidence.registry import ROOT, Margins, StudyRecord
from tests.studies.evidence.schema import REPLICATE_COLUMNS
from tests.studies.evidence.seeds import draw_replicate, replicate_seed
from tests.studies.point_study_helpers import primary_rows

SLUG = "composite-tmle-targets"
SEED = 20267851
RESAMPLING_SEED = 20267852
FAILURE_BOUND = 0.01
IMPLEMENTATION = "cleverly"

#: Just above the size at which the arm floor of the support label holds on both laws.
PRIMARY_N = 3_000
PRIMARY_REPLICATES = 2_000

#: The short name of each law in a cell name.
LAW_LABELS = {law.BINARY: "binary", law.THREE_ARM: "three_arm"}
#: The suffix of each setting's positive cells.  ``drift`` fits a wrong outcome regression, so
#: its cells do not claim a correct specification.
POSITIVE_SUFFIXES = {
    "tables": "correctly_specified",
    "drift": "outcome_drift",
    "saturated": "correctly_specified",
    "guarded": "correctly_specified",
}
#: The targets with a shrunken-SE and a noise control: one mean and one ratio a law.
CONTROLLED_TARGETS = {law.BINARY: ("ey1", "rr"), law.THREE_ARM: ("ey[mid]", "or[low vs mid]")}
#: The guarded fit's nuisance configurations beside the correct one.
CONFIGURATIONS = ("outcome_drift", "mechanism_drift", "both_wrong")
#: The two-arm targets of the reported ``common_error`` family.
COMMON_ERROR_TARGETS = ("ey0", "ey1", "ate")


def slug(name: str) -> str:
    """A reported name as a cell-name part: ``ate[low vs mid]`` is ``ate_low_vs_mid``."""
    return name.replace("[", "_").replace("]", "").replace(" ", "_")


def label(setting: str, scenario: str, name: str) -> str:
    """The cell label of one target: the setting, the law and the target."""
    return f"{setting}__{LAW_LABELS[scenario]}__{slug(name)}"


def labels(setting: str) -> tuple[str, ...]:
    """The cell labels of every target a setting scores, over both laws."""
    return tuple(
        label(setting, scenario, name)
        for scenario in law.SCENARIOS
        for name in law.names(scenario, setting)
    )


#: The labels with derived calibration controls.
CONTROLLED_LABELS = tuple(
    label("tables", scenario, name)
    for scenario, names in CONTROLLED_TARGETS.items()
    for name in names
)

_POSITIVES = tuple(
    f"{name}__{POSITIVE_SUFFIXES[setting]}" for setting in law.SETTINGS for name in labels(setting)
)
PROPERTY_CELLS: dict[str, tuple[str, ...]] = {
    "interval_calibration": (
        *_POSITIVES,
        *(f"{name}__untargeted_control" for name in labels("tables")),
        *(
            f"{name}__{kind}"
            for name in CONTROLLED_LABELS
            for kind in ("shrunken_se_control", "noise_control")
        ),
    ),
    "target_bias": (
        *_POSITIVES,
        *(f"{name}__untargeted_control" for name in labels("drift")),
    ),
    "corrected_mar_inference": tuple(
        f"{name}__{configuration}" for name in labels("guarded") for configuration in CONFIGURATIONS
    ),
    "common_error": tuple(
        f"{label('tables', law.BINARY, name)}__one_sd_shift" for name in COMMON_ERROR_TARGETS
    ),
}

#: The guarded primaries' published names.  They carry no bracket, so they read as plain keys
#: beside the TMLE's row for the same pair.
GUARDED_PRIMARIES = {f"guarded_{slug(name)}": name for name in law.GUARDED_NAMES}


def estimands(scenario: str) -> tuple[str, ...]:
    """The names a scenario reports: the TMLE's, then the guarded pair's on three arms."""
    names = tuple(law.FUNCTIONALS[scenario])
    return (*names, *GUARDED_PRIMARIES) if scenario == law.THREE_ARM else names


STUDY = StudyRecord(
    name="arm functionals of the composite TMLE",
    slug=SLUG,
    artifacts=ROOT / "tests" / "canonical" / "composite_tmle_targets",
    document="docs/technical-reference/method-evidence/composite-tmle-targets.md",
    anchor="arm-functionals-of-the-composite-tmle",
    scenarios={scenario: estimands(scenario) for scenario in law.SCENARIOS},
    replicates=PRIMARY_REPLICATES,
    n=PRIMARY_N,
    seed=SEED,
    resampling_seed=RESAMPLING_SEED,
    margins=Margins(),
    implementation=IMPLEMENTATION,
    reference=None,
    failure_bound={IMPLEMENTATION: FAILURE_BOUND},
    modules=(
        "tests/studies/canonical_composite_tmle_targets.py",
        "tests/studies/composite_tmle_targets_properties.py",
        "tests/studies/_composite_targets_law.py",
        "tests/studies/canonical_composite_drtmle.py",
        "tests/studies/composite_drtmle_properties.py",
        "tests/studies/mar_arm_indexed_laws.py",
        "tests/discrete_law_mar.py",
        "tests/discrete_law_multi.py",
        "tests/studies/point_study_helpers.py",
        "src/cleverly/estimators/_nuisance.py",
        "src/cleverly/estimators/drtmle.py",
        "src/cleverly/estimators/tmle.py",
        "src/cleverly/fluctuation/iterative.py",
        "src/cleverly/inference/influence.py",
        "tests/studies/evidence/properties.py",
        "tests/studies/evidence/property_verdicts.py",
        "tests/studies/evidence/schema.py",
        "tests/studies/evidence/seeds.py",
    ),
    runner_module="tests.studies.canonical_composite_tmle_targets",
    properties_module="tests.studies.composite_tmle_targets_properties",
    property_cells=PROPERTY_CELLS,
    calibration_efficiency_ratio=False,
    publication_policy="reporting",
)

CONFIGURATION = {
    "construction": "composite indicator Delta_A * Delta * 1{A = a}, in sample",
    "laws": "the two missing-treatment laws of composite-missing-drtmle, unchanged",
    "settings": {
        "tables": "TMLE with the law's nuisance tables",
        "drift": f"TMLE with an outcome regression of {law.DRIFT_MU} and the true mechanisms",
        "saturated": "TMLE with saturated logistic regressions fitted on the sample",
        "guarded": "DRTMLE(guard=('Q', 'g'), reduction='univariate') with the law's tables",
    },
    "references": {name: list(values) for name, values in law.REFERENCES.items()},
    "ratio_scale": "log",
    "reduced_learners": "LinearRegression, LogisticRegression(C=1e6)",
    "g_bounds": list(parent.G_BOUNDS),
    "missingness_bound": parent.NUISANCE_BOUND,
    "max_outer": parent.MAX_OUTER,
    "cross_fit": False,
    "simultaneous_intervals": False,
}


def fits(
    frame: pd.DataFrame,
    scenario: str,
    setting: str,
    *,
    tables: Mapping[str, Any] | None = None,
) -> tuple[dict[str, Any], dict[str, float]]:
    """Every scored estimate of one setting on one sample, and the plug-ins before targeting.

    A three-arm fit compares each arm with one reference, so a TMLE setting fits twice and reads
    the pair ``low`` and ``mid`` from the second fit.  The guarded setting needs the second only.

    Parameters
    ----------
    frame : pandas.DataFrame
        The sample.
    scenario : str
        The law it was drawn from.
    setting : str
        A member of :data:`tests.studies._composite_targets_law.SETTINGS`.
    tables : mapping or None, default None
        Misspecified nuisance tables.

    Returns
    -------
    tuple of dict
        The estimates and the untargeted plug-ins on the natural scale, by reported name.
    """
    names = law.names(scenario, setting)
    estimates: dict[str, Any] = {}
    plug_ins: dict[str, float] = {}
    references = ("mid",) if setting == "guarded" else law.REFERENCES[scenario]
    for reference in references:
        only_pairs = reference == "mid"
        result = law.fit(
            frame,
            law.LAWS[scenario],
            setting,
            reference=reference,
            request=law.STATISTICS if only_pairs else None,
            tables=tables,
        )
        initial = law.values(scenario, law.plug_in_means(result, law.LAWS[scenario]))
        for name in names:
            if name not in estimates and name in result.estimates:
                estimates[name] = result[name]
                plug_ins[name] = initial[name]
    return {name: estimates[name] for name in names}, {name: plug_ins[name] for name in names}


# ---------------------------------------------------------------------------- primary


def draw_from_seed(scenario: str, n: int, seed: int) -> tuple[pd.DataFrame, dict[str, float]]:
    """Draw one primary sample from an explicit seed for the published-seed audit."""
    if scenario not in STUDY.scenarios:
        raise KeyError(f"{STUDY.slug} has no scenario {scenario!r}")
    return law.draw(scenario, n, seed), dict(truth_table()[scenario])


def draw_scenario(scenario: str, n: int, replicate: int) -> tuple[pd.DataFrame, dict[str, float]]:
    """Draw one replication from this study's declared seed."""
    return draw_replicate(STUDY, draw_from_seed, scenario, n, replicate)


def cleverly_rows(
    frame: pd.DataFrame, truth: Mapping[str, float], scenario: str, replicate: int
) -> list[dict[str, Any]]:
    """The primary rows of one sample: the ``tables`` fits, then the guarded one."""
    rows: list[dict[str, Any]] = []
    for setting in ("tables", "guarded"):
        published = (
            {name: name for name in law.FUNCTIONALS[scenario]}
            if setting == "tables"
            else GUARDED_PRIMARIES
            if scenario == law.THREE_ARM
            else {}
        )
        if not published:
            continue
        estimates, plug_ins = fits(frame, scenario, setting)
        rows += primary_rows(
            result={name: estimates[source] for name, source in published.items()},
            truth=truth,
            implementation=IMPLEMENTATION,
            scenario=scenario,
            replicate=replicate,
            estimands=tuple(published),
            initials={name: plug_ins[source] for name, source in published.items()},
            n=len(frame),
        )
    return rows


def _draw(key: tuple[str, int, int]) -> tuple[pd.DataFrame, dict[str, float]]:
    scenario, replicate, n = key
    return draw_scenario(scenario, n, replicate)


def _replicate(
    key: tuple[str, int, int], drawn: tuple[pd.DataFrame, dict[str, float]]
) -> list[dict[str, Any]]:
    scenario, replicate, _ = key
    frame, truth = drawn
    return cleverly_rows(frame, truth, scenario, replicate)


def draw_and_fit(*, replicates: int, n: int, n_jobs: int = STUDY_JOBS) -> replication.PhaseResult:
    """Draw and fit every declared primary replication."""
    outcomes = replication.fit_primary(
        [(scenario, replicate, n) for scenario in law.SCENARIOS for replicate in range(replicates)],
        _replicate,
        draw=_draw,
        rows_at=None,
        n_jobs=n_jobs,
        implementation=STUDY.implementation,
        seed_of=lambda key: replicate_seed(STUDY, key[0], key[1]),
    )
    built = pd.DataFrame([row for rows in outcomes.kept for row in rows])
    return replication.result(outcomes, built.loc[:, list(REPLICATE_COLUMNS)])


def truth_table() -> Mapping[str, Mapping[str, float]]:
    """The exact truth of every primary estimand, by scenario."""
    out: dict[str, dict[str, float]] = {}
    for scenario in law.SCENARIOS:
        truth = law.truths(scenario)
        out[scenario] = {
            name: truth[GUARDED_PRIMARIES.get(name, name)] for name in estimands(scenario)
        }
    return out


__all__ = [
    "CONFIGURATION",
    "PROPERTY_CELLS",
    "STUDY",
    "draw_and_fit",
    "draw_scenario",
    "fits",
    "truth_table",
]
