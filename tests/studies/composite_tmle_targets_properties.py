"""Property families of ``composite-tmle-targets`` (X239 plan section 5), and their verdicts.

The cells are fixed before any run.  Every cell runs at n = 3,000:

===========================  ==========================================  ========  ==============
family                       cells                                       role      R
===========================  ==========================================  ========  ==============
``interval_calibration``     ``<setting>__<law>__<target>__<suffix>``    positive  10,000
..                           ``tables__<law>__<target>__untargeted_...`` control   (its draws)
..                           shrunken-SE and noise, 4 labels             control   (its draws)
``target_bias``              the calibration positives' names            positive  (their draws)
..                           ``drift__<law>__<target>__untargeted_...``  control   (its draws)
``corrected_mar_inference``  ``guarded__three_arm__<target>__<wrong>``   both      1,600
``common_error``             ``tables__binary__<target>__one_sd_shift``  reported  (its draws)
===========================  ==========================================  ========  ==============

Each setting draws its own sample stream for each law, and so does each guarded configuration
with a wrong nuisance.  The targets of one fit share its draws.

**Rules.**

- ``interval_calibration`` reads the shared calibration rule: the 99% interval of the SE ratio
  inside [0.93, 1.07] and the exact 99% interval of coverage inside [0.92, 0.98].  An
  ``untargeted_control`` is the plug-in of the ``tables`` fit with the targeted standard error.
  The tables are the truth, so the plug-in is unbiased, and it varies only with the sample of
  ``W``: its SE ratio must lie above the band.
- ``target_bias`` reads the bias, which the calibration rule does not: the 99% interval lies
  inside 0.25 of the estimate's SD.  Its controls are the plug-ins of the ``drift`` fit, whose
  outcome regression is a constant.  A constant has no spread, so any bias would exceed a margin
  read against its own SD.  Each control therefore reads its margin against the SD of the
  **targeted** estimate on the same draws (:func:`_scale_untargeted_bias`).
- ``corrected_mar_inference`` reads the rule of ``composite-missing-drtmle`` for its other two
  pairs, on that study's drift tables: a positive is unbiased, its 99% lower coverage limit is at
  least 0.90 and its SE ratio lies in [0.80, 1.20]; the ``both_wrong`` control is biased beyond
  the margin.  The wrong mechanism lowers the effective count of an arm, so most
  ``mechanism_drift`` fits carry the sparse-arm status.  The cells read robustness and not the
  calibration of a supported fit.
- ``common_error`` is reported.  It adds one SD of ``ey1`` to both means of the two-arm law.  The
  difference does not move, and the intervals of the means undercover: evidence on a difference
  could not support the means.

A replication that raises is not redrawn; the failure accounting of
``docs/development/method-benchmarking.md`` applies at :data:`FAILURE_BOUND`.
"""

from __future__ import annotations

import dataclasses
from collections.abc import Mapping
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import norm

from tests.parallel import STUDY_JOBS
from tests.studies import _composite_targets_law as law
from tests.studies import canonical_composite_tmle_targets as study
from tests.studies import composite_drtmle_properties as parent
from tests.studies.evidence import property_verdicts
from tests.studies.evidence.inference import standardized_bias_verdict
from tests.studies.evidence.properties import (
    REPLICATE_COLUMNS,
    PropertyCell,
    control_row,
    payload_replicate,
)
from tests.studies.evidence.property_verdicts import (
    DIAGNOSTIC_ROLE,
    apply_shared_verdicts,
    bias_role_verdicts,
    calibration_controls,
    calibration_derived,
    calibration_verdicts,
    finish,
    reported_verdicts,
    robustness_verdicts,
)
from tests.studies.evidence.replication import fit_properties, splat_draw, splat_drawn
from tests.studies.evidence.schema import reported_inference, reported_pvalue
from tests.studies.evidence.seeds import stream_seed

STUDY = study.STUDY
FAILURE_BOUND = study.FAILURE_BOUND
CRITICAL = float(norm.ppf(1.0 - STUDY.margins.alpha / 2.0))
SHRUNKEN_SE_FACTOR = 0.70

N = study.PRIMARY_N
#: The replications of each setting and law, sized by the committed pilot so that every gated cell
#: of the study passes together with probability at least 0.90.  The design test recomputes it.
CALIBRATION_REPLICATES = 10_000
#: The replications of each guarded configuration with a wrong nuisance.
CORRECTED_REPLICATES = 1_600

CALIBRATION = "interval_calibration"
BIAS = "target_bias"
CORRECTED = "corrected_mar_inference"
COMMON_ERROR = "common_error"
UNTARGETED = "untargeted_control"

#: The settings and laws a calibration key fits; the guarded setting has the three-arm law only.
CALIBRATION_FITS = tuple(
    (setting, scenario)
    for setting in law.SETTINGS
    for scenario in law.SCENARIOS
    if law.names(scenario, setting)
)
#: The nuisance tables of each guarded configuration, those of ``composite-missing-drtmle``.
_WRONG_OUTCOME = {"mu": np.full_like(law.LAWS[law.THREE_ARM].mu, parent.WRONG_MU)}
_WRONG_MECHANISM = {
    "g": parent.WRONG_G[law.THREE_ARM],
    "recorded": parent.WRONG_RECORDED,
}
TABLES: Mapping[str, Mapping[str, np.ndarray]] = {
    "outcome_drift": _WRONG_OUTCOME,
    "mechanism_drift": _WRONG_MECHANISM,
    "both_wrong": _WRONG_OUTCOME | _WRONG_MECHANISM,
}

#: The efficiency bound of each controlled target, which sizes its noise.
EFFICIENCY_SD = {
    study.label("tables", scenario, name): law.efficiency_sd(scenario, name)
    for scenario, names in study.CONTROLLED_TARGETS.items()
    for name in names
}
#: The common error of :data:`COMMON_ERROR`: one SD of ``ey1`` at the efficiency bound.
COMMON_SHIFT = law.efficiency_sd(law.BINARY, "ey1") / float(np.sqrt(N))

#: Each fitted calibration cell to the rows derived from it without a fit.
DERIVED_CELLS: dict[str, tuple[str, ...]] = calibration_derived(study.CONTROLLED_LABELS)
for _name in study.COMMON_ERROR_TARGETS:
    _label = study.label("tables", law.BINARY, _name)
    _parent = f"{CALIBRATION}/{_label}__correctly_specified"
    DERIVED_CELLS[_parent] = (
        *DERIVED_CELLS.get(_parent, ()),
        f"{COMMON_ERROR}/{_label}__one_sd_shift",
    )

#: The draw-level statistic the accounting reports for each lost replicate.
PROPERTY_WITNESS = property_verdicts.SAMPLE_WITNESS

Payload = tuple[str, str, int, int, int, int, str]


def _on_inference_scale(scenario: str, name: str, value: float) -> float:
    """A value of a functional on the scale of its interval: the log for a ratio."""
    return float(np.log(value)) if law.FUNCTIONALS[scenario][name].is_ratio else float(value)


def specs() -> list[tuple[str, str, int, str]]:
    """Every sampled group, as ``(family, scenario, replicates, configuration)``.

    The configuration is a setting for a calibration group, and a wrong-nuisance configuration
    of the guarded fit otherwise.
    """
    return [
        *(
            (CALIBRATION, scenario, CALIBRATION_REPLICATES, setting)
            for setting, scenario in CALIBRATION_FITS
        ),
        *(
            (CORRECTED, law.THREE_ARM, CORRECTED_REPLICATES, configuration)
            for configuration in study.CONFIGURATIONS
        ),
    ]


def _roles(family: str, scenario: str, configuration: str) -> dict[tuple[str, str], tuple]:
    """Each fitted ``(property, cell)`` of a group: its role, its target, and whether it is the
    untargeted plug-in."""
    if family == CORRECTED:
        role = "control" if configuration == "both_wrong" else "positive"
        return {
            (CORRECTED, f"{study.label('guarded', scenario, name)}__{configuration}"): (
                role,
                name,
                False,
            )
            for name in law.names(scenario, "guarded")
        }
    out: dict[tuple[str, str], tuple] = {}
    for name in law.names(scenario, configuration):
        label = study.label(configuration, scenario, name)
        positive = f"{label}__{study.POSITIVE_SUFFIXES[configuration]}"
        out[(CALIBRATION, positive)] = ("positive", name, False)
        out[(BIAS, positive)] = ("positive", name, False)
        if configuration == "tables":
            out[(CALIBRATION, f"{label}__{UNTARGETED}")] = ("control", name, True)
        if configuration == "drift":
            out[(BIAS, f"{label}__{UNTARGETED}")] = ("control", name, True)
    return out


def _draw(payload: Payload) -> pd.DataFrame:
    """One replication's sample, a function of the key alone."""
    return law.draw(payload[1], payload[3], payload[5])


def _fit_replication(payload: Payload, frame: pd.DataFrame) -> list[dict[str, Any]]:
    """Every row one sample fills, each on the scale of its interval."""
    family, scenario, replicate, n, requested, _, configuration = payload
    if family == CORRECTED:
        estimates, plug_ins = study.fits(frame, scenario, "guarded", tables=TABLES[configuration])
    else:
        estimates, plug_ins = study.fits(frame, scenario, configuration)
    truths = law.truths(scenario)
    rows = []
    for (property_name, cell), (role, name, untargeted) in _roles(
        family, scenario, configuration
    ).items():
        estimate = estimates[name]
        std_error, low, high = reported_inference(estimate)
        value = plug_ins[name] if untargeted else float(estimate.psi)
        row = control_row(
            property_name=property_name,
            cell=cell,
            replicate=replicate,
            n=n,
            requested=requested,
            truth=_on_inference_scale(scenario, name, truths[name]),
            estimate=_on_inference_scale(scenario, name, value),
            standard_error=std_error,
            critical=CRITICAL,
            role=role,
        )
        if not untargeted:
            # A targeted row reads the interval and the test that the fit reports.
            row["covered"] = int(low <= truths[name] <= high)
            row["rejected"] = int(reported_pvalue(estimate) < STUDY.margins.alpha)
        rows.append(row)
    return rows


def group_of(key: tuple[Payload]) -> str:
    """The fit set a key belongs to."""
    family, scenario, *_, configuration = key[0]
    return f"{family}/{scenario}/{configuration}"


def cells_of(key: tuple[Payload]) -> list[str]:
    """The ``property/cell`` names a key's rows and their derived rows fill."""
    family, scenario, *_, configuration = key[0]
    fitted = [f"{name}/{cell}" for name, cell in _roles(family, scenario, configuration)]
    return fitted + [derived for cell in fitted for derived in DERIVED_CELLS.get(cell, ())]


#: The property phase's fit and draw of one key, which the pilot shares.
fit_payload = splat_drawn(_fit_replication)
draw_payload = splat_draw(_draw)


def payloads(budget: int | None = None) -> list[tuple[Payload]]:
    """Every replication key; ``budget`` caps each group for a smoke run."""
    out: list[tuple[Payload]] = []
    for family, scenario, replicates, configuration in specs():
        requested = replicates if budget is None else min(budget, replicates)
        for replicate in range(requested):
            seed = stream_seed(STUDY, "property_sample", family, scenario, configuration, replicate)
            out.append(((family, scenario, replicate, N, requested, seed, configuration),))
    return out


class DeclaredLaw:
    """The law a declared cell reads, with its exact truths on the scale of the intervals."""

    def __init__(self, scenario: str) -> None:
        self.scenario = scenario
        self.name = f"composite_tmle_targets__{study.LAW_LABELS[scenario]}"

    def truth(self) -> dict[str, float]:
        return {
            name: _on_inference_scale(self.scenario, name, value)
            for name, value in law.truths(self.scenario).items()
        }


def declared_cells() -> tuple[PropertyCell, ...]:
    """Every cell, the derived ones included."""
    fitted = {
        f"{property_name}/{cell}": PropertyCell(
            property=property_name,
            cell=cell,
            dgp=DeclaredLaw(scenario),
            outcome_learner=lambda: None,
            treatment_learner=lambda: None,
            n=N,
            replicates=replicates,
            seed=stream_seed(STUDY, "property_sample", family, scenario, configuration, 0),
            role=role,
            estimand=name,
            fit_kwargs={"configuration": configuration},
        )
        for family, scenario, replicates, configuration in specs()
        for (property_name, cell), (role, name, _) in _roles(
            family, scenario, configuration
        ).items()
    }
    derived = [
        dataclasses.replace(
            fitted[source],
            property=target.split("/", 1)[0],
            cell=target.split("/", 1)[1],
            role=DIAGNOSTIC_ROLE if target.startswith(f"{COMMON_ERROR}/") else "control",
        )
        for source, targets in DERIVED_CELLS.items()
        for target in targets
    ]
    return (*fitted.values(), *derived)


def common_error_rows(rows: pd.DataFrame) -> pd.DataFrame:
    """The two-arm rows after :data:`COMMON_SHIFT` is added to both means.

    The difference keeps its estimate, because the error cancels.
    """
    out = []
    for name in study.COMMON_ERROR_TARGETS:
        label = study.label("tables", law.BINARY, name)
        source = rows.loc[
            (rows["property"] == CALIBRATION) & (rows["cell"] == f"{label}__correctly_specified")
        ].copy()
        source["property"] = COMMON_ERROR
        source["cell"] = f"{label}__one_sd_shift"
        source["role"] = DIAGNOSTIC_ROLE
        if law.FUNCTIONALS[law.BINARY][name].statistic == "ey":
            source["estimate"] += COMMON_SHIFT
        error = (source["estimate"] - source["truth"]).abs()
        source["covered"] = (error <= CRITICAL * source["std_error"]).astype(int)
        source["rejected"] = (source["estimate"].abs() > CRITICAL * source["std_error"]).astype(int)
        out.append(source)
    return pd.concat(out, ignore_index=True)


def with_derived(rows: pd.DataFrame) -> pd.DataFrame:
    """The fitted rows, the calibration controls and the reported common error."""
    controls = calibration_controls(
        rows,
        STUDY,
        labels=study.CONTROLLED_LABELS,
        efficiency_bounds=EFFICIENCY_SD,
        calibration_n=N,
        shrunken_se_factor=SHRUNKEN_SE_FACTOR,
        critical=CRITICAL,
    )
    return pd.concat([rows, controls, common_error_rows(rows)], ignore_index=True)


def generate_property_rows(*, n_jobs: int = STUDY_JOBS, budget: int | None = None) -> pd.DataFrame:
    """Fit every property replication; ``budget`` caps each group for a smoke run."""
    outcomes = fit_properties(
        payloads(budget),
        fit_payload,
        cells_of=cells_of,
        cell_of=group_of,
        replicate_of=payload_replicate,
        n_jobs=n_jobs,
        draw=draw_payload,
        derived=DERIVED_CELLS,
    )
    rows = with_derived(pd.DataFrame([row for result in outcomes for row in result]))
    return rows.loc[:, list(REPLICATE_COLUMNS)].sort_values(
        ["property", "cell", "replicate"], ignore_index=True
    )


def _scale_untargeted_bias(summary: pd.DataFrame, rows: pd.DataFrame) -> None:
    """Read each untargeted bias against the SD of the targeted estimate on the same draws.

    The four columns of the bias verdict are rewritten together, so that the published margin is
    the one the verdict read.
    """
    margins = STUDY.margins
    for index in summary.index[
        (summary["property"] == BIAS) & summary["cell"].str.endswith(f"__{UNTARGETED}")
    ]:
        cell = str(summary.loc[index, "cell"])
        targeted = f"{cell.removesuffix(UNTARGETED)}{study.POSITIVE_SUFFIXES['drift']}"
        paired = (summary["property"] == BIAS) & (summary["cell"] == targeted)
        own = rows.loc[(rows["property"] == BIAS) & (rows["cell"] == cell)]
        verdict = standardized_bias_verdict(
            (own["estimate"] - own["truth"]).to_numpy(dtype=float),
            margin=margins.standardized_bias,
            confidence_level=margins.confidence_level,
            scale=float(summary.loc[paired, "empirical_se"].iloc[0]),
        )
        summary.loc[index, "bias_margin"] = verdict.margin
        summary.loc[index, "standardized_bias"] = verdict.standardized
        summary.loc[index, "bias_equivalent"] = verdict.equivalent
        summary.loc[index, "bias_discriminated"] = verdict.discriminated


def summarize_properties(rows: pd.DataFrame) -> pd.DataFrame:
    """The verdict of every cell, by its family's rule."""
    summary, rates = apply_shared_verdicts(rows, STUDY, rate_labels=())
    calibration_verdicts(
        summary,
        margins=STUDY.margins,
        efficiency_band=None,
        positive_suffix=tuple(dict.fromkeys(study.POSITIVE_SUFFIXES.values())),
    )
    _scale_untargeted_bias(summary, rows)
    bias_role_verdicts(summary, families=(BIAS,))
    robustness_verdicts(summary, family=CORRECTED)
    positive = (summary["property"] == CORRECTED) & (summary["role"] == "positive")
    summary.loc[positive, "passed"] = (
        summary.loc[positive, "passed"].astype(bool)
        & (summary.loc[positive, "coverage_ci_lower"] >= STUDY.margins.coverage_floor)
        & summary.loc[positive, "se_ratio"].between(*STUDY.margins.se_ratio_sanity)
    )
    reported_verdicts(summary, families=(COMMON_ERROR,))
    return finish(summary, rates)


#: The failure accounting's declared rules.  The calibration family reads the shared rule.  The
#: necessity rule that comes with the corrected one has no cell here.
_CORRECTED_RULE, _ = property_verdicts.corrected_mar_rules(
    both_wrong_floor=None,
    uncorrected_floor=parent.UNCORRECTED_SCORE_FLOOR,
    correction_ratio=parent.CORRECTION_SCORE_RATIO,
    shared="summarize_properties",
)
PROPERTY_RULES = (_CORRECTED_RULE, property_verdicts.bias_role_rule((BIAS,)))


__all__ = [
    "CALIBRATION_REPLICATES",
    "CORRECTED_REPLICATES",
    "DERIVED_CELLS",
    "FAILURE_BOUND",
    "PROPERTY_RULES",
    "PROPERTY_WITNESS",
    "declared_cells",
    "generate_property_rows",
    "summarize_properties",
]
