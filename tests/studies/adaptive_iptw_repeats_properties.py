r"""Property families of ``adaptive-iptw-repeats`` (X81 (a)).

The tables :data:`~tests.studies.adaptive_iptw_repeats.SCENES` and
:data:`~tests.studies.adaptive_iptw_repeats.READERS` are the one list of what a stream draws,
what it fits and what each cell reads.  The row writers and the convergence columns are the gate
study's (:mod:`tests.studies.adaptive_iptw_properties`).

==========================  =====================================================================
family                      cells and rule
==========================  =====================================================================
``interval_calibration``    the twenty known-mechanism cells of law PD at ``repeats=5``: the
                            shared calibration rule on the 99% interval of the SE ratio and of
                            the coverage.  A ratio key (``rr``, ``or``) is read on the log scale
``bias``                    the estimated-mechanism cells: the 99% interval of the standardized
                            bias inside the margin (positive), or beyond it (the control)
``spread``                  the plug-in SE over the empirical SD of the parametric fit of law VL1
                            (reported, no verdict)
``repeat_stability``        on one fixed sample of law PD, across 400 fold seeds: the SD of the
                            five-draw report over the SD of draw 0 alone, with its paired 99%
                            bootstrap interval (reported, no verdict)
==========================  =====================================================================

**Streams.**  Replicate ``r`` of a scene is ``stream_seed(STUDY, "property_sample", scene, r)``
and its folds are ``stream_seed(STUDY, "property_fit", scene, r)``, with this study's record, so
no draw repeats a draw of the gate study.  The stability scene draws its one sample at
``stream_seed(STUDY, "repeat_stability", "sample")`` and the base seed of trial ``r`` at
``stream_seed(STUDY, "repeat_stability", "fold_seed", r)``.  A replicate that raises is not
redrawn; it costs each cell of its scene one replicate, judged at :data:`FAILURE_BOUND`.
"""

from __future__ import annotations

import math
import warnings
from collections.abc import Sequence
from typing import Any, Final

import pandas as pd

from cleverly.learners.crossfit import CrossFitPlan
from tests.parallel import STUDY_JOBS
from tests.studies import adaptive_iptw_properties as gate_properties
from tests.studies import adaptive_iptw_repeats as study
from tests.studies import canonical_adaptive_iptw as gate
from tests.studies.evidence import property_failures as pf
from tests.studies.evidence import property_verdicts
from tests.studies.evidence.properties import (
    REPLICATE_COLUMNS,
    PropertyCell,
    paired_spread_ratio_interval,
    ratio_intervals,
    replicate_row,
    require_accounted,
)
from tests.studies.evidence.property_verdicts import (
    apply_shared_verdicts,
    calibration_verdicts,
    finish,
)
from tests.studies.evidence.replication import fit_properties, splat
from tests.studies.evidence.seeds import stream_seed

STUDY = study.STUDY
FAILURE_BOUND = study.FAILURE_BOUND
SCENES = study.SCENES
READERS = study.READERS
PROPERTY_CELLS = study.PROPERTY_CELLS
SPREAD_FAMILY = "spread"
STABILITY_FAMILY = "repeat_stability"
BIAS_FAMILIES = ("bias",)
CONVERGENCE_COLUMNS = gate_properties.CONVERGENCE_COLUMNS
#: The two arms of each stability key: the five-draw report and draw 0 alone.
STABILITY_ARMS = study.STABILITY_ARMS
STABILITY_COLUMNS = ("spread_ratio", "spread_ratio_ci_lower", "spread_ratio_ci_upper")
#: The differential's replicate cap: the calibration cells keep their shape at this size.
DIFFERENTIAL_BUDGET: Final[int] = 400

_Key = tuple[str, int, int]

_BY_FIT: dict[tuple[str, str], list[gate.Reader]] = {}
for _reader in READERS:
    _BY_FIT.setdefault((_reader.scene, _reader.fit), []).append(_reader)


def _sample_seed(scene: str, replicate: int) -> int:
    return stream_seed(STUDY, "property_sample", scene, replicate)


def _fit_seed(scene: str, replicate: int) -> int:
    return stream_seed(STUDY, "property_fit", scene, replicate)


def _name(reader: gate.Reader) -> str:
    return f"{reader.family}/{reader.cell}"


def _count(scene: gate.Scene, budget: int | None) -> int:
    return scene.replicates if budget is None else budget


# -------------------------------------------------------------------------------------- rows


def fit_drawn(key: _Key, frame: pd.DataFrame) -> list[dict[str, Any]]:
    """The rows of one scene draw: every fit the scene runs on it, and every cell they fill.

    Parameters
    ----------
    key : tuple
        ``(scene, replicate, budget)``; a budget of 0 is the declared count.
    frame : pandas.DataFrame
        The draw of the scene's law.

    Returns
    -------
    list of dict
        One row per cell the draw fills.
    """
    name, replicate, budget = key
    scene = SCENES[name]
    requested = _count(scene, budget or None)
    truth = gate.truths(scene.law)
    seed = _fit_seed(name, replicate)
    rows: list[dict[str, Any]] = []
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for fit in scene.fits:
            result = study.FITS[fit](frame, scene.n, seed)
            diagnostics = gate_properties.convergence(result)
            for reader in _BY_FIT[(name, fit)]:
                row = gate_properties._estimate_row(
                    reader, result, truth, replicate=replicate, n=scene.n, requested=requested
                )
                rows.append({**row, **diagnostics})
    return rows


def _draw(key: _Key) -> pd.DataFrame:
    """The sample a key fits, a function of the key alone."""
    name, replicate, _ = key
    scene = SCENES[name]
    return gate.draw_frame(scene.law, scene.n, _sample_seed(name, replicate))


def cells_of(key: _Key) -> list[str]:
    """The ``family/cell`` names the key's rows fill."""
    scene = SCENES[key[0]]
    return [_name(reader) for fit in scene.fits for reader in _BY_FIT[(scene.name, fit)]]


def cell_of(key: _Key) -> str:
    """The fit set whose leading replicates the systematic-failure prefix reads."""
    return f"scene/{key[0]}"


def replicate_of(key: _Key) -> int:
    return key[1]


def payloads(budget: int | None, start: int = 0) -> list[_Key]:
    """Every key of the sampled scenes; ``budget`` caps each cell for a pre-run check."""
    out: list[_Key] = []
    for scene in SCENES.values():
        count = _count(scene, budget)
        out.extend(
            (scene.name, replicate, budget or 0) for replicate in range(start, start + count)
        )
    return out


PROPERTY_WITNESS = property_verdicts.SAMPLE_WITNESS


# ---------------------------------------------------------------------------- repeat stability


def stability_sample() -> pd.DataFrame:
    """The one sample of law PD the stability trials share."""
    return gate.draw_frame("pd", study.N_PD, stream_seed(STUDY, STABILITY_FAMILY, "sample"))


def stability_cells() -> tuple[str, ...]:
    """The ``repeat_stability`` replication cells: each key's two arms."""
    return study.STABILITY_CELLS


def _stability_trial(
    frame: pd.DataFrame, replicate: int, requested: int, base_seed: int
) -> tuple[dict[str, Any], ...]:
    """The five-draw arm fit and draw 0 alone, on the fixed sample at one base seed.

    Draw 0 alone is a ``repeats=1`` fit at the first seed the five-draw plan spawns, so it
    equals the repeated fit's draw 0; the trial checks it.
    """
    truth = gate.truths("pd")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        repeated = study.fit_pd_repeats(frame, study.N_PD, base_seed)
        first = CrossFitPlan(
            n_folds=gate.N_FOLDS, random_state=base_seed, repeats=study.REPEATS
        ).seeds()[0]
        if first is None:
            raise RuntimeError("the labelled stability seed unexpectedly derived None")
        one = study.fit_pd_repeats(frame, study.N_PD, first, repeats=1)
    for key in study.STABILITY_KEYS:
        if repeated.repeats[0].psi[key] != one.repeats[0].psi[key]:
            raise RuntimeError(f"draw 0 alone does not reproduce the five-draw fit's draw 0 {key}")
    rows = []
    for key in study.STABILITY_KEYS:
        for arm, fit in zip(STABILITY_ARMS, (repeated, one), strict=True):
            rows.append(
                replicate_row(
                    property_name=STABILITY_FAMILY,
                    cell=f"{key}__{arm}",
                    role=property_verdicts.DIAGNOSTIC_ROLE,
                    replicate=replicate,
                    n=study.N_PD,
                    requested=requested,
                    truth=float(truth[key]),
                    estimate=fit[key],
                    alpha=STUDY.margins.alpha,
                )
            )
    return tuple(rows)


def _stability_cells_of(payload: tuple[Any, ...]) -> tuple[str, ...]:
    return tuple(f"{STABILITY_FAMILY}/{cell}" for cell in stability_cells())


def _stability_cell_of(payload: tuple[Any, ...]) -> str:
    return STABILITY_FAMILY


def _stability_replicate_of(payload: tuple[Any, ...]) -> int:
    return int(payload[1])


def stability_payloads(budget: int | None, start: int = 0) -> list[tuple[Any, ...]]:
    """The stability trials: the fixed sample and one base seed each."""
    trials = study.R_STABILITY if budget is None else budget
    frame = stability_sample()
    return [
        (frame, replicate, trials, stream_seed(STUDY, STABILITY_FAMILY, "fold_seed", replicate))
        for replicate in range(start, start + trials)
    ]


#: The checkpoint label of the stability loop; the main loop's is ``properties``.
STABILITY_LABEL = "properties/repeat_stability"


def _fit_loops(
    keys: Sequence[_Key], trials: Sequence[tuple[Any, ...]], n_jobs: int
) -> pd.DataFrame:
    """Fit ``keys`` in the main loop and ``trials`` in the stability loop; either may be empty."""
    outcomes = (
        fit_properties(
            keys,
            fit_drawn,
            cells_of=cells_of,
            cell_of=cell_of,
            replicate_of=replicate_of,
            n_jobs=n_jobs,
            draw=_draw,
        )
        if keys
        else []
    )
    stability = (
        fit_properties(
            trials,
            splat(_stability_trial),
            cells_of=_stability_cells_of,
            cell_of=_stability_cell_of,
            replicate_of=_stability_replicate_of,
            n_jobs=n_jobs,
            label=STABILITY_LABEL,
        )
        if trials
        else []
    )
    rows = pd.DataFrame(
        [row for result in outcomes for row in result]
        + [row for trial in stability for row in trial]
    )
    return rows.reindex(columns=[*REPLICATE_COLUMNS, *CONVERGENCE_COLUMNS]).sort_values(
        ["property", "cell", "replicate"], ignore_index=True
    )


def generate_property_rows(*, n_jobs: int = STUDY_JOBS, budget: int | None = None) -> pd.DataFrame:
    """Fit every property replication; ``budget`` caps each cell for a pre-run check."""
    return _fit_loops(payloads(budget), stability_payloads(budget), n_jobs)


def shard_payloads(
    shard: tuple[int, int], budget: int | None = None
) -> tuple[list[_Key], list[tuple[Any, ...]]]:
    """The main-loop keys and the stability trials of shard ``(index, total)`` of the run.

    Shard ``i`` holds the ``i``-th contiguous block of the ``pd_repeats`` replicates.  The last
    shard also holds every key of the smaller scenes and every stability trial, so the shards
    are disjoint and cover :func:`payloads` and :func:`stability_payloads`.

    Raises
    ------
    ValueError
        When ``shard`` is not one of ``1/k`` to ``k/k``, or ``k`` does not divide the
        ``pd_repeats`` count.
    """
    index, total = shard
    if not 1 <= index <= total:
        raise ValueError(f"shard {index}/{total} is not one of 1/{total} to {total}/{total}")
    keys = payloads(budget)
    calibration = [key for key in keys if key[0] == "pd_repeats"]
    if len(calibration) % total:
        raise ValueError(f"{total} shards do not divide {len(calibration)} pd_repeats replicates")
    size = len(calibration) // total
    mine = calibration[(index - 1) * size : index * size]
    if index < total:
        return mine, []
    return mine + [key for key in keys if key[0] != "pd_repeats"], stability_payloads(budget)


def generate_shard_rows(
    shard: tuple[int, int], *, n_jobs: int = STUDY_JOBS, budget: int | None = None
) -> pd.DataFrame:
    """Fit one shard's property replications (:func:`shard_payloads`), for a split run."""
    keys, trials = shard_payloads(shard, budget)
    return _fit_loops(keys, trials, n_jobs)


def shard_checkpoints(
    shard: tuple[int, int] | None, budget: int | None = None
) -> list[tuple[str, str, int]]:
    """The ``(label, cell, replicate)`` of every property checkpoint of one shard, or the run."""
    if shard is None:
        keys, trials = payloads(budget), stability_payloads(budget)
    else:
        keys, trials = shard_payloads(shard, budget)
    return [("properties", cell_of(key), replicate_of(key)) for key in keys] + [
        (STABILITY_LABEL, _stability_cell_of(trial), _stability_replicate_of(trial))
        for trial in trials
    ]


def smoke_keys(draws: int, start: int = 0) -> list[_Key]:
    """Keys of a smoke on replicate ids ``start`` to ``start + draws - 1`` of every scene."""
    return payloads(draws, start)


def fit_keys(keys: Sequence[_Key]) -> list[list[dict[str, Any]]]:
    """Fit keys in this process, for a smoke outside the driver."""
    return [fit_drawn(key, _draw(key)) for key in keys]


def fit_stability(trials: int, start: int = 0) -> list[tuple[dict[str, Any], ...]]:
    """Fit stability trials in this process, for a smoke outside the driver."""
    return [_stability_trial(*payload) for payload in stability_payloads(trials, start)]


# ------------------------------------------------------------------------------ declaration


class DeclaredLaw:
    """The law a declared cell reads: one scene's law, with its exact truths.

    A ratio key carries a ``log_`` twin, the value its rows record.
    """

    def __init__(self, law: str, name: str) -> None:
        self.law = law
        self.name = f"adaptive_iptw_repeats__{name}"

    def truth(self) -> dict[str, float]:
        values = dict(gate.truths(self.law))
        for key in gate.RATIO_KEYS & set(values):
            values[f"log_{key}"] = math.log(values[key])
        return values


def declared_cells() -> tuple[PropertyCell, ...]:
    """Every sampled cell, with its role, estimand, size and replicate count."""
    cells = [
        PropertyCell(
            property=reader.family,
            cell=reader.cell,
            dgp=DeclaredLaw(SCENES[reader.scene].law, reader.scene),
            outcome_learner=lambda: None,
            treatment_learner=lambda: None,
            n=SCENES[reader.scene].n,
            replicates=SCENES[reader.scene].replicates,
            seed=stream_seed(STUDY, "property_sample", reader.scene, 0),
            role=reader.role,
            estimand=f"log_{reader.key}" if reader.key in gate.RATIO_KEYS else reader.key,
        )
        for reader in READERS
    ]
    seed = stream_seed(STUDY, STABILITY_FAMILY, "sample")
    for cell in stability_cells():
        cells.append(
            PropertyCell(
                property=STABILITY_FAMILY,
                cell=cell,
                dgp=DeclaredLaw("pd", STABILITY_FAMILY),
                outcome_learner=lambda: None,
                treatment_learner=lambda: None,
                n=study.N_PD,
                replicates=study.R_STABILITY,
                seed=seed,
                role=property_verdicts.DIAGNOSTIC_ROLE,
                estimand=cell.split("__", 1)[0],
            )
        )
    return tuple(cells)


def differential_cells() -> frozenset[str]:
    """The ``family/cell`` names the property differential reads: every verdict cell."""
    return frozenset(
        _name(reader) for reader in READERS if reader.role != property_verdicts.DIAGNOSTIC_ROLE
    )


# ------------------------------------------------------------------------------------ verdicts


def bias_verdicts(summary: pd.DataFrame) -> None:
    """A positive row passes on its equivalence endpoint and the control on its discrimination."""
    member = summary["property"].isin(BIAS_FAMILIES)
    positive = member & (summary["role"] == "positive")
    control = member & (summary["role"] == "control")
    if (member & ~(positive | control)).any():
        raise ValueError("bias cells need a positive or control role")
    summary.loc[positive, "passed"] = summary.loc[positive, "bias_equivalent"]
    summary.loc[control, "passed"] = summary.loc[control, "bias_discriminated"]


def spread_reading(summary: pd.DataFrame, rows: pd.DataFrame) -> None:
    """The spread family reports its SE ratio with the 99% interval and states no verdict."""
    margins = STUDY.margins
    for index in summary.index[summary["property"] == SPREAD_FAMILY]:
        cell = str(summary.loc[index, "cell"])
        group = rows.loc[(rows["property"] == SPREAD_FAMILY) & (rows["cell"] == cell)]
        interval = ratio_intervals(
            group,
            replicates=margins.bootstrap_replicates,
            confidence_level=margins.confidence_level,
            seed=stream_seed(STUDY, SPREAD_FAMILY, cell),
            bound=None,
            truth_varies=STUDY.truth_varies_by_replicate,
        )["se_ratio"]
        summary.loc[index, "se_ratio_ci_lower"] = interval.low
        summary.loc[index, "se_ratio_ci_upper"] = interval.high
        summary.loc[index, "passed"] = True
        summary.loc[index, "property_passed"] = True


def stability_reading(summary: pd.DataFrame, rows: pd.DataFrame) -> None:
    """Each stability key reports SD(five draws) / SD(draw 0) over fold seeds, with no verdict."""
    stability = rows.loc[rows["property"] == STABILITY_FAMILY]
    if stability.empty:
        return
    require_accounted(stability)
    margins = STUDY.margins
    for key in study.STABILITY_KEYS:
        numerator, denominator = (
            stability.loc[stability["cell"] == f"{key}__{arm}"] for arm in STABILITY_ARMS
        )
        paired = paired_spread_ratio_interval(
            numerator,
            denominator,
            replicates=margins.bootstrap_replicates,
            confidence_level=margins.confidence_level,
            seed=stream_seed(STUDY, STABILITY_FAMILY, "bootstrap", key),
        )
        for arm in STABILITY_ARMS:
            index = summary.index[
                (summary["property"] == STABILITY_FAMILY) & (summary["cell"] == f"{key}__{arm}")
            ]
            summary.loc[index, "spread_ratio"] = paired.ratio
            summary.loc[index, "spread_ratio_ci_lower"] = paired.interval.low
            summary.loc[index, "spread_ratio_ci_upper"] = paired.interval.high
            summary.loc[index, "passed"] = True
            summary.loc[index, "property_passed"] = True


def summarize_properties(rows: pd.DataFrame) -> pd.DataFrame:
    """The shared verdicts and the study's own declared rules."""
    summary, rates = apply_shared_verdicts(
        rows, STUDY, extra_columns=STABILITY_COLUMNS, rate_labels=()
    )
    calibration_verdicts(summary, margins=STUDY.margins)
    bias_verdicts(summary)
    spread_reading(summary, rows)
    stability_reading(summary, rows)
    return gate_properties.convergence_reading(finish(summary, rates), rows)


def _bias_rule() -> pf.FamilyRule:
    return pf.FamilyRule(
        families=frozenset(BIAS_FAMILIES),
        shared="bias_verdicts",
        clauses=(
            pf.bias_clause("bias equivalent", kind="equivalent", applies=pf.roles("positive")),
            pf.bias_clause("bias discriminated", kind="beyond", applies=pf.roles("control")),
        ),
    )


#: The failure accounting's declared rules.  The calibration family reads the shared rule
#: (:data:`~tests.studies.evidence.property_verdicts.FAMILY_RULES`); the spread and stability
#: families are diagnostic and carry none.
PROPERTY_RULES = (_bias_rule(),)

__all__ = [
    "FAILURE_BOUND",
    "PROPERTY_CELLS",
    "PROPERTY_RULES",
    "PROPERTY_WITNESS",
    "declared_cells",
    "differential_cells",
    "fit_keys",
    "fit_stability",
    "generate_property_rows",
    "generate_shard_rows",
    "shard_checkpoints",
    "shard_payloads",
    "smoke_keys",
    "summarize_properties",
]
