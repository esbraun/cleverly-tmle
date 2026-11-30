r"""Property families of ``adaptive-iptw-regime-missing-crossfit`` (X81 (b)).

The tables :data:`~tests.studies.adaptive_iptw_regime_missing_crossfit.SCENES` and
:data:`~tests.studies.adaptive_iptw_regime_missing_crossfit.READERS` are the one list of what a
stream draws, what it fits and what each cell reads.  The row writers, the verdicts and the
convergence columns are the gate study's (:mod:`tests.studies.adaptive_iptw_properties`).

========================  ========================================================================
family                    cells and rule
========================  ========================================================================
``bias``                  the 99% interval of the standardized bias inside the margin.  An
                          estimated mechanism reports no interval, so no coverage or SE ratio is
                          read
``targeting_necessity``   the targeted rule mean beside the untargeted Horvitz-Thompson mean of
                          the same fit, paired by replicate: the targeted row is a bias row, the
                          untargeted row a control that must fail, and the displacement must
                          reach the declared threshold
========================  ========================================================================

**Streams.**  Replicate ``r`` of a scene is ``stream_seed(STUDY, "property_sample", scene, r)``
and its folds are ``stream_seed(STUDY, "property_fit", scene, r)``, with this study's record, so
no draw repeats a draw of the gate study.  A replicate that raises is not redrawn; it costs
each cell of its scene one replicate, judged at :data:`FAILURE_BOUND`.
"""

from __future__ import annotations

import warnings
from collections.abc import Sequence
from typing import Any

import pandas as pd
from scipy.stats import norm

from tests.parallel import STUDY_JOBS
from tests.studies import adaptive_iptw_properties as gate_properties
from tests.studies import adaptive_iptw_regime_missing_crossfit as study
from tests.studies import canonical_adaptive_iptw as gate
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
    finish,
    necessity_verdicts,
)
from tests.studies.evidence.replication import fit_properties
from tests.studies.evidence.schema import reported_inference
from tests.studies.evidence.seeds import stream_seed

STUDY = study.STUDY
FAILURE_BOUND = study.FAILURE_BOUND
SCENES = study.SCENES
READERS = study.READERS
PROPERTY_CELLS = study.PROPERTY_CELLS
CRITICAL = float(norm.ppf(1.0 - STUDY.margins.alpha / 2.0))

NECESSITY = property_verdicts.Necessity(
    family="targeting_necessity",
    labels=tuple(study.NECESSITY_LABELS),
    arms=("targeted", "untargeted"),
    column="untargeted_displacement",
    threshold=study.NECESSITY_THRESHOLD,
)
BIAS_FAMILIES = ("bias",)
CONVERGENCE_COLUMNS = gate_properties.CONVERGENCE_COLUMNS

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


def _estimate_row(
    reader: gate.Reader, result: Any, truth: dict[str, float], **where: Any
) -> dict[str, Any]:
    return replicate_row(
        property_name=reader.family,
        cell=reader.cell,
        role=reader.role,
        truth=float(truth[reader.key]),
        estimate=result[reader.key],
        alpha=STUDY.margins.alpha,
        **where,
    )


def _untargeted_row(
    reader: gate.Reader, result: Any, truth: dict[str, float], **where: Any
) -> dict[str, Any]:
    standard_error, _, _ = reported_inference(result[reader.key])
    return control_row(
        property_name=reader.family,
        cell=reader.cell,
        truth=float(truth[reader.key]),
        estimate=gate.untargeted_value(result, reader.key),
        standard_error=standard_error,
        critical=CRITICAL,
        role=reader.role,
        **where,
    )


_WRITERS = {"estimate": _estimate_row, "untargeted": _untargeted_row}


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
                row = _WRITERS[reader.kind](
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
    """Every key of the study, in scene order; ``budget`` caps each cell for a pre-run check."""
    out: list[_Key] = []
    for scene in SCENES.values():
        count = _count(scene, budget)
        out.extend(
            (scene.name, replicate, budget or 0) for replicate in range(start, start + count)
        )
    return out


PROPERTY_WITNESS = property_verdicts.SAMPLE_WITNESS


def generate_property_rows(*, n_jobs: int = STUDY_JOBS, budget: int | None = None) -> pd.DataFrame:
    """Fit every property replication; ``budget`` caps each cell for a pre-run check."""
    outcomes = fit_properties(
        payloads(budget),
        fit_drawn,
        cells_of=cells_of,
        cell_of=cell_of,
        replicate_of=replicate_of,
        n_jobs=n_jobs,
        draw=_draw,
    )
    rows = pd.DataFrame([row for result in outcomes for row in result])
    return rows.reindex(columns=[*REPLICATE_COLUMNS, *CONVERGENCE_COLUMNS]).sort_values(
        ["property", "cell", "replicate"], ignore_index=True
    )


def smoke_keys(draws: int, start: int = 0) -> list[_Key]:
    """Keys of a smoke on replicate ids ``start`` to ``start + draws - 1`` of every scene."""
    return payloads(draws, start)


def fit_keys(keys: Sequence[_Key]) -> list[list[dict[str, Any]]]:
    """Fit keys in this process, for a smoke outside the driver."""
    return [fit_drawn(key, _draw(key)) for key in keys]


# ------------------------------------------------------------------------------ declaration


class DeclaredLaw:
    """The law a declared cell reads: one scene's law, with its exact truths."""

    def __init__(self, scene: str) -> None:
        self.scene = scene
        self.name = f"adaptive_iptw__{scene}"

    def truth(self) -> dict[str, float]:
        return dict(gate.truths(SCENES[self.scene].law))


def declared_cells() -> tuple[PropertyCell, ...]:
    """Every sampled cell, with its role, estimand, size and replicate count."""
    return tuple(
        PropertyCell(
            property=reader.family,
            cell=reader.cell,
            dgp=DeclaredLaw(reader.scene),
            outcome_learner=lambda: None,
            treatment_learner=lambda: None,
            n=SCENES[reader.scene].n,
            replicates=SCENES[reader.scene].replicates,
            seed=stream_seed(STUDY, "property_sample", reader.scene, 0),
            role=reader.role,
            estimand=reader.key,
        )
        for reader in READERS
    )


# ------------------------------------------------------------------------------------ verdicts


def bias_verdicts(summary: pd.DataFrame) -> None:
    """A positive row passes on its equivalence endpoint."""
    member = summary["property"].isin(BIAS_FAMILIES)
    if (member & (summary["role"] != "positive")).any():
        raise ValueError("every bias cell of this study is positive")
    summary.loc[member, "passed"] = summary.loc[member, "bias_equivalent"]


SUMMARY_COLUMNS = ("untargeted_displacement",)


def summarize_properties(rows: pd.DataFrame) -> pd.DataFrame:
    """The shared verdicts and the study's own declared rules."""
    summary, rates = apply_shared_verdicts(
        rows, STUDY, extra_columns=SUMMARY_COLUMNS, rate_labels=()
    )
    necessity_verdicts(summary, rows, NECESSITY)
    bias_verdicts(summary)
    return gate_properties.convergence_reading(finish(summary, rates), rows)


def _bias_rule() -> pf.FamilyRule:
    return pf.FamilyRule(
        families=frozenset(BIAS_FAMILIES),
        shared="bias_verdicts",
        clauses=(
            pf.bias_clause("bias equivalent", kind="equivalent", applies=pf.roles("positive")),
        ),
    )


#: The failure accounting's declared rules.
PROPERTY_RULES = (_bias_rule(), *property_verdicts.necessity_rules(NECESSITY))

__all__ = [
    "FAILURE_BOUND",
    "NECESSITY",
    "PROPERTY_CELLS",
    "PROPERTY_RULES",
    "PROPERTY_WITNESS",
    "declared_cells",
    "fit_keys",
    "generate_property_rows",
    "smoke_keys",
    "summarize_properties",
]
