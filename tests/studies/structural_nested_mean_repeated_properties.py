r"""Property families of ``structural-nested-mean-repeated`` (X165-F10b, route (d)).

Every fit is :func:`tests.studies.structural_nested_mean_repeated.fit`: the base study's fit of
:mod:`tests.studies.canonical_structural_nested_mean` at two outer folds with eleven splits, or
at a single five-fold split for the ``_k5`` arm.

==========================  ======================================================================
family                      cells, replications and size
==========================  ======================================================================
``interval_calibration``    every estimand of ``S2``, ``H``, ``P``, ``M`` and ``L`` at n = 2,000,
                            at :data:`CALIBRATION_REPLICATES` (2 x 11) and
                            :data:`FIVE_FOLD_REPLICATES` (five folds), with the two derived
                            controls of each label (a shrunken SE and added noise)
``root_n_and_efficiency``   every label of ``S2``, ``H`` and ``L`` at n = 500, 2,000 and 8,000,
                            :data:`LADDER_REPLICATES` per rung (2 x 11)
``root_n_rate``             the rate rows of each ladder label
``split_variance_witness``  ``indep`` (must fail), ``draw0`` and ``nospread`` (descriptive) of every
                            repeated calibration and ladder fit, from its per-split estimates
==========================  ======================================================================

**Paired draws.**  Fit set ``calibration_<setup>``, ``five_fold_<setup>`` and, for ``S2`` and
``H``, ``ladder_<setup>_n_<n>`` draw replicate ``r`` from the base study's sample of the same
base fit-set name (:data:`PAIRED_FIT_SETS`), so the committed ten-fold rows of
``tests/canonical/structural_nested_mean_study/property-replicates.parquet`` pair with them by
replicate.  The base study has no ``L`` ladder: ``ladder_l_n_<n>`` draws this study's own
``property_sample`` stream.  :func:`generate_property_artifacts` publishes three descriptive
artifacts, which gate nothing:

* ``paired-readings.csv``: for each cell with a base partner, the SE-ratio shift, the coverage
  difference and the standardized-bias difference against the ten-fold rows on the same
  replicates, with paired bootstrap intervals (:func:`paired_readings`);
* ``split-redraws.csv``: each fit set's redraw shares (:func:`split_redraws`);
* ``split-spread.csv``: for each repeated cell, the share of fits whose shipped SE exceeds the
  ``nospread`` SE and the mean ratio of the two (:func:`split_spread`).  It is the study-scale
  witness that the spread term of equation (3.14) is present; ``indep`` shows only a gross
  collapse of the split variance.

**Sizing.**  :data:`CALIBRATION_REPLICATES` and :data:`FIVE_FOLD_REPLICATES` are the output of
the sizing rule of :func:`tests.studies.structural_nested_mean_repeated_run.size`, committed in
``tests/canonical/structural_nested_mean_repeated/pilot/sizing.json`` before the run.  Until that
file exists the counts read the costed :data:`PLANNED_REPLICATES`, :data:`SIZED` is ``False``, and
a declared run refuses (:func:`require_sized`); a smoke still runs.

**Rules.**  ``interval_calibration`` reads the shared calibration rule and, on every positive cell,
the 99% standardized-bias interval inside 0.25 SD.  ``root_n_and_efficiency`` reads the shared
ladder rule.  ``split_variance_witness``: an ``indep`` cell passes when its 99% SE-ratio interval
lies wholly below the calibration band; ``draw0`` and ``nospread`` cells are ``diagnostic`` and
state no verdict.

**Failures.**  A replicate whose fit raises a recordable error is recorded and never redrawn.  It
costs each cell its fit set writes one replicate (:data:`FIT_SET_CELLS`).
"""

from __future__ import annotations

import functools
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import numpy as np
import pandas as pd
from scipy.stats import norm

from tests.parallel import STUDY_JOBS
from tests.studies import canonical_structural_nested_mean as base
from tests.studies import structural_nested_mean_laws as laws
from tests.studies import structural_nested_mean_properties as base_properties
from tests.studies import structural_nested_mean_repeated as study
from tests.studies.evidence import property_failures as pf
from tests.studies.evidence import property_verdicts
from tests.studies.evidence.manifest import read_rows
from tests.studies.evidence.properties import REPLICATE_COLUMNS, PropertyCell, ratio_intervals
from tests.studies.evidence.property_verdicts import (
    DIAGNOSTIC_ROLE,
    apply_shared_verdicts,
    calibration_controls,
    calibration_derived,
    calibration_verdicts,
    finish,
    se_ratio_leaves_band,
)
from tests.studies.evidence.replication import checkpoint_file, fit_properties, in_shard
from tests.studies.evidence.seeds import stream_seed

STUDY = study.STUDY
FAILURE_BOUND = study.FAILURE_BOUND
CALIBRATION_N = study.CALIBRATION_N
LADDER = study.LADDER
SHRUNKEN_SE_FACTOR = base_properties.SHRUNKEN_SE_FACTOR
CRITICAL = float(norm.ppf(1.0 - STUDY.margins.alpha / 2.0))
WITNESS_FAMILY = study.WITNESS_FAMILY

#: The root of the base study's property samples, which every fit set here draws from: the
#: base record's ``resampling_seed`` (``stream_seed`` reads it).  Written down so the seed audit
#: sees the pairing (``tests/unit/test_study_seed_roots.py``, ``SHARED_ROOTS``).
PAIRED_SAMPLE_SEED = 2026144401
if base.STUDY.resampling_seed != PAIRED_SAMPLE_SEED:  # pragma: no cover - a declaration check
    raise RuntimeError("the base study's sample root moved; the pairing no longer holds")

# ------------------------------------------------------------------------------ the counts

#: The ladder's replicates per rung.  Above the base study's 1,000, so that every rung clears
#: the coverage floor with a high declared chance (``ladder_pass`` of ``sizing.json``); the
#: first 1,000 replicates of an ``S2`` or ``H`` rung pair with the base rung.
LADDER_REPLICATES = 1_500
#: The count the plan costs (section 2.7) and the sizing rule is expected to reach or undercut.
PLANNED_REPLICATES = 8_000
#: Where the size stage writes its result, committed before the declared run.
SIZING_FILE = study.STUDY.artifacts / "pilot" / "sizing.json"


def _sized() -> tuple[bool, int, int]:
    """``(sized, repeated R, five-fold R)`` from the committed sizing file, if there is one."""
    if not SIZING_FILE.exists():
        return False, PLANNED_REPLICATES, PLANNED_REPLICATES
    sizing = json.loads(SIZING_FILE.read_text(encoding="utf-8"))
    if sizing["rule"] != "sized":
        return False, PLANNED_REPLICATES, PLANNED_REPLICATES
    return True, int(sizing["replicates"]["repeated"]), int(sizing["replicates"]["five_fold"])


SIZED, CALIBRATION_REPLICATES, FIVE_FOLD_REPLICATES = _sized()


def require_sized() -> None:
    """Refuse a declared run before the sizing rule's counts are committed."""
    if not SIZED:
        raise SystemExit(
            f"refused: {SIZING_FILE} holds no sized counts; run the pilot and size stages "
            "(python -m tests.studies.structural_nested_mean_repeated_run) and commit their "
            "output first"
        )


#: The noise control's scale: the base study's pilot sampling SD of the same label, times
#: :math:`\sqrt{2000}`.  On these laws the 2 x 11 and five-fold spreads sit within 2% of the
#: ten-fold one (plan section 0), and the control only has to leave the band.
NOISE_SD: dict[str, float] = {
    **{label: base_properties.NOISE_SD[label] for label in study.CALIBRATION_LABELS},
    **{
        f"{label}{study.FIVE_FOLD_SUFFIX}": base_properties.NOISE_SD[label]
        for label in study.CALIBRATION_LABELS
    },
}

# ---------------------------------------------------------------------------- fit sets


@dataclass(frozen=True)
class FitSet:
    """One set of paired draws and the fits it feeds.

    Parameters
    ----------
    kind : str
        ``"calibration"`` (2 x 11, every estimand), ``"five_fold"`` (one five-fold split, every
        estimand) or ``"ladder"`` (2 x 11, every estimand, at one size).
    setup : str
        The setup whose law is drawn.
    n : int
        The sample size.
    replicates : int
        The declared replicates.
    paired : str or None
        The base study's fit set whose samples this set draws, or ``None`` for a set that draws
        this study's own ``property_sample`` stream.
    """

    kind: Literal["calibration", "five_fold", "ladder"]
    setup: str
    n: int
    replicates: int
    paired: str | None

    @property
    def folds(self) -> int:
        return study.FIVE_FOLDS if self.kind == "five_fold" else study.OUTER_FOLDS

    @property
    def repeats(self) -> int:
        return 1 if self.kind == "five_fold" else study.REPEATS


def _fit_sets() -> dict[str, FitSet]:
    out: dict[str, FitSet] = {}
    for setup in study.SETUPS:
        paired = f"calibration_{setup.lower()}"
        out[f"calibration_{setup.lower()}"] = FitSet(
            "calibration", setup, CALIBRATION_N, CALIBRATION_REPLICATES, paired
        )
    for setup in study.SETUPS:
        paired = f"calibration_{setup.lower()}"
        out[f"five_fold_{setup.lower()}"] = FitSet(
            "five_fold", setup, CALIBRATION_N, FIVE_FOLD_REPLICATES, paired
        )
    for setup in study.LADDER_SETUPS:
        for size in LADDER:
            name = f"ladder_{setup.lower()}_n_{size}"
            partner = name if setup in study.PAIRED_LADDER_SETUPS else None
            out[name] = FitSet("ladder", setup, size, LADDER_REPLICATES, partner)
    return out


#: Every fit set: ``name -> FitSet``.  One draw of the law per replicate.
FIT_SETS: dict[str, FitSet] = _fit_sets()
#: Each paired fit set's base fit set, whose samples it draws.
PAIRED_FIT_SETS: dict[str, str] = {
    name: spec.paired for name, spec in FIT_SETS.items() if spec.paired is not None
}


def sample_seed(fit_set: str, replicate: int) -> int:
    """The seed of one draw: the base study's ``property_sample`` seed of the paired set, or
    this study's own ``property_sample`` stream for an unpaired set."""
    if fit_set in PAIRED_FIT_SETS:
        return base_properties.sample_seed(PAIRED_FIT_SETS[fit_set], replicate)
    return stream_seed(STUDY, "property_sample", fit_set, replicate)


def draw(fit_set: str, replicate: int) -> pd.DataFrame:
    """One draw of a fit set's law: for a paired set, the base study's draw, row for row."""
    spec = FIT_SETS[fit_set]
    return laws.sample(spec.setup, spec.n, sample_seed(fit_set, replicate))


# --------------------------------------------------------------------------- the rows


def _row(
    family: str,
    cell: str,
    role: str,
    replicate: int,
    spec: FitSet,
    truth: float,
    estimate: float,
    std_error: float,
    low: float,
    high: float,
) -> dict[str, Any]:
    """One :data:`REPLICATE_COLUMNS` row from a point, its SE and its shipped interval.

    ``rejected`` reads the interval against zero: no family here reads it.
    """
    return {
        "property": family,
        "cell": cell,
        "role": role,
        "replicate": replicate,
        "n": spec.n,
        "requested_replicates": spec.replicates,
        "failed_replicates": 0,
        "truth": truth,
        "estimate": float(estimate),
        "std_error": float(std_error),
        "covered": int(low <= truth <= high),
        "rejected": int(not (low <= 0.0 <= high)),
    }


def witness_readings(result: Any, name: str) -> dict[str, tuple[float, float, float, float]]:
    """``kind -> (estimate, SE, lower, upper)`` of the three per-split readings of one estimate.

    ``indep`` and ``nospread`` keep the median point and rescale the shipped interval about it to
    their standard error, so its skew-t shape and df stay the shipped fit's (as the few-fold
    study's ``variant_rows`` does); ``draw0`` is the first split's own estimate and interval.
    """
    shipped = result[name]
    psi, se = float(shipped.psi), float(shipped.std_error)
    low, high = (float(value) for value in shipped.ci)
    parts = [repeat.estimates[name] for repeat in result._repeats]
    within = float(np.median([float(part.std_error) ** 2 for part in parts]))
    out: dict[str, tuple[float, float, float, float]] = {}
    for kind, variance in (("indep", within / len(parts)), ("nospread", within)):
        ratio = np.sqrt(variance) / se
        out[kind] = (psi, float(np.sqrt(variance)), psi + (low - psi) * ratio,
                     psi + (high - psi) * ratio)  # fmt: skip
    first = parts[0]
    first_low, first_high = (float(value) for value in first.ci)
    out["draw0"] = (float(first.psi), float(first.std_error), first_low, first_high)
    return out


#: The descriptive columns each row of a fit carries until :func:`generate_property_artifacts`
#: moves them to ``split-redraws.csv``.
REDRAW_COLUMNS = ("fit_set", "splits", "fold_redraws", "learner_redraws")
_ROLES = {"indep": "control", "draw0": DIAGNOSTIC_ROLE, "nospread": DIAGNOSTIC_ROLE}


def fit_set_rows(fit_set: str, replicate: int, frame: pd.DataFrame) -> list[dict[str, Any]]:
    """Every row one draw of one fit set publishes, with its redraw columns.

    The fit's status and splits are checked first
    (:func:`~tests.studies.structural_nested_mean_repeated.require_splits`): a fit that drew
    other splits, or reported another status, stops the run.
    """
    spec = FIT_SETS[fit_set]
    names = list(laws.setup(spec.setup).estimands)
    result = study.fit(spec.setup, frame, folds=spec.folds, repeats=spec.repeats)
    study.require_splits(result, names, folds=spec.folds, repeats=spec.repeats)
    rows: list[dict[str, Any]] = []
    for estimand in names:
        label = study.label_of(spec.setup, estimand)
        truth = laws.truth(spec.setup, estimand)
        shipped = result[estimand]
        low, high = (float(value) for value in shipped.ci)
        point = (float(shipped.psi), float(shipped.std_error), low, high)
        if spec.kind == "five_fold":
            cell = f"{label}{study.FIVE_FOLD_SUFFIX}__correctly_specified"
            rows.append(
                _row("interval_calibration", cell, "positive", replicate, spec, truth, *point)
            )
            continue
        if spec.kind == "calibration":
            rows.append(
                _row(
                    "interval_calibration",
                    f"{label}__correctly_specified",
                    "positive",
                    replicate,
                    spec,
                    truth,
                    *point,
                )
            )
            stem = f"{label}__"
        else:
            rows.append(
                _row(
                    "root_n_and_efficiency",
                    f"{label}__n_{spec.n}",
                    "positive",
                    replicate,
                    spec,
                    truth,
                    *point,
                )
            )
            stem = f"{label}__n_{spec.n}_"
        for kind, reading in witness_readings(result, estimand).items():
            rows.append(
                _row(
                    WITNESS_FAMILY, f"{stem}{kind}", _ROLES[kind], replicate, spec, truth, *reading
                )
            )
    extra = {
        "fit_set": fit_set,
        "splits": len(result.repeats),
        "fold_redraws": int(sum(part.fold_redraws for part in result.repeats)),
        "learner_redraws": int(sum(part.learner_redraws for part in result.repeats)),
    }
    return [{**row, **extra} for row in rows]


# ------------------------------------------------------------------------------ the grid


@dataclass(frozen=True)
class DeclaredLaw:
    """The law a declared cell reads, by name, with the exact truth of every estimand.

    Parameters
    ----------
    name : str
        The law's name.  The witness family reads the fits of a claim family, so it carries the
        family in its name and the collision gate keys its stream apart.
    setup : str
        The setup whose truths this law publishes.
    """

    name: str
    setup: str

    def truth(self) -> dict[str, float]:
        """Return ``estimand -> truth`` for every estimand of this law."""
        return dict(laws.truths(self.setup))


def _cells_and_fit_sets() -> list[tuple[PropertyCell, str]]:
    """Every sampled cell beside the fit set whose draws it reads."""
    cells: list[tuple[PropertyCell, str]] = []

    def add(family: str, cell: str, role: str, fit_set: str, estimand: str) -> None:
        spec = FIT_SETS[fit_set]
        name = spec.setup if family != WITNESS_FAMILY else f"{spec.setup}_{family}"
        cells.append(
            (
                PropertyCell(
                    property=family,
                    cell=cell,
                    dgp=DeclaredLaw(name, spec.setup),
                    outcome_learner=lambda: None,
                    treatment_learner=lambda: None,
                    n=spec.n,
                    replicates=spec.replicates,
                    seed=sample_seed(fit_set, 0),
                    role=role,
                    estimand=estimand,
                ),
                fit_set,
            )
        )

    controls = (
        ("correctly_specified", "positive"),
        ("shrunken_se_control", "control"),
        ("noise_control", "control"),
    )
    for label, (setup, estimand) in study.TARGETS.items():
        for kind, role in controls:
            add("interval_calibration", f"{label}__{kind}", role,
                f"calibration_{setup.lower()}", estimand)  # fmt: skip
    for label, (setup, estimand) in study.FIVE_FOLD_TARGETS.items():
        for kind, role in controls:
            add("interval_calibration", f"{label}__{kind}", role,
                f"five_fold_{setup.lower()}", estimand)  # fmt: skip
    for label, (setup, estimand) in study.LADDER_TARGETS.items():
        for size in LADDER:
            add("root_n_and_efficiency", f"{label}__n_{size}", "positive",
                f"ladder_{setup.lower()}_n_{size}", estimand)  # fmt: skip
    for label, (setup, estimand) in study.TARGETS.items():
        for kind in study.WITNESS_KINDS:
            add(WITNESS_FAMILY, f"{label}__{kind}", _ROLES[kind],
                f"calibration_{setup.lower()}", estimand)  # fmt: skip
    for label, (setup, estimand) in study.LADDER_TARGETS.items():
        for size in LADDER:
            for kind in study.WITNESS_KINDS:
                add(WITNESS_FAMILY, f"{label}__n_{size}_{kind}", _ROLES[kind],
                    f"ladder_{setup.lower()}_n_{size}", estimand)  # fmt: skip
    return cells


def declared_cells() -> tuple[PropertyCell, ...]:
    """Every sampled cell, with its law, estimand, size and stream root."""
    return tuple(cell for cell, _ in _cells_and_fit_sets())


#: Each calibration positive arm to the controls derived from it.
DERIVED_CELLS: dict[str, tuple[str, ...]] = calibration_derived(
    (*study.CALIBRATION_LABELS, *study.FIVE_FOLD_LABELS)
)


def _fit_set_cells() -> dict[str, list[str]]:
    out: dict[str, list[str]] = {}
    for cell, fit_set in _cells_and_fit_sets():
        out.setdefault(fit_set, []).append(f"{cell.property}/{cell.cell}")
    return out


#: The ``property/cell`` names that each fit set's rows and derived controls fill.
FIT_SET_CELLS: dict[str, list[str]] = _fit_set_cells()

#: The draw-level statistic the accounting reports for each lost replicate.
PROPERTY_WITNESS = property_verdicts.SAMPLE_WITNESS

# ------------------------------------------------------------------------------- the loop


def _draw_key(key: tuple[str, int]) -> pd.DataFrame:
    return draw(*key)


def _fit_key(key: tuple[str, int], frame: pd.DataFrame) -> list[dict[str, Any]]:
    return fit_set_rows(key[0], key[1], frame)


def _cells_of(key: tuple[str, int]) -> list[str]:
    return FIT_SET_CELLS[key[0]]


def _label(fit_set: str) -> str:
    """The checkpoint label of a fit set's loop."""
    return f"properties/{fit_set}"


def _count(fit_set: str, budget: int | None) -> int:
    declared = FIT_SETS[fit_set].replicates
    return declared if budget is None else min(budget, declared)


def run_fit_set(
    fit_set: str,
    *,
    n_jobs: int,
    replicates: int | None = None,
    shard: tuple[int, int] | None = None,
) -> pd.DataFrame:
    """The rows of one fit set (of one shard's replicates); ``replicates`` caps a smoke."""
    count = _count(fit_set, replicates)
    keys = [(fit_set, r) for r in range(count) if in_shard(r, shard)]
    outcomes = (
        fit_properties(
            keys,
            _fit_key,
            cells_of=_cells_of,
            cell_of=lambda key: key[0],
            replicate_of=lambda key: key[1],
            n_jobs=n_jobs,
            label=_label(fit_set),
            draw=_draw_key,
            derived=DERIVED_CELLS,
            seed_of=lambda key: sample_seed(key[0], key[1]),
        )
        if keys
        else []
    )
    rows = pd.DataFrame([row for result in outcomes for row in result])
    if replicates is not None and not rows.empty:
        rows["requested_replicates"] = count
    return rows


def _fitted_rows(
    *, n_jobs: int, budget: int | None, shard: tuple[int, int] | None = None
) -> pd.DataFrame:
    frames = [run_fit_set(name, n_jobs=n_jobs, replicates=budget, shard=shard) for name in FIT_SETS]
    return pd.concat([frame for frame in frames if not frame.empty], ignore_index=True)


def _with_controls(rows: pd.DataFrame) -> pd.DataFrame:
    """The rows with the derived controls of every calibration label present, in order."""
    present = set(rows["cell"])
    labels = [
        label
        for label in (*study.CALIBRATION_LABELS, *study.FIVE_FOLD_LABELS)
        if f"{label}__correctly_specified" in present
    ]
    base_rows = rows.loc[:, list(REPLICATE_COLUMNS)]
    if labels:
        base_rows = pd.concat(
            [
                base_rows,
                calibration_controls(
                    base_rows,
                    STUDY,
                    labels=labels,
                    efficiency_bounds=NOISE_SD,
                    calibration_n=CALIBRATION_N,
                    shrunken_se_factor=SHRUNKEN_SE_FACTOR,
                    critical=CRITICAL,
                ),
            ],
            ignore_index=True,
        )
    return base_rows.sort_values(["property", "cell", "replicate"], ignore_index=True)


def generate_property_rows(*, n_jobs: int = STUDY_JOBS, budget: int | None = None) -> pd.DataFrame:
    """Fit every property replicate; ``budget`` caps each fit set for a smoke."""
    return _with_controls(_fitted_rows(n_jobs=n_jobs, budget=budget))


def generate_property_artifacts(
    *, n_jobs: int = STUDY_JOBS, budget: int | None = None
) -> tuple[pd.DataFrame, dict[str, pd.DataFrame]]:
    """The rows and the two descriptive artifacts, from the same fits."""
    fitted = _fitted_rows(n_jobs=n_jobs, budget=budget)
    rows = _with_controls(fitted)
    return rows, {
        "paired-readings.csv": paired_readings(rows),
        "split-redraws.csv": split_redraws(fitted),
        "split-spread.csv": split_spread(fitted),
    }


# ------------------------------------------------------------------ the sharded run hooks


def shard_checkpoints(
    shard: tuple[int, int] | None, budget: int | None = None
) -> list[tuple[str, str, int]]:
    """The ``(label, cell, replicate)`` of every property checkpoint of one shard, or the run.

    Shard ``i`` of ``k`` holds every replicate ``r`` of every fit set with ``r % k == i - 1``.
    """
    return [
        (_label(name), name, replicate)
        for name in FIT_SETS
        for replicate in range(_count(name, budget))
        if in_shard(replicate, shard)
    ]


def generate_shard_rows(
    shard: tuple[int, int], *, n_jobs: int = STUDY_JOBS, budget: int | None = None
) -> pd.DataFrame:
    """Fit one shard's property replicates, for a split run (:mod:`tests.canonical.sharded_run`)."""
    return _fitted_rows(n_jobs=n_jobs, budget=budget, shard=shard)


def checkpoint_paths(shard: tuple[int, int] | None, budget: int | None = None) -> list[Path]:
    """Where each property checkpoint of a shard sits under a checkpoint root."""
    return [
        checkpoint_file(study.IMPLEMENTATION, label, cell, replicate)
        for label, cell, replicate in shard_checkpoints(shard, budget)
    ]


# ------------------------------------------------------------- the descriptive artifacts

#: The base study's committed property rows, which the paired reading reads.
BASE_ROWS = base.STUDY.artifacts / "property-replicates.parquet"
#: The paired bootstrap of :func:`paired_readings`.
PAIRED_BOOTSTRAP = 2_000


def _base_cell(cell: str) -> str:
    """The base study's cell that ``cell`` pairs with (a five-fold label drops its suffix)."""
    label, kind = cell.split("__", 1)
    return f"{label.removesuffix(study.FIVE_FOLD_SUFFIX)}__{kind}"


#: Bootstrap draws gathered at once by :func:`paired_readings`.
PAIRED_BLOCK = 100


def _paired_statistics(values: np.ndarray) -> np.ndarray:
    """SE ratio, coverage and standardized bias of both arms, per bootstrap draw.

    ``values`` has shape ``(draws, replicates, 8)``: ``truth``, ``estimate``, ``std_error`` and
    ``covered`` of the arm, then the same four of the ten-fold rows.  Returns ``(draws, 6)``:
    the arm's SE ratio, coverage and bias, then the ten-fold ones.
    """
    out = []
    for offset in (0, 4):
        truth, estimate, error, covered = (values[..., offset + k] for k in range(4))
        sd = np.std(estimate, axis=-1, ddof=1)
        out += [
            error.mean(axis=-1) / sd,
            covered.mean(axis=-1),
            (estimate - truth).mean(axis=-1) / sd,
        ]
    return np.stack(out, axis=-1)


_PAIRED_COLUMNS = ("truth", "estimate", "std_error", "covered")
_STATISTICS = ("se_ratio", "coverage", "bias")


def paired_readings(rows: pd.DataFrame, base_rows: pd.DataFrame | None = None) -> pd.DataFrame:
    """Each positive cell's reading against the committed ten-fold rows on the same draws.

    Only a cell with a base partner is read: every 2 x 11 and five-fold calibration cell, and
    the ladder cells the base study published (its ``ate`` rungs of ``S2`` and ``H``).  The
    cells are joined on ``replicate`` (a replicate either side lost is dropped from both, and a
    replicate past the base study's count has no partner).  ``se_ratio_shift`` is the arm's SE ratio minus the ten-fold one,
    ``coverage_difference`` and ``bias_difference`` (standardized) likewise, each with the 99%
    percentile interval of a paired bootstrap over the joined replicates.  Descriptive.
    """
    if base_rows is None:
        base_rows = read_rows(
            BASE_ROWS, columns=["property", "cell", "replicate", *_PAIRED_COLUMNS]
        )
    positive = rows.loc[
        rows["role"].eq("positive")
        & rows["property"].isin(("interval_calibration", "root_n_and_efficiency"))
    ]
    out = []
    for (family, cell), group in positive.groupby(["property", "cell"], sort=True):
        partner = base_rows.loc[
            (base_rows["property"] == family) & (base_rows["cell"] == _base_cell(str(cell)))
        ]
        if partner.empty:
            continue
        joined = group.merge(partner, on="replicate", suffixes=("", "_base"))
        record: dict[str, Any] = {
            "property": family,
            "cell": cell,
            "paired_with": f"structural-nested-mean:{family}/{_base_cell(str(cell))}",
            "paired_replicates": len(joined),
        }
        if len(joined) < 2:
            out.append(record)
            continue
        values = joined[[*_PAIRED_COLUMNS, *(f"{name}_base" for name in _PAIRED_COLUMNS)]].to_numpy(
            dtype=float
        )
        point = _paired_statistics(values)
        rng = np.random.default_rng(stream_seed(STUDY, "paired_reading", family, cell))
        draws = []
        for start in range(0, PAIRED_BOOTSTRAP, PAIRED_BLOCK):
            size = min(PAIRED_BLOCK, PAIRED_BOOTSTRAP - start)
            index = rng.integers(0, len(joined), (size, len(joined)))
            draws.append(_paired_statistics(values[index]))
        sample = np.concatenate(draws)
        for position, (name, statistic) in enumerate(
            zip(
                ("se_ratio_shift", "coverage_difference", "bias_difference"),
                _STATISTICS,
                strict=True,
            )
        ):
            shift = sample[:, position] - sample[:, position + 3]
            record[name] = float(point[position] - point[position + 3])
            record[f"{name}_ci_lower"] = float(np.quantile(shift, 0.005))
            record[f"{name}_ci_upper"] = float(np.quantile(shift, 0.995))
            record[f"arm_{statistic}"] = float(point[position])
            record[f"ten_fold_{statistic}"] = float(point[position + 3])
        out.append(record)
    return pd.DataFrame(out)


def split_redraws(fitted: pd.DataFrame) -> pd.DataFrame:
    """Each fit set's redraw shares: the D9 (b) learner redraw and the training-fold redraw.

    One row per fit set, from one row per kept fit: the share of fits with any redraw, and the
    fold and learner redraws per split.  Descriptive.
    """
    fits = fitted.drop_duplicates(["fit_set", "replicate"])
    out = []
    for name, group in fits.groupby("fit_set", sort=True):
        splits = group["splits"].to_numpy(dtype=float)
        fold = group["fold_redraws"].to_numpy(dtype=float)
        learner = group["learner_redraws"].to_numpy(dtype=float)
        out.append(
            {
                "fit_set": name,
                "fits": len(group),
                "splits_per_fit": float(splits.mean()),
                "share_with_any_redraw": float(((fold + learner) > 0).mean()),
                "fold_redraws_per_split": float(fold.sum() / splits.sum()),
                "learner_redraws_per_split": float(learner.sum() / splits.sum()),
            }
        )
    return pd.DataFrame(out)


def _nospread_cell(family: str, cell: str) -> str:
    """The ``nospread`` witness cell of a repeated positive cell."""
    if family == "interval_calibration":
        return cell.replace("__correctly_specified", "__nospread")
    return f"{cell}_nospread"


def split_spread(fitted: pd.DataFrame) -> pd.DataFrame:
    """Each repeated cell's spread term at study scale: shipped SE against ``nospread``.

    The shipped variance is ``median(s_r^2 + displacement^2)`` and the ``nospread`` variance
    ``median(s_r^2)``, so the shipped SE is at least the ``nospread`` one on every fit.  One row
    per 2 x 11 calibration and ladder cell: the fits read, the share whose shipped SE is
    strictly greater (relative 1e-9), and the mean of shipped over ``nospread`` SE.  A share
    near zero would say the spread term vanished.  Descriptive.
    """
    keys = ["fit_set", "replicate"]
    shipped = fitted.loc[
        fitted["role"].eq("positive")
        & (
            (
                fitted["property"].eq("interval_calibration")
                & fitted["cell"].str.endswith("__correctly_specified")
                & ~fitted["cell"].str.contains(f"{study.FIVE_FOLD_SUFFIX}__", regex=False)
            )
            | fitted["property"].eq("root_n_and_efficiency")
        )
    ]
    witness = fitted.loc[fitted["property"] == WITNESS_FAMILY, [*keys, "cell", "std_error"]]
    out = []
    for (family, cell), group in shipped.groupby(["property", "cell"], sort=True):
        partner = witness.loc[witness["cell"] == _nospread_cell(str(family), str(cell))]
        joined = group[[*keys, "std_error"]].merge(
            partner[[*keys, "std_error"]], on=keys, suffixes=("", "_nospread")
        )
        ratio = joined["std_error"].to_numpy(float) / joined["std_error_nospread"].to_numpy(float)
        out.append(
            {
                "property": family,
                "cell": cell,
                "fits": len(joined),
                "shipped_exceeds_nospread_share": float((ratio > 1.0 + 1e-9).mean()),
                "mean_shipped_to_nospread_se": float(ratio.mean()),
            }
        )
    return pd.DataFrame(out)


# ---------------------------------------------------------------------------- verdicts


def _own_seed(ctx: pf.Context, row: pd.Series) -> int:
    return stream_seed(ctx.record, str(row["property"]), str(row["cell"]))


def _calibration_rule() -> pf.FamilyRule:
    """The shared calibration rule, with the bias leg on each positive cell."""
    shared = property_verdicts.calibration_rule(efficiency_band=None)
    return pf.FamilyRule(
        families=shared.families,
        shared="calibration_verdicts",
        clauses=(
            *shared.clauses,
            pf.bias_clause("bias equivalent", kind="equivalent", applies=pf.roles("positive")),
        ),
    )


def _witness_rule() -> pf.FamilyRule:
    """An ``indep`` cell's SE-ratio interval lies wholly below the calibration band."""

    def judge(ctx: pf.Context, row: pd.Series, iv: Any) -> pf.Judged:
        low, high = ctx.margins.calibration_se_ratio
        return pf.Judged(low - iv.high, se_ratio_leaves_band(iv, (low, high), "below"))

    return pf.FamilyRule(
        families=frozenset({WITNESS_FAMILY}),
        shared="summarize_properties",
        clauses=(
            pf.se_interval_clause(
                "se ratio below band",
                which="se_ratio",
                judge=judge,
                seed=_own_seed,
                applies=pf.roles("control"),
            ),
        ),
    )


#: The failure accounting's declared rules.
PROPERTY_RULES = (_calibration_rule(), _witness_rule())


def _witness_verdicts(summary: pd.DataFrame, rows: pd.DataFrame) -> None:
    margins = STUDY.margins
    for index in summary.index[summary["property"] == WITNESS_FAMILY]:
        cell = str(summary.loc[index, "cell"])
        group = rows.loc[(rows["property"] == WITNESS_FAMILY) & (rows["cell"] == cell)]
        ratio = ratio_intervals(
            group,
            replicates=margins.bootstrap_replicates,
            confidence_level=margins.confidence_level,
            seed=stream_seed(STUDY, WITNESS_FAMILY, cell),
        )["se_ratio"]
        summary.loc[index, "se_ratio_ci_lower"] = ratio.low
        summary.loc[index, "se_ratio_ci_upper"] = ratio.high
        if summary.loc[index, "role"] == DIAGNOSTIC_ROLE:
            summary.loc[index, "passed"] = True
            continue
        # The must-fail witness: a collapsed split variance must read wholly below the band.
        summary.loc[index, "passed"] = se_ratio_leaves_band(
            ratio, margins.calibration_se_ratio, "below"
        )


def summarize_properties(rows: pd.DataFrame) -> pd.DataFrame:
    """The shared verdicts and the study's own witness rule."""
    labels = tuple(
        label for label in study.LADDER_LABELS if (rows["cell"] == f"{label}__n_{LADDER[0]}").any()
    )
    summary, rates = apply_shared_verdicts(rows, STUDY, rate_labels=labels)
    calibration_verdicts(summary, margins=STUDY.margins)
    # As the base study: the shared rule reads no bias, so every positive calibration cell also
    # needs its 99% bias interval inside 0.25 SD.
    positive = (summary["property"] == "interval_calibration") & summary["cell"].str.endswith(
        "__correctly_specified"
    )
    summary.loc[positive, "passed"] = summary.loc[positive, "passed"].astype(bool) & summary.loc[
        positive, "bias_equivalent"
    ].astype(bool)
    _witness_verdicts(summary, rows)
    return finish(summary, rates)


@functools.cache
def cell_label(cell: str) -> str:
    """The label of a cell name, before ``__``."""
    return cell.split("__", 1)[0]


__all__ = [
    "FIT_SETS",
    "declared_cells",
    "generate_property_artifacts",
    "generate_property_rows",
    "summarize_properties",
]
