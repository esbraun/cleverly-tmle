"""The engine pilot of ``mediation-static`` (plan X5 5.1 and 8, PR 1 step 5).

A pilot, not a result.  On each of :data:`PILOT_DRAWS` draws of ``S`` and of ``S0`` it fits
the truth cell (the study's learners) and every robustness cell of
:data:`~tests.studies.mediation_static.CELLS`, the ``q3`` fit also giving the Lemma-1 ``u``
arm, all on the same draw and the same folds; on each draw of ``Sv`` and ``S_cont`` it fits
the truth cell.  On each draw index it also fits the gated rate ladder's n = 500 rung: law
``S``'s truth cell with the correctly specified ``h`` and ``r`` at n = 500 (tag
``"truth_correct_n500"``, about 1,000 fits at a quarter of an n = 2000 fit each), whose reading
gives the prediction of the run's ``__n_500`` rows (plan 5.3), since the gated arm's paired
draws exist only at n = 2000 and 8000.  Every fit records each block's and effect's estimate
and reported SE, or its refusal.  :func:`summarize` writes three tables beside this module:

- :data:`PILOT_CSV`, one row per law, cell and effect: the kept and refused draws, the own SD,
  the mean error over the own SD with its 99% interval, the own SD over the efficient SD, the
  mean minus the truth cell's on the same draws with its 99% interval, and the mean CPU seconds
  of a fit;
- :data:`CALIBRATION_CSV`, one row per calibration label: the truth cell's SE ratio, its
  bootstrap SD and the constant ``c = R_p SD^2`` it implies, and the coverage;
- :data:`RUNG_CSV`, the same columns for the n = 500 rung, and its reported SE over the
  efficient SD at n = 500 (:func:`summarize_rung`).

:mod:`tests.studies.mediation_static_sizing` reads both (``classify``).  The ``extended`` mode
runs the fixed path's extended pilot of named cells on its own stream, 4,000 draws each.

The ``calibration`` mode runs the extended truth-cell pilot, which every declaration owes: the
truth cell of all four laws with the gated arm's correctly specified ``h`` and ``r``,
replicates 0 to 3,999 of the stream ``"x5s-calpilot"``, 16,000 fits and about 4.1 CPU-h (plan
5.1). ``calibration-followup --laws ...`` runs replicates 4,000 to 15,999 of the same stream on
the laws that :func:`~tests.studies.mediation_static_sizing.followup_laws` names, so those
laws are re-read on 16,000 pooled draws (12,000 fits a law, about 3.1 CPU-h a law at the rate
of plan 5.3).  ``summarize-calibration`` writes both stages to
:data:`CALIBRATION_EXTENDED_CSV` (column ``stage``: 1 for the first 4,000 draws of every law, 2
for the 16,000 of a followed-up law), which ``classify`` reads in place of the engine pilot's
calibration rows, and only when every row holds its full count of draws and refusals.

Every pilot draw comes from ``stream_seed(STUDY, "x5s-pilot/<root>", law, "pilot", r)``, an
extended draw from ``"x5s-extpilot/<root>"`` with the cell in place of ``"pilot"``, and a
calibration-pilot draw from ``"x5s-calpilot/<root>"``; the fit seed is the same labels under
``"<stream>-fit/<root>"``, shared by every cell of a draw, and each bootstrap tag is read under
the root too. The root is the declared :data:`~tests.studies.mediation_static.PILOT_SEED_ROOT`,
fresh against static-1's draws. The run appends one JSON line per draw, so a stopped run
resumes; a cut-short line is skipped and its draw run again. ``--shard i --shards k`` runs the
draws whose index is ``i`` modulo ``k``::

    OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 \\
    NUMEXPR_NUM_THREADS=1 python -m tests.studies.mediation_static_pilot run \\
        --raw <scratch dir> --jobs <cores> [--shard i --shards k] [--draws R]
    python -m tests.studies.mediation_static_pilot summarize --raw <dir> [<dir> ...]
    python -m tests.studies.mediation_static_pilot classify
    python -m tests.studies.mediation_static_pilot extended --raw <dir> --jobs <cores> \\
        --cells S:h1+r1,S0:g1
    python -m tests.studies.mediation_static_pilot calibration --raw <cal dir> --jobs <cores> \\
        [--shard i --shards k]
    python -m tests.studies.mediation_static_pilot calibration-followup --raw <cal dir> \\
        --jobs <cores> --laws S[,Sv,...] [--shard i --shards k]
    python -m tests.studies.mediation_static_pilot summarize-calibration --raw <cal dir>
"""

from __future__ import annotations

import argparse
import json
import os
import time
import warnings
from multiprocessing import Pool
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from tests.studies import _mediation_static_law as law
from tests.studies import mediation_static as study
from tests.studies import mediation_static_sizing as sizing
from tests.studies.evidence.seeds import stream_seed

PILOT_DRAWS = sizing.PILOT_DRAWS
EXTENDED_DRAWS = sizing.EXTENDED_DRAWS
ROBUSTNESS_LAWS = ("S", "S0")
TRUTH_ONLY_LAWS = ("Sv", "S_cont")
PILOT_CSV = Path(__file__).with_name("mediation_static_pilot.csv")
CALIBRATION_CSV = Path(__file__).with_name("mediation_static_pilot_calibration.csv")
CALIBRATION_EXTENDED_CSV = Path(__file__).with_name(
    "mediation_static_pilot_calibration_extended.csv"
)
#: The gated rate ladder's n = 500 rung, read on the engine pilot (plan 5.3, ``root_n_rate``).
RUNG_CSV = Path(__file__).with_name("mediation_static_pilot_rung500.csv")
#: The rung's size, law and tag on the engine pilot's stream.
RUNG_N = min(study.RATE_SIZES)
RUNG_LAW = "S"
RUNG_TAG = "truth_correct_n500"
#: The extended truth-cell pilot's draws per law (design review static-2, B1).
CALIBRATION_PILOT_DRAWS = 4_000
#: The bootstrap seed roots of the engine pilot's calibration rows and of the extended
#: truth-cell pilot's stage 1 and stage 2, by stage.
BOOTSTRAP_TAGS = (
    "x5s-pilot-bootstrap",
    "x5s-calpilot-bootstrap",
    "x5s-calpilot-bootstrap-16k",
    "x5s-pilot-rung500-bootstrap",
)
#: A followed-up law's pooled draws after the follow-up (design review static-3, B1).
CALIBRATION_FOLLOWUP_DRAWS = 16_000
CALIBRATION_LAWS = study.CALIBRATION_LAWS
BOOTSTRAP_REPLICATES = 2_000
THREAD_VARIABLES = (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "NUMEXPR_NUM_THREADS",
)


def pilot_cells(name: str) -> tuple[str, ...]:
    """The cells fitted on each pilot draw of ``name``, the truth cell first."""
    if name in TRUTH_ONLY_LAWS:
        return ("truth",)
    return ("truth", *(c for c in study.CELLS[name] if c not in study.SHARED_FITS))


def rooted(label: str) -> str:
    """A pilot stream or bootstrap label under the declared fresh seed root."""
    return f"{label}/{study.PILOT_SEED_ROOT}"


def seeds(stream: str, name: str, tag: str, replicate: int) -> tuple[int, int]:
    """The sample and fit seed of one pilot draw, under the fresh seed root."""
    sample = stream_seed(study.STUDY, rooted(stream), name, tag, replicate)
    fit = stream_seed(study.STUDY, rooted(f"{stream}-fit"), name, tag, replicate) % (2**31)
    return sample, fit


def _labels(name: str, cell: str) -> dict[str, str]:
    """Each short label a fit records and the engine's name for it."""
    out = dict(zip(study.BLOCK_LABELS, law.block_names(), strict=True))
    out.update({effect: effect for effect in law.effect_names(law.LAWS[name])})
    if name == "S" and cell == "truth":
        out.update({ratio: ratio for ratio in law.RATIOS})
    return out


def _readings(result: Any, name: str, cell: str) -> dict[str, list[float]]:
    readings = {}
    blocks = law.block_names()
    for label, engine_name in _labels(name, cell).items():
        if label in law.RATIOS:
            i, j = law.RATIOS[label]
            estimate = result.ratio(blocks[i], blocks[j])
        else:
            estimate = result[engine_name]
        readings[label] = [float(estimate.psi), float(estimate.std_error)]
    return readings


def fit_cells(
    name: str, cells: tuple[str, ...], frame: pd.DataFrame, seed: int, hr: str = law.SPLINE_HR
) -> dict[str, Any]:
    """Fit every cell on one draw, ``h`` and ``r`` by ``hr``; a refusal is recorded, never raised."""
    model = law.LAWS[name]
    data = law.mediation_data(model, frame)
    out: dict[str, Any] = {}
    for cell in cells:
        start = time.process_time()
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                estimator = law.engine(model, cell, seed=seed, hr=hr)
                result = estimator.fit(data)
            out[cell] = {"readings": _readings(result, name, cell)}
            for shared, parent in study.SHARED_FITS.items():
                if parent == cell:
                    out[shared] = _lemma1(result, estimator, name)
            if cell == study.NECESSITY_CELL:
                out[PLUG_IN] = _plug_in(result, estimator, name)
        except Exception as error:
            out[cell] = {"error": f"{type(error).__name__}: {error}"[:300]}
        out[cell]["seconds"] = time.process_time() - start
    return out


#: The pilot's name for the ``b3`` cell's untargeted plug-in arm.  The study writes it in the
#: same key as ``b3``, so a failure of either costs the draw both (``refused_union``).
PLUG_IN = f"{study.NECESSITY_CELL}+plug_in"


def _children(cell: str) -> list[str]:
    """The second estimators a cell's fit also gives, which share its draws."""
    out = [shared for shared, parent in study.SHARED_FITS.items() if parent == cell]
    return [*out, PLUG_IN] if cell == study.NECESSITY_CELL else out


def _plug_in(result: Any, estimator: Any, name: str) -> dict[str, Any]:
    start = time.process_time()
    try:
        values = law.effects(law.plug_in(result, estimator))
        effects = law.effect_names(law.LAWS[name])
        readings = {e: [float(v), float("nan")] for e, v in zip(effects, values, strict=True)}
        return {"readings": readings, "seconds": time.process_time() - start}
    except Exception as error:
        return {"error": f"{type(error).__name__}: {error}"[:300], "seconds": 0.0}


def _lemma1(result: Any, estimator: Any, name: str) -> dict[str, Any]:
    start = time.process_time()
    try:
        blocks, relative = law.lemma1_blocks(result, estimator)
        if not relative <= estimator.tol:
            raise RuntimeError(f"Lemma-1 tilts unsolved (relative {relative:.3g})")
        values = dict(zip(study.BLOCK_LABELS, blocks, strict=True))
        values.update(zip(law.effect_names(law.LAWS[name]), law.effects(blocks), strict=True))
        readings = {label: [float(v), float("nan")] for label, v in values.items()}
        return {"readings": readings, "seconds": time.process_time() - start}
    except Exception as error:
        return {"error": f"{type(error).__name__}: {error}"[:300], "seconds": 0.0}


def tasks(draws: int, shard: int, shards: int) -> list[tuple[str, str, int]]:
    """``(mode, law, replicate)`` of every engine-pilot draw of this shard.

    Each replicate also fits the gated rate ladder's n = 500 rung (mode ``"rung"``): law
    ``S``'s truth cell with the correctly specified ``h`` and ``r`` at n = 500, on its own tag.
    """
    every = [
        ("pilot", name, replicate)
        for replicate in range(draws)
        for name in (*ROBUSTNESS_LAWS, *TRUTH_ONLY_LAWS)
    ]
    every += [("rung", RUNG_LAW, replicate) for replicate in range(draws)]
    return [task for index, task in enumerate(every) if index % shards == shard]


def one(task: tuple[str, str, int]) -> dict[str, Any]:
    """Fit one engine-pilot draw, or one draw of the n = 500 rung."""
    mode, name, replicate = task
    if mode == "rung":
        return one_rung(task)
    sample, fit = seeds(study.STREAMS["pilot"], name, "pilot", replicate)
    frame = law.LAWS[name].draw(law.N, sample)
    return {
        "mode": "pilot",
        "law": name,
        "replicate": replicate,
        "fits": fit_cells(name, pilot_cells(name), frame, fit),
    }


def one_rung(task: tuple[str, str, int]) -> dict[str, Any]:
    """Fit one draw of the gated n = 500 rung: the truth cell with correct ``h`` and ``r``."""
    _, name, replicate = task
    sample, fit = seeds(study.STREAMS["pilot"], name, RUNG_TAG, replicate)
    frame = law.LAWS[name].draw(RUNG_N, sample)
    return {
        "mode": "rung",
        "law": name,
        "replicate": replicate,
        "fits": fit_cells(name, ("truth",), frame, fit, law.CORRECT_HR),
    }


def one_extended(task: tuple[str, str, str, int]) -> dict[str, Any]:
    """Fit one extended-pilot draw of one cell."""
    _, name, cell, replicate = task
    parent = study.SHARED_FITS.get(cell, cell)
    sample, fit = seeds(study.STREAMS["extended_pilot"], name, parent, replicate)
    frame = law.LAWS[name].draw(law.N, sample)
    return {
        "mode": "extended",
        "law": name,
        "cell": parent,
        "replicate": replicate,
        "fits": fit_cells(name, (parent,), frame, fit),
    }


def calibration_tasks(
    draws: int,
    shard: int,
    shards: int,
    *,
    laws: tuple[str, ...] = CALIBRATION_LAWS,
    start: int = 0,
) -> list[tuple[str, str, int]]:
    """``(mode, law, replicate)`` of truth-cell draws ``start`` to ``draws - 1`` of this shard."""
    every = [("calpilot", name, replicate) for replicate in range(start, draws) for name in laws]
    return [task for index, task in enumerate(every) if index % shards == shard]


def one_calibration(task: tuple[str, str, int]) -> dict[str, Any]:
    """Fit one extended truth-cell draw: the gated arm, with correct ``h`` and ``r``."""
    _, name, replicate = task
    sample, fit = seeds(study.STREAMS["calibration_pilot"], name, "truth", replicate)
    frame = law.LAWS[name].draw(law.N, sample)
    return {
        "mode": "calpilot",
        "law": name,
        "replicate": replicate,
        "fits": fit_cells(name, ("truth",), frame, fit, law.CORRECT_HR),
    }


def read_raw(raws: list[Path]) -> dict[tuple[Any, ...], dict[str, Any]]:
    """Every complete line under ``raws``, keyed by mode, law, cell and replicate."""
    out: dict[tuple[Any, ...], dict[str, Any]] = {}
    for raw in raws:
        for path in sorted(raw.glob("*.jsonl")):
            for line in path.read_text().splitlines():
                try:
                    record = json.loads(line)
                except json.JSONDecodeError:
                    continue
                key = (record["mode"], record["law"], record.get("cell", ""), record["replicate"])
                out[key] = record
    return out


def _check_threads() -> None:
    for variable in THREAD_VARIABLES:
        if os.environ.get(variable) != "1":
            raise SystemExit(f"set {variable}=1 before the pilot")


def run(raw: Path, jobs: int, todo: list[Any], worker: Any, tag: str) -> None:
    """Fit every task not yet in ``raw``, appending each line as it finishes."""
    _check_threads()
    raw.mkdir(parents=True, exist_ok=True)
    done = read_raw([raw])
    keyed = []
    for task in todo:
        key = (task[0], task[1], task[2] if len(task) == 4 else "", task[-1])
        if key not in done:
            keyed.append(task)
    target = raw / f"{tag}.jsonl"
    with Pool(jobs) as pool, target.open("a") as handle:
        for record in pool.imap_unordered(worker, keyed):
            handle.write(json.dumps(record) + "\n")
            handle.flush()


# ----------------------------------------------------------------------- the tables


def _efficient(name: str, label: str) -> float:
    key = f"{name}_{label}"
    return study.efficient_sd(key) if key in study.EFFICIENCY_BOUNDS else float("nan")


def summarize_rung(raws: list[Path], *, write: bool = True) -> pd.DataFrame:
    """The gated n = 500 rung's table (:data:`RUNG_CSV`), one row per label of ``S``.

    Each row carries the calibration columns (SE ratio, its bootstrap SD, ``c``, coverage) and
    the reported SE over the efficient SD at n = 500, ``se_over_efficient``: the prediction of
    the run's ``root_n_and_efficiency`` ``__n_500`` rows (plan 5.3).
    """
    records = [r for r in read_raw(raws).values() if r["mode"] == "rung"]
    mine = sorted(records, key=lambda r: r["replicate"])
    fits = [r["fits"].get("truth", {"error": "missing"}) for r in mine]
    rows = _calibration_rows(RUNG_LAW, fits, BOOTSTRAP_TAGS[3])
    kept = [v for v in fits if "readings" in v]
    for row in rows:
        key = f"{RUNG_LAW}_{row['label']}"
        errors = np.array([v["readings"][row["label"]][1] for v in kept])
        row["n"] = RUNG_N
        row["se_over_efficient"] = float(np.mean(errors)) / study.efficient_sd(key, RUNG_N)
    table = pd.DataFrame(rows)
    if write:
        table.to_csv(RUNG_CSV, index=False, float_format="%.6f")
    return table


def summarize(raws: list[Path], *, write: bool = True) -> tuple[pd.DataFrame, pd.DataFrame]:
    """The robustness and calibration tables of the engine pilot, and :func:`summarize_rung`."""
    records = [r for r in read_raw(raws).values() if r["mode"] == "pilot"]
    rows = []
    calibration = []
    for name in (*ROBUSTNESS_LAWS, *TRUTH_ONLY_LAWS):
        mine = sorted((r for r in records if r["law"] == name), key=lambda r: r["replicate"])
        if not mine:
            continue
        truths = study.truths(name)
        cells = list(pilot_cells(name))
        cells += [child for cell in pilot_cells(name) for child in _children(cell)]
        truth_fits = {r["replicate"]: r["fits"].get("truth", {}) for r in mine}
        for cell in cells:
            fits = {r["replicate"]: r["fits"].get(cell, {"error": "missing"}) for r in mine}
            kept = {k: v for k, v in fits.items() if "readings" in v}
            seconds = [v["seconds"] for v in fits.values() if "seconds" in v]
            # The study writes a cell and its second arms in one key: a draw any of them
            # refuses is lost to all of them (design review 1, S3).
            union = sum(
                1
                for r in mine
                if any("readings" not in r["fits"].get(arm, {}) for arm in [cell, *_children(cell)])
            )
            effects = law.effect_names(law.LAWS[name])
            for effect in effects:
                values = np.array([v["readings"][effect][0] for v in kept.values()])
                row = _robustness_row(
                    name, cell, effect, fits, kept, values, truths, truth_fits, seconds
                )
                row["refused_union"] = union
                rows.append(row)
        calibration += _calibration_rows(name, list(truth_fits.values()), BOOTSTRAP_TAGS[0])
    table = pd.DataFrame(rows)
    calibration_table = pd.DataFrame(calibration)
    if write:
        table.to_csv(PILOT_CSV, index=False, float_format="%.6f")
        calibration_table.to_csv(CALIBRATION_CSV, index=False, float_format="%.6f")
    if any(r["mode"] == "rung" for r in read_raw(raws).values()):
        summarize_rung(raws, write=write)
    return table, calibration_table


def _calibration_rows(name: str, fits: list[dict[str, Any]], tag: str) -> list[dict[str, Any]]:
    """The calibration rows of one law's truth-cell fits; ``tag`` seeds the bootstrap."""
    truths = study.truths(name)
    kept = [v for v in fits if "readings" in v]
    rows = []
    for label in kept[0]["readings"] if kept else ():
        estimates = np.array([v["readings"][label][0] for v in kept])
        errors = np.array([v["readings"][label][1] for v in kept])
        truth = truths[label]
        if label in law.RATIOS:
            # A ratio's SE is on the log scale: read its log against the log truth (B1).
            estimates, truth = np.log(estimates), float(np.log(truth))
        row = _calibration_row(name, label, estimates, errors, truth, tag)
        row["refused"] = len(fits) - len(kept)
        rows.append(row)
    return rows


def summarize_calibration(raws: list[Path], *, write: bool = True) -> pd.DataFrame:
    """The extended truth-cell pilot's calibration table (:data:`CALIBRATION_EXTENDED_CSV`).

    Stage 1 reads every law's replicates below 4,000; stage 2 reads a law's replicates below
    16,000 when any of them is at or above 4,000.  A replicate with no line is neither a draw
    nor a refusal, so an incomplete run shows as a short ``draws + refused``.
    """
    records = [r for r in read_raw(raws).values() if r["mode"] == "calpilot"]
    rows = []
    for name in CALIBRATION_LAWS:
        mine = sorted((r for r in records if r["law"] == name), key=lambda r: r["replicate"])
        for stage, top in ((1, CALIBRATION_PILOT_DRAWS), (2, CALIBRATION_FOLLOWUP_DRAWS)):
            if stage == 2 and not any(r["replicate"] >= CALIBRATION_PILOT_DRAWS for r in mine):
                continue
            fits = [
                r["fits"].get("truth", {"error": "missing"}) for r in mine if r["replicate"] < top
            ]
            tag = BOOTSTRAP_TAGS[stage]
            rows += [{**row, "stage": stage} for row in _calibration_rows(name, fits, tag)]
    table = pd.DataFrame(rows)
    if write:
        table.to_csv(CALIBRATION_EXTENDED_CSV, index=False, float_format="%.6f")
    return table


def _robustness_row(
    name: str,
    cell: str,
    effect: str,
    fits: dict[int, Any],
    kept: dict[int, Any],
    values: np.ndarray,
    truths: dict[str, float],
    truth_fits: dict[int, Any],
    seconds: list[float],
) -> dict[str, Any]:
    draws = len(values)
    own = float(np.std(values, ddof=1)) if draws > 1 else float("nan")
    mean = (float(np.mean(values)) - truths[effect]) / own if draws > 1 else float("nan")
    half = sizing.Z99 / np.sqrt(draws) if draws else float("nan")
    paired = [
        kept[k]["readings"][effect][0] - truth_fits[k]["readings"][effect][0]
        for k in kept
        if "readings" in truth_fits.get(k, {})
    ]
    if cell != "truth" and len(paired) > 1:
        difference = float(np.mean(paired)) / own
        spread = float(np.std(paired, ddof=1)) / own / np.sqrt(len(paired))
    else:
        difference, spread = float("nan"), float("nan")
    efficient = _efficient(name, effect)
    limit = study.LIMITS.get(name, {}).get(cell)
    if cell == PLUG_IN:
        limit = study.PLUG_IN_LIMITS[name]
    index = law.effect_names(law.LAWS[name]).index(effect)
    return {
        "law": name,
        "cell": cell,
        "effect": effect,
        "draws": draws,
        "refused": len(fits) - draws,
        "share": (len(fits) - draws) / len(fits) if fits else float("nan"),
        "own_sd": own,
        "mean": mean,
        "mean_low": mean - half,
        "mean_high": mean + half,
        "own_over_efficient": own / efficient,
        "limit": 0.0 if limit is None else limit[index],
        "difference": difference,
        "difference_low": difference - sizing.Z99 * spread,
        "difference_high": difference + sizing.Z99 * spread,
        "seconds": float(np.mean(seconds)) if seconds else float("nan"),
    }


def _calibration_row(
    name: str, label: str, estimates: np.ndarray, errors: np.ndarray, truth: float, tag: str
) -> dict[str, Any]:
    draws = len(estimates)
    ratio = float(np.mean(errors)) / float(np.std(estimates, ddof=1))
    rng = np.random.default_rng(stream_seed(study.STUDY, rooted(tag), name, label))
    boot = np.empty(BOOTSTRAP_REPLICATES)
    for b in range(BOOTSTRAP_REPLICATES):
        pick = rng.integers(0, draws, size=draws)
        spread = np.std(estimates[pick], ddof=1)
        boot[b] = np.mean(errors[pick]) / spread if spread > 0 else np.nan
    boot_sd = float(np.nanstd(boot, ddof=1))
    covered = np.abs(estimates - truth) <= 1.959964 * errors
    return {
        "law": name,
        "label": label,
        "draws": draws,
        "se_ratio": ratio,
        "se_ratio_bootstrap_sd": boot_sd,
        "c": draws * boot_sd**2,
        "coverage": float(np.mean(covered)),
    }


def summarize_extended(raws: list[Path]) -> pd.DataFrame:
    """Each extended-pilot cell's effect rows: draws, refusals and own-SD mean."""
    records = [r for r in read_raw(raws).values() if r["mode"] == "extended"]
    rows = []
    for name, parent in sorted({(r["law"], r["cell"]) for r in records}):
        mine = [r for r in records if r["law"] == name and r["cell"] == parent]
        truths = study.truths(name)
        arms = [parent] + [s for s, p in study.SHARED_FITS.items() if p == parent]
        for cell in arms:
            fits = {r["replicate"]: r["fits"].get(cell, {"error": "missing"}) for r in mine}
            kept = {k: v for k, v in fits.items() if "readings" in v}
            for effect in law.effect_names(law.LAWS[name]):
                values = np.array([v["readings"][effect][0] for v in kept.values()])
                own = float(np.std(values, ddof=1))
                rows.append(
                    {
                        "law": name,
                        "cell": cell,
                        "effect": effect,
                        "draws": len(values),
                        "refused": len(fits) - len(values),
                        "mean": (float(np.mean(values)) - truths[effect]) / own,
                    }
                )
    return pd.DataFrame(rows)


# ----------------------------------------------------------------------- classification


def _rank(key: tuple[str, str, str]) -> tuple[int, int, int]:
    """Declaration order: law, then cell, then effect row (the fixed path's tie-break)."""
    name, cell, effect = key
    return (
        ROBUSTNESS_LAWS.index(name),
        study.CELLS[name].index(cell),
        law.effect_names(law.LAWS[name]).index(effect),
    )


def _calibration_pilots(calibration: pd.DataFrame) -> list[sizing.CalibrationPilot]:
    return [
        sizing.CalibrationPilot(
            row.law,
            row.label,
            float(row.se_ratio),
            float(row.se_ratio_bootstrap_sd),
            float(row.coverage),
            int(row.draws),
            float(row.c),
        )
        for row in calibration.itertuples(index=False)
    ]


def classify(
    table: pd.DataFrame | None = None,
    calibration: pd.DataFrame | None = None,
    *,
    extended: pd.DataFrame | None = None,
    calibration_extended: pd.DataFrame | None = None,
    rung: pd.DataFrame | None = None,
) -> dict[str, Any]:
    """Every cell's kind, the consistent family's R and the calibration screen (plan 5.1).

    ``rung`` is the n = 500 rung's table (:func:`summarize_rung`; :data:`RUNG_CSV` when it
    exists).  ``rung_owed`` names it until every label of ``S`` holds its
    :data:`PILOT_DRAWS` draws and refusals, and its refusals count toward ``over_limit``.

    ``extended`` is the summary of the extended pilots (:func:`summarize_extended`), when the
    fixed path owes them; its refusals enter the share of the path's later steps, each pilot
    read alone.  ``calibration_extended`` is the extended truth-cell pilot's table
    (:func:`summarize_calibration`), read by :func:`_calibration_outcome`.  ``over_limit``
    covers every cell, the truth cells and both extended pilots included, while the consistent
    family's share reads the robustness cells only.
    """
    table = pd.read_csv(PILOT_CSV) if table is None else table
    calibration = pd.read_csv(CALIBRATION_CSV) if calibration is None else calibration
    consistent, flags, demoted, refused, other = [], [], [], {}, {}
    for row in table.itertuples(index=False):
        total = int(row.draws + row.refused)
        if row.cell == PLUG_IN:
            continue  # its refusals are in b3's union
        if row.cell == "truth":
            other[f"{row.law}/truth"] = (int(row.refused), total)
            continue
        refused[f"{row.law}/{row.cell}"] = (int(getattr(row, "refused_union", row.refused)), total)
        key = (row.law, row.cell, row.effect)
        if row.cell in study.CONSISTENT.get(row.law, ()):
            pilot = sizing.PilotRow(
                key,
                float(row.mean),
                int(row.draws),
                (float(row.difference_low), float(row.difference_high)),
            )
            consistent.append(pilot)
            if sizing.flagged(pilot):
                flags.append(key)
        elif study.MUST_FAIL.get(row.law, {}).get(row.cell) == row.effect:
            if not sizing.must_fail_holds(
                float(row.limit), float(row.own_over_efficient), float(row.mean), int(row.draws)
            ):
                demoted.append((row.law, row.cell))
    share = sizing.share_of(refused)
    means, later = None, None
    if extended is not None:
        means = {(r.law, r.cell, r.effect): float(r.mean) for r in extended.itertuples(index=False)}
        extended_refused = {
            f"extended {r.law}/{r.cell}": (int(r.refused), int(r.draws + r.refused))
            for r in extended.itertuples(index=False)
        }
        later = sizing.share_of({**refused, **extended_refused})
        other.update(extended_refused)
    cells = sum(len(study.CONSISTENT[name]) for name in ROBUSTNESS_LAWS)
    family = sizing.size_family(
        consistent,
        cells,
        share,
        study.R_MAX,
        extended_means=means,
        extended_share=later,
        rank=_rank,
    )
    calibration_part = _calibration_outcome(calibration, calibration_extended, other)
    if rung is None and RUNG_CSV.exists():
        rung = pd.read_csv(RUNG_CSV)
    rung_owed = []
    if rung is None or not _complete(rung.assign(law=RUNG_LAW), RUNG_LAW, PILOT_DRAWS):
        rung_owed.append(f"the gated n = {RUNG_N} rung of {RUNG_LAW} on the engine pilot")
    if rung is not None and len(rung):
        first = rung.iloc[0]
        other[f"rung {RUNG_LAW}/truth n {RUNG_N}"] = (
            int(first["refused"]),
            int(first["draws"] + first["refused"]),
        )
    every = {**refused, **other}
    return {
        "share": share,
        "extended_share": later,
        "over_limit": sorted(k for k, (f, t) in every.items() if t and f / t > sizing.SHARE_LIMIT),
        "flagged": flags,
        "demoted": demoted,
        "family": family,
        "rung_owed": rung_owed,
        **calibration_part,
    }


def _complete(rows: pd.DataFrame, name: str, draws: int) -> bool:
    """Whether ``rows`` hold every calibration label of ``name`` at exactly ``draws`` draws."""
    mine = rows[rows["law"] == name]
    expected = {label.removeprefix(f"{name}_") for label in study.labels(name)}
    return set(mine["label"]) == expected and bool(
        ((mine["draws"] + mine["refused"]) == draws).all()
    )


def _calibration_outcome(
    calibration: pd.DataFrame,
    extended: pd.DataFrame | None,
    refusals: dict[str, tuple[int, int]],
) -> dict[str, Any]:
    """The calibration screen's part of :func:`classify` (plan 5.1, rev 8.2).

    Every declaration owes the extended truth-cell pilot of the gated arm (4,000 draws a law).
    On it a row beyond its family-wise bound is a confirmed departure, owed a diagnosis, and a
    law with a row in either zone (between 2.576 and 3.56 SD on its SE ratio or its coverage)
    owes the follow-up, which re-reads all its rows on 16,000 pooled draws.  A confirmed
    departure refuses only when its confirming stage places it wholly in the run's
    defect-suspect region (``calibration_refused``).  A stage counts only when every row of its
    laws holds its full draws.  The calibration R is read from the final rows.
    """
    owed: list[str] = []
    followup: list[str] = []
    confirmed: list[str] = []
    refused: list[str] = []
    decision: sizing.CalibrationDecision | None = None
    stage_one: list[sizing.CalibrationPilot] = []
    stage_two_rows: pd.DataFrame | None = None
    final = calibration
    if extended is None:
        owed.append("the extended truth-cell pilot of every law")
    else:
        for row in extended.itertuples(index=False):
            refusals[f"calibration pilot {row.law}/truth stage {row.stage}"] = (
                int(row.refused),
                int(row.draws + row.refused),
            )
        first = extended[extended["stage"] == 1]
        short = [n for n in CALIBRATION_LAWS if not _complete(first, n, CALIBRATION_PILOT_DRAWS)]
        owed += [f"{name}: the extended truth-cell pilot is incomplete" for name in short]
        if not short:
            second = extended[extended["stage"] == 2]

            def stage_two(laws: list[str]) -> list[sizing.CalibrationPilot]:
                for name in laws:
                    if not _complete(second, name, CALIBRATION_FOLLOWUP_DRAWS):
                        owed.append(f"{name}: the 12,000-draw follow-up is owed")
                return _calibration_pilots(second[second["law"].isin(laws)])

            stage_one, stage_two_rows = _calibration_pilots(first), second
            decision = sizing.calibration_decision(
                stage_one, stage_two, len(first), study.CALIBRATION_REPLICATES
            )
            confirmed, refused, followup = (
                decision.confirmed,
                decision.refused,
                decision.followup,
            )
            uncalled = sorted(set(second["law"]) - set(followup))
            if uncalled:
                warnings.warn(
                    f"follow-up draws on {uncalled}, which the rule did not call for, are "
                    "ignored (their refusals still count)",
                    stacklevel=2,
                )
            final = pd.concat(
                [first[~first["law"].isin(followup)], second[second["law"].isin(followup)]]
            )
    replicates = sizing.calibration_replicates_of(
        final["c"].to_numpy() if len(final) else [sizing.C_PLAN] * len(study.CALIBRATION_LABELS)
    )
    raised = decision is not None and replicates not in (None, decision.replicates)
    if raised and stage_two_rows is not None and replicates is not None:
        # A raised R narrows the run's interval, and with it the defect-suspect region.
        rows = stage_two_rows
        refused = sizing.calibration_decision(
            stage_one,
            lambda laws: _calibration_pilots(rows[rows["law"].isin(laws)]),
            len(stage_one),
            replicates,
        ).refused
    return {
        "calibration_replicates": replicates,
        "calibration_flags": [
            _calibration_key(name)
            for name in (
                sizing.departures(_calibration_pilots(final), len(study.CALIBRATION_LABELS))
                if extended is None
                else confirmed
            )
        ],
        "calibration_refused": [_calibration_key(name) for name in refused],
        "calibration_owed": owed,
        "calibration_followup": followup,
    }


def _calibration_key(name: str) -> tuple[str, str, str]:
    """A calibration row's flag key, ``(law, "truth", label)``, in ``calibration_flags``."""
    by_length = sorted(CALIBRATION_LAWS, key=len, reverse=True)
    law_name = next(n for n in by_length if name.startswith(f"{n}_"))
    return (law_name, "truth", name.removeprefix(f"{law_name}_"))


def ready(outcome: dict[str, Any]) -> None:
    """Refuse the declaration while the pilot shows something to do first (plan 5.1, 5.6).

    Each of these stops the declaration commit, and none moves an R rule of 5.1:

    - no calibration R within the ceiling;
    - the extended truth-cell pilot, or a follow-up it calls for, owed or incomplete;
    - a confirmed calibration departure that refuses (its family-wise interval wholly in the
      run's defect-suspect region): its diagnosis ends in a fix or a learner change, either
      way under fresh pilots;
    - a cell, truth cells and extended pilots included, whose refused share exceeds 0.005;
    - an extended robustness pilot still owed, or the n = 500 rung's reading;
    - a flagged consistent row, or a confirmed calibration departure, with no diagnosis in
      ``DIAGNOSED`` (no flag or departure passes in silence);
    - a ``DIAGNOSED`` entry that is empty, or whose key the pilot neither flags nor confirms.
    """
    problems = []
    if outcome["calibration_replicates"] is None:
        problems.append("no calibration R within the ceiling")
    if outcome["calibration_owed"]:
        problems.append(f"calibration pilots owed: {outcome['calibration_owed']}")
    if outcome["over_limit"]:
        problems.append(f"cells above the refusal limit 0.005: {outcome['over_limit']}")
    if outcome["family"].extended:
        problems.append(f"extended pilots owed: {outcome['family'].extended}")
    if outcome["rung_owed"]:
        problems.append(f"engine pilot readings owed: {outcome['rung_owed']}")
    if outcome["calibration_refused"]:
        problems.append(
            f"confirmed calibration departures in the defect-suspect region "
            f"{outcome['calibration_refused']}: fix and re-run the pilots, or change the "
            "learners under a fresh pilot"
        )
    needed = [*outcome["flagged"], *outcome["calibration_flags"]]
    silent = [key for key in needed if key not in study.DIAGNOSED]
    if silent:
        problems.append(f"rows with no recorded diagnosis: {silent}")
    empty = [key for key, note in study.DIAGNOSED.items() if not str(note).strip()]
    stale = [key for key in study.DIAGNOSED if key not in needed]
    if empty or stale:
        problems.append(f"empty or stale DIAGNOSED entries: {sorted({*empty, *stale})}")
    if problems:
        raise RuntimeError("the declaration is refused: " + "; ".join(problems))


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "mode",
        choices=(
            "run",
            "extended",
            "calibration",
            "calibration-followup",
            "summarize",
            "summarize-calibration",
            "classify",
            "count",
        ),
    )
    parser.add_argument("--raw", type=Path, nargs="*", default=[])
    parser.add_argument("--jobs", type=int, default=os.cpu_count() or 1)
    parser.add_argument("--shard", type=int, default=0)
    parser.add_argument("--shards", type=int, default=1)
    parser.add_argument("--draws", type=int, default=None)
    parser.add_argument("--cells", default="")
    parser.add_argument("--laws", default="")
    arguments = parser.parse_args()
    if arguments.mode == "run":
        draws = PILOT_DRAWS if arguments.draws is None else arguments.draws
        todo: list[Any] = tasks(draws, arguments.shard, arguments.shards)
        run(
            arguments.raw[0],
            arguments.jobs,
            todo,
            one,
            f"pilot_{arguments.shard}_of_{arguments.shards}",
        )
    elif arguments.mode == "extended":
        draws = EXTENDED_DRAWS if arguments.draws is None else arguments.draws
        cells = [item.split(":", 1) for item in arguments.cells.split(",") if item]
        todo = [
            ("extended", name, study.SHARED_FITS.get(cell, cell), replicate)
            for name, cell in cells
            for replicate in range(draws)
            if replicate % arguments.shards == arguments.shard
        ]
        run(
            arguments.raw[0],
            arguments.jobs,
            todo,
            one_extended,
            f"extended_{arguments.shard}_of_{arguments.shards}",
        )
    elif arguments.mode == "calibration":
        draws = CALIBRATION_PILOT_DRAWS if arguments.draws is None else arguments.draws
        run(
            arguments.raw[0],
            arguments.jobs,
            list(calibration_tasks(draws, arguments.shard, arguments.shards)),
            one_calibration,
            f"calpilot_{arguments.shard}_of_{arguments.shards}",
        )
    elif arguments.mode == "calibration-followup":
        laws = tuple(name for name in arguments.laws.split(",") if name)
        if not laws or not set(laws) <= set(CALIBRATION_LAWS):
            raise SystemExit(f"--laws takes a comma list of {CALIBRATION_LAWS}")
        run(
            arguments.raw[0],
            arguments.jobs,
            list(
                calibration_tasks(
                    CALIBRATION_FOLLOWUP_DRAWS,
                    arguments.shard,
                    arguments.shards,
                    laws=laws,
                    start=CALIBRATION_PILOT_DRAWS,
                )
            ),
            one_calibration,
            f"calfollowup_{arguments.shard}_of_{arguments.shards}",
        )
    elif arguments.mode == "summarize-calibration":
        print(summarize_calibration(arguments.raw).to_string(index=False))
    elif arguments.mode == "summarize":
        table, calibration = summarize(arguments.raw)
        print(table.to_string(index=False))
        print(calibration.to_string(index=False))
    elif arguments.mode == "classify":
        extended = summarize_extended(arguments.raw) if arguments.raw else None
        calibration_extended = (
            pd.read_csv(CALIBRATION_EXTENDED_CSV) if CALIBRATION_EXTENDED_CSV.exists() else None
        )
        outcome = classify(extended=extended, calibration_extended=calibration_extended)
        print(outcome)
        ready(outcome)
    else:
        print(len(read_raw(arguments.raw)))


if __name__ == "__main__":
    main()
