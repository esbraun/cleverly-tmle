"""The engine pilots of ``mediation-incremental`` (plan X5 5.1, 5.4 and 8, PR 2 step 4).

Pilots, not results.  Every fit uses the study's correctly specified learners, with a cell's
declared wrong versions in place of their correct ones (plan 5.4), under the shipped weighted
per-block ``b`` tilt.  Each fit records each block's and effect's estimate and reported SE, the
targeting loop's passes, each tilt's inner codes and its largest inner Newton step count; or
its refusal, with the cause read from the engine's :class:`~cleverly.exceptions.DataError`:
``cap`` (the loop left a score unsolved at its pass cap), ``nonfinite`` (a non-finite step or
score) or ``other``.  Only a ``DataError`` is a refusal; anything else is a pilot bug and stops
the run.

- **Engine pilot** (``run``): on each of :data:`PILOT_DRAWS` draws of ``S`` and of ``S0``, the
  truth cell and every robustness cell of :data:`~tests.studies.mediation_incremental.CELLS`
  on the same draw and folds.  Two second estimators share a cell's initial fits:
  ``g1+no_g_tilt`` re-targets ``g1`` without the ``g`` tilt (M12, the untilted arm of
  ``g_targeting_necessity``) and ``b3+plug_in`` reads ``b3``'s untargeted plug-in
  (``targeting_necessity``).  The study writes a cell and its second arm in one key, so a draw
  either refuses is lost to both (``refused_union``).
- **Slow-g pilot** (``gslow``): on each of :data:`PILOT_DRAWS` draws of ``S`` at each ladder
  size, the truth cell and every rung of
  :data:`~tests.studies.mediation_incremental.SLOW_G_RUNGS` at that size, on the same draw:
  each rung's bias, coverage, SE ratio and the predictive pass of its coverage verdict at
  R = 2,000 (plan 5.4).
- **Extended pilot** (``extended --cells S:h1+r1,...``): :data:`EXTENDED_DRAWS` draws of each
  named cell on its own stream, for the fixed path of 5.1.
- **Calibration pilot** (``calibration``, then ``calibration-followup --laws ...``): the
  extended truth-cell pilot of plan 5.1 on the IPSI calibration family, replicates 0 to 3,999
  of each law, and replicates 4,000 to 15,999 of a law the screen follows up.
- **Replay** (``replay --cap N``): every ``cap`` refusal under the given raw directories,
  refitted on its own draw and folds with the pass cap raised to N (plan 2.3); a ``nonfinite``
  refusal is never replayed, it is diagnosed.

``summarize`` writes, beside this module, :data:`PILOT_CSV` (one row per law, cell and label:
draws, refusals, own SD, mean error over the own SD with its 99% interval, own SD over the
efficient SD, the declared limit and prediction, the mean minus the truth cell's on the same
draws with its 99% interval, SE over SD and coverage), :data:`FITS_CSV` (one row per law and
cell: refusals by cause and the union, the loop's passes, the passes at the cap, inner step
counts, inner codes, CPU seconds), :data:`CALIBRATION_CSV` (the engine pilot's truth-cell rows:
SE ratio, its bootstrap SD, ``c = R_p SD^2``, coverage) and, from the slow-g pilot,
:data:`SLOW_G_CSV`.  ``summarize-calibration`` writes :data:`CALIBRATION_EXTENDED_CSV` (column
``stage``).  ``classify`` reads them all, applies plan 5.1 and 5.4
(:mod:`tests.studies.mediation_incremental_sizing`) and refuses the declaration while anything
is owed (:func:`ready`).

Every engine-pilot draw comes from ``sample_seed("x5i-pilot/<root>", law, "pilot", r)`` and its
fit seed from ``fit_seed("x5i-pilot/<root>", ...)``, which hashes the stream label
``"x5i-pilot/<root>-fit"``; one fit seed serves every cell of a draw.  A slow-g draw reads the
same stream with tag ``"gslow_n<n>"``, an extended draw ``"x5i-extpilot/<root>"`` with the cell
as tag and a calibration draw ``"x5i-calpilot/<root>"`` with tag ``"truth"``.  Each bootstrap
reads its tag of :data:`BOOTSTRAP_TAGS` under the root.  The root is the declared
:data:`~tests.studies.mediation_incremental.PILOT_SEED_ROOT`.  A run appends one JSON line per
draw, so a stopped run resumes; a cut-short line is skipped and its draw run again.
``--shard i --shards k`` runs the draws whose index is ``i`` modulo ``k``::

    export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \\
        VECLIB_MAXIMUM_THREADS=1 NUMEXPR_NUM_THREADS=1
    python -m tests.studies.mediation_incremental_pilot run --raw <dir> --jobs <cores>
    python -m tests.studies.mediation_incremental_pilot gslow --raw <dir> --jobs <cores>
    python -m tests.studies.mediation_incremental_pilot calibration --raw <cal dir> --jobs <cores>
    python -m tests.studies.mediation_incremental_pilot calibration-followup --raw <cal dir> \\
        --jobs <cores> --laws S[,S0]
    python -m tests.studies.mediation_incremental_pilot extended --raw <ext dir> --jobs <cores> \\
        --cells S:h1+r1
    python -m tests.studies.mediation_incremental_pilot replay --raw <dir> [<dir> ...] \\
        --out <replay dir> --cap 8000 --jobs <cores>
    python -m tests.studies.mediation_incremental_pilot summarize --raw <dir> [<dir> ...]
    python -m tests.studies.mediation_incremental_pilot summarize-calibration --raw <cal dir>
    python -m tests.studies.mediation_incremental_pilot classify [--raw <ext dir>] \\
        [--pilots <dir> ...] [--replay <replay dir>]
"""

from __future__ import annotations

import argparse
import json
import os
import re
import time
import traceback
import warnings
from collections.abc import Callable
from multiprocessing import Pool
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from cleverly.estimators import _mediation_targeting
from cleverly.estimators._mediation_targeting import INNER_MAX_ITER
from cleverly.exceptions import DataError
from tests.studies import _mediation_incremental_law as law
from tests.studies import mediation_incremental as study
from tests.studies import mediation_incremental_sizing as sizing
from tests.studies import mediation_static_sizing as shared
from tests.studies.evidence.seeds import stream_seed

PILOT_DRAWS = shared.PILOT_DRAWS
EXTENDED_DRAWS = shared.EXTENDED_DRAWS
CALIBRATION_PILOT_DRAWS = 4_000
CALIBRATION_FOLLOWUP_DRAWS = 16_000
BOOTSTRAP_REPLICATES = 2_000
LAWS = ("S", "S0")
HERE = Path(__file__).parent
PILOT_CSV = HERE / "mediation_incremental_pilot.csv"
FITS_CSV = HERE / "mediation_incremental_pilot_fits.csv"
CALIBRATION_CSV = HERE / "mediation_incremental_pilot_calibration.csv"
CALIBRATION_EXTENDED_CSV = HERE / "mediation_incremental_pilot_calibration_extended.csv"
SLOW_G_CSV = HERE / "mediation_incremental_pilot_gslow.csv"
EXTENDED_CSV = HERE / "mediation_incremental_pilot_extended.csv"
REPLAY_CSV = HERE / "mediation_incremental_pilot_replay.csv"
#: The bootstrap tags of the engine pilot's calibration rows, the calibration pilot's two
#: stages and the slow-g rungs, each read under the root.
BOOTSTRAP_TAGS: dict[Any, str] = {
    "pilot": "x5i-pilot-bootstrap",
    1: "x5i-calpilot-bootstrap",
    2: "x5i-calpilot-bootstrap-16k",
    "gslow": "x5i-pilot-gslow-bootstrap",
}
PLUG_IN = f"{study.NECESSITY_CELL}+plug_in"
#: The second estimators on a cell's fits: name, parent cell.
CHILDREN = {"g1+no_g_tilt": "g1", PLUG_IN: study.NECESSITY_CELL}
THREAD_VARIABLES = (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "NUMEXPR_NUM_THREADS",
)

Key = tuple[str, str, str, int]
#: The engine's declared pass cap (``Targeting(max_iter=20)`` resolves to 2,000 passes).
CAP = _mediation_targeting.INCREMENTAL_MAX_PASSES


def rooted(label: str) -> str:
    """A pilot stream or bootstrap label under the declared fresh seed root."""
    return f"{label}/{study.PILOT_SEED_ROOT}"


def seeds(stream: str, name: str, tag: str, replicate: int) -> tuple[int, int]:
    """The sample and fit seed of one pilot draw."""
    return (
        study.sample_seed(rooted(stream), name, tag, replicate),
        study.fit_seed(rooted(stream), name, tag, replicate),
    )


def labels() -> tuple[str, ...]:
    """The blocks, then the effects, in the engine's names."""
    return (*law.block_names(), *law.effect_names())


def pilot_cells(name: str) -> tuple[str, ...]:
    """The cells fitted on each engine-pilot draw of ``name``, the truth cell first."""
    return ("truth", *study.CELLS[name])


def children(cell: str) -> list[str]:
    """The second estimators that read ``cell``'s initial fits."""
    return [child for child, parent in CHILDREN.items() if parent == cell]


# ----------------------------------------------------------------------- one fit


def _readings(psi: Any, influence: Any) -> dict[str, list[float]]:
    psi = np.asarray(psi)
    estimates = [*psi, *(psi[i] - psi[k] for i, k in law.contrasts())]
    if influence is None:
        se = [float("nan")] * len(estimates)
    else:
        curves = np.column_stack(
            [influence, *(influence[:, i] - influence[:, k] for i, k in law.contrasts())]
        )
        # Unit-weight draws: the engine's SE is sqrt(var(curve, ddof=1) / n) (the design
        # test pins it against MediationTMLE.fit).
        se = (curves.std(axis=0, ddof=1) / np.sqrt(curves.shape[0])).tolist()
    return {
        label: [float(e), float(s)] for label, e, s in zip(labels(), estimates, se, strict=True)
    }


def _record(targeting: Any) -> dict[str, Any]:
    return {
        "readings": _readings(targeting.psi, targeting.influence),
        "passes": int(targeting.passes),
        "codes": targeting.codes,
        "inner": {name: int(count) for name, count in targeting.inner.items()},
    }


def refusal(error: DataError) -> dict[str, Any]:
    """A refused fit: the message and its cause (``cap``, ``nonfinite`` or ``other``)."""
    text = str(error)
    capped = re.search(r"unsolved after (\d+) passes", text)
    if capped:
        out: dict[str, Any] = {"reason": "cap", "passes": int(capped.group(1))}
    elif "non-finite" in text:
        out = {"reason": "nonfinite"}
    else:
        out = {"reason": "other"}
    out["error"] = f"DataError: {text}"[:300]
    return out


def crash(error: Exception) -> dict[str, Any]:
    """A fit that raised something other than a refusal: a pilot or engine bug.

    It is recorded rather than raised, so one bad draw does not stop every resume of the run;
    :func:`ready` refuses while any crash stands, so the bug is fixed and the draws re-run.
    """
    trace = "".join(traceback.format_exception(error))[-1500:]
    return {"reason": "crash", "error": f"{type(error).__name__}: {error}"[:300], "trace": trace}


def fit_cells(
    name: str,
    cells: tuple[str, ...],
    frame: pd.DataFrame,
    seed: int,
    *,
    max_passes: int | None = None,
    only: tuple[str, ...] | None = None,
) -> dict[str, Any]:
    """Fit every cell on one draw, with its second estimators; only a refusal is caught.

    ``only`` restricts the fits recorded to those named (a replay of one fit).
    """
    model = law.LAWS[name]
    out: dict[str, Any] = {}
    for cell in cells:
        start = time.process_time()
        fits = None
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            try:
                fits = law.initial(model, frame, cell, seed=seed)
                if only is None or cell in only:
                    out[cell] = _record(fits.target(max_passes=max_passes))
            except DataError as error:
                out[cell] = refusal(error)
            except Exception as error:  # a pilot bug: recorded, and ready() refuses on it
                out[cell] = crash(error)
            if cell in out:
                out[cell]["seconds"] = time.process_time() - start
            for child in children(cell):
                if only is not None and child not in only:
                    continue
                begin = time.process_time()
                if fits is None:
                    out[child] = {"error": "the parent's initial fits refused", "reason": "parent"}
                else:
                    try:
                        if child.endswith("+no_g_tilt"):
                            out[child] = _record(
                                fits.target(mutation="no_g_tilt", max_passes=max_passes)
                            )
                        else:
                            untargeted = fits.target(targeted=False)
                            out[child] = {"readings": _readings(untargeted.psi, None)}
                    except DataError as error:
                        out[child] = refusal(error)
                    except Exception as error:
                        out[child] = crash(error)
                out[child]["seconds"] = time.process_time() - begin
    return out


# ----------------------------------------------------------------------- draws


def draw(mode: str, name: str, tag: str, replicate: int) -> tuple[pd.DataFrame, int, tuple]:
    """The frame, fit seed and cells of one pilot draw, from its key."""
    if mode == "pilot":
        sample, fit = seeds(study.STREAMS["pilot"], name, "pilot", replicate)
        return law.LAWS[name].draw(law.N, sample), fit, pilot_cells(name)
    if mode == "gslow":
        n = int(tag.removeprefix("n"))
        sample, fit = seeds(study.STREAMS["pilot"], name, f"gslow_n{n}", replicate)
        return law.LAWS[name].draw(n, sample), fit, ("truth", *study.slow_g_cells(n))
    if mode == "extended":
        sample, fit = seeds(study.STREAMS["extended_pilot"], name, tag, replicate)
        return law.LAWS[name].draw(law.N, sample), fit, (tag,)
    if mode == "calpilot":
        sample, fit = seeds(study.STREAMS["calibration_pilot"], name, "truth", replicate)
        return law.LAWS[name].draw(law.N, sample), fit, ("truth",)
    raise ValueError(f"no pilot mode {mode!r}")


def one(task: Key) -> dict[str, Any]:
    """Fit one draw of any mode."""
    mode, name, tag, replicate = task
    frame, fit, cells = draw(mode, name, tag, replicate)
    return {
        "mode": mode,
        "law": name,
        "cell": tag,
        "replicate": replicate,
        "fits": fit_cells(name, cells, frame, fit),
    }


def one_replay(task: tuple[Key, str, int]) -> dict[str, Any]:
    """Refit one ``cap`` refusal on its own draw and folds at a raised cap."""
    (mode, name, tag, replicate), fit_name, cap = task
    frame, fit, _ = draw(mode, name, tag, replicate)
    parent = CHILDREN.get(fit_name, fit_name)
    fits = fit_cells(name, (parent,), frame, fit, max_passes=cap, only=(fit_name,))
    return {
        "mode": "replay",
        "law": name,
        "cell": f"{mode}|{tag}|{fit_name}|{cap}",
        "replicate": replicate,
        "cap": cap,
        "fits": {fit_name: fits[fit_name]},
    }


def tasks(mode: str, shard: int, shards: int, **kwargs: Any) -> list[Key]:
    """The keys of this shard's draws of ``mode``."""
    every: list[Key]
    if mode == "pilot":
        every = [(mode, n, "", r) for r in range(PILOT_DRAWS) for n in LAWS]
    elif mode == "gslow":
        every = [
            (mode, study.SLOW_G_LAW, f"n{n}", r)
            for r in range(PILOT_DRAWS)
            for n in study.SLOW_G_SIZES
        ]
    elif mode == "extended":
        every = [(mode, n, cell, r) for n, cell in kwargs["cells"] for r in range(EXTENDED_DRAWS)]
    else:
        laws = kwargs.get("laws", LAWS)
        followup = bool(kwargs.get("followup"))
        top = CALIBRATION_FOLLOWUP_DRAWS if followup else CALIBRATION_PILOT_DRAWS
        start = CALIBRATION_PILOT_DRAWS if followup else 0
        every = [("calpilot", n, "", r) for r in range(start, top) for n in laws]
    return [task for index, task in enumerate(every) if index % shards == shard]


def read_raw(raws: list[Path]) -> dict[Key, dict[str, Any]]:
    """Every complete line under ``raws``, keyed by mode, law, cell tag and replicate."""
    out: dict[Key, dict[str, Any]] = {}
    for raw in raws:
        for path in sorted(raw.glob("*.jsonl")):
            for line in path.read_text().splitlines():
                try:
                    record = json.loads(line)
                except json.JSONDecodeError:
                    continue
                key = (record["mode"], record["law"], record["cell"], int(record["replicate"]))
                out[key] = record
    return out


def cap_refusals(records: dict[Key, dict[str, Any]]) -> list[tuple[Key, str]]:
    """Every ``cap`` refusal: its draw's key and the fit's name."""
    return sorted(
        (key, fit_name)
        for key, record in records.items()
        if record["mode"] != "replay"
        for fit_name, fit in record["fits"].items()
        if fit.get("reason") == "cap"
    )


def _key(task: Any) -> Key:
    if len(task) == 3:  # a replay
        (mode, name, tag, replicate), fit_name, cap = task
        return ("replay", name, f"{mode}|{tag}|{fit_name}|{cap}", replicate)
    return tuple(task)


def run(raw: Path, jobs: int, todo: list[Any], worker: Callable[[Any], Any], tag: str) -> None:
    """Fit every task not yet in ``raw``, appending each line as it finishes."""
    for variable in THREAD_VARIABLES:
        if os.environ.get(variable) != "1":
            raise SystemExit(f"set {variable}=1 before the pilot")
    raw.mkdir(parents=True, exist_ok=True)
    done = set(read_raw([raw]))
    keyed = [task for task in todo if _key(task) not in done]
    with Pool(jobs) as pool, (raw / f"{tag}.jsonl").open("a") as handle:
        for record in pool.imap_unordered(worker, keyed):
            handle.write(json.dumps(record) + "\n")
            handle.flush()


# ----------------------------------------------------------------------- the tables


def _limit(name: str, cell: str) -> tuple[float, ...] | None:
    if cell in study.CONTROL_LIMITS.get(name, {}):
        return study.CONTROL_LIMITS[name][cell]
    if cell in study.LIMITS.get(name, {}):
        return study.LIMITS[name][cell]
    return (0.0,) * len(law.effect_names()) if cell in study.CELLS[name] else None


def _ci(gap: np.ndarray, own: float) -> tuple[float, float, float]:
    spread = float(np.std(gap, ddof=1)) / np.sqrt(len(gap))
    mean = float(np.mean(gap))
    return mean / own, (mean - shared.Z99 * spread) / own, (mean + shared.Z99 * spread) / own


def _label_row(
    name: str,
    cell: str,
    label: str,
    fits: list[dict[str, Any]],
    truth_fits: list[dict[str, Any]] | None,
    efficient: dict[str, float],
) -> dict[str, Any]:
    """One label's row: bias, spread, the gap to the truth cell, SE ratio and coverage."""
    kept = [i for i, fit in enumerate(fits) if "readings" in fit]
    row: dict[str, Any] = {
        "law": name,
        "cell": cell,
        "label": label,
        "draws": len(kept),
        "refused": len(fits) - len(kept),
    }
    if len(kept) < 2:
        return row
    estimate = np.array([fits[i]["readings"][label][0] for i in kept])
    se = np.array([fits[i]["readings"][label][1] for i in kept])
    own = float(estimate.std(ddof=1))
    error = estimate - study.truths(name)[label]
    half = shared.Z99 / np.sqrt(len(kept))
    mean = float(error.mean() / own)
    row.update(
        own_sd=own,
        mean=mean,
        mean_low=mean - half,
        mean_high=mean + half,
        own_over_efficient=own / efficient[label],
    )
    limit = _limit(name, cell)
    if limit is not None and label in law.effect_names():
        value = limit[law.effect_names().index(label)]
        row["limit"] = value
        row["prediction"] = value / row["own_over_efficient"]
    if truth_fits is not None and cell != "truth":
        paired = [i for i in kept if "readings" in truth_fits[i]]
        if len(paired) > 1:
            gap = np.array(
                [
                    fits[i]["readings"][label][0] - truth_fits[i]["readings"][label][0]
                    for i in paired
                ]
            )
            row["difference"], row["difference_low"], row["difference_high"] = _ci(gap, own)
    if np.all(np.isfinite(se)):
        row["se_over_sd"] = float(np.mean(se) / own)
        row["coverage"] = float(np.mean(np.abs(error) <= 1.959964 * se))
    return row


def _fits_row(name: str, cell: str, fits: list[dict[str, Any]], union: int) -> dict[str, Any]:
    """One cell's fit-level row: refusals by cause, passes, inner steps, codes, seconds."""
    reasons = [fit.get("reason") for fit in fits if "readings" not in fit]
    passes = [fit["passes"] for fit in fits if "readings" in fit and "passes" in fit]
    inner = [max(fit["inner"].values(), default=0) for fit in fits if fit.get("inner")]
    codes: dict[str, int] = {}
    for fit in fits:
        for tilt, tally in fit.get("codes", {}).items():
            for code, count in tally.items():
                codes[f"{tilt}:{code}"] = codes.get(f"{tilt}:{code}", 0) + count
    array = np.asarray(passes, dtype=float)
    return {
        "law": name,
        "cell": cell,
        "draws": len(fits) - len(reasons),
        "refused": len(reasons),
        "refused_cap": reasons.count("cap"),
        "refused_nonfinite": reasons.count("nonfinite"),
        "refused_crash": reasons.count("crash"),
        "refused_other": len(reasons)
        - reasons.count("cap")
        - reasons.count("nonfinite")
        - reasons.count("crash"),
        "refused_union": union,
        "passes_median": float(np.median(array)) if passes else np.nan,
        "passes_p90": float(np.quantile(array, 0.90)) if passes else np.nan,
        "passes_p99": float(np.quantile(array, 0.99)) if passes else np.nan,
        "passes_max": float(array.max()) if passes else np.nan,
        # Cap refusals, and converged fits that needed the whole cap.
        "passes_at_cap": reasons.count("cap") + sum(p >= CAP for p in passes),
        "inner_max": max(inner, default=0),
        "inner_at_cap": sum(count >= INNER_MAX_ITER for count in inner),
        "codes": ";".join(f"{k}={v}" for k, v in sorted(codes.items())),
        "seconds": float(np.mean([fit.get("seconds", np.nan) for fit in fits])),
    }


def _union(fits_by_cell: dict[str, list[dict[str, Any]]], cell: str) -> int:
    arms = [arm for arm in (cell, *children(cell)) if arm in fits_by_cell]
    return sum(
        any("readings" not in fits_by_cell[arm][r] for arm in arms)
        for r in range(len(fits_by_cell[cell]))
    )


def _records(
    records: dict[Key, dict[str, Any]], mode: str, name: str, tag: str, top: int
) -> list[dict[str, Any]]:
    mine = [records.get((mode, name, tag, r)) for r in range(top)]
    missing = sum(record is None for record in mine)
    if missing:
        raise SystemExit(f"{missing} {mode} draws of {name} {tag} are missing")
    return mine  # type: ignore[return-value]


def summarize(
    raws: list[Path], *, draws: int = PILOT_DRAWS, write: bool = True
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """The engine pilot's label, fit and calibration tables (module docstring)."""
    records = read_raw(raws)
    rows, fit_rows, calibration = [], [], []
    for name in LAWS:
        mine = _records(records, "pilot", name, "", draws)
        efficient = study.efficient_sds(name)
        cells = [*pilot_cells(name), *(c for c in CHILDREN if CHILDREN[c] in study.CELLS[name])]
        fits_by_cell = {
            cell: [record["fits"].get(cell, {"error": "missing"}) for record in mine]
            for cell in cells
        }
        truth_fits = fits_by_cell["truth"]
        for cell in cells:
            fits = fits_by_cell[cell]
            fit_rows.append(
                _fits_row(name, cell, fits, _union(fits_by_cell, CHILDREN.get(cell, cell)))
            )
            for label in labels():
                rows.append(_label_row(name, cell, label, fits, truth_fits, efficient))
        calibration += calibration_rows(name, truth_fits, BOOTSTRAP_TAGS["pilot"])
    tables = pd.DataFrame(rows), pd.DataFrame(fit_rows), pd.DataFrame(calibration)
    if write:
        for table, path in zip(tables, (PILOT_CSV, FITS_CSV, CALIBRATION_CSV), strict=True):
            table.to_csv(path, index=False, float_format="%.6g")
    return tables


def calibration_rows(name: str, fits: list[dict[str, Any]], tag: str) -> list[dict[str, Any]]:
    """The calibration rows of one law's truth-cell fits; ``tag`` seeds the bootstrap."""
    truths = study.truths(name)
    kept = [fit for fit in fits if "readings" in fit]
    rows = []
    for label in labels() if len(kept) > 1 else ():
        estimates = np.array([fit["readings"][label][0] for fit in kept])
        errors = np.array([fit["readings"][label][1] for fit in kept])
        row = calibration_row(name, label, estimates, errors, truths[label], tag)
        row["refused"] = len(fits) - len(kept)
        rows.append(row)
    return rows


def calibration_row(
    name: str, label: str, estimates: np.ndarray, errors: np.ndarray, truth: float, tag: str
) -> dict[str, Any]:
    """SE ratio, its bootstrap SD over :data:`BOOTSTRAP_REPLICATES`, ``c`` and coverage."""
    draws = len(estimates)
    ratio = float(np.mean(errors)) / float(np.std(estimates, ddof=1))
    seed = stream_seed(study.STUDY, rooted(tag), name, label)
    rng = np.random.default_rng(seed)
    boot = np.empty(BOOTSTRAP_REPLICATES)
    for b in range(BOOTSTRAP_REPLICATES):
        pick = rng.integers(0, draws, size=draws)
        spread = np.std(estimates[pick], ddof=1)
        boot[b] = np.mean(errors[pick]) / spread if spread > 0 else np.nan
    boot_sd = float(np.nanstd(boot, ddof=1))
    return {
        "law": name,
        "label": label,
        "draws": draws,
        "se_ratio": ratio,
        "se_ratio_bootstrap_sd": boot_sd,
        "c": draws * boot_sd**2,
        "coverage": float(np.mean(np.abs(estimates - truth) <= 1.959964 * errors)),
    }


def summarize_calibration(raws: list[Path], *, write: bool = True) -> pd.DataFrame:
    """The calibration pilot's table (:data:`CALIBRATION_EXTENDED_CSV`), by stage.

    Stage 1 reads every law's replicates below 4,000; stage 2 a law's replicates below 16,000
    when any of them is at or above 4,000.  A replicate with no line is neither a draw nor a
    refusal, so an incomplete run shows as a short ``draws + refused``.
    """
    records = [r for r in read_raw(raws).values() if r["mode"] == "calpilot"]
    rows = []
    for name in LAWS:
        mine = sorted((r for r in records if r["law"] == name), key=lambda r: r["replicate"])
        for stage, top in ((1, CALIBRATION_PILOT_DRAWS), (2, CALIBRATION_FOLLOWUP_DRAWS)):
            if stage == 2 and not any(r["replicate"] >= CALIBRATION_PILOT_DRAWS for r in mine):
                continue
            fits = [r["fits"]["truth"] for r in mine if r["replicate"] < top]
            rows += [
                {**row, "stage": stage}
                for row in calibration_rows(name, fits, BOOTSTRAP_TAGS[stage])
            ]
    table = pd.DataFrame(rows)
    if write:
        table.to_csv(CALIBRATION_EXTENDED_CSV, index=False, float_format="%.6g")
    return table


def summarize_gslow(
    raws: list[Path], *, draws: int = PILOT_DRAWS, write: bool = True
) -> pd.DataFrame:
    """The slow-g pilot's table (:data:`SLOW_G_CSV`), one row per size, cell and effect.

    Each row carries the bias and the gap to the truth cell in own SD, own SD over the
    efficient SD at its n, the SE ratio with its bootstrap SD, coverage, the fit-level columns
    and the predictive pass of the coverage verdict at R = 2,000
    (:func:`~tests.studies.mediation_incremental_sizing.slow_g_predictive_pass`).
    """
    records = read_raw(raws)
    name = study.SLOW_G_LAW
    truths = study.truths(name)
    rows = []
    for n in study.SLOW_G_SIZES:
        mine = _records(records, "gslow", name, f"n{n}", draws)
        efficient = study.efficient_sds(name, n)
        cells = ("truth", *study.slow_g_cells(n))
        fits_by_cell = {c: [r["fits"].get(c, {"error": "missing"}) for r in mine] for c in cells}
        for cell in cells:
            fits = fits_by_cell[cell]
            kept = [fit for fit in fits if "readings" in fit]
            fit_row = _fits_row(name, cell, fits, 0)
            for label in law.effect_names():
                row = {
                    **fit_row,
                    **_label_row(name, cell, label, fits, fits_by_cell["truth"], efficient),
                }
                row.update(n=n, rate=study.slow_g_rate(n, cell))
                if len(kept) > 1 and "se_over_sd" in row:
                    estimates = np.array([fit["readings"][label][0] for fit in kept])
                    errors = np.array([fit["readings"][label][1] for fit in kept])
                    tag = f"{BOOTSTRAP_TAGS['gslow']}-n{n}-{cell}"
                    calib = calibration_row(name, label, estimates, errors, truths[label], tag)
                    row["se_ratio_bootstrap_sd"] = calib["se_ratio_bootstrap_sd"]
                    row["predictive_pass"] = sizing.slow_g_predictive_pass(
                        row["mean"], len(kept), row["se_over_sd"], calib["se_ratio_bootstrap_sd"]
                    )
                rows.append(row)
    table = pd.DataFrame(rows)
    if write:
        table.to_csv(SLOW_G_CSV, index=False, float_format="%.6g")
    return table


def summarize_extended(raws: list[Path]) -> pd.DataFrame:
    """Each extended-pilot cell's effect rows: draws, refusals and own-SD mean."""
    records = [r for r in read_raw(raws).values() if r["mode"] == "extended"]
    rows = []
    for name, cell in sorted({(r["law"], r["cell"]) for r in records}):
        mine = sorted(
            (r for r in records if r["law"] == name and r["cell"] == cell),
            key=lambda r: r["replicate"],
        )
        fits = [r["fits"][cell] for r in mine]
        for label in law.effect_names():
            row = _label_row(name, cell, label, fits, None, study.efficient_sds(name))
            rows.append(
                {
                    "law": name,
                    "cell": cell,
                    "label": label,
                    "draws": row["draws"],
                    "refused": row["refused"],
                    "mean": row.get("mean", np.nan),
                }
            )
    return pd.DataFrame(rows)


def summarize_replay(raws: list[Path]) -> pd.DataFrame:
    """Each replayed ``cap`` refusal: its draw, fit, cap, and whether it then converged."""
    rows = []
    for record in read_raw(raws).values():
        if record["mode"] != "replay":
            continue
        ((fit_name, fit),) = record["fits"].items()
        rows.append(
            {
                "law": record["law"],
                "source": record["cell"],
                "replicate": record["replicate"],
                "fit": fit_name,
                "cap": record["cap"],
                "converged": "readings" in fit,
                "passes": fit.get("passes", np.nan),
                "reason": fit.get("reason", ""),
            }
        )
    return pd.DataFrame(rows)


# ----------------------------------------------------------------------- classification


def _rank(key: tuple[str, str, str]) -> tuple[int, int, int]:
    """Declaration order: law, then cell, then effect row (the fixed path's tie-break)."""
    name, cell, effect = key
    return (LAWS.index(name), study.CELLS[name].index(cell), law.effect_names().index(effect))


def _calibration_pilots(rows: pd.DataFrame) -> list[shared.CalibrationPilot]:
    return [
        shared.CalibrationPilot(
            row.law,
            row.label,
            float(row.se_ratio),
            float(row.se_ratio_bootstrap_sd),
            float(row.coverage),
            int(row.draws),
            float(row.c),
        )
        for row in rows.itertuples(index=False)
    ]


def _complete(rows: pd.DataFrame, name: str, draws: int) -> bool:
    """Whether ``rows`` hold every label of ``name`` at exactly ``draws`` draws and refusals."""
    mine = rows[rows["law"] == name]
    return set(mine["label"]) == set(labels()) and bool(
        ((mine["draws"] + mine["refused"]) == draws).all()
    )


def declared_controls(name: str) -> dict[str, tuple[str, ...]]:
    """Each control cell of ``name`` and the effects it must fail on, in the engine's names.

    The must-fail robustness cells, M12's untilted arm and the plug-in's necessity effects.
    """
    engine = dict(zip(study.EFFECT_LABELS, law.effect_names(), strict=True))
    out: dict[str, tuple[str, ...]] = {
        cell: (engine[effect],) for cell, effect in study.MUST_FAIL[name].items()
    }
    out.update({cell: (engine[effect],) for cell, effect in study.CONTROLS[name].items()})
    out[PLUG_IN] = tuple(engine[effect] for effect in study.NECESSITY[name])
    return out


def classify(
    table: pd.DataFrame | None = None,
    fits: pd.DataFrame | None = None,
    calibration_extended: pd.DataFrame | None = None,
    gslow: pd.DataFrame | None = None,
    *,
    extended: pd.DataFrame | None = None,
    replay: pd.DataFrame | None = None,
    cap_refused: list[tuple[Key, str]] | None = None,
    recovered: dict[str, int] | None = None,
    passes_needed: dict[str, int] | None = None,
) -> dict[str, Any]:
    """Every cell's kind, the consistent family's R and the calibration screen (plan 5.1, 5.4).

    ``table`` and ``fits`` are :func:`summarize`'s; ``calibration_extended`` the calibration
    pilot's (:func:`summarize_calibration`); ``gslow`` the slow-g pilot's; ``extended`` the
    extended pilots' (:func:`summarize_extended`), when the fixed path owes them; ``replay``
    the replays (:func:`summarize_replay`) of ``cap_refused``, the cap refusals of every pilot
    (``None`` when the raw directories were not read, which owes them).  ``recovered`` and
    ``passes_needed`` are :func:`recovered_draws`: per refusal key, the refused draws whose
    every refused arm converged on replay, and the passes the slowest needed.  Plan 2.3: a
    cap refusal that converges at a raised cap is not a refusal once the study declares
    ``Targeting(max_iter=...)`` at that cap, so the shares read the refusals left after replay,
    and ``declared_cap`` names the cap the study then needs.  ``over_limit`` covers every cell,
    truth cells, second estimators and every pilot included, while the consistent family's
    share reads the robustness cells' unions only (the others are bounded by ``over_limit``).
    """
    recovered = recovered or {}
    table = pd.read_csv(PILOT_CSV) if table is None else table
    fits = pd.read_csv(FITS_CSV) if fits is None else fits
    refused: dict[str, tuple[int, int]] = {}
    other: dict[str, tuple[int, int]] = {}
    for row in fits.itertuples(index=False):
        total = int(row.draws + row.refused)
        if row.cell in study.CELLS[row.law]:
            cell_key = f"{row.law}/{row.cell}"
            refused[cell_key] = (
                max(0, int(row.refused_union) - recovered.get(cell_key, 0)),
                total,
            )
        else:
            cell_key = f"{row.law}/{row.cell}"
            other[cell_key] = (max(0, int(row.refused) - recovered.get(cell_key, 0)), total)
    consistent, flags, demoted = [], [], []
    controls = {name: declared_controls(name) for name in LAWS}
    effects = table[table["label"].isin(law.effect_names())]
    for row in effects.itertuples(index=False):
        key = (row.law, row.cell, row.label)
        if row.cell in study.CONSISTENT[row.law]:
            pilot = shared.PilotRow(
                key,
                float(row.mean),
                int(row.draws),
                (float(row.difference_low), float(row.difference_high)),
            )
            consistent.append(pilot)
            if shared.flagged(pilot):
                flags.append(key)
        elif row.label in controls[row.law].get(row.cell, ()) and not sizing.must_fail_holds(
            row.cell,
            float(row.limit),
            float(row.own_over_efficient),
            float(row.mean),
            int(row.draws),
        ):
            demoted.append(key)
    share = shared.share_of(refused)
    means, later = None, None
    short: list[str] = []
    if extended is not None:
        means = {(r.law, r.cell, r.label): float(r.mean) for r in extended.itertuples(index=False)}
        extended_refused = {
            f"extended {r.law}/{r.cell}": (
                max(0, int(r.refused) - recovered.get(f"extended {r.law}/{r.cell}", 0)),
                int(r.draws + r.refused),
            )
            for r in extended.itertuples(index=False)
        }
        short = sorted(
            {
                f"extended {r.law}/{r.cell}"
                for r in extended.itertuples(index=False)
                if r.draws + r.refused != EXTENDED_DRAWS
            }
        )
        later = shared.share_of({**refused, **extended_refused})
        other.update(extended_refused)
    family = shared.size_family(
        consistent,
        sum(len(study.CONSISTENT[name]) for name in LAWS),
        share,
        sizing.R_MAX,
        extended_means=means,
        extended_share=later,
        rank=_rank,
    )
    calibration_part = _calibration_outcome(calibration_extended, other)
    slow_g = _slow_g_outcome(gslow, other)
    replays = _replay_outcome(cap_refused, replay)
    for other_key in list(other):
        if other_key.startswith(("slow-g", "calibration pilot")):
            failed, total = other[other_key]
            other[other_key] = (max(0, failed - recovered.get(other_key, 0)), total)
    every = {**refused, **other}
    # 5.1 never promotes a reading; 5.4 asks the declaration to record a g reading cell whose
    # pilot bound reaches 0.377 on some effect.
    g_bound = sorted(
        (row.law, row.cell, row.label)
        for row in effects.itertuples(index=False)
        if row.cell in study.READING[row.law]
        and sizing.is_g_cell(row.cell)
        and abs(row.mean) - shared.Z95 / np.sqrt(row.draws) >= shared.MUST_FAIL_BOUND
    )
    tables = [fits] + ([gslow] if gslow is not None and not gslow.empty else [])
    nonfinite = sorted(
        {
            (row.law, row.cell, "nonfinite")
            for frame in tables
            for row in frame.itertuples(index=False)
            if getattr(row, "refused_nonfinite", 0)
        }
    )
    crashed = sorted(
        {
            f"{row.law}/{row.cell}"
            for frame in tables
            for row in frame.itertuples(index=False)
            if getattr(row, "refused_crash", 0)
        }
    )
    # A raised cap is declared only where the recovery is what brings a key within 0.005.
    needed_passes = [
        passes
        for key, passes in (passes_needed or {}).items()
        if key in every
        and recovered.get(key)
        and (every[key][0] + recovered[key]) / every[key][1] > shared.SHARE_LIMIT
    ]
    return {
        "share": share,
        "extended_share": later,
        "over_limit": sorted(k for k, (f, t) in every.items() if t and f / t > shared.SHARE_LIMIT),
        "flagged": flags,
        "demoted": demoted,
        "family": family,
        **calibration_part,
        **slow_g,
        **replays,
        "nonfinite": nonfinite,
        "crashed": crashed,
        "g_readings_above_bound": g_bound,
        "extended_incomplete": short,
        "declared_cap": max(needed_passes) if needed_passes else CAP,
    }


def _calibration_outcome(
    extended: pd.DataFrame | None, refusals: dict[str, tuple[int, int]]
) -> dict[str, Any]:
    """The calibration screen's part of :func:`classify` (plan 5.1, with 5.4's 22 rows).

    Stage 1 is the 4,000-draw pilot of each law; a row beyond the family-wise bound
    (z = 3.506) is a confirmed departure, and a law with a row between 2.576 and 3.506 SD owes
    stage 2, which re-reads all its rows on 16,000 pooled draws.  A confirmed departure
    refuses only when its confirming stage places it wholly in the run's defect-suspect region
    at the run's R.  R is :func:`~tests.studies.mediation_incremental_sizing
    .calibration_replicates` of the final rows' ``c`` and coverages.
    """
    owed: list[str] = []
    followup: list[str] = []
    confirmed: list[str] = []
    refused: list[str] = []
    replicates = None
    if extended is None:
        owed.append("the calibration pilot of every law")
    else:
        for row in extended.drop_duplicates(["law", "stage"]).itertuples(index=False):
            refusals[f"calibration pilot {row.law}/truth stage {row.stage}"] = (
                int(row.refused),
                int(row.draws + row.refused),
            )
        first = extended[extended["stage"] == 1]
        short = [n for n in LAWS if not _complete(first, n, CALIBRATION_PILOT_DRAWS)]
        owed += [f"{name}: the calibration pilot is incomplete" for name in short]
        if not short:
            second = extended[extended["stage"] == 2]

            def stage_two(laws: list[str]) -> list[shared.CalibrationPilot]:
                for name in laws:
                    if not _complete(second, name, CALIBRATION_FOLLOWUP_DRAWS):
                        owed.append(f"{name}: the 12,000-draw follow-up is owed")
                return _calibration_pilots(second[second["law"].isin(laws)])

            stage_one = _calibration_pilots(first)
            decision = shared.calibration_decision(
                stage_one, stage_two, sizing.CALIBRATION_ROWS, sizing.CALIBRATION_R
            )
            followup = decision.followup
            final = pd.concat(
                [first[~first["law"].isin(followup)], second[second["law"].isin(followup)]]
            )
            replicates = sizing.calibration_replicates(
                final["c"].to_numpy(), final["coverage"].to_numpy()
            )
            if replicates is not None and replicates != sizing.CALIBRATION_R:
                # A raised R narrows the run's interval, and with it the defect-suspect region.
                decision = shared.calibration_decision(
                    stage_one,
                    lambda laws: _calibration_pilots(second[second["law"].isin(laws)]),
                    sizing.CALIBRATION_ROWS,
                    replicates,
                )
            confirmed, refused = decision.confirmed, decision.refused
    records: dict[str, Any] = {}
    if replicates is not None:
        coverages = final["coverage"].to_numpy()
        records = {
            # 5.4: the run's defect-suspect region at its R (at c = 0.572), and the coverage
            # leg's family pass at the rows' screened coverages: the designed chance that no
            # row reads a coverage defect suspect.
            "region": shared.refusal_bounds(shared.C_PLAN, replicates),
            "coverage_family_pass": float(
                np.prod(
                    [sizing.coverage_row_pass(round(float(p), 6), replicates) for p in coverages]
                )
            ),
        }
    return {
        "calibration_replicates": replicates,
        "calibration_records": records,
        "calibration_flags": [_calibration_key(name) for name in confirmed],
        "calibration_refused": [_calibration_key(name) for name in refused],
        "calibration_owed": owed,
        "calibration_followup": followup,
    }


def _calibration_key(name: str) -> tuple[str, str, str]:
    """A calibration row's flag key, ``(law, "truth", label)``."""
    law_name = next(n for n in sorted(LAWS, key=len, reverse=True) if name.startswith(f"{n}_"))
    return (law_name, "truth", name.removeprefix(f"{law_name}_"))


def _slow_g_outcome(
    gslow: pd.DataFrame | None, refusals: dict[str, tuple[int, int]]
) -> dict[str, Any]:
    """Whether the contract's slow-g sentence may be claimed (plan 5.4), and what is owed."""
    if gslow is None or gslow.empty:
        return {"slow_g_owed": ["the slow-g pilot"], "slow_g_claim": False, "slow_g_passes": {}}
    owed = []
    for row in gslow.drop_duplicates(["n", "cell"]).itertuples(index=False):
        refusals[f"slow-g {row.cell} n {row.n}"] = (int(row.refused), int(row.draws + row.refused))
        if row.draws + row.refused != PILOT_DRAWS:
            owed.append(f"slow-g {row.cell} n {row.n} is incomplete")
    gated = gslow[np.isclose(gslow["rate"], study.SLOW_G_GATED_RATE)]
    passes = {
        (int(row.n), row.cell, row.label): float(row.predictive_pass)
        for row in gated.itertuples(index=False)
    }
    claim = not owed and bool(passes) and min(passes.values()) >= sizing.SLOW_G_PASS
    return {"slow_g_owed": owed, "slow_g_claim": claim, "slow_g_passes": passes}


def _replay_outcome(
    cap_refused: list[tuple[Key, str]] | None, replay: pd.DataFrame | None
) -> dict[str, Any]:
    """Each cap refusal's replay: owed when missing, and those still unconverged."""
    if cap_refused is None:
        return {
            "replay_owed": ["the cap refusals: pass every pilot's raw directory with --pilots"],
            "replay_unsolved": [],
        }
    done = set()
    unsolved = []
    if replay is not None and not replay.empty:
        for row in replay.itertuples(index=False):
            source = str(row.source).rsplit("|", 1)[0]
            done.add((row.law, source, int(row.replicate)))
            if not row.converged:
                unsolved.append(f"{row.law}/{row.source}/{row.replicate}")
    owed = [
        f"{name}/{mode}|{tag}|{fit_name}/{replicate}"
        for (mode, name, tag, replicate), fit_name in cap_refused
        if (name, f"{mode}|{tag}|{fit_name}", replicate) not in done
    ]
    return {"replay_owed": owed, "replay_unsolved": sorted(unsolved)}


def recovered_draws(
    records: dict[Key, dict[str, Any]], replay: pd.DataFrame | None
) -> tuple[dict[str, int], dict[str, int]]:
    """Per refusal key of :func:`classify`, the refused draws a replay recovered, and the
    passes the slowest of them needed.

    A draw is recovered when every arm it refused (a robustness cell and its second
    estimators, read as one key) was a cap refusal that converged on replay.
    """
    converged: dict[tuple[str, str, int], int] = {}
    if replay is not None and not replay.empty:
        for row in replay.itertuples(index=False):
            if row.converged:
                source = str(row.source).rsplit("|", 1)[0]
                converged[(row.law, source, int(row.replicate))] = int(row.passes)
    recovered: dict[str, int] = {}
    needed: dict[str, int] = {}
    for (mode, name, tag, replicate), record in records.items():
        if mode == "replay":
            continue
        fits = record["fits"]
        groups: dict[str, list[str]] = {}
        for cell in fits:
            if mode == "pilot":
                groups[f"{name}/{cell}"] = (
                    [cell, *children(cell)] if cell in study.CELLS[name] else [cell]
                )
            elif mode == "gslow":
                groups[f"slow-g {cell} n {tag.removeprefix('n')}"] = [cell]
            elif mode == "extended":
                groups[f"extended {name}/{tag}"] = [tag, *children(tag)]
            else:
                for stage, top in ((1, CALIBRATION_PILOT_DRAWS), (2, CALIBRATION_FOLLOWUP_DRAWS)):
                    if replicate < top:
                        groups[f"calibration pilot {name}/truth stage {stage}"] = [cell]
        for key, arms in groups.items():
            failed = [arm for arm in arms if arm in fits and "readings" not in fits[arm]]
            hits = [converged.get((name, f"{mode}|{tag}|{arm}", replicate)) for arm in failed]
            if failed and all(hit is not None for hit in hits):
                recovered[key] = recovered.get(key, 0) + 1
                needed[key] = max(needed.get(key, 0), *(int(h) for h in hits))  # type: ignore[arg-type]
    return recovered, needed


def classify_committed() -> dict[str, Any]:
    """:func:`classify` from the committed tables alone, as the design test reads it.

    The extended pilots' rows come from :data:`EXTENDED_CSV` and the cap refusals with their
    replays from :data:`REPLAY_CSV`, both written by ``classify`` from the raw directories.
    No replay recovers a draw here: the shares read every cap refusal as a refusal, which is
    conservative, and ``declared_cap`` stays the engine's when the shares fit without recovery.
    """
    replays = pd.read_csv(REPLAY_CSV)
    cap_refused: list[tuple[Key, str]] = []
    for row in replays.itertuples(index=False):
        mode, tag, fit = str(row.source).split("|")
        cap_refused.append(((mode, row.law, "" if tag == "nan" else tag, int(row.replicate)), fit))
    ran = replays.dropna(subset=["cap"]).assign(
        source=lambda t: t["source"] + "|" + t["cap"].astype(int).astype(str)
    )
    return classify(
        calibration_extended=pd.read_csv(CALIBRATION_EXTENDED_CSV),
        gslow=pd.read_csv(SLOW_G_CSV),
        extended=pd.read_csv(EXTENDED_CSV),
        replay=ran,
        cap_refused=cap_refused,
    )


def ready(outcome: dict[str, Any]) -> None:
    """Refuse the declaration while the pilots show something to do first (plan 5.1, 5.4).

    Each of these stops the declaration commit, and none moves a rule of 5.1:

    - no calibration R, or the calibration pilot or a follow-up it calls for owed;
    - a confirmed calibration departure that refuses;
    - a cell, truth cells, second estimators and every pilot included, whose refused share
      exceeds 0.005;
    - an extended robustness pilot owed, or the slow-g pilot incomplete;
    - a cap refusal not yet replayed at a raised cap (plan 2.3), or an incomplete extended pilot;
    - a fit that crashed (a pilot or engine bug, fixed before the pilots re-run);
    - a flagged consistent row, a row read because its ``b_u`` reached 0.25 or by the fixed
      path, a confirmed calibration departure, a demoted control or a cell with a
      ``nonfinite`` refusal, with no diagnosis in ``DIAGNOSED``;
    - a ``DIAGNOSED`` entry that is empty or that nothing needs.
    """
    problems = []
    if outcome["calibration_replicates"] is None:
        problems.append("no calibration R")
    if outcome["calibration_owed"]:
        problems.append(f"calibration pilots owed: {outcome['calibration_owed']}")
    if outcome["calibration_refused"]:
        problems.append(
            f"confirmed calibration departures in the defect-suspect region "
            f"{outcome['calibration_refused']}: fix and re-run the pilots"
        )
    if outcome["over_limit"]:
        problems.append(f"cells above the refusal limit 0.005: {outcome['over_limit']}")
    if outcome["family"].extended:
        problems.append(f"extended pilots owed: {outcome['family'].extended}")
    if outcome["slow_g_owed"]:
        problems.append(f"slow-g pilot owed: {outcome['slow_g_owed']}")
    if outcome["replay_owed"]:
        problems.append(f"cap refusals not replayed: {outcome['replay_owed']}")
    if outcome["extended_incomplete"]:
        problems.append(f"extended pilots incomplete: {outcome['extended_incomplete']}")
    if outcome["crashed"]:
        problems.append(f"fits that crashed (a bug to fix first): {outcome['crashed']}")
    needed = [
        *outcome["flagged"],
        *outcome["family"].read_by_bound,
        *outcome["family"].read_by_path,
        *outcome["calibration_flags"],
        *outcome["demoted"],
        *outcome["nonfinite"],
    ]
    silent = [key for key in needed if key not in study.DIAGNOSED]
    if silent:
        problems.append(f"rows with no recorded diagnosis: {silent}")
    empty = [key for key, note in study.DIAGNOSED.items() if not str(note).strip()]
    stale = [key for key in study.DIAGNOSED if key not in needed]
    if empty or stale:
        problems.append(f"empty or stale DIAGNOSED entries: {sorted({*empty, *stale})}")
    if problems:
        raise RuntimeError("the declaration is refused: " + "; ".join(problems))


# ----------------------------------------------------------------------- the command line


def main(argv: list[str] | None = None) -> None:
    """The command line of the module docstring."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="mode", required=True)
    for mode in ("run", "gslow", "calibration", "calibration-followup", "extended", "replay"):
        go = sub.add_parser(mode)
        go.add_argument("--raw", type=Path, nargs="+", required=True)
        go.add_argument("--jobs", type=int, default=os.cpu_count() or 1)
        go.add_argument("--shard", type=int, default=0)
        go.add_argument("--shards", type=int, default=1)
        go.add_argument("--laws", default="")
        go.add_argument("--cells", default="")
        go.add_argument("--cap", type=int, default=0)
        go.add_argument("--out", type=Path, default=None)
    for mode in ("summarize", "summarize-calibration"):
        sub.add_parser(mode).add_argument("--raw", type=Path, nargs="+", required=True)
    read = sub.add_parser("classify")
    read.add_argument("--raw", type=Path, nargs="*", default=[])
    read.add_argument("--pilots", type=Path, nargs="*", default=[])
    read.add_argument("--replay", type=Path, nargs="*", default=[])
    args = parser.parse_args(argv)
    shard = f"{getattr(args, 'shard', 0)}of{getattr(args, 'shards', 1)}"
    if args.mode in ("run", "gslow"):
        todo = tasks("pilot" if args.mode == "run" else "gslow", args.shard, args.shards)
        run(args.raw[0], args.jobs, todo, one, f"{args.mode}-shard{shard}")
    elif args.mode in ("calibration", "calibration-followup"):
        followup = args.mode == "calibration-followup"
        laws = tuple(n for n in args.laws.split(",") if n) or LAWS
        if not set(laws) <= set(LAWS) or (followup and not args.laws):
            raise SystemExit(f"--laws takes a comma list of {LAWS}")
        todo = tasks("calpilot", args.shard, args.shards, laws=laws, followup=followup)
        run(args.raw[0], args.jobs, todo, one, f"{args.mode}-shard{shard}")
    elif args.mode == "extended":
        cells = [tuple(item.split(":", 1)) for item in args.cells.split(",") if item]
        if not cells or any(c not in study.CELLS.get(n, ()) for n, c in cells):
            raise SystemExit("--cells takes a comma list of <law>:<cell>")
        todo = tasks("extended", args.shard, args.shards, cells=cells)
        run(args.raw[0], args.jobs, todo, one, f"extended-shard{shard}")
    elif args.mode == "replay":
        if args.cap <= 0 or args.out is None:
            raise SystemExit("replay takes --cap N and --out <dir>")
        every = [(key, name, args.cap) for key, name in cap_refusals(read_raw(args.raw))]
        replays = [task for index, task in enumerate(every) if index % args.shards == args.shard]
        run(args.out, args.jobs, replays, one_replay, f"replay-cap{args.cap}-shard{shard}")
    elif args.mode == "summarize":
        records = read_raw(args.raw)
        if any(key[0] == "pilot" for key in records):
            summarize(args.raw)
        if any(key[0] == "gslow" for key in records):
            summarize_gslow(args.raw)
    elif args.mode == "summarize-calibration":
        print(summarize_calibration(args.raw).to_string(index=False))
    else:
        records = read_raw([*args.pilots, *args.raw])
        replay = summarize_replay(args.replay) if args.replay else None
        if args.raw:
            summarize_extended(args.raw).to_csv(EXTENDED_CSV, index=False, float_format="%.6g")
        if args.pilots:
            # Every cap refusal, with its replay where one ran: the committed record that
            # classify_committed reads in place of the raw directories.
            table = pd.DataFrame(
                [
                    {"law": name, "source": f"{mode}|{tag}|{fit}", "replicate": replicate}
                    for (mode, name, tag, replicate), fit in cap_refusals(records)
                ],
                columns=["law", "source", "replicate"],
            )
            done = (
                replay.assign(source=replay["source"].str.rsplit("|", n=1).str[0])
                if replay is not None and not replay.empty
                else pd.DataFrame(columns=["law", "source", "replicate", "cap", "converged"])
            )
            table.merge(done, on=["law", "source", "replicate"], how="left").to_csv(
                REPLAY_CSV, index=False
            )
        recovered, needed = recovered_draws(records, replay)
        outcome = classify(
            calibration_extended=pd.read_csv(CALIBRATION_EXTENDED_CSV)
            if CALIBRATION_EXTENDED_CSV.exists()
            else None,
            gslow=pd.read_csv(SLOW_G_CSV) if SLOW_G_CSV.exists() else None,
            extended=summarize_extended(args.raw) if args.raw else None,
            replay=replay,
            cap_refused=cap_refusals(records) if args.pilots else None,
            recovered=recovered,
            passes_needed=needed,
        )
        print(outcome)
        ready(outcome)


if __name__ == "__main__":
    main()
