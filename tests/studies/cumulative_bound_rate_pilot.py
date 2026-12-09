r"""The pilot of ``cumulative-bound-rate`` (X164-F5 plan section 4), run before the declared run.

Three stages, each on :data:`~tests.studies.cumulative_bound_rate.PILOT_STREAM`, so no pilot draw
is a draw of the declared run.  A stage is a list of parts (:data:`STAGES`): a fit group, a
replicate range and the estimators each key of it fits, with every arm of the group on each draw.

* ``pilot``: :data:`PILOT_REPLICATES` keys of C1 (``law5`` at 32,000), LTMLE in sample.  It reads
  the two stop rules, the multiplier rule (``auto`` against ``ref``), the paired bias of ``auto``
  against ``ref``, the absolute bias, and ``auto``'s shown share against
  :data:`~tests.studies.cumulative_bound_rate.C1_SHOWN_BAND`.
* ``pilot_c4``: :data:`C4_REPLICATES` keys of C4 (``law5`` at 8,000), LTMLE in sample.  It reads
  the multiplier rule of C4's gated comparator (``auto`` against ``old``) and publishes
  ``c4_shown``, the paired shown-fit reading of ``auto`` against
  :data:`~tests.studies.cumulative_bound_rate.SHOWN_COMPARATOR`, which stops nothing.
* ``pilot_c7``: :data:`C7_REPLICATES` keys of C7 (``law5_nv`` at 32,000) in sample, the first
  :data:`FEASIBILITY_REPLICATES` with LTMLE and SDR and the rest with LTMLE, then
  :data:`FEASIBILITY_REPLICATES` keys each of C7 5-fold, C6 in sample and C6 5-fold with both
  estimators: the feasibility of every estimator and fold setting the floor reads, since one lost
  fit turns a gated cell red.  It reads ``auto``'s LTMLE withheld share at C7 against
  :data:`C7_WITHHELD_BAND`, and the plug-in readings of every arm.

**Stop rules** (each estimand; ``proceed`` is false if any fires):

1. ``pilot``: the paired ``auto`` minus ``ref`` SE-ratio difference has a one-sided 95% upper
   bound, :math:`\Delta + 1.645\,\mathrm{MCSE}_\mathrm{pair}`, below :data:`STOP_DIFFERENCE`;
2. ``pilot``: the ``ref`` arm's own SE ratio has a one-sided 95% upper bound,
   :math:`q + 1.645\,\mathrm{MCSE}`, below :data:`STOP_REFERENCE`: the law under-covers even
   without truncation;
3. withdrawn.  It stopped ``pilot_c4`` when ``auto``'s shown-fit coverage fell below
   :data:`~tests.studies.cumulative_bound_rate.SHOWN_COMPARATOR`'s on the same draws; the
   declared run's paired shown-fit comparison is now a reading, so the pilot publishes it
   (``c4_shown``) and it cannot stop a stage;
4. ``pilot_c7``: ``auto``'s LTMLE withheld share at C7 is below the band
   :data:`C7_WITHHELD_BAND` on either estimand: the floor would rest on the interval branch,
   and the study is rewritten.  Inside the band it warns, above it it is clear;
5. every stage: a key failed (``failed_keys`` above zero): a lost fit turns a gated cell red.

**Multiplier rule** (:data:`MULTIPLIER_STAGES`: ``pilot`` for C1 and C2, ``pilot_c4`` for C4): a
relative metric whose :math:`\mathrm{MCSE}_\mathrm{pair}`, the larger over the two estimands,
scaled to the declared run's replicates (:math:`\times\sqrt{R_\mathrm{pilot} / R_\mathrm{main}}`),
exceeds half its ``eta`` (:data:`~tests.studies.cumulative_bound_rate.ETA`) takes the multiplier 3
instead of 2.  The declared run reads each cell's
:data:`~tests.studies.cumulative_bound_rate.RELATIVE_MULTIPLIER`; when the rule's multipliers
differ from those of a cell the stage governs, ``proceed`` is false and the row commits the rule's
values before the declared run starts.  The runner changes nothing.

``python -m tests.studies.cumulative_bound_rate_pilot --stage pilot --output DIR [--jobs J]``
fits a stage into ``DIR``, checkpointing every key under ``DIR/checkpoints`` and resuming from
it when run again into the same ``DIR``.  It writes ``<stage>-rows.csv.gz``,
``<stage>-readings.csv`` and ``<stage>-run.json`` (the stops, the multipliers, the head and
whether the tree was clean, the library ``versions``, ``rows``, ``fitted_head`` and
``proceed``).

When ``DIR`` already holds ``<stage>-rows.csv.gz`` (outside a smoke), the stage reads those rows
instead of fitting, so a revised decision rule rereads the pilot without refitting it.  It first
refits the first :data:`VERIFY_KEYS` keys without the checkpoint and compares their rows with the
saved ones (:func:`rows_agree`): on agreement ``rows`` is ``reread`` and ``fitted_head`` the
commit that fitted them; otherwise it refits the whole stage into ``DIR/refit-<head>`` with a
fresh checkpoint and reads those rows (``rows`` is ``refitted``).  A fresh fit records ``rows``
``fitted`` and its own head.  ``--smoke R`` fits at most ``R`` keys of each part
on the smoke stream at the smoke size instead, for a check of the machinery; its readings decide
nothing.
"""

from __future__ import annotations

import argparse
import json
import math
import subprocess
import sys
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Final

import numpy as np
import pandas as pd

from tests.parallel import STUDY_JOBS
from tests.studies import cumulative_bound_rate as study
from tests.studies import cumulative_bound_rate_properties as properties
from tests.studies.evidence.replication import fit_properties, recording

PILOT_REPLICATES: Final[int] = 400
C4_REPLICATES: Final[int] = 400
C7_REPLICATES: Final[int] = 200
FEASIBILITY_REPLICATES: Final[int] = 50
LTMLE: Final[tuple[str, ...]] = ("ltmle",)
BOTH: Final[tuple[str, ...]] = study.ESTIMATORS


@dataclass(frozen=True)
class Part:
    """Keys ``start`` to ``stop - 1`` of a fit group, each fitting ``estimators``."""

    group: str
    start: int
    stop: int
    estimators: tuple[str, ...]


STAGES: Final[Mapping[str, tuple[Part, ...]]] = {
    "pilot": (Part("c1_is", 0, PILOT_REPLICATES, LTMLE),),
    "pilot_c4": (Part("c4_is", 0, C4_REPLICATES, LTMLE),),
    "pilot_c7": (
        Part("c7_is", 0, FEASIBILITY_REPLICATES, BOTH),
        Part("c7_is", FEASIBILITY_REPLICATES, C7_REPLICATES, LTMLE),
        Part("c7_cf", 0, FEASIBILITY_REPLICATES, BOTH),
        Part("c6_is", 0, FEASIBILITY_REPLICATES, BOTH),
        Part("c6_cf", 0, FEASIBILITY_REPLICATES, BOTH),
    ),
}
#: The group and comparator whose multipliers each stage reads, and the cells it governs: C2
#: (``law5`` against ``ref`` at four times C1's size) takes C1's.
MULTIPLIER_STAGES: Final[Mapping[str, tuple[str, str, tuple[str, ...]]]] = {
    "pilot": ("c1_is", "ref", ("c1", "c2")),
    "pilot_c4": ("c4_is", "old", ("c4",)),
}
STOP_Z: Final[float] = 1.645
STOP_DIFFERENCE: Final[float] = -0.03
STOP_REFERENCE: Final[float] = 0.97
#: ``auto``'s LTMLE withheld share at C7: below the band the study stops, inside it warns.
C7_WITHHELD_BAND: Final[tuple[float, float]] = (0.85, 0.95)
#: The multiplier a metric takes when its scaled MCSE_pair exceeds ``eta / 2``.
WIDE_MULTIPLIER: Final[float] = 3.0
BASE_MULTIPLIER: Final[float] = 2.0
#: The keys a reread refits to check the saved rows, and the tolerance of the check.  The wall
#: clock is not compared.
VERIFY_KEYS: Final[int] = 2
VERIFY_RTOL: Final[float] = 1e-9
UNVERIFIED: Final[frozenset[str]] = frozenset({"record_seconds"})

#: ``(group, index, requested, stream, estimators)``.
Key = tuple[str, int, int, str, tuple[str, ...]]


def _check(stage: str) -> None:
    if stage not in STAGES:
        raise ValueError(f"no pilot stage {stage!r}; expected one of {sorted(STAGES)}")


def _key_cells(group: str, estimators: Sequence[str]) -> tuple[str, ...]:
    g = study.GROUPS[group]
    return tuple(
        study.cell_name(group, estimator, tag, arm)
        for estimator in estimators
        for tag in study.ESTIMANDS
        for arm in g.spec.arms
    )


def cells(stage: str) -> tuple[str, ...]:
    """Every cell a key of ``stage`` writes, in the order of its parts."""
    _check(stage)
    out: list[str] = []
    for part in STAGES[stage]:
        out += [cell for cell in _key_cells(part.group, part.estimators) if cell not in out]
    return tuple(out)


def keys(stage: str, smoke: int | None = None) -> list[Key]:
    """The keys of ``stage``: the pilot stream's, or at most ``smoke`` keys of each part on the
    smoke stream."""
    _check(stage)
    out: list[Key] = []
    for part in STAGES[stage]:
        start, stop, stream = part.start, part.stop, study.PILOT_STREAM
        if smoke is not None:
            stop, stream = min(stop, start + smoke), study.SMOKE_STREAM
        requested = stop - start
        out += [(part.group, i, requested, stream, part.estimators) for i in range(start, stop)]
    return out


def _draw(key: Key) -> pd.DataFrame:
    group, index, _requested, stream, _ = key
    return study.draw(study.GROUPS[group].cell, index, stream)


def _fit_key(key: Key, frame: pd.DataFrame) -> list[dict[str, Any]]:
    group, index, requested, stream, estimators = key
    records = study.key_rows(study.GROUPS[group], index, stream, frame, estimators=estimators)
    return [properties.row(record, requested) for record in records]


def _cells_of(key: Key) -> list[str]:
    return [f"{study.FAMILY}/{cell}" for cell in _key_cells(key[0], key[4])]


def fit(
    stage: str,
    output: Path,
    *,
    n_jobs: int,
    smoke: int | None = None,
    chosen: Sequence[Key] | None = None,
    checkpoint: Path | bool | None = True,
) -> pd.DataFrame:
    """Fit ``stage`` (or its keys ``chosen``) into ``output``.

    ``checkpoint`` true resumes from ``output/checkpoints``; a path resumes from that path, and
    ``None`` fits every key afresh.
    """
    chosen = keys(stage, smoke) if chosen is None else chosen
    where = output / "checkpoints" if checkpoint is True else checkpoint or None
    with recording(study.STUDY.implementation, witness=properties.PROPERTY_WITNESS) as recorded:
        outcomes = fit_properties(
            chosen,
            _fit_key,
            draw=_draw,
            cells_of=_cells_of,
            cell_of=lambda key: _cells_of(key)[0],
            replicate_of=lambda key: int(key[1]),
            n_jobs=n_jobs,
            label=f"pilot/{stage}",
            checkpoint=where,
        )
    failures = recorded.failures
    if failures is not None and len(failures):
        failures.to_csv(output / f"{stage}-failures.csv", index=False)
    return pd.DataFrame([row for records in outcomes for row in records])


def _arm(
    rows: pd.DataFrame, group: str, tag: str, arm: str, estimator: str = "ltmle"
) -> pd.DataFrame:
    chosen = rows.loc[rows["cell"] == study.cell_name(group, estimator, tag, arm)]
    return chosen.sort_values("replicate", ignore_index=True)


def _shown_coverage(frame: pd.DataFrame) -> tuple[float, int]:
    shown = frame.loc[frame["record_shown"].astype(int) == 1]
    return (float(shown["covered"].mean()) if len(shown) else math.nan), len(shown)


def _table(stage: str, rows: pd.DataFrame) -> pd.DataFrame:
    out: list[dict[str, Any]] = []
    for group in dict.fromkeys(part.group for part in STAGES[stage]):
        for estimator in study.ESTIMATORS:
            for tag in study.ESTIMANDS:
                for arm in study.GROUPS[group].spec.arms:
                    frame = _arm(rows, group, tag, arm, estimator)
                    if len(frame) < 2:
                        continue
                    found = study.metrics(frame)
                    shown_cov, shown = _shown_coverage(frame)
                    out.append(
                        {
                            "group": group,
                            "estimator": estimator,
                            "estimand": tag,
                            "arm": arm,
                            "fits": len(frame),
                            **{name: metric.value for name, metric in found.items()},
                            **{f"{name}_mcse": metric.mcse for name, metric in found.items()},
                            "shown_share": shown / len(frame),
                            "shown_coverage": shown_cov,
                            "max_weight": float(frame["record_max_weight"].max()),
                            "min_g_hat_cum": float(frame["record_min_g"].min()),
                            "seconds_per_fit": float(frame["record_seconds"].mean()),
                        }
                    )
    return pd.DataFrame(out)


def readings(stage: str, rows: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, Any]]:
    """The stage's per-arm readings and its decision.

    Returns
    -------
    tuple
        One reading per group, estimator, estimand and arm (coverage, SE ratio, standardized
        bias, each with its MCSE; shown share and shown-fit coverage, largest weight, seconds per
        fit), and the decision: ``stops`` (each rule's reading and whether it fired), at
        ``pilot`` and ``pilot_c4`` the scaled MCSE_pair and the ``multipliers``, the stage's
        readings (``bias_vs_ref`` and ``c1_shown`` at ``pilot``, ``c4_shown`` at ``pilot_c4``,
        ``c7_withheld`` at ``pilot_c7``), and ``proceed``, true when no rule fired and the multipliers equal the
        declared ones.  :func:`run` also sets ``proceed`` false when a key failed.
    """
    _check(stage)
    table = _table(stage, rows)
    stops: list[dict[str, Any]] = []
    decision: dict[str, Any] = {"stage": stage}
    if stage == "pilot":
        stops += _pilot_stops(rows)
        decision |= _pilot_readings(rows)
    elif stage == "pilot_c4":
        decision["c4_shown"] = c4_shown(rows)
    else:
        stop, read = _c7_band(rows)
        stops += stop
        decision["c7_withheld"] = read
    matches = True
    if stage in MULTIPLIER_STAGES:
        group, comparator, governed = MULTIPLIER_STAGES[stage]
        mcse_pair = scaled_mcse_pair(rows, group, comparator)
        multipliers = multiplier_rule(mcse_pair)
        declared = {
            cell: {name: study.multiplier(cell, name) for name in study.ETA} for cell in governed
        }
        matches = all(found == multipliers for found in declared.values())
        decision |= {
            "comparator": comparator,
            "mcse_pair_scaled": mcse_pair,
            "multipliers": multipliers,
            "declared_multipliers": declared,
            "multipliers_match": matches,
        }
    stopped = any(stop["fired"] for stop in stops)
    decision |= {"stops": stops, "stopped": stopped, "proceed": bool(not stopped and matches)}
    return table, decision


def scaled_mcse_pair(rows: pd.DataFrame, group: str, comparator: str) -> dict[str, float]:
    """Each metric's ``auto``-against-``comparator`` LTMLE MCSE_pair, the larger over the two
    estimands, scaled to the declared run's replicates of ``group``."""
    out = dict.fromkeys(study.ETA, math.nan)
    main = study.GROUPS[group].replicates
    for tag in study.ESTIMANDS:
        auto, other = study.paired(
            _arm(rows, group, tag, "auto"), _arm(rows, group, tag, comparator)
        )
        if len(auto) < 2:
            continue
        mine, theirs = study.metrics(auto), study.metrics(other)
        for name in study.ETA:
            _, mcse = study.relative(name, mine[name], theirs[name])
            scaled = mcse * math.sqrt(len(auto) / main)
            out[name] = scaled if not math.isfinite(out[name]) else max(out[name], scaled)
    return out


def _pilot_stops(rows: pd.DataFrame) -> list[dict[str, Any]]:
    stops = []
    for tag in study.ESTIMANDS:
        auto, ref = study.paired(_arm(rows, "c1_is", tag, "auto"), _arm(rows, "c1_is", tag, "ref"))
        if len(auto) < 2:
            continue
        mine, theirs = study.metrics(auto), study.metrics(ref)
        delta, mcse = study.relative("se_ratio", mine["se_ratio"], theirs["se_ratio"])
        upper = delta + STOP_Z * mcse
        stops.append(
            {
                "rule": "se_ratio_auto_minus_ref",
                "estimand": tag,
                "value": delta,
                "mcse": mcse,
                "upper": upper,
                "line": STOP_DIFFERENCE,
                "fired": bool(upper < STOP_DIFFERENCE),
            }
        )
        reference = theirs["se_ratio"]
        upper = reference.value + STOP_Z * reference.mcse
        stops.append(
            {
                "rule": "se_ratio_ref",
                "estimand": tag,
                "value": reference.value,
                "mcse": reference.mcse,
                "upper": upper,
                "line": STOP_REFERENCE,
                "fired": bool(upper < STOP_REFERENCE),
            }
        )
    return stops


def _pilot_readings(rows: pd.DataFrame) -> dict[str, Any]:
    """The paired bias of ``auto`` against ``ref``, each arm's absolute bias, and ``auto``'s
    shown share against the declared C1 band: readings, not stops."""
    bias: list[dict[str, Any]] = []
    shown: list[dict[str, Any]] = []
    for tag in study.ESTIMANDS:
        auto, ref = study.paired(_arm(rows, "c1_is", tag, "auto"), _arm(rows, "c1_is", tag, "ref"))
        if len(auto) < 2:
            continue
        mine, theirs = study.metrics(auto), study.metrics(ref)
        delta, mcse = study.relative("bias", mine["bias"], theirs["bias"])
        scaled = mcse * math.sqrt(len(auto) / study.GROUPS["c1_is"].replicates)
        bias.append(
            {
                "estimand": tag,
                "delta": delta,
                "mcse_pair": mcse,
                "main_margin": study.relative_margin("bias", scaled, "c1"),
                "abs_bias_auto": mine["bias"].value,
                "abs_bias_ref": theirs["bias"].value,
                "abs_bias_mcse": mine["bias"].mcse,
            }
        )
        share = float(auto["record_shown"].astype(int).mean())
        low, high = study.C1_SHOWN_BAND
        shown.append({"estimand": tag, "share": share, "inside": bool(low <= share <= high)})
    return {"bias_vs_ref": bias, "c1_shown": shown}


def c4_shown(rows: pd.DataFrame) -> list[dict[str, Any]]:
    """The C4 paired shown-fit reading of LTMLE, each estimand; it stops nothing.

    ``auto``'s coverage minus :data:`~tests.studies.cumulative_bound_rate.SHOWN_COMPARATOR`'s on
    the draws where ``auto`` shows an interval, with its MCSE_pair and the number shown.
    """
    group = study.GROUPS["c4_is"]
    out = []
    for tag in study.ESTIMANDS:
        found = study.shown_pair_reading(rows, group, "ltmle", tag)
        if not found:
            continue
        gate = found[0]
        out.append(
            {
                "reading": "c4_shown_vs_" + study.SHOWN_COMPARATOR,
                "estimand": tag,
                "value": gate["value"],
                "mcse": gate["mcse"],
                "shown": int(gate["replicates"]),
                "line": gate["line"],
            }
        )
    return out


def withheld_band(share: float) -> str:
    """``stop`` below :data:`C7_WITHHELD_BAND`, ``warn`` inside it, ``clear`` above it."""
    low, high = C7_WITHHELD_BAND
    return "stop" if share < low else "warn" if share <= high else "clear"


def _c7_band(rows: pd.DataFrame) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    stops, read = [], []
    for tag in study.ESTIMANDS:
        frame = _arm(rows, "c7_is", tag, "auto")
        if frame.empty:
            continue
        share = 1.0 - float(frame["record_shown"].astype(int).mean())
        band = withheld_band(share)
        read.append({"estimand": tag, "fits": len(frame), "withheld": share, "band": band})
        stops.append(
            {
                "rule": "c7_withheld_share",
                "estimand": tag,
                "value": share,
                "line": C7_WITHHELD_BAND[0],
                "fired": band == "stop",
            }
        )
    return stops, read


def multiplier_rule(mcse_pair: Mapping[str, float]) -> dict[str, float]:
    """The declared rule: 3 for a metric whose scaled MCSE_pair exceeds ``eta / 2``, else 2."""
    return {
        name: WIDE_MULTIPLIER
        if math.isfinite(mcse_pair[name]) and mcse_pair[name] > study.ETA[name] / 2
        else BASE_MULTIPLIER
        for name in study.ETA
    }


def _commit() -> dict[str, Any]:
    """The commit the stage ran at, and whether the tree was clean."""

    def git(*args: str) -> str:
        done = subprocess.run(["git", *args], capture_output=True, text=True, check=False)
        return done.stdout.strip()

    return {"head": git("rev-parse", "HEAD"), "clean": not git("status", "--porcelain")}


def _versions() -> dict[str, str]:
    """The versions of the libraries that set the fits."""
    import scipy
    import sklearn

    import cleverly

    return {
        "numpy": np.__version__,
        "scipy": scipy.__version__,
        "scikit-learn": sklearn.__version__,
        "pandas": pd.__version__,
        "cleverly": cleverly.__version__,
    }


def failed_keys(chosen: Sequence[Key], rows: pd.DataFrame) -> list[str]:
    """The keys of ``chosen`` that wrote no row, as ``group:index``."""
    fitted: set[tuple[str, int]] = set()
    if len(rows):
        fitted = set(zip(rows["record_group"], rows["replicate"].astype(int), strict=True))
    return [f"{key[0]}:{key[1]}" for key in chosen if (key[0], key[1]) not in fitted]


def rows_agree(saved: pd.DataFrame, fresh: pd.DataFrame) -> list[str]:
    """The columns where ``fresh`` rows differ from the ``saved`` rows of the same cells and
    replicates (empty when they agree): text exactly, numbers to :data:`VERIFY_RTOL`, a missing
    row or cell as ``rows``."""
    if fresh.empty:
        return ["rows"]
    index = ["cell", "replicate"]
    mine = fresh.set_index(index).sort_index()
    theirs = saved.set_index(index).sort_index()
    if not mine.index.isin(theirs.index).all():
        return ["rows"]
    theirs = theirs.loc[mine.index]
    differ = []
    for column in mine.columns:
        if column in UNVERIFIED:
            continue
        if column not in theirs.columns:
            differ.append(column)
            continue
        a, b = mine[column], theirs[column]
        if pd.api.types.is_numeric_dtype(a) and pd.api.types.is_numeric_dtype(b):
            x, y = a.to_numpy(dtype=float), b.to_numpy(dtype=float)
            same = np.isclose(x, y, rtol=VERIFY_RTOL, atol=0.0, equal_nan=True)
        else:
            same = (a.fillna("").astype(str) == b.fillna("").astype(str)).to_numpy()
        if not same.all():
            differ.append(column)
    return differ


def _previous_head(output: Path, stage: str) -> str | None:
    saved = output / f"{stage}-run.json"
    if not saved.exists():
        return None
    found = json.loads(saved.read_text())
    return found.get("fitted_head") or found.get("head")


def _rows(
    stage: str, output: Path, *, n_jobs: int, smoke: int | None, head: str
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """The stage's rows: reread and verified, refitted, or fitted, and how they were got."""
    saved = output / f"{stage}-rows.csv.gz"
    if smoke is None and saved.exists():
        rows = pd.read_csv(saved)
        chosen = keys(stage)[:VERIFY_KEYS]
        fresh = fit(stage, output, n_jobs=n_jobs, chosen=chosen, checkpoint=None)
        differ = rows_agree(rows, fresh)
        verified = {"verify_keys": len(chosen), "verify_differs": differ}
        if not differ:
            fitted = _previous_head(output, stage) or "unknown"
            return rows, {"rows": "reread", "fitted_head": fitted, **verified}
        where = output / f"refit-{head[:8]}"
        where.mkdir(parents=True, exist_ok=True)
        rows = fit(stage, where, n_jobs=n_jobs)
        rows.to_csv(where / f"{stage}-rows.csv.gz", index=False)
        return rows, {"rows": "refitted", "fitted_head": head, **verified}
    rows = fit(stage, output, n_jobs=n_jobs, smoke=smoke)
    rows.to_csv(saved, index=False)
    return rows, {"rows": "fitted", "fitted_head": head}


def run(stage: str, output: Path, *, n_jobs: int = STUDY_JOBS, smoke: int | None = None) -> dict:
    """Fit (or reread) and read ``stage`` into ``output``; the decision, as ``<stage>-run.json``
    holds it."""
    output.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()
    commit = _commit()
    rows, provenance = _rows(stage, output, n_jobs=n_jobs, smoke=smoke, head=commit["head"])
    seconds = time.perf_counter() - started
    table, decision = readings(stage, rows)
    table.to_csv(output / f"{stage}-readings.csv", index=False)
    chosen = keys(stage, smoke)
    failed = failed_keys(chosen, rows)
    decision |= {
        "smoke": smoke is not None,
        "keys": len(chosen),
        "fitted_keys": len(chosen) - len(failed),
        "failed_keys": len(failed),
        "failed": failed,
        "jobs": n_jobs,
        "seconds": round(seconds, 1),
        "versions": _versions(),
        **commit,
        **provenance,
    }
    decision["proceed"] = bool(decision["proceed"] and not failed)
    (output / f"{stage}-run.json").write_text(json.dumps(decision, indent=2, default=float) + "\n")
    return decision


def main(argv: Sequence[str]) -> int:
    """The command line; exits 0 when the stage says proceed, 3 when it stops, a key failed or
    the multipliers differ from the declared ones."""
    parser = argparse.ArgumentParser(prog="python -m tests.studies.cumulative_bound_rate_pilot")
    parser.add_argument("--stage", required=True, choices=sorted(STAGES))
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--jobs", type=int, default=STUDY_JOBS)
    parser.add_argument("--smoke", type=int, default=None)
    known = parser.parse_args(list(argv))
    decision = run(known.stage, known.output, n_jobs=known.jobs, smoke=known.smoke)
    print(json.dumps(decision, indent=2, default=float))
    return 0 if decision["proceed"] else 3


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
