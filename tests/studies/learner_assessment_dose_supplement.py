"""The declared supplementary run of ``learner-assessment-dose`` (X130 Part B, review B3, B1).

The declared run computed three readings of cells B1 and B2 that plan-B 5.3 declared printed, and
its row builders dropped them: the tail-index warning on every fitted ratio, the coverage test's
local tests, and the PIT histogram. This supplement measures them without moving a committed
byte, in the pattern of the band study's finite-sample targeted rerun:

- **Replay.** Every committed key of the coverage family (Q-ok and Q-drop) and the balance
  family (Q-ratio-ok, Q-ratio-mis and Q-ratio-int), 1,000 keys, is refitted on its committed
  seeds (:func:`~tests.studies.learner_assessment_dose.sample_seed` and
  :func:`~tests.studies.learner_assessment_dose.tool_seed` on the ``declared`` stream) through the
  study's own draw and row builder (``learner_assessment_dose_properties._draw`` and
  ``_fit_key``). Every row the key wrote is held to the committed row: the discrete fields
  exactly (``rejected`` and ``covered`` are the flags) and the numeric fields within
  :data:`REPLAY_TOLERANCE` (:func:`replay_misses`). One miss means the run is not the declared
  one, so nothing is published and the study takes a complete rerun.
- **Readings.** :func:`recorded_checks` keeps the checks the study's cell functions compute, so
  the readings come from the same objects whose flags the replay holds: every value of the
  density check (the global and local p-values and the ten PIT bins) and of the balance check
  (each ratio's Hill tail index, the largest ``|z|``), each flag, and whether the reading printed
  the tail-index warning (``tail_index < 2.5``, ``BALANCE_TAIL_INDEX``).
- **A cell at n = 4,000.** Q-ok's coverage test on :data:`LARGE_SETS` data sets of
  ``n = 4,000``, drawn and fitted on the :data:`STREAM` stream, which no other key of the study
  draws, so the docs can state how the flag rate on Q-ok's learned density moves with ``n`` from
  a measurement. It runs the study's ``density_sample`` unchanged.

Nothing here is a verdict: the run gates nothing and moves no threshold, count, law, pipeline or
seed. :func:`summarize` reduces the readings to the rates the evidence page quotes.
"""

from __future__ import annotations

import contextlib
import math
import time
from collections.abc import Iterator, Mapping, Sequence
from typing import Any

import numpy as np
import pandas as pd

from cleverly.utils.quantiles import beta_quantile
from cleverly.validation import _density_checks as dc
from cleverly.validation._learner_assessment import BALANCE_TAIL_WARNING
from tests.studies import _learner_assessment_dose_cells as cells
from tests.studies import learner_assessment_dose as study
from tests.studies import learner_assessment_dose_properties as properties
from tests.studies.evidence.properties import REPLICATE_COLUMNS

#: The seed stream of the n = 4,000 cell; no key of the declared run draws from it.
STREAM = "supplement"
#: The smoke's stream for the n = 4,000 cell.
SMOKE_STREAM = "supplement_smoke"
#: The committed keys the supplement replays: (family, pipeline) to the committed count.
REPLAYED: Mapping[tuple[str, str], int] = {
    **{(study.COVERAGE_FAMILY, name): total for name, total in study.COVERAGE_SETS.items()},
    **{(study.BALANCE_FAMILY, name): total for name, total in study.BALANCE_SETS.items()},
}
#: The n = 4,000 cell: Q-ok's density-route fit, read as cell B1 reads it at n = 1,000.
LARGE_PIPELINE = "Q-ok"
LARGE_N = 4_000
LARGE_SETS = 200
#: Declared before any fit, as the band study's targeted rerun declares its replay tolerance.
REPLAY_TOLERANCE = 1e-9
EXACT_FIELDS = (
    "property",
    "cell",
    "role",
    "replicate",
    "n",
    "requested_replicates",
    "failed_replicates",
    "covered",
    "rejected",
)
NUMERIC_FIELDS = ("truth", "estimate", "std_error")
REPLAY_RULE = (
    "every row a replayed key writes: property, cell, role, replicate, n, requested_replicates, "
    "failed_replicates, covered and rejected exactly; truth, estimate and std_error within "
    "abs(new - committed) <= 1e-9 * max(1, abs(committed)); and the key writes the same cells "
    "as the committed rows"
)
#: The smoke: replayed keys per pipeline (on their declared seeds) and n = 4,000 keys.
SMOKE_REPLAYS = 2
SMOKE_LARGE = 2
#: The level each local p-value is read at; the tool adjusts them (Bonferroni) itself.
LOCAL_LEVEL = 0.05
READING_COLUMNS = ("family", "pipeline", "replicate", "n", "check", "label", "value")
SUMMARY_COLUMNS = ("pipeline", "n", "reading", "label", "count", "total", "value")
#: A replayed key is ``("replay", family, pipeline, index)``; an n = 4,000 key is
#: ``("large", stream, LARGE_PIPELINE, index)``.
Key = tuple[str, str, str, int]


# ---- keys and seeds ---------------------------------------------------------------------------


def supplement_keys(*, smoke: bool = False) -> list[Key]:
    """Every key of the supplement, the replayed keys first; a smoke takes a few of each."""
    out: list[Key] = []
    for (family, pipeline), total in REPLAYED.items():
        count = min(SMOKE_REPLAYS, total) if smoke else total
        out += [("replay", family, pipeline, index) for index in range(count)]
    stream, count = (SMOKE_STREAM, SMOKE_LARGE) if smoke else (STREAM, LARGE_SETS)
    out += [("large", stream, LARGE_PIPELINE, index) for index in range(count)]
    return out


def large_seeds(index: int, stream: str = STREAM) -> tuple[int, int]:
    """The draw-and-fit seed and the tool seed of one n = 4,000 data set."""
    sample = study.sample_seed(study.COVERAGE_FAMILY, LARGE_PIPELINE, index, LARGE_N, stream)
    tool = study.tool_seed(study.COVERAGE_FAMILY, f"{LARGE_PIPELINE}/n{LARGE_N}", index, stream)
    return sample, tool


def seeds_of(key: Key) -> tuple[int, int]:
    """A key's draw-and-fit seed and tool seed: the committed ones for a replayed key."""
    kind, family_or_stream, pipeline, index = key
    if kind == "large":
        return large_seeds(index, family_or_stream)
    return (
        study.sample_seed(family_or_stream, pipeline, index),
        study.tool_seed(family_or_stream, pipeline, index),
    )


def study_key(key: Key) -> tuple[Any, ...]:
    """A replayed key as the declared run's property key."""
    _, family, pipeline, index = key
    return (family, pipeline, index, REPLAYED[(family, pipeline)], study.DECLARED)


# ---- one key ----------------------------------------------------------------------------------


@contextlib.contextmanager
def recorded_checks() -> Iterator[list[tuple[dict[str, Any], dict[str, Any]]]]:
    """Record every ``learners()`` call the study's cell functions make, with its options.

    The cell functions call ``_learner_assessment_dose_cells._learners``; this wraps it for the
    block and keeps each call's options and returned checks, so a reading is taken from the
    check whose flag the committed row holds.
    """
    calls: list[tuple[dict[str, Any], dict[str, Any]]] = []
    original = cells._learners

    def recording(result: Any, seed: int, **options: Any) -> Any:
        tool = original(result, seed, **options)
        calls.append((dict(options), {name: tool[name] for name in options.get("checks", ())}))
        return tool

    cells._learners = recording
    try:
        yield calls
    finally:
        cells._learners = original


def _tool_checks(calls: Sequence[tuple[dict[str, Any], dict[str, Any]]]) -> dict[str, Any]:
    """The checks of the tool's own call: the one with no control basis."""
    tool = [checks for options, checks in calls if "coverage_basis" not in options]
    if len(tool) != 1:
        raise RuntimeError(f"expected one tool call, recorded {len(tool)}")
    return tool[0]


def readings_of(
    checks: Mapping[str, Any], *, family: str, pipeline: str, replicate: int, n: int
) -> list[dict[str, Any]]:
    """Every value of each check, its flag, and each ratio's tail-index warning."""
    out = []

    def add(check: str, label: str, value: float) -> None:
        out.append(
            {
                "family": family,
                "pipeline": pipeline,
                "replicate": replicate,
                "n": n,
                "check": check,
                "label": label,
                "value": float(value),
            }
        )

    for name, check in checks.items():
        add(name, "flagged", float(bool(check.flagged)))
        values = dict(check.values)
        for label in sorted(values):
            add(name, label, values[label])
        if name == "ratio_balance":
            for label in sorted(values):
                if label.startswith("tail_index"):
                    index = values[label]
                    warned = bool(np.isfinite(index) and index < dc.BALANCE_TAIL_INDEX)
                    add(name, label.replace("tail_index", "tail_warning"), float(warned))
            printed = BALANCE_TAIL_WARNING.split("{index}")[1].split(".")[0]
            add(name, "warning_printed", float(printed in (check.reading or "")))
    return out


def large_rows(sample: Mapping[str, Any], index: int) -> list[dict[str, Any]]:
    """The n = 4,000 cell's rows, in the shape of cell B1's rows at n = 1,000."""
    balance = sample["balance"]
    out = []
    for cell, estimate, rejected in (
        (f"{LARGE_PIPELINE}__coverage_n{LARGE_N}", sample["pvalue"], sample["flagged"]),
        (f"{LARGE_PIPELINE}__balance_n{LARGE_N}", balance["max_abs_z"], balance["flagged"]),
    ):
        out.append(
            {
                "property": study.COVERAGE_FAMILY,
                "cell": cell,
                "role": "diagnostic",
                "replicate": index,
                "n": LARGE_N,
                "requested_replicates": LARGE_SETS,
                "failed_replicates": 0,
                "truth": 0.0,
                "estimate": float(estimate),
                "std_error": 1.0,
                "covered": int(not rejected),
                "rejected": int(rejected),
            }
        )
    return out


def fit_key(key: Key) -> dict[str, Any]:
    """Fit one key: its rows, its readings and its seconds."""
    start = time.perf_counter()
    kind, family_or_stream, pipeline, index = key
    with recorded_checks() as calls:
        if kind == "replay":
            declared = study_key(key)
            rows = properties._fit_key(declared, properties._draw(declared))
            family, n = family_or_stream, study.N
        else:
            sample_seed, tool_seed = large_seeds(index, family_or_stream)
            sample = cells.density_sample(pipeline, LARGE_N, sample_seed, tool_seed=tool_seed)
            rows = large_rows(sample, index)
            family, n = study.COVERAGE_FAMILY, LARGE_N
    readings = readings_of(
        _tool_checks(calls), family=family, pipeline=pipeline, replicate=index, n=n
    )
    return {
        "key": list(key),
        "rows": rows,
        "readings": readings,
        "seconds": time.perf_counter() - start,
    }


# ---- the replay -------------------------------------------------------------------------------


def _close(new: float, old: float) -> bool:
    if math.isnan(new) or math.isnan(old):
        return math.isnan(new) and math.isnan(old)
    return abs(new - old) <= REPLAY_TOLERANCE * max(1.0, abs(old))


def replay_misses(
    key: Key, rows: Sequence[Mapping[str, Any]], committed: pd.DataFrame
) -> list[str]:
    """Each way a replayed key's rows differ from the committed rows (:data:`REPLAY_RULE`)."""
    _, family, pipeline, index = key
    mine = committed.loc[
        (committed["property"] == family)
        & (committed["replicate"] == index)
        & committed["cell"].str.startswith(f"{pipeline}__")
    ]
    by_cell = {str(row["cell"]): row for _, row in mine.iterrows()}
    fresh = {str(row["cell"]): row for row in rows}
    misses = []
    if set(by_cell) != set(fresh):
        misses.append(f"{key}: cells {sorted(set(by_cell) ^ set(fresh))} differ")
    for cell in sorted(set(by_cell) & set(fresh)):
        old, new = by_cell[cell], fresh[cell]
        for name in EXACT_FIELDS:
            if str(new[name]) != str(old[name]) and not _same_number(new[name], old[name]):
                misses.append(f"{key} {cell}: {name} {new[name]!r} != committed {old[name]!r}")
        for name in NUMERIC_FIELDS:
            if not _close(float(new[name]), float(old[name])):
                misses.append(f"{key} {cell}: {name} {new[name]!r} != committed {old[name]!r}")
    return misses


def _same_number(new: Any, old: Any) -> bool:
    try:
        return float(new) == float(old)
    except (TypeError, ValueError):
        return False


def committed_rows() -> pd.DataFrame:
    """The committed rows of the replayed families."""
    from tests.studies.evidence.manifest import read_rows

    rows = read_rows(study.STUDY.artifacts / "property-replicates.parquet")
    families = {family for family, _ in REPLAYED}
    return rows.loc[rows["property"].isin(families), list(REPLICATE_COLUMNS)]


# ---- the summary ------------------------------------------------------------------------------


def clopper_pearson(count: int, total: int, level: float = 0.95) -> tuple[float, float]:
    """The exact two-sided interval of a binomial rate."""
    tail = (1 - level) / 2
    low = 0.0 if count == 0 else float(beta_quantile(tail, count, total - count + 1))
    high = 1.0 if count == total else float(beta_quantile(1 - tail, count + 1, total - count))
    return low, high


def summarize(readings: pd.DataFrame) -> pd.DataFrame:
    """The rates the evidence page quotes, per pipeline and ``n``.

    - ``tail_warning``: data sets whose reading printed the warning, the median tail index, and
      the data sets with both the warning and a balance flag.
    - ``balance_flag`` and ``coverage_flag``: the flag rates, with a 95% Clopper-Pearson
      interval (``value`` is the rate; the interval rows follow).
    - ``local``: each local test's rejections at :data:`LOCAL_LEVEL`.
    - ``pit``: the mean share of PITs in each of the ten bins, pooled over data sets.
    """
    out: list[dict[str, Any]] = []

    def add(
        pipeline: str, n: int, reading: str, label: str, count: Any, total: Any, value: Any
    ) -> None:
        out.append(
            {
                "pipeline": pipeline,
                "n": n,
                "reading": reading,
                "label": label,
                "count": count,
                "total": total,
                "value": value,
            }
        )

    for (pipeline, n), group in readings.groupby(["pipeline", "n"], sort=False):
        n = int(n)

        def values(check: str, label: str, group: pd.DataFrame = group) -> pd.Series:
            selected = group.loc[(group["check"] == check) & (group["label"] == label)]
            return selected.set_index("replicate")["value"].sort_index()

        for check, reading in (("density", "coverage_flag"), ("ratio_balance", "balance_flag")):
            flags = values(check, "flagged")
            if flags.empty:
                continue
            count, total = int(flags.sum()), len(flags)
            low, high = clopper_pearson(count, total)
            add(pipeline, n, reading, "rate", count, total, count / total)
            add(pipeline, n, reading, "cp95_lower", count, total, low)
            add(pipeline, n, reading, "cp95_upper", count, total, high)
        printed = values("ratio_balance", "warning_printed")
        if not printed.empty:
            flags = values("ratio_balance", "flagged")
            both = int(((printed == 1) & (flags.reindex(printed.index) == 1)).sum())
            count, total = int(printed.sum()), len(printed)
            add(pipeline, n, "tail_warning", "rate", count, total, count / total)
            add(pipeline, n, "tail_warning", "with_balance_flag", both, total, both / total)
            tails = group.loc[
                (group["check"] == "ratio_balance") & group["label"].str.startswith("tail_index")
            ]
            for label, column in tails.groupby("label"):
                add(
                    pipeline,
                    n,
                    "tail_index",
                    f"median {label}",
                    "",
                    len(column),
                    float(column["value"].median()),
                )
        for label in sorted({str(x) for x in group.loc[group["check"] == "density", "label"]}):
            column = values("density", label)
            if label.startswith("local_pvalue"):
                count = int((column <= LOCAL_LEVEL).sum())
                add(pipeline, n, "local", label, count, len(column), count / len(column))
            elif label.startswith("pit_bin"):
                add(pipeline, n, "pit", label, "", len(column), float(column.mean()))
    return pd.DataFrame(out, columns=list(SUMMARY_COLUMNS))


__all__ = [
    "LARGE_N",
    "LARGE_PIPELINE",
    "LARGE_SETS",
    "REPLAYED",
    "REPLAY_RULE",
    "REPLAY_TOLERANCE",
    "SMOKE_STREAM",
    "STREAM",
    "clopper_pearson",
    "committed_rows",
    "fit_key",
    "large_rows",
    "large_seeds",
    "readings_of",
    "recorded_checks",
    "replay_misses",
    "seeds_of",
    "study_key",
    "summarize",
    "supplement_keys",
]
