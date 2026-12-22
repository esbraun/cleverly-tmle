"""The sequential property run of one S-l2 or S-l3 draw key (plan rev 7.3, 5.8; test 18 (d), (e)).

A key runs look by look (:data:`~tests.studies.few_cluster_sequential.LOOKS`). At each look its
open fit configurations fit the look interval's draws (``key_rows``, checkpointed by block), the
interval's moments block is written, every undecided cell of an open configuration is read on
its cumulative moments (:func:`~tests.studies.few_cluster_sequential.decide`), and decided
configurations leave the open set. The look's decisions and the open set are one JSON state file
renamed into place, so a restart between them cannot resume with a stale open set (plan review 7,
m5). The moments record holds one block per look interval (block ``i + 1`` for interval ``i``;
block 0 holds the audit draws, whose rows are kept), every block centred on its cell's first SE
shift, so the fast suite recomputes every look's statistics.
"""

from __future__ import annotations

import json
import math
import shutil
from collections import Counter
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any, Final

import numpy as np
import pandas as pd

from tests.studies import clustered_panel_laws as law
from tests.studies import few_cluster_longitudinal_designs as designs
from tests.studies import few_cluster_moments as fm
from tests.studies import few_cluster_sequential as seq

#: The per-key state file (decisions so far, open set, next look).
STATE: Final = "looks-state.json"
#: The published per-look decisions of a key.
LOOKS_FILE: Final = "property-looks.csv"
#: Draws whose arm rows are held at once, a multiple of the runner's checkpoint block.
SLICE: Final = 2 * designs.ROW_CHUNK
#: Every arm a moments row carries.
ARM_NAMES: Final[tuple[str, ...]] = tuple(arm for arm, _ in designs.ARMS)


def stem_of(fit: str, design: str, estimand: str, sizes: str, clusters: int) -> str:
    """An estimate cell's name without its arm."""
    return designs.cell_name(fit, design, estimand, sizes, clusters, "x").rsplit("__", 1)[0]


def stems_by_fit(key: tuple[str, str, int], spec: designs.Spec) -> dict[str, list[str]]:
    """Every gated estimate cell of each configuration fitting ``key``."""
    name, sizes, clusters = key
    design = law.DESIGNS_BY_NAME[name]
    return {
        fit: [stem_of(fit, name, e.name, sizes, clusters) for e in spec.estimands(name)]
        for fit in spec.fits_of(design, clusters)
    }


def reshift(block: pd.DataFrame, shift: pd.Series) -> pd.DataFrame:
    r"""``block``'s SE powers re-centred on ``shift`` (per cell): with :math:`d = s - c` and
    :math:`d' = s - c_0 = d + \Delta`, :math:`\sum d'^k = \sum_j \binom{k}{j}\Delta^{k-j}\sum d^j`
    (:math:`\sum d^0` is ``np``)."""
    out = block.copy()
    target = out["cell"].map(shift).fillna(out["shift"])
    delta = (out["shift"] - target).to_numpy()
    powers = [out["np"].to_numpy(), *(out[f"pd{k}"].to_numpy() for k in range(1, 5))]
    for k in range(1, 5):
        out[f"pd{k}"] = sum(math.comb(k, j) * delta ** (k - j) * powers[j] for j in range(k + 1))
    out["shift"] = target
    return out


def _record(
    cell: str, fit: str, look: int, decision: seq.Decision, licensed: bool
) -> dict[str, Any]:
    """One row of :data:`LOOKS_FILE`."""
    return {
        "cell": cell,
        "fit": fit,
        "look": look,
        "decision": decision.decision,
        "licensed": licensed,
        "lost": decision.lost,
        "allowance": decision.allowance,
        **decision.statistics,
    }


def _empty_row() -> dict[str, float]:
    """The moments of a cell with no kept draw."""
    row = dict.fromkeys(fm.moments(_one(), arms=ARM_NAMES, audit=0).columns, 0.0)
    for name in ("emin", "truth_min", "scmin"):
        row[name] = math.inf
    for name in ("emax", "truth_max", "scmax", "sitmax"):
        row[name] = -math.inf
    del row["cell"], row["block"]
    return row


def _one() -> pd.DataFrame:
    frame = pd.DataFrame({"cell": ["c"], "replicate": [0], "truth": [0.0], "estimate": [0.0]})
    for arm in ARM_NAMES:
        for field, value in zip(fm.ARM_FIELDS, (1.0, 0, 1.0, 0.0, 1.0), strict=True):
            frame[f"{field}__{arm}"] = value
    return frame


def _atomic_json(path: Path, value: Any) -> None:
    partial = path.with_suffix(".partial")
    partial.write_text(json.dumps(value))
    partial.replace(path)


def _write_state(path: Path, state: dict[str, Any]) -> None:
    """The look's decisions and the open set, in one rename (test 18 (d))."""
    _atomic_json(path, state)


def slices(first: int, last: int) -> list[tuple[int, int]]:
    """The draw ranges of one look interval, at most :data:`SLICE` draws each: a key's arm rows
    are held in memory one slice at a time."""
    return [(start, min(start + SLICE, last)) for start in range(first, last, SLICE)]


def _write_frame(frame: pd.DataFrame, path: Path) -> None:
    partial = path.with_suffix(".partial")
    frame.to_parquet(partial, index=False)
    partial.replace(path)


def _slice_stem(scratch: Path, first: int) -> Path:
    return scratch / f"slice-{first:06d}"


def _slice(
    key: tuple[str, str, int],
    bounds: tuple[int, int],
    fits: tuple[str, ...],
    *,
    spec: designs.Spec,
    stream: str,
    block: int,
    shift: dict[str, float],
    scratch: Path,
) -> dict[str, Any]:
    """One slice's moments, lost records and CPU, written under ``scratch`` (the JSON file is
    the completion mark) and read back when they are there already.

    The first look's draws below :data:`~.few_cluster_longitudinal_designs.AUDIT_REPLICATES`
    are block 0, whose rows the audit file keeps; every other draw takes ``block``. The SE
    powers are centred on ``shift`` where a cell has one from an earlier slice."""
    first, last = bounds
    stem = _slice_stem(scratch, first)
    mark = stem.with_suffix(".json")
    if not mark.exists():
        chunks = scratch / f"chunks-{first:06d}"
        rows = designs.key_rows(
            key, stream=stream, first=first, replicates=last, fits=fits, requested=last,
            checkpoint=chunks, spec=spec,
        )  # fmt: skip
        spent = {"lost": rows.attrs["lost"], "cpu": rows.attrs["cpu"]}
        rows.attrs = {}  # pandas copies attrs deeply at every operation
        if rows.empty:
            table = pd.DataFrame(columns=["cell", "block", *_empty_row()])
        else:
            table = fm.moments(
                fm.wide(rows, arms=ARM_NAMES), arms=ARM_NAMES, audit=designs.AUDIT_REPLICATES
            )
            table["block"] = table["block"].where(table["block"] == 0, block)
            table = reshift(table, pd.Series(shift, dtype=float))
            if first == 0:
                _write_frame(
                    designs.audit_rows(rows, below=designs.AUDIT_REPLICATES),
                    scratch / "audit.parquet",
                )
        _write_frame(table, stem.with_suffix(".parquet"))
        _atomic_json(mark, spent)
        shutil.rmtree(chunks, ignore_errors=True)
    return {
        **json.loads(mark.read_text()),
        "moments": pd.read_parquet(stem.with_suffix(".parquet")),
    }


def run_key(
    key: tuple[str, str, int],
    *,
    spec: designs.Spec,
    output: Path,
    scratch: Path,
    licensed: Callable[[str], bool],
    looks: Sequence[int] = seq.LOOKS,
    stream: str = "property",
) -> dict[str, Any]:
    """Run one key look by look into ``output`` (decisions, moments, audit rows, lost records,
    CPU, final state) and return the state. The state and the slices (``slice-*``,
    ``audit.parquet``, a few megabytes a key) are checkpointed under ``scratch``, which a runner
    pushes so that another machine can resume the key; the per-draw rows there
    (``chunks-*``) stay local. The directory goes once the key is done."""
    if (output / "done").exists():
        return dict(json.loads((output / STATE).read_text()))
    path = scratch / STATE
    output.mkdir(parents=True, exist_ok=True)
    scratch.mkdir(parents=True, exist_ok=True)
    name, sizes, clusters = key
    stems = stems_by_fit(key, spec)
    fresh = {"look": 0, "open": list(stems), "verdicts": {}, "records": []}
    state: dict[str, Any] = json.loads(path.read_text()) if path.exists() else fresh
    # A state whose finished looks lack a slice (a partly restored directory) starts over:
    # the draws are seeded by replicate, so the key's results are the same.
    finished = slices(0, looks[state["look"] - 1]) if state["look"] else []
    if not all(_slice_stem(scratch, first).with_suffix(".json").exists() for first, _ in finished):
        state = fresh
    parts: list[dict[str, Any]] = []
    shift: dict[str, float] = {}

    def extend(index: int, fits: tuple[str, ...]) -> None:
        for bounds in slices(0 if index == 0 else looks[index - 1], looks[index]):
            part = _slice(
                key, bounds, fits, spec=spec, stream=stream, block=index + 1, shift=shift,
                scratch=scratch,
            )  # fmt: skip
            table = part["moments"]
            for cell, own in zip(table["cell"], table["shift"], strict=True):
                shift.setdefault(cell, float(own))
            parts.append(part)

    for index in range(state["look"]):  # the finished looks' slices, read back
        extend(index, ())
    while state["open"] and state["look"] < len(looks):
        index = int(state["look"])
        look = looks[index]
        extend(index, tuple(state["open"]))
        lost: Counter[str] = Counter()
        for part in parts:
            for record in part["lost"]:
                fit, estimand = record["fit"], record["estimand"]
                lost.update(
                    [stem_of(fit, name, estimand, sizes, clusters)] if estimand else stems[fit]
                )
        tables = [part["moments"] for part in parts if not part["moments"].empty]
        rows = fm.combine(tables, blocks=False).set_index("cell").to_dict("index") if tables else {}
        verdicts, records = dict(state["verdicts"]), list(state["records"])
        for fit in state["open"]:
            for cell in stems[fit]:
                if cell in verdicts:
                    continue
                decision = seq.decide(
                    rows.get(cell) or _empty_row(),
                    look=look,
                    lost=lost[cell],
                    licensed=licensed(cell),
                    final=index == len(looks) - 1,
                )
                records.append(_record(cell, fit, look, decision, licensed(cell)))
                if decision.decision != seq.OPEN:
                    verdicts[cell] = {"decision": decision.decision, "look": look}
        still = [fit for fit in state["open"] if any(c not in verdicts for c in stems[fit])]
        state = {"look": index + 1, "open": still, "verdicts": verdicts, "records": records}
        _write_state(path, state)
    _publish(key, output, scratch, state, parts)
    return state


def _publish(
    key: tuple[str, str, int],
    output: Path,
    scratch: Path,
    state: dict[str, Any],
    parts: Sequence[dict[str, Any]],
) -> None:
    """The key's published files, then its ``done`` mark; the scratch directory goes last."""
    _atomic_json(output / STATE, state)
    pd.DataFrame(state["records"]).to_csv(output / LOOKS_FILE, index=False)
    tables = [part["moments"] for part in parts if not part["moments"].empty]
    if tables:
        fm.combine(tables).to_parquet(output / "property-moments.parquet", index=False)
    lost = [record for part in parts for record in part["lost"]]
    pd.DataFrame(lost, columns=list(designs.LOST_COLUMNS)).to_csv(
        output / "property-lost.csv", index=False
    )
    name, sizes, clusters = key
    cpu = pd.DataFrame(
        [record for part in parts for record in part["cpu"]],
        columns=["fit", "replicate", "cpu_seconds"],
    )
    spent = cpu.groupby("fit").agg(
        replicates=("replicate", "size"), cpu_seconds=("cpu_seconds", "sum")
    )
    spent.reset_index().assign(design=name, sizes=sizes, clusters=clusters).to_csv(
        output / "key.csv", index=False
    )
    audit = scratch / "audit.parquet"
    if audit.exists():
        shutil.copyfile(audit, output / "property-audit-rows.parquet")
    (output / "done").write_text("done\n")
    shutil.rmtree(scratch, ignore_errors=True)


# --------------------------------------------------------------------------------- the replay


def replay(
    key: tuple[str, str, int],
    moments: pd.DataFrame,
    lost: pd.DataFrame,
    *,
    spec: designs.Spec,
    licensed: Callable[[str], bool],
    looks: Sequence[int] = seq.LOOKS,
) -> tuple[pd.DataFrame, dict[str, int]]:
    """The sequential rule read again off one key's committed record: a row per cell and look
    up to its deciding look, as :data:`LOOKS_FILE` holds them, and each configuration's draws.

    Only the per-look moment blocks, the lost records and the declared licensing are read, never
    the stored decisions. The blocks of the first ``i`` looks are blocks 0 to ``i``."""
    name, sizes, clusters = key
    stems = stems_by_fit(key, spec)
    whole = lost["estimand"].fillna("") == ""
    records: list[dict[str, Any]] = []
    draws: dict[str, int] = {}
    cumulative = [
        fm.combine([block], blocks=False).set_index("cell").to_dict("index") if len(block) else {}
        for block in (moments.loc[moments["block"] <= i + 1] for i in range(len(looks)))
    ]
    for fit, cells in stems.items():
        mine = lost["fit"] == fit
        undecided = list(cells)
        for index, look in enumerate(looks):
            before = mine & (lost["replicate"] < look)
            fits_lost = int((before & whole).sum())
            own = lost.loc[before & ~whole, "estimand"].value_counts()
            missed = {stem_of(fit, name, str(e), sizes, clusters): int(n) for e, n in own.items()}
            still = []
            for cell in undecided:
                decision = seq.decide(
                    cumulative[index].get(cell) or _empty_row(),
                    look=look,
                    lost=fits_lost + missed.get(cell, 0),
                    licensed=licensed(cell),
                    final=index == len(looks) - 1,
                )
                records.append(_record(cell, fit, look, decision, licensed(cell)))
                if decision.decision == seq.OPEN:
                    still.append(cell)
            undecided = still
            draws[fit] = look
            if not undecided:
                break
    return pd.DataFrame(records), draws


def replay_differences(
    key: tuple[str, str, int],
    directory: Path,
    *,
    spec: designs.Spec,
    licensed: Callable[[str], bool],
    looks: Sequence[int] = seq.LOOKS,
) -> list[str]:
    """What the committed files of one key hold that :func:`replay` does not reproduce: every
    look's decision, lost count and statistics, each configuration's draws, and the kept plus
    lost draws of every cell. An empty list is a record whose verdicts are its moments'."""
    stored = pd.read_csv(directory / LOOKS_FILE)
    lost = pd.read_csv(directory / "property-lost.csv", keep_default_na=False)
    path = directory / "property-moments.parquet"
    moments = pd.read_parquet(path) if path.exists() else pd.DataFrame({"block": []})
    again, draws = replay(key, moments, lost, spec=spec, licensed=licensed, looks=looks)
    index = ["cell", "look"]
    left, right = stored.set_index(index).sort_index(), again.set_index(index).sort_index()
    if not left.index.equals(right.index):
        gap = left.index.symmetric_difference(right.index)
        return [f"{len(gap)} looks differ, e.g. {list(gap[:3])}"]
    out = []
    for column in ("fit", "decision", "licensed", "lost", "allowance"):
        wrong = left.index[(left[column] != right[column]).to_numpy()]
        if len(wrong):
            out.append(f"{column}: {len(wrong)} rows differ, e.g. {list(wrong[:3])}")
    shown = [c for c in right if c.endswith(("_point", "_bound"))]
    for column in shown:
        a = pd.to_numeric(left[column]).to_numpy(dtype=float)
        b = right[column].to_numpy(dtype=float)
        wrong = left.index[~np.isclose(a, b, rtol=1e-8, atol=1e-10, equal_nan=True)]
        if len(wrong):
            out.append(f"{column}: {len(wrong)} rows differ, e.g. {list(wrong[:3])}")
    ran = pd.read_csv(directory / "key.csv").set_index("fit")["replicates"].to_dict()
    if ran != draws:
        out.append(f"configurations ran {ran}, the replay needs {draws}")
    kept = moments.groupby("cell")["present"].sum() if len(moments) else pd.Series(dtype=float)
    name, sizes, clusters = key
    whole = lost.loc[lost["estimand"] == "", "fit"].value_counts()
    own = lost.loc[lost["estimand"] != ""].groupby(["fit", "estimand"]).size()
    single = {
        stem_of(str(fit), name, str(e), sizes, clusters): int(n) for (fit, e), n in own.items()
    }
    short = [
        cell
        for fit, cells in stems_by_fit(key, spec).items()
        for cell in cells
        if round(kept.get(cell, 0)) + whole.get(fit, 0) + single.get(cell, 0) != draws[fit]
    ]
    if short:
        out.append(f"{len(short)} cells whose kept and lost draws miss the count, e.g. {short[:3]}")
    return out


# --------------------------------------------------------------------------------- the shards


def pilot_costs(timing: pd.DataFrame) -> dict[tuple[str, str, int], float]:
    """Each key's CPU seconds per draw off the pilot's ``key.csv`` rows, which pack the property
    shards. A key's looks are unknown before the run, so shards balance the cost per draw."""
    rate = timing["cpu_seconds"] / timing["replicates"]
    grouped = rate.groupby([timing["design"], timing["sizes"], timing["clusters"]]).sum()
    return {(str(d), str(s), int(c)): float(v) for (d, s, c), v in grouped.items()}


def licensing(table: pd.DataFrame, spec: designs.Spec) -> Callable[[str], bool]:
    """Whether an estimate cell's clause 1 gates, from the declared licensing table (columns
    ``fit``, ``design``, ``sizes``, ``estimand``, ``licensed``). A cell the table does not
    declare is refused: no default gates or exempts it."""
    declared = {
        (str(r.fit), str(r.design), str(r.sizes), str(r.estimand)): bool(r.licensed)
        for r in table.itertuples()
    }
    by_stem = {
        stem_of(fit, name, e.name, sizes, clusters): declared.get((fit, name, sizes, e.name))
        for fit, name, sizes, clusters, e in designs.declared_cells(spec)
    }
    missing = [stem for stem, value in by_stem.items() if value is None]
    if missing:
        raise ValueError(f"{len(missing)} cells have no declared licensing, e.g. {missing[:3]}")

    def licensed(cell: str) -> bool:
        return bool(by_stem[cell])

    return licensed


def run_shard(
    spec: designs.Spec,
    *,
    shard: int,
    shards: int,
    output: Path,
    scratch: Path,
    timing: pd.DataFrame,
    table: pd.DataFrame,
) -> list[str]:
    """Run every key of one shard; a finished key is skipped, a stopped one resumes."""
    costs = pilot_costs(timing)
    if set(costs) != set(designs.keys(spec)):
        raise ValueError("the pilot timing does not cover exactly the study's keys")
    gate = licensing(table, spec)
    labels = []
    for key in designs.pack(costs, shards)[shard]:
        label = designs.key_label(key)
        run_key(key, spec=spec, output=output / label, scratch=scratch / label, licensed=gate)
        labels.append(label)
    return labels


def main() -> None:
    """Run one shard of the S-l2 or S-l3 property run."""
    import argparse

    from tests.studies import few_cluster_longitudinal_msm as msm

    specs = {"s-l2": designs.S_L2, "s-l3": msm.S_L3}
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("study", choices=sorted(specs))
    parser.add_argument("--shard", type=int, required=True)
    parser.add_argument("--shards", type=int, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--scratch", type=Path, required=True)
    parser.add_argument("--timing", type=Path, required=True, help="the committed pilot timing")
    parser.add_argument("--licensing", type=Path, required=True, help="the declared licensing")
    args = parser.parse_args()
    labels = run_shard(
        specs[args.study],
        shard=args.shard,
        shards=args.shards,
        output=args.output,
        scratch=args.scratch,
        timing=pd.read_csv(args.timing),
        table=pd.read_csv(args.licensing),
    )
    print(f"shard {args.shard} of {args.shards}: {len(labels)} keys done")


__all__ = [
    "LOOKS_FILE",
    "STATE",
    "licensing",
    "pilot_costs",
    "replay",
    "replay_differences",
    "reshift",
    "run_key",
    "run_shard",
    "slices",
    "stem_of",
    "stems_by_fit",
]


if __name__ == "__main__":
    main()
