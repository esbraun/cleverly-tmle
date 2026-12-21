"""The sequential property run of one S-l2 or S-l3 draw key (plan rev 7.3, 5.8; test 18 (d), (e)).

A key runs look by look (:data:`~tests.studies.few_cluster_sequential.LOOKS`). At each look its
open fit configurations fit the look interval's draws (``key_rows``, checkpointed by block), the
interval's moments block is written, every undecided cell of an open configuration is read on
its cumulative moments (:func:`~tests.studies.few_cluster_sequential.decide`), and decided
configurations leave the open set. The look's decisions and the open set are one JSON state file
renamed into place, so a restart between them cannot resume with a stale open set (plan review 7,
m5). The moments record holds one block per look interval (block ``i + 1`` for interval ``i``),
each centred on the first block's SE shift, so the fast suite recomputes every look's
statistics.
"""

from __future__ import annotations

import json
import math
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any, Final

import pandas as pd

from tests.studies import clustered_panel_laws as law
from tests.studies import few_cluster_longitudinal_designs as designs
from tests.studies import few_cluster_moments as fm
from tests.studies import few_cluster_sequential as seq

#: The per-key state file (decisions so far, open set, next look).
STATE: Final = "looks-state.json"
#: The published per-look decisions of a key.
LOOKS_FILE: Final = "property-looks.csv"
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


def _empty_row() -> dict[str, float]:
    """The moments of a cell with no kept draw."""
    row = dict.fromkeys(fm.moments(_one(), arms=ARM_NAMES, audit=0).columns, 0.0)
    for name in ("emin", "truth_min", "scmin"):
        row[name] = math.inf
    for name in ("emax", "truth_max", "scmax", "sitmax"):
        row[name] = -math.inf
    row.pop("cell", None)
    row.pop("block", None)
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
    """Run one key look by look into ``output`` (state, decisions, moments, lost records, CPU)
    with its per-draw rows checkpointed under ``scratch``; a call resumes from the state."""
    output.mkdir(parents=True, exist_ok=True)
    scratch.mkdir(parents=True, exist_ok=True)
    stems = stems_by_fit(key, spec)
    path = output / STATE
    state: dict[str, Any] = (
        json.loads(path.read_text())
        if path.exists()
        else {"look": 0, "open": list(stems), "verdicts": {}, "lost": {}, "records": []}
    )
    for index in range(state["look"], len(looks)):
        first = 0 if index == 0 else looks[index - 1]
        look = looks[index]
        rows = designs.key_rows(
            key,
            stream=stream,
            first=first,
            replicates=look,
            fits=tuple(state["open"]),
            requested=look,
            checkpoint=scratch / f"look-{index}",
            spec=spec,
        )
        block_path = scratch / f"moments-{index}.parquet"
        if rows.empty:
            block = pd.DataFrame(columns=["cell", "block", *_empty_row()])
        else:
            block = fm.moments(fm.wide(rows, arms=ARM_NAMES), arms=ARM_NAMES, audit=0)
        block["block"] = index + 1
        if index > 0:
            earlier = pd.read_parquet(scratch / "moments-0.parquet")
            block = reshift(block, earlier.set_index("cell")["shift"])
        block.to_parquet(block_path.with_suffix(".partial"), index=False)
        block_path.with_suffix(".partial").replace(block_path)
        pd.DataFrame(rows.attrs["lost"], columns=list(designs.LOST_COLUMNS)).to_csv(
            scratch / f"lost-{index}.csv", index=False
        )
        pd.DataFrame(rows.attrs["cpu"], columns=["fit", "replicate", "cpu_seconds"]).to_csv(
            scratch / f"cpu-{index}.csv", index=False
        )
        lost = dict(state["lost"])
        for record in rows.attrs["lost"]:
            name, sizes, clusters = key
            if record["estimand"]:
                hit = [stem_of(record["fit"], name, record["estimand"], sizes, clusters)]
            else:
                hit = stems[record["fit"]]
            for stem in hit:
                lost[stem] = lost.get(stem, 0) + 1
        blocks = [pd.read_parquet(scratch / f"moments-{i}.parquet") for i in range(index + 1)]
        cumulative = fm.combine([b for b in blocks if not b.empty], blocks=False)
        by_cell = cumulative.set_index("cell").to_dict("index") if not cumulative.empty else {}
        verdicts = dict(state["verdicts"])
        records = list(state["records"])
        final = index == len(looks) - 1
        for fit in state["open"]:
            for stem in stems[fit]:
                if stem in verdicts:
                    continue
                row = by_cell.get(stem) or _empty_row()
                decision = seq.decide(
                    row, look=look, lost=lost.get(stem, 0), licensed=licensed(stem), final=final
                )
                records.append(
                    {
                        "cell": stem,
                        "fit": fit,
                        "look": look,
                        "decision": decision.decision,
                        "lost": decision.lost,
                        "allowance": decision.allowance,
                        **decision.statistics,
                    }
                )
                if decision.decision != seq.OPEN:
                    verdicts[stem] = {"decision": decision.decision, "look": look}
        still = [fit for fit in state["open"] if any(s not in verdicts for s in stems[fit])]
        state = {
            "look": index + 1,
            "open": still,
            "verdicts": verdicts,
            "lost": lost,
            "records": records,
        }
        _write_state(path, state)
        if not still:
            break
    _publish(output, scratch, state, len(looks))
    return state


def _publish(output: Path, scratch: Path, state: dict[str, Any], looks: int) -> None:
    """The key's published files: decisions, moments by look block, lost records, CPU."""
    pd.DataFrame(state["records"]).to_csv(output / LOOKS_FILE, index=False)
    parts = [scratch / f"moments-{i}.parquet" for i in range(looks)]
    blocks = [pd.read_parquet(p) for p in parts if p.exists()]
    pd.concat([b for b in blocks if not b.empty] or blocks, ignore_index=True).to_parquet(
        output / "property-moments.parquet", index=False
    )
    for stem, name in (("lost", "property-lost.csv"), ("cpu", "property-cpu.csv")):
        frames = [
            pd.read_csv(p) for i in range(looks) if (p := scratch / f"{stem}-{i}.csv").exists()
        ]
        pd.concat(frames, ignore_index=True).to_csv(output / name, index=False)
    (output / "done").write_text("done\n")


__all__ = ["LOOKS_FILE", "STATE", "reshift", "run_key", "stem_of", "stems_by_fit"]
