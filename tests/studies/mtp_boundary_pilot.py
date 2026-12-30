"""Offline diagnostics only. See mtp-boundary-pilot.md for the restart protocol."""

from __future__ import annotations

import argparse
import json
import sys
import time
from copy import copy
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

import cleverly
from cleverly.validation._failures import recordable
from tests.studies import mtp_policy_variance_properties as study

CELLS = ("boundaries_ltmle_p4", "boundaries_sdr_p4")


def pilot_seed(cell: str, rep: int) -> int:
    return int(np.random.SeedSequence([33419291, *cell.encode(), rep]).generate_state(1)[0])


def peak_bytes() -> int:
    if sys.platform == "win32":
        import ctypes

        values = (ctypes.c_size_t * 12)()
        size = ctypes.sizeof(values)
        from ctypes import wintypes

        info = ctypes.windll.psapi.GetProcessMemoryInfo
        info.argtypes = (wintypes.HANDLE, ctypes.c_void_p, wintypes.DWORD)
        info.restype = wintypes.BOOL
        if not info(wintypes.HANDLE(-1), ctypes.byref(values), size):
            raise ctypes.WinError()
        return int(values[8 // ctypes.sizeof(ctypes.c_size_t)])
    import resource

    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * (
        1 if sys.platform == "darwin" else 1024
    )


def draw(cell: str, seed: int) -> list[dict[str, Any]]:
    family, _, n = next(row for row in study.FIT_SETS if row[1] == cell)
    config = study.config_of(family, cell)
    data = study.draw_frame(family, cell, n, seed)
    truth = config.truth()
    result = config.fit(data, study.OPTION)
    values = study.readings(result, config.names)
    rows = []
    for name in config.names:
        fit = result[name]
        base = copy(fit)
        object.__setattr__(base, "_added", 0.0)
        ok = fit.supplies_inference and np.isfinite(fit.ci).all()
        rows.append(
            {
                "name": name,
                "curve": values[name]["se_ic"],
                "estimate": fit.psi,
                "truth": truth[name],
                "se": base.std_error if ok else None,
                "reported": fit.std_error if ok else None,
                "T": fit._hidden,
                "applied": fit._added,
                "flag": bool(fit._flag),
                "label": fit.support.label if ok else None,
                "lower": base.ci[0] if ok else None,
                "upper": base.ci[1] if ok else None,
                "lo": fit.ci[0] if ok else None,
                "hi": fit.ci[1] if ok else None,
                "scale": fit.interval_scale,
                "lost": int(not ok),
            }
        )
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cell", choices=CELLS)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--shard", type=int, choices=range(8))
    args = parser.parse_args()
    print(cleverly.__file__, flush=True)
    if not Path(cleverly.__file__).resolve().is_relative_to(Path.cwd() / "src"):
        raise RuntimeError("Use this checkout's src on PYTHONPATH")
    directory, cell = args.directory, args.cell
    directory.mkdir(exist_ok=True, parents=True)
    saved = {}
    family = next(f for f, label, _ in study.FIT_SETS if label == cell)
    expected = set(study.config_of(family, cell).names)

    def accept(rows: list[dict[str, Any]]) -> None:
        i = rows[0]["rep"]
        failed = len(rows) == 1 and rows[0]["lost"] == 1 and not rows[0].get("name")
        if not failed and (len(rows) != len(expected) or {r["name"] for r in rows} != expected):
            raise ValueError(f"Incomplete family at draw {i}")
        if (
            i in saved
            or not 0 <= i < 1000
            or any(
                r["rep"] != i or r["cell"] != cell or r["seed"] != pilot_seed(cell, i) for r in rows
            )
        ):
            raise ValueError(f"Invalid or duplicate draw {i}")
        saved[i] = rows

    initial = directory / f"{cell}.parquet"
    if initial.exists():
        for _, data in pd.read_parquet(initial).groupby("rep"):
            accept(data.to_dict("records"))
    for j in range(8):
        if args.shard is not None and j != args.shard:
            continue
        part = directory / f"{cell}-{j}.ndjson"
        if part.exists():
            with part.open("rb+") as stream:
                while line := stream.readline():
                    if not line.endswith(b"\n"):
                        stream.truncate(stream.tell() - len(line))
                        break
                    batch = json.loads(line)
                    if batch[0]["rep"] // 125 != j:
                        raise ValueError(f"Draw in wrong shard {j}")
                    accept(batch)
        if args.shard is None:
            continue
        with part.open("a", newline="\n") as output:
            for i in range(125 * j, 125 * (j + 1)):
                if i in saved:
                    continue
                seed = pilot_seed(cell, i)
                start = time.process_time()
                try:
                    rows = draw(cell, seed)
                except Exception as error:
                    if not recordable(error):
                        raise
                    rows = [{"lost": 1, "error": type(error).__name__}]
                elapsed = time.process_time() - start
                entries = [
                    dict(cell=cell, rep=i, seed=seed, seconds=elapsed, peak_bytes=peak_bytes(), **r)
                    for r in rows
                ]
                output.write(json.dumps(entries, default=lambda x: x.item()) + "\n")
                output.flush()
                accept(entries)
    if args.shard is None:
        if len(saved) != 1000:
            raise ValueError(f"First missing draw {min(set(range(1000)) - saved.keys())}")
        df = pd.DataFrame([r for i in range(1000) for r in saved[i]])
        target = directory / f"{cell}-complete.parquet"
        temp = target.with_suffix(".tmp")
        df.to_parquet(temp, index=False)
        temp.replace(target)
        print(
            cell,
            df.groupby("rep").seconds.first().sum() / 3600,
            df.get("peak_bytes", pd.Series(dtype=float)).max(),
        )


if __name__ == "__main__":
    main()
