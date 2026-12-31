"""Checkpointed execution of the three declarations. Shards partition indices in every cell."""

from __future__ import annotations

import argparse
import json
import time
from dataclasses import replace
from pathlib import Path
from typing import Any

import pandas as pd

import cleverly
from tests.studies.evidence import manifest, replication
from tests.studies.x334_fits import RECORDS, Cell, c, cells, fit_one, h, hp, m, mp

SHARDS = {c.STUDY.slug: 8, h.STUDY.slug: 32, m.STUDY.slug: 128}


def identity(slug: str, smoke: bool) -> dict[str, Any]:
    record = RECORDS[slug]
    return {
        "study": slug,
        "smoke": smoke,
        "seed": record.seed,
        "resampling_seed": record.resampling_seed,
        "runtime": manifest.provenance(),
        "shards": SHARDS[slug],
        "cells": [vars(x) for x in cells(slug)],
        "study_module_sha256": manifest.study_module_hashes(record),
    }


def key_name(key: tuple[Cell, int]) -> str:
    return key[0].key


def index(key: tuple[Cell, int]) -> int:
    return key[1]


def seed(key: tuple[Cell, int]) -> int:
    return key[0].seed(key[1])


def smoke_seed(key: tuple[Cell, int]) -> int:
    return key[0].seed(key[1], True)


def timed(key: tuple[Cell, int], draw: int) -> Any:
    start = time.process_time()
    value = fit_one(key, draw)
    return value, time.process_time() - start


def scenarios(key: tuple[Cell, int]) -> str:
    spec, i = key
    if spec.family == "primary":
        names = [spec.label]
        if spec.study == m.STUDY.slug and spec.label in m.OPTION_TWINS:
            names.append(m.policy_scenario(spec.label))
    elif spec.study == h.STUDY.slug:
        names = hp.cells_of(
            ((spec.family, spec.label, spec.config, i, spec.n, spec.count, spec.fit),)
        )
    elif spec.study == m.STUDY.slug:
        names = mp._cells_of((spec.family, spec.label, i, spec.n, spec.count))
    else:
        names = ["contrast_interval/" + spec.label]
    return ";".join(names)


def validate(value: Any) -> Any:
    rows = pd.DataFrame(value[0][0])
    return replication.invalid_rows(rows, coverage="scenario" in rows) or hp.stalled_fit(rows)


def execute(spec: Cell, directory: Path, ids: range, smoke: bool, jobs: int) -> None:
    sampler = smoke_seed if smoke else seed
    keys = [(spec, i) for i in ids]
    result = replication.fit_replicates(
        keys,
        timed,
        n_jobs=jobs,
        label=spec.study,
        implementation=RECORDS[spec.study].implementation,
        scenarios_of=scenarios,
        validate=validate,
        cell_of=key_name,
        replicate_of=index,
        draw=sampler,
        seed_of=sampler,
        checkpoint=directory / "checkpoints",
    )
    rows = []
    for j, i in enumerate(ids):
        data, seconds = (None, None) if j in result.failed else result.fitted[j]
        rows.append({"rep": i, "seed": sampler(keys[j]), "seconds": seconds, "data": data})
    if result.failed:
        result.failures.to_csv(
            directory / (spec.key + "-failures.csv"), index=False, lineterminator="\n"
        )
    dest = directory / (spec.key + ".jsonl")
    temp = dest.with_suffix(".tmp")
    with temp.open("w", newline="\n") as stream:
        for row in rows:
            stream.write(json.dumps(row, default=lambda v: v.item()) + "\n")
    temp.replace(dest)
    print(
        spec.key,
        len(ids),
        len(result.failed),
        round(sum(x["seconds"] or 0 for x in rows) / len(ids), 4),
        flush=True,
    )


def collect(root: Path, slug: str) -> None:
    from tests.studies.x334_gates import summarize

    groups = {}
    failures = []
    meta = identity(slug, False)
    runtimes = []
    for j in range(SHARDS[slug]):
        original = json.loads((root / str(j) / "manifest.json").read_text())
        if original != meta:
            raise ValueError(f"Wrong shard manifest {j}")
        runtimes.append(dict(shard=j, **original["runtime"]))
    for spec in cells(slug):
        values = {}
        for j in range(SHARDS[slug]):
            directory = root / str(j)
            path = directory / (spec.key + "-failures.csv")
            if path.exists():
                failures.append(
                    pd.read_csv(path, dtype=str).assign(phase=spec.family, group=spec.key)
                )
            with (directory / (spec.key + ".jsonl")).open() as stream:
                for line in stream:
                    row = json.loads(line)
                    i = row["rep"]
                    if i in values or i % SHARDS[slug] != j or row["seed"] != spec.seed(i):
                        raise ValueError(f"Wrong key {spec.key} {i}")
                    values[i] = row["data"]
        if set(values) != set(range(spec.count)):
            raise ValueError(f"Incomplete {spec.key}")
        groups[spec] = [values[i] for i in range(spec.count)]
    records = pd.concat(failures, ignore_index=True) if failures else pd.DataFrame()
    artifacts = summarize(groups, records, RECORDS[slug], scenarios)
    for name, table in artifacts.items():
        if name.endswith(".parquet"):
            manifest.write_rows(table, root / name)
        else:
            manifest.write_csv(table, root / name)
    with manifest.merged_shards(runtimes):
        manifest.write_manifest(
            root / "manifest.json",
            replace(RECORDS[slug], artifacts=root),
            [root / name for name in artifacts],
            configuration={"revision": 20, "fit_sets": meta["cells"]},
        )
    if not artifacts["gates.csv"].passed.dropna().astype(bool).all():
        raise SystemExit("Red gate. Diagnose on these draws before proceeding.")


def main(study: str | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    if study is None:
        parser.add_argument("slug", choices=RECORDS)
    parser.add_argument("output", type=Path)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--smoke", action="store_true")
    mode.add_argument("--shard", type=int)
    mode.add_argument("--collect", action="store_true")
    parser.add_argument("--cell", action="append")
    parser.add_argument("--jobs", type=int, choices=range(1, 5), default=1)
    args = parser.parse_args()
    slug = study or args.slug
    print(cleverly.__file__, flush=True)
    if not Path(cleverly.__file__).resolve().is_relative_to(Path.cwd() / "src"):
        raise RuntimeError("Check the import path")
    if args.cell and set(args.cell) - {x.key for x in cells(slug)}:
        parser.error("Unknown smoke group")
    if args.cell and not args.smoke:
        parser.error("Cell selection is only available in smoke mode")
    root = args.output / slug
    if args.collect:
        collect(root, slug)
        return
    if not args.smoke and not 0 <= args.shard < SHARDS[slug]:
        parser.error("Shard out of range")
    directory = root / ("smoke" if args.smoke else str(args.shard))
    directory.mkdir(parents=True, exist_ok=True)
    meta = identity(slug, args.smoke)
    if not args.smoke and meta["runtime"]["cleverly_worktree_clean"] is not True:
        raise ValueError("Run the reviewed declaration from a clean worktree")
    path = directory / "manifest.json"
    if path.exists() and json.loads(path.read_text()) != meta:
        raise ValueError("Changed inputs. Use a fresh checkpoint directory.")
    manifest.write_lines(path, json.dumps(meta, indent=2) + "\n")
    for spec in cells(slug):
        if args.cell and spec.key not in args.cell:
            continue
        ids = range(2) if args.smoke else range(args.shard, spec.count, SHARDS[slug])
        execute(spec, directory, ids, args.smoke, args.jobs)


if __name__ == "__main__":
    main()
