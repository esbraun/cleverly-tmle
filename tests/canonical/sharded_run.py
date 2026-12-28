"""A declared run split across machines by shard, then merged into one record.

The form of ``tests/canonical/adaptive_iptw_repeats/regenerate.py``, for any study whose
property module declares ``shard_payloads``, ``generate_shard_rows`` and ``shard_checkpoints``
and whose runner declares ``draw_and_fit``, ``PRIMARY_REPLICATES``, ``PRIMARY_N`` and
``PRIMARY_SCENARIO``, or ``PRIMARY_SCENARIOS`` for a primary of several scenarios.
``blip-projection``, its ladder and ``ovb-limit-default-level`` use it.

``--shard i/k`` fits shard ``i`` of ``k`` (the property module says which keys); the last shard
also fits the primary.  A shard keeps the declared guards (a clean pushed tree, every thread
variable 1), writes its checkpoints, ``run.log`` and ``shard.json`` (the shard, its resume key
and commit, the machine, each invocation's runtime, whether every key is fitted) into its own
``--output``, and copies nothing into the study directory.  A stopped shard resumes when run
again into the same ``--output``.  ``--merge D1 ... Dk`` refuses unless every shard is
complete, every shard ran at this commit under this run's resume key, and the shards hold every
key exactly once.  One later commit is allowed (:func:`policy_change`): the one that moves the study
from ``gated`` to ``reporting`` after a red cell was diagnosed, which changes no fit.  It then joins their checkpoints in the scratch the shared driver keys by the
run and runs the declared run from them, which fits nothing and publishes as an unsharded run
does, the manifest adding ``generated_with.shards``.  A key's seeds are a function of the key
alone, so the split changes no row.  With no ``--shard`` or ``--merge`` the run is the plain
declared run of :func:`tests.canonical.declared_run.run`, which checkpoints and resumes in the
shared driver's scratch.  A smoke passes ``--replicates`` other than the declared count; its
shards cap every property cell at that count and its merge skips the property phase.
"""

from __future__ import annotations

import argparse
import dataclasses
import datetime
import json
import os
import platform
import re
import shutil
import sys
import time
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from types import ModuleType
from typing import Any

from tests.canonical import regenerate as driver
from tests.canonical.declared_run import outside, run, thread_refusals
from tests.diagnostics.rm18_shared import refusals, run_log
from tests.parallel import available_cores
from tests.studies.evidence import replication
from tests.studies.evidence.manifest import merged_shards
from tests.studies.evidence.registry import ROOT, StudyRecord

#: The flags a declared run takes.
FLAGS = ("--output", "--jobs", "--fresh", "--shard", "--merge")
#: What a shard writes into its ``--output``, and nothing else.
SHARD_FILE = "shard.json"
SHARD_CHECKPOINTS = "checkpoints"
SHARD_OUTPUTS = (SHARD_FILE, SHARD_CHECKPOINTS, "run.log")
#: The checkpoint label of the primary loop (``replication.fit_primary``).
PRIMARY_LABEL = "primary"


def parse_shard(text: str) -> tuple[int, int]:
    """``(index, total)`` of ``--shard i/k``, with ``k`` at least 2."""
    match = re.fullmatch(r"([0-9]+)/([0-9]+)", text)
    if match is None:
        raise SystemExit(f"refused: --shard takes i/k, such as 1/4, not {text!r}")
    index, total = int(match.group(1)), int(match.group(2))
    if total < 2 or not 1 <= index <= total:
        raise SystemExit(f"refused: --shard {text} is not one of 1/k to k/k with k of 2 or more")
    return index, total


def machine() -> dict[str, Any]:
    """The CPU model and the BLAS kernel this process runs, which the resume key does not hold."""
    import numpy  # noqa: F401  (loads the BLAS that threadpoolctl reports)
    from threadpoolctl import threadpool_info

    cpu = platform.processor() or platform.machine()
    cpuinfo = Path("/proc/cpuinfo")
    if cpuinfo.exists():
        for line in cpuinfo.read_text(encoding="utf-8", errors="replace").splitlines():
            if line.startswith("model name"):
                cpu = line.split(":", 1)[1].strip()
                break
    blas = sorted(
        " ".join(
            str(part)
            for part in (info["internal_api"], info["version"], info.get("architecture"))
            if part
        )
        for info in threadpool_info()
        if info["user_api"] == "blas"
    )
    return {"cpu": cpu, "blas": blas}


def _write_json(path: Path, value: dict[str, Any]) -> None:
    temporary = path.with_name(f".{path.name}.tmp")
    temporary.write_text(json.dumps(value, indent=1, sort_keys=True) + "\n", encoding="utf-8")
    os.replace(temporary, path)


def _shard_record(directory: Path) -> dict[str, Any]:
    stamp = directory / SHARD_FILE
    if not stamp.exists():
        raise SystemExit(f"refused: {directory} holds no {SHARD_FILE}; it is not a shard's output")
    return dict(json.loads(stamp.read_text(encoding="utf-8")))


def _text_at(commit: str, name: str) -> str:
    return driver._git_bytes("show", f"{commit}:{name}").decode("utf-8")


def _unread(record: StudyRecord, name: str) -> bool:
    """Whether no fit of the study reads the file: a document, a test, or another study's record."""
    own = record.artifacts.relative_to(ROOT).as_posix()
    if name in record.modules or name.startswith(f"{own}/"):
        return False
    if name.startswith("tests/canonical/"):
        return not name.endswith(".py") or name == "tests/canonical/sharded_run.py"
    return name.startswith(("docs/", "tests/unit/", "tests/diagnostics/"))


def policy_change(record: StudyRecord, head: str, merge: str) -> list[str]:
    """Why commit ``merge`` is not ``head`` with the study moved from ``gated`` to ``reporting``.

    A red cell without a defect is published under ``reporting`` (the red-cell rule of
    ``docs/development/method-benchmarking.md``), and the policy is part of the declaration.  The
    policy enters no fit, so the shards stay the evidence, provided nothing that a fit reads moved
    with it.  In the runner module only the policy's one word may differ.  Outside it, only files
    that no fit reads may differ (:func:`_unread`).  The other direction would drop a verdict, and it
    is refused.
    """
    if record.publication_policy != "reporting":
        return [f"{record.slug} is not under the reporting policy"]
    runner = str(record.runner_module).replace(".", "/") + ".py"
    names = driver._git_bytes("diff", "--name-only", "--no-renames", head, merge).decode()
    moved = [name for name in names.splitlines() if name != runner and not _unread(record, name)]
    if moved:
        return [f"{', '.join(moved[:5])} changed between {head} and {merge}"]
    old, new = 'publication_policy="gated"', 'publication_policy="reporting"'
    before, after = _text_at(head, runner), _text_at(merge, runner)
    if before.count(old) != 1 or before.replace(old, new) != after:
        return [f"{runner} changed by more than its policy between {head} and {merge}"]
    return []


@dataclass(frozen=True)
class ShardedRun:
    """One study's declared run, its shards and their merge."""

    study: ModuleType
    properties: ModuleType
    here: Path

    @property
    def record(self) -> StudyRecord:
        return self.study.STUDY

    @property
    def primary_scenarios(self) -> tuple[str, ...]:
        """The scenarios of the primary loop: the study's list, or its one scenario."""
        several = getattr(self.study, "PRIMARY_SCENARIOS", None)
        return (self.study.PRIMARY_SCENARIO,) if several is None else tuple(several)

    def run_record(self, replicates: int) -> StudyRecord:
        """The record a run at ``replicates`` declares, as the shared driver builds it."""
        base = self.record
        return dataclasses.replace(
            base, replicates=replicates, n=base.n, scenario_n=driver._declared_sizes(base, base.n)
        )

    def run_key(self, replicates: int) -> dict[str, Any]:
        """The shared driver's resume key: declaration, commit, tree, sizes and versions."""
        return driver.run_key(self.run_record(replicates), driver.reference_environment(self.study))

    def run_scratch(self, key: dict[str, Any]) -> Path:
        """The scratch directory the shared driver keys by ``key``, where its checkpoints sit."""
        return driver.runs_root() / self.record.slug / driver.digest(key)[:12]

    def budget(self, replicates: int) -> int | None:
        """The property cap of a run: none at the declared count, the smoke's count otherwise."""
        return None if replicates == self.study.PRIMARY_REPLICATES else replicates

    def checkpoint_files(self, replicates: int, shard: tuple[int, int] | None) -> list[Path]:
        """The checkpoint of every key of the run or of one shard, under a checkpoint root."""
        implementation = self.record.implementation
        files = [
            replication.checkpoint_file(implementation, label, cell, replicate)
            for label, cell, replicate in self.properties.shard_checkpoints(
                shard, self.budget(replicates)
            )
        ]
        if shard is None or shard[0] == shard[1]:
            files += [
                replication.checkpoint_file(implementation, PRIMARY_LABEL, scenario, replicate)
                for scenario in self.primary_scenarios
                for replicate in range(replicates)
            ]
        return files

    def _arguments(self, argv: Sequence[str], smoke: bool) -> argparse.Namespace:
        parser = argparse.ArgumentParser(add_help=False)
        parser.add_argument("--output", type=Path, default=None)
        parser.add_argument("--jobs", type=int, default=available_cores())
        parser.add_argument("--fresh", action="store_true")
        if smoke:
            parser.add_argument("--replicates", type=int)
        known, unknown = parser.parse_known_args(list(argv))
        if unknown:
            raise SystemExit(
                f"refused: a declared run takes {', '.join(FLAGS)} only, not {unknown}"
            )
        if known.output is None:
            raise SystemExit("refused: a run needs a scratch --output outside the repository")
        declared = self.study.PRIMARY_REPLICATES
        if not smoke:
            known.replicates = declared
        elif known.replicates == declared:
            raise SystemExit(
                "refused: a declared run passes no --replicates, and a smoke run passes a count "
                f"other than the declared {declared}"
            )
        known.declared = not smoke
        return known

    @staticmethod
    def _guard(smoke: bool) -> None:
        if smoke:
            return
        refused = refusals(False) + thread_refusals()
        if refused:
            raise SystemExit("refused:\n  " + "\n  ".join(refused))

    def shard_run(self, shard: tuple[int, int], argv: Sequence[str], *, smoke: bool) -> None:
        """Fit one shard's keys into its own ``--output``; copy nothing into the repository."""
        known = self._arguments(argv, smoke)
        output = outside(known.output, "smoke" if smoke else "declared")
        self._guard(smoke)
        key = self.run_key(known.replicates)
        label = f"{shard[0]}/{shard[1]}"
        stamp = output / SHARD_FILE
        if known.fresh and output.exists():
            for name in SHARD_OUTPUTS:
                path = output / name
                if path.is_dir():
                    shutil.rmtree(path)
                else:
                    path.unlink(missing_ok=True)
        held = sorted(path.name for path in output.iterdir()) if output.exists() else []
        runs: list[dict[str, Any]] = []
        if held:
            strangers = sorted(set(held) - set(SHARD_OUTPUTS))
            if strangers or not stamp.exists():
                raise SystemExit(
                    f"refused: the shard's --output {output} holds {strangers or held}"
                )
            written = json.loads(stamp.read_text(encoding="utf-8"))
            if written["shard"] != label or written["key"] != driver.digest(key):
                raise SystemExit(
                    f"refused: {output} holds shard {written['shard']} at commit "
                    f"{written['head']} under another resume key; pass --fresh to discard it"
                )
            runs = list(written["runs"])
        output.mkdir(parents=True, exist_ok=True)
        expected = self.checkpoint_files(known.replicates, shard)
        record = {
            "slug": self.record.slug,
            "shard": label,
            "index": shard[0],
            "total": shard[1],
            "replicates": known.replicates,
            "declared": known.declared,
            "head": key["git"]["head"],
            "key": driver.digest(key),
            "run_key": driver.canonical(key),
            "keys": len(expected),
            "machine": machine(),
            "complete": False,
            "runs": runs,
            "seconds": sum(entry["seconds"] for entry in runs),
        }
        _write_json(stamp, record)
        started = datetime.datetime.now(datetime.UTC).isoformat(timespec="seconds")
        clock = time.perf_counter()
        print(f"shard {label}: {len(expected)} keys into {output}", flush=True)
        with (
            run_log(output, f"{self.record.slug} shard {label}", argv=list(sys.argv)),
            replication.checkpoints(output / SHARD_CHECKPOINTS),
            replication.recording(
                self.record.implementation, witness=self.properties.PROPERTY_WITNESS
            ),
        ):
            self.properties.generate_shard_rows(
                shard, n_jobs=known.jobs, budget=self.budget(known.replicates)
            )
            if shard[0] == shard[1]:
                self.study.draw_and_fit(
                    replicates=known.replicates, n=self.study.PRIMARY_N, n_jobs=known.jobs
                )
        runs.append({"started": started, "seconds": round(time.perf_counter() - clock, 1)})
        missing = [path for path in expected if not (output / SHARD_CHECKPOINTS / path).exists()]
        record.update(
            complete=not missing,
            runs=runs,
            seconds=round(sum(entry["seconds"] for entry in runs), 1),
        )
        _write_json(stamp, record)
        print(f"shard {label} wrote {output}; complete: {not missing}", flush=True)

    def merge_refusals(
        self, directories: Sequence[Path], key: dict[str, Any], replicates: int, *, declared: bool
    ) -> list[str]:
        """Why the shards in ``directories`` do not make one run under ``key``, if they do not."""
        records = [_shard_record(directory) for directory in directories]
        out = []
        heads = sorted({record["head"] for record in records})
        accepted, reasons = key, []
        if len(heads) == 1 and heads[0] != key["git"]["head"]:
            # The key that the shards have if this commit moves the policy and nothing else.
            reasons = policy_change(self.record, heads[0], key["git"]["head"])
            if not reasons:
                gated = dataclasses.replace(self.run_record(replicates), publication_policy="gated")
                accepted = {
                    **key,
                    "declaration": driver.declaration_hash(gated),
                    "git": {**key["git"], "head": heads[0]},
                }
        if len(heads) > 1:
            out.append(f"the shards ran at different commits: {heads}")
        if accepted["git"]["head"] not in heads:
            out.append(f"the shards ran at {heads}, and this merge runs at {key['git']['head']}")
            out += reasons
        canonical = driver.canonical(accepted)
        for directory, record in zip(directories, records, strict=True):
            if record["key"] != driver.digest(accepted):
                fields = sorted(
                    name
                    for name in {*record["run_key"], *canonical}
                    if record["run_key"].get(name) != canonical.get(name)
                )
                out.append(
                    f"shard {record['shard']} in {directory} ran under another key: {fields}"
                )
            if not record["complete"]:
                out.append(f"shard {record['shard']} in {directory} is incomplete")
            if record["declared"] != declared:
                kind = "declared" if record["declared"] else "smoke"
                out.append(f"shard {record['shard']} in {directory} is a {kind} shard")
        totals = sorted({int(record["total"]) for record in records})
        if len(totals) > 1:
            out.append(f"the shards split the run in different ways: {totals}")
        total = totals[-1]
        indexes = [int(record["index"]) for record in records]
        doubled = sorted({index for index in indexes if indexes.count(index) > 1})
        if doubled:
            out.append(f"the shards overlap: shard {doubled} of {total} is given twice")
        gaps = sorted(set(range(1, total + 1)) - set(indexes))
        if gaps:
            out.append(f"the shards leave a gap: shard {gaps} of {total} is missing")
        if out:
            return out
        held: dict[Path, Path] = {}
        for directory, record in zip(directories, records, strict=True):
            for path in self.checkpoint_files(replicates, (int(record["index"]), total)):
                source = directory / SHARD_CHECKPOINTS / path
                if not source.exists():
                    out.append(
                        f"shard {record['shard']} in {directory} misses the checkpoint {path}"
                    )
                    break
                held[path] = source
        every = self.checkpoint_files(replicates, None)
        if not out and set(held) != set(every):
            out.append(f"the shards hold {len(held)} of the run's {len(every)} keys")
        return out

    def merge_run(self, directories: Sequence[Path], argv: Sequence[str], *, smoke: bool) -> None:
        """Build the one record from complete shards, as an unsharded run writes it."""
        known = self._arguments(argv, smoke)
        self._guard(smoke)
        key = self.run_key(known.replicates)
        reasons = self.merge_refusals(directories, key, known.replicates, declared=known.declared)
        if reasons:
            raise SystemExit("refused: " + "; ".join(reasons))
        scratch = self.run_scratch(key)
        if scratch.exists() and any(scratch.iterdir()):
            if not known.fresh:
                raise SystemExit(f"refused: the run's scratch {scratch} is not empty; pass --fresh")
            shutil.rmtree(scratch)
        scratch.mkdir(parents=True, exist_ok=True)
        driver._claim_scratch(scratch, key, fresh=False)
        root = scratch / driver.CHECKPOINTS
        held = sorted(
            ((_shard_record(path), path) for path in directories),
            key=lambda pair: pair[0]["index"],
        )
        for record, directory in held:
            shard = (int(record["index"]), int(record["total"]))
            for path in self.checkpoint_files(known.replicates, shard):
                target = root / path
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(directory / SHARD_CHECKPOINTS / path, target)
        records = [record for record, _ in held]
        shards = [
            {
                "shard": record["shard"],
                "commit": record["head"],
                "seconds": record["seconds"],
                "invocations": len(record["runs"]),
                "machine": record["machine"],
            }
            for record in records
        ]
        if len({json.dumps(record["machine"], sort_keys=True) for record in records}) > 1:
            # Not refused: rounding can differ between CPU generations.
            print(
                "warning: the shards ran on different machines: "
                + "; ".join(f"{record['shard']}: {record['machine']}" for record in records),
                file=sys.stderr,
                flush=True,
            )
        print(f"merging {len(records)} shards through {scratch}", flush=True)
        sys.argv = [sys.argv[0], *[argument for argument in argv if argument != "--fresh"]]
        with merged_shards(shards):
            run(self.study, self.properties, here=self.here)

    def main(self, argv: Sequence[str]) -> None:
        """A declared run, one shard of it (``--shard i/k``), or the merge of its shards."""
        parser = argparse.ArgumentParser(add_help=False)
        parser.add_argument("--shard", default=None)
        parser.add_argument("--merge", nargs="+", type=Path, default=None)
        known, rest = parser.parse_known_args(list(argv))
        smoke = any(argument.startswith("--replicates") for argument in rest)
        if known.shard is not None and known.merge is not None:
            raise SystemExit("refused: a run is a shard or a merge, not both")
        if known.shard is not None:
            self.shard_run(parse_shard(known.shard), rest, smoke=smoke)
        elif known.merge is not None:
            self.merge_run(known.merge, rest, smoke=smoke)
        else:
            sys.argv = [sys.argv[0], *rest]
            run(self.study, self.properties, here=self.here)
