"""A declared run whose primary loop splits across machines by replicate, then merges.

The form of ``tests/canonical/continuous_time_longitudinal/regenerate.py``, for any study whose
runner declares ``shard_keys(replicates, shard)`` (the ``(cell, replicate)`` keys of shard
``(i, k)``, every replicate ``r`` with ``r % k == i - 1`` of every cell) and
``draw_and_fit(..., shard=)``.  ``continuous-survival-early-interval``, ``continuous-time-survival``
and both ``continuous-survival-bootstrap`` records use it.

A study whose property phase costs a share of the run worth splitting declares two hooks in its
property module: ``shard_checkpoints(shard)``, the checkpoint of every property key of shard
``(i, k)`` (or of the run, for ``None``) under a checkpoint root, and ``fit_shard(shard,
n_jobs=)``, which fits them.  A declared shard then fits its property keys after its primary
keys, under the recording the driver's property phase opens, so the checkpoints sit where the
merged run looks for them; a merge requires them too.  A smoke shard fits no property key, as a
smoke run does not.

``--shard i/k`` fits shard ``i`` of ``k`` into its own ``--output``: the shard's checkpoints, its
rows, its failure records, ``run.log`` and ``shard.json`` (the shard, its resume key and commit,
the machine, each invocation's runtime, whether every key is fitted).  It keeps the declared
guards (a clean pushed tree, every thread variable 1) and copies nothing into the repository.  A
stopped shard resumes when run again into the same ``--output``.  ``--merge D1 ... Dk`` refuses
unless every shard is complete, at this commit and resume key, and the shards hold every key
exactly once. One later commit is allowed (:func:`policy_change`): the one that moves the study
from ``gated`` to ``reporting`` after a red cell was diagnosed, which changes no fit. The merge
joins their checkpoints in the scratch the shared driver keys by the run and runs the declared
run from them, which fits nothing and publishes as an unsharded run does, the manifest adding
``generated_with.shards``. A replicate's seed is a function of its key, so the split changes no
row.
With neither flag the run is the plain declared run of
:func:`tests.canonical.declared_run.run`.
"""

from __future__ import annotations

import argparse
import dataclasses
import datetime
import json
import platform
import re
import shutil
import sys
import time
from collections.abc import Callable, Sequence
from pathlib import Path
from types import ModuleType
from typing import Any

from tests.canonical import regenerate as driver
from tests.canonical.declared_run import outside, run, thread_refusals
from tests.diagnostics.rm18_shared import refusals, run_log
from tests.parallel import available_cores
from tests.studies.evidence import replication
from tests.studies.evidence.manifest import merged_shards, write_csv
from tests.studies.evidence.registry import ROOT, StudyRecord

#: The flags a declared run takes.
FLAGS = ("--output", "--jobs", "--fresh", "--shard", "--merge")
#: What a shard writes into its ``--output``, and nothing else.
SHARD_FILE = "shard.json"
SHARD_ROWS = "rows.csv.gz"
SHARD_FAILURES = "failures.csv"
SHARD_CHECKPOINTS = "checkpoints"
SHARD_OUTPUTS = (SHARD_FILE, SHARD_ROWS, SHARD_FAILURES, SHARD_CHECKPOINTS, "run.log")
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
    path.write_text(json.dumps(value, indent=1, sort_keys=True) + "\n", encoding="utf-8")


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
    if name == "tests/diagnostics/rm18_shared.py":  # this driver's own guards
        return False
    if name == "tests/tiers.py":
        return True
    if name.startswith("tests/canonical/"):
        return not name.endswith(".py") or name == "tests/canonical/primary_shards.py"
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


@dataclasses.dataclass(frozen=True)
class PrimaryShards:
    """The sharded declared run of one study.

    Parameters
    ----------
    study : module
        The study's runner, with ``STUDY``, ``PRIMARY_REPLICATES``, ``PRIMARY_N``,
        ``shard_keys`` and ``draw_and_fit(..., shard=)``.
    properties : module
        The study's property module, as :func:`tests.canonical.declared_run.run` takes it.
    here : pathlib.Path
        The study's canonical directory.
    refuse_undeclared : callable
        The study's pilot guard, called with the remaining arguments before a declared run.
    """

    study: ModuleType
    properties: ModuleType
    here: Path
    refuse_undeclared: Callable[[Sequence[str]], None]

    # ------------------------------------------------------------------ the run's key

    def run_record(self, replicates: int, n: int) -> StudyRecord:
        """The record a run at ``replicates`` and ``n`` declares, as the shared driver builds it."""
        base = self.study.STUDY
        return dataclasses.replace(
            base, replicates=replicates, n=n, scenario_n=driver._declared_sizes(base, n)
        )

    def run_key(self, replicates: int, n: int) -> dict[str, Any]:
        """The shared driver's resume key of a run."""
        return driver.run_key(
            self.run_record(replicates, n), driver.reference_environment(self.study)
        )

    def run_scratch(self, key: dict[str, Any]) -> Path:
        """The scratch directory the shared driver keys by ``key``."""
        return driver.runs_root() / self.study.STUDY.slug / driver.digest(key)[:12]

    @property
    def sharded_properties(self) -> bool:
        """Whether the property module splits its phase by shard (``shard_checkpoints``)."""
        return hasattr(self.properties, "shard_checkpoints")

    def checkpoint_files(
        self, replicates: int, shard: tuple[int, int] | None, *, properties: bool = False
    ) -> list[Path]:
        """The checkpoint of every key of the run or of one shard, under a checkpoint root.

        ``properties`` adds the property phase's keys when the property module splits its phase,
        as a declared run's shards fit them.
        """
        implementation = self.study.STUDY.implementation
        primary = [
            replication.checkpoint_file(implementation, PRIMARY_LABEL, cell, replicate)
            for cell, replicate in self.study.shard_keys(replicates, shard)
        ]
        if properties and self.sharded_properties:
            return [*primary, *self.properties.shard_checkpoints(shard)]
        return primary

    # --------------------------------------------------------------------- arguments

    def _arguments(self, argv: Sequence[str], smoke: bool) -> argparse.Namespace:
        parser = argparse.ArgumentParser(add_help=False)
        parser.add_argument("--output", type=Path, default=None)
        parser.add_argument("--jobs", type=int, default=available_cores())
        parser.add_argument("--fresh", action="store_true")
        if smoke:
            parser.add_argument("--replicates", type=int)
            parser.add_argument("--n", type=int, default=self.study.PRIMARY_N)
            parser.add_argument("--allow-failures", action="store_true")
        known, unknown = parser.parse_known_args(list(argv))
        if unknown:
            raise SystemExit(
                f"refused: a declared run takes {', '.join(FLAGS)} only, not {unknown}"
            )
        if known.output is None:
            raise SystemExit("refused: a run needs a scratch --output outside the repository")
        if not smoke:
            known.replicates = self.study.PRIMARY_REPLICATES
            known.n = self.study.PRIMARY_N
        elif known.replicates == self.study.PRIMARY_REPLICATES:
            raise SystemExit(
                "refused: a declared run passes no --replicates, and a smoke run passes a count "
                f"other than the declared {self.study.PRIMARY_REPLICATES}"
            )
        known.declared = not smoke
        return known

    @staticmethod
    def _guard(smoke: bool) -> None:
        """The declared run's guards (rule R6): a clean pushed tree and every thread variable 1."""
        if smoke:
            return
        refused = refusals(False) + thread_refusals()
        if refused:
            raise SystemExit("refused:\n  " + "\n  ".join(refused))

    # ------------------------------------------------------------------------ a shard

    def shard_run(self, shard: tuple[int, int], argv: Sequence[str], *, smoke: bool) -> None:
        """Fit one shard's keys into its own ``--output``; copy nothing into the repository."""
        known = self._arguments(argv, smoke)
        output = outside(known.output, "smoke" if smoke else "declared")
        self._guard(smoke)
        key = self.run_key(known.replicates, known.n)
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
        # A smoke run skips the property phase, so a smoke shard fits no property key.
        properties = known.declared and self.sharded_properties
        expected = self.checkpoint_files(known.replicates, shard, properties=properties)
        record = {
            "slug": self.study.STUDY.slug,
            "shard": label,
            "index": shard[0],
            "total": shard[1],
            "replicates": known.replicates,
            "n": known.n,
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
        title = f"{self.study.STUDY.slug} shard {label}"
        print(f"shard {label}: {len(expected)} keys into {output}", flush=True)
        with (
            run_log(output, title, argv=list(sys.argv)),
            replication.checkpoints(output / SHARD_CHECKPOINTS),
        ):
            result = self.study.draw_and_fit(
                replicates=known.replicates, n=known.n, n_jobs=known.jobs, shard=shard
            )
            write_csv(result.rows, output / SHARD_ROWS, compression={"method": "gzip", "mtime": 0})
            (output / SHARD_FAILURES).unlink(missing_ok=True)
            if result.failures is not None:
                write_csv(result.failures, output / SHARD_FAILURES)
            if properties:
                self._property_shard(shard, known.jobs)
        runs.append({"started": started, "seconds": round(time.perf_counter() - clock, 1)})
        missing = [path for path in expected if not (output / SHARD_CHECKPOINTS / path).exists()]
        record.update(
            complete=not missing,
            runs=runs,
            seconds=round(sum(entry["seconds"] for entry in runs), 1),
        )
        _write_json(stamp, record)
        print(f"shard {label} wrote {output}; complete: {not missing}", flush=True)

    def _property_shard(self, shard: tuple[int, int], jobs: int) -> None:
        """Fit the shard's property keys as the driver's property phase would fit them.

        The driver opens :func:`replication.recording` for the record's implementation around
        its property phase, which names the checkpoints; the shard opens the same.  A recorded
        failure is kept in its key's checkpoint, and the merged run publishes it.
        """
        with replication.recording(
            self.study.STUDY.implementation, witness=self.properties.PROPERTY_WITNESS
        ) as recorded:
            self.properties.fit_shard(shard, n_jobs=jobs)
        lost = recorded.failures
        if lost is not None:
            print(f"shard property phase recorded {len(lost)} failures", flush=True)

    # ------------------------------------------------------------------------ the merge

    def _gated_key(self, key: dict[str, Any], head: str) -> dict[str, Any]:
        """``key`` as commit ``head`` gave it, when the study was still ``gated``."""
        record = self.run_record(key["replicates"], key["n"])
        gated = dataclasses.replace(record, publication_policy="gated")
        return {
            **key,
            "declaration": driver.declaration_hash(gated),
            "git": {**key["git"], "head": head},
        }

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
            reasons = policy_change(self.study.STUDY, heads[0], key["git"]["head"])
            if not reasons:
                accepted = self._gated_key(key, heads[0])
        if len(heads) > 1:
            out.append(f"the shards ran at different commits: {heads}")
        if accepted["git"]["head"] not in heads:
            out.append(f"the shards ran at {heads}, and this merge runs at {key['git']['head']}")
            out += reasons
        for directory, record in zip(directories, records, strict=True):
            if record["key"] != driver.digest(accepted):
                fields = sorted(
                    name
                    for name in {*record["run_key"], *driver.canonical(accepted)}
                    if record["run_key"].get(name) != driver.canonical(accepted).get(name)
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
            shard = (int(record["index"]), total)
            for path in self.checkpoint_files(replicates, shard, properties=declared):
                source = directory / SHARD_CHECKPOINTS / path
                if not source.exists():
                    out.append(
                        f"shard {record['shard']} in {directory} misses the checkpoint {path}"
                    )
                    break
                held[path] = source
        every = self.checkpoint_files(replicates, None, properties=declared)
        if not out and set(held) != set(every):
            out.append(f"the shards hold {len(held)} of the run's {len(every)} keys")
        return out

    def merge_run(self, directories: Sequence[Path], argv: Sequence[str], *, smoke: bool) -> None:
        """Build the one record from complete shards, as an unsharded run writes it."""
        known = self._arguments(argv, smoke)
        self._guard(smoke)
        key = self.run_key(known.replicates, known.n)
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
            for path in self.checkpoint_files(known.replicates, shard, properties=known.declared):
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
        machines = {json.dumps(record["machine"], sort_keys=True) for record in records}
        if len(machines) > 1:
            # Not refused: rounding can differ between CPU generations, so the merged rows may
            # not equal an unsharded run's on one machine.
            print(
                "warning: the shards ran on different machines: "
                + "; ".join(f"{record['shard']}: {record['machine']}" for record in records),
                file=sys.stderr,
                flush=True,
            )
        print(f"merging {len(records)} shards through {scratch}", flush=True)
        forwarded = [argument for argument in argv if argument != "--fresh"]
        sys.argv = [sys.argv[0], *forwarded]
        with merged_shards(shards):
            run(self.study, self.properties, here=self.here)

    # -------------------------------------------------------------------------- main

    def main(self, argv: Sequence[str]) -> None:
        """A declared run, one shard of it (``--shard i/k``), or the merge of its shards."""
        parser = argparse.ArgumentParser(add_help=False)
        parser.add_argument("--shard", default=None)
        parser.add_argument("--merge", nargs="+", type=Path, default=None)
        known, rest = parser.parse_known_args(list(argv))
        smoke = any(argument.startswith("--replicates") for argument in rest)
        if known.shard is not None and known.merge is not None:
            raise SystemExit("refused: a run is a shard or a merge, not both")
        if not smoke:
            self._arguments(rest, smoke=False)
            self.refuse_undeclared(rest)
        if known.shard is not None:
            self.shard_run(parse_shard(known.shard), rest, smoke=smoke)
        elif known.merge is not None:
            self.merge_run(known.merge, rest, smoke=smoke)
        else:
            sys.argv = [sys.argv[0], *rest]
            run(self.study, self.properties, here=self.here)
