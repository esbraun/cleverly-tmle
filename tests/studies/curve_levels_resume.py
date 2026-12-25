"""X316 recovery verifier. Run with -I from the pinned owner, never from V.

The part tree belongs to the frozen replay contract. Its sibling meta holds
the recovery context, cumulative receipts, decision ledger and disposition.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import os
import platform
import re
import subprocess
import sys
import tempfile
from collections.abc import Iterator
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass
from importlib.metadata import version
from pathlib import Path
from typing import Any

HEAD = "4332c5dfc7721a44a5da9f863219f77b1f2d248a"
BASE = "db5a9683934db995ba3cf55a94ab8915f22b5108"
P_SHA = "68d522b835a566acee35e4e4f0f0d823130490624ae91f01fe3755f03fb358d2"
TREES = {
    "smoke": "6719a962452d970e8d21dc0560bb7333ca057476",
    "census": "ffb443b058e9b34aa53018e64df35f911d4092a5",
}
SCRIPT = Path(__file__).resolve()
STUDIES = Path("tests/studies")
Record = dict[str, Any]
K = 6


def require(ok: bool, why: str) -> None:
    if not ok:
        raise ValueError(f"X316 recovery: {why}")


def digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def encode(obj: Any) -> bytes:
    return (json.dumps(obj, sort_keys=True, allow_nan=False, separators=(",", ":")) + "\n").encode()


def read(path: Path) -> bytes:
    require(path.is_file() and not path.is_symlink(), "missing or linked file")
    return path.read_bytes()


def publish(path: Path, data: bytes, *, verify: bool = False) -> None:
    """Resume after interruption by equality only. Never rewrite existing bytes."""
    if verify or path.exists() or path.is_symlink():
        require(read(path) == data, f"changed {path.name}")
        return
    with tempfile.TemporaryDirectory(dir=path.parent.parent.parent) as staging:
        temp = Path(staging) / "payload"
        with temp.open("xb") as dest:
            dest.write(data)
            dest.flush()
            os.fsync(dest.fileno())
        os.link(temp, path)


def git(root: Path, *args: str) -> bytes:
    return subprocess.check_output(["git", *args], cwd=root)


def load(path: Path) -> Any:
    spec = importlib.util.spec_from_file_location(path.stem, path)
    require(spec is not None and spec.loader is not None, "module spec")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def inherited(plans: Path) -> tuple[Record, Record]:
    """Read Git blobs, never a mutable checkpoint checkout or text conversion."""
    sources, raw = {}, {}
    for kind, pin in TREES.items():
        prefix = f"rows/X316/width-{kind}/"
        paths = git(plans, "ls-tree", "-r", "--name-only", pin, prefix).decode().splitlines()
        require(len(paths) == (6 if kind == "smoke" else 85), "historic inventory")
        files = {}
        for path in paths:
            rel = path.removeprefix(prefix)
            require(
                re.fullmatch(
                    r"(smoke-(base|head)-0001|shard-base-000[1-6])/(part\.json|\d{4}\.json\.gz)",
                    rel,
                )
                and rel not in raw,
                "historic path",
            )
            raw[rel] = git(plans, "cat-file", "blob", f"{pin}:{path}")
            files[path] = digest(raw[rel])
        sources[kind] = {"commit": pin, "files": files}
    return sources, raw


def sources_at(args: Any, p: Any) -> Record:
    """Pin all three checkouts, including selected owner and immutable evidence."""
    sources = {}
    for name, root, pin in (
        ("base", args.base, BASE),
        ("head", args.head, HEAD),
        ("verifier", SCRIPT.parents[2], args.verifier),
    ):
        p._checkout(root, pin)
        if name == "verifier":
            paths = [STUDIES / SCRIPT.name, STUDIES / "curve_levels_confidence.py"]
        else:
            paths = [
                Path("uv.lock"),
                STUDIES / "point_survival_properties.py",
                STUDIES / "point_survival_common.py",
                p.SOURCE / "manifest.json",
                *(p.SOURCE / f for f in p.HASHES),
            ]
            if name == "head":
                paths.extend(
                    STUDIES / f
                    for f in (
                        "curve_levels_replay.py",
                        "curve_levels_recount.py",
                        "longitudinal_width_counts.py",
                        "longitudinal_width_cells.csv",
                        "longitudinal_width_designs.csv",
                    )
                )
        files = {}
        for path in paths:
            data = read(root / path)
            require(
                data == git(root, "cat-file", "blob", f"{pin}:{path.as_posix()}"), "source bytes"
            )
            files[path.as_posix()] = digest(data)
        sources[name] = {"commit": pin, "files": files}
    require(digest(read(SCRIPT)) == args.sha256 and digest(read(p.SCRIPT)) == P_SHA, "driver pins")
    return sources


def environment(p: Any) -> Record:
    return {
        "python": platform.python_version(),
        "lock": digest(read(Path("uv.lock"))),
        "threads": {k: os.environ[k] for k in p.THREADS},
        **{k: version(k) for k in ("numpy", "pandas", "scipy", "scikit-learn", "pyarrow")},
    }


def origins() -> None:
    root = Path.cwd()
    for name, module in list(sys.modules.items()):
        package = name.split(".")[0]
        if package in {"tests", "cleverly"} and getattr(module, "__file__", None):
            require(
                Path(module.__file__)
                .resolve()
                .is_relative_to(root / ("src" if package == "cleverly" else "tests")),
                "foreign module",
            )


@dataclass
class Recovery:
    root: Path
    p: Any
    confidence: Any
    context: Record
    originals: list[Record]

    @property
    def parts(self) -> Path:
        return self.root / "parts"

    @property
    def meta(self) -> Path:
        return self.root / "meta"

    @property
    def anchor(self) -> str:
        return digest(encode(self.context))

    def layout(self) -> Iterator[tuple[str, str, int, str, range]]:
        for phase, count in (("smoke", 1), ("shard", K)):
            for side in self.p.SIDES:
                for j in range(1, count + 1):
                    yield phase, side, j, self.p._part(phase, side, j), self.p._ids(phase, j, K)

    def header(self, name: str, ids: range) -> Record:
        return {
            "name": name,
            "ids": list(ids),
            "declaration": self.context["declaration"],
            "environment": self.context["environment"],
        }

    def block(self, name: str, i: int, stamp: str, files: Record) -> tuple[Record, Record]:
        rel = f"{name}/{i:04d}.json.gz"
        path = self.parts / rel
        require(digest(read(path)) == files[rel], "capture bytes")
        block = self.p._load(path)
        require(
            self.p._json((block["part"], block["index"], block["seed"]))
            == self.p._json((stamp, i, self.p.seed(i))),
            "checkpoint key",
        )
        capture = block["capture"]
        require(capture["loss"] is None, "preserved failure")
        # The envelope binds the header. Check the content too, even on
        # a previously unreceipted suffix with a freshly computed envelope.
        widths = {1: 7, 2: 15, 3: 23 if "-base-" in name else 31}
        require(all(r["columns"] == widths[r["visit"]] for r in capture["catalog"]), "side width")
        checked = self.confidence.check(capture, self.originals[i])
        require(digest(read(path)) == files[rel], "changed during read")
        return capture, checked

    def inventory(self, *, final: bool = False, preparing: bool = False) -> tuple[Record, Record]:
        """Snapshot append-only parts. Later atomic publications belong to a later receipt."""
        require(
            set(self.root.iterdir()) == {self.parts, self.meta}
            and all(x.is_dir() and not x.is_symlink() for x in (self.parts, self.meta)),
            "root inventory",
        )
        require(read(self.meta / "context.json") == encode(self.context), "context drift")
        names = {x.name for x in self.parts.iterdir()}
        if final:
            names.discard("merge.json")
        files, stamps = {}, {}
        heads = 0
        base_complete = True
        for phase, side, _j, name, ids in self.layout():
            if phase == "shard" and side == "head":
                if name not in names and not final:
                    continue
                require(base_complete, "head ahead of base")
                heads += 1
            names.remove(name)
            directory = self.parts / name
            if (
                preparing
                and phase == "shard"
                and side == "head"
                and directory.is_dir()
                and not directory.is_symlink()
                and not any(directory.iterdir())
            ):
                # Interrupted between mkdir and atomic header publication.
                continue
            present = self.p._inventory(directory, ids, complete=final or phase == "smoke")
            if phase == "shard" and side == "base":
                base_complete &= len(present) == len(ids)
            if preparing and phase == "shard" and side == "head":
                require(not present, "head already started")
            header = self.header(name, ids)
            path = directory / "part.json"
            require(self.p._json(self.p._load(path)) == self.p._json(header), "header provenance")
            stamps[name] = digest(self.p._json(header))
            files[f"{name}/part.json"] = digest(read(path))
            for i in present:
                rel = f"{name}/{i:04d}.json.gz"
                files[rel] = digest(read(self.parts / rel))
        require(not names and (preparing or heads in (0, K)), "part set")
        require(self.context["inherited"].items() <= files.items(), "inherited bytes")
        return files, stamps

    def scan(
        self, files: Record, stamps: Record, *, final: bool = False, observe: Any = None
    ) -> tuple[Record, list[Record], list[Record]]:
        """Verify all archived and current decisions and all available pairs in ID order."""
        p = self.p
        output, hashes, decisions = [], [], []
        smoke = {}
        for phase, count in (("smoke", 2), ("shard", len(self.originals))):
            for i in range(count):
                pair = {}
                result = {"phase": phase, "index": i}
                for side in p.SIDES:
                    name = p._part(phase, side, 1 if phase == "smoke" else 1 + i % K)
                    rel = f"{name}/{i:04d}.json.gz"
                    if rel not in files:
                        require(not final and phase == "shard", "missing capture")
                        continue
                    value, checked = self.block(name, i, stamps[name], files)
                    if phase == "smoke":
                        smoke[side, i] = value
                    elif i < 2:
                        require(p._json(value) == p._json(smoke[side, i]), "serial smoke drift")
                    pair[side] = value
                    result[side] = checked
                    result[f"{side}_sha256"] = files[rel]
                    if final and phase == "shard":
                        hashes.append(digest(p._json(value)))
                if len(pair) == 2:
                    p._pair(pair["base"], pair["head"])
                    if final:
                        decisions.append(result)
                        if phase == "shard":
                            if observe is not None:
                                observe(i, pair)
                            output.append(
                                {
                                    "index": i,
                                    "seed": p.seed(i),
                                    **{k: p._project(v) for k, v in pair.items()},
                                }
                            )
        merged = {
            "declaration": self.context["declaration"],
            "environment": self.context["environment"],
            "parts": stamps,
            "capture_sha256": hashes,
            "projection_sha256": digest(p._json(output)),
        }
        return merged, output, decisions

    def chain(self, files: Record, *, final: bool = False) -> tuple[int, str | None, Record]:
        names = {f.name for f in self.meta.iterdir()}
        names.remove("context.json")
        if final:
            names -= {"ledger.json", "report.json", "final.json"}
        prior = None
        saved = {}
        for n in range(len(names)):
            name = f"{n:06d}.json"
            require(name in names, "receipt gap or extra metadata")
            data = read(self.meta / name)
            now = json.loads(data)["files"]
            require(saved.items() < now.items() <= files.items(), "receipt rollback or drift")
            if n == 0:
                require(now == self.context["inherited"], "first receipt")
            else:
                for _phase, _side, _j, part, ids in self.layout():
                    keys = [f"{part}/{i:04d}.json.gz" in now for i in ids]
                    require(
                        keys == sorted(keys, reverse=True)
                        and (not any(keys) or f"{part}/part.json" in now),
                        "receipt prefix",
                    )
            require(data == encode(self.receipt(n, prior, now)), "receipt chain")
            saved, prior = now, digest(data)
        return len(names), prior, saved

    def receipt(self, n: int, prior: str | None, files: Record) -> Record:
        return {
            "context_sha256": self.anchor,
            "number": n,
            "previous_sha256": prior,
            "files": files,
        }

    def checkpoint(self, *, initial: bool = False) -> None:
        files, stamps = self.inventory()
        n, prior, saved = self.chain(files)
        require((n == 0) == initial, "initial receipt")
        self.scan(files, stamps)
        if files != saved:
            if initial:
                require(files == self.context["inherited"], "unexpected initial bytes")
            data = encode(self.receipt(n, prior, files))
            publish(self.meta / f"{n:06d}.json", data)
            prior = digest(data)
            n += 1
        print(f"receipt {n - 1:06d} {prior}", flush=True)

    def initialize(self, raw: Record) -> None:
        require(not (self.meta / "000000.json").exists(), "already initialized")
        self.root.mkdir(parents=True, exist_ok=True)
        for d in (self.parts, self.meta):
            require(not d.is_symlink(), "linked root")
            d.mkdir(exist_ok=True)
        publish(self.meta / "context.json", encode(self.context))
        for key, data in raw.items():
            path = self.parts / key
            require(not path.parent.is_symlink(), "linked historic part")
            path.parent.mkdir(exist_ok=True)
            publish(path, data)
        self.checkpoint(initial=True)

    def prepare(self) -> None:
        files, stamps = self.inventory(preparing=True)
        _, _, saved = self.chain(files)
        require(
            saved == {k: v for k, v in files.items() if not k.startswith("shard-head-")}
            or saved == files,
            "unreceipted base",
        )
        self.scan(files, stamps)
        for phase, side, _j, name, ids in self.layout():
            if phase == "shard" and side == "base":
                self.p._inventory(self.parts / name, ids, complete=True)
            if phase == "shard" and side == "head" and name not in stamps:
                path = self.parts / name
                path.mkdir(exist_ok=True)
                self.p._write(path / "part.json", self.header(name, ids))
        self.checkpoint()

    @contextmanager
    def admission(self, name: str, ids: range) -> Iterator[tuple[Record, Record, list[int]]]:
        """A visible peer lock must belong to an already verified writer.

        Enter the snapshot first. On failure unwind the provisional lock
        before leaving the snapshot. Only successful admission transfers
        the lock to the writer for its full remaining lifetime.
        """
        directory = self.parts / name
        with snapshot_lock(self.parts, exclusive=True), ExitStack() as provisional:
            provisional.enter_context(locked(directory, exclusive=True, wait=False))
            files, stamps = self.inventory()
            _, _, saved = self.chain(files)
            require(
                saved
                and all(
                    k in saved for k in files if k.startswith(name + "/") or k.endswith("part.json")
                ),
                "receipt required before resuming shard",
            )
            # Only currently active peer shards may have unpublished suffixes.
            for peer in {key.split("/")[0] for key in files.keys() - saved.keys()}:
                try:
                    with locked(self.parts / peer, exclusive=True, wait=False):
                        raise ValueError("receipt required for recovered suffix")
                except BlockingIOError:
                    pass
            present = self.p._inventory(directory, ids, complete=False)
            self.scan(files, stamps)
            lease = provisional.pop_all()
        with lease:
            yield files, stamps, present

    def worker(self, owner: Any, side: str, j: int) -> None:
        p = self.p
        ids = p._ids("shard", j, K)
        name = p._part("shard", side, j)
        directory = self.parts / name
        with self.admission(name, ids) as (files, stamps, present):
            for i in ids[len(present) :]:
                dest = directory / f"{i:04d}.json.gz"
                identity = {"part": stamps[name], "index": i, "seed": p.seed(i)}
                with snapshot_lock(self.parts, exclusive=False):
                    require(not dest.exists() and not dest.is_symlink(), "duplicate draw")
                    with p._checkpoint(dest, identity) as log:
                        log.update(p._capture(owner, i, side, log))
                    rel = f"{name}/{dest.name}"
                    files[rel] = digest(read(dest))
                    value, _ = self.block(name, i, stamps[name], files)
                    if side == "head":
                        other = p._part("shard", "base", j)
                        base, _ = self.block(other, i, stamps[other], files)
                        p._pair(base, value)
                    if i < 2:
                        smoke = p._part("smoke", side, 1)
                        serial, _ = self.block(smoke, i, stamps[smoke], files)
                        require(p._json(value) == p._json(serial), "serial smoke drift")
                print(name, i, flush=True)

    def complete(self, observe: Any = None) -> tuple[Record, list[Record], list[Record], str]:
        files, stamps = self.inventory(final=True)
        _, prior, saved = self.chain(files, final=True)
        require(files == saved and prior is not None, "final receipt required")
        merged, output, decisions = self.scan(files, stamps, final=True, observe=observe)
        return merged, output, decisions, prior

    def finish(self, c: Any, tables: Record, *, verify: bool) -> list[str]:
        """Read twice as in C.main. Existing products can only form an exact prefix."""
        paths = (
            self.parts / "merge.json",
            self.meta / "ledger.json",
            self.meta / "report.json",
            self.meta / "final.json",
        )
        found = [path.exists() or path.is_symlink() for path in paths]
        require(found == sorted(found, reverse=True) and (not verify or all(found)), "output gap")
        merged, rows, decisions, prior = self.complete()
        if not found[0]:
            self.p._write(paths[0], merged)
        require(self.p._json(self.p._load(paths[0])) == self.p._json(merged), "merge drift")
        ledger = encode(self.confidence.ledger(decisions))
        publish(paths[1], ledger, verify=verify)
        report = c.audit(rows)
        views = []

        def observe(i: int, pair: Record) -> None:
            require(i == len(views), "view order")
            views.append(
                c._compare_views(pair, report["proposal"]["additions"], report["ledger"][i])
            )

        second = self.complete(observe)
        require(
            encode(second) == encode((merged, rows, decisions, prior)) and len(views) == c.N,
            "verified census changed",
        )
        for row, diff in zip(report["ledger"], views, strict=True):
            row["views"] = diff
        data = c._json({**report, "tables_sha256": tables})
        publish(paths[2], data, verify=verify)
        final = {
            "context_sha256": self.anchor,
            "receipt_sha256": prior,
            "merge_sha256": digest(read(paths[0])),
            "ledger_sha256": digest(ledger),
            "report_sha256": digest(data),
            "blockers": report["blockers"],
        }
        publish(paths[3], encode(final), verify=verify)
        return report["blockers"]


@contextmanager
def locked(directory: Path, *, exclusive: bool, wait: bool = True) -> Iterator[None]:
    """Directory locks on the launcher VM leave no files inside the exact inventory."""
    import fcntl

    fd = os.open(directory, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
    try:
        flags = fcntl.LOCK_EX if exclusive else fcntl.LOCK_SH
        fcntl.flock(fd, flags if wait else flags | fcntl.LOCK_NB)
        yield
    finally:
        os.close(fd)


@contextmanager
def snapshot_lock(parts: Path, *, exclusive: bool) -> Iterator[None]:
    """Drain active fits for a snapshot without competing with new publications."""
    with ExitStack() as stack:
        with locked(parts.parent, exclusive=True):
            stack.enter_context(locked(parts, exclusive=exclusive))
        yield


def table_hashes(c: Any) -> Record:
    hashes = {}
    for path in (c.counts.CELLS, c.counts.DESIGNS):
        data = git(Path.cwd(), "show", f"{BASE}:tests/studies/{path.name}")
        require(read(path) == data, "historical table drift")
        hashes[path.name] = digest(data)
    return hashes


def execute(args: Any) -> list[str]:
    work = args.action == "work"
    require(
        work == (args.side is not None and args.index is not None)
        and (work or (args.side is None and args.index is None)),
        "worker arguments",
    )
    selected = args.base if args.side == "base" else args.head
    roots = {args.base, args.head, SCRIPT.parents[2]}
    require(
        len(roots) == 3
        and Path.cwd() == selected
        and sys.flags.isolated
        and Path("/run/study-ready").is_file()
        and not any(args.root.is_relative_to(x) for x in (*roots, args.plans)),
        "isolated external launch",
    )
    driver = args.head / STUDIES / "curve_levels_replay.py"
    require(digest(read(driver)) == P_SHA and digest(read(SCRIPT)) == args.sha256, "driver bytes")
    p = load(driver)
    require(all(os.environ.get(key) == "1" for key in p.THREADS), "thread caps")
    sources = sources_at(args, p)
    confidence = load(SCRIPT.with_name("curve_levels_confidence.py"))
    declaration = p._declaration(HEAD, K)
    historical, raw = inherited(args.plans)
    context = {
        "schema": 2,
        "sources": {**sources, **historical},
        "environment": environment(p),
        "declaration": declaration,
        "inherited": {k: digest(v) for k, v in raw.items()},
    }
    originals = p._evidence(args.head)
    require(encode(originals) == encode(p._evidence(args.base)), "original records")
    recovery = Recovery(args.root, p, confidence, context, originals)
    sys.path[:0] = [str(selected), str(selected / "src")]
    from tests.studies import point_survival_properties as owner

    require(
        owner.ESTIMAND[p.LABEL] == p.TARGET
        and owner.THREE_ARMS == p.ARMS
        and encode(
            [list(key[0]) for key in owner._payloads(None) if key[0][:2] == (p.FAMILY, p.LABEL)]
        )
        == encode(declaration["keys"])
        and encode([owner._seed(p.FAMILY, p.LABEL, i) for i in range(p.R)])
        == encode(declaration["seeds"]),
        "owner declaration",
    )
    origins()
    blockers = []
    try:
        if args.action == "init":
            recovery.initialize(raw)
        elif args.action == "receipt":
            with snapshot_lock(recovery.parts, exclusive=True):
                recovery.checkpoint()
        elif args.action == "prepare":
            with snapshot_lock(recovery.parts, exclusive=True):
                recovery.prepare()
        elif work:
            recovery.worker(owner, args.side, args.index)
        else:
            from tests.studies import curve_levels_recount as c

            origins()
            with snapshot_lock(recovery.parts, exclusive=True):
                blockers = recovery.finish(c, table_hashes(c), verify=args.action == "verify")
    finally:
        origins()
        require(
            sources == sources_at(args, p)
            and environment(p) == context["environment"]
            and historical == inherited(args.plans)[0],
            "pin drift",
        )
    return blockers


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "action", choices=("init", "receipt", "prepare", "work", "finish", "verify")
    )
    for flag in ("root", "plans", "base", "head"):
        parser.add_argument("--" + flag, required=True, type=lambda s: Path(s).resolve())
    parser.add_argument("--verifier", required=True)
    parser.add_argument("--sha256", required=True)
    parser.add_argument("--side", choices=("base", "head"))
    parser.add_argument("--index", type=int, choices=range(1, K + 1))
    blockers = execute(parser.parse_args())
    if blockers:
        print(f"Stop registration and adaptive work: {blockers}", flush=True)
        raise SystemExit(2)


if __name__ == "__main__":
    main()
