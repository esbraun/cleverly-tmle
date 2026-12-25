"""X316 recovery verifier. Run with -I from the pinned owner, never from V.

The part tree belongs to the frozen replay contract. Its sibling meta holds
the recovery context, cumulative receipts, decision ledger and disposition.
"""

from __future__ import annotations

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
            (block["part"], block["index"], block["seed"]) == (stamp, i, self.p.seed(i)),
            "checkpoint key",
        )
        capture = block["capture"]
        require(capture["loss"] is None, "preserved failure")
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
            present = self.p._inventory(directory, ids, complete=final or phase == "smoke")
            if phase == "shard" and side == "base":
                base_complete &= len(present) == len(ids)
            if preparing and phase == "shard" and side == "head":
                require(not present, "head already started")
            header = self.header(name, ids)
            path = directory / "part.json"
            require(self.p._load(path) == header, "header provenance")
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
                        require(value == smoke[side, i], "serial smoke drift")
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
                path.mkdir()
                self.p._write(path / "part.json", self.header(name, ids))
        self.checkpoint()
