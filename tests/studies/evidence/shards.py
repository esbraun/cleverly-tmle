"""Frozen fit declarations and single-writer scratch for trusted study workers."""

from __future__ import annotations

import contextlib
import hashlib
import json
import math
import os
import platform
import re
import shutil
import socket
import subprocess
import tempfile
import time
from collections import Counter
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from types import MappingProxyType

from . import replication as core


def require(ok, field):
    if not ok:
        raise ValueError(f"Invalid plan at {field}.")


def integer(x, least=0):
    return type(x) is int and x >= least


def canonical(value):
    """Encode only JSON values, without implicit key conversion."""

    def check(x):
        if isinstance(x, (dict, MappingProxyType)):
            for name, item in x.items():
                require(type(name) is str, "name")
                check(item)
        elif isinstance(x, (tuple, list)):
            for item in x:
                check(item)
        else:
            require(x is None or type(x) in (int, str, bool, float), "JSON")

    check(value)
    return json.dumps(
        value,
        default=dict,
        ensure_ascii=False,
        allow_nan=False,
        sort_keys=True,
        separators=(",", ":"),
    ).encode()


def decode(data):
    def unique(items):
        require(len(dict(items)) == len(items), "duplicate name")
        return dict(items)

    require(type(data) is bytes, "JSON bytes")
    obj = json.loads(data, object_pairs_hook=unique)
    require(canonical(obj) == data, "canonical JSON")
    return obj


def census(kind, expected, actual):
    wanted, got = Counter(expected), Counter(actual)
    if wanted != got:
        missing = sorted((wanted - got).elements())
        repeated = sorted((got - Counter(got.keys())).elements())
        foreign = sorted(x for x in got.elements() if x not in wanted)
        raise ValueError(
            f"{kind} mismatch: missing {missing}, repeated {repeated}, foreign {foreign}."
        )


def contiguous(position, count, total):
    require(
        integer(position) and integer(count, 1) and integer(total, 1) and position < count,
        "position",
    )
    return 1 + position * total // count


@dataclass(frozen=True, order=True, slots=True)
class Output:
    family: str
    cell: str
    replicate: int
    arm: str = ""

    def __post_init__(self):
        require(
            all(type(x) is str and x for x in (self.family, self.cell))
            and type(self.arm) is str
            and integer(self.replicate),
            "output",
        )


def component(x):
    return type(x) is str and re.fullmatch("[A-Za-z0-9_-]+", x)


@dataclass(frozen=True, slots=True)
class Task:
    label: str
    cell: str
    replicate: int
    request: bytes
    outputs: tuple[Output, ...]
    index: int

    def __post_init__(self):
        require(
            type(self.label) is str and all(component(c) for c in self.label.split("/")), "label"
        )
        require(
            type(self.cell) is str
            and self.cell
            and integer(self.replicate)
            and integer(self.index, 1),
            "key",
        )
        require(
            type(self.outputs) is tuple
            and self.outputs
            and all(isinstance(o, Output) for o in self.outputs),
            "outputs",
        )
        r = decode(self.request)
        require(
            isinstance(self.request, bytes)
            and isinstance(r, dict)
            and {"coordinates", "phase", "stream", "recipe", "seed", "options", "scenarios"}
            <= r.keys(),
            "request",
        )
        require(
            isinstance(r["options"], dict) and all(r[k] for k in ("phase", "recipe")), "request"
        )
        require(r["seed"] is None or integer(r["seed"]), "seed")
        require("attempt" not in r or integer(r["attempt"], 1), "attempt")
        require(
            isinstance(r["scenarios"], list)
            and r["scenarios"]
            and len(r["scenarios"]) == len(set(r["scenarios"]))
            and all(type(s) is str and s and ";" not in s for s in r["scenarios"]),
            "scenarios",
        )

    def path(self, implementation):
        return core.checkpoint_file(implementation, self.label, self.cell, self.replicate)


def _freeze(value):
    """Keep cached JSON read-only down to each gate and output."""
    if isinstance(value, dict):
        return MappingProxyType({k: _freeze(v) for k, v in value.items()})
    if isinstance(value, list):
        return tuple(map(_freeze, value))
    return value


@dataclass(frozen=True)
class Plan:
    run: str
    commit: str
    declaration: bytes
    total: int
    tasks: tuple[Task, ...]
    rules: tuple[tuple[str, str], ...]
    losses: str
    digest: str = field(init=False)

    spec: MappingProxyType = field(init=False, repr=False, compare=False)

    def __post_init__(self):
        from .reading import check_rules

        require(
            component(self.run)
            and type(self.commit) is str
            and re.fullmatch("[0-9a-f]{40}", self.commit),
            "identity",
        )
        require(
            integer(self.total, 1)
            and type(self.tasks) is tuple
            and self.tasks
            and all(isinstance(t, Task) for t in self.tasks),
            "tasks",
        )
        require(self.losses in ("refuse", "account"), "losses")
        d = decode(self.declaration)
        require(
            type(self.declaration) is bytes
            and isinstance(d, dict)
            and {
                "study",
                "implementation",
                "mode",
                "cap",
                "versions",
                "inputs",
                "sources",
                "external",
                "configuration",
                "schema",
                "status",
                "derivations",
                "failure",
                "gates",
                "outputs",
                "machines",
                "statistics",
            }
            <= d.keys(),
            "declaration",
        )
        require(
            component(d["implementation"]) and d["mode"] in ("smoke", "declared", "audit"),
            "implementation",
        )
        machines = d["machines"]
        require(
            isinstance(machines, list)
            and machines
            and all(type(m) is str and m.strip() for m in machines),
            "machines",
        )
        require(d["cap"] is None or integer(d["cap"], 1), "cap")
        require(
            d["failure"] == self.losses
            and isinstance(d["statistics"], dict)
            and all(d["statistics"].values()),
            "failure",
        )
        require({t.index for t in self.tasks} == set(range(1, self.total + 1)), "assignment")
        from .reading import group

        require(len({group(t) for t in self.tasks}) == len(self.tasks), "group_id")
        labels = {
            prefix.as_posix()
            for label in {t.label for t in self.tasks}
            for prefix in (Path(label), *Path(label).parents)
        }
        require(len({s.casefold() for s in labels}) == len(labels), "label")
        object.__setattr__(self, "spec", _freeze(d))
        paths = self.checkpoints()
        require(len(set(paths)) == len(paths), "checkpoint")
        outputs = [o for t in self.tasks for o in t.outputs]
        require(len(set(outputs)) == len(outputs), "outputs")
        census("Row", [Output(*x) for x in d["outputs"]], outputs)
        check_rules(self.rules, d["gates"], set(outputs))
        h = hashlib.sha256()
        scientific = {k: v for k, v in d.items() if k != "machines"}
        h.update(
            canonical([1, self.run, self.commit, scientific, self.total, self.rules, self.losses])
        )
        for t in self.tasks:
            h.update(
                canonical(
                    [
                        t.label,
                        t.cell,
                        t.replicate,
                        # Task already checked canonical bytes and duplicate names.
                        json.loads(t.request),
                        [(o.family, o.cell, o.replicate, o.arm) for o in t.outputs],
                        t.index,
                    ]
                )
            )
        object.__setattr__(self, "digest", h.hexdigest())

    def keys(self, shard=None):
        if shard is None:
            return self.tasks
        require(
            isinstance(shard, tuple)
            and len(shard) == 2
            and integer(shard[0], 1)
            and integer(shard[1], 1)
            and shard[0] <= shard[1] == self.total,
            "shard",
        )
        return tuple(t for t in self.tasks if t.index == shard[0])

    def checkpoints(self, shard=None):
        impl = self.spec["implementation"]
        return tuple(t.path(impl) for t in self.keys(shard))

    def identity(self, index):
        return {
            "version": 1,
            "run": self.run,
            "commit": self.commit,
            "digest": self.digest,
            "index": index,
            "total": self.total,
        }


def machine_type():
    """Provisioning supplies the machine class on a remote worker."""
    return os.environ.get("CLEVERLY_MACHINE_TYPE", platform.machine())


def check_machine(plan, attempts=()):
    d = plan.spec
    current = machine_type()
    require(
        current in d["machines"]
        and (d["mode"] != "declared" or "CLEVERLY_MACHINE_TYPE" in os.environ)
        and (not attempts or current == attempts[0]["type"]),
        "machine",
    )


def verify(plan):
    from tests.canonical import regenerate, sharded_run

    d = plan.spec
    sharded_run.ShardedRun._guard(d["mode"] != "declared")
    state = regenerate.git_state()
    require(state["clean"] and state["head"] == plan.commit, "HEAD")
    require(regenerate.python_versions() == d["versions"], "versions")
    for kind in ("inputs", "sources"):
        for name, sha in d[kind].items():
            path = Path(name)
            require(
                not path.is_absolute()
                and ".." not in path.parts
                and regenerate._file_sha(regenerate.ROOT / path) == sha,
                kind,
            )
    if d["external"]:
        for name, commit in d["external"].items():

            def git(*args, name=name):
                return subprocess.check_output(["git", "-C", name, *args]).decode().strip()

            require(
                git("rev-parse", "HEAD") == commit and not git("status", "--porcelain"), "external"
            )


def sync(folder):
    if os.name == "posix":
        fd = os.open(folder, os.O_RDONLY)
        try:
            os.fsync(fd)
        finally:
            os.close(fd)


def atomic(path, data):
    with tempfile.NamedTemporaryFile(
        dir=path.parent, prefix=f".{path.name}.", suffix=".tmp", delete=False
    ) as f:
        f.write(data)
        f.flush()
        os.fsync(f.fileno())
    os.replace(f.name, path)
    sync(path.parent)


def write(path, value):
    atomic(path, canonical(value))


def load(path):
    try:
        return decode(path.read_bytes())
    except (ValueError, TypeError) as exc:
        raise ValueError(f"Invalid checkpoint {path.name}.") from exc


@contextlib.contextmanager
def owned(plan, index, root):
    from tests.canonical.regenerate import host_lock

    lock = root.with_name(root.name + ".lock")
    lock.mkdir(parents=True, exist_ok=True)
    with contextlib.ExitStack() as stack:
        try:
            stack.enter_context(host_lock(lock))
        except RuntimeError as exc:
            raise ValueError(f"Shard {index}/{plan.total} is already owned.") from exc
        yield


@contextlib.contextmanager
def stage(dest):
    if dest.exists() or dest.is_symlink():
        raise ValueError("Restore needs an absent destination.")
    dest.parent.mkdir(parents=True, exist_ok=True)
    temp = Path(tempfile.mkdtemp(dir=dest.parent))
    try:
        yield temp
        if dest.exists() or dest.is_symlink():
            raise ValueError("Restore needs an absent destination.")
        temp.rename(dest)
        sync(dest.parent)
    finally:
        if temp.exists():
            shutil.rmtree(temp)


def history(root):
    attempts = load(root / "attempts.json")
    require(
        isinstance(attempts, list)
        and attempts
        and all(
            isinstance(a, dict)
            and set(a) == {"operation", "host", "type", "start"}
            and a["operation"] in ("run", "restore")
            and all(type(v) is str and v for v in a.values())
            for a in attempts
        ),
        "history",
    )
    require(all(a["type"] == attempts[0]["type"] for a in attempts), "history")
    return attempts


def record(root, operation, previous):
    write(
        root / "attempts.json",
        [
            *previous,
            {
                "operation": operation,
                "host": socket.gethostname(),
                "type": machine_type(),
                "start": datetime.now(UTC).isoformat(),
            },
        ],
    )


def sha(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def inventory(root, allowed, optional=(), live=False, clean=False):
    files = set(allowed) | set(optional)
    dirs = {p.as_posix() for f in files for p in Path(f).parents}
    actual = []
    if root.is_symlink():
        raise ValueError("Checkpoint mismatch: symlink.")
    for path in root.rglob("*"):
        name = path.relative_to(root).as_posix()
        if path.is_symlink() or not (path.is_file() or path.is_dir()):
            raise ValueError(f"Checkpoint mismatch: {name}.")
        if path.is_dir() and name in dirs:
            continue
        if (
            live
            and (match := re.fullmatch(r"\.(.+)\.[a-z0-9_]{8}\.tmp", path.name))
            and Path(name).with_name(match[1]).as_posix() in files | {"receipt.json"}
        ):
            if clean:
                path.unlink()
            continue
        actual.append(name)
    census("Checkpoint", [*allowed, *set(optional).intersection(actual)], actual)
    return set(actual)


def audit(plan, index, root, *, sealed=False, clean=False, export=False, writer=False):
    from .reading import check_failure

    receipt = root / "receipt.json"
    closed = receipt.exists()
    if root.is_symlink() or receipt.is_symlink():
        raise ValueError("Checkpoint mismatch: symlink.")
    if sealed and not closed:
        raise ValueError(f"Incomplete shard {index}/{plan.total}.")
    tasks = plan.keys((index, plan.total))
    paths = plan.checkpoints((index, plan.total))
    finals = [p.as_posix() for p in paths]
    kills = [p[:-7] + ".kills" for p in finals]
    markers = [p[:-7] + ".started" for p in finals]
    required = ["identity.json", "attempts.json"]
    if export:
        required.append("manifest.json")
    if closed:
        required.extend(["receipt.json", *finals])
    present = inventory(
        root,
        required,
        [*kills, *([] if closed else finals + markers)],
        not closed and not export,
        clean,
    )
    identity = plan.identity(index)
    stored = load(root / "identity.json")
    if not isinstance(stored, dict) or stored.keys() != identity.keys():
        raise ValueError("Invalid checkpoint identity.json.")
    for key, want in identity.items():
        if canonical(stored[key]) != canonical(want):
            raise ValueError(
                f"Checkpoint identity.json differs in {key}: expected {want}, got {stored[key]}."
            )
    attempts = history(root)
    if writer:
        check_machine(plan, attempts)
    impl = plan.spec["implementation"]
    failures = {}
    hashes = {}
    copies = {}
    for pos, (task, name, count, marker) in enumerate(
        zip(tasks, finals, kills, markers, strict=True)
    ):
        retries = 0
        if count in present:
            retries = load(root / count)
            require(integer(retries, 1), "kills")
            copies[count] = sha(root / count)
        if name in present:
            _, failure = unpack(root / name, identity, impl, task.label, task.cell, task.replicate)
            if failure is not None:
                check_failure(task, failure, impl, 1 + retries)
                failures[pos] = failure
            hashes[name] = sha(root / name)
            copies[name] = hashes[name]
        if clean and marker in present:
            if name not in present:
                write(root / count, retries + 1)
                copies[count] = sha(root / count)
            (root / marker).unlink()
    seal = {
        "identity": identity,
        "files": list(hashes.items()),
        "retries": [[name, copies[name]] for name in kills if name in copies],
        "failed": [[tasks[p].label, tasks[p].cell, p] for p in failures],
    }
    if closed and canonical(load(receipt)) != canonical(seal):
        raise ValueError("Invalid checkpoint receipt.json.")
    return seal, failures, copies, closed


def snapshot(plan, index, root, dest):
    """Export between runs, after all workers have stopped."""
    with owned(plan, index, root):
        seal, _, copies, closed = audit(plan, index, root, clean=True)
        for name in ["identity.json", "attempts.json"] + (["receipt.json"] if closed else []):
            copies[name] = sha(root / name)
        with stage(dest) as temp:
            copy_files(root, temp, copies)
            audit(plan, index, temp, sealed=closed)
            write(
                temp / "manifest.json",
                {"identity": seal["identity"], "sealed": closed, "files": copies},
            )


def copy_files(source, dest, files):
    for name, digest in files.items():
        path = dest / name
        path.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source / name, path)
        if sha(path) != digest:
            raise ValueError(f"Invalid checkpoint {name}.")


def restore(plan, index, source, dest):
    verify(plan)
    with owned(plan, index, dest), stage(dest) as temp:
        manifest = load(source / "manifest.json")
        seal, _, copies, closed = audit(plan, index, source, export=True)
        for name in ["identity.json", "attempts.json"] + (["receipt.json"] if closed else []):
            copies[name] = sha(source / name)
        if canonical(manifest) != canonical(
            {"identity": seal["identity"], "sealed": closed, "files": copies}
        ):
            raise ValueError("Invalid checkpoint manifest.json.")
        inventory(source, [*copies, "manifest.json"])
        copy_files(source, temp, copies)
        audit(plan, index, temp, sealed=closed)
        attempts = history(temp)
        check_machine(plan, attempts)
        record(temp, "restore", attempts)


def merge(plan, roots):
    """Check all shards before allowing the first observation to escape."""
    from .reading import group

    verify(plan)
    roots = tuple(roots)
    ids = []
    for root in roots:
        stamp = load(root / "identity.json")
        if not isinstance(stamp, dict) or not all(
            integer(stamp.get(k), 1) for k in ("index", "total")
        ):
            raise ValueError("Invalid checkpoint identity.json.")
        ids.append((stamp["index"], stamp["total"]))
    census("Shard", [(i, plan.total) for i in range(1, plan.total + 1)], ids)
    locations = {}
    failed = {}
    for (i, _), root in zip(ids, roots, strict=True):
        locations[i] = root
        _, errors, _, _ = audit(plan, i, root, sealed=True)
        tasks = plan.keys((i, plan.total))
        failed.update({group(tasks[pos]): f for pos, f in errors.items()})
    labels = {}
    for t in plan.tasks:
        labels.setdefault(t.label, []).append(t)
    for label, tasks in labels.items():
        cells = {}
        for t in tasks:
            cells.setdefault(t.cell, []).append(t)
        for cell, members in cells.items():
            head = members[: core.SYSTEMATIC_PREFIX]
            if len(head) == core.SYSTEMATIC_PREFIX and all(group(t) in failed for t in head):
                raise core.SystematicFailure(
                    f"{label}: the first {core.SYSTEMATIC_PREFIX} replicates of {cell} failed; first: {failed[group(head[0])]['message']}"
                )
        if all(group(t) in failed for t in tasks):
            raise RuntimeError(
                f"every replicate of {label} failed; first: {failed[group(tasks[0])]['message']}"
            )
    if failed and plan.losses == "refuse":
        raise ValueError(f"Recorded fit failures prevent publication: {sorted(failed)}.")
    impl = plan.spec["implementation"]
    for t in plan.tasks:
        yield (
            t,
            *unpack(
                locations[t.index] / t.path(impl),
                plan.identity(t.index),
                impl,
                t.label,
                t.cell,
                t.replicate,
            ),
        )


def header(identity, implementation, label, cell, replicate, payload):
    return canonical(
        {
            "identity": identity,
            "implementation": implementation,
            "label": label,
            "cell": cell,
            "replicate": replicate,
            "sha256": hashlib.sha256(payload).hexdigest(),
        }
    )


def unpack(path, identity, implementation, label, cell, replicate):
    import gzip
    import pickle
    import zlib

    try:
        data = gzip.decompress(path.read_bytes())
        line, sep, payload = data.partition(b"\n")
        if not sep or line != header(identity, implementation, label, cell, replicate, payload):
            raise ValueError
        result = pickle.loads(payload)
        value, failure = result
        if (
            type(result) is not tuple
            or (value is None) != (type(failure) is dict)
            or (value is not None and failure is not None)
        ):
            raise ValueError
        return result
    except (
        EOFError,
        ValueError,
        TypeError,
        pickle.UnpicklingError,
        gzip.BadGzipFile,
        zlib.error,
    ) as exc:
        raise ValueError(f"Invalid checkpoint {path.name}.") from exc


@dataclass(frozen=True)
class Binding:
    stamp: bytes
    deadline: float

    def read(self, path, plan, task):
        return unpack(
            path, decode(self.stamp), plan.implementation, plan.label, task.cell, task.replicate
        )

    def save(self, path, plan, task, outcome):
        import gzip
        import pickle

        payload = pickle.dumps(outcome, protocol=pickle.HIGHEST_PROTOCOL)
        line = header(
            decode(self.stamp), plan.implementation, plan.label, task.cell, task.replicate, payload
        )
        if path.exists():
            raise ValueError(f"Invalid checkpoint {path.name}.")
        atomic(path, gzip.compress(line + b"\n" + payload, compresslevel=1, mtime=0))


@dataclass
class Scope:
    tasks: tuple[Task, ...]
    implementation: str
    root: Path
    binding: Binding
    used: bool = False

    def bind(self, plan, tasks, collector):
        require(
            not self.used
            and plan.directory == self.root / self.implementation / self.tasks[0].label
            and plan.label == self.tasks[0].label
            and plan.implementation == self.implementation
            and plan.on_failure is None
            and collector is None
            and len(tasks) == len(self.tasks),
            "loop",
        )
        for actual, t in zip(tasks, self.tasks, strict=True):
            r = decode(t.request)
            require(
                actual.key == t
                and actual.cell == t.cell
                and actual.replicate == t.replicate
                and actual.seed == r["seed"]
                and type(actual.seed) is type(r["seed"])
                and plan.scenarios(actual) == ";".join(r["scenarios"]),
                "binding",
            )
        self.used = True
        return self.binding


def run(plan, index, root, *, seconds, execute):
    start = time.monotonic()
    require(type(seconds) in (int, float) and math.isfinite(seconds) and seconds >= 0, "seconds")
    deadline = start + seconds
    tasks = plan.keys((index, plan.total))
    verify(plan)
    impl = plan.spec["implementation"]
    identity = plan.identity(index)
    with owned(plan, index, root):
        if not root.exists():
            check_machine(plan)
            with stage(root) as temp:
                write(temp / "identity.json", identity)
                record(temp, "run", [])
        else:
            *_, closed = audit(plan, index, root, clean=True, writer=True)
            if closed:
                return "complete"
            record(root, "run", history(root))
        labels = {}
        for t in tasks:
            labels.setdefault(t.label, []).append(t)
        for label, keys in labels.items():
            if time.monotonic() >= deadline:
                break
            scope = Scope(tuple(keys), impl, root, Binding(canonical(identity), deadline))
            try:
                with core.checkpoints(root), core.recording(impl), core.scoped(scope):
                    execute(label, scope.tasks, root)
                    require(scope.used, "loop")
            except core.Paused:
                break
        seal, _, _, _ = audit(plan, index, root, clean=True)
        if len(seal["files"]) != len(tasks):
            return "paused"
        write(root / "receipt.json", seal)
        return "complete"
