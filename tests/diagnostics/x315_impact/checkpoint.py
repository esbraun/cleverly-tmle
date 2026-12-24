"""Private immutable JSON journal. Restore only from the runner's trusted snapshot.

The chain detects corruption and mixed snapshots, not malicious replacement.
No stored value is loaded as Python code or used to select an adapter.
"""

import hashlib
import json
import math
import os
import tempfile
from pathlib import Path

import numpy as np

_FLOAT = "__x315_nonfinite__"


def _encode(value):
    if isinstance(value, np.generic):
        value = value.item()
    if isinstance(value, dict):
        if _FLOAT in value or not all(isinstance(k, str) for k in value):
            raise ValueError("invalid projection dictionary key")
        return {k: _encode(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_encode(v) for v in value]
    if isinstance(value, float) and not math.isfinite(value):
        return {_FLOAT: str(value)}
    if value is None or type(value) in (bool, int, float, str):
        return value
    raise TypeError(f"expected plain JSON value, got {type(value)}")


def encode(value) -> bytes:
    return json.dumps(
        _encode(value), sort_keys=True, separators=(",", ":"), allow_nan=False
    ).encode()


def _restore(record):
    if _FLOAT in record:
        if len(record) != 1 or record[_FLOAT] not in ("nan", "inf", "-inf"):
            raise ValueError("bad float marker")
        return float(record[_FLOAT])
    return record


def decode(data: bytes):
    value = json.loads(data, object_hook=_restore)
    if encode(value) != data:
        raise ValueError("noncanonical checkpoint")
    return value


def digest(value) -> str:
    return hashlib.sha256(encode(value)).hexdigest()


def _publish(path: Path, data: bytes):
    fd, name = tempfile.mkstemp(dir=path.parent, prefix=".writing-")
    temporary = Path(name)
    try:
        with os.fdopen(fd, "wb") as f:
            f.write(data)
            f.flush()
            os.fsync(f.fileno())
        os.link(temporary, path)
    finally:
        temporary.unlink()


class Journal:
    def __init__(self, directory: Path, identity: dict):
        directory.mkdir(mode=0o700, parents=True, exist_ok=True)
        if directory.is_symlink():
            raise ValueError("use a private checkpoint directory")
        if os.name == "posix":
            stat = directory.stat()
            if stat.st_uid != os.getuid() or stat.st_mode & 0o077:
                raise ValueError("expected private checkpoint directory (0700)")
        self.directory = directory
        self.events = []
        self.previous = None
        for path in sorted(directory.iterdir()):
            if path.name.startswith(".writing-"):
                continue
            if path.is_symlink() or not path.is_file() or path != self._next():
                raise ValueError(f"unexpected or missing checkpoint near {path.name}")
            record = decode(path.read_bytes())
            event = record["event"]
            if record["sha256"] != self._hash(event):
                raise ValueError(f"broken checkpoint chain at {path.name}")
            self.previous = record["sha256"]
            self.events.append(event)
        if not self.events:
            self.append({"identity": identity})
        elif encode(self.events[0]) != encode({"identity": identity}):
            raise ValueError("checkpoint provenance mismatch")

    def _next(self):
        return self.directory / f"{len(self.events):08}.json"

    def _hash(self, event):
        return digest([self.previous, len(self.events), event])

    def append(self, event: dict):
        sha = self._hash(event)
        _publish(self._next(), encode({"event": event, "sha256": sha}))
        self.previous = sha
        self.events.append(event)
