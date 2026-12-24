"""Run only via the reviewed X315 VM brief. Resume with the identical command.

One independent checkpoint per (phase, design, replicate), no partial decision.
Use --verify-only for a read-only reconstruction of an already completed phase.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import platform
import subprocess
import tempfile
import time
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from importlib.metadata import version
from pathlib import Path
from typing import Any

from .analysis import summarize
from .records import OWNERS, ROUTES, Record, require, validate, versions
from .seeds import DRAWS, PHASES, ROOT, check_schedule, keys, seeds


def encode(value: Any) -> bytes:
    return (
        json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("ascii")
        + b"\n"
    )


def digest(value: Any) -> str:
    return hashlib.sha256(encode(value)).hexdigest()


def publish(path: Path, payload: Record) -> None:
    # A same-directory hard link publishes only completed bytes, without overwrite.
    data = encode({"payload": payload, "sha256": digest(payload)})
    with tempfile.NamedTemporaryFile(dir=path.parent, prefix=".pending-", delete=False) as temp:
        temp.write(data)
        temp.flush()
        os.fsync(temp.fileno())
    try:
        os.link(temp.name, path)
    finally:
        Path(temp.name).unlink()


def read(path: Path) -> Record:
    data = path.read_bytes()
    envelope = json.loads(data)
    payload: Record = envelope["payload"]
    # Canonical encoding also rejects duplicate JSON keys, invalid numbers and extra fields.
    require(encode({"payload": payload, "sha256": digest(payload)}) == data, f"corrupt {path.name}")
    return payload


def metadata(phase: int) -> Record:
    import cleverly

    root = Path(__file__).resolve().parents[3]

    def git(*args: str) -> str:
        return subprocess.check_output(["git", *args], cwd=root, text=True).strip()

    paths = ("src/cleverly", "tests/studies", "tests/diagnostics/x315_block_noise")
    require(
        not git("status", "--porcelain", "--untracked-files=all", "--", *paths), "dirty sources"
    )
    require(
        Path(cleverly.__file__).resolve().parent == (root / "src/cleverly").resolve(),
        "wrong cleverly checkout",
    )
    settings = {
        "root": ROOT,
        "phase": phase,
        "draws": DRAWS[phase],
        "routes": {str(k): v for k, v in ROUTES.items()},
        "versions": {route: versions(route, phase == 1) for route in OWNERS},
        "owners": OWNERS,
    }
    packages = {
        pkg: version(pkg)
        for pkg in (
            "numpy",
            "scipy",
            "scikit-learn",
            "pandas",
            "narwhals",
            "joblib",
            "threadpoolctl",
        )
    }
    packages["python"] = platform.python_version()
    return {
        "commit": git("rev-parse", "HEAD"),
        "source_sha256": digest(git("ls-tree", "-r", "HEAD", "--", *paths)),
        "settings": settings,
        "settings_sha256": digest(settings),
        "versions": packages,
        "versions_sha256": digest(packages),
    }


def identifier(manifest: Record, law: int, rep: int) -> Record:
    phase = manifest["settings"]["phase"]
    stream = seeds(phase, law, rep)
    return {
        "manifest_sha256": digest(manifest),
        "phase": phase,
        "law": law,
        "replicate": rep + 1,
        "seeds": stream,
        "seeds_sha256": digest(stream),
    }


def _worker(job: tuple[Path, Record]) -> str:
    path, key = job
    from .fits import run_draw

    start = time.process_time()
    stream = key["seeds"]
    smoke = key["phase"] == 1
    try:
        draw = run_draw(key["law"], stream["data"], stream["fit"], stream.get("transfer"), smoke)
        draw = json.loads(encode(draw))
        validate(key["law"], draw, smoke)
    except Exception as exc:
        publish(path, {"key": key, "error": type(exc).__name__})
        raise
    publish(path, {"key": key, "routes": draw, "core_seconds": time.process_time() - start})
    return path.name


def checkpoint(path: Path, key: Record) -> Record:
    record = read(path)
    require(encode(record["key"]) == encode(key), f"{path.name} key mismatch")
    require(set(record) == {"key", "routes", "core_seconds"}, f"{path.name} failed or incomplete")
    require(math.isfinite(record["core_seconds"]) and record["core_seconds"] >= 0, path.name)
    validate(key["law"], record["routes"], key["phase"] == 1)
    return record


def _inventory(directory: Path, manifest: Record) -> dict[Path, Record]:
    phase = manifest["settings"]["phase"]
    planned = {
        directory / f"draw-{law}-{rep + 1:03}.json": identifier(manifest, law, rep)
        for law, rep in keys(phase)
    }
    seen = {p for p in directory.iterdir() if not p.name.startswith(".pending-")}
    require(
        seen <= set(planned) | {directory / "manifest.json", directory / "summary.json"},
        "unexpected checkpoint",
    )
    return planned


def merge(directory: Path, manifest: Record) -> Record:
    by_route: dict[str, list[Record]] = defaultdict(list)
    hashes: dict[str, str] = {}
    seconds: dict[str, float] = defaultdict(float)
    for path, key in _inventory(directory, manifest).items():
        row = checkpoint(path, key)
        hashes[path.name] = digest(row)
        seconds[str(key["law"])] += row["core_seconds"]
        for route, fits in row["routes"].items():
            by_route[route].append(fits)
    result: Record = (
        {"verdict": "smoke_only"} if manifest["settings"]["phase"] == 1 else summarize(by_route)
    )
    return {
        **result,
        "manifest_sha256": digest(manifest),
        "checkpoints": hashes,
        "core_seconds_by_law": dict(seconds),
    }


def execute(output: Path, name: str, workers: int, verify: bool) -> str:
    directory = output / name
    phase = PHASES[name]
    manifest = metadata(phase)
    if not verify:
        directory.mkdir(parents=True, exist_ok=True)
    stamp = directory / "manifest.json"
    summary = directory / "summary.json"
    if not verify and not stamp.exists():
        require(
            all(p.name.startswith(".pending-") for p in directory.iterdir()), "missing manifest"
        )
        publish(stamp, manifest)
    require(encode(read(stamp)) == encode(manifest), "manifest mismatch")
    planned = _inventory(directory, manifest)
    jobs = []
    for path, key in planned.items():
        if path.exists():
            checkpoint(path, key)
        else:
            jobs.append((path, key))
    if jobs:
        require(not verify and not summary.exists(), "missing checkpoint")
        with ProcessPoolExecutor(max_workers=workers) as pool:
            for item in pool.map(_worker, jobs):
                print(item, flush=True)
    require(encode(metadata(phase)) == encode(manifest), "source or version changed")
    result = merge(directory, manifest)
    if not verify and not summary.exists():
        publish(summary, result)
    require(encode(read(summary)) == encode(result), "summary mismatch")
    return str(result["verdict"])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--phase", choices=PHASES, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--verify-only", action="store_true")
    args = parser.parse_args()
    check_schedule()
    if args.phase == "development":
        execute(args.output, "smoke", 1, True)
    print(execute(args.output, args.phase, args.workers, args.verify_only), flush=True)


if __name__ == "__main__":
    main()
