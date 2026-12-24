"""Sizing only. Resume an interrupted VM run with the identical command.

Verify the original smoke, then run pilot and forecast on the reviewed checkout.
Use --verify-only to reaggregate without ever replacing a checkpoint.
"""

import argparse
import os
import platform
import subprocess
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from importlib.metadata import version
from pathlib import Path

import numpy as np

from tests.diagnostics.x315_block_noise.records import Record, require
from tests.diagnostics.x315_block_noise.run import digest, encode, publish, read

from .aggregate import blockers, stopped_readings, summarize
from .controls import arithmetic, check_mutations
from .fits import check_design, run_draw, versions
from .records import canonical, discrepancy, validate
from .seeds import DRAWS, LAWS, PHASES, ROOT, TARGETS, check_schedule, seeds, words

SMOKE_COMMIT = "c7f6f61e36b4d2d9c449886d215934e609553409"
SMOKE_SOURCE = "c047b5edc783b86a8b0eb8b5d69dbedec58887ccacb732a19278de90950cd45c"
SMOKE_MANIFEST = "8e6230893ffc4608a07e27fe09fb31ca1422537167b1d6ea58d9f9df022149ab"
SMOKE_SUMMARY = "4df6224e9ab81abfd14c9c8ae5d53fa18eeebbf9abefeca8bf125dfc82d8e087"
ROOT_DIR = Path(__file__).resolve().parents[3]
SOURCE_PATHS = (
    "src/cleverly",
    "tests/studies",
    "tests/diagnostics/x315_block_noise",
    "tests/diagnostics/x315_safety",
)
REPAIR_PATHS = {"tests/diagnostics/x315_safety/run.py", "tests/diagnostics/x315_safety/seeds.py"}


def git(*args):
    return subprocess.check_output(["git", *args], cwd=ROOT_DIR, text=True).strip()


def provenance() -> Record:
    import cleverly

    paths = SOURCE_PATHS
    root = ROOT_DIR
    require(
        not git("status", "--porcelain", "--untracked-files=all", "--", *paths), "dirty sources"
    )
    require(
        Path(cleverly.__file__).resolve().parent == (root / "src/cleverly").resolve(),
        "wrong checkout",
    )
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
    threads = {
        k: os.environ.get(k)
        for k in (
            "OMP_NUM_THREADS",
            "MKL_NUM_THREADS",
            "OPENBLAS_NUM_THREADS",
            "NUMEXPR_NUM_THREADS",
        )
    }
    require(set(threads.values()) == {"1"}, "single-thread math required")
    return {
        "commit": git("rev-parse", "HEAD"),
        "source_sha256": digest(git("ls-tree", "-r", "HEAD", "--", *paths)),
        "versions": packages,
        "versions_sha256": digest(packages),
        "threads": threads,
    }


def smoke_source(source: Record) -> Record:
    """Compare the exact original source tree. Only seed routing may differ."""
    require(
        digest(git("ls-tree", "-r", SMOKE_COMMIT, "--", *SOURCE_PATHS)) == SMOKE_SOURCE,
        "original source hash",
    )
    changed = git(
        "diff", "--no-renames", "--name-only", SMOKE_COMMIT, source["commit"], "--", *SOURCE_PATHS
    )
    require(set(changed.splitlines()) <= REPAIR_PATHS, "non-seed smoke source change")
    return {**source, "commit": SMOKE_COMMIT, "source_sha256": SMOKE_SOURCE}


def metadata(phase: int) -> Record:
    source = provenance()
    if phase == 1:
        source = smoke_source(source)
    check_mutations()
    settings = canonical(
        {
            "root": ROOT,
            "phase": phase,
            "draws": DRAWS[phase],
            "targets": TARGETS,
            "prefix_versions": {law: versions(law, 0, phase == 1) for law in LAWS},
            "resampling": {
                law: [words(phase, law, j, 3) for j in range(len(TARGETS[law]))]
                for law in LAWS
                if law <= 15
            }
            if phase == 3
            else {},
            "arithmetic": arithmetic(),
            "design": check_design(),
        }
    )
    if phase == 3:
        settings["fit_schedule"] = check_schedule(phase)
        settings["smoke_summary_sha256"] = SMOKE_SUMMARY
    manifest = {"source": source, "settings": settings, "settings_sha256": digest(settings)}
    if phase == 1:
        require(digest(manifest) == SMOKE_MANIFEST, "pinned smoke manifest")
    return manifest


def inventory(directory: Path, manifest: Record) -> dict[Path, Record]:
    phase = manifest["settings"]["phase"]
    stamp = digest(manifest)
    planned = {}
    for i in range(DRAWS[phase]):
        for law in LAWS:
            stream = seeds(phase, law, i)
            planned[directory / f"draw-{law}-{i + 1:03}.json"] = {
                "phase": phase,
                "law": law,
                "index": i,
                "manifest_sha256": stamp,
                "seeds": stream,
                "seeds_sha256": digest(stream),
            }
    seen = {p for p in directory.iterdir() if not p.name.startswith(".pending-")}
    require(
        seen <= set(planned) | {directory / "manifest.json", directory / "summary.json"},
        "unexpected file",
    )
    return planned


def worker(job: tuple[Path, Record]) -> str:
    path, key = job
    start = time.process_time()
    stream = key["seeds"]
    draw = {}
    error = None
    try:
        draw = run_draw(
            key["law"],
            key["index"],
            np.random.SeedSequence(stream["data"]),
            stream["fit"],
            key["phase"] == 1,
        )
        error = discrepancy(key["law"], key["index"], draw)
    except Exception as exc:
        error = f"{type(exc).__name__}: {exc}"
    publish(
        path,
        {"key": key, "draw": draw, "error": error, "core_seconds": time.process_time() - start},
    )
    return path.name


def checkpoint(path: Path, key: Record) -> Record:
    row = read(path)
    require(
        set(row) == {"key", "draw", "error", "core_seconds"} and encode(row["key"]) == encode(key),
        f"key {path.name}",
    )
    require(type(row["core_seconds"]) is float and row["core_seconds"] >= 0, path.name)
    require(row["error"] is None or isinstance(row["error"], str), path.name)
    if row["error"] is None:
        validate(key["law"], key["index"], row["draw"])
    elif row["draw"] and key["law"] <= 15 and key["index"] >= 20:
        require(
            discrepancy(key["law"], key["index"], row["draw"]) == row["error"], "discrepancy replay"
        )
    return row


def compact(draw):
    for fit in draw.values():
        fit["bytes"] = len(encode(fit))
        fit["nuisance"].pop("folds")
        fit["guard"].pop("screens", None)
        fit["guard"].pop("counts", None)
    return draw


def merge(directory: Path, manifest: Record) -> Record:
    phase = manifest["settings"]["phase"]
    require(
        encode(metadata(phase)) == encode(manifest) == encode(read(directory / "manifest.json")),
        "manifest drift",
    )
    laws = {}
    inputs = {}
    hashes = {}
    stops = []
    planned = inventory(directory, manifest)
    for law in LAWS:
        start = time.process_time()
        rows = []
        outcomes = []
        prefix_errors = Counter()
        errors = {}
        counts = Counter()
        seconds = 0.0
        storage = 0
        for path, key in planned.items():
            if key["law"] != law:
                continue
            row = checkpoint(path, key)
            hashes[path.name] = digest(row)
            seconds += row["core_seconds"]
            storage += path.stat().st_size
            outcomes.append(
                {
                    v: {"targets": f.get("targets", {}), "errors": f["errors"]}
                    for v, f in row["draw"].items()
                }
            )
            if row["error"] is not None:
                errors[path.name] = row["error"]
                for v, fit in row["draw"].items():
                    if fit["errors"]:
                        counts[v] += 1
                        if law <= 15 and (
                            v in ("M1", "uncal") or (v == "20" and key["index"] < 20)
                        ):
                            prefix_errors[v] += 1
            else:
                rows.append(compact(row["draw"]))
        if errors:
            stops.append(f"{law}: failed keys")
            report = {
                "planned": DRAWS[phase],
                "valid_draws": len(rows),
                "errors": errors,
                "errors_by_version": dict(counts),
                "prefix_errors": dict(prefix_errors),
                "targets": stopped_readings(law, outcomes),
                "error_share_over_005": len(errors) / DRAWS[phase] > 0.005,
            }
        else:
            report, inputs[str(law)] = summarize(phase, law, rows)
        laws[str(law)] = {**report, "core_seconds": seconds, "bytes": storage}
        print(f"merge {law} CPU seconds {time.process_time() - start:.3f}", flush=True)
    if phase == 3:
        stops.extend(blockers(inputs))
    return canonical(
        {
            "manifest_sha256": digest(manifest),
            "checkpoints": hashes,
            "laws": laws,
            "forecast_inputs": inputs if phase == 3 and not stops else {},
            "stops": stops,
            "acceptance_authorized": False,
        }
    )


def save_or_verify(path: Path, payload: Record, verify: bool) -> None:
    if not verify and not path.exists():
        publish(path, payload)
    require(encode(read(path)) == encode(payload), f"{path.name} mismatch")


def execute(output: Path, name: str, workers: int, verify: bool) -> Record:
    directory = output / name
    phase = PHASES[name]
    require(phase != 1 or verify, "original smoke is read-only")
    if not verify:
        directory.mkdir(parents=True, exist_ok=True)
    stamp = directory / "manifest.json"
    summary = directory / "summary.json"
    if not stamp.exists():
        require(
            all(p.name.startswith(".pending-") for p in directory.iterdir()), "missing manifest"
        )
    manifest = metadata(phase)
    save_or_verify(stamp, manifest, verify)
    jobs = []
    for path, key in inventory(directory, manifest).items():
        if path.exists():
            checkpoint(path, key)
        else:
            jobs.append((path, key))
    if jobs:
        require(not verify and not summary.exists(), "missing checkpoint")
        with ProcessPoolExecutor(max_workers=workers) as pool:
            for item in pool.map(worker, jobs):
                print(item, flush=True)
    result = merge(directory, manifest)
    if phase == 1:
        require(
            len(result["checkpoints"]) == 18 and digest(result) == SMOKE_SUMMARY,
            "pinned smoke summary",
        )
    save_or_verify(summary, result, verify)
    require(not result["stops"], str(result["stops"]))
    return result


def project(output: Path, verify: bool) -> None:
    from .forecast import forecast

    execute(output, "smoke", 1, True)
    result = execute(output, "pilot", 1, True)
    laws = {int(k): v for k, v in result["forecast_inputs"].items()}
    report = canonical({"pilot_sha256": digest(result), "projection": forecast(laws)})
    save_or_verify(output / "forecast.json", report, verify)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--phase", choices=(*PHASES, "forecast"), required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--verify-only", action="store_true")
    args = parser.parse_args()
    require(args.workers > 0, "workers")
    if args.phase == "smoke":
        require(args.verify_only, "original smoke is read-only")
    if args.phase == "forecast":
        project(args.output, args.verify_only)
    else:
        if args.phase == "pilot":
            execute(args.output, "smoke", 1, True)
        check_schedule(PHASES[args.phase])
        execute(args.output, args.phase, args.workers, args.verify_only)
    print(f"{args.phase} verified, sizing only", flush=True)


if __name__ == "__main__":
    main()
