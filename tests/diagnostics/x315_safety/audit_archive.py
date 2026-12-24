"""Authenticate the immutable X315 archive without generating any seed or draw."""

from pathlib import Path

from tests.diagnostics.x315_block_noise.records import require
from tests.diagnostics.x315_block_noise.run import digest, encode, read

from .run import (
    SMOKE_MANIFEST,
    SMOKE_SUMMARY,
    SOURCE_PATHS,
    checkpoint,
    git,
    provenance,
)
from .seeds import DRAWS, LAWS, ROOT

ARCHIVE = "83d6c18c0e22c777c5cbff5bda9039c255c98431"
PILOT = "f56f55498c6805867d791183a0fa67329e7fb331"
MANIFEST = "047fdf6054b0308c5cdb029460dc3bfdd9f362ab7610d527e6b57b144aff5300"
SUMMARY = "063ca47ffe0ab1a74c5bc7c6dbb12da6bdd5954734bd14a6c2271c600fdf4bd2"
FORECAST = "e1853a93afee43d33aa582e997baa42b914b867f43aff176585422fc05768804"


def pinned(path, expected):
    row = read(path)
    require(digest(row) == expected, f"unpinned {path.name}")
    return row


def source_check(original):
    current = provenance()
    tree = digest(git("ls-tree", "-r", PILOT, "--", *SOURCE_PATHS))
    require(
        encode({**current, "commit": PILOT, "source_sha256": tree}) == encode(original)
        and digest(original["versions"]) == original["versions_sha256"],
        "pilot source or environment drift",
    )
    changes = git(
        "diff", "--no-renames", "--name-status", PILOT, current["commit"], "--", *SOURCE_PATHS
    )
    for change in changes.splitlines():
        status, path = change.split("\t")
        module = Path(path)
        require(
            status == "A"
            and module.parent.as_posix() == "tests/diagnostics/x315_safety"
            and module.stem
            in {"audit", "audit_archive", "audit_fits", "audit_tables", "qualify", "qualify_search"}
            and module.suffix == ".py",
            f"measured path changed: {change}",
        )
    return current


def inventory(directory, names):
    require(not directory.is_symlink() and directory.is_dir(), "archive directory")
    paths = list(directory.iterdir())
    require(
        {p.name for p in paths} == names and not any(p.is_symlink() for p in paths),
        "archive inventory",
    )


def verify_layout(root):
    inventory(root, {"smoke", "pilot", "forecast.json"})
    forecast = pinned(root / "forecast.json", FORECAST)
    require(forecast["pilot_sha256"] == SUMMARY, "forecast link")
    for phase, folder, stamp, result in (
        (1, "smoke", SMOKE_MANIFEST, SMOKE_SUMMARY),
        (3, "pilot", MANIFEST, SUMMARY),
    ):
        directory = root / folder
        names = {f"draw-{law}-{i + 1:03}.json" for law in LAWS for i in range(DRAWS[phase])}
        inventory(directory, names | {"manifest.json", "summary.json"})
        manifest = pinned(directory / "manifest.json", stamp)
        summary = pinned(directory / "summary.json", result)
        settings = manifest["settings"]
        require(
            digest(settings) == manifest["settings_sha256"]
            and settings["phase"] == phase
            and settings["draws"] == DRAWS[phase]
            and summary["manifest_sha256"] == stamp
            and set(summary["checkpoints"]) == names
            and summary["stops"] == []
            and summary["acceptance_authorized"] is False,
            "archive links",
        )
        if phase == 1:
            for name, expected in summary["checkpoints"].items():
                pinned(directory / name, expected)
    require(settings["smoke_summary_sha256"] == SMOKE_SUMMARY, "smoke link")
    return manifest, summary, forecast["projection"]


def assignment(key, law, index, repair):
    stream = key["seeds"]
    prefix = [ROOT, 3, law, index + 1]
    expected = {
        "law": law,
        "index": index,
        "phase": 3,
        "manifest_sha256": MANIFEST,
        "seeds": stream,
        "seeds_sha256": digest(stream),
    }
    require(encode(key) == encode(expected), "pilot key")
    entry = {k: v for k, v in stream.items() if k != "data"}
    words = [*prefix, 2]
    standard = {
        "fit": entry["fit"],
        "original_fit": entry["fit"],
        "fit_attempt": 0,
        "fit_words": words,
        "original_fit_words": words,
        "rejected": [],
    }
    require(
        encode(stream["data"]) == encode([*prefix, 1])
        and encode(entry) == encode(repair if (law, index) == (17, 164) else standard),
        "pilot assignment",
    )
    return entry


def verified_draws(root, manifest, summary, inspect):
    """Inspect complete records in law order, retaining at most one compact law."""
    schedule = manifest["settings"]["fit_schedule"]
    (repair,) = schedule["repairs"]
    require(
        repair["fit_words"] == [ROOT, 3, 17, 165, 2, 1] and repair["fit"] == 605390921, "repair"
    )
    assignments = []
    for law in LAWS:
        draws = []
        seconds = 0.0
        storage = 0
        for index in range(DRAWS[3]):
            path = root / "pilot" / f"draw-{law}-{index + 1:03}.json"
            try:
                key = read(path)["key"]
                assignments.append(assignment(key, law, index, repair))
                row = checkpoint(path, key)
                require(
                    digest(row) == summary["checkpoints"][path.name] and row["error"] is None,
                    "pilot digest/error",
                )
                seconds += row["core_seconds"]
                storage += path.stat().st_size
                draws.append(inspect(law, path.name, row["draw"]))
            except Exception as exc:
                raise ValueError(f"{path.name}: {exc}") from exc
        saved = summary["laws"][str(law)]
        require(seconds == saved["core_seconds"] and storage == saved["bytes"], "resources")
        yield law, draws
    require(
        len(assignments) == len({a["fit"] for a in assignments}) == schedule["assignments"] == 3600
        and digest(assignments) == schedule["assignments_sha256"],
        "pilot schedule",
    )
