"""Run one reviewed adapter in a single-threaded VM process.

Use an empty private directory outside both worktrees. Restore the entire trusted
journal and repeat the identical command to resume. The last numbered JSON event
contains report on completion or a terminal block. No registered file is written.
"""

import argparse
import contextlib
import importlib
import os
import platform
import subprocess
import sys
from dataclasses import asdict
from importlib.metadata import version
from pathlib import Path

from .checkpoint import Journal, decode, digest, encode
from .interface import Key
from .runtime import evaluate, project

ROOT = Path(__file__).resolve().parents[3]
_PACKAGE = "tests.diagnostics.x315_impact"
_FILES = {
    "src/cleverly/estimators/_arm_leverage.py",
    "src/cleverly/estimators/_propensity_calibration.py",
    "src/cleverly/estimators/tmle.py",
}


def git(root, *args):
    return subprocess.check_output(["git", *args], cwd=root, text=True).strip()


def verify_sources(candidate, archive, head_sha, archive_sha):
    for root, sha in ((candidate, head_sha), (archive, archive_sha)):
        if git(root, "rev-parse", "HEAD") != sha or git(root, "status", "--porcelain", "-uall"):
            raise ValueError("wrong commit or dirty checkout")
    if git(candidate, "merge-base", archive_sha, head_sha) != archive_sha:
        raise ValueError("incorporate the pinned main before measuring")
    changes = git(
        candidate,
        "diff",
        "--name-only",
        "--no-renames",
        archive_sha,
        head_sha,
        "--",
        "src",
        "tests/studies",
        "tests/canonical",
    )
    if set(changes.splitlines()) != _FILES:
        raise ValueError("unexpected library, study or canonical difference")
    return {
        sha: digest(
            git(
                root,
                "ls-tree",
                "-r",
                sha,
                "--",
                "src",
                "tests/studies",
                "tests/canonical",
                "tests/diagnostics/x315_impact",
            )
        )
        for root, sha in ((candidate, head_sha), (archive, archive_sha))
    }


def _build(adapter, registration, root):
    import cleverly
    import tests.studies

    if (
        Path(cleverly.__file__).resolve().parent != root / "src/cleverly"
        or Path(tests.studies.__file__).resolve().parent != root / "tests/studies"
    ):
        raise ValueError("library or studies imported from wrong checkout")
    module = importlib.import_module(f"{_PACKAGE}.{adapter}")
    if Path(module.__file__).resolve().parent != Path(__file__).resolve().parent:
        raise ValueError("wrong adapter checkout")
    return module.build(registration)


def _worker():
    request = decode(sys.stdin.buffer.read())
    with contextlib.redirect_stdout(sys.stderr):
        adapter = _build(request["adapter"], request["registration"], Path.cwd())
        if hasattr(adapter, "configure"):
            adapter.configure(request["preflight"])
        reading = evaluate(adapter, Key(**request["key"]), force=False, trace=True)
    sys.stdout.buffer.write(encode(reading))


# Only supply the candidate's diagnostic package, never its src or tests/studies.
# -P keeps cwd off the automatic search path, retaining the fixed hash seed.
_BOOT = """
import sys
from pathlib import Path
sys.path[:0] = [str(Path.cwd()), str(Path.cwd() / 'src')]
import importlib.util
import tests.diagnostics
name = 'tests.diagnostics.x315_impact'
spec = importlib.util.spec_from_file_location(name, Path(sys.argv[1]) / 'x315_impact/__init__.py')
package = importlib.util.module_from_spec(spec)
sys.modules[name] = package
tests.diagnostics.x315_impact = package
spec.loader.exec_module(package)
from tests.diagnostics.x315_impact.run import _worker
_worker()
"""


def archived(options, key, preflight):
    request = {
        "adapter": options.adapter,
        "registration": options.registration,
        "key": asdict(key),
        "preflight": preflight,
    }
    output = subprocess.check_output(
        [sys.executable, "-P", "-B", "-c", _BOOT, str(ROOT / "tests/diagnostics")],
        cwd=options.archive,
        input=encode(request),
        env={**os.environ, "PYTHONPATH": "", "PYTHONNOUSERSITE": "1"},
    )
    return decode(output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("adapter", "registration", "head-sha", "archive-sha"):
        parser.add_argument("--" + name, required=True)
    parser.add_argument("--archive", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    options = parser.parse_args()
    archive = options.archive.resolve()
    if os.name != "posix" or not options.adapter.isidentifier():
        parser.error("run on the POSIX study VM with a local adapter module name")
    if any(options.output.resolve().is_relative_to(path) for path in (ROOT, archive)):
        parser.error("keep output outside both worktrees")
    threads = (
        "OPENBLAS_NUM_THREADS",
        "OMP_NUM_THREADS",
        "MKL_NUM_THREADS",
        "VECLIB_MAXIMUM_THREADS",
        "NUMEXPR_NUM_THREADS",
        "CLEVERLY_THREAD_LIMIT",
    )
    if any(os.getenv(name) != "1" for name in threads) or os.getenv("PYTHONHASHSEED") != "0":
        parser.error(f"require PYTHONHASHSEED=0 and 1 for {threads}")
    sources = verify_sources(ROOT, archive, options.head_sha, options.archive_sha)
    packages = (
        "numpy",
        "pandas",
        "scipy",
        "scikit-learn",
        "pyarrow",
        "narwhals",
        "joblib",
        "threadpoolctl",
    )
    identity = {
        "registration": options.registration,
        "adapter": options.adapter,
        "sources": sources,
        "python": platform.python_version(),
        "versions": {pkg: version(pkg) for pkg in packages},
    }
    adapter = _build(options.adapter, options.registration, ROOT)
    journal = Journal(options.output, identity)
    report = project(adapter, lambda key, data: archived(options, key, data), journal)
    print(encode(report).decode())
    if report["status"] == "blocked":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
