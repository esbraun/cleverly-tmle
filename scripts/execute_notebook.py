"""Execute and provenance-stamp a committed notebook artifact.

Running this needs a network connection, a ``python3`` kernel, and the time it takes to refit
every estimator the notebook fits. Documentation builds stay offline and render the committed
outputs.

The stamp itself is built by :mod:`tests.notebooks`, which also says which half of it the fast
suite asserts equal. Keeping the digests there lets ordinary verification avoid a kernel. The
executor's mutation controls still import :mod:`nbclient` to check its execution policy.

``--check`` re-executes without writing and reports each cell whose non-image output moved. It
compares stream, HTML, JSON, and other MIME payloads. A digest cannot see a library change that
moves a published number while every cell keeps its bytes. That is not hypothetical: one
re-execution moved the TWINS estimate from ``-0.0651`` to ``-0.0639`` with the code cells
untouched. The fast suite also replays each offline notebook's cells in-process and compares their
printed text with the stored text (:mod:`tests.notebook_freshness`); ``--check`` is the full,
kernel-backed version of that comparison, and the only one that reaches the TWINS notebook.
"""

from __future__ import annotations

import argparse
import difflib
import json
import os
import re
import sys
from pathlib import Path
from typing import Any

import nbformat
from jupyter_client.kernelspec import KernelSpecManager
from nbclient import NotebookClient

#: The wall clock a fit prints in its provenance stamp.  The prefix holds this mask to the
#: package-owned provenance line.  A date printed by an analysis remains result-bearing text.
WALL_CLOCK = re.compile(
    r"(?P<prefix>data [0-9a-f]+ \| folds [0-9a-f]+ \| cleverly [^|\n]+ \| )"
    r"\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}(?:[+-]\d{2}:\d{2}|Z)?"
)

#: The file name a kernel gives each cell, which a warning's stream text quotes.  It carries the
#: kernel's process id, so it differs on every run and is never a result.
KERNEL_CELL_FILE = re.compile(r"[^\s\"']*ipykernel_\d+[/\\]+\d+\.py")

#: The ``text/plain`` repr a kernel stores beside a figure's image, such as
#: ``<Figure size 700x450 with 1 Axes>``.  Its pixel size follows ``figure.dpi``, which a
#: platform's matplotlibrc sets, and the published page shows the image, not this text.  The
#: fast tier's copy is ``tests.notebook_freshness.FIGURE_REPRS``; this script stays importable
#: without the test package.
FIGURE_REPR = ("<Figure", "Figure(", "<Axes", "<matplotlib.")

#: Native thread pools default to every core, which differs between machines.  The kernel runs
#: with one thread so that a learner's floating-point reductions do not depend on the machine.
SINGLE_THREAD_ENVIRONMENT = {
    "OMP_NUM_THREADS": "1",
    "OPENBLAS_NUM_THREADS": "1",
    "MKL_NUM_THREADS": "1",
    "CLEVERLY_THREAD_LIMIT": "1",
}


def kernel_environment() -> dict[str, str]:
    """The environment the kernel starts with: this process's, made machine-independent.

    Native thread pools run one thread (:data:`SINGLE_THREAD_ENVIRONMENT`), and matplotlib reads
    its own bundled defaults rather than a machine's matplotlibrc.  A site or user rc file can
    set ``figure.dpi`` or a font, which would change every published figure and its repr on that
    machine alone.
    """
    import matplotlib

    defaults = Path(matplotlib.get_data_path()) / "matplotlibrc"
    return {**os.environ, **SINGLE_THREAD_ENVIRONMENT, "MATPLOTLIBRC": str(defaults)}


#: :class:`~nbclient.NotebookClient` skips cells tagged ``skip-execution`` by default.  A
#: private tag that the preflight rejects forces every nonblank code cell through the kernel.
NEVER_SKIP_TAG = "__cleverly_never_skip__"


def _mask_wall_clock(value: Any) -> Any:
    """Mask package provenance clocks and kernel cell file names, and preserve other values."""
    if isinstance(value, str):
        masked = WALL_CLOCK.sub(r"\g<prefix><wall clock>", value)
        return KERNEL_CELL_FILE.sub("<kernel cell>", masked)
    if isinstance(value, list):
        return [_mask_wall_clock(item) for item in value]
    if isinstance(value, dict):
        return {key: _mask_wall_clock(item) for key, item in value.items()}
    return value


def _merged_streams(outputs: Any) -> list[Any]:
    """Merge each run of consecutive stream outputs that share a name into one output.

    The kernel flushes one ``print`` as however many stream messages its I/O thread happens to
    send, so two runs of the same cell can store the same text in a different number of chunks.
    Only a run of adjacent same-name streams merges.  A display between two prints, or a switch
    from ``stdout`` to ``stderr``, stays a boundary, because that order is part of what a reader
    sees.  Stream text is a string here, because :func:`nbformat.read` rejoins stored lines.
    """
    merged: list[Any] = []
    for output in outputs:
        previous = merged[-1] if merged else None
        if (
            output.get("output_type") == "stream"
            and previous is not None
            and previous.get("output_type") == "stream"
            and previous.get("name") == output.get("name")
        ):
            merged[-1] = {**previous, "text": previous["text"] + output["text"]}
        else:
            merged.append(output)
    return merged


def _is_figure_repr(payload: Any) -> bool:
    """Whether a ``text/plain`` payload is the repr a kernel stores beside a figure's image."""
    text = "".join(payload) if isinstance(payload, list) else str(payload)
    return text.lstrip().startswith(FIGURE_REPR)


def _streams_last(outputs: list[Any]) -> list[Any]:
    """Move the ``stderr`` stream after every other output of the cell.

    A kernel sends ``stdout`` and ``stderr`` on separate channels, so whether a warning lands
    before or after the printed table depends on timing, not on the code.  ``stdout`` keeps its
    place among the displays, because that order is what the code prints.
    """
    errors = [o for o in outputs if o.get("output_type") == "stream" and o.get("name") == "stderr"]
    if not errors:
        return outputs
    rest = [
        o for o in outputs if not (o.get("output_type") == "stream" and o.get("name") == "stderr")
    ]
    joined = {**errors[0], "text": "".join(o["text"] for o in errors)}
    return [*rest, joined]


def comparable_outputs(notebook: Any) -> dict[str, list[str]]:
    """Map each cell id to its canonical non-image outputs.

    Raster and vector images are left out because renderers can change their bytes without moving
    an estimate, and so is the ``text/plain`` figure repr stored beside an image, whose pixel
    size follows the platform's ``figure.dpi``.  A kernel's cell file name in a warning is
    masked.  Stream text and every non-image MIME payload remain, including HTML and JSON tables
    that a documentation build can publish.  Adjacent same-name streams merge first, as
    :func:`_merged_streams` explains, and before the wall-clock mask so that a clock split across
    two chunks is still masked.
    """
    collected: dict[str, list[str]] = {}
    for cell in notebook["cells"]:
        if cell["cell_type"] != "code":
            continue
        outputs = []
        for output in _streams_last(_merged_streams(cell.get("outputs", ()))):
            comparable: dict[str, Any] = {"output_type": output.get("output_type")}
            if "name" in output:
                comparable["name"] = output["name"]
            if "text" in output:
                comparable["text"] = output["text"]
            if "data" in output:
                data = output["data"]
                has_image = any(mime.startswith("image/") for mime in data)
                comparable["data"] = {
                    mime: payload
                    for mime, payload in data.items()
                    if not mime.startswith("image/")
                    and not (mime == "text/plain" and has_image and _is_figure_repr(payload))
                }
            for key in ("ename", "evalue", "traceback"):
                if key in output:
                    comparable[key] = output[key]
            outputs.append(
                json.dumps(
                    _mask_wall_clock(comparable),
                    ensure_ascii=False,
                    separators=(",", ":"),
                    sort_keys=True,
                )
            )
        collected[cell["id"]] = outputs
    return collected


def validate_notebook_path(path: Path, *, repository_root: Path) -> Path:
    """Return a reader-facing notebook path, before any of its code can run."""
    resolved_root = repository_root.resolve()
    resolved = path.resolve()
    try:
        relative = resolved.relative_to(resolved_root)
    except ValueError as error:
        raise ValueError(f"notebook is outside the repository: {resolved}") from error
    if relative.suffix.casefold() != ".ipynb" or not resolved.is_file():
        raise ValueError(f"notebook is not a readable .ipynb file: {relative.as_posix()}")
    if not relative.parts or relative.parts[0] != "docs":
        raise ValueError(f"notebook is not reader-facing documentation: {relative.as_posix()}")
    excluded = {"_build", "generated", ".ipynb_checkpoints"}
    if excluded.intersection(relative.parts):
        raise ValueError(f"notebook is generated or autosaved content: {relative.as_posix()}")
    return resolved


def validate_execution_environment(*, repository_root: Path) -> None:
    """Refuse a kernel or editable install that points outside this checkout."""
    import cleverly

    expected = (repository_root / "src" / "cleverly").resolve()
    imported = Path(cleverly.__file__).resolve().parent
    if imported != expected:
        raise ValueError(
            f"import cleverly resolves to {imported}, not this checkout's source at {expected}"
        )
    executable = KernelSpecManager().get_kernel_spec("python3").argv[0]
    generic = {
        "python",
        f"python{sys.version_info.major}",
        f"python{sys.version_info.major}.{sys.version_info.minor}",
    }
    same_executable = Path(executable).resolve() == Path(sys.executable).resolve()
    if executable not in generic and not same_executable:
        raise ValueError(
            f"the python3 kernelspec names {executable!r}, not the current interpreter"
        )


def _relative_warning_paths(notebook: Any, repository_root: Path) -> None:
    """Keep checkout paths out of Python warning locations in the published output.

    Only warning headers from the package in this checkout qualify. Keep the file,
    line number, category, warning text and any source excerpt. A kernel can split
    one warning across adjacent stderr messages, even in the middle of the path.
    """
    location = re.compile(
        r"^"
        + re.escape(str(repository_root))
        + r"[\\/](src[\\/]cleverly[\\/](?:\w+[\\/])*\w+\.py)(?=:\d+: \w*Warning:)",
        re.MULTILINE,
    )
    for cell in notebook["cells"]:
        outputs = cell.get("outputs", [])
        start = 0
        while start < len(outputs):
            end = start
            while (
                end < len(outputs)
                and outputs[end].get("output_type") == "stream"
                and outputs[end].get("name") == "stderr"
            ):
                end += 1
            if end > start:
                text = "".join(output["text"] for output in outputs[start:end])
                local = location.sub(lambda match: match[1].replace("\\", "/"), text)
                if local != text:
                    outputs[start]["text"] = local
                    del outputs[start + 1 : end]
                    end = start + 1
            start = max(end, start + 1)


def execute_notebook(notebook: Any, *, timeout: int, repository_root: Path) -> None:
    """Execute every nonblank code cell with skipping and tolerated errors disabled."""
    blank = [
        cell.get("id")
        for cell in notebook["cells"]
        if cell["cell_type"] == "code" and not str(cell.get("source", "")).strip()
    ]
    if blank:
        raise ValueError(f"blank code cell(s) cannot carry an execution artifact: {blank}")
    reserved = [
        cell.get("id")
        for cell in notebook["cells"]
        if cell["cell_type"] == "code"
        and NEVER_SKIP_TAG in cell.get("metadata", {}).get("tags", ())
    ]
    if reserved:
        raise ValueError(
            f"code cell(s) use the executor's reserved tag {NEVER_SKIP_TAG!r}: {reserved}"
        )
    NotebookClient(
        notebook,
        timeout=timeout,
        kernel_name="python3",
        resources={"metadata": {"path": str(repository_root)}},
        skip_cells_with_tag=NEVER_SKIP_TAG,
        force_raise_errors=True,
    ).execute(env=kernel_environment())
    _relative_warning_paths(notebook, repository_root)


def write_notebook(notebook: Any, path: Path) -> None:
    """Write ``notebook`` to ``path`` with line-feed endings on every platform.

    :func:`nbformat.write` opens a path in text mode, which writes carriage returns on Windows.
    The digests read parsed JSON and ignore that, but ``.gitattributes`` stores every text file
    with line feeds. A carriage-return copy then shows as a whole-file change in the working tree.
    """
    with path.open("w", encoding="utf-8", newline="\n") as handle:
        nbformat.write(notebook, handle)


def main() -> None:
    """Execute the notebook named on the command line, then write its stamp back.

    ``python scripts/execute_notebook.py <path>`` puts ``scripts/`` on the import path and not
    the repository root, so the stamp module is importable only after the first line here.
    That command is the one the stamp records and the one the contributor documentation gives,
    so the path repair belongs in the script rather than in an instruction to export
    ``PYTHONPATH``.
    """
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from tests.notebooks import REPOSITORY_ROOT, notebook_execution_stamp

    parser = argparse.ArgumentParser()
    parser.add_argument("notebook", type=Path)
    parser.add_argument("--timeout", type=int, default=900)
    parser.add_argument(
        "--check",
        action="store_true",
        help="re-execute and report moved non-image output without writing the notebook",
    )
    args = parser.parse_args()

    try:
        path = validate_notebook_path(args.notebook, repository_root=REPOSITORY_ROOT)
        validate_execution_environment(repository_root=REPOSITORY_ROOT)
    except ValueError as error:
        parser.error(str(error))
    notebook = nbformat.read(path, as_version=4)
    stored = comparable_outputs(notebook)
    try:
        execute_notebook(notebook, timeout=args.timeout, repository_root=REPOSITORY_ROOT)
    except ValueError as error:
        parser.error(str(error))

    if args.check:
        fresh = comparable_outputs(notebook)
        moved = sorted(set(stored) | set(fresh), key=str)
        moved = [cell for cell in moved if stored.get(cell) != fresh.get(cell)]
        if moved:
            relative = path.relative_to(REPOSITORY_ROOT).as_posix()
            print(f"{relative} produced different non-image output in {moved}")
            for cell in moved:
                difference = difflib.unified_diff(
                    stored.get(cell, []),
                    fresh.get(cell, []),
                    fromfile=f"stored:{cell}",
                    tofile=f"fresh:{cell}",
                    lineterm="",
                )
                print("\n".join(difference))
            print("Read the difference before you regenerate. The stored artifact is what the")
            print("published prose interprets.")
            raise SystemExit(1)
        print(f"{path.name}: every cell reproduced its stored non-image output")
        return

    notebook.metadata["cleverly_execution"] = notebook_execution_stamp(notebook, path)
    write_notebook(notebook, path)


if __name__ == "__main__":
    main()
