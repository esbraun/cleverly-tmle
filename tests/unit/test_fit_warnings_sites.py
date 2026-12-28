"""Every warning of the package goes through the recorder ``cleverly._warnings.warn``.

A direct ``warnings.warn`` shows on the screen and is missing from ``result.fit_warnings``, which
no fit that stays silent reveals. ``test_fit_warnings.py`` checks the recorder on fits.
"""

from __future__ import annotations

import ast
from pathlib import Path

import cleverly

SOURCE = Path(cleverly.__file__).parent


def _direct_warn_calls(path: Path) -> list[str]:
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    found = []
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom) and node.module == "warnings":
            found.extend(
                f"{path}:{node.lineno} imports warn" for name in node.names if name.name == "warn"
            )
        if (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and node.func.attr == "warn"
            and isinstance(node.func.value, ast.Name)
            and node.func.value.id == "warnings"
        ):
            found.append(f"{path}:{node.lineno} calls warnings.warn")
    return found


def test_every_package_warning_goes_through_the_recorder() -> None:
    files = [path for path in SOURCE.rglob("*.py") if path.name != "_warnings.py"]
    assert len(files) > 100
    found = [item for path in files for item in _direct_warn_calls(path)]
    assert found == []


def test_the_source_check_finds_both_forms(tmp_path: Path) -> None:
    """Witness: the scan above sees a direct call and an imported ``warn``."""
    sample = tmp_path / "sample.py"
    sample.write_text("import warnings\nfrom warnings import warn\nwarnings.warn('x')\n")
    assert len(_direct_warn_calls(sample)) == 2
