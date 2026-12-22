"""The evidence manifest's mediation section against the engine and the finite law (plan X5 7).

Mediation parameters are indexed by a pair of treatment levels and a functional, not by a
``Target``, so ``docs/technical-reference/evidence.md`` gives them their own section,
"Mediation estimands outside the target registry".  The gate is bidirectional: every name the
engine reports for either functional appears in the section's first column, every name the
column backticks is one the engine reports, every instrument the section cites exists, and each
functional branch the section names is a function of :mod:`tests.discrete_law_mediation`.
"""

from __future__ import annotations

import re

import pytest

from cleverly.estimators.mediation import (
    MEDIATION_MEASURED,
    block_name,
    effect_names,
    incremental_block_names,
    incremental_effect_names,
)
from tests import discrete_law_mediation as law_module
from tests.studies import _mediation_static_law as static_law
from tests.studies import mediation_incremental, mediation_static
from tests.studies.evidence.registry import ROOT

HEADING = "## Mediation estimands outside the target registry"
#: The functional branches of the finite law the section names, by the functional they state.
BRANCHES = {"interventional": "theta", "natural": "no_z_formula", "incremental": "ipsi_truth"}
#: The placeholder the section writes for an incremental intervention's label.
LABEL = "<L>"


def _section() -> str:
    text = (ROOT / "docs" / "technical-reference" / "evidence.md").read_text(encoding="utf-8")
    assert HEADING in text
    return text.split(HEADING, 1)[1].split("\n## ", 1)[0]


def _first_column_names(section: str) -> set[str]:
    rows = [line for line in section.splitlines() if line.startswith("| ") and "---" not in line]
    names: set[str] = set()
    for row in rows[1:]:
        # A pipe inside a table cell is escaped, ``\|``, and the name carries a bare one.
        cell = row.split(" | ")[0]
        names.update(name.replace("\\|", "|") for name in re.findall(r"`([^`]+)`", cell))
    return names


def _reported() -> set[str]:
    blocks = {block_name(a, b) for a, b in ((1, 1), (1, 0), (0, 0))}
    effects = {
        name
        for functional in ("interventional", "natural")
        for scale in ("difference", "ratio")
        for name in effect_names(functional, scale)
    }
    incremental = {*incremental_block_names((LABEL,)), *incremental_effect_names(LABEL)}
    return blocks | effects | incremental


def test_every_reported_name_has_a_row_and_every_row_names_a_reported_name() -> None:
    names = _first_column_names(_section())
    assert names == _reported()


def test_every_cited_instrument_exists() -> None:
    section = _section()
    cited = set(re.findall(r"`(tests/[\w/]+\.py)`", section))
    assert cited
    for path in sorted(cited):
        assert (ROOT / path).is_file(), path


@pytest.mark.parametrize(("functional", "branch"), sorted(BRANCHES.items()))
def test_each_functional_names_its_branch_of_the_finite_law(functional: str, branch: str) -> None:
    section = _section()
    assert f"`{branch}`" in section, functional
    assert callable(getattr(law_module, branch))


def test_a_name_the_engine_does_not_report_fails_the_gate() -> None:
    """The deliberate-mutation control: a row naming an unknown effect breaks the equality."""
    section = _section().replace("`nte`", "`nte_total`", 1)
    assert _first_column_names(section) != _reported()


def _measured_by_the_studies() -> dict[tuple[str, bool, str], tuple[str, frozenset[str]]]:
    """The configurations and scales of the studies' calibration labels.

    A law with ``Z`` licenses the interventional effects. A law without it licenses the natural
    and the interventional ones, because their fits are equal
    (``test_without_a_confounder_the_interventional_labels_are_the_natural_ones``).
    """
    scales: dict[tuple[str, bool, str], tuple[str, set[str]]] = {}
    for study, laws in (
        (mediation_static, mediation_static.CALIBRATION_LAWS),
        (mediation_incremental, mediation_incremental.LAWS),
    ):
        for name in laws:
            law = static_law.LAWS[name]
            if study is mediation_incremental:
                functionals: tuple[str, ...] = ("incremental",)
            else:
                functionals = ("interventional",) if law.has_z else ("interventional", "natural")
            labels = study.labels(name)
            assert set(labels) <= set(study.CALIBRATION_LABELS)
            found = {"ratio" if label.endswith("_rr") else "difference" for label in labels}
            for functional in functionals:
                key = (functional, law.has_z, "continuous" if law.continuous else "binary")
                scales.setdefault(key, (study.STUDY.slug, set()))[1].update(found)
    return {key: (study, frozenset(found)) for key, (study, found) in scales.items()}


def test_the_measured_table_is_what_the_studies_calibrate() -> None:
    """X224: a scale calibrated under one design licenses no other design."""
    assert {key: tuple(entry) for key, entry in MEDIATION_MEASURED.items()} == (
        _measured_by_the_studies()
    )
