"""The support key of each X75 composition: a fit reads only the rows that measured it.

``mtp-tuning`` (rows ``G41``) measured a tuned cap on a dose with no atoms, and no study has yet
measured a fitted policy.  So a fit whose tuned cap moves a dose with declared atoms carries
``tuned_atoms``, and a fitted policy carries ``fitted_policy`` and not ``tuned_cap``: neither
reads ``supported`` from a ``G41`` row.  Each key here is the one the fit itself builds.
"""

from __future__ import annotations

import warnings
from typing import Any

import pytest

import cleverly._support as support
from tests.unit import _tuned_sweep_kinds as kinds

#: Each kind's options that the key must hold, and the options it must not hold.
EXPECTED: dict[str, tuple[set[str], set[str]]] = {
    "shift+tuned": ({"tuned_cap"}, {"tuned_atoms", "fitted_policy"}),
    "shift+tuned+atoms": ({"tuned_cap", "tuned_atoms"}, {"fitted_policy"}),
    "shift+fitted": ({"fitted_policy"}, {"tuned_cap", "tuned_atoms"}),
    "ltmle_tuned_repeats": ({"tuned_cap"}, {"tuned_atoms", "fitted_policy"}),
    "ltmle_tuned_atoms": ({"tuned_cap", "tuned_atoms"}, {"fitted_policy"}),
    "ltmle_fitted": ({"fitted_policy"}, {"tuned_cap", "tuned_atoms"}),
}


def _fit(kind: str) -> tuple[Any, list[Any]]:
    keys: list[Any] = []
    name = "point_key" if kind.startswith("shift") else "longitudinal_key"
    real = getattr(support, name)

    def spy(*args: Any, **kwargs: Any) -> Any:
        found = real(*args, **kwargs)
        keys.append(found[0])
        return found

    with pytest.MonkeyPatch.context() as patch, warnings.catch_warnings():
        patch.setattr(support, name, spy)
        warnings.simplefilter("ignore")
        return kinds.FITS[kind](), keys


@pytest.mark.parametrize("kind", list(EXPECTED))
def test_each_kind_keys_its_own_options(kind: str) -> None:
    _, keys = _fit(kind)
    assert keys
    held, absent = EXPECTED[kind]
    for key in keys:
        options = {name for name, value in key.options if value is True}
        assert held <= options, (kind, options)
        assert not absent & options, (kind, options)


@pytest.mark.parametrize("kind", ["ltmle_tuned_atoms", "ltmle_fitted", "shift+tuned+atoms"])
def test_no_unmeasured_composition_reads_supported(kind: str) -> None:
    result, _ = _fit(kind)
    labels = set(result.to_frame()["support"])
    assert "supported" not in labels, labels


def _a1_tuned_a2_moves_an_atom(atoms: bool) -> tuple[Any, list[Any]]:
    """Node 1 tuned on the population target; node 2 a declared cap that moves atom 0 onto
    atom 1 and holds atom 1, on the panel with or without the atoms declared."""
    from cleverly.interventions import DoseQuantile, Shift
    from cleverly.longitudinal import DynamicRegimen
    from tests import law_q_tuned as lawq

    regimen = DynamicRegimen(
        "tuned",
        (Shift(1.0, cap=DoseQuantile(0.5), target="population"), Shift(1.0, cap=1.5)),
    )
    frame = kinds.atoms_panel() if atoms else lawq.sample(400, 3)
    columns = {"columns": {"dose_atoms": {"A2": (0.0, 1.0)}}} if atoms else {}
    keys: list[Any] = []
    real = support.longitudinal_key

    def spy(*args: Any, **kwargs: Any) -> Any:
        found = real(*args, **kwargs)
        keys.append(found[0])
        return found

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(support, "longitudinal_key", spy)
        result = kinds._panel_fit([regimen], frame, n_folds=1, **columns)
    return result, keys


def test_declared_atoms_at_an_untuned_node_are_keyed() -> None:
    """A declared atom at a node whose cap is not tuned still keys ``dose_atoms``: the tuned
    rows (``G41``, ``mtp-tuning``) measured no atom, so the fit does not read ``supported``.
    Without the declaration the same plan's key differs only in that option."""
    result, keys = _a1_tuned_a2_moves_an_atom(atoms=True)
    _, plain = _a1_tuned_a2_moves_an_atom(atoms=False)
    assert keys and plain
    for key in keys:
        options = dict(key.options)
        assert options["dose_atoms"] is True
        assert options["tuned_cap"] is True and options["tuned_atoms"] is False
    assert "supported" not in set(result.to_frame()["support"])
    for key, other in zip(keys, plain, strict=True):
        assert dict(other.options)["dose_atoms"] is False
        assert {k: v for k, v in key.options if k != "dose_atoms"} == {
            k: v for k, v in other.options if k != "dose_atoms"
        }
        assert {axis: value for axis, value in key.axes().items() if axis != "options"} == {
            axis: value for axis, value in other.axes().items() if axis != "options"
        }


def test_the_atom_helper_reads_a_vector_component() -> None:
    from types import SimpleNamespace

    assert not support.declares_dose_atoms(SimpleNamespace(dose_atoms=()))
    assert not support.declares_dose_atoms(SimpleNamespace(dose_atoms=((), ())))
    assert support.declares_dose_atoms(SimpleNamespace(dose_atoms=((), (0.0,))))
    assert not support.declares_dose_atoms(SimpleNamespace(dose_atoms=((("A", ()),),)))
    assert support.declares_dose_atoms(SimpleNamespace(dose_atoms=((("A", (0.0,)),),)))
