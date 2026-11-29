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
