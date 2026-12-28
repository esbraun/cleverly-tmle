"""Two rows license a fit with more targets than their study fitted, because no number moves.

A study's label belongs to a number. When a fit reports the same estimate, standard error and
limits, bit for bit, whether or not other targets are requested, the study of the smaller request
measured the number of the larger one. ``SAME_NUMBERS`` in ``test_support_scope_sources.py`` names
the rows that rest on this rule and the test here that shows it. :func:`shows` binds each test to
its row and to the families that its larger fit adds, and the test checks both on its own fits. Each
test has a control: a change that must move the numbers, so that an equality of constants cannot
pass.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable
from typing import Any

import pytest

from cleverly._support import _ARM_FAMILIES, registered_rows
from tests.studies import canonical_ctmle_oat_per_arm_parametric as c11
from tests.studies import known_mechanism_law
from tests.studies.canonical_known_mechanism import fit_cleverly

pytestmark = pytest.mark.xdist_group("support_same_numbers")

ROWS = {row.id: row for row in registered_rows()}
POPULATION = ("ey_obs", "par", "paf")
#: Every target of the families ``P1`` to ``P3`` that a binary treatment has.
ARM_TARGETS = ("ate", "ey1", "ey0", "rr", "or", "att", "atc")


#: The row, and the families that the larger fit adds, by the name of the test that shows the rule.
SHOWN: dict[str, tuple[str, frozenset[str]]] = {}


def shows(row: str, *extra: str) -> Callable[[Callable[..., None]], Callable[..., None]]:
    """Record in :data:`SHOWN` that a test compares a fit of ``row`` with one that adds ``extra``."""

    def register(test: Callable[..., None]) -> Callable[..., None]:
        SHOWN[test.__name__] = (row, frozenset(extra))
        return test

    return register


def added(larger: Any, small: Any) -> frozenset[str]:
    """The families that only the larger fit reports."""
    families = [{_ARM_FAMILIES[name] for name in fit.estimates} for fit in (larger, small)]
    return frozenset(families[0] - families[1])


def numbers(result: Any, names: Iterable[str]) -> dict[str, tuple[float, ...]]:
    """The estimate, the standard error and both limits of each target."""
    return {
        name: (result[name].psi, result[name].std_error, *result[name].ci, result[name].variance)
        for name in names
    }


@shows("C11.binary", "P4")
@pytest.mark.parametrize(("n", "seed"), [(500, 0), (1_500, 1), (1_500, 2)])
def test_the_c11_ratios_do_not_read_the_population_targets(n: int, seed: int) -> None:
    """``C11.binary``: each arm mean solves its own equation, and ``ey_obs`` adds another one."""
    frame = c11.sample("binary_active", n, seed)
    small = c11.fit_cleverly(frame, c11.Fit("small", estimands=c11.BINARY_ESTIMANDS))
    larger = c11.fit_cleverly(
        frame, c11.Fit("larger", estimands=(*c11.BINARY_ESTIMANDS, *POPULATION))
    )
    assert set(small.estimates) == set(c11.BINARY_ESTIMANDS)
    assert set(larger.estimates) == {*c11.BINARY_ESTIMANDS, *POPULATION}
    assert added(larger, small) == {"P4"}
    assert numbers(larger, c11.BINARY_ESTIMANDS) == numbers(small, c11.BINARY_ESTIMANDS)
    for name in ("rr", "or"):
        assert (larger[name].support.label, larger[name].support.row) == ("supported", "C11.binary")
    # Control: a truncation that binds moves every one of the five targets.
    moved = c11.fit_cleverly(
        frame, c11.Fit("moved", estimands=c11.BINARY_ESTIMANDS, g_bounds=(0.35, 0.65))
    )
    for name in c11.BINARY_ESTIMANDS:
        assert numbers(moved, (name,)) != numbers(small, (name,))


def percentile(result: Any) -> tuple[float, ...]:
    """The numbers of the ATE, with its percentile limits."""
    (wald,) = numbers(result, ("ate",)).values()
    return (*wald, *result["ate"].bootstrap.ci)


@shows("T31", "P2", "P3")
def test_the_t31_percentile_interval_does_not_read_the_other_targets() -> None:
    """``T31``: a refit draws the same rows, and each arm mean has its own fluctuation.

    Both fits run the refits that the study ran, so the ATE reads its supported label in both.
    """
    frame = known_mechanism_law.sample(3_000, 3)

    def fit(estimands: tuple[str, ...], random_state: int = 5) -> Any:
        return fit_cleverly(frame, estimands=estimands, n_bootstrap=200, random_state=random_state)

    assert ROWS["T31"].key.family == {"P1", "P2", "P3"}
    small, larger = fit(("ate",)), fit(ARM_TARGETS)
    assert set(small.estimates) == {"ate"}
    assert set(larger.estimates) == set(ARM_TARGETS)
    assert added(larger, small) == {"P2", "P3"}
    assert percentile(larger) == percentile(small)
    # The ATE alone has a supported percentile interval, whatever else the fit reports.
    assert small["ate"].bootstrap.support.label == "supported"
    labels = {name: larger[name].bootstrap.support.label for name in ARM_TARGETS}
    assert labels == {name: "supported" if name == "ate" else "experimental" for name in labels}
    assert larger["ate"].support.row == "T31"
    # Control: another bootstrap seed keeps the Wald numbers and moves the percentile limits.
    other = fit(("ate",), random_state=6)
    assert numbers(other, ("ate",)) == numbers(small, ("ate",))
    assert percentile(other) != percentile(small)
