"""Two rows license a fit with more targets than their study fitted, because no number moves.

A study's label belongs to a number. When a fit reports the same estimate, standard error and
limits, bit for bit, whether or not other targets are requested, the study of the smaller request
measured the number of the larger one. ``SAME_NUMBERS`` in ``test_support_scope_sources.py`` names
the rows that rest on this rule and the test here that shows it. Each test has a control: a change
that must move the numbers, so that an equality of constants cannot pass.
"""

from __future__ import annotations

from collections.abc import Iterable
from typing import Any

import pytest

from cleverly._support import registered_rows
from tests.studies import canonical_ctmle_oat_per_arm_parametric as c11
from tests.studies import known_mechanism_law
from tests.studies.canonical_known_mechanism import fit_cleverly

pytestmark = pytest.mark.xdist_group("support_same_numbers")

ROWS = {row.id: row for row in registered_rows()}
POPULATION = ("ey_obs", "par", "paf")
#: Every target of the families ``P1`` to ``P3`` that a binary treatment has.
ARM_TARGETS = ("ate", "ey1", "ey0", "rr", "or", "att", "atc")


def numbers(result: Any, names: Iterable[str]) -> dict[str, tuple[float, ...]]:
    """The estimate, the standard error and both limits of each target."""
    return {
        name: (result[name].psi, result[name].std_error, *result[name].ci, result[name].variance)
        for name in names
    }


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


def test_the_t31_percentile_interval_does_not_read_the_other_targets() -> None:
    """``T31``: a refit draws the same rows, and each arm mean has its own fluctuation."""
    frame = known_mechanism_law.sample(1_000, 3)

    def fit(estimands: tuple[str, ...], random_state: int = 5) -> Any:
        return fit_cleverly(frame, estimands=estimands, n_bootstrap=20, random_state=random_state)

    assert ROWS["T31"].key.family == {"P1", "P2", "P3"}
    small, larger = fit(("ate",)), fit(ARM_TARGETS)
    assert set(small.estimates) == {"ate"}
    assert set(larger.estimates) == set(ARM_TARGETS)
    assert percentile(larger) == percentile(small)
    # Control: another bootstrap seed keeps the Wald numbers and moves the percentile limits.
    other = fit(("ate",), random_state=6)
    assert numbers(other, ("ate",)) == numbers(small, ("ate",))
    assert percentile(other) != percentile(small)


def test_the_ate_alone_has_a_supported_t31_percentile_interval() -> None:
    """At the refits that the study ran, and for a fit that reports every target of the row."""
    frame = known_mechanism_law.sample(3_000, 3)
    result = fit_cleverly(frame, estimands=ARM_TARGETS, n_bootstrap=200, random_state=5)
    labels = {name: result[name].bootstrap.support.label for name in ARM_TARGETS}
    assert labels == {name: "supported" if name == "ate" else "experimental" for name in labels}
    assert result["ate"].support.row == "T31"
