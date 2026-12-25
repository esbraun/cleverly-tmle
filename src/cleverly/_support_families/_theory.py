"""The theory anchor of each target family that a support key can hold."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Final


@dataclass(frozen=True)
class TheoryAnchor:
    """Where the theory of one target family is checked.

    Parameters
    ----------
    row : str
        The first cell of the row of ``docs/technical-reference/evidence.md`` that covers the
        family. Empty when that page has no row for the family yet.
    instruments : tuple of str
        The exact-law and Gateaux files of the family, relative to the repository root.
    """

    row: str
    instruments: tuple[str, ...]


def _anchor(row: str, *instruments: str) -> TheoryAnchor:
    return TheoryAnchor(row, instruments)


#: The theory anchor of each family a key can hold. A family with no anchor has no exact-law or
#: theory row, and a fit that reports it is experimental.
FAMILY_THEORY: Final[Mapping[str, TheoryAnchor]] = {
    "P1": _anchor("`ate`", "tests/discrete_law.py", "tests/unit/test_influence_gateaux.py"),
    "P2": _anchor("`rr`", "tests/discrete_law.py", "tests/unit/test_influence_gateaux.py"),
    "P3": _anchor("`att`", "tests/discrete_law.py", "tests/unit/test_influence_gateaux.py"),
    "P4": _anchor("`par`", "tests/discrete_law.py", "tests/discrete_law_mar.py"),
    "P5": _anchor(
        "`ey_regime`", "tests/discrete_law.py", "tests/unit/test_influence_gateaux_regime.py"
    ),
    "P6": _anchor(
        "`ey_regime`", "tests/discrete_law.py", "tests/unit/test_influence_gateaux_regime.py"
    ),
    "P7": _anchor(
        "`ey_policy`", "tests/discrete_law_shift.py", "tests/unit/test_influence_gateaux_shift.py"
    ),
    "P8": _anchor(
        "`ey_rr_tilt`", "tests/discrete_law.py", "tests/unit/test_influence_gateaux_rr_tilt.py"
    ),
    "P9": _anchor(
        "`ey_ipsi`", "tests/discrete_law.py", "tests/unit/test_influence_gateaux_ipsi.py"
    ),
    "P10": _anchor("`msm`", "tests/discrete_law.py", "tests/unit/test_influence_gateaux_msm.py"),
    "P11": _anchor("`ey_learned_rule`", "tests/discrete_law.py"),
    "P12": _anchor("`ey_optimal_rule`", "tests/unit/test_learned_rule_optimal.py"),
    # P1 part (a): the exact-law point and influence-curve checks of both projections.
    "P13": _anchor(
        "`cate_projection`", "tests/discrete_law.py", "tests/unit/test_effect_modification_exact.py"
    ),
    "P14": _anchor(
        "`log_crr_projection`",
        "tests/discrete_law.py",
        "tests/unit/test_effect_modification_exact.py",
    ),
    "blips": _anchor(
        "structural nested mean model (`StructuralNestedMean`)",
        "tests/discrete_law_structural.py",
        "tests/unit/test_structural_nested_mean.py",
    ),
    "blip_projection": _anchor(
        "blip projection (`BlipProjection`)",
        "tests/discrete_law_blip.py",
        "tests/unit/test_blip_projection_exact.py",
    ),
    "end_of_study": _anchor(
        "end-of-study, static and dynamic regimens",
        "tests/discrete_law_longitudinal.py",
        "tests/unit/test_influence_gateaux_longitudinal.py",
    ),
    "survival": _anchor(
        "absorbing survival curve",
        "tests/discrete_law_survival.py",
        "tests/unit/test_influence_gateaux_survival.py",
    ),
    "competing": _anchor(
        "competing-risks cumulative incidence",
        "tests/discrete_law_competing.py",
        "tests/unit/test_influence_gateaux_competing.py",
    ),
    "repeated": _anchor(
        "repeated outcome means over horizons",
        "tests/discrete_law_repeated.py",
        "tests/unit/test_influence_gateaux_repeated.py",
    ),
    "regimens": _anchor(
        "end-of-study, static and dynamic regimens",
        "tests/discrete_law_longitudinal.py",
        "tests/unit/test_influence_gateaux_longitudinal.py",
    ),
    "static": _anchor(
        "end-of-study, static and dynamic regimens",
        "tests/discrete_law_longitudinal.py",
        "tests/unit/test_influence_gateaux_longitudinal.py",
    ),
    "msm": _anchor(
        "working model over regimen/horizon cells",
        "tests/discrete_law_longitudinal.py",
        "tests/unit/test_influence_gateaux_longitudinal_msm.py",
    ),
    "stochastic": _anchor(
        "known stochastic categorical policies",
        "tests/discrete_law_longitudinal_policy.py",
        "tests/unit/test_influence_gateaux_longitudinal_policy.py",
    ),
    "mtp": _anchor(
        "",
        "tests/discrete_law_longitudinal_mtp.py",
        "tests/unit/test_influence_gateaux_longitudinal_mtp.py",
    ),
    "tilt": _anchor(
        "",
        "tests/discrete_law_longitudinal_ipsi.py",
        "tests/unit/test_influence_gateaux_ipsi.py",
    ),
    # A known rule evaluated on simulated covariates (the parametric g-formula only): its exact
    # laws are the g-formula's own (W1 to W10 read rules on the simulated history).
    "rule": _anchor(
        "parametric g-formula (`ParametricGFormula`)",
        "tests/discrete_law_longitudinal.py",
        "tests/unit/test_parametric_gformula.py",
    ),
    "separable": _anchor(
        "separable effects on competing events",
        "tests/discrete_law_point_survival.py",
        "tests/unit/test_separable_effects_law.py",
    ),
    # X11 (b), (b2): with each fold's rules held fixed the learned fit is the known
    # ``DynamicRegimen`` fit bit for bit, so the dynamic-rule oracle covers it fold by fold at
    # two nodes; at three the K-node witnesses tie it to the known fit and a longhand.
    "learned": _anchor(
        "a learned regimen (`LearnedRegimen`) at two or more nodes, the stacked value "
        "$\\sum_v (n_v/n)\\Psi_{d_{nv}}$",
        "tests/discrete_law_longitudinal.py",
        "tests/unit/test_influence_gateaux_longitudinal.py",
        "tests/unit/test_longitudinal_learned_regimen.py",
        "tests/unit/test_longitudinal_learned_regimen_k.py",
    ),
}
