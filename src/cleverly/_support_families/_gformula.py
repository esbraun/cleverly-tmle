"""The support rows of the sequential baselines and the parametric g-formula."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import replace
from typing import Any, Final

from .._support import MeasuredTarget, SupportRow
from ..learners.glm import GLM
from ._build import (
    _ANOTHER_RULE,
    BINARY,
    BOUNDED,
    CONTINUOUS,
    _differences,
    _levels,
    _x33_options,
    long_row,
    rows_over,
)

MEASURED_LIMITS: Final[Mapping[str, tuple[str, ...]]] = {
    "G29.g1": ("X45-finite-sample: coverage 0.9305 to 0.9552, SE ratio 0.9259 to 1.0000",),
}


STUDIED_POLICY_MAPS: Final[Mapping[str, frozenset[str]]] = {
    "G29.g4": frozenset({"shift"}),
}


def _g28_rows() -> tuple[SupportRow, ...]:
    baselines = ["sequential-baselines"]
    rows: list[SupportRow] = []
    for law, regimens, treatment, outcome in (
        ("d2", ("static", "stochastic"), ("2", "3"), BINARY),
        ("g", ("static",), ("2", "2", "2"), BOUNDED),
    ):
        rows.append(
            long_row(
                f"G28.{law}.gcomp",
                baselines,
                regimens=regimens,
                treatment=treatment,
                outcome=outcome,
                engine="gcomp",
                cells=[f"{law}_ice"],
            )
        )
        ipw = long_row(
            f"G28.{law}.ipw",
            baselines,
            regimens=regimens,
            treatment=treatment,
            outcome=outcome,
            engine="ipw",
        )
        rows += rows_over(
            ipw,
            "options",
            {
                "hajek": _long_options("hajek"),
                "horvitz_thompson": _long_options("horvitz_thompson"),
            },
        )
        rows[-2] = replace(rows[-2], cells=(f"{law}_hajek",))
        rows[-1] = replace(rows[-1], cells=(f"{law}_ht",))
    return tuple(rows)


def _gformula_cells(
    law: str, labels: Sequence[str], *, contrast: str | None = "contrast"
) -> list[str]:
    """The gated positive cells of ``parametric-gformula`` that license one law.

    The controls (shrunken standard error, added noise) and the Monte Carlo accounting cells at
    one simulated history carry no row. The three-size and root-n cells read ``contrast``, and a
    law with no such cell passes ``None``.
    """
    cells = [f"interval_calibration/nice_{law}_{label}__correctly_specified" for label in labels]
    if contrast is not None:
        cells += [f"root_n_and_efficiency/nice_{law}_{contrast}__n_{n}" for n in (2000, 4000, 8000)]
        cells += [
            f"root_n_rate/nice_{law}_{contrast}__{leg}" for leg in ("empirical_sd", "reported_se")
        ]
    return cells


def _gformula_rows() -> list[SupportRow]:
    """The rows of the parametric g-formula (``G29``): one per key the study fits.

    Every fit of the study is an in-sample main-terms ``GLM`` fit with no clusters and no
    weights. ``G2`` and ``G5`` share one key, because both fit a Gaussian outcome with complete
    data and two arms at three nodes.

    A known rule is its own regimen kind on this engine (:func:`~cleverly._support.regimen_kinds`),
    so a row lists it only when its cells include a rule: ``G1`` and ``G4`` (``rule``,
    ``rule_dose``), and ``G2``/``G5``, whose rule cells read a threshold of a continuous covariate
    and a categorical covariate.  ``G3`` measures no rule, so a rule fit on that law stays
    experimental.
    """
    study = ["parametric-gformula"]
    glm = {"outcome": GLM, "treatment": GLM, "censoring": GLM}
    three = ("2", "2", "2")
    return [
        long_row(
            "G29.g1",
            study,
            # odds_x2 cells: Incremental(2.0) (X157-F3).
            tilt_ratio=2.0,
            regimens=("static", "rule", "tilt"),
            engine="parametric_gformula",
            treatment=three,
            stacked_score_learners=glm,
            cells=_gformula_cells("g1", ("contrast", "odds_x2", "rule", "treat_all", "treat_none")),
        ),
        long_row(
            "G29.g2_g5",
            study,
            # odds_x2 cells: Incremental(2.0) (X157-F3).
            tilt_ratio=2.0,
            regimens=("static", "rule", "stochastic", "tilt"),
            outcome=CONTINUOUS,
            missing=("complete",),
            engine="parametric_gformula",
            treatment=three,
            stacked_score_learners=glm,
            cells=[
                *_gformula_cells("g2", ("contrast", "policy_b", "rule", "treat_all", "treat_none")),
                *_gformula_cells(
                    "g5", ("contrast", "odds_x2", "rule", "treat_all", "treat_none"), contrast=None
                ),
                *(
                    f"ice_necessity/pair_g2_{plan}__nice"
                    for plan in ("contrast", "treat_all", "treat_none")
                ),
            ],
        ),
        long_row(
            "G29.g3",
            study,
            outcome_kind="competing",
            engine="parametric_gformula",
            treatment=("2",) * 4,
            stacked_score_learners=glm,
            cells=_gformula_cells(
                "g3",
                ("contrast_h4", "death_h4", "relapse_h2", "relapse_h4"),
                contrast="contrast_h4",
            ),
        ),
        long_row(
            "G29.g4",
            study,
            regimens=("static", "rule", "mtp"),
            outcome=CONTINUOUS,
            missing=("complete",),
            engine="parametric_gformula",
            treatment=("continuous",) * 3,
            stacked_score_learners=glm,
            cells=_gformula_cells("g4", ("contrast", "dose", "rule_dose", "shift")),
        ),
    ]


def _long_options(normalization: str) -> tuple[tuple[str, Any], ...]:
    return (
        ("normalization", normalization),
        ("ratio", "density"),
        ("survival_model", "iterated_mean"),
        ("targeting", "iterative"),
        ("isotonic", False),
        *_x33_options(),
    )


def _measured_targets() -> dict[str, tuple[MeasuredTarget, ...]]:
    """The targets each longitudinal row's studies scored, by row id.

    A target is listed when a gated check scored it on a fit that reaches the row, and it
    passed or the row states its shortfall.
    ``tests/unit/test_measured_target_inventory.py`` reads the committed artifacts and fails on a
    target no check scored.
    """
    return {
        "G29.g3": (
            *_levels("1", visits=(2, 4)),
            *_levels("1", visits=(4, 4), causes=(1,)),
            *_differences("1", reference="0", visits=(4, 4)),
        ),
    }


def _end_of_study_targets() -> dict[str, tuple[MeasuredTarget, ...]]:
    """The targets of the rows of an outcome measured once, at the last visit of their fit."""
    two = (2, 2)
    three = (3, 3)
    baseline = (
        *_levels("0", ("1", "2"), "rule", ("1", "stochastic"), visits=two),
        *_differences(("1", "2"), reference="0", visits=two),
    )
    three_nodes = (
        *_levels("0", "1", "rule", visits=three),
        *_differences("1", reference="0", visits=three),
    )
    return {
        **dict.fromkeys(
            ("G28.d2.gcomp", "G28.d2.ipw.hajek", "G28.d2.ipw.horvitz_thompson"), baseline
        ),
        **dict.fromkeys(
            ("G28.g.gcomp", "G28.g.ipw.hajek", "G28.g.ipw.horvitz_thompson"), three_nodes
        ),
        "G29.g1": (*three_nodes, *_levels("x2", visits=three)),
        "G29.g2_g5": (*three_nodes, *_levels("stochastic", "x2", visits=three)),
        "G29.g4": (
            *_levels("mtp", "dose", "dose_rule", visits=three),
            *_differences("mtp", reference="natural", visits=three),
        ),
    }


TARGETS: Final = _measured_targets() | _end_of_study_targets()


_BASELINE_D2: Final = (
    "The rule studied treats at the first decision if L1 is one, then gives arm 2 if L2 is one "
    "and arm 0 elsewhere. The known policy studied gives arm 1, then draws among three arms with "
    "fixed probabilities. Another rule or known policy takes the same label, on the theory alone."
)


_BASELINE_G: Final = (
    "The rule studied gives, at every decision, the arm that one binary baseline covariate names. "
    f"{_ANOTHER_RULE}"
)


STUDIED_PLANS: Final[Mapping[str, str]] = {
    **dict.fromkeys(
        ("G28.d2.gcomp", "G28.d2.ipw.hajek", "G28.d2.ipw.horvitz_thompson"), _BASELINE_D2
    ),
    **dict.fromkeys(("G28.g.gcomp", "G28.g.ipw.hajek", "G28.g.ipw.horvitz_thompson"), _BASELINE_G),
    "G29.g1": (
        "The rule studied gives, at every decision, the arm that the current binary covariate "
        f"names. {_ANOTHER_RULE}"
    ),
    "G29.g2_g5": (
        "The rules studied treat where the current covariate passes a threshold or takes one "
        "level. The known policy studied treats with probability 0.3 or 0.7, by the current "
        "binary covariate. Another rule or known policy takes the same label, on the theory alone."
    ),
    "G29.g4": (
        "The policy studied adds 0.5 to every dose, the fixed dose studied is 0.5 at every "
        "decision, and the dose rule studied is linear in the current covariate. Another shift, "
        "another fixed dose that stays the same at every decision or another dose rule takes the "
        "same label, on the theory alone."
    ),
}
