"""The support rows of longitudinal incremental propensity-score interventions."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any, Final

from .._support import Kind, MeasuredTarget, SupportRow
from ._build import (
    _LONG_BAND,
    _LONG_WALD,
    BINARY,
    BOUNDED,
    _band,
    _curves,
    _differences,
    _levels,
    long_row,
)

MEASURED_LIMITS: Final[Mapping[str, tuple[str, ...]]] = {
    "G34.competing": (
        (
            "X19-competing-calibration: coverage 0.9491 to 0.9681, SE ratio 1.0124 to 1.0830, "
            "empirical efficiency ratio 0.9239 to 0.9884, reported efficiency ratio 1.0005 to"
            " 1.0007"
        ),
    ),
}


CLUSTER_LIMITS: Final[Mapping[str, tuple[float, float]]] = {
    "G34.clustered": (1.0, 1.0),
}


CLUSTER_COUNTS: Final[Mapping[str, int]] = {
    "G34.clustered": 800,
}


def _g37_rows() -> tuple[SupportRow, ...]:
    xf = ("cross_fitted",)
    # The repeated-outcome ``IPSI`` study (X32b): three odds tilts at three nodes.  The band is
    # the default simultaneous band of the in-sample fits over all fifteen reported parameters.
    # A booster fit and the small-sample cells are diagnostic there, so they license nothing.
    ipsi_study = ["longitudinal-repeated-ipsi"]
    ipsi_limits = [
        "The gated cells draw n = 8,000. At n = 2,000 the continuous arm reads an SE ratio down "
        "to 0.92, below the calibration band, and the study reports that cell without a verdict.",
        "The estimator is singly robust: a wrong treatment or censoring mechanism leaves a bias.",
    ]

    def ipsi_row(
        row_id: str,
        *,
        kinds: frozenset[Kind] = _LONG_WALD,
        splitting: tuple[str, ...] = ("in_sample",),
        outcome: tuple[str, ...] = BINARY,
        cells: Sequence[str] = ("interval_calibration",),
    ) -> SupportRow:
        return long_row(
            row_id,
            ipsi_study,
            outcome_kind="repeated",
            regimens=("tilt",),
            treatment=("2",) * 3,
            engine="ipsi",
            kinds=kinds,
            splitting=splitting,
            outcome=outcome,
            cells=cells,
            limits=ipsi_limits,
            tilt_ratio=2.0,
        )

    rows: list[SupportRow] = []
    rows += [
        ipsi_row("G37.in_sample", kinds=_LONG_BAND, cells=["interval_calibration", "all_reported"]),
        ipsi_row("G37.cross_fitted", splitting=xf),
        ipsi_row("G37.bounded", outcome=BOUNDED),
    ]
    return tuple(rows)


def _g33_to_g34_rows() -> tuple[SupportRow, ...]:
    xf = ("cross_fitted",)
    # ``IPSI``: the incremental tilt of every node, without dropout (X19 S1) and with it (S2).
    s1 = ["longitudinal-incremental"]
    s2 = ["longitudinal-incremental-dropout"]
    ipsi: dict[str, Any] = {
        "engine": "ipsi",
        "regimens": ("tilt",),
        "outcome": ("gaussian", "bounded"),
        "treatment": ("2", "2", "2"),
        # The nine_tilts band cell of G33.cross_fitted measured a superset grid on
        # geomspace(0.25, 4); its pointwise reading is an expected-fail control, so no row
        # reads ratios above 2 (X157-F3).
        "tilt_ratio": 2.0,
    }
    ipsi_survival = {**ipsi, "outcome": BINARY}
    rows: list[SupportRow] = []
    rows += [
        long_row(
            "G33.cross_fitted",
            s1,
            **ipsi,
            missing=("complete",),
            splitting=xf,
            kinds=_LONG_BAND,
            cells=["contrast_x2", "mean_x2", "per_node", "tilt_then_static", "nine_tilts"],
        ),
        long_row(
            "G33.in_sample",
            s1,
            **ipsi,
            missing=("complete",),
            cells=["contrast_x2_in_sample"],
        ),
        long_row(
            "G33.known",
            s1,
            **ipsi,
            missing=("complete",),
            splitting=xf,
            qualifiers=("known_treatment@1", "known_treatment@2", "known_treatment@3"),
            cells=["known_x2"],
        ),
        long_row(
            "G33.two_nodes",
            s1,
            **{**ipsi, "treatment": ("2", "2")},
            missing=("complete",),
            splitting=xf,
            cells=["no_positivity"],
        ),
        long_row(
            "G34.in_sample", s2, **ipsi, cells=["dropout_folds_1", "dropout_contrast_x2_in_sample"]
        ),
        long_row(
            "G34.cross_fitted",
            s2,
            **ipsi,
            splitting=xf,
            cells=["dropout_folds_5", "dropout_contrast_x2"],
        ),
        long_row(
            "G34.survival.in_sample",
            s2,
            **ipsi_survival,
            outcome_kind="survival",
            cells=["survival_folds_1", "survival_contrast_x2_h3_in_sample"],
        ),
        long_row(
            "G34.survival.cross_fitted",
            s2,
            **ipsi_survival,
            outcome_kind="survival",
            splitting=xf,
            kinds=_LONG_BAND,
            cells=["survival_folds_5", "survival_contrast_x2_h3", "survival_grid"],
        ),
        long_row(
            "G34.competing",
            s2,
            **ipsi_survival,
            outcome_kind="competing",
            splitting=xf,
            cells=["competing_contrast_x2_h3"],
        ),
        long_row("G34.msm", s2, **ipsi, msm=True, splitting=xf, cells=["msm_log_delta"]),
        long_row(
            "G34.weighted",
            s2,
            **ipsi,
            weighting="fixed",
            splitting=xf,
            cells=["weighted_contrast_x0_5"],
        ),
        long_row(
            "G34.clustered",
            s2,
            **ipsi,
            dependence="clustered",
            splitting=xf,
            cells=["mean_x2__cluster_robust"],
        ),
    ]
    return tuple(rows)


def _measured_targets() -> dict[str, tuple[MeasuredTarget, ...]]:
    """The targets each longitudinal row's studies scored, by row id.

    A target is listed when a gated check scored it on a fit that reaches the row, and it
    passed or the row states its shortfall.
    ``tests/unit/test_measured_target_inventory.py`` reads the committed artifacts and fails on a
    target no check scored.
    """
    tilts = _curves("x0.5", "x2", reference="natural", visits=(1, 3))
    return {
        "G34.survival.in_sample": tilts,
        "G34.survival.cross_fitted": tilts,
        "G34.competing": _differences("x2", reference="natural", visits=(3, 3)),
        "G37.in_sample": tilts,
        "G37.cross_fitted": tilts,
        "G37.bounded": _curves("x0.5", "x2", reference="natural", visits=(3, 3)),
    }


def _end_of_study_targets() -> dict[str, tuple[MeasuredTarget, ...]]:
    """The targets of the rows of an outcome measured once, at the last visit of their fit."""
    two = (2, 2)
    three = (3, 3)
    tilts = _curves("x0.5", "x2", reference="natural", visits=three)
    return {
        "G33.cross_fitted": (
            *tilts,
            *_levels(("x2", "x0.5", "x1.5"), ("x2", "x2", "1"), visits=three),
        ),
        "G33.in_sample": _differences("x2", reference="natural", visits=three),
        "G33.known": _levels("x2", visits=three),
        "G33.two_nodes": _differences("x2", reference="natural", visits=two),
        "G34.in_sample": tilts,
        "G34.cross_fitted": tilts,
        "G34.weighted": _differences("x0.5", reference="natural", visits=three),
        "G34.clustered": _levels("x2", visits=three),
    }


TARGETS: Final = _measured_targets() | _end_of_study_targets()


BAND_CELLS: Final[Mapping[str, tuple[str, ...]]] = {
    # ipsi_repeated_properties._fit_drawn: the in_sample configuration.
    "G37.in_sample": (_band("ipsi_repeated", "all_reported"),),
    # longitudinal_incremental_properties._band_rows: cross-fitted IPSI.
    # The cell's grid is geomspace(0.25, 4): a superset of the row's tilt ratio of 2 (X157-F3).
    "G33.cross_fitted": (_band("npcausal_longitudinal_incremental", "nine_tilts"),),
    # longitudinal_incremental_dropout_properties._band_drawn: the band reads the five-fold
    # fit; the one-fold fit there gives a pointwise cell only.
    "G34.survival.cross_fitted": (_band("longitudinal_incremental_dropout", "survival_grid"),),
}
