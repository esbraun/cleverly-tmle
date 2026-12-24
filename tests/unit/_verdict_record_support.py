"""What each calibrated study's own fits record on the axes that its tables predate (X322).

``cells.csv`` of a refutation or limit study holds the configuration of each cell as the reader
recorded it when the study ran. That reader had no axis for the declared target, for the
settings of a point fit or, in some studies, for the weights. This module fits each cell of a
study once with the study's own code, and reads those axes from the fit. A registry test builds
its cells from here, so a cell that ran weights, another target or another setting cannot pass
as a default of :class:`~cleverly.validation._interpretation.FitConfiguration`.

A study that ``tests/canonical/recorded-before.md`` lists for X151's F18 ran before the variance
of a plain ``TMLE`` read a calibrated propensity. Its committed cells hold the raw curve, and
the ledger carries their result to today's default, so :func:`ran` gives both texts.
"""

from __future__ import annotations

import copy
import warnings
from collections.abc import Callable, Mapping
from dataclasses import replace
from functools import cache
from typing import Any, Final

from cleverly.validation._interpretation import (
    _RAW_CURVE,
    CalibrationCell,
    FitConfiguration,
    fit_configuration,
)
from tests.canonical import recorded_before
from tests.studies import _learned_rule_ovb_limits_law as learned_law
from tests.studies import evalue_limit_coverage as evalue_study
from tests.studies import learned_rule_ovb_limits as learned_study
from tests.studies import learner_assessment_reassignment as reassignment_study
from tests.studies import marginal_bound_coverage as marginal_study
from tests.studies import missingness_tilt_inference as tilt_study
from tests.studies import omitted_variable_bound_plugin as plugin_study
from tests.studies import ovb_limit_coverage as ovb_study
from tests.studies import ovb_limit_default_level as level_study
from tests.studies import ovb_limit_plain as plain_study
from tests.studies import refuter_calibration_band as band_study
from tests.studies import refuter_calibration_continuous_survival as survival_study
from tests.studies import refuter_calibration_longitudinal as panel_study
from tests.studies import refuter_calibration_point as point_study

#: The axes read off a fresh fit, by field of the record, with the scope field of each.
AXES: Final[Mapping[str, str]] = {
    "weighted": "weighted",
    "target": "targets",
    "procedure": "procedures",
    "targeting": "targeting_schemes",
    "ratio_route": "ratio_routes",
}

#: The tilt scenario whose 1,000-row draw falls under the arm floor is read at 4,000 rows.
_TILT_N: Final[Mapping[str, int]] = {tilt_study.WEIGHTED: 4_000}


def _point(cell: str) -> Any:
    spec = point_study.CELLS[cell]
    return point_study.fit_cell(cell, point_study.draw_law(spec.family, point_study.N, 7), 8)


def _band(cell: str) -> Any:
    spec = band_study.CELLS[cell]
    return band_study.fit_cell(cell, band_study.draw_law(spec.law, band_study.N, 5), 3)


def _panel(cell: str) -> Any:
    spec = panel_study.CELLS[cell]
    return panel_study.fit_cell(cell, panel_study.draw_law(spec.law, panel_study.N, 7), 3)


def _survival(cell: str) -> Any:
    assert cell == "size"
    return survival_study.fit(survival_study.draw_law("size", survival_study.N, 7), 3)


def _omitted(cell: str) -> Any:
    return ovb_study.fit(cell, ovb_study.draw_from_seed(cell, ovb_study.PRIMARY_N, 5)[0])


def _plugin(cell: str) -> Any:
    return plugin_study.fit(plugin_study.draw_from_seed(cell, 1_000, 5)[0], cell)


def _plain(cell: str) -> Any:
    return plain_study.fit(cell, plain_study.draw(cell, plain_study.CELLS[cell].n, 5), 3)


def _evalue(cell: str) -> Any:
    return evalue_study.fit(cell, evalue_study.draw_from_seed(cell, evalue_study.PRIMARY_N, 5)[0])


def _marginal(cell: str) -> Any:
    frame = marginal_study.draw_from_seed(cell, marginal_study.PRIMARY_N, 5)[0]
    return marginal_study.fit(cell, frame)


def _tilt(cell: str) -> Any:
    return tilt_study.fit(tilt_study.draw_scenario(cell, _TILT_N.get(cell, 1_000), 0)[0], cell)


def _learned(cell: str) -> Any:
    return learned_law.fit(cell, learned_law.draw(cell, learned_law.N, 123_457), 98_765)


def _reassigned(cell: str) -> Any:
    arm = reassignment_study.ARMS_BY_NAME[cell]
    laws = reassignment_study.laws
    frame = laws.draw_law(arm.law, arm.n, 7, slope=reassignment_study.SLOPE)
    return reassignment_study.fit(arm.law, arm.pipeline, frame, 7)


def _measured_by(slug: str, cell: str) -> str:
    """The study whose fit a cell runs: the default-level study imports those of two others."""
    if slug != level_study.STUDY.slug:
        return slug
    return (learned_study if cell in level_study.RULE_CELLS else ovb_study).STUDY.slug


#: The study's own fit of one cell, by the study's slug.
FITS: Final[Mapping[str, Callable[[str], Any]]] = {
    point_study.STUDY.slug: _point,
    band_study.STUDY.slug: _band,
    panel_study.STUDY.slug: _panel,
    survival_study.STUDY.slug: _survival,
    ovb_study.STUDY.slug: _omitted,
    plugin_study.STUDY.slug: _plugin,
    plain_study.STUDY.slug: _plain,
    evalue_study.STUDY.slug: _evalue,
    marginal_study.STUDY.slug: _marginal,
    tilt_study.STUDY.slug: _tilt,
    learned_study.STUDY.slug: _learned,
    "learner-assessment-reassignment": _reassigned,
}


@cache
def fitted(slug: str, cell: str) -> Any:
    """The study's own fit of ``cell`` on one fixed draw."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return FITS[slug](cell)


def read(slug: str, cell: str, label: str | None = None) -> tuple[Any, str]:
    """The result and the estimand alias of one named cell.

    ``label`` is the study's own name of a parameter: ``"ate"`` or ``"cde_z0"`` in the
    omitted-variable study, an estimand alias in the tilt study.
    """
    slug = _measured_by(slug, cell)
    # One continuous-time fit reports every estimand of its study.
    result = fitted(slug, "size" if slug == survival_study.STUDY.slug else cell)
    if slug == ovb_study.STUDY.slug:
        assert label is not None
        return ovb_study.parameter_result(cell, result, label)
    if slug == learned_study.STUDY.slug:
        assert label is not None
        parameter = learned_law.parameter(cell, label)
        return learned_law.result_of(result, cell, parameter), parameter.name
    if slug == survival_study.STUDY.slug:
        return result, survival_study.ESTIMANDS[cell]
    if slug == band_study.STUDY.slug:
        return result, band_study.CELLS[cell].estimand
    if slug == panel_study.STUDY.slug:
        return result, panel_study.CELLS[cell].estimand
    if slug == evalue_study.STUDY.slug and cell == "E4":
        return result, evalue_study.NUMERATOR
    return result, label or "ate"


@cache
def recorded(slug: str, cell: str, label: str | None = None) -> FitConfiguration:
    """The configuration of the study's own fit of one cell, as today's reader records it."""
    return fit_configuration(*read(slug, cell, label))


def new_axes(configuration: FitConfiguration, *, weighted: bool | None = None) -> dict[str, Any]:
    """The value of each axis of :data:`AXES`, with ``weighted`` from the study's own table."""
    values = {axis: getattr(configuration, axis) for axis in AXES}
    if weighted is not None:
        values["weighted"] = weighted
    return values


def predates_calibration(slug: str) -> bool:
    """Whether the ledger lists the study's committed run for X151's F18."""
    entry = recorded_before.dated().get(slug.replace("-", "_"))
    return entry is not None and "X151" in entry.change and "F18" in entry.change


@cache
def raw_curve(slug: str, cell: str, label: str | None = None) -> str | None:
    """The setting text of the cell's fit with the raw propensity in its variance."""
    result, estimand = read(slug, cell, label)
    estimator = copy.copy(result.estimator)
    estimator.calibrate_propensity = False
    return fit_configuration(replace(result, estimator=estimator), estimand).procedure


def ran(slug: str, cell: str, label: str | None = None) -> tuple[FitConfiguration, ...]:
    """Every configuration that the committed result of one cell speaks for.

    One, or two when the ledger carries the result from the raw curve to the calibrated one.
    """
    fit = recorded(slug, cell, label)
    estimator = read(slug, cell, label)[0].estimator
    if not predates_calibration(slug) or not hasattr(estimator, "calibrate_propensity"):
        return (fit,)
    raw = raw_curve(slug, cell, label)
    if raw is None or not raw.endswith(_RAW_CURVE) or raw == fit.procedure:
        return (fit,)
    return (fit, replace(fit, procedure=raw))


def carried(
    slug: str, cells: Mapping[str, CalibrationCell], name: Callable[[str], str]
) -> list[tuple[str, CalibrationCell]]:
    """The cells of a containment check, each under every configuration :func:`ran` gives it.

    ``name`` maps a property cell's id to the study's cell.
    """
    pairs = list(cells.items())
    for key, cell in cells.items():
        first, *others = ran(slug, name(key))
        for other in others:
            if cell.configuration.procedure == first.procedure:
                moved = replace(cell.configuration, procedure=other.procedure)
                pairs.append((key, replace(cell, configuration=moved)))
    return pairs
