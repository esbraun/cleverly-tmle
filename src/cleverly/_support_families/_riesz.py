"""The support rows ``RZ`` of the direct Riesz regressions."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import replace
from typing import Any, Final

from .._support import MeasuredTarget, SupportRow
from ..riesz._refusals import DIRECT_POLICY_CONDITION, DIRECT_SUPPORT_CONDITION, RIESZ_LABEL_TEXT
from ._build import _LONG_DERIVED, BOUNDED, RatioCell, _differences, _levels, long_row, point_row

POINT_RATIOS: Final[dict[str, RatioCell]] = {
    "RZ01": RatioCell(
        "riesz-point",
        "riesz-point:interval_calibration/D-both_rr_n2000__declared",
        "riesz_tmle",
        stacked=True,
        kinds=("rr",),
    ),
}


#: The options of a ``riesz_tmle`` key with the direct representer on the default dictionary and
#: tuning under the default covariate submodel (R1 plan 6.4).
_DIRECT_RIESZ: Final[Mapping[str, Any]] = {
    "representer": "direct",
    "submodel": "covariate",
    "dictionary": "sieve",
    "tuning": "theorem",
}


def _riesz_direct_rows() -> tuple[SupportRow, ...]:
    """The direct representer's supported point rows (R1 plan 6.4): ``RZ01`` to ``RZ03``.

    Each covers an unweighted, unclustered, cross-fitted fit with one fold draw, the default
    covariate submodel, and the direct representer on the default dictionary and tuning. The
    condition text opens with the X129 label text: supported means the estimator and this
    configuration passed a registered study, the interval assumes nuisance fits that meet the
    rate and product condition, and no learner is certified. An analytic fit takes its shipped
    twin's row instead (:func:`cleverly._support.classify`). The regimen rows are
    :func:`_riesz_regimen_rows`.
    """
    common: dict[str, Any] = {
        "engine": ("riesz_tmle",),
        "splitting": ("stacked",),
        "options": _DIRECT_RIESZ,
    }
    return (
        point_row(
            "RZ01",
            ["riesz-point", "riesz-direct", "riesz-weak-overlap"],
            families=("P1", "P2"),
            cells=[
                "riesz-point:union_bias/D-both_ate_n2000",
                "riesz-point:interval_calibration/D-both_ate_n2000__declared",
                "riesz-point:interval_calibration/D-both_rr_n2000__declared",
                "riesz-point:paired_separation/D-Qwrong_ate_n2000",
                "riesz-direct:interval_calibration/dl_point__D-sieve_ate_n4000__declared",
                "riesz-direct:interval_calibration/dl_na__D-sieve_ate_n4000__declared",
                "riesz-direct:root_n_and_efficiency/dl_point__D-sieve_ate_n1000",
                "riesz-direct:root_n_rate/dl_point__reported_se",
                "riesz-direct:representer_level/dl_na__D-sieve_arm1_n4000",
                "riesz-weak-overlap:coverage_floor/direct_moderate",
                "riesz-weak-overlap:diagnostic_response/direct_severe",
            ],
            limits=[DIRECT_SUPPORT_CONDITION],
            **common,
        ),
        point_row(
            "RZ02",
            ["riesz-direct"],
            families=("P1",),
            missing=("outcome",),
            cells=[
                "interval_calibration/dl_mar__D-sieve_ate_n4000__declared",
                "root_n_and_efficiency/dl_mar__D-sieve_ate_n1000",
                "root_n_and_efficiency/dl_mar__D-sieve_ate_n2000",
                "root_n_and_efficiency/dl_mar__D-sieve_ate_n4000",
                "root_n_rate/dl_mar__reported_se",
            ],
            limits=[DIRECT_SUPPORT_CONDITION],
            **common,
        ),
        point_row(
            "RZ03",
            ["riesz-direct"],
            families=("P7",),
            outcome=BOUNDED,
            treatment=("continuous",),
            cells=[
                "interval_calibration/dl_mtp__D-sieve_smooth_n4000__declared",
                "ladder_bias/dl_mtp__D-sieve_smooth_n1000",
                "ladder_bias/dl_mtp__D-sieve_smooth_n2000",
                "ladder_bias/dl_mtp__D-sieve_smooth_n4000",
            ],
            limits=[DIRECT_SUPPORT_CONDITION, DIRECT_POLICY_CONDITION],
            engine=("riesz_tmle",),
            splitting=("stacked",),
            options={**_DIRECT_RIESZ, "policy_form": "single_covering_piece"},
        ),
    )


#: What both ``riesz-regimen`` rows state of the law the study measured (R1 plan 5.4).
_RIESZ_REGIMEN_LAW: Final[str] = (
    "Measured on one censored two-node law with a binary outcome and treatment, one baseline "
    "and one binary time-varying covariate, at n = 1,000 to 4,000 with ten outer folds, for "
    "the static regimens (1, 1) and (0, 0), a known dynamic rule, and the contrast of the two "
    "static regimens: bias at every size, and calibration at n = 2,000 on (1, 1), the dynamic "
    "rule and the contrast."
)


def _riesz_regimen_rows() -> tuple[SupportRow, ...]:
    """The ``riesz_tmle`` regimen rows of ``riesz-regimen`` (R1 plan 6.4): ``RZ04``, ``RZ05``.

    Each covers the cross-fitted, unweighted, unclustered censored two-node fit with one draw,
    the default covariate submodel and the logistic fluctuation, as
    :func:`cleverly._support.longitudinal_key` keys it with the Riesz options: ``RZ04`` the
    analytic representer, ``RZ05`` the direct one on the default dictionary and tuning. The
    analytic fit under the weighted submodel is ``LTMLE``'s exact twin and keys the shipped
    ``tmle`` engine, so it takes the shipped row.
    """

    def row(row_id: str, arm: str, options: Mapping[str, str], limits: Sequence[str]) -> SupportRow:
        base = long_row(
            row_id,
            ["riesz-regimen"],
            engine="riesz_tmle",
            splitting=("cross_fitted",),
            kinds=_LONG_DERIVED,
            cells=[
                *(
                    f"interval_calibration/{arm}_{estimand}_n2000__declared"
                    for estimand in ("s11", "d", "contrast")
                ),
                *(
                    f"regimen_bias/{arm}_{estimand}_n{n}"
                    for estimand in ("s11", "s00", "d", "contrast")
                    for n in (1000, 2000, 4000)
                ),
            ],
            limits=limits,
        )
        riesz = (*options.items(), ("fluctuation", "logistic"))
        return replace(base, key=replace(base.key, options=(*base.key.options, *riesz)))

    return (
        row(
            "RZ04",
            "A-both",
            {"representer": "analytic", "submodel": "covariate", "dictionary": "none"},
            [RIESZ_LABEL_TEXT, _RIESZ_REGIMEN_LAW],
        ),
        row(
            "RZ05",
            "D-both",
            _DIRECT_RIESZ,
            [DIRECT_SUPPORT_CONDITION, _RIESZ_REGIMEN_LAW],
        ),
    )


def _end_of_study_targets() -> dict[str, tuple[MeasuredTarget, ...]]:
    """The targets of the rows of an outcome measured once, at the last visit of their fit."""
    two = (2, 2)
    contrast = _differences("1", reference="0", visits=two)
    return {
        "RZ04": (*_levels("0", "1", "rule", visits=two), *contrast),
        "RZ05": (
            *_levels("1", "rule", visits=two),
            *_levels("0", visits=two, interval="point"),
            *contrast,
        ),
    }


TARGETS: Final = _end_of_study_targets()
