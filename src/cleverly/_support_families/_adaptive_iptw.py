"""The support rows ``AI`` of the adaptive-propensity IPTW."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any, Final

from .._support import SupportRow
from ._build import _POINT, RatioCell, _band, merge_rows, point_row

POINT_RATIOS: Final[dict[str, RatioCell]] = {
    **{
        f"AI.known_arms.{form}{suffix}": RatioCell(
            study,
            f"interval_calibration/rr__{prefix}known_arms{tag}__correctly_specified",
            "adaptive_iptw",
            stacked=True,
            repeats=count,
        )
        for form, prefix in (("targeted", ""), ("one_step", "one_step_"))
        for suffix, study, tag, count in (
            ("", "adaptive-iptw", "", 1),
            (".repeated", "adaptive-iptw-repeats", "_repeated", 5),
        )
    },
}


CLUSTER_LIMITS: Final[Mapping[str, tuple[float, float]]] = {
    "AI.known_clustered": (2.08, 2.08),
    "AI.points_clustered": (2.06, 2.06),
}


CLUSTER_COUNTS: Final[Mapping[str, int]] = {
    "AI.known_clustered": 200,
    "AI.points_clustered": 200,
}


_AI_SLUG: Final[tuple[str, ...]] = ("adaptive-iptw",)


_AI_RM_CF_SLUG: Final[tuple[str, ...]] = ("adaptive-iptw-regime-missing-crossfit",)


_AI_REPEATS_SLUG: Final[tuple[str, ...]] = ("adaptive-iptw-repeats",)


_AI_STACKED: Final[tuple[str, ...]] = ("stacked",)


_AI_REPEATED: Final[tuple[str, ...]] = ("stacked", "repeated")


_AI_COMPARATOR: Final[str] = (
    "The study's drtmle comparator runs are pending, so the evidence is Python property "
    "evidence only."
)


_AI_NO_COMPARATOR: Final[str] = (
    "No comparator: drtmle 1.1.2 has no regime key, so the evidence is Python property "
    "evidence only."
)


_AI_NO_REPEAT_COMPARATOR: Final[str] = (
    "No comparator: drtmle 1.1.2 has no repeat aggregate, so the evidence is Python property "
    "evidence only."
)


_AI_REPEATS: Final[str] = (
    "The report is the median of the draws with the within-plus-between variance, measured at "
    "repeats=5. The key holds neither the fold count nor the repeat count, so a fit at another "
    "repeat count matches the row on the argument for any fixed count, and no cell measures "
    "it. A repeated fit with weights, clusters, strata or missing data matches no row and is "
    "experimental."
)


_AI_LEARNERS: Final[str] = (
    "The row covers a fixed-basis reduced regression, whose score the interval stacks, and "
    "any estimated mechanism learner: the key reads only whether the mechanism is known. The "
    "study fitted parametric mechanism learners on laws where they are correct. The "
    "estimator's remainder is linear in the mechanism's error, so the point estimate is only "
    "as accurate as the mechanism fit, which the analyst checks: with a cross-fitted "
    "gradient-boosting mechanism on law P the study measured standardized biases of -0.73, "
    "0.81 and 1.17 (cells bias/*__flexible). An estimated-mechanism row licenses the point "
    "estimate only, which keeps the row with any mechanism learner."
)


_AI_PLUGIN: Final[str] = (
    "Under an estimated mechanism the row licenses the point estimate only. The plug-in "
    "standard error and interval of the fit are a diagnostic."
)


_AI_EPSILON_PATH: Final[str] = (
    "Under cross-fitting, the interval argument needs the epsilon-path condition of S5 in "
    "docs/technical-reference/adaptive-iptw.md. That condition stays open."
)


def _ai_cells(family: str, cell: str, labels: Sequence[str]) -> list[str]:
    """The cells ``<label>__<cell>`` of one property family of ``adaptive-iptw``."""
    return [f"{family}/{label}__{cell}" for label in labels]


def _ai_calibration(cell: str, labels: Sequence[str]) -> list[str]:
    return _ai_cells("interval_calibration", f"{cell}__correctly_specified", labels)


def _ai_bias(cell: str, labels: Sequence[str]) -> list[str]:
    return _ai_cells("bias", cell, labels)


def _ai_necessity(*labels: str) -> list[str]:
    return [f"targeting_necessity/{label}__targeted" for label in labels]


def _adaptive_iptw_rows() -> tuple[SupportRow, ...]:
    """The rows of the study ``adaptive-iptw`` (X21), one per configuration of its cells.

    A known mechanism, declared for the whole fit, licenses the Wald interval where the
    calibration cells pass. An estimated mechanism licenses the point only, because the
    estimator withholds the interval there. The key reads whether the mechanism is known or
    estimated, and whether the reduced regression has a fixed basis
    (:func:`cleverly._support.learner_family`), because its score is stacked. No row names a
    mechanism learner (X129): each estimated row's limits state the learner its cells fitted.
    """
    engine = ("adaptive_iptw",)
    arms = ("ey0", "ey1", "ate")
    regimes = ("ey_d", "ey_s", "ey_never", "ate_d", "ate_s")
    shared = (
        "For a binary outcome a difference between regimes that give positive weight to "
        "the same row is experimental. Its interval can be too short."
    )
    ratios = ("rr", "or")
    known_options = {"mechanism_learner": "known", "reduced_learner": "fixed_basis"}
    known: dict[str, Any] = {"engine": engine, "splitting": _AI_STACKED, "options": known_options}
    one_step: dict[str, Any] = known | {"options": known_options | {"form": "one_step"}}
    known_limits = [_AI_COMPARATOR, _AI_LEARNERS, _AI_EPSILON_PATH]
    points: dict[str, Any] = {
        "engine": engine,
        "kinds": _POINT,
        "options": {"mechanism_learner": "estimated", "reduced_learner": "fixed_basis"},
        "limits": [_AI_COMPARATOR, _AI_LEARNERS, _AI_PLUGIN],
    }
    cross: dict[str, Any] = points | {
        "splitting": _AI_STACKED,
        "limits": [*points["limits"], _AI_EPSILON_PATH],
    }
    regime_cross: dict[str, Any] = cross | {
        "limits": [_AI_NO_COMPARATOR, *cross["limits"][1:]],
    }
    # ``adaptive-iptw-repeats`` (X81 (a)): the same configurations over five cross-fitting
    # draws. A repeated fit refuses the band, so the known rows carry point and Wald only.
    repeated_limits = [_AI_NO_REPEAT_COMPARATOR, _AI_LEARNERS, _AI_EPSILON_PATH, _AI_REPEATS]
    known_repeated: dict[str, Any] = known | {
        "splitting": _AI_REPEATED,
        "kinds": frozenset({"point", "wald"}),
        "qualifiers": ("known_mechanism",),
        "limits": repeated_limits,
    }
    one_step_repeated: dict[str, Any] = known_repeated | {"options": one_step["options"]}
    cross_repeated: dict[str, Any] = cross | {
        "splitting": _AI_REPEATED,
        "limits": [
            _AI_NO_REPEAT_COMPARATOR,
            _AI_LEARNERS,
            _AI_PLUGIN,
            _AI_EPSILON_PATH,
            _AI_REPEATS,
        ],
    }

    rows = [
        point_row(
            "AI.known_arms.targeted",
            _AI_SLUG,
            **known,
            families=("P1", "P2"),
            qualifiers=("known_mechanism",),
            kinds=frozenset({"point", "wald", "band"}),
            cells=[
                *_ai_calibration("known_arms", (*arms, *ratios)),
                "simultaneous_coverage/known_band__simultaneous_band",
            ],
            limits=known_limits,
        ),
        point_row(
            "AI.known_arms.one_step",
            _AI_SLUG,
            **one_step,
            families=("P1", "P2"),
            qualifiers=("known_mechanism",),
            cells=_ai_calibration("one_step_known_arms", (*arms, *ratios)),
            limits=[*known_limits, "The one-step form has no simultaneous-band cell."],
        ),
        point_row(
            "AI.known_regimes.targeted",
            _AI_SLUG,
            **known,
            families=("P5", "P6"),
            qualifiers=("known_mechanism",),
            cells=_ai_calibration("known_regimes", regimes),
            limits=[*known_limits, shared],
        ),
        point_row(
            "AI.known_regimes.one_step",
            _AI_SLUG,
            **one_step,
            families=("P5", "P6"),
            qualifiers=("known_mechanism",),
            cells=_ai_calibration("one_step_known_regimes", regimes),
            limits=[*known_limits, shared],
        ),
        point_row(
            "AI.known_weighted",
            _AI_SLUG,
            **known,
            families=("P1",),
            weighting="fixed",
            qualifiers=("known_mechanism",),
            cells=_ai_calibration("known_weighted", arms),
            limits=known_limits,
        ),
        point_row(
            "AI.known_clustered",
            _AI_SLUG,
            **known,
            families=("P1",),
            dependence="clustered",
            qualifiers=("known_mechanism",),
            cells=_ai_calibration("known_clustered", arms),
            limits=known_limits,
        ),
        point_row(
            "AI.known_stratified",
            _AI_SLUG,
            **known,
            families=("P1",),
            qualifiers=("known_mechanism", "strata"),
            cells=_ai_calibration("known_stratified", ("ate_v0", "ate_v1", "ate_v2")),
            limits=known_limits,
        ),
        point_row(
            "AI.points.cross_fit",
            _AI_SLUG,
            **cross,
            families=("P1",),
            cells=[
                *_ai_bias("correct", arms),
                *_ai_bias("rate", arms),
                *_ai_bias("level_set_breaking_h1", ("ey1",)),
                *_ai_bias("parametric_q_ne_qr", ("ey1",)),
                *(f"root_n_points/n_{n}" for n in (500, 1500, 4500)),
                *_ai_necessity("p_ey0", "p_ey1", "p_ate"),
            ],
        ),
        point_row(
            "AI.points.in_sample",
            _AI_SLUG,
            **points,
            families=("P1",),
            cells=_ai_bias("insample_correct", arms),
        ),
        point_row(
            "AI.points_three_arm",
            _AI_SLUG,
            **cross,
            families=("P1",),
            treatment=("arms3",),
            cells=[
                *_ai_bias("three_arm", ("ey_low", "ey_medium", "ey_high", "ate_low", "ate_medium")),
                *_ai_bias(
                    "rate_reduced", ("ey_low", "ey_medium", "ey_high", "ate_low", "ate_medium")
                ),
            ],
        ),
        merge_rows(
            "AI.points_missing_outcome.cross_fit",
            point_row(
                "AI.points_composite",
                _AI_SLUG,
                **cross,
                families=("P1",),
                missing=("outcome",),
                cells=_ai_bias("composite_l1", arms),
            ),
            point_row(
                "AI.points_natural_course",
                _AI_SLUG,
                **cross,
                families=("P1", "P4"),
                missing=("outcome",),
                cells=[
                    *_ai_bias("natural_course", ("ey0", "ey_obs", "par", "paf")),
                    *_ai_necessity("cn_ey_obs"),
                ],
            ),
        ),
        point_row(
            "AI.points_missing_outcome.in_sample",
            _AI_SLUG,
            **points,
            families=("P1",),
            missing=("outcome",),
            cells=_ai_bias("insample_composite_l1", arms),
        ),
        point_row(
            "AI.points_composite_three_arm.cross_fit",
            _AI_SLUG,
            **cross,
            families=("P1",),
            treatment=("arms3",),
            missing=("outcome",),
            cells=_ai_bias("composite_l3", ("ey_low", "ey_mid", "ey_high", "ate_low", "ate_mid")),
        ),
        point_row(
            "AI.points_composite_three_arm.in_sample",
            _AI_SLUG,
            **points,
            families=("P1",),
            treatment=("arms3",),
            missing=("outcome",),
            cells=_ai_bias(
                "insample_composite_l3", ("ey_low", "ey_mid", "ey_high", "ate_low", "ate_mid")
            ),
        ),
        point_row(
            "AI.points_weighted",
            _AI_SLUG,
            **cross,
            families=("P1",),
            weighting="fixed",
            cells=_ai_bias("weighted", arms),
        ),
        point_row(
            "AI.points_clustered",
            _AI_SLUG,
            **cross,
            families=("P1",),
            dependence="clustered",
            cells=_ai_bias("clustered", arms),
        ),
        point_row(
            "AI.points_stratified",
            _AI_SLUG,
            **cross,
            families=("P1",),
            qualifiers=("strata",),
            cells=_ai_bias("stratified", ("ate_v0", "ate_v1", "ate_v2")),
        ),
        point_row(
            "AI.points_regime",
            _AI_SLUG,
            **cross,
            families=("P5", "P6"),
            cells=[*_ai_bias("regime", regimes), *_ai_necessity("pd_d", "pd_s")],
        ),
        point_row(
            "AI.points_regime_missing.in_sample",
            _AI_SLUG,
            **points,
            families=("P5", "P6"),
            missing=("outcome",),
            cells=[
                *_ai_bias("insample_regime_missing", ("ey_d", "ey_s", "ate_s_vs_d")),
                *_ai_necessity("rm_d"),
            ],
        ),
        point_row(
            "AI.points_regime_missing.cross_fit",
            _AI_RM_CF_SLUG,
            **regime_cross,
            families=("P5", "P6"),
            missing=("outcome",),
            cells=[
                *_ai_bias("regime_missing_crossfit", ("ey_d", "ey_s", "ate_s_vs_d")),
                *_ai_necessity("rm_cf_d"),
            ],
        ),
        point_row(
            "AI.points_regime_missing_treatment.cross_fit",
            _AI_RM_CF_SLUG,
            **regime_cross,
            families=("P5",),
            missing=("outcome", "treatment"),
            cells=_ai_bias("regime_missing_treatment_crossfit", ("ey_d",)),
        ),
        point_row(
            "AI.points_missing_treatment.cross_fit",
            _AI_SLUG,
            **cross,
            families=("P1",),
            missing=("outcome", "treatment"),
            cells=_ai_bias("missing_treatment_crossfit", arms),
        ),
        point_row(
            "AI.points_missing_treatment.in_sample",
            _AI_SLUG,
            **points,
            families=("P1", "P5"),
            missing=("outcome", "treatment"),
            cells=[
                *_ai_bias("insample_missing_treatment", arms),
                *_ai_bias("insample_regime_missing_treatment", ("ey_d",)),
            ],
        ),
        point_row(
            "AI.known_arms.targeted.repeated",
            _AI_REPEATS_SLUG,
            **known_repeated,
            families=("P1", "P2"),
            cells=_ai_calibration("known_arms_repeated", (*arms, *ratios)),
        ),
        point_row(
            "AI.known_arms.one_step.repeated",
            _AI_REPEATS_SLUG,
            **one_step_repeated,
            families=("P1", "P2"),
            cells=_ai_calibration("one_step_known_arms_repeated", (*arms, *ratios)),
        ),
        point_row(
            "AI.known_regimes.targeted.repeated",
            _AI_REPEATS_SLUG,
            **(known_repeated | {"limits": [*repeated_limits, shared]}),
            families=("P5", "P6"),
            cells=_ai_calibration("known_regimes_repeated", regimes),
        ),
        point_row(
            "AI.known_regimes.one_step.repeated",
            _AI_REPEATS_SLUG,
            **(one_step_repeated | {"limits": [*repeated_limits, shared]}),
            families=("P5", "P6"),
            cells=_ai_calibration("one_step_known_regimes_repeated", regimes),
        ),
        point_row(
            "AI.points.cross_fit.repeated",
            _AI_REPEATS_SLUG,
            **cross_repeated,
            families=("P1",),
            cells=_ai_bias("correct_repeated", arms),
        ),
    ]
    return tuple(rows)


BAND_CELLS: Final[Mapping[str, tuple[str, ...]]] = {
    # adaptive_iptw_properties._band_row: the targeted form with known arms.
    "AI.known_arms.targeted": (_band("adaptive_iptw", "known_band"),),
}
