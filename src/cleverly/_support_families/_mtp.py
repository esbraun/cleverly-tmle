"""The support rows of longitudinal modified treatment policies and ratio tilts."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Final

from .._support import Descriptor, MeasuredTarget, SupportRow
from ._build import (
    _ANOTHER_MTP,
    _BRANCHED,
    _CAPPED_SHIFT,
    _LONG_BAND,
    _LONG_WALD,
    _POLICY_CONDITION,
    _TO_ATOM,
    _TWO,
    BINARY,
    BOUNDED,
    _band,
    _curves,
    _differences,
    _levels,
    _policy,
    _policy_weighted,
    long_row,
)

SHORTFALLS: Final[Mapping[tuple[str, str], str]] = {
    # X40: the owner chose this label for the four red price_down cells of the five-node price
    # study (2026-10-16). To flip it to a stated limit, move each sentence to MEASURED_LIMITS
    # under the same row id, and change the four dispositions of ``mtp-pricing`` in
    # ``tests/studies/evidence/support_dispositions.py`` (see ``_X40_PRICE_DOWN`` there).
    ("G39.ltmle.tau5", "wald"): (
        "Row G39.ltmle.tau5 is red for the price_down contrast at five nodes and n = 5,000: "
        "coverage 0.9200 and SE ratio 0.9310 (mtp-pricing-calibration). "
        "variance='policy_weighted' is supported on this row (mtp-policy-variance)."
    ),
    ("G39.sdr.tau5", "wald"): (
        "Row G39.sdr.tau5 is red for the price_down contrast at five nodes and n = 5,000: "
        "coverage 0.9230 and SE ratio 0.9339 (mtp-pricing-calibration). "
        "variance='policy_weighted' is supported on this row (mtp-policy-variance)."
    ),
}


#: The primary cells of ``mtp-pricing`` set ``PRIMARY_ALPHA``, the bound of R ``lmtp``.
_PRICE_NUMBER: Final = (
    "The primary cells of mtp-pricing used submodel_alpha=0.99999, the number of R lmtp. Its "
    "calibration cells used the default, and none of them measures price_down"
)


MEASURED_LIMITS: Final[Mapping[str, tuple[str, ...]]] = {
    "G10.categorical": (
        (
            "mtp-longitudinal-limits: coverage 0.9283 to 0.9555, SE ratio 0.9432 to 1.0214, "
            "empirical efficiency ratio 1.0746 to 1.1643, reported efficiency ratio 1.0948 to"
            " 1.1006"
        ),
    ),
    "G40.tau2": (
        "mtp-pricing-learned-density: coverage 0.9445 to 0.9683, SE ratio 0.9878 to 1.0786",
    ),
    "G40.tau3": (
        "mtp-pricing-learned-density: coverage 0.9383 to 0.9635, SE ratio 1.0000 to 1.0867",
    ),
    **{f"G39.ltmle.tau{nodes}": (_PRICE_NUMBER,) for nodes in (2, 3, 5)},
}


POLICY_CELLS: Final[Mapping[str, tuple[str, ...]]] = {
    # mtp-policy-variance fits LTMLE at the number of R lmtp, so its LTMLE rows also cite the
    # cells of outcome-floor-targeting, which fit the same model at the default.
    **{
        f"G39.ltmle.tau{tau}": (
            *(
                _policy(f"policy_variance/pricing_ltmle_tau{tau}__{quantity}__option")
                for quantity in ("ey", "ate")
            ),
            *(
                f"outcome-floor-targeting:outcome_floor/pricing_{tau}__{quantity}__auto"
                for quantity in ("ey", "ate")
            ),
        )
        for tau in (2, 5)
    },
    **{
        f"G39.sdr.tau{tau}": tuple(
            _policy(f"policy_variance/pricing_sdr_tau{tau}__{quantity}__option")
            for quantity in ("ey", "ate")
        )
        for tau in (2, 5)
    },
    "G10.continuous": (
        _policy("policy_calibration/p4_ltmle__option"),
        _policy("policy_variance/boundaries_ltmle_p4__ey__option"),
        _policy("policy_variance/boundaries_ltmle_p4__ate__option"),
    ),
}


POLICY_NOTES: Final[Mapping[str, tuple[str, ...]]] = {
    "G39.ltmle.tau5": (
        "variance='policy_weighted' (outcome-floor-targeting): conservative, SE ratio 1.118 to "
        f"1.125, coverage 0.974 to 0.982; {_POLICY_CONDITION}. "
        "With a learned classifier ratio, at submodel_alpha=0.99999, mtp-policy-variance reads "
        "coverage 0.978 and SE ratio 1.128 to 1.134 (reported, not gated). These read the normal "
        "interval. The reported interval of a contrast is longer and covers 0.996",
    ),
    "G39.sdr.tau5": (
        "variance='policy_weighted' (mtp-policy-variance): conservative, SE ratio 1.113 to "
        "1.120 (99% intervals 1.086 to 1.148), coverage 0.981 to 0.982; "
        f"{_POLICY_CONDITION}. With a learned classifier ratio it reads coverage 0.976 to "
        "0.979 and SE ratio 1.093 to 1.096 (reported, not gated). These read the normal interval. "
        "The reported interval of a contrast is longer and covers 0.997",
    ),
    "G39.ltmle.tau2": (
        "variance='policy_weighted' (outcome-floor-targeting): calibrated, SE ratio 1.019 to "
        f"1.024, coverage 0.958; {_POLICY_CONDITION}",
    ),
    "G39.sdr.tau2": (
        "variance='policy_weighted' (mtp-policy-variance): calibrated, SE ratio 1.009 to "
        f"1.019, coverage 0.948 to 0.954; {_POLICY_CONDITION}",
    ),
    "G39.ltmle.tau3": (
        "variance='policy_weighted' is experimental on this row: no gated cell measures three "
        "nodes. The held-out learner screen read SE ratio 1.079 to 1.085 and coverage 0.965 to "
        "0.968 on 400 draws, which is not a gate",
    ),
    "G39.sdr.tau3": (
        "variance='policy_weighted' is experimental on this row: no gated cell measures three "
        "nodes. The held-out learner screen read SE ratio 1.081 to 1.087 and coverage 0.965 to "
        "0.973 on 400 draws, which is not a gate",
    ),
    "G10.continuous": (
        "variance='policy_weighted' (mtp-policy-variance): conservative under plan p4, SE ratio "
        "1.044 to 1.072, coverage 0.961 to 0.970, with the correct or the primary outcome "
        f"learners and the oracle hazard; {_POLICY_CONDITION}",
    ),
}


TAIL_NOTES: Final[Mapping[str, tuple[str, ...]]] = {
    "G39.ltmle.tau3": (
        "X39-below-tail-size: the price_down rows are gated at n = 5,600, twice their tail size; "
        "the 5,600-row twin reads coverage 0.952 to 0.954 and SE ratio 1.021 to 1.023",
    ),
    "G39.sdr.tau3": (
        "X39-below-tail-size: the price_down rows are gated at n = 5,600, twice their tail size; "
        "the 5,600-row twin reads coverage 0.942 to 0.947 and SE ratio 0.993 to 0.995",
    ),
    "G39.ltmle.tau5": (
        "X39-below-tail-size: the price_up rows are gated at n = 5,000 by a margin of at least "
        "72 rows. "
        "The up_oracle_tau5 calibration cell is read by its 4,000-row twin: coverage 0.943, SE "
        "ratio 0.990 (0.969 to 1.013). The up_learned_classifier_tau5 cell is a lower bound on "
        "its tail size; its reporting twin reads coverage 0.940, SE ratio 0.977",
    ),
    "G10.continuous_atoms": (
        "X39-below-tail-size: ate_regimen[p5 vs natural] and the p5 calibration cell are below "
        "the tail-size rule at the committed n (n_kappa 3,120); the 6,400-row twins read "
        "coverage 0.951 and 0.949, SE ratio 0.983 (truth twin) and 1.001 (0.973 to 1.030)",
    ),
}


STUDIED_POLICY_MAPS: Final[Mapping[str, frozenset[str]]] = {
    **dict.fromkeys(
        (
            "G41.ltmle",
            "G41.sdr",
            "G41.ltmle_cross_fitted",
            "G41.ltmle_cross_fitted_classifier",
            "G41.ltmle_atoms",
            "G41.ltmle_cross_fitted_atoms",
            "G41.ltmle_cross_fitted_stopping",
            "G41.ltmle_repeated_classifier",
        ),
        frozenset({"shift"}),
    ),
    "G41.ltmle_cross_fitted_fitted": frozenset({"shift", "fitted"}),
}


STUDIED_TUNERS: Final[Mapping[str, frozenset[tuple[str, str]]]] = {
    "G41.ltmle": frozenset({("population", "quantile"), ("population", "regression")}),
    "G41.sdr": frozenset({("population", "quantile")}),
    "G41.ltmle_cross_fitted": frozenset(
        {
            ("population", "quantile"),
            ("fold_average", "quantile"),
            ("fold_average", "regression"),
        }
    ),
    "G41.ltmle_cross_fitted_classifier": frozenset({("population", "quantile")}),
    "G41.ltmle_atoms": frozenset({("population", "quantile"), ("population", "regression")}),
    "G41.ltmle_cross_fitted_atoms": frozenset({("fold_average", "quantile")}),
    "G41.ltmle_cross_fitted_stopping": frozenset({("fold_average", "quantile")}),
    "G41.ltmle_repeated_classifier": frozenset({("population", "quantile")}),
}


def _g10_rows() -> tuple[SupportRow, ...]:
    xf = ("cross_fitted",)
    rows: list[SupportRow] = []
    # X40: the two-node continuous fit on the density route also stands for the declared supports
    # and branches of ``mtp-boundaries``, which the key does not read, so they share this row. It
    # reads a declared atom (X75) and the density learner: both studies give the method the exact
    # dose density, so the learned density of ``mtp-pricing`` at two nodes is ``G40.tau2``.
    for suffix, treatment, splitting, studies in (
        (
            "continuous",
            ("continuous", "continuous"),
            ("in_sample",),
            ["longitudinal-mtp", "mtp-boundaries"],
        ),
        ("continuous_cross_fitted", ("continuous", "continuous"), xf, ["longitudinal-mtp"]),
        ("categorical", ("6", "6"), ("in_sample",), ["longitudinal-mtp"]),
        ("rr_tilt", _TWO, ("in_sample",), ["longitudinal-mtp"]),
    ):
        rows.append(
            long_row(
                f"G10.{suffix}",
                studies,
                regimens=("mtp",),
                missing=("complete",),
                treatment=treatment,
                splitting=splitting,
                # Only the in-sample continuous fit of longitudinal_mtp_properties._band_rows
                # measures the band (BAND_CELLS).
                kinds=_LONG_BAND if suffix == "continuous" else _LONG_WALD,
                cells=["interval_calibration"],
                # Each study's dose density is the exact law's (OracleDoseHazard, OracleHazard).
                density_learner_family="known" if suffix == "continuous" else None,
                density_learner="known" if suffix == "continuous_cross_fitted" else None,
                density_bins=320 if suffix == "continuous_cross_fitted" else None,
                # The study fits RiskRatioTilt(0.25) alone; delta in [0.25, 1] gives a policy
                # ratio no larger than it does, and delta > 1 is unmeasured (X157-F10).
                rr_delta=(0.25, 1.0) if suffix == "rr_tilt" else None,
            )
        )
    # A declared dose atom at any node is a key axis of its own (X75): only the B_atom law of
    # ``mtp-boundaries`` measures one, in sample, by its atom_ltmle scenario and p5 cell.
    rows.append(
        long_row(
            "G10.continuous_atoms",
            ["mtp-boundaries"],
            regimens=("mtp",),
            missing=("complete",),
            treatment=("continuous", "continuous"),
            dose_atoms=True,
            cells=["interval_calibration"],
            density_learner_family="known",
        )
    )
    return tuple(rows)


def _g35_to_g36_rows() -> tuple[SupportRow, ...]:
    rows: list[SupportRow] = []
    # X31: a mixed node of one categorical and one or two dose components. G35 has two such
    # nodes; G36 has one node whose second dose reads the first (an ordered map).
    for row_id, treatment, ratio, cells in (
        (
            "G35.density",
            ("mixed", "mixed"),
            "density",
            ["longitudinal_vector_mixed", "longitudinal_vector_density__correctly_specified"],
        ),
        (
            "G35.classifier",
            ("mixed", "mixed"),
            "classifier",
            ["longitudinal_vector_classifier__correctly_specified"],
        ),
        (
            "G36.density",
            ("mixed",),
            "density",
            ["longitudinal_vector_ordered_density__correctly_specified"],
        ),
        (
            "G36.classifier",
            ("mixed",),
            "classifier",
            [
                "longitudinal_vector_ordered_classifier",
                "longitudinal_vector_ordered_classifier__correctly_specified",
            ],
        ),
    ):
        rows.append(
            long_row(
                row_id,
                ["vector-mtp"],
                regimens=("mtp",),
                missing=("complete",),
                treatment=treatment,
                ratio=ratio,
                cells=cells,
                # The density route fits the oracle density of each component.
                density_learner_family="known" if ratio == "density" else None,
            )
        )
    return tuple(rows)


#: What the censored continuous-policy rows were validated under (``mtp-pricing-censored``).
_CENSORED_POLICY_LIMITS: Final[tuple[str, ...]] = (
    "validated with a correctly specified main-terms logistic censoring model; a misspecified "
    "censoring model biases the weights and is not measured",
    "validated with per-node retention of at least 0.58 and cumulative retention above 0.20 at "
    "three nodes, about 14% censored by the last node",
    "validated on one plan only, a 12% multiplicative increase in the treatment that binds at "
    "the upper end of the declared support",
    "censoring must be at random given the history and the current treatment; the data cannot "
    "check it",
)


def _continuous_dose_rows() -> list[SupportRow]:
    """The rows of the continuous-policy studies (X40): ``G39`` to ``G41``.

    The key reads the node count, the engine, the splitting, the outcome scale, the ratio
    route and whether a cap is tuned on the data. It does not read a declared support or a
    branch, and it reads a declared atom (X75). The two-node density rows of
    ``mtp-boundaries`` therefore stand on ``G10.continuous`` and ``G24.mtp.in_sample``, and
    its atom scenarios on ``G10.continuous_atoms`` and ``G24.mtp.in_sample_atoms``. These
    rows hold the keys that no earlier row covers.

    ``G39`` is the classifier ratio route on a price with a declared support
    (``mtp-pricing``), by engine and horizon, and ``G39.<engine>.tau3_cross_fitted_censored``
    adds censoring at each node (``mtp-pricing-censored``). ``G40`` is the learned density at
    two, three and five nodes. ``G41`` is a cap tuned on the data over a bounded outcome
    (``mtp-tuning``).
    """
    xf = ("cross_fitted",)
    pricing, tuning = ["mtp-pricing"], ["mtp-tuning"]
    rows: list[SupportRow] = []
    for suffix, engine, nodes, splitting, outcome, cells in (
        (
            "ltmle.tau2",
            "tmle",
            2,
            ("in_sample",),
            BINARY,
            [
                "pricing_ltmle_tau2",
                "interval_calibration/up_oracle_tau2__correctly_specified",
                "interval_calibration/up_learned_classifier_tau2__correctly_specified",
            ],
        ),
        ("sdr.tau2", "sdr", 2, ("in_sample",), BINARY, ["pricing_sdr_tau2"]),
        (
            "ltmle.tau3",
            "tmle",
            3,
            ("in_sample",),
            BINARY,
            [
                "pricing_ltmle_tau3",
                "interval_calibration/up_oracle_tau3__correctly_specified",
                "interval_calibration/up_learned_classifier_tau3__correctly_specified",
                "double_robustness/up_tau3__outcome_wrong_learned_classifier",
                "ratio_necessity/up_tau3__learned_classifier",
            ],
        ),
        ("sdr.tau3", "sdr", 3, ("in_sample",), BINARY, ["pricing_sdr_tau3"]),
        (
            "ltmle.tau3_cross_fitted",
            "tmle",
            3,
            xf,
            BINARY,
            ["interval_calibration/crossfit_ltmle_learned_classifier_tau3__correctly_specified"],
        ),
        (
            "sdr.tau3_cross_fitted",
            "sdr",
            3,
            xf,
            BINARY,
            ["interval_calibration/crossfit_sdr_learned_classifier_tau3__correctly_specified"],
        ),
        (
            "ltmle.tau3_revenue",
            "tmle",
            3,
            ("in_sample",),
            BOUNDED,
            ["interval_calibration/revenue_learned_classifier_tau3__correctly_specified"],
        ),
        (
            "ltmle.tau5",
            "tmle",
            5,
            ("in_sample",),
            BINARY,
            [
                "pricing_ltmle_tau5",
                "interval_calibration/up_oracle_tau5__correctly_specified",
                "interval_calibration/up_learned_classifier_tau5__correctly_specified",
                "ratio_necessity/up_tau5__learned_classifier",
            ],
        ),
        ("sdr.tau5", "sdr", 5, ("in_sample",), BINARY, ["pricing_sdr_tau5"]),
    ):
        rows.append(
            long_row(
                f"G39.{suffix}",
                pricing,
                regimens=("mtp",),
                engine=engine,
                missing=("complete",),
                treatment=("continuous",) * nodes,
                splitting=splitting,
                outcome=outcome,
                ratio="classifier",
                cells=cells,
            )
        )
    # X77: censoring at a continuous policy node, the cross-fitted classifier route at three
    # nodes. The key differs from ``G39.<engine>.tau3_cross_fitted`` only in ``missing``.
    for engine, short in (("tmle", "ltmle"), ("sdr", "sdr")):
        rows.append(
            long_row(
                f"G39.{short}.tau3_cross_fitted_censored",
                ["mtp-pricing-censored"],
                regimens=("mtp",),
                engine=engine,
                missing=("censoring",),
                treatment=("continuous",) * 3,
                splitting=xf,
                ratio="classifier",
                cells=[
                    f"interval_calibration/censored_crossfit_{short}_tau3__correctly_specified",
                    f"censoring_necessity/up_{short}_tau3__learned_censoring",
                ],
                limits=_CENSORED_POLICY_LIMITS,
            )
        )
    # The learned density (SplineHazard) at two, three and five nodes.
    for nodes in (2, 3, 5):
        rows.append(
            long_row(
                f"G40.tau{nodes}",
                pricing,
                regimens=("mtp",),
                missing=("complete",),
                treatment=("continuous",) * nodes,
                cells=[f"interval_calibration/up_learned_density_tau{nodes}__correctly_specified"],
                # SplineHazard: a correctly specified density on a fixed basis.
                density_learner_family="donsker",
            )
        )
    tuned = "interval_calibration/{}__correctly_specified".format
    for suffix, engine, splitting, ratio, cells in (
        (
            "ltmle",
            "tmle",
            ("in_sample",),
            "density",
            [
                "population_quantile_ltmle",
                tuned("population_dose_quantile_tau2"),
                tuned("population_quantile_regression_tau2"),
            ],
        ),
        ("sdr", "sdr", ("in_sample",), "density", ["population_quantile_sdr"]),
        (
            "ltmle_cross_fitted",
            "tmle",
            xf,
            "density",
            [
                tuned("population_dose_quantile_crossfit_tau2"),
                tuned("fold_average_dose_quantile_tau2"),
                tuned("fold_average_quantile_regression_tau2"),
            ],
        ),
        (
            "ltmle_cross_fitted_classifier",
            "tmle",
            xf,
            "classifier",
            [tuned("population_dose_quantile_crossfit_classifier_tau2")],
        ),
    ):
        rows.append(
            long_row(
                f"G41.{suffix}",
                tuning,
                regimens=("mtp",),
                engine=engine,
                missing=("complete",),
                treatment=("continuous", "continuous"),
                splitting=splitting,
                outcome=BOUNDED,
                ratio=ratio,
                tuned_cap=True,
                cells=cells,
                # The study's exact dose density (OracleHazardQ), on oracle_bins(2000) = 320 bins.
                density_learner_family=(
                    "known" if splitting == ("in_sample",) and ratio == "density" else None
                ),
                density_learner="known" if splitting == xf and ratio == "density" else None,
                density_bins=320 if splitting == xf and ratio == "density" else None,
            )
        )
    # X75 S1 (mtp-tuning-extensions): a tuned cap at a dose with declared atoms, a fitted
    # policy, a declared stopping rule and repeated splits, each on its own row.
    extensions = ["mtp-tuning-extensions"]
    atoms: dict[str, object] = {"dose_atoms": True, "tuned_cap": True, "tuned_atoms": True}
    for ext_suffix, ext_engine, ext_splitting, ext_ratio, ext_options, ext_labels in (
        (
            "ltmle_atoms",
            "tmle",
            ("in_sample",),
            "density",
            atoms,
            [
                "population_quantile_atoms",
                "population_quantile_in_jump",
                "population_regression_atoms",
            ],
        ),
        ("ltmle_cross_fitted_atoms", "tmle", xf, "density", atoms, ["fold_average_quantile_atoms"]),
        (
            "ltmle_cross_fitted_fitted",
            "tmle",
            xf,
            "density",
            {"fitted_policy": True},
            ["fold_average_fitted"],
        ),
        (
            "ltmle_cross_fitted_stopping",
            "tmle",
            xf,
            "density",
            {"tuned_cap": True, "stopping": "sample_size", "step_bound": "search"},
            ["fold_average_stopping"],
        ),
        (
            "ltmle_repeated_classifier",
            "tmle",
            ("cross_fitted", "repeated"),
            "classifier",
            {"tuned_cap": True},
            ["population_quantile_repeats"],
        ),
    ):
        rows.append(
            long_row(
                f"G41.{ext_suffix}",
                extensions,
                regimens=("mtp",),
                engine=ext_engine,
                missing=("complete",),
                treatment=("continuous", "continuous"),
                splitting=ext_splitting,
                outcome=BOUNDED,
                ratio=ext_ratio,
                cells=[tuned(label) for label in ext_labels],
                # The study's exact dose density (OracleAtomHazard, OracleHazardQ), on 320 bins.
                density_learner_family=(
                    "known" if ext_splitting == ("in_sample",) and ext_ratio == "density" else None
                ),
                density_learner="known" if ext_splitting == xf and ext_ratio == "density" else None,
                density_bins=320 if ext_splitting == xf and ext_ratio == "density" else None,
                **ext_options,
            )
        )
    return rows


def _end_of_study_targets() -> dict[str, tuple[MeasuredTarget, ...]]:
    """The targets of the rows of an outcome measured once, at the last visit of their fit."""
    first = (1, 1)
    two = (2, 2)
    three = (3, 3)
    five = (5, 5)
    late: Descriptor = ("natural", "mtp")
    policies = _curves("mtp", late, reference="natural", visits=two)
    atoms = _curves(late, reference="natural", visits=two)
    tuned = _levels("tuned", visits=two)
    fold_average = _levels("tuned_fold_average", visits=two)
    shifted = _levels("mtp", visits=three)
    return {
        "G10.continuous": (*policies, *_policy_weighted(2)),
        **dict.fromkeys(("G10.continuous_cross_fitted", "G10.categorical"), policies),
        "G10.continuous_atoms": atoms,
        "G10.rr_tilt": _curves("rr0.25", reference="natural", visits=two),
        "G35.density": _curves("mtp", reference="natural", visits=two),
        "G35.classifier": _differences("mtp", reference="natural", visits=two),
        "G36.classifier": _curves("mtp", reference="natural", visits=first),
        "G36.density": _differences("mtp", reference="natural", visits=first),
        **{
            f"G39.{engine}.tau{nodes}": (
                *_curves("mtp", reference="natural", visits=(nodes, nodes)),
                *(() if nodes == 3 else _policy_weighted(nodes)),
            )
            for engine in ("ltmle", "sdr")
            for nodes in (2, 3, 5)
        },
        **dict.fromkeys(
            (
                "G39.ltmle.tau3_cross_fitted",
                "G39.sdr.tau3_cross_fitted",
                "G39.ltmle.tau3_cross_fitted_censored",
                "G39.sdr.tau3_cross_fitted_censored",
                "G39.ltmle.tau3_revenue",
                "G40.tau3",
            ),
            shifted,
        ),
        "G40.tau2": _levels("mtp", visits=two),
        "G40.tau5": _levels("mtp", visits=five),
        **dict.fromkeys(
            (
                "G41.ltmle",
                "G41.sdr",
                "G41.ltmle_atoms",
                "G41.ltmle_cross_fitted_classifier",
                "G41.ltmle_repeated_classifier",
            ),
            tuned,
        ),
        "G41.ltmle_cross_fitted": (*tuned, *fold_average),
        "G41.ltmle_cross_fitted_atoms": fold_average,
        "G41.ltmle_cross_fitted_stopping": fold_average,
        "G41.ltmle_cross_fitted_fitted": _levels(("natural", "fitted_fold_average"), visits=two),
    }


TARGETS: Final = _end_of_study_targets()


_PRICES: Final = (
    "The policies studied multiply a price by 1.12 or by 0.85 at every decision, inside its "
    f"declared range. {_ANOTHER_MTP}"
)


_PRICE_UP: Final = (
    "The policy studied multiplies a price by 1.12 at every decision, inside its declared range. "
    f"{_ANOTHER_MTP}"
)


_QUANTILE_CAP: Final = (
    "The tuned policy studied shifts the dose by one at both decisions, with each cap a quantile "
    "of the dose. Another quantile or shift takes the same label, on the theory alone. A cap tuned "
    "by a quantile regression reads experimental."
)


_REGRESSION_CAP: Final = (
    "The tuned policies studied shift the dose by one at both decisions, with each cap a quantile "
    "of the dose or a linear quantile regression of the dose on the history. Another quantile, "
    "regression or shift takes the same label, on the theory alone."
)


STUDIED_PLANS: Final[Mapping[str, str]] = {
    "G10.continuous": f"{_CAPPED_SHIFT} {_BRANCHED} {_ANOTHER_MTP}",
    "G10.continuous_cross_fitted": f"{_CAPPED_SHIFT} {_ANOTHER_MTP}",
    "G10.categorical": (
        "The policies studied lower a six-level treatment by one level and keep its two lowest "
        "levels, at both decisions or, where L2 is one, at the second only. "
        f"{_ANOTHER_MTP}"
    ),
    "G10.continuous_atoms": _TO_ATOM,
    "G35.density": (
        "The policies studied shift the dose under a cap, or set the flag to one and scale the "
        f"dose. {_ANOTHER_MTP}"
    ),
    "G35.classifier": (
        f"The policy studied sets the flag to one and scales the dose. {_ANOTHER_MTP}"
    ),
    "G36.density": (
        "The policy studied sets the flag by the first dose, scales the first dose and shifts the "
        f"second. {_ANOTHER_MTP}"
    ),
    "G36.classifier": (
        "The policies studied scale the first dose and shift the second, and one of them also sets "
        f"the flag by the first dose. {_ANOTHER_MTP}"
    ),
    **{f"G39.{engine}.tau{nodes}": _PRICES for engine in ("ltmle", "sdr") for nodes in (2, 3, 5)},
    **dict.fromkeys(
        (
            "G39.ltmle.tau3_cross_fitted",
            "G39.sdr.tau3_cross_fitted",
            "G39.ltmle.tau3_revenue",
            "G40.tau2",
            "G40.tau3",
            "G40.tau5",
        ),
        _PRICE_UP,
    ),
    **dict.fromkeys(("G41.ltmle", "G41.ltmle_atoms", "G41.ltmle_cross_fitted"), _REGRESSION_CAP),
    **dict.fromkeys(
        (
            "G41.sdr",
            "G41.ltmle_cross_fitted_classifier",
            "G41.ltmle_cross_fitted_atoms",
            "G41.ltmle_cross_fitted_stopping",
            "G41.ltmle_repeated_classifier",
        ),
        _QUANTILE_CAP,
    ),
    "G41.ltmle_cross_fitted_fitted": (
        "The fitted policy studied keeps the first dose and shifts the second by an amount its "
        "fitting step chose. Another fitting step takes the same label, on the theory alone."
    ),
}


BAND_CELLS: Final[Mapping[str, tuple[str, ...]]] = {
    # longitudinal_mtp_properties._band_rows: in-sample two-node continuous MTP.
    "G10.continuous": (_band("longitudinal_mtp", "primary"),),
}
