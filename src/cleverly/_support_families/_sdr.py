"""The support rows of sequentially doubly robust estimation."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Final

from .._support import Descriptor, MeasuredTarget, SupportRow, Target
from ._build import (
    _ANOTHER_MTP,
    _BRANCHED,
    _CAPPED_SHIFT,
    _LONG_BAND,
    _LONG_T,
    _POLICY_CONDITION,
    _THREE_ARM_POLICY,
    _TO_ATOM,
    _TREAT_AFTER_OUTCOME,
    _TREAT_THEN_L2,
    BOUNDED,
    _band,
    _band_over,
    _curves,
    _differences,
    _levels,
    _policy,
    _policy_weighted,
    _t_band,
    long_row,
)

MEASURED_LIMITS: Final[Mapping[str, tuple[str, ...]]] = {
    "G23.in_sample": (
        (
            "X39-below-tail-size: the Wald interval is validated only at n of at least twice the "
            "exact-law tail size of the quantity. At n = 2,000, below the tail size 2,326 of "
            "ate_regimen[always vs never], coverage is 0.913; bias 0.000011 to 0.0112, SE ratio "
            "0.9459"
        ),
    ),
}


T_BAND_CELLS: Final[Mapping[str, tuple[str, ...]]] = {
    # band_t_reference_properties._six_regimens: longitudinal-sdr's cross-fitted band fit.
    "G23.cross_fitted": (_t_band("band_t_reference", "six_regimens"),),
}


POLICY_CELLS: Final[Mapping[str, tuple[str, ...]]] = {
    "G24.mtp.in_sample": (
        _policy("policy_calibration/p4_sdr__option"),
        _policy("policy_variance/boundaries_sdr_p4__ey__option"),
        _policy("policy_variance/boundaries_sdr_p4__ate__option"),
    ),
}


POLICY_NOTES: Final[Mapping[str, tuple[str, ...]]] = {
    "G24.mtp.in_sample": (
        "variance='policy_weighted' (mtp-policy-variance): conservative under plan p4, SE ratio "
        "1.046 to 1.062, coverage 0.966 to 0.969, with a UnitRangePseudo or LinearRegression "
        f"first node; {_POLICY_CONDITION}. With the default SuperLearner pseudo learner the "
        "option covers 0.971 (reported)",
    ),
}


TAIL_NOTES: Final[Mapping[str, tuple[str, ...]]] = {
    "G24.mtp.in_sample_atoms": (
        "X39-below-tail-size: ate_regimen[p5 vs natural] and the p5_sdr calibration cell are "
        "below the tail-size rule at the committed n (n_kappa 3,120); the 6,400-row twins read "
        "coverage 0.950 and 0.947, SE ratio 0.991 (truth twin) and 0.993 (0.966 to 1.023)",
    ),
    "G24.mtp.in_sample": (
        "X40: the p4_sdr cell at n = 4,000 reads coverage 0.937 and SE ratio 0.919 (0.891 to "
        "0.950), below its tail size; its 104,400-row twin reads SE ratio 0.990 (0.963 to 1.020) "
        "and coverage 0.946. The p4 rows at n = 5,000 read an RMS ratio interval that "
        "contains 1, so the committed shortfall reads as chance. With the default SuperLearner "
        "pseudo learner the interval covers 0.948 (0.930 to 0.963), SE ratio 0.946 (0.903 to "
        "0.994)",
    ),
}


CLUSTER_LIMITS: Final[Mapping[str, tuple[float, float]]] = {
    "G26.clusters_200": (1.0, 1.0),
    "G26.clusters_20": (1.0, 1.0),
}


CLUSTER_COUNTS: Final[Mapping[str, int]] = {
    "G26.clusters_200": 200,
    "G26.clusters_20": 20,
}


def _g23_to_g26_rows() -> tuple[SupportRow, ...]:
    xf = ("cross_fitted",)
    sdr = ["longitudinal-sdr"]
    rows: list[SupportRow] = []
    rows += [
        # The band cell six_regimens is cross-fitted (longitudinal_sdr_properties._sdr), so
        # only G23.cross_fitted licenses the band (BAND_CELLS).
        long_row("G23.in_sample", sdr, engine="sdr", cells=["static"]),
        long_row(
            "G23.cross_fitted", sdr, engine="sdr", splitting=xf, kinds=_LONG_BAND, cells=["static"]
        ),
        long_row(
            "G24.survival.in_sample",
            sdr,
            outcome_kind="survival",
            engine="sdr",
            cells=["survival"],
        ),
        long_row(
            "G24.survival.cross_fitted",
            sdr,
            outcome_kind="survival",
            engine="sdr",
            splitting=xf,
            cells=["survival"],
        ),
        long_row(
            "G24.competing",
            sdr,
            outcome_kind="competing",
            engine="sdr",
            splitting=xf,
            cells=["competing"],
        ),
        long_row(
            "G24.mtp.in_sample",
            [*sdr, "mtp-boundaries"],
            regimens=("mtp",),
            engine="sdr",
            missing=("complete",),
            treatment=("continuous", "continuous"),
            cells=["mtp"],
            density_learner_family="known",
        ),
        # The atom_sdr scenario and p5_sdr cell of ``mtp-boundaries`` (X75: a declared atom is
        # a key axis).
        long_row(
            "G24.mtp.in_sample_atoms",
            ["mtp-boundaries"],
            regimens=("mtp",),
            engine="sdr",
            missing=("complete",),
            treatment=("continuous", "continuous"),
            dose_atoms=True,
            cells=["atom_sdr", "interval_calibration/p5_sdr"],
            density_learner_family="known",
        ),
        long_row(
            "G24.mtp.cross_fitted",
            sdr,
            regimens=("mtp",),
            engine="sdr",
            missing=("complete",),
            treatment=("continuous", "continuous"),
            splitting=xf,
            cells=["mtp"],
            # The study's exact dose density, on 320 bins out of fold.
            density_learner="known",
            density_bins=320,
        ),
        long_row(
            "G24.policy.in_sample",
            sdr,
            regimens=("static", "stochastic"),
            engine="sdr",
            missing=("complete",),
            treatment=("3", "3"),
            cells=["policy"],
        ),
        long_row(
            "G24.policy.cross_fitted",
            sdr,
            regimens=("static", "stochastic"),
            engine="sdr",
            missing=("complete",),
            treatment=("3", "3"),
            splitting=xf,
            cells=["policy"],
        ),
        long_row("G24.msm", sdr, msm=True, engine="sdr", splitting=xf, cells=["msm"]),
        long_row(
            "G25", sdr, engine="sdr", weighting="fixed", splitting=xf, cells=["selection_weighted"]
        ),
        long_row(
            "G26.clusters_200",
            sdr,
            engine="sdr",
            splitting=xf,
            dependence="clustered",
            cells=["clusters_200"],
        ),
        long_row(
            "G26.clusters_20",
            sdr,
            engine="sdr",
            splitting=xf,
            dependence="t",
            kinds=_LONG_T,
            cells=["clusters_20"],
        ),
    ]
    return tuple(rows)


def _g38_rows() -> tuple[SupportRow, ...]:
    xf = ("cross_fitted",)
    # ``SDR`` on a repeated outcome (X32b): the study fits three nodes with the three plans.
    # The key carries no learner class, so the cell-means, quasi-binomial and booster arms of
    # the study share the row of their splitting and outcome scale.
    sdr_repeated = ["longitudinal-repeated-sdr"]
    sdr_repeated_limit = (
        "The paired lmtp comparison uses the known mechanisms and the cell-means regressions "
        "of the study."
    )
    rows: list[SupportRow] = []
    rows += [
        long_row(
            "G38.in_sample",
            sdr_repeated,
            outcome_kind="repeated",
            engine="sdr",
            treatment=("2",) * 3,
            kinds=_LONG_BAND,
            cells=["interval_calibration", "simultaneous_coverage"],
            limits=[
                "Calibrated at n = 32,000 with cell-means regressions and quasi-binomial "
                "mechanisms. " + sdr_repeated_limit
            ],
        ),
        long_row(
            "G38.cross_fitted",
            sdr_repeated,
            outcome_kind="repeated",
            engine="sdr",
            treatment=("2",) * 3,
            splitting=xf,
            cells=["interval_calibration"],
            limits=[
                "Calibrated at five folds and n = 8,000, with cell-means regressions and with "
                "a shallow regularized booster, at horizon 3. " + sdr_repeated_limit
            ],
        ),
        long_row(
            "G38.continuous",
            sdr_repeated,
            outcome_kind="repeated",
            engine="sdr",
            outcome=BOUNDED,
            treatment=("2",) * 3,
            cells=["interval_calibration"],
            limits=[
                "Calibrated at n = 32,000, at horizon 3, with q_bounds=(0, 1). "
                + sdr_repeated_limit
            ],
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
    # A rule that treats everyone at the first decision is the always plan at visit 1.
    two_visits = (
        *_levels("0", "1", visits=(1, 2)),
        *_levels("rule", visits=(2, 2)),
        *_differences("1", reference="0", visits=(1, 2)),
        *_differences("rule", reference="0", visits=(2, 2)),
    )
    three_visits = (
        *_levels("0", "1", visits=(1, 3)),
        *_levels("rule", visits=(2, 3)),
        *_differences("1", reference="0", visits=(1, 3)),
        *_differences("rule", reference="0", visits=(2, 3)),
    )
    return {
        "G24.survival.in_sample": two_visits,
        "G24.survival.cross_fitted": _differences("1", reference="0", visits=(2, 2)),
        "G24.competing": _differences("1", reference="0", visits=(2, 2), causes=(1,)),
        "G38.in_sample": three_visits,
        "G38.cross_fitted": three_visits,
        "G38.continuous": _curves("1", "rule", reference="0", visits=(3, 3)),
    }


def _end_of_study_targets() -> dict[str, tuple[MeasuredTarget, ...]]:
    """The targets of the rows of an outcome measured once, at the last visit of their fit."""
    two = (2, 2)
    ruled = _curves("1", "rule", reference="0", visits=two)
    contrast = _differences("1", reference="0", visits=two)
    tapered = ("0", "stochastic")
    late: Descriptor = ("natural", "mtp")
    policies = _curves("mtp", late, reference="natural", visits=two)
    atoms = _curves(late, reference="natural", visits=two)
    return {
        **dict.fromkeys(("G23.in_sample", "G23.cross_fitted"), ruled),
        **dict.fromkeys(("G25", "G26.clusters_200", "G26.clusters_20"), contrast),
        "G24.mtp.in_sample": (*policies, *_policy_weighted(2)),
        "G24.mtp.in_sample_atoms": atoms,
        "G24.mtp.cross_fitted": _differences("mtp", reference="natural", visits=two),
        "G24.policy.in_sample": _curves("stochastic", tapered, reference="1", visits=two),
        "G24.policy.cross_fitted": _differences("stochastic", reference="1", visits=two),
    }


def _measured_bands() -> dict[str, tuple[frozenset[Target], ...]]:
    """The bands whose own gated cell passed over a member that no check scored alone.

    ``G23.cross_fitted`` has no check of the plan that treats once and then stops, and some
    members of the two long-horizon bands gate a BCa interval only.
    """
    return {
        "G23.cross_fitted": _band_over("1", ("1", "0"), "rule", reference="0", visit=2),
    }


TARGETS: Final = _measured_targets() | _end_of_study_targets()


MEASURED_BANDS: Final = _measured_bands()


_ANOTHER_POLICY: Final = "Another known policy takes the same label, on the theory alone."


STUDIED_PLANS: Final[Mapping[str, str]] = {
    **dict.fromkeys(
        ("G23.in_sample", "G23.cross_fitted", "G24.survival.in_sample"), _TREAT_THEN_L2
    ),
    **dict.fromkeys(("G38.in_sample", "G38.cross_fitted", "G38.continuous"), _TREAT_AFTER_OUTCOME),
    **dict.fromkeys(
        ("G24.policy.in_sample", "G24.policy.cross_fitted"),
        f"{_THREE_ARM_POLICY} {_ANOTHER_POLICY}",
    ),
    "G24.mtp.in_sample": f"{_CAPPED_SHIFT} {_BRANCHED} {_ANOTHER_MTP}",
    "G24.mtp.in_sample_atoms": _TO_ATOM,
    "G24.mtp.cross_fitted": (
        f"The policy studied shifts the dose by 0.5 under a cap at both decisions. {_ANOTHER_MTP}"
    ),
}


BAND_CELLS: Final[Mapping[str, tuple[str, ...]]] = {
    # longitudinal_sdr_properties._band_rows: discrete_fit runs _sdr with n_folds=N_FOLDS, a
    # cross-fitted SDR fit, so G23.in_sample has no band cell.
    "G23.cross_fitted": (_band("longitudinal_sdr", "six_regimens"),),
    # sdr_repeated_properties._fit_drawn: the in_sample configuration.
    "G38.in_sample": (_band("sdr_repeated", "all_reported"),),
}
