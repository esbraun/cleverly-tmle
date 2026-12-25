"""The support rows ``G46`` of three to five treatment nodes."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Final

from .._support import Descriptor, Kind, MeasuredTarget, SupportRow, Target
from ._build import _LONG_WALD, _band, _band_over, _differences, _levels, long_row

_LH_BCA: Final[frozenset[Kind]] = frozenset({"point", "wald", "bootstrap_bca"})


_LH_BAND: Final[frozenset[Kind]] = frozenset({"point", "wald", "bootstrap_bca", "band"})


_LH_BOOT_BAND: Final[frozenset[Kind]] = frozenset(
    {"point", "wald", "bootstrap_bca", "bootstrap_band"}
)


#: The scenario sizes at which the study gates the Wald and the BCa interval of each row that
#: reads the Wald note: ``tests/unit/test_long_horizon_support.py`` derives both from
#: ``tests/long_horizon_design.py``.
_LH_GATED_N: Final[Mapping[str, tuple[tuple[int, ...], tuple[int, ...]]]] = {
    "binary_k3": ((4_000,), (4_000,)),
    "binary_k4": ((16_000,), (16_000,)),
    "binary_k5": ((76_000,), (76_000,)),
    "categorical_k3": ((28_000,), (28_000,)),
    "categorical_k4": ((128_000,), (108_000, 124_000, 128_000)),
    "categorical_k5": ((116_000,), (64_000, 72_000, 96_000, 116_000, 124_000)),
    "sdr_binary_k3": ((4_000,), (4_000,)),
    "sdr_binary_k4": ((16_000,), (16_000,)),
    "sdr_binary_k5": ((76_000,), (76_000,)),
    "sdr_categorical_k5": (
        (44_000, 116_000),
        (44_000, 64_000, 72_000, 76_000, 96_000, 116_000, 124_000),
    ),
}


#: The rows whose gated BCa quantities all use static or dynamic plans, so that the row licenses
#: the BCa interval for those plans only.
_LH_STATIC_BCA_ROWS: Final[frozenset[str]] = frozenset(
    {
        "binary_k3",
        "binary_k4",
        "categorical_k3",
        "categorical_k4",
        "sdr_binary_k3",
        "sdr_binary_k4",
    }
)


_LH_STATIC_BCA_FAMILIES: Final[frozenset[str]] = frozenset({"end_of_study", "regimens", "static"})


def _lh_sizes(sizes: Sequence[int]) -> str:
    """Scenario sizes as a list, such as ``n = 4,000 and 16,000``."""
    text = [f"{n:,}" for n in sizes]
    return text[0] if len(text) == 1 else f"{', '.join(text[:-1])} and {text[-1]}"


def _lh_note(wald: Sequence[int], bca: Sequence[int], *, static_bca: bool) -> str:
    """The stated limit of a long-horizon row that reads a Wald interval and a BCa interval."""
    note = (
        "The Wald interval is gated for a quantity only where n is at least twice its n_kappa. "
        f"The study gates it at n = {_lh_sizes(wald)}. "
        "Where the Wald interval is not gated, the BCa interval at B = 199 is gated instead, "
        f"at n = {_lh_sizes(bca)}, and the BCa row of a Wald-gated quantity reports. "
        "The row grain does not check n, so a fit at another n reads as this row. "
        "The label of an estimate is checked against the quantities and the intervals the study "
        "gated."
    )
    if static_bca:
        note += (
            " The study gates BCa on plans without a known stochastic node only, "
            "so the row licenses BCa for those plans."
        )
    return note


_LH_SWITCH_LIMIT: Final[str] = (
    "X39-below-tail-size: the Wald interval is validated only at n of at least twice the "
    "exact-law tail size of the quantity. At n = 72,000, below the tail size 134,244 of "
    "ey_regimen[switch], coverage is 0.9133; bias -0.0015 to 0.0038, SE ratio 0.9624"
)


# Roadmap: X20.
_LH_CROSSFIT_NOTE: Final[str] = (
    "The cross-fitted bootstrap interval is experimental: the full-refit bootstrap reads an SE "
    "ratio of 1.17 to 1.33 here, and six of the Wald rows lose their gate below twice "
    "n_kappa."
)


_LH_MSM_NOTE: Final[str] = (
    "Both coefficients are gated at n = 96,000, which is at least twice the n_kappa of the "
    "intercept (94,226) and of the duration (50,908). The MSM fit runs no bootstrap."
)


_LH_SDR_BAND_NOTE: Final[str] = "The SDR bootstrap band is experimental and gates no row."


_LH_NO_PRIMARY_NOTE: Final[str] = (
    "The study fits this setting in its property cells only, so no BCa row gates it and the "
    "Wald interval rests on the calibration cells."
)


_LH_LEARNED_NOTE: Final[str] = (
    "The cell is the control of a necessity family, which learns the mechanism of the third arm "
    "and is biased by design. No cell measured an estimate of this row, so each reads "
    "experimental."
)


def _long_horizon_rows() -> tuple[SupportRow, ...]:
    """The rows of the three long-horizon studies (X39): ``G46``.

    One row for each estimator, decision count, arm count, splitting and working model that a
    primary scenario covers. The row ids read ``G46.tmle.<name>`` and ``G46.sdr.<name>``.

    Every row licenses ``point``. It licenses ``wald`` when the study gates a Wald row of a
    member scenario, or an ``interval_calibration`` cell of the row's setting. It licenses
    ``bootstrap_bca`` when the study gates a BCa row of a member scenario. The study gates BCa
    only where the Wald row is not gated (n below twice n_kappa). The six rows whose gated BCa
    rows all use plans without a known stochastic node license BCa for those plans only
    (``kind_families``). The row grain checks neither n nor the quantity, so each row states
    its gated n and that limit in its first note. The cross-fitted rows and every SDR row
    license no bootstrap band: the cross-fitted bootstrap is experimental (X20), and the SDR
    bootstrap band is experimental. A row licenses ``band`` when the study gates the Wald-curve
    band of its setting (``binary_k5``) and ``bootstrap_band`` when it gates the studentized
    sup-t band at B = 199 (``categorical_k5``).
    """
    tmle2 = ("long-horizon-ltmle", "tmle", 2)
    tmle3 = ("long-horizon-categorical-ltmle", "tmle", 3)
    sdr2 = ("long-horizon-sdr", "sdr", 2)
    sdr3 = ("long-horizon-sdr", "sdr", 3)
    #: name, study, decisions, folds, msm, learned, kinds, stochastic, cells, limits
    declared: tuple[
        tuple[
            str,
            tuple[str, str, int],
            int,
            int,
            bool,
            bool,
            frozenset[Kind],
            bool,
            tuple[str, ...],
            tuple[str, ...],
        ],
        ...,
    ] = (
        ("binary_k3", tmle2, 3, 1, False, False, _LH_BCA, True, ("binary_k3",), ()),
        ("binary_k4", tmle2, 4, 1, False, False, _LH_BCA, True, ("binary_k4",), ()),
        ("binary_k5", tmle2, 5, 1, False, False, _LH_BAND, True, ("binary_k5",), ()),
        (
            "binary_k5_msm",
            tmle2,
            5,
            1,
            True,
            False,
            _LONG_WALD,
            False,
            ("binary_k5_msm",),
            (_LH_MSM_NOTE,),
        ),
        (
            "categorical_k3",
            tmle3,
            3,
            1,
            False,
            False,
            _LH_BCA,
            True,
            ("categorical_k3",),
            (),
        ),
        (
            "categorical_k4",
            tmle3,
            4,
            1,
            False,
            False,
            _LH_BCA,
            True,
            ("categorical_k4", "categorical_k4_high", "categorical_k4_static"),
            (),
        ),
        (
            "categorical_k5",
            tmle3,
            5,
            1,
            False,
            False,
            _LH_BOOT_BAND,
            True,
            (
                "categorical_k5",
                "categorical_k5_mix",
                "categorical_k5_static",
                "categorical_k5_switch",
                "categorical_k5_high",
            ),
            (),
        ),
        (
            "categorical_k5_crossfit",
            tmle3,
            5,
            5,
            False,
            False,
            _LONG_WALD,
            True,
            ("categorical_k5_crossfit",),
            (_LH_CROSSFIT_NOTE,),
        ),
        (
            "sdr_binary_k3",
            sdr2,
            3,
            1,
            False,
            False,
            _LH_BCA,
            True,
            ("sdr_binary_k3",),
            (),
        ),
        (
            "sdr_binary_k4",
            sdr2,
            4,
            1,
            False,
            False,
            _LH_BCA,
            True,
            ("sdr_binary_k4",),
            (),
        ),
        (
            "sdr_binary_k5",
            sdr2,
            5,
            1,
            False,
            False,
            _LH_BCA,
            True,
            ("sdr_binary_k5",),
            (),
        ),
        (
            "sdr_categorical_k5",
            sdr3,
            5,
            1,
            False,
            False,
            _LH_BCA,
            True,
            (
                "sdr_categorical_k5",
                "sdr_categorical_k5_mix",
                "sdr_categorical_k5_static",
                "sdr_categorical_k5_switch",
                "sdr_categorical_k5_high",
                "sdr_policy_k5",
                "sdr_policy_k5_mix",
                "sdr_policy_k5_taper",
            ),
            (_LH_SWITCH_LIMIT, _LH_SDR_BAND_NOTE),
        ),
        (
            "sdr_categorical_k5_crossfit",
            sdr3,
            5,
            5,
            False,
            False,
            _LONG_WALD,
            True,
            ("sdr_categorical_k5_crossfit",),
            (_LH_CROSSFIT_NOTE,),
        ),
        (
            "sdr_categorical_k3",
            sdr3,
            3,
            1,
            False,
            False,
            _LONG_WALD,
            True,
            ("interval_calibration/categorical_respond_vs_ref__k3__known_mechanism",),
            (_LH_NO_PRIMARY_NOTE,),
        ),
        (
            "sdr_categorical_k4",
            sdr3,
            4,
            1,
            False,
            False,
            _LONG_WALD,
            True,
            (
                "interval_calibration/categorical_respond_vs_ref__k4__known_mechanism",
                "root_n_and_efficiency/respond_vs_ref__k4__n_4000",
            ),
            (_LH_NO_PRIMARY_NOTE,),
        ),
        (
            "categorical_k5_learned",
            tmle3,
            5,
            1,
            False,
            True,
            frozenset({"point"}),
            True,
            ("categorical_probability_necessity/third_arm__k5__binary_complement",),
            (_LH_LEARNED_NOTE,),
        ),
        (
            "sdr_categorical_k5_learned",
            sdr3,
            5,
            1,
            False,
            True,
            frozenset({"point"}),
            True,
            ("categorical_probability_necessity/third_arm__k5__binary_complement",),
            (_LH_LEARNED_NOTE,),
        ),
    )
    rows: list[SupportRow] = []
    for name, (
        slug,
        engine,
        arms,
    ), nodes, folds, msm, learned, kinds, stochastic, cells, limits in declared:
        roles = ("censoring",) if learned else ("treatment", "censoring")
        if name in _LH_GATED_N:
            wald, bca = _LH_GATED_N[name]
            limits = (_lh_note(wald, bca, static_bca=name in _LH_STATIC_BCA_ROWS), *limits)
        rows.append(
            long_row(
                f"G46.{engine}.{name}",
                [slug],
                regimens=("static", "stochastic") if stochastic else ("static",),
                msm=msm,
                treatment=tuple(str(arms) for _ in range(nodes)),
                splitting=("cross_fitted",) if folds > 1 else ("in_sample",),
                qualifiers=[f"known_{role}@{k}" for role in roles for k in range(1, nodes + 1)],
                engine=engine,
                kinds=kinds,
                cells=cells,
                limits=limits,
                kind_families=(
                    {"bootstrap_bca": _LH_STATIC_BCA_FAMILIES}
                    if name in _LH_STATIC_BCA_ROWS
                    else None
                ),
            )
        )
    return tuple(rows)


def _long_horizon_targets() -> dict[str, tuple[MeasuredTarget, ...]]:
    """The targets of ``G46``: the gated truth rows and calibration cells of the three studies.

    Most truth rows of these studies report and do not gate. A quantity whose Wald row has too
    few observations for its tail gates a BCa interval instead, so many targets hold one kind.
    """
    found: dict[str, tuple[MeasuredTarget, ...]] = {
        "G46.tmle.categorical_k5_learned": (),
        "G46.sdr.sdr_categorical_k5_learned": (),
    }
    for nodes in (3, 4, 5):
        at = (nodes, nodes)
        last = _leaves_at_the_end("stochastic", nodes)
        paired = _differences("stochastic", reference=last, visits=at)

        # Two arms. The Wald interval of the never level gates at three nodes only.
        switch = _leaves_at_the_end("1", nodes)
        binary = (
            *_levels("rule", switch, "stochastic", visits=at),
            *_levels("0", visits=at, interval="wald" if nodes == 3 else "bca"),
            *_levels("1", visits=at, interval="bca"),
            *_differences("1", "rule", switch, "stochastic", reference="0", visits=at),
            *paired,
        )
        if nodes == 5:
            binary += _differences("rule", "stochastic", reference="0", visits=at, interval="bca")
        found[f"G46.tmle.binary_k{nodes}"] = binary
        found[f"G46.sdr.sdr_binary_k{nodes}"] = binary

        # Three arms, calibration cells first.
        known = (
            *_levels("stochastic", visits=at),
            *_differences("2", "rule", "stochastic", reference="0", visits=at),
            *paired,
        )
        if nodes < 5:
            found[f"G46.sdr.sdr_categorical_k{nodes}"] = known
        switch = _leaves_at_the_end("2", nodes)
        by_wald: tuple[Descriptor, ...] = {
            3: ("0", "rule", switch, last),
            4: ("0", "rule", last),
            5: ("0",),
        }[nodes]
        by_bca: tuple[Descriptor, ...] = {
            3: ("2",),
            4: ("2", switch),
            5: ("2", "rule", "stochastic", switch, last),
        }[nodes]
        found[f"G46.tmle.categorical_k{nodes}"] = (
            *known,
            *_levels(*by_wald, visits=at),
            *_differences(last, reference="0", visits=at),
            *(_differences(switch, reference="0", visits=at) if nodes == 3 else ()),
            *_levels(*by_bca, visits=at, interval="bca"),
            *_differences(
                *(("2",) if nodes == 3 else ("2", switch)),
                reference="0",
                visits=at,
                interval="bca",
            ),
        )

    five = (5, 5)
    last = _leaves_at_the_end("stochastic", 5)
    found["G46.tmle.binary_k5"] += (
        *_levels(last, visits=five),
        *_differences(last, reference="0", visits=five, interval="bca"),
    )
    found["G46.tmle.categorical_k5"] += _differences(
        "stochastic", reference=last, visits=five, interval="bca"
    )
    taper: Descriptor = ("2", *("stochastic",) * 4)
    found["G46.sdr.sdr_categorical_k5"] = (
        *found["G46.tmle.categorical_k5"],
        *_levels(taper, visits=five, interval="bca"),
        *_differences(taper, reference="0", visits=five, interval="bca"),
        *_differences(taper, reference="stochastic", visits=five, interval="bca"),
    )
    crossfit = (
        *_levels("0", visits=five),
        *_differences("rule", "stochastic", last, reference="0", visits=five),
        *_differences("stochastic", reference=last, visits=five),
    )
    found["G46.tmle.categorical_k5_crossfit"] = crossfit
    found["G46.sdr.sdr_categorical_k5_crossfit"] = crossfit
    return found


def _leaves_at_the_end(node: str, nodes: int) -> tuple[str, ...]:
    """The plan of ``node`` at every decision but the last, which gives arm 0."""
    return (*(node,) * (nodes - 1), "0")


def _measured_bands() -> dict[str, tuple[frozenset[Target], ...]]:
    """The bands whose own gated cell passed over a member that no check scored alone.

    ``G23.cross_fitted`` has no check of the plan that treats once and then stops, and some
    members of the two long-horizon bands gate a BCa interval only.
    """
    return {
        **{
            f"G46.tmle.{arms}_k5": _band_over(
                *static,
                "rule",
                _leaves_at_the_end(static[-1], 5),
                "stochastic",
                _leaves_at_the_end("stochastic", 5),
                reference="0",
                visit=5,
            )
            for arms, static in (("binary", ("1",)), ("categorical", ("2",)))
        },
    }


TARGETS: Final = _long_horizon_targets()


MEASURED_BANDS: Final = _measured_bands()


_HORIZON_RULE: Final = (
    "The rule studied treats at the first decision by a baseline covariate, then while the current "
    "covariate is one."
)


_HORIZON_PAIR: Final = (
    "The difference of two policies is supported only from a fit that names the second one as "
    "reference=, because this row does not license result.contrast()."
)


_HORIZON_BINARY: Final = (
    f"{_HORIZON_RULE} The known policy studied treats with probability 0.5 to 0.75, by the current "
    f"covariate. Another rule or known policy takes the same label, on the theory alone. "
    f"{_HORIZON_PAIR}"
)


_HORIZON_CATEGORICAL: Final = (
    f"{_HORIZON_RULE} The known policy studied draws among three arms, by the current covariate "
    "and the earlier arm. Another rule or known policy takes the same label, on the theory alone. "
    f"{_HORIZON_PAIR}"
)


STUDIED_PLANS: Final[Mapping[str, str]] = {
    **{
        f"G46.{name}": _HORIZON_BINARY
        for name in (
            *(f"tmle.binary_k{nodes}" for nodes in (3, 4, 5)),
            *(f"sdr.sdr_binary_k{nodes}" for nodes in (3, 4, 5)),
        )
    },
    **{
        f"G46.{name}": _HORIZON_CATEGORICAL
        for name in (
            *(f"tmle.categorical_k{nodes}" for nodes in (3, 4, 5)),
            *(f"sdr.sdr_categorical_k{nodes}" for nodes in (3, 4, 5)),
            "tmle.categorical_k5_crossfit",
            "sdr.sdr_categorical_k5_crossfit",
        )
    },
}


BAND_CELLS: Final[Mapping[str, tuple[str, ...]]] = {
    # long_horizon_properties.fit_key: the joint arm of the K = 5 binary fit set.
    "G46.tmle.binary_k5": (_band("long_horizon_ltmle", "k5"),),
}
