"""The support-key scaffolding of ``method="riesz_tmle"``: its options and the policy form.

The policy form of a direct point MTP key is read from the declared policies and support
(plan section 6.4). Each fixture of T-MTP-LABEL is pinned here with its form and reason, so a
wrong predicate fails before the fit that reads it is built.
"""

from __future__ import annotations

from typing import Any

import pytest

from cleverly._support import (
    POLICY_BREAKPOINT_REASON,
    POLICY_UNBOUNDED_REASON,
    POLICY_UNCHECKED_REASON,
    SupportKey,
    riesz_options,
    riesz_policy_form,
)
from cleverly.interventions import ModifiedPolicy, Piece, Piecewise, Scale, Shift, Support

INF = float("inf")
SUPPORT = Support(0.0, 4.0)


def _mapped(lower: Any = -INF, upper: Any = INF) -> Piece:
    return Piece(lower, upper, lambda a, h: 0.9 * a, lambda b, h: b / 0.9, lambda b, h: 1 / 0.9)


def _pieces(*pieces: Piece) -> ModifiedPolicy:
    return ModifiedPolicy("pieces", pieces=pieces, policy_kind="known")


@pytest.mark.parametrize(
    ("policy", "support", "reason"),
    [
        (_pieces(_mapped()), SUPPORT, None),
        (_pieces(_mapped(0.0, 4.0)), SUPPORT, None),
        (_pieces(Piece(-INF, 2.0), _mapped(2.0, INF)), SUPPORT, POLICY_BREAKPOINT_REASON),
        (_pieces(_mapped(1.0, 3.0)), SUPPORT, POLICY_UNCHECKED_REASON),
        (_pieces(_mapped()), Support(-INF, INF), POLICY_UNCHECKED_REASON),
        (_pieces(_mapped()), None, POLICY_UNCHECKED_REASON),
        (_pieces(_mapped(lambda h: 0.0, INF)), SUPPORT, POLICY_UNCHECKED_REASON),
        (Shift(0.5, cap=None), SUPPORT, POLICY_UNBOUNDED_REASON),
        (Scale(0.9, cap=None), SUPPORT, POLICY_UNBOUNDED_REASON),
        (Shift(0.5, cap=4.0), SUPPORT, POLICY_BREAKPOINT_REASON),
        (
            Piecewise(pieces=((-INF, 2.0, Shift(0.5, cap=None)), (2.0, INF, Shift(0.0, cap=None)))),
            SUPPORT,
            POLICY_BREAKPOINT_REASON,
        ),
    ],
    ids=[
        "covering piece",
        "piece equal to the support",
        "identity and mapped",
        "narrower piece",
        "infinite support",
        "no support",
        "callable bound",
        "uncapped shift",
        "uncapped scale",
        "capped shift",
        "piecewise",
    ],
)
def test_the_policy_form_and_its_reason(policy: Any, support: Any, reason: str | None) -> None:
    form, reasons = riesz_policy_form((policy,), support)
    assert form == ("single_covering_piece" if reason is None else "other")
    assert reasons == (() if reason is None else (reason,))


def test_every_policy_must_be_a_covering_piece() -> None:
    form, reasons = riesz_policy_form((_pieces(_mapped()), Shift(0.5, cap=None)), SUPPORT)
    assert (form, reasons) == ("other", (POLICY_UNBOUNDED_REASON,))


def test_the_options_follow_the_representer() -> None:
    assert riesz_options(representer="analytic", submodel="covariate") == {
        "representer": "analytic",
        "submodel": "covariate",
        "dictionary": "none",
    }
    direct = riesz_options(
        representer="direct",
        submodel="weighted",
        dictionary="sieve",
        tuning="theorem",
        policy_form="single_covering_piece",
    )
    assert direct["policy_form"] == "single_covering_piece"
    for bad in (
        {"representer": "direct", "submodel": "covariate"},
        {"representer": "analytic", "submodel": "covariate", "tuning": "theorem"},
        {"representer": "analytic", "submodel": "covariate", "policy_form": "other"},
        {"representer": "learned", "submodel": "covariate"},
        {"representer": "direct", "submodel": "covariate", "dictionary": "x", "tuning": "theorem"},
    ):
        with pytest.raises(ValueError):
            riesz_options(**bad)


def _key(options: dict[str, str]) -> SupportKey:
    return SupportKey(
        kind="point",
        engine=("riesz_tmle",),
        family=frozenset({"P5"}),
        outcome=("binary",),
        missing=("none",),
        treatment=("continuous",),
        weighting="none",
        splitting=("cross_fit",),
        dependence="iid",
        qualifiers=frozenset(),
        options=tuple(sorted(options.items())),
    )


def test_a_policy_form_option_separates_direct_mtp_keys() -> None:
    """A direct MTP key differs on its options from a row of the other form or of none."""
    direct = {"representer": "direct", "submodel": "covariate", "dictionary": "sieve"}
    direct["tuning"] = "theorem"
    covering = _key(riesz_options(**direct, policy_form="single_covering_piece"))
    other = _key(riesz_options(**direct, policy_form="other"))
    unmarked = _key(riesz_options(**direct))
    assert covering.differing_axes(covering) == ()
    assert covering.differing_axes(other) == ("options",)
    assert other.differing_axes(unmarked) == ("options",)
