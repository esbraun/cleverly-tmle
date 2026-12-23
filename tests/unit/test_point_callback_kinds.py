"""Changing a helper's requested input kind cannot qualify a point callback."""

from cleverly._support import Kind, combine_support
from cleverly.inference.results import smooth_contrast
from tests.unit.test_point_contrast_support import GAP, PAIR, _fit


def test_point_callbacks_cannot_borrow_a_different_input_kind() -> None:
    fit = _fit()
    parents = [fit[key].support for key in PAIR]
    assert fit["ey1"].psi != fit["ey0"].psi
    kinds: tuple[Kind, ...] = ("derived", "point", "wald")
    for kind in kinds:
        assert combine_support(parents, kind=kind).label == "supported"
        estimate = smooth_contrast(
            fit.estimates,
            lambda p: 1 / (p[0] - p[1]),
            PAIR,
            n=fit.n,
            support_kind=kind,
        )
        assert estimate.support.label == "experimental"
        assert GAP in estimate.support.reason
        assert estimate.support.row is None
        assert not estimate.support.evidence
