"""Changing a helper's requested input kind cannot qualify a point callback."""

import numpy as np

from cleverly._summary._estimates import plain_support_reason
from cleverly._support import Kind, combine_support
from cleverly.inference.results import smooth_contrast
from tests.unit.test_point_contrast_support import GAP, PAIR, SEED, _fit, _frame


def test_point_callbacks_cannot_borrow_a_different_input_kind() -> None:
    # Balanced assignment keeps the input arm counts above the in-sample floor.
    frame = _frame()
    rng = np.random.default_rng(SEED)
    frame["A"] = rng.permutation(np.arange(len(frame)) % 2)
    frame["Y"] = rng.binomial(1, 0.2 + 0.4 * frame["A"])
    fit = _fit(frame=frame)
    parents = [fit[key].support for key in PAIR]
    assert fit["ey1"].psi != fit["ey0"].psi
    kinds: tuple[Kind, ...] = ("derived", "point", "wald")
    for kind in kinds:
        assert combine_support(parents, kind=kind, interval="wald").label == "supported"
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
        assert "T01.binary" in estimate.support.reason
        assert "Input rows are" not in plain_support_reason(estimate.support.reason)
