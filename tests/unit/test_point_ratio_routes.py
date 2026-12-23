"""Compare post-fit arm ratios with the corresponding registered fit on identical data."""

from __future__ import annotations

from typing import Any

import pytest

from tests.unit.test_point_contrast_support import PAIR, STUDIES, TARGETS, _same_ratio, _supported


def _compare(means: Any, full: Any, row: str, pair: tuple[str, str] = PAIR) -> None:
    for name in pair:
        assert means[name].support.row == row
        assert means[name].support.label == "supported"
    for kind in ("rr", "or"):
        native = full.ratio(*pair, kind=kind)
        assert native.name not in means.estimates
        registered = full[native.name]
        post = means.ratio(*pair, kind=kind, name="renamed")
        _same_ratio(post, registered)
        _same_ratio(native, registered)
        for result in (post, native):
            if kind == "or" and row == "RZ01":
                assert result.support.label == "experimental"
            else:
                _supported(result, row, STUDIES[row])


@pytest.mark.parametrize("arm,row", [("A-both", "T02.binary"), ("D-both", "RZ01")])
def test_riesz_analytic_twin_and_direct_representer(arm: str, row: str) -> None:
    from tests.studies import riesz_point as study
    from tests.studies.riesz_study_tools import fit_arm

    frame, _ = study.draw_from_seed(study.SCENARIO, 1200, 47610)
    means = fit_arm(study.ARMS[arm], frame, 0, estimands=PAIR)
    full = fit_arm(study.ARMS[arm], frame, 0, estimands=TARGETS)
    for fit in (means, full):
        key = fit.config.support_key
        assert key.engine == ("riesz_tmle",)
        assert dict(key.options)["representer"] == ("analytic" if arm == "A-both" else "direct")
    _compare(means, full, row)
