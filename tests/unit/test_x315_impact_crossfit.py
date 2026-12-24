"""No study draws or fits. Check the declared keys and committed decisions."""

import pytest

from tests.diagnostics.x315_impact import crossfit as cv
from tests.diagnostics.x315_impact.checkpoint import decode, encode


@pytest.mark.parametrize(
    ("registration", "folds", "evaluation", "scheme", "gain"),
    [
        ("tmle3_cvtmle", 10, False, "pooled", 0.35),
        ("cvtmle_fold", 10, True, "pooled", 0.3475),
        ("zepid_cvtmle", 2, True, "fold", 0.33),
    ],
)
def test_declared_pair(registration, folds, evaluation, scheme, gain):
    adapter = cv.build(registration)
    anchor = decode(encode(adapter.anchors()))
    keys = [key for (key,) in adapter.rounds()]
    assert [key.replicate for key in keys] == list(range(240))
    assert len({key.payload["sample_seed"] for key in keys}) == 240
    assert anchor["endpoints"]["gain_lower"] == gain
    assert anchor["allowed"] == 4
    assert all(row["property_passed"] for row in anchor["decisions"].values())
    control = anchor["protocol"][cv.CONTROL]
    assert not control["cross_fit"] and not control["cv_evaluation"]
    assert control["repeats"] == 1 and control["targeting_scheme"] == "pooled"
    pos = anchor["protocol"][adapter.positive]
    assert pos["cross_fit"] and pos["n_folds"] == folds
    assert pos["cv_evaluation"] == evaluation and pos["targeting_scheme"] == scheme
    assert pos["law"] == control["law"]
    assert pos["q_bounds"] == control["q_bounds"] == [0, 1]
