"""Inverse-weight readings whose summaries the contract test checks (X132).

The standalone reading of :func:`~cleverly.validation.inverse_weight_calibration`, built from
the model-check fixtures: a cross-fitted fit whose two treatment arms are tested, the same fit
with a planted finding, and a collaborative fit whose selected mechanism is described but not
tested.
"""

from __future__ import annotations

from typing import Any

from cleverly.validation import InverseWeightCalibration

from . import Case
from ._check_fidelity import read_weight_calibration
from .models import collaborative, cross_fitted, in_sample, planted_weight_finding

__all__ = ["FIXTURES"]


def _reading(check: Any) -> InverseWeightCalibration:
    reading = check.weight_calibration
    assert reading is not None
    return reading


def tested() -> InverseWeightCalibration:
    """Both arms of a cross-fitted logistic treatment model, in the family."""
    return _reading(cross_fitted())


def finding() -> InverseWeightCalibration:
    """The same reading with one arm a planted finding."""
    return _reading(planted_weight_finding(cross_fitted()))


def selected() -> InverseWeightCalibration:
    """A collaborative working mechanism: numbers printed, no member tested."""
    return _reading(collaborative())


def fitted_in_sample() -> InverseWeightCalibration:
    """An in-sample fit: the fitted mechanism is read on its own rows and not tested."""
    return _reading(in_sample())


def _case(build: Any) -> Case:
    return Case(build, fidelity=read_weight_calibration)


FIXTURES = {
    "weights_tested": _case(tested),
    "weights_finding": _case(finding),
    "weights_selected": _case(selected),
    "weights_in_sample": _case(fitted_in_sample),
}
