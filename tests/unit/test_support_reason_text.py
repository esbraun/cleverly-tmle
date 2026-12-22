"""What a support reason says about its own fit: the limit it compares, the evidence, the df.

Each class covers one audit row. None of these texts decides a label, so every class also checks
that the label, status and interval stand. The standard errors in :data:`STORED` were computed
before the texts changed.

* ``TestComparedNumbers`` (X227, X305): a setting and the limit it failed never read alike.
* ``TestLowDoseSupport`` (X215): the reason below the dose floor states what the study reports.
* ``TestMediationDerived`` (X225): the shared contrast helpers claim no support a study lacks.
* ``TestStructuralLearners`` (X233): the learner advice names records the fit holds.
* ``TestFewClusterReasons`` (X284): the reason names the df the interval uses.
* ``TestSparseArmCases`` (X302): the sparse-arm reason states a shortfall only when it was counted.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import pytest

from cleverly._support import (
    Support,
)
from cleverly.estimators.dose_response import dose_response_support
from cleverly.utils.text import distinct_texts

#: Standard errors at cleverly-tmle 6afacaede, before any text of this module changed.
STORED: dict[str, dict[str, float]] = {
    "iterated mean": {
        "risk_regimen[arm0 @ t=5]": 0.0178572494371,
        "risk_regimen[arm1 @ t=5]": 0.0258203700682,
        "ate_regimen[arm1 vs arm0 @ t=5]": 0.0267813933497,
    },
    "one-step hazard": {
        "risk_regimen[arm0 @ t=5]": 0.0172761265305,
        "risk_regimen[arm1 @ t=5]": 0.0259366066594,
        "ate_regimen[arm1 vs arm0 @ t=5]": 0.026701648624,
    },
    "iterative hazard": {
        "risk_regimen[arm0 @ t=5]": 0.017263503903,
        "risk_regimen[arm1 @ t=5]": 0.0259389623272,
        "ate_regimen[arm1 vs arm0 @ t=5]": 0.0267028831861,
    },
    "riesz ate": {"ate": 0.0519049274636},
    "riesz rr": {"rr": 0.103685563735},
    "tilt": {"ey_ipsi[odds x2]": 0.0323042605076},
    "jackknife": {"ate": 0.0905345132924, "ey1": 0.0830705115286, "ey0": 0.0361398020933},
}


def flat(text: Any) -> str:
    return " ".join(str(text).split())


# ------------------------------------------------------------------ X227 and X305


class TestComparedNumbers:
    @pytest.mark.parametrize(
        ("values", "spec", "expected"),
        [
            ((0.3, 0.01), ".4g", ("0.3", "0.01")),
            ((0.01, 0.01), ".4g", ("0.01", "0.01")),
            ((0.25001, 0.25), ".4g", ("0.25001", "0.25")),
            ((19.6, 20.0), ".0f", ("19.6", "20")),
            ((12.4, 20.0), ".0f", ("12", "20")),
            ((math.nextafter(60.0, 0.0), 60.0), "g", ("59.99999999999999", "60")),
        ],
    )
    def test_known_pairs(self, values: Any, spec: str, expected: Any) -> None:
        assert distinct_texts(*values, spec=spec) == expected

    def test_unequal_numbers_read_differently_and_in_order(self) -> None:
        rng = np.random.default_rng(20261222)
        collisions = 0
        for _ in range(2_000):
            base = float(10.0 ** rng.uniform(-4, 4))
            other = base * (1.0 + float(10.0 ** rng.uniform(-15.5, 0)))
            if other == base:
                other = math.nextafter(base, math.inf)
            low, high = distinct_texts(base, other)
            assert float(low) < float(high)
            collisions += f"{base:.4g}" == f"{other:.4g}"
        assert collisions > 500

    @pytest.mark.parametrize(
        ("floor", "shown"),
        [(math.nextafter(60.0, 0.0), "59.99999999999999"), (45.0, "45"), (0.0, "0")],
    )
    def test_a_dose_floor_below_the_default(self, floor: float, shown: str) -> None:
        for support in self._dose(floor):
            assert support.label == "experimental"
            assert support.reason.startswith(f"The support floor is {shown}, below the 60 the ")

    @pytest.mark.parametrize("floor", [60.0, math.nextafter(60.0, 99.0), 75.0])
    def test_a_dose_floor_at_or_above_the_default(self, floor: float) -> None:
        assert {support.label for support in self._dose(floor)} == {"supported"}

    @staticmethod
    def _dose(floor: float) -> tuple[Support, Support]:
        return dose_response_support(
            outcome="binary",
            fluctuation="logistic",
            strata=False,
            cross_fitted=True,
            weighted=False,
            support_floor=floor,
        )
