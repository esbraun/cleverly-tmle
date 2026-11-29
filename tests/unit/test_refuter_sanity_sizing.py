"""The declared size of the sanity phases of the four refutation-calibration studies.

The primary phase of ``refuter-calibration-longitudinal``, ``refuter-calibration-point``,
``refuter-calibration-band`` and ``refuter-sampled`` fits each study's subject against its exact
truth. No verdict rule reads it; its six truth rows are a sanity check on each law. At 200
replications a perfectly calibrated row could not clear the coverage floor at 99% confidence
(pass probability 0.455), which left the rows red under ``X82-short-study-sanity`` by design.

Each phase is re-declared at 1,000 replications, before its run. Coverage is the binding leg of
the truth gate: the bias leg passes with probability above 0.9999 at zero bias, and the SE-ratio
leg reads the sanity screen [0.80, 1.20], which a calibrated row at this size clears with
probability near 1. The six rows pass together with probability above 0.99 at a true coverage of
0.95. The draws are per-replicate seeds, so the registered 200 are the first 200 of the 1,000.

Declared before the run, the SE-ratio reading of every truth row, by its 99% bootstrap interval
(the sanity screen [0.80, 1.20] cannot see a 7% departure):

* entirely below 1: an anti-conservative SE, a defect suspect diagnosed with paired fresh-seed
  arms before the owner closes, whatever the truth gate reads;
* entirely above 1, on a row with independent evidence: consistent when it overlaps that
  evidence's 99% SE-ratio interval, a defect suspect when the two are disjoint;
* entirely above 1, on a row without: conservative when its lower end is at or below 1.07, a
  defect suspect when the whole interval lies above 1.07;
* containing 1 and inside [0.93, 1.07]: calibrated within the band;
* containing 1 and leaving the band: under-resolved, with no consequence for the owner.

Two rows carry a signal at 200 draws. The longitudinal ``end_of_study/ate`` (SDR) row read 0.9271.
The sampled ``gaussian/ate`` row read 1.197 (1.066 to 1.373); its independent evidence is the same
study's 1,000 I2-F trials of the configuration on other seeds (SE ratio 1.015, coverage 0.950), and
it is read against their 99% SE-ratio interval, above 1 or not.  The other five rows have none.
The registered draws are read again inside the 1,000; at the floor a two-look test at most about
doubles the per-look false-pass rate of 0.005.
"""

from __future__ import annotations

import pytest

from tests.studies import (
    refuter_calibration_band,
    refuter_calibration_longitudinal,
    refuter_calibration_point,
    refuter_sampled,
)
from tests.studies.evidence.registry import Margins
from tests.studies.repeated_sizing import (
    bias_equivalent_probability,
    coverage_floor_pass_probability,
)

STUDIES = (
    refuter_calibration_longitudinal,
    refuter_calibration_point,
    refuter_calibration_band,
    refuter_sampled,
)
#: The declared sanity size of every study.
DECLARED = 1_000
#: The size each phase had before the re-declaration, the mutation the rule must reject.
REGISTERED = 200


def row_pass_probability(replicates: int, coverage: float = 0.95) -> float:
    """P(one calibrated truth row passes its bias and coverage legs) at ``replicates``."""
    margins = Margins()
    return float(bias_equivalent_probability(margins, 0.0, replicates)) * (
        coverage_floor_pass_probability(margins, replicates, coverage)
    )


def family_pass_probability(replicates: int, coverage: float = 0.95) -> float:
    """P(every truth row of the four studies passes), the rows independent."""
    rows = sum(len(study.SCENARIOS) for study in STUDIES)
    return row_pass_probability(replicates, coverage) ** rows


def test_every_study_declares_the_sanity_size() -> None:
    for study in STUDIES:
        assert study.PRIMARY_REPLICATES == DECLARED
        assert study.STUDY.replicates == DECLARED
        assert study.STUDY.margins == Margins()


def test_the_six_truth_rows_are_the_owner_rows() -> None:
    assert sum(len(study.SCENARIOS) for study in STUDIES) == 6


def test_the_declared_size_resolves_the_coverage_floor() -> None:
    assert row_pass_probability(DECLARED) >= 0.995
    assert family_pass_probability(DECLARED) >= 0.95
    # A row whose coverage sits a point low still passes more often than not.
    assert family_pass_probability(DECLARED, coverage=0.94) >= 0.85


def test_the_registered_size_could_not() -> None:
    assert row_pass_probability(REGISTERED) == pytest.approx(0.30, abs=0.05)
    assert family_pass_probability(REGISTERED) < 0.05


def test_the_declared_size_is_the_primaries_floor() -> None:
    # guide rule: primaries at 1,000 replications or more; 800 misses the 0.94 case.
    assert family_pass_probability(800, coverage=0.94) < family_pass_probability(DECLARED, 0.94)
    assert DECLARED >= 1_000
