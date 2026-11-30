"""The declared size of the sanity phases of the four refutation-calibration studies.

The primary phase of ``refuter-calibration-longitudinal``, ``refuter-calibration-point``,
``refuter-calibration-band`` and ``refuter-sampled`` fits each study's subject against its exact
truth. No verdict rule reads it; its six truth rows are a sanity check on each law. At 200
replications a perfectly calibrated row could not clear the coverage floor at 99% confidence
(pass probability 0.455), which left the rows red under ``X82-short-study-sanity`` by design.

Each phase is re-declared at 1,000 replications, before its run. Coverage is the binding leg of
the truth gate: the bias leg passes with probability above 0.9999 at zero bias, and the SE-ratio
leg reads the sanity screen [0.80, 1.20], which a calibrated row at this size clears with
probability near 1.  :func:`row_pass_probability` leaves that leg out; for the sampled row it binds
only at a true ratio of about 1.12 or more, which the reading below calls a defect suspect anyway.
The six rows pass together with probability above 0.99 at a true coverage of
0.95. The draws are per-replicate seeds, so the registered 200 are the first 200 of the 1,000.

Declared before the run, the SE-ratio reading of every truth row, by its 99% bootstrap interval
(the sanity screen [0.80, 1.20] cannot see a 7% departure).  :func:`se_ratio_reading` applies it:

* any interval, on a row with independent evidence (read first): consistent when it overlaps that
  evidence's 99% SE-ratio interval, disjoint (a defect suspect) when it does not;
* entirely below 1, no independent evidence: an anti-conservative SE (a defect suspect);
* entirely above 1, no independent evidence: conservative when its lower end is at or below 1.07,
  conservative beyond the band (a defect suspect) when the whole interval lies above 1.07;
* containing 1 and inside [0.93, 1.07], no independent evidence: calibrated within the band;
* containing 1 and leaving the band, no independent evidence: under-resolved, with no consequence
  for the owner.

Every defect suspect (anti-conservative, disjoint, or conservative beyond the band) is diagnosed
with paired fresh-seed arms before the owner closes, whatever the truth gate reads.

Two rows carry a signal at 200 draws. The longitudinal ``end_of_study/ate`` (SDR) row read 0.9271.
The sampled ``gaussian/ate`` row read 1.197 (1.066 to 1.373); its independent evidence is the same
study's 1,000 I2-F trials of the configuration on other seeds (SE ratio 1.015, coverage 0.950), and
it is read against their 99% SE-ratio interval, in any direction.  That interval is computed from
the ``cell == "I2-F"`` rows of ``tests/canonical/refuter_sampled/trials.csv`` as committed at
``305c37c``; the regenerated file must reproduce it, which
:func:`test_the_sampled_row_evidence_is_the_declared_interval` checks.  The other five rows have none.
The registered draws are read again inside the 1,000; at the floor a two-look test at most about
doubles the per-look false-pass rate of 0.005.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from tests.studies import (
    refuter_calibration_band,
    refuter_calibration_longitudinal,
    refuter_calibration_point,
    refuter_sampled,
)
from tests.studies.evidence.performance import se_ratio_interval
from tests.studies.evidence.registry import Margins
from tests.studies.evidence.seeds import stream_seed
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
#: The calibration band of the SE-ratio reading.
BAND = (0.93, 1.07)
#: The readings that make a row a defect suspect.
SUSPECTS = frozenset({"anti-conservative", "disjoint", "conservative-beyond-band"})
#: The sampled row's independent evidence: the I2-F trials' declared 99% SE-ratio interval.
I2F_INTERVAL = (0.95787, 1.08172)
#: The rows read against independent evidence: ``(slug, scenario, estimand)``.
EVIDENCE_ROWS = {("refuter-sampled", "gaussian", "ate"): I2F_INTERVAL}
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


def se_ratio_reading(
    lower: float, upper: float, evidence: tuple[float, float] | None = None
) -> str:
    """The declared reading of one truth row's 99% SE-ratio interval."""
    if evidence is not None:
        return "consistent" if lower <= evidence[1] and evidence[0] <= upper else "disjoint"
    if upper < 1.0:
        return "anti-conservative"
    if lower > 1.0:
        return "conservative" if lower <= BAND[1] else "conservative-beyond-band"
    return "calibrated" if BAND[0] <= lower and upper <= BAND[1] else "under-resolved"


def i2f_interval() -> tuple[float, float]:
    """The I2-F trials' 99% SE-ratio interval, from the committed ``trials.csv``."""
    trials = pd.read_csv(refuter_sampled.STUDY.artifacts / "trials.csv")
    trials = trials.loc[trials["cell"] == "I2-F"]
    interval = se_ratio_interval(
        trials["full_estimate"].to_numpy(dtype=float),
        trials["full_std_error"].to_numpy(dtype=float),
        record=refuter_sampled.STUDY,
        seed=stream_seed(refuter_sampled.STUDY, "fix7", "i2f-se-ratio"),
    )
    return interval.low, interval.high


def readings() -> dict[tuple[str, str, str], str]:
    """The reading of every truth row, from each study's committed ``performance-tests.csv``."""
    result = {}
    for study in STUDIES:
        table = pd.read_csv(study.STUDY.artifacts / "performance-tests.csv")
        for row in table.itertuples():
            key = (study.STUDY.slug, row.scenario, row.estimand)
            result[key] = se_ratio_reading(
                row.se_ratio_ci_lower, row.se_ratio_ci_upper, EVIDENCE_ROWS.get(key)
            )
    return result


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
    # guide rule (studies.md, "Design rules"): primaries at 1,000 replications or more.
    assert DECLARED >= 1_000


@pytest.mark.parametrize(
    ("lower", "upper", "evidence", "reading"),
    [
        (0.90, 0.99, None, "anti-conservative"),
        (1.01, 1.06, None, "conservative"),
        (1.07, 1.20, None, "conservative"),
        (1.071, 1.20, None, "conservative-beyond-band"),
        (0.95, 1.05, None, "calibrated"),
        (0.93, 1.07, None, "calibrated"),
        (0.92, 1.05, None, "under-resolved"),
        (0.97, 1.10, None, "under-resolved"),
        # The evidence row is read first, in every direction.
        (1.066, 1.373, I2F_INTERVAL, "consistent"),
        (1.09, 1.30, I2F_INTERVAL, "disjoint"),
        (0.80, 0.95, I2F_INTERVAL, "disjoint"),
        (0.90, 1.00, I2F_INTERVAL, "consistent"),
    ],
)
def test_the_reading_table(
    lower: float, upper: float, evidence: tuple[float, float] | None, reading: str
) -> None:
    assert se_ratio_reading(lower, upper, evidence) == reading


def test_the_sampled_row_evidence_is_the_declared_interval() -> None:
    assert stream_seed(refuter_sampled.STUDY, "fix7", "i2f-se-ratio") == 2_803_228_674
    assert np.allclose(i2f_interval(), I2F_INTERVAL, rtol=0.0, atol=5e-5)


def test_every_truth_row_takes_one_reading() -> None:
    table = readings()
    assert len(table) == 6
    assert set(EVIDENCE_ROWS) <= set(table)


#: The six readings the registration published (Fix-7 part D); the owner closed on these.
PUBLISHED = {
    ("refuter-calibration-band", "point", "ate"): "under-resolved",
    ("refuter-calibration-longitudinal", "end_of_study", "ate"): "calibrated",
    ("refuter-calibration-longitudinal", "survival", "ate"): "calibrated",
    ("refuter-calibration-point", "binomial", "ate"): "under-resolved",
    ("refuter-calibration-point", "gaussian", "ate"): "calibrated",
    ("refuter-sampled", "gaussian", "ate"): "consistent",
}


def test_the_committed_readings_are_the_published_ones_and_none_is_a_suspect() -> None:
    """A regeneration that moves a reading, or turns a row into a defect suspect, fails here."""
    table = readings()
    assert table == PUBLISHED
    assert not set(table.values()) & SUSPECTS
