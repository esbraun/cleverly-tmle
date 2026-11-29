"""The declared size of the ``targeting_necessity`` family of ``weighted-ltmle`` (Fix-7 part B).

The family's four cells read one draw: the targeted and untargeted fits of the static and
dynamic contrasts.  The static untargeted control must be discriminated from the truth, outside
the 0.25 SD margin, or the family reads red.  Its exact-law bias ``b_inf`` sits 0.341 of its SD
from the truth, so the registered 1,200 replicates discriminated it with probability 0.72, below
the 0.80 floor a power-type cell must reach before its run.  ``b_inf`` is a population quantity
that no draw moves; the control's law, estimand and margin stay as registered.

The draws are per-replicate seeds, so the registered 1,200 are the first 1,200 of the new run,
and their committed mean, -0.019501, enters the size.  The new draws are taken at ``b_inf``, at
the SD the RM18 design OW measured on 2,655 fresh draws and at the upper end of its 99%
interval.  3,600 is the smallest multiple of 400 at which the control is discriminated with
probability 0.95 or more across that interval.

The registered draws are read a second time.  At the margin a two-look test at most about doubles
the per-look false-discrimination rate of 0.005, to about 0.01.  The mutation is the registered
design's own unconditional power, ``p_1200`` = 0.719, below the floor.
"""

from __future__ import annotations

import math

import pytest
from scipy.stats import norm, t

from tests.diagnostics.rm18_ordinary_weighted import run as ow
from tests.studies import canonical_weighted_ltmle as ordinary
from tests.studies import canonical_weighted_ltmle_crossfit as crossfit
from tests.studies import weighted_longitudinal_properties_common as common

pytestmark = pytest.mark.xdist_group("weighted_ltmle_targeting_design")

#: The committed reading the size was taken from, frozen here because the run replaces it.
REGISTERED_REPLICATES = 1_200
PREFIX_BIAS = -0.019501
#: OW-C's fresh SD of the static untargeted estimate and its 99% percentile interval.
FRESH_SD = 0.064628
FRESH_SD_INTERVAL = (0.0623, 0.0669)
#: OW-C's exact-law limit, rebuilt below.
B_INF = -0.022051
DECLARED = 3_600


def discriminated_given_prefix(replicates: int, sd: float, bias: float = B_INF) -> float:
    """P(the control's 99% bias interval clears the margin), the first 1,200 draws committed.

    The cell's mean is ``(1,200 * prefix + m * new) / R`` with ``m = R - 1,200`` new draws at
    ``bias``.  The control is discriminated on the side of its bias when that mean lies beyond the
    margin plus the interval's half-width, both in units of ``sd``.

    One ``sd`` serves the new draws and the margin. The run's margin uses the pooled empirical
    SD, which includes the prefix's 0.0634, so at the upper end of the SD interval this model is
    conservative: 0.960 here against 0.981 with the pooled SD.
    """
    new = replicates - REGISTERED_REPLICATES
    mean = (REGISTERED_REPLICATES * PREFIX_BIAS + new * bias) / replicates
    spread = sd * math.sqrt(new) / replicates
    half = float(t.ppf(0.995, replicates - 1)) * sd / math.sqrt(replicates)
    bound = ow.MARGIN * sd + half
    return float(norm.cdf((-bound - mean) / spread) + norm.sf((bound - mean) / spread))


def test_the_exact_law_limit_is_the_sized_one() -> None:
    assert ow.b_inf() == pytest.approx(B_INF, abs=5e-7)
    # Nonzero witness: the plug-in without its weights has another limit.
    unweighted = ow.exact_untargeted("mechanism_correct", use_weights=False)
    assert (
        abs(unweighted["always"] - unweighted["never"] - ow.law.TRUTH[ow.shared.STATIC] - B_INF)
        > 1e-3
    )


def test_the_registered_size_was_below_the_power_floor() -> None:
    assert ow.discrimination_probability(abs(B_INF) / FRESH_SD, REGISTERED_REPLICATES) < 0.80


def test_the_declared_size_discriminates_the_control() -> None:
    assert common.TARGETING_REPLICATES[ordinary.STUDY.slug] == DECLARED
    for sd in (FRESH_SD, *FRESH_SD_INTERVAL):
        assert discriminated_given_prefix(DECLARED, sd) >= 0.95
    # 3,200, the next multiple of 400 down, misses at the upper end of the SD interval.
    assert discriminated_given_prefix(DECLARED - 400, FRESH_SD_INTERVAL[1]) < 0.95


def test_only_the_ordinary_studys_family_moves() -> None:
    def count(record: object, family: str, label: str) -> int:
        return sum(1 for p in common._payloads(record) if (p[0], p[1]) == (family, label))

    assert count(ordinary.STUDY, "targeting_necessity", "targeted") == DECLARED
    assert count(crossfit.STUDY, "targeting_necessity", "targeted") == common.NECESSITY_REPLICATES
    assert count(ordinary.STUDY, "weight_necessity", "weighted") == common.NECESSITY_REPLICATES
