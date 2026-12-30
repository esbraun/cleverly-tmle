"""The design of ``band-t-reference-stochastic`` (X342), recomputed.

The fit holds the static and the stochastic plans on the law that both source studies share, its
truths are theirs, and it reads the support row that the study answers for.  The probability that
every gated cell passes is recomputed from the committed pilot.  Each verdict has a mutation that
turns it red.
"""

from __future__ import annotations

import functools
from typing import Any

import numpy as np
import pandas as pd
import pytest
from scipy.stats import binom

from cleverly.utils.quantiles import beta_quantile
from tests import discrete_law_longitudinal_multivalue as static_law
from tests import discrete_law_longitudinal_policy as policy
from tests.studies import band_t_reference as main_study
from tests.studies import band_t_reference_properties as engine
from tests.studies import band_t_reference_stochastic as study
from tests.studies import band_t_reference_stochastic_properties as properties
from tests.studies import canonical_categorical_ltmle, canonical_stochastic_categorical_ltmle
from tests.studies import repeated_sizing as sizing
from tests.studies.evidence import simultaneous as joint
from tests.studies.evidence.manifest import RECORD_CONFIGURATION_KEYS
from tests.studies.evidence.registry import registered
from tests.unit.test_study_provenance import _required_from

LABEL = study.STOCHASTIC_CELL.label
BAND, REFERENCE, POINTWISE = joint.t_cells(LABEL)
#: The least probability that every gated cell of the study passes together.
STUDY_PASS = 0.90


@functools.cache
def one() -> tuple[Any, dict[str, float], pd.DataFrame]:
    """One pilot draw, its truths and its fit."""
    seed = engine.seed(LABEL, 0, pilot=True, declaration=study.DECLARATION)
    shape = engine.shape(study.STOCHASTIC_CELL.source)
    frame, truth = shape.draw(study.PRIMARY_N, seed)
    return shape.fit(frame), truth, frame


def test_the_declaration() -> None:
    assert (study.SEED, study.RESAMPLING_SEED) == (20277931, 20277932)
    assert (study.REPLICATES, study.PRIMARY_REPLICATES, study.PRIMARY_N) == (5_600, 2_800, 2_000)
    assert study.STUDY.publication_policy == "gated"
    assert study.REFERENCE_THRESHOLDS == {LABEL: None}
    assert not RECORD_CONFIGURATION_KEYS & set(study.CONFIGURATION)
    built = {cell.cell for cell in properties.declared_cells()}
    assert built == set(study.PROPERTY_CELLS[joint.FAMILY])


def test_the_cell_is_outside_the_main_study() -> None:
    assert study.STOCHASTIC_CELL not in (*main_study.CELLS, *main_study.LICENSING)
    assert not set(study.PROPERTY_CELLS[joint.FAMILY]) & set(
        main_study.PROPERTY_CELLS[joint.FAMILY]
    )


def test_the_seeds_are_the_studys_own() -> None:
    others = {
        seed
        for record in registered()
        if record.slug != study.SLUG
        for seed in (record.seed, record.resampling_seed)
    }
    assert not {study.SEED, study.RESAMPLING_SEED} & others
    run = engine.seed(LABEL, 0, declaration=study.DECLARATION)
    assert run != engine.seed(LABEL, 0, pilot=True, declaration=study.DECLARATION)
    assert run != engine.seed(LABEL, 0)


def test_the_record_lists_every_module_its_entry_points_reach() -> None:
    record = study.STUDY
    missing = _required_from(record.runner_module, record.properties_module) - set(record.modules)
    assert missing == frozenset()


def test_the_fit_holds_the_plans_of_both_source_studies() -> None:
    result, truth, _ = one()
    assert set(result.estimates) == set(study.ESTIMANDS) == set(truth)
    assert len(study.ESTIMANDS) == 13
    static = set(canonical_categorical_ltmle.STUDY.scenarios["categorical_end_of_study"])
    known = set(canonical_stochastic_categorical_ltmle.ESTIMANDS)
    assert static | known == set(study.ESTIMANDS)
    # Both studies draw from one law, so a plan they share has one truth.
    assert np.array_equal(static_law.PROBS, policy.PROBS)
    for name in study.ESTIMANDS:
        table = policy.TRUTH if name in known else static_law.TRUTH
        assert truth[name] == pytest.approx(table[name], abs=1e-15)
    assert set(result.simultaneous.bands) == set(study.ESTIMANDS)


def test_the_fit_agrees_with_both_source_studies() -> None:
    """The static plans have the numbers of their own study's fit, under its learners.

    The stochastic study regresses the first node by least squares, so its estimates of ``mix``
    and ``taper`` are close and not equal.
    """
    from tests.studies import categorical_longitudinal_common as categorical

    result, _, frame = one()
    static = categorical.fit(frame, cross_fit=False, configuration="primary")
    for name in static.estimates:
        assert result[name].psi == pytest.approx(static[name].psi, abs=1e-12)
        assert result[name].std_error == pytest.approx(static[name].std_error, rel=1e-10)
    known = canonical_stochastic_categorical_ltmle.fit(frame)
    for name in known.estimates:
        assert abs(result[name].psi - known[name].psi) < 0.1 * known[name].std_error


def test_the_fit_reads_the_row_it_answers_for() -> None:
    result, _, _ = one()
    assert {result[name].support.row for name in study.ESTIMANDS} == set(study.STOCHASTIC_CELL.rows)


def test_the_t_reference_has_something_to_correct() -> None:
    """The smallest df is far below that of the stochastic plans alone, about 108."""
    pilot = pd.read_csv(study.PILOT_PATH)
    assert 50.0 < float(pilot["median_min_df"].iloc[0]) < 80.0


def test_one_replication_fills_its_declared_cells() -> None:
    key = engine.payloads((LABEL,), 1, pilot=True, declaration=study.DECLARATION)[0]
    rows, record = engine.fit_replication(key, engine._draw(key))
    assert {row["cell"] for row in rows} == set(study.PROPERTY_CELLS[joint.FAMILY])
    assert record["min_df"] >= joint.T_DF_FLOOR
    assert record["max_relative_widening"] > 0.0


def test_the_pilot_ran_at_its_declared_size() -> None:
    pilot = pd.read_csv(study.PILOT_PATH)
    assert list(pilot["label"]) == [LABEL]
    assert int(pilot["replicates"].iloc[0]) == study.PILOT_REPLICATES
    assert float(pilot["refused_share"].iloc[0]) == 0.0
    assert float(pilot["constant_share"].iloc[0]) == 0.0


def primary_miss(coverage: float, replicates: int) -> float:
    """The chance that a primary row is red when each estimate covers at ``coverage``."""
    margins = study.STUDY.margins
    floor = sizing.coverage_floor_pass_probability(margins, replicates, coverage)
    bias = float(sizing.bias_equivalent_probability(margins, 0.1, replicates))
    return len(study.ESTIMANDS) * (2.0 - floor - bias)


def test_the_whole_study_passes() -> None:
    """The misses of the gated cells and of the primary sum to at most a tenth."""
    pilot = main_study.read_pilot(study.PILOT_PATH)
    assert pilot is not None
    reading = pilot[LABEL]
    band = main_study.family_pass(
        [reading.coverage], [reading.replicates], study.REPLICATES, pooled=False
    )
    primary = primary_miss(0.93, study.PRIMARY_REPLICATES)
    assert primary <= 0.02
    # The pointwise control passes below .95 at the upper end of its interval, near .65 here.
    # The primary's SE-ratio screen, .80 to 1.20, is over 10 standard errors away.
    counts = np.arange(study.REPLICATES)
    upper = beta_quantile(0.995, counts + 1, study.REPLICATES - counts)
    control = float(binom.sf(counts[upper < 0.95].max(), study.REPLICATES, 0.70))
    assert (1.0 - band) + control + primary <= 1.0 - STUDY_PASS
    # Control: at 1,000 replicates the primary alone would miss too often.
    assert primary_miss(0.94, 1_000) > 1.0 - STUDY_PASS


def synthetic(band: float, pointwise: float) -> pd.DataFrame:
    """Rows of every declared cell, whose two gated cells cover at the given shares."""
    key = engine.payloads((LABEL,), 1, pilot=True, declaration=study.DECLARATION)[0]
    base = pd.DataFrame(engine.fit_replication(key, engine._draw(key))[0])
    replicates = 2_000
    index = np.arange(replicates)
    frames = []
    for _, row in base.iterrows():
        share = pointwise if row["cell"] == POINTWISE else band
        frame = pd.DataFrame([row] * replicates)
        frame["replicate"] = index
        frame["requested_replicates"] = replicates
        frame["covered"] = ((index % 1_000) < round(share * 1_000)).astype(int)
        frames.append(frame)
    return engine._ordered(pd.concat(frames, ignore_index=True))


@pytest.mark.parametrize(
    ("band", "pointwise", "red"),
    [(0.95, 0.65, set()), (0.91, 0.65, {BAND}), (0.95, 0.95, {POINTWISE})],
)
def test_each_gated_cell_has_a_red_reading(band: float, pointwise: float, red: set[str]) -> None:
    summary = properties.summarize_properties(synthetic(band, pointwise))
    assert set(summary.loc[~summary["passed"].astype(bool), "cell"]) == red
