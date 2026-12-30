"""The declaration of ``five-fold-cvtmle`` (X310).

The study is ``canonical-cvtmle`` and the ``default_fit`` band cell at five folds: same laws, learners,
gates and cells, other seeds and sizes. The sizes give the whole study the declared pass
probability, a fit of another construction stops the run, and each property gate fails on a broken
input.
"""

from __future__ import annotations

import dataclasses
import math
from typing import Any

import numpy as np
import pandas as pd
import pytest
from scipy import stats

from cleverly.utils.quantiles import beta_quantile
from tests.studies import bounded_cv_laws as laws
from tests.studies import (
    canonical_cvtmle,
    cvtmle_properties,
    default_bands,
    repeated_sizing,
)
from tests.studies import five_fold_cvtmle as study
from tests.studies import five_fold_cvtmle_properties as properties
from tests.studies.evidence import property_verdicts as verdicts
from tests.studies.evidence.registry import Margins
from tests.studies.evidence.replication import recording
from tests.studies.evidence.seeds import replicate_seed
from tests.unit.test_study_provenance import _required_from

pytestmark = pytest.mark.xdist_group("five_fold_cvtmle_design")

MARGINS = study.STUDY.margins
SHARED = {(cell.property, cell.cell): cell for cell in properties.shared_cells()}


# ---- the declaration -----------------------------------------------------------------------------


def test_the_declaration_is_the_canonical_study_at_five_folds() -> None:
    ten = canonical_cvtmle.STUDY
    assert (study.N_FOLDS, canonical_cvtmle.N_FOLDS) == (5, 10)
    assert study.STUDY.scenarios == ten.scenarios and study.STUDY.n == ten.n
    assert MARGINS == ten.margins == default_bands.STUDY.margins == Margins()
    assert {"rr", "or"} <= set(study.STUDY.scenarios["binary"])
    families = dict(study.STUDY.property_cells)
    assert families.pop("simultaneous_coverage") == tuple(
        f"default_fit__{kind}" for kind in ("simultaneous_band", "pointwise_joint_control")
    )
    left_out = set(ten.property_cells) - set(families)
    assert left_out == {"fold_policy"}
    assert families == {name: ten.property_cells[name] for name in families}
    changed = {
        key
        for key in study.CONFIGURATION
        if study.CONFIGURATION[key] != canonical_cvtmle.CONFIGURATION.get(key)
    }
    assert changed == {"n_folds", "folds", "simultaneous_intervals", "default_fit"}


def test_the_sizes_are_the_declared_ones() -> None:
    assert study.PRIMARY_REPLICATES == study.STUDY.replicates == 4_000
    assert {name: cell.replicates for name, cell in SHARED.items()} == {
        name: 10_000 if name[0] == "interval_calibration" else 4_000 for name in SHARED
    }
    assert (properties.BAND_REPLICATES, properties.BAND_N) == (6_000, 1_000)


def test_the_shared_cells_differ_from_the_ten_fold_ones_in_seed_and_size_only() -> None:
    ten = cvtmle_properties.cells("stacked")
    assert len(ten) == len(SHARED)
    for old, new in zip(ten, properties.shared_cells(), strict=True):
        for field in dataclasses.fields(old):
            before, after = getattr(old, field.name), getattr(new, field.name)
            if field.name in ("outcome_learner", "treatment_learner"):
                left, right = before(), after()
                assert type(left) is type(right)
                if hasattr(left, "get_params"):
                    assert repr(left) == repr(right)
            elif field.name == "dgp":
                assert after.name == before.name
            elif field.name == "seed":
                assert after != before
            elif field.name == "replicates":
                assert after > before
            else:
                assert after == before, field.name


def test_no_stream_is_shared_except_the_overfitting_pair() -> None:
    roots = [cell.seed for cell in properties.shared_cells()]
    pair = {
        SHARED["crossfit_overfitting", name].seed
        for name in ("stacked_cvtmle", "in_sample_control")
    }
    assert len(pair) == 1 and len(set(roots)) == len(roots) - 1
    assert not set(roots) & {cell.seed for cell in cvtmle_properties.cells("stacked")}
    band = {properties.band_seed(index) for index in range(properties.BAND_REPLICATES)}
    primary = {
        replicate_seed(study.STUDY, scenario, index)
        for scenario in study.STUDY.scenarios
        for index in range(study.PRIMARY_REPLICATES)
    }
    assert len(band) == properties.BAND_REPLICATES
    assert len(primary) == 2 * study.PRIMARY_REPLICATES
    # 32-bit seeds of 6,000 and 8,000 draws meet by chance once in about 90 studies.
    assert not band & primary


def test_the_record_lists_every_module_the_run_imports() -> None:
    required = _required_from(study.STUDY.runner_module, study.STUDY.properties_module)
    assert required == set(study.STUDY.modules)


# ---- the fits ------------------------------------------------------------------------------------


def _moved(left: Any, right: Any) -> set[str]:
    """The settings in which the estimators of two fits differ."""
    before, after = vars(left.estimator), vars(right.estimator)
    assert before.keys() == after.keys()
    return {name for name in before if repr(before[name]) != repr(after[name])}


@pytest.mark.parametrize("scenario", ["binary", "continuous"])
def test_the_primary_fit_has_five_folds_and_moves_with_the_fold_count(scenario: str) -> None:
    frame, truth = study.draw_scenario(scenario, study.PRIMARY_N, 0)
    five = study.fit_cleverly(frame, scenario)
    assert set(five.estimates) == set(study.STUDY.scenarios[scenario]) <= set(truth)
    assert sorted(len(test) for _, test in five.nuisance.folds) == [200] * 5
    ten = canonical_cvtmle.fit_cleverly(frame)
    assert type(five.estimator) is type(ten.estimator)
    assert _moved(five, ten) == {"n_folds"}
    assert five.psi("ate") != ten.psi("ate")
    with pytest.raises(RuntimeError, match="one split of 5 folds"):
        study.require_five_folds(ten)


def test_a_repeated_five_fold_fit_is_refused() -> None:
    frame, _ = study.draw_scenario("binary", 400, 0)
    repeated = canonical_cvtmle.cv_fit(
        frame, binary=True, estimands=("ate",), n_folds=5, repeats=2, cv_evaluation=False
    )
    with pytest.raises(RuntimeError, match="one split of 5 folds"):
        study.require_five_folds(repeated)


def test_the_property_cells_differ_from_the_ten_fold_fits_in_the_folds_only() -> None:
    (batch,) = properties.sampling_batches()
    for cell in batch.cells:
        five, ten = batch.estimator(cell)(), cvtmle_properties.estimator("stacked")(cell)()
        control = cell.cell == "in_sample_control"
        assert isinstance(five, properties.FiveFoldFit) is not control
        after = vars(five if control else five.estimator)
        assert {k for k, v in vars(ten).items() if repr(v) != repr(after[k])} == {"n_folds"}


@pytest.mark.parametrize("changed", [{"n_folds": 10}, {"repeats": 3}, {"cv_evaluation": True}])
def test_a_shared_cell_on_another_construction_stops_the_run(
    changed: dict[str, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    """Through the real loop: the error is not a recordable failure of one draw."""
    cell = dataclasses.replace(SHARED["double_robustness", "both_correct"], replicates=2)
    batch = properties.PropertyBatch("shared", (cell,), properties.estimator)
    assert len(batch.run(n_jobs=1)) == 2
    real = cvtmle_properties.estimator
    monkeypatch.setattr(
        cvtmle_properties, "estimator", lambda variant, **kw: real(variant, **{**kw, **changed})
    )
    with recording("test"), pytest.raises(RuntimeError, match="this study"):
        batch.run(n_jobs=1)


def test_the_band_fit_is_the_default_fit_at_five_folds() -> None:
    frame, truth = properties._draw_band((0, 1, properties.band_seed(0)))
    five, ten = properties.fit_default(frame), default_bands.fit_cleverly(frame)
    assert _moved(five, ten) == {"n_folds"}
    assert properties.BAND_ESTIMANDS == default_bands.ESTIMANDS
    rows = properties._fit_band((0, 1, properties.band_seed(0)), (frame, truth))
    assert [f"{row['property']}/{row['cell']}" for row in rows] == properties._band_cells((0, 1, 0))
    assert rows[0]["std_error"] > properties.CRITICAL == rows[1]["std_error"]


# ---- the probability that the whole study passes -------------------------------------------------

#: What the sizing pilot read at five folds: 1,000 draws of each cell on roots of its own
#: (2026122403, 2026122404). Standardized bias, coverage and SE ratio of each primary row.
PRIMARY = {
    ("binary", "atc"): (0.050, 0.958, 1.031),
    ("binary", "ate"): (0.040, 0.953, 1.020),
    ("binary", "att"): (0.027, 0.952, 1.019),
    ("binary", "ey0"): (-0.004, 0.947, 1.018),
    ("binary", "ey1"): (0.049, 0.946, 0.995),
    ("binary", "ey_obs"): (0.015, 0.942, 0.987),
    ("binary", "or"): (0.052, 0.953, 1.020),
    ("binary", "paf"): (0.022, 0.954, 1.023),
    ("binary", "par"): (0.020, 0.956, 1.021),
    ("binary", "rr"): (0.045, 0.949, 1.022),
    ("continuous", "atc"): (0.046, 0.964, 1.030),
    ("continuous", "ate"): (0.037, 0.964, 1.063),
    ("continuous", "att"): (0.028, 0.963, 1.055),
    ("continuous", "ey0"): (0.028, 0.951, 1.015),
    ("continuous", "ey1"): (0.053, 0.952, 1.035),
    ("continuous", "ey_obs"): (0.047, 0.947, 0.995),
    ("continuous", "par"): (0.041, 0.957, 1.031),
}
#: The same three readings of each shared cell.
CELLS = {
    ("double_robustness", "both_correct"): (0.038, 0.946, 0.983),
    ("double_robustness", "outcome_correct"): (-0.001, 0.948, 0.978),
    ("double_robustness", "treatment_correct"): (0.002, 0.943, 0.985),
    ("double_robustness", "both_wrong"): (-2.233, 0.409, 1.005),
    ("root_n_and_efficiency", "n_500"): (0.013, 0.953, 1.008),
    ("root_n_and_efficiency", "n_2000"): (0.010, 0.952, 0.998),
    ("root_n_and_efficiency", "n_8000"): (0.041, 0.958, 1.024),
    ("interval_calibration", "correctly_specified"): (-0.045, 0.951, 1.013),
    ("type_i_error", "sharp_null"): (-0.044, 0.947, 1.001),
    ("power", "alternative"): (0.056, 0.965, 1.055),
    ("crossfit_overfitting", "stacked_cvtmle"): (-0.308, 0.939, 1.006),
    ("crossfit_overfitting", "in_sample_control"): (-0.761, 0.554, 0.475),
}
BAND, POINTWISE = 0.956, 0.877
PILOT_DRAWS = 1_000


def _inside(low: float, high: float, ratio: float, replicates: int) -> float:
    """P(the 99% interval of an SE ratio lies in the band), for normal estimates."""
    spread = ratio / math.sqrt(2.0 * (replicates - 1))
    half = float(stats.norm.ppf(0.995)) * spread
    return float(
        max(
            stats.norm.cdf((high - half - ratio) / spread)
            - stats.norm.cdf((low + half - ratio) / spread),
            0,
        )
    )


def _misses(*, adverse: bool, scale: float = 1.0) -> dict[tuple[str, ...], float]:
    """The probability that each gated row is red. The sum bounds that of any red row.

    ``adverse`` moves every pilot value by one of its own standard errors toward its gate, all of them
    at once. ``scale`` multiplies every replication count.
    """
    step = 1.0 / math.sqrt(PILOT_DRAWS) if adverse else 0.0

    def moved(bias: float, coverage: float, ratio: float) -> tuple[float, float, float]:
        bias = abs(bias) + step
        coverage -= step * math.sqrt(coverage * (1 - coverage))
        ratio += math.copysign(step * ratio / math.sqrt(2.0), ratio - 1.0)
        return bias, coverage, ratio

    def accurate(values: tuple[float, float, float], size: int) -> float:
        bias, coverage, _ = moved(*values)
        return float(repeated_sizing.bias_equivalent_probability(MARGINS, bias, size)) * (
            repeated_sizing.coverage_floor_pass_probability(MARGINS, size, coverage)
        )

    out: dict[tuple[str, ...], float] = {}
    size = int(scale * study.PRIMARY_REPLICATES)
    for name, values in PRIMARY.items():
        sane = _inside(*MARGINS.se_ratio_sanity, moved(*values)[2], size)
        out[("primary", *name)] = 1 - accurate(values, size) * sane
    for name, values in CELLS.items():
        size = int(scale * SHARED[name].replicates)
        bias, coverage, ratio = moved(*values)
        if name[1] == "both_wrong":
            passing = repeated_sizing.bias_discriminated_probability(
                MARGINS, abs(values[0]) - step, size
            )
        elif name[0] == "double_robustness":
            passing = float(repeated_sizing.bias_equivalent_probability(MARGINS, bias, size))
        elif name[0] == "root_n_and_efficiency":
            passing = accurate(values, size)
        elif name[0] == "interval_calibration":
            passing = float(
                repeated_sizing.calibration_pass(MARGINS, size, np.array([ratio]), coverage)[0]
            )
        elif name[0] == "type_i_error":
            hits = np.arange(size)
            upper = beta_quantile(0.995, hits + 1, size - hits)
            most = hits[upper <= MARGINS.alpha + MARGINS.type_i_margin].max()
            passing = float(stats.binom.cdf(most, size, 1 - coverage))
        elif name[0] == "power":
            passing = verdicts.power_cell_pass_probability(_design_power(), size)
        elif name[1] == "stacked_cvtmle":
            passing = _inside(verdicts.OVERFIT_SE_FLOOR, MARGINS.se_ratio_sanity[1], ratio, size)
            # The paired gain, with the variance of two independent arms, which is larger.
            other = CELLS["crossfit_overfitting", "in_sample_control"][1]
            error = math.sqrt((coverage * (1 - coverage) + other * (1 - other)) / size)
            gain = coverage - other - step - verdicts.OVERFIT_COVERAGE_GAIN
            passing *= float(stats.norm.cdf(gain / error - stats.norm.ppf(0.995)))
        else:
            worse = values[2] * (1 + step / math.sqrt(2.0))
            passing = _inside(0.0, verdicts.OVERFIT_SE_CONTROL_CEILING, worse, size)
        out[name] = 1 - passing
    size = int(scale * SHARED["root_n_and_efficiency", "n_500"].replicates)
    # Three equally spaced log sizes: the slope is a difference of two log spreads.
    error = 1.0 / (2.0 * math.log(4.0) * math.sqrt(size))
    room = verdicts.ROOT_N_SLOPE_MARGIN - 0.0115 - 3 * step * error * math.sqrt(size)
    out["root_n_rate", "empirical_sd"] = float(
        2 * stats.norm.sf(room / error - stats.norm.ppf(0.995))
    )
    size = int(scale * properties.BAND_REPLICATES)
    joint = BAND + step * math.sqrt(BAND * (1 - BAND))
    out["simultaneous_coverage", "band"] = 1 - repeated_sizing.joint_band_pass_probability(
        MARGINS, size, joint
    )
    pointwise = POINTWISE + step * math.sqrt(POINTWISE * (1 - POINTWISE))
    hits = np.arange(size)
    below = hits[beta_quantile(0.995, hits + 1, size - hits) < 1 - MARGINS.alpha].max()
    out["simultaneous_coverage", "control"] = float(stats.binom.sf(below, size, pointwise))
    return out


def _design_power() -> float:
    """The exact-law power of the alternative, from the efficiency bound by simulation."""
    cell = SHARED["power", "alternative"]
    law: Any = cell.dgp
    frame, truth = law.sample(200_000, seed=20261224)
    w = frame[[name for name in frame.columns if name.startswith("W")]].to_numpy()
    g = np.asarray(law.propensity(w))
    one, zero = (np.asarray(law.outcome_mean(w, arm, None)) for arm in (1.0, 0.0))
    noise = 1.0 + laws.NULL_CONCENTRATION
    variance = np.mean(one * (1 - one) / noise / g + zero * (1 - zero) / noise / (1 - g)) + np.var(
        one - zero
    )
    return verdicts.design_power(truth["ate"], math.sqrt(float(variance)), cell.n)


def test_the_power_cell_has_power() -> None:
    assert _design_power() > 0.999


def test_the_whole_study_passes_with_the_declared_probability() -> None:
    """The misses of all gated rows sum to well under 0.10, whatever their dependence."""
    expected, adverse = _misses(adverse=False), _misses(adverse=True)
    # Every declared row but ``reported_se``, whose slope has no visible Monte Carlo error.
    declared = 17 + sum(map(len, study.PROPERTY_CELLS.values()))
    assert len(expected) == declared - 1
    assert sum(expected.values()) < 0.001
    assert sum(adverse.values()) < 0.02, sorted(adverse.items(), key=lambda item: -item[1])[:4]


def test_the_ten_fold_sizes_would_not_reach_it() -> None:
    """Why the counts are not copied: 2,400 calibration draws and 400 null draws leave too much."""
    calibration = repeated_sizing.calibration_pass(MARGINS, 2_400, np.array([1.013]), 0.951)[0]
    hits = np.arange(400)
    most = hits[beta_quantile(0.995, hits + 1, 400 - hits) <= 0.10].max()
    null = stats.binom.cdf(most, 400, 0.05)
    assert calibration * null < 0.90
    for ratio in (0.975, 1.0, 1.03):
        assert repeated_sizing.calibration_pass(MARGINS, 10_000, np.array([ratio]))[0] > 0.99
    # A defect of the size the band refuses is still refused.
    for ratio in (0.93, 1.07):
        assert repeated_sizing.calibration_pass(MARGINS, 10_000, np.array([ratio]))[0] < 0.01


# ---- the gates -----------------------------------------------------------------------------------


def _rows(scale: float = 1.0, joint: float = 0.95, pointwise: float = 0.87) -> pd.DataFrame:
    """Rows of the declared shape: normal estimates whose reported SE is ``scale`` times their SD."""
    rng = np.random.default_rng(7)
    normal: dict[int, np.ndarray] = {}
    frames = []
    for cell in properties.declared_cells():
        size = cell.replicates
        shared = {"property": cell.property, "cell": cell.cell, "role": cell.role, "n": cell.n}
        shared |= {"requested_replicates": size, "failed_replicates": 0}
        if cell.property == "simultaneous_coverage":
            rate = joint if cell.role == "positive" else pointwise
            covered = (np.arange(size) >= round((1 - rate) * size)).astype(int)
            columns = {
                "truth": 0.0,
                "estimate": np.where(covered, 1.0, 3.0) + 0.01 * rng.standard_normal(size),
                "std_error": 2.4,
                "covered": covered,
                "rejected": 1 - covered,
            }
        else:
            draws = normal.setdefault(cell.seed, rng.standard_normal(size))
            truth = 0.0 if cell.property == "type_i_error" else 5.0
            sd = 1.0 / math.sqrt(cell.n)
            shift = 2.0 * sd if cell.cell == "both_wrong" else 0.0
            reported = scale * sd * (0.45 if cell.cell == "in_sample_control" else 1.0)
            estimate = truth + shift + sd * draws
            columns = {
                "truth": truth,
                "estimate": estimate,
                "std_error": reported * (1 + 1e-3 * rng.standard_normal(size)),
                "covered": (np.abs(estimate - truth) <= 1.96 * reported).astype(int),
                "rejected": (np.abs(estimate) > 1.96 * reported).astype(int),
            }
        frames.append(pd.DataFrame({**shared, "replicate": np.arange(size), **columns}))
    return pd.concat(frames, ignore_index=True)


def _red(rows: pd.DataFrame) -> set[str]:
    summary = properties.summarize_properties(rows)
    names = summary["property"] + "/" + summary["cell"]
    declared = {
        f"{family}/{cell}" for family, cells in study.PROPERTY_CELLS.items() for cell in cells
    }
    assert set(names) == declared
    return set(names[~summary["passed"].astype(bool)])


def test_calibrated_rows_pass_every_gate() -> None:
    assert _red(_rows()) == set()


def test_each_gate_reads_its_rows() -> None:
    """An SE 7% too small or 8% too large, and a joint coverage outside its band, are red."""
    calibration = "interval_calibration/correctly_specified"
    band = "simultaneous_coverage/default_fit__simultaneous_band"
    control = "simultaneous_coverage/default_fit__pointwise_joint_control"
    assert _red(_rows(scale=0.93, joint=0.925)) == {calibration, band}
    assert _red(_rows(scale=1.08, joint=0.99, pointwise=0.95)) == {calibration, band, control}


def test_every_property_cell_turns_red_on_its_own_defect() -> None:
    rows = _rows(joint=0.925, pointwise=0.95)
    sd = 1.0 / np.sqrt(rows["n"])
    cell, family = rows["cell"], rows["property"]
    rows.loc[cell == "both_wrong", "estimate"] -= 2.0 * sd
    biased = cell.isin(["both_correct", "outcome_correct", "treatment_correct", "n_500", "n_2000"])
    rows.loc[biased, "estimate"] += 0.3 * sd
    # The largest rung contracts at n to the -1/4 on both scales, and covers nothing.
    top = cell == "n_8000"
    rows.loc[top, "estimate"] = 5.0 + 2.0 * (rows.loc[top, "estimate"] - 5.0)
    rows.loc[top, "std_error"] *= 2.0
    rows.loc[top, "covered"] = 0
    rows.loc[family == "interval_calibration", "std_error"] *= 0.93
    rows.loc[family == "type_i_error", "rejected"] = (rows["replicate"] % 10 == 0).astype(int)
    rows.loc[family == "power", "rejected"] = (rows["replicate"] % 5 != 0).astype(int)
    rows.loc[cell == "stacked_cvtmle", "std_error"] *= 0.85
    rows.loc[cell == "in_sample_control", "std_error"] *= 1.7
    assert len(_red(rows)) == sum(map(len, study.PROPERTY_CELLS.values()))
