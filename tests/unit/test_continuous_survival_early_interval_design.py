"""The declaration of ``continuous-survival-early-interval`` (X6 (a2)): laws, cells and readings.

The readings run on synthetic rows whose statistic is drawn from a t at each row's df, so the t
interval covers 0.95 by construction and the normal one under-covers where the df is small: the
ship rule must ship, every control must behave, and a mutated candidate (its critical values
shuffled within the family, the placebo) must not ship.
"""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from scipy import integrate

from tests.studies import continuous_survival_early_interval as study
from tests.studies import continuous_survival_early_interval_law as laws
from tests.studies import continuous_survival_early_interval_pilot as pilot
from tests.studies import continuous_survival_early_interval_readings as readings
from tests.studies import continuous_survival_functionals_law as functionals_law
from tests.studies import continuous_survival_law as base
from tests.studies.evidence import registry
from tests.studies.evidence.inference import clopper_pearson

BOOT = 400


# ---------------------------------------------------------------------------- the laws


def test_the_base_law_reproduces_the_registered_truths() -> None:
    law = laws.LAWS["base"]
    for code in (1, 2):
        assert law.risk(1, code, 1.12) == pytest.approx(base.risk(1, code, 1.12), rel=1e-12)
        sd = law.efficiency_sd(code, 1.12)
        assert sd == pytest.approx(base.efficiency_sd(code, 1.12), rel=1e-10)
        assert law.restricted(0, code, 2.32) == pytest.approx(
            functionals_law.restricted(0, code, 2.32), rel=1e-10
        )
    assert law.restricted(1, None, 2.32) == pytest.approx(
        functionals_law.restricted(1, None, 2.32), rel=1e-10
    )


def test_the_weibull_risk_is_the_hazard_integral() -> None:
    """A nonzero witness of the shape: :math:`F_j(t) = \\int_0^t h_j(u) S(u)\\,du` by quadrature."""
    law = laws.LAWS["weibull_admin"]
    x1, x2, x3, z, t = 1.0, 0.0, 0.3, 1, 0.36
    h1, h2 = (float(v) for v in law.rates(np.array(x1), np.array(x2), np.array(x3), z))
    k = law.shape

    def density(u: float) -> float:
        return h2 * k * u ** (k - 1.0) * np.exp(-(h1 + h2) * u**k)

    direct, _ = integrate.quad(density, 0.0, t, limit=200)
    closed = h2 / (h1 + h2) * (1.0 - np.exp(-(h1 + h2) * t**k))
    assert direct == pytest.approx(closed, rel=1e-8)
    assert law.risk(1, 2, t) != pytest.approx(replace(law, shape=1.0).risk(1, 2, t), rel=1e-2)


def test_the_administrative_censoring_moves_the_bound_only_after_it_starts() -> None:
    """A nonzero witness of the censoring term: no change before 0.4, a larger bound after."""
    law = laws.LAWS["weibull_admin"]
    t, k = 0.36, law.shape
    sd = law.efficiency_sd(2, t, nodes=200)
    flat = replace(law, admin=None).efficiency_sd(2, t, nodes=200)
    # The administrative censoring starts at 0.4 > t: it cannot move the bound before t.
    assert sd == pytest.approx(flat, rel=1e-12)
    later = law.efficiency_sd(2, 0.77, nodes=200)
    assert later["treated"] > replace(law, admin=None).efficiency_sd(2, 0.77, nodes=200)["treated"]
    assert k < 1.0


def test_the_censoring_survival_reads_both_parts() -> None:
    law = laws.LAWS["weibull_admin"]
    u = np.array([0.2, 1.0, 2.6])
    expected = np.exp(-base.CENSORING_RATE * u) * np.clip((2.5 - u) / 2.1, 0.0, 1.0)
    assert law.censoring_survival(u) == pytest.approx(expected, rel=1e-14)


def test_every_target_has_a_kind_and_a_time() -> None:
    for name in laws.LAWS:
        truths = laws.all_truths(name)
        assert len(truths) == 51
        kinds = pd.Series([laws.kind(key) for key in truths]).value_counts().to_dict()
        assert kinds == {"risk": 12, "difference": 6, "ratio": 6, "rmtl": 18, "rmst": 9}
        assert {laws.time_index(name, key) for key in truths} == {0, 1, 2}
        assert len(laws.first_quartile(name)) == 6
        assert len(study.functionals(name)) == study.FUNCTIONAL_COUNT


@pytest.mark.parametrize(
    ("name", "declared"),
    [
        ("rare_cause1", laws.RARE_TIMES),
        ("mid_rare_cause1", laws.MID_RARE_TIMES),
        ("weibull_admin", laws.WEIBULL_TIMES),
    ],
)
def test_the_target_times_are_the_laws_quartiles(name: str, declared: tuple[float, ...]) -> None:
    assert laws.LAWS[name].event_time_quartiles() == declared


@pytest.mark.parametrize("name", ["weibull_admin", "rare_cause1"])
def test_the_restricted_means_are_the_risk_integrals(name: str) -> None:
    """A witness for the closed form at shape 0.7 (the base law's shape-1 check cannot see a
    wrong power of tau): each restricted mean is the integral of the quadrature risk."""
    law = laws.LAWS[name]
    tau = law.times[1]
    for z in (0, 1):
        integrals = {}
        for cause in (1, 2):
            integrals[cause], _ = integrate.quad(
                lambda t, z=z, cause=cause: law.risk(z, cause, t), 0.0, tau, epsabs=1e-11
            )
            assert law.restricted(z, cause, tau) == pytest.approx(integrals[cause], rel=1e-7)
        rmst = tau - integrals[1] - integrals[2]
        assert law.restricted(z, None, tau) == pytest.approx(rmst, rel=1e-7)


# ---------------------------------------------------------------------------- the cells


def test_the_cells_and_their_roles() -> None:
    assert study.GATED_CELLS == (
        "w1_rare_cause1",
        "w2_weibull_admin",
        "w3_base_4k",
        "w4_rare_half_n",
    )
    assert study.STUDY.reported_scenarios == {"w5_heavier_weights"}
    for cell, (law, _) in study.CELLS.items():
        assert len(study.ESTIMANDS[cell]) == 12
        assert not set(study.ESTIMANDS[cell]) & set(laws.first_quartile(law))
    assert study.CELLS["w1_rare_cause1"][0] == "rare_cause1"
    assert study.CELLS["w4_rare_half_n"][0] == "mid_rare_cause1"
    assert study.STUDY.scenario_n == {"w3_base_4k": 4_000, "w4_rare_half_n": 500}


@pytest.mark.parametrize("cell", list(study.CELLS))
def test_every_arm_and_cause_expects_seven_events_by_the_first_quartile(cell: str) -> None:
    """An arm without an observed cause-1 event by the first quartile refuses its fit; the laws
    are set so that every arm and cause expects at least :data:`MIN_EXPECTED_EVENTS`."""
    name, n = study.CELLS[cell]
    law = laws.LAWS[name]
    expected = law.expected_events(n, law.times[0])
    assert min(expected.values()) >= laws.MIN_EXPECTED_EVENTS, expected


def test_the_seeds_are_distinct() -> None:
    placebo = {readings.placebo_seed(), readings.placebo_seed(by_time=True)}
    assert len({study.SEED, study.RESAMPLING_SEED, *placebo}) == 4


def test_the_coverage_control_rows_are_first_quartile_risks() -> None:
    for cell, name in readings.COVERAGE_CONTROL_ROWS:
        law = study.CELLS[cell][0]
        assert name in laws.first_quartile(law)
        assert laws.kind(name) == "risk"


# --------------------------------------------------------------------- synthetic rows


def _synthetic(fits: int = 1_500, seed: int = 0) -> pd.DataFrame:
    """Long rows of every cell whose statistic is t at its row's df, so the t covers 0.95."""
    rng = np.random.default_rng(seed)
    parts = []
    for cell, (law, _) in study.CELLS.items():
        truths = laws.all_truths(law)
        for position, (name, truth) in enumerate(truths.items()):
            early = laws.time_index(law, name) == 0
            centre = 6.0 if early and position % 3 == 0 else 60.0
            df = np.maximum(centre * rng.gamma(8.0, 1.0 / 8.0, size=fits), 5.0)
            statistic = rng.standard_t(df)
            se = np.full(fits, 0.01)
            parts.append(
                pd.DataFrame(
                    {
                        "scenario": cell,
                        "replicate": np.arange(fits),
                        "estimand": name,
                        "truth": truth,
                        "estimate": truth + 0.01 * rng.normal(size=fits),
                        "initial_estimate": truth + 0.01 * rng.normal(size=fits),
                        "std_error": se,
                        "ic_std_error": se,
                        "curve_df": df,
                        "statistic": statistic,
                    }
                )
            )
    return readings.annotate(pd.concat(parts, ignore_index=True))


@pytest.fixture(scope="module")
def synthetic() -> pd.DataFrame:
    return _synthetic()


def _declared(long: pd.DataFrame) -> dict[str, object]:
    control = pilot.harm_control(long)
    return {
        "comparator_factor": pilot.comparator_factor(long),
        "harm_row": control["row"],
        "harm_factor": control["factor"],
    }


@pytest.mark.parametrize("by_time", [False, True])
def test_the_placebo_permutes_the_t_within_each_cell(
    synthetic: pd.DataFrame, by_time: bool
) -> None:
    q = readings.t_quantile(synthetic["curve_df"].to_numpy())
    placebo = readings.placebo_quantiles(synthetic, by_time=by_time)
    family = readings.benefit_family(synthetic).to_numpy()
    keys = ["scenario", "time_index"] if by_time else ["scenario"]
    for _, group in synthetic.loc[family].groupby(keys):
        index = group.index.to_numpy()
        assert np.sort(placebo[index]) == pytest.approx(np.sort(q[index]), abs=0)
        assert not np.array_equal(placebo[index], q[index])
    assert placebo[~family] == pytest.approx(q[~family], abs=0)


def test_the_comparator_factor_matches_the_t_mean_width(synthetic: pd.DataFrame) -> None:
    long = synthetic
    factor = pilot.comparator_factor(long)
    family = long.loc[readings.benefit_family(long)]
    hand = np.mean(readings.t_quantile(family["curve_df"].to_numpy())) / study.Z
    assert factor == pytest.approx(hand, rel=1e-14)
    assert factor > 1.0


def test_the_harm_control_puts_its_row_at_0995(synthetic: pd.DataFrame) -> None:
    control = pilot.harm_control(synthetic)
    assert control["control_hits"] / control["fits"] >= 0.995
    assert control["control_hits"] / control["fits"] < 0.997
    assert control["factor"] > 1.0
    assert 0.0 <= pilot.harm_control_power(control, 4_000) <= 1.0


def test_the_t_ships_where_it_is_exact_and_every_control_behaves(
    synthetic: pd.DataFrame, monkeypatch: pytest.MonkeyPatch
) -> None:
    declared = _declared(synthetic)
    monkeypatch.setattr(study, "COMPARATOR_FACTOR", declared["comparator_factor"])
    monkeypatch.setattr(study, "HARM_ROW", declared["harm_row"])
    monkeypatch.setattr(study, "HARM_FACTOR", declared["harm_factor"])
    monkeypatch.setattr(study, "FUNCTIONAL_POWER_OK", True)
    variants = readings.variant_readings(synthetic, replicates=BOOT)
    rule = readings.ship_rule(synthetic, variants, replicates=BOOT).set_index("reading")
    # Each clause row carries its statistic and 99% bounds; the verdicts carry none.
    assert rule.loc["benefit_comparator", "statistic"] == "msd"
    assert rule.loc["benefit_comparator", "low"] > 0.0
    assert rule.loc["harm_later", "statistic"] == "excess"
    assert rule.loc["harm_later", "high"] <= readings.HARM_EXCESS
    assert np.isnan(rule.loc["ships", "value"])
    assert rule.loc["benefit_comparator", "passed"]
    assert rule.loc["benefit_shipped", "passed"]
    assert rule.loc["placebo_fails_benefit", "role"] == "reported"
    assert rule.loc["placebo_beaten", "passed"]
    assert rule.loc["placebo_beaten", "role"] == "rule"
    assert rule.loc["coverage_control", "passed"]
    assert rule.loc["harm_row_control", "passed"]
    assert rule.loc["global_110_fires", "role"] == "reported"
    assert set(rule.loc[rule["role"] == "control"].index) == {
        "coverage_control",
        "harm_row_control",
    }
    assert rule.loc["ships", "passed"]
    assert rule.loc["instrument_ok", "passed"], rule


def test_a_shuffled_candidate_does_not_ship(synthetic: pd.DataFrame) -> None:
    """The mutation: the candidate's df shuffled within the family keeps its widths and loses
    its allocation, and ``placebo_beaten`` stops it (on :math:`E` it also beat the constant
    comparator, through the Jensen gain of spread widths)."""
    mutated = synthetic.copy()
    family = readings.benefit_family(mutated).to_numpy()
    rng = np.random.default_rng(9)
    mutated.loc[family, "curve_df"] = rng.permutation(mutated.loc[family, "curve_df"].to_numpy())
    declared = _declared(mutated)
    statistics = {
        "comparator": readings.msd_gap("comparator", "t"),
        "placebo": readings.msd_gap("placebo", "t"),
    }

    def lower(long: pd.DataFrame, chosen: dict[str, object]) -> dict[str, float]:
        family = readings._families(long)["benefit"]
        point = readings.family_point(long, family, statistics, chosen)
        draws = readings.family_draws(
            long, family, statistics, replicates=BOOT, seed=1, declared=chosen
        )
        return {k: point[k] - readings.Z995 * float(np.std(draws[k], ddof=1)) for k in draws}

    assert lower(mutated, declared)["placebo"] <= 0.0
    assert lower(synthetic, _declared(synthetic))["placebo"] > 0.0


def test_the_share_floor_reads_every_first_quartile_row(
    synthetic: pd.DataFrame, monkeypatch: pytest.MonkeyPatch
) -> None:
    declared = _declared(synthetic)
    variants = readings.variant_readings(synthetic, replicates=BOOT, **declared)
    floor = readings.share_floor(variants)
    assert len(floor) == 6 * len(study.GATED_CELLS)
    assert set(floor["share_floor"]) <= {0.25, 0.40}
    calibrated = floor.assign(
        se_ratio_low=0.97, se_ratio_high=1.03, coverage_low=0.93, coverage_high=0.97
    )
    assert readings.calibration_pass(calibrated).all()
    conservative = calibrated.assign(coverage_low=0.981, coverage_high=0.99)
    assert not readings.calibration_pass(conservative).any()


def test_the_debiased_deviation_reads_the_same_target_at_every_count(
    synthetic: pd.DataFrame,
) -> None:
    """:math:`D` is unbiased for the rows' squared deviation at any count, so pseudo-runs of two
    counts centre on the same value, and their spread falls with the count."""
    family = readings._families(synthetic)["benefit"]
    declared = _declared(synthetic)
    statistics = {"d": readings.msd_gap("shipped", "t")}
    means, spreads = [], []
    for size in (500, 4_000):
        draws = readings.family_draws(
            synthetic,
            family,
            statistics,
            replicates=BOOT,
            seed=4,
            sample_size=size,
            declared=declared,
        )
        means.append(float(draws["d"].mean()))
        spreads.append(float(np.std(draws["d"], ddof=1)))
    assert abs(means[0] - means[1]) < 4.0 * spreads[0] / np.sqrt(BOOT)
    assert spreads[1] < spreads[0] / 2.0


def test_the_pilot_sizes_a_correct_t_and_its_run_is_not_void(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """End to end on rows where the t is exact: the ladder finds a count, every control fires
    with probability 0.975 there, and the rule ships with probability 0.90."""
    monkeypatch.setattr(pilot, "PSEUDO_RUNS", BOOT)
    monkeypatch.setattr(pilot, "PILOT_BOOTSTRAP", BOOT)
    long = _synthetic(fits=1_000, seed=3)
    # The synthetic t's gains are ten times the selection fits', and so are their spreads: the
    # declared gains scale with them (a third of the synthetic pilot's point).
    point = pilot.pseudo_runs(long, 1_000)
    monkeypatch.setattr(
        pilot,
        "DECLARED_GAIN",
        {clause: float(point[clause].mean()) / 3.0 for clause in pilot.RULE_CLAUSES},
    )
    count, _, ladder = pilot.primary_count(long)
    assert count, ladder.attrs["binding"]
    row = ladder.set_index("replicates").loc[count]
    assert row["void"] <= 0.05 + 1e-12
    assert row["ships"] >= pilot.POWER
    assert ladder["coverage_control"].min() >= pilot.CONTROL_POWER


def test_the_later_row_harm_clause_fires_on_a_widened_t(
    synthetic: pd.DataFrame, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The mutation: the t's later rows read df 5, so they over-cover against a shipped
    interval at 0.95, and the margin clause must fail."""
    widened = synthetic.copy()
    later = readings._families(widened)["later"].to_numpy()
    widened.loc[later, "statistic"] = np.random.default_rng(5).normal(size=int(later.sum()))
    widened.loc[later, "curve_df"] = 5.0
    for name, value in _declared(widened).items():
        monkeypatch.setattr(study, name.upper(), value)
    clauses = readings.clause_readings(widened, replicates=BOOT).set_index("clause")
    assert not clauses.loc["harm_later", "passed"]
    assert clauses.loc["harm_later", "low"] > readings.HARM_EXCESS


# ------------------------------------------------------------------- a real fit


def test_every_interval_rebuilds_from_its_statistic_with_the_functionals_on(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The statistic reproduces the shipped interval of every target, the ratios and restricted
    means included once they take the t, so a run under either verdict reads what ships."""
    from cleverly.survival import result as survival_result

    monkeypatch.setattr(survival_result, "CURVE_T_FUNCTIONALS", True)
    cell = "w2_weibull_admin"
    frame, truth = study.draw_scenario(cell, study.CELLS[cell][1], 0)
    fitted = study.fit(frame, cell)
    rows, gap = study.result_rows(fitted, truth, cell, 0)
    _, riding_gap = study.riding_readings(fitted, truth, cell)
    assert max(gap, riding_gap) <= study.INTERVAL_GAP
    names = study.functionals(study.CELLS[cell][0])
    assert all(fitted[name].curve_t_reference for name in names)
    assert all(np.isfinite(row["statistic"]) for row in rows)


# ---------------------------------------------------------------- the committed run

CANONICAL = Path(study.__file__).parents[1] / "canonical" / "continuous_survival_early_interval"


def test_the_shipped_flags_are_the_committed_verdicts() -> None:
    from cleverly.survival import result as survival_result

    path = CANONICAL / study.SHIP_FILE
    if not path.exists():
        # Pending only while the record is unregistered: registration commits the readings,
        # so this cannot outlive the run.
        assert study.STUDY.slug not in {record.slug for record in registry.registered()}
        pytest.skip("the primary readings are not committed yet")
    rule = pd.read_csv(path)
    assert readings.verdict(rule, "instrument_ok")
    assert survival_result.CURVE_T_RISKS is readings.verdict(rule, "ships")
    assert survival_result.CURVE_T_FUNCTIONALS is readings.verdict(rule, "functionals")


def test_the_committed_interval_rows_agree_with_the_replicates() -> None:
    """``replicates.parquet`` keeps the shared row schema, so the extra columns a fit writes
    (first-quartile and functional readings, the interval gap) live only in the interval rows.
    Every gated row of the interval rows must carry the replicate rows' own values."""
    rows_path = CANONICAL / "replicates.parquet"
    long_path = CANONICAL / study.INTERVAL_ROWS_FILE
    if not (rows_path.exists() and long_path.exists()):
        pytest.skip("the primary rows are not committed yet")
    keys = ["scenario", "replicate", "estimand"]
    values = ["truth", "estimate", "std_error", "initial_estimate"]
    replicates = pd.read_parquet(rows_path, columns=[*keys, *values])
    committed = pd.read_csv(long_path, usecols=[*keys, *values])
    joined = replicates.merge(committed, on=keys, how="left", suffixes=("", "_long"))
    assert len(joined) == len(replicates)
    for column in values:
        pd.testing.assert_series_equal(
            joined[f"{column}_long"], joined[column], check_names=False, rtol=1e-12
        )


def test_the_committed_readings_follow_from_the_committed_rows() -> None:
    long_path = CANONICAL / study.INTERVAL_ROWS_FILE
    if not long_path.exists():
        assert study.STUDY.slug not in {record.slug for record in registry.registered()}
        pytest.skip("the primary rows are not committed yet")
    long = readings.annotate(
        pd.read_csv(long_path).drop(columns=["kind", "time_index", "gated_cell"])
    )
    variants = readings.variant_readings(long)
    rebuilt = {
        study.VARIANTS_FILE: variants,
        study.SHIP_FILE: readings.ship_rule(long, variants),
        study.FLOOR_FILE: readings.share_floor(variants),
    }
    for name, frame in rebuilt.items():
        # An empty text cell reads back as NaN from the committed CSV.
        committed = pd.read_csv(CANONICAL / name).replace("", np.nan)
        pd.testing.assert_frame_equal(
            frame.reset_index(drop=True)[committed.columns].replace("", np.nan),
            committed,
            check_dtype=False,
            rtol=1e-12,
        )


def test_the_committed_pilot_agrees_with_the_declaration() -> None:
    from tests.canonical.continuous_survival_early_interval import regenerate

    if not pilot.OUTPUT.exists():
        pytest.skip("the pilot is not committed yet")
    assert regenerate.pilot_refusals() == []


def test_a_declared_run_is_refused_until_the_pilot_is_committed() -> None:
    from tests.canonical.continuous_survival_early_interval import regenerate

    if pilot.OUTPUT.exists():
        pytest.skip("the pilot is committed; the declaration test reads it")
    assert regenerate.pilot_refusals() == [
        f"{pilot.OUTPUT.name} is not committed; run the pilot first"
    ]
    assert study.PRIMARY_REPLICATES == study.PENDING_REPLICATES


# ------------------------------------------------------------- post-pilot witnesses


@pytest.mark.parametrize(
    ("t", "shipped", "fires"),
    [(0.995, 0.95, True), (0.995, 0.995, False), (0.97, 0.95, False), (0.95, 0.995, False)],
)
def test_the_sizing_harm_row_reading_is_the_clause(t: float, shipped: float, fires: bool) -> None:
    """The pseudo-run harm-row reading fires exactly where ``readings.harm_rows`` does: the t's
    99% interval above 0.98 while the shipped one's is not."""
    fits = 6_000
    coverages = {
        "t": np.array([[t, 0.95]]),
        "shipped": np.array([[shipped, 0.95]]),
        readings.FITS: np.full((1, 2), float(fits)),
    }
    assert bool(pilot._harm_row_fires(coverages)[0]) is fires
    rows = []
    for variant, value in (("t", t), ("shipped", shipped)):
        interval = clopper_pearson(round(value * fits), fits, confidence_level=readings.LEVEL)
        rows.append(
            {
                "scenario": "w1_rare_cause1",
                "estimand": "row",
                "kind": "risk",
                "gated_cell": True,
                "variant": variant,
                "coverage_low": interval.low,
            }
        )
    assert bool(readings.harm_rows(pd.DataFrame(rows), readings.RISKS)) is fires


def test_the_failure_check_reads_the_allowance_at_its_count() -> None:
    """A clean pilot at the declared count is not refused; the allowance is the bound times the
    count checked (60 of 6,000), not the record's own count."""
    frame = pd.DataFrame(
        {
            "scenario": np.repeat(list(study.GATED_CELLS), 1_000),
            "replicate": np.tile(np.arange(1_000), len(study.GATED_CELLS)),
            "refusal": "",
        }
    )
    assert pilot.failure_refusals(frame, study.PRIMARY_REPLICATES) == []
    lossy = frame.assign(refusal=np.where(frame["replicate"] < 30, "DataError", ""))
    assert len(pilot.failure_refusals(lossy, study.PRIMARY_REPLICATES)) == len(study.GATED_CELLS)
    # At another count than the record's own: 15 losses in 1,000 exceed 20 of 2,000 there.
    other = frame.assign(refusal=np.where(frame["replicate"] < 15, "DataError", ""))
    assert len(pilot.failure_refusals(other, 2_000)) == len(study.GATED_CELLS)
