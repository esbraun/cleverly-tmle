"""The declared constants of ``learned-rule-ovb-limits``, recomputed without a run.

Every number here is fixed before any registered run (plan ``rows/X11/plan-n2.md`` rev 5,
sections 4.9 and 5). The grid laws are checked against the law modules they reuse; the sizing,
the necessity displacements and the controls' power are computed from declared inputs and, once
it is committed, from the sizing pilot (``tests/studies/learned_rule_ovb_limits_pilot.csv``);
one pilot draw per cell checks the support labels, the bound configuration and the truth
harness. The declared seeds are only computed, except that two finished property draws are
refitted to check their support label.
"""

from __future__ import annotations

import math
import pickle
import sys
from dataclasses import dataclass, replace
from types import SimpleNamespace
from typing import Any

import numpy as np
import pandas as pd
import pytest
from scipy.stats import binom, norm

from cleverly.estimators import TMLE
from cleverly.sensitivity import omitted_variable as ov
from cleverly.utils.quantiles import beta_quantile
from cleverly.validation._failures import recordable
from tests.canonical import learned_rule_run
from tests.studies import _learned_rule_arms_law as arms
from tests.studies import _learned_rule_intermediate_law as intermediate
from tests.studies import _learned_rule_ovb_limits_law as law
from tests.studies import _learned_rule_strata_law as strata
from tests.studies import learned_rule_optimal_value as optimal_value
from tests.studies import learned_rule_ovb_limits as study
from tests.studies import learned_rule_ovb_limits_pilot as pilot
from tests.studies import learned_rule_ovb_limits_properties as properties
from tests.studies.evidence import property_verdicts
from tests.studies.evidence.properties import ratio_intervals
from tests.studies.evidence.replication import invalid_rows
from tests.studies.evidence.seeds import replicate_seed, stream_seed
from tests.unit._moved_mean_support import moved_mean_sides

pytestmark = pytest.mark.xdist_group("learned_rule_ovb_limits_design")

base = law.base

#: The 99% two-sided normal quantile of the bootstrap interval and the Student bias interval.
Z = float(norm.ppf(0.995))

#: The plan's two provisional spread constants of the SE ratio (section 5.3).
SPREADS = (0.726, 0.756)

#: The guide's family target and the plan's plug-in flag.
FAMILY_TARGET = 0.95
PLUG_IN_FLOOR = 0.90

GATED_ROWS = [(s, row) for s in law.GATED for row in law.row_labels(s)]
#: The gated rows the primary phase reads: S5 has none (``study.PRIMARY_CELLS``).
PRIMARY_ROWS = [(s, row) for s in study.PRIMARY_CELLS for row in law.row_labels(s)]
REPORTING_ROWS = [(s, row) for s in law.REPORTING for row in law.row_labels(s)]


# ------------------------------------------------------------------------- the grid laws


@pytest.mark.parametrize(
    "grid",
    [
        law.rm30_grid(),
        *(law.rm30_grid(gap) for gap in law.GAP_LAWS),
        law.strata_grid(),
        *(law.level_grid(z) for z in intermediate.LEVELS),
        law.arms_grid(),
    ],
)
def test_every_grid_is_a_probability_law(grid: law.GridLaw) -> None:
    assert float(grid.mass.sum()) == pytest.approx(1.0, abs=1e-12)
    assert np.allclose(grid.g.sum(axis=1), 1.0, atol=1e-12)
    assert np.all((grid.density > 0.0) & (grid.density <= 1.0))


def test_the_strata_grid_reads_the_true_shares() -> None:
    grid = law.strata_grid()
    shares = [grid.share(code) for code in strata.STRATA]
    assert shares == pytest.approx(list(strata.SHARES), abs=1e-12)


def test_the_limit_truths_and_sds_are_the_law_modules() -> None:
    """At the limit rule every truth and SD equals the reused law module's own quadrature.

    S5 at ``z = 0`` differs by 8e-5 relatively in the SD: its optimal rule's boundary
    ``W1 = -0.1`` is a grid point where the blip is 0, which the law module assigns to the
    treated arm and the argmax here to the untreated one, so the two variances differ at one
    point of mass 1.25e-4.
    """
    sqrt_n = np.sqrt(law.N)
    rm30 = optimal_value.LIMITS["non_exceptional"]
    value = law.parameter("S1", "value")
    assert law.limit_truth("S1", value).value == pytest.approx(rm30["truth"], abs=1e-6)
    assert law.limit_sd("S1", value) * sqrt_n == pytest.approx(rm30["bound"], abs=1e-6)
    moments = strata.limit_moments(law.STRATA_SETTING)
    for label in ("s0", "s1", "s2", "all"):
        item = law.parameter("S4", label)
        code = strata.STRATUM_KEYS[label]
        expected = moments.value if code is None else moments.stratum_values[code]
        assert law.limit_truth("S4", item).value == pytest.approx(expected, abs=1e-12)
        bound = strata.efficiency_bound(law.STRATA_SETTING, label)
        assert law.limit_sd("S4", item) * sqrt_n == pytest.approx(bound, rel=1e-9)
    for z in intermediate.LEVELS:
        item = law.parameter("S5", f"z{int(z)}")
        limit = intermediate.level_limit(z)
        assert law.limit_truth("S5", item).value == pytest.approx(limit["truth"], abs=1e-12)
        assert law.limit_sd("S5", item) * sqrt_n == pytest.approx(limit["bound"], rel=1e-4)
    arm_value, arm_variance = arms.rule_value(arms.optimal_rule())
    item = law.parameter("S8", "value")
    assert law.limit_truth("S8", item).value == pytest.approx(arm_value, abs=1e-12)
    assert law.limit_sd("S8", item) * sqrt_n == pytest.approx(np.sqrt(arm_variance), rel=1e-9)


def test_the_optimal_truth_is_the_true_blip_sign_rules() -> None:
    fixed = law.optimal_truth()
    assert fixed.value == pytest.approx(optimal_value.LIMITS["non_exceptional"]["truth"], abs=1e-6)
    assert fixed.nu2_sup < fixed.majorant
    # Each of S7, S9 and S10 targets theta_s on its upper side; S7 at the exact scale, which is
    # its exact endpoint too, and S9 and S10 at the majorant, above it.
    for scenario, upper in (("S7", np.sqrt(fixed.nu2_sup)), ("S9", np.sqrt(fixed.majorant))):
        truth = law.limit_truth(scenario, law.parameter(scenario, "optimal"))
        assert truth.optimal_value == fixed.value
        assert truth.upper_nu == pytest.approx(upper, rel=1e-15)
    strength = law.strength_of(*law.CALIBRATION_STRENGTH)
    s7 = law.limit_truth("S7", law.parameter("S7", "optimal"))
    assert s7.target("upper", strength) == s7.exact("upper", strength)
    s9 = law.limit_truth("S9", law.parameter("S9", "optimal"))
    assert s9.target("upper", strength) > s9.exact("upper", strength)


# ----------------------------------------------------------------- the scale_ordering check


def _two_rule_split(scenario: str) -> law.SplitRules:
    """A split whose two folds learned different rules: the limit rule and treat-everyone.

    Treat-nobody would not do: against ``Static(0)`` its representer is zero, and Minkowski is
    an equality when one of the two vectors is zero.
    """
    codes = law.limit_codes(scenario)
    return law.SplitRules(np.column_stack([codes, np.ones_like(codes)]), np.array([0.5, 0.5]))


@pytest.mark.parametrize("scenario", ["S1", "S6", "S8"])
def test_the_fold_norm_mean_exceeds_the_exact_norm_when_the_rules_differ(scenario: str) -> None:
    """A nonzero witness of the gap: Minkowski is strict when two fold rules differ."""
    for item in law.PARAMETERS[scenario]:
        truth = law.parameter_truth(scenario, item, [_two_rule_split(scenario)])
        assert truth.nu < truth.nu_bar
        assert truth.gap > 1e-3


def test_scale_ordering_stops_an_inconsistent_truth(monkeypatch: pytest.MonkeyPatch) -> None:
    """Deliberate mutation: the exact norm read at a different regime than the fold norms."""
    split = law.SplitRules(
        np.zeros((law.rm30_grid().mass.size, 2), dtype=int), np.array([0.5, 0.5])
    )
    item = law.parameter("S1", "value")
    law.parameter_truth("S1", item, [split])
    monkeypatch.setattr(
        law, "combined_regime", lambda grid, splits: grid.onehot(np.ones(grid.mass.size, int))
    )
    with pytest.raises(law.TruthInconsistency, match="exceeds nu_bar_n"):
        law.parameter_truth("S1", item, [split])


def test_scale_ordering_stops_a_majorant_below_the_sup(monkeypatch: pytest.MonkeyPatch) -> None:
    fixed = law.optimal_truth()
    swapped = replace(fixed, nu2_sup=fixed.majorant, majorant=fixed.nu2_sup)
    monkeypatch.setattr(law, "optimal_truth", lambda law_name=law.RM30_LAW: swapped)
    with pytest.raises(law.TruthInconsistency, match="exceeds M"):
        law.limit_truth("S9", law.parameter("S9", "optimal"))


# -------------------------------------------------------------- one pilot draw per cell


def _cell(scenario: str) -> str:
    return "S1" if scenario in law.GAP_LAWS else scenario


@pytest.fixture(scope="module")
def pilot_draws() -> dict[str, law.Measured]:
    """Each cell's and each gap law's first pilot draw, fitted and read (about 5 s).

    A gap law is drawn on its own law and fitted as S1 (review m5), from S1's pilot seeds:
    the pilot has no stream of its own for the gap laws, and these draws only check labels.
    """
    return {
        scenario: law.measured(
            scenario,
            law.draw(scenario, law.N, pilot.sample_seed(_cell(scenario), 0)),
            pilot.fold_seed(_cell(scenario), 0),
        )
        for scenario in (*law.SCENARIOS, *law.GAP_LAWS)
    }


def test_each_cells_estimate_reads_the_label_its_role_needs(
    pilot_draws: dict[str, law.Measured],
) -> None:
    """Every cell bounds an experimental estimate: S7 since X331, S1 to S6 and the gap laws since
    X332."""
    for scenario, measured in pilot_draws.items():
        labels = set(law.configurations(measured.readings).values())
        assert labels == {"experimental"}, scenario
        study.check_support(scenario, measured)


@pytest.mark.parametrize(("scenario", "replicate"), [("S5", 1), ("S4", 1010)])
def test_a_draw_whose_rule_treats_few_rows_passes_the_support_check(
    scenario: str, replicate: int
) -> None:
    """A property draw of the study whose learned rule sends under 20 effective rows to one arm
    (X329). The value counts every row that follows the rule, so its reason names no arm; the
    mutation that counts by arm names one, which once stopped the run."""
    keys = [k for k in properties._payloads(study.STUDY, None) if k[0][1] == scenario]
    key = keys[replicate]
    frame = properties._draw(key)
    study.check_support(scenario, law.measured(scenario, frame, key[0][6]))

    module = sys.modules[TMLE.__module__]
    label = module.label_sparse_arms
    below: set[str] = set()

    def observe(
        estimates: Any, names: list[str], count: float, floor: float, *args: Any, **kwargs: Any
    ) -> Any:
        if count < floor:
            below.update(names)
        return label(estimates, names, count, floor, *args, **kwargs)

    # In S4 the constant stratum takes precedence over the sparse-arm message.
    # Observe the count that would trigger the message before status precedence.
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(module, "label_sparse_arms", observe)
        fits = law.fit(scenario, frame, key[0][6])
        assert not below
        results = [fits[0.0], fits[1.0]] if scenario == "S5" else [fits]
        assert all(
            "sit on few effective rows" not in e.support.reason
            for result in results
            for e in result.estimates.values()
        )
        patch.setattr(module, "_own_regime", lambda *args, **kwargs: None)
        mutated = law.fit(scenario, frame, key[0][6])
        assert below
        if scenario == "S4":
            assert below == {strata.parameter("s2")}
            assert mutated[strata.parameter("s2")].inference == "constant_arm_cell_plugin"
        else:
            assert any(
                "sit on few effective rows" in e.support.reason
                for level in (0.0, 1.0)
                for e in mutated[level].estimates.values()
            )


def test_a_one_sided_rule_carries_the_caution() -> None:
    """The value of a one-sided learned rule says that the sample which
    learned it can misstate it (X329). A draw whose rule treats many rows carries no caution, and a
    combination of the two records keeps the label and the caution."""
    from cleverly._support import RULE_ONE_TREATMENT, RULE_SELECTION, combine_support

    keys = [k for k in properties._payloads(study.STUDY, None) if k[0][1] == "S5"]
    name = law.parameter("S5", "z1").name
    # The rules treat 28%, 3% and none of the rows.
    draws = (0, 1, 834)
    results = [law.fit("S5", properties._draw(keys[i]), keys[i][0][6])[1.0] for i in draws]
    usual, one_sided, none = (result[name].support for result in results)
    treated = [np.asarray(r.nuisance.regimes.values)[:, 1, 0].mean() for r in results]
    assert treated[0] > 0.2 and 0.0 < treated[1] < 0.05 and treated[2] == 0.0
    assert RULE_ONE_TREATMENT in none.reason and RULE_SELECTION not in none.reason
    assert "one_treatment_rule" in results[2].summary().note_codes
    assert usual.label == one_sided.label == none.label == "experimental"
    assert RULE_SELECTION not in usual.reason and one_sided.reason.count(RULE_SELECTION) == 1
    assert replace(one_sided, reason=usual.reason) == usual
    codes = [result.summary().note_codes for result in results]
    assert "one_sided_rule" not in codes[0]
    assert codes[1].count("one_sided_rule") == 1 and "one_sided_rule" not in codes[2]
    for pair in ([usual, one_sided], [one_sided, usual]):
        assert combine_support(pair) == one_sided
    both = combine_support([one_sided, none])
    assert both.label == "experimental"
    assert RULE_ONE_TREATMENT in both.reason and RULE_SELECTION in both.reason
    # The bounds and the robustness value read the same estimate, so their summaries say it too.
    for result, code in zip(results, (None, "one_sided_rule", "one_treatment_rule"), strict=True):
        for summary in (
            result.sensitivity.omitted_confounding(name, cf_y=0.03, cf_d=0.03).summary(),
            result.sensitivity.robustness_value(name).summary(),
        ):
            rule_codes = [
                c for c in summary.note_codes if c in ("one_sided_rule", "one_treatment_rule")
            ]
            assert rule_codes == ([code] if code else [])
        # The other reports of the same fit repeat the value, so they carry it as well.
        copies = [result.cv_targeting.summary(), result._repeats[0].estimates[name].summary()]
        for copy in copies:
            rule_codes = [
                c for c in copy.note_codes if c in ("one_sided_rule", "one_treatment_rule")
            ]
            assert rule_codes == ([code] if code else [])


def test_a_rate_sentence_survives_a_combination_with_a_one_sided_rule() -> None:
    """The combination keeps the fuller record, whichever carries the caution."""
    from cleverly._support import (
        RATE_CONDITION_SENTENCE,
        RULE_SELECTION,
        Support,
        combine_support,
        with_rule_condition,
    )

    bare = Support("supported", "Covered.", ("study-a",), row="R1")
    rated = replace(bare, reason=f"Covered. {RATE_CONDITION_SENTENCE}")
    marked = with_rule_condition(bare, RULE_SELECTION)
    for pair in ([rated, marked], [marked, rated]):
        assert combine_support(pair) == with_rule_condition(rated, RULE_SELECTION)


def test_the_support_check_stops_a_cell_whose_label_moved(
    pilot_draws: dict[str, law.Measured],
) -> None:
    measured = pilot_draws["S7"]
    moved = {
        label: replace(reading, support_label="supported")
        for label, reading in measured.readings.items()
    }
    with pytest.raises(law.HarnessMismatch, match="every learned-rule fit reads"):
        study.check_support("S7", replace(measured, readings=moved))


def test_every_pilot_draw_checks_every_row_and_orders_its_scales(
    pilot_draws: dict[str, law.Measured],
) -> None:
    """The harness ran to the end on each draw: every rule check, the reproduction gate and
    ``scale_ordering`` (plan 4.9), with no solver warning."""
    for scenario, measured in pilot_draws.items():
        assert measured.rows_checked == law.N
        assert measured.solver_warnings == 0
        # Every parameter is read; a refused one is withheld and says why.
        labels = {p.label for p in law.PARAMETERS[_cell(scenario)]}
        assert set(measured.readings) == labels
        assert measured.refused == {
            label: reading.refusal
            for label, reading in measured.readings.items()
            if reading.refusal is not None
        }
        for label, reading in measured.readings.items():
            if reading.refusal is not None:
                assert reading.refusal in {
                    "fold_norm",
                    "fold_norm_mechanism",
                    "fold_norm_precision",
                }
                continue
            if scenario != "S10":
                # Every cross-fitted learned-rule bound reads a fold-norm scale, past C6nu.
                assert reading.min_fold_t > 2.0, (scenario, label)
            truth = reading.truth
            assert truth.nu <= truth.nu_bar * (1.0 + law.ORDER_FLOOR) + law.ORDER_FLOOR
            assert truth.sigma > 0.0
            for end in law.ENDS:
                for item in (reading.calibration[end], reading.necessity[end]):
                    side = law.ENDS[end]
                    # The one-sided limit lies beyond its center, on its own side, and is the
                    # own side of the row's interval, which straddles the center (review M1).
                    assert side * (item.limit - item.center) > 0.0
                    low, high = item.interval
                    assert (low if side < 0 else high) == item.limit
                    assert low < item.center < high
                    inflated_low, inflated_high = item.inflated
                    assert inflated_low <= low and high <= inflated_high


def test_the_controls_are_read_on_exactly_their_declared_ends(
    pilot_draws: dict[str, law.Measured],
) -> None:
    declared: dict[str, set[tuple[str, str]]] = {}
    for table in (law.CONTROLS, law.REPORTING_CONTROLS):
        for control, (scenario, labels, ends) in table.items():
            for label in labels:
                for end in ends:
                    declared.setdefault(f"{scenario}/{label}", set()).add((control, end))
    for scenario, measured in pilot_draws.items():
        for label, reading in measured.readings.items():
            assert set(reading.controls) == declared.get(f"{scenario}/{label}", set())


def test_the_reproduction_gate_stops_a_wrong_end_variance(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Deliberate mutation: an end standard error 1% too large no longer reproduces the limit."""
    frame = law.draw("S1", law.N, pilot.sample_seed("S1", 1))
    honest = law.end_variance
    monkeypatch.setattr(law, "end_variance", lambda *a: 1.0201 * honest(*a))
    with pytest.raises(law.HarnessMismatch, match="not the reported"):
        law.measured("S1", frame, pilot.fold_seed("S1", 1))


@pytest.fixture(scope="module")
def s1_fit() -> tuple[Any, law.Parameter, Any]:
    """One S1 fit, its value parameter, and the value's result (about 0.4 s)."""
    frame = law.draw("S1", law.N, pilot.sample_seed("S1", 2))
    fitted = law.fit("S1", frame, pilot.fold_seed("S1", 2))
    item = law.parameter("S1", "value")
    return fitted, item, law.result_of(fitted, "S1", item)


def test_the_gate_rebuilds_the_clamp_and_records_it(s1_fit: tuple[Any, law.Parameter, Any]) -> None:
    """Deliberate mutation (review B1): a limit scale far below the point scale.

    The package clamps a limit that reads a non-point scale at its point end and flags it in
    ``SensitivityBounds.limit_clamped``. With the fold-norm scale stubbed at a hundredth of the
    point scale the clamp binds on both ends, so the gate must accept the point end with the
    flag set, carry the flag and put the point end on the interval's own side, and must refuse
    the unclamped read, a missing flag, and a flag the rebuilt reading does not support.
    """
    _, item, result = s1_fit
    elements = ov.sensitivity_elements(result, item.name)
    bounds = law.bounds_at(result, item.name, law.CALIBRATION_STRENGTH)
    for end in law.ENDS:
        honest = law.end_reading("S1", result, item, elements, bounds, end)
        assert not honest.clamped
    assert elements.limit_scale is not None and elements.max_bias_limit is not None
    low_scale = replace(elements, max_bias_limit=0.01 * float(elements.max_bias))
    psi = float(result[item.name].psi)
    for end, side in law.ENDS.items():
        point_end = psi + side * bounds.confounding_strength * float(elements.max_bias)
        reported = SimpleNamespace(
            confounding_strength=bounds.confounding_strength,
            level=bounds.level,
            ci_lower=point_end,
            ci_upper=point_end,
            limit_clamped=(True, True),
        )
        reading = law.end_reading("S1", result, item, low_scale, reported, end)
        assert reading.clamped
        assert reading.limit == point_end
        assert reading.interval[0 if side < 0 else 1] == point_end
        unclamped = SimpleNamespace(
            **{**vars(reported), "ci_lower": point_end + 1e-3, "ci_upper": point_end - 1e-3}
        )
        with pytest.raises(law.HarnessMismatch, match="point end"):
            law.end_reading("S1", result, item, low_scale, unclamped, end)
        unflagged = SimpleNamespace(**{**vars(reported), "limit_clamped": (False, False)})
        with pytest.raises(law.HarnessMismatch, match="clamp flag"):
            law.end_reading("S1", result, item, low_scale, unflagged, end)
        # A flag where the rebuilt read already lies beyond the point end.
        flagged = SimpleNamespace(**{**vars(bounds_view(bounds)), "limit_clamped": (True, True)})
        with pytest.raises(law.HarnessMismatch, match="clamp flag"):
            law.end_reading("S1", result, item, elements, flagged, end)
    # The clamp never moves a limit inward, and never moves one read on the point scale.
    assert law.clamp(1.0, 2.0, 1.0, True) == 2.0
    assert law.clamp(1.0, 0.5, 1.0, True) == 1.0
    assert law.clamp(1.0, 0.5, 1.0, False) == 0.5
    assert law.clamp(-1.0, -0.5, -1.0, True) == -1.0


@pytest.mark.parametrize("end", ["lower", "upper"])
def test_a_moved_mean_reads_both_sides_and_its_inflated_control(
    s1_fit: tuple[Any, law.Parameter, Any], end: str
) -> None:
    """The package reports an end's outer limit alone, so the gate cannot see the inner side.

    Both distances are the rule written apart, and the control's are 1.5 times them.
    """
    _, item, result = s1_fit
    elements = ov.sensitivity_elements(result, item.name)
    side = law.ENDS[end]
    estimate = result[item.name]
    assert estimate.interval_scale == "range_logit"
    bounds = law.bounds_at(result, item.name, law.CALIBRATION_STRENGTH)
    read = law.end_reading("S1", result, item, elements, bounds, end)
    assert not read.clamped
    scale, bias_curve, _, _ = law._end_scales(elements, side)
    own = np.asarray(estimate.influence_curve)
    moved = side * bounds.confounding_strength * np.asarray(bias_curve)
    errors = tuple(
        math.sqrt(law.end_variance("S1", result, curve)) for curve in (own, moved, own + moved)
    )
    below, above = moved_mean_sides(
        estimate, bounds.confounding_strength * scale, errors, side, bounds.level
    )
    assert abs(below - above) > 1e-4
    distances = (read.center - read.interval[0], read.interval[1] - read.center)
    assert distances == pytest.approx((below, above), rel=1e-9)
    inflated = (read.center - read.inflated[0], read.inflated[1] - read.center)
    assert inflated == pytest.approx((1.5 * below, 1.5 * above), rel=1e-9)


def bounds_view(bounds: Any) -> SimpleNamespace:
    """The attributes of a bound that the gate reads."""
    return SimpleNamespace(
        confounding_strength=bounds.confounding_strength,
        level=bounds.level,
        ci_lower=bounds.ci_lower,
        ci_upper=bounds.ci_upper,
        limit_clamped=bounds.limit_clamped,
    )


class _Refusing:
    """A bound whose limits refuse, otherwise the wrapped one."""

    def __init__(self, bounds: Any, key: str) -> None:
        self._bounds = bounds
        self.limit_refusal = SimpleNamespace(key=key)

    def __getattr__(self, name: str) -> Any:
        return getattr(self._bounds, name)


def test_a_limit_refusal_is_a_recorded_outcome(monkeypatch: pytest.MonkeyPatch) -> None:
    """Deliberate mutation (review B2): the value's limits refuse on a draw.

    The harness reads the refusal key from the bound instead of stopping. The property worker
    writes every cell of the draw as a withheld row with the key, which ``invalid_rows``
    admits and the verdicts skip, and the refusal gate counts. The primary worker, whose rows
    have no withheld form, raises :class:`LimitRefused`, which the shared failure accounting
    records (``recordable``) with the key in its message.
    """
    honest = law.bounds_at
    monkeypatch.setattr(
        law,
        "bounds_at",
        lambda result, name, strength: _Refusing(honest(result, name, strength), "fold_norm"),
    )
    key = properties._payloads(study.STUDY, cap=1)[0]
    assert key[0][:2] == (study.CALIBRATION_FAMILY, "S1")
    frame = properties._draw(key)
    rows = pd.DataFrame(properties._replication(key, frame))
    assert sorted(
        f"{p}/{c}" for p, c in zip(rows["property"], rows["cell"], strict=True)
    ) == sorted(properties.cells_for("S1"))
    assert (rows["withheld"] == 1).all() and (rows["refusal"] == "fold_norm").all()
    assert rows["std_error"].isna().all() and (rows["covered"] == 0).all()
    assert invalid_rows(rows, coverage=False) is None
    assert properties.reported_rows(rows).empty
    measured = law.measured("S1", frame, key[0][6])
    assert measured.refused == {"value": "fold_norm"}
    assert measured.readings["value"].refusal == "fold_norm"
    with pytest.raises(law.LimitRefused, match="value: fold_norm") as caught:
        study._primary(study.STUDY, ("S1", 0, law.N), frame)
    assert recordable(caught.value)
    # A worker process raises it, so it crosses to the driver by pickle.
    loaded = pickle.loads(pickle.dumps(caught.value))
    assert type(loaded) is law.LimitRefused
    assert loaded.refused == {"value": "fold_norm"}
    assert loaded.refusal == caught.value.refusal and str(loaded) == str(caught.value)
    assert vars(loaded) == vars(caught.value)


def _calibration_rows(withheld: int, total: int, cell: str) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "property": study.CALIBRATION_FAMILY,
            "cell": cell,
            "refusal": ["fold_norm_precision"] * withheld + [""] * (total - withheld),
        }
    )


@pytest.mark.parametrize(
    ("cell", "withheld", "passes"),
    [
        ("S5_z0_upper__declared", 400, True),
        ("S5_z0_upper__declared", 440, False),
        ("S1_value_upper__declared", 40, True),
        ("S1_value_upper__declared", 50, False),
    ],
)
def test_the_refusal_gate_reads_each_cells_bound(cell: str, withheld: int, passes: bool) -> None:
    """A positive passes the refusal gate when its rate's 99% upper bound is below its
    cell's bound: 0.12 at S5, 0.015 elsewhere. The gate reads the ``refusal`` text."""
    summary = pd.DataFrame(
        {
            "property": [study.CALIBRATION_FAMILY],
            "cell": [cell],
            "role": ["positive"],
            "passed": [True],
        }
    )
    properties.refusal_verdicts(summary, _calibration_rows(withheld, 4_000, cell))
    assert bool(summary.loc[0, "passed"]) is passes
    assert summary.loc[0, properties.REFUSAL_RATE] == withheld / 4_000


def test_a_refit_rule_that_differs_on_one_row_stops_the_run() -> None:
    stored = np.zeros((10, 2))
    refit = np.zeros(10)
    law._check_stored(refit, stored, 1, "witness")
    refit[3] = 1.0
    with pytest.raises(law.HarnessMismatch, match="1 of 10 rows"):
        law._check_stored(refit, stored, 1, "witness")


# ------------------------------------------------------------------------------ the cells


def test_the_rows_are_the_plans() -> None:
    """26 gated rows, 6 reporting rows, and an exact-endpoint reading of all 32 (plan 5.1)."""
    assert len(GATED_ROWS) == 26
    assert len(REPORTING_ROWS) == 6
    cells = study.PROPERTY_CELLS
    assert len(cells[study.CALIBRATION_FAMILY]) == 2 * 32
    assert len(cells[study.EXACT_FAMILY]) == 32
    assert len(study.NECESSITY_LABELS) == 6 + 4 + 2 + 2 + 1
    assert study.REPORTING_NECESSITY_LABELS == ("S9_optimal_upper_upper_scale",)
    assert set(study.LIMIT_ROWS) == set(law.GATED)
    assert set(study.STUDY.scenarios) == set(study.PRIMARY_CELLS)
    assert set(study.PRIMARY_CELLS) == set(law.GATED) - {"S5"}
    assert set(law.REFUSAL_BOUNDS) == set(law.GATED)
    every = [cell for family in cells.values() for cell in family]
    assert len(every) == len(set(every))


def test_every_draw_writes_exactly_its_cells() -> None:
    written = sorted(
        cell for draw in properties.PROPERTY_DRAWS for cell in properties.cells_for(draw.label)
    )
    declared = sorted(
        f"{family}/{cell}" for family, cells in study.PROPERTY_CELLS.items() for cell in cells
    )
    assert written == declared


def test_the_record_declares_a_varying_truth_and_the_gate() -> None:
    record = study.STUDY
    assert record.truth_varies_by_replicate
    assert record.publication_policy == "gated"
    assert record.failure_bound == {record.implementation: properties.FAILURE_BOUND}
    assert properties.NECESSITY.truth_varies


# ------------------------------------------------------------------------------ the verdicts


def _summary(passed: bool, bias_equivalent: bool) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "property": [study.CALIBRATION_FAMILY, study.CALIBRATION_FAMILY],
            "cell": ["S1_value_lower__declared", "S1_value_lower__inflated_se_control"],
            "role": ["positive", "control"],
            "passed": [passed, True],
            "bias_equivalent": [bias_equivalent, False],
        }
    )


def test_a_biased_calibration_positive_fails() -> None:
    """Plan 5.2: the calibration rule needs the bias equivalence beside the two bands."""
    for passed, equivalent, expected in (
        (True, True, True),
        (True, False, False),
        (False, True, False),
    ):
        summary = _summary(passed, equivalent)
        properties.bias_verdicts(summary)
        assert bool(summary.loc[0, "passed"]) is expected
        # A control keeps its own verdict.
        assert bool(summary.loc[1, "passed"])


def test_the_failure_accounting_reads_the_bias_and_refusal_clauses() -> None:
    rule = properties.PROPERTY_RULES[0]
    assert rule.families == frozenset({study.CALIBRATION_FAMILY})
    names = [clause.name for clause in rule.clauses]
    shared = property_verdicts.calibration_rule(efficiency_band=None)
    assert names == [
        *(clause.name for clause in shared.clauses),
        "bias equivalent",
        "refusal rate below bound",
    ]


# ------------------------------------------------------------------------------ the sizing


def row_pass(ratio: float, replicates: int, spread: float) -> float:
    """The normal model of the SE-ratio rule (plan 5.3).

    The SE ratio's estimate has relative SD ``spread / sqrt(R)``, and its 99% interval half
    that times :data:`Z`, so the interval lies in ``[0.93, 1.07]`` when the estimate does in
    the band shrunk by the half-width.
    """
    s = spread / np.sqrt(replicates)
    low, high = 0.93, 1.07
    return float(max(norm.cdf((high - ratio) / s - Z) - norm.cdf((low - ratio) / s + Z), 0.0))


def family_pass(replicates: int, spreads: list[float]) -> float:
    return float(np.prod([row_pass(1.0, replicates, c) for c in spreads]))


def coverage_pass(replicates: int, coverage: float = 0.95) -> float:
    """The exact probability that the 99% Clopper-Pearson interval lies in [0.92, 0.98]."""
    hits = np.arange(replicates + 1)
    lower = np.where(hits > 0, beta_quantile(0.005, hits, replicates - hits + 1), 0.0)
    upper = np.where(hits < replicates, beta_quantile(0.995, hits + 1, replicates - hits), 1.0)
    inside = (lower >= 0.92) & (upper <= 0.98)
    return float(binom.pmf(hits, replicates, coverage)[inside].sum())


def bias_pass(bias: float, replicates: int, margin: float = 0.25) -> float:
    """The probability that the 99% interval of the mean standardized error is in ``±margin``."""
    root = np.sqrt(replicates)
    return float(norm.cdf((margin - bias) * root - Z) - norm.cdf((-margin - bias) * root + Z))


def test_the_normal_model_reproduces_the_plans_table() -> None:
    """Plan 5.3: the provisional fits reproduce the guide's 0.80 and 0.95, and the table."""
    assert row_pass(1.0, 1_600, 0.726) == pytest.approx(0.80, abs=0.005)
    assert row_pass(1.0, 2_400, 0.756) == pytest.approx(0.95, abs=0.005)
    table = {
        3_200: (0.996, 0.901, 0.9922, 0.817),
        3_600: (0.9987, 0.966, 0.9971, 0.928),
        4_000: (0.9996, 0.989, 0.9990, 0.973),
    }
    for replicates, (row_a, family_a, row_b, family_b) in table.items():
        assert row_pass(1.0, replicates, 0.726) == pytest.approx(row_a, abs=6e-4)
        assert family_pass(replicates, [0.726] * 26) == pytest.approx(family_a, abs=2e-3)
        assert row_pass(1.0, replicates, 0.756) == pytest.approx(row_b, abs=6e-4)
        assert family_pass(replicates, [0.756] * 26) == pytest.approx(family_b, abs=2e-3)


def _smallest(spreads: list[float]) -> int:
    for replicates in range(400, 40_001, 400):
        if family_pass(replicates, spreads) >= FAMILY_TARGET:
            return replicates
    raise AssertionError("no count reaches the target")


def primary_pass(replicates: int, spread: float, bias: float = 0.0) -> float:
    """The primary performance test of one row (``performance._cell``), by the same models.

    Its bias leg is the property rule's; its coverage leg asks the 99% Clopper-Pearson lower
    end to clear 0.90 and its SE-ratio leg the bootstrap interval to lie in [0.80, 1.20].
    """
    margins = study.STUDY.margins
    hits = np.arange(replicates + 1)
    lower = np.where(hits > 0, beta_quantile(0.005, hits, replicates - hits + 1), 0.0)
    coverage = float(binom.pmf(hits, replicates, 0.95)[lower >= margins.coverage_floor].sum())
    s = spread / np.sqrt(replicates)
    low, high = margins.se_ratio_sanity
    ratio = float(norm.cdf((high - 1.0) / s - Z) - norm.cdf((low - 1.0) / s + Z))
    return bias_pass(bias, replicates) * coverage * ratio


def test_the_declared_draws_are_the_smallest_that_reach_the_target() -> None:
    """Plan 5.3: R = 4,000 is the smallest multiple of 400 at which the 26-row gated family
    reaches 0.95 under both fits, and every gated family's product does too, the primary
    phase's 22 performance tests included (review M2; S5 has no primary cell)."""
    declared = properties.PROPERTY_REPLICATES
    assert max(_smallest([c] * 26) for c in SPREADS) == declared
    assert family_pass(declared - 400, [SPREADS[1]] * 26) < FAMILY_TARGET
    worst = family_pass(declared, [SPREADS[1]] * 26)
    coverage = coverage_pass(declared) ** 26
    bias = bias_pass(0.0, declared) ** 26
    primary = primary_pass(study.PRIMARY_REPLICATES, SPREADS[1]) ** len(PRIMARY_ROWS)
    # Per row 1 - 7e-8 by the exact binomial law (the plan's "above 1 - 1e-12" overstates it).
    assert coverage > 1.0 - 1e-5
    assert bias > 1.0 - 1e-9
    assert primary > 1.0 - 1e-6
    product = worst * coverage * bias * primary * _inflated_family() * _necessity_family()
    assert product >= FAMILY_TARGET
    # A true standardized bias of 0.15 SD still passes on all 26 rows with 0.9977, in both
    # phases: the primary phase reads the same bias rule at the same count.
    assert bias_pass(0.15, declared) ** 26 == pytest.approx(0.9977, abs=5e-4)
    assert declared == study.PRIMARY_REPLICATES
    assert primary_pass(study.PRIMARY_REPLICATES, SPREADS[1], 0.15) ** len(PRIMARY_ROWS) > 0.997
    # At the 1,200 draws first declared, that row would pass the primary phase with 0.81.
    assert bias_pass(0.15, 1_200) == pytest.approx(0.81, abs=0.01)


def _inflated_pass(replicates: int, spread: float) -> float:
    s = properties.INFLATED_SE_FACTOR * spread / np.sqrt(replicates)
    return float(norm.cdf((properties.INFLATED_SE_FACTOR - 1.07) / s - Z))


def _inflated_family() -> float:
    return _inflated_pass(properties.PROPERTY_REPLICATES, SPREADS[1]) ** 26


def test_the_inflated_control_leaves_the_band() -> None:
    assert _inflated_pass(properties.PROPERTY_REPLICATES, SPREADS[1]) > 1.0 - 1e-12


def _displacements() -> dict[str, float]:
    return {
        label: law.control_displacement(control, scenario, item, end)
        for control, (scenario, items, ends) in law.CONTROLS.items()
        for item in items
        for end in ends
        for label in [f"{scenario}_{item}_{end}_{control}"]
    }


def _necessity_power(displacement: float, replicates: int, bias: float = 0.0) -> float:
    """The positive equivalent at its standardized ``bias``, the control discriminated, and
    the least displacement above the threshold, its SE at most ``2 / sqrt(R)`` positive SDs.

    The positive arm is the end at the necessity strength, where a relative scale error moves
    the end 2.6 times as far as at the calibration strength (review M3), so the pilot's bias of
    that arm sizes it.
    """
    threshold = properties.NECESSITY_DISPLACEMENT
    root = np.sqrt(replicates)
    discriminated = norm.cdf((displacement - threshold) * root - Z)
    above = norm.cdf((displacement - threshold) / (2.0 / root))
    return float(bias_pass(bias, replicates) * discriminated * above)


def _necessity_family() -> float:
    replicates = properties.PROPERTY_REPLICATES
    return float(np.prod([_necessity_power(d, replicates) for d in _displacements().values()]))


def test_each_necessity_control_is_far_from_its_positive() -> None:
    """Plan 5.2 and 5.3, by the exact law at the limit rule, in each estimate's own SD.

    The verdict reads positive-arm SDs, the SD of the end at the necessity strength, which is
    1.02 to 1.28 times the estimate's on one draw per cell (review n1): the smallest
    displacement in those units is about 2.2, still far above the 0.25 threshold. The pilot
    reads the displacements in positive-arm SDs
    (``test_the_pilots_necessity_displacements_clear_the_threshold``).

    ``difference_known`` sits 2.43 contrast SDs away (2.59 in value SDs, the plan's figure),
    ``upper_scale`` at S7 2.60 value SDs; S9's reporting pair sits 8.48 (the plan gave S9 the
    S7 figure). Every displacement clears the 0.25 threshold with power above 0.9999.
    """
    displacements = _displacements()
    assert set(displacements) == set(study.NECESSITY_LABELS)
    assert min(displacements.values()) > 2.4
    assert displacements["S6_static0_lower_difference_known"] == pytest.approx(2.429, abs=1e-3)
    assert displacements["S7_optimal_upper_upper_scale"] == pytest.approx(2.596, abs=1e-3)
    assert law.control_displacement("upper_scale", "S9", "optimal", "upper") == pytest.approx(
        8.485, abs=1e-3
    )
    value = law.limit_sd("S6", law.parameter("S6", "value"))
    strength = law.strength_of(*law.NECESSITY_STRENGTH)
    known = law.limit_truth("S6", law.parameter("S6", "static0"))
    plain = law.limit_truth("S6", law.parameter("S6", "value"))
    assert strength * known.sigma * (known.nu_bar - plain.nu_bar) / value == pytest.approx(
        2.59, abs=0.01
    )
    for displacement in displacements.values():
        assert _necessity_power(displacement, properties.PROPERTY_REPLICATES) > 0.9999


def test_the_normal_model_matches_the_bootstrap_rule() -> None:
    """The bootstrap interval the verdict reads has the normal model's half-width.

    On a normal error with a constant SE the spread constant is ``1/sqrt(2)``. The shared
    ``ratio_intervals``, at the record's 10,000 resamples and R = 4,000, gives a log half-width
    within 5% of ``Z c / sqrt(R)`` at the sample's own spread constant, so the model's band
    arithmetic is the declared rule's. A Monte Carlo of the rule at a per-row pass near 0.999
    is out of reach of the fast tier; the model, with each row's pilot spread constant, is the
    binding computation.
    """
    rng = np.random.default_rng(20261283)
    replicates = properties.PROPERTY_REPLICATES
    group = pd.DataFrame(
        {"estimate": rng.normal(0.0, 1.0, replicates), "truth": 0.0, "std_error": 1.0}
    )
    interval = ratio_intervals(
        group,
        replicates=study.STUDY.margins.bootstrap_replicates,
        confidence_level=study.STUDY.margins.confidence_level,
        seed=7,
        bound=None,
        truth_varies=True,
    )["se_ratio"]
    half = 0.5 * np.log(interval.high / interval.low)
    spread = pilot.spread_constant(group["std_error"].to_numpy(), group["estimate"].to_numpy())
    assert spread == pytest.approx(1.0 / np.sqrt(2.0), rel=0.05)
    assert half == pytest.approx(Z * spread / np.sqrt(replicates), rel=0.05)


# ------------------------------------------------------------------------------ the pilot


def _pilot() -> pd.DataFrame:
    if not pilot.PILOT_CSV.exists():
        pytest.skip("the sizing pilot has not been run")
    return pd.read_csv(pilot.PILOT_CSV)


def test_the_pilot_reads_every_row_and_pair() -> None:
    table = _pilot()
    calibration = table.loc[table["kind"] == "calibration"]
    assert set(zip(calibration["scenario"], calibration["row"], strict=True)) == {
        *GATED_ROWS,
        *REPORTING_ROWS,
    }
    necessity = table.loc[table["kind"] == "necessity"]
    assert {f"{s}_{r}" for s, r in zip(necessity["scenario"], necessity["row"], strict=True)} == {
        *study.NECESSITY_LABELS,
        *study.REPORTING_NECESSITY_LABELS,
    }
    # A refused draw is read by no statistic of its row but the refusal rate.
    total = calibration["draws"] / (1.0 - calibration["refusal_rate"].astype(float))
    assert (total.round() >= pilot.PILOT_DRAWS).all()
    assert (table["draws"] >= pilot.PILOT_DRAWS * 0.85).all()


def _gated_pilot() -> pd.DataFrame:
    table = _pilot()
    gated = table["scenario"].isin(law.GATED) & (table["kind"] == "calibration")
    return table.loc[gated]


def _row_bias(row: pd.Series) -> float:
    r"""The row's pilot bias; on the optimal value's upper side at least its mean regret.

    The upper target there is :math:`\theta_s + S\sigma_0\nu_{\sup}` while the center
    estimates around :math:`\theta_n`, so the regret :math:`\theta_s - \theta_n` spends part
    of the bias margin (review m3); the pilot's bias already carries it, and the bound keeps it
    from being masked by an opposite error of the pilot.
    """
    bias = abs(float(row["standardized_bias"]))
    if row["row"] == "optimal_upper":
        bias = max(bias, abs(float(row["regret"])))
    return bias


def _reported_draws(row: pd.Series) -> int:
    """The draws a row's bands read: ``R (1 - rate)`` at its pooled upper refusal rate (r2
    n4), and ``R`` on a row that refused nothing in the pilot or the probe."""
    scenario = str(row["scenario"])
    refused, draws = _pilot_refusals(row)
    if not refused and scenario not in law.REFUSAL_PROBE:
        return properties.PROPERTY_REPLICATES
    rate = refusal_rate(scenario, str(row["row"]), refused, draws)
    return int(properties.PROPERTY_REPLICATES * (1.0 - rate))


def _pilot_bias(row: pd.Series) -> float:
    """A pilot bias at its upper 90% bound: the reading plus 1.28 of its SD ``1/sqrt(draws)``
    (r2 review m2)."""
    return abs(float(row["standardized_bias"])) + float(norm.ppf(0.90)) / np.sqrt(
        float(row["draws"])
    )


def test_the_gated_family_reaches_the_target_at_the_pilots_spreads() -> None:
    """Plan 4.9: each gated row at SE ratio 1 and nominal coverage, with the upper 90% bound
    of its own pilot spread constant (review m1) and its pilot bias (review m3), in both
    phases, and the family product at least 0.95 at the declared draws."""
    gated = _gated_pilot()
    assert len(gated) == 26
    product = 1.0
    for _, row in gated.iterrows():
        spread = float(row["spread_constant_upper"])
        bias = _row_bias(row)
        # A row's bands read its reported draws: R (1 - rate) at the pooled upper rate (n4).
        replicates = _reported_draws(row)
        product *= row_pass(1.0, replicates, spread) * coverage_pass(replicates)
        product *= bias_pass(bias, replicates)
        if row["scenario"] in study.PRIMARY_CELLS:
            product *= primary_pass(study.PRIMARY_REPLICATES, spread, bias)
        product *= _inflated_pass(replicates, spread)
        product *= refusal_pass(row)
    assert product * _pilot_necessity_family() >= FAMILY_TARGET


@dataclass(frozen=True)
class SeRatioDiagnosis:
    """A recorded no-defect diagnosis of a flagged pilot row (ladder step 3).

    Parameters
    ----------
    draws : int
        The pilot draws of the reading it diagnosed. A pilot that reads the row at another
        count needs a fresh look, so the record then excuses nothing.
    se_ratio : float
        The diagnosed pilot SE ratio, to four places.
    point_ratio : float
        The SE ratio of the bounded estimate itself on the same pilot draws.
    note : str
        The diagnosis, in the plans repository.
    """

    draws: int
    se_ratio: float
    point_ratio: float
    note: str = "rows/X11/se-ratio-diagnosis.md"


#: The flagged rows whose diagnosis found no defect. On the pilot's own draws each end's SE
#: ratio follows the bounded estimate's (``point_ratio``) to within 0.01, and every scale
#: term's curve and the variance rule are calibrated on fresh seeds (the note's sections 1
#: to 3 and its record).
SE_RATIO_DIAGNOSES: dict[tuple[str, str], SeRatioDiagnosis] = {
    ("S1", "value_upper"): SeRatioDiagnosis(1600, 0.9732, 0.9830),
    ("S6", "natural_lower"): SeRatioDiagnosis(1600, 0.9681, 0.9643),
    ("S6", "natural_upper"): SeRatioDiagnosis(1600, 0.9671, 0.9643),
    ("S6", "value_lower"): SeRatioDiagnosis(1600, 0.9652, 0.9657),
    ("S6", "value_upper"): SeRatioDiagnosis(1600, 0.9682, 0.9657),
    ("S7", "optimal_upper"): SeRatioDiagnosis(1600, 0.9648, 0.9737),
    # Its draws are the 1,515 of 1,600 that report limits; the point ratio reads them too.
    ("S5", "z0_lower"): SeRatioDiagnosis(1515, 0.9697, 0.9708),
}


def pilot_interval(row: pd.Series) -> tuple[float, float]:
    """The pilot SE ratio's 99% normal interval, at :func:`row_pass`'s relative SD."""
    ratio = float(row["se_ratio"])
    half = Z * float(row["spread_constant"]) / np.sqrt(int(row["draws"]))
    return ratio - half, ratio + half


def excused(row: pd.Series, diagnoses: dict[tuple[str, str], SeRatioDiagnosis]) -> bool:
    """Ladder step 3: a flagged row proceeds on a recorded no-defect diagnosis of this
    reading, while its 99% pilot interval contains 1 (no departure is confirmed)."""
    record = diagnoses.get((row["scenario"], row["row"]))
    if record is None or record.draws != int(row["draws"]):
        return False
    if abs(record.se_ratio - float(row["se_ratio"])) > 5e-5:
        return False
    low, high = pilot_interval(row)
    return low <= 1.0 <= high


def flagged_rows(
    gated: pd.DataFrame, diagnoses: dict[tuple[str, str], SeRatioDiagnosis]
) -> list[tuple[str, str, float]]:
    """The gated rows below :data:`PLUG_IN_FLOOR` at their pilot SE ratio, less the excused."""
    return [
        (row["scenario"], row["row"], round(float(row["se_ratio"]), 4))
        for _, row in gated.iterrows()
        if row_pass(
            float(row["se_ratio"]),
            properties.PROPERTY_REPLICATES,
            float(row["spread_constant_upper"]),
        )
        < PLUG_IN_FLOOR
        and not excused(row, diagnoses)
    ]


def test_no_gated_row_is_flagged_at_its_pilot_se_ratio() -> None:
    """Plan 4.9 and ladder step 3: a gated row whose plug-in pass probability at its pilot SE
    ratio is below 0.90 is flagged, and its pilot extends in blocks of 400 before the
    declaration, unless a recorded diagnosis of that reading found no defect and its 99%
    pilot interval contains 1 (:data:`SE_RATIO_DIAGNOSES`)."""
    flagged = flagged_rows(_gated_pilot(), SE_RATIO_DIAGNOSES)
    assert not flagged, f"extend the pilot of {flagged} (plan 5.3, ladder step 3)"


def test_every_recorded_diagnosis_names_a_flagged_reading() -> None:
    """A record excuses only a row the rule flags, at the reading it diagnosed."""
    gated = _gated_pilot().set_index(["scenario", "row"])
    raw = flagged_rows(gated.reset_index(), {})
    assert {(s, r) for s, r, _ in raw} >= set(SE_RATIO_DIAGNOSES)
    for key, record in SE_RATIO_DIAGNOSES.items():
        assert int(gated.loc[key, "draws"]) == record.draws, key
        assert abs(float(gated.loc[key, "se_ratio"]) - record.se_ratio) <= 5e-5, key


def test_a_flagged_row_without_a_diagnosis_or_with_a_confirmed_departure_fails() -> None:
    """Mutation control of the step-3 path: each condition alone keeps a row flagged."""
    row = pd.Series(
        {
            "scenario": "S6",
            "row": "value_lower",
            "draws": 1600,
            "se_ratio": 0.9652,
            "spread_constant": 0.7064,
            "spread_constant_upper": 0.74,
        }
    )
    record = {("S6", "value_lower"): SeRatioDiagnosis(1600, 0.9652, 0.9657)}
    table = pd.DataFrame([row])
    assert flagged_rows(table, record) == []
    # No diagnosis on record.
    assert flagged_rows(table, {}) == [("S6", "value_lower", 0.9652)]
    # A record of another reading: another draw count, or another ratio.
    assert flagged_rows(table, {("S6", "value_lower"): SeRatioDiagnosis(1200, 0.9652, 0.9657)})
    assert flagged_rows(table, {("S6", "value_lower"): SeRatioDiagnosis(1600, 0.9600, 0.9657)})
    # A departure the pilot confirms: the 99% interval excludes 1.
    confirmed = pd.DataFrame([row.copy()])
    confirmed["se_ratio"] = 0.94
    assert pilot_interval(confirmed.iloc[0])[1] < 1.0
    moved = {("S6", "value_lower"): SeRatioDiagnosis(1600, 0.94, 0.94)}
    assert flagged_rows(confirmed, moved) == [("S6", "value_lower", 0.94)]
    above = pd.DataFrame([row.copy()])
    above["se_ratio"], above["spread_constant"] = 1.06, 0.30
    assert pilot_interval(above.iloc[0])[0] > 1.0
    assert not excused(above.iloc[0], {("S6", "value_lower"): SeRatioDiagnosis(1600, 1.06, 1.06)})


def test_no_gated_row_reads_a_bias_the_rule_cannot_pass() -> None:
    gated = _gated_pilot()
    for _, row in gated.iterrows():
        bias = _row_bias(row)
        draws = int(row["draws"])
        # The pilot's reading is the bias plus noise of SD 1/sqrt(draws).
        assert bias < 0.25 - Z / np.sqrt(draws), (row["scenario"], row["row"], bias)


def _gated_pairs() -> pd.DataFrame:
    table = _pilot()
    return table.loc[(table["kind"] == "necessity") & table["scenario"].isin(law.GATED)]


def _pilot_necessity_family() -> float:
    replicates = properties.PROPERTY_REPLICATES
    return float(
        np.prod(
            [
                _necessity_power(float(row["displacement"]), replicates, _pilot_bias(row))
                for _, row in _gated_pairs().iterrows()
            ]
        )
    )


def test_the_pilots_necessity_displacements_clear_the_threshold() -> None:
    for _, row in _gated_pairs().iterrows():
        displacement = float(row["displacement"])
        assert _necessity_power(displacement, properties.PROPERTY_REPLICATES) > 0.999, (
            row["scenario"],
            row["row"],
            displacement,
        )


def test_each_necessity_positive_is_equivalent_with_power_at_its_pilot_bias() -> None:
    """Review M3: the positive arm at the necessity strength, at the upper 90% bound of its
    own pilot bias (r2 m2), passes the equivalence with power at least 0.99 at the declared
    draws."""
    for _, row in _gated_pairs().iterrows():
        bias = _pilot_bias(row)
        power = bias_pass(bias, properties.PROPERTY_REPLICATES)
        assert power >= 0.99, (row["scenario"], row["row"], bias, power)


def refusal_rate(scenario: str, row: str, refused: int, draws: int) -> float:
    """The upper 90% Clopper-Pearson bound of a row's refusal rate, the design probe pooled.

    At S5 the pilot's count is pooled with the probe's at the row's level
    (:data:`~tests.studies._learned_rule_ovb_limits_law.REFUSAL_PROBE`), which holds the
    rate's bound near the measured 5 to 6% whatever the pilot's own draws read.
    """
    probe = law.REFUSAL_PROBE.get(scenario, {}).get(row.split("_", 1)[0], (0, 0))
    refused, draws = refused + probe[0], draws + probe[1]
    return float(beta_quantile(0.90, refused + 1, draws - refused)) if refused < draws else 1.0


def refusal_gate_pass(scenario: str, rate: float) -> float:
    """The probability that the refusal gate passes at the declared draws and a true ``rate``:
    the gate asks the 99% upper bound of the count over all draws to lie below the bound."""
    replicates = properties.PROPERTY_REPLICATES
    hits = np.arange(replicates + 1)
    upper = np.where(hits < replicates, beta_quantile(0.995, hits + 1, replicates - hits), 1.0)
    bound = law.REFUSAL_BOUNDS[scenario]
    return float(binom.pmf(hits, replicates, rate)[upper < bound].sum())


def _pilot_refusals(row: pd.Series) -> tuple[int, int]:
    total = round(float(row["draws"]) / (1.0 - float(row["refusal_rate"])))
    return round(float(row["refusal_rate"]) * total), total


def refusal_pass(row: pd.Series) -> float:
    """The probability that the row's refusal gate passes, at the upper 90% bound of its rate."""
    scenario = str(row["scenario"])
    return refusal_gate_pass(
        scenario, refusal_rate(scenario, str(row["row"]), *_pilot_refusals(row))
    )


def test_the_refusal_check_passes_at_no_refusal_by_construction() -> None:
    """r2 review B1: a gated row off S5 whose pilot refused none passes its gate with
    probability above 0.999, so the check cannot fail on a pilot with no refusal."""
    for scenario in law.GATED:
        if scenario == "S5":
            continue
        rate = refusal_rate(scenario, "value_upper", 0, pilot.PILOT_DRAWS)
        assert refusal_gate_pass(scenario, rate) > 0.999, scenario


@pytest.mark.parametrize("refused", [0, 20, 24, 30])
def test_the_s5_refusal_check_is_robust_at_its_measured_rate(refused: int) -> None:
    """r2 review B1: at S5's measured 5 to 6% (and up to 7.5% on the pilot's 400 draws), the
    pooled bound passes the gate with probability above 0.999 at both levels."""
    for level in ("z0", "z1"):
        rate = refusal_rate("S5", f"{level}_upper", refused, pilot.PILOT_DRAWS)
        assert rate < 0.08
        assert refusal_gate_pass("S5", rate) > 0.999, (level, refused, rate)


def test_an_extended_pilot_clears_two_refusals() -> None:
    """r3 review m2: one refusal of 400 off S5 fails the check, and 2 of the extended 1,600
    pass it, so the declared extension resolves a stray refusal without a new bound."""
    one = refusal_rate("S6", "natural_lower", 1, pilot.PILOT_DRAWS)
    assert refusal_gate_pass("S6", one) < 0.99
    extended = refusal_rate("S6", "natural_lower", 2, 4 * pilot.PILOT_DRAWS)
    assert refusal_gate_pass("S6", extended) > 0.999


def test_no_gated_row_refuses_its_limits_beyond_its_bound() -> None:
    """Review B2: each gated row's refusal gate passes with probability at least 0.99 at the
    upper 90% refusal rate, the probe pooled at S5: about 5% there against its bound 0.12, and
    none elsewhere against 0.015.

    Declared response (r3 review m2): a cell off S5 whose row fails here with at most 2
    refusals in the pilot is extended by ``--scenarios <cell> --start 400 --replicates 1200``,
    to 1,600 draws; the summary pools them through its ``draws``, and 2 of 1,600 pass
    (:func:`test_an_extended_pilot_clears_two_refusals`). The bounds are not changed. A row that
    fails with more refusals, or after its extension, is a design finding for the X11 thread.
    """
    low = [
        (row["scenario"], row["row"], float(row["refusal_rate"]), refusal_pass(row))
        for _, row in _gated_pilot().iterrows()
        if refusal_pass(row) < 0.99
    ]
    assert not low, low


# ------------------------------------------------------------------------------ the seeds


@pytest.fixture(scope="module")
def declared() -> set[int]:
    """Every declared sample seed of the X11 run form (about 10 s to compute)."""
    return learned_rule_run.declared_sample_seeds()


def _own() -> set[int]:
    return base.declared_sample_seeds(
        study.STUDY,
        study.PRIMARY_REPLICATES,
        properties.PROPERTY_DRAWS,
        properties.suffixes(study.STUDY),
    )


def test_rule_l3_keeps_every_label() -> None:
    assert set(properties.suffixes(study.STUDY).values()) == {()}


def test_the_sample_seeds_are_distinct() -> None:
    total = len(study.STUDY.scenarios) * study.PRIMARY_REPLICATES + sum(
        draw.replicates for draw in properties.PROPERTY_DRAWS
    )
    assert total == 24_000 + 42_000
    assert len(_own()) == total


def test_no_sample_seed_is_another_x11_studys(
    monkeypatch: pytest.MonkeyPatch, declared: set[int]
) -> None:
    own = _own()
    everyone = declared
    assert own <= everyone
    original = base.declared_sample_seeds

    def without_this_study(record: Any, *args: Any) -> set[int]:
        return set() if record.slug == study.STUDY.slug else original(record, *args)

    monkeypatch.setattr(base, "declared_sample_seeds", without_this_study)
    others = learned_rule_run.declared_sample_seeds()
    assert not own & others
    assert everyone == own | others


def test_the_smoke_record_draws_no_declared_seed(declared: set[int]) -> None:
    smoke = base.smoke_record(study.STUDY)
    seeds = {replicate_seed(smoke, s, r) for s in smoke.scenarios for r in range(64)}
    seeds |= {
        stream_seed(smoke, "property_sample", draw.family, draw.label, r)
        for draw in properties.PROPERTY_DRAWS
        for r in range(8)
    }
    assert not seeds & declared
    # The deliberate mutation: the declared record run as a smoke would draw a declared seed.
    assert replicate_seed(study.STUDY, "S1", 0) in declared


def test_no_pilot_seed_is_a_declared_or_fold_seed(declared: set[int]) -> None:
    """The pilot's first four blocks per cell, its 400 draws and the 1,200 of a declared
    extension, miss every declared sample seed and the run's own fold seeds, so the pilot never
    reads a run's draw."""
    blocks = 4 * pilot.PILOT_DRAWS
    drawn = {pilot.sample_seed(s, r) for s in law.SCENARIOS for r in range(blocks)}
    assert len(drawn) == len(law.SCENARIOS) * blocks
    assert not drawn & declared
    folds = {
        stream_seed(study.STUDY, "fold_partition", draw.family, draw.label, r)
        for draw in properties.PROPERTY_DRAWS
        for r in range(draw.replicates)
    }
    assert not drawn & folds
    assert pilot.sample_seed("S1", 0) != pilot.fold_seed("S1", 0)


def _other_pilot_and_smoke_seeds() -> set[int]:
    """The committed pilots' sample seeds and every other X11 study's smoke seeds (review n2).

    The pilots are those the other X11 design tests enumerate; each smoke record reads its
    first 64 primary replicates per scenario.
    """
    from tests.studies import learned_rule_cvtmle_boundary as boundary
    from tests.unit import test_learned_regimen_ltmle_design as regimen
    from tests.unit import test_learned_rule_contrast_comparators_design as comparators
    from tests.unit import test_learned_rule_ep_design as ep
    from tests.unit import test_learned_rule_intermediate_design as levels
    from tests.unit import test_learned_rule_optimal_compositions_design as compositions
    from tests.unit import test_learned_rule_optimal_value_design as optimal_design

    seeds: set[int] = set()
    for module in (regimen, optimal_design, levels):
        for label, cells in module.PILOT_LABELS.items():
            seeds |= {
                int(np.random.SeedSequence([label, k, i]).generate_state(2)[0])
                for k, draws in cells
                for i in range(draws)
            }
    composition_pilot = compositions.pilot
    seeds |= {
        composition_pilot.sample_seed(setting, r)
        for setting in compositions.law.SETTINGS
        for r in range(composition_pilot.PILOT_DRAWS)
    }
    seeds |= {comparators.pilot.sample_seed(r) for r in range(comparators.pilot.PILOT_DRAWS)}
    seeds |= ep._pilot_seeds()
    others = [m for m, _ in optimal_design._x11_modules() if m.STUDY.slug != study.STUDY.slug]
    for module in (*others, boundary, optimal_value):
        smoke = base.smoke_record(module.STUDY)
        seeds |= {replicate_seed(smoke, s, r) for s in smoke.scenarios for r in range(64)}
    return seeds


def test_no_seed_is_a_committed_pilots_or_another_studys_smoke_seed() -> None:
    """Review n2: the claim of the ``SEED`` comment. Every sample seed of this study, its
    primary and property draws, its pilot's first three blocks and its smoke record's, misses
    the other X11 pilots' seeds and the other X11 studies' smoke seeds."""
    smoke = base.smoke_record(study.STUDY)
    mine = _own()
    mine |= {pilot.sample_seed(s, r) for s in law.SCENARIOS for r in range(3 * pilot.PILOT_DRAWS)}
    mine |= {replicate_seed(smoke, s, r) for s in smoke.scenarios for r in range(64)}
    mine |= {
        stream_seed(smoke, "property_sample", draw.family, draw.label, r)
        for draw in properties.PROPERTY_DRAWS
        for r in range(8)
    }
    others = _other_pilot_and_smoke_seeds()
    assert len(others) > 75_000
    assert not mine & others


#: The cells of the synthetic run: one gated calibration pair at S1 and at S5, and every
#: declared necessity pair, S5's ``level_mask`` pairs among them.
_SYNTHETIC = (
    (study.CALIBRATION_FAMILY, "S1_value_upper__declared", "positive", 0.0),
    (study.CALIBRATION_FAMILY, f"S1_value_upper__{study.INFLATED}", "control", 0.0),
    (study.CALIBRATION_FAMILY, "S5_z0_upper__declared", "positive", 0.0),
    (study.CALIBRATION_FAMILY, f"S5_z0_upper__{study.INFLATED}", "control", 0.0),
    *(
        (study.NECESSITY_FAMILY, f"{label}__{arm}", role, shift)
        for label in study.NECESSITY_LABELS
        for arm, role, shift in (
            (study.POSITIVE, "positive", 0.0),
            (study.CONTROL, "control", 3.0),
        )
    ),
)


def _synthetic_rows(
    replicates: int, refused: int, necessity_replicates: int | None = None
) -> pd.DataFrame:
    """Calibrated rows of :data:`_SYNTHETIC`, with S5's first ``refused`` draws withheld as
    ``_mark`` withholds them; the necessity pairs draw ``necessity_replicates``, by default
    ``replicates``, and withhold the same share of theirs."""
    from tests.studies.evidence.properties import control_row

    rng = np.random.default_rng(20261128)
    # Normal scores, each of the withheld and the reported draws standardized on its own, so
    # every calibrated cell reads an SE ratio of 1, no bias and coverage near 0.95 at any size.
    pieces = []
    for size in (refused, replicates - refused):
        scores = norm.ppf((np.arange(size) + 0.5) / size) if size else np.zeros(0)
        if size > 1:
            scores = (scores - scores.mean()) / scores.std(ddof=1)
        pieces.append(rng.permutation(scores))
    errors = np.concatenate(pieces)
    rows = []
    for family, cell, role, shift in _SYNTHETIC:
        inflated = cell.endswith(study.INFLATED)
        size = replicates
        if family == study.NECESSITY_FAMILY and necessity_replicates is not None:
            size = necessity_replicates
        for replicate in range(size):
            truth = 0.01 * replicate
            error = errors[replicate] if shift == 0.0 else rng.normal(0.0, 1.0)
            row = control_row(
                property_name=family,
                cell=cell,
                role=role,
                replicate=replicate,
                n=law.N,
                requested=size,
                truth=truth,
                estimate=truth + shift + error,
                standard_error=properties.INFLATED_SE_FACTOR if inflated else 1.0,
                critical=base.CRITICAL,
            )
            row.update(
                rule_rows_checked=law.N,
                solver_warnings=0,
                fold_norm_gap=0.0,
                one_sided_limit=truth + error + 1.96,
                clamped=0,
                limit_covers=int(error + 1.96 >= 0.0),
                min_fold_t=2.5 + 3.0 * (replicate % 3),
                refusal="",
            )
            reading = SimpleNamespace(
                constant_level=False,
                min_fold_t=row["min_fold_t"],
                refusal="fold_norm_precision"
                if cell.startswith("S5") and replicate < refused * size // replicates
                else None,
            )
            properties._mark(row, reading)  # type: ignore[arg-type]
            rows.append(row)
    return pd.DataFrame(rows).loc[:, [*properties.REPLICATE_COLUMNS, *properties.ROW_COLUMNS]]


def _record(cells: list[str], replicate: int) -> pd.DataFrame:
    """One recorded ``DataError`` that cost ``replicate`` of each of ``cells``."""
    from tests.studies.evidence.failures import FAILURE_COLUMNS

    record = pd.DataFrame([dict.fromkeys(FAILURE_COLUMNS, "")])
    values = {
        "implementation": study.STUDY.implementation,
        "group_id": "g0",
        "scenarios": ";".join(cells),
        "replicates": str(replicate),
        "attempt": "1",
        "class": "DataError",
        "stage": "fit",
        "call": "synthetic",
        "message": "synthetic",
        "seed": "1",
    }
    for column, value in values.items():
        record.loc[0, column] = value
    return record


def _run(rows: pd.DataFrame, records: pd.DataFrame | None) -> tuple[pd.DataFrame, ...]:
    """The driver's order: stamp, drop the lost replicates, reconcile, summarize, account."""
    from tests.studies.evidence import property_failures as pf

    stamped = pf.stamp(rows, records)
    if records is not None:
        lost = pf.expand(records)
        drop = stamped.set_index(["property", "cell", "replicate"]).index.isin(
            pd.MultiIndex.from_frame(lost[["property", "cell", "replicate"]])
        )
        stamped = stamped.loc[~drop].reset_index(drop=True)
        pf.reconcile(stamped, records)
    summary = properties.summarize_properties(stamped)
    accounting = pf.property_accounting(
        stamped, records, summary, record=study.STUDY, module=properties
    )
    corrected = pf.correct_properties(summary, accounting, module=properties)
    return stamped, summary, accounting, corrected


def _cells(prefix: str) -> list[str]:
    return [f"{family}/{cell}" for family, cell, _, _ in _SYNTHETIC if cell.startswith(prefix)]


def test_a_withheld_row_lowers_its_cells_requested_draws() -> None:
    """r2 review B2: a cell's withheld rows leave it and lower ``requested_replicates``;
    ``failed_replicates`` keeps the recorded failures, and the cell stays accounted."""
    from tests.studies.evidence.properties import require_accounted

    rows = _synthetic_rows(20, 3)
    reported = properties.SUMMARY_ROWS(rows)
    assert properties.SUMMARY_ROWS is properties.reported_rows
    s5 = reported.loc[reported["cell"].str.startswith("S5")]
    assert (s5["requested_replicates"] == 17).all() and (s5["failed_replicates"] == 0).all()
    assert sorted(set(s5["replicate"])) == list(range(17))
    require_accounted(reported)
    # Keyed on the text: a perturbed ``withheld`` column moves nothing.
    perturbed = rows.assign(withheld=rows["withheld"] * 4 + 4)
    assert properties.withheld(perturbed).sum() == properties.withheld(rows).sum()


@pytest.mark.parametrize("s5_lost", [False, True])
def test_one_recorded_failure_beside_s5s_refusals_is_accounted_as_itself(s5_lost: bool) -> None:
    """r2 review B2, end to end: S5 withholds 12 of 200 draws and one ``DataError`` costs
    replicate 150 of S1 (and of S5 too, when ``s5_lost``). S5's bound leg reads only the
    recorded loss, never its refusals, and no ``rule_bound_necessity`` row turns red."""
    rows = _synthetic_rows(200, 12)
    _, base_summary, base_accounting, _ = _run(rows, None)
    assert base_accounting.empty
    cells = _cells("S1") + (_cells("S5") if s5_lost else [])
    _, summary, accounting, corrected = _run(rows, _record(cells, 150))
    s5 = accounting.loc[accounting["cell"].str.startswith("S5")]
    if s5_lost:
        bound = s5.loc[s5["leg"] == "failure bound"]
        assert not bound.empty
        assert (bound["failed"] == 1).all()
        assert (bound["reason"] != "bound exceeded").all()
        # The refusal clause reads the lost draw both ways; refused is its worst case.
        refusal = s5.loc[s5["leg"] == "refusal rate below bound"].iloc[0]
        assert refusal["worst_case"] < refusal["complete_case"]
    else:
        assert s5.empty
    assert (
        summary["failed_replicates"].loc[summary["cell"].str.startswith("S5")] == int(s5_lost)
    ).all()
    necessity = corrected["property"] == study.NECESSITY_FAMILY
    before = base_summary.set_index("cell").loc[corrected.loc[necessity, "cell"], "property_passed"]
    assert before.astype(bool).all()
    assert corrected.loc[necessity, "property_passed"].astype(bool).all()


@pytest.mark.parametrize("refused", [12, 60])
def test_the_declared_refusal_clause_agrees_with_the_summary(refused: int) -> None:
    """r2 review M2: the calibration rule's refusal clause gives the summary's verdict, under
    a rate inside S5's bound (12 of 200) and above it (60 of 200)."""
    from tests.studies.evidence import property_failures as pf

    rows = _synthetic_rows(200, refused)
    summary = properties.summarize_properties(rows)
    ctx = pf.module_context(study.STUDY, rows, summary, {}, properties)
    wrong = pf.differential(summary, ctx, module=properties)
    assert wrong.empty, wrong.to_string()
    s5 = summary.loc[summary["cell"] == "S5_z0_upper__declared"].iloc[0]
    assert float(s5[properties.REFUSAL_DRAWS]) == 200
    clause = properties.refusal_clause()
    assert clause.read(ctx, s5).passed is (refused == 12)
    if refused == 60:
        assert not bool(s5["passed"])


#: The draws of the refusal clause's witness frames, and the refusals of its failing frame:
#: a quarter of the draws, far over S5's bound, with every band of the remaining
#: draws still passing.
REFUSAL_WITNESS_DRAWS = 1_200
REFUSAL_WITNESS_REFUSED = 300


def refusal_witness_rows() -> list[pd.DataFrame]:
    """The rows that bind the refusal clause (r3 review M1): S5 refusing none, then a quarter.

    ``clause-binding-reasons.csv`` names this function in the clause's ``unperturbed input``
    reason when the study registers: no kind of the differential changes the ``refusal`` text
    or a cell's row count, so only rows built for it can make the clause decide.
    """
    return [
        _synthetic_rows(REFUSAL_WITNESS_DRAWS, refused, necessity_replicates=200)
        for refused in (0, REFUSAL_WITNESS_REFUSED)
    ]


def test_the_refusal_clause_is_bound_by_its_witness_rows() -> None:
    """r3 review M1: on the witness frames the clause passes, then alone decides a failure,
    and the rule agrees with the study on both, as the ``unperturbed input`` reason checks."""
    from tests.studies.evidence import property_failures as pf

    frames = refusal_witness_rows()
    family, name = study.CALIBRATION_FAMILY, properties.refusal_clause().name
    with pf.reduced(study.STUDY) as cheap:
        assert pf.decides_both_ways(properties, cheap, frames, family, name) == []
        # Mutation control: the passing frame alone binds nothing.
        alone = pf.decides_both_ways(properties, cheap, frames[:1], family, name)
    assert any("not both" in problem for problem in alone), alone
    assert any("decides no verdict" in problem for problem in alone), alone


def test_no_perturbation_moves_the_refusal_clause() -> None:
    """r3 review M1, r4 m2: the shared and binding kinds, and the scale, shift and floor of
    every numeric extra column of S5's positive, leave the clause's reading where it was (the
    first condition of the ``unperturbed input`` reason, here on synthetic rows)."""
    from tests.studies.evidence import property_failures as pf

    rows = _synthetic_rows(200, 12, necessity_replicates=40)
    family, name = study.CALIBRATION_FAMILY, properties.refusal_clause().name
    extra = [
        kind
        for kind in pf.extra_perturbations(rows)
        if kind.split("|")[3] == "S5_z0_upper__declared"
    ]

    def reading(kind: str) -> set[tuple[str, str, str, str, bool]]:
        with pf.reduced(study.STUDY) as cheap:
            moved = pf.perturbed(rows, kind, alpha=cheap.margins.alpha)
            summary = properties.summarize_properties(moved)
            ctx = pf.module_context(cheap, moved, summary, {}, properties)
            assert pf.differential(summary, ctx, module=properties).empty, kind
            return pf.clause_readings(properties, family, name, summary, ctx)

    committed = reading("none")
    assert committed
    searched = (*pf.PERTURBATIONS, *pf.binding_perturbations(), *extra)
    moved = [kind for kind in searched if reading(kind) != committed]
    assert moved == []


@pytest.mark.parametrize(
    ("shortfall", "suspect", "specific"),
    [("none", 0.0, 0.0), ("bin", 1.0, 1.0), ("cell", 1.0, 0.0)],
)
def test_the_near_cutoff_reading_separates_a_bin_shortfall(
    shortfall: str, suspect: float, specific: float
) -> None:
    """r3 review m1: a shortfall in the (2, 3] bin alone is specific to the cutoff, and the
    same shortfall in every bin is not shown specific to the bin."""
    cell = "S5_z0_upper__declared"
    draws = 2_700
    ratio = np.tile([2.5, 3.5, 5.0], draws // 3)
    rng = np.random.default_rng(20261129)
    rate = np.full(draws, 0.95)
    if shortfall == "bin":
        rate[ratio <= 3.0] = 0.85
    elif shortfall == "cell":
        rate[:] = 0.85
    covered = (rng.random(draws) < rate).astype(int)
    rows = pd.DataFrame(
        {
            "property": study.CALIBRATION_FAMILY,
            "cell": cell,
            "min_fold_t": ratio,
            "covered": covered,
            "limit_covers": 1,
        }
    )
    summary = pd.DataFrame(
        {"property": [study.CALIBRATION_FAMILY], "cell": [cell], "role": ["positive"]}
    )
    properties.conditional_coverage(summary, rows)
    row = summary.iloc[0]
    assert row[properties.NEAR_CUTOFF_SUSPECT] == suspect
    assert row[properties.NEAR_CUTOFF_SPECIFIC] == specific
    # The trigger's published bound is the one it compared.
    fired = row[properties.NEAR_CUTOFF_UPPERS[0]] < properties.NEAR_CUTOFF_COVERAGE
    assert float(fired) == suspect
    assert row[properties.NEAR_CUTOFF_UPPERS[1]] == 1.0
    low, high = (row[f"near_cutoff_coverage_difference{s}"] for s in ("_ci_lower", "_ci_upper"))
    assert bool(high < 0.0) is (shortfall == "bin")
    assert low < row["near_cutoff_coverage_difference"] < high


@pytest.mark.parametrize(("one_sided", "suspect"), [(0.956, 0.0), (0.92, 1.0)])
def test_the_one_sided_trigger_sits_under_the_gates_edge(one_sided: float, suspect: float) -> None:
    """r4 review M1: a bin at the gate's one-sided edge (0.956) is not a suspect, and one at
    0.92 is, at S5 z0's expected 800 bin draws."""
    cell = "S5_z0_upper__declared"
    draws = 800
    limit = np.zeros(draws, dtype=int)
    limit[: round(one_sided * draws)] = 1
    rows = pd.DataFrame(
        {
            "property": study.CALIBRATION_FAMILY,
            "cell": cell,
            "min_fold_t": 2.5,
            "covered": 1,
            "limit_covers": limit,
        }
    )
    summary = pd.DataFrame(
        {"property": [study.CALIBRATION_FAMILY], "cell": [cell], "role": ["positive"]}
    )
    properties.conditional_coverage(summary, rows)
    assert summary.loc[0, properties.NEAR_CUTOFF_SUSPECT] == suspect


def test_the_newcombe_interval_matches_its_published_example() -> None:
    """Newcombe (1998), table II, example (a): 56/70 against 48/80 gives 0.2 in
    [0.0524, 0.3339] at 95%."""
    difference, low, high = properties.newcombe((56, 70), (48, 80), confidence_level=0.95)
    assert difference == pytest.approx(0.2)
    assert low == pytest.approx(0.0524, abs=5e-4)
    assert high == pytest.approx(0.3339, abs=5e-4)


def test_withheld_ends_remain_in_the_coverage_denominator() -> None:
    key = next(
        key for key in properties._payloads(study.STUDY, None) if key[0][1:3] == ("S4", 1010)
    )
    rows = pd.DataFrame(properties._replication(key, properties._draw(key)))
    assert invalid_rows(rows) is None
    held = rows.loc[rows["withheld"].eq(1)]
    assert not held.empty and held["cell"].str.startswith("S4_s2_").all()
    assert held["one_sided_limit"].isna().all()
    assert np.isfinite(held[["estimate", "std_error"]]).all().all()
    assert held[["covered", "limit_covers", "failed_replicates"]].eq(0).all().all()
    pd.testing.assert_frame_equal(properties.reported_rows(rows), rows)
