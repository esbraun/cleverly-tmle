"""The design of ``option-ratio-trim-hazard`` (X80 plan section 5), recomputed.

Every declared number of :mod:`tests.studies.canonical_option_ratio_trim_hazard`,
:mod:`tests.studies.option_ratio_trim_hazard_properties` and the study's part of
:mod:`tests.studies._option_trim_hazard_law` is checked here: the law's parameters, truths,
thresholds and trimmed shares, the exact-law limit of every fitted cell, the control floors, the
replication count and its pass probabilities, the family chance of a red gated row, the D2
sizing and the control-limit check (each control's equivalence to its exact limit, part of its
verdict) of the red-cell reading declared in
``tests/canonical/option_ratio_trim_hazard/regenerate.py``, and, once the pilot has run, the
pre-read of its committed summary (``tests/studies/option_ratio_trim_hazard_pilot.csv``).

The bias cells read the standardized bias ``mean / SD`` of the estimates.  Before the pilot the
SD of a cell is its influence curve's at n = 2,000 on the quadrature law.  A trimmed fit's
sampling SD need not be its plug-in curve's (the plug-in SE ratio of a trimmed fit is below one
in ``option-ratio-trim``), so a control's floor is checked at the trimmed curve's SD and at the
larger SD of the untrimmed efficient curve; the pilot SD replaces both once it exists.
"""

from __future__ import annotations

import dataclasses
import functools
import pathlib
import re
from collections.abc import Callable

import numpy as np
import pandas as pd
import pytest
from scipy.optimize import brentq
from scipy.special import expit
from scipy.stats import norm

from tests.canonical.option_ratio_trim_hazard import regenerate
from tests.studies import _option_trim_hazard_law as law
from tests.studies import canonical_option_ratio_trim_hazard as study
from tests.studies import option_ratio_trim_hazard_pilot as pilot
from tests.studies import option_ratio_trim_hazard_properties as properties
from tests.studies import repeated_sizing as sizing
from tests.studies.evidence import descriptions, property_verdicts
from tests.studies.evidence.registry import ROOT, Margins, registered

MARGINS = Margins()
#: A bias positive whose pilot bias, or a control whose pilot offset from its limit, exceeds
#: this in SDs is a finding before the run.
PILOT_BIAS_CEILING = 0.12
#: Rule (iii): a control's discrimination probability at its exact limit.
CONTROL_POWER = 0.9999
#: Rule (i): the joint pass probability the 17 equivalence checks need at their pilot values;
#: rule (iv): the joint pass probability the 4 control-limit checks need at their pilot offsets.
FAMILY_PASS = 0.95
#: Rule (ii): the pass probability each equivalence check needs at its pilot value.
CELL_PASS = 0.90
#: The primaries floor of ``guide/studies.md``, below which the rule never goes.
PRIMARIES_FLOOR = 1_000
#: Plan section 5's planning count: the rule at the planning value of every bias and offset.
PLANNED_REPLICATES = 1_200
#: The rule's count with every bias and offset at :data:`PILOT_BIAS_CEILING`.
CEILING_REPLICATES = 4_600
#: The pre-read's cap: a pilot rule count above it, or no count, is a finding before the run.
R_MAX = regenerate.R_MAX
#: The sizing group of the control-limit checks: a control's offset from its W-blind limit is
#: not a positive's finite-sample bias about zero, so the pooled reading gives it its own mean.
LIMIT_GROUP = "control_limit"
#: The primary truth row's label in the rule; it reads its twin cell's pilot bias.
PRIMARY_LABEL = "hazard_trim_point/primary"
PRIMARY_TWIN = ("hazard_trim_point", "iterative_in_sample_always")
#: The planning biases of plan section 5, in SDs: the design value and the stress value.
PLANNING_BIAS = 0.05
STRESS_BIAS = 0.08
#: Plan section 5's D2 power at the smallest red value, and its false-reading ceiling there
#: (2.5e-29 at the smallest red value 0.1756).
D2_POWER = 0.90
D2_FALSE = 2e-27
EXACT = 1e-8
#: The family chance of at least one red gated row at the planning and stress values, at the
#: declared R and at the primaries floor.
FAMILY_FALSE_RED = {PLANNING_BIAS: 1.1e-4, STRESS_BIAS: 0.0078}
FLOOR_FAMILY_FALSE_RED = {PLANNING_BIAS: 0.0015, STRESS_BIAS: 0.043}


def regimen_setting(name: str) -> law.Setting:
    """The in-sample one-cause setting whose quadrature fit gives ``name``'s limit."""
    setting = law.SETTINGS[name]
    return law.Setting(setting.targeting, setting.hazard, setting.trim, 1)


@functools.cache
def limit(setting: law.Setting, nodes: int = law.QUADRATURE_NODES) -> law.LimitFit:
    return law.limit_fit(setting, nodes)


def miss(fitted: law.LimitFit, regimen: str) -> float:
    return float(fitted.result.estimates[law.estimand(regimen)].psi) - law.truth(regimen)


def estimate_cells() -> dict[tuple[str, str], tuple[str, str]]:
    """``(family, cell)`` to ``(setting, regimen)`` of every estimate cell."""
    return {
        (family, cell): (setting, regimen)
        for setting, outputs in properties.FITS.items()
        for family, cell, regimen in outputs
    }


def gated(role: str) -> list[tuple[str, str]]:
    return [
        key
        for key in estimate_cells()
        if key[0] in properties.BIAS_FAMILIES and properties._role(*key) == role
    ]


def sd(key: tuple[str, str], *, efficient: bool = False) -> float:
    """The cell's SD at n = 2,000: its own influence curve's, or the untrimmed correct fit's."""
    name, regimen = estimate_cells()[key]
    setting = regimen_setting(name)
    if efficient:
        setting = law.Setting(setting.targeting, "right", None, 1)
    return limit(setting).influence_sd(regimen, properties.N)


def control_gap(key: tuple[str, str], *, efficient: bool = False) -> float:
    """A control's exact limit in SDs of its estimate."""
    return abs(properties.EXACT_BIAS[key]) / sd(key, efficient=efficient)


def family_correlations(labels: list[str]) -> np.ndarray:
    """Every cell reads every replicate's one draw (correlation one, the cautious reading)."""
    return np.ones((len(labels), len(labels)))


def replicate_rule(
    checks: dict[str, float], pilot_draws: int, gaps: dict[str, float]
) -> tuple[int, dict[str, int]]:
    """Plan section 5's rule: the count, and rule (i)'s count by group.

    ``checks`` holds the 17 gated equivalence checks (:func:`equivalence_checks`).  The count
    is the smallest multiple of 200, at least :data:`PRIMARIES_FLOOR`, at which (i)
    :func:`~tests.studies.repeated_sizing.property_bias_replicates` with ``family_pass = 0.95``
    is met for all 17, (ii) each passes with probability at least 0.90 at its value, (iii) each
    control's discrimination probability at its gap exceeds 0.9999, and (iv) the control-limit
    checks pass together with probability at least 0.95 at their offsets.
    """
    first = sizing.property_bias_replicates(
        MARGINS, checks, pilot_draws, family_correlations, family_pass=FAMILY_PASS
    )
    offsets = [value for name, value in checks.items() if name.startswith(f"{LIMIT_GROUP}/")]
    assert len(offsets) == len(gated("control"))
    count = max(PRIMARIES_FLOOR, *first.values())
    while True:
        cells = all(
            sizing.bias_equivalent_probability(MARGINS, value, count) >= CELL_PASS
            for value in checks.values()
        )
        controls = all(
            sizing.bias_discriminated_probability(MARGINS, gap, count) > CONTROL_POWER
            for gap in gaps.values()
        )
        joint = float(np.prod([control_limit_probability(v, count) for v in offsets]))
        if cells and controls and joint >= FAMILY_PASS:
            return count, first
        count += sizing.PROPERTY_STEP
        if count > sizing.MAXIMUM_REPLICATES:
            raise ValueError(f"replicate_rule: no count up to {sizing.MAXIMUM_REPLICATES}")


def capped_count(checks: dict[str, float], pilot_draws: int, gaps: dict[str, float]) -> int | None:
    """The rule's count, or ``None`` when it exceeds :data:`R_MAX` or the rule has no count.

    ``None`` is the declared finding before the run, the same end as a value above the ceiling.
    """
    try:
        count, _ = replicate_rule(checks, pilot_draws, gaps)
    except ValueError:
        return None
    return count if count <= R_MAX else None


def equivalence_checks(
    bias: Callable[[tuple[str, str]], float], offset: Callable[[tuple[str, str]], float]
) -> dict[str, float]:
    """The 17 gated equivalence checks by sizing label: 12 positives, the primary, 4 controls.

    ``bias`` gives a positive cell's standardized bias and ``offset`` a control cell's
    standardized offset from its exact limit.
    """
    out = {f"{family}/{cell}": bias((family, cell)) for family, cell in gated("positive")}
    out[PRIMARY_LABEL] = bias(PRIMARY_TWIN)
    out.update(
        {f"{LIMIT_GROUP}/{cell}": offset((family, cell)) for family, cell in gated("control")}
    )
    return out


def planning_checks(value: float) -> dict[str, float]:
    return equivalence_checks(lambda key: value, lambda key: value)


def planning_gaps() -> dict[str, float]:
    return {f"{f}/{c}": control_gap((f, c), efficient=True) for f, c in gated("control")}


def gated_positives() -> int:
    """The gated bias positives: the 12 property positives and the primary truth row."""
    return len(gated("positive")) + len(study.PRIMARY_ESTIMANDS)


def family_probability(bias: float, replicates: int) -> float:
    """The probability that every gated positive passes, at one bias."""
    cell = float(sizing.bias_equivalent_probability(MARGINS, bias, replicates))
    return cell ** gated_positives()


def control_limit_probability(offset: float, replicates: int) -> float:
    """P(a control passes the control-limit check) when its mean sits ``offset`` SDs off its limit.

    The check is the positives' equivalence instrument about the exact limit: the 99% interval of
    the errors about the limit inside the margin of 0.25 SD.  The sign leg adds nothing here,
    since every control's limit is at least 1.5 SDs from zero.
    """
    return float(sizing.bias_equivalent_probability(MARGINS, offset, replicates))


def family_false_red(bias: float, replicates: int, offset: float | None = None) -> float:
    """The chance of at least one red gated row, its rows taken as independent (an upper bound).

    The 13 gated positives at ``bias``, and each control's discrimination at its efficient-curve
    gap and its control-limit check at ``offset`` (``bias`` by default).
    """
    offset = bias if offset is None else offset
    controls = 1.0
    for gap in planning_gaps().values():
        controls *= sizing.bias_discriminated_probability(MARGINS, gap, replicates)
        controls *= control_limit_probability(offset, replicates)
    return 1.0 - family_probability(bias, replicates) * controls


# ---------------------------------------------------------------------------- D2 sizing
Z = float(norm.ppf(0.995))


def smallest_red(replicates: int) -> float:
    """The smallest standardized bias whose 99% interval leaves the margin at ``replicates``."""
    return MARGINS.standardized_bias - Z / np.sqrt(replicates)


def _interval_probability(draws: int, low: float, high: float, at_4n: float) -> float:
    """P(the mean of ``draws`` standardized draws at ``4n`` lies in ``[low, high]``)."""
    scale = 1.0 / np.sqrt(draws)
    return max(0.0, float(norm.cdf((high - at_4n) / scale) - norm.cdf((low - at_4n) / scale)))


def d2_finite_sample(draws: int, value: float, *, at_4n: float) -> float:
    """P(D2 reads shrinking) when the run read ``value`` and the truth at ``4n`` is ``at_4n``.

    The 99% interval of the standardized bias at ``4n`` from ``draws`` draws must lie below
    ``value`` and contain ``value / 2``.
    """
    half = Z / np.sqrt(draws)
    return _interval_probability(
        draws, value / 2.0 - half, min(value - half, value / 2.0 + half), at_4n
    )


def d2_no_bias(draws: int, value: float, *, at_4n: float) -> float:
    """P(D2 reads no bias at ``4n``): the 99% interval contains zero and lies below ``value / 2``."""
    half = Z / np.sqrt(draws)
    return _interval_probability(draws, -half, min(half, value / 2.0 - half), at_4n)


class TestTheDeclaration:
    def test_the_constants(self) -> None:
        assert study.SLUG == "option-ratio-trim-hazard"
        assert (study.SEED, study.RESAMPLING_SEED, pilot.PILOT_SEED) == (
            20268041,
            20268042,
            20268043,
        )
        assert study.STUDY.publication_policy == "reporting"
        assert study.STUDY.reference is None
        assert study.STUDY.point_only_scenarios == frozenset({"LH"})
        assert (study.PRIMARY_N, study.PRIMARY_REPLICATES) == (2_000, 1_200)
        assert (properties.N, properties.REPLICATES) == (2_000, 1_200)
        assert study.PRIMARY_SETTING == "iterative_in_sample_right_trim95"
        assert study.PRIMARY_ESTIMANDS == ("risk_regimen[always @ t=3]",)
        assert (law.TRIM, law.REPORTED_TRIM, law.N_FOLDS, law.T) == (0.95, 0.99, 5, 3)
        assert (law.G_BOUNDS, law.MAX_ITER, law.TOL, law.STEP_SIZE) == (
            (0.01, 1.0),
            100,
            1e-10,
            1e-2,
        )
        assert law.CONTROL_FLOOR_SD == 1.5
        assert pilot.DRAWS == 1_000

    def test_the_seeds_are_the_study_s_own(self) -> None:
        mine = {study.SEED, study.RESAMPLING_SEED, pilot.PILOT_SEED}
        seeds = {
            s
            for record in registered()
            if record.slug != study.SLUG
            for s in (record.seed, record.resampling_seed)
        }
        assert not mine & seeds
        own = {
            "canonical_option_ratio_trim_hazard.py",
            "option_ratio_trim_hazard_pilot.py",
        }
        for path in (ROOT / "tests").rglob("*.py"):
            if path.name in own or path.name == "test_option_ratio_trim_hazard_design.py":
                continue
            numbers = set(re.findall(r"\d{8}", path.read_text(encoding="utf-8").replace("_", "")))
            assert not {str(seed) for seed in mine} & numbers, path

    def test_registered_after_its_run(self) -> None:
        """The pilot and the run followed the design review; registration followed the run."""
        assert study.SLUG in {record.slug for record in registered()}
        written = {
            path.name for path in study.STUDY.artifacts.iterdir() if path.name != "__pycache__"
        }
        assert {"manifest.json", "properties.csv", "summary.csv", "run.log"} <= written

    def test_the_record_lists_every_study_specific_module(self) -> None:
        from tests.unit.test_study_provenance import _required_from

        required = _required_from(study.STUDY.runner_module, study.STUDY.properties_module)
        assert required <= set(study.STUDY.modules)
        listed_tests = {m for m in study.STUDY.modules if m.startswith("tests/studies/_")}
        assert listed_tests <= required
        for module in study.STUDY.modules:
            assert (ROOT / module).is_file(), module

    def test_the_record_declares_the_cells_the_module_builds(self) -> None:
        built: dict[str, set[str]] = {}
        for cell in properties.declared_cells():
            built.setdefault(cell.property, set()).add(cell.cell)
        assert built == {family: set(cells) for family, cells in study.PROPERTY_CELLS.items()}
        assert len(list(properties.declared_cells())) == 16 + 32 + 9
        shares = [c for c in properties.declared_cells() if c.cell.startswith("share_")]
        assert len(shares) == 9
        assert all(c.cell.endswith("_node1") for c in shares)

    def test_the_roles_and_settings(self) -> None:
        cells = {(c.property, c.cell): c for c in properties.declared_cells()}
        assert len(gated("positive")) == 12 and len(gated("control")) == 4
        for (family, name), (setting_name, regimen) in estimate_cells().items():
            setting = law.SETTINGS[setting_name]
            declared = cells[(family, name)]
            assert declared.estimand == law.estimand(regimen)
            assert declared.fit_kwargs == {"setting": setting_name}
            if family == "hazard_trim_point":
                assert declared.role == "positive"
                assert (setting.hazard, setting.trim, regimen != "never") == (
                    "right",
                    law.TRIM,
                    True,
                )
            elif family == "hazard_trim_necessity":
                assert setting.hazard == "wrong"
                if name.endswith("_trimmed"):
                    assert (declared.role, setting.trim, regimen) == ("control", law.TRIM, "always")
                else:
                    assert (declared.role, setting.trim, setting.cross_fit) == (
                        "positive",
                        None,
                        False,
                    )
            else:
                assert declared.role == property_verdicts.DIAGNOSTIC_ROLE
        for name in ("iterative", "one_step"):
            for fold, cross_fit in (("in_sample", False), ("stacked", True)):
                setting = law.SETTINGS[f"{name}_{fold}_right_trim95"]
                assert (setting.targeting, setting.cross_fit) == (name, cross_fit)
        assert sum(setting.cross_fit for setting in law.SETTINGS.values()) == 4
        assert all(setting.regimens == tuple(law.MASS) for setting in law.SETTINGS.values())
        assert all(setting.causes == 1 for setting in law.SETTINGS.values())

    def test_every_fit_reads_the_same_draws(self) -> None:
        seeds: dict[str, list[int]] = {}
        for ((_, setting, _, _, _, seed, _),) in properties.payloads(budget=2):
            seeds.setdefault(setting, []).append(seed)
        assert set(seeds) == set(law.SETTINGS) == set(properties.FITS)
        assert len({tuple(values) for values in seeds.values()}) == 1

    def test_the_primary_reads_a_gated_positive(self) -> None:
        assert PRIMARY_TWIN in {
            key
            for key, (setting, regimen) in estimate_cells().items()
            if setting == study.PRIMARY_SETTING and regimen == study.PRIMARY_REGIMEN
        }

    def test_every_cell_is_described(self) -> None:
        assert (study.SLUG, study.PRIMARY_SCENARIO) in descriptions.STUDY_SCENARIOS
        for family, cells in study.PROPERTY_CELLS.items():
            assert family in descriptions.PROPERTIES
            for cell in cells:
                assert (family, cell) in descriptions.CELLS, (family, cell)


class TestTheLaw:
    def test_the_parameters(self) -> None:
        w = np.linspace(0.0, 1.0, 11)
        np.testing.assert_allclose(law.p_treatment(w), expit(-3.0 + 4.0 * w), rtol=1e-15)
        np.testing.assert_allclose(law.p_retention(w), expit(2.5 + 0.5 * w), rtol=1e-15)
        for arm in (0, 1):
            (rate,) = law.hazards(w, arm, 1)
            np.testing.assert_allclose(rate, expit(-2.5 - 2.0 * w + 0.5 * arm), rtol=1e-15)
        assert law.POLICY_P == 0.7
        expected = {"always": (0.0, 1.0), "policy": (0.3, 0.7), "never": (1.0, 0.0)}
        assert set(law.MASS) == set(expected)
        for regimen, mass in expected.items():
            assert law.MASS[regimen] == pytest.approx(mass, abs=1e-15)

    def test_the_truths(self) -> None:
        nodes, weights = np.polynomial.legendre.leggauss(200)
        w, mass = (nodes + 1.0) / 2.0, weights / 2.0
        for regimen, q in law.MASS.items():
            plug = sum(q[a] * law.incidence(w, a, 1, law.T) for a in (0, 1))
            assert law.truth(regimen) == pytest.approx(float(np.sum(mass * plug)), abs=1e-13)
        assert law.truth("always") == pytest.approx(0.152134, abs=1e-6)
        assert law.truth("policy") == pytest.approx(0.135709, abs=1e-6)
        assert law.truth("never") == pytest.approx(0.097384, abs=1e-6)

    def test_the_sampler_has_the_law_s_moments(self) -> None:
        frame = law.sample(400_000, 3)
        w, a = frame["W"].to_numpy(), frame["A"].to_numpy()
        assert np.mean(a - law.p_treatment(w)) == pytest.approx(0.0, abs=3e-3)
        assert np.mean(frame["C1"] - law.p_retention(w)) == pytest.approx(0.0, abs=3e-3)
        seen = frame["C1"].to_numpy() == 1.0
        (rate,) = law.hazards(w[seen], a[seen], 1)
        assert np.mean(frame["Y1"].to_numpy()[seen] - rate) == pytest.approx(0.0, abs=3e-3)

    def test_the_support_is_weak(self) -> None:
        """At ``W = 0`` always-treat's node-1 factor is about 23, ten times its threshold."""
        factor = law.factors(0.0, "always", 1)[0]
        assert 20.0 < factor < 25.0
        assert factor > 10.0 * law.population_threshold("always", law.TRIM)

    def test_the_thresholds(self) -> None:
        expected = {
            ("always", law.TRIM): 2.12609,
            ("policy", law.TRIM): 1.48826,
            ("never", law.TRIM): 1.73193,
            ("always", law.REPORTED_TRIM): 6.57465,
            ("policy", law.REPORTED_TRIM): 4.60226,
            ("never", law.REPORTED_TRIM): 2.95964,
        }
        for (regimen, quantile), value in expected.items():
            assert law.population_threshold(regimen, quantile) == pytest.approx(value, abs=1e-5)

    def test_the_trimmed_shares(self) -> None:
        """At 0.95 the trim moves half of always-treat's node-1 entries; later nodes never bind."""
        expected = {
            ("always", law.TRIM): 0.50217,
            ("policy", law.TRIM): 0.15968,
            ("never", law.TRIM): 0.23412,
            ("always", law.REPORTED_TRIM): 0.10043,
            ("policy", law.REPORTED_TRIM): 0.03194,
            ("never", law.REPORTED_TRIM): 0.04682,
        }
        for (regimen, quantile), value in expected.items():
            assert law.trimmed_share(regimen, quantile, 1) == pytest.approx(value, abs=1e-5)
            for node in (2, 3):
                assert law.trimmed_share(regimen, quantile, node) == 0.0

    def test_the_trim_binds_at_node_1_only(self) -> None:
        """A later factor ``1 / c`` lies below every threshold, so no share cell reads it.

        The cap of a later-node factor is the fast-tier held-law hand check's, whose threshold
        lies below one (``tests/unit/test_longitudinal_ratio_trim_hazard.py``).
        """
        later = 1.0 / law.p_retention(0.0)
        assert later == pytest.approx(1.0821, abs=1e-4)
        smallest = min(
            law.population_threshold(regimen, quantile)
            for regimen in law.MASS
            for quantile in (law.TRIM, law.REPORTED_TRIM)
        )
        assert smallest == pytest.approx(1.48826, abs=1e-5)
        assert later < smallest
        assert 1.0 / smallest == pytest.approx(0.672, abs=1e-3)
        assert properties.SHARE_NODES == (1,)

    def test_the_quadrature_has_converged(self) -> None:
        for name in ("iterative_in_sample_wrong_trim95", "one_step_in_sample_wrong_trim99"):
            setting = regimen_setting(name)
            for regimen in law.MASS:
                assert miss(limit(setting, 60), regimen) == pytest.approx(
                    miss(limit(setting), regimen), abs=law.DECLARED_TOLERANCE[setting.targeting]
                )


class TestTheExactLimits:
    """D1's computation: each cell's declared limit, recomputed on the quadrature law."""

    @pytest.mark.parametrize("key", sorted(properties.EXACT_BIAS))
    def test_the_declared_limit(self, key: tuple[str, str]) -> None:
        name, regimen = estimate_cells()[key]
        setting = regimen_setting(name)
        value = miss(limit(setting), regimen)
        declared = properties.EXACT_BIAS[key]
        assert value == pytest.approx(declared, abs=regenerate.D1_TOLERANCE[setting.targeting])
        if declared == 0.0:
            assert abs(value) < EXACT
        else:
            assert abs(value) > 5e-4

    def test_a_cross_fitted_cell_shares_its_in_sample_limit(self) -> None:
        for (family, cell), (name, regimen) in estimate_cells().items():
            if law.SETTINGS[name].cross_fit:
                twin = name.replace("_stacked_", "_in_sample_")
                partner = next(
                    key for key, value in estimate_cells().items() if value == (twin, regimen)
                )
                assert properties.EXACT_BIAS[(family, cell)] == properties.EXACT_BIAS[partner]

    @pytest.mark.parametrize("targeting", ["iterative", "one_step"])
    def test_the_reported_limit_is_the_remainder(self, targeting: str) -> None:
        fitted = limit(law.Setting(targeting, "wrong", law.REPORTED_TRIM, 1))
        for regimen in law.MASS:
            assert miss(fitted, regimen) == pytest.approx(
                law.hazard_remainder(fitted, regimen), abs=EXACT
            )


class TestTheSizes:
    @pytest.mark.parametrize("efficient", [False, True], ids=["trimmed_curve", "efficient"])
    def test_every_control_reaches_the_floor(self, efficient: bool) -> None:
        for key in gated("control"):
            assert control_gap(key, efficient=efficient) >= law.CONTROL_FLOOR_SD, key

    def test_the_control_gaps(self) -> None:
        for key in gated("control"):
            assert control_gap(key) == pytest.approx(5.55, abs=0.01)
            assert control_gap(key, efficient=True) == pytest.approx(1.80, abs=0.01)

    def test_the_reported_trim_would_leave_the_control_under_the_floor(self) -> None:
        """Why 0.95: trimmed at 0.99 the W-blind always-treat limit is under 1 SD."""
        for targeting in ("iterative", "one_step"):
            fitted = limit(law.Setting(targeting, "wrong", law.REPORTED_TRIM, 1))
            gap = abs(law.REPORTED_LIMIT[(targeting, "always")]) / fitted.influence_sd(
                "always", properties.N
            )
            assert gap == pytest.approx(0.96, abs=0.01)
            assert gap < law.CONTROL_FLOOR_SD

    def test_the_planning_count(self) -> None:
        """The rule at the planning value and a 1,000-draw pilot gives 1,200, above the floor.

        The 12 property positives alone would keep the floor: adding the primary's check, or
        the four control-limit checks as a third group, is what needs 1,200.
        """
        checks = planning_checks(PLANNING_BIAS)
        assert len(checks) == 17
        count, first = replicate_rule(checks, pilot.DRAWS, planning_gaps())
        assert count == PLANNED_REPLICATES == properties.REPLICATES == study.PRIMARY_REPLICATES
        assert first == {
            "hazard_trim_point": 1_200,
            "hazard_trim_necessity": 1_000,
            LIMIT_GROUP: 1_000,
        }
        positives = {
            k: v for k, v in checks.items() if k.startswith("hazard_trim_") and k != PRIMARY_LABEL
        }
        alone = sizing.property_bias_replicates(
            MARGINS, positives, pilot.DRAWS, family_correlations, family_pass=FAMILY_PASS
        )
        assert max(alone.values()) == PRIMARIES_FLOOR

    def test_the_rule_is_met_at_the_uniform_ceiling(self) -> None:
        """Every bias and offset at the ceiling needs 4,600, which is the cap."""
        count, _ = replicate_rule(planning_checks(PILOT_BIAS_CEILING), pilot.DRAWS, planning_gaps())
        assert count == CEILING_REPLICATES == R_MAX
        assert MARGINS.standardized_bias > PILOT_BIAS_CEILING

    def test_the_pass_probabilities(self) -> None:
        """Plan section 5 at R = 1,200: 0.99999 per cell and 0.9999 for the 13 at 0.05 SD."""
        replicates = properties.REPLICATES
        assert gated_positives() == 13
        assert sizing.bias_equivalent_probability(
            MARGINS, PLANNING_BIAS, replicates
        ) == pytest.approx(0.999993, abs=2e-6)
        assert family_probability(PLANNING_BIAS, replicates) == pytest.approx(0.99991, abs=2e-5)
        assert sizing.bias_equivalent_probability(
            MARGINS, STRESS_BIAS, replicates
        ) == pytest.approx(0.99954, abs=2e-5)
        assert family_probability(STRESS_BIAS, replicates) == pytest.approx(0.9940, abs=2e-4)
        for gap in planning_gaps().values():
            assert sizing.bias_discriminated_probability(MARGINS, gap, 400) > CONTROL_POWER

    def test_the_control_limit_check(self) -> None:
        """On its limit a control passes with 1 - 1.2e-9; 0.90 up to 0.139 SD; it loosens with R."""
        replicates = properties.REPLICATES
        assert 1.0 - control_limit_probability(0.0, replicates) == pytest.approx(1.2e-9, rel=0.05)
        reach = brentq(lambda d: control_limit_probability(d, replicates) - CELL_PASS, 0.0, 0.3)
        assert reach == pytest.approx(0.139, abs=1e-3)
        # It is the positives' instrument, so its reach is a positive's.
        assert reach == pytest.approx(
            brentq(
                lambda d: sizing.bias_equivalent_probability(MARGINS, d, replicates) - CELL_PASS,
                0.0,
                0.3,
            ),
            abs=1e-9,
        )
        # What it must catch: a wrong sign (the +0.04 against -0.0428 case, 6.1 SDs off) and a
        # wrong magnitude.
        assert control_limit_probability(6.1, replicates) < 1e-12
        assert control_limit_probability(0.5, replicates) < 1e-28
        assert control_limit_probability(0.3, replicates) == pytest.approx(8.2e-6, rel=0.02)
        assert control_limit_probability(0.2, replicates) == pytest.approx(0.199, abs=1e-3)
        # Unlike a test in Monte Carlo SEs, raising R loosens it at an offset inside the margin.
        at = [control_limit_probability(STRESS_BIAS, r) for r in (1_000, 1_200, 1_600, 2_400)]
        assert at == sorted(at)
        assert 1.0 - at[0] == pytest.approx(2.6e-3, rel=0.02)
        # The design review's 100-draw probe: -0.04303 against the limit -0.04284, SD 0.01348.
        probe = abs(-0.04303 - properties.EXACT_BIAS[gated("control")[0]]) / 0.01348
        assert control_limit_probability(probe, replicates) > 1.0 - 1e-7

    def test_the_family_false_red(self) -> None:
        """At least one red gated row at R = 1,200: about 1.1e-4 at 0.05 SD, 0.0078 at 0.08 SD.

        Every control sits as far off its limit as a positive sits off zero.
        """
        for replicates, expected_by_bias in (
            (properties.REPLICATES, FAMILY_FALSE_RED),
            (PRIMARIES_FLOOR, FLOOR_FAMILY_FALSE_RED),
        ):
            for bias, expected in expected_by_bias.items():
                assert family_false_red(bias, replicates) == pytest.approx(expected, rel=0.05), (
                    replicates,
                    bias,
                )
        # On their limits the controls add almost nothing.
        on_limit = family_false_red(PLANNING_BIAS, properties.REPLICATES, offset=0.0)
        assert 0.0 < family_false_red(PLANNING_BIAS, properties.REPLICATES) - on_limit < 3e-5

    def test_a_200_draw_pilot_would_raise_the_count(self) -> None:
        """Why the pilot is 1,000 draws: at 200, rule (i) leaves the plan even at zero bias."""
        _, at_zero = replicate_rule(planning_checks(0.0), 200, planning_gaps())
        _, at_plan = replicate_rule(planning_checks(PLANNING_BIAS), 200, planning_gaps())
        assert max(at_zero.values()) > PLANNED_REPLICATES
        assert max(at_plan.values()) >= 4 * PLANNED_REPLICATES

    def test_the_d2_sizing(self) -> None:
        """At the smallest red, D2's draws read a ``1/n`` bias as shrinking with probability 0.95.

        2,400 draws were sized at the floor R = 1,000 (0.935 there); R may only rise, which
        raises the smallest red value and with it D2's power.
        """
        red = smallest_red(properties.REPLICATES)
        draws = regenerate.D2_DRAWS
        assert red == pytest.approx(0.1756, abs=1e-4)
        assert regenerate.D2_N == 4 * properties.N
        power = d2_finite_sample(draws, red, at_4n=red / 2.0)
        assert power == pytest.approx(0.953, abs=0.001)
        assert power >= D2_POWER
        floor = smallest_red(PRIMARIES_FLOOR)
        assert d2_finite_sample(draws, floor, at_4n=floor / 2.0) >= D2_POWER
        assert d2_finite_sample(1_600, red, at_4n=red / 2.0) < D2_POWER
        false = d2_finite_sample(draws, red, at_4n=2.0 * red)
        assert false == pytest.approx(2.5e-29, rel=0.02)
        assert false < D2_FALSE
        assert regenerate.D3_DRAWS == 400

    def test_the_d2_no_bias_reading(self) -> None:
        """A chance red reads no bias at 4n with probability 0.95, and shrinking with 0.04."""
        red = smallest_red(properties.REPLICATES)
        draws = regenerate.D2_DRAWS
        assert d2_no_bias(draws, red, at_4n=0.0) == pytest.approx(0.953, abs=0.001)
        assert d2_finite_sample(draws, red, at_4n=0.0) == pytest.approx(0.042, abs=0.001)
        assert d2_no_bias(draws, red, at_4n=red / 2.0) == pytest.approx(0.005, abs=0.001)
        assert d2_no_bias(draws, red, at_4n=2.0 * red) < D2_FALSE


@pytest.fixture(scope="module")
def summary() -> pd.DataFrame:
    if not pilot.SUMMARY.exists():
        pytest.skip("the pilot follows the design review and has not run")
    return pd.read_csv(pilot.SUMMARY)


def reading(summary: pd.DataFrame, setting: str, regimen: str) -> pd.Series:
    rows = summary.loc[(summary["setting"] == setting) & (summary["regimen"] == regimen)]
    assert len(rows) == 1, (setting, regimen)
    return rows.iloc[0]


def pilot_offset(summary: pd.DataFrame, key: tuple[str, str]) -> float:
    """A control's pilot offset from its exact limit, in pilot SDs."""
    row = reading(summary, *estimate_cells()[key])
    return (float(row["bias"]) - properties.EXACT_BIAS[key]) / float(row["sd"])


def pilot_inputs(summary: pd.DataFrame) -> tuple[dict[str, float], dict[str, float]]:
    """The rule's 17 checks and 4 control gaps at a pilot summary's values, in pilot SDs."""
    checks = equivalence_checks(
        lambda key: float(reading(summary, *estimate_cells()[key])["bias_over_sd"]),
        lambda key: pilot_offset(summary, key),
    )
    gaps = {
        f"{f}/{c}": abs(properties.EXACT_BIAS[(f, c)])
        / float(reading(summary, *estimate_cells()[(f, c)])["sd"])
        for f, c in gated("control")
    }
    return checks, gaps


def pilot_count(summary: pd.DataFrame) -> int | None:
    """The rule's count at a pilot summary's values, capped at :data:`R_MAX` (:func:`capped_count`)."""
    checks, gaps = pilot_inputs(summary)
    return capped_count(checks, pilot.DRAWS, gaps)


def synthetic_summary(value: Callable[[int], float]) -> pd.DataFrame:
    """A pilot summary built in memory, never committed: gated cell ``i`` reads ``value(i)`` SDs.

    A positive's bias, or a control's offset from its exact limit, is ``value(i)`` times the
    cell's influence-curve SD; the primary reads its twin's.  Ungated rows read zero bias.
    """
    controls = sorted(gated("control"))
    keys = sorted(gated("positive")) + controls
    by_row = {estimate_cells()[key]: (i, key) for i, key in enumerate(keys)}
    assert len(by_row) == len(keys)
    rows = []
    for setting in law.SETTINGS:
        for regimen in law.MASS:
            bias, scale = 0.0, 1.0
            if (setting, regimen) in by_row:
                i, key = by_row[(setting, regimen)]
                scale = sd(key)
                bias = value(i) * scale
                if key in controls:
                    bias += properties.EXACT_BIAS[key]
            rows.append(
                {"setting": setting, "regimen": regimen, "bias": bias, "sd": scale}
                | {"bias_over_sd": bias / scale}
            )
    return pd.DataFrame(rows)


class TestThePreReadCap:
    """The pre-read's exit on synthetic pilot tables, before any pilot exists.

    Values inside the ceiling can still need more than :data:`R_MAX`, or no count at all: the
    pooled reading shares one heterogeneity bound, and a spread between cells feeds it.
    """

    def test_the_uniform_ceiling_reads_the_cap(self) -> None:
        assert pilot_count(synthetic_summary(lambda i: PILOT_BIAS_CEILING)) == R_MAX

    def test_the_planning_value_reads_the_declared_count(self) -> None:
        assert pilot_count(synthetic_summary(lambda i: PLANNING_BIAS)) == PLANNED_REPLICATES

    @pytest.mark.parametrize(
        ("spread", "uncapped"),
        [(0.04, 3_000), (0.05, 18_400), (0.06, None)],
        ids=["inside_the_cap", "above_the_cap", "no_count"],
    )
    def test_a_spread_inside_the_ceiling_answers_to_the_cap(
        self, spread: float, uncapped: int | None
    ) -> None:
        """Alternating signs inside the ceiling: ±0.04 SD needs 3,000, ±0.05 SD 18,400, ±0.06 none."""
        table = synthetic_summary(lambda i: spread if i % 2 == 0 else -spread)
        for key in gated("positive"):
            assert abs(reading(table, *estimate_cells()[key])["bias_over_sd"]) <= PILOT_BIAS_CEILING
        for key in gated("control"):
            assert abs(pilot_offset(table, key)) <= PILOT_BIAS_CEILING
        checks, gaps = pilot_inputs(table)
        if uncapped is None:
            with pytest.raises(ValueError, match="no size"):
                replicate_rule(checks, pilot.DRAWS, gaps)
        else:
            assert replicate_rule(checks, pilot.DRAWS, gaps)[0] == uncapped
        expected = uncapped if uncapped is not None and uncapped <= R_MAX else None
        assert pilot_count(table) == expected


class TestThePreRead:
    """Read once the pilot's summary is committed; skipped before."""

    def test_the_pilot_ran_its_draws_from_draw_zero(self, summary: pd.DataFrame) -> None:
        assert set(summary["setting"]) == set(law.SETTINGS)
        for setting in law.SETTINGS:
            for regimen in law.MASS:
                row = reading(summary, setting, regimen)
                assert (int(row["draws"]), int(row["first_draw"])) == (pilot.DRAWS, 0)
                assert int(row["last_draw"]) == pilot.DRAWS - 1
                assert int(row["n"]) == properties.N

    @pytest.mark.parametrize("key", sorted(gated("positive")))
    def test_each_bias_positive_reads_below_the_ceiling(
        self, summary: pd.DataFrame, key: tuple[str, str]
    ) -> None:
        assert abs(reading(summary, *estimate_cells()[key])["bias_over_sd"]) <= PILOT_BIAS_CEILING

    @pytest.mark.parametrize("key", sorted(gated("control")))
    def test_each_control_reads_near_its_limit(
        self, summary: pd.DataFrame, key: tuple[str, str]
    ) -> None:
        """A control's pilot offset from its limit answers to the positives' ceiling."""
        assert abs(pilot_offset(summary, key)) <= PILOT_BIAS_CEILING
        row = reading(summary, *estimate_cells()[key])
        assert abs(properties.EXACT_BIAS[key]) / float(row["sd"]) >= law.CONTROL_FLOOR_SD

    def test_the_controls_pass_their_limit_checks_together(self, summary: pd.DataFrame) -> None:
        """Rule (iv) at the declared R: a joint floor of 0.95, not 0.90 each."""
        joint = np.prod(
            [
                control_limit_probability(pilot_offset(summary, key), properties.REPLICATES)
                for key in gated("control")
            ]
        )
        assert joint >= FAMILY_PASS

    def test_the_trimmed_share_reads_near_its_limit(self, summary: pd.DataFrame) -> None:
        for regimen in law.MASS:
            row = reading(summary, "iterative_in_sample_right_trim95", regimen)
            limit_share = law.trimmed_share(regimen, law.TRIM, 1)
            assert row["trimmed_share"] == pytest.approx(limit_share, abs=0.02)

    def test_the_pilot_rule_keeps_the_declared_count(self, summary: pd.DataFrame) -> None:
        """The declared R is the planning count, raised if the pilot's rule asks: never lowered.

        A count above :data:`R_MAX`, or none, is a finding before the run.
        """
        count = pilot_count(summary)
        assert count is not None, "the pilot rule exceeds R_MAX or has no count: a finding"
        assert max(PLANNED_REPLICATES, count) == properties.REPLICATES


#: The cells whose red verdict gates the study: the 8 point positives and the 8 necessity cells.
GATED = tuple(
    f"{family}/{cell}"
    for family in properties.BIAS_FAMILIES
    for cell in study.PROPERTY_CELLS[family]
)
#: The truth rows that gate beside them: the primary's.
GATED_TRUTH = tuple(
    f"{study.IMPLEMENTATION}/{study.PRIMARY_SCENARIO}/{name}" for name in study.PRIMARY_ESTIMANDS
)


class TestTheRedCellReading:
    def test_the_gated_cells_are_every_cell_that_is_not_reported(self) -> None:
        declared = {
            f"{family}/{cell}"
            for family, cells in study.PROPERTY_CELLS.items()
            if family not in properties.REPORTED_FAMILIES
            for cell in cells
        }
        assert len(GATED) == 16
        assert set(GATED) == declared

    def test_the_reading_is_declared_before_the_run(self) -> None:
        text = " ".join((regenerate.__doc__ or "").split())
        for check in ("Control-limit check", "D1, exact limit", "D2, scaling", "D3, paired"):
            assert check in text
        for reading_ in ("*shrinking*", "*no bias at 4n*", "*not shrinking*", "*inconclusive*"):
            assert reading_ in text
        assert "The 17 gated rows" in text
        for row in GATED_TRUTH:
            assert f"``{row}``" in text
        assert "2,400 draws" in text
        assert "owner row in the roadmap" not in text
        assert regenerate.D1_TOLERANCE == {"iterative": 1e-8, "one_step": 2e-7}
        assert len(GATED) + len(GATED_TRUTH) == 17

    def test_no_row_of_the_study_has_an_owner(self) -> None:
        """Every gated row is a bias row, so no red row of the study may end as an owner row."""
        from tests.studies.evidence import red_cells

        assert not [key for key in red_cells.OWNERS if key.slug == study.SLUG]

    def test_no_gated_cell_reads_an_inadmissible_red(self) -> None:
        """The declared red-cell reading, applied mechanically; empty until the run commits."""
        from tests.studies.mtp_study_tools import gating_findings

        assert gating_findings(study.STUDY, GATED, truth_implementations=("cleverly",)) == []

    def test_each_control_reads_its_exact_limit(self) -> None:
        """The committed table: each control carries its limit's sign and its limit verdict."""
        if not study.STUDY.artifact("properties.csv").exists():
            pytest.skip("the declared run has not committed its tables")
        table = pd.read_csv(study.STUDY.artifact("properties.csv"))
        for family, cell in gated("control"):
            rows = table.loc[(table["property"] == family) & (table["cell"] == cell)]
            assert len(rows) == 1, (family, cell)
            row = rows.iloc[0]
            limit_ = properties.EXACT_BIAS[(family, cell)]
            assert float(row["exact_bias"]) == pytest.approx(limit_, abs=1e-15)
            assert float(row["alternative_truth"]) == properties.CONTROL_TARGETS[cell]
            assert np.sign(float(row["bias"])) == np.sign(limit_), (family, cell)
            assert bool(row["alternative_bias_equivalent"]), (family, cell)
            assert bool(row["passed"]), (family, cell)


def fake_rows(offsets: dict[str, float], *, replicates: int = 400) -> pd.DataFrame:
    """Replication rows of the 16 gated cells on a fake table.

    Each positive's errors are centred on zero and each control's on its exact limit plus
    ``offsets[cell]`` SDs, with a unit-SD error; a control is far beyond the margin either way.
    """
    from tests.studies.evidence.properties import control_row

    rng = np.random.default_rng(20_261_129)
    noise = rng.standard_normal(replicates)
    noise = (noise - noise.mean()) / noise.std(ddof=1)
    sd_ = 0.0135
    rows = []
    for (family, cell), (_, regimen) in estimate_cells().items():
        if family not in properties.BIAS_FAMILIES:
            continue
        role = properties._role(family, cell)
        truth = law.truth(regimen)
        centre = 0.0
        if role == "control":
            centre = properties.EXACT_BIAS[(family, cell)] + offsets.get(cell, 0.0) * sd_
        for replicate, z in enumerate(noise):
            rows.append(
                control_row(
                    property_name=family,
                    cell=cell,
                    replicate=replicate,
                    n=properties.N,
                    requested=replicates,
                    truth=truth,
                    estimate=truth + centre + sd_ * float(z),
                    standard_error=1.0,
                    critical=properties.CRITICAL,
                    role=role,
                )
            )
    return pd.DataFrame(rows)


class TestTheControlVerdict:
    """The control-limit check is part of each control's published verdict and its rule."""

    @staticmethod
    def _judge(rows: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
        from tests.studies.evidence import property_failures as pf

        summary = properties.summarize_properties(rows)
        (rule,) = properties.PROPERTY_RULES
        ctx = pf.Context(record=study.STUDY, rows=rows, summary=summary)
        judged = summary.loc[summary["property"].isin(properties.BIAS_FAMILIES)].copy()
        judged["rule"] = [
            all(
                clause.read(ctx, row).passed
                for clause in rule.clauses
                if clause.target == "passed" and clause.applies(ctx, row)
            )
            for _, row in judged.iterrows()
        ]
        return summary, judged

    def test_every_control_on_its_limit_is_green(self) -> None:
        _, judged = self._judge(fake_rows({}))
        assert judged["passed"].all()
        assert (judged["passed"] == judged["rule"]).all()

    @pytest.mark.parametrize("offset", [0.6, -0.6, -6.1], ids=["over", "under", "wrong_sign"])
    def test_a_control_off_its_limit_publishes_red(
        self, offset: float, tmp_path: pathlib.Path
    ) -> None:
        """Discriminated, but off its limit: red in ``passed``, in the rule, and in the gate."""
        from tests.studies.mtp_study_tools import gating_findings

        control = gated("control")[0][1]
        summary, judged = self._judge(fake_rows({control: offset}))
        row = judged.loc[judged["cell"] == control].iloc[0]
        assert bool(row["bias_discriminated"])
        assert not bool(row["alternative_bias_equivalent"])
        assert not bool(row["passed"]) and not bool(row["property_passed"])
        assert (judged["passed"] == judged["rule"]).all()
        assert judged.loc[judged["cell"] != control, "passed"].all()
        (rule,) = properties.PROPERTY_RULES
        assert "limit equivalent" in {clause.name for clause in rule.clauses}
        assert property_verdicts.bias_role_rule(properties.BIAS_FAMILIES).clauses != rule.clauses
        # The published table reaches the gate: a fake record whose artifacts are this table.
        summary.to_csv(tmp_path / "properties.csv", index=False)
        pd.DataFrame(
            {
                "implementation": ["cleverly"],
                "scenario": ["LH"],
                "estimand": ["x"],
                "passed": [True],
            }
        ).to_csv(tmp_path / "performance-tests.csv", index=False)
        pd.DataFrame(columns=["passed", "se_comparable", "reference_valid"]).to_csv(
            tmp_path / "equivalence.csv", index=False
        )
        record = dataclasses.replace(study.STUDY, artifacts=tmp_path)
        assert gating_findings(record, GATED, truth_implementations=("cleverly",)) == [
            f"hazard_trim_necessity/{control} is a red gating row outside the calibration "
            "positives: a defect suspect"
        ]

    def test_the_equivalence_is_the_bias_interval_shifted_by_the_limit(self) -> None:
        """From the committed columns: ``bias_ci_* - exact_bias`` inside ``±bias_margin``."""
        control = gated("control")[0][1]
        summary, _ = self._judge(fake_rows({control: 0.6}))
        rows = summary.loc[summary["cell"].isin(properties.CONTROL_TARGETS)]
        for _, row in rows.iterrows():
            shifted = (
                float(row["bias_ci_lower"]) - float(row["exact_bias"]),
                float(row["bias_ci_upper"]) - float(row["exact_bias"]),
            )
            assert shifted == pytest.approx(
                (float(row["alternative_bias_ci_lower"]), float(row["alternative_bias_ci_upper"])),
                abs=1e-12,
            )
            assert float(row["bias_margin"]) == pytest.approx(
                float(row["alternative_bias_margin"]), abs=1e-15
            )
            inside = -row["bias_margin"] <= shifted[0] and shifted[1] <= row["bias_margin"]
            assert inside == bool(row["alternative_bias_equivalent"])
