"""The declared design of ``adaptive-iptw-regime-missing-crossfit`` (X81 (b), plan 5.2).

The test fits no estimator.  It reads the population model of the gate's design test
(:mod:`tests.unit._adaptive_iptw_study_support`) and computes what the study declares: the
predicted bias of every row, the untargeted displacement of the necessity row and its control's
standardized bias, every pass probability, the replication count, the mechanism range and the
budget.  The study module carries the results as constants, and this test fails when one
differs from the computation.

**The cross-fitted spec.**  The population model has no folds.  It is the limit of the fit, and
cross-fitting moves neither limit: the rule-aligned perturbation reads the *declared* ``n``, so
a fold's learner, trained on the rows outside one or two folds, converges to the same perturbed
mechanism as the in-sample learner, and the reduced regression's limit is the regression on
that mechanism.  So to first order the cross-fitted spec of fit (ii) is the in-sample ``rm``
spec at the study's ``n``.  The cross-fitted displacement the design review measured is lower,
1.073 ± 0.027 against 1.110 (the Jensen term of the held-out ``1/g``), and the model's
untargeted SD and paired variance treat ``g`` as fixed, so they are upper bounds.  The sizing
rule reads the measured displacement beside the model's paired variance, and
:class:`TestNecessity` reads the model beside the measured values
(:data:`~tests.studies.adaptive_iptw_regime_missing_crossfit.MEASURED_DISPLACEMENT`).  The
saturated factor learners of fit (i) and of law MA converge to the law, where the loop starts at
its fixed point, so their ``b`` is 0 exactly.
"""

from __future__ import annotations

import functools
import math

import pandas as pd
import pytest
from scipy.stats import norm

from tests.studies import adaptive_iptw_regime_missing_crossfit as study
from tests.studies import adaptive_iptw_regime_missing_crossfit_properties as properties
from tests.studies import canonical_adaptive_iptw as gate
from tests.studies import mar_arm_indexed_laws as mar
from tests.studies.evidence.registry import registered
from tests.unit import _adaptive_iptw_study_support as support

pytestmark = pytest.mark.xdist_group("adaptive_iptw_regime_missing_crossfit_design")

#: The per-row targets: a positive row passes, and a control fails, with probability 0.90; the
#: verdict rows together pass with 0.95, and the displacement reaches its floor with 0.95.
ROW_TARGET = 0.90
FAMILY_TARGET = 0.95
STRICT_TARGET = 0.95
#: The largest replication count the sizing rule may return.
R_CAP = 1_600
#: The project's floor for a primary.
PRIMARY_FLOOR = 1_000
#: The plan's reading of the population model at the plan's base (``necessity_table()`` on
#: ``specs()["rm"]``): the first-order displacement, 1.110 targeted SDs, and the known-weights
#: untargeted SD ratio, 1.235, an upper bound.
PLAN_DISPLACEMENT = 1.110
PLAN_RATIO = 1.235


@functools.cache
def rm_spec() -> support.Population:
    """Fit (ii)'s limit at the study's ``n``: the rule-aligned perturbation of law C ``l1``."""
    return support.build_rm(study.N_RM, mar, gate.DEGREE["rm"], gate.RM_RULE, gate.RM_TILT)


@functools.cache
def necessity() -> dict[str, float]:
    """The necessity row of fit (ii): the displacement, the targeted ``b`` and the SD ratio."""
    (label,) = study.NECESSITY_LABELS
    _, _, key, _ = study.NECESSITY_LABELS[label]
    population = rm_spec()
    result = population.key_bias(key, study.N_RM)
    ratio = population.untargeted_sd(key) / population.key_sd(key)
    displacement = abs(float(result["untargeted"]))
    return {
        "untargeted": float(result["untargeted"]),
        "displacement": displacement,
        "targeted_b": float(result["b"]),
        "ratio": ratio,
        "control_b": displacement / ratio,
        "model_variance": float(population.paired_variance(key)),
    }


def predicted_b(reader: gate.Reader) -> float:
    """``b`` of a row that reads a standardized bias."""
    if reader.fit == "rm_cf_perturbed":
        return necessity()["targeted_b"] if reader.kind == "estimate" else necessity()["control_b"]
    # The saturated factor learners: their limit is the law.
    return 0.0


def verdict_rows() -> list[gate.Reader]:
    """Every row whose verdict reads a standardized bias, the targeted necessity row included."""
    return [r for r in study.READERS if r.kind == "estimate"]


def row_probability(reader: gate.Reader, replicates: int) -> float:
    b = predicted_b(reader)
    if reader.role == "control":
        return support.control_fail_probability(abs(b), replicates)
    return support.bias_pass_probability(b, replicates)


def displacement_probability(replicates: int) -> float:
    """The chance the paired displacement reaches the floor: a lower bound.

    It reads the measured cross-fitted displacement beside the model's paired variance, an upper
    bound of the measured one.
    """
    return support.displacement_pass_probability(
        study.MEASURED_DISPLACEMENT,
        necessity()["model_variance"],
        replicates,
        floor=study.NECESSITY_THRESHOLD,
    )


def _estimate_sd(displacement: float, replicates: int) -> float:
    """The SD of a displacement estimate at the measured paired variance."""
    return math.sqrt((study.MEASURED_PAIRED_VARIANCE + displacement**2 / 2.0) / replicates)


def predictive_red_probability(replicates: int) -> float:
    """The chance of a red displacement with no defect, carrying the SE of the prediction."""
    displacement = study.MEASURED_DISPLACEMENT
    spread = math.hypot(_estimate_sd(displacement, replicates), study.MEASURED_DISPLACEMENT_SE)
    return float(norm.cdf((study.NECESSITY_THRESHOLD - displacement) / spread))


def prediction_lower_bound() -> float:
    """The one-sided 95% lower bound of the measured displacement."""
    return study.MEASURED_DISPLACEMENT - float(norm.ppf(0.95)) * study.MEASURED_DISPLACEMENT_SE


def family_probability(replicates: int) -> float:
    return math.prod(row_probability(r, replicates) for r in verdict_rows())


def passes(replicates: int) -> bool:
    rows = all(row_probability(r, replicates) >= ROW_TARGET for r in study.READERS)
    return (
        rows
        and family_probability(replicates) >= FAMILY_TARGET
        and displacement_probability(replicates) >= STRICT_TARGET
    )


def sized_replicates() -> int:
    """The smallest multiple of ``R_STEP`` that passes every row, the family and the floor."""
    for replicates in range(study.R_STEP, R_CAP + 1, study.R_STEP):
        if passes(replicates):
            return replicates
    raise AssertionError(f"no replication count up to {R_CAP} passes the study's rows")


#: The replications of the gate run whose in-sample ``rm_d`` reading the declaration used
#: (``R_RAISED["rm"]`` then; the gate has since been re-run at its family-wise sizes).
GATE_INSAMPLE_REPLICATES = 800


class TestTheRecord:
    def test_the_study_is_registered_after_its_declared_run(self) -> None:
        """Registration came with the declared run's artifacts."""
        assert (study.STUDY.artifacts / "manifest.json").exists()
        assert study.SLUG in {record.slug for record in registered()}

    def test_the_declared_reading_holds(self) -> None:
        """Every committed verdict meets the reading that licenses the two rows.

        The primary and every positive row pass, and the untargeted control fails as designed:
        its displacement reaches the floor and its bias interval leaves the margin.
        """
        performance = pd.read_csv(study.STUDY.artifacts / "performance-tests.csv")
        assert set(performance["estimand"]) == set(study.RM_KEYS)
        assert performance["passed"].all()
        table = pd.read_csv(study.STUDY.artifacts / "properties.csv")
        cells = {(row.property, row.cell): row for row in table.itertuples(index=False)}
        assert set(cells) == {
            (family, cell) for family, names in study.PROPERTY_CELLS.items() for cell in names
        }
        assert table["passed"].all()
        for (_, cell), row in cells.items():
            assert row.bias_equivalent == (row.role == "positive"), cell
        control = cells["targeting_necessity", "rm_cf_d__untargeted"]
        assert control.role == "control"
        assert control.bias_discriminated
        assert control.untargeted_displacement >= study.NECESSITY_THRESHOLD

    def test_the_rows_cite_the_study_and_its_positive_cells(self) -> None:
        from cleverly._support import registered_rows

        rows = {row.id: row for row in registered_rows() if row.evidence == (study.SLUG,)}
        assert set(rows) == {
            "AI.points_regime_missing.cross_fit",
            "AI.points_regime_missing_treatment.cross_fit",
        }
        positive = {
            f"{reader.family}/{reader.cell}"
            for reader in study.READERS
            if reader.role == "positive"
        }
        cited = {cell for row in rows.values() for cell in row.cells}
        assert cited == positive

    def test_the_record_lists_every_study_specific_module_before_the_run(self) -> None:
        """The run's manifest hashes exactly ``modules``, so a missing one cannot be added later.

        ``test_study_provenance`` checks a registered study's manifest; this is the same set
        read before the run, while a missing module still costs nothing.
        """
        from tests.unit.test_study_provenance import _required_from

        record = study.STUDY
        required = _required_from(record.runner_module, record.properties_module)
        assert "tests/studies/adaptive_iptw_properties.py" in required
        assert required <= set(record.modules), sorted(required - set(record.modules))

    def test_the_differential_reads_the_committed_rows(self) -> None:
        """With a committed run, the job reads the study's rows and no synthetic rows."""
        from tests.canonical import property_differential
        from tests.unit.test_method_evidence import UNCOMMITTED_MODULES

        assert study.SLUG in property_differential.SUBJECTS
        assert properties.__name__ not in property_differential.SYNTHETIC_MODULES
        assert properties.__name__ not in UNCOMMITTED_MODULES

    def test_each_clause_the_module_uses_has_a_witness_in_the_binding_table(self) -> None:
        from tests.canonical import property_differential

        judged = property_differential.judge(study.SLUG, "none")
        assert judged.wrong.empty, judged.wrong.to_string()
        bound = property_differential._pairs(property_differential.read_bindings(), study.SLUG)
        reasoned = property_differential._pairs(property_differential.read_reasons(), study.SLUG)
        assert sorted(judged.used - bound - reasoned) == []
        bindings = property_differential.read_bindings()
        assert properties.__name__ not in set(bindings["subject"])
        assert set(bindings.loc[bindings["subject"] == study.SLUG, "clause"]) == {
            "bias equivalent",
            "bias discriminated",
            "least displacement over labels",
        }

    def test_the_cells_are_the_plan_cells(self) -> None:
        assert study.PROPERTY_CELLS == {
            "bias": (
                "ey_d__regime_missing_crossfit",
                "ey_s__regime_missing_crossfit",
                "ate_s_vs_d__regime_missing_crossfit",
                "ey_d__regime_missing_treatment_crossfit",
            ),
            "targeting_necessity": ("rm_cf_d__targeted", "rm_cf_d__untargeted"),
        }
        roles = {f"{r.family}/{r.cell}": r.role for r in study.READERS}
        assert roles.pop("targeting_necessity/rm_cf_d__untargeted") == "control"
        assert set(roles.values()) == {"positive"}
        assert {cell.cell for cell in properties.declared_cells()} == {
            r.cell for r in study.READERS
        }

    def test_the_primary_is_point_only_and_at_the_floor(self) -> None:
        record = study.STUDY
        assert record.point_only_scenarios == frozenset(record.scenarios)
        assert record.replicates >= PRIMARY_FLOOR
        assert record.reference is None and record.publication_policy == "reporting"
        for _ in study.RM_KEYS:
            assert support.bias_pass_probability(0.0, record.replicates) >= ROW_TARGET

    def test_the_sizes_are_the_gate_sibling_scenes_and_every_fit_is_cross_fitted(self) -> None:
        """``N_MA_CF`` is sized by the gate's identifiability item on the same factor fits."""
        assert study.SCENES["rm_crossfit"].n == gate.N_RM == 3_000
        assert study.SCENES["ma_regime_crossfit"].n == gate.N_MA_CF == 7_000
        for scene in study.SCENES.values():
            assert scene.replicates == study.R_SCENE
        assert gate.N_FOLDS == 10

    def test_the_streams_are_the_study_s_own(self) -> None:
        assert study.SEED != gate.SEED
        for scene in study.SCENES:
            assert properties._sample_seed(scene, 0) != properties._fit_seed(scene, 0)
        # Two scenes share no draw.
        rm = {properties._sample_seed("rm_crossfit", r) for r in range(50)}
        ma = {properties._sample_seed("ma_regime_crossfit", r) for r in range(50)}
        assert not rm & ma


class TestNecessity:
    def test_the_population_reproduces_the_plan_reading(self) -> None:
        """The model's first-order displacement and its bounds, not the cross-fitted truth."""
        row = necessity()
        assert row["displacement"] == pytest.approx(PLAN_DISPLACEMENT, abs=0.005)
        assert row["ratio"] == pytest.approx(PLAN_RATIO, abs=0.005)
        # 0.899 comes from the first-order 1.110, so it is not a clean lower bound of the
        # control's b; the consistent bound 0.869 (measured displacement over the model ratio)
        # fails with the same probability, below.
        assert row["control_b"] == pytest.approx(0.899, abs=0.005)
        consistent = study.MEASURED_DISPLACEMENT / row["ratio"]
        assert consistent == pytest.approx(0.869, abs=0.005)
        assert support.control_fail_probability(consistent, study.R_SCENE) >= 0.999
        assert abs(row["targeted_b"]) < 1e-9

    def test_the_model_sd_ratio_and_paired_variance_bound_the_measured_ones(self) -> None:
        """``untargeted_sd`` treats ``g`` as fixed; the measured ratio and variance are smaller.

        So the model's control ``b`` is a lower bound of the measured one (about 1.13), and its
        paired variance makes the displacement's pass probability conservative.
        """
        row = necessity()
        assert row["ratio"] > study.MEASURED_SD_RATIO
        assert row["model_variance"] > study.MEASURED_PAIRED_VARIANCE
        assert row["control_b"] < study.MEASURED_DISPLACEMENT / study.MEASURED_SD_RATIO

    def test_the_measured_displacement_reaches_the_floor(self) -> None:
        """At the measured 1.07 and paired variance the floor holds with 0.997 at ``R_SCENE``."""
        measured = support.displacement_pass_probability(
            study.MEASURED_DISPLACEMENT,
            study.MEASURED_PAIRED_VARIANCE,
            study.R_SCENE,
            floor=study.NECESSITY_THRESHOLD,
        )
        assert measured >= STRICT_TARGET
        assert measured == pytest.approx(0.997, abs=0.001)
        control_b = study.MEASURED_DISPLACEMENT / study.MEASURED_SD_RATIO
        assert support.control_fail_probability(control_b, study.R_SCENE) >= 0.999

    def test_the_measured_displacement_and_its_se_are_the_probe_s(self) -> None:
        """1.073 ± 0.027: the probe's ratio times the gate's in-sample reading, delta method."""
        scale = study.GATE_INSAMPLE_DISPLACEMENT
        scale_se = math.sqrt(
            (study.GATE_INSAMPLE_PAIRED_VARIANCE + scale**2 / 2.0) / GATE_INSAMPLE_REPLICATES
        )
        ratio = study.MEASURED_RATIO
        se = math.hypot(ratio * scale_se, scale * study.MEASURED_RATIO_SE)
        assert ratio * scale == pytest.approx(study.MEASURED_DISPLACEMENT, abs=0.001)
        assert se == pytest.approx(study.MEASURED_DISPLACEMENT_SE, abs=0.001)
        assert prediction_lower_bound() == pytest.approx(1.028, abs=0.001)

    def test_the_predictive_red_probability_is_about_three_percent(self) -> None:
        """With the prediction's SE, a red with no defect has probability 0.028, not 0.003."""
        assert predictive_red_probability(study.R_SCENE) == pytest.approx(0.028, abs=0.001)
        assert 1.0 - predictive_red_probability(study.R_SCENE) >= STRICT_TARGET
        point = 1.0 - support.displacement_pass_probability(
            study.MEASURED_DISPLACEMENT,
            study.MEASURED_PAIRED_VARIANCE,
            study.R_SCENE,
            floor=study.NECESSITY_THRESHOLD,
        )
        assert point == pytest.approx(0.003, abs=0.001)

    def test_a_red_s_interval_excludes_the_point_prediction_only(self) -> None:
        """The 99% upper end of an estimate rises with it, so its value at the floor bounds every
        red's: it lies below the point prediction, and above the prediction's lower bound.
        """
        floor = study.NECESSITY_THRESHOLD
        upper = floor + float(norm.ppf(0.995)) * _estimate_sd(floor, study.R_SCENE)
        assert upper == pytest.approx(1.065, abs=0.001)
        assert upper < study.MEASURED_DISPLACEMENT
        assert upper > prediction_lower_bound()

    def test_a_red_displacement_stays_a_defect_suspect(self) -> None:
        """The strict reading, chosen over a diagnose-first clause (``RED_READING["necessity"]``).

        A clause excusing a red whose 99% interval reaches the prediction's lower bound would
        excuse every red reading in ``[low, 1)``.  A defect that removes a tenth of the
        displacement (one of the ten folds without the perturbation) reads there with
        probability 0.41, against the at most 0.028 false-suspect rate the clause would save, so the
        strict reading's cost is a diagnosis 3% of the time and the clause's a missed defect.
        """
        z = float(norm.ppf(0.995))
        bound = prediction_lower_bound()
        replicates = study.R_SCENE
        # The smallest red reading whose interval reaches the bound, by bisection.
        low, high = 0.8, study.NECESSITY_THRESHOLD
        for _ in range(60):
            mid = (low + high) / 2.0
            low, high = (
                (low, mid) if mid + z * _estimate_sd(mid, replicates) >= bound else (mid, high)
            )
        assert high == pytest.approx(0.966, abs=0.001)
        defect = 0.9 * study.MEASURED_DISPLACEMENT
        sd = _estimate_sd(defect, replicates)
        excused = norm.cdf((study.NECESSITY_THRESHOLD - defect) / sd) - norm.cdf(
            (high - defect) / sd
        )
        assert excused == pytest.approx(0.41, abs=0.01)
        assert excused > 10 * predictive_red_probability(replicates)
        reading = study.RED_READING["necessity"]
        assert "never a finite-sample red" in reading
        assert "about 0.03" in reading and "1.073 +/- 0.027" in reading
        assert "never an owner row" in reading
        assert "diagnosed on paired arms with fresh seeds" in reading
        # A design red reruns on a changed law, not on more replications or a lower floor.
        assert "changes only the law's perturbation" in reading
        assert "the floor and R fixed" in reading

    def test_the_untargeted_error_has_the_perturbation_s_sign(self) -> None:
        """The perturbation raises the rule arm's fitted probability, so the mean falls.

        The control verdict is two-sided, so a sign error would still fail the control; this
        pins the direction (the design review measured -0.0206 per draw).
        """
        assert necessity()["untargeted"] < 0.0

    def test_the_displacement_and_the_control_reach_their_floors(self) -> None:
        row = necessity()
        assert row["displacement"] >= study.NECESSITY_THRESHOLD
        assert displacement_probability(study.R_SCENE) == pytest.approx(0.978, abs=0.001)
        assert displacement_probability(study.R_SCENE) >= STRICT_TARGET
        # The sizing rule reads the measured value, below the first-order one.
        assert row["displacement"] > study.MEASURED_DISPLACEMENT
        assert support.control_fail_probability(row["control_b"], study.R_SCENE) >= 0.999

    def test_a_targeting_step_that_moved_nothing_would_be_found(self) -> None:
        """Nonzero witness: the untargeted value sits a full SD off, the targeted one does not."""
        row = necessity()
        assert abs(row["targeted_b"]) < 0.25 * row["displacement"]


class TestSizing:
    def test_r_scene_is_the_smallest_count_the_rule_gives(self) -> None:
        assert sized_replicates() == study.R_SCENE

    def test_one_step_less_fails_the_family(self) -> None:
        """At 400 each row passes with about 0.985 and the five rows together with 0.926."""
        smaller = study.R_SCENE - study.R_STEP
        assert family_probability(smaller) < FAMILY_TARGET
        assert family_probability(study.R_SCENE) >= 0.999

    def test_one_step_less_fails_the_displacement_floor(self) -> None:
        """At 400 the displacement reaches its floor with 0.923, so the floor also needs 800."""
        smaller = study.R_SCENE - study.R_STEP
        assert displacement_probability(smaller) == pytest.approx(0.923, abs=0.001)
        assert displacement_probability(smaller) < STRICT_TARGET

    def test_the_budget_is_one_and_a_half_times_the_work(self) -> None:
        seconds = study.FIT_SECONDS
        work = sum(
            scene.replicates * sum(seconds[fit] for fit in scene.fits)
            for scene in study.SCENES.values()
        )
        work += study.PRIMARY_REPLICATES * seconds["rm_cf"]
        assert math.ceil(15 * work / 3600) / 10 == study.BUDGET_CPU_HOURS


class TestBounds:
    def test_every_term_of_fit_ii_stays_strictly_inside_the_bounds(self) -> None:
        low, high = gate.G_BOUNDS
        for term in rm_spec().terms:
            smallest, largest = rm_spec().mechanism_range(term)
            assert low < smallest and largest < high, (term, smallest, largest)
