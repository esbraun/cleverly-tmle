"""The ``ep-outcome-types`` declaration: laws, learners, cells, verdicts and design numbers (X159).

The laws are checked at a fixed point and against large draws; each declared wrong learner
against the truth plus its declared error, and (B)'s against the plug-in displacement the plan
computes; the replicate counts, signal floors, controls and 1/pi witnesses against the sizing
rule at the committed pilot; and the verdict code against synthetic rows.
"""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
import pytest
from scipy.special import expit, logit

from tests.studies import conditional_projection as projection
from tests.studies import ep_cate, ep_crr
from tests.studies import ep_outcome_types as study
from tests.studies import ep_outcome_types_pilot as pilot
from tests.studies import ep_outcome_types_properties as properties
from tests.studies.evidence import property_verdicts
from tests.studies.evidence.seeds import stream_seed

LAW = study.LAW_BY_LABEL
POINT = np.array([[0.3, -0.5, 0.8]])
A_RESCUE = "binary_d3_complex_limited"
C_RESCUE = "nonnegative_d3_complex_limited"


class TestTheLaws:
    def test_the_binary_d3_logits(self) -> None:
        w = POINT
        total, waves = w.sum(), w.sum() + np.sin(4 * w).sum()
        one, zero = study.binary_logits(LAW["binary_d3_simple_moderate"], w)
        assert zero[0] == pytest.approx(-0.3 + 0.3 * waves)
        assert one[0] - zero[0] == pytest.approx(study.TAU_SCALE * (0.5 + 0.8 * total))
        one, zero = study.binary_logits(LAW[A_RESCUE], w)
        assert one[0] - zero[0] == pytest.approx(study.TAU_SCALE * (0.5 + 0.8 * waves))

    @pytest.mark.parametrize("shape", ["simple", "complex"])
    def test_the_binary_d20_laws_read_ep_cates(self, shape: str) -> None:
        law, source = LAW[f"binary_d20_{shape}"], ep_cate.LAW_BY_LABEL[f"d20_{shape}"]
        w = study.covariates(law, 50, np.random.default_rng(1))
        one, zero = study.binary_logits(law, w)
        assert zero == pytest.approx(-0.3 + 0.3 * w.sum(axis=1) / math.sqrt(20))
        multiplier = study.D20_MULTIPLIER[shape]
        assert one - zero == pytest.approx(multiplier * (ep_cate.cate(source, w) - 1.0))
        assert study.propensity(law, w) == pytest.approx(ep_cate.propensity(source, w))

    def test_the_propensities_are_ep_crrs(self) -> None:
        for label in ("binary_d3_simple_moderate", "nonnegative_d3_simple_limited"):
            mirror = ep_crr.LAW_BY_LABEL[label.split("_", 1)[1]]
            assert study.propensity(LAW[label], POINT) == pytest.approx(
                ep_crr.propensity(mirror, POINT)
            )

    def test_the_nonnegative_means_and_log_crr(self) -> None:
        law = LAW[C_RESCUE]
        one, zero = study.arm_means(law, POINT)
        waves = POINT.sum() + np.sin(4 * POINT).sum()
        assert zero[0] == pytest.approx(10 * float(expit(-2.5 + 0.3 * waves)))
        assert math.log(one[0] / zero[0]) == pytest.approx(study.CRR_SCALE * (-1 + waves))

    @pytest.mark.parametrize(
        "label", [law.label for law in study.LAWS if law.outcome == "nonnegative"]
    )
    def test_no_beta_mean_cap_binds(self, label: str) -> None:
        # Plan section 3: the Beta mean mu / 0.95 stays at most about 0.75 on every (C) law.
        assert study.max_beta_mean(LAW[label]) < 0.76

    def test_a_binary_draw_reads_the_declared_means(self) -> None:
        law = LAW[A_RESCUE]
        frame = study.sample(law, 200_000, np.random.default_rng(4))
        treated = frame["A"] == 1
        w = frame.loc[treated, list(law.columns)].to_numpy()
        assert set(np.unique(frame["Y"])) == {0.0, 1.0}
        assert frame.loc[treated, "Y"].mean() == pytest.approx(
            float(np.mean(study.arm_means(law, w)[0])), abs=0.005
        )

    def test_a_nonnegative_draw_reads_the_declared_means(self) -> None:
        law = LAW[C_RESCUE]
        frame = study.sample(law, 400_000, np.random.default_rng(5))
        assert frame["Y"].min() >= 0.0 and frame["Y"].max() <= 10.0
        assert np.mean(frame["Y"] == 0.0) == pytest.approx(0.05, abs=0.002)
        for arm in (0, 1):
            rows = frame["A"] == arm
            w = frame.loc[rows, list(law.columns)].to_numpy()
            assert frame.loc[rows, "Y"].mean() == pytest.approx(
                float(np.mean(study.arm_means(law, w)[1 - arm])), rel=0.01
            )

    def test_the_continuous_draw_keeps_the_projection_means(self) -> None:
        frame = study.fixed_sample(400_000, np.random.default_rng(6))
        w = frame.loc[:, ["W1", "W2", "W3"]].to_numpy()
        a = frame["A"].to_numpy()
        mean = expit(projection.outcome_logit(w, a))
        assert np.mean(frame["Y"] - mean) == pytest.approx(0.0, abs=0.005)
        assert frame["Y"].min() >= study.FIXED_Q_BOUNDS[0]
        assert frame["Y"].max() <= study.FIXED_Q_BOUNDS[1]
        assert np.std(frame["Y"] - mean) == pytest.approx(1.0, abs=0.01)


class TestTheDeclaredLearners:
    def test_the_binary_offset_is_the_truth_off_by_the_declared_error(self) -> None:
        law = LAW[A_RESCUE]
        w = study.covariates(law, 50, np.random.default_rng(9))
        learner = study.OffsetClassifier().fit(np.column_stack([np.ones(50), w]), np.zeros(50))
        one, zero = study.binary_logits(law, w)
        for arm, expected in ((1.0, expit(one + 2.0 * (w.sum(1) ** 2 - 1))), (0.0, expit(zero))):
            design = np.column_stack([np.full(50, arm), w])
            assert learner.predict_proba(design)[:, 1] == pytest.approx(expected)

    def test_the_nonnegative_offset_stays_inside_the_bound(self) -> None:
        law = LAW[C_RESCUE]
        w = study.covariates(law, 2_000, np.random.default_rng(10))
        one, zero = (m / 10.0 for m in study.arm_means(law, w))
        learner = study.OffsetRegressor()
        treated = learner.predict(np.column_stack([np.ones(len(w)), w]))
        expected = 0.95 * expit(logit(one / 0.95) + study.OFFSET_C * (w.sum(1) ** 2 - 1))
        assert treated == pytest.approx(expected)
        assert treated.max() < 0.95
        assert learner.predict(np.column_stack([np.zeros(len(w)), w])) == pytest.approx(zero)
        # The sanity cell's learner, c = 0, is the true regression on the scaled outcome.
        exact = study.OffsetRegressor(c=0.0).predict(np.column_stack([np.ones(len(w)), w]))
        assert exact == pytest.approx(one)

    def test_the_offset_lies_mostly_outside_any_additive_model(self) -> None:
        draws = np.random.default_rng(11).uniform(-1, 1, (200_000, 3))
        error = study.offset_error(draws, 1.0)
        additive = np.column_stack(
            [np.ones(len(draws)), *(draws[:, [k]] ** p for k in range(3) for p in (1, 2, 3, 4))]
        )
        residual = error - additive @ np.linalg.lstsq(additive, error, rcond=None)[0]
        assert np.var(residual) > 0.7 * np.var(error)

    def test_the_fixed_rescue_moves_only_the_w3_slope(self) -> None:
        # Plan section 3 (B): the plug-in's W3 coefficient moves by 0.35 + 0.15 E[W3 sin(pi W3)]
        # / E[W3^2] = 0.35 + 0.45 / pi, and its intercept and W1 do not move.
        w, mass = projection._grid()
        shift = study.rescue_error(w, 1.0) - study.rescue_error(w, 0.0)
        phi = projection.design_matrix(w)
        beta = np.linalg.solve(phi.T @ (mass[:, None] * phi), phi.T @ (mass * shift))
        assert beta[0] == pytest.approx(0.0, abs=1e-12)
        assert beta[1] == pytest.approx(0.0, abs=1e-12)
        assert beta[2] == pytest.approx(0.35 + 0.45 / math.pi, abs=1e-9)
        learner = study.DeclaredRegressor()
        design = np.column_stack([np.ones(len(w)), w])
        lower, upper = study.FIXED_Q_BOUNDS
        predicted = lower + (upper - lower) * learner.predict(design)
        assert predicted == pytest.approx(
            expit(projection.outcome_logit(w, 1.0)) + study.rescue_error(w, 1.0)
        )


class TestTheDeclaration:
    def test_the_roles(self) -> None:
        for law in study.LAWS:
            large = study.oracle_cells(study.GROUP_BY_LABEL[study.group_label(law.label, 4_000)])
            assert large[f"{law.label}_4k__ep"] == "positive"
            for learner in law.rescue_learners:
                assert large[f"{law.label}_4k__ep_{learner}"] == "positive"
                assert large[f"{law.label}_4k__t_{learner}"] == "control"
            small = study.oracle_cells(study.GROUP_BY_LABEL[study.group_label(law.label, 1_000)])
            assert set(small.values()) == {study.DIAGNOSTIC}
        assert [law.label for law in study.LAWS if law.rescue] == [A_RESCUE, C_RESCUE]
        assert LAW[A_RESCUE].rescue_learners == ("offset",)
        assert LAW[C_RESCUE].rescue_learners == ("offset", "misspecified")
        roles = study.fixed_roles()
        assert roles["continuous_fixed_4k_plug_in_W3"] == (study.BIAS, "control")
        assert roles["continuous_fixed_4k_plug_in_W1"] == (study.DIAGNOSTIC, study.DIAGNOSTIC)
        for term in ("intercept", "W1", "W3"):
            assert roles[f"continuous_fixed_4k_{term}"] == (study.BIAS, "positive")
            assert roles[f"continuous_fixed_4k_rescue_{term}"] == (study.BIAS, "positive")

    def test_the_hessian_check_is_cs_only(self) -> None:
        for group in study.GROUPS:
            has = bool(study.hessian_cells(group))
            assert has == (group.kind != "fixed" and LAW[group.law].outcome == "nonnegative")

    def test_the_two_thousand_row_groups_are_descriptive(self) -> None:
        middle = [group for group in study.GROUPS if group.n == 2_000]
        assert len(middle) == 8
        for group in middle:
            assert group.kind == "descriptive"
            assert group.replicates == study.DESCRIPTIVE_REPLICATES

    def test_the_offset_growth_is_reported(self) -> None:
        assert {
            f"{A_RESCUE}__ep_offset_growth",
            f"{C_RESCUE}__ep_offset_growth",
        } == study.REPORTED_GROWTH_CELLS

    def test_the_margins_are_the_plans(self) -> None:
        assert math.isclose(study.RESCUE_MARGIN, math.log(1.5))
        assert math.isclose(study.THM5_MARGIN, math.log(1.5))
        assert math.isclose(study.GROWTH_MARGIN, math.log(1.25))

    def test_the_streams_and_seeds_are_disjoint(self) -> None:
        seeds = {
            stream_seed(study.STUDY, stream, group.label, r)
            for stream in (properties.STREAM, pilot.STREAM)
            for group in study.GROUPS
            for r in range(3)
        }
        seeds |= {stream_seed(study.STUDY, "ise_points", law.label) for law in study.LAWS}
        seeds |= {stream_seed(study.STUDY, "signal_points", law.label) for law in study.LAWS}
        seeds |= {
            stream_seed(study.STUDY, "floor_pilot", law.label, 4_000, r)
            for law in study.LAWS
            for r in range(3)
        }
        assert len(seeds) == 2 * len(study.GROUPS) * 3 + 2 * len(study.LAWS) + 3 * len(study.LAWS)
        others = {
            ep_cate.SEED,
            ep_cate.RESAMPLING_SEED,
            ep_crr.SEED,
            ep_crr.RESAMPLING_SEED,
            projection.SEED,
            projection.RESAMPLING_SEED,
        }
        assert {study.SEED, study.RESAMPLING_SEED}.isdisjoint(others)
        assert study.SEED != study.RESAMPLING_SEED

    def test_no_comparator(self) -> None:
        assert study.STUDY.reference is None


class TestTheDesignNumbers:
    @pytest.fixture(scope="class")
    def numbers(self) -> dict:
        return study.design_numbers()

    @pytest.mark.parametrize("label", [law.label for law in study.LAWS])
    def test_the_declared_r_is_the_sizing_rules(self, numbers: dict, label: str) -> None:
        row = numbers["laws"][label]
        assert study.REPLICATES[label] == row["replicates"]
        assert row["powered"], label
        assert row["product"] >= study.LAW_TARGET, label

    def test_the_fixed_r_is_the_sizing_rules(self, numbers: dict) -> None:
        fixed = numbers["fixed"]
        assert fixed["replicates"] == study.FIXED_REPLICATES
        assert fixed["powered"]
        assert fixed["product"] >= study.LAW_TARGET

    def test_every_witness_is_detected(self, numbers: dict) -> None:
        for label in (A_RESCUE, C_RESCUE):
            assert numbers["laws"][label]["mutation_detected"] > 0.99, label
        assert numbers["fixed"]["mutation_detected"] > 0.99

    @pytest.mark.parametrize("label", [law.label for law in study.LAWS])
    def test_the_signal_floor(self, numbers: dict, label: str) -> None:
        floor = study.SIGNAL_FLOOR if LAW[label].dimension == 3 else study.SIGNAL_FLOOR_D20
        assert numbers["signal"][label]["lower"] >= floor
        assert study.floor_rows()[label]["draws"] == study.FLOOR_DRAWS

    def test_ep_with_the_true_regression_reads_at_the_oracle(self) -> None:
        # Plan section 3 (C): the c = 0 sanity cell.  With mu exact, EP's log ISE ratio against
        # the oracle lies within +-log 1.5 at 4,000: the plug-in of the true regression carries
        # no pseudo-outcome noise, so it may sit below the oracle, and a broken rescue fit
        # would read far outside.
        row = study.pilot_rows()[(study.group_label(C_RESCUE, 4_000), "ep_offset_c0")]
        assert abs(row["mean"]) < math.log(1.5)

    def test_the_oracle_hessian_stays_within_the_failure_bound(self, numbers: dict) -> None:
        hessian = numbers["hessian"]
        assert hessian["pilot"]["failures"] == 0
        assert hessian["family_pass"] > 0.999
        assert hessian["family_pass_upper"] > 0.99

    def test_the_pilot_ran_the_declared_replicates(self) -> None:
        rows = study.pilot_rows()
        for law in study.LAWS:
            for n in law.gated_n:
                key = (study.group_label(law.label, n), "ep")
                assert rows[key]["replicates"] == pilot.REPLICATES, key
        assert rows[(study.FIXED_LABEL, "ep_W3")]["replicates"] == pilot.FIXED_REPLICATES


def synthetic_rows(ep_mean: float, control_mean: float, *, non_pd: int = 0) -> pd.DataFrame:
    """Rows of every declared cell, with the gated means given.

    ``non_pd`` replicates of ``nonnegative_d3_complex_limited_4k`` read a non-PD oracle Hessian
    and their EP ratios are set far above the margin, so only their exclusion keeps them green.
    (B)'s positive bias rows sit at the truth and its control ``control_mean`` above it.
    """
    rng = np.random.default_rng(8)
    rows = []
    roles = study.fixed_roles()
    for group in study.GROUPS:
        oracle_roles = {} if group.kind == "fixed" else study.oracle_cells(group)
        for family, cells in study.group_cells(group).items():
            for cell in cells:
                role = (
                    roles[cell][1]
                    if group.kind == "fixed"
                    else oracle_roles.get(cell, property_verdicts.DIAGNOSTIC_ROLE)
                )
                for r in range(group.replicates):
                    bad = group.label == f"{C_RESCUE}_4k" and r < non_pd
                    noise = 0.1 * rng.standard_normal()
                    if family == study.HESSIAN:
                        value = 0.0 if bad else 1.0
                    elif family == study.BIAS:
                        value = (0.1 * control_mean if role == "control" else 0.0) + noise
                    elif role == "control":
                        value = control_mean + noise
                    elif role == "positive" or cell.endswith(
                        ("__ep", "__ep_offset", "__ep_misspecified")
                    ):
                        value = 10.0 if bad else ep_mean + noise
                    else:
                        value = noise
                    rows.append(
                        {
                            "property": family,
                            "cell": cell,
                            "role": role,
                            "replicate": r,
                            "n": group.n,
                            "requested_replicates": group.replicates,
                            "failed_replicates": 0,
                            "truth": 0.0,
                            "estimate": value,
                            "std_error": 1.0,
                            "covered": 1,
                            "rejected": 0,
                        }
                    )
    return pd.DataFrame(rows)


class TestTheVerdicts:
    def failed(self, rows: pd.DataFrame) -> set[str]:
        summary = properties.summarize_properties(rows)
        return set(summary.loc[~summary["passed"].astype(bool), "cell"])

    def test_good_rows_pass(self) -> None:
        summary = properties.summarize_properties(synthetic_rows(0.05, 2.0))
        assert summary["passed"].astype(bool).all()
        growth = summary.loc[summary["cell"].str.endswith("_growth")]
        assert len(growth) == len(study.growth_rows())

    def test_an_ep_above_the_margin_fails(self) -> None:
        failed = self.failed(synthetic_rows(0.6, 2.0))
        for law in study.LAWS:
            assert f"{law.label}_4k__ep" in failed
        assert f"{A_RESCUE}_4k__ep_offset" in failed
        assert f"{C_RESCUE}_4k__ep_misspecified" in failed

    def test_a_control_that_does_not_detect_fails(self) -> None:
        assert self.failed(synthetic_rows(0.05, 0.2)) == {
            f"{A_RESCUE}_4k__t_offset",
            f"{C_RESCUE}_4k__t_offset",
            f"{C_RESCUE}_4k__t_misspecified",
            "continuous_fixed_4k_plug_in_W3",
        }

    def test_the_offset_growth_is_reported_not_gated(self) -> None:
        rows = synthetic_rows(0.05, 2.0)
        small = rows["cell"].isin(
            [
                f"{A_RESCUE}_1k__ep_offset",
                f"{C_RESCUE}_1k__ep_offset",
                f"{C_RESCUE}_1k__ep_misspecified",
            ]
        )
        rows.loc[small, "estimate"] -= 0.35
        summary = properties.summarize_properties(rows)
        failed = set(summary.loc[~summary["passed"].astype(bool), "cell"])
        assert failed == {f"{C_RESCUE}__ep_misspecified_growth"}

    def test_a_fixed_bias_off_the_truth_fails(self) -> None:
        rows = synthetic_rows(0.05, 2.0)
        rows.loc[rows["cell"] == "continuous_fixed_4k_rescue_W3", "estimate"] += 0.05
        assert self.failed(rows) == {"continuous_fixed_4k_rescue_W3"}

    def test_non_pd_replicates_are_excluded_within_the_bound(self) -> None:
        allowed = math.floor(study.FAILURE_BOUND * study.REPLICATES[C_RESCUE])
        assert not self.failed(synthetic_rows(0.05, 2.0, non_pd=allowed))

    def test_more_non_pd_replicates_than_the_bound_turn_the_group_red(self) -> None:
        allowed = math.floor(study.FAILURE_BOUND * study.REPLICATES[C_RESCUE])
        failed = self.failed(synthetic_rows(0.05, 2.0, non_pd=allowed + 1))
        assert f"{C_RESCUE}_4k__ep" in failed
        assert f"{C_RESCUE}__ep_growth" in failed
