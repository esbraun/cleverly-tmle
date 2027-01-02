"""X54 (l): each estimate's own few-cluster floor (plan rev 5, section 4, tests 1-6, 8 and 9).

A floor-family fit reads each estimate's status at the floor of its kind
(:data:`~cleverly._inference_status.POINT_ESTIMAND_FLOORS`,
:data:`~cleverly._inference_status.LONGITUDINAL_ESTIMAND_FLOORS`), or at 40 under
``unmeasured_estimand_plugin`` when no study sets its floor, with the reason. The tests patch the
tables to known floors, so a lookup that falls back to a default, a dropped reason or a
misclassified kind each fails. Test 7, the snapshot, is ``test_estimand_floor_snapshot.py``.
"""

from __future__ import annotations

import importlib
import warnings
from dataclasses import dataclass, field, replace
from types import MappingProxyType, SimpleNamespace
from typing import Any
from unittest import mock

import numpy as np
import pandas as pd
import pytest
from scipy.special import expit

from cleverly import _inference_status, _model_scope
from cleverly._inference_status import (
    CROSS_FITTED_LTMLE_DESIGN,
    FEW_CLUSTER_ESTIMAND_STATUS,
    FEW_CLUSTER_THRESHOLD,
    IN_SAMPLE_LTMLE_DESIGN,
    LONGITUDINAL_ESTIMAND_KINDS,
    POINT_ESTIMAND_KINDS,
    STATUS_RECORDS,
    UNMEASURED_ESTIMAND_STATUS,
    UNMEASURED_REASONS,
    PanelDesign,
)
from cleverly.data.known_mechanism import KnownNodeMechanisms
from cleverly.estimators import TMLE
from cleverly.estimators._estimand_kinds import (
    PointModelScope,
    point_estimand_kind,
    point_model_scope,
)
from cleverly.inference.cluster import follow_share
from cleverly.interventions import (
    Incremental,
    RiskRatioTilt,
    Rule,
    Shift,
    Static,
    Stochastic,
)
from cleverly.longitudinal import DynamicRegimen, Regimen
from cleverly.longitudinal import estimator as longitudinal_estimator_module
from cleverly.longitudinal._estimand_kinds import (
    FloorScope,
    contrast_kind,
    measured_cumulative_bounds,
    panel_design,
    policy_magnitude,
    regimen_kind,
)
from tests.studies import clustered_panel_laws as law
from tests.studies import few_cluster_floor
from tests.studies import few_cluster_floor_ltmle as xl
from tests.studies import few_cluster_floor_tmle as source
from tests.studies import few_cluster_longitudinal_designs as designs
from tests.studies import few_cluster_longitudinal_msm as working_models
from tests.studies.clustered_crossfit_ltmle import ID, NODES
from tests.studies.evidence.properties import within_cluster_df

pytestmark = pytest.mark.xdist_group("estimand_floors")

DERIVED = "derived after the fit"
#: The reason of a coefficient whose model the point study did not run.
OUTSIDE_MODEL = "outside the measured magnitudes"


# --------------------------------------------------------------------------- fits


def point_fit(fit: str, clusters: int, **options: Any) -> Any:
    """A point fit of the registered equal-cluster law at ``clusters``."""
    frame = source.draw("equal10", clusters, 5)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return source.point_result(fit, frame, clusters, **options)


BINARY = ("ate", "ey0", "ey1", "att", "atc", "rr", "or")


def ltmle_fit(clusters: int, *, regimens: dict[str, Any] | None = None, **overrides: Any) -> Any:
    """Cross-fitted ``LTMLE`` on its measured design (two binary nodes, censoring).

    The study's fits return the true mechanism through a learner, without truncation. The package
    reads that as an estimated mechanism, so the fixture takes the default bound."""
    frame, _ = xl.draw("equal40", clusters, 11)
    estimator = xl.subject(clusters, **{"g_bounds": "auto", **overrides})
    if regimens is not None:
        estimator.regimens = regimens
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return estimator.fit(frame, outcome="Y", id=ID, **NODES)


@pytest.fixture(autouse=True)
def mechanism_tables(monkeypatch: pytest.MonkeyPatch) -> None:
    """The point tables these mechanism tests are written on: the in-sample and stacked
    contrast floors of 6, the arm-mean entries of part (k) alone and no magnitude bounds, so the fixtures at 8 clusters sit
    above the fit floor and every other kind has no entry until a test ships one. The
    registered values are held to their study by ``test_few_cluster_point_estimands_design``."""
    from cleverly.estimators import _estimand_kinds

    monkeypatch.setattr(
        _inference_status,
        "CLUSTER_INTERVAL_FLOORS",
        MappingProxyType(
            {**_inference_status.CLUSTER_INTERVAL_FLOORS, "tmle_in_sample": 6, "tmle_stacked": 6}
        ),
    )
    arm_means = {
        (family, "arm_mean"): floor
        for family, floor in few_cluster_floor.POINT_ARM_MEAN_FLOORS_BEFORE_L.items()
    }
    monkeypatch.setattr(_inference_status, "POINT_ESTIMAND_FLOORS", MappingProxyType(arm_means))
    monkeypatch.setattr(_inference_status, "MEASURED_FOLLOW_SHARES", MappingProxyType({}))
    monkeypatch.setattr(_inference_status, "MEASURED_SHIFT_BOUNDS", MappingProxyType({}))
    monkeypatch.setattr(_estimand_kinds, "MEASURED_SHIFT_BOUNDS", MappingProxyType({}))


def ship_point(monkeypatch: pytest.MonkeyPatch, entries: dict[tuple[str, str], int]) -> None:
    monkeypatch.setattr(
        _inference_status,
        "_UNMEASURED_POINT_ENTRIES",
        _inference_status._UNMEASURED_POINT_ENTRIES - set(entries),
    )
    monkeypatch.setattr(
        _inference_status,
        "POINT_ESTIMAND_FLOORS",
        MappingProxyType({**_inference_status.POINT_ESTIMAND_FLOORS, **entries}),
    )


def ship_longitudinal(monkeypatch: pytest.MonkeyPatch, entries: dict[Any, int]) -> None:
    monkeypatch.setattr(
        _inference_status,
        "LONGITUDINAL_ESTIMAND_FLOORS",
        MappingProxyType({**_inference_status.LONGITUDINAL_ESTIMAND_FLOORS, **entries}),
    )
    monkeypatch.setattr(
        _inference_status,
        "UNMEASURED_LONGITUDINAL_ENTRIES",
        _inference_status.UNMEASURED_LONGITUDINAL_ENTRIES - set(entries),
    )


def ship_follow(monkeypatch: pytest.MonkeyPatch, bounds: dict[Any, float]) -> None:
    monkeypatch.setattr(
        _inference_status,
        "MEASURED_FOLLOW_SHARES",
        MappingProxyType({**_inference_status.MEASURED_FOLLOW_SHARES, **bounds}),
    )


# ----------------------------------------------------------------- test 1, kinds


@dataclass
class StubData:
    """The fields :func:`point_estimand_kind` reads of a prepared point fit."""

    n_arms: int = 2
    strata: Any = None
    labels: tuple[str, ...] = ()
    is_weighted: bool = False

    @property
    def n_strata(self) -> int:
        return len(self.labels)

    def stratum_label(self, code: int) -> str:
        return self.labels[code]


def kind_of(
    name: str,
    *,
    data: Any = None,
    estimator: Any = None,
    names: Any = (),
    scope: PointModelScope | None = PointModelScope.unread(),
) -> Any:
    return point_estimand_kind(
        name,
        estimator=estimator or SimpleNamespace(),
        data=data or StubData(),
        regimes=None,
        names=tuple(names) or (name,),
        scope=scope,
        family="tmle_in_sample",
    )[:2]


class TestThePointKinds:
    """Test 1: a name maps to its kind, or to ``None`` with its reason."""

    @pytest.mark.parametrize(
        ("name", "kind"),
        [
            ("ate", "ate"),
            ("ey0", "arm_mean"),
            ("ey1", "arm_mean"),
            ("att", "att"),
            ("atc", "atc"),
            ("rr", "rr"),
            ("or", "or"),
            ("ey_obs", "ey_obs"),
            ("par", "par"),
            ("paf", "paf"),
        ],
    )
    def test_a_binary_name_reads_its_kind(self, name: str, kind: str) -> None:
        assert kind_of(name) == (kind, None)

    def test_the_arm_count_decides_a_bracketed_name(self) -> None:
        """``att[1 vs 0]`` is not the binary ATT, and four arms have no study."""
        three, four = StubData(n_arms=3), StubData(n_arms=4)
        assert kind_of("att[1 vs 0]", data=three) == (None, "no floor study")
        assert kind_of("ey[0]", data=three) == ("arms3_mean", None)
        assert kind_of("ate[1 vs 0]", data=three) == ("arms3_contrast", None)
        assert kind_of("ey[0]", data=four) == (None, "four or more arms")
        assert kind_of("ey[0]", data=StubData(n_arms=2)) == ("arm_mean", None)
        # The mutation that classifies by stem alone reads the binary kind.
        assert kind_of("att[1 vs 0]", data=three)[0] != "att"

    def test_a_stratum_reads_the_stratum_kind(self) -> None:
        data = StubData(strata=np.zeros(4), labels=("S=0", "S=1"))
        assert kind_of("ate[S=0]", data=data) == ("stratum_ate", None)
        assert kind_of("ey1[S=1]", data=data) == ("stratum_arm_mean", None)
        assert kind_of("ate[S=2]", data=data)[0] is None

    def test_a_working_model_reads_its_term_count(self) -> None:
        msm = SimpleNamespace(msm=SimpleNamespace(link="logit"))
        terms = _inference_status.KIND_RANGES["point_msm_terms"]
        names = [f"msm[t{k}]" for k in range(terms)]
        assert kind_of("msm[t0]", estimator=msm, names=names) == ("msm_logit", None)
        assert kind_of("msm[t0]", estimator=msm, names=names[:-1]) == (
            None,
            "outside the measured magnitudes",
        )

    def test_a_projection_reads_its_term_count(self) -> None:
        terms = _inference_status.KIND_RANGES["projection_terms"]
        names = [f"cate_projection[t{k}]" for k in range(terms)]
        assert kind_of(names[0], names=names) == ("cate_projection", None)
        assert kind_of(names[0], names=[*names, "cate_projection[x]"])[0] is None

    def test_a_coefficient_needs_the_scope_of_its_model(self) -> None:
        """The scope's reason decides one term, through a stratum name too, and a fit that lost
        its scope raises instead of reading the entry."""
        estimator = SimpleNamespace(msm=SimpleNamespace(link="logit"))
        names = [f"msm[t{k}]" for k in range(4)]
        scope = PointModelScope({**dict.fromkeys(("t0", "t2", "t3")), "t1": OUTSIDE_MODEL})
        assert kind_of("msm[t0]", estimator=estimator, names=names, scope=scope)[0] == "msm_logit"
        assert kind_of("msm[t1]", estimator=estimator, names=names, scope=scope) == (
            None,
            OUTSIDE_MODEL,
        )
        with pytest.raises(RuntimeError, match="holds no evaluated model"):
            kind_of("msm[t0]", estimator=estimator, names=names, scope=None)
        data = StubData(strata=np.zeros(4), labels=("S=0",))
        read = kind_of("msm[t1][S=0]", data=data, estimator=estimator, names=names, scope=scope)
        assert read == (None, OUTSIDE_MODEL)

    @pytest.mark.parametrize(
        ("stem", "policy", "inside"),
        [
            ("ey_ipsi", Incremental(2.0, "up"), True),
            ("ey_ipsi", Incremental(3.0, "up"), False),
            ("ey_rr_tilt", RiskRatioTilt(2.0, "up"), True),
            ("ey_rr_tilt", RiskRatioTilt(0.25, "up"), False),
        ],
    )
    def test_a_magnitude_outside_its_range_reads_none(
        self, stem: str, policy: Any, inside: bool
    ) -> None:
        estimator = SimpleNamespace(incremental=[policy], policies=[policy])
        kind, reason = kind_of(f"{stem}[up]", estimator=estimator)
        if inside:
            assert kind == ("ipsi_mean" if stem == "ey_ipsi" else "tilt_mean")
        else:
            assert (kind, reason) == (None, "outside the measured magnitudes")

    def test_an_ipsi_contrast_needs_the_natural_reference(self) -> None:
        estimator = SimpleNamespace(
            incremental=[Incremental(2.0, "up"), Incremental(0.5, "down"), Incremental(1.0, "nc")]
        )
        assert kind_of("ate_ipsi[up vs nc]", estimator=estimator)[0] == "ipsi_contrast"
        assert kind_of("ate_ipsi[up vs down]", estimator=estimator)[0] is None

    def test_an_optimal_rule_waits_for_its_theory(self) -> None:
        assert kind_of("ey_optimal_rule[x]") == (None, "optimal target needs C3")


def _w1_positive(w: pd.DataFrame) -> np.ndarray:
    return (np.asarray(w["W1"]) > 0).astype(float)


def _w1_tail(w: pd.DataFrame) -> np.ndarray:
    return (np.asarray(w["W1"]) > 1.645).astype(float)


class TestTheRegimeShares:
    """Test 1: a regime reads its treated share against its range, and its follow share against
    a patched bound; no learner is read."""

    @staticmethod
    def fit(clusters: int = 8) -> Any:
        return point_fit(
            "tmle_in_sample_known",
            clusters,
            estimands=None,
            interventions=[
                Rule(_w1_positive, "half", rule_kind="known"),
                Rule(_w1_tail, "tail", rule_kind="known"),
                Static(0.0, "never"),
            ],
        )

    def test_a_rule_treating_five_percent_is_outside(self, monkeypatch: pytest.MonkeyPatch) -> None:
        ship_point(monkeypatch, {("tmle_in_sample", "regime_mean"): 7})
        ship_follow(monkeypatch, {("tmle_in_sample", "regime_mean"): 0.0})
        result = self.fit()
        assert result.estimand_floors["ey_regime[half]"] == 7
        assert result.estimand_floors["ey_regime[tail]"] == FEW_CLUSTER_THRESHOLD
        assert result.estimand_floor_reasons["ey_regime[tail]"] == "outside the measured magnitudes"
        # A static regime reads regime_mean with no follow-share condition (plan 1.2 item 2).
        assert result.estimand_floors["ey_regime[never]"] == 7

    def test_the_follow_share_bound_decides(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """The rule's follow share is the share of rows whose observed arm it assigns. Above a
        patched bound the rule reads its kind; below it, 40 with the magnitude reason."""
        frame = source.draw("equal10", 8, 5)
        follow = float(np.mean(_w1_positive(frame) == frame["A"].to_numpy()))
        key = ("tmle_in_sample", "regime_mean")
        ship_point(monkeypatch, {key: 7})
        ship_follow(monkeypatch, {key: follow - 0.01})
        assert self.fit().estimand_floors["ey_regime[half]"] == 7
        ship_follow(monkeypatch, {key: follow + 0.01})
        result = self.fit()
        assert result.estimand_floors["ey_regime[half]"] == FEW_CLUSTER_THRESHOLD
        assert result.estimand_floor_reasons["ey_regime[half]"] == "outside the measured magnitudes"

    def test_a_missing_outcome_row_does_not_follow(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """Review 5 m2: the point follow share carries the outcome's observation indicator in its
        product, as the ``LTMLE`` share carries the uncensored indicator, so an unobserved row
        never counts as following. With unobserved rows that all follow the rule, a bound between
        that share and the all-row share reads 40; the mutation that ignores the indicator reads
        the kind."""
        frame = source.draw("equal10", 8, 5)
        follows = _w1_positive(frame) == frame["A"].to_numpy()
        missing = np.flatnonzero(follows)[::2]
        frame["D"] = 1.0
        frame.loc[frame.index[missing], ["Y", "D"]] = (np.nan, 0.0)
        observed = frame["D"].to_numpy() == 1.0
        share_observed = float(np.mean(follows & observed))
        share_all = float(np.mean(follows))
        assert share_observed + 0.02 < share_all
        fit = source.TMLE.fit

        def with_delta(self: Any, data: Any, **roles: Any) -> Any:
            return fit(self, data, delta="D", **roles)

        monkeypatch.setattr(source.TMLE, "fit", with_delta)
        key = ("tmle_in_sample", "regime_mean")
        ship_point(monkeypatch, {key: 7})

        def floors() -> tuple[int, str | None]:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                result = source.point_result(
                    "tmle_in_sample_known",
                    frame,
                    8,
                    estimands=None,
                    interventions=[
                        Rule(_w1_positive, "half", rule_kind="known"),
                        Static(0.0, "never"),
                    ],
                )
            name = "ey_regime[half]"
            return result.estimand_floors[name], result.estimand_floor_reasons.get(name)

        ship_follow(monkeypatch, {key: (share_observed + share_all) / 2})
        assert floors() == (FEW_CLUSTER_THRESHOLD, "outside the measured magnitudes")
        ship_follow(monkeypatch, {key: share_observed - 0.01})
        assert floors() == (7, None)

    def test_a_key_without_a_bound_reads_forty(self, monkeypatch: pytest.MonkeyPatch) -> None:
        ship_point(monkeypatch, {("tmle_in_sample", "regime_mean"): 7})
        assert self.fit().estimand_floors["ey_regime[half]"] == FEW_CLUSTER_THRESHOLD


class TestTheFollowShare:
    """Test 1, weights and censoring: zero-weight rows and uncounted rows enter as plan 1.2
    item 3 says."""

    def test_the_product_over_nodes(self) -> None:
        q = np.array([[1.0, 1.0], [1.0, 0.0], [0.5, 0.5]])
        assert follow_share(q) == pytest.approx((1.0 + 0.0 + 0.25) / 3)

    def test_a_zero_weight_row_does_not_count(self) -> None:
        q = np.array([[0.0], [1.0], [1.0]])
        assert follow_share(q, weights=np.array([1.0, 1.0, 0.0])) == pytest.approx(0.5)
        # The mutation that counts it reads 2/3.
        assert follow_share(q) == pytest.approx(2.0 / 3.0)

    def test_a_censored_row_reads_zero(self) -> None:
        q = np.ones((4, 2))
        counted = np.array([True, True, False, False])
        assert follow_share(q, counted=counted) == pytest.approx(0.5)


class TestTheRegimenKinds:
    """Test 1, ``LTMLE``: a regimen's class by its node values, then its declared kind."""

    @pytest.fixture(scope="class")
    def data(self) -> Any:
        return ltmle_fit(9).data

    def test_the_static_plans(self, data: Any) -> None:
        design = panel_design(data)
        assert design == CROSS_FITTED_LTMLE_DESIGN

        def klass(regimen: Any) -> Any:
            return regimen_kind(regimen, design, data)[0]

        assert klass(Regimen("always", (1, 1))) == "always"
        assert klass(Regimen("never", (0, 0))) == "never"
        assert klass(Regimen("first", (1, 0))) == "static"
        assert klass(DynamicRegimen("x", (1, 1), rule_kind="known")) == "always"
        rule = DynamicRegimen("r", (1, lambda h: h["L2"] > 0), rule_kind="known")
        assert klass(rule) == "rule"

    def test_first_is_never_the_always_mean(self, data: Any) -> None:
        design = panel_design(data)
        kind = longitudinal_estimator_module.level_kind(Regimen("first", (1, 0)), design, data)
        assert kind[0] == "arm_mean_static"

    def test_a_stochastic_plan_reads_its_declared_density(self, data: Any) -> None:
        design = panel_design(data)

        def density(w: Any) -> np.ndarray:
            return np.column_stack([np.full(len(w), 0.3), np.full(len(w), 0.7)])

        known = DynamicRegimen("q", (Stochastic(density, "q", density_kind="known"),) * 2)
        assert regimen_kind(known, design, data)[0] == "stochastic"

    def test_two_rules_have_no_contrast(self, data: Any) -> None:
        design = panel_design(data)
        rule = DynamicRegimen("r", (1, lambda h: h["L2"] > 0), rule_kind="known")
        other = DynamicRegimen("s", (0, lambda h: h["L2"] > 0), rule_kind="known")
        never = Regimen("never", (0, 0))
        assert contrast_kind(rule, other, design, data)[:2] == (None, "two non-static regimens")
        assert contrast_kind(rule, never, design, data)[0] == "rule_contrast"
        assert contrast_kind(Regimen("always", (1, 1)), never, design, data)[0] == (
            "contrast_always_never"
        )


def ship_shift(monkeypatch: pytest.MonkeyPatch, bounds: dict[Any, float]) -> None:
    monkeypatch.setattr(_inference_status, "MEASURED_SHIFT_BOUNDS", MappingProxyType(bounds))


class TestTheFitScope:
    """A kind keeps its name only on the route, the shift sizes and the curve recursion that its
    floor study fitted."""

    FAMILY = "ltmle_in_sample"
    DOSE = PanelDesign(2, "continuous", "censored", "end")
    CURVE = PanelDesign(2, 2, "censored", "survival")

    @staticmethod
    def doses() -> Any:
        """Two dose nodes: standard deviations 1 and 2, the second over the rows that reach it."""
        first = np.array([-1.0, 0.0, 1.0, 0.0, np.sqrt(2.0), -np.sqrt(2.0), 0.0])
        second = np.array([-2.0, 0.0, 2.0, np.nan, np.nan, np.nan, np.nan])
        treatment = np.column_stack([first, second])
        return SimpleNamespace(treatment=treatment, uncensored=np.isfinite(treatment))

    @staticmethod
    def shift(name: str, *deltas: float) -> DynamicRegimen:
        return DynamicRegimen(name, tuple(Shift(delta, cap=None) for delta in deltas))

    def test_the_magnitude_is_the_largest_over_nodes_and_regimens(self) -> None:
        data = self.doses()
        assert np.std(data.treatment[:, 0], ddof=1) == pytest.approx(1.0)
        assert policy_magnitude((self.shift("a", 0.3, 0.2),), data) == pytest.approx(0.3)
        # The second node's 0.8 over its own spread of 2, not over the first node's.
        assert policy_magnitude((self.shift("b", 0.3, -0.8),), data) == pytest.approx(0.4)
        pair = (self.shift("c", 0.0, 0.0), self.shift("d", 0.5, 0.5))
        assert policy_magnitude(pair, data) == pytest.approx(0.5)

    @pytest.mark.parametrize("kind", ["policy_mean", "policy_contrast"])
    def test_a_policy_kind_reads_its_shift_bound(
        self, kind: str, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        ship_shift(monkeypatch, {(self.FAMILY, self.DOSE, kind): 0.4})
        scope = FloorScope(self.FAMILY, self.DOSE, "classifier")
        data = self.doses()
        assert scope.read(kind, None, data, self.shift("in", 0.39, 0.0)) == (kind, None)
        assert scope.read(kind, None, data, self.shift("out", 0.41, 0.0)) == (
            None,
            "outside the measured magnitudes",
        )

    def test_a_policy_kind_needs_the_measured_route(self) -> None:
        scope = FloorScope(self.FAMILY, self.DOSE, "density")
        assert scope.read("policy_mean", None, self.doses(), self.shift("s", 0.1, 0.1)) == (
            None,
            "outside the measured magnitudes",
        )

    def test_a_policy_key_without_a_bound_is_outside(self) -> None:
        """A floor whose shift bound is missing covers no shift size."""
        scope = FloorScope(self.FAMILY, self.DOSE, "classifier")
        assert scope.read("policy_mean", None, self.doses(), self.shift("s", 0.0, 0.0)) == (
            None,
            "outside the measured magnitudes",
        )

    def test_a_curve_of_another_recursion_has_no_study(self) -> None:
        other = FloorScope(self.FAMILY, self.CURVE, measured_curve=False)
        assert other.read("arm_mean_static", None, None) == (None, "no floor study")
        measured = FloorScope(self.FAMILY, self.CURVE)
        assert measured.read("arm_mean_static", None, None) == ("arm_mean_static", None)
        # An end-of-study outcome has one horizon, which neither option changes.
        end = FloorScope(self.FAMILY, IN_SAMPLE_LTMLE_DESIGN, measured_curve=False)
        assert end.read("arm_mean_static", None, None) == ("arm_mean_static", None)

    def test_a_reason_survives_the_scope(self) -> None:
        scope = FloorScope(self.FAMILY, self.DOSE, "density", measured_curve=False)
        assert scope.read(None, "data-tuned policy", None) == (None, "data-tuned policy")

    @pytest.mark.parametrize(
        "option", [{}, {"survival_model": "hazard", "targeting": "one_step"}, {"isotonic": True}]
    )
    def test_a_curve_fit_passes_its_recursion(
        self, option: dict[str, Any], monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """The fit itself: a shipped entry reaches the iterated-mean curve alone."""
        from tests.unit.test_longitudinal_cluster_status import fit_survival

        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            result = fit_survival(20, **option)
            design = panel_design(result.data)
            assert design is not None and design.outcome == "survival"
            ship_longitudinal(monkeypatch, {(self.FAMILY, design, "arm_mean_always_never"): 7})
            result = fit_survival(20, **option)
        levels = [n for n in result.estimates if "always" in n and " vs " not in n]
        assert levels
        want = FEW_CLUSTER_THRESHOLD if option else 7
        assert {result.estimand_floors[name] for name in levels} == {want}


#: One floor per kind, each its own, so the floor an estimate reads names its kind.
KIND_FLOORS = {
    "arm_mean_always_never": 21,
    "contrast_always_never": 22,
    "arm_mean_static": 23,
    "contrast_static": 24,
    "rule_mean": 25,
    "rule_contrast": 26,
    "stochastic_mean": 29,
    "stochastic_contrast": 30,
    "policy_mean": 27,
    "policy_contrast": 28,
}


class TestAFitReadsItsOwnScope:
    """The fit passes its design, its policy route and both regimens of a contrast to the floor.
    Each fit is the in-sample one of ``few-cluster-longitudinal-designs`` on its own law."""

    FAMILY = "ltmle_in_sample"
    KEPT = ("never", "always", "first", "rule")
    OUTSIDE = "outside the measured magnitudes"

    def fit(
        self,
        name: str,
        *,
        eliminate: tuple[str, ...] = (),
        plans: dict[str, Any] | None = None,
        frame: pd.DataFrame | None = None,
        declared: dict[str, Any] | None = None,
        **overrides: Any,
    ) -> Any:
        design = law.DESIGNS_BY_NAME[name]
        nodes: dict[str, Any] = law.columns(design)
        outcome = nodes.pop("outcome")
        exclude: tuple[str, ...] = ()
        if design.continuous:
            nodes["continuous_treatment"] = list(nodes["treatment"])
        else:
            exclude = tuple(r.name for r in law.regimens(design) if r.name not in self.KEPT)
        if eliminate:
            nodes["eliminate"] = eliminate
        estimator = designs.subject(
            design, 12, self.FAMILY, "estimated", exclude=exclude, **overrides
        )
        if plans is not None:
            estimator.regimens = plans
        if frame is None:
            frame = law.draw(design, 12, "equal40", 3)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            return estimator.fit(frame, outcome=outcome, id=law.ID, **nodes, **(declared or {}))

    def ship(self, monkeypatch: pytest.MonkeyPatch, name: str) -> None:
        key = (self.FAMILY, law.DESIGNS_BY_NAME[name].package)
        ship_longitudinal(monkeypatch, {(*key, kind): floor for kind, floor in KIND_FLOORS.items()})
        ship_shift(
            monkeypatch, {(*key, kind): 0.478 for kind in ("policy_mean", "policy_contrast")}
        )
        ship_follow(monkeypatch, {(*key, kind): 0.0 for kind in ("rule_mean", "rule_contrast")})

    def test_a_competing_risks_panel_reads_its_own_entries(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        self.ship(monkeypatch, "k2_l2_none_competing")
        result = self.fit("k2_l2_none_competing")
        design = panel_design(result.data)
        assert design == PanelDesign(2, 2, "none", "competing")
        kinds = {
            "always": "arm_mean_always_never",
            "never": "arm_mean_always_never",
            "first": "arm_mean_static",
            "rule": "rule_mean",
            "always vs never": "contrast_always_never",
            "first vs never": "contrast_static",
            "rule vs never": "rule_contrast",
        }
        read: dict[str, set[int]] = {}
        for name, entry in result.estimand_floors.items():
            label = name.split("[", 1)[1].split(",", 1)[0]
            read.setdefault(label, set()).add(entry)
        assert read == {label: {KIND_FLOORS[kind]} for label, kind in kinds.items()}

    @pytest.mark.parametrize("name", ["k2_l2_none_competing", "k2_l2_censored_competing"])
    def test_a_prevented_cause_has_no_measured_design(self, name: str) -> None:
        """``eliminate=`` recodes a cause's events as censoring, so the panel would otherwise read
        as a measured survival panel, whose weights hold no factor for the prevented cause."""
        result = self.fit(name, eliminate=("death",))
        assert result.data.is_survival and result.data.has_censoring
        assert panel_design(result.data) is None
        assert set(result.estimand_floors.values()) == {FEW_CLUSTER_THRESHOLD}
        assert set(result.estimand_floor_reasons.values()) == {"outside the measured designs"}

    def test_a_shift_reads_its_size_and_its_route(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """The contrast's size is its shifted plan's, whichever side holds the natural course."""
        name = "k1_lc_none_end"
        self.ship(monkeypatch, name)
        plans = {
            "natural": DynamicRegimen("natural", (Shift(0.0, cap=None),)),
            "small": DynamicRegimen("small", (Shift(0.2, cap=None),)),
            "large": DynamicRegimen("large", (Shift(1.5, cap=None),)),
        }
        subject = designs.subject

        def shifted(*args: Any, **options: Any) -> Any:
            estimator = subject(*args, **options)
            estimator.regimens = dict(plans)
            return estimator

        monkeypatch.setattr(designs, "subject", shifted)
        inside = self.fit(name)
        assert inside.estimand_floors == {
            "ey_regimen[natural]": 27,
            "ey_regimen[small]": 27,
            "ey_regimen[large]": FEW_CLUSTER_THRESHOLD,
            "ate_regimen[small vs natural]": 28,
            "ate_regimen[large vs natural]": FEW_CLUSTER_THRESHOLD,
        }
        assert inside.estimand_floor_reasons == {
            "ey_regimen[large]": self.OUTSIDE,
            "ate_regimen[large vs natural]": self.OUTSIDE,
        }
        density = self.fit(name, ratio="density")
        assert set(density.estimand_floors.values()) == {FEW_CLUSTER_THRESHOLD}
        assert set(density.estimand_floor_reasons.values()) == {self.OUTSIDE}

    @pytest.mark.parametrize(
        ("bounds", "measured"),
        [("auto", True), ((0.01, 1.0), True), (0.02, True), ((0.009, 1.0), False), (1e-8, False)],
    )
    def test_a_bound_below_the_default_reads_no_entry(
        self, monkeypatch: pytest.MonkeyPatch, bounds: Any, measured: bool
    ) -> None:
        """The study estimated its mechanisms under ``g_bounds="auto"`` alone, 0.01 here."""
        self.ship(monkeypatch, "k2_l2_none_end")
        result = self.fit("k2_l2_none_end", g_bounds=bounds)
        read = set(result.estimand_floors.values())
        if measured:
            assert FEW_CLUSTER_THRESHOLD not in read
            assert not result.estimand_floor_reasons
        else:
            assert read == {FEW_CLUSTER_THRESHOLD}
            assert set(result.estimand_floor_reasons.values()) == {self.OUTSIDE}

    def test_a_replay_reads_the_bound_it_replays(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """The fitted bound keeps the fit's status, and a smaller one reads the threshold."""
        self.ship(monkeypatch, "k2_l2_none_end")
        key = (self.FAMILY, PanelDesign(2, 2, "none", "end"), "arm_mean_static")
        ship_longitudinal(monkeypatch, {key: 5})
        result = self.fit("k2_l2_none_end")
        draw = result.repeats[0]
        name = "ey_regimen[first]"
        fitted = longitudinal_estimator_module._refit_bound(result, draw, result.config.g_bounds)
        lower = longitudinal_estimator_module._refit_bound(result, draw, (1e-8, 1.0))
        assert result.estimates[name].inference == "influence_curve"
        assert fitted.estimates[name].inference == "influence_curve"
        assert lower.estimates[name].inference == "unmeasured_estimand_plugin"

    @staticmethod
    def density(top: Any) -> Stochastic:
        """A density on two levels giving the top one with probability ``top`` (of the history)."""

        def values(history: Any) -> np.ndarray:
            p = np.broadcast_to(top(history) if callable(top) else top, len(history))
            return np.column_stack([1.0 - p, p])

        return Stochastic(values, "q", density_kind="known")

    @pytest.mark.parametrize(
        "name", ["k1_l2_none_end", "k3_l2_censored_end", "k3_l2_none_survival"]
    )
    def test_equal_plans_read_equal_floors(
        self, monkeypatch: pytest.MonkeyPatch, name: str
    ) -> None:
        """A constant callable and a point mass are the static plan, a one-hot density the rule.
        The patched floors differ by kind, so a class read from the declared form fails."""
        self.ship(monkeypatch, name)
        nodes = law.DESIGNS_BY_NAME[name].nodes

        def one(history: Any) -> np.ndarray:
            return np.ones(len(history))

        def cut(history: Any) -> np.ndarray:
            return (history["W1"].to_numpy() > 0).astype(float)

        result = self.fit(
            name,
            plans={
                "never": 0,
                "always": 1,
                "callable": DynamicRegimen("callable", (one,) * nodes, rule_kind="known"),
                "point": DynamicRegimen("point", (self.density(one),) * nodes),
                "rule": DynamicRegimen("rule", (cut,) * nodes, rule_kind="known"),
                "onehot": DynamicRegimen("onehot", (self.density(cut),) * nodes),
            },
        )
        compared = 0
        for parameter, estimate in result.estimates.items():
            for form, plain in (("callable", "always"), ("point", "always"), ("onehot", "rule")):
                if form in parameter:
                    twin = result.estimates[parameter.replace(form, plain)]
                    np.testing.assert_allclose(estimate.psi, twin.psi, atol=1e-12)
                    assert (estimate.estimand_floor, estimate.inference) == (
                        twin.estimand_floor,
                        twin.inference,
                    ), parameter
                    compared += 1
        assert compared >= 6
        kinds = {KIND_FLOORS["arm_mean_always_never"], KIND_FLOORS["rule_mean"]}
        assert kinds <= set(result.estimand_floors.values())

    @pytest.mark.parametrize(
        ("top", "measured"),
        [
            (0.5, True),
            (0.768, True),
            (0.769, False),
            (lambda h: law.stochastic_top(np.ones(len(h))), True),
            (0.78, False),
            (0.05, False),
            (0.999, False),
        ],
    )
    def test_a_density_past_the_measured_one_reads_no_entry(
        self, monkeypatch: pytest.MonkeyPatch, top: Any, measured: bool
    ) -> None:
        """The follow share admits each density here, so only the cap refuses the last three."""
        name = "k2_l2_none_end"
        self.ship(monkeypatch, name)
        key = (self.FAMILY, law.DESIGNS_BY_NAME[name].package)
        ship_follow(monkeypatch, {(*key, f"stochastic_{e}"): 0.0 for e in ("mean", "contrast")})
        plans = {"never": 0, "q": DynamicRegimen("q", (self.density(top),) * 2)}
        result = self.fit(name, plans=plans)
        for parameter, kind in (
            ("ey_regimen[q]", "stochastic_mean"),
            ("ate_regimen[q vs never]", "stochastic_contrast"),
        ):
            floor = KIND_FLOORS[kind] if measured else FEW_CLUSTER_THRESHOLD
            assert result.estimand_floors[parameter] == floor
            reason = result.estimand_floor_reasons.get(parameter)
            assert reason == (None if measured else self.OUTSIDE)

    def test_a_density_beside_a_fixed_node_reads_no_entry(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """A node with one assigned level has probability one, past the measured density."""
        name = "k2_l2_none_end"
        self.ship(monkeypatch, name)
        key = (self.FAMILY, law.DESIGNS_BY_NAME[name].package)
        ship_follow(monkeypatch, {(*key, "stochastic_mean"): 0.0})
        plans = {"never": 0, "q": DynamicRegimen("q", (1, self.density(0.5)))}
        result = self.fit(name, plans=plans)
        assert result.estimand_floors["ey_regimen[q]"] == FEW_CLUSTER_THRESHOLD

    def test_a_refit_reads_the_bound_it_kept(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """``refit`` keeps the bound ``"auto"`` resolved on 10,000 rows, below the 0.01 of its own
        1,000, and its replay at that bound agrees with it."""
        name = "k2_l2_none_end"
        self.ship(monkeypatch, name)
        frame = law.draw(law.DESIGNS_BY_NAME[name], 250, "equal40", 3)
        frame[law.ID] = np.asarray(frame[law.ID]).astype(int) % 25
        parent = self.fit(name, plans={"never": 0, "always": 1}, frame=frame)
        assert parent.config.g_bounds[0] < 0.01
        assert FEW_CLUSTER_THRESHOLD not in parent.estimand_floors.values()
        small = parent.data.subset(np.flatnonzero(np.arange(len(frame)) % 10 == 0))
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            refitted = parent.estimator.refit(small)
            fresh = parent.estimator.fit(small)
        assert refitted.config.g_bounds == parent.config.g_bounds
        assert set(refitted.estimand_floors.values()) == {FEW_CLUSTER_THRESHOLD}
        assert FEW_CLUSTER_THRESHOLD not in fresh.estimand_floors.values()
        replay = longitudinal_estimator_module._refit_bound(
            refitted, refitted.repeats[0], refitted.config.g_bounds
        )
        assert {key: value.inference for key, value in replay.estimates.items()} == {
            key: value.inference for key, value in refitted.estimates.items()
        }

    @pytest.mark.parametrize(("mechanism_law", "measured"), [("target", True), ("sample", False)])
    def test_a_tilted_declaration_is_an_estimated_mechanism(
        self, monkeypatch: pytest.MonkeyPatch, mechanism_law: str, measured: bool
    ) -> None:
        """A sample-law declaration beside weights has an estimated tilt."""
        name = "k2_l2_none_end"
        self.ship(monkeypatch, name)
        frame = law.draw(law.DESIGNS_BY_NAME[name], 12, "equal40", 3)
        frame["w"] = np.where(np.arange(len(frame)) % 2 == 0, 0.8, 1.2)
        half = np.full((len(frame), 2, 2), 0.5)
        result = self.fit(
            name,
            plans={"never": 0, "always": 1},
            frame=frame,
            g_bounds=(1e-8, 1.0),
            declared={
                "weights": "w",
                "treatment_probabilities": half,
                "mechanism_law": mechanism_law,
            },
        )
        read = set(result.estimand_floors.values())
        assert (FEW_CLUSTER_THRESHOLD not in read) is measured

    @pytest.mark.parametrize(
        ("treatment", "censoring", "measured"),
        [
            ((1, 1), (1, 1), True),
            ((1, 1), (), False),
            ((), (1, 1), False),
            ((1, None), (1, 1), False),
            ((1, 1), (1, None), False),
        ],
    )
    def test_only_a_fully_declared_mechanism_is_measured_without_truncation(
        self, treatment: tuple[Any, ...], censoring: tuple[Any, ...], measured: bool
    ) -> None:
        panel = SimpleNamespace(
            known_mechanisms=KnownNodeMechanisms(treatment, censoring),
            has_censoring=True,
            effective_n=400.0,
        )
        panel.weights = np.ones(400)
        assert measured_cumulative_bounds(panel, (1e-8, 1.0)) is measured
        panel.has_censoring = False
        assert measured_cumulative_bounds(panel, (1e-8, 1.0)) is (treatment == (1, 1))

    @pytest.mark.parametrize("known", [None, KnownNodeMechanisms((1, 1), (1, 1))])
    def test_a_panel_too_small_for_the_default_bound_is_unmeasured(self, known: Any) -> None:
        """An explicit bound never resolves ``"auto"`` where that raises, declared or not."""
        panel = SimpleNamespace(
            known_mechanisms=known, has_censoring=True, effective_n=2.2, weights=None
        )
        assert not measured_cumulative_bounds(panel, (0.02, 1.0))

    @pytest.mark.parametrize(("leaves", "measured"), [(False, True), (True, False)])
    def test_a_retention_tilt_counts_only_where_a_row_leaves(
        self, monkeypatch: pytest.MonkeyPatch, leaves: bool, measured: bool
    ) -> None:
        """A sample-law retention beside weights is estimated, except on a panel that lost no row,
        where the fit divides by one. The declared treatment is the rule itself, so it has no tilt."""
        for name in ("k2_l2_none_end", "k2_l2_censored_end"):
            self.ship(monkeypatch, name)
        design = law.DESIGNS_BY_NAME["k2_l2_censored_end"]
        frame = law.draw(law.DESIGNS_BY_NAME["k2_l2_none_end"], 12, "equal40", 3)
        frame["A1"] = (frame["W1"] > 0).astype(float)
        frame["A2"] = (frame["L2"] == 1).astype(float)
        frame["C1"] = frame["C2"] = 1.0
        if leaves:
            frame.loc[::20, "C2"] = 0.0
            frame.loc[::20, "Y"] = np.nan
        frame["w"] = np.where(np.arange(len(frame)) % 2 == 0, 0.8, 1.2)
        done = np.stack([frame["A1"], frame["A2"]], axis=1)
        rule = next(r for r in law.regimens(design) if r.name == "rule")
        cut = DynamicRegimen(
            "rule",
            (lambda h: (h["W1"] > 0).astype(float), designs.plan(design, rule).plan[1]),
            rule_kind="known",
        )
        result = self.fit(
            design.name,
            plans={"rule": cut},
            frame=frame,
            g_bounds=(1e-8, 1.0),
            reference=None,
            declared={
                "weights": "w",
                "treatment_probabilities": np.stack([1.0 - done, done], axis=2),
                "censoring_probabilities": np.full((len(frame), 2), 0.95),
                "mechanism_law": "sample",
            },
        )
        assert result.data.has_censoring is leaves
        floor = KIND_FLOORS["rule_mean"] if measured else FEW_CLUSTER_THRESHOLD
        assert result.estimand_floors == {"ey_regimen[rule]": floor}

    def test_a_declared_retention_leaves_the_treatment_estimated(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """A declaration of the retention alone does not cover the treatment factor."""
        name = "k2_l2_censored_end"
        self.ship(monkeypatch, name)
        result = self.fit(
            name,
            g_bounds=(1e-8, 1.0),
            declared={"censoring_probabilities": np.full((12 * law.CLUSTER_SIZE, 2), 0.95)},
        )
        assert set(result.estimand_floors.values()) == {FEW_CLUSTER_THRESHOLD}


# ------------------------------------------------------------- test 2, no fallback


class TestNoSilentFallback:
    """Test 2: an entry patched to ``c`` and then ``c + 1`` moves the estimate from the fit's
    status to the measured-estimate label; a key without an entry reads 40 with its reason."""

    CLUSTERS = 8

    @pytest.mark.usefixtures("without_sparse_arm_label")
    @pytest.mark.parametrize("offset", [0, 1])
    def test_a_point_entry_is_read(self, offset: int, monkeypatch: pytest.MonkeyPatch) -> None:
        entries = {("tmle_in_sample", kind): self.CLUSTERS + offset for kind in ("att", "rr")}
        ship_point(monkeypatch, entries)
        result = point_fit("tmle_in_sample_known", self.CLUSTERS, estimands=BINARY)
        want = "influence_curve" if offset == 0 else FEW_CLUSTER_ESTIMAND_STATUS
        assert {result[name].inference for name in ("att", "rr")} == {want}
        assert result.estimand_floors["att"] == self.CLUSTERS + offset
        assert result["atc"].inference == UNMEASURED_ESTIMAND_STATUS

    def test_every_kind_reads_its_own_entry(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """Each kind gets a distinct floor, so the floor read names the kind."""
        family = "tmle_in_sample"
        kinds = ["arm_mean", "att", "atc", "rr", "or"]
        assert set(kinds) <= POINT_ESTIMAND_KINDS
        floors = {
            kind: _inference_status.CLUSTER_INTERVAL_FLOORS[family] + 1 + k
            for k, kind in enumerate(kinds)
        }
        assert max(floors.values()) < FEW_CLUSTER_THRESHOLD
        ship_point(monkeypatch, {(family, kind): floor for kind, floor in floors.items()})
        result = point_fit("tmle_in_sample_known", self.CLUSTERS, estimands=BINARY)
        read = result.estimand_floors
        for name, kind in (("ey0", "arm_mean"), ("att", "att"), ("atc", "atc"), ("or", "or")):
            assert read[name] == floors[kind], name
        assert read["ate"] == _inference_status.CLUSTER_INTERVAL_FLOORS[family]

    @pytest.mark.usefixtures("without_sparse_arm_label")
    @pytest.mark.parametrize("clusters", [19, 20])
    def test_a_key_without_an_entry_reads_the_common_line(self, clusters: int) -> None:
        result = point_fit("tmle_in_sample_known", clusters, estimands=BINARY, n_bootstrap=20)
        att = result["att"]
        assert att.inference == UNMEASURED_ESTIMAND_STATUS
        assert result.estimand_floor_reasons["att"] == "no floor study"
        assert result.estimand_floors["att"] == FEW_CLUSTER_THRESHOLD
        assert (att.bootstrap.below_floor, att.bootstrap.cluster_floor) == (False, None)
        for shown in (att, att.bootstrap):
            assert [(c.count, c.line) for c in shown.cautions if c.code == "few_clusters"] == (
                [(19, 20)] if clusters == 19 else []
            )

    def test_an_entry_at_the_family_floor_keeps_the_fit_status_below(self) -> None:
        """One count below the family floor every estimate reads the fit's own label."""
        floor = _inference_status.CLUSTER_INTERVAL_FLOORS["tmle_in_sample"]
        result = point_fit("tmle_in_sample_known", floor - 1, estimands=BINARY)
        assert {e.inference for e in result.estimates.values()} == {"few_cluster_plugin"}

    @pytest.mark.parametrize("offset", [0, 1])
    def test_an_ltmle_entry_is_read(self, offset: int, monkeypatch: pytest.MonkeyPatch) -> None:
        clusters = 9
        key = ("ltmle_cross_fitted", CROSS_FITTED_LTMLE_DESIGN, "arm_mean_always_never")
        ship_longitudinal(monkeypatch, {key: clusters + offset})
        result = ltmle_fit(clusters)
        want = "influence_curve" if offset == 0 else FEW_CLUSTER_ESTIMAND_STATUS
        assert result["ey_regimen[always]"].inference == want
        assert result.estimand_floors["ey_regimen[always]"] == clusters + offset


# ----------------------------------------------------------------- test 3, designs


@dataclass
class StubPanel:
    """The fields :func:`panel_design` reads of a prepared panel."""

    treatment: np.ndarray
    kinds: tuple[str, ...] = ()
    has_censoring: bool = False
    is_survival: bool = False
    is_competing: bool = False
    treatment_held: bool = False
    is_repeated: bool = False
    eliminated: tuple[str, ...] = ()
    n_times: int = field(init=False)

    def __post_init__(self) -> None:
        self.n_times = self.treatment.shape[1]
        if not self.kinds:
            self.kinds = ("categorical",) * self.n_times

    def node_kind(self, time: int) -> str:
        return self.kinds[time - 1]


def panel(*columns: Any, **settings: Any) -> StubPanel:
    return StubPanel(np.column_stack([np.asarray(c, dtype=float) for c in columns]), **settings)


class TestTheDesignKey:
    """Test 3: ``panel_design`` names the measured grid design, or ``None``."""

    def test_the_measured_designs(self) -> None:
        assert panel_design(panel([0, 1, 0])) == IN_SAMPLE_LTMLE_DESIGN
        two = panel([0, 1, 1], [1, 0, np.nan], has_censoring=True)
        assert panel_design(two) == CROSS_FITTED_LTMLE_DESIGN

    def test_declared_censoring_without_an_event_reads_none(self) -> None:
        design = panel_design(panel([0, 1, 1], [1, 0, 1], has_censoring=False))
        assert design is not None and design.censoring == "none"

    def test_a_constant_node_sets_no_level(self) -> None:
        design = panel_design(panel([0, 1, 1], [0, 0, 0]))
        assert design is not None and design.levels == 2
        assert panel_design(panel([0, 0, 0])) is None

    def test_three_levels(self) -> None:
        design = panel_design(panel([0, 1, 2], [2, 1, 0]))
        assert design is not None and design.levels == 3

    @pytest.mark.parametrize(
        "stub",
        [
            pytest.param(panel([0, 1], [0, 1], [0, 1], [0, 1]), id="four nodes"),
            pytest.param(panel([0, 1, 2, 3]), id="four levels"),
            pytest.param(panel([0, 1, 2], [0, 1, 1]), id="different level sets"),
            pytest.param(panel([0, 1], treatment_held=True), id="held"),
            pytest.param(
                panel([0, 1], [0.5, 1.5], kinds=("categorical", "continuous")), id="mixed"
            ),
            pytest.param(panel([0, 1], is_repeated=True), id="repeated"),
            pytest.param(
                panel([0.1, 1], [0.2, 1], [0.3, 1], kinds=("continuous",) * 3), id="3 continuous"
            ),
            pytest.param(
                panel([0.1, 1.2], kinds=("continuous",), has_censoring=True),
                id="1 continuous censored",
            ),
        ],
    )
    def test_outside_the_grid(self, stub: StubPanel) -> None:
        assert panel_design(stub) is None

    def test_the_outcome_type_is_read(self) -> None:
        survival = panel_design(panel([0, 1, 0], [1, 0, 1], is_survival=True))
        competing = panel_design(panel([0, 1, 0], [1, 0, 1], is_survival=True, is_competing=True))
        assert survival is not None and survival.outcome == "survival"
        assert competing is not None and competing.outcome == "competing"
        assert panel_design(panel([0, 1, 0], is_survival=True)) is None


# ----------------------------------------------------- test 4, contrast composition


class TestTheContrastComposition:
    """Test 4: a contrast reads its levels at its own floor, not theirs."""

    def test_a_rule_contrast_below_its_mean_floor(self, monkeypatch: pytest.MonkeyPatch) -> None:
        design, family = CROSS_FITTED_LTMLE_DESIGN, "ltmle_cross_fitted"
        ship_longitudinal(
            monkeypatch, {(family, design, "rule_contrast"): 4, (family, design, "rule_mean"): 20}
        )
        ship_follow(
            monkeypatch,
            {(family, design, "rule_contrast"): 0.0, (family, design, "rule_mean"): 0.0},
        )
        from cleverly.longitudinal import LTMLE

        current = ltmle_fit(9)
        monkeypatch.setattr(LTMLE, "_check_levels", False)
        result = ltmle_fit(9)
        rule = next(n for n in result.estimates if n.startswith("ey_regimen[treat"))
        contrast = next(n for n in result.estimates if n.startswith("ate_regimen[treat"))
        assert current[rule].inference == current[contrast].inference == "constant_node_plugin"
        assert current.estimand_floors == result.estimand_floors
        assert result[rule].inference == FEW_CLUSTER_ESTIMAND_STATUS
        assert result[contrast].inference == "influence_curve"
        assert result.estimand_floors[contrast] == 4

    def test_an_unmeasured_contrast_reads_forty(self, monkeypatch: pytest.MonkeyPatch) -> None:
        from cleverly.longitudinal import LTMLE

        current = ltmle_fit(9)
        monkeypatch.setattr(LTMLE, "_check_levels", False)
        result = ltmle_fit(9)
        assert current.estimand_floors == result.estimand_floors
        assert current["ate_regimen[always vs never]"].inference == "influence_curve"
        contrast = next(n for n in result.estimates if n.startswith("ate_regimen[treat"))
        assert result[contrast].inference == UNMEASURED_ESTIMAND_STATUS
        assert result["ate_regimen[always vs never]"].inference == "influence_curve"


# ---------------------------------------------------------------- test 5, the MSM


class TestTheWorkingModel:
    """Test 5: an ``LTMLE`` working model reads its link and term count."""

    @staticmethod
    def fit(clusters: int, link: str) -> Any:
        from cleverly.longitudinal import LTMLE
        from cleverly.msm import MSM

        duration = {"always": 1.0, "never": 0.0}
        msm = MSM(
            design=lambda label, history, rows: np.column_stack(
                [np.ones(len(rows)), np.full(len(rows), duration[str(label)])]
            ),
            terms=("(intercept)", "a"),
            link=link,
            design_kind="known",
        )
        frame = source.draw("unequal_informative", clusters, 11)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            return LTMLE(
                {"never": 0, "always": 1},
                msm=msm,
                n_folds=1,
                simultaneous=False,
                **source.ltmle_settings(),
            ).fit(frame, outcome="Y", treatment=["A"], baseline=["W1", "W2"], id="cluster")

    @pytest.mark.parametrize("link", ["identity", "logit"])
    def test_the_link_and_term_count(self, link: str, monkeypatch: pytest.MonkeyPatch) -> None:
        family, design = "ltmle_in_sample", IN_SAMPLE_LTMLE_DESIGN
        ship_longitudinal(
            monkeypatch, {(family, design, "msm_identity"): 7, (family, design, "msm_logit"): 8}
        )
        result = self.fit(10, link)
        coefficients = [n for n in result.estimates if n.startswith("msm_regimen[")]
        assert {result.estimand_floors[n] for n in coefficients} == {FEW_CLUSTER_THRESHOLD}
        assert {result.estimand_floor_reasons[n] for n in coefficients} == {
            "outside the measured magnitudes"
        }
        ranges = dict(_inference_status.KIND_RANGES, end_msm_terms=2)
        monkeypatch.setattr(longitudinal_estimator_module, "KIND_RANGES", ranges)
        result = self.fit(10, link)
        # The truncation replay reads the fit's scope too: a replay whose status differs from the
        # fit's is refused.
        assert len(result.diagnostics.truncation_curve(bounds=[0.05])) == len(coefficients)
        want = 7 if link == "identity" else 8
        assert {result.estimand_floors[n] for n in coefficients} == {want}


class TestTheWorkingModelScope:
    """A coefficient reads its entry only when the floor study covers every plan, the projection
    weights and the size of the model (X54 (l) S-l3)."""

    FAMILY = "ltmle_in_sample"
    OUTSIDE = "outside the measured magnitudes"
    ENTRY = 17

    @staticmethod
    def saturated(
        labels: tuple[str, ...], *, link: str = "identity", weights: Any = None, extra: int = 0
    ) -> Any:
        """One indicator per plan but the first, an intercept, and signs of the covariates up to
        five. A few extreme rows would decide the coefficient of a power of ``W1``."""
        from cleverly.msm import MSM

        fill = 5 - len(labels) + extra

        def design(label: Any, horizon: int, w: pd.DataFrame) -> np.ndarray:
            one, two = np.sign(w["W1"].to_numpy(float)), np.sign(w["W2"].to_numpy(float))
            signs = [one, two, one * two, np.sign(w["W1"].abs().to_numpy(float) - 0.67)]
            marks = [np.full(len(w), float(str(label) == name)) for name in labels[1:]]
            return np.column_stack([np.ones(len(w)), *marks, *signs[:fill]])

        return MSM(
            design=design,
            terms=("1", *labels[1:], *(f"sign {k + 1}" for k in range(fill))),
            link=link,
            design_kind="known",
            weights=weights,
            weights_kind=None if weights is None else "known",
        )

    def fit(
        self,
        name: str,
        plans: dict[str, Any],
        msm: Any,
        *,
        family: str | None = None,
        frame: pd.DataFrame | None = None,
        weights: str | None = None,
        **overrides: Any,
    ) -> Any:
        design = law.DESIGNS_BY_NAME[name]
        nodes: dict[str, Any] = law.columns(design)
        outcome = nodes.pop("outcome")
        if design.continuous:
            nodes["continuous_treatment"] = list(nodes["treatment"])
        estimator = designs.subject(
            design, 14, family or self.FAMILY, "estimated", reference=None, msm=msm, **overrides
        )
        estimator.regimens = plans
        if frame is None:
            frame = law.draw(design, 14, "equal40", 3)
        else:
            nodes["baseline"] = [*nodes["baseline"], "V"]
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            return estimator.fit(frame, outcome=outcome, id=law.ID, weights=weights, **nodes)

    def ship(self, monkeypatch: pytest.MonkeyPatch, name: str, **bounds: float) -> None:
        key = (self.FAMILY, law.DESIGNS_BY_NAME[name].package)
        ship_longitudinal(
            monkeypatch, {(*key, f"msm_{link}"): self.ENTRY for link in ("identity", "logit")}
        )
        monkeypatch.setattr(
            _inference_status,
            "MEASURED_MODEL_PLANS",
            {(*key, klass): bound for klass, bound in bounds.items()},
        )

    def reads(self, result: Any) -> tuple[int, str | None]:
        """The one floor and reason of every coefficient of the fit."""
        floors = {result.estimand_floors[n] for n in result.estimates if n.startswith("msm_")}
        reasons = {
            result.estimand_floor_reasons.get(n) for n in result.estimates if n.startswith("msm_")
        }
        assert len(floors) == len(reasons) == 1
        return floors.pop(), reasons.pop()

    @staticmethod
    def cut(threshold: float) -> DynamicRegimen:
        def rule(history: Any) -> np.ndarray:
            return (history["W1"].to_numpy() > threshold).astype(float)

        return DynamicRegimen("rule", (rule, rule), rule_kind="known")

    def test_only_constant_projection_weights_are_measured(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        name = "k2_l2_none_end"
        self.ship(monkeypatch, name)
        plans = {"never": 0, "always": 1}
        weights = {
            "none": (None, True),
            "constant": (lambda label, horizon, w: np.full(len(w), 3.0), True),
            "by plan": (
                lambda label, horizon, w: np.full(len(w), 1.0 + 9.0 * (str(label) == "always")),
                False,
            ),
            "by row": (lambda label, horizon, w: 1.0 + (w["W1"].to_numpy() > 0), False),
        }
        for form, (weight, measured) in weights.items():
            result = self.fit(name, plans, self.saturated(tuple(plans), weights=weight))
            want = (self.ENTRY, None) if measured else (FEW_CLUSTER_THRESHOLD, self.OUTSIDE)
            assert self.reads(result) == want, form

    def test_a_row_of_no_weight_does_not_count(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """An unequal projection weight on a row of observation weight zero changes nothing that
        the fit reads, so the model keeps its entry (X339)."""
        name = "k2_l2_none_end"
        self.ship(monkeypatch, name)
        plans = {"never": 0, "always": 1}
        frame = law.draw(law.DESIGNS_BY_NAME[name], 14, "equal40", 3)
        frame["V"], frame["omega"] = 0.5 * frame["W1"], 1.0
        frame.loc[frame.index[[3, 300]], ["W1", "omega"]] = (9.0, 0.0)
        model = self.saturated(
            tuple(plans), weights=lambda label, horizon, w: 1.0 + 4.0 * (w["W1"].to_numpy() > 8.0)
        )
        weighted = self.fit(name, plans, model, frame=frame, weights="omega")
        assert self.reads(weighted) == (self.ENTRY, None)
        assert self.reads(self.fit(name, plans, model, frame=frame)) == (
            FEW_CLUSTER_THRESHOLD,
            self.OUTSIDE,
        )

    def test_a_rule_needs_its_follow_share(self, monkeypatch: pytest.MonkeyPatch) -> None:
        name = "k2_l2_none_end"
        plans = {"never": 0, "always": 1, "rule": self.cut(0.0)}
        model = self.saturated(tuple(plans))
        for bound, want in (
            (0.0, (self.ENTRY, None)),
            (0.99, (FEW_CLUSTER_THRESHOLD, self.OUTSIDE)),
        ):
            self.ship(monkeypatch, name, rule=bound)
            assert self.reads(self.fit(name, plans, model)) == want
        self.ship(monkeypatch, name)
        assert self.reads(self.fit(name, plans, model)) == (FEW_CLUSTER_THRESHOLD, self.OUTSIDE)

    @pytest.mark.parametrize(("top", "measured"), [(0.6, True), (0.9, False)])
    def test_a_density_keeps_the_cap(
        self, monkeypatch: pytest.MonkeyPatch, top: float, measured: bool
    ) -> None:
        name = "k2_l2_none_end"
        self.ship(monkeypatch, name, stochastic=0.0)
        density = TestAFitReadsItsOwnScope.density(top)
        plans = {"never": 0, "always": 1, "q": DynamicRegimen("q", (density, density))}
        result = self.fit(name, plans, self.saturated(tuple(plans)))
        want = (self.ENTRY, None) if measured else (FEW_CLUSTER_THRESHOLD, self.OUTSIDE)
        assert self.reads(result) == want

    def test_a_shift_needs_its_size_and_route(self, monkeypatch: pytest.MonkeyPatch) -> None:
        name = "k1_lc_none_end"
        self.ship(monkeypatch, name, policy=0.478)

        def plans(size: float) -> dict[str, Any]:
            return {
                label: DynamicRegimen(label, (Shift(delta, cap=None),))
                for label, delta in (("natural", 0.0), ("up", size))
            }

        model = self.saturated(("natural", "up"))
        outside = (FEW_CLUSTER_THRESHOLD, self.OUTSIDE)
        assert self.reads(self.fit(name, plans(0.2), model)) == (self.ENTRY, None)
        assert self.reads(self.fit(name, plans(1.5), model)) == outside
        assert self.reads(self.fit(name, plans(0.2), model, ratio="density")) == outside

    @pytest.mark.parametrize(("bound", "measured"), [("auto", True), (0.02, True), (0.2, False)])
    def test_a_bound_that_clips_reads_no_entry(
        self, monkeypatch: pytest.MonkeyPatch, bound: Any, measured: bool
    ) -> None:
        """A coefficient has no truncation status, so the truncation that withholds the plan
        means' intervals takes it off its entry."""
        name = "k3_l2_censored_end"
        self.ship(monkeypatch, name)
        plans = {"never": 0, "always": 1}
        bounds = bound if bound == "auto" else (bound, 1.0)
        result = self.fit(name, plans, self.saturated(tuple(plans)), g_bounds=bounds)
        want = (self.ENTRY, None) if measured else (FEW_CLUSTER_THRESHOLD, self.OUTSIDE)
        assert self.reads(result) == want
        means = self.fit_means(name, plans, g_bounds=bounds)
        clipped = "truncated_cumulative_plugin"
        assert (means["ey_regimen[always]"].inference == clipped) == (not measured)

    @pytest.mark.parametrize("form", ["row", "cluster", "combined", "nearly collinear"])
    def test_a_term_between_clusters_reads_no_entry(
        self, monkeypatch: pytest.MonkeyPatch, form: str
    ) -> None:
        """A covariate with one value per cluster is learned from the clusters alone, also where
        only a difference of two terms has one value per cluster, however small it is."""
        from cleverly.msm import MSM

        name = "k2_l2_none_end"
        self.ship(monkeypatch, name)
        frame = law.draw(law.DESIGNS_BY_NAME[name], 14, "equal40", 3)
        generator = np.random.default_rng(5)
        if form == "row":
            frame["V"] = generator.standard_normal(len(frame))
        else:
            codes = frame[law.ID].astype("category").cat.codes
            frame["V"] = generator.standard_normal(14)[codes]
            if form == "nearly collinear":
                frame["V"] *= 3e-5
            if form != "cluster":
                frame["V"] += frame["W1"]

        def design(label: Any, horizon: int, w: pd.DataFrame) -> np.ndarray:
            treated = float(str(label) == "always")
            v, w1 = w["V"].to_numpy(float), w["W1"].to_numpy(float)
            return np.column_stack([np.ones(len(w)), np.full(len(w), treated), v, treated * v, w1])

        model = MSM(design=design, terms=("1", "s", "V", "sV", "W1"), design_kind="known")
        result = self.fit(name, {"never": 0, "always": 1}, model, frame=frame)
        want = (self.ENTRY, None) if form == "row" else (FEW_CLUSTER_THRESHOLD, self.OUTSIDE)
        assert self.reads(result) == want

    def test_the_terms_are_read_one_plan_at_a_time(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """A difference between plans that varies only by cluster keeps the entry: ``LTMLE`` asks
        about each plan's own terms, as its floor study was read."""
        from cleverly.msm import MSM

        name = "k2_l2_none_end"
        self.ship(monkeypatch, name)
        frame = law.draw(law.DESIGNS_BY_NAME[name], 14, "equal40", 3)
        frame["V"] = np.where(frame[law.ID].astype("category").cat.codes % 2, 1.0, -1.0)

        def design(label: Any, horizon: int, w: pd.DataFrame) -> np.ndarray:
            treated = float(str(label) == "always")
            term = w["W1"].to_numpy(float) + 0.1 * treated * w["V"].to_numpy(float)
            w2 = w["W2"].to_numpy(float)
            one = np.ones(len(w))
            return np.column_stack([one, treated * one, term, treated * term, w2])

        model = MSM(design=design, terms=("1", "s", "U", "sU", "W2"), design_kind="known")
        result = self.fit(name, {"never": 0, "always": 1}, model, frame=frame)
        assert self.reads(result) == (self.ENTRY, None)

    @pytest.mark.parametrize(("holding", "measured"), [(2, False), (14, True)])
    def test_a_subgroup_of_few_clusters_reads_no_entry(
        self, monkeypatch: pytest.MonkeyPatch, holding: int, measured: bool
    ) -> None:
        """The two coefficients of a subgroup that two clusters hold are learned from those two.
        The other coefficients of the model keep the entry."""
        from cleverly.msm import MSM

        name = "k2_l2_none_end"
        self.ship(monkeypatch, name)
        frame = law.draw(law.DESIGNS_BY_NAME[name], 14, "equal40", 3)
        draws = np.random.default_rng(5).uniform(size=len(frame))
        frame["V"] = ((frame[law.ID] < holding) & (draws < 0.3)).astype(float)

        def design(label: Any, horizon: int, w: pd.DataFrame) -> np.ndarray:
            treated = float(str(label) == "always")
            v, w1 = w["V"].to_numpy(float), w["W1"].to_numpy(float)
            return np.column_stack([np.ones(len(w)), np.full(len(w), treated), w1, v, treated * v])

        model = MSM(design=design, terms=("1", "s", "W1", "V", "sV"), design_kind="known")
        result = self.fit(name, {"never": 0, "always": 1}, model, frame=frame)
        for term in model.terms:
            own = measured or term not in ("V", "sV")
            want = (self.ENTRY, None) if own else (FEW_CLUSTER_THRESHOLD, self.OUTSIDE)
            estimate = result[f"msm_regimen[{term}]"]
            assert (estimate.estimand_floor, estimate.floor_reason) == want, term

    @staticmethod
    def treated_by_cluster(name: str, holding: int, clusters: int = 14) -> pd.DataFrame:
        """A draw whose first ``holding`` clusters alone hold the rows treated at node one."""
        frame = law.draw(law.DESIGNS_BY_NAME[name], clusters, "equal40", 3)
        frame["A1"] = (frame[law.ID] < holding).astype(float)
        frame["V"] = 0.5 * frame["W1"]
        return frame

    @pytest.mark.parametrize(
        ("holding", "want"),
        [
            (2, "no_cluster_variance_plugin"),
            (3, "few_cluster_estimand_plugin"),
            (10, "influence_curve"),
        ],
    )
    def test_a_plan_followed_in_few_clusters_is_labelled_as_its_mean(
        self, monkeypatch: pytest.MonkeyPatch, holding: int, want: str
    ) -> None:
        """With one entry for both, a coefficient that reads a plan followed in few clusters takes
        the status that the plan's own contrast takes."""
        name, plans = "k2_l2_none_end", {"never": 0, "always": 1}
        key = ("ltmle_in_sample", law.DESIGNS_BY_NAME[name].package)
        ship_longitudinal(
            monkeypatch, {(*key, "msm_identity"): 8, (*key, "contrast_always_never"): 8}
        )
        frame = self.treated_by_cluster(name, holding, clusters=20)
        fitted = self.fit(name, plans, self.saturated(tuple(plans)), frame=frame)
        coefficient = fitted["msm_regimen[always]"]
        twin = self.fit_means(name, plans, frame=frame)["ate_regimen[always vs never]"]
        assert coefficient.inference == twin.inference == want
        assert coefficient.effective_clusters == twin.effective_clusters == holding
        if holding < 3:
            return
        # Only the status reads the followers: the interval counts the clusters that decide the
        # coefficient, which is more of them.
        assert holding - 2 < coefficient.reference_df <= 18
        assert twin.reference_df == holding - 2

    def test_a_curve_plan_followed_in_few_clusters_reads_no_entry(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        name, plans = "k2_l2_none_survival", {"never": 0, "always": 1}
        base = self.saturated(tuple(plans))

        def design(label: Any, horizon: int, w: pd.DataFrame) -> np.ndarray:
            return np.column_stack([base.design(label, horizon, w), np.full(len(w), horizon)])

        model = replace(base, design=design, terms=(*base.terms, "t"))
        family = "ltmle_in_sample"
        ship_longitudinal(
            monkeypatch, {(family, law.DESIGNS_BY_NAME[name].package, "msm_identity"): 12}
        )
        want = {2: (FEW_CLUSTER_THRESHOLD, self.OUTSIDE), 14: (12, None)}
        for holding, reading in want.items():
            frame = self.treated_by_cluster(name, holding)
            if holding == 14:
                frame["A1"] = law.draw(law.DESIGNS_BY_NAME[name], 14, "equal40", 3)["A1"]
            assert self.reads(self.fit(name, plans, model, frame=frame)) == reading

    @pytest.mark.parametrize("family", ["ltmle_in_sample", "ltmle_cross_fitted"])
    def test_the_declared_mechanism_reads_the_entry_of_the_known_fits(
        self, monkeypatch: pytest.MonkeyPatch, family: str
    ) -> None:
        """The study's known fits give the true probabilities as learners, which read 40. The same
        probabilities declared give the same numbers and read the entry."""
        name = "k2_l2_censored_end"
        design = law.DESIGNS_BY_NAME[name]
        ship_longitudinal(monkeypatch, {(family, design.package, "msm_identity"): 8})
        nodes: dict[str, Any] = law.columns(design)
        outcome = nodes.pop("outcome")
        frame = law.draw(design, 10, "equal40", 102)
        earlier = [np.zeros(len(frame)), frame["L2"].fillna(0.0).to_numpy()]
        w1, w2 = frame["W1"].to_numpy(), frame["W2"].to_numpy()
        declared = {
            "treatment_probabilities": np.stack(
                [law.treatment_probabilities(design, w2, past) for past in earlier], axis=1
            ),
            "censoring_probabilities": np.column_stack(
                [1.0 - law.censoring_probability(w1, past) for past in earlier]
            ),
        }
        results = [
            working_models.subject(design, 10, f"{family}_known_identity").fit(
                frame, outcome=outcome, id=law.ID, **nodes, **extra
            )
            for extra in ({}, declared)
        ]
        for name_, learned in results[0].estimates.items():
            known = results[1][name_]
            np.testing.assert_allclose(
                (learned.psi, learned.std_error, *learned.ci),
                (known.psi, known.std_error, *known.ci),
                rtol=1e-9,
                atol=1e-12,
            )
        assert self.reads(results[0]) == (FEW_CLUSTER_THRESHOLD, self.OUTSIDE)
        assert self.reads(results[1]) == (8, None)

    def test_a_contrast_of_two_moving_plans_has_no_entry(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """With the rule as the baseline plan, the density's coefficient is their contrast, which
        reads 40 as a contrast. The other coefficients keep the entry."""
        name = "k2_l2_none_end"
        self.ship(monkeypatch, name, rule=0.0, stochastic=0.0)
        density = TestAFitReadsItsOwnScope.density(0.6)
        moving = DynamicRegimen("q", (density, density))
        rule = self.cut(0.0)
        first = self.fit(
            name,
            {"rule": rule, "never": 0, "q": moving},
            self.saturated(("rule", "never", "q")),
        )
        name_of = "msm_regimen[{}]".format
        assert first.estimand_floors[name_of("q")] == FEW_CLUSTER_THRESHOLD
        assert first.estimand_floor_reasons == {name_of("q"): "two non-static regimens"}
        assert {first.estimand_floors[name_of(t)] for t in ("1", "never")} == {self.ENTRY}
        static = self.fit(
            name,
            {"never": 0, "rule": rule, "q": moving},
            self.saturated(("never", "rule", "q")),
        )
        assert self.reads(static) == (self.ENTRY, None)

    @pytest.mark.parametrize("family", ["ltmle_in_sample", "ltmle_cross_fitted"])
    @pytest.mark.parametrize("verified", [False, True])
    def test_a_curve_reads_its_entry_on_both_families(
        self, family: str, verified: bool, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """The study's competing-risk model with the shipped and earlier measured floors."""
        name, link = "k2_l2_none_competing", "log"
        design = law.DESIGNS_BY_NAME[name]
        if verified:
            ship_longitudinal(monkeypatch, {(family, design.package, f"msm_{link}"): 30})
        nodes: dict[str, Any] = law.columns(design)
        outcome = nodes.pop("outcome")
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            result = working_models.subject(design, 39, f"{family}_estimated_{link}").fit(
                law.draw(design, 39, "equal40", 4), outcome=outcome, id=law.ID, **nodes
            )
        entry = _inference_status.LONGITUDINAL_ESTIMAND_FLOORS[
            (family, design.package, f"msm_{link}")
        ]
        if verified:
            assert entry == 30 < FEW_CLUSTER_THRESHOLD
            assert self.reads(result) == (entry, None)
        else:
            assert entry == FEW_CLUSTER_THRESHOLD
            assert self.reads(result) == (entry, "floor not verified for this version")

    def test_another_term_count_reads_forty(self, monkeypatch: pytest.MonkeyPatch) -> None:
        name = "k2_l2_none_end"
        self.ship(monkeypatch, name)
        plans = {"never": 0, "always": 1}
        result = self.fit(name, plans, self.saturated(tuple(plans), extra=1))
        assert self.reads(result) == (FEW_CLUSTER_THRESHOLD, self.OUTSIDE)

    def test_an_identity_entry_covers_the_means_it_can_equal(self) -> None:
        """A saturated identity model reports the plan means and contrasts with nearly
        their own standard errors, so its entry is no lower than theirs, on every design."""
        name = "k2_l2_none_end"
        plans = {
            "never": 0,
            "always": 1,
            "first": Regimen("first", (1, 0)),
            "last": Regimen("last", (0, 1)),
        }
        result = self.fit(name, plans, self.saturated(tuple(plans)))
        # The covariate column keeps the count at five and moves the coefficients off the plan
        # means, so compare the interval where the model is saturated.
        exact = self.fit(name, plans, self.saturated(tuple(plans), extra=-1))
        apart = self.fit_means(name, plans)
        for plan in ("always", "first", "last"):
            own, twin = exact[f"msm_regimen[{plan}]"], apart[f"ate_regimen[{plan} vs never]"]
            assert own.psi == pytest.approx(twin.psi, rel=1e-6)
            # A coefficient's curve is corrected for the leverage of its cells and a contrast's is
            # not, so the standard errors are close and not equal.
            assert own.std_error == pytest.approx(twin.std_error, rel=0.02)
        assert len(result.estimates) == 5
        entries = _inference_status.LONGITUDINAL_ESTIMAND_FLOORS
        for (family, design, kind), entry in entries.items():
            if not kind.startswith("msm_"):
                assert entries[(family, design, "msm_identity")] >= entry, (family, design, kind)

    def fit_means(
        self,
        name: str,
        plans: dict[str, Any],
        *,
        frame: pd.DataFrame | None = None,
        **overrides: Any,
    ) -> Any:
        design = law.DESIGNS_BY_NAME[name]
        nodes: dict[str, Any] = law.columns(design)
        if frame is None:
            frame = law.draw(design, 14, "equal40", 3)
        else:
            nodes["baseline"] = [*nodes["baseline"], "V"]
        outcome = nodes.pop("outcome")
        estimator = designs.subject(design, 14, self.FAMILY, "estimated", **overrides)
        estimator.regimens = plans
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            return estimator.fit(frame, outcome=outcome, id=law.ID, **nodes)


# ------------------------------------------------------------ test 8, derived estimates


def _model(
    columns: Any = None,
    *,
    terms: tuple[str, ...] = ("1", "a", "V", "aV"),
    link: str = "logit",
    weights: Any = None,
) -> Any:
    """A declared working model, ``(1, a, V, aV)`` unless ``columns(a, w)`` says otherwise."""
    from cleverly.msm import MSM

    def design(a: Any, w: pd.DataFrame) -> np.ndarray:
        if columns is None:
            v = w["V"].to_numpy(float)
            parts: tuple[Any, ...] = (1.0, float(a), v, float(a) * v)
        else:
            parts = columns(float(a), w)
        return np.column_stack([np.broadcast_to(np.asarray(part, float), len(w)) for part in parts])

    return MSM(
        design=design,
        terms=terms,
        link=link,
        design_kind="known",
        weights=weights,
        weights_kind=None if weights is None else "known",
    )


class TestThePointModelScope:
    """A point working-model or projection coefficient reads its entry only when the study's scope
    covers the model: its terms, two arms, equal projection weights, terms that vary within
    clusters over both arms together, and enough clusters behind the coefficient (X339).

    The fits hold 32 clusters of 40 rows: smaller clusters take the sparse-arm label, which hides
    the status that the floor sets."""

    CLUSTERS = 32
    ENTRY = 17
    OUT = (FEW_CLUSTER_THRESHOLD, OUTSIDE_MODEL, UNMEASURED_ESTIMAND_STATUS)
    IN = (ENTRY, None, "influence_curve")
    FAMILIES = ("tmle_in_sample", "tmle_stacked", "drtmle_cross_fitted_known_mechanism")
    KINDS = ("msm_logit", "cate_projection", "log_crr_projection")

    @pytest.fixture(autouse=True)
    def shipped(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """One entry for every kind, so an estimate at 40 lost it to a check."""
        ship_point(
            monkeypatch,
            {(family, kind): self.ENTRY for family in self.FAMILIES for kind in self.KINDS},
        )

    def frame(self, seed: int = 1, *, arms: int = 2) -> pd.DataFrame:
        """Rows of ``W`` and ``V`` drawn by row, a site sign ``S`` and a binary outcome."""
        rng = np.random.default_rng([339, seed])
        cluster = np.repeat(np.arange(self.CLUSTERS), 40)
        n = len(cluster)
        w, v = rng.normal(size=n), rng.normal(size=n)
        g1 = expit(0.4 * w)
        a = (rng.random(n) < g1).astype(float) if arms == 2 else rng.integers(arms, size=n) * 1.0
        effect = rng.choice([-0.2, 0.2], self.CLUSTERS)[cluster]
        y = (rng.random(n) < expit(-0.4 + 0.4 * w + 0.5 * a + effect)).astype(float)
        sign = np.where(cluster % 2, 1.0, -1.0)
        return pd.DataFrame(
            {"Y": y, "A": a, "W": w, "V": v, "S": sign, "id": cluster, "g1": g1, "g0": 1 - g1}
        )

    @staticmethod
    def fit(
        form: Any,
        frame: pd.DataFrame,
        *,
        family: str = "tmle_in_sample",
        covariates: tuple[str, ...] = ("W", "V"),
        roles: dict[str, Any] | None = None,
        **overrides: Any,
    ) -> Any:
        """A fit of ``form``: a working model, or the scale of a projection on ``(1, V)``."""
        from sklearn.linear_model import LinearRegression

        from cleverly.bases import Linear, Modifiers
        from cleverly.effect_modification import EffectModification
        from cleverly.estimators import DRTMLE
        from cleverly.learners import GLM
        from tests.studies.canonical_drtmle import ColumnLogistic

        options: dict[str, Any] = {
            "outcome_learner": GLM(),
            "estimands": None,
            "random_state": 1,
            "cross_fit": family != "tmle_in_sample",
        }
        if family != "tmle_in_sample":
            options["n_folds"] = 5
        if isinstance(form, str):
            form = EffectModification(Linear(["V"]), Modifiers(["V"]), form)
        options["msm" if hasattr(form, "link") else "effect_modification"] = form
        roles = dict(roles or {})
        method = TMLE
        if family.startswith("drtmle"):
            method = DRTMLE
            roles["treatment_probabilities"] = {1.0: "g1", 0.0: "g0"}
            options.update(
                reduced_crossfit="foldwise",
                reduced_outcome_learner=LinearRegression(),
                reduced_mechanism_residual_learner=LinearRegression(),
                reduced_treatment_learner=ColumnLogistic(),
                g_bounds=(0.01, 0.99),
            )
        else:
            options.update(treatment_learner=GLM(), simultaneous=False)
        options.update(overrides)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            return (
                method(**options)
                .fit(
                    frame,
                    outcome="Y",
                    treatment="A",
                    covariates=list(covariates),
                    **{"id": "id", **roles},
                )
                .single()
            )

    @staticmethod
    def reads(result: Any) -> dict[str, tuple[int, str | None, str]]:
        """The floor, reason and status of every coefficient, by its term."""
        return {
            name.partition("[")[2][:-1]: (
                estimate.estimand_floor,
                estimate.floor_reason,
                estimate.inference,
            )
            for name, estimate in result.estimates.items()
            if "[" in name
        }

    def check(self, result: Any, *, lost: Any = ()) -> None:
        """Every coefficient keeps the entry but ``lost``, a set of terms or ``"all"``."""
        reads = self.reads(result)
        assert reads
        if lost != "all":
            assert set(lost) <= set(reads)
        assert reads == {
            term: self.OUT if lost == "all" or term in lost else self.IN for term in reads
        }

    # ------------------------------------------------------------- the whole model

    def test_the_model_itself_needs_the_measured_terms(self) -> None:
        """Test 1: a model of one term with three strata reports four names, and is not a model of
        four terms."""
        frame = self.frame()
        frame["G"] = np.arange(len(frame)) % 3
        result = self.fit(
            _model(lambda a, w: (1.0,), terms=("1",)),
            frame,
            covariates=("W", "V", "G"),
            roles={"strata": ["G"]},
        )
        assert sum(name.startswith("msm[") for name in result.estimates) == 4
        assert self.reads(result)["1"] == self.OUT

    @pytest.mark.parametrize("family", ["tmle_in_sample", "tmle_stacked"])
    @pytest.mark.parametrize(
        ("form", "weight", "measured"),
        [
            ("none", None, True),
            ("constant", lambda a, w: np.full(len(w), 3.0), True),
            ("rounding", lambda a, w: 1.0 + 1e-13 * (w["W"].to_numpy() > 0), True),
            ("by row", lambda a, w: np.exp(w["W"].to_numpy()), False),
            ("by arm", lambda a, w: np.full(len(w), 1.0 + float(a)), False),
            ("small", lambda a, w: 1.0 + 1e-9 * (w["W"].to_numpy() > 0), False),
        ],
    )
    def test_only_equal_projection_weights_are_measured(
        self, family: str, form: str, weight: Any, measured: bool
    ) -> None:
        """Test 2. The support label reads experimental either way; its reason gains the floor's."""
        result = self.fit(_model(weights=weight), self.frame(), family=family)
        self.check(result, lost=() if measured else "all")
        support = result["msm[aV]"].support.reason
        shown = str(STATUS_RECORDS[UNMEASURED_ESTIMAND_STATUS].shown_reason)
        assert (shown in support) == (not measured)

    @pytest.mark.parametrize(
        ("family", "form"),
        [
            *(
                (family, form)
                for family in FAMILIES[:2]
                for form in ("msm", "difference", "log_ratio")
            ),
            (FAMILIES[2], "difference"),
        ],
    )
    @pytest.mark.parametrize("level", ["row", "site"])
    def test_a_covariate_by_site_reads_no_entry(self, family: str, form: str, level: str) -> None:
        """Test 3: every coefficient of the model leaves the entry, the intercept too. Its own
        share of clusters is above the bound, so the share does not decide it."""
        frame = self.frame()
        if level == "site":
            frame["V"] = np.random.default_rng(5).normal(size=self.CLUSTERS)[frame["id"]]
        model = _model() if form == "msm" else form
        result = self.fit(model, frame, family=family)
        self.check(result, lost="all" if level == "site" else ())
        evaluated = result.nuisance.msm if form == "msm" else result.nuisance.effect_modification
        design = evaluated.design if form == "msm" else evaluated.design[:, None, :]
        shares = _model_scope.cluster_shares(
            design, np.ones(design.shape[:2]), result.data.cluster, result.data.weights
        )
        assert shares[0] > 0.75

    @pytest.mark.parametrize("family", FAMILIES[:2])
    @pytest.mark.parametrize(
        ("columns", "measured"),
        [
            # One value per site only after another term is taken off.
            (lambda a, w: (1.0, a, w["W"], w["W"] + w["S"]), False),
            # Nearly collinear, and the fit accepts it.
            (lambda a, w: (1.0, a, w["W"], w["W"] + 3e-5 * w["S"]), False),
            # Every arm varies by row, and their difference by site.
            (lambda a, w: (1.0, a, w["W"] + 0.1 * a * w["S"], a * (w["W"] + 0.1 * w["S"])), False),
            # A shifted covariate by row is still one.
            (lambda a, w: (1.0, a, 100.0 + w["W"], a * (100.0 + w["W"])), True),
            (lambda a, w: (1.0, a, w["W"], w["V"]), True),
        ],
        ids=["combined", "nearly collinear", "between arms", "shifted", "two by row"],
    )
    def test_a_combination_by_site_reads_no_entry(
        self, family: str, columns: Any, measured: bool
    ) -> None:
        """Test 3: the check reads every combination of the terms, over both arms together."""
        result = self.fit(_model(columns), self.frame(), family=family, covariates=("W", "V", "S"))
        self.check(result, lost=() if measured else "all")

    def test_a_little_variation_within_one_site_passes(self) -> None:
        """Test 3 records what the check does not ask: a site sign with 1% noise in one site keeps
        the entry. No study gives a threshold, and pilots found no shortfall there."""
        frame = self.frame()
        frame["V"] = frame["S"] + 0.01 * frame["W"] * (frame["id"] == 0)
        self.check(self.fit(_model(), frame))

    # ------------------------------------------------------------- one coefficient

    @pytest.mark.parametrize("family", FAMILIES)
    def test_a_subgroup_of_few_clusters_takes_its_own_coefficients_off(self, family: str) -> None:
        """Test 4: six of 32 clusters hold the subgroup, and the other coefficients stay."""
        frame = self.frame()
        rng = np.random.default_rng(6)
        frame["V"] = ((frame["id"] < 6) & (rng.random(len(frame)) < 0.5)).astype(float)
        if family.startswith("drtmle"):
            self.check(self.fit("difference", frame, family=family), lost={"V"})
        else:
            self.check(self.fit(_model(), frame, family=family), lost={"V", "aV"})

    @pytest.mark.parametrize("family", FAMILIES)
    def test_a_skewed_covariate_reads_no_entry(self, family: str) -> None:
        """Test 4: a lognormal covariate whose extreme rows sit in few clusters."""
        frame = self.frame()
        frame["V"] = np.exp(np.random.default_rng(3).normal(size=len(frame)))
        reads = self.reads(self.fit("difference", frame, family=family))
        assert reads["V"] == self.OUT

    @pytest.mark.parametrize(("nudge", "measured"), [(-1e-6, False), (0.0, True), (1e-6, True)])
    def test_the_share_bound_is_inclusive(
        self, monkeypatch: pytest.MonkeyPatch, nudge: float, measured: bool
    ) -> None:
        """Test 4, on explicit matrices. The slope on a balanced sign reads three of four clusters,
        a share of exactly .75; a share below it leaves the entry."""
        cluster = np.repeat(np.arange(4), 2)
        sign = np.tile([1.0, -1.0], 4)
        fourth = cluster == 3
        design = np.column_stack([np.ones(8), np.where(fourth, 0.0, sign)])
        observation = np.ones(8)
        share = _model_scope.cluster_shares(
            design[:, None, :], np.ones((8, 1)), cluster, observation
        )[1]
        assert share == pytest.approx(0.75, rel=1e-12)
        from cleverly.estimators import _estimand_kinds

        exact = np.array([1.0, 0.75 * (1.0 + nudge)])
        monkeypatch.setattr(_estimand_kinds, "cluster_shares", lambda *args: exact)
        nuisance = SimpleNamespace(
            msm=None, effect_modification=SimpleNamespace(terms=("1", "V"), design=design)
        )
        data = SimpleNamespace(n_arms=2, cluster=cluster, weights=observation)
        scope = point_model_scope(nuisance, data)
        assert scope is not None
        assert scope.reason("1") is None
        assert (scope.reason("V") is None) == measured

    # ------------------------------------------------------------- other treatments

    @pytest.mark.parametrize("form", ["msm", "difference"])
    def test_three_arms_read_no_entry(self, form: str) -> None:
        """Test 5. The same arrays on two arms pass every other check."""
        from cleverly.bases import Linear, Modifiers
        from cleverly.effect_modification import EffectModification
        from cleverly.learners import GLM

        model: Any = _model()
        if form != "msm":
            model = EffectModification(
                Linear(["V"]), Modifiers(["V"]), "difference", treatment=1.0, reference=0.0
            )
        result = self.fit(model, self.frame(arms=3), treatment_learner=GLM(family="multinomial"))
        self.check(result, lost="all")
        two = SimpleNamespace(n_arms=2, cluster=result.data.cluster, weights=result.data.weights)
        scope = point_model_scope(result.nuisance, two)
        assert scope is not None and scope.reasons is not None
        assert set(scope.reasons.values()) == {None}

    def test_a_dose_reads_no_entry(self) -> None:
        """Test 6: a dose stores its weights as one row and its design by node."""
        from cleverly.learners import GLM
        from cleverly.msm import MSM

        frame = self.frame()
        frame["A"] = 0.4 * frame["W"] + np.random.default_rng(8).normal(size=len(frame))
        result = self.fit(
            MSM.linear(modifiers=("V",), link="logit", doses=(-1.0, 1.0)),
            frame,
            density_bins=4,
            treatment_learner=GLM(),
            roles={"treatment_kind": "continuous"},
        )
        self.check(result, lost="all")

    def test_a_row_of_no_weight_does_not_count(self) -> None:
        """Test 7: an unequal projection weight on a row of observation weight zero."""
        frame = self.frame()
        frame["omega"] = 1.0
        frame.loc[[3, 700], ["omega", "W"]] = (0.0, 9.0)

        def weight(a: Any, w: pd.DataFrame) -> np.ndarray:
            return 1.0 + 4.0 * (w["W"].to_numpy(float) > 8.0)

        def fitted(**roles: Any) -> Any:
            return self.fit(_model(weights=weight), frame, roles=roles)

        self.check(fitted(weights="omega"))
        self.check(fitted(), lost="all")

    # ------------------------------------------------------------------- the routes

    @staticmethod
    def by_row(a: Any, w: pd.DataFrame) -> np.ndarray:
        return np.exp(w["W"].to_numpy(float))

    @pytest.mark.parametrize("measured", [True, False])
    def test_a_replay_reads_what_the_fit_read(self, tmp_path: Any, measured: bool) -> None:
        """Test 9: a retarget, a truncation curve and a loaded result read the stored arrays."""
        import cleverly

        result = self.fit(_model(weights=None if measured else self.by_row), self.frame())
        lost = () if measured else "all"
        self.check(result, lost=lost)
        estimates, _ = result.estimator.retarget(result.data, result.nuisance, estimands=("msm",))
        self.check(SimpleNamespace(estimates=estimates), lost=lost)
        assert len(result.diagnostics.truncation_curve(bounds=[0.05])) == 4
        result.save(tmp_path / "fit")
        self.check(cleverly.load(tmp_path / "fit"), lost=lost)

    @pytest.mark.parametrize("measured", [True, False])
    def test_the_jackknife_and_missing_data_read_the_model(self, measured: bool) -> None:
        """Test 9: a stacked jackknife, a missing outcome, a missing treatment and the composite
        route each build the scope from their own arrays."""
        lost = () if measured else "all"
        model = _model(weights=None if measured else self.by_row)
        result = self.fit(model, self.frame(), family="tmle_stacked", cluster_variance="jackknife")
        assert {read[:2] for read in self.reads(result).values()} == {
            (self.IN if measured else self.OUT)[:2]
        }
        rng = np.random.default_rng(9)
        frame = self.frame()
        frame["D"] = (rng.random(len(frame)) < 0.9).astype(float)
        frame.loc[frame["D"] == 0, "Y"] = np.nan
        self.check(self.fit(model, frame, roles={"delta": "D"}), lost=lost)
        frame = self.frame()
        frame["DA"] = (rng.random(len(frame)) < 0.9).astype(float)
        frame.loc[frame["DA"] == 0, "A"] = np.nan
        result = self.fit(model, frame, roles={"treatment_delta": "DA"})
        assert result.extra["missing_data"] == "composite"
        self.check(result, lost=lost)

    def test_a_fit_outside_the_families_reads_no_model(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Test 9: repeats, a bound no study ran and a fit without clusters keep the default floor
        and never build the scope."""
        module = importlib.import_module("cleverly.estimators.tmle")

        def refuse(*args: Any) -> None:
            raise AssertionError("the model was read")

        monkeypatch.setattr(module, "point_model_scope", refuse)
        model = _model(weights=self.by_row)
        for overrides in ({"repeats": 2}, {"g_bounds": (0.2, 0.8)}):
            result = self.fit(model, self.frame(), family="tmle_stacked", **overrides)
            assert set(self.reads(result).values()) == {(None, None, "influence_curve")}
        assert set(self.reads(self.fit(model, self.frame(), roles={"id": None}))) == {
            "1",
            "a",
            "V",
            "aV",
        }

    def test_a_stratum_name_forwards_the_scope(self) -> None:
        """Test 9: the classifier calls itself for a stratum's coefficient, which has no kind."""
        frame = self.frame()
        frame["G"] = np.arange(len(frame)) % 2
        result = self.fit("difference", frame, covariates=("W", "V", "G"), roles={"strata": ["G"]})
        assert {read[0] for read in self.reads(result).values()} == {FEW_CLUSTER_THRESHOLD}

    def test_the_readers_of_the_status(self) -> None:
        """Test 9: the bootstrap summary carries the floor. The marginal bound refuses a working
        model as another functional before it reads any status, so it refuses as it did."""
        from cleverly.sensitivity.marginal import marginal_bound_refusal

        inside = self.fit(_model(), self.frame(), n_bootstrap=20)
        assert not inside["msm[aV]"].bootstrap.below_floor
        result = self.fit(_model(weights=self.by_row), self.frame(), n_bootstrap=20)
        estimate = result["msm[aV]"]
        assert (estimate.bootstrap.below_floor, estimate.bootstrap.cluster_floor) == (False, None)
        for shown in (estimate, estimate.bootstrap):
            assert not any(c.code == "few_clusters" for c in shown.cautions)
        assert result.inference_status == UNMEASURED_ESTIMAND_STATUS
        refusal = marginal_bound_refusal(result)
        assert refusal is not None and refusal == marginal_bound_refusal(inside)

    @pytest.mark.parametrize("thinned", [False, True], ids=["few rows", "sparse arm"])
    def test_the_floor_status_hides_no_sparse_warning(self, thinned: bool) -> None:
        """The floor status outranks the sparse-arm one. The summary still says first that few
        rows, or a sparse arm, decide the coefficient, as it did while the model read its entry."""
        from cleverly._summary import vocabulary
        from cleverly._summary._estimates import plain_status_reason

        frame = self.frame()
        if thinned:
            frame = frame.groupby("id").head(10)
        result = self.fit(_model(weights=self.by_row), frame)
        self.check(result, lost="all")
        warned = {
            term: plain_status_reason(result[f"msm[{term}]"]) for term in ("1", "a", "V", "aV")
        }
        plain = STATUS_RECORDS[UNMEASURED_ESTIMAND_STATUS].plain_reason
        rows = f"{vocabulary.SPARSE_ROWS} {plain}"
        if thinned:
            assert warned["1"] == rows
            assert warned["a"] == f"{vocabulary.SPARSE_ARM_PROJECTION} {plain}"
        else:
            assert (warned["1"], warned["a"]) == (rows, plain)
        estimate = result["msm[1]"]
        finding = next(c for c in estimate.cautions if c.code == "few_rows")
        assert finding.count is not None and finding.line is not None
        assert finding.count < finding.line
        text = result.summary().note("interval_assumptions").text
        worst = min(
            c.count
            for e in result.estimates.values()
            for c in e.cautions
            if c.code == "few_rows" and c.where == e.name and c.count is not None
        )
        assert any(
            "msm[1]" in line and f"{worst:,.0f} effective rows" in line
            for line in text.splitlines()
        )

    def test_a_coefficient_below_its_entry_keeps_the_sparse_warning(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """The same for the study's own model below its entry, and for an arm without a count."""
        from cleverly._summary import vocabulary
        from cleverly._summary._estimates import plain_status_reason

        ship_point(monkeypatch, {("tmle_in_sample", "msm_logit"): 35})
        result = self.fit(_model(), self.frame().groupby("id").head(10))
        estimate = result["msm[a]"]
        assert estimate.inference == FEW_CLUSTER_ESTIMAND_STATUS
        assert not any(part.sparse for part in estimate.deciding)
        plain = STATUS_RECORDS[FEW_CLUSTER_ESTIMAND_STATUS].plain_reason
        assert plain_status_reason(estimate) == f"{vocabulary.SPARSE_ARM_PROJECTION} {plain}"
        reason = _inference_status.ARM_COUNT_UNAVAILABLE_REASON
        uncounted = replace(estimate, support=replace(estimate.support, reason=reason))
        assert plain_status_reason(uncounted) == f"{vocabulary.SPARSE_ARM_UNCOUNTED} {plain}"

    @pytest.mark.parametrize("family", FAMILIES[:2])
    def test_the_label_moves_no_number(self, monkeypatch: pytest.MonkeyPatch, family: str) -> None:
        """Test 10: the fit with its checks patched out gives every number exactly."""
        module = importlib.import_module("cleverly.estimators.tmle")

        def numbers() -> tuple[Any, list[Any]]:
            result = self.fit(
                _model(weights=self.by_row),
                self.frame(),
                family=family,
                simultaneous=True,
                n_bootstrap=20,
            )
            names = list(result.estimates)
            out: list[Any] = [
                (e.psi, e.std_error, *e.ci, e.pvalue, e.reference_df, e.deciding_df)
                for e in result.estimates.values()
            ]
            out.append(np.asarray(result.covariance(names)))
            out.append(
                [(e.bootstrap.std_error, *e.bootstrap.ci) for e in result.estimates.values()]
            )
            assert result.simultaneous is None  # no fit builds a band below 40 clusters
            for derived in (
                result.contrast(lambda x: x[2] + x[3], names),
                result.ratio("msm[a]", "msm[aV]"),
            ):
                assert derived.inference == UNMEASURED_ESTIMAND_STATUS
                out.append((derived.psi, derived.std_error, *derived.ci, derived.reference_df))
            curve = result.diagnostics.truncation_curve(bounds=[0.05])
            out.append(curve.select_dtypes("number").to_numpy())
            return result, out

        labelled, first = numbers()
        self.check(labelled, lost="all")
        monkeypatch.setattr(module, "point_model_scope", lambda *args: PointModelScope.unread())
        plain, second = numbers()
        assert {read[:2] for read in self.reads(plain).values()} == {self.IN[:2]}
        for left, right in zip(first, second, strict=True):
            np.testing.assert_array_equal(np.asarray(left, float), np.asarray(right, float))

    # -------------------------------------------------------------- the study's own model

    @pytest.mark.parametrize("name", ["equal10", "unequal_informative"])
    def test_the_study_model_keeps_its_entry(self, name: str) -> None:
        """Test 11: at every count, at most 10% of 1,000 draws take a coefficient of the study's
        own model or projection off its entry. The seeds were declared before the run."""
        from tests.studies import few_cluster_point_laws as laws

        for clusters in (9, 15, 20, 30, 39):
            lost = np.zeros(6)
            for replicate in range(1000):
                drawn = laws.draw(name, clusters, 33_900_000 + replicate)
                w = drawn["W1"].to_numpy(float)
                one = np.ones(len(w))
                cells = [np.column_stack([one, a * one, w, a * w]) for a in (0.0, 1.0)]
                data = SimpleNamespace(n_arms=2, cluster=drawn["cluster"].to_numpy(), weights=one)
                msm = SimpleNamespace(
                    terms=("1", "a", "W1", "aW1"),
                    design=np.stack(cells, axis=1),
                    weights=np.ones((len(w), 2)),
                )
                projection = SimpleNamespace(terms=("1", "W1"), design=np.column_stack([one, w]))
                scopes = (
                    point_model_scope(SimpleNamespace(msm=msm), data),
                    point_model_scope(
                        SimpleNamespace(msm=None, effect_modification=projection), data
                    ),
                )
                lost += [why is not None for scope in scopes for why in scope.reasons.values()]
            assert (lost <= 100).all(), (clusters, lost)


class TestTheSharedModelChecks:
    """Test 12: the checks that both estimators read, on small explicit matrices."""

    def test_equal_weights_reads_the_counted_rows(self) -> None:
        weights = np.array([[2.0, 2.0], [2.0, 2.0], [2.0, 5.0]])
        counted = np.array([True, True, False])
        assert _model_scope.equal_weights(weights, counted)
        assert not _model_scope.equal_weights(weights, np.ones(3, dtype=bool))

    @pytest.mark.parametrize("scale", [1e-4, 1.0, 1e4])
    @pytest.mark.parametrize("shift", [0.0, 1e4])
    def test_a_direction_survives_units_and_copies(self, scale: float, shift: float) -> None:
        cluster = np.repeat(np.arange(6), 5)
        rng = np.random.default_rng(12)
        x, site = rng.normal(size=30), rng.normal(size=6)[cluster]
        one = np.ones(30)

        def fires(*columns: np.ndarray) -> bool:
            return _model_scope.between_cluster_direction(np.column_stack(columns), cluster, one)

        moved = shift + scale * x
        assert not fires(one, moved)
        assert not fires(one, moved, moved, 3.0 * one)
        assert not fires(one)
        assert fires(one, shift + scale * site)
        assert fires(one, moved, moved + scale * site)
        assert not _model_scope.between_cluster_direction(np.column_stack([one, site]), None, one)

    def test_the_share_reads_the_observation_weights(self) -> None:
        """Seven of ten clusters hold the modifier, a share of 0.7. When the other three hold most
        of the weight, the weights rest on about three clusters and the modifier on more."""
        cluster = np.repeat(np.arange(10), 4)
        held = cluster < 7
        design = np.column_stack([np.ones(40), np.where(held, np.tile([1.0, -1.0], 20), 0.0)])
        nuisance = SimpleNamespace(
            msm=None, effect_modification=SimpleNamespace(terms=("1", "V"), design=design)
        )
        kept = []
        for observation, count in (
            (np.ones(40), 10.0),
            (np.where(held, 1.0, 10.0), 307.0**2 / 30007.0),
        ):
            share = _model_scope.cluster_shares(
                design[:, None, :], np.ones((40, 1)), cluster, observation
            )[1]
            assert share == pytest.approx(7.0 / count, rel=1e-12)
            data = SimpleNamespace(n_arms=2, cluster=cluster, weights=observation)
            scope = point_model_scope(nuisance, data)
            assert scope is not None
            kept.append(scope.reason("V") is None)
        assert kept == [False, True]

    def test_a_row_of_no_weight_sets_no_scale(self) -> None:
        cluster = np.repeat(np.arange(4), 2)
        design = np.column_stack([np.ones(8), np.where(cluster == 0, [1.0, -1.0] * 4, 0.0)])
        observation = np.ones(8)
        observation[7] = 0.0
        design[7, 1] = 1e9
        shares = _model_scope.cluster_shares(
            design[:, None, :], np.ones((8, 1)), cluster, observation
        )
        design[7, 1] = 0.0
        np.testing.assert_allclose(
            shares,
            _model_scope.cluster_shares(design[:, None, :], np.ones((8, 1)), cluster, observation),
            rtol=1e-12,
        )

    @pytest.mark.parametrize("shift", [1.0, 1.1, 1.3, 1.7])
    def test_a_shifted_and_rescaled_copy_is_no_direction(self, shift: float) -> None:
        """The mean of a shifted column rounds at the size of the shift, and that is no site term."""
        cluster = np.repeat(np.arange(32), 40)
        sign = np.tile([-1.0, 1.0], 640)
        pair = np.column_stack([shift + 2.0**-25 * sign, sign])
        assert not _model_scope.between_cluster_direction(pair, cluster, np.ones(1280))

    @pytest.mark.parametrize("clusters", [4, 12, 32])
    def test_a_share_of_exactly_the_bound_keeps_the_entry(self, clusters: int) -> None:
        """Three of every four clusters hold a balanced sign, which arithmetic can read below .75."""
        cluster = np.repeat(np.arange(clusters), 40)
        sign = np.tile([-1.0, 1.0], 20 * clusters) * (cluster < 3 * clusters // 4)
        design = np.column_stack([np.ones(len(sign)), sign])
        nuisance = SimpleNamespace(
            msm=None, effect_modification=SimpleNamespace(terms=("1", "V"), design=design)
        )
        data = SimpleNamespace(n_arms=2, cluster=cluster, weights=np.ones(len(sign)))
        scope = point_model_scope(nuisance, data)
        assert scope is not None and scope.reason("V") is None

    def test_an_exact_copy_is_no_direction(self) -> None:
        """Two contrasts within two clusters leave only the site as a further direction, so a copy
        read as one would be a term that varies only between clusters."""
        cluster = np.array([0, 0, 1, 1])
        first, second = np.array([1.0, -1.0, 0.0, 0.0]), np.array([0.0, 0.0, 1.0, -1.0])
        values = np.column_stack([first, second, first])
        assert not _model_scope.between_cluster_direction(values, cluster, np.ones(4))

    def test_a_row_of_no_weight_is_no_variation(self) -> None:
        cluster = np.repeat(np.arange(4), 3)
        site = np.arange(4.0)[cluster]
        site[0] = 9.0
        observation = np.ones(12)
        values = site[:, None]
        assert not _model_scope.between_cluster_direction(values, cluster, observation)
        observation[0] = 0.0
        assert _model_scope.between_cluster_direction(values, cluster, observation)

    def test_the_cells_and_shares_of_a_panel_model(self) -> None:
        """Two plans by an indicator of the second: the intercept reads the first plan alone, and
        a subgroup held in one of four clusters has a quarter of them behind it."""
        cluster = np.repeat(np.arange(4), 2)
        plan = np.stack([np.zeros(8), np.ones(8)], axis=1)
        held = np.where(cluster == 0, np.tile([1.0, -1.0], 4), 0.0)
        design = np.stack([np.ones((8, 2)), plan, np.column_stack([held, held])], axis=2)
        weights, observation = np.ones((8, 2)), np.ones(8)
        reads = _model_scope.cells_read(design, weights, observation)
        np.testing.assert_array_equal(reads, [[True, True, True], [False, True, True]])
        shares = _model_scope.cluster_shares(design, weights, cluster, observation)
        np.testing.assert_allclose(shares, [1.0, 1.0, 0.25], rtol=1e-12)


class TestTheDerivedEstimates:
    """Test 8: an estimate derived after the fit reads 40, whatever its inputs read."""

    def test_the_fold_evaluated_ratio_and_contrast(self) -> None:
        result = point_fit("tmle_fold_evaluated_known", 8, estimands=("ate", "ey0", "ey1"))
        assert {result[n].inference for n in ("ey0", "ey1")} == {"influence_curve"}
        log_ratio = result.contrast(lambda x: x[0] / x[1], ["ey1", "ey0"], scale="ratio")
        ratio = result.ratio("ey1", "ey0")
        for derived in (log_ratio, ratio):
            assert derived.inference == UNMEASURED_ESTIMAND_STATUS
            assert (derived.estimand_floor, derived.floor_reason) == (
                FEW_CLUSTER_THRESHOLD,
                DERIVED,
            )
            assert derived.effective_clusters == 8

    def test_at_forty_the_derived_estimate_is_ordinary(self) -> None:
        result = point_fit(
            "tmle_fold_evaluated_known", FEW_CLUSTER_THRESHOLD, estimands=("ate", "ey0", "ey1")
        )
        assert result.ratio("ey1", "ey0").inference == "influence_curve"

    def test_the_ltmle_ratio(self) -> None:
        result = ltmle_fit(12)
        assert result["ey_regimen[always]"].inference == "influence_curve"
        ratio = result.ratio("ey_regimen[always]", "ey_regimen[never]")
        assert ratio.inference == UNMEASURED_ESTIMAND_STATUS
        assert ratio.floor_reason == DERIVED

    @pytest.mark.parametrize("clusters", [19, 20])
    def test_the_bootstrap_carries_the_cluster_reading(
        self, monkeypatch: pytest.MonkeyPatch, clusters: int
    ) -> None:
        ship_point(monkeypatch, {("tmle_in_sample", "arm_mean"): 6})
        result = point_fit(
            "tmle_in_sample_known", clusters, estimands=("ate", "ey0", "ey1"), n_bootstrap=20
        )
        derived = result.contrast(lambda x: x[0] - x[1], ["ey1", "ey0"])
        for item in (result["ey1"], derived):
            assert (item.bootstrap.below_floor, item.bootstrap.cluster_floor) == (False, None)
            for shown in (item, item.bootstrap):
                assert {c.count for c in shown.cautions if c.code == "few_clusters"} == (
                    {19} if clusters == 19 else set()
                )

    def test_a_derived_estimate_of_a_derived_estimate_keeps_the_label(self) -> None:
        from cleverly.inference.results import derived_floor

        result = point_fit("tmle_fold_evaluated_known", 8, estimands=("ate", "ey0", "ey1"))
        first = result.ratio("ey1", "ey0")
        status, fields = derived_floor({"r": first}, ["r"], first.inference)
        assert status == UNMEASURED_ESTIMAND_STATUS and fields["floor_reason"] == DERIVED

    def test_the_precedence(self) -> None:
        """A stacked fit at 8: ``ey1`` below its entry 10 reads the measured-estimate label,
        and the contrast the unmeasured one with its reason. A fold-evaluated fit at 7, below
        its family floor, keeps the fit's label on the derived estimate."""
        stacked = point_fit("tmle_stacked_known", 8, estimands=("ate", "ey0", "ey1"))
        assert stacked["ey1"].inference == FEW_CLUSTER_ESTIMAND_STATUS
        derived = stacked.contrast(lambda x: x[0] - x[1], ["ey1", "ey0"])
        assert derived.inference == UNMEASURED_ESTIMAND_STATUS
        assert (derived.estimand_floor, derived.floor_reason) == (FEW_CLUSTER_THRESHOLD, DERIVED)
        below = point_fit("tmle_fold_evaluated_known", 7, estimands=("ate", "ey0", "ey1"))
        assert below["ey1"].inference == "few_cluster_plugin"
        assert below.ratio("ey1", "ey0").inference == "few_cluster_plugin"

    def test_the_count_is_the_fits(self) -> None:
        """A weighted fit at 41 clusters with two of zero mass counts 39."""
        frame = source.draw("equal10", 41, 5)
        weights = np.where(frame["cluster"].isin(frame["cluster"].unique()[:2]), 0.0, 1.0)
        frame = frame.assign(w=weights)
        original = TMLE.fit

        def weighted(self: Any, data: Any, **roles: Any) -> Any:
            return original(self, data, weights="w", mechanism_law="target", **roles)

        with warnings.catch_warnings(), mock.patch.object(TMLE, "fit", weighted):
            warnings.simplefilter("ignore")
            result = source.point_result(
                "tmle_in_sample_known", frame, 41, estimands=("ate", "ey0", "ey1")
            )
        assert result["ey1"].effective_clusters == FEW_CLUSTER_THRESHOLD - 1
        derived = result.contrast(lambda x: x[0] - x[1], ["ey1", "ey0"])
        assert derived.inference == UNMEASURED_ESTIMAND_STATUS


# ---------------------------------------------------------------- test 9, readers


class TestTheStatusReaders:
    """Test 9: every reader treats the unmeasured label as the measured-estimate one."""

    def test_the_marginal_bound_refuses_it(self) -> None:
        from cleverly.exceptions import CapabilityError
        from cleverly.sensitivity import marginal_sensitivity_bounds

        result = point_fit("tmle_in_sample_known", 8, estimands=BINARY)
        assert result["att"].inference == UNMEASURED_ESTIMAND_STATUS
        with pytest.raises(CapabilityError):
            marginal_sensitivity_bounds(result, estimand="att")

    def test_the_reasons_are_the_closed_set(self) -> None:
        result = point_fit("tmle_in_sample_known", 8, estimands=BINARY)
        assert set(result.estimand_floor_reasons.values()) <= UNMEASURED_REASONS

    def test_the_kind_sets_are_disjoint_from_the_reasons(self) -> None:
        assert not (POINT_ESTIMAND_KINDS | LONGITUDINAL_ESTIMAND_KINDS) & UNMEASURED_REASONS


class TestFewClusterHarnessReadsTheEffectiveClusterDf:
    """The few-cluster study harnesses accept the X151 F1 df, which reads effective clusters.

    Runner F of the X151 F1+F5 regeneration stopped on ``reference_df 1.2144, not J - 2``: at
    unequal cluster sizes the rule reads :math:`\\max(K_{df} - 2, 1)` below :math:`J - 2`.
    """

    def test_the_bound_takes_the_rule_and_refuses_the_normal_reference(self) -> None:
        assert within_cluster_df(2, 2)
        assert within_cluster_df(1.2144, 2)
        assert within_cluster_df(1.0, 2)
        assert not within_cluster_df(None, 2)
        assert not within_cluster_df(0.9, 2)
        assert not within_cluster_df(2.5, 2)

    def test_an_unequal_draw_reads_below_j_minus_2_and_an_equal_one_at_it(self) -> None:
        unequal, _ = xl.draw("unequal40", 4, 540883251)
        estimate = xl.fit_estimate(unequal, 4)
        assert estimate.supplies_inference
        assert 1.0 <= estimate.reference_df < 2  # the value the old J - 2 equality refused
        equal, _ = xl.draw("equal40", 4, 2932284868)
        assert xl.fit_estimate(equal, 4).reference_df == 2
