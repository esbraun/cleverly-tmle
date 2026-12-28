"""A clustered ``LTMLE`` fit shows a labelled t interval below its family's floor.

The point-treatment few-cluster status applies to the longitudinal path too, with the floors of
:data:`~cleverly._inference_status.CLUSTER_INTERVAL_FLOORS`: 6 in sample and 4 cross-fitted. A
fit with 3 positive-mass clusters up to one below its floor stamps ``"few_cluster_plugin"`` on
every mean, contrast and MSM coefficient. Each estimate keeps its interval on a Student t
reference with ``J - 2`` degrees of freedom, under the experimental label, and F28 records the
measured limits below the floor. The floor holds for the always-versus-never contrast its study
measured: from it to 39 clusters that contrast keeps the same reference and the ordinary status,
and every other estimate does so from the default longitudinal floor of 20
(:class:`TestTheFloorHoldsForTheMeasuredContrast`). The witness and
the control run in sample and at five whole-cluster folds, for every kind but the working model,
which ``LTMLE`` refuses above one fold for every fit.

Each kind of fit draws 400 rows from its law and passes the labels
``np.arange(400) * k // 400`` as ``id=``. Only the labels differ between the witness one below
the floor and the control at it. In sample the point estimates are the same numbers, and only
the status moves. A grouped split reads the labels, so at five folds the estimates move too.
Each mutation in :class:`TestTheMutationsFailTheWitness` must fail the check
its surface passes.
"""

from __future__ import annotations

import warnings
from collections.abc import Callable
from dataclasses import replace
from types import MappingProxyType
from typing import Any

import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LinearRegression, LogisticRegression

from cleverly import CausalStudy, LongitudinalTreatment, RegimeMean, _inference_status
from cleverly._inference_status import (
    CLUSTER_INTERVAL_FLOORS,
    DEFAULT_LONGITUDINAL_INTERVAL_CLUSTERS,
    FEW_CLUSTER_ESTIMAND_STATUS,
    FEW_CLUSTER_THRESHOLD,
    IN_SAMPLE_LTMLE_DESIGN,
    LONGITUDINAL_ESTIMAND_FLOORS,
    NO_SIMULTANEOUS_BANDS,
    NO_T_REFERENCE_BANDS,
    STATUS_RECORDS,
    UNMEASURED_ESTIMAND_STATUS,
)
from cleverly.datasets import (
    make_longitudinal,
    make_longitudinal_competing,
    make_longitudinal_survival,
)
from cleverly.exceptions import CapabilityError, DataWarning
from cleverly.inference import influence as influence_module
from cleverly.inference.cluster import cluster_inference_status, effective_clusters
from cleverly.inference.influence import (
    ClusterReference,
    make_estimate,
    restamp_cluster_reference,
)
from cleverly.longitudinal import LTMLE, DynamicRegimen, Regimen
from cleverly.longitudinal import estimator as longitudinal_estimator_module
from cleverly.longitudinal._estimand_kinds import contrast_kind, panel_design
from tests.unit._inference_status_support import (
    INFERENTIAL_COLUMNS,
    ROUTES,
    assert_assessment_note,
    assert_keeps_inference,
    assert_round_trips,
    assert_shows_interval,
    at_or_below,
    longitudinal_estimator,
    restore,
)
from tests.unit._inference_status_support import LONGITUDINAL_NODES as NODES
from tests.unit._inference_status_support import cluster_labels as labels
from tests.unit._inference_status_support import longitudinal_learners as learners
from tests.unit.test_longitudinal_msm import DOSE
from tests.unit.test_sequential_design import COLUMNS, multivalue_panel

pytestmark = pytest.mark.xdist_group("longitudinal_cluster_status")

#: The subjects of every panel here. 360 divides into equal clusters at every count the module
#: fits (3 to 6 below the floors, 20, 22 and 40), so the effective number of clusters is exactly
#: J (X151-F1) and the witnesses read t(J - 2) exactly. With unequal clusters K is a hair below
#: J, and at 3 clusters that withholds the interval.
N = 360

#: The in-sample LTMLE floor, the floor of every in-sample fit below.
IN_SAMPLE_FLOOR = CLUSTER_INTERVAL_FLOORS["ltmle_in_sample"]


FEW = "few_cluster_plugin"

COMPETING: dict[str, Any] = {
    "outcome": {"relapse": ["R1", "R2"], "death": ["D1", "D2"]},
    **NODES,
}
SURVIVAL: dict[str, Any] = {"outcome": ["Y1", "Y2"], **NODES}

#: The kinds of fit whose report adds a curve over the horizons.
CURVES = ("survival", "competing risks")


def fit_end_of_study(k: int | None, *, weights: Any = None, **settings: Any) -> Any:
    """The RM26 roadmap law, with ``k`` clusters: two means and one contrast.

    ``k=None`` fits the same rows with no cluster labels.
    """
    frame = multivalue_panel(n=N, seed=43)
    roles: dict[str, Any] = {}
    if k is not None:
        frame = frame.assign(cluster=labels(N, k))
        roles["id"] = "cluster"
    if weights is not None:
        frame = frame.assign(w=weights(frame["cluster"].to_numpy()))
        roles["weights"] = "w"
    return LTMLE({"never": 0, "always": 1}, reference="never", **learners(**settings)).fit(
        frame, **COLUMNS, **roles
    )


def fit_survival(k: int, **settings: Any) -> Any:
    """One event at two horizons: four risks and two contrasts."""
    frame, _ = make_longitudinal_survival(n=N, seed=2)
    frame = frame.assign(cluster=labels(N, k))
    return LTMLE({"always": 1, "never": 0}, reference="never", **learners(**settings)).fit(
        frame, **SURVIVAL, id="cluster"
    )


def fit_competing(k: int, **settings: Any) -> Any:
    """Two causes at two horizons: eight incidences and four contrasts."""
    frame, _ = make_longitudinal_competing(n=N, seed=3)
    frame = frame.assign(cluster=labels(N, k))
    return LTMLE({"always": 1, "never": 0}, reference="never", **learners(**settings)).fit(
        frame, **COMPETING, id="cluster"
    )


def fit_msm(k: int, **settings: Any) -> Any:
    """A working model over the regimens: an intercept and a duration coefficient."""
    frame, _ = make_longitudinal(n=N, seed=0)
    frame = frame.assign(cluster=labels(N, k))
    return LTMLE({"always": 1, "never": 0}, msm=DOSE, **learners(**settings)).fit(
        frame, outcome="Y", **NODES, id="cluster"
    )


FITS: dict[str, Callable[..., Any]] = {
    "end of study": fit_end_of_study,
    "survival": fit_survival,
    "competing risks": fit_competing,
    "msm": fit_msm,
}

ONE_ZERO_MASS_CLUSTER = {"weights": lambda cluster: (cluster >= 1).astype(float)}


#: The outer fold counts of the witness and the control: in sample, and five whole-cluster
#: folds. The working model is refused above one fold, so it runs in sample only.
DESIGNS = [(kind, 1) for kind in FITS] + [(kind, 5) for kind in FITS if kind != "msm"]


def floor(n_folds: int) -> int:
    """The interval floor of a fit: its measured family floor, in sample or cross-fitted."""
    return CLUSTER_INTERVAL_FLOORS["ltmle_in_sample" if n_folds == 1 else "ltmle_cross_fitted"]


def control_count(design: tuple[str, int]) -> int:
    """The fewest clusters at which every estimate of a kind keeps the ordinary status.

    A family's floors hold for the kinds a study measured on its design alone
    (:data:`~cleverly._inference_status.LONGITUDINAL_ESTIMAND_FLOORS`). None of these fits has
    one: the end-of-study panel has a three-level node, and no study measured a curve or a
    working model there. So every control sits at 40, and below it every estimate takes
    :data:`~cleverly._inference_status.UNMEASURED_ESTIMAND_STATUS` (X54 (l)).
    """
    del design
    return FEW_CLUSTER_THRESHOLD


@pytest.fixture(scope="module", params=DESIGNS, ids=[f"{k}-{f} fold(s)" for k, f in DESIGNS])
def design(request: pytest.FixtureRequest) -> tuple[str, int]:
    return request.param  # type: ignore[no-any-return]


@pytest.fixture(scope="module")
def kind(design: tuple[str, int]) -> str:
    return design[0]


@pytest.fixture(scope="module")
def few_result(design: tuple[str, int]) -> Any:
    kind, n_folds = design
    with warnings.catch_warnings():
        # The filter keeps a learner warning quiet at so few clusters.
        warnings.simplefilter("ignore")
        return FITS[kind](floor(n_folds) - 1, n_folds=n_folds)


@pytest.fixture(scope="module")
def control_result(design: tuple[str, int]) -> Any:
    kind, n_folds = design
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return FITS[kind](control_count(design), n_folds=n_folds)


def assert_reports_show(result: Any, kind: str) -> None:
    """The report each kind of fit adds to ``to_frame`` keeps its spread names and the label."""
    if kind in CURVES:
        views = ("risk", "survival") if kind == "survival" else ("risk",)
        for curve in (result.curve(view) for view in views):
            assert set(curve.columns) >= INFERENTIAL_COLUMNS - {"p_value"}
            assert_no_diagnostic_name(curve.columns)
            assert (curve["inference"] == FEW).all()
            assert (curve["support"] == "experimental").all()
            for row in curve.itertuples():
                estimate = result[row.parameter]
                assert row.std_err == estimate.std_error
        if kind == "competing risks":
            total = result.incidence_total()
            assert "std_err" in total.columns
            assert_no_diagnostic_name(total.columns)
            assert (total["inference"] == FEW).all()
            assert (total["support"] == "experimental").all()
            # The same spread through the joint covariance, a second path to the number.
            for row in total.itertuples():
                names = [
                    name
                    for name, (regimen, _, horizon) in result.parameter_index.items()
                    if name.startswith("cif_regimen[")
                    and (regimen, horizon) == (row.regimen, row.time)
                ]
                assert len(names) == len(result.config.causes)
                expected = float(np.sqrt(result.covariance(names).sum()))
                assert row.std_err == pytest.approx(expected, rel=1e-12)
    elif kind == "msm":
        columns = result.coefficients().columns
        assert set(columns) >= INFERENTIAL_COLUMNS
        assert_no_diagnostic_name(columns)
    else:
        contrast = result.contrast(
            lambda psi: psi[0] - psi[1], ["ey_regimen[always]", "ey_regimen[never]"]
        )
        assert contrast.inference == FEW
        assert contrast.reference_df == result["ey_regimen[always]"].reference_df
        assert contrast.support.label == "experimental"
        low, high = contrast.ci
        assert low < high


def assert_no_diagnostic_name(names: Any) -> None:
    """A shown status keeps the inferential names, so none is renamed to a plug-in one."""
    assert not set(names) & {"plugin_std_err", "plugin_interval_lower", "plugin_interval_upper"}


class TestFewClustersShowALabelledLongitudinalInterval:
    """The first witness: one below the floor shows t(J - 2) under the label, on every kind."""

    def test_the_estimates_show_the_plug_in_t_interval(
        self, few_result: Any, design: tuple[str, int]
    ) -> None:
        # At the cross-fitted floor less one (4 clusters), a survival risk at the later horizon
        # rests on fewer effective clusters than J (X151-F1); a count below 3 would withhold the
        # interval, so its df lies within 1 of J - 2 and is checked on its own df.
        assert_shows_interval(few_result, FEW, floor(design[1]) - 3, df_tolerance=1.0)

    def test_each_report_keeps_its_spread_names_and_the_label(
        self, few_result: Any, kind: str
    ) -> None:
        assert_reports_show(few_result, kind)

    def test_an_explicit_band_request_is_skipped_and_named(self) -> None:
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            result = fit_end_of_study(IN_SAMPLE_FLOOR - 1, simultaneous=True)
        assert not caught
        assert result.simultaneous is None
        assert NO_T_REFERENCE_BANDS in result.summary(detail="full").section("Settings").lines

    def test_the_nuisance_item_and_the_assessment_carry_the_note(self) -> None:
        assert_assessment_note(fit_end_of_study(IN_SAMPLE_FLOOR - 1), FEW)

    def test_the_truncation_curve_replays_under_the_status(self) -> None:
        result = fit_end_of_study(IN_SAMPLE_FLOOR - 1)
        curve = result.diagnostics.truncation_curve(bounds=[0.01, 0.05])
        fitted = curve[curve["is_fitted_bound"]]
        assert len(fitted) == len(result.estimates)
        for row in fitted.itertuples():
            assert row.psi == result[row.estimand].psi

    def test_zero_mass_clusters_do_not_count(self) -> None:
        result = fit_end_of_study(IN_SAMPLE_FLOOR, **ONE_ZERO_MASS_CLUSTER)
        # The witness that the labels alone would keep the interval.
        assert result.data.n_clusters == IN_SAMPLE_FLOOR
        assert_shows_interval(result, FEW, IN_SAMPLE_FLOOR - 3)
        assert dict(result.summary().header)["Clusters"] == (
            f"{IN_SAMPLE_FLOOR}, positive weight mass in {IN_SAMPLE_FLOOR - 1}"
        )

    def test_the_study_workflow_reads_a_t_reference(self) -> None:
        """39 clusters through ``CausalStudy``: a t interval with 37 df, and no default band."""
        frame, _ = make_longitudinal(n=390, seed=0, cluster_size=10)
        result = (
            CausalStudy(
                frame,
                design=LongitudinalTreatment(
                    outcome="Y",
                    treatment=("A1", "A2"),
                    baseline=("W1", "W2"),
                    time_varying=((), ("L2",)),
                    censoring=("C1", "C2"),
                    cluster="id",
                ),
            )
            .identify(RegimeMean({"always": 1, "never": 0}, reference="always"))
            .estimate(
                outcome_learner=LinearRegression(),
                pseudo_learner=LinearRegression(),
                treatment_learner=LogisticRegression(max_iter=1000),
                cross_fit=False,
                random_state=0,
                simultaneous=True,
            )
        )
        assert result.data.n_clusters == FEW_CLUSTER_THRESHOLD - 1
        # Its panel is measured, and every floor of it lies below 39 (X54 (l)).
        assert {e.inference for e in result.estimates.values()} == {"influence_curve"}
        assert {e.reference_df for e in result.estimates.values()} == {37}
        assert all(low < high for low, high in (e.ci for e in result.estimates.values()))
        assert result.simultaneous is None
        assert NO_T_REFERENCE_BANDS in result.summary(detail="full").section("Settings").lines


class TestTwentyClustersKeepTheLongitudinalInterval:
    """The second witness: the same rows at the floor keep every interval, with t(J - 2)."""

    def test_the_estimates_keep_their_interval(
        self, control_result: Any, kind: str, design: tuple[str, int]
    ) -> None:
        assert_keeps_inference(control_result)
        if kind in CURVES:
            assert set(control_result.curve().columns) >= INFERENTIAL_COLUMNS - {"p_value"}
            assert "inference" not in control_result.curve().columns
        if kind == "competing risks":
            assert "std_err" in control_result.incidence_total().columns
        assert STATUS_RECORDS[FEW].shown_reason not in control_result.summary()
        dfs = {e.reference_df for e in control_result.estimates.values()}
        if kind == "msm":
            # Fewer clusters decide a coefficient of the working model than the fit holds.
            assert all(df is None or df < FEW_CLUSTER_THRESHOLD - 1 for df in dfs)
            assert {e.design_df for e in control_result.estimates.values()} == {None}
        else:
            assert dfs == {None}

    def test_the_default_bands_are_built_at_forty_clusters(self) -> None:
        result = fit_end_of_study(FEW_CLUSTER_THRESHOLD, simultaneous=True)
        assert result.simultaneous is not None
        assert {e.reference_df for e in result.estimates.values()} == {None}
        assert NO_SIMULTANEOUS_BANDS not in str(result.summary(detail="full"))
        assert NO_T_REFERENCE_BANDS not in str(result.summary(detail="full"))

    def test_a_t_reference_skips_the_default_band(self) -> None:
        result = fit_end_of_study(FEW_CLUSTER_THRESHOLD - 1, simultaneous=True)
        # 360 subjects do not divide into 39 equal clusters, so K is a hair below J (X151-F1).
        assert_shows_interval(result, UNMEASURED_ESTIMAND_STATUS, 37, df_tolerance=0.1)
        assert result.simultaneous is None
        assert NO_T_REFERENCE_BANDS in result.summary(detail="full").section("Settings").lines

    def test_the_cluster_count_moves_no_point_estimate(
        self, few_result: Any, control_result: Any, design: tuple[str, int]
    ) -> None:
        assert list(few_result.estimates) == list(control_result.estimates)
        if design[1] > 1:
            # A grouped split reads the labels, so other labels draw other folds and move
            # the point estimates. Only the in-sample fit isolates the status.
            assert few_result.folds.origin.scheme == control_result.folds.origin.scheme
            assert few_result.folds.origin.scheme == "grouped"
            return
        for name, estimate in few_result.estimates.items():
            assert estimate.psi == control_result[name].psi

    def test_all_positive_weights_keep_the_interval(self) -> None:
        result = fit_end_of_study(
            FEW_CLUSTER_THRESHOLD, weights=lambda cluster: np.ones(cluster.size)
        )
        assert_keeps_inference(result)
        assert "positive weight mass in" not in result.summary()


MEANS = ("ey_regimen[always]", "ey_regimen[never]")
CONTRAST = "ate_regimen[always vs never]"


def one_node_panel(n: int = N, *, seed: int = 11, levels: int = 2) -> pd.DataFrame:
    """The design the in-sample floor rests on: one binary treatment node, no censoring.

    Another ``levels`` draws a node of that many levels instead. No floor cell measured four.
    """
    rng = np.random.default_rng(seed)
    w1 = rng.standard_normal(n)
    if levels == 2:
        a = (rng.random(n) < 1.0 / (1.0 + np.exp(-0.4 * w1))).astype(float)
    else:
        a = rng.integers(0, levels, n).astype(float)
    y = (rng.random(n) < 1.0 / (1.0 + np.exp(-(0.3 * w1 + 0.5 * (a > 0))))).astype(float)
    return pd.DataFrame({"W1": w1, "A": a, "Y": y})


def fit_one_node(k: int, *, levels: int = 2, **settings: Any) -> Any:
    """In-sample ``LTMLE`` on :func:`one_node_panel` in ``k`` clusters."""
    frame = one_node_panel(levels=levels).assign(cluster=lambda f: labels(len(f), k))
    return LTMLE({"never": 0, "always": 1}, reference="never", **learners(**settings)).fit(
        frame, outcome="Y", treatment=["A"], baseline=["W1"], id="cluster"
    )


def assert_floor_holds_for_the_contrast(result: Any) -> None:
    """At the family floor the contrast is ordinary and each mean shows a labelled interval."""
    assert result.data.n_clusters == IN_SAMPLE_FLOOR
    assert result[CONTRAST].inference == "influence_curve"
    for name in MEANS:
        estimate = result[name]
        assert estimate.inference == FEW_CLUSTER_ESTIMAND_STATUS
        assert estimate.support.label == "experimental"
        assert "F28" in estimate.support.evidence
        assert estimate.reference_df == IN_SAMPLE_FLOOR - 2
        low, high = estimate.ci
        assert low < high
    assert result.inference_status == "influence_curve"


class TestTheFloorHoldsForTheMeasuredContrast:
    """R1 of the X54 post-run ruling: a family floor certifies the contrast its study measured.

    The in-sample and cross-fitted LTMLE floors rest on cells that read the always-versus-never
    contrast alone. Every other estimate reads its own floor (X54 (l)): below it, and at or
    above its family's floor, it shows its interval under a parameter status,
    :data:`~cleverly._inference_status.FEW_CLUSTER_ESTIMAND_STATUS` for a measured kind and
    :data:`~cleverly._inference_status.UNMEASURED_ESTIMAND_STATUS` below 40 for any other.
    """

    def test_at_the_floor_only_the_contrast_is_ordinary(self) -> None:
        assert_floor_holds_for_the_contrast(fit_one_node(IN_SAMPLE_FLOOR))

    @pytest.mark.parametrize(
        "fit",
        [
            pytest.param(lambda k: fit_one_node(k, levels=4), id="four-level node"),
            pytest.param(fit_end_of_study, id="two nodes of unlike levels"),
        ],
    )
    def test_an_unmeasured_design_reads_forty(self, fit: Any) -> None:
        """m1: a fit of a design no floor study measured reads every estimate, the contrast
        included, at 40."""
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            result = fit(IN_SAMPLE_FLOOR)
        assert {e.inference for e in result.estimates.values()} == {UNMEASURED_ESTIMAND_STATUS}
        assert set(result.estimand_floors.values()) == {FEW_CLUSTER_THRESHOLD}

    def test_another_measured_design_reads_its_own_entries(self) -> None:
        """A three-level node is measured apart from the family's own design, so its contrast
        and means read that design's entries."""
        result = fit_one_node(IN_SAMPLE_FLOOR, levels=3)
        design = panel_design(result.data)
        assert design != IN_SAMPLE_LTMLE_DESIGN
        # The plans give levels 0 and 1, and 1 is not the top level.
        kinds = {
            "ey_regimen[never]": "arm_mean_always_never",
            "ey_regimen[always]": "arm_mean_static",
            CONTRAST: "contrast_static",
        }
        for name, kind in kinds.items():
            entry = LONGITUDINAL_ESTIMAND_FLOORS["ltmle_in_sample", design, kind]
            assert result.estimand_floors[name] == entry

    def test_an_unmeasured_design_claims_no_measured_effect(self) -> None:
        """C1: a fit off the measured design has no measured effect, so the note must not say
        it has one. In-sample LTMLE at 8 clusters on two nodes, one of three levels, with
        censoring."""
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            result = fit_end_of_study(8)
        assert result.data.n_times == 2
        assert result.data.has_censoring
        assert {e.inference for e in result.estimates.values()} == {UNMEASURED_ESTIMAND_STATUS}
        text = " ".join(str(result.summary()).split())
        assert "enough clusters for its measured effect" not in text
        plain = " ".join(STATUS_RECORDS[UNMEASURED_ESTIMAND_STATUS].plain_reason.split())
        assert plain in text
        reasons = set(result.estimand_floor_reasons.values())
        assert len(reasons) == 1
        assert f"(floor {FEW_CLUSTER_THRESHOLD} clusters; {reasons.pop()})" in text

    def test_a_design_read_as_measured_fails(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """The mutation that reads every panel as the measured design certifies the
        four-level contrast."""
        monkeypatch.setattr(
            longitudinal_estimator_module, "panel_design", lambda data: IN_SAMPLE_LTMLE_DESIGN
        )
        result = fit_one_node(IN_SAMPLE_FLOOR, levels=4)
        assert result[CONTRAST].inference == "influence_curve"

    def test_a_shown_parameter_status_warns_nothing(self) -> None:
        """m8: the means' shown parameter status labels their interval and is not a lost
        interval, so neither the fit nor ``_warn_parameter_statuses`` warns about it. A
        withheld parameter status (``constant_node_plugin``) still warns."""
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            result = fit_one_node(IN_SAMPLE_FLOOR)
        assert not [w for w in caught if "reported parameter(s) take the" in str(w.message)]
        warn = longitudinal_estimator_module._warn_parameter_statuses
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            warn(result.estimates)
        assert not caught
        withheld = dict(result.estimates)
        withheld[CONTRAST] = replace(withheld[CONTRAST], inference="constant_node_plugin")
        with pytest.warns(DataWarning, match="'constant_node_plugin' status"):
            warn(withheld)

    def test_the_measured_designs(self) -> None:
        assert panel_design(fit_one_node(IN_SAMPLE_FLOOR).data) == IN_SAMPLE_LTMLE_DESIGN
        three = panel_design(fit_one_node(IN_SAMPLE_FLOOR, levels=3).data)
        assert three is not None and three.levels == 3
        assert panel_design(fit_end_of_study(IN_SAMPLE_FLOOR).data) != IN_SAMPLE_LTMLE_DESIGN

    @pytest.mark.parametrize("kind", ["survival", "competing risks"])
    def test_a_curve_reads_the_entries_of_its_design(self, kind: str) -> None:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            result = FITS[kind](IN_SAMPLE_FLOOR)
        design = panel_design(result.data)
        assert design is not None
        assert design.outcome == {"survival": "survival", "competing risks": "competing"}[kind]
        assert set(result.estimand_floors) == set(result.estimates)
        for name, floor in result.estimand_floors.items():
            read = "contrast" if " vs " in name else "arm_mean"
            key = ("ltmle_in_sample", design, f"{read}_always_never")
            assert floor == LONGITUDINAL_ESTIMAND_FLOORS[key], name
            low = result.data.n_clusters < floor
            assert result[name].inference == (
                FEW_CLUSTER_ESTIMAND_STATUS if low else "influence_curve"
            )
        assert result.estimand_floor_reasons == {}
        assert {e.support.label for e in result.estimates.values()} == {"experimental"}

    def test_a_coefficient_reads_forty(self) -> None:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            result = FITS["msm"](IN_SAMPLE_FLOOR)
        assert {e.inference for e in result.estimates.values()} == {UNMEASURED_ESTIMAND_STATUS}
        assert {e.support.label for e in result.estimates.values()} == {"experimental"}

    def test_the_shipped_arm_mean_floor_clears_the_label(self) -> None:
        """``few-cluster-arm-means`` ships 12 for the in-sample means, below the default of 20."""
        floor = LONGITUDINAL_ESTIMAND_FLOORS[
            ("ltmle_in_sample", IN_SAMPLE_LTMLE_DESIGN, "arm_mean_always_never")
        ]
        assert IN_SAMPLE_FLOOR < floor < DEFAULT_LONGITUDINAL_INTERVAL_CLUSTERS
        below = fit_one_node(floor - 1)
        assert {below[name].inference for name in MEANS} == {FEW_CLUSTER_ESTIMAND_STATUS}
        at = fit_one_node(floor)
        assert {e.inference for e in at.estimates.values()} == {"influence_curve"}

    def test_the_measured_contrast_is_always_against_never(self) -> None:
        data = fit_one_node(IN_SAMPLE_FLOOR).data
        design = panel_design(data)

        def kind(first: Any, second: Any) -> str | None:
            return contrast_kind(first, second, design, data)[0]

        always, never = Regimen("always", (1,)), Regimen("never", (0,))
        assert kind(always, never) == "contrast_always_never"
        assert kind(never, always) == "contrast_always_never"
        assert kind(always, Regimen("always too", (1,))) == "contrast_static"
        rule = DynamicRegimen("rule", (lambda history: history["W1"] > 0,), rule_kind="known")
        assert kind(rule, never) == "rule_contrast"

    def test_a_contrast_read_as_unmeasured_fails(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setattr(
            longitudinal_estimator_module,
            "contrast_kind",
            lambda *args, **kwargs: (None, "no floor study", None),
        )
        with pytest.raises(AssertionError):
            assert_floor_holds_for_the_contrast(fit_one_node(IN_SAMPLE_FLOOR))

    def test_means_read_at_the_contrast_floor_fail(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setattr(
            longitudinal_estimator_module,
            "unmeasured_estimand_status",
            lambda status, *args, **kwargs: status,
        )
        with pytest.raises(AssertionError):
            assert_floor_holds_for_the_contrast(fit_one_node(IN_SAMPLE_FLOOR))


#: Arm-mean floors on either side of the default longitudinal floor of 20.
LOWERED_ARM_FLOOR = 10
RAISED_ARM_FLOOR = 25


def ship_arm_floor(monkeypatch: pytest.MonkeyPatch, floor: int) -> None:
    """Ship ``floor`` as in-sample LTMLE's arm-mean floor. ``estimand_interval_floor`` reads the
    table from its module at each call, so the fit reads the patched entry."""
    key = ("ltmle_in_sample", IN_SAMPLE_LTMLE_DESIGN, "arm_mean_always_never")
    monkeypatch.setattr(
        _inference_status,
        "LONGITUDINAL_ESTIMAND_FLOORS",
        MappingProxyType({**LONGITUDINAL_ESTIMAND_FLOORS, key: floor}),
    )


def fit_one_node_curve(k: int) -> Any:
    """In-sample ``LTMLE`` on the measured one-node design, with the outcome read as a survival
    curve of one horizon."""
    frame = one_node_panel().assign(cluster=lambda f: labels(len(f), k))
    return LTMLE({"never": 0, "always": 1}, reference="never", **learners()).fit(
        frame, outcome=["Y"], treatment=["A"], baseline=["W1"], id="cluster"
    )


class TestTheArmMeansReadTheirOwnFloor:
    """X54 part (k): on its measured design an ``LTMLE`` family's always-treat and never-treat
    means read its arm-mean floor
    (:data:`~cleverly._inference_status.LONGITUDINAL_ESTIMAND_FLOORS`). A design no study
    measured reads 40 (X54 (l)). The tests ship their own floor in the table."""

    def test_on_the_measured_design_the_means_read_the_arm_mean_floor(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        ship_arm_floor(monkeypatch, LOWERED_ARM_FLOOR)
        at = fit_one_node(LOWERED_ARM_FLOOR)
        assert {at[name].inference for name in (*MEANS, CONTRAST)} == {"influence_curve"}
        below = fit_one_node(LOWERED_ARM_FLOOR - 1)
        assert {below[name].inference for name in MEANS} == {FEW_CLUSTER_ESTIMAND_STATUS}
        assert below[CONTRAST].inference == "influence_curve"

    def test_a_raised_floor_labels_the_means_at_the_default(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        ship_arm_floor(monkeypatch, RAISED_ARM_FLOOR)
        result = fit_one_node(DEFAULT_LONGITUDINAL_INTERVAL_CLUSTERS)
        assert {result[name].inference for name in MEANS} == {FEW_CLUSTER_ESTIMAND_STATUS}
        assert result[CONTRAST].inference == "influence_curve"

    def test_means_read_at_the_default_floor_fail(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """The mutation that ignores the map labels the means at their lowered floor."""
        ship_arm_floor(monkeypatch, LOWERED_ARM_FLOOR)
        monkeypatch.setattr(
            longitudinal_estimator_module,
            "estimand_interval_floor",
            lambda *args, **kwargs: (
                DEFAULT_LONGITUDINAL_INTERVAL_CLUSTERS,
                FEW_CLUSTER_ESTIMAND_STATUS,
                None,
            ),
        )
        result = fit_one_node(LOWERED_ARM_FLOOR)
        assert {result[name].inference for name in MEANS} == {FEW_CLUSTER_ESTIMAND_STATUS}

    @pytest.mark.parametrize(
        "fit",
        [
            pytest.param(fit_end_of_study, id="two nodes in sample"),
            pytest.param(fit_one_node_curve, id="a curve on the measured design"),
        ],
    )
    def test_an_unmeasured_design_or_a_curve_reads_forty(
        self, fit: Any, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        ship_arm_floor(monkeypatch, LOWERED_ARM_FLOOR)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            result = fit(LOWERED_ARM_FLOOR)
        assert result.data.n_clusters == LOWERED_ARM_FLOOR
        if result.data.reports_curve:
            # The panel is the measured one but read as a curve, a design of its own.
            assert panel_design(result.data) != IN_SAMPLE_LTMLE_DESIGN
        assert {e.inference for e in result.estimates.values()} == {UNMEASURED_ESTIMAND_STATUS}

    def test_a_clustered_policy_weighted_fit_is_refused(self) -> None:
        """The policy-weighted variance has no cluster form, so a clustered fit refuses it
        before any learner, and its estimates never read an arm-mean floor."""
        with pytest.raises(CapabilityError, match="cluster-level policy-weighted variance"):
            fit_one_node(LOWERED_ARM_FLOOR, variance="policy_weighted")

    @staticmethod
    def bootstrap_floors(result: Any) -> dict[str, tuple[bool, int | None]]:
        return {
            name: (estimate.bootstrap.below_floor, estimate.bootstrap.cluster_floor)
            for name, estimate in result.estimates.items()
        }

    def test_a_bootstrap_summary_names_the_arm_mean_floor(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Review F5: a labelled mean's bootstrap stamps its own floor, not the default."""
        ship_arm_floor(monkeypatch, RAISED_ARM_FLOOR)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            result = fit_one_node(DEFAULT_LONGITUDINAL_INTERVAL_CLUSTERS, n_bootstrap=20)
        assert self.bootstrap_floors(result) == {
            **dict.fromkeys(MEANS, (True, RAISED_ARM_FLOOR)),
            CONTRAST: (False, None),
        }

    def test_a_bootstrap_that_reads_the_default_floor_fails(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """The mutation that drops the estimate's own floor stamps the default."""
        ship_arm_floor(monkeypatch, RAISED_ARM_FLOOR)
        attach = longitudinal_estimator_module.attach_bootstrap

        def default_floor(result: Any, *args: Any, **settings: Any) -> Any:
            for name, estimate in result.estimates.items():
                result.estimates[name] = replace(estimate, estimand_floor=None)
            return attach(result, *args, **settings)

        monkeypatch.setattr(longitudinal_estimator_module, "attach_bootstrap", default_floor)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            result = fit_one_node(DEFAULT_LONGITUDINAL_INTERVAL_CLUSTERS, n_bootstrap=20)
        assert set(self.bootstrap_floors(result).values()) >= {
            (True, DEFAULT_LONGITUDINAL_INTERVAL_CLUSTERS)
        }


def fit_concentrated_followers(*, n_folds: int = 1) -> Any:
    """Three equal clusters, the first of which holds few followers of ``always`` (X151-F1).

    The design count is exactly 3, so the fit takes ``few_cluster_plugin``. The ``always``
    regimen's followers sit mostly in two clusters: the estimates that read it count fewer than
    three effective clusters on their own arms (about 2.3), and D2's lead withholds them.
    """
    frame = multivalue_panel(n=N, seed=43).assign(cluster=labels(N, 3))
    rng = np.random.default_rng(1)
    moved = (frame["cluster"] == 0) & (frame["A1"] == 1) & (rng.random(N) > 0.2)
    frame.loc[moved, "A1"] = 0.0
    return LTMLE({"never": 0, "always": 1}, reference="never", **learners(n_folds=n_folds)).fit(
        frame, **COLUMNS, id="cluster"
    )


ALWAYS = ("ey_regimen[always]", "ate_regimen[always vs never]")


class TestAnEstimateReadsItsOwnCount:
    """An estimate whose own arms read fewer effective clusters than its fit's design count.

    The fit's status reads the design count; ``restamp_cluster_reference`` then reads each
    estimate's own count on its arms. Below three it withholds, as D2's ``lead_family`` does
    (``kl < 3``), and below the estimate's floor it labels. At equal masses with followers in
    every cluster the two counts agree, so these witnesses are nonzero only where the arms
    concentrate.
    """

    @pytest.mark.parametrize("n_folds", [1, 3])
    def test_an_estimate_below_three_of_its_own_is_withheld(self, n_folds: int) -> None:
        result = fit_concentrated_followers(n_folds=n_folds)
        for name in ALWAYS:
            estimate = result.estimates[name]
            assert estimate.inference == "no_cluster_variance_plugin", name
            assert estimate.reference_df is None, name
        never = result.estimates["ey_regimen[never]"]
        assert never.inference == FEW
        assert never.reference_df == 1

    def test_ignoring_the_own_status_fails_the_witness(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """The mutant keeps the fit's status: the reference then raises, or shows t(1)."""
        monkeypatch.setattr(
            influence_module, "_own_cluster_status", lambda status, effective, minimum: status
        )
        with pytest.raises((AssertionError, ValueError)):
            result = fit_concentrated_followers()
            for name in ALWAYS:
                assert result.estimates[name].inference == "no_cluster_variance_plugin"

    @staticmethod
    def _restamped(arm: np.ndarray, *, floor: int) -> Any:
        cluster = np.repeat(np.arange(12), 30)
        curve = np.random.default_rng(3).standard_normal(cluster.size)
        estimate = make_estimate(
            "ey_regimen[a]",
            0.5,
            curve - curve.mean(),
            n=cluster.size,
            cluster=cluster,
            scale="level",
            rule_widened=False,
        )
        reference = ClusterReference(cluster, arms_of=MappingProxyType({"ey_regimen[a]": (arm,)}))
        return restamp_cluster_reference(
            {"ey_regimen[a]": estimate}, reference, minimum=4, floors={"ey_regimen[a]": floor}
        )["ey_regimen[a]"]

    @staticmethod
    def _arm(clusters: int) -> np.ndarray:
        """Every row of the first ``clusters`` clusters of 30, and one row of each other."""
        rows = np.arange(360)
        return (rows // 30 < clusters) | (rows % 30 == 0)

    def test_an_own_count_below_the_floor_is_labelled(self) -> None:
        """12 equal clusters reach the floor 6; the arm reads 5.48 effective and is labelled."""
        own = effective_clusters(np.repeat(np.arange(12), 30), arms=(self._arm(5),))
        assert own.rounded == 5
        estimate = self._restamped(self._arm(5), floor=6)
        assert estimate.inference == FEW
        assert estimate.reference_df == pytest.approx(own.effective - 2)
        # The control: at the floor 5 the same estimate keeps the ordinary status.
        assert self._restamped(self._arm(5), floor=5).inference == "influence_curve"

    def test_an_own_count_below_three_is_withheld_by_the_restamp(self) -> None:
        own = effective_clusters(np.repeat(np.arange(12), 30), arms=(self._arm(2),))
        assert own.effective < 3
        estimate = self._restamped(self._arm(2), floor=4)
        assert estimate.inference == "no_cluster_variance_plugin"
        assert estimate.reference_df is None

    def test_ignoring_the_own_status_fails_the_restamp_witnesses(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(
            influence_module, "_own_cluster_status", lambda status, effective, minimum: status
        )
        with pytest.raises(AssertionError):
            assert self._restamped(self._arm(5), floor=6).inference == FEW
        with pytest.raises(ValueError, match="effective clusters"):
            self._restamped(self._arm(2), floor=4)

    def test_the_summary_states_the_effective_count_that_withheld(self) -> None:
        """The withheld reason names the estimate's own effective count, not a label count.

        The fit has 3 equal clusters, so "fewer than 3 clusters with positive weight mass"
        (the text before X151-F1's plan section 5) states a false reason: the estimates are
        withheld at 2.32 effective clusters on their own arms.
        """
        result = fit_concentrated_followers()
        effective = result.estimates["ey_regimen[always]"].effective_clusters
        assert effective is not None and 2 < effective < 3
        text = result.summary().note("no_inference").text
        assert "fewer than 3 clusters with positive weight mass" not in text
        assert "fewer than 3 effective clusters" in text
        assert f"the effective number of clusters is {effective:.2f}" in text
        assert "ey_regimen[always], ate_regimen[always vs never] read 3 clusters" in text


class TestTheMutationsFailTheWitness:
    """Each wrong rule, or a stamp in the wrong place, fails the check its surface passes."""

    def test_restoring_the_influence_curve_status_fails(
        self, kind: str, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """The row's third witness: the fit stamps what the rule returns."""
        monkeypatch.setattr(
            longitudinal_estimator,
            "_inference_status",
            lambda data, folds, **_: "influence_curve",
        )
        with pytest.raises(AssertionError):
            assert_shows_interval(
                FITS[kind](IN_SAMPLE_FLOOR - 1),
                FEW,
                IN_SAMPLE_FLOOR - 3,
            )

    def test_a_threshold_of_zero_fails_the_witness(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """The longitudinal path reads its family's floor: both LTMLE floors read as zero."""
        monkeypatch.setattr(
            _inference_status,
            "CLUSTER_INTERVAL_FLOORS",
            {
                **_inference_status.CLUSTER_INTERVAL_FLOORS,
                "ltmle_in_sample": 0,
                "ltmle_cross_fitted": 0,
            },
        )
        result = fit_end_of_study(IN_SAMPLE_FLOOR - 1)
        with pytest.raises(AssertionError):
            assert_shows_interval(result, FEW, IN_SAMPLE_FLOOR - 3)
        with pytest.raises(AssertionError):
            assert_assessment_note(result, FEW)

    def test_an_at_or_below_comparison_fails_the_control(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(longitudinal_estimator, "cluster_inference_status", at_or_below)
        # The mutant still passes the witness, so only the control can catch it.
        assert_shows_interval(
            fit_end_of_study(IN_SAMPLE_FLOOR - 1),
            FEW,
            IN_SAMPLE_FLOOR - 3,
        )
        with pytest.raises(AssertionError):
            assert_keeps_inference(fit_end_of_study(IN_SAMPLE_FLOOR))

    def test_a_status_that_ignores_the_weights_fails_the_zero_mass_witness(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(
            longitudinal_estimator,
            "_inference_status",
            lambda data, folds, **_: cluster_inference_status(
                effective_clusters(data.cluster), minimum=IN_SAMPLE_FLOOR
            ),
        )
        with pytest.raises((AssertionError, ValueError)):
            assert_shows_interval(
                fit_end_of_study(IN_SAMPLE_FLOOR, **ONE_ZERO_MASS_CLUSTER),
                FEW,
                IN_SAMPLE_FLOOR - 3,
            )

    def test_a_replay_without_the_status_fails_the_truncation_check(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """The stamp belongs in the builders the replay shares, and not in ``fit`` alone."""
        result = fit_end_of_study(IN_SAMPLE_FLOOR - 1)
        refit = longitudinal_estimator._refit_bound

        def unstamped(*args: Any, **kwargs: Any) -> Any:
            replay = refit(*args, **kwargs)
            estimates = {
                name: replace(estimate, inference="influence_curve")
                for name, estimate in replay.estimates.items()
            }
            return replace(replay, estimates=estimates)

        monkeypatch.setattr(longitudinal_estimator, "_refit_bound", unstamped)
        with pytest.raises(CapabilityError, match="longitudinal_replay_fitted_bound_mismatch"):
            result.diagnostics.truncation_curve(bounds=[0.05])


class TestASavedLongitudinalResult:
    """A saved result loads with the status its fit stamped, and replays."""

    @pytest.mark.parametrize("route", ROUTES)
    def test_a_few_cluster_fit_keeps_its_status(self, route: str) -> None:
        result = fit_end_of_study(IN_SAMPLE_FLOOR - 1, simultaneous=True)
        restored = assert_round_trips(result, FEW, route)
        # The status and the replay read the same data and folds, so the replay matches.
        curve = restored.diagnostics.truncation_curve(bounds=[0.05])
        assert len(curve) == len(result.estimates)

    @pytest.mark.parametrize("route", ROUTES)
    def test_a_forty_cluster_fit_keeps_its_interval(self, route: str) -> None:
        result = fit_end_of_study(FEW_CLUSTER_THRESHOLD, simultaneous=True)
        restored = assert_round_trips(result, "influence_curve", route)
        assert restored.simultaneous is not None
        for name, estimate in restored.estimates.items():
            assert estimate.ci == result[name].ci

    def test_supported_fits_keep_their_intervals(self) -> None:
        in_sample = fit_end_of_study(FEW_CLUSTER_THRESHOLD, simultaneous=True)
        assert_keeps_inference(restore(in_sample, "pickle"))
        frame, _ = make_longitudinal(n=N, seed=0)
        unclustered = LTMLE(
            {"always": 1, "never": 0},
            reference="never",
            **learners(n_folds=5, simultaneous=True),
        ).fit(frame, outcome="Y", **NODES)
        assert_keeps_inference(restore(unclustered, "pickle"))
