"""Replicate-weight designs on the longitudinal estimators (roadmap X2, PR 2).

LTMLE, SDR, IPSI and the binned survival route read a replicate design from their container.
Each identity is checked against a computation on its own construction, and each mutation
control replaces the named piece with a plausible wrong one and asserts that the identity then
breaks by more than :data:`MUTATION_FLOOR` relative.
"""

from __future__ import annotations

import warnings
from dataclasses import replace
from typing import Any

import numpy as np
import pandas as pd
import pytest
from scipy.linalg import hadamard
from scipy.special import expit
from sklearn.linear_model import LinearRegression, LogisticRegression

import cleverly
from cleverly import ReplicateDesign
from cleverly._inference_status import (
    NO_REPLICATE_T_BANDS,
    NO_T_REFERENCE_BANDS,
    REPLICATE_REFIT_STATUS,
)
from cleverly.exceptions import CapabilityError, DataError, DataWarning, MethodConfigurationError
from cleverly.inference.cluster import influence_variance
from cleverly.inference.cluster_jackknife import (
    IPSI_JACKKNIFE_CONSTRUCTION,
    ONE_SPLIT,
    REPEATED_SPLIT,
    SDR_JACKKNIFE_CONSTRUCTION,
    jackknife_learner_refusal,
)
from cleverly.inference.replicate import (
    BOOTSTRAP_REFUSAL,
    CONCENTRATED_PSU_STATUS,
    CROSS_FIT_REFIT_REFUSAL,
    POLICY_WEIGHTED_REFUSAL,
    REFIT_SPLIT_ALTERNATIVE,
    REFIT_WITHOUT_REPLICATES_REFUSAL,
    baseline_refusal,
    jackknife_beside_replicates,
    replicate_band_units,
    replicate_covariance,
    replicate_variance,
)
from cleverly.interventions import FittedPolicy, Incremental, ModifiedPolicy
from cleverly.learners import GLM
from cleverly.learners.crossfit import Folds
from cleverly.longitudinal import (
    IPSI,
    LTMLE,
    SDR,
    DynamicRegimen,
    LongitudinalData,
    SequentialGComputation,
)

MUTATION_FLOOR = 1e-6

pytestmark = pytest.mark.filterwarnings("ignore")

REGIMENS = {"always": [1, 1], "never": [0, 0]}
KW = {
    "outcome": "y",
    "treatment": ["a1", "a2"],
    "baseline": ["w"],
    "time_varying": [[], ["l1"]],
    "weights": "wt",
}


# ---- constructions ---------------------------------------------------------------------------


def _jk1(psu: np.ndarray) -> np.ndarray:
    J = np.unique(psu).size
    return np.column_stack([np.where(psu == g, 0.0, J / (J - 1)) for g in range(J)])


def _brr(psu: np.ndarray, stratum: np.ndarray, L: int) -> np.ndarray:
    size = 4
    while size < L + 1:
        size *= 2
    H = hadamard(size)[:, 1 : L + 1]
    first = (psu % 2 == 0)[:, None]
    return np.where(first == (H[:, stratum].T > 0), 2.0, 0.0)


def _frame(n_psu: int, per: int, seed: int) -> pd.DataFrame:
    """Two binary nodes and one time-varying covariate, with PSU-level dependence."""
    rng = np.random.default_rng(seed)
    psu = np.repeat(np.arange(n_psu), per)
    n = psu.size
    w = rng.normal(size=n) + rng.normal(size=n_psu)[psu]
    a1 = rng.binomial(1, expit(0.3 * w))
    l1 = rng.binomial(1, expit(0.2 + 0.5 * a1 + 0.3 * w))
    a2 = rng.binomial(1, expit(-0.2 + a1 + 0.4 * l1))
    y = rng.binomial(1, expit(-0.3 + 0.4 * w + 0.5 * l1 + 0.4 * a2))
    wt = rng.uniform(1.0, 3.0, n)
    return pd.DataFrame(
        {"w": w, "a1": a1, "l1": l1, "a2": a2, "y": y, "wt": wt, "psu": psu, "st": psu // 2}
    )


def _jk1_frame(J: int = 9, per: int = 40, seed: int = 3) -> tuple[pd.DataFrame, ReplicateDesign]:
    frame = _frame(J, per, seed)
    for g, column in enumerate(_jk1(frame["psu"].to_numpy()).T):
        frame[f"jk{g}"] = frame["wt"] * column
    return frame, ReplicateDesign(columns=tuple(f"jk{g}" for g in range(J)), type="JK1")


def _brr_frame(L: int = 8, per: int = 25, seed: int = 5) -> tuple[pd.DataFrame, ReplicateDesign]:
    frame = _frame(2 * L, per, seed)
    multipliers = _brr(frame["psu"].to_numpy(), frame["st"].to_numpy(), L)
    names = []
    for r, column in enumerate(multipliers.T):
        frame[f"brr{r}"] = frame["wt"] * column
        names.append(f"brr{r}")
    return frame, ReplicateDesign(columns=tuple(names), type="BRR")


def _ltmle(**kwargs: Any) -> LTMLE:
    kwargs.setdefault("n_folds", 1)
    return LTMLE(
        REGIMENS,
        outcome_learner=GLM(family="binomial"),
        treatment_learner=LogisticRegression(),
        random_state=0,
        **kwargs,
    )


def _fit(estimator: Any, data: Any) -> Any:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return estimator.fit(data)


def _relative(a: float, b: float) -> float:
    return abs(a - b) / max(abs(b), 1e-300)


@pytest.fixture(scope="module")
def jk1_fits() -> tuple[Any, Any]:
    frame, design = _jk1_frame()
    replicate = _fit(_ltmle(), LongitudinalData.from_frame(frame, replicates=design, **KW))
    clustered = _fit(_ltmle(), LongitudinalData.from_frame(frame, id="psu", **KW))
    return replicate, clustered


@pytest.fixture(scope="module")
def brr_data() -> LongitudinalData:
    frame, design = _brr_frame()
    return LongitudinalData.from_frame(frame, replicates=design, **KW)


# ---- T21: JK1 reproduces the cluster fit ----------------------------------------------------


def test_t21_jk1_replicates_reproduce_the_cluster_fit(jk1_fits: tuple[Any, Any]) -> None:
    replicate, clustered = jk1_fits
    assert set(replicate) == set(clustered)
    psu = np.asarray(clustered.data.cluster)
    equal_shares = 1.0 / np.bincount(psu)[psu]
    for name in replicate:
        mine, theirs = replicate[name], clustered[name]
        assert mine.psi == theirs.psi
        # JK1 rescales the kept PSUs by J / (J - 1) whatever their mass: its linearized variance
        # is the delete-one-cluster jackknife at equal shares, which the cluster fit's variance
        # is not when the PSUs' weight masses differ.
        expected = influence_variance(theirs.influence_curve, psu, centring=equal_shares)
        assert mine.variance == pytest.approx(expected, rel=1e-10)
        assert mine.variance_source == "replicate"
        assert mine.reference_df == 8
        # The cluster-count statuses speak of the cluster variance, which is not reported. The
        # nine PSUs differ in weight mass and are fewer than the longitudinal floor of 20, so the
        # interval is labelled and kept on the design df.
        assert mine.inference == CONCENTRATED_PSU_STATUS
        assert mine.supplies_inference


def test_t21_mutation_stamp_another_curve(jk1_fits: tuple[Any, Any]) -> None:
    replicate, clustered = jk1_fits
    rw = replicate.data.replicates
    names = list(replicate)
    contrast = next(name for name in names if name.startswith("ate"))
    wrong = replicate_variance(replicate[names[0]].influence_curve, rw)
    assert _relative(np.sqrt(wrong), clustered[contrast].std_error) > MUTATION_FLOOR


# ---- T22: linearity, SDR and IPSI -----------------------------------------------------------


def test_t22_contrast_reads_the_replicate_covariance(brr_data: LongitudinalData) -> None:
    result = _fit(_ltmle(), brr_data)
    rw = brr_data.replicates
    means = [name for name in result if name.startswith("ey")]
    contrast = next(name for name in result if name.startswith("ate"))
    curves = np.column_stack([result[name].influence_curve for name in means])
    sigma = replicate_covariance(curves, rw)
    # ate = second regimen minus the reference (the first declared).
    gradient = np.array([-1.0, 1.0]) if "never vs always" in contrast else np.array([1.0, -1.0])
    assert result[contrast].variance == pytest.approx(gradient @ sigma @ gradient, rel=1e-10)
    assert result[contrast].reference_df == 8
    np.testing.assert_allclose(result.covariance(means), sigma, rtol=1e-10)


@pytest.mark.parametrize("engine", ["sdr", "ipsi"])
def test_t22_sdr_and_ipsi_stamp_their_own_curves(engine: str, brr_data: LongitudinalData) -> None:
    common: dict[str, Any] = {
        "outcome_learner": LinearRegression(),
        "treatment_learner": LogisticRegression(),
        "n_folds": 1,
        "random_state": 0,
    }
    estimator = (
        SDR(REGIMENS, **common)
        if engine == "sdr"
        else IPSI([Incremental(1.0), Incremental(2.0)], **common)
    )
    result = _fit(estimator, brr_data)
    rw = brr_data.replicates
    clustered = _fit(estimator, _clustered(brr_data))
    for name in result:
        item = result[name]
        assert item.variance_source == "replicate"
        assert item.variance == pytest.approx(
            replicate_variance(item.influence_curve, rw), rel=1e-12
        )
        # BRR over 8 strata reads the paired-PSU variance, not the cluster variance over 16
        # independent PSUs, which the clustered fit reports on the same curve.
        assert item.psi == clustered[name].psi
        assert _relative(item.variance, clustered[name].variance) > MUTATION_FLOOR


def _clustered(data: LongitudinalData) -> LongitudinalData:
    from dataclasses import replace

    return replace(data, replicates=None)


# ---- T23: folds and repeats -----------------------------------------------------------------


def test_t23_psu_balanced_folds_and_the_median_record() -> None:
    frame, design = _brr_frame(L=8, per=20)
    stratified = ReplicateDesign(design.columns, "BRR", strata="st")
    data = LongitudinalData.from_frame(frame, replicates=stratified, **KW)
    result = _fit(_ltmle(n_folds=5, repeats=2, simultaneous=False), data)
    for estimate in result.values():
        assert estimate.replicate is not None
        assert estimate.variance_source == "replicate"
    for repeat in result._repeats:
        folds = repeat.folds
        parts = repeat.estimates["ate_regimen[never vs always]"].components
        assert [x.name for x in parts] == ["ey_regimen[never]", "ey_regimen[always]"]
        for x in parts:
            level = repeat.estimates[x.name]
            assert x.support.label == level.support.label == "experimental"
            assert x.support.evidence == level.support.evidence == ("F28",)
            assert "Student t reference" in x.support.reason
            assert level.inference == CONCENTRATED_PSU_STATUS
            assert "concentrated weight mass" in level.support.reason
        # V = min(5, 2) folds, one PSU of each stratum in each fold.
        assert folds.n_folds == 2
        for h in range(8):
            rows = data.replicates.strata == h
            held = {int(folds.assignment[i]) for i in np.flatnonzero(rows)}
            assert held == {0, 1}
    assert "unbalanced_psu_folds" not in result.config.support_key.qualifiers
    # Every per-draw derived estimate reads the stored draws, which carry their records.
    means = [name for name in result if name.startswith("ey")]
    contrast = result.contrast(lambda psi: psi[0] - psi[1], means)
    assert contrast.variance_source == "replicate"
    assert np.all(np.isfinite(result.covariance(means)))
    for repeat in result._repeats:
        assert all(item.replicate is not None for item in repeat.estimates.values())
    plain = LongitudinalData.from_frame(frame, replicates=design, **KW)
    key = _fit(_ltmle(n_folds=2, simultaneous=False), plain).config.support_key
    assert "unbalanced_psu_folds" in key.qualifiers


# ---- T24: the refit route -------------------------------------------------------------------


def _glm_ltmle(regimens: Any = REGIMENS, **kwargs: Any) -> LTMLE:
    return LTMLE(
        regimens,
        outcome_learner=GLM(family="binomial"),
        treatment_learner=LogisticRegression(C=np.inf, max_iter=1000),
        n_folds=1,
        random_state=0,
        **kwargs,
    )


def _check_refit_components(result: Any, *, sparse: bool = False, failed: bool = False) -> None:
    from cleverly._inference_status import ARM_SUPPORT_FLOOR
    from cleverly.estimators._arm_leverage import uncorrected_arm_note
    from cleverly.longitudinal.estimator import _HISTORY_ROWS

    contrast = "ate_regimen[never vs always]"
    (draw,) = result.repeats
    # Even the failed BRR example has a sparse side. Withholding the
    # interval takes precedence over adding the sparse reason there.
    assert (result.fits["always"].effective_n < ARM_SUPPORT_FLOOR) == (sparse or failed)
    assert result.fits["never"].effective_n >= ARM_SUPPORT_FLOOR
    for report in (result, draw):
        parts = report.estimates[contrast].components
        assert [x.name for x in parts] == ["ey_regimen[never]", "ey_regimen[always]"]
        for arm, part in zip(("never", "always"), parts, strict=True):
            level = report.estimates[part.name]
            own = draw.estimates[part.name]
            assert part.support.label == level.support.label == "experimental"
            if sparse and arm == "always" and report is result:
                # The copy also names the floor of its own draw, which the refit replaces.
                assert level.support.evidence == ("F44",)
                assert part.support.evidence == ("F28", "F44")
                note = uncorrected_arm_note(
                    result.fits[arm].effective_n, ARM_SUPPORT_FLOOR, _HISTORY_ROWS
                )
                assert note and note in part.support.reason and note in level.support.reason
                continue
            # The copy keeps its in-sample width warning. The final level alone
            # reads the refit failures or the concentration of PSU weights.
            assert part.support == own.support
            assert f'plan "{arm}"' in part.support.reason
            assert part.support.evidence == ("F28",)
            if report is result:
                assert level.inference == (
                    REPLICATE_REFIT_STATUS if failed else CONCENTRATED_PSU_STATUS
                )
                assert level.support.evidence == (() if failed else ("F28",))


def test_jk1_sparse_history_after_refitting() -> None:
    frame, design = _jk1_frame(J=7, per=40)
    frame.loc[(frame.a1 == 1) & (frame.a2 == 1) & (frame.index % 5 != 0), "a2"] = 0
    data = LongitudinalData.from_frame(frame, replicates=design, **KW)
    result = _fit(_glm_ltmle(replicate_variance="refit"), data)
    _check_refit_components(result, sparse=True)


def test_t24_jk1_refits_are_the_delete_one_psu_refits() -> None:
    frame, design = _jk1_frame(J=7, per=40)
    data = LongitudinalData.from_frame(frame, replicates=design, **KW)
    result = _fit(_glm_ltmle(replicate_variance="refit"), data)
    _check_refit_components(result)
    record = next(iter(result.values())).replicate
    assert record.route == "refit"
    covariance = record.covariance
    plain = _glm_ltmle()
    psu = frame["psu"].to_numpy()
    for g in range(7):
        kept = _fit(plain, LongitudinalData.from_frame(frame[psu != g], id="psu", **KW))
        for column, name in enumerate(covariance.names):
            assert covariance.values[g, column] == pytest.approx(
                kept[name].inference_value, rel=1e-8
            )
    for item in result.values():
        # Seven PSUs of unequal weight mass: labelled, and the refit variance is the one shown.
        assert item.inference == CONCENTRATED_PSU_STATUS
        assert item.variance == pytest.approx(item.replicate.refit_variance, rel=1e-12)


def test_t24_mutation_refit_with_full_weights() -> None:
    """Refitting under the full-sample weights in place of replicate r's leaves no spread."""
    frame, _ = _jk1_frame(J=7, per=40)
    full = _fit(_glm_ltmle(), LongitudinalData.from_frame(frame, id="psu", **KW))
    kept = _fit(_glm_ltmle(), LongitudinalData.from_frame(frame[frame["psu"] != 0], **KW))
    name = next(iter(full))
    assert _relative(full[name].inference_value, kept[name].inference_value) > MUTATION_FLOOR


def test_t24_a_failed_replicate_withholds_and_is_not_dropped() -> None:
    frame, design = _brr_frame(L=4, per=25)
    # No unit that replicate 0 keeps follows "always" through both nodes. The columns stay BRR
    # half-samples: zeroing rows inside a kept PSU would contradict the type, which refuses
    # (check_type_pattern). Replicates 3 and 4 also delete every PSU that keeps a follower.
    follows = (frame["a1"] == 1) & (frame["a2"] == 1)
    frame.loc[follows & (frame["brr0"] > 0.0), "a2"] = 0
    data = LongitudinalData.from_frame(frame, replicates=design, **KW)
    with pytest.warns(DataWarning, match=r"replicate column\(s\) \['brr0'"):
        result = _glm_ltmle(replicate_variance="refit").fit(data)
    _check_refit_components(result, failed=True)
    withheld = [item for item in result.values() if item.inference == REPLICATE_REFIT_STATUS]
    assert withheld
    for item in withheld:
        assert tuple(item.replicate.failed_replicates) == (0, 3, 4)
        assert not item.supplies_inference
    # The node guard names the empty node: the half-sample GLM would extrapolate otherwise.
    assert any("no follower" in str(text) for text in withheld[0].replicate.failures)


def test_t24_no_floor_on_ltmle_at_six_psus() -> None:
    frame, design = _jk1_frame(J=6, per=50)
    data = LongitudinalData.from_frame(frame, replicates=design, **KW)
    result = _fit(_glm_ltmle(replicate_variance="refit"), data)
    for item in result.values():
        # No estimand floor: the six PSUs of unequal weight mass label the interval and keep it
        # on the design df.
        assert item.inference == CONCENTRATED_PSU_STATUS
        assert item.supplies_inference
        assert item.reference_df == 5


# ---- T25: refusals --------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("build", "refusal"),
    [
        (lambda: _ltmle(replicate_variance="refit", n_folds=3), CROSS_FIT_REFIT_REFUSAL),
        (lambda: _ltmle(replicate_variance="refit", n_bootstrap=5), BOOTSTRAP_REFUSAL),
        (
            lambda: _ltmle(replicate_variance="refit", cluster_variance="jackknife"),
            jackknife_beside_replicates(),
        ),
        (
            lambda: _ltmle(
                replicate_variance="refit", variance="policy_weighted", simultaneous=False
            ),
            POLICY_WEIGHTED_REFUSAL,
        ),
        (
            lambda: SDR(REGIMENS, n_folds=1, replicate_variance="refit"),
            jackknife_learner_refusal(SDR_JACKKNIFE_CONSTRUCTION, "refit"),
        ),
        (
            lambda: IPSI([Incremental(2.0)], n_folds=1, replicate_variance="refit"),
            jackknife_learner_refusal(IPSI_JACKKNIFE_CONSTRUCTION, "refit"),
        ),
    ],
)
def test_t25_construction_refusals(build: Any, refusal: Any) -> None:
    with pytest.raises(CapabilityError) as raised:
        build()
    assert raised.value.refusal == refusal


@pytest.mark.parametrize(
    ("estimator", "refusal"),
    [
        (lambda: _ltmle(n_bootstrap=5), BOOTSTRAP_REFUSAL),
        (lambda: _ltmle(variance="policy_weighted", simultaneous=False), POLICY_WEIGHTED_REFUSAL),
        (lambda: _ltmle(cluster_variance="jackknife"), jackknife_beside_replicates()),
        (
            lambda: SequentialGComputation(REGIMENS, outcome_learner=GLM(family="binomial")),
            baseline_refusal("SequentialGComputation"),
        ),
        (
            lambda: LTMLE(REGIMENS, n_folds=1, replicate_variance="refit"),
            jackknife_learner_refusal("the outcome learner the default library", "refit"),
        ),
    ],
)
def test_t25_data_refusals(estimator: Any, refusal: Any, brr_data: LongitudinalData) -> None:
    with pytest.raises(CapabilityError) as raised:
        _fit(estimator(), brr_data)
    assert raised.value.refusal == refusal


def test_t25_refit_without_replicates_refuses() -> None:
    frame, _ = _jk1_frame()
    data = LongitudinalData.from_frame(frame, id="psu", **KW)
    with pytest.raises(CapabilityError) as raised:
        _fit(_ltmle(replicate_variance="refit"), data)
    assert raised.value.refusal == REFIT_WITHOUT_REPLICATES_REFUSAL


def test_supplied_splits_refuse_the_refit() -> None:
    """``refit`` takes splits that ``repeats=`` and ``n_folds=`` do not count (X369).

    The replicate refits read one in-sample split. With several, the report would be the median
    over them with the variance of the first. With one that cross-fits, a fitted policy would be
    fitted again under each replicate, and the refits would estimate other targets.
    """
    frame, design = _jk1_frame(J=20)
    data = LongitudinalData.from_frame(frame, replicates=design, **KW)
    psu = frame["psu"].to_numpy()
    splits = (Folds(psu % 5, 5), Folds(psu // 4, 5))
    calls: list[int] = []

    def step(rows: Any) -> Any:
        calls.append(len(rows))
        return ModifiedPolicy("on", apply=lambda a, h: np.ones(len(a)), policy_kind="known")

    fitted = [DynamicRegimen("p", (1, FittedPolicy("rule", fit=step, target="fold_average")))]
    several = replace(jackknife_learner_refusal(REPEATED_SPLIT, "refit"), alternative=ONE_SPLIT)
    refitted = _glm_ltmle(replicate_variance="refit")
    with pytest.raises(CapabilityError) as raised:
        refitted.refit(data, frozen_folds=splits)
    assert raised.value.refusal == several
    for regimens in (REGIMENS, fitted):
        estimator = _glm_ltmle(regimens, replicate_variance="refit")
        with pytest.raises(CapabilityError) as raised:
            estimator.refit(data, frozen_folds=splits[:1])
        assert raised.value.refusal == replace(
            CROSS_FIT_REFIT_REFUSAL, alternative=REFIT_SPLIT_ALTERNATIVE
        )
    assert not calls
    # An in-sample split runs, and so does each of these under the linearized variance.
    own = refitted.refit(data, frozen_folds=(Folds.single(data.n),))
    assert len(own.repeats) == 1
    assert {estimate.inference for estimate in own.estimates.values()} == {"influence_curve"}
    assert len(_glm_ltmle().refit(data, frozen_folds=splits).repeats) == 2
    assert len(_glm_ltmle(fitted).refit(data, frozen_folds=splits[:1]).repeats) == 1
    assert len(calls) == 5


def test_t25_methods_refuse_the_sdr_and_ipsi_refit() -> None:
    inference = cleverly.methods.Inference(replicate_variance="refit")
    with pytest.raises(MethodConfigurationError) as raised:
        cleverly.methods.SDRMethod(inference=inference)
    assert raised.value.refusal == jackknife_learner_refusal(SDR_JACKKNIFE_CONSTRUCTION, "refit")
    with pytest.raises(MethodConfigurationError):
        cleverly.methods.IPSIMethod(inference=inference).estimator_kwargs(longitudinal=True)


def test_t25_the_continuous_grid_keeps_its_x6_refusal() -> None:
    design = ReplicateDesign(columns=("r0", "r1"), type="BRR")
    with pytest.raises(CapabilityError) as raised:
        cleverly.TimeToEvent(
            time="t", event="e", treatment="a", baseline=["w"], grid="continuous", replicates=design
        )
    assert raised.value.refusal.roadmap == "X6"


def test_t25_a_long_panel_replicate_column_varying_within_a_unit_refuses() -> None:
    panel = pd.DataFrame(
        {
            "i": np.repeat(np.arange(12), 2),
            "t": np.tile([1, 2], 12),
            "a": np.tile([0, 1], 12),
            "w": np.repeat(np.linspace(0, 1, 12), 2),
            "y": np.repeat(np.tile([0.0, 1.0], 6), 2),
            "wt": 1.0,
            "r0": np.tile([0.0, 2.0], 12),
            "r1": 1.0,
        }
    )
    design = ReplicateDesign(columns=("r0", "r1"), type="JK1")
    with pytest.raises(DataError, match="more than one value"):
        LongitudinalData.from_long_panel(
            panel,
            unit="i",
            time="t",
            treatment="a",
            baseline=["w"],
            outcome="y",
            weights="wt",
            replicates=design,
        )


# ---- T26: the data layer --------------------------------------------------------------------


def test_t26_containers_resolve_the_same_design() -> None:
    frame, design = _brr_frame(L=4, per=10)
    wide = LongitudinalData.from_frame(frame, replicates=design, **KW)
    point = cleverly.data.CausalData.from_frame(
        frame, outcome="y", treatment="a1", covariates=["w"], weights="wt", replicates=design
    )
    np.testing.assert_array_equal(wide.cluster, point.cluster)
    np.testing.assert_allclose(wide.replicates.multipliers, point.replicates.multipliers)
    frame = frame.assign(
        ftime=np.where(frame["y"] == 1, 1.0, 2.0), ftype=frame["y"].astype(int), i=frame.index
    )
    survival = LongitudinalData.from_time_to_event(
        frame,
        time="ftime",
        event="ftype",
        treatment="a1",
        baseline=["w"],
        weights="wt",
        grid=[1.0, 2.0],
        replicates=design,
    )
    np.testing.assert_array_equal(survival.cluster, point.cluster)
    long = frame.loc[frame.index.repeat(2)].assign(t=np.tile([1, 2], len(frame)))
    long["a"] = np.where(long["t"] == 1, long["a1"], long["a2"])
    panel = LongitudinalData.from_long_panel(
        long,
        unit="i",
        time="t",
        treatment="a",
        baseline=["w"],
        outcome="y",
        weights="wt",
        replicates=design,
    )
    np.testing.assert_array_equal(panel.cluster, point.cluster)


def test_t26_subset_and_replicate_weights(brr_data: LongitudinalData) -> None:
    keep = np.flatnonzero(brr_data.cluster < 6)
    sub = brr_data.subset(keep)
    assert sub.replicates is not None
    np.testing.assert_array_equal(sub.replicates.multipliers, brr_data.replicates.multipliers[keep])
    with pytest.raises(CapabilityError):
        brr_data.subset(np.r_[keep, keep[:1]])
    refit = brr_data.with_replicate_weights(0)
    assert refit.replicates is None
    np.testing.assert_array_equal(refit.cluster, brr_data.cluster)
    expected = brr_data.replicates.multipliers[:, 0] * brr_data.weights
    np.testing.assert_allclose(refit.weights, expected / expected.mean())


# ---- T28: support key and serialization -----------------------------------------------------


def test_t28_the_key_records_the_type_and_route(jk1_fits: tuple[Any, Any]) -> None:
    replicate, _ = jk1_fits
    key = replicate.config.support_key
    options = dict(key.options)
    assert options["replicate_type"] == "JK1"
    assert options["replicate_variance"] == "linearized"
    assert key.dependence == "replicate_below_floor"


def test_t16b_a_longitudinal_replicate_fit_round_trips(
    jk1_fits: tuple[Any, Any], tmp_path: Any
) -> None:
    replicate, _ = jk1_fits
    path = tmp_path / "fit.cleverly"
    replicate.save(path)
    loaded = cleverly.load(path)
    for name in replicate:
        assert loaded[name].variance == replicate[name].variance
        assert loaded[name].replicate is not None
        assert loaded[name].reference_df == replicate[name].reference_df


def test_t23_mutation_stamp_only_the_median() -> None:
    """Draws stored without their records give a repeated fit's contrast the cluster variance."""
    from dataclasses import replace

    frame, design = _brr_frame(L=8, per=20)
    data = LongitudinalData.from_frame(frame, replicates=design, **KW)
    result = _fit(_ltmle(n_folds=2, repeats=2, simultaneous=False), data)
    bare = tuple(
        replace(
            repeat,
            estimates={
                name: replace(item, replicate=None) for name, item in repeat.estimates.items()
            },
        )
        for repeat in result._repeats
    )
    mutated = replace(result, _repeats=bare)
    means = [name for name in result if name.startswith("ey")]
    contrast = mutated.contrast(lambda psi: psi[0] - psi[1], means)
    assert contrast.variance_source != "replicate"


def test_t23_mutation_folds_drawn_over_the_groups() -> None:
    """A random partition of the PSUs, ignoring the strata, leaves a stratum in one fold."""
    from cleverly.learners.crossfit import random_partition

    frame, design = _brr_frame(L=8, per=20)
    stratified = ReplicateDesign(design.columns, "BRR", strata="st")
    data = LongitudinalData.from_frame(frame, replicates=stratified, **KW)
    strata = data.replicates.strata
    unbalanced = 0
    for seed in range(5):
        assignment = random_partition(data.n, 2, cluster=data.cluster, seed=seed).assignment
        unbalanced += sum(
            len({int(assignment[i]) for i in np.flatnonzero(strata == h)}) < 2 for h in range(8)
        )
    assert unbalanced > 0


# ---- the review's additions: summary, bands, totals, centring, more refusals ------------------


def test_t21_the_summary_names_the_design_df_not_the_cluster_rule(
    jk1_fits: tuple[Any, Any],
) -> None:
    replicate, _ = jk1_fits
    text = str(replicate.summary())
    assert "J - 2" not in text
    assert "replicate" in text.lower()
    assert "PSU groups" in text
    assert "the the" not in " ".join(text.split())
    # The missing band names the design df, not the cluster count or the folds.
    flat = " ".join(str(replicate.summary(detail="full")).split())
    assert NO_REPLICATE_T_BANDS in flat
    assert NO_T_REFERENCE_BANDS not in flat


def test_t22_an_explicit_band_reads_the_replicate_records(brr_data: LongitudinalData) -> None:
    from cleverly.inference.multiplier import simultaneous_bands

    result = _fit(_ltmle(), brr_data)
    assert result.simultaneous is None
    means = {name: result[name] for name in result if name.startswith("ey")}
    band = simultaneous_bands(means, n_replicates=40_000, random_state=0, band_reference="t")
    curves = np.column_stack([item.influence_curve for item in means.values()])
    sigma = replicate_covariance(curves, brr_data.replicates)
    se = np.sqrt(np.diag(sigma))
    np.testing.assert_allclose([item.std_error for item in means.values()], se, rtol=1e-10)
    from cleverly.inference.multiplier import replicate_critical_value

    # The band draws the replicate rows B with B'B the replicate covariance, on its seed.
    units = replicate_band_units(curves, brr_data.replicates)
    expected = replicate_critical_value(units, se, alpha=0.05, n_replicates=40_000, random_state=0)
    assert band.critical_value == pytest.approx(expected, rel=1e-12)
    # The mutation: the PSU cluster covariance of the same curves, drawn on the same seed.
    from cleverly.inference.cluster import influence_covariance
    from cleverly.inference.multiplier import covariance_units

    clustered = covariance_units(influence_covariance(curves, cluster=result.data.cluster))
    wrong = replicate_critical_value(
        clustered,
        np.sqrt(np.diag(clustered.T @ clustered)),
        alpha=0.05,
        n_replicates=40_000,
        random_state=0,
    )
    assert _relative(wrong, band.critical_value) > MUTATION_FLOOR


def _survival_frame(
    n_psu: int, per: int, seed: int, kind: str = "JK1"
) -> tuple[pd.DataFrame, ReplicateDesign]:
    from cleverly.datasets.survival_point import make_point_survival

    frame, _ = make_point_survival(n=n_psu * per, seed=seed, n_times=4)
    psu = np.arange(len(frame)) % n_psu
    frame["wt"] = np.random.default_rng(seed).uniform(1.0, 2.0, len(frame))
    multipliers = _jk1(psu) if kind == "JK1" else _brr(psu, psu // 2, n_psu // 2)
    names = tuple(f"rep{g}" for g in range(multipliers.shape[1]))
    for name, column in zip(names, multipliers.T, strict=True):
        frame[name] = frame["wt"] * column
    return frame, ReplicateDesign(columns=names, type=kind)


SURVIVAL = {"time": "time", "event": "event", "treatment": "A", "baseline": ["W1", "W2"]}


def _isotonic_fit(monkeypatch: pytest.MonkeyPatch, route: str, *, replicates: bool = True) -> Any:
    """An isotonic survival fit at 48 PSUs whose projection moves one level.

    The projection moves nothing on this law, so the wrapper lowers each curve's last level
    after the real projection and records the move, as a non-monotone curve would.
    """
    from cleverly.longitudinal import estimator as module

    real = module._project_fits

    def moved(fits: Any) -> Any:
        out, moves = real(fits)
        last = max(out, key=lambda key: out[key].horizon)
        before = out[last].psi_scaled
        out[last] = replace(out[last], psi_scaled=before - 1e-3)
        fit = out[last]
        return out, (*moves, (fit.regimen.label, fit.cause, fit.horizon, before, before - 1e-3))

    monkeypatch.setattr(module, "_project_fits", moved)
    frame, design = _survival_frame(n_psu=48, per=12, seed=3)
    data = LongitudinalData.from_time_to_event(frame, weights="wt", replicates=design, **SURVIVAL)
    if not replicates:
        data = _clustered(data)
    estimator = LTMLE(
        {"a1": 1, "a0": 0},
        reference="a0",
        outcome_learner=GLM(family="binomial"),
        treatment_learner=LogisticRegression(),
        censoring_learner=LogisticRegression(),
        n_folds=1,
        random_state=0,
        isotonic=True,
        simultaneous=True,
        replicate_variance=route if replicates else "linearized",
    )
    return _fit(estimator, data)


@pytest.mark.parametrize("route", ["linearized", "refit"])
def test_t22_an_isotonic_survival_fit_at_many_psus_attaches_no_cluster_band(
    route: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    result = _isotonic_fit(monkeypatch, route)
    assert result.isotonic_moves
    assert result.simultaneous is None
    assert all(item.reference_df == 47 for item in result.values())
    # The witness: at the same moves the clustered fit builds its band at the unprojected
    # levels, which the cluster rule at 48 PSUs gives a reference. The refit route's
    # unprojected levels are these cluster-rule estimates, so only its own branch withholds.
    assert _isotonic_fit(monkeypatch, route, replicates=False).simultaneous is not None


def test_t22_mutation_leave_the_unprojected_levels_unstamped(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Without the stamp on the unprojected levels the moved fit attaches a cluster band."""
    from cleverly.longitudinal import estimator as module

    real = module.replicate_estimates
    calls = [0]

    def first_only(items: Any, rw: Any, **kwargs: Any) -> Any:
        calls[0] += 1
        # One repeat: the first call stamps the reported levels, the second the unprojected.
        return real(items, rw, **kwargs) if calls[0] == 1 else dict(items)

    monkeypatch.setattr(module, "replicate_estimates", first_only)
    result = _isotonic_fit(monkeypatch, "linearized")
    assert calls[0] == 2
    assert result.simultaneous is not None


def test_t25_survival_drtmle_refuses_a_replicate_design() -> None:
    from dataclasses import replace

    from cleverly.longitudinal.drift import REPLICATES_REFUSAL, drift_design_refusal

    frame, design = _survival_frame(n_psu=8, per=25, seed=4)
    # combined=False without weights=: the container's weights are all one.
    unweighted = ReplicateDesign(design.columns, "JK1", combined=False)
    bare = frame.assign(
        **{name: _jk1(np.arange(len(frame)) % 8)[:, g] for g, name in enumerate(design.columns)}
    )
    data = LongitudinalData.from_time_to_event(bare, replicates=unweighted, **SURVIVAL)
    assert not data.is_weighted
    assert drift_design_refusal(data, {"a1": 1, "a0": 0}) == REPLICATES_REFUSAL
    constant = frame.assign(wt=1.0)
    for g, name in enumerate(design.columns):
        constant[name] = _jk1(np.arange(len(frame)) % 8)[:, g]
    data = LongitudinalData.from_time_to_event(
        constant, weights="wt", replicates=design, **SURVIVAL
    )
    assert not data.is_weighted
    assert drift_design_refusal(data, {"a1": 1, "a0": 0}) == REPLICATES_REFUSAL
    # The mutation: without the replicate check the design refusal lets the fit through.
    assert drift_design_refusal(replace(data, replicates=None), {"a1": 1, "a0": 0}) is None


def test_t25_the_pseudo_learner_meets_the_refit_learner_rule(brr_data: LongitudinalData) -> None:
    from sklearn.ensemble import RandomForestRegressor

    estimator = _glm_ltmle(replicate_variance="refit")
    estimator.pseudo_learner = RandomForestRegressor(n_estimators=5)
    refusal = estimator._jackknife_data_refusal(brr_data, None, "refit")
    assert refusal == jackknife_learner_refusal(
        "the pseudo-outcome learner RandomForestRegressor", "refit"
    )
    # The mutation: the outcome learner alone passes the rule.
    estimator.pseudo_learner = None
    assert estimator._jackknife_data_refusal(brr_data, None, "refit") is None


def test_t25_the_competing_risk_total_reads_the_replicate_records() -> None:
    frame, design = _survival_frame(n_psu=16, per=25, seed=6, kind="BRR")
    rng = np.random.default_rng(6)
    frame["event"] = np.where(frame["event"] == 1, rng.integers(1, 3, len(frame)), 0)
    data = LongitudinalData.from_time_to_event(
        frame, weights="wt", replicates=design, causes={1: "c1", 2: "c2"}, **SURVIVAL
    )
    estimator = LTMLE(
        {"a1": 1, "a0": 0},
        reference="a0",
        outcome_learner=GLM(family="binomial"),
        treatment_learner=LogisticRegression(),
        censoring_learner=LogisticRegression(),
        competing_learner=GLM(family="binomial"),
        n_folds=1,
        random_state=0,
        simultaneous=False,
    )
    result = _fit(estimator, data)
    table = result.incidence_total()
    column = next(name for name in table.columns if "std_err" in name)
    row = table.iloc[-1]
    names = [
        name
        for name in result
        if name.startswith("cif_regimen")
        and f"[{row['regimen']}" in name
        and name.endswith(f"{int(result.config.horizons[-1])}]")
    ]
    curve = np.sum([result[name].influence_curve for name in names], axis=0)
    expected = np.sqrt(replicate_variance(curve, design_of(result)))
    assert row[column] == pytest.approx(expected, rel=1e-10)
    # The mutation: the PSU cluster variance of the same curve differs.
    from cleverly.inference.cluster import influence_covariance

    clustered = np.sqrt(influence_covariance(curve.reshape(-1, 1), cluster=result.data.cluster))
    assert _relative(float(clustered[0, 0]), expected) > MUTATION_FLOOR


def design_of(result: Any) -> Any:
    return result.data.replicates


def _continuous_frame() -> tuple[pd.DataFrame, ReplicateDesign]:
    rng = np.random.default_rng(5)
    J, per = 9, 60
    psu = np.repeat(np.arange(J), per)
    n = psu.size
    w = rng.normal(size=n) + rng.normal(size=J)[psu]
    a1 = rng.binomial(1, expit(0.8 * w))
    l1 = rng.binomial(1, expit(0.2 + 0.5 * a1 + 0.8 * w))
    a2 = rng.binomial(1, expit(-0.2 + a1 + 0.9 * l1 + 0.5 * w))
    y = rng.uniform(0, 100, n) * expit(w**2 - 1 + l1 + a2)
    wt = rng.uniform(1, 3, n)
    frame = pd.DataFrame({"w": w, "a1": a1, "l1": l1, "a2": a2, "y": y, "wt": wt, "psu": psu})
    for g, column in enumerate(_jk1(psu).T):
        frame[f"jk{g}"] = wt * column
    return frame, ReplicateDesign(columns=tuple(f"jk{g}" for g in range(J)), type="JK1")


def test_t27_the_centring_bound_on_a_loosely_targeted_fit() -> None:
    """A non-vanishing witness: bounded steps and a loose tol leave real node scores."""
    from cleverly.longitudinal.estimator import _longitudinal_centring_warning

    frame, design = _continuous_frame()
    data = LongitudinalData.from_frame(frame, replicates=design, **KW)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        result = _glm_ltmle(tol=1e-2, max_iter=200, step_bound=0.02).fit(data)
    assert not [w for w in caught if "does not average" in str(w.message)]
    span = float(result.scaler.range)
    assert span > 50
    for fit in result.repeats[0].fits.values():
        scores = sum(float(np.sum(step.fluctuation.score)) for step in fit.steps)
        t0 = float(np.mean(fit.influence_curve_scaled))
        # The exact identity: the curve's mean is the sum of the node scores.
        assert abs(t0 - scores) <= 1e-12
        bound = sum(1e-2 * float(np.sum(step.fluctuation.score_scale)) for step in fit.steps)
        assert abs(t0) <= bound
        # The witness is not vanishing: the bound without the outcome range is exceeded on
        # the reported scale, so dropping the range factor would warn on this fit.
        assert abs(span * t0) > bound
    assert _longitudinal_centring_warning(result) is None
    # The mutations, at the bound's own scale: each regimen's tau from its steps.
    index = result.parameter_index
    tau, t0 = {}, {}
    for fit in result.repeats[0].fits.values():
        name = next(
            name
            for name, key in index.items()
            if key == (fit.regimen.label, fit.cause, fit.horizon)
        )
        tau[name] = span * sum(
            1e-2 * float(np.sum(step.fluctuation.score_scale)) for step in fit.steps
        )
        t0[name] = float(np.mean(result[name].influence_curve))
    top, bottom = "ey_regimen[always]", "ey_regimen[never]"
    contrast = next(name for name in result if name.startswith("ate"))
    sign = -1.0 if "never vs always" in contrast else 1.0

    def moved(mean: float) -> Any:
        """The fit with the top regimen's curve at ``mean`` and the contrast rebuilt from it."""
        curve = result[top].influence_curve + (mean - t0[top])
        ate = sign * (curve - result[bottom].influence_curve)
        estimates = {
            **result.estimates,
            top: replace(result[top], influence_curve=curve),
            contrast: replace(result[contrast], influence_curve=ate),
        }
        return replace(result, estimates=estimates)

    # Half the bound passes, and so does the contrast, whose bound is tau_a + tau_b.
    assert _longitudinal_centring_warning(moved(0.5 * tau[top])) is None
    # One and a half times the contrast's bound: the regimen route and the contrast's
    # least-squares route both catch it.
    message = _longitudinal_centring_warning(moved(1.5 * (tau[top] + tau[bottom]) + t0[bottom]))
    assert message is not None and top in message and contrast in message
    # Just over the regimen's own bound (and under the contrast's): the regimen alone.
    message = _longitudinal_centring_warning(moved(1.5 * tau[top]))
    assert message is not None and top in message


def test_t25_a_learned_regimen_names_replicates() -> None:
    """A learned regimen needs n_folds >= 2, so the refit route meets its cross-fit refusal."""
    from tests.unit import test_longitudinal_learned_regimen as learned_regimen

    frame = learned_regimen.panel()
    J = 8
    psu = np.arange(len(frame)) % J
    for g, column in enumerate(_jk1(psu).T):
        frame[f"jk{g}"] = column
    design = ReplicateDesign(columns=tuple(f"jk{g}" for g in range(J)), type="JK1", combined=False)
    data = LongitudinalData.from_frame(frame, replicates=design, **learned_regimen.COLUMNS)
    estimator = LTMLE(
        cleverly.longitudinal.LearnedRegimen(),
        **learned_regimen.settings(),
    )
    with pytest.raises(CapabilityError, match="replicates="):
        _fit(estimator, data)


@pytest.mark.parametrize("engine", [SDR, IPSI])
def test_t25_the_engine_refusal_comes_before_the_cross_fit_row(engine: Any) -> None:
    regimens = REGIMENS if engine is SDR else [Incremental(2.0)]
    with pytest.raises(CapabilityError) as raised:
        engine(regimens, n_folds=10, replicate_variance="refit")
    construction = SDR_JACKKNIFE_CONSTRUCTION if engine is SDR else IPSI_JACKKNIFE_CONSTRUCTION
    assert raised.value.refusal == jackknife_learner_refusal(construction, "refit")


def test_t25_the_bootstrap_draws_refuse_a_replicate_design(brr_data: LongitudinalData) -> None:
    from cleverly.inference.bootstrap import run_bootstrap

    with pytest.raises(CapabilityError) as raised:
        run_bootstrap(brr_data, lambda data: {}, n_replicates=3, random_state=0)
    assert raised.value.refusal == BOOTSTRAP_REFUSAL


def _with_jk1(frame: pd.DataFrame, J: int = 10) -> tuple[pd.DataFrame, ReplicateDesign]:
    frame = frame.copy()
    psu = np.arange(len(frame)) % J
    names = tuple(f"jk{g}" for g in range(J))
    for name, column in zip(names, _jk1(psu).T, strict=True):
        frame[name] = column
    return frame, ReplicateDesign(columns=names, type="JK1", combined=False)


def test_m7_a_separable_hazard_fit_stamps_every_estimate() -> None:
    """The one-step hazard path and a separable regimen read the records by linearity."""
    from cleverly.longitudinal import Separable
    from tests.discrete_law_point_survival import survival_law

    law = survival_law(causes=2)
    frame, design = _with_jk1(law.frame().sample(n=300, random_state=3).reset_index(drop=True))
    data = LongitudinalData.from_frame(frame, replicates=design, **law.fit_columns())
    regimens = {"a0": 0, "a1": 1, "sep": Separable(arms={"death": 0, "relapse": 1}, first="death")}
    estimator = LTMLE(
        regimens,
        outcome_learner=LogisticRegression(),
        treatment_learner=LogisticRegression(),
        censoring_learner=LogisticRegression(),
        competing_learner=LogisticRegression(),
        survival_model="hazard",
        targeting="one_step",
        n_folds=1,
        random_state=0,
        simultaneous=False,
    )
    result = _fit(estimator, data)
    assert result
    for name, item in result.items():
        assert item.replicate is not None, name
        # A constant-node incidence keeps its parameter status; every other reads df 9.
        assert item.reference_df == (9 if item.supplies_inference else None), name
    assert sum(item.supplies_inference for item in result.values()) > len(result) // 2


def test_m7_a_fold_average_tuned_fit_stamps_every_estimate() -> None:
    """Each fold's Hájek mean linearizes to the stored fold-centred curve, so (L) holds."""
    from tests.unit import _tuned_sweep_kinds as tuned

    frame, design = _with_jk1(tuned.lawq.sample(400, 3))
    data = LongitudinalData.from_frame(frame, replicates=design, **tuned.PANEL_COLUMNS)
    estimator = LTMLE([tuned._quantile_regimen("fold_average"), tuned._natural()], **tuned._panel())
    result = _fit(estimator, data)
    for name, item in result.items():
        assert item.replicate is not None, name
        assert item.variance_source == "replicate"


def test_m7_an_identically_zero_curve_is_not_a_fit_status(brr_data: LongitudinalData) -> None:
    """A degenerate contrast reads no group: its df is the design's, and no fit status follows."""
    from dataclasses import replace

    from cleverly.inference.replicate import estimate_df, replicate_estimates

    result = _fit(_ltmle(), _clustered(brr_data))
    name = next(iter(result))
    zero = replace(result[name], influence_curve=np.zeros(result.n))
    stamped = replicate_estimates({**result.estimates, "zero": zero}, brr_data.replicates)
    assert stamped["zero"].variance == 0.0
    assert stamped["zero"].reference_df == estimate_df(brr_data.replicates)
    assert all(item.supplies_inference for item in stamped.values())


# ---- review remediation: refusals and derived estimates ---------------------------------------


def test_t25_a_structural_nested_mean_refuses_a_replicate_design(
    brr_data: LongitudinalData,
) -> None:
    from cleverly.longitudinal.structural import StructuralNestedMean

    estimator = StructuralNestedMean(
        REGIMENS,
        outcome_learner=LinearRegression(),
        treatment_learner=LogisticRegression(),
        n_folds=1,
    )
    with pytest.raises(CapabilityError) as caught:
        estimator.fit(brr_data)
    assert str(caught.value) == baseline_refusal("StructuralNestedMean").message()


def test_t25_survival_ctmle_refuses_a_replicate_design() -> None:
    from dataclasses import replace

    from cleverly.longitudinal.collaborative import (
        CLUSTER_REFUSAL,
        REPLICATES_REFUSAL,
        survival_design_refusal,
    )

    frame, design = _survival_frame(n_psu=8, per=25, seed=4)
    data = LongitudinalData.from_time_to_event(frame, weights="wt", replicates=design, **SURVIVAL)
    regimens = {"a1": 1, "a0": 0}
    assert survival_design_refusal(data, regimens) == REPLICATES_REFUSAL
    assert "replicates=" in REPLICATES_REFUSAL.condition
    # The mutation: without the replicate check the container's PSU groups meet the cluster
    # row, whose text names id= and not the design the user passed.
    assert data.cluster is not None
    assert survival_design_refusal(replace(data, replicates=None), regimens) == CLUSTER_REFUSAL


@pytest.mark.parametrize("route", ["linearized", "refit"])
def test_b2_a_ratio_reads_the_replicate_records(route: str, brr_data: LongitudinalData) -> None:
    result = _fit(_glm_ltmle(replicate_variance=route), brr_data)
    top, bottom = "ey_regimen[always]", "ey_regimen[never]"
    ratio = result.ratio(top, bottom)
    assert ratio.variance_source == "replicate"
    assert ratio.replicate is not None
    assert ratio.reference_df == 8
    # The log-ratio delta method on the route's own covariance of the two means.
    sigma = result.covariance([top, bottom])
    gradient = np.array([1.0 / result[top].psi, -1.0 / result[bottom].psi])
    expected = float(np.sqrt(gradient @ sigma @ gradient))
    assert ratio.std_error == pytest.approx(expected, rel=1e-10)
    if route == "refit":
        # The mutation: the linearized curve's variance is not the refit record's.
        linear = np.sqrt(replicate_variance(ratio.influence_curve, brr_data.replicates))
        assert _relative(float(linear), ratio.std_error) > MUTATION_FLOOR


def test_m2_derived_estimates_take_no_estimand_floor(brr_data: LongitudinalData) -> None:
    """A contrast and a ratio of replicate estimates read their curve, not a plug-in floor."""
    result = _fit(_glm_ltmle(), brr_data)
    contrast = next(name for name in result if name.startswith("ate"))
    ratio = result.ratio("ey_regimen[always]", "ey_regimen[never]")
    for item in (result[contrast], ratio):
        # Sixteen PSUs of unequal weight mass, below the longitudinal floor of 20: the curve's
        # status, not a plug-in floor.
        assert item.inference == CONCENTRATED_PSU_STATUS
        assert item.supplies_inference
        assert item.floor_family is None and item.estimand_floor is None


def test_m1_the_preview_and_the_memory_guard_count_the_refits(
    brr_data: LongitudinalData, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The planned fits equal the learner calls of a refit fit; the guard counts each refit."""
    from dataclasses import replace

    from cleverly.longitudinal import _memory_guard

    calls = [0]
    for cls in (GLM, LogisticRegression):
        original = cls.fit

        def spy(self: Any, *args: Any, _original: Any = original, **kwargs: Any) -> Any:
            calls[0] += 1
            return _original(self, *args, **kwargs)

        monkeypatch.setattr(cls, "fit", spy)
    planned = {}
    for route in ("linearized", "refit"):
        calls[0] = 0
        estimator = _glm_ltmle(replicate_variance=route)
        planned[route] = estimator._planned_fits(brr_data).total_fits
        _fit(estimator, brr_data)
        assert planned[route] == calls[0], route
    # The mutation: without the refit term the preview is the linearized fit's count.
    assert planned["refit"] == planned["linearized"] * (1 + 8 * 2)
    settings = {
        "plans": 2,
        "horizons": (2,),
        "folds": 1,
        "repeats": 1,
        "paths": None,
        "multinode": False,
        "later": True,
    }
    refit = _glm_ltmle(replicate_variance="refit", n_jobs=2)
    counts = _memory_guard.fit_counts(refit, brr_data, **settings)
    assert counts.refits == 16
    assert _memory_guard.fit_counts(_glm_ltmle(n_jobs=2), brr_data, **settings).refits == 0
    # The mutation: a guard that ignores the refits predicts no parallel term at one fold.
    unguarded = _memory_guard.predict(replace(counts, refits=0))
    assert _memory_guard.predict(counts).predicted > unguarded.predicted


@pytest.mark.parametrize(
    "kind",
    [
        "fit_replicate_ltmle_jk1",
        "fit_replicate_sdr_brr",
        "fit_replicate_ipsi_brr",
        "fit_replicate_survival_brr",
    ],
)
def test_m3_the_shipped_sweep_fits_raise_no_centring_warning(kind: str) -> None:
    """A false 'defect' warning would pass every suppressed fit; pin the shipped ones clean."""
    from cleverly.longitudinal.estimator import _longitudinal_centring_warning
    from tests.unit import _capability_sweep_support as sweep

    result = getattr(sweep, kind)()
    assert result.data.replicates is not None
    assert _longitudinal_centring_warning(result) is None


def test_m3_the_fixture_fits_raise_no_centring_warning(
    jk1_fits: tuple[Any, Any], brr_data: LongitudinalData
) -> None:
    from cleverly.longitudinal.estimator import _longitudinal_centring_warning

    assert _longitudinal_centring_warning(jk1_fits[0]) is None
    with warnings.catch_warnings():
        warnings.simplefilter("error", UserWarning)
        warnings.filterwarnings("ignore", category=DataWarning)
        warnings.filterwarnings("ignore", category=FutureWarning)
        warnings.filterwarnings("ignore", category=DeprecationWarning)
        result = _ltmle().fit(brr_data)
    assert _longitudinal_centring_warning(result) is None


def test_t25_the_refit_names_the_joint_learner() -> None:
    """``replicate_variance="refit"`` with a Deep LTMLE joint learner refuses by the refit's
    own text, which names the network and the linearized alternative, not the jackknife's.

    In sample, so the cross-fitting refusal does not fire first.
    """
    from cleverly.learners.torch import TDTransformer

    frame, design = _jk1_frame()
    data = LongitudinalData.from_frame(frame, replicates=design, **KW)
    with pytest.raises(CapabilityError) as raised:
        _fit(
            LTMLE(
                REGIMENS,
                n_folds=1,
                joint_learner=TDTransformer(),
                treatment_learner=GLM(),
                replicate_variance="refit",
            ),
            data,
        )
    text = str(raised.value)
    assert "Deep LTMLE joint learner" in text
    assert "replicate_variance='linearized'" in text
    assert "cluster_variance" not in text
