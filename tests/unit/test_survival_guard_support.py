"""The support key and the statuses of ``SurvivalDRTMLE`` follow the algorithm the fit ran.

``guard=()`` runs hazard ``LTMLE``, so the fit cites the study of that estimator and takes its
inference statuses.  The corrected guard keeps its own study.  With the treatment and every
censoring factor declared the correction subtracts nothing, and both guards read
``G51.declared``.  A fit that declares some censoring factors and estimates others matches no row.

The laws are the ``survival-dr-tmle`` study's.  Each selection has a mutation that restores the
class constant it replaced, and the check it breaks.
"""

from __future__ import annotations

import warnings
from collections.abc import Callable
from typing import Any

import numpy as np
import pandas as pd
import pytest
from scipy.stats import norm
from sklearn.linear_model import LogisticRegression

from cleverly.exceptions import CapabilityError
from cleverly.longitudinal import LTMLE, LongitudinalData, SurvivalDRTMLE, drift
from cleverly.longitudinal.estimator import _refit_bound, longitudinal_truncation_curve
from tests.studies import survival_dr_tmle as study
from tests.studies import survival_dr_tmle_law as law
from tests.survival_drift_law import expand, population_regression

A1, A0, DIFFERENCE = law.ESTIMANDS
CORRECTED = ("Q", "g")
NATIVE_ROW = "G32.survival_per_horizon"


def glm() -> LogisticRegression:
    return LogisticRegression(C=1e6, max_iter=2000)


def quiet(run: Callable[[], Any]) -> Any:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return run()


def settings(**changes: Any) -> dict[str, Any]:
    return study.settings("both") | changes


def native(data: LongitudinalData, **changes: Any) -> Any:
    chosen = settings(**changes)
    return quiet(
        lambda: LTMLE(law.ARMS, survival_model="hazard", simultaneous=False, **chosen).fit(data)
    )


def guarded(data: LongitudinalData, guard: tuple[str, ...] = (), **changes: Any) -> Any:
    chosen = settings(**changes)
    return quiet(lambda: SurvivalDRTMLE(law.ARMS, guard=guard, **chosen).fit(data))


# ------------------------------------------------------------------------------- the panels


def estimated(n: int, seed: int = 4) -> LongitudinalData:
    """Every factor estimated, on the observational law."""
    return study.container(law.sample(n, seed, trial=False))


def declared(n: int, seed: int = 4) -> LongitudinalData:
    """Every factor declared, on the trial law."""
    return study.container(law.sample(n, seed, trial=True), treatment=True, censoring=True)


def treatment_declared(n: int = 1000, seed: int = 4) -> LongitudinalData:
    return study.container(law.sample(n, seed, trial=True), treatment=True)


def _quiet_first_visit(frame: pd.DataFrame) -> pd.DataFrame:
    """The rows without an event at visit 1, so its node regression reads a constant zero."""
    return frame[~((frame["time"] == 1.0) & (frame["event"] == 1))].reset_index(drop=True)


def constant_node(*, known: bool = False) -> LongitudinalData:
    frame = _quiet_first_visit(law.sample(1000, 4, trial=known))
    return study.container(frame, treatment=known, censoring=known)


def clustered() -> LongitudinalData:
    frame = law.sample(1200, 4, trial=False)
    frame["id"] = np.repeat(np.arange(60), 20)
    return LongitudinalData.from_time_to_event(
        frame,
        time="time",
        event="event",
        treatment="A",
        baseline=["W1", "W2"],
        id="id",
        grid=list(law.GRID),
    )


def wide(*, first_visit_censored: bool, n: int = 1000) -> LongitudinalData:
    """A wide panel that declares the treatment and the retention at visits 2 to 5.

    With ``first_visit_censored`` one unit in ten also leaves at visit 1, whose retention stays
    undeclared, so the fit estimates that factor.
    """
    frame = law.sample(n, 4, trial=True)
    time, event = frame["time"].to_numpy(), frame["event"].to_numpy()
    # Leaving after grid time t is being censored at node t + 1.
    leaves = np.where((event == 0) & (time < law.K), time + 1, np.inf)
    if first_visit_censored:
        leaves = np.where(np.random.default_rng(1).random(n) < 0.1, 1.0, leaves)
    fires = np.where((event == 1) & (time < leaves), time, np.inf)
    columns: dict[str, Any] = {name: frame[name] for name in ("A", "W1", "W2", "p1", "p0")}
    for t in range(1, law.K + 1):
        columns[f"C{t}"] = np.where(fires < t, np.nan, (t < leaves).astype(float))
        columns[f"Y{t}"] = np.where(t < leaves, (fires <= t).astype(float), np.nan)
        if t > 1:
            columns[f"q{t}"] = frame[f"r{t - 1}"]
    visits = range(1, law.K + 1)
    return LongitudinalData.from_frame(
        pd.DataFrame(columns),
        outcome=[f"Y{t}" for t in visits],
        treatment="A",
        baseline=["W1", "W2"],
        censoring=[f"C{t}" for t in visits],
        treatment_probabilities={"A": {1: "p1", 0: "p0"}},
        censoring_probabilities={f"C{t}": f"q{t}" for t in visits if t > 1},
    )


# ------------------------------------------------------------------------------ the readings


def reading(estimate: Any) -> dict[str, Any]:
    """What a reader sees of one estimate: its status, interval, variance and support."""
    interval: Any = None
    if estimate.inference == "influence_curve":
        interval = estimate.ci
    return {
        "psi": estimate.psi,
        "status": estimate.inference,
        "interval": interval,
        "plugin": estimate.plugin_std_error,
        "variance_source": estimate.variance_source,
        "support": estimate.support,
    }


def assert_native(empty: Any, reference: Any) -> None:
    """The empty-guard fit is hazard ``LTMLE`` in its key, statuses, labels and numbers."""
    assert empty.drift is None
    assert empty.config.support_key == reference.config.support_key
    assert empty.inference_status == reference.inference_status
    assert list(empty.estimates) == list(reference.estimates)
    for name, expected in reference.estimates.items():
        got, want = reading(empty[name]), reading(expected)
        for number in ("psi", "plugin"):
            assert got.pop(number) == pytest.approx(want.pop(number), rel=1e-12), name
        low_high = want.pop("interval")
        assert got.pop("interval") == (low_high and pytest.approx(low_high, rel=1e-12)), name
        assert got == want, name
        np.testing.assert_allclose(
            empty[name].influence_curve, expected.influence_curve, rtol=1e-10, atol=1e-12
        )


def labels(result: Any) -> dict[str, tuple[str, str | None]]:
    return {name: (e.support.label, e.support.row) for name, e in result.estimates.items()}


def statuses(result: Any) -> set[str]:
    return {estimate.inference for estimate in result.estimates.values()}


CASES: dict[str, tuple[Callable[[], LongitudinalData], dict[str, Any]]] = {
    "crossfit_1k": (lambda: estimated(1000), {}),
    "crossfit_4k": (lambda: estimated(4000), {}),
    "in_sample": (lambda: estimated(1000), {"n_folds": 1}),
    "clustered": (clustered, {"n_folds": 1}),
    "treatment_declared": (treatment_declared, {}),
    "clipped": (lambda: estimated(1000), {"g_bounds": (0.45, 1.0)}),
    "constant_node": (constant_node, {}),
    "censored_first_visit": (lambda: wide(first_visit_censored=True), {"horizons": [5]}),
}


@pytest.fixture(scope="module")
def triple() -> Callable[[str], tuple[Any, Any, Any]]:
    """The native, empty-guard and corrected fits of one case, fitted once."""
    fits: dict[str, tuple[Any, Any, Any]] = {}

    def get(case: str) -> tuple[Any, Any, Any]:
        if case not in fits:
            build, changes = CASES[case]
            data = build()
            fits[case] = (
                native(data, **changes),
                guarded(data, **changes),
                guarded(data, CORRECTED, **changes),
            )
        return fits[case]

    return get


# ------------------------------------------------------------------- T1 and T2: native parity


@pytest.mark.parametrize("case", list(CASES))
def test_an_empty_guard_reads_the_evidence_and_statuses_of_hazard_ltmle(
    triple: Any, case: str
) -> None:
    reference, empty, _ = triple(case)
    assert_native(empty, reference)


def visit_five_limits(result: Any) -> str:
    """Both arms and the contrast must carry the same study qualifications."""
    (limits,) = {" ".join(result[name].support.limits) for name in law.ESTIMANDS}
    assert "visit five only" in limits
    assert "n = 1,000, 4,000 and 16,000" in limits
    assert "symmetric Wald" in limits
    assert "MOVER and skew-t had no separate primary runs" in limits
    assert "choose and validate your nuisance learners" in limits
    return limits


@pytest.mark.parametrize("case", ["crossfit_1k", "crossfit_4k"])
def test_the_two_guards_cite_different_studies(triple: Any, case: str) -> None:
    """The labels literally, so a change to the native ones cannot pass unseen."""
    reference, empty, corrected = triple(case)
    assert labels(empty) == {
        A1: ("experimental", NATIVE_ROW),
        A0: ("experimental", NATIVE_ROW),
        DIFFERENCE: ("supported", NATIVE_ROW),
    }
    assert empty[DIFFERENCE].support.evidence == ("point-survival-curve-crossfit",)
    assert labels(corrected) == dict.fromkeys(law.ESTIMANDS, ("supported", "G51.estimated"))
    limits = visit_five_limits(corrected)
    assert "kept fits that warned at max_iter" in limits
    assert "first-order error" in limits
    assert "No verified bound" in limits
    assert "guard=() uses ordinary hazard LTMLE evidence" in limits
    assert corrected.drift
    # Two algorithms: the correction moves the estimates.
    assert max(abs(corrected[n].psi - reference[n].psi) for n in law.ESTIMANDS) > 1e-4


def test_an_in_sample_empty_guard_reads_the_in_sample_row(triple: Any) -> None:
    _, empty, corrected = triple("in_sample")
    assert labels(empty) == dict.fromkeys(law.ESTIMANDS, ("supported", "G30.survival"))
    assert {label for label, _ in labels(corrected).values()} == {"experimental"}


def test_a_clipping_bound_withholds_the_interval_of_an_empty_guard(triple: Any) -> None:
    _, empty, corrected = triple("clipped")
    assert statuses(empty) == {"truncated_cumulative_plugin"}
    assert statuses(corrected) == {"influence_curve"}


def test_a_constant_node_keeps_the_supplemented_interval_of_an_empty_guard(triple: Any) -> None:
    _, empty, corrected = triple("constant_node")
    assert statuses(empty) == {"influence_curve"}
    assert {e.variance_source for e in empty.estimates.values()} == {"boundary_node"}
    assert statuses(corrected) == {"constant_node_plugin"}


def test_restricted_means_of_an_empty_guard_equal_the_native_ones() -> None:
    data = estimated(1000)
    horizons = {"horizons": list(law.GRID)}
    reference, empty = native(data, **horizons), guarded(data, **horizons)
    assert_native(empty, reference)
    for arm in law.ARMS:
        got, want = reading(empty.rmst(arm, 5)), reading(reference.rmst(arm, 5))
        assert got == want
        assert np.isfinite(got["psi"])


# ------------------------------------------------------------------- T3: every factor declared


@pytest.mark.parametrize("n", [1000, 4000])
def test_both_guards_read_the_declared_row_when_every_factor_is_declared(n: int) -> None:
    data = declared(n)
    chosen = study.settings("known")
    reference = native(data, **chosen)
    empty, corrected = guarded(data, **chosen), guarded(data, CORRECTED, **chosen)
    expected = dict.fromkeys(law.ESTIMANDS, ("supported", "G51.declared"))
    assert labels(empty) == labels(corrected) == expected
    limits = visit_five_limits(corrected)
    assert visit_five_limits(empty) == limits
    assert "persistent drift" in limits
    assert "Stopping rules differ" in limits
    assert "paired reference without a separate coverage gate" in limits
    assert empty.config.support_key == corrected.config.support_key
    assert {label for label, _ in labels(reference).values()} == {"experimental"}
    for name in law.ESTIMANDS:
        assert empty[name].psi == pytest.approx(reference[name].psi, rel=1e-12)
        assert empty[name].psi == pytest.approx(corrected[name].psi, abs=1e-5)
        assert empty[name].std_error == pytest.approx(corrected[name].std_error, abs=1e-5)


@pytest.fixture(scope="module")
def declared_constant() -> tuple[Any, Any, Any]:
    data = constant_node(known=True)
    return native(data), guarded(data), guarded(data, CORRECTED)


def assert_declared_constant_node(empty: Any, reference: Any) -> None:
    for name in law.ESTIMANDS:
        got, want = reading(empty[name]), reading(reference[name])
        got.pop("support"), want.pop("support")
        assert got == want
        assert got["status"] == "influence_curve"
        assert got["variance_source"] == "boundary_node"


def test_a_declared_empty_guard_keeps_native_statuses_at_a_constant_node(
    declared_constant: tuple[Any, Any, Any],
) -> None:
    reference, empty, corrected = declared_constant
    assert_declared_constant_node(empty, reference)
    assert labels(empty) == dict.fromkeys(law.ESTIMANDS, ("supported", "G51.declared"))
    assert statuses(corrected) == {"constant_node_plugin"}


# ------------------------------------------------------------------ T4: some factors declared

PARTLY = "which treatment and censoring mechanisms are declared known"


def assert_partly_declared_is_unmeasured(corrected: Any) -> None:
    assert "estimated_censoring@1" in corrected.config.support_key.qualifiers
    assert labels(corrected) == dict.fromkeys(corrected.estimates, ("experimental", None))


def test_a_partly_declared_correction_matches_no_row(triple: Any) -> None:
    """Visit 1's estimated factor is corrected, which the declared study never did."""
    _, _, corrected = triple("censored_first_visit")
    assert_partly_declared_is_unmeasured(corrected)
    records = corrected.drift.values()
    assert all(record.censoring_terms == (1,) for record in records)
    assert all("D_R" in record.curve_terms for record in records)
    assert PARTLY in " ".join(str(corrected.summary(detail="full")).split())


def test_a_declared_correction_without_first_visit_censoring_reads_its_row() -> None:
    corrected = guarded(wide(first_visit_censored=False), CORRECTED, horizons=[5])
    assert not any("estimated" in q for q in corrected.config.support_key.qualifiers)
    assert set(labels(corrected).values()) == {("supported", "G51.declared")}


# ------------------------------------------------------------------------- T5: the same nodes


@pytest.mark.parametrize(
    ("build", "visits"),
    [
        (lambda: estimated(1000), (2, 3, 4, 5)),
        (lambda: declared(1000), ()),
        (treatment_declared, (2, 3, 4, 5)),
        (lambda: wide(first_visit_censored=True), (1,)),
        (lambda: wide(first_visit_censored=False), ()),
    ],
    ids=["estimated", "declared", "treatment_declared", "partly_declared", "wide_declared"],
)
def test_the_key_and_the_drift_records_agree_on_the_estimated_visits(
    build: Callable[[], LongitudinalData], visits: tuple[int, ...]
) -> None:
    corrected = guarded(build(), CORRECTED, horizons=[5.0], n_folds=2)
    assert corrected.estimator._estimated_censoring(corrected.data) == visits
    for record in corrected.drift.values():
        held = {
            int(name.rsplit(" ", 1)[1])
            for name in record.held_factors
            if name.startswith("censoring node ")
        }
        assert tuple(t for t in range(1, law.K + 1) if t not in held) == visits


# ------------------------------------------------------------------------------ T6: refusals


@pytest.mark.parametrize("guard", [("Q",), ("g",), ("g", "Q")])
def test_a_partial_guard_is_refused(guard: tuple[str, ...]) -> None:
    with pytest.raises(CapabilityError) as raised:
        SurvivalDRTMLE(law.ARMS, guard=guard)
    assert raised.value.refusal == drift.GUARD_REFUSAL


REFITTED = [{"cluster_variance": "jackknife"}, {"replicate_variance": "refit"}]


@pytest.mark.parametrize("variance", REFITTED, ids=["jackknife", "refit"])
def test_a_refitted_variance_is_refused_in_words_true_of_the_guard(
    variance: dict[str, str],
) -> None:
    with pytest.raises(CapabilityError) as raised:
        SurvivalDRTMLE(law.ARMS, guard=(), **variance)
    assert raised.value.refusal == drift.EMPTY_GUARD_VARIANCE_REFUSAL
    with pytest.raises(CapabilityError, match="the drtmle construction") as raised:
        SurvivalDRTMLE(law.ARMS, **variance)
    assert raised.value.refusal != drift.EMPTY_GUARD_VARIANCE_REFUSAL
    # The alternative the refusal names constructs.
    LTMLE(law.ARMS, survival_model="hazard", n_folds=1, **variance)


def test_an_empty_guard_keeps_the_shared_configuration_errors() -> None:
    both = {"cluster_variance": "jackknife", "replicate_variance": "refit"}
    with pytest.raises(CapabilityError) as raised:
        SurvivalDRTMLE(law.ARMS, guard=(), **both)
    with pytest.raises(CapabilityError) as shared:
        LTMLE(law.ARMS, survival_model="hazard", n_folds=1, **both)
    assert raised.value.refusal == shared.value.refusal
    for invalid in ({"replicate_variance": "bogus"}, {"alpha": 2.0}):
        with pytest.raises(ValueError, match=next(iter(invalid))) as error:
            SurvivalDRTMLE(law.ARMS, guard=(), cluster_variance="jackknife", **invalid)
        assert not isinstance(error.value, CapabilityError)


# -------------------------------------------------------------------------------- T7: replay


def test_a_truncation_replay_of_an_empty_guard_equals_the_native_one(triple: Any) -> None:
    reference, empty, corrected = triple("crossfit_1k")
    bounds = [study.G_BOUNDS, (0.45, 1.0)]
    pd.testing.assert_frame_equal(
        longitudinal_truncation_curve(empty, bounds),
        longitudinal_truncation_curve(reference, bounds),
    )
    seen = []
    for pair in bounds:
        got = _refit_bound(empty, empty.repeats[0], pair).estimates
        want = _refit_bound(reference, reference.repeats[0], pair).estimates
        for name in law.ESTIMANDS:
            assert got[name].inference == want[name].inference
            assert got[name].psi == pytest.approx(want[name].psi, rel=1e-12)
        seen.append({estimate.inference for estimate in got.values()})
    # The fitted bound clips nothing, and the other one withholds every interval.
    assert seen == [{"influence_curve"}, {"truncated_cumulative_plugin"}]
    with pytest.raises(CapabilityError, match="no truncation curve"):
        longitudinal_truncation_curve(corrected, bounds)


# --------------------------------------------------------------- T8: notes and method axes


def test_the_notes_about_the_correction_need_a_correction(triple: Any) -> None:
    from cleverly.validation import inverse_weight_calibration
    from cleverly.validation._learner_longitudinal import drift_lines
    from cleverly.validation._weight_longitudinal import IW_SURVIVAL_DRTMLE

    _, empty, corrected = triple("crossfit_1k")
    for result, present in ((empty, False), (corrected, True)):
        lines = " ".join(drift_lines(result, [False]))
        assert ("regressions of the drift correction" in lines) is present
        text = str(inverse_weight_calibration(result, random_state=0).summary())
        assert (" ".join(IW_SURVIVAL_DRTMLE.split()) in " ".join(text.split())) is present


def test_a_correction_with_declared_mechanisms_moves_no_mechanism() -> None:
    """The calibration note says the correction fluctuates the mechanism, which is false here."""
    from cleverly.validation import inverse_weight_calibration
    from cleverly.validation._weight_longitudinal import IW_SURVIVAL_DRTMLE

    corrected = guarded(declared(1000), CORRECTED)
    assert corrected.drift
    assert all(not {"D_R", "D_A"} & set(r.curve_terms) for r in corrected.drift.values())
    text = str(inverse_weight_calibration(corrected, random_state=0).summary())
    assert " ".join(IW_SURVIVAL_DRTMLE.split()) not in " ".join(text.split())


def test_the_method_axes_name_the_algorithm_only_where_the_form_is_read(triple: Any) -> None:
    """The path axis tells the forms of ``LTMLE`` apart; the shared axis does not (X320).

    An empty guard is the hazard ``LTMLE`` fit, so both axes name it that way (X322).
    """
    from cleverly.validation._interpretation import fit_configuration, path_method

    reference, empty, corrected = triple("crossfit_1k")
    assert path_method(empty) == path_method(reference) == "LTMLE"
    assert path_method(corrected) == "SurvivalDRTMLE"
    assert fit_configuration(empty, DIFFERENCE).method == "LTMLE"
    assert fit_configuration(corrected, DIFFERENCE).method == "SurvivalDRTMLE"


def test_a_placebo_verdict_measured_on_another_form_is_not_read() -> None:
    """The placebo cell ran iterated-mean fits, and an empty guard fits hazards."""
    from cleverly.validation import refute

    frame = law.sample(2000, 4, trial=False)
    frame["event"] = np.where(frame["time"] <= 2.0, frame["event"], 0)
    frame["time"] = frame["time"].clip(upper=2.0)
    data = LongitudinalData.from_time_to_event(
        frame, time="time", event="event", treatment="A", baseline=["W1", "W2"], grid=[1.0, 2.0]
    )
    fitted = guarded(data, horizons=[2.0], n_folds=5)
    report = quiet(
        lambda: refute(
            fitted,
            estimand="ate_regimen[a1 vs a0 @ t=2]",
            tests=("placebo",),
            n_replicates=20,
            random_state=0,
        )
    )
    assert [test.passed for test in report.tests] == [None]


# --------------------------------------------------------------------------- T9: study route


def test_the_study_route_labels_an_empty_guard_as_the_fit() -> None:
    from cleverly import CausalStudy, RegimeContrast, TimeToEvent
    from cleverly.methods import DRTMLEMethod

    frame = law.sample(1000, 4, trial=False)
    design = TimeToEvent(time="time", event="event", treatment="A", baseline=["W1", "W2"])
    effect = CausalStudy(frame, design=design).identify(
        RegimeContrast(regimens=law.ARMS, reference="a0", horizons=(5.0,))
    )
    result = quiet(
        lambda: effect.estimate(
            method=DRTMLEMethod(guard=()),
            outcome_learner=glm(),
            treatment_learner=glm(),
            censoring_learner=glm(),
            random_state=0,
        )
    )
    assert type(result.estimator) is SurvivalDRTMLE
    assert result.config.support_key.engine == ("tmle",)
    assert labels(result) == {DIFFERENCE: ("supported", NATIVE_ROW)}


# ----------------------------------------------------------------------- mutation controls


def _must_fail(check: Callable[[], None]) -> None:
    with pytest.raises(AssertionError):
        check()


def test_the_class_engine_would_cite_the_corrected_study(
    triple: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    reference, _, _ = triple("crossfit_1k")
    monkeypatch.setattr(SurvivalDRTMLE, "_key_engine", lambda self, data: self._support_engine)
    mutant = guarded(estimated(1000))
    assert set(labels(mutant).values()) == {("supported", "G51.estimated")}
    _must_fail(lambda: assert_native(mutant, reference))


def test_the_native_engine_would_drop_the_declared_row(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(SurvivalDRTMLE, "_key_engine", lambda self, data: ("tmle",))
    mutant = guarded(declared(1000), **study.settings("known"))
    assert ("supported", "G51.declared") not in labels(mutant).values()


def test_an_unread_truncation_status_would_report_an_interval(
    triple: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    reference, _, _ = triple("clipped")
    monkeypatch.setattr(SurvivalDRTMLE, "_truncation_mode", lambda self: "off")
    mutant = guarded(estimated(1000), g_bounds=(0.45, 1.0))
    assert statuses(mutant) == {"influence_curve"}
    _must_fail(lambda: assert_native(mutant, reference))


def test_the_drift_reach_would_withhold_the_supplemented_interval(
    triple: Any, declared_constant: tuple[Any, Any, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    reference, _, _ = triple("constant_node")
    monkeypatch.setattr(SurvivalDRTMLE, "_boundary_reach", lambda self, *args, **flags: "drift")
    mutant = guarded(constant_node())
    assert statuses(mutant) == {"constant_node_plugin"}
    _must_fail(lambda: assert_native(mutant, reference))
    known = guarded(constant_node(known=True))
    _must_fail(lambda: assert_declared_constant_node(known, declared_constant[0]))


def test_a_key_without_the_estimated_visits_would_read_the_declared_row(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(SurvivalDRTMLE, "_key_qualifiers", lambda self, data: ())
    mutant = guarded(wide(first_visit_censored=True), CORRECTED, horizons=[5])
    assert set(labels(mutant).values()) == {("supported", "G51.declared")}
    _must_fail(lambda: assert_partly_declared_is_unmeasured(mutant))


@pytest.mark.parametrize("center", [4.0, 0.0], ids=["binding", "inactive"])
@pytest.mark.parametrize("arm", [0, 1])
def test_known_mechanism_bounding_remainder(center: float, arm: int) -> None:
    """Perturb the last hazard only inside a box on randomized L-S, through visit four."""
    # Integrate conditional on the box. Outside, every hazard error is zero.
    lo, hi = center - 0.05, center + 0.05
    mass = (norm.sf(lo) - norm.sf(hi)) ** 2
    assert mass > 0
    nodes, weights = np.polynomial.legendre.leggauss(6)
    axis = center + 0.05 * nodes
    density = weights * 0.05 * norm.pdf(axis)
    prob = np.outer(density, density).ravel() / mass
    assert prob.sum() == pytest.approx(1, abs=1e-12)
    w1, w2 = (v.ravel() for v in np.meshgrid(axis, axis))
    leave = law.censoring(w1, w2)
    g = law.treatment(w1, w2, trial=True)
    assert study.G_BOUNDS == (0.01, 1.0)
    # Retention decreases in both coordinates. Check the extremal corner of each box.
    if center:
        assert 0.5 / (1 + np.exp(lo - 2.5)) ** 3 < 0.01
    else:
        assert 0.5 / (1 + np.exp(hi - 2.5)) ** 3 > 0.01

    def censor(m: int, points: np.ndarray, a: int) -> np.ndarray:
        return np.zeros(points.size) if m == 0 else leave[points]

    def hazard(t: int, points: np.ndarray, a: int) -> np.ndarray:
        return law.hazard(t, a, w1[points], w2[points])

    histories = expand(prob, lambda p: g[p], censor, hazard, 4)
    assert histories.weights.sum() == pytest.approx(1, abs=1e-12)
    p = histories.point
    h = np.column_stack([law.hazard(t, arm, w1, w2) for t in range(1, 5)])
    candidate = h.copy()
    candidate[:, 3] += (1 - h[:, 3]) / 2
    view = drift.PaperView(
        arm=(histories.treatment == arm).astype(float),
        g_a=g[p],
        g_r=np.column_stack([censor(m, p, arm) for m in range(4)]),
        h=candidate[p],
        at_risk=histories.at_risk,
        events=histories.events,
        eligible=histories.eligible,
        censored=histories.censored,
        held_treatment=True,
        held_censoring=np.ones(4, dtype=bool),
        held_hazard=np.zeros(4, dtype=bool),
    )
    state = drift._State(view.g_a, view.g_r, view.h)
    truth = prob @ (1 - np.prod(1 - h, axis=1))

    raw = 0.5 / (1 + np.exp(-2.5 + 0.4 * w1 + 0.6 * w2)) ** 3

    def remainder(bounds: tuple[float, float]) -> float:
        reductions = drift._Reductions(
            view, state, 4, bounds, population_regression(histories.weights)
        )
        coefficients = drift.fit_coefficients(reductions, 4, bounds[0])
        cov = drift.clever_covariates(state, coefficients, 4, bounds)
        # At the horizon the survival ratio is one in the hazard fluctuation.
        np.testing.assert_allclose(cov.z[:, 3], 1 / np.maximum(raw[p], bounds[0]), rtol=1e-12)
        curve = drift.corrected_curve(view, state, cov, 4, bounds)
        for score in (curve.d_a, curve.d_r, curve.d_l):
            np.testing.assert_array_equal(score, 0)
        # The unweighted centering in the curve cancels the reported plug-in.
        return float(histories.weights @ (curve.risk + curve.curve) - truth)

    # Independently telescope the two survival products. Only t = k survives.
    error = np.prod(1 - h[:, :3], axis=1) * (1 - h[:, 3]) / 2
    assert np.all(error > 0)
    expected = prob @ (error * (1 - raw / np.maximum(raw, 0.01)))
    observed = remainder(study.G_BOUNDS)
    # Removing the floor cancels the discrepancy even on the active box.
    unbounded = remainder((0.0, 1.0))
    assert abs(unbounded) < 1e-14
    if center:
        assert expected > 0
        assert observed == pytest.approx(expected, rel=1e-8, abs=0)
        assert mass * observed == pytest.approx(mass * expected, rel=1e-8, abs=0)
        assert abs(observed - unbounded) > expected / 2
    else:
        assert expected == 0
        assert abs(observed) < 1e-14
