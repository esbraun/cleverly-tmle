r"""The incremental mediation engine on the finite law (plan X5 2.3, IPSI).

The frame of :mod:`tests.discrete_law_mediation` realises its law exactly and
:class:`~tests.unit._mediation_support.CellMean` returns each conditional mean, so an in-sample
fit with these learners runs the targeting loop at the true nuisances, or at the declared wrong
ones of :data:`~tests.unit._mediation_support.SHIFTS`.  At the truth every block is the
enumerated :math:`\theta_{1,0}`, :math:`\theta_{1,\delta}` or :math:`\theta_{2,\delta}` of
Hejazi et al. (2023), and its influence curve is the Gateaux derivative.  Off the truth the
targeted curve is centred; one wrong nuisance other than ``g`` leaves the estimate exact, and a
wrong ``g`` does not (Lemma 3.7 of the paper needs ``g``).

The loop's rules: a ``max_iter`` left at the ``Targeting`` default resolves to 2,000 passes,
which a draw needing more than 20 witnesses, and an explicit cap refuses an unconverged loop;
an inner code such as ``singular_hessian`` is counted and never ends the fit, which the
recording step shows on the committed replicate-37 tilt; and the rank-revealed basis drops the
exactly zero ``g`` columns of an intercept-only pseudo-regression, which the full basis cannot
solve without ``singular_hessian``.  M15: the reported sign is intervention minus natural.
"""

from __future__ import annotations

import functools
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from sklearn.dummy import DummyRegressor

from cleverly.data.mediation_data import MediationData
from cleverly.estimators import _mediation_targeting, mediation
from cleverly.estimators._mediation_targeting import (
    _g_columns,
    _shrunk_logit,
    record_codes,
    solve_tilt,
)
from cleverly.estimators.mediation import MEDIATION_MEASURED_FOLDS, MediationResult, MediationTMLE
from cleverly.exceptions import DataError
from cleverly.fluctuation import iterative
from cleverly.interventions import Incremental
from cleverly.utils.bounds import OutcomeFloor
from tests import discrete_law_mediation as law_module
from tests.unit._mediation_support import oracle_learners

pytestmark = pytest.mark.xdist_group("mediation_incremental")

FIXTURE = Path(__file__).parent / "mediation_fixtures" / "s0_p1_rep37_gtilt.npz"
INTERVENTIONS = tuple(Incremental(delta) for delta in law_module.DELTAS)


_LAWS: dict[str, Callable[[], law_module.MediationLaw]] = {
    "with_z": law_module.draw,
    "no_z": law_module.no_z,
    "iie_null": law_module.iie_null,
}


@functools.cache
def _law(name: str) -> law_module.MediationLaw:
    return _LAWS[name]()


@functools.cache
def _data(name: str) -> MediationData:
    law = _law(name)
    return MediationData.from_design(
        law.frame(),
        outcome="Y",
        treatment="A",
        covariates=["W"],
        mediators=["M1", "M2"],
        confounder="Z" if law.has_z else None,
    )


def _fit(name: str, wrong: str = "", **kwargs: Any) -> MediationResult:
    learners = {**oracle_learners(wrong), **kwargs.pop("learners", {})}
    return MediationTMLE(
        functional="incremental",
        interventions=INTERVENTIONS,
        cross_fit=False,
        g_bounds=1e-6,
        tol=kwargs.pop("tol", 1e-13),
        **learners,
        **kwargs,
    ).fit(_data(name))


@functools.cache
def _cached(name: str, wrong: str = "") -> MediationResult:
    return _fit(name, wrong)


def _passes(result: MediationResult) -> int:
    assert isinstance(result.targeting, _mediation_targeting.IncrementalTargeting)
    return result.targeting.passes


def _blocks(result: MediationResult) -> np.ndarray:
    return np.array([result[name].psi for name in list(result.estimates)[:5]])


@pytest.mark.parametrize("name", ["with_z", "no_z", "iie_null"])
def test_every_block_is_the_enumerated_truth(name: str) -> None:
    result = _cached(name)
    np.testing.assert_allclose(_blocks(result), law_module.ipsi_truth(_law(name)), atol=1e-12)
    assert max(result.scores.values()) < 1e-13
    assert result.inner_codes == {}


def test_the_keys_name_the_blocks_and_effects() -> None:
    assert list(_cached("with_z").estimates) == [
        "ey_med_ipsi[natural]",
        "ey_med_ipsi[odds x0.5]",
        "ey_med_ipsi[odds x0.5|natural mediator]",
        "ey_med_ipsi[odds x2]",
        "ey_med_ipsi[odds x2|natural mediator]",
        "de_ipsi[odds x0.5]",
        "ie_ipsi[odds x0.5]",
        "te_ipsi[odds x0.5]",
        "de_ipsi[odds x2]",
        "ie_ipsi[odds x2]",
        "te_ipsi[odds x2]",
    ]


@pytest.mark.parametrize("label", ["odds x0.5", "odds x2"])
def test_the_effects_add_up_exactly(label: str) -> None:
    result = _cached("with_z", "b")
    direct, indirect, total = (result[f"{stem}_ipsi[{label}]"] for stem in ("de", "ie", "te"))
    assert direct.psi + indirect.psi == pytest.approx(total.psi, abs=1e-15)


@pytest.mark.parametrize("name", ["with_z", "no_z"])
def test_influence_curve_is_the_gateaux_derivative(name: str) -> None:
    law = _law(name)
    result = _cached(name)
    cells = np.repeat(np.arange(len(law.support)), [law.counts[cell] for cell in law.support])
    for estimate, block in zip(list(result.estimates)[:5], law_module.ipsi_blocks(), strict=True):
        expected = law_module.ipsi_gateaux(law, block).ravel()[cells]
        np.testing.assert_allclose(result[estimate].influence_curve, expected, atol=1e-10)


@pytest.mark.parametrize("wrong", ["b", "qb", "gb", "p"])
def test_the_targeted_influence_curve_is_centred_off_the_truth(wrong: str) -> None:
    result = _cached("with_z", wrong)
    # The tilts moved: a wrong b moves u~ after the first pass, so the loop runs again.
    assert _passes(result) >= (1 if wrong == "p" else 2)
    for name, estimate in result.estimates.items():
        assert abs(float(np.mean(estimate.influence_curve))) < 1e-11, name


@pytest.mark.parametrize("wrong", ["q", "h", "r", "b", "p", "qh", "qr", "hr", "bp"])
def test_covered_nuisance_errors_leave_the_estimate_exact(wrong: str) -> None:
    np.testing.assert_allclose(
        _blocks(_cached("with_z", wrong)), law_module.ipsi_truth(_law("with_z")), atol=1e-11
    )


@pytest.mark.parametrize("wrong", ["g", "qb", "hb", "rb"])
def test_uncovered_errors_miss_the_truth(wrong: str) -> None:
    gap = _blocks(_cached("with_z", wrong)) - law_module.ipsi_truth(_law("with_z"))
    assert np.max(np.abs(gap)) > 1e-6


def test_m15_the_direct_effect_is_intervention_minus_natural(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # On the law, de_ipsi = theta_{2,2} - theta_{1,0} is positive; Hejazi et al.'s psi_D is
    # its negative.
    truth = law_module.ipsi_truth(_law("with_z"))
    expected = truth[4] - truth[0]
    assert expected > 5e-3
    assert _cached("with_z")["de_ipsi[odds x2]"].psi == pytest.approx(expected, abs=1e-12)
    monkeypatch.setattr(
        mediation,
        "_INCREMENTAL_EFFECTS",
        {
            "de_ipsi": ("natural", "natural mediator"),
            "ie_ipsi": ("natural mediator", "shifted"),
            "te_ipsi": ("natural", "shifted"),
        },
    )
    assert _fit("with_z")["de_ipsi[odds x2]"].psi < 0.0


class TestThePassCap:
    def test_the_default_resolves_to_two_thousand_passes(self) -> None:
        # The wrong g on the law without Z needs more than 20 passes: Targeting()'s default
        # cap of 20, read as unset, would refuse it.
        result = _fit("no_z", "g", tol=1e-10)
        assert _passes(result) > 20
        assert MediationTMLE(max_iter=20).resolved_max_iter == 2000
        assert MediationTMLE(max_iter=7).resolved_max_iter == 7

    def test_an_explicit_cap_refuses_an_unconverged_loop(self) -> None:
        with pytest.raises(DataError, match=r"unsolved after 5 passes.*Targeting\(max_iter"):
            _fit("no_z", "g", tol=1e-10, max_iter=5)


def test_a_non_binary_treatment_and_a_missing_intervention_refuse() -> None:
    three = law_module.three_arm()
    data = MediationData.from_design(
        three.frame(),
        outcome="Y",
        treatment="A",
        covariates=["W"],
        mediators=["M1", "M2"],
        confounder="Z",
    )
    with pytest.raises(DataError, match="binary treatment"):
        MediationTMLE(functional="incremental", interventions=INTERVENTIONS).fit(data)
    with pytest.raises(DataError, match="at least one Incremental"):
        MediationTMLE(functional="incremental").fit(_data("with_z"))
    with pytest.raises(DataError, match="difference scale"):
        MediationTMLE(functional="incremental", interventions=INTERVENTIONS, scale="ratio").fit(
            _data("with_z")
        )


class TestInnerCodes:
    @staticmethod
    def _rep37() -> _mediation_targeting.TiltSolve:
        with np.load(FIXTURE) as stored:
            arrays = {name: np.asarray(stored[name]) for name in stored.files}
        weights = arrays["weights"] * arrays["weights"].size
        return solve_tilt(arrays["offset"], arrays["columns"], arrays["y"], weights, tol=1e-12)

    def test_the_recording_step_counts_the_replicate_37_code(self) -> None:
        # The committed second-pass g tilt of S0 p1 replicate 37 is full rank and
        # ill-conditioned: the rank-revealed basis keeps all five directions and solves every
        # score, and the Newton solve reports singular_hessian on the way.
        solved = self._rep37()
        assert solved.kept == 5
        assert solved.relative < 1e-10
        assert solved.failure == "singular_hessian"
        codes: dict[str, dict[str, int]] = {}
        record_codes(codes, "g", solved)
        record_codes(codes, "g", solved)
        assert codes == {"g": {"singular_hessian": 2}}

    def test_a_coded_converged_solve_is_counted_and_never_ends_the_fit(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        coded = self._rep37()
        shipped = _mediation_targeting.solve_tilt

        def stamped(*args: Any, **kwargs: Any) -> _mediation_targeting.TiltSolve:
            solved = shipped(*args, **kwargs)
            return _mediation_targeting.TiltSolve(
                solved.coefficients,
                solved.converged,
                coded.failure,
                solved.kept,
                solved.score,
                solved.relative,
            )

        monkeypatch.setattr(_mediation_targeting, "solve_tilt", stamped)
        result = _fit("with_z", "b")
        passes = _passes(result)
        assert isinstance(result.targeting, _mediation_targeting.IncrementalTargeting)
        tilts = set(result.targeting.tilts)
        # The weighted submodel solves g, then a u tilt per theta_1 block and a q and b tilt
        # per block, each recording its code on every pass.
        assert tilts == {
            "g",
            "u[0]",
            "u[1]",
            "u[3]",
            *(f"{t}[{k}]" for t in "qb" for k in range(5)),
        }
        assert result.inner_codes == {tilt: {"singular_hessian": passes} for tilt in tilts}
        np.testing.assert_allclose(
            _blocks(result), law_module.ipsi_truth(_law("with_z")), atol=1e-11
        )


class TestInnerSteps:
    """The inner Newton step count that the engine pilot reads (X5 PR 2, design review M3)."""

    def test_the_newton_solve_counts_its_steps_and_its_cap(self) -> None:
        rng = np.random.default_rng(5)
        x = rng.normal(size=(400, 2))
        y = rng.binomial(1, 0.5, size=400).astype(float)
        offset, weights = np.zeros(400), np.ones(400)
        _, converged, detail = iterative._newton_logistic(x, y, offset, weights, tol=1e-12)
        assert converged and 1 <= detail.iterations < 50
        _, converged, capped = iterative._newton_logistic(
            x, y, offset, weights, max_iter=1, tol=1e-300
        )
        assert not converged
        assert capped.failure == "max_iter_reached" and capped.iterations == 1

    def test_the_replicate_37_solve_reports_its_steps(self) -> None:
        solved = TestInnerCodes._rep37()
        assert 1 <= solved.iterations <= _mediation_targeting.INNER_MAX_ITER

    def test_the_fit_keeps_each_tilts_largest_step_count(self) -> None:
        targeting = _targeting("with_z", "b", "weighted")
        assert set(targeting.inner) == set(targeting.tilts)
        for name, solved in targeting.tilts.items():
            assert solved.iterations <= targeting.inner[name] <= _mediation_targeting.INNER_MAX_ITER
        assert max(targeting.inner.values()) >= 1


def test_the_basis_drops_the_zero_g_columns_of_an_intercept_only_pseudo_regression() -> None:
    # With an intercept-only pseudo-regression u-bar(1, W) = u-bar(0, W), so the first pass's
    # g tilt has three exactly zero columns (q1 and delta q1 / D^2 per delta).
    learners = {"pseudo_learner": DummyRegressor()}
    result = _fit("with_z", "g", learners=learners, tol=1e-10)
    assert "g" not in result.inner_codes
    nuisance = result.nuisance
    pseudo = mediation.fit_incremental_pseudo(result.data, nuisance)
    g1 = nuisance.oof.g[:, 1]
    columns = _g_columns(g1, pseudo.oof["ubar"], pseudo.oof["q2"], law_module.DELTAS)
    assert np.count_nonzero(np.abs(columns).max(axis=0)) == 2
    offset = _shrunk_logit(g1, OutcomeFloor.fixed(0.9995))
    treatment = np.asarray(result.data.treatment, dtype=float)
    weights = np.ones(treatment.size)
    reduced = solve_tilt(offset, columns, treatment, weights, tol=1e-12)
    assert reduced.kept == 2
    assert reduced.failure is None
    assert reduced.relative < 1e-10
    full = solve_tilt(offset, columns, treatment, weights, tol=1e-12, basis=np.eye(5))
    assert full.failure == "singular_hessian"


def test_the_summary_support_and_saved_result_read_the_incremental_fit(tmp_path: Path) -> None:
    import cleverly

    result = _cached("with_z")
    text = " ".join(str(result.summary(detail="full")).split())
    assert "incremental direct and" in text
    assert "Interventions: odds x0.5, odds x2" in text
    assert "g is not truncated" in text
    assert all(e.support.label == "experimental" for e in result.estimates.values())
    report = result.diagnostics.support()
    assert report.names == tuple(list(result.estimates)[:5])
    loaded = cleverly.load(result.save(tmp_path / "fit.joblib"))
    assert loaded["de_ipsi[odds x2]"].psi == result["de_ipsi[odds x2]"].psi
    assert loaded.interventions == INTERVENTIONS


def test_one_fold_short_of_the_studies_reads_experimental() -> None:
    """The realized fold count reaches the label, with both numbers (X310)."""
    assert MEDIATION_MEASURED_FOLDS == 10
    result = MediationTMLE(
        functional="incremental",
        interventions=INTERVENTIONS,
        n_folds=9,
        g_bounds=1e-6,
        random_state=0,
        **oracle_learners(""),
    ).fit(_data("with_z"))
    shortfall = "The fit's split has 9 folds; the mediation studies measured no fewer than 10."
    for estimate in result.estimates.values():
        assert estimate.support.label == "experimental"
        assert shortfall in estimate.support.reason


def test_a_cross_fitted_binary_fit_carries_the_supported_label() -> None:
    """The fit wires the measured configuration's label onto every block and effect."""
    result = MediationTMLE(
        functional="incremental",
        interventions=INTERVENTIONS,
        n_folds=10,
        g_bounds=1e-6,
        random_state=0,
        **oracle_learners(""),
    ).fit(_data("with_z"))
    assert {e.support.label for e in result.estimates.values()} == {"supported"}
    assert {e.support.evidence for e in result.estimates.values()} == {("mediation-incremental",)}
    assert "Theorem 4.1 of Hejazi et al. (2023)" in result["de_ipsi[odds x2]"].support.reason


def _retarget(name: str, wrong: str, mutation: str, submodel: str = "weighted") -> np.ndarray:
    """Each block's mean influence curve, ``P_n D``, of the fit re-targeted under ``mutation``.

    The influence curve is centred at the substitution estimate, so its mean is the part of the
    EIF's empirical mean the targeting left unsolved: zero to rounding when every score is.
    """
    result = _cached(name, wrong)
    data = result.data
    estimator = MediationTMLE(functional="incremental", interventions=INTERVENTIONS, tol=1e-13)
    targeting = _mediation_targeting.target_incremental(
        data,
        estimator._outcome(data),
        result.nuisance,
        mediation.fit_incremental_pseudo(data, result.nuisance).oof,
        law_module.DELTAS,
        bound=1e-6,
        alpha=estimator.submodel_alpha,
        tol=1e-13,
        mutation=mutation,
        submodel=submodel,  # type: ignore[arg-type]
    )
    weights = np.asarray(data.weights, dtype=float)
    return np.average(targeting.influence, axis=0, weights=weights)


def _targeting(name: str, wrong: str, submodel: str) -> Any:
    result = _cached(name, wrong)
    data = result.data
    estimator = MediationTMLE(functional="incremental", interventions=INTERVENTIONS, tol=1e-13)
    return _mediation_targeting.target_incremental(
        data,
        estimator._outcome(data),
        result.nuisance,
        mediation.fit_incremental_pseudo(data, result.nuisance).oof,
        law_module.DELTAS,
        bound=1e-6,
        alpha=estimator.submodel_alpha,
        tol=1e-13,
        submodel=submodel,  # type: ignore[arg-type]
    )


def _psi(name: str, wrong: str, submodel: str) -> np.ndarray:
    return np.asarray(_targeting(name, wrong, submodel).psi)


@pytest.mark.parametrize(
    ("mutation", "wrong", "blocks"),
    [
        # M12: g held at a wrong initial fit leaves every block's g-score unsolved.
        ("no_g_tilt", "g", (0, 1, 2, 3, 4)),
        # M13: the typeset covariates leave the theta_{1,0} g-score unsolved.
        ("s4_g", "g", (0,)),
        # M14: without an intercept the theta_{1,0} u-bar score is unsolved.
        ("no_u_intercept", "b", (0,)),
        # M18: u-tilde held at u-hat leaves the theta_{1,delta} u-bar scores unsolved once b moves.
        ("u_initial", "b", (1, 3)),
    ],
)
@pytest.mark.parametrize("submodel", ["weighted", "pooled"])
def test_each_engine_mutation_leaves_a_score_unsolved(
    mutation: str, wrong: str, blocks: tuple[int, ...], submodel: str
) -> None:
    shipped = _retarget("with_z", wrong, "", submodel)
    assert np.max(np.abs(shipped)) < 1e-12
    mutated = _retarget("with_z", wrong, mutation, submodel)
    for block in blocks:
        assert abs(mutated[block]) > 1e-6, (mutation, block, mutated)


def test_an_unknown_mutation_is_refused() -> None:
    with pytest.raises(ValueError, match="no incremental mutation"):
        _retarget("with_z", "", "typo")


@pytest.mark.parametrize("wrong", ["qb", "gb", "hb", "rb"])
def test_both_submodels_solve_every_score_and_differ_off_the_truth(wrong: str) -> None:
    """M21: the pooled multi-column u, q and b tilts are a different estimator.

    Both solve every block's EIF mean to rounding, so the substitution identity cannot tell
    them apart; at perturbed nuisances that include b they move the blocks differently (a
    nonzero witness), while at the truth both are the enumerated truth.
    """
    for submodel in ("weighted", "pooled"):
        assert np.max(np.abs(_retarget("with_z", wrong, "", submodel))) < 1e-12
    gap = _psi("with_z", wrong, "weighted") - _psi("with_z", wrong, "pooled")
    assert np.max(np.abs(gap)) > 1e-5
    truth = law_module.ipsi_truth(_law("with_z"))
    for submodel in ("weighted", "pooled"):
        np.testing.assert_allclose(_psi("with_z", "", submodel), truth, atol=1e-12)


def test_an_unknown_submodel_is_refused() -> None:
    with pytest.raises(ValueError, match="no incremental submodel"):
        _retarget("with_z", "", "", "typo")


def test_the_weighted_b_tilt_shifts_each_block_by_one_constant() -> None:
    """The weighted form moves each block's b by one constant on the logit scale, at every row,
    arm and Z level (b-tilde_k = expit(logit b-hat + beta_k)); an unweighted clever-covariate
    column would also solve every score but move b by different amounts across rows."""
    result = _cached("with_z", "qb")
    initial = _mediation_targeting._shrunk_logit(result.nuisance.oof.b, OutcomeFloor.fixed(0.9995))
    for submodel, constant in (("weighted", True), ("pooled", False)):
        state = _targeting("with_z", "qb", submodel).state
        assert state is not None
        for slot in range(state.b.shape[0]):  # type: ignore[attr-defined]
            shift = state.b[slot] - initial  # type: ignore[attr-defined]
            spread = float(np.ptp(shift))
            assert (spread < 1e-12) is constant, (submodel, slot, spread)
            if constant:
                assert abs(float(shift.mean())) > 1e-6


@pytest.mark.parametrize(("deltas", "outside"), [((0.5, 2.0), False), ((0.5, 3.0), True)])
def test_the_label_reads_the_largest_odds_multiplier(
    deltas: tuple[float, ...], outside: bool
) -> None:
    # X157-F3: the study measured multipliers 0.5 and 2; a wider one names both ratios.
    result = MediationTMLE(
        functional="incremental",
        interventions=tuple(Incremental(delta) for delta in deltas),
        cross_fit=False,
        g_bounds=1e-6,
        **oracle_learners(""),
    ).fit(_data("no_z"))
    reasons = {estimate.support.reason for estimate in result.values()}
    assert all(("factor ratio of 3" in reason) is outside for reason in reasons)


def test_exposure_cells_per_incremental_block(monkeypatch):
    from cleverly.inference import thin_data

    original = thin_data.one_follower_shift
    cells = []

    def capture(c, g, h, *args):
        cells.append((c, g, h))
        return original(c, g, h, *args)

    monkeypatch.setattr(thin_data, "one_follower_shift", capture)
    result = _fit("with_z")
    raw = result.nuisance.oof.g
    assert len(cells) == 1 + 2 * len(INTERVENTIONS)
    for (c, g, h), (delta, _) in zip(
        cells, _mediation_targeting.incremental_blocks(law_module.DELTAS), strict=True
    ):
        expected = raw * np.array([1.0, delta])
        expected /= expected.sum(axis=1, keepdims=True)
        np.testing.assert_allclose(g, raw.ravel())
        np.testing.assert_allclose(h, expected.ravel(), atol=1e-10)
        np.testing.assert_allclose(c, (expected / raw).ravel(), atol=1e-10)
