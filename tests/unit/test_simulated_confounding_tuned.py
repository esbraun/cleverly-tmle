"""``simulated_confounding`` on tuned and fitted point policies (X75 T75-s1, plan section 6).

The metadata check re-derives the stored assignment from the maps the fit resolved
(``PolicySet.fold_policies``), under the labels the fit reports, and never refits a tuner
or calls a fitted policy's ``fit``.  Each cell's replay refits the declared estimator on the
cell's perturbed data, so the tuner or ``fit`` is refitted there: every cell equals an
independent complete refit.  M75-s1 reads the declared tuned policy at the full-sample cap
for a fold-average fit, which the check must refuse.
"""

from __future__ import annotations

import importlib
import warnings
from dataclasses import replace
from typing import Any

import numpy as np
import pytest
from sklearn.linear_model import LinearRegression, LogisticRegression

from cleverly import CausalStudy, ModifiedTreatmentPolicy, PointTreatment
from cleverly.datasets import make_shift_dose
from cleverly.estimators.serialize import dumps, loads
from cleverly.exceptions import CapabilityError, RefusalReason
from cleverly.interventions import DoseQuantile, FittedPolicy, Shift
from cleverly.longitudinal import LTMLE, DynamicRegimen
from cleverly.sensitivity import ConfounderStrengthGrid, simulated_confounding
from tests import law_q_atoms as law_atoms
from tests import law_q_tuned as lawq
from tests.unit import _tuned_sweep_kinds as tuned_kinds
from tests.unit._confounding_support import forbid_draw_and_refit
from tests.unit._confounding_support import replacement as _replacement
from tests.unit._simulated_confounding_support import _GRID

request_module = importlib.import_module("cleverly.sensitivity._simulated_confounding_request")
tuned_module = importlib.import_module("cleverly.estimators._tuned_policies")


def _fitted_half(frame: Any) -> Shift:
    """A fit that reads the outcome: a larger shift where the training outcome is common."""
    return Shift(0.5 if float(np.mean(frame["Y"])) > 0.5 else 0.25, cap=None)


def _policy(kind: str) -> Any:
    if kind == "fitted":
        return FittedPolicy("tuned", fit=_fitted_half, target="fold_average")
    return Shift(0.5, cap=DoseQuantile(0.6), target=kind, name="tuned")


def _fit(kind: str, *, strata: bool = False, missing: bool = False) -> Any:
    frame, _ = make_shift_dose(n=240, seed=7)
    frame["Y"] = (frame["Y"] > frame["Y"].median()).astype(float)
    frame["S"] = (frame["W1"] > 0.0).astype(int)
    declared: dict[str, Any] = {}
    if strata:
        declared["strata"] = ("S",)
    if missing:
        # A response that reads the covariates alone, which observation_reads= declares.
        rng = np.random.default_rng(11)
        observed = rng.uniform(size=len(frame)) < 1.0 / (1.0 + np.exp(-(1.2 + 0.6 * frame["W2"])))
        frame["R"] = observed.astype(int)
        frame.loc[~observed, "Y"] = np.nan
        declared["missingness"] = "R"
    study = CausalStudy(
        frame,
        design=PointTreatment(
            outcome="Y",
            treatment="A",
            adjustment=("W1", "W2", "W3", "S"),
            treatment_kind="continuous",
            **declared,
        ),
    )
    policies = (Shift(0.0, cap=None, name="natural course"), _policy(kind))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return study.identify(ModifiedTreatmentPolicy(policies=policies)).estimate(
            method="tmle",
            outcome_learner=LogisticRegression(max_iter=1000),
            treatment_learner=LogisticRegression(max_iter=1000),
            **({"cross_fit": False} if missing else {"n_folds": 2}),
            learner_folds=2,
            random_state=7,
            simultaneous=False,
        )


def _alias(kind: str) -> str:
    return "ey_policy[tuned]" if kind == "population" else "ey_policy[tuned, fold average]"


KINDS = ["population", "fold_average", "fitted"]


@pytest.mark.parametrize("kind", KINDS)
def test_t75_s1_each_cell_equals_an_independent_complete_refit(kind: str) -> None:
    result = _fit(kind)
    alias = _alias(kind)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        surface = simulated_confounding(result, estimand=alias, grid=_GRID, random_state=31)
        assert surface.cells[0].estimate == result[alias].psi
        for cell in surface.cells[1:]:
            manual = result.estimator.refit(
                _replacement(result, surface, cell.treatment_strength, cell.outcome_strength),
                random_state=31,
            )
            assert cell.estimate == pytest.approx(manual[alias].psi, abs=1e-12)
    assert max(abs(cell.displacement) for cell in surface.cells) > 1e-3


@pytest.mark.parametrize("kind", KINDS)
def test_the_metadata_check_runs_on_a_loaded_result(kind: str) -> None:
    result = _fit(kind)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        loaded = loads(dumps(result))
        surface = simulated_confounding(loaded, estimand=_alias(kind), grid=_GRID, random_state=31)
    assert surface.cells[0].estimate == result[_alias(kind)].psi


def test_m75_s1_the_declared_map_at_the_full_sample_cap_is_refused() -> None:
    """M75-s1: the check reads the fold-average tuned policy at the full-sample cap."""
    result = _fit("fold_average")
    declared = result.estimator.policies
    in_sample = tuned_module.in_sample_policies(declared, result.data)
    stored = result.nuisance.policies
    full = tuple(
        None if entry is None else (in_sample[index],) * len(entry)
        for index, entry in enumerate(stored.fold_policies)
    )
    assert full != stored.fold_policies
    object.__setattr__(result.nuisance, "policies", replace(stored, fold_policies=full))
    with pytest.raises(CapabilityError, match="inconsistent structured policy metadata"):
        simulated_confounding(result, estimand=_alias("fold_average"), grid=_GRID, random_state=31)


def _atoms_fit() -> Any:
    """The point kind ``shift+tuned+atoms`` through a study: law Q2A, a cap at a dose with atoms."""
    study = CausalStudy(
        law_atoms.sample(600, 21, law_atoms.Q2A),
        design=PointTreatment(
            outcome="Y",
            treatment="A",
            adjustment=("W",),
            treatment_kind="continuous",
            dose_atoms=(0.0, 1.0),
        ),
    )
    policies = (
        Shift(0.0, cap=None, name="natural course"),
        Shift(1.0, cap=DoseQuantile(0.9), target="population", name="tuned"),
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return study.identify(ModifiedTreatmentPolicy(policies=policies)).estimate(
            method="tmle",
            outcome_learner=LinearRegression(),
            treatment_learner=LogisticRegression(max_iter=500),
            q_bounds=(0.0, 1.0),
            density_bins=20,
            n_folds=2,
            random_state=7,
            simultaneous=False,
        )


def test_t75_s1_a_dose_with_atoms_refuses_a_moved_treatment_before_work(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The latent shift spreads each atom over a continuum, so no refit reads the atoms."""
    result = _atoms_fit()
    forbid_draw_and_refit(monkeypatch, result.estimator)
    with pytest.raises(CapabilityError, match="X66 part \\(m\\)") as caught:
        simulated_confounding(result, estimand="ey_policy[tuned]", grid=_GRID, random_state=31)
    assert caught.value.refusal.reason is RefusalReason.IMPLEMENTATION_GAP


def test_t75_s1_the_outcome_axis_at_atoms_replays(monkeypatch: pytest.MonkeyPatch) -> None:
    """Outcome-axis cells keep the atoms, and each cell is a complete refit of the declared fit."""
    result = _atoms_fit()
    grid = ConfounderStrengthGrid(treatment=(0.0,), outcome=(0.0, 0.3))
    _spied_surface(result, "ey_policy[tuned]", grid, monkeypatch)


# ------------------------------------------------------------------ longitudinal kinds

#: Law Q of ``tests/law_q_tuned.py`` read without its later covariate, which
#: ``simulated_confounding`` refuses on a panel, cross-fitted on two folds because a fitted
#: policy needs folds (R-e4).
_PANEL_COLUMNS: dict[str, Any] = {**tuned_kinds.PANEL_COLUMNS, "time_varying": [[], []]}
_A2_SEEN: list[Any] = []


def _recorded_a2_median(frame: Any) -> Shift:
    _A2_SEEN.append(frame["A2"].to_numpy().copy())
    return tuned_kinds._a2_median(frame)


def _panel_fit(kind: str) -> Any:
    natural = DynamicRegimen("natural", (Shift(0.0, cap=None), Shift(0.0, cap=None)))
    frame, columns = lawq.sample(400, 3), _PANEL_COLUMNS
    nodes: tuple[Any, ...] = (
        Shift(0.0, cap=None),
        Shift(1.0, cap=DoseQuantile(0.5), target="population"),
    )
    if kind == "ltmle_fitted":
        nodes = (
            FittedPolicy("n1", fit=tuned_kinds._a1_median, target="fold_average"),
            FittedPolicy("n2", fit=_recorded_a2_median, target="fold_average"),
        )
    elif kind == "ltmle_tuned_atoms":
        # q = 0.9 reads a continuity point (case A1), off both atoms' images (A4).
        frame = tuned_kinds.atoms_panel()
        columns = {**_PANEL_COLUMNS, "dose_atoms": {"A2": (0.0, 1.0)}}
        nodes = (Shift(0.0, cap=None), Shift(1.0, cap=DoseQuantile(0.9), target="population"))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return LTMLE(
            [DynamicRegimen("tuned", nodes), natural],
            outcome_learner=LinearRegression(),
            pseudo_learner=LinearRegression(),
            treatment_learner=LogisticRegression(max_iter=500),
            q_bounds=(0.0, 1.0),
            density_bins=10,
            n_folds=2,
            simultaneous=False,
            random_state=0,
        ).fit(frame, **columns)


def _spied_surface(
    result: Any, estimand: str, grid: Any, monkeypatch: pytest.MonkeyPatch
) -> tuple[Any, list[Any]]:
    seen: list[Any] = []
    original = result.estimator.refit

    def refit(data: Any, *args: Any, **kwargs: Any) -> Any:
        replay = original(data, *args, **kwargs)
        seen.append(replay)
        return replay

    monkeypatch.setattr(result.estimator, "refit", refit)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        surface = simulated_confounding(result, estimand, grid=grid, random_state=3)
    assert surface.complete
    assert surface.cells[0].estimate == result[estimand].psi
    moved = surface.cells[1:]
    assert moved and len(seen) >= len(moved)
    for cell in moved:
        assert any(cell.estimate == replay[estimand].psi for replay in seen)
    assert max(abs(cell.estimate - surface.original_estimate) for cell in moved) > 1e-3
    return surface, seen


_MOVED_TREATMENT = ConfounderStrengthGrid(treatment=(0.0, 0.2), outcome=(0.0,))


def test_t75_s1_a_longitudinal_cell_refits_the_tuner(monkeypatch: pytest.MonkeyPatch) -> None:
    """Each moved cell's replay tunes its own cap on its perturbed doses."""
    result = _panel_fit("ltmle_tuned")
    _, seen = _spied_surface(result, "ey_regimen[tuned]", _MOVED_TREATMENT, monkeypatch)
    (fitted_record,) = result.diagnostics.tuning()
    for replay in seen:
        (record,) = replay.diagnostics.tuning()
        assert abs(record.theta - fitted_record.theta) > 1e-6


def test_t75_s1_a_longitudinal_cell_refits_the_fitted_policy(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Each moved cell's replay calls ``fit`` on each fold's perturbed training rows."""
    _A2_SEEN.clear()
    result = _panel_fit("ltmle_fitted")
    original_rows = list(_A2_SEEN)
    _A2_SEEN.clear()
    _, seen = _spied_surface(
        result, "ey_regimen[tuned, fold average]", _MOVED_TREATMENT, monkeypatch
    )
    assert len(_A2_SEEN) == 2 * len(seen)
    for rows in _A2_SEEN:
        assert all(rows.shape != old.shape or not np.allclose(rows, old) for old in original_rows)


def test_t75_s1_a_node_with_atoms_refuses_a_moved_treatment_before_work(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    result = _panel_fit("ltmle_tuned_atoms")
    forbid_draw_and_refit(monkeypatch, result.estimator)
    with pytest.raises(CapabilityError, match="X66 part \\(m\\)"):
        simulated_confounding(result, "ey_regimen[tuned]", grid=_MOVED_TREATMENT, random_state=3)


def test_t75_s1_the_outcome_axis_at_a_node_with_atoms_replays(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    result = _panel_fit("ltmle_tuned_atoms")
    grid = ConfounderStrengthGrid(treatment=(0.0,), outcome=(0.0, 0.3))
    _spied_surface(result, "ey_regimen[tuned]", grid, monkeypatch)


# ------------------------------------------------------------------ strata and a missing outcome


def test_t75_s1_the_stratum_caps_equal_independent_complete_refits() -> None:
    """``shift+tuned+strata``: each stratum's tuner is refitted on each cell's data."""
    result = _fit("population", strata=True)
    aliases = [name for name in result.estimates if name.startswith("ey_policy[tuned")]
    assert "ey_policy[tuned, stratum caps]" in aliases and len(aliases) == 3
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for alias in aliases:
            surface = simulated_confounding(result, estimand=alias, grid=_GRID, random_state=31)
            assert surface.cells[0].estimate == result[alias].psi
            for cell in surface.cells[1:]:
                manual = result.estimator.refit(
                    _replacement(result, surface, cell.treatment_strength, cell.outcome_strength),
                    random_state=31,
                )
                assert cell.estimate == pytest.approx(manual[alias].psi, abs=1e-12)
            assert max(abs(cell.displacement) for cell in surface.cells) > 1e-3


def test_t75_s1_a_missing_outcome_replays_under_its_declared_response() -> None:
    """``shift+tuned+missing``: the treatment axis runs under ``observation_reads=``."""
    result = _fit("population", missing=True)
    alias = "ey_policy[tuned]"
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        surface = simulated_confounding(
            result, estimand=alias, grid=_GRID, random_state=31, observation_reads=("W2",)
        )
        for cell in surface.cells[1:]:
            manual = result.estimator.refit(
                _replacement(result, surface, cell.treatment_strength, cell.outcome_strength),
                random_state=31,
            )
            assert cell.estimate == pytest.approx(manual[alias].psi, abs=1e-12)
    assert surface.complete
    assert surface.cells[0].estimate == result[alias].psi
    assert max(abs(cell.displacement) for cell in surface.cells) > 1e-3


def test_t75_s1_a_missing_outcome_refuses_a_moved_treatment_without_the_declaration(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    result = _fit("population", missing=True)
    forbid_draw_and_refit(monkeypatch, result.estimator)
    with pytest.raises(CapabilityError, match="observation_reads") as caught:
        simulated_confounding(result, estimand="ey_policy[tuned]", grid=_GRID, random_state=31)
    assert caught.value.refusal.roadmap == "F12"


def test_the_point_atom_refusal_reads_only_the_moved_components() -> None:
    """At a vector, a grid that moves only a component with no atoms is not refused."""
    from types import SimpleNamespace

    data = SimpleNamespace(
        dose_atoms=(("A", (0.0,)),),
        component_atoms={"A": (0.0,)},
        treatment_components=np.zeros((4, 2)),
        component_names=("A", "B"),
    )
    only_b = ConfounderStrengthGrid(treatment={"B": (0.0, 0.2)}, outcome=(0.0,))
    both = ConfounderStrengthGrid(treatment={"A": (0.0, 0.2), "B": (0.0,)}, outcome=(0.0,))
    assert request_module._moved_atom_columns(data, only_b) == ()
    assert request_module._moved_atom_columns(data, both) == ("A",)
