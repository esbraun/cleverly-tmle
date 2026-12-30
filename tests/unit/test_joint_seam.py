"""The Deep LTMLE seam, without PyTorch: refusals, the stub reproduction and its mutations.

The stub (``tests/unit/_joint_seam_support.py``) stands in for the per-fold network call and
returns the shipped fit's own untargeted initials and mechanism factors in the heads'
convention.  ``LTMLE(joint_learner=TDTransformer())`` with it must reproduce the shipped fit's
estimates and influence curves, and each deliberate mutation of what crosses the seam (the
``1 - c`` flip, the treatment head's read position, the regimen pass) must break that.
"""

from __future__ import annotations

import functools
from typing import Any, ClassVar

import numpy as np
import pytest

import cleverly.longitudinal.joint as joint_module
from cleverly.exceptions import CapabilityError, MethodConfigurationError
from cleverly.learners import GLM
from cleverly.learners.torch import TDTransformer
from cleverly.longitudinal import LTMLE, LongitudinalData
from cleverly.longitudinal.estimator import longitudinal_truncation_curve
from tests.unit._joint_seam_support import REGIMENS, fit_kwargs, shipped_stub, simulate

N = 1500
NODES = 3
HORIZONS = (2, 3)


@functools.cache
def _frame(censor: bool = True) -> Any:
    return simulate(N, n_nodes=NODES, seed=4, censor=censor)


@functools.cache
def _shipped(censor: bool = True) -> Any:
    return LTMLE(
        REGIMENS,
        n_folds=3,
        horizons=HORIZONS,
        outcome_learner=GLM(),
        treatment_learner=GLM(),
        random_state=7,
    ).fit(_frame(censor), **fit_kwargs(NODES, censor=censor))


def _joint(monkeypatch: pytest.MonkeyPatch, censor: bool = True, **stub: Any) -> Any:
    monkeypatch.setattr(joint_module, "fit_networks", shipped_stub(_shipped(censor), **stub))
    return LTMLE(
        REGIMENS,
        n_folds=3,
        horizons=HORIZONS,
        joint_learner=TDTransformer(),
        random_state=7,
    ).fit(_frame(censor), **fit_kwargs(NODES, censor=censor))


def _gap(left: Any, right: Any) -> float:
    gap = 0.0
    for name, estimate in left.estimates.items():
        other = right.estimates[name]
        gap = max(gap, abs(estimate.psi - other.psi))
        gap = max(gap, float(np.max(np.abs(estimate.influence_curve - other.influence_curve))))
    return gap


@pytest.mark.parametrize("censor", [True, False])
def test_stub_reproduces_the_shipped_fit(monkeypatch: pytest.MonkeyPatch, censor: bool) -> None:
    shipped = _shipped(censor)
    joint = _joint(monkeypatch, censor)
    assert set(joint.estimates) == set(shipped.estimates)
    for name, estimate in joint.estimates.items():
        reference = shipped.estimates[name]
        np.testing.assert_allclose(estimate.psi, reference.psi, rtol=1e-12, atol=1e-14)
        np.testing.assert_allclose(
            estimate.influence_curve, reference.influence_curve, rtol=1e-12, atol=1e-14
        )
        np.testing.assert_allclose(estimate.variance, reference.variance, rtol=1e-12)


def test_dropping_the_censoring_flip_breaks_the_reproduction(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    assert _gap(_joint(monkeypatch, flip=False), _shipped()) > 1e-3


def test_reading_the_treatment_head_one_node_late_breaks_the_reproduction(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    assert _gap(_joint(monkeypatch, treatment_shift=1), _shipped()) > 1e-4


def test_stitching_the_observed_pass_breaks_the_reproduction(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The stitched initial reads the regimen pass; reading the observed pass moves the fit.

    The mutated stub writes a different value into the observed-pass head on the rows that
    deviate at the node.  The unmutated joint path never reads that head, so the fit is the
    shipped one; a joint path that stitched the observed pass would move.
    """
    stub = shipped_stub(_shipped())

    def observed_differs(*args: Any, **kwargs: Any) -> Any:
        out = []
        for train, test, network, predictions in stub(*args, **kwargs):
            moved = predictions.q_observed * 0.5
            out.append(
                (
                    train,
                    test,
                    network,
                    type(predictions)(
                        **{
                            **predictions.__dict__,
                            "q_observed": moved,
                        }
                    ),
                )
            )
        return out

    monkeypatch.setattr(joint_module, "fit_networks", observed_differs)
    joint = LTMLE(
        REGIMENS, n_folds=3, horizons=HORIZONS, joint_learner=TDTransformer(), random_state=7
    ).fit(_frame(), **fit_kwargs(NODES))
    assert _gap(joint, _shipped()) < 1e-12

    original = joint_module.JointPredictions

    def read_observed(*args: Any, **kwargs: Any) -> Any:
        return [
            (
                train,
                test,
                network,
                original(
                    **{
                        **predictions.__dict__,
                        "q_regimen": predictions.q_observed,
                    }
                ),
            )
            for train, test, network, predictions in observed_differs(*args, **kwargs)
        ]

    monkeypatch.setattr(joint_module, "fit_networks", read_observed)
    mutated = LTMLE(
        REGIMENS, n_folds=3, horizons=HORIZONS, joint_learner=TDTransformer(), random_state=7
    ).fit(_frame(), **fit_kwargs(NODES))
    assert _gap(mutated, _shipped()) > 1e-3


def test_regression_target_is_composed_from_the_same_fold_network(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    joint = _joint(monkeypatch)
    shipped = _shipped()
    for key, fit in joint.repeats[0].fits.items():
        for step, reference in zip(fit.steps, shipped.repeats[0].fits[key].steps, strict=True):
            np.testing.assert_allclose(
                step.regression_target, reference.regression_target, rtol=1e-12, atol=1e-15
            )
            assert step.constant_folds == reference.constant_folds


def test_joint_fit_carries_the_support_option(monkeypatch: pytest.MonkeyPatch) -> None:
    joint = _joint(monkeypatch)
    options = joint.config.support_key.options
    assert options[-2] == ("joint_learner", "deep_ltmle")
    shipped_options = _shipped().config.support_key.options
    assert ("joint_learner", "deep_ltmle") not in shipped_options
    # The fold count closes both keys.
    assert (*options[:-2], options[-1]) == shipped_options


def test_truncation_replay_retargets_the_retained_initials(monkeypatch: pytest.MonkeyPatch) -> None:
    joint = _joint(monkeypatch)

    def refuse(*args: Any, **kwargs: Any) -> Any:
        raise AssertionError("a truncation replay must fit no network")

    monkeypatch.setattr(joint_module, "fit_networks", refuse)
    curve = longitudinal_truncation_curve(joint, [0.01, 0.05])
    shipped_curve = longitudinal_truncation_curve(_shipped(), [0.01, 0.05])
    np.testing.assert_allclose(
        np.asarray(curve["psi"], dtype=float),
        np.asarray(shipped_curve["psi"], dtype=float),
        rtol=1e-10,
    )
    fitted = longitudinal_truncation_curve(joint, [(0.01, 1.0)])
    for name, estimate in joint.estimates.items():
        row = fitted[fitted["estimand"] == name]
        assert float(row["psi"].iloc[0]) == pytest.approx(estimate.psi, abs=1e-12)


def test_joint_learner_none_written_out_is_the_shipped_fit() -> None:
    kwargs = fit_kwargs(NODES)
    base = LTMLE(
        REGIMENS,
        n_folds=3,
        horizons=HORIZONS,
        outcome_learner=GLM(),
        treatment_learner=GLM(),
        random_state=7,
    )
    written = LTMLE(
        REGIMENS,
        n_folds=3,
        horizons=HORIZONS,
        outcome_learner=GLM(),
        treatment_learner=GLM(),
        random_state=7,
        joint_learner=None,
    )
    left, right = base.fit(_frame(), **kwargs), written.fit(_frame(), **kwargs)
    assert left.config.support_key == right.config.support_key
    for name, estimate in left.estimates.items():
        assert np.array_equal(estimate.influence_curve, right.estimates[name].influence_curve)
        assert estimate.psi == right.estimates[name].psi


def test_declared_treatment_factor_is_kept_bitwise(monkeypatch: pytest.MonkeyPatch) -> None:
    frame = _frame()
    declared = np.full((N, NODES), 0.5)
    shipped = LTMLE(
        REGIMENS,
        n_folds=3,
        horizons=HORIZONS,
        outcome_learner=GLM(),
        treatment_learner=GLM(),
        random_state=7,
    ).fit(frame, **fit_kwargs(NODES))
    monkeypatch.setattr(joint_module, "fit_networks", shipped_stub(shipped))
    joint = LTMLE(
        REGIMENS, n_folds=3, horizons=HORIZONS, joint_learner=TDTransformer(), random_state=7
    ).fit(
        frame,
        treatment_probabilities={
            f"A{t}": {0.0: declared[:, t - 1], 1.0: declared[:, t - 1]} for t in range(1, NODES + 1)
        },
        **fit_kwargs(NODES),
    )
    mechanism = joint.repeats[0].mechanism
    assert mechanism.known_treatment_nodes == tuple(range(1, NODES + 1))
    for t in range(NODES):
        for values in mechanism.treatment[t].values():
            assert np.array_equal(values, np.full(N, 0.5))


def test_a_node_with_no_censored_unit_has_factor_one(monkeypatch: pytest.MonkeyPatch) -> None:
    frame = _frame().copy()
    # Nobody is censored at node 2: those censored there stay, with their later nodes missing
    # as if censored at node 3 instead.
    censored_at_2 = frame["C2"] == 0
    frame.loc[censored_at_2, "C2"] = 1.0
    frame.loc[censored_at_2, "Y2"] = 0.0
    frame.loc[censored_at_2, ["L3", "A3"]] = [0.0, 0.0]
    frame.loc[censored_at_2, "C3"] = 0.0
    kwargs = fit_kwargs(NODES)
    shipped = LTMLE(
        REGIMENS,
        n_folds=3,
        horizons=HORIZONS,
        outcome_learner=GLM(),
        treatment_learner=GLM(),
        random_state=7,
    ).fit(frame, **kwargs)
    monkeypatch.setattr(joint_module, "fit_networks", shipped_stub(shipped))
    joint = LTMLE(
        REGIMENS, n_folds=3, horizons=HORIZONS, joint_learner=TDTransformer(), random_state=7
    ).fit(frame, **kwargs)
    mechanism = joint.repeats[0].mechanism
    assert 2 in mechanism.no_censoring_nodes
    for values in mechanism.censoring[1].values():
        assert np.array_equal(values, np.ones(N))
    assert np.array_equal(mechanism.censoring_observed[1], np.ones(N))


# ------------------------------------------------------------------- the validator and refusals


class _Imitation:
    """An object with the joint learner's two methods, which is not a ``TDTransformer``."""

    def fit_panel(self, *args: Any, **kwargs: Any) -> Any:
        return self

    def predict_panel(self, *args: Any, **kwargs: Any) -> Any:
        return None


class _ProbeFree(TDTransformer):
    """A subclass that overrides nothing a method-identity check reads."""


JOINT_TEXT = "`joint_learner` takes a `TDTransformer`"


@pytest.mark.parametrize("learner", [_Imitation(), _ProbeFree(), GLM()])
def test_validator_refuses_anything_but_a_tdtransformer(learner: Any) -> None:
    with pytest.raises(TypeError, match=JOINT_TEXT):
        LTMLE(REGIMENS, joint_learner=learner)


def test_validator_accepts_a_tdtransformer_with_a_module_factory() -> None:
    LTMLE(REGIMENS, joint_learner=TDTransformer(module=lambda spec, generator: None))


def test_validator_refuses_outcome_learners_beside_it() -> None:
    with pytest.raises(MethodConfigurationError, match="have nothing to fit"):
        LTMLE(REGIMENS, joint_learner=TDTransformer(), outcome_learner=GLM())
    with pytest.raises(MethodConfigurationError, match="have nothing to fit"):
        LTMLE(REGIMENS, joint_learner=TDTransformer(), pseudo_learner=GLM())


@pytest.mark.parametrize(
    ("settings", "needle"),
    [
        ({"survival_model": "hazard"}, 'survival_model="hazard"'),
        ({"node_bounds": {1: (0.0, 1.0)}}, "`node_bounds=`"),
        ({"ratio_trim": 0.99}, "`ratio_trim=`"),
    ],
)
def test_settings_the_joint_path_does_not_fit_are_refused(
    monkeypatch: pytest.MonkeyPatch, settings: dict[str, Any], needle: str
) -> None:
    monkeypatch.setattr(joint_module, "fit_networks", _never)
    estimator = LTMLE(REGIMENS, n_folds=2, joint_learner=TDTransformer(), **settings)
    with pytest.raises(CapabilityError, match="replaces the untargeted iterated-mean") as caught:
        estimator.fit(_frame(), **fit_kwargs(NODES))
    assert needle in str(caught.value)


def _never(*args: Any, **kwargs: Any) -> Any:
    raise AssertionError("a refused fit must fit no network")


def test_a_markov_order_is_refused(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(joint_module, "fit_networks", _never)
    data = LongitudinalData.from_frame(_frame(), **fit_kwargs(NODES)).with_markov_order(1)
    with pytest.raises(CapabilityError, match="A Markov order changes"):
        LTMLE(REGIMENS, n_folds=2, joint_learner=TDTransformer()).fit(data)


def test_a_non_binary_node_is_refused(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(joint_module, "fit_networks", _never)
    frame = _frame().copy()
    frame.loc[frame.index[:200], "A1"] = np.where(frame["A1"].iloc[:200].notna(), 2.0, np.nan)
    with pytest.raises(CapabilityError, match="Node 1 is categorical with 3 levels"):
        LTMLE({"a": 1, "b": 0}, n_folds=2, joint_learner=TDTransformer()).fit(
            frame, **fit_kwargs(NODES)
        )


def test_a_competing_risk_fit_is_refused(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(joint_module, "fit_networks", _never)
    frame = _frame().copy()
    for t in range(1, NODES + 1):
        frame[f"D{t}"] = np.where(frame[f"Y{t}"].notna(), 0.0, np.nan)
    kwargs = fit_kwargs(NODES)
    kwargs["outcome"] = {
        "event": [f"Y{t}" for t in range(1, NODES + 1)],
        "death": [f"D{t}" for t in range(1, NODES + 1)],
    }
    with pytest.raises(CapabilityError, match="defined for one cause"):
        LTMLE(REGIMENS, n_folds=2, joint_learner=TDTransformer()).fit(frame, **kwargs)


class _CountedGLM(GLM):
    """A GLM that counts its fits across clones."""

    fits: ClassVar[list[int]] = []

    def fit(self, *args: Any, **kwargs: Any) -> Any:
        _CountedGLM.fits.append(1)
        return super().fit(*args, **kwargs)


@pytest.mark.parametrize("censoring", [False, True], ids=["heads", "learner"])
def test_the_preview_counts_the_fits_a_joint_fit_makes(
    monkeypatch: pytest.MonkeyPatch, censoring: bool
) -> None:
    networks: list[int] = []
    stub = shipped_stub(_shipped())

    def counted(*args: Any, folds: Any, **kwargs: Any) -> Any:
        out = stub(*args, folds=folds, **kwargs)
        networks.extend(1 for _ in out)
        return out

    monkeypatch.setattr(joint_module, "fit_networks", counted)
    estimator = LTMLE(
        REGIMENS,
        n_folds=3,
        horizons=HORIZONS,
        joint_learner=TDTransformer(),
        treatment_learner=_CountedGLM(),
        censoring_learner=_CountedGLM() if censoring else None,
        random_state=7,
    )
    plan = estimator._planned_fits(_frame(), **fit_kwargs(NODES))
    _CountedGLM.fits.clear()
    estimator.fit(_frame(), **fit_kwargs(NODES))
    rows = {row.role: row.fits for row in plan.rows}
    assert rows["joint_learner"] == len(networks) == 3
    assert "outcome_learner" not in rows and "pseudo_learner" not in rows
    assert ("censoring_learner" in rows) is censoring
    assert plan.exact
    assert plan.total_fits == len(networks) + len(_CountedGLM.fits)


# ------------------------------------------------------------------- per-fold constant branches


def _seam_pair(
    frame: Any, horizons: tuple[int, ...], stub: Any = None, **shipped_learners: Any
) -> tuple[Any, Any]:
    """A shipped fit of ``frame`` and the joint fit through its stub, on one split."""
    kwargs = fit_kwargs(NODES)
    shipped = LTMLE(REGIMENS, n_folds=3, horizons=horizons, random_state=7, **shipped_learners).fit(
        frame, **kwargs
    )
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(joint_module, "fit_networks", shipped_stub(shipped, **(stub or {})))
        joint = LTMLE(
            REGIMENS, n_folds=3, horizons=horizons, joint_learner=TDTransformer(), random_state=7
        ).fit(frame, **kwargs)
    return shipped, joint


def test_a_fold_with_a_constant_target_takes_the_constant() -> None:
    from sklearn.linear_model import LogisticRegression

    from cleverly.longitudinal.sequential import boundary_cells, constant_nodes

    frame = _frame().copy()
    # Two events at node 1, so some training fold sees no event there: its horizon-1 target
    # is constant.  The units whose event is removed are censored at node 2 instead.
    events = np.flatnonzero(frame["Y1"].to_numpy() == 1)
    removed = events[2:]
    frame.loc[removed, "Y1"] = 0.0
    frame.loc[removed, ["Y2", "Y3"]] = np.nan
    frame.loc[removed, "C2"] = 0.0
    frame.loc[removed, ["L2", "A2"]] = frame.loc[removed, ["L1", "A1"]].to_numpy()
    frame.loc[removed, ["L3", "A3", "C3"]] = np.nan
    # The stub predicts 0.3 on a constant fold's held-out rows, as a network would; the joint
    # path must replace it with the fold's constant, 0 or 1 here.
    overwritten: list[int] = []
    shipped, joint = _seam_pair(
        frame,
        (1, 2, 3),
        stub={"constant_value": 0.3, "overwritten": overwritten},
        outcome_learner=LogisticRegression(max_iter=1000),
        pseudo_learner=GLM(),
        treatment_learner=GLM(),
    )
    witnessed = False
    for key, fit in joint.repeats[0].fits.items():
        reference = shipped.repeats[0].fits[key]
        for step, expected in zip(fit.steps, reference.steps, strict=True):
            assert step.constant_folds == expected.constant_folds
            witnessed |= bool(step.constant_folds)
        assert constant_nodes(fit) == constant_nodes(reference)
        cells, expected_cells = boundary_cells(fit), boundary_cells(reference)
        assert [(c.time, c.value, c.terms) for c in cells] == [
            (c.time, c.value, c.terms) for c in expected_cells
        ]
        for cell, expected_cell in zip(cells, expected_cells, strict=True):
            assert np.array_equal(cell.rows, expected_cell.rows)
    assert witnessed
    assert sum(overwritten) > 0
    for key, fit in joint.repeats[0].fits.items():
        for step, expected in zip(fit.steps, shipped.repeats[0].fits[key].steps, strict=True):
            np.testing.assert_array_equal(step.initial, expected.initial)
    assert _gap(joint, shipped) < 1e-12


def test_a_fold_with_no_censoring_has_retention_one() -> None:
    from sklearn.linear_model import LogisticRegression

    frame = _frame().copy()
    # One unit censored at node 2, so the two folds that do not hold it saw no censoring.
    censored = np.flatnonzero(frame["C2"].to_numpy() == 0)
    kept = censored[1:]
    frame.loc[kept, "C2"] = 1.0
    frame.loc[kept, "Y2"] = 0.0
    frame.loc[kept, ["L3", "A3"]] = [0.0, 0.0]
    frame.loc[kept, "C3"] = 0.0
    shipped, joint = _seam_pair(
        frame,
        HORIZONS,
        outcome_learner=GLM(),
        treatment_learner=LogisticRegression(max_iter=1000),
    )
    expected = shipped.repeats[0].mechanism
    mechanism = joint.repeats[0].mechanism
    assert mechanism.no_censoring_folds == expected.no_censoring_folds
    assert set(mechanism.no_censoring_folds) == {2}
    assert 1 <= len(mechanism.no_censoring_folds[2]) < 3
    for got, reference in zip(
        mechanism.censoring_observed, expected.censoring_observed, strict=True
    ):
        np.testing.assert_allclose(got, reference, rtol=1e-12)
    assert _gap(joint, shipped) < 1e-12


# ------------------------------------------------------------------- more refusals


def test_hazard_pooling_is_refused(monkeypatch: pytest.MonkeyPatch) -> None:
    # One node: a pooled design over more nodes is refused earlier, for every fit.
    monkeypatch.setattr(joint_module, "fit_networks", _never)
    with pytest.raises(CapabilityError, match="replaces the untargeted iterated-mean recursion"):
        LTMLE(REGIMENS, n_folds=2, joint_learner=TDTransformer(), hazard_pooling="pooled").fit(
            simulate(N, n_nodes=1, seed=4), **fit_kwargs(1)
        )


@pytest.mark.parametrize("name", ["SDR", "IPSI", "SequentialGComputation", "SequentialIPW"])
def test_other_estimators_refuse_the_joint_learner(name: str) -> None:
    import cleverly.longitudinal as longitudinal

    estimator = getattr(longitudinal, name)
    regimens = {"tilt": 2.0} if name == "IPSI" else REGIMENS
    with pytest.raises(CapabilityError, match="replaces the untargeted iterated-mean recursion"):
        estimator(regimens, joint_learner=TDTransformer())


def test_an_ltmle_subclass_refuses_the_joint_learner() -> None:
    from cleverly.longitudinal import SurvivalCTMLE

    with pytest.raises(CapabilityError, match="accepted by `LTMLE` itself, not a subclass"):
        SurvivalCTMLE(REGIMENS, joint_learner=TDTransformer())


def test_an_attribute_set_after_construction_is_validated(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(joint_module, "fit_networks", _never)
    estimator = LTMLE(REGIMENS, n_folds=2)
    estimator.joint_learner = _ProbeFree()
    with pytest.raises(TypeError, match=JOINT_TEXT):
        estimator.fit(_frame(), **fit_kwargs(NODES))


def test_the_jackknife_names_the_joint_learner(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(joint_module, "fit_networks", _never)
    frame = _frame().copy()
    frame["cluster"] = np.arange(len(frame)) // 30
    with pytest.raises(CapabilityError) as raised:
        LTMLE(
            REGIMENS,
            n_folds=2,
            joint_learner=TDTransformer(),
            treatment_learner=GLM(),
            censoring_learner=GLM(),
            cluster_variance="jackknife",
        ).fit(frame, id="cluster", **fit_kwargs(NODES))
    text = str(raised.value)
    assert "the Deep LTMLE joint learner's network" in text
    assert "pass GLM learners" not in text


def test_a_negative_control_report_names_the_joint_network() -> None:
    """The control refit of a joint fit keeps ``joint_learner``, so its report names the
    network and not the default library that the unset ``outcome_learner`` would name."""
    from types import SimpleNamespace

    from cleverly.validation.refute import _control_learner_clause

    network = TDTransformer(max_epochs=3, random_state=0)
    joint = LTMLE(REGIMENS, joint_learner=network)
    clause = _control_learner_clause(
        joint, joint, SimpleNamespace(family="binomial"), structural=False
    )
    assert "TDTransformer" in clause, clause
    plain = LTMLE(REGIMENS, outcome_learner=GLM())
    assert "TDTransformer" not in _control_learner_clause(
        plain, plain, SimpleNamespace(family="binomial"), structural=False
    )


def test_the_torch_module_list_is_complete() -> None:
    """``TORCH_MODULES`` names exactly the package modules that import PyTorch at module level,
    so a test that imports every module skips each one, and only those, without the extra."""
    import ast
    from pathlib import Path

    import cleverly
    from tests.unit._torch_support import TORCH_MODULES

    root = Path(cleverly.__file__).resolve().parent
    found = set()
    for path in root.rglob("*.py"):
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for node in tree.body:
            names = (
                [alias.name for alias in node.names]
                if isinstance(node, ast.Import)
                else [node.module or ""]
                if isinstance(node, ast.ImportFrom) and node.level == 0
                else []
            )
            if any(name.split(".")[0] == "torch" for name in names):
                parts = path.relative_to(root.parent).with_suffix("").parts
                found.add(".".join(parts[:-1] if parts[-1] == "__init__" else parts))
    assert found == set(TORCH_MODULES)


@pytest.mark.torch
def test_each_draw_of_a_repeated_fit_trains_its_own_networks() -> None:
    """``repeats=2``: each draw splits its own folds and trains one network per fold on them,
    so the draws' networks and estimates differ, and the result reports both draws."""
    from tests.unit._torch_support import import_torch

    import_torch()
    learner = TDTransformer(d_model=8, n_heads=2, n_layers=1, d_ff=16, max_epochs=3, random_state=0)
    fit = LTMLE(
        REGIMENS, n_folds=2, horizons=HORIZONS, joint_learner=learner, repeats=2, random_state=7
    ).fit(simulate(400, n_nodes=NODES, seed=2), **fit_kwargs(NODES))
    assert fit.n_repeats == 2
    first, second = fit.repeats
    assert first.joint is not None and second.joint is not None
    assert len(first.joint.networks) == len(second.joint.networks) == 2
    assert first.seed != second.seed
    key = next(iter(first.estimates))
    assert first.estimates[key].psi != second.estimates[key].psi
