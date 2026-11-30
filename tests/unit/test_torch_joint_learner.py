"""The Deep LTMLE joint learner ``TDTransformer``: its hooks, its probe and its loss.

Each test fits a small network on a small panel.  The loss tests compare the training loss with
a hand computation of the joint construction's targets, and each deliberate mutation of a part
that can vanish at the truth (the followers mask, the horizon seed, the regimen pass, the head
read positions) has a witness that moves when that part is wrong.
"""

from __future__ import annotations

import functools
import math
import pickle
from typing import Any

import numpy as np
import pytest

import cleverly.longitudinal.joint as joint_module
from cleverly.learners.torch import (
    JointHeads,
    JointSpec,
    TDTransformer,
    TokenBatch,
    TrainingRecord,
)
from cleverly.learners.torch import transformer as transformer_module
from cleverly.learners.torch.transformer import (
    censoring_position,
    covariate_position,
    outcome_position,
    treatment_position,
)
from cleverly.longitudinal import LTMLE
from tests.unit._joint_seam_support import REGIMENS, fit_kwargs, simulate
from tests.unit._torch_support import import_torch

torch = import_torch()
nn = torch.nn

pytestmark = pytest.mark.torch

N = 400
NODES = 3
HORIZONS = (2, 3)
SMALL = {"d_model": 8, "n_heads": 2, "n_layers": 1, "d_ff": 16, "max_epochs": 3}


def _ltmle(learner: Any, **kwargs: Any) -> LTMLE:
    return LTMLE(
        REGIMENS,
        n_folds=2,
        horizons=HORIZONS,
        joint_learner=learner,
        random_state=7,
        **kwargs,
    )


@functools.cache
def _panel() -> tuple[Any, np.ndarray, np.ndarray]:
    """The tokens, followers and arms the joint path hands the learner, captured at the seam."""
    captured: dict[str, Any] = {}

    def capture(data: Any, plans: Any, horizons: Any, *, scaler: Any, **_: Any) -> Any:
        captured["tokens"] = joint_module.panel_tokens(data, scaler=scaler)
        captured["arms"], captured["followers"] = joint_module._plan_inputs(data, plans)
        raise _Captured

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(joint_module, "fit_networks", capture)
        with pytest.raises(_Captured):
            _ltmle(TDTransformer()).fit(simulate(N, n_nodes=NODES, seed=2), **fit_kwargs(NODES))
    return captured["tokens"], captured["followers"], captured["arms"]


class _Captured(Exception):
    pass


def _fit(**params: Any) -> TDTransformer:
    tokens, followers, arms = _panel()
    settings = {**SMALL, "random_state": 0, **params}
    return TDTransformer(**settings).fit_panel(tokens, followers, arms, HORIZONS)


def _states_equal(left: TDTransformer, right: TDTransformer) -> bool:
    return all(np.array_equal(left.state_[k], right.state_[k]) for k in left.state_)


def _default_module(spec: JointSpec, generator: Any) -> Any:
    from cleverly.learners.torch import TDTransformerModule

    return TDTransformerModule(spec, generator)


# ---------------------------------------------------------------------------- determinism


class TestDefaultFit:
    def test_one_seed_gives_bitwise_equal_fits_and_leaves_the_caller_random_state(self) -> None:
        state = torch.get_rng_state().clone()
        numpy_state = np.random.get_state()[1].copy()  # noqa: NPY002
        first = _fit()
        assert torch.equal(state, torch.get_rng_state())
        assert np.array_equal(numpy_state, np.random.get_state()[1])  # noqa: NPY002
        assert _states_equal(first, _fit())
        assert not _states_equal(first, _fit(random_state=1))

    def test_a_default_fit_passes_the_probe_and_records_its_training(self) -> None:
        fitted = _fit()
        assert isinstance(fitted.training_record, TrainingRecord)
        assert fitted.n_epochs_ == 3
        assert 1 <= fitted.best_epoch_ <= 3

    def test_two_ltmle_fits_are_equal(self) -> None:
        frame = simulate(N, n_nodes=NODES, seed=2)
        first, second = (
            _ltmle(TDTransformer(**SMALL, random_state=0)).fit(frame, **fit_kwargs(NODES))
            for _ in range(2)
        )
        for name, estimate in first.estimates.items():
            assert estimate.psi == second.estimates[name].psi
        networks = first.repeats[0].joint.networks
        assert len(networks) == 2
        assert all(network.n_epochs == 3 for network in networks)
        report = first.diagnostics.nuisance_models()
        assert report.networks == networks
        assert {row.role for row in report.rows} >= {"outcome", "pseudo_outcome", "treatment"}


# ---------------------------------------------------------------------------- access


class TestAccess:
    def test_predict_panel_reads_the_heads_at_their_positions(self) -> None:
        fitted = _fit()
        tokens, _, arms = _panel()
        heads = fitted.predict_heads(tokens)
        passed = fitted.predict_heads(tokens, regimen_pass=arms[1])
        panel = fitted.predict_panel(tokens, arms, HORIZONS)
        times = range(1, NODES + 1)
        sigmoid = transformer_module._sigmoid
        for t in times:
            np.testing.assert_array_equal(
                panel.treatment[:, t - 1], sigmoid(heads.treatment[:, covariate_position(t)])
            )
            np.testing.assert_array_equal(
                panel.censoring[:, t - 1], sigmoid(heads.censoring[:, treatment_position(t)])
            )
            np.testing.assert_array_equal(
                panel.q_regimen[1, :, :, t - 1].T, sigmoid(passed.q[:, censoring_position(t), 1])
            )
            np.testing.assert_array_equal(
                panel.q_observed[:, :, :, t - 1],
                np.transpose(sigmoid(heads.q[:, censoring_position(t)]), (1, 2, 0)),
            )

    def test_build_module_returns_a_new_module_with_the_fitted_weights(self) -> None:
        fitted = _fit()
        tokens = _panel()[0]
        module = fitted.build_module()
        assert module is not fitted.build_module()
        with torch.no_grad():
            heads = module(fitted.to_tensor(tokens))
        np.testing.assert_allclose(
            heads.treatment.double().numpy(), fitted.predict_heads(tokens).treatment, rtol=1e-6
        )
        before = fitted.predict_heads(tokens).treatment
        with torch.no_grad():
            for parameter in module.parameters():
                parameter.add_(1.0)
        np.testing.assert_array_equal(fitted.predict_heads(tokens).treatment, before)

    def test_the_predict_batch_size_does_not_change_the_predictions(self) -> None:
        tokens = _panel()[0]
        whole = _fit().predict_heads(tokens)
        chunked = _fit(predict_batch_size=7).predict_heads(tokens)
        np.testing.assert_allclose(chunked.q, whole.q, rtol=1e-5, atol=1e-6)
        np.testing.assert_allclose(chunked.treatment, whole.treatment, rtol=1e-5, atol=1e-6)

    @pytest.mark.parametrize("size", [0, -3, 2.5])
    def test_a_bad_predict_batch_size_is_refused(self, size: Any) -> None:
        with pytest.raises((TypeError, ValueError), match="predict_batch_size"):
            _fit(predict_batch_size=size)

    def test_an_encoder_keeps_the_head_names(self) -> None:
        from cleverly.learners.torch import CausalEncoder, TDTransformerModule

        def factory(spec: JointSpec, generator: Any) -> Any:
            return TDTransformerModule(spec, generator, encoder=CausalEncoder(spec, generator))

        fitted = _fit(module=factory)
        assert {"q_head.weight", "treatment_head.weight", "censoring_head.weight"} <= set(
            fitted.state_
        )

    def test_the_optimizer_state_is_kept_on_request(self) -> None:
        with pytest.raises(AttributeError, match="keep_optimizer_state"):
            _ = _fit().optimizer_state_
        fitted = _fit(keep_optimizer_state=True, max_epochs=6, patience=6, batch_size=50)
        state = fitted.optimizer_state_
        tokens = _panel()[0]
        train_rows, _ = transformer_module.validation_split(
            tokens.n,
            0.2,
            np.random.default_rng(transformer_module.resolve_seed(0)),
            weights=np.ones(tokens.n),
        )
        steps = fitted.best_epoch_ * math.ceil(len(train_rows) / 50)
        assert all(int(entry["step"]) == steps for entry in state["state"].values())

    def test_a_cloudpickle_round_trip_keeps_the_hooks_and_the_predictions(self) -> None:
        cloudpickle = pytest.importorskip("cloudpickle")
        fitted = _fit(module=lambda spec, generator: _default_module(spec, generator))
        loaded = pickle.loads(cloudpickle.dumps(fitted))
        tokens = _panel()[0]
        np.testing.assert_array_equal(
            loaded.predict_heads(tokens).q, fitted.predict_heads(tokens).q
        )
        assert callable(loaded.module)


# ---------------------------------------------------------------------------- hooks


class TestHooks:
    @pytest.mark.parametrize(
        "hook", ["module", "optimizer", "lr_scheduler"], ids=["module", "optimizer", "scheduler"]
    )
    def test_a_live_object_is_refused_and_a_class_is_a_factory(self, hook: str) -> None:
        live = {
            "module": nn.Linear(2, 2),
            "optimizer": torch.optim.SGD(nn.Linear(2, 2).parameters(), lr=0.1),
            "lr_scheduler": torch.optim.lr_scheduler.StepLR(
                torch.optim.SGD(nn.Linear(2, 2).parameters(), lr=0.1), 1
            ),
        }[hook]
        with pytest.raises(TypeError):
            _ltmle(TDTransformer(**{hook: live}))
        with pytest.raises(TypeError):
            _fit(**{hook: live})
        if hook == "optimizer":
            assert _fit(optimizer=torch.optim.AdamW).n_epochs_ == 3

    def test_the_module_factory_runs_once_per_fold(self) -> None:
        calls: list[JointSpec] = []

        def factory(spec: JointSpec, generator: Any) -> Any:
            calls.append(spec)
            return _default_module(spec, generator)

        _ltmle(TDTransformer(**SMALL, module=factory)).fit(
            simulate(N, n_nodes=NODES, seed=2), **fit_kwargs(NODES)
        )
        assert len(calls) == 2
        assert calls[0].n_regimens == 2 and calls[0].n_horizons == 2

    def test_a_cached_module_is_refused_at_the_second_fold(self) -> None:
        cache: list[Any] = []

        def factory(spec: JointSpec, generator: Any) -> Any:
            if not cache:
                cache.append(_default_module(spec, generator))
            return cache[0]

        with pytest.raises(ValueError, match="new"):
            _ltmle(TDTransformer(**SMALL, module=factory)).fit(
                simulate(N, n_nodes=NODES, seed=2), **fit_kwargs(NODES)
            )

    def test_adamw_through_the_hook_is_the_default_fit(self) -> None:
        hooked = _fit(optimizer=functools.partial(torch.optim.AdamW, lr=1e-3, weight_decay=1e-4))
        assert _states_equal(hooked, _fit())

    def test_an_sgd_spy_steps_once_per_batch(self) -> None:
        steps: list[int] = []

        class Spy(torch.optim.SGD):
            def step(self, closure: Any = None) -> Any:
                steps.append(1)
                return super().step(closure)

        fitted = _fit(optimizer=functools.partial(Spy, lr=0.01), batch_size=50)
        tokens = _panel()[0]
        train_rows, _ = transformer_module.validation_split(
            tokens.n,
            0.2,
            np.random.default_rng(transformer_module.resolve_seed(0)),
            weights=np.ones(tokens.n),
        )
        assert len(steps) == fitted.n_epochs_ * math.ceil(len(train_rows) / 50)

    def test_train_fn_receives_the_fit_and_may_return_nothing(self) -> None:
        seen: dict[str, Any] = {}

        def loop(module: Any, data: Any, *, generator: Any) -> None:
            seen["data"], seen["generator"] = data, generator
            optimizer = torch.optim.SGD(module.parameters(), lr=0.01)
            optimizer.zero_grad()
            data.batch_loss(data.train_rows).backward()
            optimizer.step()

        tokens, followers, arms = _panel()
        weights = np.linspace(0.5, 1.5, tokens.n)
        fitted = TDTransformer(**SMALL, random_state=0, train_fn=loop).fit_panel(
            tokens, followers, arms, HORIZONS, weights
        )
        data = seen["data"]
        assert fitted.training_record is None and fitted.n_epochs_ is None
        np.testing.assert_allclose(data.weights.numpy(), weights, rtol=1e-6)
        assert len(data.train_rows) + len(data.validation_rows) == tokens.n
        assert data.settings["alpha"] == 1.0
        assert isinstance(seen["generator"], torch.Generator)

    def test_a_fold_whose_train_fn_returns_nothing_has_no_network_record(self) -> None:
        def loop(module: Any, data: Any, *, generator: Any) -> None:
            return None

        result = _ltmle(TDTransformer(**SMALL, train_fn=loop)).fit(
            simulate(N, n_nodes=NODES, seed=2), **fit_kwargs(NODES)
        )
        assert result.repeats[0].joint.networks == ()

    def test_a_train_fn_returning_the_wrong_type_is_refused(self) -> None:
        with pytest.raises(TypeError, match="TrainingRecord"):
            _fit(train_fn=lambda module, data, generator: "done")

    def test_train_fn_beside_an_optimizer_is_refused(self) -> None:
        with pytest.raises((TypeError, ValueError), match="train_fn"):
            _fit(train_fn=lambda module, data, generator: None, optimizer=torch.optim.SGD)


# ---------------------------------------------------------------------------- probe


class _Wrapped(nn.Module):
    """The default module with a change to its output, to drive the probe."""

    def __init__(self, spec: JointSpec, generator: Any, change: str) -> None:
        super().__init__()
        self.inner = _default_module(spec, generator)
        self.change = change

    def forward(self, batch: TokenBatch) -> JointHeads:
        heads = self.inner(batch)
        treatment = heads.treatment
        if self.change == "mask":
            treatment = treatment + batch.attention.float().sum(dim=-1)
        elif self.change == "rows":
            treatment = treatment + treatment.mean(dim=0, keepdim=True)
        elif self.change == "nan" and not self.training:
            treatment = treatment * float("nan")
        return JointHeads(heads.q, treatment, heads.censoring, heads.hidden)


class _Unmasked(nn.Module):
    """A body that ignores the mask it is handed."""

    def __init__(self, spec: JointSpec, generator: Any) -> None:
        super().__init__()
        from cleverly.learners.torch import CausalEncoder

        self.inner = CausalEncoder(spec, generator)

    def forward(self, x: Any, mask: Any = None, is_causal: bool = False) -> Any:
        return self.inner(x, mask=None)


class TestProbe:
    def test_an_encoder_that_ignores_the_mask_is_refused(self) -> None:
        from cleverly.learners.torch import TDTransformerModule

        def factory(spec: JointSpec, generator: Any) -> Any:
            return TDTransformerModule(spec, generator, encoder=_Unmasked(spec, generator))

        with pytest.raises(ValueError, match="moved when a later token or its mask changed"):
            _fit(module=factory)

    def test_a_module_that_reads_the_mask_is_refused(self) -> None:
        with pytest.raises(ValueError, match="moved when a later token or its mask changed"):
            _fit(module=functools.partial(_Wrapped, change="mask"))

    def test_a_module_that_mixes_units_is_refused(self) -> None:
        with pytest.raises(ValueError, match="different output when the other units"):
            _fit(module=functools.partial(_Wrapped, change="rows"))

    def test_a_non_finite_output_is_refused(self) -> None:
        with pytest.raises(ValueError, match="not finite"):
            _fit(module=functools.partial(_Wrapped, change="nan"))

    def test_the_probe_batch_holds_every_stratum(self) -> None:
        tokens, followers, _ = _panel()
        units = transformer_module._probe_units(
            torch, tokens, followers, torch.Generator().manual_seed(0)
        )
        assert len(units) == transformer_module.PROBE_UNITS
        strata = [
            tokens.event.any(axis=1),
            (tokens.at_risk & ~tokens.uncensored).any(axis=1),
            followers[0, :, -1],
            followers[1, :, -1],
        ]
        assert all(members.sum() >= 2 for members in strata)
        assert all(members[units].sum() >= 2 for members in strata)

    def test_the_unchanged_wrapper_passes(self) -> None:
        assert _fit(module=functools.partial(_Wrapped, change="none")).n_epochs_ == 3


# ---------------------------------------------------------------------------- read positions


class TestReadPositions:
    @pytest.mark.parametrize("node", [1, 2])
    def test_a_head_does_not_read_its_own_target(self, node: int) -> None:
        fitted = _fit()
        tokens = _panel()[0]
        rows = np.flatnonzero(tokens.visible[:, outcome_position(node)])[:20]
        before = fitted.predict_heads(tokens.subset(rows))
        late_outcome = tokens.subset(rows)
        late_outcome.values[:, outcome_position(node)] += 3.0
        late_treatment = tokens.subset(rows)
        late_treatment.values[:, treatment_position(node)] += 3.0
        outcome_moved = fitted.predict_heads(late_outcome)
        treatment_moved = fitted.predict_heads(late_treatment)
        # The sequential mean at C_t reads nothing of Y_t, and the treatment head at L_t
        # nothing of A_t.
        np.testing.assert_array_equal(
            outcome_moved.q[:, censoring_position(node)], before.q[:, censoring_position(node)]
        )
        np.testing.assert_array_equal(
            treatment_moved.treatment[:, covariate_position(node)],
            before.treatment[:, covariate_position(node)],
        )
        # Witness: read one token late, each head sees its own target.
        assert not np.allclose(
            outcome_moved.q[:, outcome_position(node)], before.q[:, outcome_position(node)]
        )
        assert not np.allclose(
            treatment_moved.treatment[:, treatment_position(node)],
            before.treatment[:, treatment_position(node)],
        )


# ---------------------------------------------------------------------------- the loss


class _Constant(nn.Module):
    """Every sequential-mean logit is one; the mechanism heads are zero."""

    def __init__(self, spec: JointSpec, generator: Any) -> None:
        super().__init__()
        self.spec = spec
        self.bias = nn.Parameter(torch.zeros(1))

    def forward(self, batch: TokenBatch) -> JointHeads:
        size, length = batch.values.shape[:2]
        spec = self.spec
        q = torch.ones((size, length, spec.n_regimens, spec.n_horizons)) + 0.0 * self.bias
        zeros = torch.zeros((size, length)) + 0.0 * self.bias
        return JointHeads(q, zeros, zeros)


def _loss_terms(learner: TDTransformer, *, counterfactual_is_observed: bool = False) -> Any:
    tokens, followers, arms = _panel()
    learner.centre_, learner.scale_ = transformer_module._token_scale(tokens, np.ones(tokens.n))
    spec = JointSpec(
        token_width=tokens.values.shape[2],
        n_tokens=tokens.values.shape[1],
        n_nodes=NODES,
        n_regimens=2,
        n_horizons=len(HORIZONS),
        d_model=8,
        n_heads=2,
        n_layers=1,
        d_ff=16,
    )
    tensors = list(learner._fit_tensors(torch, tokens, followers, arms))
    if counterfactual_is_observed:
        tensors[1] = tensors[0][:, None].expand_as(tensors[1]).clone()
    loss = learner.joint_loss(torch, spec, HORIZONS, tokens.survival, tokens.has_censoring)
    module = learner.module(spec, torch.Generator().manual_seed(0))
    with torch.no_grad():
        return loss(module, tensors).double().numpy()


class TestLoss:
    def test_the_targets_are_the_joint_construction(self) -> None:
        tokens, followers, _ = _panel()
        got = _loss_terms(TDTransformer(alpha=0.0, beta=0.0, module=_Constant))
        later = 1.0 / (1.0 + math.exp(-1.0))
        base = math.log1p(math.e)
        expected = np.zeros(tokens.n)
        for r in range(2):
            for horizon in HORIZONS:
                for t in range(1, horizon + 1):
                    event = tokens.event[:, t - 1]
                    target = event if t == horizon else event + (1.0 - event) * later
                    # BCE with logit 1 is log(1 + e) - target.
                    expected += np.where(followers[r, :, t - 1], base - target, 0.0)
        np.testing.assert_allclose(got, expected, rtol=1e-5, atol=1e-5)
        # Witnesses: units that follow no regimen carry no term, and some units differ in the
        # horizon seed from a recursion read one node late.
        silent = ~followers.any(axis=(0, 2))
        assert silent.any() and np.all(got[silent] == 0.0)
        assert np.any(
            followers[:, :, HORIZONS[0] - 1].any(axis=0) & (tokens.event[:, HORIZONS[0] - 1] == 0)
        )

    def test_the_mechanism_terms_read_the_units_at_risk(self) -> None:
        tokens = _panel()[0]
        got = _loss_terms(TDTransformer(alpha=1.0, beta=0.0, module=_Constant))
        rest = _loss_terms(TDTransformer(alpha=0.0, beta=0.0, module=_Constant))
        expected = math.log(2.0) * tokens.at_risk.sum(axis=1)
        np.testing.assert_allclose(got - rest, expected, rtol=1e-5, atol=1e-5)

    def test_the_target_reads_the_regimen_pass(self) -> None:
        learner = TDTransformer(**SMALL, alpha=0.0, beta=0.0, module=_default_module)
        right = _loss_terms(learner)
        wrong = _loss_terms(learner, counterfactual_is_observed=True)
        assert np.max(np.abs(right - wrong)) > 1e-4


# ---------------------------------------------------------------------------- fold isolation


def test_a_held_out_change_moves_no_fold_network(monkeypatch: pytest.MonkeyPatch) -> None:
    fits: list[tuple[np.ndarray, np.ndarray, dict[str, np.ndarray]]] = []
    original = joint_module._fit_fold

    def record(learner: Any, tokens: Any, followers: Any, arms: Any, *rest: Any) -> Any:
        fitted, predictions = original(learner, tokens, followers, arms, *rest)
        fits.append((rest[-2], rest[-1], fitted.state_))
        return fitted, predictions

    monkeypatch.setattr(joint_module, "_fit_fold", record)
    frame = simulate(N, n_nodes=NODES, seed=2)
    learner = TDTransformer(**SMALL, random_state=0)
    _ltmle(learner).fit(frame, **fit_kwargs(NODES))
    first = list(fits)
    held_out = first[0][1]
    moved = frame.copy()
    # Not a shift of every held-out row, which the per-token standardization would remove.
    noise = np.random.default_rng(0).normal(size=len(held_out))
    moved.loc[held_out, "L1"] = moved.loc[held_out, "L1"] + noise
    fits.clear()
    _ltmle(learner).fit(moved, **fit_kwargs(NODES))
    assert np.array_equal(fits[0][1], held_out)
    same = all(np.array_equal(first[0][2][k], fits[0][2][k]) for k in first[0][2])
    other = all(np.array_equal(first[1][2][k], fits[1][2][k]) for k in first[1][2])
    assert same
    assert not other


# ---------------------------------------------------------------------------- documentation


def test_the_user_guide_examples_run(tmp_path: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    """The fast tier has no PyTorch and skips the guide's torch blocks; this runs them."""
    from tests.unit.test_documentation_runtime import _run_document, shrunk

    namespace = _run_document(
        "docs/user-guide/methods-learners.md",
        tmp_path,
        monkeypatch,
        transform=shrunk,
        namespace_name="__doc_example__",
    )
    assert len(namespace["joint_fit"].repeats[0].joint.networks) == 2
    assert "own_fit" in namespace
