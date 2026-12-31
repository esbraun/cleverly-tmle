"""The Deep LTMLE joint learner ``TDTransformer``: its hooks, its probe and its loss.

Each test fits a small network on a small panel.  The loss tests compare the training loss with
a hand computation of the joint construction's targets, and each deliberate mutation of a part
that can vanish at the truth (the followers mask, the horizon seed, the regimen pass, the head
read positions) has a witness that moves when that part is wrong.
"""

from __future__ import annotations

import copy
import dataclasses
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


class TestKeeping:
    @pytest.mark.parametrize("jobs", [1, 2])
    def test_each_fold_network_is_kept_under_the_fold_it_held_out(self, jobs: int) -> None:
        frame = simulate(N, n_nodes=NODES, seed=2)
        learner = TDTransformer(**SMALL, random_state=0)
        kept, plain = (
            _ltmle(learner, keep_learners=keep, n_jobs=jobs).fit(frame, **fit_kwargs(NODES))
            for keep in (True, False)
        )
        for name, estimate in kept.estimates.items():
            assert estimate.psi == plain.estimates[name].psi
        networks = kept.repeats[0].fitted_learners["joint"]
        assert networks.role == "joint_learner"
        assert sorted(networks) == [0, 1]
        # Fold k's network is the one trained without fold k: a label swap fails here.
        tokens, followers, arms = _panel()
        assignment = np.asarray(networks.folds.assignment)
        for fold in (0, 1):
            train = np.flatnonzero(assignment != fold)
            refit = learner.fit_panel(
                tokens.subset(train), followers[:, train], arms[:, train], HORIZONS
            )
            assert _states_equal(networks[fold], refit)
        assert not _states_equal(networks[0], networks[1])

    def test_a_one_fold_fit_keeps_its_network_as_fold_zero(self) -> None:
        frame = simulate(N, n_nodes=NODES, seed=2)
        learner = TDTransformer(**SMALL, random_state=0)
        result = LTMLE(
            REGIMENS, n_folds=1, horizons=HORIZONS, joint_learner=learner, keep_learners=True
        ).fit(frame, **fit_kwargs(NODES))
        assert list(result.repeats[0].fitted_learners["joint"]) == [0]


# ---------------------------------------------------------------------------- ensembles


class TestEnsemble:
    def test_one_network_is_the_single_fit(self) -> None:
        single, one = _fit(), _fit(n_networks=1)
        assert one.members_ == ()
        assert _states_equal(single, one)

    def test_the_heads_are_the_members_mean_logits(self) -> None:
        tokens, _, arms = _panel()
        fitted = _fit(n_networks=3)
        assert len(fitted.members_) == 2
        member_zero = _fit()
        # Member 0 is the single fit with the fit's own seed, and every member differs.
        assert _states_equal(member_zero, fitted)
        states = [fitted, *fitted.members_]
        assert not any(_states_equal(a, b) for i, a in enumerate(states) for b in states[i + 1 :])
        for regimen_pass in (None, arms[1]):
            got = fitted.predict_heads(tokens, regimen_pass=regimen_pass)
            parts = [member_zero.predict_heads(tokens, regimen_pass=regimen_pass)] + [
                m.predict_heads(tokens, regimen_pass=regimen_pass) for m in fitted.members_
            ]
            for name in ("q", "treatment", "censoring"):
                np.testing.assert_allclose(
                    getattr(got, name),
                    np.mean([getattr(p, name) for p in parts], axis=0),
                    rtol=0,
                    atol=1e-12,
                )
            # Witness: the ensemble differs from member 0 alone.
            assert np.max(np.abs(got.q - parts[0].q)) > 1e-6

    def test_members_share_the_validation_split_and_repeat(self) -> None:
        first, second = _fit(n_networks=2), _fit(n_networks=2)
        assert _states_equal(first.members_[0], second.members_[0])
        member = first.members_[0]
        assert member._split_seed == transformer_module.resolve_seed(0)
        assert member.random_state != first.random_state

    def test_every_member_trains_and_validates_on_the_same_rows(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        splits: list[tuple[np.ndarray, np.ndarray]] = []
        original = transformer_module.validation_split

        def spy(*args: Any, **kwargs: Any) -> Any:
            out = original(*args, **kwargs)
            splits.append(out)
            return out

        monkeypatch.setattr(transformer_module, "validation_split", spy)
        _fit(n_networks=3)
        assert len(splits) == 3
        for train, validation in splits[1:]:
            np.testing.assert_array_equal(train, splits[0][0])
            np.testing.assert_array_equal(validation, splits[0][1])

    def test_the_built_module_averages_the_members(self) -> None:
        tokens, _, _ = _panel()
        fitted = _fit(n_networks=2)
        module = fitted.build_module()
        with torch.no_grad():
            heads = module(fitted.to_tensor(tokens))
        expected = fitted.predict_heads(tokens)
        for name in ("q", "treatment", "censoring"):
            np.testing.assert_allclose(
                getattr(heads, name).double().numpy(), getattr(expected, name), atol=1e-5
            )
        alone = fitted._member_module()
        with torch.no_grad():
            single = alone(fitted.to_tensor(tokens))
        assert float((heads.q - single.q).abs().max()) > 1e-6

    def test_a_pickled_ensemble_predicts_the_same_heads(self) -> None:
        tokens, _, arms = _panel()
        fitted = _fit(n_networks=2)
        loaded = pickle.loads(pickle.dumps(fitted))
        np.testing.assert_array_equal(
            loaded.predict_panel(tokens, arms, HORIZONS).q_regimen,
            fitted.predict_panel(tokens, arms, HORIZONS).q_regimen,
        )

    def test_an_ltmle_fit_records_every_member(self) -> None:
        result = _ltmle(TDTransformer(**SMALL, random_state=0, n_networks=2)).fit(
            simulate(N, n_nodes=NODES, seed=2), **fit_kwargs(NODES)
        )
        networks = result.repeats[0].joint.networks
        assert [(n.fold, n.member) for n in networks] == [(1, 0), (1, 1), (2, 0), (2, 1)]

    def test_n_networks_below_one_is_refused(self) -> None:
        with pytest.raises(ValueError, match="n_networks must be at least 1"):
            _fit(n_networks=0)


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

    def test_the_predict_batch_size_does_not_change_the_regimen_pass(self) -> None:
        tokens, _, arms = _panel()
        # Arms that differ by unit, so a chunk that read another chunk's arms would show.
        rng = np.random.default_rng(3)
        arms = rng.integers(0, 2, arms.shape).astype(float)
        whole = _fit().predict_panel(tokens, arms, HORIZONS)
        chunked = _fit(predict_batch_size=7).predict_panel(tokens, arms, HORIZONS)
        for name in ("q_regimen", "treatment_regimen", "censoring_regimen", "q_observed"):
            np.testing.assert_allclose(
                getattr(chunked, name), getattr(whole, name), rtol=1e-5, atol=1e-6
            )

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

    def test_predictions_come_from_the_stored_weights(self) -> None:
        cloudpickle = pytest.importorskip("cloudpickle")
        tokens, _, arms = _panel()
        fitted = _fit(module=_NonPersistent)
        loaded = pickle.loads(cloudpickle.dumps(fitted))
        np.testing.assert_array_equal(
            fitted.predict_panel(tokens, arms, HORIZONS).q_regimen,
            loaded.predict_panel(tokens, arms, HORIZONS).q_regimen,
        )
        # Witness: the trained module itself carries the moved buffer.
        assert float(fitted.build_module().shift) == 0.0

    def test_the_regimen_pass_differs_from_the_observed_pass_on_deviators(self) -> None:
        fitted = _fit()
        tokens, _, arms = _panel()
        panel = fitted.predict_panel(tokens, arms, HORIZONS)
        node = 2
        deviates = (tokens.treatment[:, node - 1] != arms[1][:, node - 1]) & tokens.at_risk[
            :, node - 1
        ]
        follows = _panel()[1][1, :, node - 1]
        regimen, observed = panel.q_regimen[1, :, :, node - 1], panel.q_observed[1, :, :, node - 1]
        assert deviates.any() and follows.any()
        assert np.all(np.abs(regimen[:, deviates] - observed[:, deviates]).max(axis=0) > 0.0)
        np.testing.assert_allclose(regimen[:, follows], observed[:, follows], rtol=1e-6)

    def test_an_unseeded_fit_leaves_numpy_global_state(self) -> None:
        state = np.random.get_state()[1].copy()  # noqa: NPY002
        first = _fit(random_state=None)
        assert np.array_equal(state, np.random.get_state()[1])  # noqa: NPY002
        assert not _states_equal(first, _fit(random_state=None))

    def test_a_cloudpickle_round_trip_keeps_the_hooks_and_the_predictions(self) -> None:
        cloudpickle = pytest.importorskip("cloudpickle")
        fitted = _fit(module=lambda spec, generator: _default_module(spec, generator))
        loaded = pickle.loads(cloudpickle.dumps(fitted))
        tokens = _panel()[0]
        np.testing.assert_array_equal(
            loaded.predict_heads(tokens).q, fitted.predict_heads(tokens).q
        )
        assert callable(loaded.module)

    def test_a_shallow_copy_keeps_the_hooks(self) -> None:
        learner = TDTransformer(**SMALL, module=_default_module)
        twin = copy.copy(learner)
        assert twin.module is _default_module
        assert twin.get_params() == learner.get_params()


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

    def test_the_module_factory_trains_once_and_rebuilds_once_per_fold(self) -> None:
        calls: list[JointSpec] = []
        built: list[Any] = []

        def factory(spec: JointSpec, generator: Any) -> Any:
            calls.append(spec)
            built.append(_default_module(spec, generator))
            return built[-1]

        _ltmle(TDTransformer(**SMALL, module=factory)).fit(
            simulate(N, n_nodes=NODES, seed=2), **fit_kwargs(NODES)
        )
        # Each fold builds one module to train and one to load the stored weights into, which
        # the probe and the predictions read.
        assert len(calls) == 4
        assert len({id(module) for module in built}) == 4
        assert calls[0].n_regimens == 2 and calls[0].n_horizons == 2

    def test_a_result_keeps_its_own_learner_and_the_hook_itself(self) -> None:
        learner = TDTransformer(**SMALL, module=_default_module)
        result = _ltmle(learner).fit(simulate(N, n_nodes=NODES, seed=2), **fit_kwargs(NODES))
        learner.d_model, learner.module = 16, None
        kept = result.estimator.joint_learner
        assert kept is not learner
        assert kept.d_model == SMALL["d_model"] and kept.module is _default_module

    def test_a_factory_that_changes_the_architecture_is_named(self) -> None:
        calls: list[int] = []

        def factory(spec: JointSpec, generator: Any) -> Any:
            calls.append(1)
            wider = dataclasses.replace(spec, d_ff=spec.d_ff * (1 + len(calls)))
            return _default_module(wider, generator)

        with pytest.raises(RuntimeError, match="must build the same architecture"):
            _fit(module=factory)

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


class _RegimenPassLeak(nn.Module):
    """Reads later tokens only when every unit of a batch has one first treatment token.

    That holds on a static regimen's pass and on no observed batch of this panel, so only the
    probe's regimen passes can see the leak.  It reaches no position before the first
    censoring token, whose read the probe makes after redrawing the first treatment token.
    """

    def __init__(self, spec: JointSpec, generator: Any) -> None:
        super().__init__()
        self.inner = _default_module(spec, generator)

    def forward(self, batch: TokenBatch) -> JointHeads:
        heads = self.inner(batch)
        values = batch.values
        first = values[:, treatment_position(1), 0]
        if values.shape[0] < 2 or bool((first != first[0]).any()):
            return heads
        total = values.sum(dim=-1)
        later = total.flip(1).cumsum(1).flip(1) - total
        later = torch.where(torch.arange(values.shape[1]) >= censoring_position(1), later, 0.0)
        q = heads.q + 0.1 * later[..., None, None]
        return JointHeads(q, heads.treatment, heads.censoring, heads.hidden)


class _ReadsPaddedTokens(nn.Module):
    """Shifts every output when any unit of the batch holds a value at a masked token.

    A panel's own batches hold zeros there, a unit alone or with the others included, so
    only a batch with replaced units shows the shift: the permuted-batch check's case.
    """

    def __init__(self, spec: JointSpec, generator: Any) -> None:
        super().__init__()
        self.inner = _default_module(spec, generator)

    def forward(self, batch: TokenBatch) -> JointHeads:
        heads = self.inner(batch)
        length = batch.values.shape[1]
        # Entry (s, k): key k, at or before s, is masked from query s and holds a value.  The
        # causality probe changes neither the values nor the mask at or before s.
        earlier = torch.ones((length, length), dtype=torch.bool).tril()
        held = batch.values.abs().sum(dim=-1) > 0
        filled = (held[:, None, :] & ~batch.attention & earlier[None]).any(dim=(0, 2))
        q = heads.q + filled.float()[None, :, None, None]
        return JointHeads(q, heads.treatment, heads.censoring, heads.hidden)


class _NonPersistent(nn.Module):
    """The default module plus a buffer outside ``state_dict`` that training moves."""

    def __init__(self, spec: JointSpec, generator: Any) -> None:
        super().__init__()
        self.inner = _default_module(spec, generator)
        self.register_buffer("shift", torch.zeros(()), persistent=False)

    def forward(self, batch: TokenBatch) -> JointHeads:
        heads = self.inner(batch)
        if self.training:
            with torch.no_grad():
                self.shift += 0.01
        return JointHeads(heads.q + self.shift, heads.treatment, heads.censoring, heads.hidden)


class TestProbe:
    def test_a_leak_seen_only_on_the_regimen_pass_is_refused(self) -> None:
        with pytest.raises(ValueError, match="moved when a later token or its mask changed"):
            _fit(module=_RegimenPassLeak)

    def test_a_module_that_reads_replaced_units_is_refused(self) -> None:
        with pytest.raises(ValueError, match="different output when the other units"):
            _fit(module=_ReadsPaddedTokens)

    @pytest.mark.parametrize("seed", range(12))
    def test_a_lone_masked_unit_is_replaced_under_every_permutation(
        self, seed: int, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # One probe unit with a masked token among fifteen without: a single permuted batch
        # replaces it only about half the time, so `_ReadsPaddedTokens` would pass that often.
        tokens, _, _ = _panel()
        # The module shifts the outputs after a masked token, so the unit's first masked token
        # must come before its last one.
        early = (~tokens.visible[:, :-1]).any(axis=1)
        masked = (~tokens.visible).any(axis=1)
        units = np.sort(np.r_[np.flatnonzero(early)[:1], np.flatnonzero(~masked)[:15]])
        learner = _fit()
        probe = tokens.subset(units)
        types_, nodes = transformer_module.token_layout(probe.n_nodes)
        values = torch.as_tensor(
            learner._standardized(probe.padded(), probe.visible), dtype=torch.float32
        )
        attention = torch.as_tensor(
            transformer_module.attention_mask(probe.visible), dtype=torch.bool
        )
        generator = torch.Generator().manual_seed(seed)
        module = _ReadsPaddedTokens(learner.spec_, generator).eval()
        args = (torch.as_tensor(types_), torch.as_tensor(nodes), attention, units, generator)
        # Unset memory can hold any value. A NaN there once hid the leak of another unit.
        monkeypatch.setattr(
            torch, "empty_like", lambda like, **kwargs: torch.full_like(like, np.nan, **kwargs)
        )
        with torch.no_grad(), pytest.raises(ValueError, match="different output when the other"):
            transformer_module._row_independence(torch, module, values, *args)

    def test_masked_units_reach_the_probe_batch(self) -> None:
        tokens, followers, _ = _panel()
        masked = np.flatnonzero((~tokens.visible[:, :-1]).any(axis=1))
        rare = dataclasses.replace(
            tokens, visible=tokens.visible | ~np.isin(np.arange(tokens.n), masked[:3])[:, None]
        )
        units = transformer_module._probe_units(
            torch, rare, np.arange(rare.n), followers, torch.Generator().manual_seed(0)
        )
        assert np.isin(units, masked[:3]).sum() >= 2

    def test_rare_strata_reach_the_probe_batch(self) -> None:
        tokens, followers, _ = _panel()
        rng = np.random.default_rng(0)
        events = rng.choice(np.flatnonzero(tokens.event.any(axis=1)), 3, replace=False)
        censored_rows = np.flatnonzero((tokens.at_risk & ~tokens.uncensored).any(axis=1))
        censored = rng.choice(censored_rows, 3, replace=False)
        event = np.zeros_like(tokens.event)
        event[events] = tokens.event[events]
        uncensored = np.ones_like(tokens.uncensored)
        uncensored[censored] = tokens.uncensored[censored]
        rare = dataclasses.replace(tokens, event=event, uncensored=uncensored)
        units = transformer_module._probe_units(
            torch, rare, np.arange(rare.n), followers, torch.Generator().manual_seed(0)
        )
        assert np.isin(units, events).sum() >= 2
        assert np.isin(units, censored).sum() >= 2
        # Witness: 16 units drawn at random from 400 almost never hold two of three.
        assert len(units) == transformer_module.PROBE_UNITS < tokens.n / 20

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
            torch, tokens, np.arange(tokens.n), followers, torch.Generator().manual_seed(0)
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
        # The node's scalar block holds its treatment, censoring and outcome tokens' values.
        late_outcome.scalars[:, 3 * (node - 1) + 2] += 3.0
        late_treatment = tokens.subset(rows)
        late_treatment.scalars[:, 3 * (node - 1)] += 3.0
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


class _Positional(nn.Module):
    """Logits that depend only on the token position, so a read one token late is visible.

    The sequential-mean logit at position ``s`` is ``s / 10``, the treatment logit
    ``-s / 7`` and the censoring logit ``s / 13``, the same for every unit and pass.
    """

    def __init__(self, spec: JointSpec, generator: Any) -> None:
        super().__init__()
        self.spec = spec
        self.bias = nn.Parameter(torch.zeros(1))

    def forward(self, batch: TokenBatch) -> JointHeads:
        size, length = batch.values.shape[:2]
        spec = self.spec
        position = torch.arange(length, dtype=torch.float32)[None, :].expand(size, length)
        q = (position / 10.0)[..., None, None].expand(
            size, length, spec.n_regimens, spec.n_horizons
        ) + 0.0 * self.bias
        return JointHeads(q, -position / 7.0 + 0.0 * self.bias, position / 13.0 + 0.0 * self.bias)


def _spec(tokens: Any) -> JointSpec:
    return JointSpec(
        token_width=tokens.token_width,
        n_tokens=tokens.length,
        n_nodes=NODES,
        n_regimens=2,
        n_horizons=len(HORIZONS),
        d_model=8,
        n_heads=2,
        n_layers=1,
        d_ff=16,
    )


def _tensors(learner: TDTransformer, counterfactual: Any = None) -> list[Any]:
    """The training tensors; ``counterfactual(tokens, arms)`` replaces the regimen pass."""
    tokens, followers, arms = _panel()
    learner.centre_, learner.scale_ = transformer_module._token_scale(tokens, np.ones(tokens.n))
    every = np.arange(tokens.n)
    tensors = learner._fit_batches(torch, tokens, every, followers, arms)(every)
    if counterfactual is not None:
        passes = [
            learner._standardized(counterfactual(tokens, arms[r]), tokens.visible)
            for r in range(arms.shape[0])
        ]
        tensors[1] = torch.as_tensor(np.stack(passes, axis=1), dtype=torch.float32)
    return tensors


def _loss_terms(learner: TDTransformer, counterfactual: Any = None) -> Any:
    tokens = _panel()[0]
    spec = _spec(tokens)
    tensors = _tensors(learner, counterfactual)
    loss = learner.joint_loss(torch, spec, HORIZONS, tokens.survival, tokens.has_censoring)
    module = learner.module(spec, torch.Generator().manual_seed(0))
    with torch.no_grad():
        return loss(module, tensors).double().numpy()


def _softplus(x: float) -> float:
    return math.log1p(math.exp(x))


def _only_arms(tokens: Any, arms: np.ndarray) -> np.ndarray:
    """The regimen pass with only the treatment tokens set to the arms."""
    values = tokens.padded()
    for t in range(1, NODES + 1):
        values[:, treatment_position(t), 0] = arms[:, t - 1]
    return values


def _only_observed(tokens: Any, arms: np.ndarray) -> np.ndarray:
    """The regimen pass with only the censoring tokens set to "still observed"."""
    values = tokens.padded()
    for t in range(1, NODES + 1):
        values[:, censoring_position(t), 0] = 1.0
    return values


class TestLoss:
    def test_every_term_reads_its_head_at_its_position(self) -> None:
        tokens, followers, _ = _panel()
        got = _loss_terms(TDTransformer(alpha=1.0, beta=1.0, module=_Positional))

        def q_logit(t: int) -> float:
            return censoring_position(t) / 10.0

        def bce(logit: float, target: np.ndarray) -> np.ndarray:
            # Binary cross-entropy with logits: log(1 + e^x) - x z.
            return _softplus(logit) - logit * np.asarray(target, dtype=float)

        expected = np.zeros(tokens.n)
        for r in range(2):
            for horizon in HORIZONS:
                for t in range(1, horizon + 1):
                    event = tokens.event[:, t - 1]
                    if t == horizon:
                        target = event
                    else:
                        later = 1.0 / (1.0 + math.exp(-q_logit(t + 1)))
                        target = event + (1.0 - event) * later
                    expected += np.where(followers[r, :, t - 1], bce(q_logit(t), target), 0.0)
        for t in range(1, NODES + 1):
            at_risk = tokens.at_risk[:, t - 1]
            treated = bce(-covariate_position(t) / 7.0, tokens.treatment[:, t - 1])
            censored = bce(treatment_position(t) / 13.0, 1.0 - tokens.uncensored[:, t - 1])
            expected += np.where(at_risk, treated + censored, 0.0)
        np.testing.assert_allclose(got, expected, rtol=1e-5, atol=1e-5)
        # Witnesses: units that are never at risk carry no term; units that follow a regimen
        # with no event at the first horizon read the network's next node, not the seed.
        assert np.any(
            followers[:, :, HORIZONS[0] - 1].any(axis=0) & (tokens.event[:, HORIZONS[0] - 1] == 0)
        )
        assert tokens.at_risk.all(axis=1).any() and (~tokens.uncensored & tokens.at_risk).any()

    def test_td_lambda_reaches_the_sequential_mean_terms(self) -> None:
        # td_lambda=0 is the default loss bit for bit; td_lambda=1 moves the terms of followers
        # whose later outcome differs from the network's next head, so the switch is wired.
        default = _loss_terms(TDTransformer(alpha=0.0, beta=0.0, module=_Positional))
        zero = _loss_terms(TDTransformer(alpha=0.0, beta=0.0, td_lambda=0.0, module=_Positional))
        full = _loss_terms(TDTransformer(alpha=0.0, beta=0.0, td_lambda=1.0, module=_Positional))
        np.testing.assert_array_equal(default, zero)
        assert np.max(np.abs(full - default)) > 1e-4

    def test_units_that_follow_no_regimen_carry_no_sequential_mean_term(self) -> None:
        followers = _panel()[1]
        got = _loss_terms(TDTransformer(alpha=0.0, beta=0.0, module=_Positional))
        silent = ~followers.any(axis=(0, 2))
        assert silent.any() and np.all(got[silent] == 0.0)
        assert np.all(got[~silent] > 0.0)

    def test_the_regimen_pass_sets_each_treatment_and_censoring_token(self) -> None:
        tokens, _, arms = _panel()
        for r in range(arms.shape[0]):
            full = transformer_module.regimen_values(tokens, arms[r])
            both = _only_observed(tokens, arms[r])
            for t in range(1, NODES + 1):
                both[:, treatment_position(t), 0] = arms[r][:, t - 1]
            np.testing.assert_array_equal(full, both)
            # Witnesses: each half alone differs on visible tokens, so neither overwrite is
            # idle on this panel.
            for half in (_only_arms(tokens, arms[r]), _only_observed(tokens, arms[r])):
                gap = np.abs(full - half)[tokens.visible]
                assert gap.max() > 0.0

    @pytest.mark.parametrize("half", ["arms only", "observed only"])
    def test_the_target_reads_both_overwrites(self, half: str) -> None:
        # A regimen pass that keeps the observed censoring tokens, or the observed treatment
        # tokens, changes the targets of the followers whose next token it leaves wrong.
        partial = _only_arms if half == "arms only" else _only_observed
        learner = TDTransformer(**SMALL, alpha=0.0, beta=0.0, module=_default_module)
        right = _loss_terms(learner)
        wrong = _loss_terms(learner, counterfactual=partial)
        assert np.max(np.abs(right - wrong)) > 1e-4

    def test_the_target_is_detached(self) -> None:
        tokens = _panel()[0]
        learner = TDTransformer(**SMALL, alpha=0.0, beta=0.0, module=_default_module)
        spec = _spec(tokens)
        tensors = _tensors(learner)
        loss = learner.joint_loss(torch, spec, HORIZONS, tokens.survival, tokens.has_censoring)
        live = _default_module(spec, torch.Generator().manual_seed(0))
        frozen = _default_module(spec, torch.Generator().manual_seed(0))
        for parameter in frozen.parameters():
            parameter.requires_grad_(False)

        class Split(nn.Module):
            """The live module on the observed pass, a frozen copy on the regimen passes."""

            def __init__(self) -> None:
                super().__init__()
                self.live = live

            def forward(self, batch: TokenBatch) -> JointHeads:
                return (live if batch.values is tensors[0] else frozen)(batch)

        def gradients(module: Any) -> list[Any]:
            live.zero_grad()
            loss(module, tensors).sum().backward()
            return [
                torch.zeros_like(p) if p.grad is None else p.grad.clone() for p in live.parameters()
            ]

        constant = gradients(Split())
        actual = gradients(live)
        # The two backward passes sum the same float32 terms in an order the thread pool
        # chooses, so they agree to float32 rounding (CI saw 9.5e-7 on a 0.07 gradient). A
        # target that was not detached would add its own gradient, of the size of the
        # gradient itself, which these tolerances still reject by orders of magnitude.
        scale = max(float(g.abs().max()) for g in actual)
        assert scale > 0.0
        for left, right in zip(actual, constant, strict=True):
            torch.testing.assert_close(left, right, rtol=1e-4, atol=1e-5 * scale)

    def test_the_target_reads_the_regimen_pass(self) -> None:
        learner = TDTransformer(**SMALL, alpha=0.0, beta=0.0, module=_default_module)
        right = _loss_terms(learner)
        wrong = _loss_terms(learner, counterfactual=lambda tokens, arms: tokens.padded())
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


def test_simulated_confounding_refits_the_networks(monkeypatch: pytest.MonkeyPatch) -> None:
    from cleverly.datasets import make_longitudinal
    from cleverly.sensitivity import ConfounderStrengthGrid, simulated_confounding

    frame, _ = make_longitudinal(n=600, seed=4)
    frame = frame[(frame.C1 == 1) & (frame.C2 == 1)].drop(columns=["C1", "C2", "L2"])
    frame = frame.reset_index(drop=True)
    columns = {
        "outcome": "Y",
        "treatment": ["A1", "A2"],
        "baseline": ["W1", "W2"],
        "time_varying": [[], []],
    }
    calls: list[int] = []
    original = joint_module.fit_networks

    def counted(*args: Any, **kwargs: Any) -> Any:
        calls.append(1)
        return original(*args, **kwargs)

    monkeypatch.setattr(joint_module, "fit_networks", counted)
    result = LTMLE(
        REGIMENS, n_folds=2, joint_learner=TDTransformer(**SMALL, random_state=0), random_state=7
    ).fit(frame, **columns)
    name = "ate_regimen[never vs always]"
    fitted = len(calls)
    grid = ConfounderStrengthGrid(treatment=(0.0, 0.2), outcome=(0.0,))
    sweep = simulated_confounding(result, name, grid=grid, random_state=4)
    zero = [cell for cell in sweep.cells if not np.any(cell.treatment_strength)]
    moved = [cell for cell in sweep.cells if np.any(cell.treatment_strength)]
    # The zero cell reproduces the fit, and the non-zero cell refits a network on its data.
    assert [cell.estimate for cell in zero] == [result.estimates[name].psi]
    assert len(moved) == 1 and moved[0].estimate != result.estimates[name].psi
    assert len(calls) > fitted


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
    repeat = namespace["joint_fit"].repeats[0]
    assert len(repeat.joint.networks) == repeat.folds.n_folds
    assert "own_fit" in namespace
