"""Treatment preflight and weighted ensemble regression checks."""

from typing import Any

import numpy as np
import pytest
from sklearn import config_context, get_config
from sklearn.base import clone
from sklearn.model_selection import StratifiedKFold

from cleverly.learners.library import default_library
from cleverly.learners.super_learner import SuperLearner


def _scores(model: Any) -> dict[Any, Any]:
    scores = model[-1].scores_
    return scores if isinstance(scores, dict) else {None: scores}


@pytest.mark.parametrize("create", [False, True])
@pytest.mark.parametrize("fit", [False, True])
@pytest.mark.parametrize("task", ["classification", "regression"])
def test_generated_weighted_lasso(create: bool, fit: bool, task: Any) -> None:
    rng = np.random.default_rng(7139)
    x = rng.normal(size=(180, 3))
    held = rng.normal(size=(20, 3))
    w = np.linspace(0.3, 1.7, len(x))
    y = x[:, 0] + rng.normal(size=len(x))
    binary = task == "classification"
    if binary:
        y = (y > 0).astype(float)
    with config_context(enable_metadata_routing=create):
        library = default_library(task, random_state=12)
        lasso = dict(library)["lasso"]
        if binary:
            other = dict(default_library(task, random_state=12))["lasso"]
            assert lasso[-1].scoring is not other[-1].scoring
        assert get_config()["enable_metadata_routing"] is create
    with config_context(enable_metadata_routing=False):
        direct = clone(lasso)
        if binary:
            direct.set_params(model__scoring="neg_log_loss")
            for _, val in StratifiedKFold(5).split(x, y):
                assert np.ptp(w[val]) > 0
        direct.fit(x, y, model__sample_weight=w)
    with config_context(enable_metadata_routing=fit):
        standalone = clone(lasso).fit(
            x, y, **{"sample_weight" if fit else "model__sample_weight": w}
        )
        ensemble = SuperLearner(
            library=library, task=task, n_folds=2, random_state=12, n_jobs=1
        ).fit(x, y, w)
        retained = dict(zip(ensemble.learner_names_, ensemble.fitted_learners_, strict=True))[
            "lasso"
        ]
        for model in (standalone, retained):
            np.testing.assert_allclose(model[0].mean_, x.mean(axis=0))
            predict = "predict_proba" if binary else "predict"
            np.testing.assert_allclose(
                getattr(model, predict)(held),
                getattr(direct, predict)(held),
                atol=1e-10,
                rtol=1e-10,
            )
            if binary:
                assert _scores(model).keys() == _scores(direct).keys()
                for key, scores in _scores(model).items():
                    assert np.all(np.isfinite(scores))
                    np.testing.assert_allclose(scores, _scores(direct)[key], atol=1e-10, rtol=1e-10)
        if fit and binary:
            wrong = clone(lasso)
            wrong[-1].scoring.set_score_request(sample_weight=False)
            wrong.fit(x, y, sample_weight=w)
            assert any(
                np.max(np.abs(scores - _scores(direct)[key])) > 1e-5
                for key, scores in _scores(wrong).items()
            )
