"""Exercise one property worker per declaration. A later cell can still always refuse."""

from __future__ import annotations

import inspect
from typing import Any

import pytest
from threadpoolctl import threadpool_limits

from tests.studies.evidence import replication, seeds
from tests.studies.evidence.registry import registered


class _Done(BaseException):
    """Leave the generator before dispatch or checkpoint writes."""


def pytest_generate_tests(metafunc: pytest.Metafunc) -> None:
    if "slug" in metafunc.fixturenames:
        metafunc.parametrize("slug", [r.slug for r in registered() if r.slug != "deep-ltmle-stack"])


def _minima(keys: Any, counts: Any) -> list[Any]:
    values = [counts(k) for k in keys]
    minima = [min(x for x in axis if x) for axis in zip(*values, strict=True)]
    for key, v in zip(keys, values, strict=True):
        if list(v) == minima:
            return [key]
    return [
        next(k for k, v in zip(keys, values, strict=True) if v[i] == m)
        for i, m in enumerate(minima)
    ]


def _select(slug: str, module: Any, keys: Any) -> list[Any]:
    if slug in ("learner-assessment-point", "learner-assessment-dose"):
        return [next(k for k in keys if k[0] == module.STATUS_FAMILY)]
    if slug in ("learner-assessment-families", "learner-assessment-longitudinal"):
        return [next(k for k in keys if k[0] == "direct")]
    if slug == "learned-rule-fold-covariance":
        cells = module.law.CELLS
        return _minima(keys, lambda k: (cells[k[0]].folds, cells[k[0]].clusters))
    if slug == "learned-rule-optimal-regret":
        return [min(keys, key=lambda k: module.law.CELLS[k[0]].sample.folds)]
    if slug == "learned-regimen-fold-covariance":
        return [min(keys, key=lambda k: module.study.CELLS[k[0]].folds)]
    if slug == "few-cluster-fold-variance":
        cells = module.study.CELL_BY_NAME
        return _minima(keys, lambda k: (cells[k[0]].folds, cells[k[0]].clusters))
    if slug == "clustered-site-composition":
        return [min(keys, key=lambda k: k[1].clusters)]
    if slug == "in-sample-design-width-clusters":
        return [min(keys, key=lambda k: module.law.DESIGNS[k[0]].clusters)]
    if slug == "clustered-in-sample-tmle":
        return [min(keys, key=lambda k: k[2])]
    if slug in {
        "few-cluster-floor-tmle",
        "few-cluster-floor-cross-fitted-ltmle",
        "few-cluster-floor-stacked",
        "few-cluster-arm-means",
        "few-cluster-arm-means-cross-fitted-ltmle",
        "few-cluster-adaptive-learners",
        "clustered-few-cluster-tmle",
        "few-cluster-cross-fitted-ltmle",
    }:
        return [min(keys, key=lambda k: k[1])]
    return [keys[0]]


def test_reversed_grid() -> None:
    grid = [(10, 30), (5, 40), (5, 30)]
    for keys in (grid, grid[::-1]):
        assert _minima(keys, tuple) == [(5, 30)]
    assert _minima(grid[:2], tuple) == [(5, 40), (10, 30)]
    assert _select("few-cluster-arm-means-cross-fitted-ltmle", None, [("a", 6), ("b", 4)]) == [
        ("b", 4)
    ]


def _exercise(slug: str, monkeypatch: pytest.MonkeyPatch) -> None:
    record = next(r for r in registered() if r.slug == slug)
    module = record.properties()
    # Isolate the smoke from both registered roots, including aliases of stream_seed.
    named = seeds.named_seed
    monkeypatch.setattr(
        seeds, "named_seed", lambda root, *labels: named(870113, "runner", slug, root, *labels)
    )
    monkeypatch.setitem(vars(record), "seed", 870114)
    monkeypatch.setitem(vars(record), "resampling_seed", 870115)
    if slug == "learned-rule-cvtmle":
        # Its declared suffixes belong to the registered seeds, which this smoke replaces.
        suffixes = module.law.seed_labels(record, module.PRIMARY_REPLICATES, module.PROPERTY_DRAWS)
        monkeypatch.setattr(module, "DECLARED_SUFFIXES", suffixes)
    if slug == "correlated-contrast-interval":
        from tests.studies import x334_driver as driver

        key = next(spec for spec in driver.cells(slug) if spec.family != "primary"), 0
        value = driver.timed(key, driver.smoke_seed(key))
        assert value[0][0] and driver.validate(value) is None
        return
    if slug == "learner-assessment-reassignment":
        arm = module.study.ARMS[0]
        assert module._reading_rows(arm.name, module.study.run_sample(arm, 0), arm.count)
        return
    if slug in {
        "few-cluster-point-estimands",
        "few-cluster-longitudinal-designs",
        "few-cluster-longitudinal-msm",
    }:
        study = module.study
        opts = {}
        if hasattr(study, "S_L3"):
            opts["spec"] = study.S_L3
            study = study.designs
        k = min(study.keys(**opts), key=lambda x: x[2])
        batch = study.key_rows(k, stream="property", replicates=1, **opts)
        assert len(batch) and not len(batch.attrs.get("lost", []))
        return
    fn = module.generate_property_rows
    kwargs = {
        k: 1 for k in ("cap", "budget", "replicates") if k in inspect.signature(fn).parameters
    }
    if "budget" in kwargs:
        kwargs.pop("replicates", None)
    if slug == "multi-arm-drtmle-foldwise":
        kwargs["budget"] = 2
    if not any(record.property_cells.values()):
        assert fn(n_jobs=1, **kwargs).empty
        if slug == "survival-ctmle":
            assert module._fit(next(iter(module.study.REPORTED_SCENARIOS)), 0)
        return
    if slug == "deep-ltmle-stack":
        assert len(fn(n_jobs=1, budget=1))
        return

    def one(keys: Any, fit_one: Any, **kw: Any) -> None:
        for k in _select(slug, module, keys):
            draw = kw.get("draw")
            result = fit_one(k, draw(k) if draw else None)
            assert len(result)
            if kw.get("validate"):
                assert kw["validate"](result) is None
        raise _Done

    with monkeypatch.context() as patch:
        patch.setattr(replication, "fit_replicates", one)
        with pytest.raises(_Done):
            fn(n_jobs=1, **kwargs)


def test_property_worker(slug: str, monkeypatch: pytest.MonkeyPatch) -> None:
    with threadpool_limits(limits=1), replication.checkpoints(None):
        _exercise(slug, monkeypatch)


@pytest.mark.torch
def test_deep_stack(monkeypatch: pytest.MonkeyPatch) -> None:
    from tests.unit._torch_support import import_torch

    import_torch()
    test_property_worker("deep-ltmle-stack", monkeypatch)


def test_four_clusters(monkeypatch: pytest.MonkeyPatch) -> None:
    from cleverly.learners import crossfit
    from tests.studies import few_cluster_arm_means_ltmle as study

    floor = crossfit.MIN_SINGLE_SPLIT_FOLDS
    for sizes in study.SIZE_LAWS:
        for j in (4, 5):
            drawn = study.draw(sizes, j, 870116 + j)
            rows = study.fit_rows(sizes, j, 0, drawn, budget=1)
            assert len(rows) == 15
            assert floor == crossfit.MIN_SINGLE_SPLIT_FOLDS

    def fail(*args: Any) -> None:
        raise RuntimeError("injected")

    monkeypatch.setattr(study.source, "subject", fail)
    with pytest.raises(RuntimeError, match="injected"):
        study.fit_estimates(drawn[0], 4)
    assert floor == crossfit.MIN_SINGLE_SPLIT_FOLDS
