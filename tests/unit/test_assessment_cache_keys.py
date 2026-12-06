"""Different argument objects give different assessment cache keys (X89 plan 6.7).

``_assessment_cache`` keys an operation's arguments by ``repr`` unless the object names its
content through ``_cache_token``. A fitted result's repr is a rounded one-line summary, so two
different results can share it; their keys must still differ.
"""

from __future__ import annotations

import dataclasses
import warnings
from collections.abc import Mapping
from typing import Any

import pytest

from cleverly._assessment_cache import _cache_key
from cleverly.validation._refute_checkpoint import config_key
from tests.unit.summary_fixtures.point_tmle import canonical, single_ate


def _key(value: Any) -> str:
    return _cache_key("operation", (value,), {})


def _nudged(result: Any) -> Any:
    """The same result with one estimate moved below the printed precision."""
    estimates = dict(result.estimates)
    estimates["ate"] = dataclasses.replace(estimates["ate"], psi=estimates["ate"].psi + 1e-9)
    return dataclasses.replace(result, estimates=estimates)


def test_two_results_with_one_repr_key_apart() -> None:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        result = single_ate()
    other = _nudged(result)
    assert repr(other) == repr(result)
    assert _key(other) != _key(result)
    assert _key(result) == _key(result)


def test_two_estimates_with_one_repr_key_apart() -> None:
    estimate = canonical().estimates["ate"]
    other = dataclasses.replace(estimate, influence_curve=estimate.influence_curve + 1e-12)
    assert _key(other) != _key(estimate)
    assert _key(dataclasses.replace(estimate)) == _key(estimate)


def test_a_settings_object_still_keys_by_its_repr() -> None:
    config = canonical().config
    assert _key(config) == _key(dataclasses.replace(config))
    assert _key(config) != _key(dataclasses.replace(config, n_folds=config.n_folds + 1))


def _point() -> Any:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return single_ate()


def _dose() -> Any:
    from tests.unit.summary_fixtures.dose_response import direct

    return direct()


def _mediation() -> Any:
    from tests.unit.summary_fixtures.mediation import study

    return study()


def _longitudinal() -> Any:
    from tests.unit.summary_fixtures.longitudinal import means

    return means()


def _adaptive() -> Any:
    from tests.unit.summary_fixtures.trial import atmle

    return atmle()


def _continuous_survival() -> Any:
    from tests.unit.summary_fixtures.survival_continuous import single_cause

    return single_cause()


FAMILIES = {
    "point": _point,
    "dose_response": _dose,
    "mediation": _mediation,
    "longitudinal": _longitudinal,
    "adaptive": _adaptive,
    "continuous_survival": _continuous_survival,
}


def _refitted(result: Any) -> Any:
    """The same estimates from a fit on other folds."""
    assert result.provenance is not None
    provenance = dataclasses.replace(result.provenance, fold_fingerprint="other folds")
    return dataclasses.replace(result, provenance=provenance)


@pytest.mark.parametrize("family", sorted(FAMILIES))
def test_a_result_is_a_mapping_of_its_estimates(family: str) -> None:
    result = FAMILIES[family]()
    assert isinstance(result, Mapping)
    assert len(result) == len(result.estimates)
    assert dict(result) == result.estimates
    name = next(iter(result.estimates))
    assert result.get(name) is result.estimates[name]
    assert result.get("no such estimate") is None


@pytest.mark.parametrize("family", sorted(FAMILIES))
def test_equal_estimates_from_another_fit_key_apart(family: str) -> None:
    """A result keys by its method, data and settings as well as its estimates, in the
    assessment cache and in a refutation checkpoint alike."""
    result = FAMILIES[family]()
    if family == "point":
        other = dataclasses.replace(
            result, config=dataclasses.replace(result.config, n_folds=result.config.n_folds + 1)
        )
    else:
        other = _refitted(result)
    assert dict(other) == dict(result)
    assert _key(other) != _key(result)
    assert _key(dataclasses.replace(result)) == _key(result)
    assert config_key(other) != config_key(result)
    assert config_key(dataclasses.replace(result)) == config_key(result)
