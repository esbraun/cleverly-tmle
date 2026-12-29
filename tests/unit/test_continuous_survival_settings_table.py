"""The settings table on ``continuous-time-survival.md`` is the engine's signature.

``## Settings`` lists every argument of :class:`~cleverly.survival.ContinuousSurvivalTMLE`
once, with its default, where a ``CausalStudy`` route takes it from, and whether a value other
whether the support label reads it as configuration. The first two columns are read from the signature,
the route column from :func:`cleverly.survival.data.continuous_kwargs` and the keywords
``CausalStudy`` passes from the estimand, and the label column from
:data:`cleverly.survival.result.MEASURED_DEFAULTS` and the other inputs of
:func:`cleverly.survival.result.continuous_survival_support`.
"""

from __future__ import annotations

import inspect
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest

from cleverly import CausalStudy, RegimeContrast, TimeToEvent, TMLEMethod
from cleverly.methods import Inference, Targeting
from cleverly.survival import ContinuousSurvivalTMLE
from cleverly.survival.data import continuous_kwargs
from cleverly.survival.result import MEASURED_DEFAULTS, continuous_survival_support

ROOT = Path(__file__).resolve().parents[2]
PAGE = ROOT / "docs" / "technical-reference" / "continuous-time-survival.md"
HEADING = "## Settings"

#: The arguments that reach the label through an input of ``continuous_survival_support`` other
#: than ``settings``: ``cross_fitted``, the restricted horizons, the event share at each target
#: time, and, in sample, whether the hazard and censoring libraries are Donsker classes
#: (``donsker_nuisances``).  ``causes`` only labels the observed codes, every one of which must
#: be named, so the cause count the label reads does not move with it.
OTHER_LABEL_INPUTS = frozenset(
    {
        "cross_fit",
        "hazard_library",
        "censoring_library",
        "restricted_horizons",
        "horizons",
    }
)


def _default(value: Any) -> str:
    if value is inspect.Parameter.empty:
        return "required"
    if isinstance(value, str):
        return f'`"{value}"`'
    return f"`{value!r}`"


class _Built(Exception):
    """Stops a study fit once its engine is configured."""


def _estimand_keywords() -> set[str]:
    """The keywords a ``CausalStudy`` fit configures the engine with beside the method's."""
    import cleverly.study as study_module

    frame = pd.DataFrame(
        {
            "time": np.linspace(0.5, 4.0, 40),
            "event": np.resize([1, 0], 40),
            "A": np.resize([0, 1, 1, 0], 40),
            "W": np.linspace(-1.0, 1.0, 40),
        }
    )
    design = TimeToEvent(
        time="time", event="event", treatment="A", baseline=["W"], grid="continuous"
    )
    captured: dict[str, Any] = {}

    def engine(*args: Any, **kwargs: Any) -> Any:
        captured.update(inspect.signature(ContinuousSurvivalTMLE).bind(*args, **kwargs).arguments)
        raise _Built

    with pytest.MonkeyPatch.context() as patch, pytest.raises(_Built):
        patch.setattr(study_module, "ContinuousSurvivalTMLE", engine)
        CausalStudy(frame, design=design).identify(
            RegimeContrast({"a1": 1, "a0": 0}, reference="a0", horizons=(2.0,))
        ).estimate(method=TMLEMethod())
    return set(captured) - set(continuous_kwargs(TMLEMethod()))


#: The inputs of ``continuous_survival_support``.  A new input may read a new argument, so it
#: fails here until the table and :data:`OTHER_LABEL_INPUTS` account for it.
SUPPORT_INPUTS = frozenset(
    {
        "scale",
        "event_share",
        "n",
        "causes",
        "cross_fitted",
        "settings",
        "restricted",
        "restricted_horizons",
        "variance_rel_sd",
        "past_last_time",
        "jump_bound_pairs",
        "donsker_nuisances",
    }
)


def _method_keywords() -> set[str]:
    """The keywords ``continuous_kwargs`` reads from a method, ``norm`` and ``variance`` included.

    Those two are passed only when the method sets them, so the method here sets both.
    """
    method = TMLEMethod(
        targeting=Targeting(norm="variance"), inference=Inference(variance="influence_curve")
    )
    return set(continuous_kwargs(method))


def expected_rows() -> list[list[str]]:
    """``[setting, default, study route, moves the label]`` per argument, in signature order."""
    method = _method_keywords()
    estimand = _estimand_keywords()
    label = set(MEASURED_DEFAULTS) | OTHER_LABEL_INPUTS
    rows = []
    for name, parameter in inspect.signature(ContinuousSurvivalTMLE.__init__).parameters.items():
        if name == "self":
            continue
        route = "the method" if name in method else "the estimand" if name in estimand else "none"
        rows.append(
            [f"`{name}`", _default(parameter.default), route, "yes" if name in label else "no"]
        )
    return rows


def _page_rows() -> list[list[str]]:
    text = PAGE.read_text(encoding="utf-8")
    section = text.split(HEADING + "\n", 1)[1].split("\n#", 1)[0]
    lines = [line for line in section.splitlines() if line.startswith("| `")]
    return [[cell.strip() for cell in line.strip().split("|")[1:-1]][:4] for line in lines]


def test_the_page_table_is_the_signature() -> None:
    assert _page_rows() == expected_rows()


def test_each_measured_default_moves_the_label() -> None:
    """A nonzero witness: changing any one measured setting makes a supported fit experimental."""
    base = {
        "scale": "level",
        "event_share": 0.6,
        "n": 1_000,
        "causes": 2,
        "cross_fitted": True,
    }
    assert continuous_survival_support(settings=MEASURED_DEFAULTS, **base).label == "supported"
    for key in MEASURED_DEFAULTS:
        moved = dict(MEASURED_DEFAULTS, **{key: object()})
        assert continuous_survival_support(settings=moved, **base).label == "experimental", key


def test_the_label_inputs_are_known() -> None:
    assert set(inspect.signature(continuous_survival_support).parameters) == SUPPORT_INPUTS


def test_the_route_column_names_real_keywords() -> None:
    signature = set(inspect.signature(ContinuousSurvivalTMLE.__init__).parameters)
    assert _method_keywords() <= signature
    assert _estimand_keywords() <= signature
