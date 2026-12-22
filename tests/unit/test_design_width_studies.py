"""The registered in-sample studies against the width of their own fits.

The width condition (:mod:`cleverly._design_width`) must leave a row its evidence: at least 99.5%
of the draws of every gated cell of a supported in-sample row stay inside their limit. A fixed
design needs one draw, and ``test_support_rows.py`` reads the label of each row's own case. This
module draws the cells whose units are random, recomputes the designs of
:data:`~cleverly._support_rows.STUDIED_DESIGNS`, and pins the one registered cell that moves.
"""

from __future__ import annotations

import warnings
from typing import Any

import pytest

from cleverly import _support
from cleverly._design_width import DesignWidth, design_width
from cleverly._support import classify, support_for
from cleverly._support_rows import LEARNED_RULE_DESIGN, STUDIED_DESIGNS
from cleverly.data import CausalData
from cleverly.estimators import TMLE
from tests.studies import (
    clustered_few_cluster_properties,
    clustered_in_sample_properties,
    projection_compositions,
    projection_compositions_properties,
    replicate_weight_tmle,
)
from tests.studies import clustered_few_cluster_tmle as few
from tests.studies import clustered_in_sample_tmle as clustered

#: The least share of a cell's draws that must stay inside the limit.
KEPT = 0.995
DRAWS = 400

OPENING = "The outcome model fits"


@pytest.fixture
def widths(monkeypatch: pytest.MonkeyPatch) -> list[tuple[str | None, DesignWidth]]:
    """Every width a classification reads, with its row, in order."""
    read: list[tuple[str | None, DesignWidth]] = []

    def logged(*args: Any, row: str | None = None, **kwargs: Any) -> DesignWidth | None:
        width = design_width(*args, row=row, **kwargs)
        if width is not None:
            read.append((row, width))
        return width

    monkeypatch.setattr(_support, "design_width", logged)
    return read


# ------------------------------------------------------------------------------ random units


@pytest.mark.parametrize(
    ("label", "row"),
    [
        ("insample_2k", "T49.in_sample"),
        ("insample_crr_2k", "T50.in_sample"),
        ("mtreat_both_4k", "T49.in_sample.missing_both"),
    ],
)
def test_the_projection_cells_stay_inside(label: str, row: str, widths: Any) -> None:
    """Three spline covariates per arm: 18 columns, so an arm needs 900 effective rows."""
    study = projection_compositions
    group = study.GROUP_BY_LABEL[label]
    frame, _ = study.draw_from_seed(
        label, group.n, projection_compositions_properties.sample_seed(label, 0)
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        fit = (
            study.CausalStudy(frame, design=study.design(group))
            .identify(study.estimand(group))
            .estimate(**{**study.learners(group), "n_bootstrap": 0}, random_state=0)
        )
    (read_row, width), *_ = widths
    assert read_row is not None
    assert read_row.startswith(row)
    assert (width.columns, width.unit) == (18, "arm_rows")
    assert not any(OPENING in estimate.support.reason for estimate in fit.estimates.values())
    needed = width.columns / width.limit
    inside = 0
    for replicate in range(DRAWS):
        seed = projection_compositions_properties.sample_seed(label, replicate)
        drawn, _ = study.draw_from_seed(label, group.n, seed)
        observed = drawn.loc[drawn["Y"].notna() & drawn["A"].notna(), "A"]
        inside += observed.value_counts().min() >= needed
    assert inside >= KEPT * DRAWS


# ------------------------------------------------------------------------------ the clusters


def few_cluster_width(sizes: str, clusters: int, replicate: int) -> DesignWidth:
    """The width of one in-sample draw of ``clustered-few-cluster-tmle``."""
    properties = clustered_few_cluster_properties
    frame = properties.draw(sizes, clusters, properties._seed(sizes, clusters, replicate))
    data = CausalData.from_frame(
        frame, outcome="Y", treatment="A", covariates=["W1", "W2"], id="cluster"
    )
    estimator = TMLE(**clustered.tmle_settings(("ate",)))
    width = design_width(estimator, data, ("ate",), row="T11.in_sample")
    assert width is not None
    return width


def test_the_studied_cap_design_is_the_few_cluster_studys() -> None:
    """Three columns on the study's fewest clusters, treated by row in equal clusters."""
    (pair,) = [item for item in STUDIED_DESIGNS["T11.in_sample"] if item[2] == "equal_clusters"]
    assert pair == (3, min(few.CLUSTER_COUNTS), "equal_clusters")
    ratios = [few_cluster_width("equal10", 10, replicate) for replicate in range(DRAWS // 4)]
    assert {width.columns for width in ratios} == {3}


@pytest.mark.parametrize(
    ("law", "clusters", "past"),
    [
        *((law, 100, False) for law in clustered.LAWS),
        ("unequal_crt", 60, False),
        ("unequal_crt", 40, True),
    ],
)
def test_the_clustered_cells_keep_their_row_but_one(law: str, clusters: int, past: bool) -> None:
    """The one registered cell that moves: 40 unequal clusters treated whole count as about 31."""
    seed = clustered_in_sample_properties.sample_seed
    for replicate in range(DRAWS // 4):
        frame = clustered.draw(law, clusters, seed("property", law, clusters, replicate))
        data = CausalData.from_frame(
            frame, outcome="Y", treatment="A", covariates=["W1", "W2"], id="cluster"
        )
        classification = classify(TMLE(**clustered.tmle_settings(("ate",))), data, ("ate",))
        assert past or classification.row is not None
        assert classification.design_width is not None
        assert classification.design_width.past is past


@pytest.mark.parametrize(("clusters", "label"), [(40, "experimental"), (60, "supported")])
def test_the_studys_own_fit_reads_that_label(clusters: int, label: str) -> None:
    seed = clustered_in_sample_properties.sample_seed("property", "unequal_crt", clusters, 0)
    estimate = clustered.fit_result(clustered.draw("unequal_crt", clusters, seed), ("ate",))["ate"]
    assert estimate.support.row == "T11.in_sample"
    assert estimate.support.label == label
    assert (OPENING in estimate.support.reason) == (label == "experimental")


def test_a_replicate_refit_past_the_limit_carries_the_neutral_text() -> None:
    """The ``T59`` refit cells fit four columns per arm on two PSUs in 31 strata."""
    study = replicate_weight_tmle
    cell = study.CELLS["A31"]
    built = study.build_designs(cell, study.draw(cell, study.draw_seed("A31", 0)), 1)
    data = study.causal_data(built, "BRR")
    estimator = study.estimator(cell.config, 0, refit=True)
    classification = classify(estimator, data, ("ate",))
    assert classification.row is not None
    assert classification.row.id == "T59.refit_in_sample_brr"
    reason = support_for(classification, "influence_curve", 31.0).reason
    assert OPENING in reason
    assert "narrow" not in reason


# ------------------------------------------------------------------------------ learned rules


def test_the_learned_rule_design_is_its_studies() -> None:
    """The widest learner and the fewest rows of the gated in-sample learned-rule cells."""
    from tests.studies._learned_rule_in_sample_law import InteractionLogistic

    assert (InteractionLogistic().cleverly_design_columns(3), 2_000) == LEARNED_RULE_DESIGN
