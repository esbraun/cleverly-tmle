"""Finite history designs of the point-survival study regressions."""

from __future__ import annotations

from itertools import product

import numpy as np
import pytest
from sklearn.base import clone

from cleverly._design_width import DesignColumns, design_columns
from cleverly.learners import SuperLearner
from tests.studies import point_survival_common as common
from tests.studies import point_survival_curve_properties as curve
from tests.studies import point_survival_hazard_properties as hazard
from tests.studies import point_survival_properties as mean
from tests.studies import survival_node_bounds_properties as bounds


def _grid(w2: int, prefix: int, arms: int) -> np.ndarray:
    """Two W columns, binary L's and a single reference-coded arm block."""
    return np.array(
        [
            (w, x, *history, *(a == j for j in range(1, arms)))
            for w, x, history, a in product(
                range(2), range(w2), product((0, 1), repeat=prefix), range(arms)
            )
        ],
        dtype=float,
    )


def _rank(grid: np.ndarray) -> int:
    cells = np.all(grid[:, None, :] == grid[None, :, :], axis=2)
    return int(np.linalg.matrix_rank(np.column_stack((np.ones(len(grid)), cells[:, 1:])))) - 1


@pytest.mark.parametrize(
    ("learner", "w2", "prefix", "arms"),
    [
        *(
            (mean.learners(scenario=law)[slot], 4, j, 1)
            for law in (
                common.SURVIVAL,
                common.COMPETING,
                common.END_OF_STUDY,
                common.CONTINUOUS,
                common.THREE_ARM,
            )
            for slot in ("outcome_learner", "pseudo_learner")
            for j in range(3 if law == common.THREE_ARM else 1)
        ),
        *(
            (bounds.necessity_learners()[slot], 2, 0, 1)
            for slot in ("outcome_learner", "pseudo_learner")
        ),
        (common.CellMeans("policy", common.SURVIVAL), 4, 0, 2),
        (common.CellMeans("policy", common.DOSE), 4, 0, 6),
        (hazard.learners(causes=2)["outcome_learner"], 4, 0, 2),
        (common.CellMeans("hazard", curve.THREE_ARM), 4, 0, 3),
    ],
)
def test_full_rank_despite_an_unseen_cell(learner, w2, prefix, arms):
    grid = _grid(w2, prefix, arms)
    expected = DesignColumns(_rank(grid), _rank(_grid(w2, prefix, 1)), arms > 1)
    # The first cell has a weighted fractional response. The last is held out.
    train = np.vstack((grid[:-1], grid[0]))
    weights = np.arange(1, len(train) + 1, dtype=float)
    y = np.linspace(0.1, 0.9, len(train))
    predictions = y.copy()
    predictions[0] = np.average(y[[0, -1]], weights=weights[[0, -1]])
    predictions[-1] = np.average(y, weights=weights)
    for model in (learner, clone(learner)):
        assert design_columns(model, grid.shape[1], arms - 1, indicators=True) == expected
        fitted = model.fit(train, y, sample_weight=weights)
        np.testing.assert_array_equal(fitted.classes_, [0, 1])
        np.testing.assert_allclose(fitted.predict(grid), predictions)
        np.testing.assert_allclose(
            fitted.predict_proba(grid), np.column_stack((1 - predictions, predictions))
        )
        assert design_columns(fitted, grid.shape[1], arms - 1, indicators=True) == expected


def test_evolving_mechanisms_need_the_visit():
    learners = mean.learners(scenario=common.THREE_ARM)
    assignment = clone(learners["treatment_learner"])
    assert assignment.cleverly_design_columns(2) == 7
    with pytest.raises(ValueError):
        assignment.cleverly_design_columns(3)
    assignment.fit([[0, 0], [0, 0], [1, 1]], [2, 0, 1], sample_weight=[2, 1, 3])
    np.testing.assert_array_equal(assignment.classes_, [0, 1, 2])
    np.testing.assert_allclose(
        assignment.predict_proba([[0, 0], [1, 2]]), [[1 / 3, 0, 2 / 3], [1 / 6, 1 / 2, 1 / 3]]
    )

    retention = clone(learners["censoring_learner"])
    with pytest.raises(ValueError):
        retention.cleverly_design_columns(4)
    for node in range(1, 4):
        for arms in (1, 3):
            grid = _grid(4, node - 1, arms)
            assert retention.cleverly_design_columns(grid.shape[1], node=node) == _rank(grid)
    # Four inputs are W plus A at visit one or W plus L2,L3 within arm at three.
    assert retention.cleverly_design_columns(4, node=1) == 23
    assert retention.cleverly_design_columns(4, node=3) == 31


@pytest.mark.parametrize(("law", "arms"), [(common.SURVIVAL, 2), (curve.THREE_ARM, 3)])
def test_widest_offered_hazard_even_at_zero_weight(law, arms):
    owner = hazard.learners(scenario=law)["outcome_learner"]
    assert design_columns(owner, arms + 1, arms - 1) == DesignColumns(arms + 3, 4, True)
    saturated = common.CellMeans("hazard", law)
    stack = SuperLearner([("additive", owner), ("cells", saturated)])
    stack.coef_ = np.array([1.0, 0.0])
    assert design_columns(stack, arms + 1, arms - 1) == DesignColumns(
        _rank(_grid(4, 0, arms)), 7, True
    )


@pytest.mark.parametrize(
    ("model", "columns", "node"),
    [
        (common.CellMeans("static", common.THREE_ARM), 3, 3),
        (common.CellMeans("static", common.THREE_ARM), 5, None),
        (common.CellMeans("static", common.SURVIVAL), 3, None),
        (common.CellMeans("policy", common.DOSE), 6, None),
        (common.CellMeans("policy", common.THREE_ARM), 4, None),
        (common.CellMeans("retention", common.THREE_ARM), 4, 2),
        (common.CellMeans("retention", common.THREE_ARM), 5, 4),
        (common.CellMeans("hazard", curve.THREE_ARM), 3, None),
        (common.CellMeans("hazard", common.SURVIVAL), 4, None),
        (common.CellMeans("necessity", None), 3, None),
    ],
)
def test_missing_or_extra_columns_are_not_a_different_law(model, columns, node):
    with pytest.raises(ValueError):
        model.cleverly_design_columns(columns, node=node)


def test_only_one_counted_target_used_the_wrong_width():
    """Join the legacy X237 census before replay. Its kept share is historical."""
    import pandas as pd

    from tests.studies import longitudinal_width_counts as counts
    from tests.unit import test_measured_target_inventory as inventory

    static = "point-treatment-survival"
    split = {f"{static}-crossfit", "point-survival-curve-crossfit"}
    owners = split | {
        static,
        f"{static}-policies",
        "point-survival-hazard",
        "point-survival-curve",
        "survival-node-bounds",
    }
    scored = {
        (study, cell, *target)
        for (study, cell), targets in counts.scored().items()
        if study in owners
        for target in targets
    }
    cells = pd.read_csv(counts.CELLS)
    recorded = [
        (r.study, r.cell, r.row, r.kind, r.interval, r.target)
        for r in cells.itertuples()
        if r.study in owners
    ]
    assert sorted(recorded) == sorted(scored)
    assert {s for s, *_ in scored} == owners - split
    assert not any(row.startswith(("G17.", "G32.")) for _, _, row, *_ in scored)
    assert not any(cell.startswith("bound_necessity/") for _, cell, *_ in scored)
    assert not any(row == "G15" and kind == "wald" for _, _, row, kind, *_ in scored)

    # Compare each static factory against the old declaration. The other affected
    # Q slots are the G45 control's, absent above. In a single arm block with no
    # L, the old and new saturated declarations agree both overall and within arm.
    changed = set()
    for label, (law, *_) in mean.LABELS.items():
        learners = mean.learners(scenario=law)
        for slot in ("outcome_learner", "pseudo_learner"):
            for visit in range(1, law.n_times + 1):
                columns = 2 + (visit - 1 if law.time_varying else 0)
                if learners[slot].cleverly_design_columns(columns) != 8 * (columns - 1) - 1:
                    changed.add((label, visit))
    assert changed == {("three_arm_t3", 3)}
    for model in (
        common.CellMeans("policy", common.SURVIVAL),
        common.CellMeans("policy", common.DOSE),
        hazard.learners(causes=2)["outcome_learner"],
    ):
        for columns in (2, 1 + len(model.scenario.levels)):
            assert model.cleverly_design_columns(columns) == 8 * (columns - 1) - 1

    row = "G14.three_arm"
    cell = "interval_calibration/three_arm_t3__correctly_specified"
    target = "ate_regimen[arm2 vs arm0 @ t=3]"
    assert inventory.CELLS[row] == ((static, cell, target, "wald"),)
    assert [item for item in scored if item[2] == row or item[1] == cell] == [
        (static, cell, row, "wald", "wald", target)
    ]
    history = cells.loc[cells.row == row, ["draws", "inside", "kept"]]
    assert history.values.tolist() == [[1600, 0.0, 0.995]]
    designs = pd.read_csv(counts.DESIGNS)
    assert not designs.row.str.startswith(("G17.", "G32.")).any()
    assert set(designs.loc[designs.row == "G45.mean_model", "columns"]) == {2}
    assert sorted(designs.loc[designs.row == row].itertuples(index=False, name=None)) == [
        (row, "wald", "wald", "outcome", "events", 2, 3, 15, 432.61),
        (row, "wald", "wald", "outcome", "events", 3, 3, 23, 164.0),
        (row, "wald", "wald", "outcome", "plan_rows", 2, 3, 15, 448.0),
        (row, "wald", "wald", "outcome", "plan_rows", 3, 3, 23, 348.0),
    ]
