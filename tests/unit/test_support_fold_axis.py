"""The fold count of a cross-fitted fit reaches its support label (X310).

A cross-fitted support key holds the realized fold count of its splits, and each cross-fitted row
holds the count its study measured (:mod:`cleverly._support_folds`). One split with pooled
targeting is covered from the row's count up, because more folds train each nuisance on more rows.
A split whose folds also target or evaluate the estimate is covered at the row's count alone,
because those steps read ``n / K`` rows. ``TestMutations`` states what each comparison would read
if it were an equality, or if the key dropped the count.
"""

from __future__ import annotations

import re
import warnings
from collections.abc import Callable
from dataclasses import replace
from typing import Any

import numpy as np
import pandas as pd
import pytest

from cleverly import ReplicateDesign, _support, _support_folds
from cleverly._summary._estimates import plain_support_reason
from cleverly._support import (
    Classification,
    SupportKey,
    classify_key,
    point_key,
    registered_rows,
    split_options,
    support_for,
)
from cleverly.data import CausalData
from cleverly.datasets import make_binary_outcome, make_clustered
from cleverly.estimators import CTMLE, DRTMLE, TMLE
from cleverly.estimators.iptw import AdaptiveIPTW
from cleverly.exceptions import DataError, MethodConfigurationError
from cleverly.learners.crossfit import Folds, random_partition
from cleverly.longitudinal import LTMLE, LongitudinalData
from cleverly.riesz import AnalyticRepresenter
from cleverly.riesz.engine import RieszTMLE
from tests.conftest import linear_in_sample
from tests.unit._two_phase_support import cohort
from tests.unit.test_sequential_design import COLUMNS, multivalue_panel

pytestmark = pytest.mark.filterwarnings("ignore")

FOLD_OPTIONS = frozenset(
    {"single_split_folds", "evaluation_folds", "outer_folds", "repeats", "mean_repeats"}
)
ROWS = {row.id: row for row in registered_rows()}

#: A limit sentence that says the key lacks the fold or the repeat count, or that another count
#: reads supported.
DENIES_A_COUNT = re.compile(
    r"neither\b[^.]*\b(?:fold|repeat) count"
    r"|\b(?:another|other|any|more|fewer)\b[^.]*\b(?:V|folds?|fold counts?|repeat counts?)\b"
    r"[^.]*\breads? supported"
    r"|\bmatch(?:es)? any\b[^.]*\bfold count",
    re.IGNORECASE,
)
ARMS = ("ey1", "ey0", "ate")


def fold_options(key: SupportKey) -> dict[str, Any]:
    """The options of ``key`` that count folds or splits."""
    return {name: value for name, value in key.options if name in FOLD_OPTIONS}


@pytest.fixture(scope="module")
def binary() -> CausalData:
    """A binary-outcome sample large enough that ten folds are never capped."""
    frame = make_binary_outcome(n=600, seed=2)[0]
    return CausalData.from_frame(frame, outcome="Y", treatment="A")


def tmle(**settings: Any) -> TMLE:
    """A cross-fitted point fit with explicit learners."""
    return TMLE(**linear_in_sample(**{"cross_fit": True, **settings}))


def classified(estimator: Any, data: CausalData, estimands: tuple[str, ...]) -> Classification:
    """The classification of a point fit, before any learner runs."""
    return classify_key(*point_key(estimator, data, estimands))


def row_id(estimator: Any, data: CausalData, estimands: tuple[str, ...] = ARMS) -> str | None:
    row = classified(estimator, data, estimands).row
    return None if row is None else row.id


class TestTheTable:
    """Every cross-fitted row has a measured count, and no other row has one."""

    def test_the_tables_name_exactly_the_cross_fitted_and_the_repeated_rows(self) -> None:
        crossed = {name for name, row in ROWS.items() if row.key.splitting != ("in_sample",)}
        repeated = {name for name, row in ROWS.items() if "repeated" in row.key.splitting}
        assert set(_support_folds.MEASURED_FOLDS) == crossed
        assert set(_support_folds.MEASURED_REPEATS) == repeated
        assert repeated >= _support_folds.MEAN_COMBINED_ROWS
        assert crossed and repeated and set(ROWS) - crossed

    @pytest.mark.parametrize("name", sorted(ROWS))
    def test_a_row_holds_the_options_of_its_splitting(self, name: str) -> None:
        row = ROWS[name]
        folds = _support_folds.MEASURED_FOLDS.get(name)
        if row.key.splitting == ("in_sample",):
            expected: dict[str, Any] = {}
        elif "repeated" in row.key.splitting:
            count = "mean_repeats" if name in _support_folds.MEAN_COMBINED_ROWS else "repeats"
            expected = {"outer_folds": folds, count: _support_folds.MEASURED_REPEATS[name]}
        elif row.key.splitting[0].startswith("fold_"):
            expected = {"evaluation_folds": folds}
        else:
            expected = {"single_split_folds": folds}
        assert fold_options(row.key) == expected
        if folds is not None:
            assert folds >= 2
            assert any(f"{folds} folds" in limit for limit in row.limits)

    @pytest.mark.parametrize("name", sorted(_support_folds.MEASURED_FOLDS))
    def test_no_limit_denies_the_counts_the_key_holds(self, name: str) -> None:
        assert [limit for limit in ROWS[name].limits if DENIES_A_COUNT.search(limit)] == []

    @pytest.mark.parametrize(
        ("limit", "denies"),
        [
            ("The key holds neither n, the fold count nor the learner.", True),
            ("The key holds neither the fold count nor the repeat count.", True),
            ("Neither n nor the fold count is in the key.", True),
            ("Another n, V or learner reads supported and was not measured.", True),
            ("Another n, another fold count or another law reads supported.", True),
            ("The rows match any learner and fold count.", True),
            ("The key holds neither n nor the learner, so another n reads supported.", False),
            ("A fit at any other fold count reads experimental.", False),
        ],
    )
    def test_the_check_finds_each_wording(self, limit: str, denies: bool) -> None:
        assert bool(DENIES_A_COUNT.search(limit)) is denies

    def test_stamping_refuses_a_missing_and_an_extra_count(self) -> None:
        crossed, plain = ROWS["T02.binary"], ROWS["T01.binary"]
        repeated = ROWS["T05.binary"]
        bare = replace(crossed.key, options=())
        for row, message in (
            (replace(crossed, id="NEW", key=bare), "NEW .* has no measured fold count"),
            (replace(plain, id="T02.binary"), "T02.binary .* takes no measured fold count"),
            (replace(repeated, id="T02.binary"), "T02.binary .* has no measured repeat count"),
            (replace(crossed, id="T05.binary"), "T05.binary .* takes no measured repeat count"),
        ):
            with pytest.raises(ValueError, match=message):
                _support_folds.with_measured_splits((row,))


class TestOneSplitWithPooledTargeting:
    """A row covers its fold count and every larger one."""

    @pytest.mark.parametrize(
        ("folds", "row"),
        [(2, None), (3, None), (4, None), (5, "T02.binary"), (10, "T02.binary")],
    )
    def test_the_default_fit_against_its_row_measured_at_five(
        self, binary: CausalData, folds: int, row: str | None
    ) -> None:
        assert ROWS["T02.binary"].key.splitting == ("stacked",)
        assert row_id(tmle(n_folds=folds), binary) == row

    @pytest.mark.parametrize(("folds", "covered"), [(5, False), (9, False), (10, True), (20, True)])
    def test_against_a_row_measured_at_ten(
        self, binary: CausalData, folds: int, covered: bool
    ) -> None:
        # The default row as its ten-fold study alone would have measured it.
        row = ROWS["T02.binary"]
        options = tuple((k, 10 if k == "single_split_folds" else v) for k, v in row.key.options)
        ten = replace(row, key=replace(row.key, options=options))
        key, learners = point_key(tmle(n_folds=folds), binary, ARMS)
        assert (classify_key(key, learners, rows=[ten]).row is ten) is covered

    @pytest.mark.parametrize(
        ("folds", "row"),
        [(2, None), (3, None), (4, None), (5, "T53.stacked.binary"), (10, "T53.stacked.binary")],
    )
    def test_against_a_row_measured_at_five(
        self, binary: CausalData, folds: int, row: str | None
    ) -> None:
        assert row_id(tmle(n_folds=folds, outcome_by_arm=True), binary, ("ate",)) == row

    @pytest.mark.parametrize("folds", [2, 3, 4, 5, 10])
    def test_a_longitudinal_fit(self, folds: int) -> None:
        fit = _longitudinal(folds)
        key = fit.config.support_key
        assert fold_options(key) == {"single_split_folds": folds}
        row = ROWS["G02"]
        assert fold_options(row.key) == {"single_split_folds": 5}
        moved = tuple(
            (name, folds if name in FOLD_OPTIONS else value) for name, value in row.key.options
        )
        matched = classify_key(replace(row.key, options=moved), {}, rows=[row]).row is row
        assert matched is (folds >= 5)

    @pytest.mark.parametrize(
        ("name", "floor"),
        [("G66.end_of_study.two_nodes", 10), ("G66.pre_node_censoring.two_nodes", 5)],
    )
    @pytest.mark.parametrize("folds", [1, 4, 5, 9, 10, 20])
    def test_a_blip_projection(self, name: str, floor: int, folds: int) -> None:
        # The key is built from the fit's settings and data, so no fit is needed.
        data = LongitudinalData.from_frame(multivalue_panel(n=300, seed=4), **COLUMNS)
        key, _ = _support.blip_key(
            LTMLE({"never": 0, "always": 1}, reference="never"),
            data,
            outer_folds=folds,
            nodes=(1,),
            covariate_features=False,
            pre_node_censoring=False,
        )
        assert fold_options(key) == ({} if folds == 1 else {"single_split_folds": folds})
        row = ROWS[name]
        assert row.key.engine == key.engine == ("blip_tmle",)
        assert fold_options(row.key) == {"single_split_folds": floor}
        # The row's own key at the fold options the fit's key holds.
        kept = tuple(pair for pair in row.key.options if pair[0] not in FOLD_OPTIONS)
        moved = replace(row.key, options=(*kept, *fold_options(key).items()))
        assert (classify_key(moved, {}, rows=[row]).row is row) is (folds >= floor)

    def test_the_reason_names_the_shortfall_in_one_sentence(self, binary: CausalData) -> None:
        support = support_for(classified(tmle(n_folds=2), binary, ARMS), "influence_curve")
        sentence = "The fit's split has 2 folds; the nearest row's study measured no fewer than 5."
        assert support.label == "experimental"
        assert "Nearest row: T02.binary" in support.reason
        assert "differing on options (single_split_folds)." in support.reason
        assert support.reason.count(sentence) == 1
        plain = plain_support_reason(support.reason)
        assert "differs in the number of cross-fitting folds." in plain
        assert sentence in plain and "single_split_folds" not in plain

    def test_a_fit_that_differs_in_splitting_names_no_fold_option(self, binary: CausalData) -> None:
        key, learners = point_key(tmle(n_folds=2), binary, ARMS)
        row = replace(ROWS["T01.binary"], id="T01.binary")
        assert key.differing_axes(row.key) == ("splitting",)
        reason = support_for(
            classify_key(key, learners, rows=[row]),
            "influence_curve",
        ).reason
        assert "differing on splitting." in reason and "folds" not in reason

    @pytest.mark.parametrize("order", [1, -1])
    def test_a_fold_shortfall_wins_a_tie(self, order: int) -> None:
        # A five-fold three-node fit is one axis from both rows. The row that measured its
        # nodes is the nearer one, whichever row the table lists first.
        rows = [ROWS["G42.two_nodes"], ROWS["G42.three_nodes"]][::order]
        moved = tuple(
            (name, 5 if name in FOLD_OPTIONS else value) for name, value in rows[0].key.options
        )
        key = replace(ROWS["G42.three_nodes"].key, options=moved)
        assert classify_key(key, {}, rows=rows).nearest == ("G42.three_nodes", ("options",))

    @pytest.mark.parametrize("order", [1, -1])
    def test_a_fold_shortfall_beats_a_row_that_also_differs_on_an_option(
        self, binary: CausalData, order: int
    ) -> None:
        # The fit is short only of T53's five folds. T02 also differs on outcome_by_arm.
        rows = [ROWS["T02.binary"], ROWS["T53.stacked.binary"]][::order]
        key, learners = point_key(tmle(n_folds=2, outcome_by_arm=True), binary, ("ate",))
        for table in (rows, registered_rows()[::order]):
            found = classify_key(key, learners, rows=table)
            assert found.nearest == ("T53.stacked.binary", ("options",))
        reason = support_for(classify_key(key, learners), "influence_curve").reason
        assert "differing on options (single_split_folds)." in reason
        assert "measured no fewer than 5." in reason

    @pytest.mark.parametrize("name", sorted(_support_folds.MEASURED_FOLDS))
    def test_a_row_short_only_of_its_folds_is_the_nearest(self, name: str) -> None:
        # Every other row differs in something else, so none may win the tie, in either order.
        row = ROWS[name]
        # One fold short of a floor, and one fold past an exact count.
        step = -1 if "single_split_folds" in fold_options(row.key) else 1
        counts = {"single_split_folds", "evaluation_folds", "outer_folds"}
        options = tuple(
            (option, value + step if option in counts else value)
            for option, value in row.key.options
        )
        key, learners = replace(row.key, options=options), dict(row.stacked_score_learners or {})
        for table in (registered_rows(), registered_rows()[::-1]):
            found = classify_key(key, learners, rows=table)
            assert found.row is None
            assert found.nearest == (name, ("options",))


class TestFoldsThatTargetOrEvaluate:
    """A row covers its fold count alone, above and below."""

    @pytest.mark.parametrize("folds", [2, 3, 5, 10])
    def test_a_fold_evaluated_fit(self, binary: CausalData, folds: int) -> None:
        # The study that also cites this row's cell in two folds targets by fold (T04), so no
        # cell measures a pooled fluctuation evaluated in two folds.
        expected = "T03.binary" if folds == 10 else None
        assert row_id(tmle(n_folds=folds, cv_evaluation=True), binary, ("ate",)) == expected

    @pytest.mark.parametrize("folds", [2, 3, 5, 10])
    def test_a_fold_targeted_fit(self, binary: CausalData, folds: int) -> None:
        estimator = tmle(n_folds=folds, cv_evaluation=True, targeting_scheme="fold")
        assert row_id(estimator, binary, ("ate",)) == ("T04" if folds == 2 else None)

    def test_more_folds_than_the_row_are_not_covered(self) -> None:
        row = ROWS["T04"]
        for folds, matched in ((2, True), (5, False)):
            options = tuple(sorted({**dict(row.key.options), "evaluation_folds": folds}.items()))
            found = classify_key(replace(row.key, options=options), {}).row
            assert (found is not None and found.id == "T04") is matched

    def test_the_reason_names_the_measured_count(self, binary: CausalData) -> None:
        support = support_for(
            classified(tmle(n_folds=3, cv_evaluation=True), binary, ("ate",)), "influence_curve"
        )
        sentence = (
            "The fit targets or evaluates its estimate in 3 folds; the nearest row's study "
            "measured 10 folds only."
        )
        assert "Nearest row: T03.binary" in support.reason
        assert support.reason.count(sentence) == 1
        plain = plain_support_reason(support.reason)
        assert "differs in the number of cross-fitting folds." in plain
        assert "evaluation_folds" not in plain


class TestRepeatedFits:
    """``outer_folds`` is exact; the splits combined are a floor, odd under the median."""

    @pytest.mark.parametrize(
        ("folds", "repeats", "row"),
        [
            (5, 3, "T05.binary"),
            (5, 5, "T05.binary"),
            (5, 4, None),
            (5, 2, None),
            (2, 3, None),
            (4, 3, None),
            (10, 3, None),
        ],
    )
    def test_the_repeated_row_is_read_at_its_fold_count_only(
        self, binary: CausalData, folds: int, repeats: int, row: str | None
    ) -> None:
        assert row_id(tmle(n_folds=folds, repeats=repeats), binary) == row

    @pytest.mark.parametrize(
        ("repeats", "matched"), [(3, False), (4, False), (5, True), (6, True), (9, True)]
    )
    def test_a_mean_over_splits_needs_no_central_split(self, repeats: int, matched: bool) -> None:
        row = ROWS["T38.split_mean"]
        options = tuple(sorted({**dict(row.key.options), "mean_repeats": repeats}.items()))
        assert (classify_key(replace(row.key, options=options), {}).row is row) is matched

    def test_the_mean_reason_names_the_splits(self) -> None:
        key = replace(ROWS["T38.split_mean"].key, options=(("mean_repeats", 3),))
        assert _support.range_reason(key, ROWS["T38.split_mean"].key) == (
            "The fit averages 3 splits; the nearest row's study measured no fewer than 5."
        )

    def test_a_sequential_fit_keys_its_draws(self) -> None:
        assert fold_options(_longitudinal(2, repeats=3).config.support_key) == {
            "outer_folds": 2,
            "repeats": 3,
        }


def _longitudinal(folds: int, **settings: Any) -> Any:
    """A small longitudinal fit with ``folds`` outer folds."""
    from sklearn.linear_model import LinearRegression, LogisticRegression

    options = {"outcome_learner": LinearRegression(), "simultaneous": False, "random_state": 0}
    glm = LogisticRegression(max_iter=1000)
    return LTMLE(
        {"never": 0, "always": 1},
        reference="never",
        treatment_learner=glm,
        censoring_learner=glm,
        n_folds=folds,
        **{**options, **settings},
    ).fit(LongitudinalData.from_frame(multivalue_panel(n=400, seed=3), **COLUMNS))


def _plain(n: int = 300) -> CausalData:
    return CausalData.from_frame(make_binary_outcome(n=n, seed=1)[0], outcome="Y", treatment="A")


def _clustered(k: int) -> CausalData:
    frame = make_clustered(n=40 * k, cluster_size=40, seed=5, family="binomial")[0]
    return CausalData.from_frame(frame, outcome="Y", treatment="A", id="cluster")


def _survey(psus: int) -> CausalData:
    """Six design strata of ``psus`` PSUs each, with stratified jackknife replicate weights."""
    from tests.unit.test_replicate_weights import _jkn

    psu = np.repeat(np.arange(6 * psus), 12)
    stratum = psu // psus
    frame = make_binary_outcome(n=psu.size, seed=4)[0]
    weights = _jkn(psu, stratum)
    names = [f"r{j}" for j in range(weights.shape[1])]
    frame = pd.concat([frame, pd.DataFrame(weights, columns=names)], axis=1).assign(
        w=1.0, psu=psu, st=stratum
    )
    return CausalData.from_frame(
        frame,
        outcome="Y",
        treatment="A",
        covariates=[c for c in frame if c.startswith("W")],
        weights="w",
        id="psu",
        replicates=ReplicateDesign(columns=tuple(names), type="JKn", strata="st"),
    )


DESIGNS: tuple[tuple[str, Callable[[], CausalData], int, int], ...] = (
    ("rows", _plain, 10, 10),
    ("few rows", lambda: _plain(12), 20, 12),
    ("clusters", lambda: _clustered(30), 10, 10),
    ("few clusters", lambda: _clustered(4), 10, 4),
    ("PSUs in strata", lambda: _survey(3), 10, 3),
)

ENGINES: tuple[tuple[str, Callable[..., Any]], ...] = (
    ("tmle", TMLE),
    ("drtmle", DRTMLE),
    ("ctmle", CTMLE),
    ("adaptive iptw", AdaptiveIPTW),
    ("riesz", lambda **settings: RieszTMLE(representer=AnalyticRepresenter(), **settings)),
)


class TestTheRealizedCount:
    """The key holds the count of the splits the fit draws, not ``n_folds``."""

    @pytest.mark.parametrize(
        ("make", "requested", "realized"),
        [design[1:] for design in DESIGNS],
        ids=[design[0] for design in DESIGNS],
    )
    def test_the_count_before_the_draw_is_the_count_drawn(
        self, make: Callable[[], CausalData], requested: int, realized: int
    ) -> None:
        data = make()
        estimator = tmle(n_folds=requested, repeats=3)
        drawn = {folds.n_folds for folds, _ in estimator._repeat_draws(data, ("ate",))}
        assert drawn == {estimator._realized_n_folds(data)} == {realized}

    @pytest.mark.parametrize(
        ("make", "requested", "realized"),
        [design[1:] for design in DESIGNS],
        ids=[design[0] for design in DESIGNS],
    )
    def test_each_design_caps_the_key(
        self, make: Callable[[], CausalData], requested: int, realized: int
    ) -> None:
        key, _ = point_key(tmle(n_folds=requested), make(), ("ate",))
        assert fold_options(key) == {"single_split_folds": realized}

    def test_the_count_draws_no_warning(self) -> None:
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            assert tmle(n_folds=10)._realized_n_folds(_clustered(4)) == 4

    @pytest.mark.parametrize(
        "engine", [engine[1] for engine in ENGINES], ids=[engine[0] for engine in ENGINES]
    )
    def test_every_point_engine_keys_its_count(
        self, binary: CausalData, engine: Callable[..., Any]
    ) -> None:
        estimator = engine(n_folds=4)
        assert fold_options(point_key(estimator, binary, ("ate",))[0]) == {"single_split_folds": 4}
        assert {folds.n_folds for folds, _ in estimator._repeat_draws(binary, ("ate",))} == {4}
        in_sample = engine(cross_fit=False)
        assert fold_options(point_key(in_sample, binary, ("ate",))[0]) == {}

    def test_a_two_phase_fit_reads_its_cohort_folds(self) -> None:
        # Explicit sampling-model learners, so the fit builds no default ensemble.
        learner = linear_in_sample()["treatment_learner"]
        estimator = tmle(
            n_folds=4,
            sampling_learner=learner,
            phase_one_learner=linear_in_sample()["outcome_learner"],
        )
        result = estimator.fit(
            cohort(800, 3),
            outcome="Y",
            treatment="A",
            covariates=["W1", "W2"],
            phase_two="C",
            phase_one=["W1", "Y"],
        ).single()
        assert result.nuisance.folds.n_folds == estimator._realized_n_folds(result.data) == 4
        assert dict(result.config.support_key.options)["single_split_folds"] == 4

    def test_a_cluster_capped_fit_reports_its_realized_count(self) -> None:
        result = tmle(n_folds=10).fit(_clustered(4)).single()
        assert result.nuisance.folds.n_folds == 4
        assert dict(result.config.support_key.options)["single_split_folds"] == 4

    def test_a_frozen_refit_keys_the_frozen_split(self, binary: CausalData) -> None:
        first = tmle(n_folds=3).fit(binary).single()
        estimator = tmle(n_folds=10)
        again = estimator.refit(binary, frozen_folds=(first.nuisance.folds,))
        assert dict(again.config.support_key.options)["single_split_folds"] == 3
        assert estimator._realized_n_folds(binary) == 10

    def test_copies_of_one_frozen_split_key_that_split(self, binary: CausalData) -> None:
        five = tmle(n_folds=5).fit(binary).single().nuisance.folds
        # The same partition under other fold labels.
        relabelled = Folds((five.assignment + 1) % 5, 5)
        again = tmle(n_folds=5, repeats=3).refit(binary, frozen_folds=(five, five, relabelled))
        single = tmle(n_folds=5).refit(binary, frozen_folds=(five,))
        key = again.config.support_key
        assert key == single.config.support_key
        assert key.splitting == ("stacked",)
        assert fold_options(key) == {"single_split_folds": 5}
        support = again.estimates["ate"].support
        # The row of one five-fold split covers it: the copies are not repeats.
        assert (support.label, support.row) == ("supported", "T02.binary")
        assert again.estimates["ate"].std_error == pytest.approx(single.estimates["ate"].std_error)

    def test_distinct_frozen_splits_key_their_number(self, binary: CausalData) -> None:
        drawn = tmle(n_folds=5, repeats=3).fit(binary).single()
        frozen = tuple(draw.nuisance.folds for draw in drawn.repeats)
        again = tmle(n_folds=5, repeats=3).refit(binary, frozen_folds=frozen)
        assert fold_options(again.config.support_key) == {"outer_folds": 5, "repeats": 3}
        assert again.estimates["ate"].support.row == "T05.binary"

    def test_copies_beside_other_frozen_splits_match_no_row(self, binary: CausalData) -> None:
        """Three distinct splits are T05's number, but the copies outweigh the other two."""
        a, b, c = (tmle(n_folds=5)._folds(binary, seed) for seed in range(3))
        again = tmle(n_folds=5, repeats=5).refit(binary, frozen_folds=(a, a, a, b, c))
        key = again.config.support_key
        assert fold_options(key) == {"outer_folds": 5, "repeats": 3}
        assert "copied_splits" in key.splitting
        assert again.estimates["ate"].support.label == "experimental"

    def test_a_repeated_frozen_seed_is_refused(self, binary: CausalData) -> None:
        """A repeated seed draws one split twice, which the key would count as two."""
        for seeds in ((17, 17, 23), (17, 17, 17)):
            with pytest.raises(MethodConfigurationError, match="are distinct"):
                tmle(n_folds=5, repeats=3).refit(binary, frozen_seeds=seeds)
        again = tmle(n_folds=5, repeats=3).refit(binary, frozen_seeds=(17, 18, 23))
        assert again.estimates["ate"].support.row == "T05.binary"

    def test_nuisances_of_another_fold_count_are_not_retargeted(self, binary: CausalData) -> None:
        """The estimates would carry this estimator's row and another fit's nuisances."""
        folds = tmle(n_folds=2, cv_evaluation=True, targeting_scheme="fold", estimands=("ate",))
        fold_fit = folds.fit(binary).single()
        repeated = tmle(n_folds=2, repeats=3).fit(binary).single()
        in_sample = tmle(cross_fit=False).fit(binary).single()
        pooled = tmle(n_folds=5)
        for nuisance in (
            fold_fit.nuisance,
            repeated.repeats[0].nuisance,
            in_sample.nuisance,
        ):
            with pytest.raises(DataError, match="with the estimator that fitted them"):
                pooled.retarget(binary, nuisance, estimands=("ate",))
        assert folds.retarget(binary, fold_fit.nuisance, estimands=("ate",))[0]["ate"].psi

    def test_a_longitudinal_refit_on_copies_or_mixed_counts_has_no_key(self) -> None:
        """No longitudinal refit is classified, so a count of copies licenses nothing."""
        fit = _longitudinal(5, repeats=3)
        n = fit.data.n
        a, b = random_partition(n, 5, seed=1), random_partition(n, 5, seed=2)
        ten = random_partition(n, 10, seed=3)
        for frozen in ((a, a, b), (b, ten, ten)):
            again = fit.estimator.refit(fit.data, frozen_folds=frozen)
            assert again.config.support_key is None
            labels = {e.support.label for e in again.estimates.values()}
            assert labels == {"experimental"}

    @pytest.mark.parametrize("counts", [(5, 10, 10), (10, 5, 5)])
    def test_frozen_splits_of_mixed_counts_match_no_row(
        self, binary: CausalData, counts: tuple[int, ...]
    ) -> None:
        frozen = tuple(
            tmle(n_folds=count)._folds(binary, seed) for seed, count in enumerate(counts)
        )
        again = tmle(n_folds=5, repeats=3).refit(binary, frozen_folds=frozen)
        assert fold_options(again.config.support_key) == {"outer_folds": (5, 10), "repeats": 3}
        support = again.estimates["ate"].support
        assert (support.label, support.row) == ("experimental", None)
        assert (
            "The fit's splits have 5 and 10 folds; the nearest row's study measured repeated fits "
            "of 5 folds only." in support.reason
        )
        assert "outer_folds" not in plain_support_reason(support.reason)

    def test_a_cluster_capped_longitudinal_fit(self) -> None:
        frame = multivalue_panel(n=400, seed=3).assign(id=np.arange(400) // 100)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            result = LTMLE(
                {"never": 0, "always": 1},
                reference="never",
                n_folds=10,
                random_state=0,
                simultaneous=False,
                outcome_learner=linear_in_sample()["outcome_learner"],
                treatment_learner=linear_in_sample()["treatment_learner"],
                censoring_learner=linear_in_sample()["treatment_learner"],
            ).fit(LongitudinalData.from_frame(frame, id="id", **COLUMNS))
        assert fold_options(result.config.support_key) == {"single_split_folds": 4}

    def test_an_in_sample_fit_holds_no_fold_option(self, binary: CausalData) -> None:
        assert split_options(1) == split_options(1, repeats=3) == {}
        assert fold_options(point_key(tmle(cross_fit=False), binary, ("ate",))[0]) == {}
        assert fold_options(_longitudinal(1).config.support_key) == {}


class TestMutations:
    """Each mutation of the comparison or of the key moves a label this module pins."""

    def test_an_equality_would_leave_ten_folds_off_a_five_fold_row(
        self, binary: CausalData, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        estimator = tmle(n_folds=10, outcome_by_arm=True)
        key, learners = point_key(estimator, binary, ("ate",))
        rows = [ROWS["T53.stacked.binary"]]
        assert classify_key(key, learners, rows=rows).row is rows[0]
        monkeypatch.setattr(_support, "option_covered", lambda name, fit, row: fit == row)
        assert classify_key(key, learners, rows=rows).row is None

    def test_a_range_would_put_ten_folds_on_a_two_fold_evaluated_row(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        row = ROWS["T04"]
        options = tuple(sorted({**dict(row.key.options), "evaluation_folds": 10}.items()))
        key = replace(row.key, options=options)
        assert classify_key(key, {}, rows=[row]).row is None
        original = _support.option_covered
        ranges = _support.RANGE_OPTIONS | {"evaluation_folds"}
        monkeypatch.setattr(_support, "RANGE_OPTIONS", ranges)
        monkeypatch.setattr(
            _support,
            "option_covered",
            lambda name, fit, held: original(
                "single_split_folds" if name == "evaluation_folds" else name, fit, held
            ),
        )
        assert classify_key(key, {}, rows=[row]).row is row

    def test_a_key_without_the_axis_would_read_supported_at_two_folds(
        self, binary: CausalData, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        def without(key: SupportKey) -> SupportKey:
            options = tuple(pair for pair in key.options if pair[0] not in FOLD_OPTIONS)
            return replace(key, options=options)

        row = ROWS["T02.binary"]
        key, learners = point_key(tmle(n_folds=2), binary, ARMS)
        assert classify_key(key, learners, rows=[row]).row is None
        bare = replace(row, key=without(row.key))
        assert classify_key(without(key), learners, rows=[bare]).row is bare
        monkeypatch.setattr(_support, "split_options", lambda *_, **__: {})
        dropped, _ = point_key(tmle(n_folds=2), binary, ARMS)
        assert dropped == without(key)
        assert classify_key(dropped, learners, rows=[row]).row is None


def test_no_row_was_measured_above_ten_folds() -> None:
    """``cv-tmle.md`` says so: a label above ten folds rests on the argument stated there."""
    assert max(_support_folds.MEASURED_FOLDS.values()) == 10
