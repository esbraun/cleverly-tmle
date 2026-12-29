"""The registered in-sample studies against the width of their own fits.

The width condition (:mod:`cleverly._design_width`) must leave a row its evidence: at least 99.5%
of the draws of every gated cell of a supported in-sample row stay inside their limit. This module
fits one replicate of each study's primary, and one registered case of every point row, at the sizes
the studies ran. It draws the cells whose units are random near a limit, recomputes the designs that
:data:`~cleverly._support_rows.STUDIED_DESIGNS` takes from a registered study, and pins the one
registered cell that moves.
"""

from __future__ import annotations

import importlib
import io
import json
import warnings
from typing import Any

import pandas as pd
import pytest

from cleverly import _support
from cleverly._design_width import (
    DesignWidth,
    StudiedDesign,
    design_columns,
    design_width,
    states_wide_design,
)
from cleverly._support import classify, registered_rows, support_for
from cleverly._support_rows import (
    DESIGN_WIDTH_LIMIT,
    LEARNED_RULE_DESIGN,
    POINT_ROWS,
    STUDIED_DESIGNS,
)
from cleverly.data import CausalData
from cleverly.estimators import TMLE
from cleverly.longitudinal import estimator as engine
from tests.studies import (
    canonical_full_refit_bootstrap,
    clustered_few_cluster_properties,
    clustered_in_sample_properties,
    projection_compositions,
    projection_compositions_properties,
    replicate_weight_tmle,
    support_cases,
)
from tests.studies import clustered_few_cluster_tmle as few
from tests.studies import clustered_in_sample_tmle as clustered
from tests.studies import longitudinal_width_counts as counts
from tests.studies.evidence.registry import registered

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


# ------------------------------------------------------------------------------ every study

#: The rows whose cells ran past a limit and were experimental before the width was read: four
#: columns per arm on 24 to 100 effective units of a replicate design.
PAST = "T59."

#: Studies whose primary run is slow here. Their rows' own cases below read the same fits.
SLOW = frozenset({"two-phase-tmle", "vector-mtp"})

#: Studies whose primary run reads no width: no outcome regression on the covariates, a learner
#: outside the Donsker classes, a longitudinal engine, or no primary of its own.
UNREAD = frozenset(
    {
        "adaptive-iptw",
        "band-t-reference",
        "clustered-few-cluster-tmle",
        "ctmle-oat-per-arm",
        "ctmle-oat-per-arm-strata-missing",
        "default-simultaneous-bands",
        "full-refit-bootstrap-and-derived-contrasts",
        "incremental-interventions",
    }
)


def in_sample_studies() -> list[Any]:
    """The registered studies that an in-sample point row names."""
    named = {
        slug for row in POINT_ROWS if "in_sample" in row.key.splitting for slug in row.evidence
    }
    return [study for study in registered() if study.slug in named - SLOW]


@pytest.mark.parametrize("study", in_sample_studies(), ids=lambda study: study.slug)
def test_a_replicate_of_each_primary_stays_inside(study: Any, widths: Any) -> None:
    module = importlib.import_module(study.runner_module)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        module.draw_and_fit(replicates=1, n=study.n, n_jobs=1)
    assert bool(widths) == (study.slug not in UNREAD)
    past = {(row, width.columns, width.unit) for row, width in widths if width.past}
    # The replicate fits match no row: their sparse arms keep them experimental (``PAST``).
    allowed = {(None, 4, "arm_clusters")} if study.slug == "replicate-weight-tmle" else set()
    assert past == allowed


CASES = [
    case
    for case in support_cases.CASES
    if any(case.row == row.id and "in_sample" in row.key.splitting for row in POINT_ROWS)
]


def test_each_rows_own_case_stays_inside() -> None:
    read = 0
    for case in CASES:
        found = support_cases.classification(case)
        width = found.design_width
        if width is None:
            # A structural stand-in with the default learners, no outcome regression, or a
            # learner that is not Donsker. The studies' primaries above fit every other row but
            # D07.estimated_g, T16.* and T31.incremental, whose cells hold at most 4 columns on
            # at least 500 rows.
            continue
        read += 1
        assert width.past == case.row.startswith(PAST), case.row
        assert found.label == ("experimental" if width.past else "supported"), case.row
    assert read >= 60


@pytest.mark.parametrize("row", ["T33.density", "T33.classifier", "T34", "T53.in_sample.binary"])
def test_a_named_case_reads_a_width(row: str) -> None:
    """The vector rows and an outcome by arm: the case above is not passing on a missing width."""
    case = next(case for case in CASES if case.row == row)
    width = support_cases.classification(case).design_width
    assert width is not None
    assert width.columns > 0


def test_the_full_refit_bootstrap_study_stays_inside() -> None:
    """Its point fits read cell means of one treatment and one covariate."""
    study = importlib.import_module("tests.studies.full_refit_bootstrap_properties")
    counted = design_columns(study.end_law.CellMeans(), 2, 1, indicators=True)
    assert (counted.total, counted.lower_bound) == (3, False)
    fewest = min(
        spec["n"] for spec in canonical_full_refit_bootstrap.CELLS if spec["law"] == "point"
    )
    assert counted.total / fewest <= DESIGN_WIDTH_LIMIT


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
            .estimate(**{**study.learners(group), "n_bootstrap": 2}, random_state=0)
        )
    (read_row, width), *_ = widths
    assert read_row is not None
    assert read_row.startswith(row)
    assert (width.columns, width.unit) == (18, "arm_rows")
    for estimate in fit.estimates.values():
        assert OPENING not in estimate.support.reason
        assert estimate.bootstrap is not None
        assert OPENING not in estimate.bootstrap.support.reason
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
    (pair,) = [item for item in STUDIED_DESIGNS["T11.in_sample"] if item.unit == "equal_clusters"]
    assert pair == StudiedDesign(3, min(few.CLUSTER_COUNTS), "equal_clusters")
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
    assert "in the smallest treatment group" in reason
    assert "is evaluated on the same rows. This label extends to 0.02 for this kind of" in reason
    assert "narrow" not in reason


# ------------------------------------------------------------------------------ learned rules


def test_the_learned_rule_design_is_its_studies() -> None:
    """The widest learner and the fewest rows of the gated in-sample learned-rule cells."""
    from tests.studies import learned_rule_in_sample, learned_rule_optimal_compositions
    from tests.studies._learned_rule_in_sample_law import InteractionLogistic

    fewest = min(learned_rule_in_sample.PRIMARY_N, learned_rule_optimal_compositions.PRIMARY_N)
    assert (InteractionLogistic().cleverly_design_columns(3), fewest) == LEARNED_RULE_DESIGN


# ----------------------------------------------------------------------- longitudinal studies


#: Longitudinal studies whose primary takes a minute here. No counted draw of them passes a limit.
SLOW_LONGITUDINAL = frozenset({"mtp-boundaries", "survival-ctmle"})

#: The study whose primary fits pass the bound of its R comparator. No row covers a number, so the
#: count gives those fits no row. Its property fits are at the default.
NUMBERED_LONGITUDINAL = frozenset({"longitudinal-repeated-outcome"})


def longitudinal_studies() -> list[str]:
    """The registered studies whose primary scores an in-sample longitudinal row."""
    named = {slug for slug, cell in counts.scored() if cell.startswith("primary/")}
    return sorted(named - SLOW_LONGITUDINAL - NUMBERED_LONGITUDINAL)


def designs_of(row: str, kind: str, interval: str) -> list[counts.Design]:
    """The designs that the package registers for one row and one kind of interval."""
    return [
        (pair.role, pair.unit, pair.visit, pair.horizon, pair.columns, pair.units)
        for pair in STUDIED_DESIGNS.get(row, ())
        if (pair.kind, pair.interval) == (kind, interval)
    ]


def counted(slug: str, draws: range, cells: frozenset[str] | None, **settings: Any) -> Any:
    out = io.StringIO()
    counts.Counter(slug, out, draws, cells).run(**settings)
    return counts.collect(out.getvalue().splitlines())


@pytest.mark.parametrize("slug", longitudinal_studies())
def test_a_replicate_of_each_longitudinal_primary_keeps_its_targets(
    slug: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Every scored estimate reads regressions inside the limit, or answered by a design.

    The records of the fit say the same, so the kind that the count gives a target is the kind of
    interval that the fit reports.
    """
    records: dict[tuple[str, str], list[Any]] = {}
    label = engine._FitWidths.label

    def kept_records(self: Any, estimates: Any) -> Any:
        labelled = label(self, estimates)
        for name, estimate in labelled.items():
            records.setdefault((self.row, name), []).append(estimate)
        return labelled

    monkeypatch.setattr(engine._FitWidths, "label", kept_records)
    found = counted(slug, range(1), None, properties_too=False)
    assert found
    for (row, kind, interval), cells in found.items():
        for (_, cell, name), _ in cells.items():
            if kind not in ("point", "wald", "wald_t", "wald_policy"):
                continue
            names = {member for own, member in records if own == row}
            for member in counts.members(cell, name, names):
                for estimate in records[row, member]:
                    assert not states_wide_design(estimate.support.reason), (row, member)
                    if name == member:
                        assert engine._shown_kind(estimate) == (kind, interval), (row, member)
    for shown, cells in found.items():
        for cell, draws in cells.items():
            assert counts.kept(draws, designs_of(*shown)) == 1.0, (shown, cell)


def registered_designs() -> list[tuple[Any, ...]]:
    return [
        (row, pair.kind, pair.interval, *design)
        for row, pairs in STUDIED_DESIGNS.items()
        for pair in pairs
        if pair.kind is not None
        for design in [
            (pair.role, pair.unit, pair.visit, pair.horizon, pair.columns, float(pair.units))
        ]
    ]


def test_the_longitudinal_designs_are_the_counted_ones() -> None:
    """``tests/studies/longitudinal_width_counts.py`` derives them, and nothing else sets one."""
    table = pd.read_csv(counts.DESIGNS)
    recorded = [tuple(row) for row in table.itertuples(index=False)]
    assert sorted(registered_designs()) == sorted(recorded)


def published_draws() -> dict[tuple[str, str], int]:
    """The replicates that each study published for each of its cells, but for the primary ones."""
    found = {}
    for study in registered():
        if study.slug in {slug for slug, _ in counts.scored()}:
            for row in pd.read_csv(study.artifacts / "properties.csv").itertuples():
                found[study.slug, f"{row.property}/{row.cell}"] = int(row.replicates)
    return found


def test_every_counted_cell_passed_and_keeps_its_draws() -> None:
    table = pd.read_csv(counts.CELLS)
    for item in table.itertuples():
        targets = counts.scored()[item.study, item.cell]
        assert (item.row, item.kind, item.interval, item.target) in targets
        assert item.kept >= KEPT, (item.row, item.cell)
    published = published_draws()
    for item in table.loc[table.inside < KEPT].itertuples():
        # A study of fewer replicates has no more draws to count.  A lost fit reads no width.
        full = min(counts.DRAWS, published.get((item.study, item.cell), counts.DRAWS))
        assert item.draws >= 0.99 * full, (item.study, item.cell)
    assert (table.loc[table.study.isin(SLOW_LONGITUDINAL), "inside"] == 1.0).all()
    recorded = set(zip(table.study, table.cell, strict=True))
    assert recorded == set(counts.scored())
    past = {tuple(row) for row in table.loc[table.inside < KEPT, ["row", "kind"]].to_numpy()}
    assert past == {(row, kind) for row, kind, *_ in registered_designs()}


def test_every_licensed_interval_is_counted() -> None:
    """A row that licenses an interval has a cell in the count, or a reason for none."""
    seen = {(row, kind) for targets in counts.scored().values() for row, kind, *_ in targets}
    licensed = {
        (row.id, kind)
        for row in registered_rows()
        if row.id in counts.in_sample_rows()
        for kind in row.kinds - {"point"}
    }
    assert licensed - seen == set(counts.UNCOUNTED)
    assert {item for item in seen if item[1] != "point"} <= licensed


def test_a_target_that_reads_no_regression_is_refused() -> None:
    """A learner that no count reads would otherwise pass as inside the limit."""
    ((slug, cell), targets) = next(iter(counts.scored().items()))
    row, _, _, name = next(iter(targets))
    line = {"study": slug, "cell": cell, "draw": 0, "row": row, "unread": None, "ratios": []}
    with pytest.raises(ValueError, match="reads no regression"):
        counts.collect([json.dumps({**line, "reads": {name: []}})])


def test_two_fits_of_a_draw_that_differ_are_refused() -> None:
    """One of them is scored, and the count cannot tell which."""
    ((slug, cell), targets) = next(iter(counts.scored().items()))
    row, _, _, name = next(iter(targets))
    line = {"study": slug, "cell": cell, "draw": 0, "row": row, "unread": None}
    fits = [
        json.dumps({**line, "reads": {name: [0]}, "ratios": [ratio]})
        for ratio in (
            ["outcome", "always", None, 2, 2, columns, 100.0, "plan_rows", 0.02, False]
            for columns in (1, 3)
        )
    ]
    with pytest.raises(ValueError, match="two fits"):
        counts.collect(fits)


def test_a_recount_of_one_cell_agrees_with_its_record() -> None:
    """The survival contrast at visit 2, past the limit in most draws and answered in all."""
    cell = "interval_calibration/static_t2__correctly_specified"
    slug = "canonical-ltmle-survival"
    draws = counted(slug, range(40), frozenset({cell}))["G11", "wald", "wald"]
    (own,) = [found for (_, name, _), found in draws.items() if name == cell]
    table = pd.read_csv(counts.CELLS)
    record = table[(table.study == slug) & (table.cell == cell) & (table.kind == "wald")]
    assert counts.kept(own, ()) == pytest.approx(record.inside.item(), abs=0.25)
    assert counts.kept(own, designs_of("G11", "wald", "wald")) == 1.0


@pytest.mark.parametrize("slug", sorted(counts.MASKED))
def test_the_count_without_a_fit_reads_what_a_fit_reads(slug: str) -> None:
    """The last node of a five-visit plan holds the only ratios past the limit."""
    module = importlib.import_module(counts.MASKED[slug][0])
    scenario = next(name for name in module.SCENARIO_N if name.endswith("categorical_k5_high"))
    cell = f"primary/{scenario}"
    line = next(line for line in counts.masked(slug, range(1)) if line["cell"] == cell)
    ((shown, quick),) = [
        (shown, cells[slug, cell, "ey_regimen[high]"])
        for shown, cells in counts.collect([json.dumps(line)]).items()
        if (slug, cell, "ey_regimen[high]") in cells
    ]
    assert quick[0]
    fitted = counted(slug, range(1), frozenset({cell}), properties_too=False)
    assert fitted[shown][slug, cell, "ey_regimen[high]"] == quick


def test_the_designs_of_a_cell_hold_all_but_its_extreme_draws() -> None:
    """Dropping a design, or counting one event fewer per column, is seen."""
    group = ("outcome", "events", 2, 2, 3)
    draws = [{group: float(40 + index)} for index in range(1_000)]
    (design,) = counts.candidates(draws)
    assert design == (*group, 45.0)
    assert counts.kept(draws, [design]) == KEPT
    assert counts.kept(draws, []) == 0.0
    assert counts.candidates([{group: 11.0}] * 6 + draws[6:]) == []
    assert counts.pruned([draws, [{group: 90.0}] * 10]) == [design]


def test_plans_with_different_columns_give_a_design_each() -> None:
    """A model of 31 columns on 200 rows does not run on the 40 rows of a model of 7."""
    wide, narrow = (("outcome", "plan_rows", 2, 2, columns) for columns in (31, 7))
    draws = [{wide: 200.0, narrow: 40.0}] * 200
    designs = counts.pruned([draws])
    assert sorted(designs) == sorted([(*wide, 200.0), (*narrow, 40.0)])
    assert not counts.answered({wide: 40.0}, designs)
