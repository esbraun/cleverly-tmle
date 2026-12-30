"""The declaration of ``snmm-clustered-thin`` (X318).

The cells, sizes and bands are the declared ones; the size gives the gates the power the study
states; each gate fails on a deliberately broken input; the laws have the truths, the clusters and the
thin rows they claim; and the controls change the reference and nothing else.
"""

from __future__ import annotations

import dataclasses
import math
from typing import Any

import numpy as np
import pandas as pd
import pytest
from scipy import stats

from cleverly.exceptions import CleverlyError
from cleverly.inference import _projection_leverage
from cleverly.utils.quantiles import beta_quantile
from tests.canonical import property_differential
from tests.studies import snmm_clustered_thin as study
from tests.studies import snmm_clustered_thin_properties as properties
from tests.studies import snmm_near_floor as near
from tests.studies.evidence.manifest import read_rows
from tests.studies.evidence.schema import REPLICATE_COLUMNS
from tests.unit.test_snmm_near_floor_design import _pass_probability, _ratio_probability
from tests.unit.test_study_provenance import _required_from

pytestmark = pytest.mark.xdist_group("snmm_clustered_thin_design")

GATED = [(cell, estimate) for cell in study.CELLS.values() for estimate in cell.gated]
THIN = [(cell, estimate) for cell, estimate in GATED if cell.kind == "thin"]


def _rng(name: str, replicate: int = 0, attempt: int = 0) -> Any:
    return study.sample_rng(name, replicate, attempt, study.SMOKE_SEED)


def test_the_cells_sizes_and_bands_are_the_declared_ones() -> None:
    assert {name: cell.kept for name, cell in study.CELLS.items()} == {
        "spread0": 60_000,
        "spread1": 60_000,
        "sizes": 60_000,
        "packed": 60_000,
        "dense": 20_000,
        "dense40": 160_000,
        **dict.fromkeys(("uneven", "mid", "few", "weighted", "skewed"), 10_000),
    }
    assert sum(cell.kept for cell in study.CELLS.values()) == 470_000
    assert {name: cell.gated for name, cell in study.CELLS.items() if cell.gated} == {
        "spread0": ("first", "modifier"),
        "spread1": ("modifier", "contrast", "level_a"),
        "sizes": ("first", "modifier"),
        "packed": ("first", "modifier"),
        "dense": ("first", "second", "modifier", "contrast"),
        "dense40": ("first", "second", "modifier", "contrast"),
    }
    assert {name: cell.widths for name, cell in study.CELLS.items() if cell.widths} == {
        "spread0": ("second", "contrast"),
        "spread1": ("first", "second"),
        "sizes": ("second", "contrast"),
        "packed": ("second", "contrast"),
        "dense": ("first", "second", "modifier", "contrast"),
    }
    clusters = {name: (len(cell.sizes), cell.n) for name, cell in study.CELLS.items()}
    assert clusters["sizes"] == clusters["dense"] == (150, 2_000)
    assert clusters["packed"] == clusters["uneven"] == (200, 2_000)
    assert clusters["dense40"] == (40, 2_000) and clusters["few"] == (30, 1_200)
    assert study.COVERAGE_BANDS == {"thin": (0.94, 0.97), "dense": (0.935, 0.965)}
    assert (study.SE_RATIO_BAND, study.WIDTH_LIMIT) == ((0.93, 1.07), 1.005)
    assert (study.WITHHELD_LIMIT, study.LOW_COUNT, study.NOMINAL) == (0.01, 3.8, 0.95)
    assert (study.REPORTED, study.PRIMARY_REPLICATES) == (10_000, 2_000)


def test_the_laws_and_seeds_are_the_declared_ones() -> None:
    packed = {"packed": (4, 2, 2, 2), "uneven": (6, 2, 2, 2, 1), "mid": 20, "few": 10}
    for name, cell in study.CELLS.items():
        assert cell.thin == packed.get(name), name
        assert cell.shared == (1.0 if name in ("packed", "uneven") else 0.5), name
        rare = {"spread1": 1, "dense": None, "dense40": None}.get(name, 0)
        assert cell.rare == rare, name
        assert (cell.weighted, cell.skewed) == (name == "weighted", name == "skewed"), name
    assert (study.LEAST_ROWS, study.THIN_MASS, study.LOG_WEIGHT_SD) == (6, 0.000514, 0.5)
    seeds = (study.SEED, study.RESAMPLING_SEED, study.PROPERTY_SEED, study.SMOKE_SEED)
    assert (*seeds, study.PILOT_SEED) == tuple(range(2026122331, 2026122336))


def test_the_roles_follow_the_gates() -> None:
    roles = {cell.cell: cell.role for cell in properties.declared_cells()}
    assert set(roles) == set(study.PROPERTY_CELLS[study.FAMILY])
    positive = {
        study.property_cell(cell.name, estimate)
        for cell in study.CELLS.values()
        for estimate in {*cell.gated, *cell.widths}
    }
    controls = {study.property_cell(c.name, e, study.FIT_WIDE) for c, e in THIN}
    controls |= {study.property_cell("packed", e, study.MOMENT) for e in ("first", "modifier")}
    assert {name for name, role in roles.items() if role == "positive"} == positive
    assert {name for name, role in roles.items() if role == "control"} == controls
    assert len(controls) == 9 + 2


def test_the_size_gives_the_gates_the_stated_power() -> None:
    thin, dense = study.COVERAGE_BANDS["thin"], study.COVERAGE_BANDS["dense"]
    size = study.THIN_KEPT
    for coverage, power in ((0.943, 0.705), (0.945, 0.996), (0.9465, 0.99999)):
        assert _pass_probability(coverage, size, *thin) == pytest.approx(power, abs=6e-4)
    for coverage in (0.95, 0.957, 0.96, 0.965):
        assert _pass_probability(coverage, size, *thin) > 0.9999
    assert _pass_probability(0.92, size, *thin) < 1e-100
    assert _pass_probability(0.945, study.DENSE_KEPT, *dense) > 0.9995
    # The moment control covers 0.914 to 0.917 in the pilot, so it fails the band from below.
    assert _pass_probability(0.917, size, *thin) < 1e-6
    # The reason for the size of ``dense40``: its modifier covers about 0.939.
    assert _pass_probability(0.9392, study.SWITCH_KEPT, *dense) > 0.999
    assert _pass_probability(0.9392, size, *dense) == pytest.approx(0.950, abs=2e-3)


#: The coverage and the root-mean-square SE ratio of each gated estimate, pooled over the sizing pilot
#: and the design review's fits, both on roots of their own.
PROJECTED = {
    ("spread0", "first"): (0.9540, 1.007),
    ("spread0", "modifier"): (0.9551, 1.006),
    ("spread1", "modifier"): (0.9538, 0.993),
    ("spread1", "contrast"): (0.9517, 0.991),
    ("spread1", "level_a"): (0.9507, 0.991),
    ("sizes", "first"): (0.9540, 1.018),
    ("sizes", "modifier"): (0.9529, 1.017),
    ("packed", "first"): (0.9569, 0.976),
    ("packed", "modifier"): (0.9556, 0.977),
    ("dense", "first"): (0.9462, 0.994),
    ("dense", "second"): (0.9474, 1.002),
    ("dense", "modifier"): (0.9445, 1.000),
    ("dense", "contrast"): (0.9473, 0.997),
    ("dense40", "first"): (0.948, 0.995),
    ("dense40", "second"): (0.949, 0.992),
    ("dense40", "modifier"): (0.9392, 0.985),
    ("dense40", "contrast"): (0.948, 0.994),
}
#: The highest pooled coverage of the fit-wide control, and of the moment control.
CONTROLS = {study.FIT_WIDE: (9, 0.902), study.MOMENT: (2, 0.911)}


def test_the_whole_study_passes_together_with_the_stated_probability() -> None:
    assert set(PROJECTED) == {(cell.name, estimate) for cell, estimate in GATED}
    each = {}
    for (name, estimate), (coverage, ratio) in PROJECTED.items():
        cell = study.CELLS[name]
        band = study.COVERAGE_BANDS[cell.kind]
        each[name, estimate] = _pass_probability(coverage, cell.kept, *band) * _ratio_probability(
            ratio, cell.kept
        )
    rest = 1.0
    for count, coverage in CONTROLS.values():
        # The exact interval lies wholly below 0.95, which is also outside the band's floor.
        hits = np.arange(study.THIN_KEPT)
        below = hits[beta_quantile(0.995, hits + 1, study.THIN_KEPT - hits) < study.NOMINAL][-1]
        rest *= float(stats.binom.cdf(below, study.THIN_KEPT, coverage)) ** count
    # The primary phase: its coverage floor at the lowest projected coverages, its bias margin of a
    # quarter of an SD, and its SE-ratio band. The mean SE over the SD is 0.89 for the two thin
    # estimates of ``packed`` in the pooled pilots and about 0.94 or more elsewhere, and its Monte Carlo SE is
    # 0.71 / sqrt(size).
    size, margins = study.PRIMARY_REPLICATES, study.STUDY.margins
    hits = np.arange(1, size + 1)
    least = hits[beta_quantile(0.005, hits, size - hits + 1) >= margins.coverage_floor][0]
    rows = len(study.PRIMARY_CELLS) * len(study.TARGETS)
    primary = float(stats.binom.sf(least - 1, size, 0.9392)) * float(
        stats.binom.sf(least - 1, size, 0.9445)
    ) ** (rows - 1)
    half = stats.norm.ppf(0.995) / math.sqrt(size)
    primary *= float(1 - 2 * stats.norm.sf((0.25 - half) * math.sqrt(size))) ** rows
    error = 0.71 / math.sqrt(size)
    floor = margins.se_ratio_sanity[0] + stats.norm.ppf(0.995) * error
    for ratio, count in ((0.89, 2), (0.935, rows - 2)):
        primary *= float(stats.norm.sf((floor - ratio) / error)) ** count
    joint = rest * primary * math.prod(each.values())
    assert rows == 24 and joint > 0.99
    assert joint / each["dense40", "modifier"] > 0.99


def test_a_smoke_and_the_pilot_never_draw_a_declared_sample() -> None:
    whole, smoke = properties.payloads(), properties.payloads(3)
    assert len(whole) == len(set(whole)) == 470_000
    assert {key[3] for key in whole} == {study.PROPERTY_SEED}
    assert {key[3] for key in smoke} == {study.SMOKE_SEED}
    assert len({cell.code for cell in study.CELLS.values()}) == len(study.CELLS)
    roots = {study.PROPERTY_SEED, study.SMOKE_SEED, study.PILOT_SEED, study.SEED}
    others = {near.PROPERTY_SEED, near.SMOKE_SEED, near.SEED, near.RESAMPLING_SEED}
    assert len(roots | others | {study.RESAMPLING_SEED}) == 9


def test_the_record_lists_every_module_the_run_imports() -> None:
    required = _required_from(study.STUDY.runner_module, study.STUDY.properties_module)
    assert required == set(study.STUDY.modules)


# ---- the laws ------------------------------------------------------------------------------------


@pytest.mark.parametrize("name", list(study.CELLS))
def test_each_law_has_its_clusters_and_its_thin_rows(name: str) -> None:
    cell = study.CELLS[name]
    counts = []
    for replicate in range(20):
        frame = study.draw(cell, _rng(name, replicate))
        assert tuple(frame["id"].value_counts(sort=False)) == cell.sizes
        assert ("weight" in frame) == cell.weighted
        if cell.rare is None:
            share = frame.loc[frame["A1"] == 1, "A2"].mean()
            assert abs(share - 0.5) < 0.1
            continue
        thin = frame[(frame["A1"] == 1) & (frame["A2"] == cell.rare)]
        counts.append(len(thin))
        if isinstance(cell.thin, tuple):
            held = sorted(thin["id"].value_counts(), reverse=True)
            assert held == sorted(cell.thin, reverse=True)
    if isinstance(cell.thin, int):
        assert set(counts) == {cell.thin}
    elif cell.rare is not None and cell.thin is None:
        assert min(counts) == study.LEAST_ROWS and max(counts) > study.LEAST_ROWS


def test_the_scattered_count_is_the_binomial_given_six() -> None:
    cell = study.CELLS["spread0"]
    code, a = np.repeat(np.arange(250), 8), np.ones(cell.n)
    rng = _rng("spread0")
    counts = np.array([len(study.thin_rows(cell, rng, code, a)) for _ in range(4_000)])
    support = np.arange(6, 40)
    weight = stats.binom.pmf(support, cell.n, study.THIN_MASS)
    weight /= weight.sum()
    mean = float(support @ weight)
    error = math.sqrt(float((support - mean) ** 2 @ weight) / len(counts))
    assert counts.min() == 6 and abs(counts.mean() - mean) < 4 * error


def test_the_truths_are_the_laws_own() -> None:
    """By differencing the outcome formula at the mean of L2 given the history."""

    def mean(w: float, a: int, b: int) -> float:
        return float(study.outcome_mean(w, a, 0.5 * w + 0.5 * a, b))

    truths = study.TRUTHS
    for w in (0.0, 1.0):
        assert mean(w, 1, 0) - mean(w, 0, 0) == pytest.approx(truths["first"])
        assert mean(w, 0, 1) - mean(w, 0, 0) == pytest.approx(truths["second"])
        interaction = mean(w, 1, 1) - mean(w, 1, 0) - truths["second"]
        assert interaction == pytest.approx(truths["modifier"])
        assert mean(w, 1, 1) - mean(w, 0, 0) == pytest.approx(truths["contrast"])
    # P(W = 1) averages 1/2 over the clusters, and the outcome is linear in W.
    assert mean(0.5, 0, 0) == pytest.approx(truths["level_n"])
    assert mean(0.5, 1, 1) == pytest.approx(truths["level_a"])


@pytest.mark.parametrize("name", ["spread0", "packed", "skewed"])
def test_the_noise_is_centred_shared_and_apart_from_the_thin_rows(name: str) -> None:
    cell = study.CELLS[name]
    noise, thin, products = [], [], []
    for replicate in range(150):
        frame = study.draw(cell, _rng(name, replicate))
        error = frame["Y"] - study.outcome_mean(frame["W"], frame["A1"], frame["L2"], frame["A2"])
        noise.append(error.mean())
        thin.append(error[(frame["A1"] == 1) & (frame["A2"] == cell.rare)].mean())
        pair = error.to_numpy().reshape(len(cell.sizes), -1)
        products.append(float(np.mean(pair[:, 0] * pair[:, 1])))
    for values in (noise, thin):
        assert abs(np.mean(values)) < 4 * np.std(values) / math.sqrt(len(values))
    spread = np.std(products) / math.sqrt(len(products))
    assert abs(np.mean(products) - cell.shared**2) < 4 * spread


# ---- one kept fit --------------------------------------------------------------------------------


def _first_fit(name: str) -> Any:
    cell = study.CELLS[name]
    for attempt in range(20):
        rng = _rng(name, 0, attempt)
        frame = study.draw(cell, rng)
        try:
            with np.testing.suppress_warnings() as quiet:
                quiet.filter(UserWarning)
                return frame, study.fit(frame, state := int(rng.integers(2**31))), state
        except CleverlyError as error:
            assert near.refusal_kind(error) != "unclassified"
    raise AssertionError(name)


@pytest.mark.parametrize("name", ["spread0", "packed", "few", "weighted"])
def test_the_fit_wide_control_is_the_fit_without_the_rule(
    name: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The control equals a fit of the library with the counts of the deciding clusters removed."""
    frame, result, state = _first_fit(name)
    monkeypatch.setattr(_projection_leverage, "deciding_clusters_df", lambda shares: math.inf)
    with np.testing.suppress_warnings() as quiet:
        quiet.filter(UserWarning)
        before = study.fit(frame, state)
    for estimate in study.ESTIMATES.values():
        control = study.fit_wide(result, estimate)
        assert control.reference_df == before[estimate].reference_df
        np.testing.assert_allclose(control.ci, before[estimate].ci, rtol=1e-12)
        assert control.variance == result[estimate].variance
    first = study.ESTIMATES["first"]
    assert result[first].reference_df < 12
    assert np.diff(result[first].ci) > 1.05 * np.diff(study.fit_wide(result, first).ci)


def test_the_moment_control_is_the_floored_satterthwaite_df() -> None:
    _, result, _ = _first_fit("packed")
    name = study.ESTIMATES["first"]
    totals = np.bincount(result.data.cluster, weights=result[name].influence_curve)
    squares = totals[totals != 0] ** 2
    df = 2 * squares.sum() ** 2 / np.sum((squares - squares.mean()) ** 2)
    control = study.moment(result, name)
    assert control.reference_df == pytest.approx(max(df, 5.0), rel=1e-9)
    half = stats.t.ppf(0.975, control.reference_df) * control.std_error
    np.testing.assert_allclose(control.ci, (control.psi - half, control.psi + half), rtol=1e-9)


def test_a_key_writes_exactly_the_cells_it_names() -> None:
    key = next(key for key in properties.payloads(2) if key[:2] == ("packed", 1))
    rows = properties._fit(key, None)
    assert [f"{study.FAMILY}/{row['cell']}" for row in rows] == properties._cells_of(key)
    assert all(set(properties.COLUMNS) == set(row) for row in rows)
    pd.testing.assert_frame_equal(pd.DataFrame(rows), pd.DataFrame(properties._fit(key, None)))
    # Past the reported count only the gated estimates and their controls are written.
    late = ("packed", study.REPORTED, study.THIN_KEPT, study.SMOKE_SEED)
    assert properties._readings(late) == [
        (estimate, reading)
        for reading in (study.SHIPPED, study.FIT_WIDE, study.MOMENT)
        for estimate in ("first", "modifier")
    ]


def test_a_refused_and_a_withheld_attempt_are_counted_and_redrawn(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    cell = study.CELLS["spread0"]
    real, calls = study.fit, []

    class Withheld(dict):  # type: ignore[type-arg]
        def __missing__(self, name: str) -> Any:
            return type("Estimate", (), {"supplies_inference": False})()

    def failing(frame: pd.DataFrame, random_state: int) -> Any:
        calls.append(random_state)
        if len(calls) == 1:
            raise CleverlyError("the information matrix is singular")
        if len(calls) == 2:
            raise CleverlyError("a message no entry names")
        return Withheld() if len(calls) == 3 else real(frame, random_state)

    monkeypatch.setattr(study, "fit", failing)
    kept = study.kept_fit(cell, lambda attempt: _rng("spread0", 0, attempt))
    assert kept.attempts == 4 and len(set(calls)) == 4
    lost = {reason: count for reason, count in kept.lost.items() if count}
    assert lost == {"separation": 1, "unclassified": 1, "withheld": 1}

    def broken(*_: object) -> object:
        raise ZeroDivisionError

    monkeypatch.setattr(study, "fit", broken)
    with pytest.raises(ZeroDivisionError):  # a defect is not a refusal
        study.kept_fit(cell, lambda attempt: _rng("spread0", 0, attempt))


# ---- the gates -----------------------------------------------------------------------------------


def _rows(
    cell: study.Cell, *, scale: float = 1.0, control: float = 0.84, wide: float = 1.0
) -> pd.DataFrame:
    """Calibrated rows of the readings a gate reads.

    ``scale`` multiplies the shipped standard error, ``control`` is the relative half-width of the
    controls of a gated estimate, and ``wide`` the shipped width of an estimate whose width is gated.
    """
    rng = np.random.default_rng(12)
    frames = []
    for estimate, reading in study.readings_of(cell):
        size = cell.replicates(estimate)
        if reading == study.SHIPPED:
            error = rng.normal(size=size)
        else:
            error = next(f for f in frames if f["cell"].iloc[0].endswith(f"{estimate}__deciding"))[
                "estimate"
            ].to_numpy()
        half = scale if reading == study.SHIPPED else control if estimate in cell.gated else 1.0
        if cell.kind == "dense" and reading != study.SHIPPED:
            half = 1.0
        stretch = wide if reading == study.SHIPPED and estimate in cell.widths else 1.0
        frames.append(
            pd.DataFrame(
                {
                    "cell": study.property_cell(cell.name, estimate, reading),
                    "replicate": np.arange(size),
                    "estimate": error,
                    "std_error": half,
                    "covered": (np.abs(error) <= 1.959964 * half).astype(int),
                    "width": 2 * 1.959964 * half * stretch,
                    "fit_attempts": 1,
                    **{f"lost_{reason}": 0 for reason in study.LOST},
                }
            )
        )
    return pd.concat(frames, ignore_index=True)


def _verdicts(rows: pd.DataFrame) -> dict[str, set[bool]]:
    table = study.gate_table(rows)
    return {gate: set(group["passed"]) for gate, group in table.groupby("gate")}


def test_every_gate_passes_on_calibrated_rows_and_fails_on_its_defect(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # The bootstrap at the declared 10,000 draws takes a minute a cell; its band is wide of these.
    margins = dataclasses.replace(near.STUDY.margins, bootstrap_replicates=200)
    monkeypatch.setattr(near, "STUDY", dataclasses.replace(near.STUDY, margins=margins))
    packed, dense = study.CELLS["packed"], study.CELLS["dense"]
    gates = ("coverage", "se_ratio", "withheld", "width", "control", "moment")
    assert _verdicts(_rows(packed)) == {gate: {True} for gate in gates}
    short = _verdicts(_rows(packed, scale=0.92))
    assert short["coverage"] == short["se_ratio"] == {False}
    # A control that is calibrated, or that covers too much, is no control.
    for control in (1.0, 1.2):
        blind = _verdicts(_rows(packed, control=control))
        assert blind["control"] == blind["moment"] == {False}
    assert _verdicts(_rows(packed, wide=1.01))["width"] == {False}
    for reason in ("withheld", "unclassified"):
        rows = _rows(packed)
        hit = rows["replicate"] % 50 == 0
        rows.loc[hit, "fit_attempts"] = 2
        rows.loc[hit, f"lost_{reason}"] = 1
        assert _verdicts(rows)["withheld"] == {False}
    verdicts = _verdicts(_rows(dense))
    assert verdicts == {gate: {True} for gate in ("coverage", "se_ratio", "withheld", "width")}


def test_the_gate_table_names_every_declared_gate_once() -> None:
    rows = property_differential.synthetic_rows(properties)
    table = study.gate_table(rows)
    assert not table.duplicated(["gate", "cell"]).any()
    assert table["gate"].value_counts().to_dict() == {
        "coverage": 17,
        "se_ratio": 17,
        "withheld": 17,
        "width": 12,
        "control": 9,
        "moment": 2,
    }
    summary = properties.summarize_properties(rows)
    assert set(summary["cell"]) == set(study.PROPERTY_CELLS[study.FAMILY])
    assert summary.loc[summary["role"] == "diagnostic", "passed"].all()


def test_the_attempt_and_reference_tables_read_the_rows() -> None:
    rows = property_differential.synthetic_rows(properties)
    hit = rows["cell"].str.startswith("mid__")
    rows.loc[hit, "fit_attempts"] = 2
    rows.loc[hit, "lost_separation"] = 1
    rows.loc[rows["cell"] == "mid__first__deciding", ["deciding", "reference_df"]] = [3.5, np.nan]
    attempts = study.attempt_table(rows)
    assert list(attempts["cell"]) == list(study.CELLS)
    row = attempts.set_index("cell").loc["mid"]
    assert (row["share_kept"], row["share_separation"], row["share_withheld"]) == (0.5, 0.5, 0.0)
    references = study.reference_table(rows).set_index(["cell", "estimate"])
    assert len(references) == len(study.CELLS) * len(study.ESTIMATES)
    changed, other = references.loc[("mid", "first")], references.loc[("mid", "second")]
    assert (changed["least_count"], changed["share_low_count"]) == (3.5, 1.0)
    assert (changed["share_t_reference"], other["share_t_reference"]) == (0.0, 1.0)


def test_the_primary_rows_have_the_schema_and_the_declared_estimands() -> None:
    rows = pd.DataFrame(study.primary_rows("spread0", 0))
    assert set(REPLICATE_COLUMNS) <= set(rows)
    assert list(rows["estimand"]) == [study.ESTIMATES[name] for name in study.TARGETS]
    frame, truths = study.draw_from_seed("spread0", study.PRIMARY_N, 5)
    assert len(frame) == study.PRIMARY_N and set(truths) == set(rows["estimand"])
    assert all(study.CELLS[name].n == study.PRIMARY_N for name in study.PRIMARY_CELLS)
    with pytest.raises(ValueError, match="declared at n"):
        study.draw_from_seed("spread0", 500, 5)


# ---- the committed run ---------------------------------------------------------------------------


def _committed(columns: tuple[str, ...]) -> pd.DataFrame:
    return read_rows(study.STUDY.artifact("property-replicates.parquet"), columns=list(columns))


def test_every_committed_truth_is_the_laws_own() -> None:
    rows = _committed(("cell", "truth"))
    published = rows.groupby("cell")["truth"].agg(["min", "max"])
    assert set(published.index) == set(study.PROPERTY_CELLS[study.FAMILY])
    for name, row in published.iterrows():
        _, estimate, _ = study.split_name(str(name))
        assert row["min"] == row["max"] == study.TRUTHS[estimate], name


def test_the_committed_run_kept_the_declared_fits_and_its_tables_recompute() -> None:
    rows = _committed(("cell", "replicate", *properties.SIDE_COLUMNS))
    counts = rows.groupby("cell")["replicate"].agg(["size", "nunique"])
    for name, row in counts.iterrows():
        cell, estimate, _ = study.split_name(str(name))
        assert row["size"] == row["nunique"] == cell.replicates(estimate), name
    for table, file in (
        (study.attempt_table(rows), study.ATTEMPTS_FILE),
        (study.reference_table(rows), study.REFERENCES_FILE),
    ):
        committed = pd.read_csv(study.STUDY.artifact(file))
        pd.testing.assert_frame_equal(table, committed, check_dtype=False)
