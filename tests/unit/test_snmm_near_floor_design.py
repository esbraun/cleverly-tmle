"""The declaration of ``snmm-near-floor`` (audit row X231).

The cells, sizes and bands are the declared ones; the size gives the gates the power the study
states and leaves the uncorrected interval none; each gate fails on a deliberately broken input; the
laws have the truths, the rare cell and the conditioning they claim; and the mutation arm changes the
curve and nothing else.
"""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
import pytest
from scipy.stats import binom, norm

from cleverly.exceptions import CleverlyError
from cleverly.utils.quantiles import beta_quantile
from tests.canonical import property_differential
from tests.studies import snmm_cell_floor as floor
from tests.studies import snmm_near_floor as study
from tests.studies import snmm_near_floor_properties as properties
from tests.studies.evidence.inference import clopper_pearson
from tests.studies.evidence.manifest import read_rows
from tests.studies.evidence.registry import ROOT
from tests.studies.evidence.schema import REPLICATE_COLUMNS
from tests.unit.test_study_provenance import _required_from

pytestmark = pytest.mark.xdist_group("snmm_near_floor_design")

GATED = [(cell, estimate) for cell in study.CELLS.values() for estimate in cell.gated]


def test_the_cells_sizes_and_bands_are_the_declared_ones() -> None:
    kept = {name: cell.kept for name, cell in study.CELLS.items() if cell.kind != "band"}
    assert kept == {
        "rare0": 60_000,
        "rare1": 60_000,
        "r04b": 60_000,
        "dense": 20_000,
        "weighted": 10_000,
        "clustered_equal": 10_000,
        "clustered_unequal": 10_000,
    }
    bands = [cell for cell in study.CELLS.values() if cell.kind == "band"]
    assert len(bands) == 24
    glm = {(cell.law, cell.n): cell.kept for cell in bands if cell.learner == "glm"}
    assert glm == {key: 40_000 if key[0] == "balanced" else 10_000 for key in study.BAND_TUNING}
    assert {cell.kept for cell in bands if cell.learner == "spline"} == {2_400}
    assert {(cell.law, cell.n) for cell in bands} == set(study.BAND_TUNING)
    assert {law for law, _ in study.BAND_TUNING} == set(floor.LAWS)
    gated = {cell.name: cell.gated for cell in study.CELLS.values() if cell.kind != "band"}
    assert gated == {
        "rare0": ("first", "modifier"),
        "rare1": ("modifier", "contrast"),
        "r04b": ("first", "modifier"),
        "dense": ("first", "second", "modifier", "contrast"),
        "weighted": (),
        "clustered_equal": (),
        "clustered_unequal": (),
    }
    assert all(cell.gated == (("target",) if cell.learner == "glm" else ()) for cell in bands)
    assert study.COVERAGE_BANDS == {
        "rare": (0.94, 0.97),
        "dense": (0.935, 0.965),
        "band": (0.92, 0.98),
    }
    assert (study.SE_RATIO_BAND, study.WIDTH_LIMIT) == ((0.93, 1.07), 1.005)


def test_the_roles_follow_the_gates() -> None:
    roles = {cell.cell: cell.role for cell in properties.declared_cells()}
    positive = {study.property_cell(cell.name, estimate) for cell, estimate in GATED}
    assert {name for name, role in roles.items() if role == "positive"} == positive
    controls = {
        study.property_cell(cell.name, estimate, study.MUTATION)
        for cell, estimate in GATED
        if cell.kind == "rare"
    }
    assert {name for name, role in roles.items() if role == "control"} == controls
    assert len(controls) == 6 and len(positive) == 6 + 4 + 12
    assert set(roles) == set(study.PROPERTY_CELLS[study.FAMILY])


def test_the_band_tunings_are_the_cell_floor_studys() -> None:
    table = pd.read_csv(ROOT / "tests" / "canonical" / "snmm_cell_floor" / "tune" / "tuning.csv")
    table = table.loc[table["band"] == "5-10"]
    assert (study.BAND.low, study.BAND.high) == (5.0, 10.0)
    assert {(row.law, row.n): row.c for row in table.itertuples()} == dict(study.BAND_TUNING)


def _pass_probability(coverage: float, size: int, low: float, high: float) -> float:
    """The chance that the exact 99% interval of ``size`` fits lies inside the band."""
    hits = np.arange(int((low - 0.01) * size), min(int((high + 0.01) * size), size))
    lower = beta_quantile(0.005, hits, size - hits + 1)
    upper = beta_quantile(0.995, hits + 1, size - hits)
    inside = hits[(lower >= low) & (upper <= high)]
    return float(binom.cdf(inside[-1], size, coverage) - binom.cdf(inside[0] - 1, size, coverage))


def _ratio_probability(ratio: float, size: int, spread: float = 0.8) -> float:
    """The chance that ``ratio-hat +- z se`` lies inside the SE-ratio band, se = spread / sqrt(size)."""
    se, z = spread / math.sqrt(size), norm.ppf(0.995)
    low, high = study.SE_RATIO_BAND
    return float(norm.cdf((high - ratio) / se - z) - norm.cdf((low - ratio) / se + z))


#: The coverage and the root-mean-square SE ratio of every gated estimate: pooled over the two
#: excluded pilots for the rare laws, the first pilot for ``dense`` (``second`` was not read there and
#: takes nominal values), and the projection of the
#: cell-floor study's draws to five folds and the corrected curve for the bands.
PROJECTED = {
    ("rare0", "first"): (0.9491, 0.9953),
    ("rare0", "modifier"): (0.9488, 0.9946),
    ("rare1", "modifier"): (0.9484, 1.0037),
    ("rare1", "contrast"): (0.9482, 1.0055),
    ("r04b", "first"): (0.9498, 1.0089),
    ("r04b", "modifier"): (0.9496, 1.0101),
    ("dense", "first"): (0.955, 1.014),
    ("dense", "second"): (0.95, 1.0),
    ("dense", "modifier"): (0.949, 0.999),
    ("dense", "contrast"): (0.947, 0.999),
    ("band_additive_n500_glm", "target"): (0.9472, 0.9896),
    ("band_additive_n2000_glm", "target"): (0.9504, 0.9904),
    ("band_balanced_n500_glm", "target"): (0.9463, 0.9749),
    ("band_balanced_n2000_glm", "target"): (0.9485, 0.9612),
    ("band_complement_n500_glm", "target"): (0.9546, 0.9955),
    ("band_complement_n2000_glm", "target"): (0.9554, 1.0030),
    ("band_product_n500_glm", "target"): (0.9526, 1.0035),
    ("band_product_n2000_glm", "target"): (0.9575, 1.0125),
    ("band_r04_n500_glm", "target"): (0.9534, 0.9921),
    ("band_r04_n2000_glm", "target"): (0.9560, 0.9991),
    ("band_three_level_n500_glm", "target"): (0.9527, 0.9870),
    ("band_three_level_n2000_glm", "target"): (0.9538, 0.9841),
}


def test_the_size_gives_the_gates_the_stated_power() -> None:
    assert set(PROJECTED) == {(cell.name, estimate) for cell, estimate in GATED}
    joint = 1.0
    for (name, _), (coverage, ratio) in PROJECTED.items():
        cell = study.CELLS[name]
        joint *= _pass_probability(coverage, cell.kept, *study.COVERAGE_BANDS[cell.kind])
        joint *= _ratio_probability(ratio, cell.kept)
        if cell.kind == "rare":
            # The mutation: the uncorrected interval covers 0.930 to 0.937 in the pilots.
            joint *= 1 - _pass_probability(0.937, cell.kept, *study.COVERAGE_BANDS["rare"])
    # The shared coverage floor of the primary phase, at the lowest coverage a rare gate admits.
    hits = np.arange(study.PRIMARY_REPLICATES + 1)
    lower = beta_quantile(0.005, hits[1:], study.PRIMARY_REPLICATES - hits[1:] + 1)
    least = hits[1:][lower >= study.STUDY.margins.coverage_floor][0]
    joint *= float(binom.sf(least - 1, study.PRIMARY_REPLICATES, 0.94)) ** 16
    assert joint > 0.999
    # Why ``balanced`` has its own size.
    assert _ratio_probability(0.9612, study.BAND_KEPT) < 0.97
    band = study.COVERAGE_BANDS["rare"]
    assert _pass_probability(0.945, study.RARE_KEPT, *band) ** 6 == pytest.approx(0.978, abs=1e-3)
    assert _pass_probability(0.937, study.RARE_KEPT, *band) < 1e-6
    # Half the size would not do: the reason for 60,000.
    assert _pass_probability(0.945, study.RARE_KEPT // 2, *band) ** 6 < 0.9


def test_a_smoke_never_draws_a_declared_sample() -> None:
    whole, smoke = properties.payloads(), properties.payloads(3)
    assert len(whole) == len(set(whole)) == sum(cell.kept for cell in study.CELLS.values())
    assert {key[3] for key in whole} == {study.PROPERTY_SEED}
    assert {key[3] for key in smoke} == {study.SMOKE_SEED}
    # A spline band shares the draws of its GLM band, and no other two cells share any.
    glm = [cell for cell in study.CELLS.values() if cell.learner == "glm"]
    assert len({cell.code for cell in glm}) == len(glm) == 19
    for cell in study.CELLS.values():
        if cell.learner == "spline":
            assert cell.code == study.CELLS[cell.name.replace("_spline", "_glm")].code
    states = {
        tuple(study.sample_rng(name, index, attempt, root).integers(2**63, size=2))
        for name in (cell.name for cell in glm)
        for index in range(3)
        for attempt in range(3)
        for root in (study.PROPERTY_SEED, study.SMOKE_SEED)
    }
    assert len(states) == len(glm) * 3 * 3 * 2


def test_the_record_lists_every_module_the_run_imports() -> None:
    required = _required_from(study.STUDY.runner_module, study.STUDY.properties_module)
    assert required == set(study.STUDY.modules)


# ---- the laws ------------------------------------------------------------------------------------


@pytest.mark.parametrize("name", ["rare0", "rare1", "r04b"])
def test_a_rare_law_is_its_unconditional_law_given_the_rare_rows(name: str) -> None:
    """K is Binomial(n, mass) given K >= 6, and its sixfold floor has the published chance."""
    cell = study.CELLS[name]
    counts = [
        study._information(cell, study.draw(cell, study.sample_rng(name, r, 0, study.SMOKE_SEED)))
        for r in range(400)
    ]
    mass = study.rare_mass(cell.law)
    support = np.arange(study.LEAST_ROWS, 40)
    weight = binom.pmf(support, study.N, mass)
    weight /= weight.sum()
    mean = float(support @ weight)
    sd = math.sqrt(float((support - mean) ** 2 @ weight))
    assert min(counts) == study.LEAST_ROWS
    assert np.mean(counts) == pytest.approx(mean, abs=4 * sd / 20)


def test_the_rare_masses_are_the_laws_own() -> None:
    """The in-class mass from the state table; the ``r04b`` mass by quadrature over W and L2."""
    states = study._states()
    for rare, treated in ((0, 1 - 2 * study.RARE_HALF), (1, 2 * study.RARE_HALF)):
        hit = (states[:, 1] == 1) & (states[:, 2] == rare)
        assert study._state_mass(treated)[hit].sum() == pytest.approx(study.RARE_HALF)
    nodes, weights = np.polynomial.hermite_e.hermegauss(80)
    weights = weights / weights.sum()
    w, e = np.meshgrid(nodes, nodes, indexing="ij")
    treated = 1 / (1 + np.exp(-w))
    later = 1 / (1 + np.exp(0.5 * (w + 1 + e) + 6.4))
    mass = float(weights @ (treated * later) @ weights)
    assert mass == pytest.approx(study.R04B_MASS, rel=1e-6)


def test_the_truths_are_the_laws_own() -> None:
    """The blips on a noise-free outcome, by differencing the outcome formula; the levels of W."""

    def mean(w: float, a: int, b: int) -> float:
        # L2 has mean w + a, and _outcome adds w, L2, a and (0.5 + 0.7 a) b.
        return w + (w + a) + a + (0.5 + 0.7 * a) * b

    class Silent:
        """A generator whose noise is zero, so ``_outcome`` returns its mean."""

        def normal(self, size: int) -> np.ndarray:
            return np.zeros(size)

    grid = np.array([(w, a, b) for w in (0.0, 1.0) for a in (0, 1) for b in (0, 1)])
    w, a, b = grid.T
    frame = study._outcome(w, a, w + a, b, Silent())  # type: ignore[arg-type]
    np.testing.assert_allclose(frame["Y"], [mean(*row) for row in grid])
    truths = study.truths(study.CELLS["rare0"])
    assert truths["first"] == mean(0, 1, 0) - mean(0, 0, 0)
    assert truths["second"] == mean(0, 0, 1) - mean(0, 0, 0)
    assert truths["modifier"] == pytest.approx(mean(0, 1, 1) - mean(0, 1, 0) - truths["second"])
    assert truths["contrast"] == pytest.approx(mean(0, 1, 1) - mean(0, 0, 0))
    for name, centre in (("rare0", 0.5), ("r04b", 0.0)):
        truths = study.truths(study.CELLS[name])
        assert truths["level_n"] == mean(centre, 0, 0)
        assert truths["level_a"] == pytest.approx(mean(centre, 1, 1))


@pytest.mark.parametrize("law", list(floor.LAWS))
def test_the_treatment_law_is_the_draws_own(law: str) -> None:
    """The treated share of a large draw, in and out of the thin cell, against the stated law."""
    c = study.BAND_TUNING[law, 2_000]
    n = 400_000
    # The balanced law's ``c`` counts rows, so it grows with n to keep a cell to read.
    c = 40_000.0 if law == "balanced" else c
    frame = floor.LAWS[law].draw(n, c, study.sample_rng("rare0", 0, 0, study.SMOKE_SEED))
    probability, thin = study.treatment_law(law, c, frame)
    for level in range(1, probability.shape[1] + 1):
        p = probability[:, level - 1]
        for rows in (thin, ~thin) if not thin.all() else (thin,):
            taken = (frame["A2"].to_numpy()[rows] == level).sum()
            se = math.sqrt(float((p[rows] * (1 - p[rows])).sum()))
            assert abs(taken - p[rows].sum()) < 4 * se


def test_the_clustered_designs_have_200_clusters_and_a_shared_intercept() -> None:
    assert {len(sizes) for sizes in study.CLUSTER_SIZES.values()} == {200}
    assert {sum(sizes) for sizes in study.CLUSTER_SIZES.values()} == {study.N}
    cell = study.CELLS["clustered_unequal"]
    frame = study.draw(cell, study.sample_rng(cell.name, 0, 0, study.SMOKE_SEED))
    assert tuple(frame["id"].value_counts(sort=False)) == study.CLUSTER_SIZES[cell.name]


# ---- one kept fit --------------------------------------------------------------------------------


@pytest.mark.parametrize("name", ["rare0", "dense", "weighted", "clustered_unequal"])
def test_the_mutation_changes_the_curve_and_nothing_else(name: str) -> None:
    """A reported curve rebuilt by the mutation's code returns the reported interval exactly, and
    the first-order curve is narrower where a coefficient rests on six rows."""
    cell = study.CELLS[name]
    for attempt in range(20):
        rng = study.sample_rng(name, 0, attempt, study.SMOKE_SEED)
        frame = study.draw(cell, rng)
        try:
            with np.testing.suppress_warnings() as quiet:
                quiet.filter(UserWarning)
                result = study.fit(cell, frame, int(rng.integers(2**31)))
        except CleverlyError as error:
            assert study.refusal_kind(error) != "unclassified"
            continue
        break
    for estimate in study.estimate_names(cell).values():
        shipped = result[estimate]
        again = study.rebuilt(shipped, np.asarray(shipped.influence_curve), frame)
        assert again.variance == pytest.approx(shipped.variance, rel=1e-12)
        np.testing.assert_allclose(again.ci, shipped.ci, rtol=1e-12)
    ratios = {
        short: study.uncorrected(result, study.ESTIMATES[short], frame).std_error
        / result[study.ESTIMATES[short]].std_error
        for short in cell.mutated
    }
    if cell.kind == "dense":
        assert all(1 / study.WIDTH_LIMIT < ratio < 1 for ratio in ratios.values())
    else:
        # sqrt(1 - 1/K) at K of six to eight, a little higher where other rows add variance.
        assert all(0.88 < ratio < 0.95 for ratio in ratios.values())


def test_a_key_writes_exactly_the_cells_it_names() -> None:
    keys = {(key[0], key[1]): key for key in properties.payloads(2)}
    key = keys["rare0", 1]
    rows = properties._fit(key, None)
    assert [f"{study.FAMILY}/{row['cell']}" for row in rows] == properties._cells_of(key)
    assert all(set(properties.COLUMNS) == set(row) for row in rows)
    assert rows == properties._fit(key, None)
    # Past the reported count only the gated estimates and their mutation are written.
    late = ("rare0", study.REPORTED, study.RARE_KEPT, study.SMOKE_SEED)
    assert properties._readings(late) == [
        ("first", "corrected"),
        ("modifier", "corrected"),
        ("first", "uncorrected"),
        ("modifier", "uncorrected"),
    ]


def test_a_band_reports_the_error_of_its_treatment_model() -> None:
    """Both arms fit one draw; the GLM is the law's model, so its error is small and not zero."""
    kept = {}
    for learner in ("glm", "spline"):
        cell = study.CELLS[f"band_three_level_n2000_{learner}"]
        kept[learner] = study.kept_fit(
            cell,
            lambda attempt, name=cell.name: study.sample_rng(name, 0, attempt, study.SMOKE_SEED),
        )
    assert kept["glm"].k == kept["spline"].k and kept["glm"].attempts == kept["spline"].attempts
    assert 0 < kept["glm"].treatment_rmse < kept["spline"].treatment_rmse < 0.1


def test_a_refused_attempt_is_counted_and_redrawn(monkeypatch: pytest.MonkeyPatch) -> None:
    cell = study.CELLS["rare0"]
    real, calls = study.fit, []

    def refusing(cell: study.Cell, frame: pd.DataFrame, random_state: int) -> object:
        calls.append(random_state)
        if len(calls) == 1:
            raise CleverlyError("the information matrix is singular")
        if len(calls) == 2:
            raise CleverlyError("a message no entry names")
        return real(cell, frame, random_state)

    monkeypatch.setattr(study, "fit", refusing)
    kept = study.kept_fit(cell, lambda a: study.sample_rng("rare0", 0, a, study.SMOKE_SEED))
    assert kept.attempts == 3 and len(set(calls)) == 3
    assert (kept.lost["separation"], kept.lost["unclassified"]) == (1, 1)
    assert sum(kept.lost.values()) == 2

    def broken(*_: object) -> object:
        raise ZeroDivisionError

    monkeypatch.setattr(study, "fit", broken)
    with pytest.raises(ZeroDivisionError):  # a defect is not a refusal
        study.kept_fit(cell, lambda a: study.sample_rng("rare0", 0, a, study.SMOKE_SEED))


# ---- the gates -----------------------------------------------------------------------------------


def _calibrated(
    cell: study.Cell, *, scale: float = 1.0, mutation: float = 0.93, size: int | None = None
) -> pd.DataFrame:
    """Rows of the gated readings of one cell: normal errors, a unit SE times ``scale``."""
    rng = np.random.default_rng(12)
    size = size or cell.kept
    frames = []
    for estimate in cell.gated:
        error = rng.normal(size=size)
        for reading, factor in ((study.SHIPPED, scale), (study.MUTATION, mutation)):
            frames.append(
                pd.DataFrame(
                    {
                        "cell": study.property_cell(cell.name, estimate, reading),
                        "replicate": np.arange(size),
                        "estimate": error,
                        "std_error": factor,
                        "covered": (np.abs(error) <= 1.959964 * factor).astype(int),
                        "width": 2 * 1.959964 * factor,
                        "warned": 0,
                        "fit_attempts": 1,
                        **{f"lost_{reason}": 0 for reason in study.LOST},
                    }
                )
            )
    return pd.concat(frames, ignore_index=True)


def _verdicts(rows: pd.DataFrame, monkeypatch: pytest.MonkeyPatch) -> dict[str, set[bool]]:
    # The bootstrap at the declared 10,000 draws takes a minute a cell; its band is wide of these.
    monkeypatch.setattr(study, "STUDY", _fewer_draws())
    table = study.gate_table(rows)
    return {gate: set(group["passed"]) for gate, group in table.groupby("gate")}


def _fewer_draws() -> object:
    import dataclasses

    margins = dataclasses.replace(study.STUDY.margins, bootstrap_replicates=200)
    return dataclasses.replace(study.STUDY, margins=margins)


def test_every_gate_passes_on_calibrated_rows_and_fails_on_its_defect(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    rare, dense = study.CELLS["rare0"], study.CELLS["dense"]
    good = {"coverage": {True}, "se_ratio": {True}, "refusals": {True}, "mutation": {True}}
    assert _verdicts(_calibrated(rare), monkeypatch) == good
    # The uncorrected scale in the shipped arm: about 0.93 coverage.
    short = _verdicts(_calibrated(rare, scale=0.93), monkeypatch)
    assert short["coverage"] == short["se_ratio"] == {False}
    # A mutation that is calibrated, that covers too much, or that is read on too few fits.
    assert _verdicts(_calibrated(rare, mutation=1.0), monkeypatch)["mutation"] == {False}
    assert _verdicts(_calibrated(rare, mutation=1.2), monkeypatch)["mutation"] == {False}
    assert _verdicts(_calibrated(rare, size=100), monkeypatch)["mutation"] == {False}
    rows = _calibrated(rare)
    rows["fit_attempts"] += 1
    rows["lost_unclassified"] = 1
    assert _verdicts(rows, monkeypatch)["refusals"] == {False}
    rows = _calibrated(dense, mutation=0.999)
    quiet = _verdicts(rows, monkeypatch)
    assert quiet["width"] == quiet["silence"] == quiet["coverage"] == {True}
    assert "mutation" not in quiet
    rows["warned"] = (rows["replicate"] == 7).astype(int)
    assert _verdicts(rows, monkeypatch)["silence"] == {False}
    assert _verdicts(_calibrated(dense, mutation=0.99), monkeypatch)["width"] == {False}


def test_the_se_ratio_reads_the_root_mean_square() -> None:
    """On a scaled chi-square variance with 5 degrees of freedom the mean SE reads 0.95 and the
    root mean square 1; the interval is the percentile bootstrap of the same statistic."""
    rng = np.random.default_rng(3)
    estimate = rng.normal(3.0, 1.0, 40_000)
    std_error = np.sqrt(rng.chisquare(5, 40_000) / 5)
    assert std_error.mean() / estimate.std() == pytest.approx(0.952, abs=0.01)
    ratio = study.rms_ratio(estimate, std_error)
    assert ratio == pytest.approx(1.0, abs=0.01)
    interval = study.rms_ratio_interval(estimate[:2_000], std_error[:2_000], seed=1)
    again = [
        study.rms_ratio(estimate[index], std_error[index])
        for index in rng.integers(2_000, size=(2_000, 2_000))
    ]
    np.testing.assert_allclose(
        (interval.low, interval.high), np.quantile(again, [0.005, 0.995]), atol=0.006
    )


def test_the_exact_interval_is_the_gates() -> None:
    interval = clopper_pearson(57_000, 60_000, confidence_level=0.99)
    assert interval.low == pytest.approx(beta_quantile(0.005, 57_000, 3_001))
    assert interval.high == pytest.approx(beta_quantile(0.995, 57_001, 3_000))


def test_the_synthetic_rows_read_through_every_gate() -> None:
    rows = property_differential.synthetic_rows(properties)
    summary = properties.summarize_properties(rows)
    assert set(summary["cell"]) == set(study.PROPERTY_CELLS[study.FAMILY])
    diagnostics = summary.loc[summary["role"] == "diagnostic"]
    assert diagnostics["passed"].all()
    attempts = study.attempt_table(rows)
    assert list(attempts["cell"]) == list(study.CELLS)
    assert (attempts["share_kept"] == 1.0).all()


def test_the_attempt_table_counts_what_the_kept_fits_leave_out() -> None:
    rows = property_differential.synthetic_rows(properties)
    hit = rows["cell"].str.startswith("band_r04_n500_glm__")
    rows.loc[hit, "fit_attempts"] = 4
    rows.loc[hit, ["lost_outside", "lost_floor"]] = [2, 1]
    row = study.attempt_table(rows).set_index("cell").loc["band_r04_n500_glm"]
    assert (row["draws"], row["fitted"]) == (4 * row["kept"], 2 * row["kept"])
    assert (row["share_kept"], row["share_floor"], row["share_outside"]) == (0.5, 0.5, 0.5)
    rare = study.attempt_table(rows).set_index("cell").loc["rare0"]
    assert rare["in_class"] == pytest.approx(binom.sf(5, study.N, study.RARE_HALF))


def test_the_primary_rows_have_the_schema_and_the_declared_estimands() -> None:
    rows = pd.DataFrame(study.primary_rows("dense", 0))
    assert set(REPLICATE_COLUMNS) <= set(rows)
    assert list(rows["estimand"]) == [study.ESTIMATES[name] for name in study.TARGETS]
    frame, truths = study.draw_from_seed("dense", study.N, 5)
    assert len(frame) == study.N and set(truths) == set(rows["estimand"])
    with pytest.raises(ValueError, match="declared at n"):
        study.draw_from_seed("dense", 500, 5)


# ---- the committed run ---------------------------------------------------------------------------


def _committed(columns: tuple[str, ...]) -> pd.DataFrame:
    return read_rows(study.STUDY.artifact("property-replicates.parquet"), columns=list(columns))


def test_every_committed_truth_is_its_laws_own() -> None:
    rows = _committed(("cell", "truth"))
    published = rows.groupby("cell")["truth"].agg(["min", "max"])
    assert set(published.index) == set(study.PROPERTY_CELLS[study.FAMILY])
    for name, row in published.iterrows():
        cell, estimate, _ = study._split(str(name))
        assert row["min"] == row["max"] == study.truths(cell)[estimate], name


def test_the_committed_run_kept_the_declared_fits_and_its_attempts_recompute() -> None:
    rows = _committed(("cell", "replicate", *properties.SIDE_COLUMNS))
    counts = rows.groupby("cell")["replicate"].agg(["size", "nunique"])
    for name, row in counts.iterrows():
        cell, estimate, _ = study._split(str(name))
        assert row["size"] == row["nunique"] == cell.replicates(estimate), name
    committed = pd.read_csv(study.STUDY.artifact(study.ATTEMPTS_FILE))
    pd.testing.assert_frame_equal(study.attempt_table(rows), committed, check_dtype=False)
