"""The declaration of ``replicate-thin-projections`` (X336).

The cells, sizes and bands are the declared ones; each gate fails on a deliberately broken input; the
laws have the truths, the designs and the thin rows they claim; the projection's own piece carries
variance in them; and the controls are the fits they claim to be.
"""

from __future__ import annotations

import dataclasses
import shutil
import warnings
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest
from scipy import stats

from cleverly.exceptions import CleverlyError
from cleverly.inference import _projection_leverage as leverage
from cleverly.inference.replicate import replicate_variance
from cleverly.utils.quantiles import beta_quantile
from tests.canonical import property_differential
from tests.canonical.replicate_thin_projections import regenerate
from tests.studies import projection_thin_cells as thin
from tests.studies import replicate_thin_projections as study
from tests.studies import replicate_thin_projections_law as laws
from tests.studies import replicate_thin_projections_properties as properties
from tests.studies import snmm_near_floor as near
from tests.studies.evidence import descriptions, replication
from tests.studies.evidence.manifest import read_row_columns
from tests.studies.evidence.schema import REPLICATE_COLUMNS
from tests.unit.test_snmm_near_floor_design import _pass_probability
from tests.unit.test_study_provenance import _required_from

pytestmark = pytest.mark.xdist_group("replicate_thin_projections_design")

#: The cells whose variance is the linearized one, which the correction reaches.
LINEARIZED = [name for name, cell in study.CELLS.items() if cell.law.variance == "linearized"]


def _rng(name: str, replicate: int = 0, attempt: int = 0) -> Any:
    return study.sample_rng(name, replicate, attempt, study.SMOKE_SEED)


def test_the_cells_sizes_and_bands_are_the_declared_ones() -> None:
    gated = {name: cell.gated for name, cell in study.CELLS.items() if cell.kind != "reported"}
    assert gated == {
        "proj_jkn": ("V",),
        "proj_fill": ("V",),
        "proj_brr": ("V",),
        "msm_boot": ("V", "a_V"),
        "ltmle_jkn": ("V", "d_V"),
        "score_brr": ("V", "risk"),
        "dense_jkn": ("one", "V"),
    }
    for name, cell in study.CELLS.items():
        sized = {"ltmle_jkn": 160_000, "score_brr": 240_000}
        assert cell.kept == sized.get(name, 60_000 if name in gated else 2_000)
        assert cell.joint == cell.joint_control == cell.unmatched == (name == "proj_fill")
        assert cell.control == (cell.kind == "thin")
        for target in cell.gated:
            dense = name == "dense_jkn" or target == study.RISK
            assert cell.band(target) == ((0.935, 0.965) if dense else (0.94, 0.97))
    widths = {name: cell.widths for name, cell in study.CELLS.items() if cell.widths}
    assert widths.pop("dense_jkn") == ("one", "V")
    assert widths.pop("score_brr") == ("one", "risk")
    assert set(widths.values()) == {("one",)} and len(widths) == 5
    assert (thin.JOINT_BAND, thin.SE_RATIO_BAND) == ((0.03, 0.06), (0.93, 1.07))
    assert (thin.WIDTH_LIMIT, thin.WITHHELD_LIMIT) == (1.005, 0.01)


def test_the_roles_follow_the_gates() -> None:
    roles = {cell.cell: cell.role for cell in properties.declared_cells()}
    assert set(roles) == set(study.PROPERTY_CELLS[study.FAMILY])
    controls = {
        f"{cell.name}__{target}__first_order"
        for cell in study.CELLS.values()
        if cell.control
        for target in cell.gated
        if target != study.RISK
    } | {"proj_fill__joint__first_order", "proj_fill__V__unmatched"}
    assert {name for name, role in roles.items() if role == "control"} == controls
    assert len(controls) == 10
    for name, role in roles.items():
        cell, _, reading = study.split_name(name)
        assert (role == "positive") == (reading == "corrected" and cell.kind != "reported"), name


def test_a_smoke_and_the_pilot_never_draw_a_declared_sample() -> None:
    whole, smoke = properties.payloads(), properties.payloads(2)
    assert len(whole) == len(set(whole)) == 5 * 60_000 + 160_000 + 240_000 + 2 * 2_000
    assert {key[3] for key in whole} == {study.PROPERTY_SEED}
    assert {key[3] for key in smoke} == {study.SMOKE_SEED}
    assert sorted(cell.code for cell in study.CELLS.values()) == list(range(1, 10))
    roots = (study.SEED, study.RESAMPLING_SEED, study.PROPERTY_SEED, study.SMOKE_SEED)
    assert (*roots, study.PILOT_SEED) == tuple(range(2026122541, 2026122546))


def test_the_shards_cover_the_run_and_merge_to_its_rows(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    keys = properties.payloads(3)
    parts = [study.shard_keys(5, (index, 2)) for index in (1, 2)]
    assert sorted(parts[0] + parts[1]) == sorted(study.shard_keys(5))
    assert len(study.shard_keys(5)) == 5 * len(study.SCENARIOS) == 30
    chosen = [key for key in keys if key[0] in ("proj_brr", "dense_jkn")]
    monkeypatch.setattr(properties, "payloads", lambda budget=None: chosen)
    merged = tmp_path / "merged"
    held = []
    for index in (1, 2):
        with replication.checkpoints(tmp_path / str(index)):
            regenerate.RUN._property_shard((index, 2), 1)
        own = properties.shard_checkpoints((index, 2))
        held += own
        for path in own:
            (merged / path).parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(tmp_path / str(index) / path, merged / path)
    assert len(held) == len(set(held)) == len(chosen) == 6
    assert set(held) == set(properties.shard_checkpoints(None))

    def rows(root: Path) -> pd.DataFrame:
        with (
            replication.checkpoints(root),
            replication.recording(study.STUDY.implementation, witness=properties.PROPERTY_WITNESS),
        ):
            return properties._rows(chosen, 1)

    capsys.readouterr()
    joined = rows(merged)
    assert "/properties: reusing 6 checkpointed replicates" in capsys.readouterr().out
    pd.testing.assert_frame_equal(joined, rows(tmp_path / "whole"))


def test_the_record_lists_every_module_the_run_imports() -> None:
    required = _required_from(study.STUDY.runner_module, study.STUDY.properties_module)
    assert required == set(study.STUDY.modules)


def test_the_size_gives_the_gates_the_stated_power() -> None:
    """The chance of each gate at the true coverage or level, by the exact interval's own rule."""
    band, dense = thin.COVERAGE_BANDS["thin"], thin.COVERAGE_BANDS["dense"]
    for coverage, power in ((0.943, 0.705), (0.944, 0.946), (0.945, 0.996), (0.965, 0.9999)):
        assert _pass_probability(coverage, study.KEPT, *band) == pytest.approx(power, abs=6e-4)
    for coverage in (0.94, 0.95, 0.96):
        assert _pass_probability(coverage, study.KEPT, *dense) > 0.99
    for rate in (0.034, 0.05, 0.055):
        assert _pass_probability(rate, study.KEPT, *thin.JOINT_BAND) > 0.99
    # The readings of the 1,600 smoke fits that must fail: the first-order interval covers at most
    # 0.91, and the test on the first-order curves rejects 0.1.
    assert _pass_probability(0.91, study.KEPT, *band) < 1e-100
    assert _pass_probability(0.1, study.KEPT, *thin.JOINT_BAND) < 1e-100


#: The covering intervals among the 20,000 pilot fits of each cell, and the SE ratio with the ends of its
#: 99% bootstrap interval.
PILOT = {
    ("proj_jkn", "V"): (19_029, 0.9937, 0.9797, 1.0079),
    ("proj_fill", "V"): (19_139, 1.0025, 0.9880, 1.0178),
    ("proj_brr", "V"): (19_043, 1.0090, 0.9951, 1.0227),
    ("msm_boot", "V"): (19_050, 1.0064, 0.9925, 1.0213),
    ("msm_boot", "a_V"): (19_036, 1.0116, 0.9973, 1.0262),
    ("ltmle_jkn", "V"): (18_921, 1.0046, 0.9902, 1.0198),
    ("ltmle_jkn", "d_V"): (18_988, 1.0102, 0.9963, 1.0247),
    ("score_brr", "V"): (19_114, 1.0186, 1.0048, 1.0328),
    ("score_brr", "risk"): (18_778, 1.0116, 0.9986, 1.0252),
    ("dense_jkn", "one"): (18_958, 0.9971, 0.9845, 1.0101),
    ("dense_jkn", "V"): (18_974, 0.9922, 0.9797, 1.0052),
}
#: The rejections of the joint test at 0.05 among them.
PILOT_JOINT = 999
PILOT_FITS = 20_000


def _predicted_miss(hits: int, size: int, band: tuple[float, float]) -> float:
    """The chance that ``size`` new fits miss a gate on a share, under a flat prior and the pilot."""
    counts = np.arange(size + 1)
    lower = beta_quantile(0.005, counts, size - counts + 1)
    upper = beta_quantile(0.995, counts + 1, size - counts)
    passes = counts[(lower >= band[0]) & (upper <= band[1])]
    law = stats.betabinom(size, hits + 1, PILOT_FITS - hits + 1)
    return float(1.0 - (law.cdf(passes[-1]) - law.cdf(passes[0] - 1)))


def _predicted_se_miss(ratio: float, low: float, high: float, size: int) -> float:
    """The same for the SE ratio, by the normal law of the pilot's bootstrap."""
    z = stats.norm.ppf(0.995)
    pilot = (high - low) / (2.0 * z)
    run = pilot * np.sqrt(PILOT_FITS / size)
    spread = np.hypot(pilot, run)
    ends = (thin.SE_RATIO_BAND[0] + z * run, thin.SE_RATIO_BAND[1] - z * run)
    return float(stats.norm.cdf(ends[0], ratio, spread) + stats.norm.sf(ends[1], ratio, spread))


def _predicted(sizes: Mapping[str, int]) -> float:
    miss = _predicted_miss(PILOT_JOINT, sizes["proj_fill"], thin.JOINT_BAND)
    for (name, target), (covered, *ratio) in PILOT.items():
        size, band = sizes[name], study.CELLS[name].band(target)
        miss += _predicted_miss(covered, size, band) + _predicted_se_miss(*ratio, size)
    return miss


def test_all_gates_pass_together_at_the_declared_sizes() -> None:
    """The predicted misses sum below 0.10. At 60,000 fits a cell, and at 160,000 for both, they do not."""
    gated = [(name, target) for name, cell in study.CELLS.items() for target in cell.gated]
    assert set(PILOT) == set(gated)
    sizes = {name: cell.kept for name, cell in study.CELLS.items()}
    assert _predicted(sizes) < 0.09
    assert _predicted(sizes | dict.fromkeys(study.SIZED, study.KEPT)) > 0.25
    assert _predicted(sizes | dict.fromkeys(study.SIZED, 160_000)) > 0.10


# ---- the laws ------------------------------------------------------------------------------------


@pytest.mark.parametrize("name", list(study.CELLS))
def test_each_law_has_its_units_and_its_thin_rows(name: str) -> None:
    law = study.CELLS[name].law
    frame = laws.draw(law, _rng(name))
    assert tuple(frame["psu"].value_counts(sort=False)) == (25,) * 80
    held = frame[frame["V"] == 1.0]
    assert sorted(held["psu"].value_counts(), reverse=True) == list(law.thin)
    assert len(held) == round(law.share * len(frame))
    # Only the filled law puts every thin unit beside another of its stratum.
    pairs = held.groupby("pair")["psu"].nunique()
    assert (pairs == 2).all() == (law.fills or law.thin == laws.EVERY)
    assert ("wt" in frame) == (law.design != "none")
    if "wt" in frame:
        assert (frame["wt"].nunique() > 1) == law.weighted


def test_each_design_gives_the_textbook_variance_of_a_weighted_total() -> None:
    """The multipliers against the stratified variance of the units' totals, which each design estimates."""
    rng = np.random.default_rng(3)
    totals = rng.normal(size=laws.UNITS)
    unit = np.arange(laws.UNITS)

    def stratified(size: int) -> float:
        by = totals.reshape(-1, size)
        return float(size * by.var(axis=1, ddof=1).sum())

    exact = {"JK1": laws.UNITS * totals.var(ddof=1), "JKn": stratified(2), "BRR": stratified(2)}
    scale = {"JK1": 79 / 80, "JKn": 0.5, "BRR": 1 / laws.HALF_SAMPLES}
    for design, variance in exact.items():
        moved = laws.multipliers(design, rng) - 1.0
        assert scale[design] * np.sum((totals @ moved) ** 2) == pytest.approx(variance, rel=1e-10)
    draws = np.concatenate(
        [totals @ (laws.multipliers("bootstrap", rng) - 1.0) for _ in range(200)]
    )
    assert np.mean(draws**2) == pytest.approx(stratified(4), rel=0.04)
    drawn = laws.multipliers("bootstrap", rng)
    # Three draws in each stratum of four.
    np.testing.assert_allclose(np.add.reduceat(drawn, unit[::4], axis=0), 4.0)


@pytest.mark.parametrize("name", [n for n in study.CELLS if study.CELLS[n].law.design != "none"])
def test_a_fit_reads_the_declared_design(name: str) -> None:
    cell = study.CELLS[name]
    frame, result, _ = _first_fit(name)
    estimate = next(iter(result.estimates.values()))
    design = estimate.replicate.design
    psu = frame["psu"].to_numpy()
    scale = {"JK1": 79 / 80, "JKn": 0.5, "BRR": 1 / 64, "bootstrap": 1 / 199}[cell.law.design]
    np.testing.assert_allclose(design.scale * design.rscales, scale)
    _, first = np.unique(psu, return_index=True)
    drawn = laws.multipliers(cell.law.design, np.random.default_rng(0))
    assert design.multipliers.shape == (laws.ROWS, drawn.shape[1])
    if cell.law.design != "bootstrap":
        np.testing.assert_allclose(design.multipliers[first], drawn, atol=1e-12)
    # A bootstrap's count also allows for its 200 replicates.
    df = {"JK1": 79, "JKn": 40, "BRR": 40, "bootstrap": 1 / (1 / 60 + 1 / 199)}[cell.law.design]
    assert estimate.design_df == pytest.approx(df)


#: The samples of a truth check, whose inverse-probability means have errors near 0.01.
MANY = 200


@pytest.mark.parametrize("name", ["proj_fill", "msm_boot", "ltmle_jkn", "dense_jkn", "score_brr"])
def test_the_truths_are_the_inverse_probability_means_of_the_draws(name: str) -> None:
    """Weighted outcomes projected on the basis: no fit, and no formula of the law."""
    law = study.CELLS[name].law
    truth = laws.truths(law)
    found = []
    for index in range(MANY):
        frame = laws.draw(law, _rng(name, index))
        y, one = frame["Y"].to_numpy(), np.ones(laws.ROWS)
        v = frame["V"].to_numpy()
        if law.family == "ltmle":
            arms = [((frame["A1"] == d) & (frame["A2"] == d)).to_numpy() / 0.25 for d in (0, 1)]
        else:
            a = frame["A"].to_numpy()
            arms = [(a == 0) / (1.0 - laws.TREATED), (a == 1) / laws.TREATED]
        if law.family in ("projection", "score"):
            phi = np.column_stack([one, frame[list(law.terms)]])
            beta = np.linalg.lstsq(phi, y * (arms[1] - arms[0]), rcond=None)[0]
            if law.family == "score":
                tau = beta[0] + beta[1] * v
                beta = np.array([np.mean(v**2 - 2.0 * v * tau), *beta, np.mean(tau)])
        else:
            blocks = [np.column_stack([one, d * one, v, d * v]) for d in (0.0, 1.0)]
            values = np.concatenate([y * arm for arm in arms])
            beta = np.linalg.lstsq(np.vstack(blocks), values, rcond=None)[0]
        found.append(beta)
    mean, error = np.mean(found, axis=0), np.std(found, axis=0, ddof=1) / np.sqrt(MANY)
    if law.family == "score":
        # The square of the average effect is read on the mean over the samples, not in each.
        *own, ate = mean
        mean = np.array([own[0] + ate**2, *own[1:]])
        error = np.array([error[0] + 2.0 * ate * error[-1], *error[1:-1]])
    assert len(mean) == len(truth) and error.max() < 0.08
    np.testing.assert_array_less(np.abs(mean - np.array(list(truth.values()))), 4.5 * error)


# ---- one kept fit --------------------------------------------------------------------------------


def _first_fit(name: str, replicate: int = 0) -> tuple[pd.DataFrame, Any, list[Any]]:
    """The first attempt of one replicate, its fit, and the arguments of each correction."""
    law = study.CELLS[name].law
    shipped, calls = leverage.correct, []

    def recording(pieces: Any, jacobian: Any, n: int, **settings: Any) -> Any:
        calls.append((list(pieces), jacobian, n, settings))
        return shipped(pieces, jacobian, n, **settings)

    frame = laws.draw(law, _rng(name, replicate))
    with pytest.MonkeyPatch.context() as patch, warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for module in study._CORRECTED:
            patch.setattr(module, "correct", recording)
        result = laws.fit(law, frame)
    return frame, result, calls


def test_a_curve_without_the_projections_own_piece_fails_the_se_gate() -> None:
    """A law whose contrast the basis holds would hide an error in the piece from every gate."""
    whole, without = [], []
    for replicate in range(12):
        _, result, calls = _first_fit("dense_jkn", replicate)
        ((pieces, jacobian, n, settings),) = calls
        estimate = result.estimates["cate_projection[V]"]
        # The fluctuation solves the outcome's equation, and the projection's own piece is the other.
        assert len(pieces) == 2
        for kept, out in ((pieces, whole), (pieces[:1], without)):
            curve = leverage.correct(kept, jacobian, n, **settings).curve
            read = curve @ estimate.deciding[0].coefficients
            out.append(replicate_variance(read, estimate.replicate.design))
    ratio = (np.mean(without) / np.mean(whole)) ** 0.5
    assert ratio < 0.85 < thin.SE_RATIO_BAND[0]


@pytest.mark.parametrize("name", LINEARIZED)
def test_the_control_is_the_fit_without_the_correction(
    name: str, request: pytest.FixtureRequest
) -> None:
    cell = study.CELLS[name]
    kept = study.kept_fit(cell, lambda attempt: _rng(name, 0, attempt))
    frame = laws.draw(cell.law, _rng(name))
    request.getfixturevalue("first_order_projection")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        plain = laws.fit(cell.law, frame)
    names = dict(zip(laws.truths(cell.law), plain.estimates, strict=True))
    for target in dict.fromkeys((*cell.gated, *cell.widths)):
        estimate = plain.estimates[names[target]]
        read, shipped = (kept.readings[target, reading] for reading in thin.READINGS[::-1])
        assert read["estimate"] == shipped["estimate"] == estimate.psi
        assert read["std_error"] == pytest.approx(estimate.std_error, rel=1e-10)
        assert read["df"] == pytest.approx(estimate.design_df)
        half = stats.t.ppf(0.975, read["df"]) * read["std_error"]
        assert (read["low"], read["high"]) == pytest.approx(
            (read["estimate"] - half, read["estimate"] + half), rel=1e-9
        )
        if cell.role(target, study.FIRST_ORDER) == "control":
            assert shipped["df"] < 12
            assert shipped["high"] - shipped["low"] > 1.05 * (read["high"] - read["low"])


def test_the_unmatched_reading_is_the_clustered_correction() -> None:
    cell = study.CELLS["proj_fill"]
    kept = study.kept_fit(cell, lambda attempt: _rng(cell.name, 0, attempt))
    _, result, calls = _first_fit(cell.name)
    ((pieces, jacobian, n, settings),) = calls
    clustered = leverage.correct(pieces, jacobian, n, **settings | {"replicates": None})
    names = dict(zip(laws.truths(cell.law), result.estimates, strict=True))
    estimate = result.estimates[names["V"]]
    a = estimate.deciding[0].coefficients
    read = {name: kept.readings["V", name] for name in ("corrected", "unmatched")}
    scale = np.ptp(estimate.influence_curve) / np.ptp(
        leverage.correct(pieces, jacobian, n, **settings).curve @ a
    )
    variance = replicate_variance(scale * (clustered.curve @ a), estimate.replicate.design)
    assert read["unmatched"]["std_error"] == pytest.approx(variance**0.5, rel=1e-9)
    assert read["unmatched"]["df"] == pytest.approx(clustered.design.deciding_dfs(a)[0])
    # Six units decide the coefficient, and three strata hold them.
    assert read["corrected"]["df"] < 4.0 < read["unmatched"]["df"] < 6.0
    assert read["corrected"]["std_error"] < read["unmatched"]["std_error"]


@pytest.mark.parametrize("name", ["jack_msm", "refit_msm"])
def test_a_refitted_variance_changes_its_reference_alone(name: str) -> None:
    key = (name, 0, 1, study.SMOKE_SEED)
    rows = pd.DataFrame(properties._fit(key, None)).set_index("cell")
    for target in study.CELLS[name].targets:
        shipped, plain = (rows.loc[f"{name}__{target}__{r}"] for r in thin.READINGS)
        assert shipped["std_error"] == plain["std_error"]
        assert shipped["reference_df"] < 12 < np.nan_to_num(plain["reference_df"], nan=np.inf)


def test_a_key_writes_exactly_the_cells_it_names() -> None:
    key = ("proj_fill", 1, 2, study.SMOKE_SEED)
    rows = properties._fit(key, None)
    assert [f"{study.FAMILY}/{row['cell']}" for row in rows] == properties._cells_of(key)
    assert len(rows) == 9 and all(set(properties.COLUMNS) == set(row) for row in rows)
    pd.testing.assert_frame_equal(pd.DataFrame(rows), pd.DataFrame(properties._fit(key, None)))


def test_a_refused_and_a_withheld_attempt_are_counted_and_redrawn(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    cell = study.CELLS["proj_brr"]
    real, calls = laws.fit, []

    def failing(law: Any, frame: pd.DataFrame) -> Any:
        calls.append(float(frame["Y"].iloc[0]))
        if len(calls) == 1:
            raise CleverlyError("a message no entry names")
        result = real(law, frame)
        if len(calls) == 2:
            gone = {
                name: dataclasses.replace(estimate, inference="few_deciding_units_plugin")
                for name, estimate in result.estimates.items()
            }
            return dataclasses.replace(result, estimates=gone)
        return result

    monkeypatch.setattr(laws, "fit", failing)
    kept = study.kept_fit(cell, lambda attempt: _rng(cell.name, 0, attempt))
    assert kept.attempts == 3 and len(set(calls)) == 3
    lost = {reason: count for reason, count in kept.lost.items() if count}
    assert lost == {"unclassified": 1, "withheld": 1}

    def broken(*_: object) -> object:
        raise ZeroDivisionError

    monkeypatch.setattr(laws, "fit", broken)
    with pytest.raises(ZeroDivisionError):  # a defect is not a refusal
        study.kept_fit(cell, lambda attempt: _rng(cell.name, 0, attempt))


# ---- the gates -----------------------------------------------------------------------------------


def _rows(
    cell: study.Cell,
    *,
    scale: float = 1.0,
    control: float = 0.82,
    wide: float = 1.0,
    joint: float = 0.05,
    plain: float = 0.1,
    unmatched: float = 1.09,
) -> pd.DataFrame:
    """Calibrated rows of every reading of a cell.

    ``scale`` multiplies the shipped standard error, ``control`` is the relative half-width of a
    first-order control, ``unmatched`` that of the clustered correction, ``wide`` the shipped width of a target whose width is gated, and ``joint`` and
    ``plain`` the rejection rates of the shipped joint test and of its control.
    """
    frames = []
    for target, reading in cell.pairs:
        size = cell.kept
        error = np.random.default_rng(12).normal(size=size)
        shipped = reading == study.SHIPPED
        half = scale if shipped else control if cell.role(target, reading) == "control" else 1.0
        half = unmatched if reading == study.UNMATCHED else half
        pvalue = (np.random.default_rng(3).permutation(size) + 0.5) / size
        frames.append(
            pd.DataFrame(
                {
                    "cell": study.property_cell(cell.name, target, reading),
                    "replicate": np.arange(size),
                    "estimate": error,
                    "std_error": half,
                    "covered": (np.abs(error) <= 1.959964 * half).astype(int),
                    "rejected": (pvalue < (joint if shipped else plain)).astype(int),
                    "width": 2 * 1.959964 * half * (wide if shipped else 1.0),
                    "fit_attempts": 1,
                    **{f"lost_{reason}": 0 for reason in thin.LOST},
                }
            )
        )
    return pd.concat(frames, ignore_index=True)


def _verdicts(rows: pd.DataFrame) -> Mapping[str, set[bool]]:
    table = study.gate_table(rows)
    return {str(gate): set(group["passed"]) for gate, group in table.groupby("gate")}


def test_every_gate_passes_on_calibrated_rows_and_fails_on_its_defect(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # The bootstrap at the declared 10,000 draws takes a minute a cell; its band is wide of these.
    margins = dataclasses.replace(near.STUDY.margins, bootstrap_replicates=200)
    monkeypatch.setattr(near, "STUDY", dataclasses.replace(near.STUDY, margins=margins))
    filled = study.CELLS["proj_fill"]
    gates = (
        "coverage",
        "se_ratio",
        "withheld",
        "width",
        "control",
        "joint",
        "joint_control",
        "se_control",
    )
    assert _verdicts(_rows(filled)) == {gate: {True} for gate in gates}
    short = _verdicts(_rows(filled, scale=0.92))
    assert short["coverage"] == short["se_ratio"] == {False}
    # A control that is calibrated, or that covers too much, is no control.
    for control in (1.0, 1.2):
        assert _verdicts(_rows(filled, control=control))["control"] == {False}
    assert _verdicts(_rows(filled, wide=1.01))["width"] == {False}
    for rate in (0.025, 0.065):
        assert _verdicts(_rows(filled, joint=rate))["joint"] == {False}
    # Neither is a clustered correction that the design's variance prices once, or too low.
    for value in (1.0, 0.9):
        assert _verdicts(_rows(filled, unmatched=value))["se_control"] == {False}
    # A test on the first-order curves that keeps its level does not show the defect.
    for rate in (0.05, 0.02):
        read = _verdicts(_rows(filled, plain=rate))
        assert read["joint_control"] == {False} and read["joint"] == {True}
    for reason in ("withheld", "unclassified"):
        rows = _rows(filled)
        hit = rows["replicate"] % 50 == 0
        rows.loc[hit, "fit_attempts"] = 2
        rows.loc[hit, f"lost_{reason}"] = 1
        assert _verdicts(rows)["withheld"] == {False}
    # The risk difference reads the dense band, and the calibration beside it the thin one.
    table = study.gate_table(_rows(study.CELLS["score_brr"], scale=0.96))
    passed = table[table["gate"] == "coverage"].set_index("cell")["passed"]
    assert passed.to_dict() == {
        "score_brr__risk__corrected": True,
        "score_brr__V__corrected": False,
    }


def test_the_tables_name_every_declared_gate_and_reading_once() -> None:
    rows = property_differential.synthetic_rows(properties)
    table = study.gate_table(rows)
    assert not table.duplicated(["gate", "cell"]).any()
    assert table["gate"].value_counts().to_dict() == {
        "coverage": 11,
        "se_ratio": 11,
        "withheld": 12,
        "width": 9,
        "control": 8,
        "se_control": 1,
        "joint": 1,
        "joint_control": 1,
    }
    summary = properties.summarize_properties(rows)
    assert set(summary["cell"]) == set(study.PROPERTY_CELLS[study.FAMILY])
    assert summary.loc[summary["role"] == "diagnostic", "passed"].all()
    assert list(study.attempt_table(rows)["cell"]) == list(study.CELLS)
    references = study.reference_table(rows)
    assert len(references) == len(study.PROPERTY_CELLS[study.FAMILY])
    assert (references.loc[references["target"] != study.JOINT, "width"] == 1.0).all()


def test_the_primary_rows_have_the_schema_and_the_declared_estimands() -> None:
    rows = pd.DataFrame(study.primary_rows("score_brr", 0))
    assert set(REPLICATE_COLUMNS) <= set(rows)
    assert list(rows["estimand"]) == ["V", "risk"]
    frame, truths = study.draw_from_seed("proj_jkn", study.PRIMARY_N, 5)
    assert len(frame) == study.PRIMARY_N and truths == {"V": 0.5}
    with pytest.raises(ValueError, match="declared at n"):
        study.draw_from_seed("proj_jkn", 500, 5)


def test_the_published_descriptions_state_the_declared_gates() -> None:
    slug = study.STUDY.slug
    for name in study.PROPERTY_CELLS[study.FAMILY]:
        cell, target, reading = study.split_name(name)
        _, required = descriptions.STUDY_CELLS[slug, study.FAMILY, name]
        role = cell.role(target, reading)
        assert required.startswith("control: ") == (role == "control"), name
        assert required.startswith("none.") == (role == "diagnostic"), name
        if role == "positive":
            assert ("wider" in required) == (target in cell.widths), name
            assert ("SE ratio" in required) == (target in cell.gated), name
            assert ("rejection rate" in required) == (target == study.JOINT), name
            if target in cell.gated:
                low, high = cell.band(target)
                assert f"coverage inside {low} to {high}" in required, name


def _committed(columns: tuple[str, ...]) -> pd.DataFrame:
    return read_row_columns(study.STUDY.artifact("property-replicates.parquet"), columns)


def test_every_committed_truth_is_the_laws_own() -> None:
    published = _committed(("cell", "truth")).groupby("cell")["truth"].agg(["min", "max"])
    assert set(published.index) == set(study.PROPERTY_CELLS[study.FAMILY])
    for name, row in published.iterrows():
        cell, target, _ = study.split_name(str(name))
        assert row["min"] == row["max"], name
        assert row["min"] == pytest.approx(study.truth_of(cell, target), abs=1e-10), name


def test_the_committed_run_kept_the_declared_fits_and_its_tables_recompute() -> None:
    counts = _committed(("cell", "replicate")).groupby("cell")["replicate"].agg(["size", "nunique"])
    assert set(counts.index) == set(study.PROPERTY_CELLS[study.FAMILY])
    for name, row in counts.iterrows():
        cell, _, _ = study.split_name(str(name))
        assert row["size"] == row["nunique"] == cell.kept, name
    lost = tuple(name for name in properties.SIDE_COLUMNS if name.startswith("lost_"))
    reads = ("replicate", "estimate", "std_error", "covered", "rejected", "width", "pvalue")
    reads += ("reference_df", "units", "deciding_rows")
    for build, columns, file in (
        (study.attempt_table, ("fit_attempts", *lost), study.ATTEMPTS_FILE),
        (study.reference_table, reads, study.REFERENCES_FILE),
    ):
        committed = pd.read_csv(study.STUDY.artifact(file))
        pd.testing.assert_frame_equal(
            build(_committed(("cell", *columns))), committed, check_dtype=False
        )
