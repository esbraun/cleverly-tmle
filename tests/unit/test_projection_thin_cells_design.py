"""The declaration of ``projection-thin-cells`` (X319).

The cells, sizes and bands are the declared ones; the size gives the gates the power the study
states; each gate fails on a deliberately broken input; the laws have the truths, the clusters and the
thin rows they claim; the projection's own piece carries variance in them; and the control is the fit
without the correction.
"""

from __future__ import annotations

import dataclasses
import functools
import shutil
import warnings
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest
from scipy import stats
from scipy.optimize import root

from cleverly.exceptions import CleverlyError
from cleverly.inference import _projection_leverage as leverage
from cleverly.utils.quantiles import beta_quantile
from tests.canonical import property_differential
from tests.canonical.projection_thin_cells import regenerate, rerun
from tests.studies import projection_thin_cells as study
from tests.studies import projection_thin_cells_law as laws
from tests.studies import projection_thin_cells_properties as properties
from tests.studies import snmm_clustered_thin
from tests.studies import snmm_near_floor as near
from tests.studies.evidence import descriptions, replication
from tests.studies.evidence.manifest import read_row_columns
from tests.studies.evidence.schema import REPLICATE_COLUMNS
from tests.unit.test_snmm_near_floor_design import _pass_probability
from tests.unit.test_study_provenance import _required_from

pytestmark = pytest.mark.xdist_group("projection_thin_cells_design")

GATED = [(cell, target) for cell in study.CELLS.values() for target in cell.gated]


def _rng(name: str, replicate: int = 0, attempt: int = 0) -> Any:
    return study.sample_rng(name, replicate, attempt, study.SMOKE_SEED)


def test_the_cells_sizes_and_bands_are_the_declared_ones() -> None:
    thin = {name: cell for name, cell in study.CELLS.items() if cell.kind == "thin"}
    assert {name: cell.gated for name, cell in thin.items()} == {
        "rows_binary": ("V",),
        "rows_difference": ("V", "curve"),
        "rows_msm": ("V", "a_V"),
        "rows_ltmle": ("V", "d_V"),
        "rows_hazard": ("V", "a_V"),
        "rows_competing": ("V_1", "a_V_1", "V_2", "a_V_2"),
        "rows_blip": ("V_1", "R_2"),
        "blip_censored": ("V_1", "R_2"),
        "packed": ("V", "curve"),
        "packed_joint": (),
        "packed_weighted": ("V",),
        "packed_ratio": ("V",),
        "packed_msm": ("V", "a_V"),
        "packed_ltmle": ("V", "d_V"),
        "packed_blip": ("V_1", "R_2"),
    }
    grown = {"rows_hazard": 160_000, "packed_ltmle": 200_000}
    assert all(cell.kept == grown.get(name, 60_000) for name, cell in thin.items())
    dense = {name: cell for name, cell in study.CELLS.items() if cell.kind == "dense"}
    assert dense.pop("dense_joint").kept == 60_000 and len(dense) == 9
    assert {name: cell.kept for name, cell in dense.items()} == {
        "dense50_difference": 60_000,
        "dense50_msm": 60_000,
        "dense50_ltmle": 160_000,
        "dense50_blip": 60_000,
        "dense100_difference": 20_000,
        "dense100_msm": 40_000,
        "dense100_ltmle": 40_000,
        "dense100_blip": 60_000,
        "dense_hazard": 20_000,
    }
    for cell in dense.values():
        # Every coefficient of a dense fit is read, its width too.
        assert cell.gated == cell.widths == tuple(laws.truths(cell.law))
    reported = [cell for cell in study.CELLS.values() if cell.kind == "reported"]
    assert len(reported) == 17
    assert all(cell.kept == 10_000 and not cell.gated and not cell.joint for cell in reported)
    joint = {name for name, cell in study.CELLS.items() if cell.joint}
    assert joint == {"rows_difference", "packed", "packed_joint", "dense_joint"}
    assert {name for name, cell in study.CELLS.items() if cell.joint_control} == joint - {
        "rows_difference"
    }
    controls = {name for name, cell in study.CELLS.items() if cell.control}
    assert controls == {
        name for name, cell in thin.items() if name.startswith("packed") and cell.gated
    }
    assert study.COVERAGE_BANDS == {"thin": (0.94, 0.97), "dense": (0.935, 0.965)}
    assert [name for name, cell in study.CELLS.items() if cell.from_below] == ["packed_ratio"]
    assert study.CELLS["packed_ratio"].band("V") == (0.94, 1.0)
    assert (study.JOINT_BAND, study.SE_RATIO_BAND) == ((0.03, 0.06), (0.93, 1.07))
    assert (study.WIDTH_LIMIT, study.WITHHELD_LIMIT, study.ROW_FLOOR) == (1.005, 0.01, 24.0)


def test_the_roles_follow_the_gates() -> None:
    roles = {cell.cell: cell.role for cell in properties.declared_cells()}
    assert set(roles) == set(study.PROPERTY_CELLS[study.FAMILY])
    named = {
        study.property_cell(cell.name, target, study.FIRST_ORDER)
        for cell in study.CELLS.values()
        for target in cell.targets
        if (cell.control and target in cell.gated) or (cell.joint_control and target == study.JOINT)
    }
    assert {name for name, role in roles.items() if role == "control"} == named
    for name, role in roles.items():
        cell, _, reading = study.split_name(name)
        shipped = reading == study.SHIPPED and cell.kind != "reported"
        assert (role == "positive") == shipped, name


def test_a_smoke_and_the_pilot_never_draw_a_declared_sample() -> None:
    whole, smoke = properties.payloads(), properties.payloads(2)
    assert len(whole) == len(set(whole)) == sum(cell.kept for cell in study.CELLS.values())
    assert {key[3] for key in whole} == {study.PROPERTY_SEED}
    assert {key[3] for key in smoke} == {study.SMOKE_SEED}
    assert len({cell.code for cell in study.CELLS.values()}) == len(study.CELLS) == 42
    roots = (study.SEED, study.RESAMPLING_SEED, study.PROPERTY_SEED, study.SMOKE_SEED)
    assert (*roots, study.PILOT_SEED) == tuple(range(2026122431, 2026122436))
    others = {snmm_clustered_thin.PROPERTY_SEED, near.PROPERTY_SEED, near.SEED}
    assert not others & {*roots, study.PILOT_SEED}


def test_the_shards_cover_the_run_and_merge_to_its_rows(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    keys = properties.payloads(3)
    every = [name for name, _ in study.shard_keys(5)]
    parts = [study.shard_keys(5, (index, 2)) for index in (1, 2)]
    assert sorted(parts[0] + parts[1]) == sorted(study.shard_keys(5)) and len(every) == 5 * len(
        study.SCENARIOS
    )
    chosen = [key for key in keys if key[0] in ("rows_binary", "dense50_difference")]
    monkeypatch.setattr(properties, "payloads", lambda budget=None, cells=None: chosen)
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
    thin, dense, joint = *study.COVERAGE_BANDS.values(), study.JOINT_BAND
    for coverage, power in ((0.943, 0.705), (0.944, 0.946), (0.945, 0.996), (0.965, 0.9999)):
        assert _pass_probability(coverage, study.THIN_KEPT, *thin) == pytest.approx(power, abs=6e-4)
    for coverage, power in ((0.943, 0.984), (0.944, 0.997), (0.945, 0.9996), (0.96, 0.873)):
        assert _pass_probability(coverage, study.DENSE_KEPT, *dense) == pytest.approx(
            power, abs=6e-4
        )
    for rate in (0.034, 0.05, 0.055):
        assert _pass_probability(rate, study.THIN_KEPT, *joint) > 0.99
    # A matched Hotelling df on every term rejects 0.064 at five terms.
    assert _pass_probability(0.064, study.THIN_KEPT, *joint) < 1e-4
    # The first-order interval covers at most 0.90 in the pilot.
    assert _pass_probability(0.9, study.THIN_KEPT, *thin) < 1e-100


# ---- the laws ------------------------------------------------------------------------------------


#: The covering intervals among the 20,000 pilot fits of each gate that sets the size of its cell.
PILOT = {
    ("rows_hazard", "a_V"): 18_904,
    ("packed_ltmle", "V"): 18_896,
    ("dense50_difference", "X"): 18_856,
    ("dense50_msm", "one"): 18_868,
    ("dense50_ltmle", "d"): 18_822,
    ("dense50_blip", "V_1"): 18_850,
    ("dense100_msm", "one"): 18_902,
    ("dense100_ltmle", "d"): 18_891,
    ("dense100_blip", "one_1"): 18_860,
}


def _predicted_miss(name: str, covered: int, size: int) -> float:
    """The chance that ``size`` new fits fail the coverage gate, under a flat prior and the pilot."""
    counts = np.arange(size + 1)
    low, high = study.CELLS[name].band("")
    lower = beta_quantile(0.005, counts, size - counts + 1)
    upper = beta_quantile(0.995, counts + 1, size - counts)
    passes = counts[(lower >= low) & (upper <= high)]
    law = stats.betabinom(size, covered + 1, 20_000 - covered + 1)
    return float(1.0 - (law.cdf(passes[-1]) - law.cdf(passes[0] - 1)))


def test_the_pilot_sets_the_sizes_above_the_first_ones() -> None:
    assert {name for name, _ in PILOT} == set(study.SIZED)
    declared = [_predicted_miss(name, k, study.SIZED[name]) for (name, _), k in PILOT.items()]
    first = [
        _predicted_miss(
            name, k, study.THIN_KEPT if study.CELLS[name].kind == "thin" else study.DENSE_KEPT
        )
        for (name, _), k in PILOT.items()
    ]
    assert sum(declared) < 0.07 and sum(first) > 0.7
    assert all(now < before for now, before in zip(declared, first, strict=True))


@pytest.mark.parametrize("name", list(study.CELLS))
def test_each_law_has_its_clusters_and_its_thin_rows(name: str) -> None:
    cell = study.CELLS[name]
    law = cell.law
    frame = laws.draw(law, _rng(name))
    assert len(frame) == cell.n and ("weight" in frame) == law.weighted
    if law.clusters is not None:
        assert tuple(frame["id"].value_counts(sort=False)) == law.clusters
    blip = law.family == "blip"
    for column in ("V", *(("V2",) if law.family == "six" else ()), *(("R",) if blip else ())):
        held = frame[frame[column] == 1.0]
        if law.thin is None:
            assert abs(len(held) / cell.n - 0.5) < 0.1
        elif law.censored and column == "R":
            assert 0.6 * law.thin < len(held) <= law.thin  # type: ignore[operator]
        elif isinstance(law.thin, tuple):
            assert sorted(held["id"].value_counts(), reverse=True) == list(law.thin)
        else:
            assert len(held) == law.thin


#: The rows of a truth check: a linear contrast then has an error near 0.01.
MANY = 400_000


def _solve(phi: np.ndarray, value: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Least squares over rows, with the standard errors of its coefficients."""
    bread = np.linalg.inv(phi.T @ phi)
    beta = bread @ (phi.T @ value)
    scores = phi * (value - phi @ beta)[:, None]
    return beta, np.sqrt(np.diag(bread @ (scores.T @ scores) @ bread))


def _weighted(frame: pd.DataFrame, treatment: str, arm: int) -> np.ndarray:
    chance = laws.TREATED if arm else 1.0 - laws.TREATED
    return (frame[treatment].to_numpy() == arm) / chance


@pytest.mark.parametrize("family", ["difference", "six", "msm", "ltmle", "blip"])
def test_the_linear_truths_are_the_inverse_probability_means_of_the_draws(family: str) -> None:
    """Weighted outcomes projected on the basis: no fit, and no formula of the law."""
    # The truths of the longitudinal laws read the share of rows that hold the feature.
    law = laws.Law(family, int(0.3 * MANY), n=MANY)
    frame = laws.draw(law, np.random.default_rng(5))
    y, one = frame["Y"].to_numpy(), np.ones(MANY)
    truth = laws.truths(law)
    if family in ("difference", "six"):
        phi = np.column_stack([one, frame[list(laws.modifiers(law))]])
        found = [_solve(phi, y * (_weighted(frame, "A", 1) - _weighted(frame, "A", 0)))]
    elif family == "blip":
        first = _weighted(frame, "A1", 1) - _weighted(frame, "A1", 0)
        second = _weighted(frame, "A2", 1) - _weighted(frame, "A2", 0)
        found = [
            _solve(np.column_stack([one, frame["V"]]), y * first * _weighted(frame, "A2", 0)),
            _solve(np.column_stack([one, frame["R"]]), y * second),
        ]
    else:
        v = frame["V"].to_numpy()
        blocks, values = [], []
        paths = (
            [((("A", a),), float(a)) for a in (0, 1)]
            if family == "msm"
            else [
                (tuple(zip(("A1", "A2"), path, strict=True)), laws.DURATION[label])
                for label, path in laws.REGIMENS.items()
            ]
        )
        for path, dose in paths:
            weight = np.prod([_weighted(frame, column, arm) for column, arm in path], axis=0)
            blocks.append(np.column_stack([one, dose * one, v, dose * v]))
            values.append(y * weight)
        found = [_solve(np.vstack(blocks), np.concatenate(values))]
    beta = np.concatenate([part[0] for part in found])
    error = np.concatenate([part[1] for part in found])
    assert len(beta) == len(truth) and error.max() < 0.05
    np.testing.assert_array_less(np.abs(beta - np.array(list(truth.values()))), 4.5 * error)


@pytest.mark.parametrize("family", ["difference", "ratio", "msm", "logit_msm"])
def test_the_binary_truths_are_the_arm_means_of_the_draws(family: str) -> None:
    law = laws.Law(family, MANY // 2, n=MANY, binary=True)
    frame = laws.draw(law, np.random.default_rng(6))
    mean = frame.groupby(["A", "V"])["Y"].mean()
    truth = laws.truths(law)
    if family in ("difference", "ratio"):
        base, slope = truth["one"], truth["V"]
        for v in (0, 1):
            pair = mean[1, v], mean[0, v]
            read = np.log(pair[0] / pair[1]) if family == "ratio" else pair[0] - pair[1]
            assert base + v * slope == pytest.approx(read, abs=0.02)
        return
    for (a, v), level in mean.items():
        fitted = truth["one"] + a * truth["a"] + v * truth["V"] + a * v * truth["a_V"]
        read = np.log(level / (1.0 - level)) if family == "logit_msm" else level
        assert fitted == pytest.approx(read, abs=0.02)


@pytest.mark.parametrize("causes", [1, 2])
def test_the_survival_truths_solve_the_projection_of_the_drawn_risks(causes: int) -> None:
    law = laws.Law("hazard", MANY // 2, n=MANY, causes=causes, cross_fit=False)
    frame = laws.draw(law, np.random.default_rng(7))
    truth = laws.truths(law)
    cells = [(a, t) for a in (0, 1) for t in range(1, laws.VISITS + 1)]
    phi = np.array([[1.0, a, t] for a, t in cells])
    for cause in range(1, causes + 1):
        tail = "" if causes == 1 else f"_{cause}"
        hit = frame["event"] == cause
        level = np.array([(hit & (frame["time"] <= t))[frame["A"] == a].mean() for a, t in cells])
        solved = root(lambda b: phi.T @ (level - 1.0 / (1.0 + np.exp(-phi @ b))), np.zeros(3))  # noqa: B023
        assert solved.success
        own = [truth[f"{name}{tail}"] for name in ("one", "a", "t")]
        np.testing.assert_allclose(solved.x, own, atol=0.03)
        assert truth[f"V{tail}"] == truth[f"a_V{tail}"] == 0.0
        # The hazards read no V, so neither do the drawn risks.
        by_v = hit.groupby(frame["V"]).mean()
        assert abs(by_v[1.0] - by_v[0.0]) < 0.01


# ---- one kept fit --------------------------------------------------------------------------------


def _first_fit(name: str) -> tuple[pd.DataFrame, Any, list[Any]]:
    """The first kept sample of a cell, its fit, and the pieces of each correction."""
    law = study.CELLS[name].law
    shipped, calls = leverage.correct, []

    def recording(pieces: Any, jacobian: Any, n: int, **settings: Any) -> Any:
        out = shipped(pieces, jacobian, n, **settings)
        calls.append((out, list(pieces), jacobian, n))
        return out

    for attempt in range(20):
        frame = laws.draw(law, _rng(name, 0, attempt))
        calls.clear()
        with pytest.MonkeyPatch.context() as patch, warnings.catch_warnings():
            warnings.simplefilter("ignore")
            for module in study._CORRECTED:
                patch.setattr(module, "correct", recording)
            try:
                result = laws.fit(law, frame)
            except CleverlyError:
                continue
        if all(estimate.supplies_inference for estimate in result.estimates.values()):
            return frame, result, list(calls)
    raise AssertionError(name)


@pytest.mark.parametrize(
    "name",
    [
        "rows_difference",
        "rows_msm",
        "rows_ltmle",
        "rows_blip",
        "blip_censored",
        "packed",
        "packed_weighted",
        "packed_msm",
        "packed_ltmle",
        "packed_blip",
    ],
)
def test_the_projections_own_piece_carries_variance(name: str) -> None:
    """A law whose contrast the basis holds would hide an error in the piece from every gate."""
    cell = study.CELLS[name]
    _, result, calls = _first_fit(name)
    names = study._short_names(cell, result.estimates)
    shares = []
    for target in cell.gated:
        if target == study.CURVE:
            continue
        (part,) = result.estimates[names[target]].deciding
        _, pieces, jacobian, n = next(call for call in calls if call[0].design is part.design)
        own = [
            float(
                leverage.correct([piece], jacobian, n)
                .design.rows.quadratic(part.coefficients)
                .sum()
            )
            for piece in pieces
        ]
        # The last piece is the projection residual.
        shares.append(own[-1] / sum(own))
    assert max(shares) > 0.10


@pytest.mark.parametrize("name", ["packed", "packed_weighted", "packed_msm", "packed_blip"])
def test_the_control_is_the_fit_without_the_correction(
    name: str, request: pytest.FixtureRequest
) -> None:
    cell = study.CELLS[name]
    kept = study.kept_fit(cell, lambda attempt: _rng(name, 0, attempt))
    frame, _, _ = _first_fit(name)
    request.getfixturevalue("first_order_projection")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        plain = laws.fit(cell.law, frame)
    names = study._short_names(cell, plain.estimates)
    for target in (*cell.gated, *cell.widths):
        if target == study.CURVE:
            continue
        estimate = plain.estimates[names[target]]
        read, shipped = (kept.readings[target, reading] for reading in study.READINGS[::-1])
        assert read["estimate"] == shipped["estimate"] == estimate.psi
        assert read["std_error"] == pytest.approx(estimate.std_error, rel=1e-10)
        # At the reference of the whole fit, which holds 200 clusters.
        half = stats.norm.ppf(0.975) * read["std_error"]
        assert (read["low"], read["high"]) == pytest.approx(
            (read["estimate"] - half, read["estimate"] + half), rel=1e-9
        )
        if target in cell.gated:
            assert shipped["df"] < 12 and np.isnan(read["df"])
            assert shipped["high"] - shipped["low"] > 1.05 * (read["high"] - read["low"])


def test_a_key_writes_exactly_the_cells_it_names() -> None:
    key = ("packed", 1, 2, study.SMOKE_SEED)
    rows = properties._fit(key, None)
    assert [f"{study.FAMILY}/{row['cell']}" for row in rows] == properties._cells_of(key)
    assert all(set(properties.COLUMNS) == set(row) for row in rows)
    pd.testing.assert_frame_equal(pd.DataFrame(rows), pd.DataFrame(properties._fit(key, None)))
    # Past the reported count only the gated targets and their controls are written.
    late = ("packed", study.REPORTED, study.THIN_KEPT, study.SMOKE_SEED)
    assert properties._readings(late) == [
        (target, reading)
        for reading in (study.SHIPPED, study.FIRST_ORDER)
        for target in ("V", study.CURVE, study.JOINT)
    ]


def test_a_refused_and_a_withheld_attempt_are_counted_and_redrawn(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    cell = study.CELLS["rows_difference"]
    real, calls = laws.fit, []

    def failing(law: Any, frame: pd.DataFrame) -> Any:
        calls.append(float(frame["Y"].iloc[0]))
        if len(calls) == 1:
            raise CleverlyError("the information matrix is singular")
        if len(calls) == 2:
            raise CleverlyError("a message no entry names")
        result = real(law, frame)
        if len(calls) == 3:
            thin = {
                name: dataclasses.replace(estimate, inference="few_deciding_units_plugin")
                for name, estimate in result.estimates.items()
            }
            return dataclasses.replace(result, estimates=thin)
        return result

    monkeypatch.setattr(laws, "fit", failing)
    kept = study.kept_fit(cell, lambda attempt: _rng(cell.name, 0, attempt))
    assert kept.attempts == 4 and len(set(calls)) == 4
    lost = {reason: count for reason, count in kept.lost.items() if count}
    assert lost == {"separation": 1, "unclassified": 1, "withheld": 1}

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
    joint: Mapping[str, float] | None = None,
) -> pd.DataFrame:
    """Calibrated rows of every reading of a cell.

    ``scale`` multiplies the shipped standard error, ``control`` is the relative half-width of the
    first-order reading of a gated target, ``wide`` the shipped width of a target whose width is
    gated, and ``joint`` the rejection rate of each reading of the joint test.
    """
    rates = {study.SHIPPED: 0.05, study.FIRST_ORDER: 0.1} | dict(joint or {})
    frames = []
    for target, reading in cell.pairs:
        size = cell.replicates(target)
        error = np.random.default_rng(12).normal(size=size)
        shipped = reading == study.SHIPPED
        half = scale if shipped else control if target in cell.gated and cell.control else 1.0
        pvalue = (np.random.default_rng(3).permutation(size) + 0.5) / size
        frames.append(
            pd.DataFrame(
                {
                    "cell": study.property_cell(cell.name, target, reading),
                    "replicate": np.arange(size),
                    "estimate": error,
                    "std_error": half,
                    "covered": (np.abs(error) <= 1.959964 * half).astype(int),
                    "rejected": (pvalue < rates[reading]).astype(int),
                    "width": 2 * 1.959964 * half * (wide if shipped else 1.0),
                    "fit_attempts": 1,
                    **{f"lost_{reason}": 0 for reason in study.LOST},
                }
            )
        )
    return pd.concat(frames, ignore_index=True)


def _verdicts(rows: pd.DataFrame) -> dict[str, set[bool]]:
    table = study.gate_table(rows)
    return {str(gate): set(group["passed"]) for gate, group in table.groupby("gate")}


def test_every_gate_passes_on_calibrated_rows_and_fails_on_its_defect(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # The bootstrap at the declared 10,000 draws takes a minute a cell; its band is wide of these.
    margins = dataclasses.replace(near.STUDY.margins, bootstrap_replicates=200)
    monkeypatch.setattr(near, "STUDY", dataclasses.replace(near.STUDY, margins=margins))
    packed = study.CELLS["packed"]
    gates = ("coverage", "se_ratio", "withheld", "width", "control", "joint", "joint_control")
    assert _verdicts(_rows(packed)) == {gate: {True} for gate in gates}
    short = _verdicts(_rows(packed, scale=0.92))
    assert short["coverage"] == short["se_ratio"] == {False}
    # A control that is calibrated, or that covers too much, is no control.
    for control in (1.0, 1.2):
        assert _verdicts(_rows(packed, control=control))["control"] == {False}
    assert _verdicts(_rows(packed, wide=1.01))["width"] == {False}
    for rate in (0.025, 0.065):
        assert _verdicts(_rows(packed, joint={study.SHIPPED: rate}))["joint"] == {False}
    # A chi-square test that keeps its level, or rejects too rarely, does not show the defect.
    for rate in (0.05, 0.02):
        read = _verdicts(_rows(packed, joint={study.FIRST_ORDER: rate}))
        assert read["joint_control"] == {False} and read["joint"] == {True}
    for reason in ("withheld", "unclassified"):
        rows = _rows(packed)
        hit = rows["replicate"] % 50 == 0
        rows.loc[hit, "fit_attempts"] = 2
        rows.loc[hit, f"lost_{reason}"] = 1
        assert _verdicts(rows)["withheld"] == {False}
    wide = 1.14
    table = study.gate_table(_rows(study.CELLS["packed_ratio"], scale=wide))
    passed = table.set_index("gate")["passed"]
    # Over-coverage of the thin log ratio is known, so its coverage gate reads the floor alone.
    assert passed["coverage"] and not passed["se_ratio"]
    assert _verdicts(_rows(packed, scale=wide))["coverage"] == {False}


def _every_cell(monkeypatch: pytest.MonkeyPatch) -> pd.DataFrame:
    """Synthetic rows of every declared cell, where the differential reads one pair in four."""
    cells = tuple(f"{study.FAMILY}/{cell}" for cell in study.PROPERTY_CELLS[study.FAMILY])
    monkeypatch.setattr(properties, "differential_cells", lambda: cells)
    return property_differential.synthetic_rows(properties)


def test_the_gate_table_names_every_declared_gate_once(monkeypatch: pytest.MonkeyPatch) -> None:
    rows = _every_cell(monkeypatch)
    table = study.gate_table(rows)
    assert not table.duplicated(["gate", "cell"]).any()
    thin = sum(len(cell.gated) for cell in study.CELLS.values() if cell.kind == "thin")
    dense = sum(len(cell.gated) for cell in study.CELLS.values() if cell.kind == "dense")
    control = sum(len(cell.gated) for cell in study.CELLS.values() if cell.control)
    widths = sum(len(cell.widths) for cell in study.CELLS.values())
    assert (thin, control) == (27, 10)
    assert table["gate"].value_counts().to_dict() == {
        "coverage": thin + dense,
        "se_ratio": thin + dense,
        "withheld": thin + dense + 4,
        "width": widths,
        "control": control,
        "joint": 4,
        "joint_control": 3,
    }
    summary = properties.summarize_properties(rows)
    assert set(summary["cell"]) == set(study.PROPERTY_CELLS[study.FAMILY])
    assert summary.loc[summary["role"] == "diagnostic", "passed"].all()


def test_the_attempt_and_count_tables_read_the_rows(monkeypatch: pytest.MonkeyPatch) -> None:
    rows = _every_cell(monkeypatch)
    hit = rows["cell"].str.startswith("labelled_rows__")
    rows.loc[hit, "fit_attempts"] = 2
    rows.loc[hit, "lost_separation"] = 1
    own = rows["cell"] == "regimen_gap__V__corrected"
    rows.loc[own, ["covered", "deciding_rows", "followers"]] = [1, 30.0, 4]
    first = rows.index[own][:10]
    rows.loc[first, ["covered", "deciding_rows", "followers"]] = [0, 12.0, 0]
    attempts = study.attempt_table(rows)
    assert list(attempts["cell"]) == list(study.CELLS)
    row = attempts.set_index("cell").loc["labelled_rows"]
    assert (row["share_kept"], row["share_separation"], row["share_withheld"]) == (0.5, 0.5, 0.0)
    counts = study.count_table(rows).set_index(["cell", "target", "reading"])
    assert len(counts) == sum(2 * len(cell.targets) for cell in study.CELLS.values())
    read = counts.loc[("regimen_gap", "V", "corrected")]
    assert (read["kept_below_floor"], read["kept_no_follower"]) == (10, 10)
    assert read["share_covered_below_floor"] == read["share_covered_no_follower"] == 0.0
    assert read["share_covered_from_floor"] == 1.0


def test_the_primary_rows_have_the_schema_and_the_declared_estimands() -> None:
    rows = pd.DataFrame(study.primary_rows("rows_difference", 0))
    assert set(REPLICATE_COLUMNS) <= set(rows)
    assert list(rows["estimand"]) == ["V"]
    frame, truths = study.draw_from_seed("packed", study.PRIMARY_N, 5)
    assert len(frame) == study.PRIMARY_N and truths == {"V": 0.6}
    assert all(study.CELLS[name].n == study.PRIMARY_N for name in study.SCENARIOS)
    with pytest.raises(ValueError, match="declared at n"):
        study.draw_from_seed("packed", 500, 5)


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
        cell, target, _ = study.split_name(str(name))
        assert row["size"] == row["nunique"] == cell.replicates(target), name
    # Each table reads its own columns, so that the 9.6 million rows are never held whole.
    lost = tuple(name for name in properties.SIDE_COLUMNS if name.startswith("lost_"))
    reads = ("covered", "rejected", "pvalue", "reference_df", "units", "deciding_rows", "followers")
    for build, columns, file in (
        (study.attempt_table, ("fit_attempts", *lost), study.ATTEMPTS_FILE),
        (study.count_table, reads, study.COUNTS_FILE),
    ):
        rows = _committed(("cell", *columns))
        table = build(
            rows.astype({name: "int32" for name in columns if rows[name].dtype == "int64"})
        )
        committed = pd.read_csv(study.STUDY.artifact(file))
        pd.testing.assert_frame_equal(table, committed, check_dtype=False)


# ---- the targeted rerun of X343 ------------------------------------------------------------------


def test_the_rerun_fits_the_selected_keys_and_no_other() -> None:
    run = rerun.shards()
    files = [run.checkpoint_files(3, shard, properties=True) for shard in ((1, 2), (2, 2), None)]
    primary = 3 * len(rerun.SELECTED)
    assert len(files[2]) == primary + sum(study.CELLS[name].kept for name in rerun.SELECTED)
    assert set(files[0]) | set(files[1]) == set(files[2]) and not set(files[0]) & set(files[1])
    whole = regenerate.RUN.checkpoint_files(3, None, properties=True)
    assert set(files[2]) < set(whole)


def _fitted(replicates: Sequence[int], *, rule: bool = True) -> pd.DataFrame:
    keys = [("rows_hazard", replicate, 40, study.PROPERTY_SEED) for replicate in replicates]
    fit = properties._fit if rule else functools.partial(rerun._without_rule, properties._fit)
    return pd.DataFrame([row for key in keys for row in fit(key, None)])


def test_the_replay_refuses_every_difference_that_the_rule_did_not_make() -> None:
    old, index = _fitted((0, 1, 2)), ["cell", "replicate"]
    shuffled = old.sample(frac=1.0, random_state=1)
    assert rerun.replay(old, shuffled, index, moves=True) == []
    moved = old.copy()
    second = moved["replicate"] == 1
    moved.loc[second, "fit_attempts"] += 2
    moved.loc[second, "lost_withheld"] += 2
    moved.loc[second, "estimate"] += 1.0
    assert rerun.replay(moved, old, index, moves=True) == [1]
    with pytest.raises(rerun.ReplayMiss):
        rerun.replay(moved, old, index, moves=False)
    wider = old.assign(width=old["width"] + 2e-6)
    assert rerun.replay(wider, old, index, moves=False, limits=rerun.LIMITS_TOLERANCE) == []
    wrong = (
        wider,
        old.assign(estimate=old["estimate"] + 2e-6),
        old.assign(covered=1 - old["covered"]),
        # Fewer attempts, or more of them that another refusal took.
        old.assign(fit_attempts=old["fit_attempts"] - 1),
        old.assign(fit_attempts=old["fit_attempts"] + 1),
        old.iloc[1:],
    )
    for rows in wrong:
        with pytest.raises(rerun.ReplayMiss):
            rerun.replay(rows, old, index, moves=True)


def test_a_moved_fit_is_held_to_both_runs() -> None:
    """The committed run predates the rule, so a moved fit without it is the committed one."""
    index = ["cell", "replicate"]
    before, after = (_fitted(range(6), rule=rule) for rule in (False, True))
    moved = rerun.replay(after, before, index, moves=True)
    assert moved
    keys = [
        (properties._fit, ("rows_hazard", replicate, 40, study.PROPERTY_SEED), None)
        for replicate in moved[:2]
    ]
    assert rerun.confirmed(keys, after, before, index, 1) == len(keys)
    for new, old in ((after, _raised(before)), (_raised(after), before)):
        with pytest.raises(rerun.ReplayMiss):
            rerun.confirmed(keys, new, old, index, 1)


def _raised(rows: pd.DataFrame) -> pd.DataFrame:
    return rows.assign(estimate=rows["estimate"] + 1.0)


def test_shards_that_ran_without_the_rule_are_refused() -> None:
    rerun._acted("rows_hazard", [3], 2_000)
    rerun._acted("rows_hazard", [], 4)
    with pytest.raises(rerun.ReplayMiss):
        rerun._acted("rows_hazard", [], 2_000)


def test_a_moved_primary_fit_is_held_to_both_runs() -> None:
    index = ["scenario", "replicate", "estimand"]
    fits = [(study.primary_rows, "rows_hazard", replicate) for replicate in range(2)]
    old = pd.DataFrame([row for fit in fits for row in rerun._without_rule(*fit)])
    new = pd.DataFrame([row for fit in fits for row in rerun._with_rule(*fit)])
    # The rows carry no attempts, so the first replay returns them and the refits refuse.
    assert rerun.replay(_raised(new), old, index, moves=True) == [0, 1]
    assert rerun.confirmed(fits, new, old, index, 1) == 2
    for wrong in ((_raised(new), old), (new, _raised(old))):
        with pytest.raises(rerun.ReplayMiss):
            rerun.confirmed(fits, *wrong, index, 1)


def test_the_audit_finds_a_silent_set_in_each_discrete_law() -> None:
    assert set(rerun.DISCRETE) == {
        "rows_binary", "packed_ratio", "rows_ratio_32", "rows_ratio_60", "rows_logit", "dense_hazard",
    }  # fmt: skip
    for name in rerun.DISCRETE:
        law = study.CELLS[name].law
        frame = laws.draw(law, _rng(name))
        assert rerun._values_vary(law, frame)
        one = (frame["V"] == 1.0) & (frame["A"] == 1)
        if law.family == "hazard":
            silent = frame.assign(event=frame["event"].where(~one, 0))
        else:
            silent = frame.assign(Y=frame["Y"].where(~one, 0.0))
        assert not rerun._values_vary(law, silent)


def test_the_joined_rows_take_each_cell_from_its_own_run() -> None:
    names = ("rows_msm", "rows_hazard", "rows_blip")
    old = pd.DataFrame({"cell": [f"{name}__V__corrected" for name in names], "estimate": 0.0})
    new = pd.DataFrame({"cell": ["rows_hazard__V__corrected"] * 2, "estimate": 1.0})
    rows = rerun.joined(new, old, rerun._fit_set(old["cell"]), names)
    assert list(rows["cell"].str.split("__").str[0]) == [names[0], names[1], names[1], names[2]]
    assert list(rows["estimate"]) == [0.0, 1.0, 1.0, 0.0]
