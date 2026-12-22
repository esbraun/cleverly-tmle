"""X54 (l) S-l2 and S-l3 cells (plan section 4, tests 14 and the S-l3 truths).

Test 14: a contrast against ``always``, composed from one ``reference="never"`` fit's levels,
equals the package's ``reference="always"`` fit in estimate, plug-in standard error, degrees of
freedom and withheld trigger. The declared names equal the names a fit reports. The S-l3
working-model truths solve their normal equations, and the identity link's equals least
squares on the same grid.
"""

from __future__ import annotations

import functools
import math
import re
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from tests.studies import clustered_panel_laws as law
from tests.studies import few_cluster_floor as floor
from tests.studies import few_cluster_longitudinal_designs as study
from tests.studies import few_cluster_longitudinal_msm as msm

pytestmark = pytest.mark.xdist_group("few_cluster_longitudinal_designs")

#: One design per outcome type, the deepest categorical shape included, at a small count.
CASES = (
    ("k2_l2_censored_end", 6, "equal40"),
    ("k3_l3_none_survival", 12, "unequal40"),
    ("k2_l3_censored_competing", 8, "unequal40"),
)


def _reference_fit(
    design: law.PanelDesign, clusters: int, fit: str, frame: pd.DataFrame, dropped: tuple[str, ...]
) -> object:
    estimator = study.subject(
        design,
        clusters,
        study.family_of(fit),
        study.mechanism_of(fit),
        exclude=dropped,
        reference=study.ALWAYS,
    )
    nodes = law.columns(design)
    outcome = nodes.pop("outcome")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return estimator.fit(frame, outcome=outcome, id=law.ID, **nodes)


@pytest.mark.parametrize(("name", "clusters", "sizes"), CASES)
@pytest.mark.parametrize("fit", ["ltmle_in_sample_estimated", "ltmle_cross_fitted_known"])
def test_composed_always_contrasts_equal_the_package_reference_fit(
    name: str, clusters: int, sizes: str, fit: str
) -> None:
    design = law.DESIGNS_BY_NAME[name]
    frame = law.draw(design, clusters, sizes, 41)
    result, dropped = study.fit_draw(
        design, frame, clusters, study.family_of(fit), study.mechanism_of(fit)
    )
    assert study.ALWAYS not in dropped
    reported = {
        e.name
        for e in study.estimands(name)
        if not e.composed and e.regimen not in dropped and e.versus not in dropped
    }
    assert reported == set(result.estimates)
    reference = _reference_fit(design, clusters, fit, frame, dropped)
    composed = [e for e in study.estimands(name) if e.composed and e.regimen not in dropped]
    assert composed
    for estimand in composed:
        built = study.compose(result, estimand)
        package = reference.estimates[estimand.name]
        assert built.psi == pytest.approx(package.psi, abs=1e-12)
        assert floor.trigger_of(built) == floor.trigger_of(package)
        if package.supplies_inference:
            assert built.plugin_std_error == pytest.approx(package.plugin_std_error, rel=1e-9)
            assert built.reference_df == pytest.approx(package.reference_df, rel=1e-9)


def test_composition_reads_the_contrasts_own_degrees_of_freedom() -> None:
    """Witness: without the restamp the composed contrast keeps a level's degrees of freedom,
    which the package's contrast does not (the effective count reads both regimens)."""
    name, clusters, sizes = CASES[1]
    design = law.DESIGNS_BY_NAME[name]
    frame = law.draw(design, clusters, sizes, 41)
    fit = "ltmle_in_sample_estimated"
    result, dropped = study.fit_draw(design, frame, clusters, "ltmle_in_sample", "estimated")
    reference = _reference_fit(design, clusters, fit, frame, dropped)
    moved = 0
    for estimand in study.estimands(name):
        if not estimand.composed or estimand.regimen in dropped:
            continue
        levels = {
            k: n for n, k in result.parameter_index.items() if result.estimates[n].scale == "level"
        }
        raw = result.contrast(
            lambda v: float(v[0] - v[1]),
            [
                levels[(estimand.regimen, estimand.cause, estimand.horizon)],
                levels[(study.ALWAYS, estimand.cause, estimand.horizon)],
            ],
            name=estimand.name,
        )
        package = reference.estimates[estimand.name]
        if package.supplies_inference and not math.isclose(
            raw.reference_df, package.reference_df, rel_tol=1e-9
        ):
            moved += 1
    assert moved > 0


def test_declared_kinds_and_truths_cover_every_estimate() -> None:
    for design in law.DESIGNS:
        truths = study.estimand_truths(design.name)
        names = [e.name for e in study.estimands(design.name)]
        assert len(names) == len(set(names))
        assert set(truths) == set(names)
        assert all(math.isfinite(value) for value in truths.values())
    kinds = {e.kind for d in law.DESIGNS for e in study.estimands(d.name)}
    assert kinds == {
        "arm_mean_always_never",
        "arm_mean_static",
        "contrast_always_never",
        "contrast_static",
        "rule_mean",
        "rule_contrast",
        "stochastic_mean",
        "stochastic_contrast",
        "policy_mean",
        "policy_contrast",
    }


@pytest.mark.parametrize(
    "name",
    ["k2_l3_censored_end", "k3_l2_none_survival", "k2_l2_censored_competing", "k2_lc_censored_end"],
)
@pytest.mark.parametrize("link", msm.LINKS)
def test_working_model_truths_solve_their_normal_equations(name: str, link: str) -> None:
    design = law.DESIGNS_BY_NAME[name]
    for cause, beta in msm.coefficient_truths(name, link).items():
        score = np.zeros(beta.size)
        rows, targets, masses = [], [], []
        for regimen in msm.regimens(design):
            w1, _, mass, values = law.grid_values(design, regimen)
            for horizon in study.horizons(design):
                x = msm._row(design, regimen, horizon, w1)
                g = values[msm._key(design, cause, horizon)].reshape(-1)
                score += x.T @ (g - mass.reshape(-1) * msm._INVERSE[link](x @ beta))
                rows.append(x)
                targets.append(g / mass.reshape(-1))
                masses.append(mass.reshape(-1))
        assert np.max(np.abs(score)) < 1e-10
        if link == "identity":
            x, y, w = np.vstack(rows), np.concatenate(targets), np.concatenate(masses)
            least = np.linalg.solve(x.T @ (w[:, None] * x), x.T @ (w * y))
            np.testing.assert_allclose(beta, least, rtol=1e-9, atol=1e-12)


def test_working_model_names_equal_a_fit() -> None:
    design = law.DESIGNS_BY_NAME["k2_l2_censored_competing"]
    frame = law.draw(design, 10, "equal40", 3)
    rows, _ = msm.fit_rows(
        "ltmle_in_sample_known_logit", design, "equal40", 10, 0, frame, requested=1
    )
    cells = {r["cell"].split("__")[0].split("-", 2)[2] for r in rows}
    assert cells == {e.name for e in msm.estimands(design.name)}


def test_each_study_draws_from_its_own_seed() -> None:
    """Design review B1 (re-review R3): the runner's S-l3 rows are the fit of the draw from
    S-l3's seed, not of S-l2's; and neither study's seeds are any other study's."""
    name, sizes, clusters = key = ("k2_l2_censored_end", "equal40", 4)
    design = law.DESIGNS_BY_NAME[name]
    fit = msm.S_L3.fits_of(design, clusters)[0]
    rows = study.key_rows(key, stream="probe", replicates=1, fits=(fit,), spec=msm.S_L3)
    ran = rows.loc[rows["cell"].str.endswith("__t_reference"), "estimate"].to_numpy()

    def direct(seed: int) -> np.ndarray:
        frame = law.draw(design, clusters, sizes, study.draw_seed(*key, 0, "probe", seed))
        out, _ = msm.fit_rows(fit, design, sizes, clusters, 0, frame, requested=1)
        return np.array([r["estimate"] for r in out if r["cell"].endswith("__t_reference")])

    np.testing.assert_allclose(ran, direct(msm.S_L3.seed), rtol=0, atol=1e-12)
    assert not np.allclose(ran, direct(study.S_L2.seed))
    ours = {study.SEED, study.RESAMPLING_SEED, msm.SEED, msm.RESAMPLING_SEED}
    assert len(ours) == 4
    pattern = re.compile(r"^[A-Z_]*SEED[A-Z_]*: Final\[int\] = ([0-9_]+)", re.MULTILINE)
    others = {
        int(value)
        for path in Path(study.__file__).parent.glob("*.py")
        if path.stem not in {"few_cluster_longitudinal_designs", "few_cluster_longitudinal_msm"}
        for value in pattern.findall(path.read_text(encoding="utf-8"))
    }
    assert others
    assert not ours & others


def test_no_declared_contrast_is_zero_by_construction() -> None:
    """Design review B2: a pair of plans that agree at every node through the horizon is not
    declared, and on a draw no declared contrast reads estimate 0 with standard error 0."""
    for design in law.DESIGNS:
        by_name = {r.name: r for r in law.regimens(design)}
        for estimand in study.estimands(design.name):
            if estimand.versus is not None:
                assert not study.agrees(
                    design, by_name[estimand.regimen], by_name[estimand.versus], estimand.horizon
                )
    design = law.DESIGNS_BY_NAME["k3_l2_none_survival"]
    frame = law.draw(design, 12, "equal40", 5)
    rows, _ = study.fit_rows("ltmle_in_sample_known", design, "equal40", 12, 0, frame, requested=1)
    zero = [r["cell"] for r in rows if r["trigger"] == study.ZERO_SE]
    assert zero == []


def _all_at(frame: pd.DataFrame, design: law.PanelDesign, node: int, level: int) -> pd.DataFrame:
    out = frame.copy()
    out[f"A{node}"] = float(level)
    return out


def test_a_refused_reference_keeps_the_other_regimens() -> None:
    """Design review B3: with no ``never`` follower the draw keeps ``always``'s cells, and its
    contrasts against ``always`` equal a ``reference="always"`` fit without ``never``."""
    design = law.DESIGNS_BY_NAME["k2_l2_none_end"]
    frame = _all_at(law.draw(design, 10, "equal40", 7), design, 1, design.top)
    fit = "ltmle_in_sample_known"
    rows, dropped = study.fit_rows(fit, design, "equal40", 10, 0, frame, requested=1)
    assert "never" in dropped and study.ALWAYS not in dropped
    reported = {r["cell"].split("__")[0].split("-", 2)[2] for r in rows}
    assert "ey_regimen[always]" in reported
    assert not any("never" in name for name in reported)
    reference = _reference_fit(design, 10, fit, frame, dropped)
    result, _ = study.fit_draw(design, frame, 10, "ltmle_in_sample", "known")
    for estimand in study.estimands(design.name):
        if estimand.versus == study.ALWAYS and estimand.regimen not in dropped:
            built = result.estimates.get(estimand.name) or study.compose(result, estimand)
            package = reference.estimates[estimand.name]
            assert built.psi == pytest.approx(package.psi, abs=1e-12)
            assert built.plugin_std_error == pytest.approx(package.plugin_std_error, rel=1e-9)


@pytest.mark.parametrize(
    "message",
    [
        "no unit followed regimen 'stochastic' through time 3 in outer training fold 2, so no unit",
        "regimen 'stochastic' puts probability on 2.0 at time 3, but no unit observed there",
        "no unit's observed treatment history through time 3 has positive probability under "
        "regimen 'stochastic' while remaining in the study, so no unit there can be regressed",
    ],
)
def test_every_refusal_wording_names_its_regimen(message: str) -> None:
    """Design review B3: the follower and policy-support refusals all name the regimen."""
    assert "no unit" in message
    match = study._UNFOLLOWED.search(message)
    assert match is not None and match.group(1) == "stochastic"


def test_estimates_do_not_read_other_regimens() -> None:
    """Review m2: a level is the same whether or not the fit holds the other regimens, which
    is what lets :func:`fit_draw` drop a refused regimen and keep the rest."""
    design = law.DESIGNS_BY_NAME["k2_l3_censored_survival"]
    frame = law.draw(design, 10, "unequal40", 9)
    for family in study.FAMILIES:
        full, _ = study.fit_draw(design, frame, 10, family, "estimated")
        nodes = law.columns(design)
        outcome = nodes.pop("outcome")
        estimator = study.subject(
            design, 10, family, "estimated", exclude=("rule", "adverse", "stochastic")
        )
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            part = estimator.fit(frame, outcome=outcome, id=law.ID, **nodes)
        for name, estimate in part.estimates.items():
            assert estimate.psi == full.estimates[name].psi
            assert estimate.plugin_std_error == full.estimates[name].plugin_std_error


def test_a_resumed_key_reads_the_rows_of_an_uninterrupted_one(tmp_path, monkeypatch) -> None:
    """Review m1: a key stopped after a checkpoint resumes to the same rows and records."""
    monkeypatch.setattr(study, "ROW_CHUNK", 2)
    key = ("k1_l2_censored_end", "equal40", 6)
    fits = ("ltmle_in_sample_known",)
    whole = study.key_rows(key, stream="probe", replicates=4, fits=fits)
    folder = tmp_path / "chunks"
    study.key_rows(key, stream="probe", replicates=4, fits=fits, checkpoint=folder)
    (folder / "chunk-000002.parquet").unlink()
    resumed = study.key_rows(key, stream="probe", replicates=4, fits=fits, checkpoint=folder)
    columns = [c for c in whole.columns if c != "cpu_seconds"]
    pd.testing.assert_frame_equal(whole[columns], resumed[columns])
    assert whole.attrs["follow"] == resumed.attrs["follow"]
    assert len(resumed.attrs["cpu"]) == 4


@pytest.mark.filterwarnings("ignore::RuntimeWarning")
def test_a_shard_writes_every_declared_cell(tmp_path) -> None:
    """Review m1: a shard's keys hold every declared cell once, in the moments or among the
    unreadable ones (every fit lost at 4 clusters of the deepest competing design)."""
    keys = [("k1_l2_none_end", "equal40", 4), ("k3_l3_censored_competing", "unequal40", 4)]
    labels = study.run_shard(
        stream="pilot",
        replicates=3,
        shard=0,
        shards=1,
        output=tmp_path / "out",
        scratch=tmp_path / "scratch",
        costs=dict.fromkeys(keys, 1.0),
    )

    def read(name: str) -> pd.DataFrame:
        return pd.concat([pd.read_csv(tmp_path / "out" / label / name) for label in labels])

    kept = []
    for label in labels:
        path = tmp_path / "out" / label / "property-moments.parquet"
        if path.exists():
            present = pd.read_parquet(path).groupby("cell")["present"].sum()
            names = present.index[present >= 2]
            kept += [f"{cell}__{arm}" for cell in names for arm, _ in study.ARMS]
    cells = [*kept, *read("property-unreadable.csv")["cell"]]
    assert len(cells) == len(set(cells))
    assert set(cells) == {
        study.cell_name(fit, name, e.name, sizes, clusters, arm)
        for fit, name, sizes, clusters, e in study.declared_cells()
        if (name, sizes, clusters) in keys
        for arm, _ in study.ARMS
    }
    assert set(read("key.csv")["fit"]) == {
        "ltmle_cross_fitted_known",
        "ltmle_cross_fitted_estimated",
    }
    follow = read("pilot-follow.csv")
    assert set(follow["regimen"]) == {"rule", "adverse", "stochastic"}
    assert follow["follow_share"].between(0.0, 1.0).all()


@pytest.mark.filterwarnings("ignore::RuntimeWarning")
def test_a_pilot_key_skips_the_summary_and_checks_its_lost_records(tmp_path, monkeypatch) -> None:
    """The pilot reading takes the moments, so a pilot key computes no summary: its files are
    those the reading needs, and rows that disagree with the lost records still stop it."""
    key = ("k3_l3_censored_end", "unequal40", 10)
    run = functools.partial(
        study.run_shard, stream="pilot", replicates=3, shard=0, shards=1, costs={key: 1.0}
    )
    (label,) = run(output=tmp_path / "out", scratch=tmp_path / "scratch")
    here = tmp_path / "out" / label
    written = {path.name for path in here.iterdir()}
    assert {
        "key.csv",
        "pilot-follow.csv",
        "property-lost.csv",
        "property-moments.parquet",
    } < written
    assert not {"properties.csv", "property-failure-accounting.csv"} & written
    assert len(pd.read_csv(here / "property-lost.csv"))  # this key loses estimates

    whole = study.key_rows

    def forgetful(*args, **kwargs):
        rows = whole(*args, **kwargs)
        rows.attrs["lost"] = []
        return rows

    monkeypatch.setattr(study, "key_rows", forgetful)
    with pytest.raises(ValueError, match="not the recorded failures"):
        run(output=tmp_path / "again", scratch=tmp_path / "scratch-again")


def test_follow_share_matches_the_package_reading() -> None:
    """Review M1: the frame's follow share equals the one the package reads off the fit."""
    design = law.DESIGNS_BY_NAME["k2_l3_censored_survival"]
    frame = law.draw(design, 10, "equal40", 13)
    result, dropped = study.fit_draw(design, frame, 10, "ltmle_in_sample", "known")
    shares = study.draw_follow(design, frame)
    for regimen, share in shares.items():
        if regimen in dropped:
            continue
        estimand = next(
            e for e in study.estimands(design.name) if e.regimen == regimen and e.versus is None
        )
        _, package = study.package_kind(result, estimand)
        assert share == pytest.approx(package, abs=1e-12)


@pytest.mark.parametrize("link", msm.LINKS)
def test_continuous_working_model_truths_match_a_large_fit(link: str) -> None:
    """S-l3 on a continuous design: the shift model's truths agree with a 150-cluster fit."""
    design = law.DESIGNS_BY_NAME["k1_lc_none_end"]
    frame = law.draw(design, 150, "equal40", 21)
    rows, _ = msm.fit_rows(
        f"ltmle_in_sample_estimated_{link}", design, "equal40", 150, 0, frame, requested=1
    )
    z = [
        (r["estimate"] - r["truth"]) / r["std_error"]
        for r in rows
        if r["cell"].endswith("__t_reference")
    ]
    assert len(z) == 5
    assert max(abs(v) for v in z) < 4.5


@pytest.mark.parametrize("replicate", [9, 10])
def test_composed_contrast_of_levels_with_different_statuses(replicate: int) -> None:
    """Re-review R1 witness: on these draws one level reads ``no_cluster_variance_plugin``
    after its own restamp and the other does not, so a contrast composed from the restamped
    levels is refused; the package's ``reference="always"`` fit reports every one of them."""
    name, clusters, sizes = "k3_l2_censored_survival", 6, "unequal40"
    design = law.DESIGNS_BY_NAME[name]
    frame = law.draw(
        design, clusters, sizes, study.draw_seed(name, sizes, clusters, replicate, "probe", 4242)
    )
    result, dropped = study.fit_draw(design, frame, clusters, "ltmle_in_sample", "known")
    levels = {e.inference for e in result.estimates.values() if e.scale == "level"}
    assert len(levels) > 1
    reference = _reference_fit(design, clusters, "ltmle_in_sample_known", frame, dropped)
    composed = [
        e
        for e in study.estimands(name)
        if e.composed and e.regimen not in dropped and e.versus not in dropped
    ]
    assert composed
    for estimand in composed:
        built = study.compose(result, estimand)
        package = reference.estimates[estimand.name]
        assert built.inference == package.inference
        assert built.psi == pytest.approx(package.psi, abs=1e-12)
        assert floor.trigger_of(built) == floor.trigger_of(package)
        if package.supplies_inference:
            assert built.plugin_std_error == pytest.approx(package.plugin_std_error, rel=1e-9)
            assert built.reference_df == pytest.approx(package.reference_df, rel=1e-9)


@pytest.mark.parametrize(("stream", "latent"), [("pilot", "step"), ("step", "scaled")])
def test_step_latent_runs_only_on_its_own_stream(stream: str, latent: str, tmp_path: Path) -> None:
    """Re-review R4: the step pilot cannot reuse the scaled pilot's draws or seeds."""
    with pytest.raises(ValueError, match="step latent"):
        study.run_shard(
            stream=stream,
            replicates=1,
            shard=0,
            shards=1,
            output=tmp_path / "out",
            scratch=tmp_path / "scratch",
            latent=latent,
        )


def test_the_estimated_mechanism_takes_the_packages_default_bound() -> None:
    """On this pilot draw the estimated censoring model separates: a bound of 1e-8 lets one
    weight through and the cluster SE reads above 1e5; the default bound holds it. The known
    mechanism keeps S-b's bound."""
    name, sizes, clusters = "k2_l2_censored_competing", "unequal40", 9
    design = law.DESIGNS_BY_NAME[name]
    frame = law.draw(design, clusters, sizes, study.draw_seed(name, sizes, clusters, 314, "pilot"))

    def largest(result: object) -> float:
        return max(e.plugin_std_error or 0.0 for e in result.estimates.values())

    result, _ = study.fit_draw(design, frame, clusters, "ltmle_cross_fitted", "estimated")
    assert result.config.g_bounds == (0.01, 1.0)
    assert largest(result) < 1.0
    estimator = study.subject(
        design, clusters, "ltmle_cross_fitted", "estimated", g_bounds=study.G_BOUNDS["known"]
    )
    nodes = law.columns(design)
    outcome = nodes.pop("outcome")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        loose = estimator.fit(frame, outcome=outcome, id=law.ID, **nodes)
    assert largest(loose) > 1e3
    known, _ = study.fit_draw(design, frame, clusters, "ltmle_cross_fitted", "known")
    assert known.config.g_bounds == (1e-8, 1.0)


def test_both_studies_declare_one_bound_per_mechanism() -> None:
    design = law.DESIGNS_BY_NAME["k2_l2_censored_end"]
    for fit in msm.FITS:
        declared = study.G_BOUNDS["known" if "_known_" in fit else "estimated"]
        assert msm.subject(design, 10, fit).g_bounds == declared
        assert study.bound_label(fit) == str(declared)
    for fit in study.FITS:
        subject = study.subject(design, 10, study.family_of(fit), study.mechanism_of(fit))
        assert study.bound_label(fit) == str(subject.g_bounds)


def test_a_key_finished_at_another_bound_is_refused() -> None:
    timing = pd.DataFrame({"fit": ["ltmle_in_sample_known", "ltmle_in_sample_estimated"]})
    with pytest.raises(ValueError, match="another g_bounds"):
        study.check_bounds(timing, "a key of the first pilot")
    timing["g_bounds"] = timing["fit"].map(study.bound_label)
    study.check_bounds(timing, "a key")
    timing["g_bounds"] = str(study.G_BOUNDS["known"])
    with pytest.raises(ValueError, match="another g_bounds"):
        study.check_bounds(timing, "a key")


def test_chain_costs_holds_every_count_of_the_named_chains_only() -> None:
    chosen = study.chain_costs(["k3_l2_none_end:equal40"])
    counts = [key[2] for key in study.keys(study.S_L2) if key[:2] == ("k3_l2_none_end", "equal40")]
    assert sorted(chosen) == [("k3_l2_none_end", "equal40", c) for c in sorted(counts)]
    packed = [key for shard in study.pack(chosen, 4) for key in shard]
    assert sorted(packed) == sorted(chosen)
    with pytest.raises(ValueError, match="unknown design"):
        study.chain_costs(["k3_l2_none_end:equal"])
