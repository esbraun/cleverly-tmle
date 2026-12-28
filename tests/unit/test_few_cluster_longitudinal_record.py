"""The record tests of S-l2 and S-l3 (X54 (l), plan 5.7 to 5.9) on a constructed record.

Each study's driver runs every key of one small design on constructed draws, and
:func:`~tests.studies.few_cluster_longitudinal_record.write_record` combines the keys into the files
the study will commit. The tests recompute the verdicts, figures, unreadable rows and floors, and
damage each file and each stamp in turn. The same checks on a study's committed record are
``test_few_cluster_longitudinal_committed_record.py``'s, which reads it at the declared boundaries.

The looks and the interim boundary are scaled down so that a cell can pass or fail early within 180
draws. The declared boundaries have their own tests in ``test_few_cluster_sequential.py``.
"""

from __future__ import annotations

import dataclasses
import json
import math
import shutil
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from cleverly import _inference_status as status
from tests.studies import clustered_panel_laws as law
from tests.studies import few_cluster_floor as floor
from tests.studies import few_cluster_longitudinal_designs as designs
from tests.studies import few_cluster_longitudinal_designs_properties as designs_properties
from tests.studies import few_cluster_longitudinal_looks as looks
from tests.studies import few_cluster_longitudinal_msm as msm
from tests.studies import few_cluster_longitudinal_msm_properties as msm_properties
from tests.studies import few_cluster_longitudinal_pilot as pilot
from tests.studies import few_cluster_longitudinal_record as record
from tests.studies import few_cluster_moments as fm
from tests.studies import few_cluster_sequential as seq
from tests.studies.evidence import property_failures as pf
from tests.studies.evidence.inference import clopper_pearson

pytestmark = pytest.mark.xdist_group("few_cluster_longitudinal_record")

SMALL_LOOKS = (60, 120, 180)
DF = 30.0

#: S-l2 on its in-sample transfer design with one estimate of each regimen role, S-l3 on the
#: continuous design (an estimated mechanism only) with three coefficients.
KEPT = (
    "ey_regimen[never]",
    "ey_regimen[always]",
    "ey_regimen[rule]",
    "ey_regimen[adverse]",
    "ate_regimen[always vs never]",
)
SPECS = {
    "s-l2": dataclasses.replace(
        designs.S_L2,
        designs=("k1_l2_none_end",),
        estimands=lambda name: tuple(e for e in designs.estimands(name) if e.name in KEPT),
    ),
    "s-l3": dataclasses.replace(
        msm.S_L3,
        designs=("k1_lc_none_end",),
        estimands=lambda name: msm.S_L3.estimands(name)[:3],
    ),
}


def _script(fit: str, sizes: str, clusters: int, estimand: str, position: int) -> dict:
    """What one constructed cell does: its SE scale, its paired ratio, and the draws it loses."""
    out = {"scale": 1.0, "paired": 0.5, "whole": 0, "alone": 0, "withheld": 0}
    last = position == 2
    if fit.startswith("ltmle_in_sample_estimated") and last and clusters <= 8:
        out["scale"] = 0.3  # covers nothing: red to 8 clusters
    if fit.startswith("ltmle_cross_fitted") and clusters == 4 and sizes == "equal40":
        out["whole"] = 12  # one fit in twelve is lost
    if fit.startswith("ltmle_cross_fitted") and clusters == 4 and sizes == "unequal40" and last:
        out["alone"] = 10**6  # every draw but the first
    if fit.startswith("ltmle_cross_fitted") and position == 1:
        out["paired"] = 0.95  # the control has no power, and the gates do not license it
    if fit.startswith("ltmle_in_sample") and clusters == 39 and position == 0:
        out["alone"] = 90  # two draws of 180, within the allowance
        out["withheld"] = 60  # and three with no interval
    return out


def _table(study: str) -> pd.DataFrame:
    """The gates of the constructed study: the adverse rule left the in-sample family, clause 1 is
    not licensed where the control has no power, and one count reads heavy-tailed."""
    spec = SPECS[study]
    cells = looks.declared(spec)
    names = {e.name: i for i, e in enumerate(spec.estimands(spec.designs[0]))}
    position = cells["estimand"].map(names)
    cross = cells["family"] == "ltmle_cross_fitted"
    out = cells[["fit", "design", "sizes", "clusters", "estimand"]].copy()
    out["gated"] = ~((cells["regimen"] == "adverse") & ~cross)
    out["licensed"] = ~(cross & (position == 1))
    out["heavy"] = (cells["clusters"] == 20) & (position == 0)
    out["deferred"] = False
    return out


def _constructed_rows(
    key, *, first=0, replicates, fits, spec, requested=None, exclude=None, **_: object
):
    """Every arm row of the scripted configurations, a function of the draw index alone. Errors
    come in pairs of opposite sign, so no cell is biased."""
    name, sizes, clusters = key
    draws = np.arange(first, replicates)
    frames, lost, cpu = [], [], []
    place = {"design": name, "sizes": sizes, "clusters": clusters}
    for fit in fits:
        cpu += [{"fit": fit, "replicate": int(r), "cpu_seconds": 0.5} for r in draws]
        for position, e in enumerate(spec.estimands(name)):
            if e.regimen in (exclude or {}).get(fit, ()):
                continue
            script = _script(fit, sizes, clusters, e.name, position)
            whole = draws % script["whole"] == 1 if script["whole"] else np.zeros(len(draws), bool)
            alone = np.zeros(len(draws), bool)
            if script["alone"]:
                rare = script["alone"] < 10**6
                alone = draws % script["alone"] == 3 if rare else draws > 0
            alone &= ~whole
            lost += [
                {"fit": fit, **place, "replicate": int(r), "error": "ValueError: e", "estimand": x}
                for chosen, x in ((whole & (position == 0), ""), (alone, e.name))
                for r in draws[chosen]
            ]
            kept = draws[~(whole | alone)]
            size = np.random.default_rng([position, clusters]).uniform(0.8, 1.1, 1_000)
            error = size[kept // 2] * np.where(kept % 2, -1.0, 1.0)
            wobble = 1.0 + 0.05 * np.cos(kept * 1.7)
            se = script["scale"] * wobble
            frames.append(
                pd.DataFrame(
                    {
                        "stem": looks.stem_of(fit, name, e.name, sizes, clusters),
                        "replicate": kept,
                        "estimate": 0.25 + error,
                        "se": se,
                        "iid": script["paired"] * se * (1.0 + 0.02 * np.sin(kept)),
                        "kind": e.kind,
                        "held": kept % script["withheld"] == 7 if script["withheld"] else False,
                    }
                )
            )
    wide = pd.concat(frames, ignore_index=True)
    wang = floor.wang_parameters(clusters, designs.BASELINE_COVARIATES)
    factor, wang_df = wang if wang else (math.nan, math.nan)
    readings = {
        "t_reference": (wide["se"], floor.t_critical(DF)),
        "iid_t_control": (wide["iid"], floor.t_critical(DF)),
        "normal_reference": (wide["se"], floor.NORMAL_CRITICAL),
        "t_j_minus_1_reference": (wide["se"], floor.t_critical(clusters - 1)),
        floor.WANG_ARM: (
            wide["se"] * math.sqrt(factor),
            floor.t_critical(wang_df) if wang else math.nan,
        ),
    }
    arms = []
    for arm, role in designs.ARMS:
        se, critical = readings[arm]
        held = wide["held"] | math.isnan(critical)
        half = (critical * se).where(~held)
        low, high = wide["estimate"] - half, wide["estimate"] + half
        arms.append(
            pd.DataFrame(
                {
                    "property": designs.FAMILY,
                    "cell": wide["stem"] + "__" + arm,
                    "role": role,
                    "replicate": wide["replicate"],
                    "n": 40 * clusters,
                    "requested_replicates": requested or replicates,
                    "truth": 0.25,
                    "estimate": wide["estimate"],
                    "std_error": se,
                    "covered": ((low <= 0.25) & (high >= 0.25)).astype(int),
                    "rejected": ((low > 0.0) | (high < 0.0)).astype(int),
                    "withheld": held.astype(int),
                    "trigger": np.where(wide["held"], "constant arm", ""),
                    "reference_df": DF,
                    "half_width": half,
                    "kind": wide["kind"],
                    "package_kind": "k",
                    "follow_share": 0.5,
                    "dropped": 0,
                }
            )
        )
    out = pd.concat(arms, ignore_index=True)
    out.attrs.update(lost=lost, cpu=cpu)
    return out


@pytest.fixture(scope="module", autouse=True)
def _scaled():
    """The boundaries at the constructed run's size, for the driver and every later reading."""
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(seq, "FIRST_FAIL_LOOK", 120)
        patch.setattr(seq, "Z_INTERIM", 2.6)
        patch.setattr(designs, "AUDIT_REPLICATES", 10)
        patch.setattr(seq, "LOST_SHARE", 0.05)
        patch.setattr(looks, "_commit", lambda: "a" * 40)
        patch.setattr(designs, "key_rows", _constructed_rows)
        yield


@pytest.fixture(autouse=True)
def _uncached():
    """``gated_cells`` caches per study what these tests change under it."""
    record.gated_cells.cache_clear()
    yield
    record.gated_cells.cache_clear()


@pytest.fixture(scope="module", params=sorted(SPECS))
def run(request: pytest.FixtureRequest, tmp_path_factory: pytest.TempPathFactory):
    """One study's finished constructed run and its record."""
    study = request.param
    spec, table = SPECS[study], _table(study)
    root = tmp_path_factory.mktemp(study)
    gates = looks.gates_of(table, spec)
    for key in designs.keys(spec):
        label = designs.key_label(key)
        looks.run_key(
            key, spec=spec, output=root / "run" / label, scratch=root / "scratch" / label,
            gates=gates, looks=SMALL_LOOKS,
        )  # fmt: skip
    settings = {"spec": spec, "table": table, "looks": SMALL_LOOKS}
    record.write_record(root / "run", root / "record", **settings)
    summary = pd.read_csv(root / "record" / record.PROPERTIES)
    return SimpleNamespace(
        study=study, run=root / "run", here=root / "record", settings=settings, summary=summary
    )


def _rows(run, fit: str, sizes: str, clusters: int, position: int) -> tuple[pd.Series, pd.Series]:
    spec = run.settings["spec"]
    name = spec.designs[0]
    estimand = spec.estimands(name)[position].name
    stem = looks.stem_of(fit, name, estimand, sizes, clusters)
    table = run.summary.set_index("cell")
    return table.loc[f"{stem}__t_reference"], table.loc[f"{stem}__iid_t_control"]


def _fits(run) -> tuple[str, str]:
    """One in-sample and one cross-fitted configuration of the study."""
    tail = "estimated" if run.study == "s-l2" else "estimated_identity"
    return f"ltmle_in_sample_{tail}", f"ltmle_cross_fitted_{tail}"


# ------------------------------------------------------------------------------- the record


def test_the_record_is_its_moments(run) -> None:
    assert {path.name for path in run.here.iterdir()} == set(record.FILES)
    keys = designs.keys(run.settings["spec"])[::3]
    assert record.record_differences(run.here, replayed=keys, **run.settings) == []


def test_the_rows_state_the_first_deciding_look_and_the_final_figures(run) -> None:
    """A cell of a configuration that ran on keeps its verdict and its bounds at 120 draws while
    its figures read all 180; the figures are those of the rows themselves."""
    inside, _ = _fits(run)
    positive, control = _rows(run, inside, "equal40", 20, 1)
    heavy, _ = _rows(run, inside, "equal40", 20, 0)
    assert (positive["decision_look"], positive["requested_draws"]) == (120, 180)
    assert positive["passed"] and control["passed"]
    assert heavy["heavy"] and heavy["final_look"] and heavy["passed"]
    spec = run.settings["spec"]
    key = (spec.designs[0], "equal40", 20)
    rows = _constructed_rows(key, replicates=180, fits=(inside,), spec=spec)
    mine = rows.loc[rows["cell"] == positive.name]
    error = mine["estimate"] - mine["truth"]
    assert positive["all_draw_coverage"] == pytest.approx(mine["covered"].sum() / 180)
    assert positive["empirical_se"] == pytest.approx(error.std(), rel=1e-4)
    assert positive["se_ratio"] == pytest.approx(mine["std_error"].mean() / error.std(), rel=1e-4)
    iid = rows.loc[rows["cell"] == control.name, "std_error"]
    assert control["paired_se_ratio"] == pytest.approx(
        iid.mean() / mine["std_error"].mean(), rel=1e-4
    )
    # The bounds that decided are the 120-draw ones, on the first draws alone.
    early = error[mine["replicate"].to_numpy() < 120]
    half = seq.Z_INTERIM * early.std() / math.sqrt(120)
    assert positive["bias_upper_bound"] == pytest.approx(
        (early.mean() + half) / early.std(), rel=1e-6
    )
    late = seq.Z_INTERIM * error.std() / math.sqrt(180)
    assert abs(positive["bias_upper_bound"] - late / error.std()) > 0.01


def test_the_reds_read_as_their_script(run) -> None:
    inside, crossed = _fits(run)
    positive, control = _rows(run, inside, "equal40", 8, 2)
    assert positive["gated_decision"] == seq.FAIL and not positive["passed"]
    assert positive["decision_look"] == 120 and positive["all_draw_coverage"] == 0
    # The control row is judged on its own clauses at the same look.
    assert control["passed"] and control["decision_look"] == 120
    # One fit in twelve lost reddens every row of the configuration on its lost share alone.
    for position in range(3):
        for row in _rows(run, crossed, "equal40", 4, position):
            assert not row["passed"] and row["failed_replicates"] == row["requested_draws"] // 12
    # A control without power is red, and not gated where the gates do not license clause 1.
    positive, control = _rows(run, crossed, "equal40", 10, 1)
    assert positive["passed"] and not control["passed"]
    assert control["gated_decision"] == seq.PASS and not control["licensed"]
    assert control["paired_ratio_bound"] > seq.IID_CEILING
    # Two lost draws within the allowance leave a pass.
    positive, _ = _rows(run, inside, "equal40", 39, 0)
    assert positive["failed_replicates"] and positive["passed"]


def test_unreadable_rows_are_listed_and_red(run) -> None:
    listed = pd.read_csv(run.here / record.UNREADABLE)
    expected = {
        row.name
        for fit in run.settings["spec"].fits_of(_design(run), 4)
        if fit.startswith("ltmle_cross_fitted")
        for row in _rows(run, fit, "unequal40", 4, 2)
    }
    assert set(listed["cell"]) == expected and len(expected) >= 2
    assert (listed["kept"] == 1).all()
    red = run.summary.set_index("cell").loc[listed["cell"]]
    assert not red["passed"].any() and not red["property_passed"].any()


def _design(run):
    return law.DESIGNS_BY_NAME[run.settings["spec"].designs[0]]


def test_the_floors_follow_from_the_reds(run) -> None:
    """The third estimate covers nothing to 8 clusters, so its in-sample key is raised to 9; the
    in-sample transfer keys keep their shipped entries; an unlicensed control moves no floor."""
    table = pd.read_csv(run.here / record.FLOORS).set_index(["family", "kind"])
    assert (table["unowned"] == 0).all()
    cross = table.loc["ltmle_cross_fitted"]
    assert (cross["floor"] == 5).all() and cross["reds"].gt(0).any()
    inside = table.loc["ltmle_in_sample"]
    if run.study == "s-l2":
        assert dict(inside["floor"]) == {
            "arm_mean_always_never": 12,
            "contrast_always_never": 6,
            "rule_mean": 9,
        }
        assert dict(inside["shipped"].dropna()) == {
            "arm_mean_always_never": 12,
            "contrast_always_never": 6,
        }
        assert inside.loc["rule_mean", "route"] == "raised: 9"
    else:
        assert set(inside["floor"]) == {9} and table["shipped"].isna().all()
        assert set(inside.index) == {"msm_identity", "msm_log", "msm_logit"}
    # The unpowered control is red at every count of its key.
    assert cross["reds"].max() >= 2 * len(designs.LADDERS["ltmle_cross_fitted"])


def test_a_removed_rule_leaves_every_published_table(run) -> None:
    fits = run.summary["cell"].str.split("-", n=1).str[0]
    adverse = run.summary["cell"].str.contains("adverse")
    assert not (adverse & fits.str.startswith("ltmle_in_sample")).any()
    if run.study == "s-l2":
        assert (adverse & fits.str.startswith("ltmle_cross_fitted")).any()


def _damage(name: str, change):
    def apply(here: Path) -> None:
        path = here / name
        if path.suffix == ".parquet":
            change(pd.read_parquet(path)).to_parquet(path, index=False)
        elif path.suffix == ".json":
            path.write_text(json.dumps(change(json.loads(path.read_text()))))
        else:
            change(pd.read_csv(path)).to_csv(path, index=False)

    return apply


def _nudge(column: str, by: float = 1e-3, row: int = 0):
    def change(frame: pd.DataFrame) -> pd.DataFrame:
        place = frame.index[frame[column].notna()][row]
        frame.loc[place, column] = frame.loc[place, column] + by
        return frame

    return change


def _flip(column: str):
    def change(frame: pd.DataFrame) -> pd.DataFrame:
        frame.loc[0, column] = not frame.loc[0, column]
        return frame

    return change


def _shift_replicates(frame: pd.DataFrame) -> pd.DataFrame:
    """Audit rows of one cell past the audit block."""
    mine = (frame["estimate_cell"] == frame["estimate_cell"][0]) & (frame["replicate"] > 5)
    return frame.assign(replicate=frame["replicate"] + 1_000 * mine)


@pytest.mark.parametrize(
    ("damage", "names"),
    [
        (_damage(record.PROPERTIES, _flip("passed")), "do not read as the rule"),
        (_damage(record.PROPERTIES, _nudge("coverage_bound")), "coverage_bound"),
        (_damage(record.PROPERTIES, _nudge("se_ratio")), "se_ratio"),
        (_damage(record.PROPERTIES, _nudge("decision_look", 60)), "decision_look"),
        (_damage(record.PROPERTIES, lambda f: f.iloc[1:]), "1 missing"),
        (_damage(record.PROPERTIES, lambda f: pd.concat([f, f.iloc[:1]])), "1 repeated"),
        (_damage(record.UNREADABLE, lambda f: f.iloc[1:]), record.UNREADABLE),
        (_damage(record.FLOORS, _nudge("floor", 1)), record.FLOORS),
        (_damage(record.LOOKS, _nudge("C2_point")), "C2_point"),
        (_damage(record.LOST, lambda f: f.iloc[1:]), "kept and lost"),
        (_damage(record.MOMENTS, _nudge("be1", 1.0)), "G2-_point"),
        (_damage(record.MOMENTS, _nudge("half__normal_reference")), "block 0"),
        (_damage(record.AUDIT, _nudge("std_error")), "block 0"),
        (_damage(record.AUDIT, lambda f: f.loc[f["estimate_cell"] != f["estimate_cell"][0]]), "1 cells"),
        (_damage(record.TIMING, _nudge("replicates", 60)), "ran"),
        (_damage(record.RUN, lambda s: s | {"streams": ["pilot"]}), "streams"),
        (_damage(record.RUN, lambda s: s | {"commit": "a+changes"}), "clean commit"),
        (_damage(record.RUN, lambda s: s | {"versions": {}}), "no versions"),
        (_damage(record.RUN, lambda s: s | {"g_bounds": {}}), "g_bounds"),
        (_damage(record.AUDIT, _shift_replicates), "other draws"),
        (lambda here: (here / record.LOOKS).unlink(), "missing"),
    ],
)  # fmt: skip
@pytest.mark.parametrize("run", ["s-l2"], indirect=True)
def test_a_damaged_record_is_caught(run, tmp_path: Path, damage, names: str) -> None:
    """Each damage falls in the first rows of its file, which are those of the two replayed keys."""
    here = tmp_path / "record"
    shutil.copytree(run.here, here)
    damage(here)
    keys = [(run.settings["spec"].designs[0], "equal40", clusters) for clusters in (4, 10)]
    assert names in " ".join(record.record_differences(here, replayed=keys, **run.settings))


# ------------------------------------------------------------------------------ the combine


@pytest.fixture
def few(run, tmp_path: Path):
    """A copy of three finished keys, which the refusal tests damage."""
    keys = designs.keys(run.settings["spec"])[:3]
    for key in keys:
        label = designs.key_label(key)
        shutil.copytree(run.run / label, tmp_path / label)
    labels = [designs.key_label(key) for key in keys]
    return SimpleNamespace(root=tmp_path, labels=labels, settings=run.settings | {"keys": keys})


def _restamp(path: Path, **change: object) -> None:
    state = json.loads((path / looks.STATE).read_text())
    state["stamp"] |= change
    (path / looks.STATE).write_text(json.dumps(state))


@pytest.mark.parametrize("run", ["s-l2"], indirect=True)
def test_a_few_keys_combine(few) -> None:
    frames, stamp = record.combine(few.root, **few.settings)
    assert set(frames) == set(record.FILES) - {record.FLOORS, record.AUDIT, record.RUN}
    assert stamp["commit"] == "a" * 40 and "key" not in stamp and "gates" not in stamp


@pytest.mark.parametrize(
    ("change", "names"),
    [
        ({"commit": "b" * 40}, "different commit"),
        ({"versions": {"numpy": "0"}}, "different versions"),
        ({"g_bounds": {"known": "x"}}, "different g_bounds"),
        ({"extra": 1}, "different extra"),
        ({"study": "other"}, "study differ"),
        ({"stream": "pilot"}, "stream differ"),
        ({"looks": [60]}, "looks differ"),
        ({"gates": "0"}, "gates differ"),
        ({"key": ["k", "equal40", 4]}, "key differ"),
        ({"commit": "a" * 40 + "+changes"}, "differs from its commit"),
    ],
)
@pytest.mark.parametrize("run", ["s-l2"], indirect=True)
def test_keys_whose_stamps_differ_are_refused(few, change: dict, names: str) -> None:
    _restamp(few.root / few.labels[1], **change)
    with pytest.raises(ValueError, match=names):
        record.combine(few.root, **few.settings)


@pytest.mark.parametrize("run", ["s-l2"], indirect=True)
def test_every_key_run_with_changes_is_refused(few) -> None:
    for label in few.labels:
        _restamp(few.root / label, commit="a" * 40 + "+changes")
    with pytest.raises(ValueError, match="differs from its commit"):
        record.combine(few.root, **few.settings)


@pytest.mark.parametrize("run", ["s-l2"], indirect=True)
def test_a_run_under_another_gates_table_is_refused(few) -> None:
    table = few.settings["table"].copy()
    cell = (table["clusters"] == 4) & (table["sizes"] == "equal40")
    table.loc[table.index[cell][0], "heavy"] = True
    with pytest.raises(ValueError, match="gates differ"):
        record.combine(few.root, **few.settings | {"table": table})


@pytest.mark.parametrize("run", ["s-l2"], indirect=True)
def test_an_unfinished_or_unknown_key_is_refused(few) -> None:
    with pytest.raises(RuntimeError, match="unknown"):
        record.combine(few.root, **few.settings | {"keys": few.settings["keys"][:2]})
    (few.root / few.labels[0] / "done").unlink()
    with pytest.raises(RuntimeError, match="unfinished"):
        record.combine(few.root, **few.settings)


@pytest.mark.parametrize("run", ["s-l2"], indirect=True)
def test_decisions_that_are_not_the_moments_are_refused(few) -> None:
    path = few.root / few.labels[0] / looks.LOOKS_FILE
    frame = pd.read_csv(path)
    frame["G1_point"] += 1e-6
    frame.to_csv(path, index=False)
    with pytest.raises(ValueError, match="G1_point"):
        record.combine(few.root, **few.settings)


# -------------------------------------------------------------------------------- the rerun


def _rerun(settings: dict, chosen, first: Path, root: Path) -> SimpleNamespace:
    """Another commit's run of the configurations of the ``chosen`` cells (a mask of the study's),
    whose last estimate covers nothing there and which loses two fits, and the record at ``first``
    with it."""
    spec, table = settings["spec"], settings["table"]
    cells = looks.study_cells(spec, table)
    held = frozenset(cells.loc[chosen(cells), "estimate_cell"])
    gates = looks.resolution_gates(looks.gates_of(table, spec), held)
    scripted = _script

    def script(own: str, sizes: str, clusters: int, estimand: str, position: int) -> dict:
        scale = {"scale": 0.3} if position == 2 else {}
        return scripted(own, sizes, clusters, estimand, position) | scale | {"whole": 100}

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(looks, "_commit", lambda: "b" * 40)
        patch.setitem(globals(), "_script", script)
        for key in looks.property_keys(spec, table):
            label = designs.key_label(key)
            looks.run_key(
                key, spec=spec, output=root / "more" / label, scratch=root / "scratch" / label,
                gates=gates, looks=SMALL_LOOKS,
            )  # fmt: skip
    record.add_rerun(first, root / "more", root / "record", held=held, **settings)
    return SimpleNamespace(more=root / "more", here=root / "record", held=held)


@pytest.fixture(scope="module")
def rerun(run, tmp_path_factory: pytest.TempPathFactory):
    """A rerun of one cross-fitted configuration at 5 and 6 clusters of 40."""
    fit = _fits(run)[1]

    def chosen(cells: pd.DataFrame) -> pd.Series:
        counts = cells["clusters"].isin([5, 6]) & (cells["sizes"] == "equal40")
        return (cells["fit"] == fit) & counts

    out = _rerun(run.settings, chosen, run.here, tmp_path_factory.mktemp(f"rerun-{run.study}"))
    out.fit = fit
    return out


def test_a_rerun_replaces_its_configurations_and_no_other(run, rerun) -> None:
    assert record.record_differences(rerun.here, **run.settings) == []
    for name, column in (
        (record.PROPERTIES, "cell"),
        (record.LOOKS, "cell"),
        (record.MOMENTS, "cell"),
        (record.AUDIT, "estimate_cell"),
    ):
        read = pd.read_csv if name.endswith(".csv") else pd.read_parquet
        before, after = read(run.here / name), read(rerun.here / name)
        stems = [
            frame[column].str.rsplit("__", n=1).str[0]
            if name == record.PROPERTIES
            else frame[column]
            for frame in (before, after)
        ]
        kept = [
            frame.loc[~stem.isin(rerun.held)].reset_index(drop=True)
            for frame, stem in zip((before, after), stems, strict=True)
        ]
        pd.testing.assert_frame_equal(*kept)
        assert set(stems[1]) == set(stems[0])
    stamp = json.loads((rerun.here / record.RUN).read_text())
    design = run.settings["spec"].designs[0]
    (named,) = stamp["reruns"]
    assert stamp["commit"] == "a" * 40 and named["commit"] == "b" * 40
    assert named["configurations"] == [
        f"{rerun.fit}-{design}__equal40__j{clusters}" for clusters in (5, 6)
    ]


@pytest.mark.parametrize("run", ["s-l2"], indirect=True)
@pytest.mark.parametrize("damage", ["stale", "dropped"])
def test_a_reruns_missing_losses_are_caught(run, rerun, tmp_path: Path, damage: str) -> None:
    """With no key replayed: the first run's losses in place of the rerun's, or none of them."""
    here = tmp_path / "record"
    shutil.copytree(rerun.here, here)
    lost = pd.read_parquet(here / record.LOST)
    mine = (lost["fit"] == rerun.fit) & (lost["sizes"] == "equal40") & lost["clusters"].isin([5, 6])
    assert mine.sum() == 4
    if damage == "stale":
        shutil.copy(run.here / record.LOST, here / record.LOST)
    else:
        lost.loc[~mine].to_parquet(here / record.LOST, index=False)
    differences = " ".join(record.record_differences(here, replayed=[], **run.settings))
    assert "hold other draws than their configuration ran" in differences


@pytest.mark.parametrize("run", ["s-l2"], indirect=True)
def test_a_second_rerun_joins_the_first(run, rerun, tmp_path: Path) -> None:
    """The third estimate reads red at 7 clusters in the second rerun alone."""

    def chosen(cells: pd.DataFrame) -> pd.Series:
        counts = (cells["clusters"] == 7) & (cells["sizes"] == "equal40")
        return (cells["fit"] == rerun.fit) & counts

    own = _rerun(run.settings, chosen, rerun.here, tmp_path)
    assert record.record_differences(own.here, **run.settings) == []
    kind = run.settings["spec"].estimands(run.settings["spec"].designs[0])[2].kind
    floors = pd.read_csv(own.here / record.FLOORS).set_index(["family", "kind"])["floor"]
    assert floors["ltmle_cross_fitted", kind] > 7
    stamp = json.loads((own.here / record.RUN).read_text())
    assert [len(named["configurations"]) for named in stamp["reruns"]] == [2, 1]
    stamp["reruns"][1]["configurations"] = stamp["reruns"][0]["configurations"][:1]
    (own.here / record.RUN).write_text(json.dumps(stamp))
    differences = record.record_differences(own.here, replayed=[], **run.settings)
    assert "two reruns name one configuration" in " ".join(differences)


def test_a_reruns_reds_raise_the_floor(run, rerun) -> None:
    """The third estimate reads red at 6 clusters in the rerun alone."""
    spec = run.settings["spec"]
    third = spec.estimands(spec.designs[0])[2]
    kind = "msm_identity" if run.study == "s-l3" else third.kind
    floors = [
        pd.read_csv(here / record.FLOORS).set_index(["family", "kind"])["floor"]
        for here in (run.here, rerun.here)
    ]
    changed = floors[1].loc[floors[0] != floors[1]]
    assert floors[0]["ltmle_cross_fitted", kind] == 5
    assert changed.to_dict() == {("ltmle_cross_fitted", kind): 7}


@pytest.mark.parametrize("run", ["s-l2"], indirect=True)
def test_a_rerun_that_does_not_fit_the_record_is_refused(run, rerun, tmp_path: Path) -> None:
    def refused(change, match: str, *, first: Path = run.here, table=None, held=rerun.held) -> None:
        more = tmp_path / match.replace(" ", "-")
        shutil.copytree(rerun.more, more)
        change(more)
        settings = run.settings | ({} if table is None else {"table": table})
        with pytest.raises((RuntimeError, ValueError), match=match):
            record.add_rerun(first, more, tmp_path / "out", held=held, **settings)

    name = run.settings["spec"].designs[0]
    labels = [designs.key_label((name, "equal40", clusters)) for clusters in (5, 6)]
    refused(lambda _: None, "an earlier rerun ran", first=rerun.here)
    refused(lambda more: (more / labels[0] / "done").unlink(), "unfinished keys")
    refused(lambda more: shutil.copytree(more / labels[0], more / "other"), r"unknown \['other")
    refused(lambda more: _restamp(more / labels[0], commit="c" * 40), "another stamp")
    refused(lambda more: _restamp(more / labels[0], gates="0"), "gates differ")
    refused(lambda more: _restamp(more / labels[0], commit="b+changes"), "differs from its commit")

    def bounds(more: Path) -> None:
        for directory in more.iterdir():
            _restamp(directory, g_bounds={"known": "x"})

    refused(bounds, "different g_bounds")

    def nudged(more: Path) -> None:
        path = more / labels[0] / looks.LOOKS_FILE
        frame = pd.read_csv(path)
        frame["G1_point"] += 1e-6
        frame.to_csv(path, index=False)

    refused(nudged, "G1_point")
    deferred = run.settings["table"].copy()
    one = (deferred["fit"] == rerun.fit) & (deferred["clusters"] == 5)
    deferred.loc[one & deferred["gated"], "deferred"] = True
    refused(lambda _: None, "no deferred cell", table=deferred)
    refused(lambda _: None, "whole configurations", held=frozenset(sorted(rerun.held)[1:]))


@pytest.mark.parametrize(
    ("change", "names"),
    [
        ({"commit": "b+changes"}, "no clean commit"),
        ({"versions": {}}, "no versions"),
        ({"configurations": []}, "names no configurations"),
        ({"configurations": ["other__equal40__j5"]}, "does not hold"),
    ],
)
@pytest.mark.parametrize("run", ["s-l2"], indirect=True)
def test_a_damaged_rerun_stamp_is_caught(run, rerun, tmp_path: Path, change, names) -> None:
    here = tmp_path / "record"
    shutil.copytree(rerun.here, here)
    stamp = json.loads((here / record.RUN).read_text())
    stamp["reruns"][0] |= change
    (here / record.RUN).write_text(json.dumps(stamp))
    assert names in " ".join(record.record_differences(here, replayed=[], **run.settings))


def test_a_rerun_of_a_step_key_replaces_the_cells_it_does_not_gate(
    deferral, tmp_path: Path
) -> None:
    """A step key gates the rule alone, and its fits write the moments and audit rows of the other
    estimates too."""

    def chosen(cells: pd.DataFrame) -> pd.Series:
        return (cells["sizes"] == STEP) & (cells["clusters"] == 10)

    own = _rerun(deferral.settings, chosen, deferral.here, tmp_path)
    assert {name.split("-", 2)[2].split("__")[0] for name in own.held} == {RULE}
    key = (deferral.settings["spec"].designs[0], STEP, 10)
    assert record.record_differences(own.here, replayed=[key], **deferral.settings) == []
    for name, column, by in (
        (record.MOMENTS, "cell", "block"),
        (record.AUDIT, "estimate_cell", "replicate"),
    ):
        rows = pd.read_parquet(own.here / name)
        assert not rows.duplicated([column, by]).any()
        mine = rows[column].str.endswith(f"__{STEP}__j10")
        assert rows.loc[mine, column].nunique() > len(own.held)


# --------------------------------------------------------------------------------- the rule


@pytest.mark.parametrize(
    ("spec", "study", "properties"),
    [
        (designs.S_L2, designs, designs_properties),
        (msm.S_L3, msm, msm_properties),
    ],
    ids=["s-l2", "s-l3"],
)
def test_each_study_registers_the_rule_its_cells_and_its_modules(
    spec: designs.Spec, study, properties
) -> None:
    from tests.unit.test_study_provenance import study_specific_imports

    built = study.STUDY
    assert pf.undeclared_verdict_writers(properties) == []
    assert pf.rule_for(record.FAMILY, properties) is record.SEQUENTIAL_RULE
    assert built.property_cells == {record.FAMILY: record.published_cells(spec)}
    grouped = [cell for group in properties.PROPERTY_GROUPS[record.FAMILY] for cell in group]
    assert tuple(grouped) == built.property_cells[record.FAMILY]
    paths = [
        f"{name.replace('.', '/')}.py" for name in (built.runner_module, built.properties_module)
    ]
    listed = {path for path in built.modules if not path.startswith("tests/studies/evidence/")}
    assert listed == study_specific_imports(paths)
    assert {
        f"tests/studies/few_cluster_{name}.py"
        for name in ("longitudinal_looks", "sequential", "longitudinal_pilot")
    } <= listed


def test_the_declared_cells_leave_out_what_the_gates_removed(monkeypatch, tmp_path) -> None:
    table = _table("s-l2")
    path = tmp_path / pilot.GATES
    table.to_csv(path, index=False)
    monkeypatch.setattr(record, "gates_path", lambda spec: path)
    cells = record.published_cells(SPECS["s-l2"])
    gone = [cell for cell in cells if "adverse" in cell]
    assert len(cells) == 2 * int(table["gated"].sum())
    assert gone and all(cell.startswith("ltmle_cross_fitted") for cell in gone)


def test_the_rule_reads_every_verdict_of_the_record(run) -> None:
    properties = designs_properties if run.study == "s-l2" else msm_properties
    ctx = SimpleNamespace(groups={}, summary=run.summary)
    assert pf.differential(run.summary, ctx, module=properties).empty


#: Per clause, columns of a passing row that fail it alone.
BREAKS = {
    "coverage floor": ("positive", {"coverage_bound": 0.8999}),
    "bias above its lower margin": ("positive", {"bias_lower_bound": -0.2501}),
    "bias below its upper margin": ("positive", {"bias_upper_bound": 0.2501}),
    "paired iid/cluster se ratio under its ceiling, delta method": (
        "control",
        {"paired_ratio_bound": 0.80},  # strict
    ),
    "positive se ratio at most its ceiling, delta method": ("control", {"se_ratio_bound": 1.2001}),
    "lost share within its bound": ("positive", {"decision_lost": 10}),
    "no early pass on heavy-tailed standard errors": (
        "control",
        {"heavy": True, "final_look": False},
    ),
    "every kept estimate finite": ("control", {"nonfinite": 1}),
}


def test_every_clause_decides_a_verdict() -> None:
    assert set(BREAKS) == {clause.name for clause in record.SEQUENTIAL_RULE.clauses}
    good = {
        "property": record.FAMILY, "final_look": True, "allowance": 9, "decision_lost": 9,
        "lost_share_bound": 0.049, "heavy": False, "nonfinite": 0, "coverage_bound": 0.90,
        "bias_lower_bound": -0.25, "bias_upper_bound": 0.25, "paired_ratio_bound": 0.7999,
        "se_ratio_bound": 1.20, "passed": True, "property_passed": True,
    }  # fmt: skip
    clean = pd.DataFrame([good | {"cell": role, "role": role} for role in ("positive", "control")])
    assert record.verdict_differences(clean) == []
    for name, (role, broken) in BREAKS.items():
        row = pd.DataFrame([good | {"cell": "c", "role": role} | broken])
        assert len(record.verdict_differences(row)) == 1, name
        ctx = SimpleNamespace(groups={}, summary=row)
        _, decisive = pf.clause_binding(row, ctx, rules=(record.SEQUENTIAL_RULE,))
        assert decisive == {(record.FAMILY, name)}
        for column in broken:  # an unread bound fails its clause too
            if column.endswith("_bound"):
                blank = row.assign(**{column: math.nan})
                assert len(record.verdict_differences(blank)) == 1
    # An interim look reads the exact bound of the lost share, not the allowance.
    interim = good | {"cell": "c", "role": "positive", "final_look": False}
    assert record.verdict_differences(pd.DataFrame([interim | {"decision_lost": 10}])) == []
    assert record.verdict_differences(pd.DataFrame([interim | {"lost_share_bound": 0.051}]))


def test_a_row_decision_is_the_cells(run) -> None:
    """Both rows pass their gated components exactly when their cell passed its look."""
    stored = pd.read_parquet(run.here / record.LOOKS).sort_values("look").groupby("cell").tail(1)
    cell = stored.set_index("cell")["decision"]
    rows = run.summary.assign(stem=run.summary["cell"].str.rsplit("__", n=1).str[0])
    both = rows.groupby("stem")["gated_decision"].agg(lambda own: (own == seq.PASS).all())
    assert (both == (cell == seq.PASS).reindex(both.index)).all()
    assert both.any() and not both.all()


def test_the_shipped_floors_are_the_packages() -> None:
    """The entries the transfer keys are read against, as shipped before either study registered;
    a registration can only raise them (plan 5.4)."""
    for family, count in record.CONTRAST_FLOORS_BEFORE.items():
        assert status.CLUSTER_INTERVAL_FLOORS[family] >= count
    shipped = {
        (family, dataclasses.astuple(design), kind): count
        for (family, design, kind), count in status.LONGITUDINAL_ESTIMAND_FLOORS.items()
    }
    for (family, name, kind), count in record.SHIPPED_BEFORE.items():
        design = law.DESIGNS_BY_NAME[name]
        measured = (design.nodes, design.levels, design.censoring, design.outcome)
        assert shipped[(family, measured, kind)] >= count
    # The floors read the control's clauses at the rule's own ceilings.
    assert floor.CLAUSE_TWO_CEILING == seq.SE_CEILING
    assert floor.FEW_CLUSTER_IID_CONTROL_CEILING == seq.IID_CEILING


@pytest.mark.parametrize("lost", [0, 3])
def test_the_imputed_bounds_are_the_worst_candidates(lost: int) -> None:
    """Each bound is reached by one constructed candidate and beaten by none."""
    rng = np.random.default_rng(3)
    n = 400
    frame = pd.DataFrame(
        {"cell": "c", "replicate": range(n), "truth": 0.0, "estimate": rng.normal(size=n)}
    )
    for arm, scale in ((fm.POSITIVE_ARM, 1.0), (fm.CONTROL_ARM, 0.6)):
        frame[f"std_error__{arm}"] = scale * rng.uniform(0.8, 1.2, n)
        frame[f"withheld__{arm}"] = 0
        frame[f"covered__{arm}"] = 1.0
        frame[f"rejected__{arm}"] = 0.0
        frame[f"half_width__{arm}"] = 1.0
    row = fm.combine(
        [fm.moments(frame, arms=(fm.POSITIVE_ARM, fm.CONTROL_ARM), audit=0)], blocks=False
    ).iloc[0]
    bounds = seq.imputed_bounds(row, n + lost, lost, 2.0, seq.COMPONENTS)
    whole = seq.component_bounds(row, n + lost, 2.0, seq.COMPONENTS)
    if not lost:
        for name, value in bounds.items():
            assert value == pytest.approx(whole[name].toward_pass)
        return
    e = frame["estimate"].to_numpy()
    sd = e.std(ddof=1)
    fills = [np.append(e, [e.min()] * j + [e.max()] * (lost - j)) for j in range(lost + 1)]
    halves = [2.0 * f.std(ddof=1) / math.sqrt(len(f)) for f in fills]
    pairs = list(zip(fills, halves, strict=True))
    assert bounds["G2-"] == pytest.approx(min((f.mean() - h) / sd for f, h in pairs))
    assert bounds["G2+"] == pytest.approx(max((f.mean() + h) / sd for f, h in pairs))
    # The ratios: every lost draw at an error extreme or the mean, with extreme standard errors.
    sc, si = (frame[f"std_error__{arm}"].to_numpy() for arm in (fm.POSITIVE_ARM, fm.CONTROL_ARM))
    ends: dict[str, list[float]] = {"C1": [], "C2": []}
    for error in (e.min(), e.max(), e.mean()):
        for cluster in (sc.min(), sc.max()):
            more = pd.concat([frame, frame.iloc[:lost].assign(replicate=range(n, n + lost))])
            new = more["replicate"].to_numpy() >= n
            more.loc[new, "estimate"] = error
            more.loc[new, f"std_error__{fm.POSITIVE_ARM}"] = cluster
            more.loc[new, f"std_error__{fm.CONTROL_ARM}"] = si.max()
            full = fm.combine(
                [fm.moments(more, arms=(fm.POSITIVE_ARM, fm.CONTROL_ARM), audit=0)], blocks=False
            ).iloc[0]
            for name in ends:
                ends[name].append(seq.ratio_bound(full, 2.0, paired=name == "C1").toward_pass)
    assert bounds["C1"] == pytest.approx(max(ends["C1"]))
    assert bounds["C2"] == pytest.approx(max(ends["C2"]))


# ------------------------------------------------------------------------- figures and refusals


def test_every_figure_recomputes_from_the_rows(run) -> None:
    """On a cell with lost and withheld draws, whose readings part the requested, kept and shown
    draws from one another."""
    inside, _ = _fits(run)
    positive, control = _rows(run, inside, "equal40", 39, 0)
    spec = run.settings["spec"]
    key = (spec.designs[0], "equal40", 39)
    n = int(positive["requested_draws"])
    rows = _constructed_rows(key, replicates=n, fits=(inside,), spec=spec)
    mine = rows.loc[rows["cell"] == positive.name]
    other = rows.loc[rows["cell"] == control.name]
    shown = mine["withheld"] == 0
    kept, seen, hits = len(mine), int(shown.sum()), int(mine["covered"].sum())
    assert n > kept > seen
    error = mine["estimate"] - mine["truth"]
    coverage = hits / n
    sd = error.std()
    interval = clopper_pearson(hits, seen, confidence_level=0.99)
    expected = {
        "replicates": kept,
        "failed_replicates": n - kept,
        "withheld_draws": kept - seen,
        "all_draw_coverage": coverage,
        "all_draw_coverage_se": math.sqrt(coverage * (1 - coverage) / n),
        "shown_ci_lower": interval.low,
        "shown_ci_upper": interval.high,
        "bias": error.mean(),
        "bias_se": sd / math.sqrt(kept),
        "empirical_se": sd,
        "se_ratio": mine["std_error"][shown].mean() / error[shown].std(),
    }
    for name, value in expected.items():
        assert positive[name] == pytest.approx(value, rel=1e-4), name
    row = fm.combine([fm.from_rows(rows, arms=looks.ARM_NAMES)], blocks=False)
    row = row.set_index("cell").loc[positive.name.rsplit("__", 1)[0]]
    for table, prefix, reading in (
        (positive, "se_ratio", fm.se_ratio(row, 0.99)),
        (control, "paired_se_ratio", fm.paired_ratio(row, 0.99)),
    ):
        assert table[f"{prefix}_ci_lower"] == pytest.approx(reading.low, rel=1e-4)
        assert table[f"{prefix}_ci_upper"] == pytest.approx(reading.high, rel=1e-4)
    ratio = other["std_error"][shown.to_numpy()].mean() / mine["std_error"][shown].mean()
    assert control["paired_se_ratio"] == pytest.approx(ratio, rel=1e-4)
    assert control["all_draw_coverage"] == pytest.approx(other["covered"].sum() / n, rel=1e-4)


def _one_cell(change=None, *, kept: int = 120, lost: int = 0, look: int = 120):
    """A one-cell key decided at ``look`` on alternating errors, its rows changed by ``change``."""
    draws = np.arange(kept)
    frame = pd.DataFrame({"cell": "c", "replicate": draws, "truth": 0.0})
    frame["estimate"] = np.where(draws % 2, -1.0, 1.0) * (1.0 + 0.01 * np.cos(draws))
    for arm in looks.ARM_NAMES:
        frame[f"std_error__{arm}"] = 0.5 if arm == fm.CONTROL_ARM else 1.0
        frame[f"withheld__{arm}"] = 0
        frame[f"covered__{arm}"] = 1.0
        frame[f"rejected__{arm}"] = 0.0
        frame[f"half_width__{arm}"] = 2.0
    if change is not None:
        change(frame)
    moments = fm.moments(frame, arms=looks.ARM_NAMES, audit=0)
    row = fm.combine([moments], blocks=False).iloc[0].to_dict()
    decided = seq.decide(row, look=look, lost=lost, licensed=True)
    stored = {"cell": "c", "fit": "f", "look": look, "decision": decided.decision, "lost": lost}
    files = looks.KeyFiles(
        looks=pd.DataFrame([stored | {"licensed": True, "heavy": False}]),
        lost=pd.DataFrame(),
        moments=moments,
        timing=pd.DataFrame({"fit": ["f"], "replicates": [look]}),
    )
    return files, decided.decision


def test_a_cells_own_tails_and_non_finite_estimates_bar_an_early_pass() -> None:
    def tail(frame: pd.DataFrame) -> None:
        frame.loc[0, f"std_error__{fm.POSITIVE_ARM}"] = 3.0

    def gap(frame: pd.DataFrame) -> None:
        frame.loc[0, "estimate"] = np.nan

    settings = {"looks": (120, 180)}
    clean, decision = _one_cell()
    assert decision == seq.PASS and record.key_summary(clean, **settings)["passed"].all()
    for change, column in ((tail, "heavy"), (gap, "nonfinite")):
        files, decision = _one_cell(change)
        assert decision != seq.PASS
        files.looks["decision"] = seq.OPEN  # with no verdict it has no row
        assert record.key_summary(files, **settings).empty
        files.looks["decision"] = seq.FAIL  # as when another component fails there
        rows = record.key_summary(files, **settings)
        assert not rows["passed"].any()
        assert rows[column].astype(bool).all()
        assert record.verdict_differences(rows) == []


def test_rows_that_do_not_give_their_cells_decision_are_refused() -> None:
    files, _ = _one_cell()
    files.looks["decision"] = seq.FAIL
    with pytest.raises(ValueError, match="its rows read True"):
        record.key_summary(files, looks=(120, 180))


@pytest.mark.parametrize("look", [3_000, 8_000])
def test_a_cell_that_keeps_one_draw_is_red_and_not_an_error(look: int) -> None:
    """Its imputed spread is rounding noise, whose ratio interval can end past every float."""
    overflowed = 0
    for seed in range(60):
        value, se = np.random.default_rng(seed).uniform(0.01, 1.0, 2)

        def one(frame: pd.DataFrame, value: float = value, se: float = se) -> None:
            frame["estimate"] = value
            for arm in looks.ARM_NAMES:
                frame[f"std_error__{arm}"] = se / (2.0 if arm == fm.CONTROL_ARM else 1.0)

        files, _ = _one_cell(one, kept=1, lost=look - 1, look=look)
        rows = record.key_summary(files, looks=(look,))
        assert not rows["passed"].any() and len(record.unreadable_rows(rows)) == 2
        row = fm.combine([files.moments], blocks=False).iloc[0].to_dict()
        filled = seq._with_points(row, look - 1, value, se, se / 2.0)
        overflowed += math.isinf(seq.ratio_bound(filled, seq.Z_FINAL, paired=False).toward_pass)
    assert overflowed  # the case occurs among these draws


@pytest.mark.parametrize("kept", [170, None])
@pytest.mark.parametrize("run", ["s-l2"], indirect=True)
def test_a_key_that_loses_its_audit_draws_still_combines(
    run, tmp_path: Path, monkeypatch, kept: int | None
) -> None:
    """Every fit of the first slice is lost, so the driver writes no audit rows."""
    spec, table = run.settings["spec"], run.settings["table"]
    keys = designs.keys(spec)[:2]

    def rows(key, *, first=0, replicates, fits, **settings: object):
        out = _constructed_rows(key, first=first, replicates=replicates, fits=fits, **settings)
        if key != keys[1]:
            return out
        place = dict(zip(("design", "sizes", "clusters"), key, strict=True))
        left = out.loc[out["replicate"] == kept].reset_index(drop=True)
        # The kept draw loses nothing; every other one loses its whole fit.
        left.attrs["cpu"] = out.attrs["cpu"]
        left.attrs["lost"] = [r for r in out.attrs["lost"] if r["replicate"] == kept] + [
            {"fit": fit, **place, "replicate": r, "error": "ValueError: e", "estimand": ""}
            for fit in fits
            for r in range(first, replicates)
            if r != kept
        ]
        return left

    monkeypatch.setattr(designs, "key_rows", rows)
    monkeypatch.setattr(seq, "FIRST_FAIL_LOOK", 10**6)  # the key runs to its last look
    gates = looks.gates_of(table, spec)
    for key in keys:
        label = designs.key_label(key)
        looks.run_key(
            key, spec=spec, output=tmp_path / "run" / label, scratch=tmp_path / "s" / label,
            gates=gates, looks=SMALL_LOOKS,
        )  # fmt: skip
    assert not (tmp_path / "run" / designs.key_label(keys[1]) / record.AUDIT).exists()
    frames, _ = record.combine(tmp_path / "run", keys=keys, **run.settings)
    listed = frames[record.UNREADABLE]
    gone = frames[record.PROPERTIES]["cell"].str.contains(f"__{keys[1][1]}__j{keys[1][2]}__")
    assert set(listed["cell"]) >= set(frames[record.PROPERTIES].loc[gone, "cell"])


@pytest.mark.parametrize("run", ["s-l2"], indirect=True)
def test_a_missing_audit_file_is_refused(few) -> None:
    (few.root / few.labels[1] / record.AUDIT).unlink()
    with pytest.raises(ValueError, match="audit rows are missing"):
        record.combine(few.root, **few.settings)


@pytest.mark.parametrize("run", ["s-l2"], indirect=True)
def test_a_verdict_the_rule_does_not_give_is_refused(few, monkeypatch) -> None:
    real = record.key_summary

    def wrong(*args: object, **settings: object) -> pd.DataFrame:
        return real(*args, **settings).assign(coverage_bound=0.5, paired_ratio_bound=0.9)

    monkeypatch.setattr(record, "key_summary", wrong)
    with pytest.raises(ValueError, match="do not read as the rule"):
        record.combine(few.root, **few.settings)


def test_a_record_over_the_file_limit_is_refused(run, tmp_path: Path, monkeypatch) -> None:
    none = pd.DataFrame(columns=["cell", "draws", "red_cell", "red_clusters"])
    frames = {record.PROPERTIES: run.summary, record.NOT_DECIDED: none}
    monkeypatch.setattr(record, "combine", lambda *_, **__: (frames, {}))
    monkeypatch.setattr(record, "FILE_BYTES", 1_000)
    with pytest.raises(ValueError, match="over the limit"):
        record.write_record(tmp_path, tmp_path / "record", **run.settings)


def test_no_floor_falls_below_the_families_contrast_floor(run) -> None:
    """With every row green, each key reads its contrast floor or its shipped entry, though the
    cross-fitted ladder starts at 4; and a clause licensed at some counts only is refused."""
    spec, table = run.settings["spec"], run.settings["table"]
    green = run.summary.assign(
        passed=True, final_look=True, decision_lost=0, heavy=False, nonfinite=0,
        paired_ratio_bound=0.5, se_ratio_bound=1.0,
    )  # fmt: skip
    for (family, design, kind), route in record.routes(green, spec, table).items():
        base = record.CONTRAST_FLOORS_BEFORE[family]
        assert route.floor == record.SHIPPED_BEFORE.get((family, design, kind), base)
        assert route.route == "kept" and not route.owners
    mixed = table.copy()
    mixed.loc[mixed.index[mixed["gated"]][0], "licensed"] = False
    with pytest.raises(ValueError, match="licensed in part"):
        record.routes(green, spec, mixed)


def test_undecided_rows_are_counted_apart(run) -> None:
    """A row still open when its cell failed on the other row is red with no failure of its own."""
    table = pd.read_csv(run.here / record.FLOORS)
    assert (table["undecided"] == 0).all()
    summary = run.summary.copy()
    red = summary.index[~summary["passed"] & (summary["gated_decision"] == seq.FAIL)][0]
    summary.loc[red, "gated_decision"] = seq.OPEN
    routes = record.routes(summary, run.settings["spec"], run.settings["table"])
    again = record.floor_table(routes, summary)
    assert again["undecided"].sum() == 1 and (again["reds"] == table["reds"]).all()


def test_an_error_extreme_can_decide_the_imputed_se_ratio() -> None:
    """On heavy-tailed errors a lost draw at an extreme gives a higher bound than one at the
    mean, which otherwise decides because it narrows the spread."""
    n = 3_000
    rng = np.random.default_rng(1)
    e = rng.standard_t(4, size=n)
    sc = rng.uniform(0.8, 1.2, n) + 0.5 * np.minimum(np.abs(e), 5.0)
    frame = pd.DataFrame({"cell": "c", "replicate": range(n), "truth": 0.0, "estimate": e})
    for arm in (fm.POSITIVE_ARM, fm.CONTROL_ARM):
        frame[f"std_error__{arm}"] = sc
        frame[f"withheld__{arm}"] = 0
        frame[f"covered__{arm}"] = 1.0
        frame[f"rejected__{arm}"] = 0.0
        frame[f"half_width__{arm}"] = 1.0
    moments = fm.moments(frame, arms=(fm.POSITIVE_ARM, fm.CONTROL_ARM), audit=0)
    row = fm.combine([moments], blocks=False).iloc[0].to_dict()

    def bound(error: float) -> float:
        return max(
            seq.ratio_bound(
                seq._with_points(row, 1, error, cluster, sc.max()), 3.89, paired=False
            ).toward_pass
            for cluster in (sc.min(), sc.max())
        )

    extreme = max(bound(e.min()), bound(e.max()))
    assert extreme > 1.001 * bound(e.mean())
    assert seq.imputed_bounds(row, n + 1, 1, 3.89, ("C2",))["C2"] == pytest.approx(extreme)


@pytest.mark.parametrize("run", ["s-l2"], indirect=True)
def test_a_run_that_kept_no_draw_is_refused(few, monkeypatch) -> None:
    real = looks.key_files
    monkeypatch.setattr(looks, "replay_differences", lambda *_, **__: [])
    monkeypatch.setattr(
        looks,
        "key_files",
        lambda path: dataclasses.replace(real(path), moments=pd.DataFrame({"block": []})),
    )
    summary = pd.DataFrame({"property": ["p"], "cell": ["c"]})
    monkeypatch.setattr(record, "key_summary", lambda *_, **__: summary)
    with pytest.raises(ValueError, match="kept no draw"):
        record.combine(few.root, **few.settings)


# ------------------------------------------------------------------- deferred and step cells

STEP = "unequal40_step"
RULE = "ey_regimen[rule]"
INSIDE = "ltmle_in_sample"


def _deferral_table() -> pd.DataFrame:
    """The gates of ``_table("s-l2")`` with step cells and deferred ones. In the in-sample family:

    - the rule's step cells join, and are deferred below 8 clusters, where the estimated
      mechanism's rule reads red: their configurations feed nothing else and never run;
    - ``never`` is deferred at 20 clusters, where it is flagged heavy-tailed: its configurations stop
      at 120 draws with it open, and no red of its key stands;
    - the known mechanism's rule is deferred and flagged at 7 clusters of 40: it stays open under the
      standing red at 8;
    - every cell of the estimated mechanism is deferred at 7 clusters of 40, so that configuration
      does not run, and only its rule has a standing red.

    In the cross-fitted family every cell of the known mechanism is deferred at 30 clusters of 40.
    The only red rows of ``always`` at a larger count fail an unlicensed clause 1, which is no
    red."""
    spec, table = SPECS["s-l2"], _table("s-l2")
    names = ["fit", "design", "sizes", "clusters", "estimand"]
    step = looks.declared(spec, looks.step_keys(spec, [(spec.designs[0], STEP)]))
    joined = (step["family"] == INSIDE) & (step["estimand"] == RULE)
    step = step[names].assign(
        gated=joined, licensed=joined, heavy=False, deferred=joined & (step["clusters"] < 8)
    )
    out = pd.concat([table, step], ignore_index=True)
    at = {name: out[name] for name in names}
    inside = at["fit"].str.startswith(INSIDE) & out["gated"]
    never = inside & (at["clusters"] == 20) & (at["estimand"] == "ey_regimen[never]")
    seven = (at["clusters"] == 7) & (at["sizes"] == "equal40") & out["gated"]
    known = seven & (at["fit"] == f"{INSIDE}_known") & (at["estimand"] == RULE)
    out.loc[known, "heavy"] = True
    out.loc[never | known | (seven & (at["fit"] == f"{INSIDE}_estimated")), "deferred"] = True
    crossed = (at["fit"] == "ltmle_cross_fitted_known") & (at["sizes"] == "equal40")
    out.loc[crossed & (at["clusters"] == 30), "deferred"] = True
    return out


def _timing(spec: designs.Spec, table: pd.DataFrame) -> pd.DataFrame:
    cells = looks.study_cells(spec, table)[["fit", "design", "sizes", "clusters"]]
    return cells.drop_duplicates().assign(replicates=400, cpu_seconds=1.0, share=0.5)


@pytest.fixture(scope="module")
def deferral(tmp_path_factory: pytest.TempPathFactory):
    """A finished run with deferred and step cells, its resolution and their record."""
    spec, table = SPECS["s-l2"], _deferral_table()
    root = tmp_path_factory.mktemp("deferral")
    common = {"shard": 0, "shards": 1, "timing": _timing(spec, table), "table": table}
    with pytest.MonkeyPatch.context() as patch:
        real = looks.run_key
        patch.setattr(looks, "run_key", lambda *a, **k: real(*a, **k | {"looks": SMALL_LOOKS}))
        looks.run_shard(spec, output=root / "run", scratch=root / "scratch", **common)
    resolved = looks.run_resolution(
        spec, run=root / "run", output=root / "more", scratch=root / "scratch-more",
        looks=SMALL_LOOKS, **common,
    )  # fmt: skip
    settings = {"spec": spec, "table": table, "looks": SMALL_LOOKS}
    record.write_record(root / "run", root / "record", resolution=root / "more", **settings)
    return SimpleNamespace(
        run=root / "run", more=root / "more", here=root / "record", resolved=resolved,
        common=common, settings=settings,
    )  # fmt: skip


def _stem(mechanism: str, clusters: int, estimand: str, sizes: str = "equal40") -> str:
    fit = f"{INSIDE}_{mechanism}"
    return looks.stem_of(fit, SPECS["s-l2"].designs[0], estimand, sizes, clusters)


@pytest.mark.parametrize("run", ["s-l2"], indirect=True)
def test_a_resolved_run_equals_an_undeferred_one_cell_by_cell(run, deferral) -> None:
    """``run`` is the same study with no deferral. Every look both runs read of a cell is the same,
    every cell the deferred run decides was decided there at the same look, and the floors agree."""
    whole = pd.read_parquet(run.here / record.LOOKS).set_index(["cell", "look"]).sort_index()
    mine = pd.read_parquet(deferral.here / record.LOOKS)
    scaled = ~mine["cell"].str.contains(STEP)
    own = mine.loc[scaled].set_index(["cell", "look"]).sort_index()
    known = _stem("known", 7, RULE)
    assert set(own.index.get_level_values(0)) == set(whole.index.get_level_values(0))
    cells = own.index.get_level_values(0) != known  # its flag differs by construction
    # The same draws, so the same statistics to the last digit.
    pd.testing.assert_frame_equal(own.loc[cells], whole.loc[own.index[cells]][own.columns])
    ended = own.loc[cells & (own["decision"] != seq.OPEN)]
    final = whole.loc[whole["decision"] != seq.OPEN]
    assert set(final.index) - set(ended.index) == {
        index for index in final.index if index[0] == known
    }
    floors = [pd.read_csv(at / record.FLOORS).set_index(["family", "kind"]) for at in
              (run.here, deferral.here)]  # fmt: skip
    assert (floors[0]["floor"] == floors[1]["floor"]).all()
    assert floors[1]["not_decided"].to_dict() == {
        key: 5 if key == (INSIDE, "rule_mean") else 0 for key in floors[1].index
    }


def test_the_cells_not_decided_name_the_red_that_stands(deferral) -> None:
    listed = pd.read_csv(deferral.here / record.NOT_DECIDED).set_index("cell")
    steps = {_stem(m, c, RULE, STEP): 0 for m in designs.MECHANISMS for c in (6, 7)}
    # One stopped with its configuration, the others' configurations never ran.
    assert listed["draws"].to_dict() == {_stem("known", 7, RULE): 120} | steps
    assert set(listed["red_clusters"]) == {8}
    reds = {_stem("estimated", 8, RULE, sizes) for sizes in ("equal40", "unequal40", STEP)}
    assert set(listed["red_cell"]) == {min(reds)}
    published = pd.read_csv(deferral.here / record.PROPERTIES)["cell"].str.rsplit("__", n=1).str[0]
    assert not set(published) & set(listed.index)


def test_the_resolution_runs_the_cells_with_no_standing_red_and_no_other(deferral) -> None:
    name = SPECS["s-l2"].designs[0]
    assert deferral.resolved == [f"{name}__{s}" for s in
                                 ("equal40__j7", "equal40__j20", "equal40__j30", "unequal40__j20")]  # fmt: skip
    stamp = json.loads((deferral.here / record.RUN).read_text())
    never = {_stem(m, 20, "ey_regimen[never]", s) for m in designs.MECHANISMS
             for s in ("equal40", "unequal40")}  # fmt: skip
    others = [e for e in KEPT if e not in (RULE, "ey_regimen[adverse]")]
    idle = {_stem("estimated", 7, e) for e in others} | {
        looks.stem_of("ltmle_cross_fitted_known", name, e, "equal40", 30) for e in KEPT
    }
    assert set(stamp["resolved"]) == never | idle
    assert stamp["streams"] == ["property", "property-step"]
    ran = pd.read_csv(deferral.more / deferral.resolved[0] / "key.csv")
    assert set(ran["fit"]) == {f"{INSIDE}_estimated"}
    timing = pd.read_csv(deferral.here / record.TIMING).set_index(["fit", "sizes", "clusters"])
    assert timing.loc[(f"{INSIDE}_known", "equal40", 20), "replicates"] == 180


def test_a_record_with_deferred_and_step_cells_is_its_moments(deferral) -> None:
    keys = looks.property_keys(SPECS["s-l2"], deferral.settings["table"])
    assert len(keys) == len(designs.keys(SPECS["s-l2"])) + len(designs.LADDERS[INSIDE])
    chosen = [k for k in keys if k[2] in (7, 20)]
    assert record.record_differences(deferral.here, replayed=chosen, **deferral.settings) == []


def _red_at_6(frame: pd.DataFrame) -> pd.Series:
    """The deciding look of a red that is not deferred, on a key the test does not replay."""
    return (frame["cell"] == _stem("estimated", 6, RULE)) & (frame["decision"] == seq.FAIL)


def _reopen(frame: pd.DataFrame) -> pd.DataFrame:
    return frame.assign(decision=frame["decision"].where(~_red_at_6(frame), seq.OPEN))


def _pass(frame: pd.DataFrame) -> pd.DataFrame:
    return frame.assign(decision=frame["decision"].where(~_red_at_6(frame), seq.PASS))


def _drop_never(frame: pd.DataFrame) -> pd.DataFrame:
    """The looks without the resolution's part of ``never`` at 20 clusters."""
    late = frame["cell"].str.contains("never]__equal40__j20") & (frame["look"] == 180)
    late &= frame["fit"].str.startswith(INSIDE)
    return frame.loc[~late]


@pytest.mark.parametrize(
    ("damage", "names"),
    [
        (_damage(record.NOT_DECIDED, lambda f: f.iloc[1:]), record.NOT_DECIDED),
        (_damage(record.NOT_DECIDED, _nudge("draws", 60)), "draws"),
        (_damage(record.NOT_DECIDED, _nudge("red_clusters", 1)), "red_clusters"),
        (_damage(record.PROPERTIES, lambda f: f.loc[~f["cell"].str.contains(STEP)]), "missing"),
        (
            _damage(record.PROPERTIES, lambda f: f.assign(passed=f["passed"].where(f.index > 0))),
            "no verdict",
        ),
(_damage(record.RUN, lambda s: s | {"resolved": s["resolved"][1:]}), "resolved cells"),
        (_damage(record.RUN, lambda s: s | {"resolved": []}), "resolved cells"),
        (_damage(record.LOOKS, _drop_never), "resolved cells have no verdict"),
        (_damage(record.LOOKS, _reopen), "are not deferred"),
        (_damage(record.LOOKS, _pass), "not their looks'"),
        (_damage(record.TIMING, lambda f: f.loc[f["clusters"] != 30]), "other draws"),
    ],
)  # fmt: skip
def test_a_damaged_deferral_is_caught(deferral, tmp_path: Path, damage, names: str) -> None:
    here = tmp_path / "record"
    shutil.copytree(deferral.here, here)
    damage(here)
    key = (SPECS["s-l2"].designs[0], "equal40", 7)
    wrong = record.record_differences(here, replayed=[key, (*key[:2], 20)], **deferral.settings)
    assert names in " ".join(wrong)


def test_a_cell_without_a_verdict_or_a_standing_red_is_refused(deferral) -> None:
    with pytest.raises(ValueError, match="neither a verdict nor a standing red"):
        record.combine(deferral.run, **deferral.settings)


def test_the_floors_refuse_a_cell_in_neither_table_or_both(deferral) -> None:
    spec, table = deferral.settings["spec"], deferral.settings["table"]
    summary = pd.read_csv(deferral.here / record.PROPERTIES)
    listed = list(pd.read_csv(deferral.here / record.NOT_DECIDED)["cell"])
    assert record.routes(summary, spec, table, listed)
    with pytest.raises(ValueError, match="never both or neither"):
        record.routes(summary, spec, table, listed[1:])
    with pytest.raises(ValueError, match="never both or neither"):
        record.routes(summary, spec, table, [*listed, _stem("known", 10, RULE)])
    with pytest.raises(ValueError, match="does not gate"):
        record.routes(summary, spec, table, [*listed, _stem("known", 10, RULE, STEP) + "x"])
    # The red at 8 stands for the cells at 7 alone.
    at = summary["cell"].str.startswith(_stem("known", 9, RULE) + "__")
    with pytest.raises(ValueError, match="no red at or above"):
        record.routes(summary.loc[~at], spec, table, [*listed, _stem("known", 9, RULE)])


def test_a_blank_verdict_is_no_pass(run) -> None:
    blank = run.summary.astype({"passed": object})
    blank.loc[blank.index[0], "passed"] = math.nan
    assert bool(blank["passed"].iloc[0])  # what a careless reading sees
    with pytest.raises(ValueError, match="no verdict"):
        record.routes(blank, run.settings["spec"], run.settings["table"])
    assert "no verdict" in record.verdict_differences(blank)[0]


@pytest.mark.parametrize("run", ["s-l2"], indirect=True)
def test_an_unlicensed_clause_1_fail_is_no_standing_red(run) -> None:
    """The cross-fitted ``always`` has a control without power at every count, which its gates do not
    license: the row is red and the cell passed, so a cell below it has no standing red."""
    spec, table = run.settings["spec"], run.settings["table"]
    cells = looks.study_cells(spec, table)
    verdicts = looks.verdicts_of(pd.read_parquet(run.here / record.LOOKS))
    _, control = _rows(run, "ltmle_cross_fitted_known", "equal40", 39, 1)
    top = control.name.rsplit("__", 1)[0]
    assert not control["passed"] and verdicts[top] == seq.PASS
    below = top.replace("__j39", "__j30")
    left = {cell: v for cell, v in verdicts.items() if cell != below}
    assert looks.unresolved(cells, left) == {below}
    # A gated fail at the same count stands for it; one at a smaller count does not.
    assert not looks.unresolved(cells, left | {top.replace("__j39", "__j30").replace("known", "estimated"): seq.FAIL})  # fmt: skip
    assert looks.unresolved(cells, left | {top.replace("__j39", "__j20"): seq.FAIL}) == {below}


def test_a_resolution_is_refused_out_of_place(deferral, tmp_path: Path, monkeypatch) -> None:
    spec, settings = SPECS["s-l2"], deferral.settings
    common = deferral.common | {"looks": SMALL_LOOKS, "scratch": tmp_path / "s"}
    with pytest.raises(ValueError, match="directory of its own"):
        looks.run_resolution(spec, run=deferral.run, output=deferral.run, **common)
    # Its keys must be the ones the run left open, run under the gates that hold those cells only.
    with pytest.raises(RuntimeError, match="unfinished"):
        record.combine(deferral.run, resolution=tmp_path, **settings)
    copy = tmp_path / "more"
    shutil.copytree(deferral.more, copy)
    _restamp(copy / deferral.resolved[0], gates="0")
    with pytest.raises(ValueError, match="gates differ"):
        record.combine(deferral.run, resolution=copy, **settings)
    _restamp(
        copy / deferral.resolved[0],
        **json.loads((deferral.more / deferral.resolved[0] / looks.STATE).read_text())["stamp"]
        | {"commit": "b" * 40},
    )
    with pytest.raises(ValueError, match="different commit"):
        record.combine(deferral.run, resolution=copy, **settings)
    # A resolution that does not replace the run's configurations is no record.
    with monkeypatch.context() as patch:
        patch.setattr(looks, "merged", lambda first, second: first)
        with pytest.raises(ValueError, match="resolved: "):
            record.combine(deferral.run, resolution=deferral.more, **settings)
    new = {"run": deferral.run, "output": tmp_path / "o"}
    timing = common["timing"]
    one = (timing["fit"] == f"{INSIDE}_known") & (timing["clusters"] == 20)
    with pytest.raises(ValueError, match="does not cover the configurations"):
        looks.run_resolution(spec, **new, **common | {"timing": timing.loc[~one]})
    with monkeypatch.context() as patch:
        patch.setattr(looks, "_commit", lambda: "a" * 40 + "+changes")
        with pytest.raises(RuntimeError, match="needs a clean one"):
            looks.run_resolution(spec, **new, **common)
    # The run and its resolution share one commit, checked before any draw.
    monkeypatch.setattr(looks, "_commit", lambda: "b" * 40)
    with pytest.raises(ValueError, match="commit differ"):
        looks.run_resolution(spec, run=deferral.run, output=tmp_path / "o", **common)


@pytest.mark.parametrize("run", ["s-l2"], indirect=True)
def test_a_run_with_every_cell_decided_needs_no_resolution(run, tmp_path: Path) -> None:
    spec, table = run.settings["spec"], run.settings["table"]
    resolved = looks.run_resolution(
        spec, run=run.run, shard=0, shards=1, output=tmp_path / "o", scratch=tmp_path / "s",
        timing=_timing(spec, table), table=table, looks=SMALL_LOOKS,
    )  # fmt: skip
    assert resolved is None and not (tmp_path / "o").exists()
    with pytest.raises(ValueError, match="leaves no cell to resolve"):
        record.combine(run.run, resolution=tmp_path, **run.settings)


def test_a_configuration_of_deferred_cells_only_runs_nothing(tmp_path: Path, monkeypatch) -> None:
    def never(*_: object, **__: object):
        raise AssertionError("no draw is needed")

    spec, key = SPECS["s-l2"], (SPECS["s-l2"].designs[0], "equal40", 10)
    fit = f"{INSIDE}_known"
    settings = {"spec": spec, "looks": SMALL_LOOKS}
    asked = []

    def recording(*args: object, **kwargs):
        asked.append(kwargs["fits"])
        return _constructed_rows(*args, **kwargs)

    def one(cell: str) -> looks.Gate:
        return looks.Gate(deferred=cell.startswith(fit))

    monkeypatch.setattr(designs, "key_rows", recording)
    looks.run_key(key, output=tmp_path / "one", scratch=tmp_path / "s1", gates=one, **settings)
    assert asked and all(fit not in fits and len(fits) == 3 for fits in asked)
    assert looks.replay_differences(key, tmp_path / "one", gates=one, **settings) == []

    monkeypatch.setattr(designs, "key_rows", never)
    gates = lambda cell: looks.Gate(deferred=True)  # noqa: E731
    looks.run_key(key, output=tmp_path / "all", scratch=tmp_path / "s2", gates=gates, **settings)
    assert (tmp_path / "all" / "done").exists()
    assert looks.replay_differences(key, tmp_path / "all", gates=gates, **settings) == []
    files = looks.key_files(tmp_path / "all")
    assert files.looks.empty and files.timing.empty and record.key_summary(files).empty


def test_a_deferred_cell_is_read_and_holds_nothing_open(tmp_path: Path) -> None:
    """Flagged heavy-tailed, ``never`` can pass at 180 draws only; the others are decided at 120."""
    spec, key = SPECS["s-l2"], (SPECS["s-l2"].designs[0], "equal40", 10)

    def run(deferred: bool) -> tuple[dict, pd.Series]:
        def gates(cell: str) -> looks.Gate:
            heavy = "never]__" in cell and "vs" not in cell
            return looks.Gate(heavy=heavy, deferred=deferred and heavy)

        here = tmp_path / str(deferred)
        state = looks.run_key(
            key, spec=spec, output=here, scratch=tmp_path / "s", gates=gates, looks=SMALL_LOOKS
        )
        return state, pd.read_csv(here / "key.csv").set_index("fit")["replicates"]

    held, long = run(False)
    state, short = run(True)
    fit = f"{INSIDE}_known"
    assert (long[fit], short[fit]) == (180, 120)
    cell = _stem("known", 10, "ey_regimen[never]")
    assert cell in held["verdicts"] and cell not in state["verdicts"]
    assert [r["look"] for r in state["records"] if r["cell"] == cell] == [60, 120]


def test_the_registered_cells_leave_out_what_the_record_did_not_decide(
    deferral, monkeypatch, tmp_path: Path
) -> None:
    path = tmp_path / pilot.GATES
    deferral.settings["table"].to_csv(path, index=False)
    monkeypatch.setattr(record, "gates_path", lambda spec: path)
    before = record.published_cells(SPECS["s-l2"])
    shutil.copyfile(deferral.here / record.NOT_DECIDED, tmp_path / record.NOT_DECIDED)
    record.gated_cells.cache_clear()
    after = record.published_cells(SPECS["s-l2"])
    published = pd.read_csv(deferral.here / record.PROPERTIES)["cell"]
    assert len(before) == len(after) + 2 * 5 and sorted(after) == sorted(published)


def test_flags_written_as_text_read_as_flags(deferral) -> None:
    spec, table = SPECS["s-l2"], deferral.settings["table"]
    flags = ["gated", "licensed", "heavy", "deferred"]
    text = table.assign(**{name: table[name].astype(str) for name in flags})
    pd.testing.assert_frame_equal(looks.study_cells(spec, text), looks.study_cells(spec, table))


def test_s_l3_defers_and_resolves_by_link(tmp_path: Path, monkeypatch) -> None:
    """Step cells of one link join, deferred below the link's red at 8 clusters, and a heavy
    coefficient at 20 clusters has no standing red."""
    spec, table = SPECS["s-l3"], _table("s-l3")
    step = looks.declared(spec, looks.step_keys(spec, [(spec.designs[0], STEP)]))
    fit = f"{INSIDE}_estimated_identity"
    last = spec.estimands(spec.designs[0])[2].name
    joined = (step["fit"] == fit) & (step["estimand"] == last)
    step = step[list(looks.CELL_NAMES)].assign(
        gated=joined, licensed=joined, heavy=False, deferred=joined & (step["clusters"] < 8)
    )
    table["deferred"] = table["heavy"] & (table["fit"] == fit)
    table = pd.concat([table, step], ignore_index=True)
    settings = {"spec": spec, "table": table, "looks": SMALL_LOOKS}
    common = {"shard": 0, "shards": 1, "timing": _timing(spec, table), "table": table}
    real = looks.run_key
    with monkeypatch.context() as patch:
        patch.setattr(looks, "run_key", lambda *a, **k: real(*a, **k | {"looks": SMALL_LOOKS}))
        looks.run_shard(spec, output=tmp_path / "run", scratch=tmp_path / "s", **common)
    resolved = looks.run_resolution(
        spec, run=tmp_path / "run", output=tmp_path / "more", scratch=tmp_path / "t",
        looks=SMALL_LOOKS, **common,
    )  # fmt: skip
    assert resolved is not None and len(resolved) == 2
    here = tmp_path / "record"
    record.write_record(tmp_path / "run", here, resolution=tmp_path / "more", **settings)
    keys = [k for k in looks.property_keys(spec, table) if k[2] in (7, 20)]
    assert record.record_differences(here, replayed=keys, **settings) == []
    floors = pd.read_csv(here / record.FLOORS).set_index(["family", "kind"])
    assert set(floors.loc[INSIDE, "floor"]) == {9}
    assert floors["not_decided"].sum() == floors.loc[(INSIDE, "msm_identity"), "not_decided"] == 2
