"""The record tests of S-l2 and S-l3 (X54 (l), plan 5.7 to 5.9) on a constructed record.

Each study's driver runs every key of one small design on constructed draws, and
:func:`~tests.studies.few_cluster_longitudinal_record.write_record` combines the keys into the files
the study will commit. The tests recompute the verdicts, figures, unreadable rows and floors, and
damage each file and each stamp in turn. A study's committed record joins the same checks as soon
as its artifacts exist (:func:`test_a_committed_record_is_its_moments`).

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
    out = {"scale": 1.0, "paired": 0.5, "whole": 0, "alone": 0}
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
    return out


def _table(study: str) -> pd.DataFrame:
    """The gates of the constructed study: the adverse rule left the in-sample family, clause 1 is
    not licensed where the control has no power, and one count reads heavy-tailed."""
    spec = SPECS[study]
    cells = pilot.declared(spec)
    names = {e.name: i for i, e in enumerate(spec.estimands(spec.designs[0]))}
    position = cells["estimand"].map(names)
    cross = cells["family"] == "ltmle_cross_fitted"
    out = cells[["fit", "design", "sizes", "clusters", "estimand"]].copy()
    out["gated"] = ~((cells["regimen"] == "adverse") & ~cross)
    out["licensed"] = ~(cross & (position == 1))
    out["heavy"] = (cells["clusters"] == 20) & (position == 0)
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
        half = critical * se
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
                    "withheld": int(math.isnan(critical)),
                    "trigger": "",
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
        (_damage(record.RUN, lambda s: s | {"stream": "pilot"}), "stream"),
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

    built = study._study()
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
    assert bounds["C1"] > whole["C1"].toward_pass and bounds["C2"] > whole["C2"].toward_pass


# -------------------------------------------------------------------------- the committed record


@pytest.mark.parametrize("study", [designs, msm], ids=["s-l2", "s-l3"])
def test_a_committed_record_is_its_moments(study, monkeypatch: pytest.MonkeyPatch) -> None:
    """The same checks on the study's committed record, six keys replayed. Until the
    study has run, its record directory must hold none of the record's files."""
    spec = designs.S_L2 if study is designs else msm.S_L3
    here = record.gates_path(spec).parent
    if not (here / record.PROPERTIES).exists():
        assert not any((here / name).exists() for name in record.FILES)
        return
    monkeypatch.setattr(seq, "FIRST_FAIL_LOOK", 3_000)
    monkeypatch.setattr(seq, "Z_INTERIM", 3.89)
    monkeypatch.setattr(seq, "LOST_SHARE", 0.01)
    found = record.record_differences(
        here, spec=spec, table=pd.read_csv(here / pilot.GATES), replayed=designs.keys(spec)[::200]
    )
    assert found == []
