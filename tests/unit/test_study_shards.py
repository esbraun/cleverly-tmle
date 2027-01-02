"""Exercise scoped study loops with deterministic inputs and controlled dispatch."""

import gzip
import os
import pickle
from dataclasses import replace
from types import SimpleNamespace

import pytest

from tests.canonical import regenerate
from tests.studies.evidence import replication as core
from tests.studies.evidence import shards as sh


def fixture_plan(n=4, total=2, losses="account", *, paired=False):
    tasks = []
    ids = []
    for i in range(n):
        label = "other" if paired and i >= 5 else "fit"
        outputs = tuple(
            sh.Output("test", c, i) for c in (("a", "b", "control") if paired else ("a",))
        )
        ids.extend([["test", c, i, ""] for c in (("a", "b", "control") if paired else ("a",))])
        request = sh.canonical(
            {
                "coordinates": {
                    "fold": 1,
                    "repeat": 2,
                    "cluster": "site",
                    "weight": "sampling",
                    "contrast": "both",
                },
                "phase": "audit",
                "stream": "synthetic",
                "recipe": "index",
                "seed": i,
                "options": {"strata": True, "missing": True},
                "scenarios": ["test/a", "test/b", "test/control"] if paired else ["a"],
            }
        )
        tasks.append(sh.Task(label, "a", i, request, outputs, sh.contiguous(i, n, total)))
    gate = {
        "population": "all",
        "indicator": "hit",
        "status": "withheld",
        "sentinel": "zero",
        "members": ids,
        "legs": {"delivered_floor": 0.92},
    }
    spec = {
        "study": "fixture",
        "implementation": "local",
        "mode": "smoke",
        "cap": n,
        "versions": {},
        "inputs": {},
        "sources": {},
        "external": None,
        "configuration": {},
        "schema": {},
        "status": {},
        "derivations": {},
        "failure": losses,
        "gates": {"coverage": gate},
        "outputs": ids,
        "machines": [sh.platform.machine()],
        "statistics": {"coverage": "all completions"},
    }
    return sh.Plan(
        "first",
        "a" * 40,
        sh.canonical(spec),
        total,
        tuple(tasks),
        (("coverage", "delivered_floor"),),
        losses,
    )


def inline(**kwargs):
    assert kwargs == {
        "n_jobs": 2,
        "return_as": "generator",
        "pre_dispatch": "n_jobs",
        "batch_size": 1,
    }
    return lambda source: (f(*args, **kw) for f, args, kw in source)


@pytest.fixture
def local(monkeypatch):
    monkeypatch.setattr(regenerate, "git_state", lambda: {"clean": True, "head": "a" * 40})
    monkeypatch.setattr(regenerate, "python_versions", lambda: {})
    monkeypatch.setattr(core, "Parallel", inline)


def loop(fit=lambda t, _: t.replicate, **options):
    def execute(label, keys, root):
        kw = {
            "cell_of": lambda t: t.cell,
            "replicate_of": lambda t: t.replicate,
            "seed_of": lambda t: t.replicate,
            "label": label,
            "implementation": "local",
            "n_jobs": 1,
        }
        return core.fit_replicates(keys, fit, **(kw | options))

    return execute


def finish(plan, folder, execute=None):
    roots = []
    for i in range(1, plan.total + 1):
        root = folder / str(i)
        assert sh.run(plan, i, root, execute=execute or loop(), seconds=60) == "complete"
        roots.append(root)
    return roots


def test_plan():
    p = fixture_plan(7, 3, paired=True)
    assert [sh.contiguous(i, 5, 3) for i in range(5)] == [1, 1, 2, 2, 3]
    assert [t for i in (1, 2, 3) for t in p.keys((i, 3))] == list(p.tasks)
    assert len(p.checkpoints()) == 7
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(core, "checkpoint_file", lambda *args: "collision")
        with pytest.raises(ValueError, match="checkpoint"):
            replace(p)
    t = p.tasks[0]
    for change in (
        {"index": 4},
        {"outputs": t.outputs[:-1]},
        {"cell": p.tasks[1].cell, "replicate": 1},
    ):
        with pytest.raises(ValueError):
            replace(p, tasks=(replace(t, **change), *p.tasks[1:]))
    for label in ("../fit", "Fit", "bad.name", "/label", "a//b"):
        with pytest.raises(ValueError):
            replace(p, tasks=(replace(t, label=label), *p.tasks[1:]))
    for change in (
        {"total": 4},
        {"total": True},
        {"rules": ()},
        {"declaration": sh.canonical(p.spec | {"cap": False})},
    ):
        with pytest.raises(ValueError):
            replace(p, **change)
    for data in (b'{"a":1,"a":2}', b'{"a":NaN}'):
        with pytest.raises(ValueError):
            sh.decode(data)
    with pytest.raises(ValueError):
        p.keys((True, 3))


def test_binding(local, tmp_path, monkeypatch):
    p = fixture_plan()
    roots = finish(p, tmp_path)
    t = p.tasks[0]
    for q in [
        replace(p, run="new"),
        replace(p, commit="b" * 40),
        fixture_plan(losses="refuse"),
        replace(p, declaration=sh.canonical(p.spec | {"cap": 3})),
        replace(p, tasks=(replace(t, index=2), *p.tasks[1:])),
        *[
            replace(
                p,
                tasks=(
                    replace(t, request=sh.canonical(sh.decode(t.request) | {k: v})),
                    *p.tasks[1:],
                ),
            )
            for k, v in [("seed", 43), ("phase", "other"), ("options", {})]
        ],
    ]:
        with pytest.raises(ValueError):
            list(sh.merge(q, roots))
    for kw in (
        {"seed_of": None},
        {"seed_of": lambda t: 99},
        {"checkpoint": None},
        {"implementation": "foreign"},
        {"scenarios_of": lambda t: "b"},
        {"on_failure": lambda t, d: 0},
    ):
        with pytest.raises(ValueError):
            sh.run(p, 1, tmp_path / "bad", seconds=20, execute=loop(**kw))
    monkeypatch.setattr(regenerate, "git_state", lambda: {"clean": False, "head": p.commit})
    with pytest.raises(ValueError, match="HEAD"):
        list(sh.merge(p, roots))
    monkeypatch.setattr(regenerate, "git_state", lambda: {"clean": True, "head": p.commit})
    q = replace(p, declaration=sh.canonical(p.spec | {"inputs": {"README.md": "bad"}}))
    with pytest.raises(ValueError, match="inputs"):
        sh.verify(q)
    other = finish(replace(p, run="other"), tmp_path / "other")
    path = p.checkpoints()[0]
    (roots[0] / path).write_bytes((other[0] / path).read_bytes())
    with pytest.raises(ValueError, match="Invalid checkpoint"):
        list(sh.merge(p, roots))


def test_shards(local, tmp_path):
    p = fixture_plan()
    a, b = finish(p, tmp_path)
    assert [x for _, x, _ in sh.merge(p, [b, a])] == list(range(4))
    for roots in (
        [],
        [a],
        [b, b],
        [a, b, b],
        [a, finish(fixture_plan(4, 1), tmp_path / "single")[0]],
    ):
        with pytest.raises(ValueError, match="Shard mismatch"):
            list(sh.merge(p, roots))
    sh.write(b / "identity.json", p.identity(3))
    with pytest.raises(ValueError, match="foreign"):
        list(sh.merge(p, [a, b]))
    sh.write(b / "identity.json", p.identity(2))
    (b / "extra").touch()
    with pytest.raises(ValueError, match="extra"):
        list(sh.merge(p, [a, b]))
    (b / "extra").unlink()
    (b / p.checkpoints()[-1]).unlink()
    with pytest.raises(ValueError, match="Checkpoint mismatch"):
        list(sh.merge(p, [a, b]))


def test_restore(local, tmp_path, monkeypatch):
    p = fixture_plan()
    a, b = finish(p, tmp_path)
    (a / "receipt.json").unlink()
    (a / p.checkpoints()[1]).unlink()
    src, dest = tmp_path / "snapshot", tmp_path / "replacement"
    sh.snapshot(p, 1, a, src)
    monkeypatch.setattr(sh.socket, "gethostname", lambda: "replacement")
    sh.restore(p, 1, src, dest)
    assert sh.history(dest)[-1]["host"] == "replacement"
    with pytest.raises(ValueError, match="absent"):
        sh.restore(p, 1, src, dest)
    with pytest.raises(ValueError):
        sh.restore(p, 2, src, tmp_path / "wrong")
    assert sh.run(p, 1, dest, seconds=5, execute=loop()) == "complete"
    assert [v for _, v, _ in sh.merge(p, [dest, b])] == list(range(4))
    (src / p.checkpoints()[0]).write_bytes(b"broken")
    with pytest.raises(ValueError, match="Invalid checkpoint"):
        sh.restore(p, 1, src, tmp_path / "bad")
    sh.snapshot(p, 2, b, tmp_path / "sealed")
    sh.restore(p, 2, tmp_path / "sealed", tmp_path / "copy")
    assert list(sh.merge(p, [dest, tmp_path / "copy"])) == list(sh.merge(p, [dest, b]))


def test_limit(local, tmp_path, monkeypatch):
    tmp_path = tmp_path / "run"
    p = fixture_plan(4, 1)
    clock = SimpleNamespace(now=0)
    timer = SimpleNamespace(monotonic=lambda: clock.now)
    monkeypatch.setattr(core, "time", timer)
    monkeypatch.setattr(sh, "time", timer)
    seen = []

    def fit(t, _):
        seen.append(t.replicate)
        clock.now += 1
        return t.replicate

    for seconds, count in ((0, 0), (2, 2), (5, 4)):
        status = sh.run(p, 1, tmp_path, seconds=seconds, execute=loop(fit))
        assert status == ("complete" if count == 4 else "paused")
        assert seen == list(range(count))
        if count < 4:
            with pytest.raises(ValueError, match="Incomplete"):
                list(sh.merge(p, [tmp_path]))


def test_interruption(local, tmp_path, monkeypatch):
    p = fixture_plan(4, 1)
    root = tmp_path / "run"
    original = os.replace

    def stop(src, dest):
        if str(dest).endswith(".pkl.gz"):
            raise InterruptedError
        original(src, dest)

    with sh.owned(p, 1, root), pytest.raises(ValueError, match="already owned"):
        sh.run(p, 1, root, seconds=10, execute=loop())
    with monkeypatch.context() as m:
        m.setattr(os, "replace", stop)
        with pytest.raises(InterruptedError):
            sh.run(p, 1, root, seconds=10, execute=loop())
    assert not list(root.rglob("*.gz"))
    assert list(root.rglob("*.started"))
    seen = []

    def receipt(src, dest):
        if dest.name == "receipt.json":
            raise OSError("receipt")
        original(src, dest)

    def fit(t, _):
        seen.append(t.replicate)
        return t.replicate

    with monkeypatch.context() as m:
        m.setattr(os, "replace", receipt)
        with pytest.raises(OSError, match="receipt"):
            sh.run(p, 1, root, seconds=10, execute=loop(fit))
    assert sh.run(p, 1, root, seconds=10, execute=loop(fit)) == "complete"
    assert seen == list(range(4))
    assert list(sh.merge(p, [root])) == list(sh.merge(p, finish(p, tmp_path / "clean")))


def test_failures(local, tmp_path):
    def fail(t, _):
        raise FloatingPointError("singular")

    def one(t, d):
        return fail(t, d) if t.replicate == 1 else t.replicate

    for policy in ("refuse", "account"):
        p = fixture_plan(4, 4, policy)
        roots = finish(p, tmp_path / policy, loop(one))
        if policy == "refuse":
            with pytest.raises(ValueError, match="prevent publication"):
                list(sh.merge(p, roots))
        else:
            results = list(sh.merge(p, roots))
            assert results[1][2]["class"] == "fitting_failure"
            assert [v for _, v, _ in results] == [0, None, 2, 3]
    for n, exc in ((4, RuntimeError), (21, core.SystematicFailure)):
        p = fixture_plan(n)
        with pytest.raises(exc, match="singular"):
            list(sh.merge(p, finish(p, tmp_path / str(n), loop(fail))))
    p = fixture_plan()
    results = list(
        sh.merge(
            p, finish(p, tmp_path / "invalid", loop(validate=lambda v: "bad" if v == 2 else None))
        )
    )
    assert results[2][2]["class"] == "invalid_result"
    with pytest.raises(TypeError):
        finish(p, tmp_path / "fatal", loop(lambda t, d: len(None)))
    with pytest.raises(FloatingPointError):
        finish(p, tmp_path / "draw", loop(draw=lambda t: fail(t, None)))


def test_legacy(local, tmp_path, monkeypatch):
    p = fixture_plan()
    with pytest.raises(ValueError):
        sh.run(p, 1, tmp_path / "bad", seconds=1, execute=lambda *args: None)
    assert core._SCOPE.get() is core.checkpoint_root() is None
    monkeypatch.setattr(
        core, "Parallel", lambda **kwargs: lambda source: (f(*a, **k) for f, a, k in source)
    )
    with core.checkpoints(tmp_path):
        loop()("fit", p.tasks, tmp_path)
    assert gzip.decompress((tmp_path / p.checkpoints()[0]).read_bytes()) == pickle.dumps(
        (0, None), protocol=pickle.HIGHEST_PROTOCOL
    )


def test_properties(local, tmp_path):
    p = fixture_plan(7, 3, paired=True)

    def fit(t, _):
        if t.replicate == 2:
            raise FloatingPointError("bad")
        return [{"property": "test", "cell": name, "replicate": t.replicate} for name in ("a", "b")]

    def properties(label, keys, root):
        core.fit_properties(
            keys,
            fit,
            cells_of=lambda t: ["test/a", "test/b", "test/control"],
            cell_of=lambda t: t.cell,
            replicate_of=lambda t: t.replicate,
            seed_of=lambda t: t.replicate,
            n_jobs=1,
            label=label,
            derived={"test/b": ["test/control"]},
        )

    results = list(sh.merge(p, finish(p, tmp_path, properties)))
    assert results[2][2]["scenarios"] == "test/a;test/b;test/control"
    assert sum(f is not None for _, _, f in results) == 1


def test_worker_death(local, tmp_path, monkeypatch):
    p = fixture_plan(4, 1)
    seen = []

    def fit(t, _):
        seen.append(t.replicate)
        if len(seen) == 2:
            raise core.BrokenProcessPool("worker")
        return t.replicate

    roots = finish(p, tmp_path, loop(fit))
    assert seen == [0, 1, 1, 2, 3]
    assert [v for _, v, _ in sh.merge(p, roots)] == list(range(4))


@pytest.mark.skipif(not hasattr(os, "fork"), reason="requires process fork")
def test_child_exit(local, tmp_path, monkeypatch):
    p = fixture_plan(4, 1)
    root = tmp_path / "child"
    original = os.replace

    def exit_after_flush(src, dest):
        if dest.name.endswith(".pkl.gz"):
            os._exit(47)
        original(src, dest)

    child = os.fork()
    if not child:
        try:
            monkeypatch.setattr(os, "replace", exit_after_flush)
            sh.run(p, 1, root, seconds=30, execute=loop())
        finally:
            os._exit(1)
    assert os.waitstatus_to_exitcode(os.waitpid(child, 0)[1]) == 47
    assert not list(root.rglob("*.gz"))
    assert sh.run(p, 1, root, seconds=30, execute=loop()) == "complete"
    assert list(sh.merge(p, [root])) == list(sh.merge(p, finish(p, tmp_path / "clean")))


def _audit_blocks(tmp_path, source, data, blocks, judge, columns, table):
    """A task owns a block, independently of the source fits it audits."""
    import pandas as pd

    from tests.studies.evidence.manifest import csv_text

    total = max(i for _, i, _, _ in blocks)
    p = fixture_plan(len(blocks), total)
    tasks = []
    for t, (cell, index, start, stop) in zip(p.tasks, blocks, strict=True):
        request = sh.decode(t.request) | {"coordinates": [cell, start, stop], "scenarios": [cell]}
        tasks.append(replace(t, cell=cell, index=index, request=sh.canonical(request)))
    spec = p.spec | {
        "study": source.stem,
        "mode": "audit",
        "configuration": {"input": sh.sha(source)},
    }
    p = replace(p, tasks=tuple(tasks), declaration=sh.canonical(spec))

    def audit(t, _):
        cell, start, stop = sh.decode(t.request)["coordinates"]
        return data.loc[(data["_block"] == cell) & data["_id"].between(start, stop - 1)].drop(
            columns=["_block", "_id"]
        )

    roots = finish(p, tmp_path, loop(audit))
    original = data.drop(columns=["_block", "_id"])
    assert csv_text(original.iloc[:2]) != csv_text(original.iloc[[1, 0]])
    offset = 0
    pieces = []
    for _, piece, failure in sh.merge(p, roots[::-1]):
        assert failure is None
        assert csv_text(piece) == csv_text(original.iloc[offset : offset + len(piece)])
        pieces.append(piece)
        offset += len(piece)
    result = pd.concat(pieces)
    assert result.index.equals(original.index)
    direct = judge(original)
    actual = judge(result)
    assert csv_text(direct) == csv_text(actual)
    reference = pd.read_csv(source.with_name(table + ".csv"))
    assert csv_text(reference[columns]) == csv_text(actual[columns])


def test_identity_rr(local, tmp_path):
    from pathlib import Path

    import pandas as pd

    from tests.studies import static_arm_rr_interval as rr
    from tests.studies.evidence import reading

    source = Path(__file__).parents[1] / "canonical/static_arm_rr_interval/rows.parquet"
    data = pd.read_parquet(source).astype(dict.fromkeys(("law", "label", "status"), str))
    blocks = [(f"{law}/{role}", 1, 1, rr.R + 1) for law in rr.LAWS for role in (1, 2)]
    data["_block"] = data.law + "/" + data.role.astype(str)
    data["_id"] = data.i
    sh.census(
        "Row",
        ((cell, i) for cell, _, a, b in blocks for i in range(a, b)),
        zip(data["_block"], data.i, strict=True),
    )
    for row in reading.records(data):
        b, a = rr.LAWS[row["law"]][2:4]
        assert sh.integer(row["i"], 1)
        reading.coverage(
            row | {"truth": a / b, "withheld": 1 - reading.bit(row["shown"])},
            truth=a / b,
            sentinel="zero",
            require_se=False,
        )
    _audit_blocks(tmp_path, source, data, blocks, rr.score, ["law", "role", "passed"], "verdicts")


def test_identity_thin(local, tmp_path):
    from pathlib import Path

    import numpy as np
    import pandas as pd

    from tests.studies import thin_node_supplement as thin
    from tests.studies import thin_node_supplement_properties as props
    from tests.studies.evidence import property_failures, reading

    source = (
        Path(__file__).parents[1] / "canonical/thin_node_supplement/property-replicates.parquet"
    )
    data = pd.read_parquet(source)
    failures = pd.read_csv(source.with_name("property-failures.csv"), keep_default_na=False)
    lost = {}
    for f in reading.records(failures):
        cell = f["group_id"].split("/")[2].split("__")[0]
        i = f["replicates"]
        key = (cell, i, 0, "")
        scenarios = props._cells_of(key)
        assert (cell, i) not in lost
        request = sh.decode(fixture_plan().tasks[0].request) | {
            "seed": None,
            "scenarios": scenarios,
        }
        task = sh.Task(
            "properties",
            props._cell_of(key),
            i,
            sh.canonical(request),
            tuple(sh.Output(*name.split("/"), i) for name in scenarios),
            1,
        )
        reading.check_failure(task, f, "cleverly", 1)
        lost[cell, i] = scenarios
    blocks = []
    data["_block"] = data.cell.str.split("__", n=1).str[0]
    data["_id"] = data.replicate
    assert data.property.eq(props.study.FAMILY).all()
    assert pd.api.types.is_integer_dtype(data.replicate)
    for cell, spec in thin.CELLS.items():
        names = [name.split("/")[1] for name in props._cells_of((cell, 0, 0, ""))]
        for j in range(3):
            a, b = ((k * spec.replicates + 2) // 3 for k in (j, j + 1))
            blocks.append((cell, j + 1, a, b))
            piece = data.loc[(data["_block"] == cell) & data.replicate.between(a, b - 1)]
            missing = [
                (name.split("/")[1], i) for i in range(a, b) for name in lost.pop((cell, i), ())
            ]
            sh.census(
                "Row",
                ((name, i) for name in names for i in range(a, b)),
                [*zip(piece.cell, piece.replicate, strict=True), *missing],
            )
            assert piece.requested_replicates.eq(spec.replicates).all()
    assert not lost
    for i in (1, 2, 3):
        assert [(c, r) for c, j, a, b in blocks if j == i for r in range(a, b)] == [
            (k[0], k[1]) for k in props.shard_payloads((i, 3))
        ]
    assert np.isfinite(data.estimate).all() and np.isfinite(data.truth).all()
    shown = data.withheld.map(reading.bit) == 0
    assert np.isfinite(data.std_error[shown]).all() and data.std_error[shown].gt(0).all()
    assert data.covered.map(reading.bit)[~shown].eq(0).all()
    assert (data.covered + data.rejected.map(reading.bit)).eq(1).all()
    property_failures.reconcile(data, failures)
    _audit_blocks(
        tmp_path,
        source,
        data,
        blocks,
        lambda d: thin.gate_table(props.fit_records(d)),
        ["cell", "horizon", "arm", "gate", "verdict"],
        "gates",
    )


def test_replay_options(local, tmp_path):
    p = fixture_plan()
    roots = finish(p, tmp_path)
    t = p.tasks[0]
    request = sh.decode(t.request)
    for field in ("strata", "clusters", "weights", "missing", "repeats", "bootstrap", "retarget"):
        changed = replace(
            t,
            request=sh.canonical(request | {"options": request["options"] | {field: "different"}}),
        )
        q = replace(p, tasks=(changed, *p.tasks[1:]))
        with pytest.raises(ValueError, match="identity"):
            sh.run(q, 1, roots[0], seconds=1, execute=loop())
        with pytest.raises(ValueError, match="identity"):
            list(sh.merge(q, roots))


def test_admission_counts(local, monkeypatch, tmp_path):
    p = fixture_plan(4, 1)

    def short(**kwargs):
        return lambda jobs: list(inline(**kwargs)(jobs))[:-1]

    def extra(**kwargs):
        return lambda jobs: [*inline(**kwargs)(jobs), (1, None)]

    for runner in (short, extra):
        monkeypatch.setattr(core, "Parallel", runner)
        with pytest.raises(ValueError, match="worker result"):
            finish(p, tmp_path / runner.__name__)


def test_seal(local, tmp_path):
    p = fixture_plan()
    a, b = finish(p, tmp_path)
    receipt = a / "receipt.json"
    sh.write(receipt, sh.load(receipt) | {"failed": [["fit", "a", 1]]})
    with pytest.raises(ValueError, match="receipt"):
        list(sh.merge(p, [a, b]))
    with pytest.raises(ValueError, match="receipt"):
        sh.run(p, 1, a, seconds=0, execute=loop())


def test_resumed_failure(local, tmp_path):
    import pandas as pd

    from tests.studies.evidence import reading

    def fit(task, _):
        if task.replicate == 1:
            raise FloatingPointError("singular")
        return pd.DataFrame({"replicate": [task.replicate]})

    tmp_path = tmp_path / "root"
    p = fixture_plan(2, 1)
    assert sh.run(p, 1, tmp_path, seconds=0, execute=loop(fit)) == "paused"
    final = tmp_path / p.checkpoints()[1]
    final.parent.mkdir(parents=True, exist_ok=True)
    final.with_name(final.name[:-7] + ".started").write_text("9\n")
    assert sh.run(p, 1, tmp_path, seconds=60, execute=loop(fit)) == "complete"
    checked = reading.read_merged(
        p,
        sh.merge(p, [tmp_path]),
        identify=lambda r: sh.Output("test", "a", r["replicate"]),
        validate=lambda r: [("coverage", 0, 1)],
        direct=lambda t: t.outputs,
        expand=lambda t, v: v,
    )
    assert checked.failures["attempt"].tolist() == [2]
    assert checked.counts["coverage"] == reading.Counts(1, 0, 1, 1)


def test_machine_types(local, tmp_path, monkeypatch):
    p = fixture_plan()
    for bad in ([], "fast", [1], [""]):
        with pytest.raises(ValueError, match="machines"):
            replace(p, declaration=sh.canonical(p.spec | {"machines": bad}))
    mixed = replace(p, declaration=sh.canonical(p.spec | {"machines": ["fast", "large"]}))
    assert mixed.digest == p.digest
    a, b = tmp_path / "a", tmp_path / "b"
    monkeypatch.setenv("CLEVERLY_MACHINE_TYPE", "fast")
    assert sh.run(mixed, 1, a, seconds=0, execute=loop()) == "paused"
    src = tmp_path / "snapshot"
    sh.snapshot(mixed, 1, a, src)
    monkeypatch.setenv("CLEVERLY_MACHINE_TYPE", "large")
    with pytest.raises(ValueError, match="machine"):
        sh.restore(mixed, 1, src, tmp_path / "wrong")
    with pytest.raises(ValueError, match="machine"):
        sh.run(mixed, 1, a, seconds=60, execute=loop())
    assert sh.run(mixed, 2, b, seconds=60, execute=loop()) == "complete"
    monkeypatch.setenv("CLEVERLY_MACHINE_TYPE", "fast")
    assert sh.run(mixed, 1, a, seconds=60, execute=loop()) == "complete"
    monkeypatch.setenv("CLEVERLY_MACHINE_TYPE", "merge")
    with pytest.raises(ValueError, match="machine"):
        sh.run(mixed, 1, tmp_path / "new", seconds=60, execute=loop())
    assert [v for _, v, _ in sh.merge(mixed, [a, b])] == list(range(4))
    monkeypatch.setattr(regenerate, "python_versions", lambda: {"numpy": "different"})
    with pytest.raises(ValueError, match="versions"):
        list(sh.merge(mixed, [a, b]))


def test_unsealed_transplant(local, tmp_path):
    p = fixture_plan(2, 1)
    (foreign,) = finish(replace(p, run="other"), tmp_path / "other")
    root = tmp_path / "paused"
    assert sh.run(p, 1, root, seconds=0, execute=loop()) == "paused"
    path = p.checkpoints()[0]
    (root / path).parent.mkdir(parents=True, exist_ok=True)
    (root / path).write_bytes((foreign / path).read_bytes())
    with pytest.raises(ValueError, match="Invalid checkpoint"):
        sh.run(p, 1, root, seconds=60, execute=loop())


def test_interleaved_merge(local, tmp_path):
    p = fixture_plan()
    p = replace(p, tasks=tuple(replace(t, index=1 + t.replicate % 2) for t in p.tasks))
    roots = finish(p, tmp_path)
    assert [v for _, v, _ in sh.merge(p, roots)] == [0, 1, 2, 3]


def test_sealed_run_is_read_only(local, tmp_path, monkeypatch):
    p = fixture_plan(2, 1)
    (root,) = finish(p, tmp_path)
    monkeypatch.setattr(sh, "write", lambda *args: pytest.fail("sealed write"))
    assert sh.run(p, 1, root, seconds=0, execute=loop()) == "complete"


def test_snapshot_after_interruption(local, tmp_path):
    p = fixture_plan(2, 1)
    root, src, dest = (tmp_path / name for name in ("root", "export", "copy"))
    assert sh.run(p, 1, root, seconds=0, execute=loop()) == "paused"
    final = root / p.checkpoints()[1]
    final.parent.mkdir(parents=True, exist_ok=True)
    marker = final.with_name(final.name[:-7] + ".started")
    marker.write_text("9\n")
    with sh.owned(p, 1, root), pytest.raises(ValueError, match="already owned"):
        sh.snapshot(p, 1, root, src)
    assert marker.exists()
    sh.snapshot(p, 1, root, src)
    assert not marker.exists()
    sh.restore(p, 1, src, dest)
    execute = loop(validate=lambda value: "bad" if value == 1 else None)
    assert sh.run(p, 1, dest, seconds=60, execute=execute) == "complete"
    assert list(sh.merge(p, [dest]))[1][2]["attempt"] == 2


def test_cached_declaration(monkeypatch):
    p = fixture_plan()
    spec = p.spec
    with pytest.raises(TypeError):
        spec["gates"]["coverage"]["members"][0][0] = "foreign"
    monkeypatch.setattr(sh, "decode", lambda data: pytest.fail("decoded again"))
    assert p.spec["gates"]["coverage"]["members"][0][0] == "test"
    assert p.checkpoints((1, 2)) == p.checkpoints()[:2]
