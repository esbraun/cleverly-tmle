"""X315 deterministic pilot witnesses. Never inspect the eventual study streams."""

from copy import deepcopy

import pytest
from scipy.stats import norm

from tests.diagnostics.x315_safety import controls, records, seeds
from tests.diagnostics.x315_safety.fits_laws import TARGETS, TRUTHS


def test_arithmetic():
    result = controls.arithmetic()
    assert result["cutoffs"]["3600"]["coverage_pass"] == pytest.approx(0.99999934)
    assert result["calibration_bound"] > 0.98
    assert result["joint_bound"] > 0.9535
    assert result["zero_loss"] == pytest.approx(0.786, abs=0.001)
    assert seeds.TARGETS == TARGETS
    assert seeds.PHASES == {"smoke": 1, "pilot": 3}
    with pytest.raises(ValueError, match="undeclared"):
        seeds.words(4, 11, 0, 1)
    controls.check_mutations()


def test_pair_direction_and_denominators():
    p = controls.paired([(True, False), (True, True), (True, False), (False, True), (False, False)])
    assert p["cells"] == [1, 2, 1, 1]
    assert p["loss"] == 0.2
    assert p["se"] == pytest.approx(0.14**0.5)
    assert p["ci"][0] < 0 < p["ci"][1]
    assert controls.paired([])["coverage"] is None
    assert controls.width_ratio([[1.0, 2.0], [3.0, 3.0]]) == 0.8
    with pytest.raises(ValueError):
        controls.width_ratio([[1.0, 0.0]])


def _fit():
    targets = {}
    for name, truth in TRUTHS[11].items():
        if name not in TARGETS[11]:
            continue
        targets[name] = {
            "center": truth + 0.05,
            "truth": truth,
            "status": "influence_curve",
            "supplies_inference": True,
            "sparse": False,
            "outranks": False,
            "refusal": None,
            "supported": True,
            "parity": 0.0,
            "membership_changed": False,
            "weight_changed": False,
            "raw_inference": True,
            "label_count": 20.0,
            "factor_count": 12.0,
            "safety_mask": True,
            "safety_mismatch": False,
            "concentrated": False,
            "lower": truth,
            "upper": truth + 0.1,
            "width": 0.1,
            "h": 0.05 / float(norm.ppf(0.975)),
            "critical": float(norm.ppf(0.975)),
            "df": "inf",
            "se": 0.03,
            "cover": True,
        }
    return {
        "branch": "20",
        "eligible": False,
        "targets": targets,
        "errors": [],
        "seconds": 0.1,
        "wall_seconds": 0.2,
        "calls": 1,
        "nuisance": {"converged": True},
    }


def test_paired_identity():
    draw = {name: _fit() for name in ("guarded", "20", "M1")}
    del draw["M1"]["targets"]["ey0"]
    draw["M1"]["calls"] = 0
    records.validate(11, 0, draw)
    for field, value in (
        ("center", 0.5),
        ("parity", 1e-14),
        ("cover", False),
        ("supported", False),
        ("membership_changed", True),
        ("weight_changed", True),
        ("label_count", 19.99999999999),
        ("df", 0.0),
    ):
        bad = deepcopy(draw)
        bad["guarded"]["targets"]["ate"][field] = value
        with pytest.raises(ValueError):
            records.validate(11, 0, bad)
    del draw["20"]
    records.validate(11, 20, draw)
    with pytest.raises(ValueError):
        records.validate(11, 19, draw)


def test_actual_exposure_and_selection():
    from tests.diagnostics.x315_safety.aggregate import comparison

    base = [
        {**_fit()["targets"]["ate"], "label_count": k}
        for k in (160, 640 / 3, 320, 159, 175, 180, 190)
    ]
    other = [
        {**r, "cover": False, "membership_changed": True, "weight_changed": True} for r in base
    ]
    other[-2]["weight_changed"] = False
    other[-3]["membership_changed"] = False
    result = comparison(base, other, [True] * 6 + [False], 160)
    assert result["changed"]["cells"] == [0, 2, 0, 0]
    assert result["changed_near"]["n"] == 1
    assert result["changed_share"] == 2 / 7
    assert result["supported"]["n"] == 7


def test_control_denominators_and_stop():
    from tests.diagnostics.x315_safety.aggregate import blockers, control

    g = [{"supported": flag, "h": h, "width": h * 4} for flag, h in ((True, 1.0), (False, 2.0))]
    c = [{**g[0], "h": 0.5, "width": 2.0}, g[1]]
    for derived in (True, False):
        result = control(g, c, derived, None)
        assert result["width_ratio"] == pytest.approx(2.5 / 3)
        assert result["supported_ratio"] == result["joint_ratio"] == 0.5
        with pytest.raises(ValueError, match="no-op"):
            control(g, g, derived, None)
    assert blockers({"21": {"targets": {"eye": {"cells": [0, 0, 0, 1], "changed": [0] * 4}}}}) == [
        "21/eye/empty changed"
    ]


def test_immutable_checkpoints(tmp_path):
    from tests.diagnostics.x315_safety import run

    path = tmp_path / "draw.json"
    key = {"law": 11, "index": 1}
    payload = {"key": key, "draw": {}, "error": "fit failed", "core_seconds": 0.1}
    run.publish(path, payload)
    assert run.checkpoint(path, key) == payload
    with pytest.raises(FileExistsError):
        run.publish(path, payload)
    with pytest.raises(ValueError, match="key"):
        run.checkpoint(path, {"law": 11, "index": 2})
    path.write_bytes(path.read_bytes().replace(b"failed", b"passed"))
    with pytest.raises(ValueError, match="corrupt"):
        run.checkpoint(path, key)


def _synthetic_smoke(monkeypatch, tmp_path):
    from tests.diagnostics.x315_safety import run

    manifest = {"settings": {"phase": 1}}
    monkeypatch.setattr(run, "metadata", lambda phase: manifest)
    monkeypatch.setattr(run, "seeds", lambda phase, law, i: {"data": [law, i]})
    monkeypatch.setattr(run, "LAWS", (11,))
    monkeypatch.setitem(run.DRAWS, 1, 18)
    directory = tmp_path / "smoke"
    directory.mkdir()
    run.publish(directory / "manifest.json", manifest)
    paths = run.inventory(directory, manifest)
    for path, key in paths.items():
        draw = {name: _fit() for name in ("guarded", "20", "M1")}
        del draw["M1"]["targets"]["ey0"]
        draw["M1"]["calls"] = 0
        for name, fit in draw.items():
            fit["guard"] = {"reason": "cross_fit"}
            fit["nuisance"].update(
                dict.fromkeys(
                    (
                        "weight_min",
                        "weight_max",
                        "weight_ess",
                        "g_rmse",
                        "bounded_rmse",
                        "q_rmse",
                        "g_min",
                        "truncated_rows",
                        "empty_cells",
                    ),
                    1.0,
                )
            )
            fit["nuisance"]["folds"] = []
            for row in fit["targets"].values():
                row.update(shift=1.0, carrier_count=20.0)
                if name == "M1":
                    row.update(
                        width=0.08,
                        lower=row["truth"] + 0.01,
                        upper=row["truth"] + 0.09,
                        h=0.04 / row["critical"],
                        cover=False,
                    )
        run.publish(path, {"key": key, "draw": draw, "error": None, "core_seconds": 0.1})
    result = run.merge(directory, manifest)
    run.publish(directory / "summary.json", result)
    return directory, paths, result


def test_reaggregation_and_missing_keys(monkeypatch, tmp_path):
    from tests.diagnostics.x315_safety import run

    directory, paths, result = _synthetic_smoke(monkeypatch, tmp_path)
    with pytest.raises(ValueError, match="read-only"):
        run.execute(tmp_path, "smoke", 1, False)
    with pytest.raises(ValueError, match="pinned smoke summary"):
        run.execute(tmp_path, "smoke", 1, True)
    monkeypatch.setattr(run, "SMOKE_SUMMARY", run.digest(result))
    assert result == run.execute(tmp_path, "smoke", 1, True)
    assert result["laws"]["11"]["targets"]["ate"]["control"]["width_ratio"] == pytest.approx(0.8)
    extra = directory / "foreign"
    extra.touch()
    with pytest.raises(ValueError, match="unexpected"):
        run.execute(tmp_path, "smoke", 1, True)
    extra.unlink()
    next(iter(paths)).unlink()
    with pytest.raises(ValueError, match="missing checkpoint"):
        run.execute(tmp_path, "smoke", 1, True)


def test_serialized_veto_and_relabeling():
    screens = {
        k: {
            "mass": [400.0],
            "carrier_mass": [200.0],
            "positive_per_level": [200.0],
            "positive": 200,
            "threshold": 0.0625,
            "reason": None,
        }
        for k in ("mean:0", "mean:1", "pair:0:1", "pair:1:0")
    }
    flags = {"mean:0": {"sparse": False}, "mean:1": {"sparse": False}}
    for a in (0, 1):
        for ref in (0, 1):
            flags[f"ref:{ref}:pair:{a}:{1 - a}"] = {"sparse": False}
    guard = {
        "screens": screens,
        "counts": {"20": flags, "160": deepcopy(flags)},
        "eligible": True,
        "reason": None,
    }
    saved = {"guard": guard, "eligible": True, "branch": "160"}
    records.check_selection(22, saved)
    guard["counts"]["160"]["ref:1:pair:0:1"]["sparse"] = True
    with pytest.raises(ValueError, match="branch veto"):
        records.check_selection(22, saved)
    saved["branch"] = "20"
    guard["reason"] = "sparse:ref:1:pair:0:1"
    records.check_selection(22, saved)
    del guard["counts"]["20"]["ref:0:pair:1:0"]
    with pytest.raises(ValueError, match="missing support pair"):
        records.check_selection(22, saved)


def test_failure_transitions_and_denominators():
    from tests.diagnostics.x315_safety.aggregate import stopped_readings

    draw = {"20": _fit(), "guarded": _fit()}
    changed = deepcopy(draw)
    changed["guarded"]["targets"]["ate"].update(supported=False, status="sparse_arm_plugin")
    failed = {"guarded": {"errors": ["failed fit"]}}
    report = stopped_readings(16, [draw, changed, failed])["ate"]
    assert report["guarded"]["share_successful"] == 0.5
    assert report["guarded"]["share_planned"] == 1 / 3
    assert report["guarded"]["error_share_over_005"]
    assert report["20_vs_guarded"]["supported"] == {
        "True -> True": 1,
        "True -> False": 1,
        "unavailable -> unavailable": 1,
    }


@pytest.mark.parametrize("verify", [False, True])
def test_forecast_rejects_rehashed_input_mutation(monkeypatch, tmp_path, verify):
    from tests.diagnostics.x315_safety import forecast, run

    _, paths, smoke = _synthetic_smoke(monkeypatch, tmp_path)
    monkeypatch.setattr(run, "SMOKE_SUMMARY", run.digest(smoke))
    pilot = tmp_path / "pilot"
    pilot.mkdir()
    manifest = {"settings": {"phase": 3}}
    monkeypatch.setattr(run, "metadata", lambda phase: {"settings": {"phase": phase}})
    real_inventory = run.inventory
    real_summary = run.summarize
    monkeypatch.setattr(
        run,
        "inventory",
        lambda directory, m: {} if directory == pilot else real_inventory(directory, m),
    )
    monkeypatch.setattr(
        run,
        "summarize",
        lambda phase, law, draws: (
            ({}, {"targets": {}, "seconds": 1.0}) if phase == 3 else real_summary(phase, law, draws)
        ),
    )
    monkeypatch.setattr(forecast, "forecast", lambda laws: {"cost": laws[11]["seconds"]})
    run.publish(pilot / "manifest.json", manifest)
    result = run.merge(pilot, manifest)
    summary = pilot / "summary.json"
    run.publish(summary, result)
    run.project(tmp_path, False)
    assert run.read(tmp_path / "forecast.json")["projection"] == {"cost": 1.0}
    path = next(iter(paths))
    saved = path.read_bytes()
    path.unlink()
    with pytest.raises(ValueError, match="missing checkpoint"):
        run.project(tmp_path, verify)
    path.write_bytes(saved + b" ")
    with pytest.raises(ValueError, match="corrupt"):
        run.project(tmp_path, verify)
    path.write_bytes(saved)
    result["forecast_inputs"]["11"]["seconds"] = 2.0
    summary.unlink()
    run.publish(summary, result)
    with pytest.raises(ValueError, match=r"summary\.json mismatch"):
        run.project(tmp_path, verify)


def test_stopped_prefix_and_discrepancy_denominators():
    from tests.diagnostics.x315_safety.aggregate import stopped_readings

    prefix = {"guarded": _fit(), "20": _fit()}
    identity = {"guarded": _fit()}
    diagnosis = {"guarded": _fit(), "20": {"errors": ["failed"]}}
    out = stopped_readings(12, [prefix] * 20 + [identity] * 379 + [diagnosis])["ate"]
    assert out["20"]["planned"] == 20
    assert out["20"]["share_planned"] == 1.0
    assert out["20_discrepancy"]["attempted"] == 1
    assert out["20_discrepancy"]["successful"] == 0
    assert out["20_discrepancy"]["share_planned"] is None
    assert out["20_full_baseline"]["share_planned"] == 399 / 400
    assert out["20_full_baseline"]["planned"] == 400


@pytest.mark.parametrize("early", [False, True])
def test_live_discrepancy_refit(monkeypatch, tmp_path, early):
    from tests.diagnostics.x315_safety import fits, run

    sample = object()
    calls = []
    monkeypatch.setattr(fits, "sample", lambda *a: sample)
    monkeypatch.setattr(fits.np.random, "default_rng", lambda ss: None)

    def fake(drawn, seed, version, stable, row):
        assert drawn is sample and seed == 777
        calls.append(version)
        if early and version == "guarded":
            raise ValueError("early fit failure")
        row.update(_fit())
        if version == "M1":
            row["calls"] = 0
            del row["targets"]["ey0"]
            row["targets"]["ate"]["center"] += 0.1

    monkeypatch.setattr(fits, "_one", fake)
    path = tmp_path / "key.json"
    key = {"law": 11, "index": 20, "phase": 3, "seeds": {"data": [0], "fit": 777}}
    run.worker((path, key))
    assert calls == ["guarded", "M1", "20"]
    result = run.checkpoint(path, key)
    draw = result["draw"]
    reason = "early fit failure" if early else "changed center"
    assert reason in result["error"] == draw["20"]["diagnostic_for"]
    assert not draw["20"]["errors"]
    with pytest.raises(ValueError, match="unexpected fit"):
        records.validate(11, 20, draw)
    with pytest.raises(ValueError, match="unexpected fit"):
        records.discrepancy(11, 20, {k: v for k, v in draw.items() if k != "20"})
    if not early:
        draw["M1"]["targets"]["ate"]["center"] = draw["guarded"]["targets"]["ate"]["center"]
        with pytest.raises(ValueError, match="unexpected fit"):
            records.discrepancy(11, 20, draw)


@pytest.mark.parametrize("invalid", ["guarded", "M1", "20"])
def test_nonfinite_fit_recovery(monkeypatch, tmp_path, invalid):
    from tests.diagnostics.x315_safety import fits, run

    calls = []
    monkeypatch.setattr(fits, "sample", lambda *a: object())
    monkeypatch.setattr(fits.np.random, "default_rng", lambda ss: None)

    def fake(drawn, seed, version, stable, row):
        calls.append(version)
        row.update(_fit())
        if version == "M1":
            row["calls"] = 0
            del row["targets"]["ey0"]
            if invalid == "20":
                row["targets"]["ate"]["center"] += 0.1
        if version == invalid:
            row["targets"]["ate"]["center"] = float("nan")

    monkeypatch.setattr(fits, "_one", fake)
    path = tmp_path / "key.json"
    key = {"law": 11, "index": 23, "phase": 3, "seeds": {"data": [0], "fit": 777}}
    run.worker((path, key))
    assert calls == ["guarded", "M1", "20"]
    recovered = run.checkpoint(path, key)
    draw = recovered["draw"]
    assert set(draw) == set(calls)
    assert "invalid JSON fit" in draw[invalid]["errors"][0]
    reason = "changed center" if invalid == "20" else f"{invalid}: invalid JSON fit"
    assert reason in recovered["error"] == draw["20"]["diagnostic_for"]
    draw["20"]["diagnostic_for"] = "lost"
    with pytest.raises(ValueError, match="diagnostic reason"):
        records.discrepancy(11, 23, draw)


def test_first_error_uses_fit_order_after_checkpoint(monkeypatch, tmp_path):
    from tests.diagnostics.x315_safety import fits, run

    calls = []
    monkeypatch.setattr(fits, "sample", lambda *a: object())
    monkeypatch.setattr(fits.np.random, "default_rng", lambda ss: None)

    def fake(drawn, seed, version, stable, row):
        calls.append(version)
        if version != "20":
            raise ValueError("failure in " + version)
        row.update(_fit())

    monkeypatch.setattr(fits, "_one", fake)
    path = tmp_path / "key.json"
    key = {"law": 11, "index": 21, "phase": 3, "seeds": {"data": [0], "fit": 777}}
    run.worker((path, key))
    assert calls == ["guarded", "M1", "20"]
    result = run.checkpoint(path, key)
    draw = result["draw"]
    assert (
        result["error"] == draw["20"]["diagnostic_for"] == "guarded: ValueError: failure in guarded"
    )
    assert draw["M1"]["errors"] == ["ValueError: failure in M1"]
    assert records.discrepancy(11, 21, draw) == result["error"]


def test_reduced_fit_collision_audit(monkeypatch):
    # Synthetic stream space only. The first retry would steal the second
    # key, another repeats a reservation, and the third key repeats the second.
    monkeypatch.setattr(seeds, "ROOT", 8)
    monkeypatch.setattr(seeds, "LAWS", (11,))
    monkeypatch.setattr(seeds, "DRAWS", {1: 1, 3: 4})
    monkeypatch.setattr(seeds, "_external", lambda: ({"study": {71}}, set()))
    monkeypatch.setattr(seeds, "_state", repr)

    def fake(key):
        root, phase, law, j, purpose, *retry = key
        assert root == 8 and law == 11 and purpose == 2
        if phase == 1:
            return 70
        return {1: [71, 72, 70, 73], 2: [72], 3: [72, 73, 74], 4: [75]}[j][retry[0] if retry else 0]

    monkeypatch.setattr(seeds, "_reduce", fake)
    assignments, audit = seeds._schedule.__wrapped__(3)
    assert list(assignments) == [(11, i) for i in range(4)]
    assert [r["fit"] for r in assignments.values()] == [73, 72, 74, 75]
    assert [r["fit_attempt"] for r in assignments.values()] == [3, 0, 2, 0]
    assert [r["reason"] for r in assignments[11, 0]["rejected"]] == [
        "reserved",
        "protected",
        "reserved",
    ]
    assert assignments[11, 0]["fit_words"] == [8, 3, 11, 1, 2, 3]
    assert assignments[11, 1]["fit_words"] == assignments[11, 1]["original_fit_words"]
    assert audit["unique_states"] == audit["unique_keys"]
    assert audit["unique_fits"] == 5 and len(audit["repairs"]) == 2
    assert seeds._schedule.__wrapped__(3) == (assignments, audit)
    monkeypatch.setattr(seeds, "_external", lambda: ({"study": {71}}, {"73"}))
    with pytest.raises(ValueError, match="duplicate stream"):
        seeds._schedule.__wrapped__(3)


def test_original_smoke_tree_and_manifest(monkeypatch):
    from tests.diagnostics.x315_safety import run

    source = {"commit": "new", "source_sha256": "newhash", "threads": {"OMP": "1"}}
    monkeypatch.setattr(run, "SMOKE_SOURCE", run.digest("tree"))
    monkeypatch.setattr(run, "provenance", lambda: source)
    monkeypatch.setattr(run, "check_design", lambda: {"fixture": True})
    changes = list(run.REPAIR_PATHS)
    monkeypatch.setattr(
        run, "git", lambda cmd, *args: "tree" if cmd == "ls-tree" else "\n".join(changes)
    )
    assert run.smoke_source(source)["commit"] == run.SMOKE_COMMIT
    with pytest.raises(ValueError, match="pinned smoke manifest"):
        run.metadata(1)
    for path in (
        "src/cleverly/production.py",
        "tests/studies/law.py",
        "tests/diagnostics/x315_safety/fits.py",
    ):
        changes.append(path)
        with pytest.raises(ValueError, match="non-seed"):
            run.smoke_source(source)
        changes.pop()


@pytest.mark.parametrize("collision", ["LATENT_STREAM", "OUTCOME_STREAM"])
def test_cmc_child_state_collision(monkeypatch, collision):
    from types import SimpleNamespace

    monkeypatch.setattr(seeds, "ROOT", 8)
    monkeypatch.setattr(seeds, "LAWS", (11,))
    monkeypatch.setattr(seeds, "DRAWS", {1: 1, 3: 1})
    monkeypatch.setattr(seeds.prior, "DRAWS", {})
    monkeypatch.setattr(seeds.sparse, "CELLS", ())
    cell = SimpleNamespace(name="fixture", estimands=(), kind="ltmle", R=1)
    monkeypatch.setattr(seeds.cmc, "CELLS", (cell,))
    law_seed = SimpleNamespace(generate_state=lambda n: [222])
    monkeypatch.setattr(seeds.cmc, "replicate_seeds", lambda name, i: ("fixture", law_seed, None))
    monkeypatch.setattr(seeds, "_state", repr)
    monkeypatch.setattr(seeds, "_fingerprint", repr)
    monkeypatch.setattr(seeds, "_reduce", lambda key: 200 + key[1])
    indices = []

    def fake_child(value, index):
        assert value == 222
        indices.append(index)
        return [8, 3, 11, 1, 1] if index == getattr(seeds.longitudinal, collision) else "other"

    monkeypatch.setattr(seeds.longitudinal, "child_stream", fake_child)
    with pytest.raises(ValueError, match="duplicate stream"):
        seeds._schedule.__wrapped__(3)
    assert indices == [seeds.longitudinal.LATENT_STREAM, seeds.longitudinal.OUTCOME_STREAM]
