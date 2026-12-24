"""Closed-form planning checks and handwritten result mutations. No fits or sampling."""

from __future__ import annotations

import math
from copy import deepcopy
from pathlib import Path

import numpy as np
import pytest

from tests.diagnostics.x315_block_noise import analysis, records, run, seeds
from tests.diagnostics.x315_block_noise.records import MULTI, OVB, PRIMARY, Record


def test_stream_schedule_and_planning() -> None:
    seeds.check_schedule()
    assert (seeds.keys(1)[-1], seeds.keys(2)[-1]) == ((5, 1), (5, 159))
    assert seeds.seeds(1, 1, 0) == {
        role: int(np.random.SeedSequence([315202612, 1, 1, 1, i]).generate_state(1)[0])
        for i, role in enumerate(("data", "fit", "resampling", "transfer"), 1)
    }
    assert "transfer" not in seeds.seeds(2, 2, 0)
    plan = analysis.sizing()
    assert plan == pytest.approx(
        {
            "critical": 2.350029098,
            "power": 0.968128813,
            "mechanism_lower": 0.936257626,
            "numeric_miss": 8.87980932e-13,
            "change_miss": 3.93147987e-8,
            "sign_miss": 3.16712418e-5,
            "progression_lower": 0.935877099,
        },
        rel=1e-6,
        abs=1e-19,
    )
    assert plan["progression_lower"] > 0.90
    assert analysis.sizing(availability=0.95)["progression_lower"] == pytest.approx(0.901466928)
    sensitive = analysis.sizing(0.08, 0.95, 0.04)
    assert sensitive["power"] == pytest.approx(0.790732243)
    assert sensitive["progression_lower"] == pytest.approx(0.530855066)


def _reading(log_se: float, target: str = "ate") -> Record:
    return {
        "estimate": 0.5,
        "truth": 0.5,
        "lower": 0.0,
        "upper": 2.0,
        "inference_scale": "log" if target.startswith(("rr", "or")) else "identity",
        "natural_estimate": math.exp(0.5),
        "natural_truth": math.exp(0.5),
        "se": math.exp(log_se),
        "pre_se": math.exp(log_se),
        "multiplier": 1.0,
        "critical": 1.96,
        "refusal": None,
        "supported": True,
        "status": "ok",
        "coverage": True,
    }


def _fit(route: str, sign: int = 1, smoke: bool = False) -> Record:
    shifts = {"20": 0.02 + 0.01 * sign, "override20": 0.02 + 0.01 * sign, "80": 0.01, "q20": 0.01}
    n = 3 if route == MULTI else 2
    names = [f"mean:{i}" for i in range(n)] + [
        f"pair:{i}:{j}" for i in range(n) for j in range(n) if i != j
    ]
    fits: Record = {}
    for version in records.versions(route, smoke):
        fits[version] = {
            "branch": "20" if version == "override20" else version.lstrip("pq"),
            "diagnostics": {"components": dict.fromkeys(names, 1)},
            "targets": {
                target: _reading(shifts.get(version, 0.0), target)
                for target in records.components(route)
            },
        }
    fits["guarded"]["diagnostics"].update(
        difference=dict.fromkeys(names, 0), support={"20": {}, "160": {}}
    )
    fits["guarded"].update(
        branch="160",
        reason="pooled",
        changed=sorted(set().union(*records.components(route).values())),
    )
    if route == PRIMARY:
        for k in ("20", "160"):
            fits[k]["selection"] = {"own": 0.2, "transfer": sign * 0.01}
    return fits


def test_ownership_and_trajectory() -> None:
    assert sum(map(len, records.OWNERS.values())) == 12
    assert records.components(MULTI)["rr[low vs high]"] == ("mean:1", "mean:0")
    assert records.components(MULTI)["or[medium vs high]"] == ("mean:2", "mean:0")
    assert records.components(OVB)["att_lower"] == ("pair:0:1",)
    assert records.components(OVB)["atc_upper"] == ("pair:1:0",)
    routes = {route: [_fit(route, 1), _fit(route, -1)] * 80 for route in records.OWNERS}
    result = analysis.summarize(routes)
    assert result["verdict"] == "development_only"
    assert len(result["owners"]) == 12
    assert result["mechanism"]["contrasts"]["frequency"]["mean"] == pytest.approx(0.02)
    assert result["selection"]["selection_witness"]["20"]
    primary = routes[PRIMARY]
    primary[0]["20"]["selection"]["transfer"] = 0.15
    assert analysis.summarize(routes)["verdict"] == "audit_required"
    primary[0]["guarded"]["changed"] = ["mean:1"]
    primary[1]["guarded"]["changed"] = ["mean:1"]
    assert analysis.summarize(routes)["verdict"] == "redesign"
    assert analysis.mechanism(primary)["pass"]
    primary[0]["p20"]["targets"]["ey0"] = _reading(0.05)
    assert not analysis.mechanism(primary)["pass"]
    with pytest.raises(ValueError, match="variance"):
        analysis.mechanism([primary[0]] * 160)
    with pytest.raises(ValueError, match="count"):
        analysis.mechanism(primary[:-1])


def test_guarded_relevance_boundaries_and_support() -> None:
    changed = _fit(OVB)
    fallback = deepcopy(changed)
    fallback["guarded"].update(
        branch="20", reason="veto", changed=[], targets=deepcopy(fallback["20"]["targets"])
    )
    target = "atc_lower"

    def check(n: int) -> Record:
        return analysis.screen([changed] * n + [fallback] * (160 - n), OVB, target)

    assert not check(0)["pass"]
    assert not check(79)["pass"]
    assert check(80)["pass"] and check(80)["numeric"]["zero"] == 80
    changed["guarded"]["changed"] = ["mean:1", "pair:0:1"]
    assert not check(160)["pass"]
    changed["guarded"]["changed"] = ["pair:1:0"]
    for version in ("20", "guarded", "160"):
        changed[version]["targets"][target]["supported"] = False
    assert check(160)["joint_support"] == {"n": 0, "empty": True}
    assert check(160)["pass"]
    refused = deepcopy(changed)
    for variant in refused.values():
        variant["targets"][target] = {
            **dict.fromkeys(("estimate", "coverage", "se", "pre_se", "multiplier", "critical")),
            "refusal": "declared",
            "supported": False,
        }
    records.validate(5, {OVB: refused}, False)
    for n in (143, 144):
        answer = analysis.screen([changed] * n + [refused] * (160 - n), OVB, target)
        assert answer["pass"] == (n == 144)
        assert answer["numeric"]["n"] == n
    del refused["guarded"]["targets"][target]
    with pytest.raises(ValueError, match="targets"):
        records.validate(5, {OVB: refused}, False)
    changed["20"]["targets"][target] = deepcopy(changed["guarded"]["targets"][target])
    assert not check(160)["pass"]
    changed["20"]["targets"][target] = _reading(-0.01)
    assert check(160)["numeric"]["negative"] == 160
    assert not check(160)["pass"]


def test_reading_mutations_and_fallback_substitution() -> None:
    fit = _fit(PRIMARY, smoke=True)

    def validate() -> None:
        records.validate(1, {PRIMARY: fit}, True)

    validate()
    for value in (0.0, -1.0, float("nan"), float("inf"), None):
        fit["q20"]["targets"]["ey0"]["se"] = value
        with pytest.raises(ValueError):
            validate()
    fit = _fit(PRIMARY, smoke=True)
    fit["guarded"].update(branch="20", reason="veto", changed=[])
    with pytest.raises(ValueError, match="branch parity"):
        validate()
    fit = _fit(PRIMARY, smoke=True)
    fit["override20"]["targets"]["rr"]["status"] = "refused"
    with pytest.raises(ValueError, match="smoke parity"):
        validate()
    fit = _fit(PRIMARY, smoke=True)
    fit["20"]["targets"]["ey0"]["supported"] = False
    with pytest.raises(ValueError, match="supported"):
        validate()
    fit = _fit(PRIMARY, smoke=True)
    fit["q20"]["targets"]["rr"]["inference_scale"] = "identity"
    with pytest.raises(ValueError, match="scale"):
        validate()
    del fit["p160"]
    with pytest.raises(ValueError, match="variants"):
        validate()


def test_canonical_checkpoint_and_complete_merge(tmp_path: Path) -> None:
    manifest = {"settings": {"phase": 1}, "commit": "pin"}

    def merge() -> Record:
        return run.merge(tmp_path, manifest)

    for law, rep in seeds.keys(1):
        key = run.identifier(manifest, law, rep)
        payload = {
            "key": key,
            "routes": {route: _fit(route, smoke=True) for route in records.ROUTES[law]},
            "core_seconds": 0.25,
        }
        path = tmp_path / f"draw-{law}-{rep + 1:03}.json"
        run.publish(path, payload)
        assert run.read(path) == payload
    result = merge()
    assert result["verdict"] == "smoke_only" and len(result["checkpoints"]) == 10
    with pytest.raises(FileExistsError):
        run.publish(path, payload)
    with pytest.raises(ValueError, match="mismatch"):
        run.merge(tmp_path, {**manifest, "commit": "new"})
    extra = tmp_path / "draw-5-003.json"
    extra.write_bytes(path.read_bytes())
    with pytest.raises(ValueError, match="unexpected"):
        merge()
    extra.unlink()
    path.write_bytes(path.read_bytes().replace(b'"replicate":2', b'"replicate":2,"replicate":2'))
    with pytest.raises(ValueError, match="corrupt"):
        merge()
    path.unlink()
    with pytest.raises(FileNotFoundError):
        merge()
    run.publish(path, {**payload, "key": run.identifier(manifest, 5, 0)})
    with pytest.raises(ValueError, match="mismatch"):
        merge()
