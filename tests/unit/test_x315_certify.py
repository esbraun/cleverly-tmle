"""Synthetic prospective checks only. Never compute a pilot forecast in CI."""

import pytest

from tests.diagnostics.x315_precision import certify
from tests.diagnostics.x315_precision import certify_joint as cj
from tests.diagnostics.x315_precision import certify_power as cp


def test_only_one_vector_holds(monkeypatch):
    def success(R, m, r, changed, design):
        return 0.9 if changed and r == 4000 else 1.0

    monkeypatch.setattr(cj.cm, "success", success)
    thresholds = cj.thresholds({"V0": {21: 4000, 22: 6400}, "Vstar": {21: 4400, 22: 6400}})
    assert thresholds[21]["changed"]["b"] is None
    assert thresholds[21]["changed"]["crossings"]["Vstar"]["first"] == 50000
    assert thresholds[21]["cells"]["b"] == 50000
    assert thresholds[22]["changed"]["b"] == 50000


def test_shared_counts_execution_once():
    def reading(p):
        return {"success": p, "failure": 1 - p}

    combined = cj.combine({21: {"a": reading(0.99), "b": reading(0.98)}, 22: {"c": reading(0.96)}})
    assert combined["joint"] == pytest.approx(0.97 * 0.96)
    assert combined["after_execution"]["1e-06"] == pytest.approx(
        0.97 * 0.96 - 1e-8 - 156004 * 1.001e-6
    )
    assert combined["after_execution"]["0.0001"] == 0


def test_renewal_crossing(monkeypatch):
    monkeypatch.setattr(cj.cm, "success", lambda R, m, r, changed, design: m / R)
    row = {"exposures": 100, "known": 1e-7, "model": {cj.fs.REFERENCE: 1}}
    factors = dict.fromkeys(cj.qs.AMENDED, 1.0)
    rows = [{**row, "model": factors, "floor": factors}] * 5 + [row] * 4
    base = {21: {"a/cells": 50000}, 22: {"b/changed": 50000}}

    def good(t):
        return cj.renewal(rows, base, t)["clears"]

    found = cj.cm.crossing(0, 10000, good, bool)
    assert not good(0)
    assert 0 < found["first"] < 10000
    assert not good(found["first"] - 1) and good(found["first"])
    result = cj.renewal(rows, base, 10000)
    assert len(result["products"]) == 8
    assert result["b"][22]["b/changed"] == 96000
    factors["envelope_finite"] = 0.8
    assert not good(10000)


def test_uncertainty_and_empty_direction():
    empty = cp.intervals(41, 0, 0)
    assert empty["direction"] is None and empty["signed"][0] < 0 < empty["signed"][1]
    left = cp.intervals(41, 2, 1)
    right = cp.intervals(41, 1, 2)
    assert left["se"] == right["se"]
    assert left["signed"][0] == -right["signed"][1]


def test_immutable_certificate(tmp_path, monkeypatch):
    archive = tmp_path / "archive"
    audit = tmp_path / "audit.json"
    output = tmp_path / "report.json"
    monkeypatch.setattr(certify, "git", lambda *args: "")

    def verify(a, path, verify_only):
        assert a == archive and path == audit and verify_only
        return {"status": "hold"}

    monkeypatch.setattr(certify.audit, "execute", verify)
    monkeypatch.setattr(certify, "calculate", lambda x: x)
    with pytest.raises(ArithmeticError):
        certify.execute(archive, audit, output, True)
    certify.execute(archive, audit, output, False)
    assert certify.execute(archive, audit, output, True)["status"] == "hold"
    output.write_bytes(b"{}")
    with pytest.raises(KeyError):
        certify.execute(archive, audit, output, False)
    assert output.read_bytes() == b"{}"


def test_lock_and_hash():
    q = {"status": "unresolved"}
    with pytest.raises(ArithmeticError, match="locked"):
        certify.calculate({"qualification": q})
    q.update(
        status="frozen_for_review",
        frozen_vector=[1],
        selected={"passes_design": True, "sizes": [1]},
        original={"sizes": certify.qualify.V0},
        pilot_sha256="tampered",
    )
    with pytest.raises(ArithmeticError, match="digest"):
        certify.calculate({"qualification": q, "pilot_sha256": "tampered"})


def test_synthetic_joint(monkeypatch):
    for law in (21, 22):
        monkeypatch.setitem(cj.SIZES, law, 12)
    monkeypatch.setattr(cj.cm, "MINIMUM", 5)
    monkeypatch.setattr(cj.cm, "success", lambda *args: 1.0)
    factors = dict.fromkeys(cj.qs.AMENDED, 1.0)
    row = {
        "exposures": 10,
        "known": 1e-8,
        "model": {**factors, cj.fs.REFERENCE: 1.0},
        "floor": factors,
    }
    q = {
        "grid": {str(law): {"10": row} for law in cj.fs.LAWS},
        "pilot": {
            str(law): {
                f"{i}/{kind}": {"cells": [400 - i, 0, 0, 0]}
                for i in range(n)
                for kind in (("cells", "changed") if i < 2 else ("cells",))
            }
            for law, n in [(21, 5), (22, 2)]
        },
    }
    vectors = {name: dict.fromkeys(cj.fs.LAWS, 10) for name in ("V0", "Vstar")}
    result = certify.canonical(cj.joint(q, vectors))
    assert result["renewal"]["first"] == 0
    assert result["conditional_clearance"] is False
    assert result["intersection"] == result["holds"]
    assert result["holds"]["precision"]["predictive"]["count_miss"] > 0
    assert result["holds"]["models"]["fixed"]["joint"] == 0
    q["pilot"]["21"].pop("1/changed")
    with pytest.raises(ArithmeticError, match="inventory"):
        cj.joint(q, vectors)


def test_adverse_signed_direct(monkeypatch):
    from itertools import product
    from math import prod

    monkeypatch.setattr(cj.cm, "gate", lambda r: 1)
    curve = cj.cm.conditional(5, 1.0, (0.1, 0.2), False)
    # Supply a permissive coverage cutoff to isolate the signed calculation.
    monkeypatch.setattr(cj.cm.fm, "cutoffs", lambda r: 0)
    assert curve[5] == 0
    curve = cj.cm.conditional(5, 1.0, (0.1, 0.2), False)
    law = {-1: 0.2, 0: 0.7, 1: 0.1}
    expected = sum(prod(law[x] for x in path) for path in product(law, repeat=5) if sum(path) <= 0)
    assert curve[5] == pytest.approx(expected)
