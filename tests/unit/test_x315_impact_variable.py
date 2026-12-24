"""Fixed X315 max-T ledger checks. No study draws or model fits."""

import pandas as pd
import pytest

from tests.diagnostics.x315_impact.property_reader import PropertyReader, _read
from tests.studies import variable_importance as vi
from tests.studies import variable_importance_properties as vp


def test_exact_boundaries_match_registered_reader():
    reader = PropertyReader(vp, vp_cells())
    frame = reader.frame.copy()
    for i, row in frame.iterrows():
        if row.role == "diagnostic":
            continue
        if row.property == vi.POWER:
            low = high = 0.8
        elif row.property == vi.FWER_CALIBRATION:
            low, high = vp.cell_alpha(row.cell) * 0.5, vp.ceiling(row.cell)
        else:
            low = high = vp.ceiling(row.cell)
        frame.loc[i, ["rejection_ci_lower", "rejection_ci_upper"]] = [low, high]
    vp.multiplicity_verdicts(frame)
    decisions = _read(vp, frame)
    for _, row in frame.iterrows():
        key = row.property, row.cell
        if row.role == "diagnostic":
            assert key not in decisions
        else:
            assert decisions[key]["passed"] == row.passed == (row.role == "positive")


def vp_cells():
    return [
        (family, cell)
        for law in vi.GATED_LAWS
        for family, cell, role in vi.law_cells(law, "in_sample")
        if role != vi.DIAGNOSTIC and family != vi.CALIBRATION
    ]


def test_joint_error_rate_switch_projected_at_original_size():
    key = vi.FWER_CALIBRATION, "independent_null__in_sample__alpha05"
    reader = PropertyReader(vp, [key])
    frame = pd.DataFrame(
        [
            vp._row(
                *key,
                "positive",
                replicate=i,
                requested=12000,
                truth=0.05,
                estimate=(i + 1) / 10,
                rejected=False,
            )
            for i in range(10)
        ]
    )
    head = frame.copy()
    head.loc[0, ["rejected", "estimate"]] = [1, 0.01]
    summary = reader.summarize(frame, head)
    name = "/".join(key)
    switches = summary["switches"][name]["rejected"]
    assert switches["transitions"]["0->1"]["hits"] == 1
    assert switches["transitions"]["1->0"]["interval"]["high"] > 0
    assert switches["adjacent"][0]["shown"]["hits"] == 499 + 1200
    cell = summary["cells"][name]
    assert cell["projected"]["rejection_rate"] == pytest.approx(499 / 12000 + 0.1)
    assert cell["corrected_projection"]["passed"] is False


def test_schedule_and_gated_membership():
    from tests.diagnostics.x315_impact.variable import build

    adapter = build("variable_importance")
    anchors = adapter.anchors()
    assert len(anchors["primary"]["cells"]) == 60
    expected = set(vp_cells()) | {
        (vi.CALIBRATION, f"{target}_in_sample__{arm}")
        for target in ("X1", "X5")
        for arm in ("correctly_specified", "noise_control", "shrunken_se_control")
    }
    assert len(expected) == 37 and expected == adapter.reader.cells
    assert sum(cell.endswith("X4__one_sided") for _, cell in expected) == 2
    assert (vi.POWER, "independent_mixed__in_sample__Z2") in expected
    assert (vi.POWER, "independent_mixed__in_sample__Z1") not in expected
    rounds = list(adapter.rounds())
    assert len(rounds) == 200
    for i, keys in enumerate(rounds):
        assert len(keys) == 10 and all(key.replicate == i for key in keys)
        for law, primary, prop in zip(vi.GATED_LAWS, keys[:5], keys[5:], strict=True):
            assert primary.route == f"primary/{law}__in_sample"
            assert prop.route == f"property/{law}"
            assert primary.payload["sample_seed"] != prop.payload["sample_seed"] == vp.seed(law, i)
            assert prop.payload["requested"] == 12000
            assert prop.payload["witness"] == (law == vi.WITNESS_LAW)


def test_loss_keeps_whole_draw_and_derived_controls(monkeypatch):
    from tests.diagnostics.x315_impact.variable import _moving, _property_fit, _property_key

    def broken(*args):
        raise FloatingPointError("synthetic failure")

    key = _property_key(vi.WITNESS_LAW, 13)
    monkeypatch.setattr(vp, "fit_replication", broken)
    lost = _property_fit(key, pd.DataFrame())
    assert lost["failure"]["replicates"] == "13"
    assert all(r["failure"] and r["replicate"] == 13 for r in lost["rows"])
    assert len(lost["rows"]) == len(_moving(vi.WITNESS_LAW)) == 13
    assert "interval_calibration/X5_in_sample__noise_control" in lost["failure"]["scenarios"]
    assert "interval_calibration/X5_cross_fitted__noise_control" in lost["registered_failure_unit"]


def test_fixed_family_and_support(monkeypatch):
    from types import SimpleNamespace as NS

    import numpy as np

    from tests.diagnostics.x315_impact.checkpoint import decode, encode
    from tests.diagnostics.x315_impact.interface import Pair
    from tests.diagnostics.x315_impact.variable import build

    class Family(list):
        multiplier_draws = 10000
        multiplier_seed = 0
        error_rate = "fwer"
        adjustment_support = NS(label="supported")
        correlation = np.eye(12)

    e = NS(
        psi=0.0,
        std_error=0.1,
        plugin_std_error=0.1,
        plugin_interval=(-0.2, 0.2),
        pvalue=1.0,
        residual_margin=0.0,
        supplies_inference=True,
        inference="standard",
        support=NS(label="supported"),
        influence_curve=np.zeros(vi.N),
        wald_test=lambda: NS(statistic=0.0),
    )
    family = Family(
        NS(
            candidate=name.split(":")[0],
            parameter="ate" if ":" not in name else f"ate[{name[-1]}.0 vs 0.0]",
            estimate=e,
            adjusted_pvalue=1.0,
        )
        for name in vi.ESTIMANDS
    )
    frame = pd.DataFrame({"fixed": [1, 2]})
    monkeypatch.setattr(vi, "truths", lambda *a, **k: dict.fromkeys(vi.ESTIMANDS, 0.0))
    monkeypatch.setattr(vi, "exact_covariance", lambda law: np.eye(12))
    monkeypatch.setattr(vi, "_draw", lambda key: (frame, vi.truths()))
    monkeypatch.setattr(vp, "_draw", lambda key: frame)
    monkeypatch.setattr(vi, "fit", lambda *a, **k: family)
    monkeypatch.setattr(vi, "independent_max_t", lambda result: np.ones(12))
    monkeypatch.setattr(vp, "null_draws", lambda result: np.zeros((2, 12)))
    monkeypatch.setattr(vp.property_verdicts, "indexed_noise", lambda *a, **k: np.zeros(1))
    adapter = build("variable_importance")
    adapter.anchors()
    pairs = []
    for key in next(adapter.rounds()):
        value = decode(encode(adapter.evaluate(key)))
        assert len(value["records"]) == (2 if key.payload.get("witness") else 1)
        pairs.append(Pair(key, value, decode(encode(value))))
    result = decode(encode(adapter.summarize(tuple(pairs))))
    assert result["properties"]["status"] == "inconclusive"
    assert len(result["properties"]["switches"]) == 37
    assert not result["review_required"]
    assert all(entry["carry"] for entry in result["folded"].values())
    assert result["support"]["property/independent_null"]["family"]["supported"]["before"] == 1
    for pair in (pairs[0], pairs[-1]):
        for label in ("family", "Z:1"):
            pair.before["support"][label]["label"] = "experimental"
            with pytest.raises(ValueError, match="support promotion"):
                adapter.check(pair)
            pair.before["support"][label]["label"] = "supported"


def test_all_moving_cells_recover_original_decisions_at_zero_shift(monkeypatch):
    import numpy as np

    from tests.diagnostics.x315_impact.variable import build
    from tests.studies.evidence import properties as prop

    def fixed_ratios(groups, **kwargs):
        return [{"se_ratio": np.array([0.97, 0.99, 1.01])} for _ in groups]

    monkeypatch.setattr(prop, "ratio_draws_each", fixed_ratios)
    reader = build("variable_importance").reader
    anchors = reader.anchors()["cells"]
    rows = pd.DataFrame(
        [
            vp._row(
                family,
                cell,
                reader.rows.loc[(family, cell), "role"],
                replicate=i,
                requested=12000,
                truth=0.05,
                estimate=(i + 1) / 10,
                covered=i != 0,
                rejected=i == 1,
            )
            for family, cell in sorted(reader.cells)
            for i in range(8)
        ]
    )
    out = reader.summarize(rows, rows)
    assert out["status"] == "projected"
    assert len(out["smooth_shift_intervals"]) == 6
    for name, report in out["cells"].items():
        assert report["decision"] == anchors[name]["decision"]
        assert report["corrected_projection"]["property_passed"]


@pytest.mark.parametrize("old,new", [([], [1]), ([1], [1]), ([0], [1])])
def test_joint_loss_projection_without_smooth_reading(old, new):
    from tests.diagnostics.x315_impact.variable import _folded_losses, _moving

    law = "independent_null"
    key = _moving(law)[0]
    reader = PropertyReader(vp, [key])
    frame = pd.DataFrame(
        [
            vp._row(
                *key,
                "positive",
                replicate=i,
                requested=12000,
                truth=0.05,
                estimate=(i + 1) / 10,
                rejected=False,
            )
            for i in range(2)
        ]
    )
    out = reader.summarize(
        frame.assign(failure=frame.replicate.isin(old)),
        frame.assign(failure=frame.replicate.isin(new)),
    )
    folded = _folded_losses({law: {"before": old, "head": new}}, out)[law]
    assert folded["carry"] == (old == new)
    assert bool(folded["review"]) == (old != new)
    member = folded["cells"][0] + "/passed"
    if not old:
        (case,) = folded["loss"]["adjacent"]
        assert (case["lost"], case["slack"]) == (6000, -5880)
        assert folded["loss_bound_passed"] is False
        assert "/".join(key) + "/passed" in out["projected_failures"]
        assert member in out["projected_failures"]
    else:
        assert (member in out["unresolved"]) == (old != new)
        assert not out["projected_failures"]
