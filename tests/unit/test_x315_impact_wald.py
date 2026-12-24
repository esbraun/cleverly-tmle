"""Fixed synthetic Wald ledgers. No samples, fits or canonical reads."""

import json
from collections import Counter

import pytest

from tests.diagnostics.x315_impact.interface import Key, Pair
from tests.diagnostics.x315_impact.wald import build
from tests.diagnostics.x315_impact.wald_reader import (
    H1,
    OWNER,
    POOL,
    SWAP,
    adjacent,
    endpoints,
    project,
    verdict,
)
from tests.studies import asymmetric_wald_properties as asym
from tests.studies import small_sample_wald_properties as small


def census(adapter):
    return {
        "treated": {g: [159] * adapter.size for g in adapter.groups},
        "n": 2000,
        "seed": adapter.seed,
        "minimum": 160,
    }


def test_all_ids_required_even_beyond_short_pair_range():
    probe = build("asymmetric_wald")
    counts = census(probe)
    counts["treated"]["d2"][-1] = 1841
    probe.configure(counts)
    probe.decisions = {"historical": False}
    probe.original = {"fired": True}
    assert list(probe.rounds()) == []
    result = probe.summarize(())
    assert result["exact"] and not result["passed"]["historical"]
    assert result["forced_zero"] == {"d2": 4000, H1: 4000}
    counts["treated"]["d2"].pop()
    with pytest.raises(ValueError, match="incomplete"):
        probe.configure(counts)


def test_masks_and_route_order_at_both_inclusive_thresholds():
    probe = build("asymmetric_wald")
    counts = census(probe)
    for series in counts["treated"].values():
        series[199] = 160
        series[200] = 1840
        series[2199] = 1840
    probe.configure(counts)
    (group,) = probe.rounds()
    assert [(k.route, k.replicate) for k in group] == [
        ("d2", 199),
        ("d2", 2199),
        (H1, 199),
        (H1, 2199),
    ]
    assert len({k.payload["sample_seed"] for k in group}) == 4
    with pytest.raises(ValueError, match="incomplete"):
        probe.summarize((Pair(group[0], {}, {}),))


def test_split_limits_fill_losses_keep_shown_and_pool_discordances():
    first = Counter({"hit+": 181, "hit-": 7, "below+": 5, "withheld-": 5, "lost": 2})
    second = Counter({"hit+": 184, "hit-": 6, "above+": 7, "lost": 3})
    limits = endpoints(asym, OWNER, [first, second])
    assert limits["lower_leg_ci_lower"]["value"] == asym._interval(188, 200)[0]
    assert limits["leg_shown_ci_upper"]["value"] == asym._interval(188, 193)[1]
    assert limits["below_ci_lower"]["value"] == asym.tail_lower(10, 395)
    assert limits["above_ci_lower"]["value"] == asym.tail_lower(12, 395)
    assert limits["gain_lower"]["value"] == asym.gain_lower(13, 17)
    assert endpoints(asym, POOL, [first, second])["gain_lower"]["value"] == asym.gain_lower(12, 13)
    witness = endpoints(asym, SWAP, [first, second])
    assert witness["below_ci_lower"]["value"] == asym.tail_lower(5, 390)
    assert not verdict(SWAP, witness)
    assert verdict(SWAP, endpoints(asym, SWAP, [Counter({"below-": 200}), second]))


def test_zero_discordance_unresolved_and_adjacent_counts_preserve_phase():
    anchor = Counter({"hit+": 1900, "hit-": 100})
    phase = ["hit+"] * 200
    result = project(asym, OWNER, [anchor, anchor], [phase, phase], [phase, phase])
    assert result["translated"]["gain_lower"]["value"] is None and result["review"]
    assert endpoints(asym, OWNER, [Counter({"lost": 1})])["gain_lower"]["value"] is None
    assert result["phases"][0]["switches"]["hits_up"]["interval"][1] > 0
    json.dumps(result, allow_nan=False)
    cases = adjacent(anchor, Counter({"hit+": 240}), Counter({"hit+": 239, "below-": 1}))
    assert sorted(c["below-"] for c in cases) == [8, 9]
    assert all(c.total() == 2000 for c in cases)


def test_forced_zeros_reenter_denominator_without_claiming_full_exclusion():
    probe = build("small_sample_wald")
    counts = census(probe)
    counts["treated"][H1][3] = counts["treated"][H1][1999] = 160
    probe.configure(counts)
    probe.history = {cell: dict.fromkeys(range(240), "hit+") for cell in probe.cells}
    probe.registered = {cell: [Counter({"hit+": 1900, "below-": 100})] for cell in probe.cells}
    probe.decisions = dict.fromkeys(probe.cells, True)
    ((key,),) = probe.rounds()
    before = {"states": dict.fromkeys(probe.cells, "hit+"), "support": {}}
    head = {"states": {**before["states"], OWNER: "below-"}, "support": {}}
    report = probe.summarize((Pair(key, before, head),))
    assert report["count_eligible"][H1] == 2 and not report["exact"]
    assert report["attempts_per_phase"] == 240
    cell = report["cells"][OWNER]
    assert cell["phases"][0]["switches"]["hits_down"]["count"] == 1
    assert cell["head"]["lower_leg_ci_lower"]["value"] == small._interval(239, 240)[0]
    json.dumps(report, allow_nan=False)


def test_promotion_and_changed_fit_loss_stop():
    probe = build("small_sample_wald")
    k = Key(H1, 0, {})

    def result(label, available):
        return {
            "support": {
                "ate": {
                    "point": 1.0,
                    "label": label,
                    "status": "same",
                    "inference_available": available,
                }
            }
        }

    old = result("experimental", True)
    new = result("supported", True)
    with pytest.raises(ValueError, match="promotion"):
        probe.check(Pair(k, old, new))
    probe.check(Pair(k, new, old))
    with pytest.raises(ValueError, match="promotion"):
        probe.check(Pair(k, result("experimental", False), old))
    with pytest.raises(ValueError, match="failure"):
        probe.check(Pair(k, old, {"failure": {"reason": "bad fit"}}))


def test_source_sizes_include_fixed_d1_and_mutation():
    probe = build("asymmetric_wald")
    assert probe.source_size("d1_ate") == 3000
    assert probe.source_size("d2_ate__logit_t_control") == probe.source_size(SWAP) == 2000


def test_single_recordable_loss_reaches_phase_and_bound(monkeypatch):
    import pandas as pd

    from tests.studies.evidence import replication

    probe = build("small_sample_wald")
    counts = census(probe)
    counts["treated"][H1][3] = 160
    probe.configure(counts)
    ((key,),) = probe.rounds()
    monkeypatch.setattr(small, "_draw", lambda *_: pd.DataFrame({"A": [1] * 160 + [0] * 1840}))

    def fail(*args):
        raise FloatingPointError("synthetic loss")

    monkeypatch.setattr(small, "_replicate", fail)
    value = probe.evaluate(key)
    assert value["failure"]["replicates"] == "3"
    probe.history = {cell: dict.fromkeys(range(240), "hit+") for cell in probe.cells}
    probe.registered = {cell: [Counter({"hit+": 1900, "below-": 100})] for cell in probe.cells}
    probe.decisions = dict.fromkeys(probe.cells, True)
    pair = Pair(key, value, value)
    report = probe.summarize((pair,))
    assert report["losses"][H1] == {"lost": 1, "attempted": 240, "allowed": 2}
    assert report["cells"][OWNER]["phases"][0]["head"]["lost"] == 1
    with pytest.raises(ValueError, match="exceed"):
        probe.loss_counts((pair,), 99)
    with pytest.raises(replication.SystematicFailure):
        probe.loss_counts(tuple(Pair(Key(H1, i, {}), value, value) for i in range(20)), 240)
