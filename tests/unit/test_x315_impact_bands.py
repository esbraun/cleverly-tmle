"""Only fixed hand-written indicators, committed tables and declared payloads."""

import copy

import numpy as np
import pytest

from tests.diagnostics.x315_impact import bands
from tests.diagnostics.x315_impact.bands_reader import _clauses
from tests.diagnostics.x315_impact.checkpoint import decode, encode
from tests.diagnostics.x315_impact.interface import Pair
from tests.studies.evidence import properties


@pytest.mark.parametrize(
    ("name", "seeds", "requested"),
    [
        ("default_bands", [3778882074, 828158318, 4260722991], 2400),
        ("band_t_reference", [474429698], 5600),
        ("adaptive_tmle_trial", [1773302576], 2800),
    ],
)
def test_schedule_and_readers(name, seeds, requested):
    probe = bands.build(name)
    anchors = decode(encode(probe.anchors()))
    rounds = list(probe.rounds())
    assert len(rounds) == 240
    assert [k.payload["sample_seed"] for k in rounds[0]] == seeds
    assert all(
        k.replicate == i and k.payload["requested"] == requested
        for i, group in enumerate(rounds)
        for k in group
    )
    assert all(c["passed"] for c in anchors["cells"].values())
    if probe.trial:
        assert rounds[0][0].payload["fit_seed"] == 2776369207
        assert anchors["cells"][bands.K1]["coverage_ci_upper"] == 0.8632147683247345
    if probe.t:
        assert len(anchors["cells"]) == 7
        assert anchors["cells"]["ordinary_binary__normal_reference_control"]["clauses"] == {}


def _fixed(probe, key):
    i = key.replicate
    outcome = {"sample": str(i), "fits": {}, "rows": [], "failure": None, "band": None}
    if probe.trial:
        outcome["rows"] = [
            {
                "scenario": bands.TRIAL,
                "cell": bands.K1,
                "covered": 0,
                "control_ci_lower": 1.0,
                "control_ci_upper": 2.0,
                "control_truth": 0.0,
            }
        ]
    else:
        for cell in key.payload["cells"]:
            role = probe.reference["cells"][cell]["role"]
            hit = int(i % 3 != 0 or role == "positive")
            outcome["rows"].append(
                {
                    "cell": cell,
                    "property": "simultaneous_coverage",
                    "role": role,
                    "replicate": i,
                    "n": key.payload["n"],
                    "requested_replicates": key.payload["requested"],
                    "failed_replicates": 0,
                    "truth": 0.0,
                    "estimate": 1.0 + i / 100,
                    "std_error": 2.4,
                    "covered": hit,
                    "rejected": 1 - hit,
                }
            )
    outcome["witness"] = i / 10
    return Pair(key, outcome, copy.deepcopy(outcome))


@pytest.mark.parametrize("name", list(bands.STUDIES))
def test_project_with_fixed_indicators(name, monkeypatch):
    def blocks(values, *, replicates, rng):
        assert replicates == 10000
        yield np.array([values])

    monkeypatch.setattr(properties, "bootstrap_draw_blocks", blocks)
    probe = bands.build(name)
    probe.anchors()
    tables = {}
    if not probe.trial:
        for route, s in probe.streams.items():
            names = [
                k
                for k in s[0].payload["cells"]
                if probe.reference["cells"][k]["role"] != "diagnostic"
            ]
            n = s[0].payload["requested"]
            hits = [round(probe.reference["cells"][k]["coverage"] * n) for k in names]
            # Deterministic nested patterns with the correct registered marginals.
            counts = {
                "1" * i + "0" * (len(names) - i): x - y
                for i, (x, y) in enumerate(zip([n, *hits], [*hits, 0], strict=True))
            }
            tables[route] = {"names": names, "counts": counts}
    probe.configure(tables)
    pairs = tuple(_fixed(probe, k) for group in list(probe.rounds())[:12] for k in group)
    out = decode(encode(probe.summarize(pairs)))
    assert out["joint_passed"]
    if probe.trial:
        for pair in pairs:
            pair.head["rows"][0].update(covered=1, control_ci_lower=-1.0)
        assert not probe.summarize(pairs)["joint_passed"]
        return
    assert not out["review"]
    for stream in out["streams"].values():
        assert stream["joint_counts"]["adjacent"][0]["passed"]
    lost = pairs[0]
    lost.head.update(
        rows=[],
        failure={
            "scenarios": ";".join(f"simultaneous_coverage/{c}" for c in lost.key.payload["cells"]),
            "group_id": "properties/example",
            "replicates": "0",
        },
    )
    out = decode(encode(probe.summarize(pairs)))
    stream = out["streams"][bands.ORDINARY]
    assert stream["head"]["accounting"]
    assert stream["head"]["lost"] == 1
    assert not stream["joint_passed"]
    item = stream["cells"][lost.key.payload["cells"][0]]
    assert item["switches"]["covered"]["overlap"] == 11
    assert item["switches"]["covered"]["transitions"]["1->-1"]["hits"] == 1
    assert item["switches"]["covered"]["transitions"]["-1->1"]["interval"]["high"] > 0


def test_strict_controls_and_promotion():
    assert not _clauses("control", {"coverage_ci_upper": 0.95})["coverage_ci_upper"]["passed"]
    assert not _clauses(bands.K1, {"coverage_ci_upper": 0.9})["coverage_ci_upper"]["passed"]
    probe = bands.build("adaptive_tmle_trial")
    pair = _fixed(probe, next(probe.rounds())[0])
    pair.head["fits"]["trial_only"] = {"support": "supported", "shown": True}
    with pytest.raises(ValueError, match="promotion"):
        probe.check(pair)


@pytest.mark.parametrize(
    ("name", "route", "sides"),
    [
        ("default_bands", "weighted", ("before",)),
        ("default_bands", "learned_weighted", ("head",)),
        ("band_t_reference", bands.ORDINARY, ("before", "head")),
        ("adaptive_tmle_trial", bands.TRIAL, ("before", "head")),
    ],
)
def test_systematic_prefix_blocks_on_replay_and_despite_220_later_successes(name, route, sides):
    probe = bands.build(name)
    probe.anchors()
    pairs = tuple(_fixed(probe, k) for group in probe.rounds() for k in group)
    prefix = [p for p in pairs if p.key.route == route][:20]
    for pair in prefix:
        for side in sides:
            getattr(pair, side).update(failure={"message": f"loss {pair.key.replicate}"}, rows=[])
    message = f"{sides[0]}: first 20 replicates of {route} failed.*loss 0"
    # Runtime replays all completed pairs after a restart. A partial first pass
    # must neither double count failures nor lose them on other streams.
    for pair in pairs[:10]:
        probe.check(pair)
    for pair in pairs:
        if pair is prefix[-1]:
            break
        probe.check(pair)
    with pytest.raises(bands.rep.SystematicFailure, match=message):
        probe.check(prefix[-1])
    with pytest.raises(bands.rep.SystematicFailure, match=message):
        probe.summarize(pairs)


def test_first_success_prevents_systematic_stop_even_with_twenty_later_losses():
    probe = bands.build("default_bands")
    probe.anchors()
    for group in list(probe.rounds())[:21]:
        for key in group:
            pair = _fixed(probe, key)
            if key.replicate:
                pair.before.update(failure={"message": "later loss"}, rows=[])
            probe.check(pair)
