"""The design of ``msm-cumulative-bound``: its truths, its gates, its pilot and its run.

Each gate is shown a stream that passes and one that fails for the reason the gate names.  The study
itself is not run here.
"""

from __future__ import annotations

import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pandas as pd
import pytest
from scipy.stats import betabinom, binom

from cleverly.exceptions import DataError
from tests.canonical import property_smoke
from tests.studies import _msm_cumulative_bound_law as law
from tests.studies import canonical_msm_cumulative_bound as declared
from tests.studies import msm_cumulative_bound as study
from tests.studies import msm_cumulative_bound_pilot as pilot
from tests.studies import msm_cumulative_bound_properties as properties
from tests.studies.evidence.manifest import read_row_columns
from tests.unit.test_study_provenance import _required_from


def test_truth() -> None:
    for key in law.STREAMS:
        np.testing.assert_allclose(
            list(law.truth(key, 80).values()), list(law.truth(key).values()), atol=1e-8, rtol=0
        )
    assert law.truth("C1")["always:S1"] == pytest.approx(0.210736, abs=1e-6)
    assert law.truth("E1")["dose"] == pytest.approx(0.109130, abs=1e-6)
    assert law.truth("C7")["W"] == pytest.approx(0.10950, abs=1e-5)
    assert law.truth("C8")["W"] == pytest.approx(0.08953, abs=1e-5)
    assert law.truth("Mix")["always"] == 0.024


def test_no_two_draws_share_a_seed() -> None:
    phases = (0, study.PILOT, study.DECLARED, 3, study.SMOKE)
    seen = [
        tuple(seed.entropy)
        for key in law.STREAMS
        for phase in phases
        for index in (0, 1)
        for seed in law.seeds(key, phase, index)
    ]
    assert len(set(seen)) == len(seen)


# ---- the gates ----------------------------------------------------------------------------------


def _terms(key: str, code: str, shared: str = "0", labels: str = "00") -> str:
    """The code of a draw whose coefficients all read as the gated one does."""
    out = {}
    for name in law.names(key):
        known = code if study.truth_of(key, name) is not None else code[:4] + "--"
        out[name] = known + (shared if key in study.PLANS else "-") + labels
    return json.dumps(out)


def _rows(key: str, draws: int, phase: int = study.DECLARED, **shares: float) -> pd.DataFrame:
    """Draws of a stream split among the groups of the rule, with the coverage of both fits.

    ``caught``, ``added`` and ``reach_only`` are shares of all draws, and the rest is ``neither``.
    ``hit`` and ``reference`` are the coverages, ``hit_caught`` that of the withheld draws, and
    ``lost`` the share of draws where only the small bound covers when ``hit`` is not given.
    """
    rng = np.random.default_rng(1)
    edges = np.cumsum([shares.get(name, 0.0) for name in ("caught", "added", "reach_only")])
    u = rng.permutation((np.arange(draws) + 0.5) / draws)
    caught, added, reach_only = u < edges[0], (u >= edges[0]) & (u < edges[1]), u >= edges[1]
    reach_only &= u < edges[2]

    def cover(group: np.ndarray, rate: float) -> np.ndarray:
        """Exactly this share of the group, spread over the stream."""
        out = np.zeros(draws, bool)
        members = np.flatnonzero(group)
        ranks = (np.arange(len(members)) * 0.6180339887498949) % 1.0
        out[members[np.argsort(ranks)[: round(rate * len(members))]]] = True
        return out

    reference = cover(np.ones(draws, bool), shares.get("reference", 0.95))
    if "lost" in shares:
        hit = reference & ~cover(reference, shares["lost"])
    else:
        hit = cover(caught, shares.get("hit_caught", 0.8))
        for group in (added, reach_only, ~(caught | added | reach_only)):
            hit |= cover(group, shares.get("hit", 0.95))
    status = np.where(caught, study.TRUNCATED, "influence_curve")
    truth, target = study.truth_of(key, law.target(key)), law.target(key)

    def interval(covered: np.ndarray) -> dict[str, Any]:
        """An estimate and its interval, which holds the truth where the draw covers."""
        psi = truth + np.where(covered, 1.0, 3.0) * rng.choice([-1.0, 1.0], draws)
        return {"psi": psi, "low": psi - 2.0, "high": psi + 2.0, "covered": covered.astype(int)}

    shared = {
        "stream": key,
        "replicate": np.arange(draws),
        "n": law.size(key),
        "truth": truth,
        "se": 1.0,
        **dict.fromkeys(study.RECORD_COLUMNS, 0),
        "phase": phase,
        "identity": law.identities(key, phase, draws),
        "target": target,
        "label": "experimental",
        "before_label": "experimental",
        "before": "influence_curve",
        "eligible": 1,
        "converged": 1,
    }
    bounded = (
        shared
        | interval(hit)
        | {
            "arm": "bounded",
            "reads": np.where(caught, "plug_in", "public"),
            "other_covered": np.where(caught, -1, hit),
            "ratio": np.where(caught | added, 0.9, 1.0),
            "reach": np.where(caught | reach_only, 1.0, 0.1),
            "status": status,
            "shown": (~caught).astype(int),
        }
    )
    opened = (
        shared
        | interval(reference)
        | {
            "arm": "open",
            "reads": "plug_in",
            "other_covered": reference.astype(int),
            "ratio": 1.0,
            "status": "influence_curve",
            "shown": 1,
            "terms": "{}",
        }
    )
    for fit in (bounded, opened):
        gone = fit["other_covered"] == -1
        fit |= {f"other_{end}": np.where(gone, np.nan, fit[end]) for end in ("low", "high")}
    facts = np.column_stack(
        [np.ones(draws, bool), ~caught, caught | added, caught | reach_only, hit, reference]
    )
    bounded["terms"] = [_terms(key, "".join(map(str, row))) for row in facts.astype(int)]
    return pd.concat([pd.DataFrame(bounded), pd.DataFrame(opened)], ignore_index=True)


#: The shares that the design review computed for one stream of each kind.
GOOD: dict[str, dict[str, float]] = {
    "C4": {"caught": 1.0, "reference": 0.9453, "hit_caught": 0.8244},
    "I8": {"caught": 1.0, "reference": 0.9437, "hit_caught": 0.53},
    "S1": {"reference": 0.951, "lost": 0.0},
    "O": {"reference": 0.943, "lost": 0.001},
    "E1": {"caught": 0.578, "reach_only": 0.10, "hit": 0.9346, "reference": 0.9418},
    "Mix": {"caught": 0.625, "added": 0.3504, "hit": 0.9125, "hit_caught": 0.89},
}


def _kind(key: str) -> str:
    """The stream of :data:`GOOD` that stands for ``key``."""
    if key in GOOD:
        return key
    return {"C": "C4", "E": "E1", "S": "S1", "N": "S1"}[key[0]]


def _verdicts(key: str, **change: Any) -> dict[str, str]:
    table = study.gate_table(_rows(key, **{"draws": study.draws(key), **GOOD[key], **change}))
    return dict(zip(table["gate"], table["verdict"], strict=True))


@pytest.mark.parametrize("key", list(GOOD))
def test_every_gate_passes_on_a_stream_that_behaves(key: str) -> None:
    verdicts = _verdicts(key)
    assert list(verdicts) == [gate.name for gate in study.gates(key)]
    assert set(verdicts.values()) == {"pass"}


@pytest.mark.parametrize(
    ("key", "change", "red"),
    [
        ("C4", {"caught": 0.985}, {"withheld"}),
        ("C4", {"reference": 0.92}, {"reference"}),
        ("C4", {"hit_caught": 0.90}, {"miss"}),
        ("C4", {"caught": 0.0}, {"withheld", "reference", "miss"}),
        ("S1", {"caught": 0.015}, {"shown"}),
        ("S1", {"reference": 0.92}, {"coverage"}),
        ("O", {"lost": 0.02, "reference": 0.97}, {"retained"}),
        ("E1", {"caught": 0.62}, {"shown", "coverage", "reference"}),
        ("E1", {"caught": 0.1}, {"withheld"}),
        ("E1", {"hit": 0.89}, {"coverage"}),
        ("E1", {"reference": 0.92}, {"reference"}),
        ("Mix", {"added": 0.30}, {"added", "added_coverage"}),
        ("Mix", {"caught": 0.64, "added": 0.345}, {"shown", "shown_coverage"}),
        ("Mix", {"hit": 0.895}, {"shown_coverage", "added_coverage"}),
    ],
)
def test_each_gate_turns_red_for_the_reason_it_names(
    key: str, change: dict[str, float], red: set[str]
) -> None:
    """Too few draws of a group fail its count and every gate that reads its first draws."""
    assert {name for name, verdict in _verdicts(key, **change).items() if verdict == "red"} == red


def test_the_critical_counts_are_the_smallest_at_half_a_percent() -> None:
    held = [gate for key in law.STREAMS for gate in study.gates(key) if gate.null is not None]
    assert held
    for gate in held:
        above = binom.sf([gate.minimum - 1, gate.minimum - 2], gate.n, gate.null)
        assert above[0] <= 0.005 < above[1], gate


def test_a_gate_reads_the_first_draws_and_refuses_a_contradiction() -> None:
    gate = study.Gate("g", "bounded", "shown", "hit", 100, 95, 0.99, 0.5, 0.90)

    def read(events: list[bool]) -> dict[str, Any]:
        return gate.read(pd.DataFrame({"shown": True, "hit": events}))

    assert read([True] * 95 + [False] * 5)["verdict"] == "pass"
    assert read([False] * 6 + [True] * 1_000)["verdict"] == "red"
    assert read([True] * 99)["verdict"] == "red"
    late = read([True] * 100 + [False] * 12)
    assert late["conflict"] and late["verdict"] == "red"


def test_the_order_of_the_rows_changes_nothing() -> None:
    rows = _rows("E1", study.draws("E1"), **GOOD["E1"])
    mixed = rows.sample(frac=1.0, random_state=3, ignore_index=True)
    pd.testing.assert_frame_equal(study.gate_table(rows), study.gate_table(mixed))
    pd.testing.assert_frame_equal(study.reading_table(rows), study.reading_table(mixed))


@pytest.mark.parametrize(
    ("column", "value", "message"),
    [
        ("phase", study.PILOT, "mixes phases"),
        ("replicate", 1, "repeats a draw"),
        ("arm", "open", "repeats a draw"),
        ("status", study.TRUNCATED, "status"),
        ("ratio", 0.9, "its ratio and reach give"),
        ("reach", 0.1, "contradict"),
        ("ratio", np.nan, "finite"),
        ("reach", np.nan, "reach"),
        ("covered", np.nan, "covered is 0 or 1"),
        ("covered", 0, "coverage by its interval"),
        ("shown", np.nan, "shown is 0 or 1"),
        ("shown", 0, "the interval it reads"),
        ("eligible", 2, "eligible"),
        ("se", 0.0, "a positive error"),
        ("psi", np.inf, "finite"),
        ("low", np.nan, "finite"),
        ("other_low", np.nan, "its limits"),
        ("other_covered", -1, "the other interval"),
        ("other_covered", 0, "coverage by the other interval"),
        ("reads", np.nan, "the interval it reads"),
        *((name, np.nan, f"a {name}") for name in ("status", "before", "label", "before_label")),
        *(
            (name, np.nan, f"a count in {name}")
            for name in ("zeros", "clipped", "followers", "empty", "prefix_clipped", "warned")
        ),
        ("seconds", np.nan, "a count in seconds"),
        ("before", study.TRUNCATED, "before the rule"),
        ("label", "supported", "contradict"),
        ("before_label", "supported", "contradict"),
        ("terms", np.nan, "misses the codes"),
        ("n", 1, "the size"),
        ("target", "msm_regimen[1]", "the target"),
        ("truth", 0.0, "the truth"),
        ("identity", 1, "the seed of its draw"),
        ("terms", "{}", "misses a coefficient"),
        ("omission_mean", np.nan, "finite"),
    ],
)
def test_the_tables_refuse_rows_that_are_no_stream(column: str, value: Any, message: str) -> None:
    rows = _rows("E1", 200, reach_only=1.0)
    study.pairs(rows, "E1")
    rows[column] = rows[column].astype(object)
    rows.loc[0, column] = value
    with pytest.raises(ValueError, match=message):
        study.gate_table(rows)


@pytest.mark.parametrize(
    ("column", "value", "message"),
    [
        ("covered", 0, "coverage by its interval"),
        ("other_covered", 0, "coverage by the other interval"),
        ("status", study.TRUNCATED, "its status supplies"),
        ("status", np.nan, "a status"),
        ("before", study.TRUNCATED, "before the rule"),
        ("reads", np.nan, "the interval it reads"),
        ("terms", np.nan, "codes beside"),
    ],
)
def test_the_tables_refuse_a_contradiction_beside_the_small_bound(
    column: str, value: Any, message: str
) -> None:
    rows = _rows("C4", 200, **(GOOD["C4"] | {"reference": 1.0}))
    study.pairs(rows, "C4")
    rows.loc[rows.index[-1], column] = value
    with pytest.raises(ValueError, match=message):
        study.pairs(rows, "C4")


def test_the_codes_hold_the_hits_of_the_small_bound() -> None:
    """Rows of the small bound from another table cannot raise its count of hits."""
    low, high = (_rows("C4", 500, **(GOOD["C4"] | {"reference": share})) for share in (0.85, 0.95))
    mixed = pd.concat([low.loc[low["arm"] == "bounded"], high.loc[high["arm"] == "open"]])
    with pytest.raises(ValueError, match="gated rows contradict"):
        study.pairs(mixed, "C4")


@pytest.mark.parametrize("key", ["C4", "C8", "I8", "C9", "O"])
def test_a_truth_with_other_last_digits_is_the_truth(key: str) -> None:
    """Another processor solves for the truth with another rounding error."""
    rows = _rows(key, 50, **GOOD[_kind(key)])
    want = study.pairs(rows, key).drop(columns="truth")
    for shift in (1e-15, -1e-15):
        got = study.pairs(rows.assign(truth=rows["truth"] + shift), key)
        pd.testing.assert_frame_equal(got.drop(columns="truth"), want)
    with pytest.raises(ValueError, match="the truth"):
        study.pairs(rows.assign(truth=rows["truth"] + 1e-6), key)


def test_equal_estimates_have_no_error_ratio() -> None:
    rows = _rows("C4", 200, **(GOOD["C4"] | {"caught": 0.99}))
    shown = rows["shown"].astype(bool) & (rows["arm"] == "bounded")
    assert shown.sum() == 2
    first = rows.loc[shown].iloc[0]
    alike = ["psi", "low", "high", "other_low", "other_high", "covered", "other_covered", "terms"]
    rows.loc[shown, alike] = first[alike].to_numpy()
    same = rows["replicate"].isin(rows.loc[shown, "replicate"]) & (rows["arm"] == "open")
    rows.loc[same, alike] = rows.loc[same, alike].iloc[0].to_numpy()
    table = study.reading_table(rows).set_index(["group", "part"])
    assert np.isnan(table.loc[("shown", "all"), "bounded_se_ratio"])
    assert table.loc[("all", "all"), "bounded_se_ratio"] > 0


def test_rows_under_another_name_or_number_are_refused() -> None:
    rows = _rows("C4", 300, **GOOD["C4"])
    with pytest.raises(ValueError, match="C5 breaks a rule"):
        study.pairs(rows.assign(stream="C5"), "C5")
    with pytest.raises(ValueError, match="the seed of its draw"):
        study.pairs(rows.assign(replicate=rows["replicate"] + 50), "C4")


def test_every_coefficient_of_a_code_has_its_facts() -> None:
    rows = _rows("C6", 20, **GOOD["C4"])
    study.pairs(rows, "C6")
    first = rows["arm"] == "bounded"
    codes = json.loads(rows.loc[0, "terms"])
    target = law.target("C6")
    for name, code, message in (
        (target, codes[target][:4] + "--" + codes[target][6:], "misses a fact"),
        ("node1:msm_regimen[1:intercept]", codes[target], "misses a fact"),
        (target, "100011-00", "the rule"),
        (target, "111011-00", "contradict"),
        (target, codes[target][:5] + str(1 - int(codes[target][5])) + "-00", "contradict"),
        (target, codes[target][:7] + "x0", "unknown character"),
        ("node1:msm_regimen[1:intercept]", "1111---00", "the rule"),
    ):
        changed = rows.copy()
        changed.loc[first, "terms"] = json.dumps(codes | {name: code})
        with pytest.raises(ValueError, match=message):
            study.pairs(changed, "C6")


def test_the_readings_split_the_shown_draws() -> None:
    table = study.reading_table(_rows("Mix", study.draws("Mix"), **GOOD["Mix"]))
    part = table.loc[table["part"] == "all"].set_index("group")
    assert part.loc[["added", "reach_only", "neither"], "draws"].sum() == part.loc["shown", "draws"]
    assert part.loc["shown", "draws"] + part.loc["caught", "draws"] == part.loc["all", "draws"]
    for row in part.itertuples():
        if row.draws:
            assert row.net_loss == pytest.approx((row.lost - row.gained) / row.draws)
            assert row.bounded_hits == row.both + row.gained
    assert set(table["part"]) == {"all", "first 27000", "first 29000"}


# ---- the probability of a pass ------------------------------------------------------------------

#: The rates of the design review: hits of the reference and misses of the withheld interval on the
#: controls, hits on the streams that keep their interval.
REFERENCE = {"C1": 0.9411, "C2": 0.9495, "C3": 0.9500, "C4": 0.9453, "C5": 0.9441, "C6": 0.9485}
REFERENCE |= {"C7": 0.9441, "C8": 0.9465, "I8": 0.9437, "C9": 0.9550, "E1": 0.9418, "E2": 0.9470}
MISS = {"C1": 0.171, "C2": 0.171, "C3": 0.1595, "C4": 0.1756, "C5": 0.1398, "C6": 0.21, "C7": 0.31}
MISS |= {"C8": 0.81, "I8": 0.47, "C9": 0.1555}
SHOWN = dict.fromkeys(("S1", "S2", "S3"), 0.951) | {"S4": 0.9503, "N1": 0.942, "N2": 0.9499}
SHOWN |= {"O": 0.9419, "E1": 0.9346, "E2": 0.9438}
RATES = {("Mix", "shown_coverage"): 0.9133, ("Mix", "added_coverage"): 0.9118}
RATES |= {("Mix", "withheld"): 0.6251, ("Mix", "shown"): 0.3749, ("Mix", "added"): 0.3504}
RATES |= {("E1", "shown"): 0.4217, ("E1", "withheld"): 0.5783, ("O", "retained"): 0.9985}
RATES |= {("E2", "shown"): 0.6087, ("E2", "withheld"): 0.3913}


def _rate(key: str, gate: study.Gate) -> float:
    table = {"reference": REFERENCE, "miss": MISS, "coverage": SHOWN}.get(gate.name, {})
    return RATES.get((key, gate.name), table.get(key, 0.9995))


def test_the_study_and_its_pilot_pass_when_the_claims_hold() -> None:
    """At the rates above the run passes, and a pilot at those rates lets it start."""
    whole = [0.0, 0.0]
    for key in pilot.STREAMS:
        lost = 0.0
        for gate in study.gates(key):
            rate = _rate(key, gate)
            whole[0] += binom.cdf(gate.minimum - 1, gate.n, rate)
            group = "added" if gate.group == "added" else "shown"
            share = 1.0 if gate.group == "all" else RATES.get((key, group), 1.0)
            held = int(share * study.draws(key, study.PILOT))
            hits = round(rate * held)
            lost += betabinom.cdf(gate.minimum - 1, gate.n, hits + 0.5, held - hits + 0.5)
        assert lost <= 0.02, key
        whole[1] += lost
    assert whole[0] < 0.006 and whole[1] < 0.05


def test_a_control_without_harm_and_an_edge_without_coverage_do_not_pass() -> None:
    for key in law.STREAMS:
        for gate in study.gates(key):
            if gate.null is not None:
                assert binom.sf(gate.minimum - 1, gate.n, gate.adverse) < 1e-11, (key, gate.name)


# ---- the coefficients and the ordinary stop -----------------------------------------------------


def _losses(kept: int, shared: int, own: int, before: str = "1") -> pd.DataFrame:
    """Rows of ``O`` whose coefficient ``first`` loses its interval in some draws."""
    rows = _rows("O", kept + shared + own, reference=1.0, hit=1.0)
    codes = [f"1100110{before}{before}"] * kept
    codes += [f"1011011{before}0"] * shared + [f"1011010{before}0"] * own
    same = dict.fromkeys(law.names("O"), f"1100110{before}{before}")
    rows.loc[rows["arm"] == "bounded", "terms"] = [
        json.dumps(same | {"msm_regimen[first]": code}) for code in codes
    ]
    if before == "1":
        rows[["label", "before_label"]] = "supported"
    return rows


def test_the_ordinary_stop_counts_the_losses_that_no_plan_shares() -> None:
    rows = _losses(94, 1, 5)
    table = study.term_table(rows).set_index("term")
    lost, kept = table.loc["msm_regimen[first]"], table.loc["msm_regimen[always]"]
    assert lost[["draws", "eligible", "shown", "interval_lost"]].tolist() == [100, 100, 94, 6]
    assert lost["interval_chargeable"] == 5 == lost["support_chargeable"]
    assert lost["support_lost"] == 6 and kept["interval_lost"] == 0
    assert lost[["bounded_hits", "shown_hits", "withheld_hits"]].tolist() == [94, 94, 0]
    assert lost["withheld_open_hits"] == 6
    # 5 of the 500 intervals is no more than 1%, and 6 of 100 for one coefficient is.
    assert study.ordinary(rows) == {"interval": "clear", "support": "clear", "review": "stop"}
    assert study.ordinary(_losses(94, 0, 6))["interval"] == "stop"
    assert study.ordinary(_losses(99, 1, 0))["review"] == "clear"


def test_a_label_that_no_draw_held_is_unassessed() -> None:
    held = study.ordinary(_losses(100, 0, 0, before="0"))
    assert held == {"interval": "clear", "support": "unassessed", "review": "clear"}
    assert set(study.ordinary(_rows("C4", 10)).values()) == {"unassessed"}


def test_the_second_calculation_clears_a_loading_that_is_rounding() -> None:
    """One row of this draw has a restored loading of 6e-10 of the largest, which reads as zero."""
    assert study.pair("I8", 5_737, study.PILOT)["bounded"]["values"]


@pytest.mark.parametrize("cut", ["ratio", "reach"])
def test_two_close_values_on_two_sides_of_a_cut_stop_the_run(cut: str) -> None:
    curve = np.tile([-1.0, 1.0], 50)
    spread = float(np.std(curve, ddof=1) / 10)
    omitted = np.full(100, spread * np.sqrt(study.RATIO_CUT**-2 - 1))
    ratio = spread / np.sqrt(np.var(curve + omitted, ddof=1) / 100 + omitted.mean() ** 2)
    error = spread * study.REACH_CUT * (1 + 1e-13)
    item = SimpleNamespace(
        name="x",
        first_order_curve=curve,
        omitted_curve=omitted,
        omission_error=error,
        bound_ratio=ratio,
        omission_reach=error / spread,
    )
    study._check(item, curve, omitted, error)
    if cut == "ratio":
        above = ratio >= study.RATIO_CUT
        item.bound_ratio = study.RATIO_CUT + (-1e-12 if above else 1e-12)
    else:
        item.omission_reach = study.REACH_CUT - 1e-12
    with pytest.raises(AssertionError):
        study._check(item, curve, omitted, error)


def _fit_of(key: str, frame: pd.DataFrame) -> Any:
    return law.fit(key, frame, law.BOUNDS[key], 1, 2)


@pytest.mark.parametrize("key", ["C8", "I8"])
def test_the_second_calculation_subtracts_the_loadings_before_rounding(key: str) -> None:
    """The reported curve keeps an original loading that the restored score reads as zero."""
    frame = study.sample(key, 3, study.SMOKE)
    fit = _fit_of(key, frame)
    held = np.flatnonzero(fit.data.uncensored_through(1))[:60]
    for _ in range(8):
        model = fit._node_fits[fit._node(2)].msm_fits[0]
        inverse = np.linalg.inv(model.projection.jacobian)
        loads = model.model.weighted_design @ inverse.T
        relative = loads[0, 0, 1] / abs(loads[:, :, 1]).max()
        if 1e-10 < abs(relative) < 9e-10:
            break
        here = model.model.design[0, 0, :2] @ inverse[1, :2]
        aim = 5e-10 * abs(loads[:, :, 1]).max() * abs(here / loads[0, 0, 1])
        frame.loc[frame.index[held], "W"] = (aim - inverse[1, 0]) / inverse[1, 1]
        fit = _fit_of(key, frame)
    else:
        pytest.fail("no loading near the line")
    study._verify_blip(fit)


@pytest.mark.parametrize("key", ["C7", "C8"])
def test_the_second_calculation_clears_a_term_of_the_prefix_that_is_rounding(key: str) -> None:
    """A covariate with a mean of almost 0 has a term of 1e-9 in the change of its projection."""
    frame = study.sample(key, 3, study.SMOKE).astype({"W": float})
    for _ in range(6):
        fit = _fit_of(key, frame)
        means = fit.prefix_fits[1].means
        relative = means[3] / means[4]
        if 1e-10 < abs(relative) < 9e-10:
            break
        frame["W"] += 5e-10 - means[3] / means[2]
    else:
        pytest.fail("no term near the line")
    study._verify_blip(fit)


@pytest.mark.parametrize("key", ["C4", "C3", "C8", "I8", "Mix", "O"])
def test_a_draw_writes_both_fits_and_every_coefficient(key: str) -> None:
    drawn = study.pair(key, 0, study.SMOKE)
    rows = pd.DataFrame(study.arm_rows(drawn, 1.5))
    assert set(rows.columns) == {
        "stream",
        "arm",
        "replicate",
        "n",
        "truth",
        "psi",
        "se",
        "covered",
        *study.RECORD_COLUMNS,
        "detail",
    }
    assert tuple(drawn["bounded"]["values"]) == law.names(key)
    target = drawn["bounded"]["target"]
    for arm, fit in (("bounded", "bounded"), ("open", "reference")):
        row = rows.set_index("arm").loc[arm]
        assert row["psi"] == drawn[fit]["values"][target]["psi"]
        assert row["truth"] == law.truth(key)[law.TERMS[key]]
        assert row["covered"] == (row["low"] <= row["truth"] <= row["high"])
        held = json.loads(row["detail"])
        assert set(held["terms"]) == set(drawn[fit]["values"])
        assert held["terms"][target][4] == pytest.approx(row["omission_mean"])
        assert len(held["history"]) == len(drawn[fit]["history"])
        assert ("plans" in held) == (key in study.PLANS and arm == "bounded")
    table = study.term_table(rows).set_index("term")
    assert set(table.index) == set(drawn["bounded"]["values"])
    (frame,) = study.pairs(rows, key).itertuples()
    assert table.loc[target, "shown"] == frame.shown
    assert table.loc[target, "bounded_hits"] == frame.hit
    assert table.loc[target, "open_hits"] == frame.reference
    # A blip law gives the truth of the second visit's treated coefficients alone.
    assert table["known"].sum() == (4 if key in law.BLIP else len(law.terms(key)))


def test_a_row_reads_the_reported_interval_and_each_fact_of_a_coefficient() -> None:
    """A given draw whose limits, labels and plans all differ, so that no two facts agree."""
    truth = law.truth("O")["always"]
    over, under = [truth - 1.0, truth + 1.0], [truth + 1.0, truth + 2.0]
    shown = {
        "psi": 0.0,
        "se": 1.0,
        "limits": under,
        "public": over,
        "before_limits": under,
        "status": "influence_curve",
        "before": "influence_curve",
        "label": "experimental",
        "before_label": "supported",
        "eligible": True,
        "R": 0.9,
        "H": 0.1,
        "mean": 0.25,
        "plans": ["always"],
        "shared": False,
    }
    lost = shown | {
        "public": None,
        "status": study.TRUNCATED,
        "H": 1.0,
        "shared": True,
        "before_label": "experimental",
    }
    fit = {"history": [], "prefix": None, "converged": [True], "warnings": []}
    fit["history"] = [
        [
            {"time": 1, "zeros": 1, "clipped": 2, "followers": 9, "minimum": 0.5},
            {"time": 2, "zeros": 0, "clipped": 3, "followers": 0, "minimum": None},
        ]
    ]
    target, other = "msm_regimen[always]", "msm_regimen[first]"
    draw = {
        "id": 5,
        "key": "O",
        "phase": study.SMOKE,
        "bounded": fit | {"target": target, "values": {target: shown, other: lost}},
        "reference": fit | {"values": {target: shown, other: shown}},
    }
    bounded, opened = study.arm_rows(draw)
    assert (bounded["low"], bounded["high"], bounded["covered"]) == (*over, 1)
    assert (opened["low"], opened["high"], opened["covered"]) == (*under, 0)
    assert (bounded["other_low"], bounded["other_high"]) == pytest.approx(under)
    assert (opened["other_low"], opened["other_high"]) == pytest.approx(over)
    assert (bounded["reads"], bounded["other_covered"]) == ("public", 0)
    assert (opened["reads"], opened["other_covered"]) == ("plug_in", 1)
    assert (bounded["label"], bounded["before_label"]) == ("experimental", "supported")
    held = json.loads(bounded["detail"])["terms"]
    assert held[target][5:7] == [under, over]
    assert held[other][6] is None
    counts = [bounded[name] for name in ("zeros", "clipped", "followers", "empty")]
    assert counts == [1, 5, 0, 1]
    assert json.loads(bounded["terms"]) == {target: "111010010", other: "101100100"}


# ---- the pilot ----------------------------------------------------------------------------------


@pytest.fixture(scope="module")
def good_pilot() -> pd.DataFrame:
    parts = []
    for key in pilot.STREAMS:
        shares = dict(GOOD[_kind(key)])
        if key == "E2":
            shares |= {"caught": 0.39, "hit": 0.9438, "reference": 0.947}
        if key in MISS:
            shares |= {"reference": REFERENCE[key], "hit_caught": 1.0 - MISS[key]}
        elif key in SHOWN and key not in REFERENCE and key != "O":
            shares["reference"] = SHOWN[key]
        parts.append(_rows(key, study.draws(key, study.PILOT), study.PILOT, **shares))
    return pd.concat(parts, ignore_index=True)


def _swap(rows: pd.DataFrame, key: str, **change: float) -> pd.DataFrame:
    new = _rows(key, study.draws(key, study.PILOT), study.PILOT, **{**GOOD[_kind(key)], **change})
    return pd.concat([rows.loc[rows["stream"] != key], new], ignore_index=True)


def test_the_pilot_declares_a_study_that_behaves(good_pilot: pd.DataFrame) -> None:
    table = pilot.decisions(good_pilot).set_index("stream")
    assert list(table.index) == [*pilot.STREAMS, "whole"]
    assert set(table["decision"]) == {"declare"}
    assert table.loc["whole", "predictive"] >= 0.95


@pytest.mark.parametrize(
    ("key", "change", "want"),
    [
        ("C4", {"reference": 0.935}, "risk"),
        ("C4", {"hit_caught": 0.93}, "risk, reopen the plan"),
        ("E1", {"hit": 0.89}, "risk, reopen the plan"),
        ("O", {"caught": 0.02}, "risk, reopen the plan"),
        ("Mix", {"added": 0.32}, "risk"),
    ],
)
def test_the_pilot_stops_for_the_reason_it_names(
    good_pilot: pd.DataFrame, key: str, change: dict[str, float], want: str
) -> None:
    table = pilot.decisions(_swap(good_pilot, key, **change)).set_index("stream")["decision"]
    assert table[key] == want and table["whole"] == "stop"
    assert set(table.drop([key, "whole"])) == {"declare"}


def test_the_shown_draws_of_a_control_are_counted_and_not_judged(
    good_pilot: pd.DataFrame,
) -> None:
    """A few shown draws that mostly miss stop a stream whose gates read shown draws, and no other."""
    misses = {"caught": 0.999, "hit_caught": 0.82, "hit": 0.3}
    rows = _swap(good_pilot, "C4", **misses)
    own = (rows["stream"] == "C4") & (rows["arm"] == "bounded") & (rows["shown"] == 1)
    assert own.sum() > 0 and rows.loc[own, "covered"].mean() < 0.9
    assert set(pilot.decisions(rows)["decision"]) == {"declare"}
    many = pilot.decisions(_swap(good_pilot, "C4", **(misses | {"caught": 0.985})))
    assert many.set_index("stream").loc["C4", "decision"] == "risk"


def test_the_pilot_refuses_what_is_not_its_draws(good_pilot: pd.DataFrame) -> None:
    own = good_pilot["stream"] == "C5"
    lost = good_pilot.loc[~(own & (good_pilot["replicate"] == 7))]
    with pytest.raises(ValueError, match="C5 does not hold each pilot draw once"):
        pilot.decisions(lost)
    failure = pd.DataFrame({"stream": ["C5"], "replicate": [7], "error": ["no fit"]})
    table = pilot.decisions(lost, failure).set_index("stream")["decision"]
    assert table["C5"] == "failed draw" and table["whole"] == "stop"
    for rows, failures, message in (
        (lost, failure.assign(replicate=8), "C5 does not hold"),
        (good_pilot, failure, "C5 does not hold"),
        (good_pilot, failure.assign(stream="C99"), "no stream"),
        (good_pilot.assign(phase=study.DECLARED), None, "another phase"),
        (pd.concat([good_pilot, good_pilot.loc[own].head(50)]), None, "repeats a draw"),
    ):
        with pytest.raises(ValueError, match=message):
            pilot.decisions(rows, failures)
    blank = good_pilot.assign(covered=good_pilot["covered"].where(~own))
    with pytest.raises(ValueError, match="covered is 0 or 1"):
        pilot.decisions(blank)


def test_a_stream_without_a_fit_has_no_chance(good_pilot: pd.DataFrame) -> None:
    gone = good_pilot.loc[good_pilot["stream"] != "C4"]
    failures = pd.DataFrame({"stream": "C4", "replicate": range(6_000), "error": "no fit"})
    table = pilot.decisions(gone, failures).set_index("stream")
    assert table.loc["C4", "predictive"] == 0.0 and table.loc["whole", "decision"] == "stop"
    assert table.loc["whole", "predictive"] == 0.0


def test_a_pilot_without_a_fit_still_decides(tmp_path: Path) -> None:
    rows = pd.DataFrame(columns=list(pilot.COLUMNS[:-1]))
    failures = pd.DataFrame(
        [
            {"stream": key, "replicate": index, "error": "no fit"}
            for key in pilot.STREAMS
            for index in range(study.draws(key, study.PILOT))
        ]
    )
    table = pilot.tables(rows, failures)["decisions"].set_index("stream")
    assert table.loc["whole", "decision"] == "stop"
    assert (table["predictive"] == 0.0).all()


@pytest.mark.parametrize(("lead", "want"), [(180, True), (181, False)])
def test_a_control_on_the_line_reopens_the_plan(
    good_pilot: pd.DataFrame, lead: int, want: bool
) -> None:
    """5,600 against 5,420 hits in 6,000 is exactly .03."""
    rows = _swap(good_pilot, "C4", reference=5_600 / 6_000, hit_caught=(5_600 - lead) / 6_000)
    decision = pilot.decisions(rows).set_index("stream").loc["C4", "decision"]
    assert ("reopen the plan" in decision) == want


def test_the_pilot_shards_hold_every_draw_once() -> None:
    whole = pilot.blocks(pilot.STREAMS)
    assert sum(stop - start for _, start, stop in whole) == sum(
        study.draws(key, study.PILOT) for key in law.STREAMS
    )
    parts = [pilot.blocks(pilot.STREAMS, (i, 7)) for i in range(1, 8)]
    assert sorted(block for part in parts for block in part) == sorted(whole)


@pytest.fixture
def given_fits(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> list[int]:
    """Fits of ``C5`` that take no time.  Draw 1 raises, and the list names the draws fitted."""
    calls: list[int] = []

    def pair(key: str, index: int, phase: int) -> int:
        assert (key, phase) == ("C5", study.PILOT)
        calls.append(index)
        if index == 1:
            raise DataError("no fit")
        return index

    given = _rows("C5", 200, study.PILOT).assign(detail="{}")
    monkeypatch.setattr(study, "pair", pair)
    monkeypatch.setattr(
        study,
        "arm_rows",
        lambda index, seconds: given.loc[given["replicate"] == index].to_dict("records"),
    )
    (tmp_path / "blocks").mkdir()
    return calls


def test_a_block_counts_once_its_record_matches(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, given_fits: list[int]
) -> None:
    block, other = ("C5", 0, 3), ("C5", 3, 6)
    path = pilot._path(block, tmp_path)
    for _ in range(2):
        pilot._fit(block, tmp_path)
    assert given_fits == [0, 1, 2]
    rows, failures = pilot.read(tmp_path, [block])
    assert set(rows["replicate"]) == {0, 2}
    assert failures["error"].tolist() == ["DataError: no fit"]
    # An interruption before the record, and rows that changed after it.
    path.with_suffix(".json").unlink()
    pilot._fit(block, tmp_path)
    assert given_fits == [0, 1, 2] * 2
    path.write_bytes(path.read_bytes() + b" ")
    with pytest.raises(ValueError, match="no finished block"):
        pilot.read(tmp_path, [block])
    # A record that lost its failure, or its reading of the memory.
    pilot._fit(block, tmp_path)
    good = json.loads(path.with_suffix(".json").read_text())
    for bad in (good | {"failures": []}, {k: v for k, v in good.items() if k != "memory"}):
        path.with_suffix(".json").write_text(json.dumps(bad))
        assert pilot._record(block, tmp_path) is None
    given_fits.clear()
    pilot._fit(block, tmp_path)
    assert given_fits == [0, 1, 2]
    # A block of other draws under this name.
    pilot._fit(other, tmp_path)
    for suffix in (".parquet", ".json"):
        path.with_suffix(suffix).write_bytes(
            pilot._path(other, tmp_path).with_suffix(suffix).read_bytes()
        )
    with pytest.raises(ValueError, match="no finished block"):
        pilot.read(tmp_path, [block])
    monkeypatch.setattr(pilot, "_code", lambda: "another source")
    assert not pilot._path(other, tmp_path).exists()


def test_a_block_whose_every_fit_raised_is_read(tmp_path: Path, given_fits: list[int]) -> None:
    chosen = [("C5", 1, 2), ("C5", 2, 3)]
    for block in chosen:
        pilot._fit(block, tmp_path)
    rows, failures = pilot.read(tmp_path, chosen)
    assert set(rows["replicate"]) == {2} and failures["replicate"].tolist() == [1]
    rows, failures = pilot.read(tmp_path, chosen[:1])
    assert rows.empty and failures["replicate"].tolist() == [1]


@pytest.mark.parametrize(
    ("limits", "want", "fitted"),
    [
        ({}, "", 4),
        ({"failures": 0}, "failures", 1),
        ({"memory": 0.0}, "memory", 1),
        ({"hours": 0.0}, "time", 0),
        ({"cpu_hours": -1.0}, "CPU time", 0),
    ],
)
def test_a_shard_stops_at_its_limits(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    given_fits: list[int],
    limits: dict[str, Any],
    want: str,
    fitted: int,
) -> None:
    monkeypatch.setattr(pilot, "ProcessPoolExecutor", ThreadPoolExecutor)
    chosen = [("C5", start, start + 2) for start in range(0, 8, 2)]
    assert pilot.fit(tmp_path, chosen, 1, pilot.Limits(**limits)) == want
    assert len(given_fits) == 2 * fitted


def test_a_shard_reads_its_limits_again_when_it_resumes(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, given_fits: list[int]
) -> None:
    monkeypatch.setattr(pilot, "ProcessPoolExecutor", ThreadPoolExecutor)
    chosen = [("C5", start, start + 2) for start in range(0, 4, 2)]
    # The last block may bring the failure that is one too many.
    for _ in range(2):
        assert pilot.fit(tmp_path, chosen[:1], 1, pilot.Limits(failures=0)) == "failures"
    path = pilot._path(chosen[0], tmp_path).with_suffix(".json")
    path.write_text(json.dumps(json.loads(path.read_text()) | {"cpu": 3600.0, "elapsed": 0.0}))
    assert pilot.fit(tmp_path, chosen, 1, pilot.Limits(cpu_hours=1.0)) == "CPU time"
    assert given_fits == [0, 1]


def test_the_memory_of_a_worker_counts_once(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, given_fits: list[int]
) -> None:
    monkeypatch.setattr(pilot, "ProcessPoolExecutor", ThreadPoolExecutor)
    monkeypatch.setattr(pilot, "_peak", lambda: 7.0)
    chosen = [("C5", start, start + 2) for start in range(2, 10, 2)]
    assert pilot.fit(tmp_path, chosen, 2, pilot.Limits()) == ""
    workers = iter(range(20))
    monkeypatch.setattr(pilot.os, "getpid", lambda: next(workers))
    others = [("C5", start, start + 2) for start in range(10, 30, 2)]
    assert pilot.fit(tmp_path, others, 1, pilot.Limits()) == "memory"


def test_a_collection_fits_nothing_and_says_what_it_decides(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    call = ["--output", str(tmp_path), "--collect"]
    with pytest.raises(ValueError, match="no finished block"):
        pilot.main(call)
    assert not list(tmp_path.iterdir())
    none = pd.DataFrame(columns=["stream", "replicate", "error"])
    rows = _rows("C5", 50, study.PILOT)
    monkeypatch.setattr(pilot, "read", lambda *given: (rows, none))
    # One stream of a pilot decides nothing, and leaves nothing behind.
    with pytest.raises(ValueError, match="does not hold each pilot draw once"):
        pilot.main(call)
    assert not list(tmp_path.iterdir())
    for decision, code in (("declare", 0), ("stop", 1)):
        table = pd.DataFrame({"decision": ["declare", decision]})
        monkeypatch.setattr(pilot, "tables", lambda *given, table=table: {"decisions": table})
        assert pilot.main(call) == code
    assert {path.name for path in tmp_path.iterdir()} == {"rows.parquet", "decisions.csv"}


# ---- the declaration ----------------------------------------------------------------------------


def test_the_record_lists_every_module_the_run_imports() -> None:
    record = declared.STUDY
    assert record.runner_module and record.properties_module
    required = _required_from(record.runner_module, record.properties_module)
    assert required <= set(record.modules), sorted(required - set(record.modules))


def test_the_run_fits_every_declared_draw_once_whatever_the_shards() -> None:
    whole = properties.payloads()
    assert len(whole) == len(set(whole)) == sum(study.draws(key) for key in law.STREAMS)
    parts = [properties.shard_payloads((i, 5)) for i in range(1, 6)]
    assert sorted(key for part in parts for key in part) == sorted(whole)
    assert {key[0] for key in parts[-1]} == set(law.STREAMS)
    with pytest.raises(ValueError, match="shard"):
        properties.shard_payloads((0, 2))


def test_the_run_and_a_smoke_draw_apart() -> None:
    assert {key[3] for key in properties.payloads()} == {study.DECLARED}
    assert {key[3] for key in properties.payloads(budget=2)} == {study.SMOKE}
    with pytest.raises(ValueError, match="a smoke of 0 draws"):
        properties.payloads(budget=0)


def test_a_key_writes_both_arms_and_the_gates_read_them_back() -> None:
    key = ("C5", 0, 1, study.SMOKE)
    frame = properties._draw(key)
    rows = properties._fit_key(key, frame)
    assert [f"{row['property']}/{row['cell']}" for row in rows] == properties._cells_of(key)
    want = pd.DataFrame(study.arm_rows(study.pair(*key[:2], key[3])))
    got = properties.fit_records(pd.DataFrame(rows))
    want = want.drop(columns=["detail", "seconds"])
    pd.testing.assert_frame_equal(got[want.columns], want, check_dtype=False)
    with pytest.raises(ValueError, match="neither the declared run nor"):
        properties.fit_records(pd.DataFrame(rows).assign(record_phase=study.PILOT))


def _property_rows(records: pd.DataFrame) -> pd.DataFrame:
    """Rows of the gates as the property phase writes them."""
    names = [
        declared.cell_name(*pair) for pair in zip(records["stream"], records["arm"], strict=True)
    ]
    renamed = {column: f"record_{column}" for column in study.RECORD_COLUMNS}
    return records.rename(columns={"psi": "estimate", "se": "std_error", **renamed}).assign(
        property=declared.FAMILY,
        cell=names,
        role=[properties._role(name) for name in names],
        requested_replicates=records["replicate"].nunique(),
        failed_replicates=0,
        rejected=1 - records["covered"],
    )


@pytest.mark.parametrize(
    ("key", "change", "red"),
    [
        ("C4", {}, set()),
        ("C4", {"reference": 0.92}, {"C4__open"}),
        ("C4", {"hit_caught": 0.90}, {"C4__bounded"}),
        ("E1", {"hit": 0.89, "reference": 0.92}, {"E1__open", "E1__bounded"}),
        ("S1", {"caught": 0.015}, {"S1__bounded"}),
    ],
)
def test_a_red_gate_turns_its_own_property_cell_red(
    key: str, change: dict[str, float], red: set[str]
) -> None:
    rows = _property_rows(_rows(key, study.draws(key), **{**GOOD[key], **change}))
    summary = properties.summarize_properties(rows)
    assert set(summary["cell"]) == {f"{key}__bounded", f"{key}__open"}
    assert set(summary.loc[~summary["passed"].astype(bool), "cell"]) == red


def test_an_ordinary_stop_alone_turns_its_cell_red() -> None:
    rows = _rows("O", study.draws("O"), **GOOD["O"])
    assert properties.cell_verdicts(_property_rows(rows)) == {"O__bounded": True}
    code = json.loads(rows.loc[0, "terms"])["msm_regimen[first]"]
    chosen = (rows["arm"] == "bounded") & (rows["replicate"] < 900)
    lost = f"10{'11'}{code[4:]}"
    name = '"msm_regimen[first]": "'
    rows.loc[chosen, "terms"] = [
        text.replace(name + text.split(name)[1][:9], name + lost)
        for text in rows.loc[chosen, "terms"]
    ]
    assert set(study.gate_table(rows)["verdict"]) == {"pass"}
    assert properties.cell_verdicts(_property_rows(rows)) == {"O__bounded": False}


@pytest.mark.parametrize("fault", ["none", "short", "smoke", "blank", "mixed"])
def test_only_a_whole_and_sound_declared_stream_can_pass(fault: str) -> None:
    rows = _rows("C4", study.draws("C4"), **GOOD["C4"])
    if fault == "short":
        rows = rows.loc[rows["replicate"] < study.draws("C4") - 1]
    elif fault == "smoke":
        rows = _rows("C4", study.draws("C4"), study.SMOKE, **GOOD["C4"])
    elif fault == "blank":
        rows.loc[rows.index[-1], "ratio"] = np.nan
    elif fault == "mixed":
        rows = pd.concat([rows, _rows("S4", 5, study.SMOKE)], ignore_index=True)
    verdicts = properties.cell_verdicts(_property_rows(rows))
    assert verdicts["C4__open"] == verdicts["C4__bounded"] == (fault == "none")


@pytest.mark.parametrize("lost", [None, 7])
def test_one_lost_draw_turns_every_gated_cell_of_its_stream_red(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, lost: int | None
) -> None:
    """The driver's own property step on given draws, with every fit kept or one lost."""
    draws = 1_010
    small = [
        study.Gate("withheld", "bounded", "all", "caught", 1_000, 990, 0.999, 0.98),
        study.Gate("reference", "open", "caught", "reference", 1_000, 925, 0.945, 0.91),
        study.Gate("miss", "bounded", "caught", "miss", 1_000, 105, 0.18, 0.08),
    ]
    monkeypatch.setattr(study, "draws", lambda key: draws)
    monkeypatch.setattr(study, "gates", lambda key: small if key == "C4" else [])
    records = _rows("C4", draws, **GOOD["C4"]).to_dict("records")

    def pair(key: str, index: int, phase: int, frame: Any) -> Any:
        if index == lost:
            raise DataError("no fit")
        return index

    records = [record | {"detail": "{}"} for record in records]
    monkeypatch.setattr(study, "sample", lambda *key: None)
    monkeypatch.setattr(study, "pair", pair)
    monkeypatch.setattr(study, "arm_rows", lambda i: [records[i], records[i + draws]])

    def generate(*, n_jobs: int, budget: int | None = None) -> pd.DataFrame:
        return properties._fit([("C4", i, draws, study.DECLARED) for i in range(draws)], n_jobs)

    monkeypatch.setattr(properties, "generate_property_rows", generate)
    summary, files = property_smoke.run(
        properties, declared.STUDY, generate=generate, output=tmp_path
    )
    passed = dict(zip(summary["cell"], summary["passed"].astype(bool), strict=True))
    assert passed == dict.fromkeys(("C4__bounded", "C4__open"), lost is None)
    assert bool(files) == (lost is not None)
    assert set(pd.read_csv(tmp_path / "gates.csv")["verdict"]) == {"pass"}


def test_the_primary_row_is_the_small_bound_fit() -> None:
    frame, truth = declared.draw_scenario(declared.PRIMARY_SCENARIO, 2_000, 0)
    (row,) = declared.primary_rows(frame, truth, declared.PRIMARY_SCENARIO, 0, 7)
    assert row["truth"] == law.truth("C4")["never"] and row["n"] == 2_000
    assert abs(row["estimate"] - row["truth"]) < 5.0 * row["std_error"]
    assert row["ci_lower"] < row["estimate"] < row["ci_upper"]


def test_every_committed_truth_is_its_law_s_own() -> None:
    """Each committed row holds the exact value of its stream's coefficient, and no draw is unseen."""
    rows = read_row_columns(
        declared.STUDY.artifact("property-replicates.parquet"), ("cell", "truth", "replicate")
    )
    found = rows.groupby(rows["cell"].astype(str))["truth"].agg(["min", "max", "size"])
    assert set(found.index) == set(declared.PROPERTY_CELLS[declared.FAMILY])
    for name, row in found.iterrows():
        stream = str(name).rsplit("__", 1)[0]
        truth = law.truth(stream)[law.TERMS[stream]]
        # Only the stream without a gate lost draws, whose data separate the outcome.
        assert row["size"] == study.draws(stream) - (21 if stream == "Rare" else 0)
        assert row["min"] == pytest.approx(truth, rel=1e-12, abs=0.0)
        assert row["max"] == pytest.approx(truth, rel=1e-12, abs=0.0)
