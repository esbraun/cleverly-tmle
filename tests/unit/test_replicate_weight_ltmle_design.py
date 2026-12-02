"""The design of study S2 ``replicate-weight-ltmle`` (roadmap X2, PR 2).

Checks what the declaration claims before it runs: the law's exact truth against an
interventional Monte Carlo, each node of :class:`BinaryCellLogistic` against its true value at
1,000,000 rows, the node designs LTMLE hands the learner, the df each arm reports, the controls'
arithmetic, the two-PSU identity of (L) BRR and (L) JKn, the seed streams, and the refusal of a
declared run before the pilot is read.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import pytest

from tests.studies import replicate_weight_laws as laws
from tests.studies import replicate_weight_ltmle as study
from tests.studies import replicate_weight_ltmle_properties as properties

pytestmark = pytest.mark.filterwarnings("ignore")

LAW = laws.S2_LAW


def _population(n: int, seed: int) -> dict[str, np.ndarray]:
    """``n`` population units over equal-share strata, before selection."""
    rng = np.random.default_rng(seed)
    h = rng.integers(0, LAW.strata, n)
    v = rng.binomial(1, LAW.p_v(h)).astype(float)
    s = LAW.s_of(h)
    w = rng.binomial(1, 0.5, n).astype(float)
    return {"rng": rng, "h": h, "v": v, "s": s, "w": w}


def test_the_truth_is_the_interventional_mean() -> None:
    """Setting both arms and drawing L1 and Y forward reproduces the enumerated truth."""
    n = 2_000_000
    pop = _population(n, 1)
    rng, v, s, w = pop["rng"], pop["v"], pop["s"], pop["w"]
    means = {}
    for a in (0.0, 1.0):
        l1 = rng.binomial(1, LAW.p_l(a, w, v, s)).astype(float)
        y = rng.binomial(1, LAW.q2(a, l1, a, w, v, s))
        means[a] = float(y.mean())
    truths = LAW.truths()
    se = math.sqrt(0.25 / n)
    assert abs(means[1.0] - truths["ey_always"]) < 5 * se
    assert abs(means[0.0] - truths["ey_never"]) < 5 * se
    assert study.TRUTHS[study.TARGET] == pytest.approx(truths["ate"], abs=1e-15)
    # The mutation: a truth that ignores the stratum-group lever moves by far more than 5 SE.
    plain = laws.S2Law(c_s=0.0).truths()
    assert abs(plain["ate"] - truths["ate"]) > 10 * se


def _cells(columns: int) -> np.ndarray:
    return np.array([[(k >> j) & 1 for j in range(columns)] for k in range(2**columns)], float)


def _check(model: Any, x: np.ndarray, truth: np.ndarray) -> None:
    np.testing.assert_allclose(model.predict(x), truth, atol=1e-2)


def test_each_node_is_correctly_specified_at_a_million_rows() -> None:
    n = 1_000_000
    pop = _population(n, 2)
    rng, v, s, w = pop["rng"], pop["v"], pop["s"], pop["w"]
    a1 = rng.binomial(1, LAW.g1(w, v, s)).astype(float)
    l1 = rng.binomial(1, LAW.p_l(a1, w, v, s)).astype(float)
    a2 = rng.binomial(1, LAW.g2(a1, l1, w, v, s)).astype(float)
    y = rng.binomial(1, LAW.q2(a1, l1, a2, w, v, s)).astype(float)
    base = np.column_stack([w, v, s])
    cells3, cells4 = _cells(3), _cells(4)
    cw, cv, cs = cells3.T
    model = study.BinaryCellLogistic().fit(base, a1.astype(int))
    _check(model, cells3, LAW.g1(cw, cv, cs))
    for a in (0.0, 1.0):
        first = a1 == a
        # The first sequential regression: the true next-node value, a fraction.
        target = LAW.q2(a, l1[first], a, w[first], v[first], s[first])
        model = study.BinaryCellLogistic().fit(base[first], target)
        _check(model, cells3, LAW.q1(a, cw, cv, cs))
        x4 = np.column_stack([base[first], l1[first]])
        model = study.BinaryCellLogistic().fit(x4, a2[first].astype(int))
        dw, dv, ds, dl = cells4.T
        _check(model, cells4, LAW.g2(a, dl, dw, dv, ds))
        both = first & (a2 == a)
        model = study.BinaryCellLogistic().fit(
            np.column_stack([base[both], l1[both]]), y[both].astype(int)
        )
        _check(model, cells4, LAW.q2(a, dl, a, dw, dv, ds))
    # The mutation: a first sequential regression that omits the stratum group S is wrong.
    first = a1 == 1.0
    target = LAW.q2(1.0, l1[first], 1.0, w[first], v[first], s[first])
    plain = study.BinaryCellLogistic().fit(base[first][:, :2], target)
    assert np.max(np.abs(plain.predict(cells3[:, :2]) - LAW.q1(1.0, cw, cv, cs))) > 1e-2


def test_ltmle_hands_the_learner_the_designs_the_specification_reads(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    widths: list[int] = []
    fractional: list[tuple[int, int]] = []
    original = study.BinaryCellLogistic.fit

    def spy(self: Any, x: Any, y: Any, sample_weight: Any = None) -> Any:
        width = np.asarray(x).shape[1]
        widths.append(width)
        out = original(self, x, y, sample_weight)
        target = np.asarray(y, dtype=float)
        if np.any((target > 0.0) & (target < 1.0)):
            fractional.append((width, self.interactions))
        return out

    monkeypatch.setattr(study.BinaryCellLogistic, "fit", spy)
    cell = study.CELLS["L31"]
    frame = study.draw(cell, study.draw_seed("L31", 0, "design"))
    study.fit_rows("L31", 0, "linearized", frame, budget=1, stream="design")
    assert set(widths) <= {3, 4, 5}
    assert 3 in widths and 4 in widths
    # The sequential regressions (fractional targets) read (W, V, S) and are fitted saturated.
    assert fractional and set(fractional) == {(3, 3)}


@pytest.fixture(scope="module")
def draw_rows() -> dict[str, dict[str, Any]]:
    cell = study.CELLS["L31"]
    frame = study.draw(cell, study.draw_seed("L31", 0, "design"))
    rows: dict[str, dict[str, Any]] = {}
    for part in study.parts(cell):
        for row in study.fit_rows("L31", 0, part, frame, budget=1, stream="design"):
            rows[row["cell"].split("__", 1)[1]] = row
    return rows


def test_every_arm_reports_the_declared_df(draw_rows: dict[str, dict[str, Any]]) -> None:
    cell = study.CELLS["L31"]
    assert set(draw_rows) == set(cell.arm_names())
    for arm, row in draw_rows.items():
        assert row["withheld"] == 0, arm
        assert row["reference_df"] == study.declared_df(cell, arm) == 31.0


def test_two_psu_strata_make_linearized_brr_and_jkn_one_number(
    draw_rows: dict[str, dict[str, Any]],
) -> None:
    """With two PSUs per stratum both read sum_h (t_h1 - t_h2)^2 / n^2: an identity, not a
    second measurement (S1's IDENTITY_ARMS)."""
    brr, jkn = draw_rows["linearized_brr"], draw_rows["linearized_jkn"]
    assert jkn["std_error"] == pytest.approx(brr["std_error"], rel=1e-10)
    assert draw_rows["refit_jkn"]["std_error"] != pytest.approx(brr["std_error"], rel=1e-6)


def test_the_identity_arm_is_not_sized() -> None:
    cell = study.CELLS["L31"]
    assert study.identical_to(cell, "linearized_jkn") == "linearized_brr"
    assert study.sized_arms(cell) == ("linearized_brr", "refit_brr", "refit_jkn")
    assert study.CONFIGURATION["identities"]["rows"] == {"linearized_jkn": "linearized_brr"}


def test_the_refit_measures_its_own_variance(
    draw_rows: dict[str, dict[str, Any]], monkeypatch: pytest.MonkeyPatch
) -> None:
    """(R) BRR agrees with (L) BRR to first order and is not the same number; a refit route
    that silently returned the linearized variance would be (the deliberate mutation)."""
    from cleverly.inference.replicate import replicate_estimates

    refit, linear = draw_rows["refit_brr"]["std_error"], draw_rows["linearized_brr"]["std_error"]
    assert refit == pytest.approx(linear, rel=0.1)
    assert abs(refit / linear - 1.0) > 1e-4
    monkeypatch.setattr(
        study.LTMLE,
        "_replicate_refit",
        lambda self, data, estimates, *args, **kwargs: replicate_estimates(
            estimates, data.replicates
        ),
    )
    frame = study.draw(study.CELLS["L31"], study.draw_seed("L31", 0, "design"))
    (mutated,) = study.fit_rows("L31", 0, "refit_brr", frame, budget=1, stream="design")
    assert mutated["std_error"] == pytest.approx(linear, rel=1e-10)


def test_the_mutation_ratio_is_exact(draw_rows: dict[str, dict[str, Any]]) -> None:
    ratio = (
        draw_rows["jkn_with_jk1_constants"]["std_error"] / draw_rows["linearized_jkn"]["std_error"]
    )
    assert ratio == pytest.approx(math.sqrt(2 * 61 / 62), rel=1e-10)


def test_the_controls_read_their_own_variances(draw_rows: dict[str, dict[str, Any]]) -> None:
    from cleverly.inference.cluster import influence_variance

    cell = study.CELLS["L31"]
    frame = study.draw(cell, study.draw_seed("L31", 0, "design"))
    built = study.build_designs(frame)
    result = study._fit(study.longitudinal_data(built, "BRR"), 0)
    curve = result[study.TARGET].influence_curve
    iid = math.sqrt(influence_variance(curve, None))
    clustered = math.sqrt(influence_variance(curve, frame["psu"].to_numpy()))
    assert draw_rows["iid_control"]["std_error"] == pytest.approx(iid, rel=1e-10)
    assert draw_rows["cluster_ic_witness"]["std_error"] == pytest.approx(clustered, rel=1e-10)
    # The controls differ from the positive they pair with on the same curve.
    assert iid < draw_rows["linearized_brr"]["std_error"] < clustered


def test_the_learner_stays_inside_the_refit_rule() -> None:
    from cleverly.inference.cluster_jackknife import jackknife_learner

    assert jackknife_learner(study.BinaryCellLogistic())


def test_seed_streams_are_disjoint() -> None:
    seeds = {
        (stream, replicate): study.draw_seed("L31", replicate, stream)
        for stream in ("property", "pilot", "design")
        for replicate in range(200)
    }
    assert len(set(seeds.values())) == len(seeds)
    primary = {study.replicate_seed(study.STUDY, study.PRIMARY_SCENARIO, r) for r in range(200)}
    assert not primary & set(seeds.values())
    # The band's multiplier seeds, one per fit seed, meet neither.
    bands = {study.stream_seed(study.STUDY, "band", seed) for seed in seeds.values()}
    assert len(bands) == len(seeds)
    assert not bands & (set(seeds.values()) | primary)


def test_a_declared_run_waits_for_the_pilot(monkeypatch: pytest.MonkeyPatch) -> None:
    """The pilot is read; without PILOT_READ both declared entry points refuse."""
    assert study.PILOT_READ
    monkeypatch.setattr(study, "PILOT_READ", False)
    with pytest.raises(RuntimeError, match="pilot"):
        properties.generate_property_rows(n_jobs=1)
    with pytest.raises(RuntimeError, match="PILOT_READ"):
        study.draw_and_fit(replicates=study.PRIMARY_REPLICATES, n=study.PRIMARY_N)


def test_the_keys_cover_every_arm_once() -> None:
    keys = properties.keys(budget=2)
    assert len(keys) == 2 * len(study.parts(study.CELLS["L31"]))
    names = {name for key in keys for name in properties._cells_of(key)}
    assert names == {
        f"{study.FAMILY}/{study.cell_name('L31', arm)}" for arm in study.CELLS["L31"].arm_names()
    }


def _synthetic_pilot(withheld: int = 0, centre_shift: float = 0.0, extreme: bool = False) -> Any:
    """Pilot rows from a calibrated normal model: (L) on 4,000 draws, (R) on 400."""
    import pandas as pd

    rng = np.random.default_rng(7)
    cell = study.CELLS["L31"]
    sd = 0.05
    psi = study.TRUTHS[study.TARGET] + sd * rng.standard_normal(study.PILOT_DRAWS)
    se = (
        sd * (study.s1.c4(31.0) + centre_shift) * np.sqrt(rng.chisquare(31, study.PILOT_DRAWS) / 31)
    )
    rows = []
    for arm in cell.arm_names():
        draws = study.PILOT_REFIT_DRAWS if arm in study.REFIT else study.PILOT_DRAWS
        factor = {"iid_control": 0.68, "cluster_ic_witness": 1.24, "jkn_with_jk1_constants": 1.40}
        order = np.argsort(-np.abs(psi[:draws] - study.TRUTHS[study.TARGET]))
        dropped = set(order[:withheld]) if extreme else set(range(withheld))
        for r in range(draws):
            rows.append(
                {
                    "cell": study.cell_name("L31", arm),
                    "replicate": r,
                    "estimate": psi[r],
                    "std_error": se[r] * factor.get(arm, 1.0),
                    "withheld": int(arm == "refit_brr" and r in dropped),
                    "covered": int(abs(psi[r] - study.TRUTHS[study.TARGET]) <= 2.04 * se[r]),
                }
            )
    return pd.DataFrame(rows)


def test_the_pilot_decision_declares_a_calibrated_pilot() -> None:
    rows = _synthetic_pilot()
    reading = study.pilot_reading(rows, resamples=200)
    decision = study.pilot_decision(reading, study.control_reading(rows))
    assert decision.iloc[-1]["value"] == "declare"
    # At 4,000 (L) draws an exactly calibrated arm's pass clears the target; the (R) centre
    # is the (L) centre times a paired ratio known far better than either.
    assert (
        reading.set_index("arm").loc[list(study.sized_arms(study.CELLS["L31"])), "g0_pass"] > 0.95
    ).all()
    refit = reading.set_index("arm").loc["refit_brr"]
    assert refit["paired_ratio"] == pytest.approx(1.0) and refit["paired_ratio_se"] < 1e-12


def test_the_refit_centre_reads_the_shown_spread() -> None:
    """Withheld refits on the extreme draws shrink the shown spread: the (R) centre rises."""
    plain = study.pilot_reading(_synthetic_pilot(), resamples=200).set_index("arm")
    rows = _synthetic_pilot(withheld=6, extreme=True)
    reading = study.pilot_reading(rows, resamples=200).set_index("arm")
    refit = reading.loc["refit_brr"]
    assert refit["spread_ratio"] > 1.02
    # The centre is what the declared run's shown-draw ratio reads on those draws.
    group = rows.loc[rows["cell"] == study.cell_name("L31", "refit_brr")]
    shown = group.loc[group["withheld"] == 0]
    direct = shown["std_error"].mean() / shown["estimate"].std(ddof=1)
    linear = rows.loc[rows["cell"] == study.cell_name("L31", "linearized_brr")]
    base = linear["std_error"].mean() / linear["estimate"].std(ddof=1)
    first = linear.loc[linear["replicate"] < study.PILOT_REFIT_DRAWS].set_index("replicate")
    paired = first.loc[shown["replicate"], "std_error"].mean()
    expected = base * direct * first["estimate"].std(ddof=1) / paired
    assert refit["centre"] == pytest.approx(expected, rel=1e-10)
    # The mutation: without the spread ratio the centre would read the plain one.
    assert refit["centre"] / plain.loc["refit_brr", "centre"] > 1.02


def test_the_pilot_decision_extends_or_diagnoses() -> None:
    # Too many withheld refits: diagnose, never extend.
    rows = _synthetic_pilot(withheld=40)
    reading = study.pilot_reading(rows, resamples=200)
    decision = study.pilot_decision(reading, study.control_reading(rows))
    assert decision.iloc[-1]["value"] == "diagnose"
    # A centre off the band, known well: diagnose.
    rows = _synthetic_pilot(centre_shift=-0.08)
    reading = study.pilot_reading(rows, resamples=200)
    assert study.pilot_decision(reading, study.control_reading(rows)).iloc[-1]["value"] == (
        "diagnose"
    )
    # The same calibrated arm on 400 (L) draws only: its centre is too uncertain, so extend.
    short = rows = _synthetic_pilot()
    short = short.loc[short["replicate"] < 400]
    reading = study.pilot_reading(short, resamples=200)
    assert study.pilot_decision(reading, study.control_reading(short)).iloc[-1]["value"] == (
        "extend"
    )


def test_the_sizing_at_c4_matches_the_plan() -> None:
    """At c4(31) and normal kurtosis, each arm's G0 pass at R = 5,600 is about 0.999."""
    passed = study.g0_pass_at_pilot(study.s1.c4(31.0), 0.0, 3.0)
    assert passed > 0.999


def test_the_committed_pilot_recomputes_and_licenses_the_run(tmp_path: Any) -> None:
    """The pilot's reading files follow from its committed rows, and a read pilot declares."""
    import pandas as pd

    rows_path = study.PILOT_DIR / "pilot-rows.csv.gz"
    if not rows_path.exists():
        # Not yet piloted: the declared run must still refuse.
        assert not study.PILOT_READ
        return
    study.write_pilot_reading(pd.read_csv(rows_path), tmp_path)
    for name in ("pilot-reading.csv", "pilot-controls.csv", "pilot-decision.csv"):
        pd.testing.assert_frame_equal(
            pd.read_csv(tmp_path / name), pd.read_csv(study.PILOT_DIR / name), rtol=1e-10
        )
    rows = pd.read_csv(rows_path)
    plan = study.pilot_plan()
    factors = set()
    for part, (start, stop) in plan.items():
        arms = [arm for arm, _ in study.part_arms(study.CELLS["L31"], part[1])]
        for arm in arms:
            drawn = rows.loc[rows["cell"] == study.cell_name("L31", arm), "replicate"]
            # Every draw from the start up, with none missing and none repeated.
            assert drawn.min() == start
            assert drawn.is_unique and len(drawn) == drawn.max() + 1 - start
        # The declared plan, or an extension of it within the cap.
        factor, remainder = divmod(int(drawn.max()) + 1 - start, stop - start)
        assert remainder == 0 and 1 <= factor <= study.PILOT_EXTENSION_CAP
        factors.add(factor)
    # An extension doubles every part together.
    assert len(factors) == 1
    decision = pd.read_csv(study.PILOT_DIR / "pilot-decision.csv")
    if study.PILOT_READ:
        assert decision.iloc[-1]["value"] == "declare"


def test_the_summary_reads_arms_with_withheld_refits() -> None:
    """A withheld refit leaves the paired SE-ratio interval readable (design review 3, B1).

    The committed pilot's (R) BRR rows hold withheld draws; summarizing them as the declared
    run does must give a finite paired ratio rather than raise on the dropped draws.
    """
    import pandas as pd

    from tests.studies.evidence import property_failures as failures
    from tests.studies.evidence.properties import REPLICATE_COLUMNS

    rows_path = study.PILOT_DIR / "pilot-rows.csv.gz"
    if not rows_path.exists():
        pytest.skip("not yet piloted")
    rows = pd.read_csv(rows_path, low_memory=False)
    rows = rows.loc[rows["replicate"] < 800].copy()
    rows["requested_replicates"] = 800
    rows = rows.reindex(columns=[*REPLICATE_COLUMNS, *study.EXTRA_COLUMNS]).sort_values(
        ["property", "cell", "replicate"], ignore_index=True
    )
    rows["trigger"] = rows["trigger"].fillna("")
    rows = failures.stamp(rows, None)
    exhausted = {name for name, _ in failures.exhausted(rows, None)}
    kept, kept_records, _, _ = failures.set_aside(
        rows, None, exhausted, bound=float(properties.FAILURE_BOUND)
    )
    failures.reconcile(kept, kept_records, derived=getattr(properties, "DERIVED_CELLS", None))
    summary = properties.summarize_properties(kept).set_index("cell")
    refit = summary.loc[study.cell_name("L31", "refit_brr")]
    assert refit["withheld_draws"] > 0
    paired = refit[["paired_se_ratio", "paired_se_ratio_ci_lower", "paired_se_ratio_ci_upper"]]
    assert np.isfinite(paired.to_numpy(dtype=float)).all()
