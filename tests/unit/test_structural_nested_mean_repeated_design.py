"""The declared design of ``structural-nested-mean-repeated`` (X165-F10b, route (d)).

Every number here is fixed before the declared run.  The test checks:

(a) the record, the fits and the cells: every declared cell is a published cell, the five-fold
    arm and the witnesses included, and the property streams are distinct;
(b) the pairing: every paired fit set draws the base study's sample of its paired fit set, row
    for row; the ``L`` ladder and the primary draw their own;
(c) the witnesses: on a fit, ``nospread`` reads ``median(s_r^2)``, ``indep`` that over ``S``, and
    ``draw0`` the first split; the shipped variance carries a spread term, and ``indep`` sits at
    most ``1 / sqrt(11)`` of the shipped SE, so its cells must fail the band; the split check
    refuses a dropped split and a duplicate one;
(d) the support key each setup records under ``CLEVERLY_SUPPORT_RECORD``, ``units`` as a range;
(e) the sizing rule: its legs equal the shared function, the arm-pooled family reaches 8,000 or
    less on the plan's scratch pilot shifts, pooling raises the count over the 2 x 11 arm alone,
    and a deliberate shift moves it; the ladder family's declared chance at 1,500 replicates;
    when ``pilot/sizing.json`` is committed, it is the rule's output on the committed pilot and
    the counts the properties read;
(f) the budget in CPU-hours, with its machine named;
(g) a smoke of every fit set at two replicates through the shared summary.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pandas as pd
import pytest

from cleverly._support import RECORD_ENVIRONMENT_VARIABLE
from tests.studies import canonical_structural_nested_mean as base
from tests.studies import structural_nested_mean_laws as laws
from tests.studies import structural_nested_mean_properties as base_properties
from tests.studies import structural_nested_mean_repeated as study
from tests.studies import structural_nested_mean_repeated_properties as properties
from tests.studies import structural_nested_mean_repeated_run as run
from tests.studies.canonical_full_refit_bootstrap import calibration_pass_probability
from tests.studies.evidence import replication
from tests.studies.evidence.registry import Margins, registered

# ------------------------------------------------------------------------------- (a) record


def test_the_declared_numbers() -> None:
    record = study.STUDY
    assert record.slug == "structural-nested-mean-repeated"
    assert (record.n, record.replicates) == (2_000, 1_600)
    assert record.implementation != base.IMPLEMENTATION
    assert record.reference is None and record.pending_reference is None
    assert record.publication_policy == "reporting"
    assert record.margins == Margins()
    assert record.calibration_efficiency_ratio is False
    assert record.failure_bound == {study.IMPLEMENTATION: 0.01}
    assert (study.OUTER_FOLDS, study.REPEATS, study.FIVE_FOLDS) == (2, 11, 5)
    assert study.REPEATS % 2 == 1
    assert study.SETUPS == ("S2", "H", "P", "M", "L")
    assert study.LADDER_SETUPS == ("S2", "H", "L")
    assert study.PAIRED_LADDER_SETUPS == ("S2", "H")
    assert tuple(study.LADDER) == (500, 2_000, 8_000)
    assert study.UNITS_FLOOR == 500
    assert len(study.CALIBRATION_LABELS) == 29
    assert len(study.LADDER_LABELS) == 19
    assert properties.LADDER_REPLICATES == 1_500
    assert properties.PLANNED_REPLICATES == 8_000
    assert record.property_artifacts == (
        "paired-readings.csv",
        "split-redraws.csv",
        "split-spread.csv",
    )
    assert study.EXPECTED_RED == ()
    assert properties.PROPERTY_RULES and properties.PROPERTY_WITNESS is not None


def test_the_study_is_registered() -> None:
    """Registered with the committed run, its rows and its support rows."""
    assert study.STUDY in registered()


def test_the_seeds_are_the_studys_own() -> None:
    others = {
        seed
        for record in registered()
        if record.slug != study.STUDY.slug
        for seed in (record.seed, record.resampling_seed)
        if seed is not None
    }
    assert study.SEED not in others
    assert study.RESAMPLING_SEED not in others
    assert study.SEED != study.RESAMPLING_SEED


def test_the_declared_cells_are_the_published_cells() -> None:
    declared = {(cell.property, cell.cell) for cell in properties.declared_cells()}
    published = {
        (family, cell)
        for family, cells in study.PROPERTY_CELLS.items()
        if family != "root_n_rate"
        for cell in cells
    }
    assert declared == published
    assert len(published) == 29 * 2 * 3 + 19 * 3 + 29 * 3 + 19 * 3 * 3
    for cell in properties.declared_cells():
        assert cell.estimand in cell.dgp.truth()
    named = {name for names in properties.FIT_SET_CELLS.values() for name in names}
    assert named == {f"{family}/{cell}" for family, cell in declared}


def test_the_property_streams_are_distinct() -> None:
    streams: dict[tuple[str, int], set[str]] = {}
    for cell in properties.declared_cells():
        streams.setdefault((cell.dgp.name, cell.seed), set()).add(cell.property)
    assert all(len(families) == 1 for families in streams.values())


# ------------------------------------------------------------------------------ (b) pairing


def test_every_fit_set_draws_its_base_sample() -> None:
    assert base.STUDY.resampling_seed == properties.PAIRED_SAMPLE_SEED
    assert set(properties.PAIRED_FIT_SETS.values()) <= set(base_properties.FIT_SETS)
    for name, paired in properties.PAIRED_FIT_SETS.items():
        assert properties.FIT_SETS[name].n == base_properties.FIT_SETS[paired].n
        assert properties.FIT_SETS[name].setup == base_properties.FIT_SETS[paired].setup
    for name in ("calibration_s2", "five_fold_l", "ladder_h_n_500"):
        for replicate in (0, 7):
            pd.testing.assert_frame_equal(
                properties.draw(name, replicate),
                base_properties.draw(properties.PAIRED_FIT_SETS[name], replicate),
            )


def test_the_covariate_feature_ladder_draws_its_own_samples() -> None:
    """``L`` has no base ladder: its rungs draw this study's own stream, apart from the base
    calibration sample of ``L`` and from each other."""
    unpaired = {name for name in properties.FIT_SETS if name not in properties.PAIRED_FIT_SETS}
    assert unpaired == {f"ladder_l_n_{size}" for size in study.LADDER}
    seeds = {properties.sample_seed(name, 0) for name in unpaired}
    assert len(seeds) == 3
    assert properties.sample_seed("ladder_l_n_2000", 0) != base_properties.sample_seed(
        "calibration_l", 0
    )
    assert not properties.draw("ladder_l_n_2000", 0).equals(properties.draw("calibration_l", 0))


def test_the_primary_draws_its_own_samples() -> None:
    for scenario in ("s2", "l"):
        ours, _ = study.draw_scenario(scenario, 200, 0)
        theirs, _ = base.draw_scenario(scenario, 200, 0)
        assert not ours.equals(theirs)
    assert run.pilot_seed("n2000", "S2", 0) != properties.sample_seed("calibration_s2", 0)


# ---------------------------------------------------------------------------- (c) witnesses


@pytest.fixture(scope="module")
def repeated_fit() -> Any:
    return study.fit("H", laws.sample("H", 500, 5))


def test_the_witness_readings_are_the_declared_variances(repeated_fit: Any) -> None:
    result = repeated_fit
    names = laws.setup("H").estimands
    study.require_splits(result, names, folds=2, repeats=11)
    strict = 0
    for name in names:
        readings = properties.witness_readings(result, name)
        parts = [repeat.estimates[name] for repeat in result._repeats]
        within = float(np.median([part.std_error**2 for part in parts]))
        shipped = result[name]
        assert readings["nospread"][1] ** 2 == pytest.approx(within, rel=1e-12)
        assert readings["indep"][1] ** 2 == pytest.approx(within / 11, rel=1e-12)
        assert readings["indep"][0] == readings["nospread"][0] == float(shipped.psi)
        assert readings["draw0"][:2] == (float(parts[0].psi), float(parts[0].std_error))
        # The shipped variance is the median of s_r^2 plus the squared displacement, so it is
        # at least median(s_r^2): the spread term is present, and nonzero on some estimand.
        assert float(shipped.std_error) >= readings["nospread"][1] * (1 - 1e-12)
        strict += float(shipped.std_error) > readings["nospread"][1] * (1 + 1e-6)
        # The collapsed variance sits at most 1/sqrt(11) of the shipped SE, so an ``indep`` cell
        # reads an SE ratio near 0.3 and fails the band at any declared R.
        assert readings["indep"][1] <= float(shipped.std_error) / math.sqrt(11) * (1 + 1e-12)
        low, high = (float(value) for value in shipped.ci)
        ratio = readings["indep"][1] / float(shipped.std_error)
        assert readings["indep"][3] - readings["indep"][2] == pytest.approx(
            (high - low) * ratio, rel=1e-12
        )
    assert strict >= 1


def test_a_dropped_split_is_refused(repeated_fit: Any) -> None:
    """Witness: the split check fails a fit that is not the declared 2 x 11."""
    with pytest.raises(study.SplitMismatch):
        study.require_splits(repeated_fit, [], folds=2, repeats=10)
    with pytest.raises(study.SplitMismatch):
        study.require_splits(repeated_fit, [], folds=5, repeats=11)


def _with_split(result: Any, index: int, folds: Any) -> Any:
    """``result`` with split ``index`` replaced by one whose outer folds are ``folds``."""
    repeats = list(result.repeats)
    repeats[index] = SimpleNamespace(folds=folds)
    return SimpleNamespace(inference_status=result.inference_status, repeats=repeats)


def test_a_duplicate_split_is_refused(repeated_fit: Any) -> None:
    """Witness: two splits that hold out the same rows are one split, whatever their labels."""
    first = repeated_fit.repeats[0].folds
    study.require_splits(_with_split(repeated_fit, 1, repeated_fit.repeats[1].folds), [],
                         folds=2, repeats=11)  # fmt: skip
    with pytest.raises(study.SplitMismatch, match="10 distinct splits of 11"):
        study.require_splits(_with_split(repeated_fit, 1, first), [], folds=2, repeats=11)
    swapped = SimpleNamespace(assignment=1 - np.asarray(first.assignment), n_folds=2)
    with pytest.raises(study.SplitMismatch, match="10 distinct splits of 11"):
        study.require_splits(_with_split(repeated_fit, 1, swapped), [], folds=2, repeats=11)


# -------------------------------------------------------------------------- (d) support key


def _records(directory: Path) -> list[dict[str, Any]]:
    return [
        json.loads(line)
        for path in directory.glob("*.jsonl")
        for line in path.read_text().splitlines()
    ]


@pytest.mark.parametrize("arm", ["repeated", "five_fold"])
def test_each_setup_records_its_declared_support_key(
    arm: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    declarations = study.SUPPORT_KEYS if arm == "repeated" else study.FIVE_FOLD_SUPPORT_KEYS
    folds, repeats = (2, 11) if arm == "repeated" else (5, 1)
    assert set(declarations) == set(study.SETUPS)
    for name, declared in declarations.items():
        directory = tmp_path / name
        monkeypatch.setenv(RECORD_ENVIRONMENT_VARIABLE, str(directory))
        study.fit(name, laws.sample(name, 500, 11), folds=folds, repeats=repeats)
        outcomes = [r for r in _records(directory) if r["record"] == "fit_outcome"]
        assert len(outcomes) == 1, name
        key = outcomes[0]["key"]
        family = {"blips", "end_of_study", *(("regimens", "static") if declared.regimens else ())}
        assert key["engine"] == ["snmm"], name
        assert set(key["family"]) == family, name
        assert key["splitting"] == list(declared.splitting), name
        assert tuple(key["treatment"]) == ("2", "2"), name
        assert (key["weighting"], key["dependence"]) == ("none", "iid"), name
        options = dict(map(tuple, key["options"]))
        assert options.pop("covariate_features") == declared.covariate_features, name
        units = options.pop("units", None)
        if arm == "repeated":
            # Every key is n-specific; the rows read ``units`` as a range.
            assert units is not None and int(units) >= study.UNITS_FLOOR, name
        else:
            # The realized fold count joined the key after the declaration (X310).
            assert options.pop("single_split_folds") == folds, name
        assert options == dict(declared.options), name
        assert outcomes[0]["learners"]["outcome"] == "cleverly.learners.glm.GLM"
        assert outcomes[0]["learners"]["treatment"] == "cleverly.learners.glm.GLM"


# ------------------------------------------------------------------------------ (e) sizing

#: The paired shift ranges of the plan's scratch pilot (section 0, 800 draws per setup at
#: n = 2,000): the upper end of each setup's 2 x 11 minus 10-fold SE-ratio shift, and its
#: bootstrap SE.  They stand in for the declared pilot, which has not run, to show where the
#: rule lands; the committed pilot replaces them in ``test_the_committed_sizing``.
SCRATCH_SHIFT: dict[str, tuple[float, float]] = {
    "S2": (0.0107, 0.003),
    "H": (0.0102, 0.003),
    "P": (0.0119, 0.004),
    "M": (0.0098, 0.004),
    "L": (0.0092, 0.003),
}
#: The relative SD of the reported SE the base pilot reads on these labels (0.03 to 0.08).
SCRATCH_NOISE = 0.08
#: The SE of a paired standardized-bias shift at 800 draws: the bias of one arm has SE
#: ``1 / sqrt(800)``, and the paired correlation of 0.99 leaves well under half of it.
SCRATCH_BIAS_SE = 0.02


#: The five-fold arm's scratch shift: none, at the 2 x 11 arm's bootstrap SE (the plan's
#: section 0 reads k5 within 0.005 of k10).
SCRATCH_K5 = (0.0, 0.003)


def _scratch_shifts(extra: float = 0.0, k5_extra: float = 0.0) -> pd.DataFrame:
    rows = []
    for label, (setup, estimand) in study.TARGETS.items():
        for arm, (shift, error), more in (
            ("r11", SCRATCH_SHIFT[setup], extra),
            ("k5", SCRATCH_K5, k5_extra),
        ):
            rows.append(
                {
                    "pilot": "n2000",
                    "label": label,
                    "setup": setup,
                    "estimand": estimand,
                    "arm": arm,
                    "noise": SCRATCH_NOISE,
                    "ratio_shift": shift + more,
                    "ratio_shift_se": error,
                    "bias_shift": 0.0,
                    "bias_shift_se": SCRATCH_BIAS_SE,
                }
            )
    return pd.DataFrame(rows)


def _pooled(shifts: pd.DataFrame) -> list[run.SizedCell]:
    committed = run.committed_cells()
    return [
        cell for arm in run.SIZED_ARMS.values() for cell in run.sized_cells(shifts, arm, committed)
    ]


def test_the_cell_legs_agree_with_the_shared_function() -> None:
    for rho in (0.97, 1.0, 1.03):
        for noise in (0.0, 0.06):
            mine = float(run.ratio_leg(rho, noise, 2_000) * run.coverage_leg(0.95, 2_000))
            shared = calibration_pass_probability(
                2_000, true_se_ratio=rho, coverage=0.95, se_noise=noise
            )
            assert mine == pytest.approx(shared, rel=1e-9)


def test_the_rule_reaches_the_costed_count_on_the_scratch_shifts() -> None:
    committed = run.committed_cells()
    assert list(committed.index) == list(study.CALIBRATION_LABELS)
    assert (committed["replicates"] >= 7_994).all()
    cells = _pooled(_scratch_shifts())
    assert len(cells) == 58
    assert max(cell.ratio for cell in cells) < 1.03
    replicates = run.sized_replicates(cells)
    assert replicates is not None
    assert 4_000 <= replicates <= properties.PLANNED_REPLICATES
    assert run.family_pass(cells, replicates) >= run.FAMILY_FLOOR
    assert run.family_pass(cells, replicates - run.GRAIN) < run.FAMILY_FLOOR


def test_pooling_the_arms_raises_the_count() -> None:
    """Witness: the 2 x 11 arm alone reaches the floor at a smaller R than the 58-cell pool, so
    a per-arm rule would leave the pooled family below 0.95 (design review 1, finding 1)."""
    shifts = _scratch_shifts()
    alone = run.sized_replicates(run.sized_cells(shifts, "r11", run.committed_cells()))
    pooled = run.sized_replicates(_pooled(shifts))
    assert alone is not None and pooled is not None and pooled > alone
    assert run.family_pass(_pooled(shifts), alone) < run.FAMILY_FLOOR


def test_a_deliberate_shift_moves_the_rule() -> None:
    """Witness: a shift of 0.03 more on either arm pushes its ratios toward the band's edge, so
    the pooled rule asks for more replicates, and 0.06 more trips the ratio screen that sends
    the pilot to review."""
    plain = run.sized_replicates(_pooled(_scratch_shifts()))
    for moved_shifts in (_scratch_shifts(0.03), _scratch_shifts(k5_extra=0.03)):
        moved = run.sized_replicates(_pooled(moved_shifts))
        assert moved is None or (plain is not None and moved > plain)
    far = run.sized_cells(_scratch_shifts(0.06), "r11", run.committed_cells())
    reasons = run.review_reasons(pd.DataFrame(columns=["pilot", "arm"]), {"repeated": far})
    assert reasons


def test_the_ladder_rung_screen_reads_the_base_rule() -> None:
    assert run.ladder_pass(properties.LADDER_REPLICATES, 0.95) >= run.LADDER_PASS_FLOOR
    assert run.ladder_pass(properties.LADDER_REPLICATES, 0.92) < run.LADDER_PASS_FLOOR


#: The scratch coverage of every 500 rung: the lowest committed ten-fold coverage of the ladder
#: labels, so the declared chance is read on the low side.
SCRATCH_SMALL_COVERAGE = 0.943


def test_the_ladder_family_chance_is_declared() -> None:
    """The 57 rungs pass together with chance at least 0.95 at 1,500 replicates on the scratch
    coverages, against about 0.7 at the base study's 1,000 (design review 1, finding 2)."""
    cells = run.sized_cells(_scratch_shifts(), "r11", run.committed_cells())
    small = pd.DataFrame(
        {"pilot": "n500", "arm": "r11", "label": list(study.LADDER_LABELS),
         "coverage": SCRATCH_SMALL_COVERAGE}
    )  # fmt: skip
    coverages = run.ladder_coverages(small, cells)
    assert len(coverages) == 57 and not any(np.isnan(list(coverages.values())))
    declared = run.ladder_family_pass(coverages, properties.LADDER_REPLICATES)
    print(f"\nladder family pass {declared:.4f} at {properties.LADDER_REPLICATES}")
    assert declared >= 0.95
    assert run.ladder_family_pass(coverages, 1_000) < declared - 0.1


def test_the_pilots_are_declared() -> None:
    assert run.PILOTS["n2000"] == run.Pilot(study.SETUPS, 2_000, 800, ("r11", "k10", "k5"))
    assert run.PILOTS["n500"] == run.Pilot(("S2", "H", "L"), 500, 1_000, ("r11", "k10"))
    assert run.PILOTS["n8000"] == run.Pilot(("S2", "H"), 8_000, 200, ("r11",))
    assert run.ARMS == {"r11": (2, 11), "k10": (10, 1), "k5": (5, 1)}
    chunks = run.pilot_chunks()
    assert (
        len(chunks) == len({run.chunk_name(chunk) for chunk in chunks}) == 5 * 32 + 3 * 40 + 2 * 8
    )


def test_the_committed_sizing() -> None:
    """The committed ``sizing.json`` is the rule's output on the committed pilot readings, and
    the properties read its counts.  Before the pilot runs, no file exists, the counts read the
    costed 8,000 and a declared run refuses."""
    path = properties.SIZING_FILE
    if not path.exists():
        assert not properties.SIZED
        assert properties.CALIBRATION_REPLICATES == properties.PLANNED_REPLICATES
        with pytest.raises(SystemExit, match="no sized counts"):
            properties.require_sized()
        return
    sizing = json.loads(path.read_text(encoding="utf-8"))
    readings = pd.read_csv(path.parent / "readings.csv.gz")
    result = run.size(readings)
    assert result["rule"] == sizing["rule"]
    assert result["replicates"] == sizing["replicates"]
    assert result["review"] == sizing["review"]
    assert result["ladder_pass"] == sizing["ladder_pass"]
    assert result["replicates"]["repeated"] == result["replicates"]["five_fold"]
    if sizing["rule"] == "sized":
        assert properties.SIZED
        assert sizing["replicates"]["repeated"] == properties.CALIBRATION_REPLICATES
        assert sizing["replicates"]["five_fold"] == properties.FIVE_FOLD_REPLICATES


# ------------------------------------------------------------------------------ (f) budget

#: CPU seconds per fit in the 4-core Claude Cloud container of the plan's section 0 (Intel Xeon
#: at 2.10 GHz, single-threaded OpenBLAS, ``time.process_time``), which is 1.6 to 2.1 times
#: slower than the base study's pilot machine.  ``(arm, n) -> setup -> seconds``.
SECONDS_PER_FIT: dict[tuple[str, int], dict[str, float]] = {
    ("r11", 2_000): {"S2": 0.288, "H": 0.445, "P": 0.388, "M": 0.340, "L": 0.328},
    ("k10", 2_000): {"S2": 0.141, "H": 0.193, "P": 0.169, "M": 0.166, "L": 0.141},
    ("k5", 2_000): {"S2": 0.094, "H": 0.113, "P": 0.098, "M": 0.094, "L": 0.091},
    ("r11", 500): {"S2": 0.161, "H": 0.218, "L": 0.218},
    ("k10", 500): {"S2": 0.082, "H": 0.106, "L": 0.078},
    ("r11", 8_000): {"S2": 0.644, "H": 0.939, "L": 0.789},
}
#: How the ``L`` figures at 500 and 8,000 were set: the plan's ``L`` time at n = 2,000 scaled by
#: the ratio of ``L`` fits at that size to n = 2,000, timed on one core of a Claude Cloud
#: container on 2026-12-17 (r11 0.160 / 0.241 and 0.580 / 0.241; k10 0.066 / 0.120).
L_SCALING = "measured ratio to n = 2,000"
#: The estimator CPU-hours of the whole study at the costed 8,000, in those units.
BUDGET_CPU_HOURS = 8.55
#: The allowance for drawing, writing and support records (plan section 2.7).
OVERHEAD = 1.3


def cpu_hours(replicates: int | None = None, five_fold: int | None = None) -> dict[str, float]:
    """Each part of the study in CPU-hours, from :data:`SECONDS_PER_FIT`."""
    repeated = properties.CALIBRATION_REPLICATES if replicates is None else replicates
    single = properties.FIVE_FOLD_REPLICATES if five_fold is None else five_fold
    fit = SECONDS_PER_FIT
    seconds = {
        "pilot n2000": run.PILOTS["n2000"].draws
        * sum(fit[(arm, 2_000)][s] for arm in run.PILOTS["n2000"].arms for s in study.SETUPS),
        "pilot n500": run.PILOTS["n500"].draws
        * sum(
            fit[(arm, 500)][s] for arm in run.PILOTS["n500"].arms for s in run.PILOTS["n500"].setups
        ),
        "pilot n8000": run.PILOTS["n8000"].draws
        * sum(fit[("r11", 8_000)][s] for s in run.PILOTS["n8000"].setups),
        "primary": study.PRIMARY_REPLICATES * sum(fit[("r11", 2_000)].values()),
        "calibration": repeated * sum(fit[("r11", 2_000)].values()),
        "five_fold": single * sum(fit[("k5", 2_000)].values()),
        "ladders": properties.LADDER_REPLICATES
        * sum(fit[("r11", n)][s] for n in study.LADDER for s in study.LADDER_SETUPS),
    }
    return {name: value / 3600.0 for name, value in seconds.items()}


def test_the_budget_is_declared() -> None:
    parts = cpu_hours(8_000, 8_000)
    total = sum(parts.values())
    print(f"\nbudget {total:.2f} estimator CPU-hours, {total * OVERHEAD:.1f} with overhead")
    for name, value in parts.items():
        print(f"  {name}: {value:.3f}")
    assert total == pytest.approx(BUDGET_CPU_HOURS, rel=0.02)
    assert total * OVERHEAD < 12.0


# ------------------------------------------------------------------------------- (g) smoke


@pytest.mark.filterwarnings("ignore::RuntimeWarning")
def test_a_smoke_fits_every_fit_set_and_reads_every_cell() -> None:
    """Two replicates per fit set: a bootstrap resample of two can hold one draw twice, whose
    spread is zero, so the summary's ratio warnings are expected at this size."""
    with replication.recording(study.IMPLEMENTATION, witness=properties.PROPERTY_WITNESS):
        fitted = properties._fitted_rows(n_jobs=1, budget=2)
    rows = properties._with_controls(fitted)
    assert set(fitted["fit_set"]) == set(properties.FIT_SETS)
    assert (fitted.loc[fitted["fit_set"].str.startswith("five"), "splits"] == 1).all()
    assert (fitted.loc[~fitted["fit_set"].str.startswith("five"), "splits"] == 11).all()
    summary = properties.summarize_properties(rows)
    published = {(family, cell) for family, cells in study.PROPERTY_CELLS.items() for cell in cells}
    assert set(zip(summary["property"], summary["cell"], strict=True)) == published
    witness = summary.loc[summary["property"] == study.WITNESS_FAMILY]
    assert (witness.loc[witness["role"] == "diagnostic", "passed"]).all()
    redraws = properties.split_redraws(fitted)
    assert set(redraws["fit_set"]) == set(properties.FIT_SETS)
    spread = properties.split_spread(fitted)
    repeated_cells = {
        cell
        for cell in study.PROPERTY_CELLS["interval_calibration"]
        if cell.endswith("__correctly_specified") and study.FIVE_FOLD_SUFFIX + "__" not in cell
    } | set(study.PROPERTY_CELLS["root_n_and_efficiency"])
    assert set(spread["cell"]) == repeated_cells
    assert (spread["fits"] == 2).all()
    assert (spread["mean_shipped_to_nospread_se"] >= 1.0 - 1e-12).all()
    # The spread term is present at study scale: the shipped SE exceeds nospread somewhere.
    assert (spread["shipped_exceeds_nospread_share"] > 0).any()
    # The paired reading joins on replicate against the base rows of the paired cell.
    # The repeated rows stand in for the base rows here, so each cell pairs with itself.
    base_rows = rows.loc[
        (rows["role"] == "positive") & ~rows["cell"].str.contains(study.FIVE_FOLD_SUFFIX + "__")
    ]
    paired = properties.paired_readings(rows, base_rows=base_rows)
    calibration = paired.loc[paired["cell"].str.endswith("__correctly_specified")]
    assert (calibration["paired_replicates"] == 2).all()
    # A cell with no base partner publishes no paired row.
    only_calibration = base_rows.loc[base_rows["property"] == "interval_calibration"]
    paired = properties.paired_readings(rows, base_rows=only_calibration)
    assert set(paired["property"]) == {"interval_calibration"}


def test_the_primary_fit_is_the_declared_repeated_fit() -> None:
    key = ("s2", 0, study.PRIMARY_N)
    rows = study._replicate(key, study.draw_scenario("s2", study.PRIMARY_N, 0))
    assert [row["estimand"] for row in rows] == list(study.SCENARIOS["s2"])
    assert {row["implementation"] for row in rows} == {study.IMPLEMENTATION}
