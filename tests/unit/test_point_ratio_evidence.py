"""Tie the point ratio matcher to scored pointwise intervals in committed studies."""

import csv
from dataclasses import replace
from pathlib import Path

from cleverly._support import MeasuredTarget, registered_rows
from cleverly._support_rows import POINT_RATIOS, point_ratio_study

CANONICAL = Path(__file__).parents[1] / "canonical"
C11 = "ctmle_oat_per_arm_parametric"
EXTENSIONS = C11 + "_extensions"
BINARY = ("",)
MEDIUM = ("[low vs high]", "[medium vs high]")
MID = ("[low vs high]", "[mid vs high]")

# Independent of the production inventory. Primary summaries name the implementation
# explicitly. Property studies encode the procedure and target together in the cell.
# fmt: off
# Row, directory, implementation suffix, scored scenario, arm labels.
PRIMARY = (
    ("T01.binary", "tmle3", "", "binary", BINARY),
    ("T02.binary", "five_fold_cvtmle", "-five-fold-cvtmle", "binary", BINARY),
    ("T05.binary", "repeated_crossfit", "-repeated-cvtmle", "binary", BINARY),
    ("T06", "tmle_weighted", "-weighted-tmle", "binary_biased_sample", BINARY),
    ("T08", "multi_arm_tmle3", "-multi-arm-tmle", "multi_arm_binary", MEDIUM),
    ("T26.binary", "tmle_mar_arm_indexed_cvtmle", "-stacked-mar-arm-indexed-cvtmle", "binary_mar_two_arm_stacked", BINARY),
    ("T26.three_arm", "tmle_mar_arm_indexed_cvtmle", "-stacked-mar-arm-indexed-cvtmle", "binary_mar_three_arm_stacked", MID),
    ("T30", "tmle_cde", "-cde-tmle", "binary_cde_z0_mar", BINARY),
    ("T30", "tmle_cde", "-cde-tmle", "binary_cde_z1_mar", BINARY),
    ("T31", "known_mechanism", "-known-mechanism", "binary_q_correct", BINARY),
    ("D02", "multi_arm_drtmle", "-multi-arm-drtmle", "multi_arm_binary_drtmle", MEDIUM),
    ("D12", "multi_arm_drtmle_foldwise", "-drtmle-foldwise", "multi_arm_binary_drtmle", MEDIUM),
    ("D09", "drtmle_mar_multi_arm", "-multi-arm-mar-drtmle", "three_arm_mar_randomized", MID),
    ("D10.outcome", "drtmle_composite", "-composite-drtmle", "binary_observational_mar", BINARY),
    ("D10.outcome_treatment", "drtmle_composite", "-composite-drtmle", "binary_mar_outcome_and_treatment", BINARY),
    ("D10.three_arm", "drtmle_composite", "-composite-drtmle", "three_arm_mar_outcome_and_treatment", MID),
    ("C11.binary", C11, "-ctmle-oat-per-arm-parametric", "binary_active", BINARY),
    ("C11.k_arms", EXTENSIONS, "-ctmle-oat-per-arm-parametric-extensions", "three_arm_active", ("[1 vs 0]", "[2 vs 0]")),
)
# fmt: on


def _coverage(directory: str, filename: str, **fields: str) -> None:
    with (CANONICAL / directory / filename).open(encoding="utf-8", newline="") as stream:
        matches = [r for r in csv.DictReader(stream) if fields.items() <= r.items()]
    assert len(matches) == 1, (directory, fields)
    # Check measurement only. Some measured intervals carry calibration limitations.
    assert 0 < float(matches[0]["coverage"]) <= 1, (directory, fields)


def _positive(directory: str, cell: str, prop: str = "interval_calibration") -> None:
    _coverage(directory, "properties.csv", property=prop, cell=cell, role="positive")


def _require_cell(
    name: str, cell: str, kind: str, top: int = 1, ref: int = 0, z: int | None = None
) -> None:
    row = next(r for r in registered_rows() if r.id == name)
    stacked = "stacked" in row.key.splitting
    repeats = 3 if name == "T05.binary" else 5 if name.endswith(".repeated") else 1

    def match(cells: tuple[str, ...]) -> str | None:
        return point_ratio_study(
            replace(row, cells=cells),
            row.key,
            kind=kind,
            top=top,
            bottom=ref,
            reference=ref,
            stacked=stacked,
            folds=5 if stacked else 1,
            repeats=repeats,
            alpha=0.05,
            intermediate=z,
        )

    assert cell in row.cells
    assert match((cell,)) is not None, (name, cell)
    assert match(tuple(c for c in row.cells if c != cell)) is None, (name, cell)
    if name == "T31":
        # This real, positive coverage cell on the same row measures an ATE percentile.
        unrelated = "ate__known_g__q_wrong__percentile"
        _positive("known_mechanism", unrelated, "bootstrap_coverage")
        assert unrelated in row.cells
        assert match((unrelated,)) is None


def test_primary_ratio_coverage() -> None:
    for name, directory, suffix, scenario, arms in PRIMARY:
        z = int("z1" in scenario) if name == "T30" else None
        for top, arm in enumerate(arms, start=1):
            for kind in ("rr", "or"):
                _require_cell(name, scenario, kind, top, z=z)
                scenarios = (scenario, "binary_q_wrong") if name == "T31" else (scenario,)
                for law in scenarios:
                    _coverage(
                        directory,
                        "summary.csv",
                        implementation="cleverly" + suffix,
                        scenario=law,
                        estimand=kind + arm,
                    )


def test_cluster_and_corrected_ratio_coverage() -> None:
    for kind in ("rr", "or"):
        _require_cell("T12", "few_cluster_reference", kind)
        assert POINT_RATIOS["T12"].procedure == "normal_reference"
        for law in ("equal10_arms", "unequal_crt", "unequal_informative"):
            for count in (40, 60, 100):
                cell = f"tmle_in_sample-log_{kind}__{law}__j{count}__normal_reference"
                _positive("clustered_in_sample_tmle", cell, "few_cluster_reference")

        _positive(C11, f"shared_prognosis__log_{kind}__corrected")
        for row, directory, design in (
            ("C11.stacked", C11 + "_crossfit", "crossfit_1500"),
            ("C11.weighted", EXTENSIONS, "weighted"),
        ):
            cell = f"{design}__log_{kind}__corrected"
            _require_cell(row, cell, kind)
            _positive(directory, cell)
        for arm in (0, 2):
            cell = f"three_arm__log_{kind}_{arm}_vs_1__corrected"
            _require_cell("C11.k_arms", cell, kind, arm, 1)
            _positive(EXTENSIONS, cell)


ADAPTIVE = {
    "targeted": ("adaptive_iptw", "known_arms"),
    "one_step": ("adaptive_iptw", "one_step_known_arms"),
    "targeted.repeated": ("adaptive_iptw_repeats", "known_arms_repeated"),
    "one_step.repeated": ("adaptive_iptw_repeats", "one_step_known_arms_repeated"),
}


def test_adaptive_ratio_coverage() -> None:
    for form, (directory, design) in ADAPTIVE.items():
        for kind in ("rr", "or"):
            cell = f"{kind}__{design}__correctly_specified"
            _require_cell(f"AI.known_arms.{form}", "interval_calibration/" + cell, kind)
            _positive(directory, cell)


def test_rr_only_coverage() -> None:
    for design, counts in (("i", (1, 3)), ("ii", (2,))):
        name = f"T-case-control.design-{design}"
        _require_cell(name, f"case_control_design_{design}_j{counts[0]}_rr", "rr")
        for count in counts:
            _positive(
                "case_control_known_prevalence", f"case_control_design_{design}_j{count}_rr__gated"
            )
    cell = "D-both_rr_n2000__declared"
    _require_cell("RZ01", "riesz-point:interval_calibration/" + cell, "rr")
    _positive("riesz_point", cell)


def test_composite_ratio_coverage() -> None:
    directory = "composite_tmle_targets"
    binary, three = "binary_mar_outcome_and_treatment", "three_arm_mar_outcome_and_treatment"
    # Codes follow the sorted labels: high is 0, low is 1 and mid is 2.
    pairs = {"low_vs_high": (1, 0), "mid_vs_high": (2, 0), "low_vs_mid": (1, 2)}
    for kind in ("rr", "or"):
        _require_cell("D10.tmle_outcome_treatment", binary, kind)
        for setting in ("tables", "saturated"):
            _positive(directory, f"{setting}__binary__{kind}__correctly_specified")
            for label, (top, bottom) in pairs.items():
                _positive(directory, f"{setting}__three_arm__{kind}_{label}__correctly_specified")
                # Each pair was scored, so either arm can be the reference of the fit.
                _require_cell("D10.tmle_three_arm", three, kind, top, bottom)
                _require_cell("D10.tmle_three_arm", three, kind, bottom, top)
        cell = f"guarded__three_arm__{kind}_low_vs_mid__correctly_specified"
        _positive(directory, cell)
        for top, bottom in ((1, 2), (2, 1)):
            _require_cell("D10.three_arm", "guarded__three_arm", kind, top, bottom)


def test_a_pair_the_row_does_not_declare_has_no_study() -> None:
    row = next(r for r in registered_rows() if r.id == "D10.tmle_three_arm")

    def study(targets: tuple[MeasuredTarget, ...], kind: str = "rr") -> str | None:
        return point_ratio_study(
            replace(row, targets=targets),
            row.key,
            kind=kind,
            top=2,
            bottom=0,
            reference=0,
            stacked=False,
            folds=1,
            repeats=1,
            alpha=0.05,
        )

    declared = MeasuredTarget("risk_ratio", ("2", "0"), None)
    assert study((declared,)) == "composite-tmle-targets"
    assert study((declared,), "or") is None
    assert study((MeasuredTarget("risk_ratio", ("1", "0"), None),)) is None
    assert study((MeasuredTarget("difference", ("2", "0"), None),)) is None


def test_all_ratio_rows_have_coverage_checks() -> None:
    expected = {entry[0] for entry in PRIMARY}
    expected.update(f"AI.known_arms.{form}" for form in ADAPTIVE)
    expected.update(
        {
            "T12",
            "D10.tmle_outcome_treatment",
            "D10.tmle_three_arm",
            "C11.stacked",
            "C11.weighted",
            "RZ01",
            "T-case-control.design-i",
            "T-case-control.design-ii",
        }
    )
    assert set(POINT_RATIOS) == expected
