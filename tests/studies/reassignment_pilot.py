"""The separating pilot of the ``reassignment`` check, as committed evidence (X130 A3).

The pilot of X130 plan A3 (rev A3-6, section 6) ran the reassignment refutation on known laws
before the library shipped it: a misspecified pipeline (P-mis) that every reading should fail,
valid witnesses (P-ok2 on the continuous law L1; P-ok3 and P-ok4 on the binary law L2) and a
class-holding pipeline (P-qg) that no reading should fail, and an in-sample pipeline whose
standard error is short (P-ins). Its per-sample readings are committed as
``tests/canonical/reassignment_pilot/samples.csv`` beside the summary it wrote, ``gates.json``.
:func:`gates` recomputes every gate, control and S6 count from the rows, and the fast suite
checks the result against ``gates.json`` (``tests/unit/test_reassignment_pilot.py``).

The pilot licenses the registry rows of instrument ``"reassignment"``
(:data:`cleverly.validation._interpretation.VERDICT_EVIDENCE`): a size cell is a valid
pipeline's false-alarm gate and a power cell P-mis's detection gate (or P-ins's for the
standard-error ratio). :func:`cells` gives each cell's configuration, as the fit records it, for
:func:`~cleverly.validation._interpretation.check_scope_containment`.

The pilot ran against cleverly-tmle ``d816db67`` with its own implementation of the law (the
plans repository, ``rows/X130/a3-pilot``). ``witnesses.json`` keeps one P-qg sample of each
outcome type in full (:data:`WITNESS_SAMPLES`), and the fast suite rebuilds its selection,
reference effect, truth and readings with the library's own functions and compares them. The
registered study
(:mod:`tests.studies.learner_assessment_reassignment`) replaces this evidence once it runs.

``python -m tests.studies.reassignment_pilot <results-combined>`` rebuilds the artifact from the
pilot's output directory.
"""

from __future__ import annotations

import csv
import hashlib
import json
import math
import shutil
import sys
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any, Literal

import numpy as np
from scipy import stats

from tests.studies.evidence.registry import ROOT

ARTIFACT = ROOT / "tests" / "canonical" / "reassignment_pilot"
SAMPLES = ARTIFACT / "samples.csv"
GATES = ARTIFACT / "gates.json"
MANIFEST = ARTIFACT / "manifest.json"
WITNESSES = ARTIFACT / "witnesses.json"
#: One committed sample per outcome type that the library rebuilds numerically (review 2, R4).
#: P-qg's own propensity learner takes no seed, so the pilot's "yours" is reproducible.
WITNESS_SAMPLES: tuple[tuple[str, int], ...] = (("C-P-qg", 0), ("L2s-P-qg", 0))

#: The pilot's study id, the first entry of each registry row's ``study``.
STUDY_ID = "reassignment-pilot"
#: The pilot's commit of cleverly-tmle.
PILOT_COMMIT = "d816db67ae61bc3ecfbf85ee02c0cebed5d130a1"

#: The arms whose rows are committed: every gate, control and S6 arm. ``(law, n, pipeline)``.
ARMS: Mapping[str, tuple[str, int, str]] = {
    "C-P-mis": ("L1", 1_000, "P-mis"),
    "C-P-ok2": ("L1", 1_000, "P-ok2"),
    "C-P-qg": ("L1", 1_000, "P-qg"),
    "C-P-ins": ("L1", 1_000, "P-ins"),
    "C-P-mis-main": ("L1", 1_000, "P-mis"),
    "B-P-mis": ("L2", 4_000, "P-mis"),
    "B-P-ok3": ("L2", 4_000, "P-ok3"),
    "B-P-ok4": ("L2", 4_000, "P-ok4"),
    "B-P-qg": ("L2", 4_000, "P-qg"),
    "B-P-mis-main": ("L2", 4_000, "P-mis"),
    "L2s-P-qg": ("L2", 1_000, "P-qg"),
    "L2s-P-mis": ("L2", 1_000, "P-mis"),
}

#: The pilot's declared thresholds (plan A3 section 6; its ``design.py``).
BIAS_BAND = 0.20
SE_BAND = (0.85, 1.15)
COVERAGE_BAND = (0.88, 0.99)
DETECT_MIN = 21
WITNESS_CAP = 2
QG_CAP = 4
B5_CAP = 2
G4_MIN = 0.54
B4_MIN = 0.40
S6_MIN = 7
PMIS_TRUTH = {"C": 1.62, "B": 1.19}
#: The cap of each S6 count's arm.
S6_CAPS = {"C-P-ok2": 2, "C-P-qg": 4, "B-P-ok3": 2, "B-P-ok4": 2, "B-P-qg": 4}

_READINGS = ("bias", "bias_plain", "se_ratio", "se_ratio_plain", "coverage", "coverage_plain")
COLUMNS = (
    "arm",
    "index",
    "sample_seed",
    "law",
    "n",
    "pipeline",
    "status",
    "failed_refits",
    "yours_tied",
    "min_event_count",
    "u_over_s2",
    "reference_p0",
    "reference_p1",
    *(f"{name}_{part}" for name in _READINGS for part in ("estimate", "lower", "upper")),
)


# ---- building the artifact ---------------------------------------------------------------------


def min_event_count(law: str, n: int, seed: int) -> int | None:
    """The smallest event or non-event count in either arm of the pilot's sample ``seed``."""
    from tests.studies import _learner_assessment_laws as laws

    if law != "L2":
        return None
    frame = laws.draw_law(law, n, seed, slope=0.5)
    counts: list[int] = []
    for arm in (0, 1):
        outcome = frame.loc[frame["A"] == arm, "Y"].to_numpy()
        events = int(np.count_nonzero(outcome > 0.5))
        counts.extend((events, outcome.size - events))
    return min(counts)


def build(source: Path) -> None:
    """Write ``samples.csv`` and ``gates.json`` from the pilot's ``results-combined``."""
    ARTIFACT.mkdir(parents=True, exist_ok=True)
    rows = []
    for arm, (law, n, pipeline) in ARMS.items():
        for line in (source / "pilot" / f"{arm}.jsonl").read_text().splitlines():
            record = json.loads(line)
            if record.get("kind") != "sample":
                continue
            readings = record["readings"]
            row: dict[str, Any] = {
                "arm": arm,
                "index": record["index"],
                "sample_seed": record["sample_seed"],
                "law": law,
                "n": n,
                "pipeline": pipeline,
                "status": record["status"],
                "failed_refits": record["failed_refits"],
                "yours_tied": int(bool(record["selection"]["yours_tied"])),
                "min_event_count": min_event_count(law, n, int(record["sample_seed"])),
                "u_over_s2": readings["U_over_s2"],
                "reference_p0": record["reference"]["p0"],
                "reference_p1": record["reference"]["p1"],
            }
            for name in _READINGS:
                for part, value in zip(("estimate", "lower", "upper"), readings[name], strict=True):
                    row[f"{name}_{part}"] = value
            rows.append(row)
    rows.sort(key=lambda item: (item["arm"], item["index"]))
    with SAMPLES.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=COLUMNS, lineterminator="\n")
        writer.writeheader()
        for row in rows:
            writer.writerow({key: "" if row[key] is None else row[key] for key in COLUMNS})
    shutil.copyfile(source / "pilot" / "gates.json", GATES)
    write_witnesses(source)
    write_manifest(source)


def write_witnesses(source: Path) -> None:
    """Keep :data:`WITNESS_SAMPLES` in full: selection, reference, truth, draws and readings."""
    out = []
    for arm, index in WITNESS_SAMPLES:
        for line in (source / "pilot" / f"{arm}.jsonl").read_text().splitlines():
            record = json.loads(line)
            if record.get("kind") == "sample" and record["index"] == index:
                break
        else:
            raise LookupError(f"{arm} sample {index} is not in {source}")
        readings = record["readings"]
        out.append(
            {
                "arm": arm,
                "index": index,
                "law": record["law"],
                "n": record["n"],
                "sample_seed": record["sample_seed"],
                "g_bounds": record["g_bounds"],
                "selection": {
                    "log_loss": record["selection"]["log_loss"],
                    "chosen": record["selection"]["chosen"],
                },
                "reference": {"p0": record["reference"]["p0"], "p1": record["reference"]["p1"]},
                "psi_n": record["psi_n"],
                "U": readings["U"],
                "J": readings["J"],
                "psi": record["psi"],
                "se": record["se"],
                "readings": {name: readings[name] for name in ("bias", "se_ratio", "coverage")},
            }
        )
    WITNESSES.write_text(json.dumps(out, indent=1) + "\n", newline="\n")


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_manifest(source: Path) -> None:
    """Record where the artifact came from: the pilot's commit, its source files and ours."""
    inputs = [source / "pilot" / f"{arm}.jsonl" for arm in sorted(ARMS)]
    inputs.append(source / "pilot" / "gates.json")
    manifest = {
        "study": STUDY_ID,
        "pilot_commit": PILOT_COMMIT,
        "command": "python -m tests.studies.reassignment_pilot <results-combined>",
        "source_sha256": {f"pilot/{path.name}": _sha256(path) for path in inputs},
        "sha256": {path.name: _sha256(path) for path in (SAMPLES, GATES, WITNESSES)},
    }
    MANIFEST.write_text(json.dumps(manifest, indent=1, sort_keys=True) + "\n", newline="\n")


# ---- reading it back ---------------------------------------------------------------------------


def samples(path: Path = SAMPLES) -> dict[str, list[dict[str, Any]]]:
    """The committed rows by arm, numbers parsed."""
    out: dict[str, list[dict[str, Any]]] = {}
    with path.open(newline="") as handle:
        for raw in csv.DictReader(handle):
            row: dict[str, Any] = dict(raw)
            for key in COLUMNS[COLUMNS.index("u_over_s2") :]:
                row[key] = float(raw[key])
            for key in ("index", "sample_seed", "n", "failed_refits", "yours_tied"):
                row[key] = int(raw[key])
            row["min_event_count"] = int(raw["min_event_count"]) if raw["min_event_count"] else None
            out.setdefault(row["arm"], []).append(row)
    return out


def _outside(row: Mapping[str, Any], name: str, band: tuple[float, float]) -> bool:
    return bool(row[f"{name}_lower"] > band[1] or row[f"{name}_upper"] < band[0])


def fails(row: Mapping[str, Any]) -> dict[str, bool]:
    """The pilot's places, recomputed from the intervals (its ``core.readings``)."""
    bias_band = (-BIAS_BAND, BIAS_BAND)
    return {
        "bias": _outside(row, "bias", bias_band),
        "coverage": _outside(row, "coverage", COVERAGE_BAND),
        "se_ratio": _outside(row, "se_ratio", SE_BAND),
        "bias_plain": _outside(row, "bias_plain", bias_band),
        "coverage_plain": _outside(row, "coverage_plain", COVERAGE_BAND),
        "right_signed": bool(
            row["bias_lower"] > BIAS_BAND or row["coverage_upper"] < COVERAGE_BAND[0]
        ),
        "se_short": bool(row["se_ratio_upper"] < SE_BAND[0]),
    }


def _t_interval(values: Sequence[float]) -> tuple[float, float, float]:
    array = np.asarray(values, dtype=float)
    mean = float(array.mean())
    half = float(stats.t.ppf(0.975, array.size - 1) * array.std(ddof=1) / math.sqrt(array.size))
    return mean, mean - half, mean + half


def gates(rows: Mapping[str, Sequence[Mapping[str, Any]]]) -> dict[str, dict[str, Any]]:
    """Every gate, control and S6 count of the pilot, from the committed rows."""

    def detect(arm: str, minimum: float) -> dict[str, Any]:
        sample = rows[arm]
        hits = sum(fails(row)["right_signed"] for row in sample)
        mean, lower, _ = _t_interval([row["bias_estimate"] for row in sample])
        return {
            "samples": len(sample),
            "right_signed_fails": hits,
            "detect_pass": hits >= DETECT_MIN,
            "mean_bias": mean,
            "keep_pass": bool(lower >= minimum),
        }

    def false_alarm(arm: str, cap: int) -> dict[str, Any]:
        sample = rows[arm]
        count = sum(fails(row)["bias"] or fails(row)["coverage"] for row in sample)
        ratio = sum(fails(row)["se_ratio"] for row in sample)
        user = sum(
            any(fails(row)[key] for key in ("bias", "coverage", "se_ratio")) for row in sample
        )
        return {
            "samples": len(sample),
            "fails": count,
            "se_ratio_fails": ratio,
            "any_fails": user,
            "passed": count <= cap,
        }

    out: dict[str, dict[str, Any]] = {}
    g1 = detect("C-P-mis", G4_MIN)
    out["G1"] = {**g1, "passed": g1["detect_pass"]}
    out["G4"] = {**g1, "passed": g1["keep_pass"]}
    out["G2"] = false_alarm("C-P-ok2", WITNESS_CAP)
    out["G3"] = false_alarm("C-P-qg", QG_CAP)
    below = sum(fails(row)["se_short"] for row in rows["C-P-ins"])
    out["S6_Pins"] = {"samples": len(rows["C-P-ins"]), "below": below, "passed": below >= S6_MIN}
    b1 = detect("B-P-mis", B4_MIN)
    out["B1"] = {**b1, "passed": b1["detect_pass"]}
    out["B4"] = {**b1, "passed": b1["keep_pass"]}
    out["B2_P-ok3"] = false_alarm("B-P-ok3", WITNESS_CAP)
    out["B2_P-ok4"] = false_alarm("B-P-ok4", WITNESS_CAP)
    out["B3"] = false_alarm("B-P-qg", QG_CAP)
    out["B5"] = false_alarm("L2s-P-qg", B5_CAP)
    for cell in ("C", "B"):
        c1 = detect(f"{cell}-P-mis-main", G4_MIN if cell == "C" else B4_MIN)
        out[f"c1_{cell}"] = {**c1, "shows_effect": not c1["detect_pass"] and not c1["keep_pass"]}
    plain = sum(fails(row)["bias_plain"] or fails(row)["coverage_plain"] for row in rows["C-P-qg"])
    out["c2_C"] = {
        "samples": len(rows["C-P-qg"]),
        "plain_fails": plain,
        "shows_effect": plain > QG_CAP,
    }
    within = all(
        sum(fails(row)["se_ratio"] for row in rows[arm]) <= cap for arm, cap in S6_CAPS.items()
    )
    out["S6"] = {"passed": bool(out["S6_Pins"]["passed"] and within)}
    return out


def cells(rows: Mapping[str, Sequence[Mapping[str, Any]]] | None = None) -> dict[str, Any]:
    """Each gate's calibration cell: its kind, whether it passed, and its configuration.

    The configuration is what :func:`~cleverly.validation._interpretation.fit_configuration`
    reads off the pilot's fits: a pooled, cross-fitted (five folds) ``TMLE`` of the ATE of a
    binary treatment with six covariates, influence-curve inference, at ``R = 400``; the event
    count is the smallest over the arm's samples. ``tests/unit/test_reassignment_pilot.py``
    checks it against a real fit.
    """
    from cleverly.validation._interpretation import CalibrationCell, FitConfiguration

    rows = samples() if rows is None else rows
    shown = gates(rows)
    kinds: dict[str, tuple[Literal["size", "power"], str]] = {
        "C-P-mis": ("power", "G1"),
        "C-P-ok2": ("size", "G2"),
        "C-P-qg": ("size", "G3"),
        "C-P-ins": ("power", "S6_Pins"),
        "B-P-mis": ("power", "B1"),
        "B-P-ok3": ("size", "B2_P-ok3"),
        "B-P-ok4": ("size", "B2_P-ok4"),
        "B-P-qg": ("size", "B3"),
        "L2s-P-qg": ("size", "B5"),
    }
    out = {}
    for arm, (kind, gate) in kinds.items():
        law, n, pipeline = ARMS[arm]
        events = [row["min_event_count"] for row in rows[arm]]
        configuration = FitConfiguration(
            method="TMLE",
            estimand_kind="ate",
            outcome_family="gaussian" if law == "L1" else "binomial",
            treatment_kind="discrete",
            learners=(),
            cross_fitting="off" if pipeline == "P-ins" else "folds=5",
            inference="influence_curve",
            known_mechanism=False,
            n=n,
            covariates_per_row=6 / n,
            min_event_count=None if law == "L1" else min(events),
            clusters=None,
            arms=2,
            replicates=400,
            nodes=None,
            targeting="pooled",
            in_sample_adaptive=pipeline == "P-ins",
        )
        out[arm] = CalibrationCell(kind, bool(shown[gate]["passed"]), configuration)
    return out


if __name__ == "__main__":
    build(Path(sys.argv[1]))
