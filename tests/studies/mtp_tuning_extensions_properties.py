"""Property families of ``mtp-tuning-extensions``: the X75 cells of tuned caps at a longitudinal node.

Every cell reads ``ey_regimen[tuned_cap]`` (or its fold average) at n = 2,000 under the plans of
:mod:`tests.studies.canonical_mtp_tuning_extensions`.  Each positive is scored on its own truth:
:math:`\\Psi_0` on a population cell and the mean of the fold maps' exact values on a
fold-average cell, which varies by replication.

Each positive has the shared ``shrunken_se_control`` and ``noise_control`` and the targeted
controls of :data:`~tests.studies.canonical_mtp_tuning_extensions.EXTRA_CONTROLS`, each derived
from the positive's own fit at no extra fit:

* ``term_dropped_control`` (P1, P3): the standard error of the curve without
  :math:`\\sum_t \\partial_t\\Phi' \\mathrm{IF}_t`.  Below the band.
* ``atom_normalisation_control`` (P1): node 2's tuning term scaled by the at-risk share off the
  atom, the curve of a sub-density divided by the weight off the atom (the mutation M75-a1b).
  Below the band.
* ``atom_term_dropped_control`` (P3): node 2's tuning term without its atom term (term 2 of X75
  plan 2.1, the mutation M75-a3).  Below the band.
* ``continuity_form_control`` (P2): the curve plus the A1 form of node 2's term at the
  quantile on the atom, :math:`-(1\\{A_2 \\le \\theta_n\\} - q) / \\hat f_c(\\theta_n)` times
  the derivative (the mutation M75-a2).  Above the band.
* ``population_truth_control`` (P4): the fold-average rows scored on :math:`\\Psi_0`.  Below
  the band, since the fold-average curve omits the tuner's spread.

The design test reads each control's expected SE ratio off the exact law
(:func:`expected_control_ratio`) against the floors of X75 plan 5.  Two controls of the plan
are not declared, each for a measured reason: the atom rows kept in the density (M75-a1) reads
1.00 on law QA at the declared bandwidth (the atom's rows shrink the all-rows Silverman scale,
so the kernel never reaches the atom), and P5's fold-map substitution has expected coverage
0.95 to first order (the full-sample root and the fold roots share their linear term).  The
fast tier's mutation controls catch both defects exactly (``tests/unit/
test_tuned_caps_atoms.py``).
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import norm

from tests.parallel import STUDY_JOBS, memory_capped_workers
from tests.studies import canonical_mtp_tuning_extensions as study
from tests.studies import mtp_pricing_properties as pricing
from tests.studies import mtp_study_tools as tools
from tests.studies.evidence import property_verdicts
from tests.studies.evidence.properties import (
    REPLICATE_COLUMNS,
    PropertyCell,
    control_row,
    replicate_row,
)
from tests.studies.evidence.property_verdicts import (
    apply_shared_verdicts,
    calibration_controls,
    calibration_derived,
    calibration_verdicts,
    finish,
)
from tests.studies.evidence.replication import fit_properties
from tests.studies.evidence.seeds import stream_seed
from tests.studies.oracle_density_bins import fit_bytes as one_fit_bytes

STUDY = study.STUDY
CELLS = study.CELLS
CALIBRATION_N = study.CALIBRATION_N
SHRUNKEN_SE_FACTOR = 0.70
NOISE_FACTOR = pricing.NOISE_FACTOR
CRITICAL = float(norm.ppf(1.0 - STUDY.margins.alpha / 2.0))
PILOT_DRAWS = 800
#: The floors of X75 plan 5 (control power): a below-band control's expected SE ratio is at
#: most 0.85, an above-band one's at least 1.15, and the fold-average population-truth
#: control's expected coverage at most 0.88.
BELOW_FLOOR = 0.85
ABOVE_FLOOR = 1.15
COVERAGE_FLOOR = 0.88
ESTIMAND = study.ESTIMAND
FOLD_ESTIMAND = study.FOLD_ESTIMAND


def estimand(label: str) -> str:
    return ESTIMAND if CELLS[label].target == "population" else FOLD_ESTIMAND


def declared_replicates() -> int:
    """The declared R of every calibration cell; refused until the declaration commit."""
    if study.DECLARED_REPLICATES is None:
        raise RuntimeError(
            f"{study.SLUG} is declared and not sized: the property phase waits for the "
            "declaration commit, which sets DECLARED_REPLICATES from the committed pilot"
        )
    return study.DECLARED_REPLICATES


#: The committed pilot (``tests/studies/mtp_tuning_extensions_pilot/``): every arm at 800 draws
#: with its sizing, and the extension of the arms that sizing lists to 2,000 draws.
PILOT_DIRECTORY = Path(__file__).with_name("mtp_tuning_extensions_pilot")
PILOT: dict[str, Any] = json.loads(
    (PILOT_DIRECTORY / "calibration-pilot.json").read_text(encoding="utf-8")
)
PILOT_EXTENSION: dict[str, Any] = json.loads(
    (PILOT_DIRECTORY / "calibration-pilot-extension.json").read_text(encoding="utf-8")
)
#: Each label's noise scale: ``NOISE_FACTOR`` times the label's own pilot SD times
#: ``sqrt(CALIBRATION_N)`` (``mtp-tuning``'s convention), from the 800-draw pilot.
NOISE_SD: dict[str, float] = {
    label: round(float(PILOT["arms"][label]["noise_sd"]), 3) for label in CELLS
}


# ---------------------------------------------------------------------------- the curve parts


def _plan(result: Any) -> Any:
    return study._plan(result)


def _node(result: Any, time: int) -> Any:
    (tuning,) = [node for node in _plan(result).tuning if node.time == time]
    return tuning


def _node_term(result: Any, time: int) -> np.ndarray:
    """``(n,)`` the node's tuning term :math:`w \\partial_t\\Phi_n' \\mathrm{IF}_t`."""
    fitted = result.fits[study.LABEL]
    times = [node.time for node in _plan(result).tuning if node.influence is not None]
    derivative = np.asarray(fitted.tuning_derivatives[times.index(time)], dtype=float)
    tuning = _node(result, time)
    weights = np.asarray(result.data.weights, dtype=float)
    return weights * (np.asarray(tuning.influence, dtype=float) @ derivative)


def derivative_parts(result: Any, time: int) -> tuple[np.ndarray, np.ndarray]:
    """The continuous term and the atom term of :math:`\\partial_t\\Phi_n`, recomputed from the
    fit's own probes (:func:`cleverly.longitudinal.sequential.tuning_term`'s loop, read term
    by term).  Their sum is the fit's ``tuning_derivatives`` entry; the design test checks it."""
    from cleverly.interventions.tuning import atom_cap_derivative, cap_derivative
    from cleverly.longitudinal.sequential import _atom_probe_columns, _probe_slots, tuned_dose

    data = result.data
    plan = _plan(result)
    tuning = _node(result, time)
    steps = {step.time: step for step in result.fits[study.LABEL].steps}
    step, before = steps[time], steps.get(time - 1)
    prefix = np.ones(data.n) if before is None else np.asarray(before.clever, dtype=float)
    slots = _probe_slots(plan, time)
    columns = _atom_probe_columns(slots)
    dose = tuned_dose(data, tuning)
    p = np.shape(tuning.gradient)[1]
    continuous, atom = np.zeros(p), np.zeros(p)
    for index, (slot, _, probability) in enumerate(slots):
        if slot is not tuning:
            continue
        continuous = continuous + probability * cap_derivative(
            weights=data.weights,
            prefix=prefix,
            dose=dose,
            edge=tuning.edge,
            high=step.probes[:, 2 * index],
            low=step.probes[:, 2 * index + 1],
            gradient=tuning.gradient,
            slope=tuning.slope,
            at_risk=step.at_risk,
            rule=tuning.fitted.tuner.bandwidth,
            atoms=tuning.atoms,
        )
        for move, (value, image) in enumerate(tuning.moves):
            at_image, at_atom = columns[index, move]
            atom = atom + probability * atom_cap_derivative(
                weights=data.weights,
                prefix=prefix,
                dose=dose,
                boundary=tuning.boundary,
                atom=value,
                image=image,
                moved=step.probes[:, at_image],
                held=step.probes[:, at_atom],
                gradient=tuning.gradient,
                at_risk=step.at_risk,
                rule=tuning.fitted.tuner.bandwidth,
            )
    return continuous, atom


def continuity_influence(result: Any) -> np.ndarray:
    """``(n,)`` the A1 form of node 2's quantile influence at :math:`\\theta_n`, the mutation
    M75-a2: the continuous sub-density over the rows off the atoms, as the package forms it."""
    from cleverly.interventions.tuning import _normal, kernel_bandwidth

    tuning = _node(result, 2)
    data = result.data
    dose = np.nan_to_num(data.node_codes(2), nan=0.0)
    risk = np.asarray(tuning.at_risk, dtype=bool)
    w = np.asarray(data.weights, dtype=float)
    theta = float(tuning.fitted.theta[0])
    continuous = risk & ~np.isin(dose, np.asarray(tuning.atoms, dtype=float))
    h = kernel_bandwidth(dose[continuous], w[continuous], rule=tuning.fitted.tuner.bandwidth)
    density = float(
        np.sum(w[continuous] * _normal((theta - dose[continuous]) / h)) / (h * np.sum(w[risk]))
    )
    share = float(np.sum(w[risk]) / np.sum(w))
    q = float(tuning.fitted.tuner.q)
    return np.where(risk, -((dose <= theta).astype(float) - q) / (share * density), 0.0)


def control_curve(result: Any, control: str) -> np.ndarray:
    """``(n,)`` the curve a derived SE control reads, from the positive's own fit."""
    fitted = result.fits[study.LABEL]
    curve = np.asarray(fitted.influence_curve_scaled, dtype=float)
    if control == "term_dropped_control":
        return curve - np.asarray(fitted.tuning_term, dtype=float)
    if control == "atom_normalisation_control":
        dose = np.nan_to_num(result.data.node_codes(2), nan=0.0)
        tuning = _node(result, 2)
        risk = np.asarray(tuning.at_risk, dtype=bool)
        share = float(np.mean(np.isin(dose[risk], np.asarray(tuning.atoms, dtype=float))))
        return curve - share * _node_term(result, 2)
    if control == "atom_term_dropped_control":
        _, atom = derivative_parts(result, 2)
        tuning = _node(result, 2)
        weights = np.asarray(result.data.weights, dtype=float)
        return curve - weights * (np.asarray(tuning.influence, dtype=float) @ atom)
    if control == "continuity_form_control":
        times = [node.time for node in _plan(result).tuning if node.influence is not None]
        derivative = np.asarray(fitted.tuning_derivatives[times.index(2)], dtype=float)
        weights = np.asarray(result.data.weights, dtype=float)
        return curve + weights * continuity_influence(result) * float(derivative[0])
    raise KeyError(control)


def control_se(result: Any, control: str) -> float:
    """The reported standard error rescaled to the control's curve."""
    fitted = result.fits[study.LABEL]
    curve = np.asarray(fitted.influence_curve_scaled, dtype=float)
    scale = float(np.std(control_curve(result, control)) / np.std(curve))
    return float(result[ESTIMAND].std_error * scale)


# ---------------------------------------------------------------------------- expected readings


def expected_control_ratio(label: str, control: str, n: int = CALIBRATION_N) -> float:
    """A control's expected SE ratio on the exact law: its curve's SD over :math:`D_\\Psi`'s.

    For ``population_truth_control`` the ratio is :math:`\\sigma_\\Phi / \\sigma_\\Psi`, the
    fold-average curve's SD over the population curve's, whose coverage is
    :func:`population_truth_coverage`.
    """
    law = study.atom_law(label)
    eff = law.efficient_sd
    if control in ("term_dropped_control", "population_truth_control"):
        return law.plug_in_sd / eff
    if control == "atom_normalisation_control":
        return law.curve_sd(tune2=law.continuous_mass) / eff
    if control == "atom_term_dropped_control":
        return law.curve_sd(atom=0.0) / eff
    if control == "continuity_form_control":
        pts = law.points
        extra = law.continuity_influence(pts["W"], pts["A2"]) @ law.continuous_derivative()
        return law.curve_sd(extra=extra) / eff
    raise KeyError(control)


def kept_in_density_ratio(
    label: str = "population_quantile_atoms", n: int = CALIBRATION_N
) -> float:
    """The expected reading of M75-a1, the atom rows kept in the density, at the declared
    bandwidth: the plan's control that the study does not declare (module docstring)."""
    law = study.atom_law(label)
    h = law.bandwidths(study.BANDWIDTH[CELLS[label].law], n)["f2_all"]
    theta = float(law.theta[1][0])
    scale = law.f_c2 / law.smoothed_all_density(theta, h)
    return law.curve_sd(tune2=scale) / law.efficient_sd


def population_truth_coverage(label: str) -> float:
    """:math:`2\\Phi(1.96 \\sigma_\\Phi / \\sigma_\\Psi) - 1`, P4's control's expected coverage."""
    ratio = expected_control_ratio(label, "population_truth_control")
    return float(2.0 * norm.cdf(CRITICAL * ratio) - 1.0)


def law_noise_sd(label: str) -> float:
    """``NOISE_FACTOR`` times the SD of the positive's reported curve on the exact law."""
    law = study.atom_law(label)
    sd = law.plug_in_sd if CELLS[label].target == "fold_average" else law.efficient_sd
    return float(NOISE_FACTOR * sd)


# ---------------------------------------------------------------------------- the cells


class DeclaredLaw:
    """A cell's law under its plan."""

    def __init__(self, label: str) -> None:
        self.label = label
        self.name = f"{CELLS[label].law}_{label}"

    def truth(self) -> dict[str, float]:
        """:math:`\\Psi_0`; a fold-average cell's rows carry their own truth."""
        return {estimand(self.label): study.population_truth(self.label)}


def _seed(family: str, label: str, replicate: int) -> int:
    return stream_seed(STUDY, "property_sample", family, label, replicate)


def _pilot_seed(family: str, label: str, replicate: int) -> int:
    return stream_seed(STUDY, "diagnostic", "pilot", family, label, replicate)


def _replicates() -> int:
    return study.DECLARED_REPLICATES or study.PROVISIONAL_REPLICATES


def declared_cells() -> tuple[PropertyCell, ...]:
    cells = []
    for label in CELLS:
        arms = [
            ("correctly_specified", "positive"),
            ("shrunken_se_control", "control"),
            ("noise_control", "control"),
            *((control, "control") for control in study.EXTRA_CONTROLS[label]),
        ]
        for cell, role in arms:
            cells.append(
                PropertyCell(
                    property="interval_calibration",
                    cell=f"{label}__{cell}",
                    dgp=DeclaredLaw(label),
                    outcome_learner=lambda: None,
                    treatment_learner=lambda: None,
                    n=CALIBRATION_N,
                    replicates=_replicates(),
                    seed=_seed("interval_calibration", label, 0),
                    role=role,
                    estimand=estimand(label),
                )
            )
    return tuple(cells)


#: The cells whose committed truth varies by replication: a fold-average positive and its two
#: shared controls.  ``population_truth_control`` is scored on the constant :math:`\\Psi_0`.
REPLICATE_TRUTH_CELLS = frozenset(
    f"{label}__{cell}"
    for label, spec in CELLS.items()
    if spec.target == "fold_average"
    for cell in ("correctly_specified", "shrunken_se_control", "noise_control")
)


def replicate_truth(cell: str, replicate: int) -> float:
    """The exact truth one replication of a :data:`REPLICATE_TRUTH_CELLS` cell publishes,
    redrawn from the cell's own stream and refitted."""
    if cell not in REPLICATE_TRUTH_CELLS:
        raise ValueError(f"{cell} has a truth that does not vary by replication")
    label = cell.split("__", 1)[0]
    frame = study.sample(label, CALIBRATION_N, _seed("interval_calibration", label, replicate))
    return study.replicate_truth_of(label, study.fit(frame, label))


def _fit_rows(
    family: str, label: str, replicate: int, n: int, requested: int, frame: pd.DataFrame
) -> list[dict[str, Any]]:
    """The positive row and the targeted control rows of one replication."""
    result = study.fit(frame, label)
    estimate = result[estimand(label)]
    truth = study.replicate_truth_of(label, result)
    shared: dict[str, Any] = {"replicate": replicate, "n": n, "requested": requested}
    rows = [
        replicate_row(
            property_name=family,
            cell=f"{label}__correctly_specified",
            role="positive",
            truth=truth,
            estimate=estimate,
            alpha=STUDY.margins.alpha,
            **shared,
        )
    ]
    for control in study.EXTRA_CONTROLS[label]:
        if control == "population_truth_control":
            reference, se = study.population_truth(label), float(estimate.std_error)
        else:
            reference, se = truth, control_se(result, control)
        rows.append(
            control_row(
                property_name=family,
                cell=f"{label}__{control}",
                truth=reference,
                estimate=float(estimate.psi),
                standard_error=se,
                critical=CRITICAL,
                **shared,
            )
        )
    return rows


def fit_set_rows(
    family: str, label: str, replicate: int, n: int, requested: int, seed: int | None = None
) -> list[dict[str, Any]]:
    frame = study.sample(label, n, _seed(family, label, replicate) if seed is None else seed)
    return _fit_rows(family, label, replicate, n, requested, frame)


#: A property key: ``(family, label, replicate, n, requested)``.
_Key = tuple[str, str, int, int, int]

DERIVED_CELLS: dict[str, tuple[str, ...]] = calibration_derived(tuple(CELLS))


def _draw(key: _Key) -> pd.DataFrame:
    family, label, replicate, n, _ = key
    return study.sample(label, n, _seed(family, label, replicate))


def _fit(key: _Key, frame: pd.DataFrame) -> list[dict[str, Any]]:
    return _fit_rows(*key, frame)


def _cells_of(key: _Key) -> list[str]:
    family, label, *_ = key
    positive = f"{family}/{label}__correctly_specified"
    return [
        positive,
        *(f"{family}/{label}__{control}" for control in study.EXTRA_CONTROLS[label]),
        *DERIVED_CELLS[positive],
    ]


def _cell_of(key: _Key) -> str:
    return _cells_of(key)[0]


def _replicate_of(key: _Key) -> int:
    return key[2]


def _seed_of(key: _Key) -> int:
    family, label, replicate, *_ = key
    return _seed(family, label, replicate)


def fit_bytes(n: int) -> int:
    return max(2 * one_fit_bytes(n), 2**30)


#: Up to ``floor(0.01 R)`` lost replicates are judged by the worst case of each clause; one more
#: is ``bound exceeded``.  A refused fit is lost, never dropped (X75 plan 2.1, law Q2A).
FAILURE_BOUND = study.FAILURE_BOUND
PROPERTY_WITNESS = property_verdicts.SAMPLE_WITNESS


def generate_property_rows(
    *, n_jobs: int = STUDY_JOBS, budget: int | None = None, parts: Path | None = None
) -> pd.DataFrame:
    """Fit every property replication; ``budget`` caps each cell (a smoke keeps nothing)."""
    requested_all = declared_replicates() if budget is None else budget
    jobs = memory_capped_workers(n_jobs, fit_bytes(CALIBRATION_N))
    keys: list[_Key] = [
        ("interval_calibration", label, r, CALIBRATION_N, requested_all)
        for label in CELLS
        for r in range(requested_all)
    ]
    outcomes = fit_properties(
        keys,
        _fit,
        cells_of=_cells_of,
        cell_of=_cell_of,
        replicate_of=_replicate_of,
        n_jobs=jobs,
        draw=_draw,
        derived=DERIVED_CELLS,
        seed_of=_seed_of,
        checkpoint=tools.property_checkpoint(parts) if budget is None else None,
    )
    rows = pd.DataFrame([row for result in outcomes for row in result])
    rows = pd.concat(
        [
            rows,
            calibration_controls(
                rows,
                STUDY,
                labels=tuple(CELLS),
                efficiency_bounds=NOISE_SD,
                calibration_n=CALIBRATION_N,
                shrunken_se_factor=SHRUNKEN_SE_FACTOR,
                critical=CRITICAL,
            ),
        ],
        ignore_index=True,
    )
    return rows.loc[:, list(REPLICATE_COLUMNS)].sort_values(
        ["property", "cell", "replicate"], ignore_index=True
    )


def summarize_properties(rows: pd.DataFrame) -> pd.DataFrame:
    summary, rates = apply_shared_verdicts(rows, STUDY, rate_labels=())
    calibration_verdicts(summary, margins=STUDY.margins)
    return finish(summary, rates)


#: The failure accounting's declared rules.  The calibration rule takes no efficiency band: the
#: noise control and the targeted controls read the SE ratio.
PROPERTY_RULES = (property_verdicts.calibration_rule(efficiency_band=None),)


# ---------------------------------------------------------------------------- pilot


def _pilot_rows(
    family: str, label: str, replicate: int, n: int, requested: int
) -> list[dict[str, Any]]:
    started = time.perf_counter()
    rows = fit_set_rows(
        family, label, replicate, n, requested, seed=_pilot_seed(family, label, replicate)
    )
    seconds = time.perf_counter() - started
    for row in rows:
        row["seconds"] = seconds / len(rows)
    return rows


def arm_summary(rows: pd.DataFrame, label: str) -> dict[str, Any]:
    own = rows.loc[rows["cell"] == f"{label}__correctly_specified"]
    error = own["estimate"] - own["truth"]
    spread = float(error.std(ddof=1))
    out: dict[str, Any] = {
        "draws": len(own),
        "noise_sd": float(NOISE_FACTOR * spread * np.sqrt(CALIBRATION_N)),
        "se_ratio": float(own["std_error"].mean() / spread),
        "standardized_bias": float(error.mean() / spread),
        "coverage": float(own["covered"].mean()),
        "seconds": float(
            rows.loc[rows["cell"].str.startswith(f"{label}__"), "seconds"].sum() / len(own)
        ),
        "controls": {},
    }
    for control in study.EXTRA_CONTROLS[label]:
        arm = rows.loc[rows["cell"] == f"{label}__{control}"]
        out["controls"][control] = {
            "se_ratio": float(
                arm["std_error"].mean() / float((arm["estimate"] - arm["truth"]).std(ddof=1))
            ),
            "coverage": float(arm["covered"].mean()),
        }
    return out


def at_target_count(cells: int = len(CELLS)) -> int:
    """The smallest multiple of ``R_STEP`` at which ``cells`` calibration cells at SE ratio 1
    pass together with probability ``FAMILY_TARGET``, each at least ``CELL_TARGET``.

    The at-target branch of the plans' sizing rule, for a family the arm-pooled rule cannot size
    from 800-draw pilots (the pilot SE ratio's SD, about 0.027, is near half the band).
    """
    replicates = tools.R_STEP
    while True:
        cell = float(tools.cell_pass(np.array([1.0]), replicates, tools.C_FIT)[0])
        if cell >= tools.CELL_TARGET and cell**cells >= tools.FAMILY_TARGET:
            return replicates
        replicates += tools.R_STEP


def sizing(ratios: dict[str, float]) -> dict[str, Any]:
    """The declared sizing of the full 800-draw pilot: the arm-pooled rule and its fallback.

    Where the arm-pooled rule returns no ``R`` (always, at 800 draws and seven cells), every cell
    is sized at :func:`at_target_count` and each arm whose plug-in pass probability there
    (:func:`tools.cell_pass` at its pilot ratio) is below ``CELL_TARGET`` is listed under
    ``extend``.  ``R`` is fixed here: an extension (:func:`extension_pilot`) decides only which
    arms are diagnosed before the declaration commit, never ``R``.  The rule is read at
    :data:`PILOT_DRAWS` only, since a larger pilot would switch it to the arm-pooled branch.
    """
    pooled = tools.replicates_from_pilot(list(ratios.values()), PILOT_DRAWS)
    out: dict[str, Any] = {"arm_pooled": pooled}
    if pooled["R"] is not None:
        out["R"] = pooled["R"]
        out["rule"] = "arm_pooled"
        return out
    replicates = at_target_count(len(ratios))
    plug_in = {
        label: float(tools.cell_pass(np.array([ratio]), replicates, tools.C_FIT)[0])
        for label, ratio in ratios.items()
    }
    out.update(
        R=replicates,
        rule="at_target",
        plug_in=plug_in,
        extend=[label for label, value in plug_in.items() if value < tools.CELL_TARGET],
    )
    return out


#: The extended pilot of a listed arm: 1,200 draws beyond the 800 (the R1 precedent).
EXTENDED_DRAWS = 2_000


def departure(ratio: float, draws: int) -> dict[str, Any]:
    """The 99% interval ``ratio +- 2.576 sigma_P`` of an arm's pilot SE ratio at ``draws``, and
    whether it confirms a departure from 1 (the X81 precedent): ``confirmed`` when it excludes 1.
    """
    half = float(tools.Z * tools.pilot_sigma(draws))
    low, high = ratio - half, ratio + half
    return {"se_ratio": ratio, "interval": (low, high), "confirmed": bool(low > 1.0 or high < 1.0)}


def _pilot_arm(parts: Path | None, label: str, start: int, stop: int, n_jobs: int) -> pd.DataFrame:
    keys = [("interval_calibration", label, r, CALIBRATION_N, stop) for r in range(start, stop)]
    if start:
        run = f"pilot_extension__{label}"
    elif stop == PILOT_DRAWS:
        run = f"pilot__{label}"
    else:  # a smoke run keeps its own parts, so a later full pilot never resumes short
        run = f"pilot_smoke_{stop}__{label}"
    return tools.run_in_parts(_pilot_rows, keys, label=run, root=parts, n_jobs=n_jobs)


def calibration_pilot(
    parts: Path | None, *, draws: int = PILOT_DRAWS, n_jobs: int = 1, labels: tuple[str, ...] = ()
) -> dict[str, Any]:
    """The pilot of every cell, read with each row's own truth, and the declared sizing.

    The sizing is computed only for the full pilot (every cell at :data:`PILOT_DRAWS`); a
    smaller or partial run is a smoke run.
    """
    out: dict[str, Any] = {"arms": {}}
    for label in labels or tuple(CELLS):
        out["arms"][label] = arm_summary(_pilot_arm(parts, label, 0, draws, n_jobs), label)
    if set(out["arms"]) == set(CELLS) and draws == PILOT_DRAWS:
        out["sizing"] = sizing({label: out["arms"][label]["se_ratio"] for label in CELLS})
    return out


def extension_pilot(parts: Path, labels: tuple[str, ...], *, n_jobs: int = 1) -> dict[str, Any]:
    """Extend each listed arm's pilot to :data:`EXTENDED_DRAWS` and read its departure.

    The first 800 draws are the committed pilot's (its parts are reused); the rest are new
    draws of the same seed stream.  A confirmed departure is diagnosed before the declaration
    commit; ``R`` stays at the sizing's value whatever the extension shows.
    """
    if not labels:
        raise ValueError("an extension names the arms the sizing listed under 'extend'")
    out: dict[str, Any] = {"draws": EXTENDED_DRAWS, "arms": {}}
    for label in labels:
        rows = pd.concat(
            [
                _pilot_arm(parts, label, 0, PILOT_DRAWS, n_jobs),
                _pilot_arm(parts, label, PILOT_DRAWS, EXTENDED_DRAWS, n_jobs),
            ],
            ignore_index=True,
        )
        summary = arm_summary(rows, label)
        out["arms"][label] = {**summary, **departure(summary["se_ratio"], summary["draws"])}
    return out


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("pilot", choices=("calibration", "extension"))
    parser.add_argument("--parts", type=Path, required=True)
    parser.add_argument("--jobs", type=int, default=1)
    parser.add_argument("--draws", type=int, default=None, help="calibration smoke runs only")
    parser.add_argument("--labels", nargs="*", default=())
    arguments = parser.parse_args(argv)
    labels = tuple(arguments.labels)
    if arguments.pilot == "extension":
        result = extension_pilot(arguments.parts, labels, n_jobs=arguments.jobs)
        name = "calibration-pilot-extension.json"
    else:
        result = calibration_pilot(
            arguments.parts,
            draws=arguments.draws or PILOT_DRAWS,
            n_jobs=arguments.jobs,
            labels=labels,
        )
        name = "calibration-pilot.json" if "sizing" in result else "calibration-pilot-smoke.json"
    text = json.dumps(result, indent=2, sort_keys=True, default=float)
    (arguments.parts / name).write_text(text + "\n", encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
