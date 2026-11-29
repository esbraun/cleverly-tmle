"""Property families of ``point-mtp-tuning``: the tuned-cap and fitted-policy cells of X75 S2.

Every cell fits ``TMLE`` on one direction of the point law (:mod:`tests.law_q_point_tuning`)
at n = 2,000, the strata cell at n = 6,000 (:data:`CELL_N`), with the oracle density
(:mod:`tests.studies.canonical_point_mtp_tuning`).  ``R`` = 4,000 per cell by the arm-pooled
rule on the committed pilot.

==============================================  =============================================
calibration positive                            construction and truth
==============================================  =============================================
``population_quantile_tau2``                    Q1: the base law, ``DoseQuantile(0.5)``;
                                                :math:`\\Psi_0`
``population_quantile_stratum{0,1,2}_tau2``     Q2: three baseline strata of ``W``, each
                                                stratum's row under its own tuned cap;
                                                :math:`\\Psi_s`
``population_quantile_strata_marginal_tau2``    Q2: the marginal row,
                                                :math:`\\sum_s P(S = s) \\Psi_s`
``population_quantile_missing_tau2``            Q3: the outcome missing with a response that
                                                reads the dose; :math:`\\Psi_0`
``population_quantile_level{0,1}_tau2``         Q4: a binary intermediate, the result at
                                                each level :math:`z`; :math:`\\Psi_z`
``population_quantile_atoms_tau2``              Q5: a held atom at 0.5 of mass 0.25 below a
                                                cap tuned at level 0.8 (A1); :math:`\\Psi_0`
``fold_average_fitted_tau2``                    Q6: five folds, a ``FittedPolicy`` whose
                                                shift solves a plug-in equation; the mean of
                                                :math:`\\Phi(\\delta_v)`, per replication
==============================================  =============================================

Each positive has the shared ``shrunken_se_control`` and ``noise_control``, and its targeted
controls, at no extra fit (plan section 5 and 5.2):

* ``term_dropped_control`` (every tuned row): the same estimate with the standard error of the
  curve without the tuning term :math:`\\partial\\Phi' \\mathrm{IF}`, read off
  ``nuisance.policies.curve_terms``.  A stratum row's curve carries the term as
  :math:`1\\{S = s\\} / P_n(S = s)` times the stratum-scale term, and the marginal row carries
  it unscaled; the design test checks both against a fit whose tuner influence is zero.  The
  expected ratio of each row is :func:`expected_ratio`, by quadrature.
* ``pooled_tuner_truth_control`` (strata 0 and 2): the stratum row scored on the stratum's
  mean under the pooled quantile's cap.  A stratum tuned on the pooled doses would centre
  there.  The middle stratum's bias is zero by symmetry, so it has no such control.
* ``respondent_truth_control`` (Q3): the row scored on the mean under the respondents'
  quantile's cap, where a tuner read on the respondents alone would centre.

Below-band SE-ratio controls read ``se_ratio_leaves_band(..., "below")``; truth substitutions
read the coverage of the substituted truth.  Q6 has no targeted control (plan 5.1, P5): the
population target is the constant :math:`\\tau`.  Its pilot reads the coverage of the mean
under the full-sample fitted shift, and the control is declared only if that reading is at
most 0.88 (``FULL_SAMPLE_COVERAGE_FLOOR``).
"""

from __future__ import annotations

import argparse
import json
import time
from collections.abc import Callable
from functools import cache
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import norm

from tests import law_q_point_tuning as laws
from tests.parallel import STUDY_JOBS, memory_capped_workers
from tests.studies import canonical_point_mtp_tuning as study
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
CALIBRATION_N = 2_000
SHRUNKEN_SE_FACTOR = 0.70
NOISE_FACTOR = 1.0
CRITICAL = float(norm.ppf(1.0 - STUDY.margins.alpha / 2.0))
PILOT_DRAWS = 800
#: The floor of a below-band SE-ratio control's expected ratio, and of a fixed-bias truth
#: substitution's expected coverage (plan section 5, control power).
RATIO_FLOOR = 0.85
COVERAGE_FLOOR = 0.88
#: Q6's fold-map substitution is declared only if its pilot coverage is at most this.
FULL_SAMPLE_COVERAGE_FLOOR = COVERAGE_FLOOR

LABELS: dict[str, tuple[str, str]] = study.CALIBRATION_LABELS
#: Each fit set: the cell it fits and the labels its one fit fills.
FIT_SETS: dict[str, tuple[str, ...]] = {}
for _label, (_cell, _) in LABELS.items():
    FIT_SETS.setdefault(_cell, ())
    FIT_SETS[_cell] = (*FIT_SETS[_cell], _label)
#: Each fit set's n.  The strata cell fits n = 6,000, so that each stratum row rests on about
#: 1,800 to 2,300 rows, near the other cells' 2,000: at n = 2,000 (about 610 to 780 rows a
#: stratum) the pilot read stratum SE ratios 1.017 to 1.051 and the marginal 1.038, and at
#: n = 6,000 it read 0.985 to 1.019 (``POINT_PILOT``).  The excess is not in the tuning term:
#: at n = 2,000 each row's term-dropped ratio over its expected ratio matched its full SE ratio.
#: Nor is it in the stratum construction: a paired probe (300 draws, plans
#: ``rows/X75/s2-design-review.md``) read each stratum row equal to an unstratified fit on that
#: stratum's rows alone (ratio of the two SEs 0.9995 to 0.9998, estimate correlation 1.000).
#: It is a small-sample property of fits on 610 to 780 rows of the stratum laws, which the
#: declared n moves to the other cells' size.
CELL_N: dict[str, int] = {cell: 6_000 if cell == "strata" else CALIBRATION_N for cell in FIT_SETS}
#: The committed pilot (plans ``rows/X75/s2-pilot.json``): each arm's SE ratio, noise SD and
#: control readings, and the estimation-error correlations of the arms that share a fit.
POINT_PILOT: dict[str, Any] = json.loads(
    (Path(__file__).with_name("point_mtp_tuning_pilot.json")).read_text(encoding="utf-8")
)
#: The arm-pooled predictive rule (:func:`tests.studies.repeated_sizing.calibration_replicates`)
#: on the pilot: tau 0, family pass probability 0.959 at 4,000 (0.929 at the plan's 3,600).
#: ``tests/unit/test_point_mtp_tuning_design.py`` recomputes it.
CALIBRATION_REPLICATES: dict[str, int] = dict.fromkeys(FIT_SETS, 4_000)
#: Each label's noise scale: ``NOISE_FACTOR`` times the label's own pilot SD times
#: ``sqrt(CALIBRATION_N)`` (``mtp-tuning``'s convention, read by :func:`calibration_controls`).
NOISE_SD: dict[str, float] = {
    label: round(float(POINT_PILOT["arms"][label]["noise_sd"]), 3) for label in LABELS
}


def _level(label: str) -> float | None:
    if "level0" in label:
        return 0.0
    if "level1" in label:
        return 1.0
    return None


def _stratum(label: str) -> int | None:
    for code in laws.STRATA:
        if f"stratum{code}_" in label:
            return code
    return None


def truth(label: str) -> float:
    """The label's population truth by quadrature (Q6's varies by replication)."""
    cell, _ = LABELS[label]
    stratum, level = _stratum(label), _level(label)
    if stratum is not None:
        return laws.stratum_truth(stratum)
    if "marginal" in label:
        return laws.marginal_truth()
    if level is not None:
        return laws.level_truth(int(level))
    if cell == "atoms":
        return float(laws.ATOM_LAW.psi)
    if cell == "fitted":
        return laws.FITTED_TARGET
    return laws.population_truth()


def substituted_truth(label: str, control: str) -> float:
    """The truth a truth-substitution control scores the row on."""
    if control == "pooled_tuner_truth_control":
        stratum = _stratum(label)
        assert stratum is not None
        return laws.pooled_tuner_truth(stratum)
    if control == "respondent_truth_control":
        return laws.respondent_truth()
    raise KeyError(control)


@cache
def expected_ratio(label: str) -> float:
    """The term-dropped control's expected SE ratio: the curve's SD without the tuning term
    over its SD, by quadrature."""
    cell, _ = LABELS[label]
    stratum, level = _stratum(label), _level(label)
    if stratum is not None:
        full, dropped = laws.stratum_sds(stratum)
        return dropped / full
    if "marginal" in label:
        psi = laws.marginal_truth()
        full = dropped = 0.0
        for code in laws.STRATA:
            share = laws.stratum_share(code)
            sd_full, sd_dropped = laws.stratum_sds(code)
            between = (laws.stratum_truth(code) - psi) ** 2
            full += share * (sd_full**2 + between)
            dropped += share * (sd_dropped**2 + between)
        return float(np.sqrt(dropped / full))
    if level is not None:
        sd_full, sd_dropped = laws.LevelLaw(int(level)).sds()
        return sd_dropped / sd_full
    if cell == "missing":
        sd_full, sd_dropped = laws.missing_sds()
        return sd_dropped / sd_full
    if cell == "atoms":
        return atom_dropped_ratio()
    return laws.dropped_ratio(laws.base())


def atom_dropped_ratio() -> float:
    """Q5's term-dropped ratio on the atom law's own curve."""
    law = laws.ATOM_LAW
    ww, aa, mm, c = law._points()
    plug = law.m(law.move(aa, c[:, None]), ww) - law.psi
    tune = law.influence(aa, ww) @ law.derivative()
    mean = law.m(aa, ww)
    noise = law.ratio(aa, ww, c) ** 2 * mean * (1.0 - mean) / (laws.BETA + 1.0)
    full = float(np.sum(mm * ((plug + tune) ** 2 + noise)))
    dropped = float(np.sum(mm * (plug**2 + noise)))
    return float(np.sqrt(dropped / full))


def fixed_bias_coverage(bias_in_se: float) -> float:
    """The coverage of a truth that sits ``bias_in_se`` standard errors off the centre."""
    b = abs(bias_in_se)
    return float(norm.cdf(1.96 - b) - norm.cdf(-1.96 - b))


def substitution_bias(label: str, control: str) -> float:
    """The truth substitution's fixed bias in standard errors at the cell's n."""
    gap = truth(label) - substituted_truth(label, control)
    if control == "pooled_tuner_truth_control":
        stratum = _stratum(label)
        assert stratum is not None
        sd, _ = laws.stratum_sds(stratum)
        rows = laws.stratum_share(stratum) * CELL_N["strata"]
    else:
        sd, _ = laws.missing_sds()
        rows = CALIBRATION_N
    return float(gap / (sd / np.sqrt(rows)))


# ---------------------------------------------------------------------------- kernel bias

#: The declared ceiling on the relative kernel bias at n = 2,000 (X40 plan section 2.5, m5).
KERNEL_BIAS_LIMIT = 0.01
_HERMITE = np.polynomial.hermite_e.hermegauss(60)
_Z, _ZW = _HERMITE[0], _HERMITE[1] / np.sum(_HERMITE[1])
_GRID = np.linspace(-4.0, 4.0, 16_001)


def _silverman_scale(density: np.ndarray) -> float:
    """``0.9 min(sd, IQR / 1.34)`` of the dose law with this density on :data:`_GRID`."""
    step = _GRID[1] - _GRID[0]
    mass = density * step
    mass = mass / mass.sum()
    mean = float(np.sum(mass * _GRID))
    sd = float(np.sqrt(np.sum(mass * (_GRID - mean) ** 2)))
    cdf = np.cumsum(mass)
    iqr = float(np.interp(0.75, cdf, _GRID) - np.interp(0.25, cdf, _GRID))
    return 0.9 * min(sd, iqr / 1.34)


def _case(label: str) -> tuple[Any, ...]:
    """``(w, fw, g(a, w), jump(w), theta, rows)`` of the label's kernel quantities: the W
    grid and mass, the conditional (sub-)density of the continuous dose, the regression's
    jump at the cap, the population quantile and the rows the kernel averages over."""
    cell, _ = LABELS[label]
    stratum, level = _stratum(label), _level(label)
    if cell == "atoms":
        law = laws.ATOM_LAW
        w, fw = law._w_nodes()
        theta = float(law.theta[0])
        ((_, mass),) = law.atoms

        def jump_atoms(x: np.ndarray) -> np.ndarray:
            return law.m(np.full(x.shape, theta), x) - law.m(np.full(x.shape, theta - 1.0), x)

        return w, fw, law.g_c, jump_atoms, theta, (1.0 - mass) * CALIBRATION_N
    point = laws.stratum_law(stratum) if stratum is not None else laws.base()
    w, fw = point.w_grid
    theta = float(point.theta[0][0])
    rows = CALIBRATION_N * (laws.stratum_share(stratum) if stratum is not None else 1.0)

    def g(a: np.ndarray, x: np.ndarray) -> np.ndarray:
        return np.asarray(point.g1(a, x))

    if level is not None:
        z = int(level)

        def jump(x: np.ndarray) -> np.ndarray:
            return laws.m_level(np.full(x.shape, theta), x, z) - laws.m_level(
                np.full(x.shape, theta - 1.0), x, z
            )

    else:

        def jump(x: np.ndarray) -> np.ndarray:
            return point.m_point(x, np.full(x.shape, theta)) - point.m_point(
                x, np.full(x.shape, theta - 1.0)
            )

    return w, fw, g, jump, theta, rows


def kernel_biases(label: str, rule: str, n: int | None = None) -> dict[str, float]:
    """The relative kernel bias of ``f(theta)`` and of ``dPhi`` at ``n`` rows, by quadrature.

    The bandwidth is :func:`~cleverly.interventions.tuning.kernel_bandwidth`'s,
    ``0.9 min(sd, IQR / 1.34) m^(-1/5)`` over the ``m`` rows the kernel reads (the stratum's,
    or the doses off the atom), with the law's own scale, halved under ``"undersmoothed"``.
    The marginal stratum row reads the largest bias of its strata's tuners.
    """
    if "marginal" in label:
        strata = [
            kernel_biases(f"population_quantile_stratum{code}_tau2", rule, n)
            for code in laws.STRATA
        ]
        return {key: max(entry[key] for entry in strata) for key in strata[0]}
    w, fw, g, jump, theta, rows = _case(label)
    rows = rows * (CELL_N[LABELS[label][0]] if n is None else n) / CALIBRATION_N
    density = np.sum(fw[:, None] * g(_GRID[None, :], w[:, None]), axis=0)
    half = 0.5 if rule == "undersmoothed" else 1.0
    h = half * _silverman_scale(density) * rows ** (-0.2)

    def f_at(x: float) -> float:
        return float(np.sum(fw * g(np.full(w.size, x), w)))

    def d_at(x: float) -> float:
        return float(np.sum(fw * g(np.full(w.size, x), w) * jump(w)))

    edge = theta - 1.0
    smoothed_f = sum(wz * f_at(theta - h * z) for z, wz in zip(_Z, _ZW, strict=True))
    smoothed_d = sum(wz * d_at(edge - h * z) for z, wz in zip(_Z, _ZW, strict=True))
    return {
        "f": abs(smoothed_f / f_at(theta) - 1.0),
        "dPhi": abs(smoothed_d / d_at(edge) - 1.0),
    }


def declared_bandwidth(label: str, n: int | None = None) -> str | None:
    """The plan's rule: Silverman's bandwidth if every relative kernel bias at ``n`` is at
    most :data:`KERNEL_BIAS_LIMIT`, else the undersmoothed one if it then is, else ``None``."""
    for rule in ("silverman", "undersmoothed"):
        if max(kernel_biases(label, rule, n).values()) <= KERNEL_BIAS_LIMIT:
            return rule
    return None


# ---------------------------------------------------------------------------- rows


def term_dropped_se(result: Any, name: str, frame: pd.DataFrame, label: str) -> float:
    """The reported SE rescaled to the curve without the tuning term.

    The term enters the marginal and unstratified rows' curves as
    ``nuisance.policies.curve_terms[:, 0]`` and a stratum row's as
    :math:`1\\{S = s\\} / P_n(S = s)` times it.
    """
    curve = np.asarray(result.influence_curves[name], dtype=float)
    term = np.asarray(result.nuisance.policies.curve_terms[:, 0], dtype=float)
    stratum = _stratum(label)
    if stratum is not None:
        rows = frame["S"].to_numpy() == stratum
        term = np.where(rows, term / rows.mean(), 0.0)
    return float(result.estimates[name].std_error * np.std(curve - term) / np.std(curve))


def calibration_fit(cell: str, frame: pd.DataFrame) -> Any:
    return study.fit(cell, frame)


def _row_result(result: Any, label: str) -> Any:
    level = _level(label)
    return result if level is None else result[level]


def _row_truth(label: str, result: Any) -> float:
    """The truth the label's positive row carries (the one definition both paths read)."""
    if LABELS[label][0] == "fitted":
        return study.fold_average_truth(result)
    return truth(label)


def _fit_rows(
    family: str, cell: str, replicate: int, n: int, requested: int, frame: pd.DataFrame
) -> list[dict[str, Any]]:
    """The positive rows and the targeted control rows of one replication's one fit."""
    result = calibration_fit(cell, frame)
    shared: dict[str, Any] = {"replicate": replicate, "n": n, "requested": requested}
    rows: list[dict[str, Any]] = []
    for label in FIT_SETS[cell]:
        _, name = LABELS[label]
        fitted = _row_result(result, label)
        estimate = fitted.estimates[name]
        rows.append(
            replicate_row(
                property_name=family,
                cell=f"{label}__correctly_specified",
                role="positive",
                truth=_row_truth(label, fitted),
                estimate=estimate,
                alpha=STUDY.margins.alpha,
                **shared,
            )
        )
        for control in study.EXTRA_CONTROLS[label]:
            if control == "term_dropped_control":
                reference, se = truth(label), term_dropped_se(fitted, name, frame, label)
            else:
                reference, se = substituted_truth(label, control), float(estimate.std_error)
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


def _seed(family: str, cell: str, replicate: int) -> int:
    return stream_seed(STUDY, "property_sample", family, cell, replicate)


def _pilot_seed(family: str, cell: str, replicate: int) -> int:
    return stream_seed(STUDY, "diagnostic", "pilot", family, cell, replicate)


def fit_set_rows(
    family: str, cell: str, replicate: int, n: int, requested: int, seed: int | None = None
) -> list[dict[str, Any]]:
    frame = study.sample(cell, n, _seed(family, cell, replicate) if seed is None else seed)
    return _fit_rows(family, cell, replicate, n, requested, frame)


def declared_cells() -> tuple[PropertyCell, ...]:
    cells = []
    for label, (cell, _) in LABELS.items():
        for name, role in (
            ("correctly_specified", "positive"),
            ("shrunken_se_control", "control"),
            ("noise_control", "control"),
            *((control, "control") for control in study.EXTRA_CONTROLS[label]),
        ):
            cells.append(
                PropertyCell(
                    property="interval_calibration",
                    cell=f"{label}__{name}",
                    dgp=DeclaredLaw(label, name if name in SUBSTITUTION_CONTROLS else None),
                    outcome_learner=lambda: None,
                    treatment_learner=lambda: None,
                    n=CELL_N[cell],
                    replicates=CALIBRATION_REPLICATES[cell],
                    seed=_seed("interval_calibration", cell, 0),
                    role=role,
                    estimand=LABELS[label][1],
                )
            )
    return tuple(cells)


#: The controls that score a row on another parameter's truth (:func:`substituted_truth`).
SUBSTITUTION_CONTROLS = frozenset({"pooled_tuner_truth_control", "respondent_truth_control"})


class DeclaredLaw:
    """One direction of the point law, read at one row.

    Parameters
    ----------
    label : str
        The calibration label.
    control : str or None, default None
        A truth-substitution control, whose row is scored on :func:`substituted_truth`.
    """

    def __init__(self, label: str, control: str | None = None) -> None:
        self.label = label
        self.control = control
        self.name = f"point_Q_{LABELS[label][0]}"

    def truth(self) -> dict[str, float]:
        """The row's truth; the fitted row's rows carry their own."""
        value = (
            truth(self.label)
            if self.control is None
            else substituted_truth(self.label, self.control)
        )
        return {LABELS[self.label][1]: value}


#: The cells whose committed truth varies by replication: Q6's positive and shared controls.
REPLICATE_TRUTH_CELLS = frozenset(
    f"fold_average_fitted_tau2__{cell}"
    for cell in ("correctly_specified", "shrunken_se_control", "noise_control")
)


def replicate_truth(cell: str, replicate: int) -> float:
    """The exact truth one replication of a :data:`REPLICATE_TRUTH_CELLS` cell publishes.

    Redraws the replication's sample from its own stream, refits it, and reads the truth
    through the code that writes the ``truth`` column.
    """
    if cell not in REPLICATE_TRUTH_CELLS:
        raise ValueError(f"{cell} has a truth that does not vary by replication")
    frame = study.sample(
        "fitted", CALIBRATION_N, _seed("interval_calibration", "fitted", replicate)
    )
    return _row_truth("fold_average_fitted_tau2", calibration_fit("fitted", frame))


#: A property key: ``(family, cell, replicate, n, requested)``.
_Key = tuple[str, str, int, int, int]

DERIVED_CELLS: dict[str, tuple[str, ...]] = calibration_derived(tuple(LABELS))


def _draw(key: _Key) -> pd.DataFrame:
    family, cell, replicate, n, _ = key
    return study.sample(cell, n, _seed(family, cell, replicate))


def _fit(key: _Key, frame: pd.DataFrame) -> list[dict[str, Any]]:
    return _fit_rows(*key, frame)


def _cells_of(key: _Key) -> list[str]:
    family, cell, *_ = key
    out: list[str] = []
    for label in FIT_SETS[cell]:
        positive = f"{family}/{label}__correctly_specified"
        out += [
            positive,
            *(f"{family}/{label}__{control}" for control in study.EXTRA_CONTROLS[label]),
            *DERIVED_CELLS[positive],
        ]
    return out


def _cell_of(key: _Key) -> str:
    return _cells_of(key)[0]


def _replicate_of(key: _Key) -> int:
    return key[2]


def _seed_of(key: _Key) -> int:
    family, cell, replicate, *_ = key
    return _seed(family, cell, replicate)


def fit_bytes(n: int) -> int:
    return max(2 * one_fit_bytes(n), 2**30)


#: The share of a cell's requested replications that the accounting lets a run lose.
FAILURE_BOUND = study.FAILURE_BOUND

#: The draw-level statistic the accounting reports for each lost replicate.
PROPERTY_WITNESS = property_verdicts.SAMPLE_WITNESS


def generate_property_rows(
    *, n_jobs: int = STUDY_JOBS, budget: int | None = None, parts: Path | None = None
) -> pd.DataFrame:
    """Fit every property replication; ``budget`` caps each fit set."""
    jobs = memory_capped_workers(n_jobs, fit_bytes(max(CELL_N.values())))
    keys: list[_Key] = []
    for cell in FIT_SETS:
        requested = CALIBRATION_REPLICATES[cell] if budget is None else budget
        keys += [
            ("interval_calibration", cell, r, CELL_N[cell], requested) for r in range(requested)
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
                labels=tuple(LABELS),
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


#: The failure accounting's declared rules.  The calibration rule takes no efficiency band:
#: the noise control and the derived controls read the SE ratio or the coverage.
PROPERTY_RULES = (property_verdicts.calibration_rule(efficiency_band=None),)


# ---------------------------------------------------------------------------- pilot


def _pilot_rows(
    family: str, cell: str, replicate: int, n: int, requested: int
) -> list[dict[str, Any]]:
    """One pilot replication's rows, with its seconds and, for Q6, the coverage of the mean
    under the full-sample fitted shift."""
    started = time.perf_counter()
    frame = study.sample(cell, n, _pilot_seed(family, cell, replicate))
    rows = _fit_rows(family, cell, replicate, n, requested, frame)
    seconds = time.perf_counter() - started
    if cell == "fitted":
        full = laws.phi_shift(float(study.root_shift(frame).delta))
        positive = rows[0]
        half = CRITICAL * float(positive["std_error"])
        positive["full_sample_truth"] = full
        positive["full_sample_covered"] = int(abs(float(positive["estimate"]) - full) <= half)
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
        "controls": {},
    }
    for control in study.EXTRA_CONTROLS[label]:
        dropped = rows.loc[rows["cell"] == f"{label}__{control}"]
        out["controls"][control] = {
            "se_ratio": float(
                dropped["std_error"].mean()
                / float((dropped["estimate"] - dropped["truth"]).std(ddof=1))
            ),
            "coverage": float(dropped["covered"].mean()),
        }
    if "full_sample_covered" in own:
        out["full_sample_coverage"] = float(own["full_sample_covered"].mean())
    return out


def calibration_pilot(
    parts: Path, *, draws: int = PILOT_DRAWS, n_jobs: int = 1, cells: tuple[str, ...] = ()
) -> dict[str, Any]:
    """The pilot of every fit set, read with each row's own truth."""
    out: dict[str, Any] = {"arms": {}, "seconds": {}, "errors": {}}
    for cell in cells or tuple(FIT_SETS):
        keys = [("interval_calibration", cell, r, CELL_N[cell], draws) for r in range(draws)]
        rows = tools.run_in_parts(
            _pilot_rows, keys, label=f"pilot__{cell}", root=parts, n_jobs=n_jobs
        )
        out["seconds"][cell] = float(rows.groupby("replicate")["seconds"].sum().mean())
        for label in FIT_SETS[cell]:
            out["arms"][label] = arm_summary(rows, label)
        positives = rows.loc[rows["cell"].str.endswith("__correctly_specified")]
        errors = positives.assign(error=positives["estimate"] - positives["truth"]).pivot(
            index="replicate", columns="cell", values="error"
        )
        out["errors"][cell] = errors.corr().round(4).to_dict()
    return out


def label_correlations(pilot: dict[str, Any]) -> Callable[[list[str]], np.ndarray]:
    """The correlation of the labels' estimation errors, from the pilot; zero across fits."""
    matrix: dict[tuple[str, str], float] = {}
    for table in pilot["errors"].values():
        for column, entries in table.items():
            for row, value in entries.items():
                matrix[(row.split("__")[0], column.split("__")[0])] = float(value)

    def correlations(labels: list[str]) -> np.ndarray:
        return np.array(
            [[1.0 if a == b else matrix.get((a, b), 0.0) for b in labels] for a in labels]
        )

    return correlations


#: Per-fit seconds from the pilot (four workers on four cores, so contended) and the CPU-hours
#: they imply.  The primary fit is the base cell's.
_SECONDS: dict[str, float] = dict(POINT_PILOT["seconds"])
_HOUR = 3600.0
BUDGET: dict[str, Any] = {
    "seconds": _SECONDS,
    "cpu_hours": {
        "calibration": sum(_SECONDS[cell] * CALIBRATION_REPLICATES[cell] for cell in FIT_SETS)
        / _HOUR,
        "primary": study.PRIMARY_REPLICATES * _SECONDS["base"] / _HOUR,
    },
}
BUDGET["cpu_hours"]["python_total"] = (
    BUDGET["cpu_hours"]["calibration"] + BUDGET["cpu_hours"]["primary"]
)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("pilot", choices=("calibration",))
    parser.add_argument("--parts", type=Path, required=True)
    parser.add_argument("--jobs", type=int, default=1)
    parser.add_argument("--draws", type=int, default=None)
    parser.add_argument("--cells", nargs="*", default=())
    arguments = parser.parse_args(argv)
    result = calibration_pilot(
        arguments.parts,
        draws=arguments.draws or PILOT_DRAWS,
        n_jobs=arguments.jobs,
        cells=tuple(arguments.cells),
    )
    text = json.dumps(result, indent=2, sort_keys=True)
    (arguments.parts / f"{arguments.pilot}-pilot.json").write_text(text + "\n", encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
