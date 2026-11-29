"""Property families of ``option-ratio-trim-hazard`` (X80 plan section 5), and verdicts.

The cells are fixed before any run.  Each reads n = 2,000 and :data:`REPLICATES` replications.
``<t>`` is the algorithm (``iterative`` per horizon, or ``one_step``), ``<f>`` the fold setting
(``in_sample``, or ``stacked``, 5-fold cross-fitted) and ``<r>`` the regimen (``always`` or
``policy``).

* ``hazard_trim_point/<t>_<f>_<r>``: positive, bias equivalent.
* ``hazard_trim_necessity/<t>_<f>_always_trimmed``: control, bias beyond the margin and
  equivalent to its exact limit.
* ``hazard_trim_necessity/<t>_in_sample_<r>_untrimmed``: positive, bias equivalent.
* ``hazard_trim_reported/<cell>``: reported, no rule.

Every fit reads one draw of law ``LH`` per replicate (stream ``lh``), so the trimmed and
untrimmed fits, the two hazard learners, the two algorithms and the two fold settings differ on
the same data in the setting alone.  Every fit targets always-treat, the known policy and
never-treat on one cause (:data:`tests.studies._option_trim_hazard_law.SETTINGS`), and every
estimate cell reads one regimen's risk ``F(3)``.  Under a binding trim each regimen is targeted
by its own walk inside the fit, so a regimen's estimate is its fit alone.

* ``hazard_trim_point``: per horizon and one step, in sample and cross-fitted,
  ``ratio_trim=0.95``, the correct node-wise logistic hazards and correct mechanisms;
  always-treat and the policy.  The exact limit is the truth: each martingale increment of the
  trim remainder has mean zero when every hazard model is correct
  (:func:`tests.studies._option_trim_hazard_law.hazard_remainder`).
* ``hazard_trim_necessity``: the W-blind hazards and correct mechanisms.  Trimmed at 0.95 the
  fit keeps the remainder on the trimmed share, a control in every setting whose bias must lie
  wholly beyond the margin (always-treat; the policy's trimmed cells are reported).  Untrimmed,
  in sample, double robustness removes it, a positive for always-treat and the policy whose bias
  must lie wholly inside.
* ``hazard_trim_reported``: never-treat in every fit, the policy's W-blind trimmed fits, the fits
  trimmed at 0.99 (correct and W-blind) and the untrimmed correct fits, in sample, each regimen;
  and the trimmed share of each regimen's node-1 factors, in the per-horizon correct fits
  trimmed at 0.95 (in sample and cross-fitted) and at 0.99, against its population value
  (:func:`tests.studies._option_trim_hazard_law.trimmed_share`).  The share depends on the
  mechanism alone, which the algorithm and the hazard learner do not change.  The trim binds at
  node 1 only on ``LH`` (:data:`SHARE_NODES`), so no cell reads a later node's share; the cap of
  a later-node factor is covered by the fast-tier held-law hand check
  (``tests/unit/test_longitudinal_ratio_trim_hazard.py``).

**Rules.**  ``hazard_trim_point`` and ``hazard_trim_necessity`` read
:func:`~tests.studies.evidence.property_verdicts.bias_role_verdicts`.  Each control must also
recover its exact limit (:data:`CONTROL_TARGETS`, the truth plus :data:`EXACT_BIAS`):
:func:`~tests.studies.evidence.property_verdicts.alternative_target_verdicts` reads the 99%
interval of its errors about that limit against the positives' margin of 0.25 of its own SD,
and ANDs the verdict into the row's ``passed``.  The margin rule alone passes a control on any
large bias of either sign, so a trim that moved the estimate the wrong way, or by the wrong
amount, would pass it.  The equivalence carries the sign: every control's limit lies at least
1.5 SDs from zero, so an estimate within 0.25 SD of it has its sign.  The trimmed fits report
no interval (``trimmed_ratio_plugin``), so no cell reads coverage or the SE ratio.  Their rows
carry the plug-in diagnostic SE, which the summary publishes as the plug-in SE ratio.
``hazard_trim_reported`` is reported
(:func:`~tests.studies.evidence.property_verdicts.reported_verdicts`,
:data:`~tests.studies.evidence.property_verdicts.DIAGNOSTIC_ROLE`); a trimmed-share row carries
a unit placeholder SE (:func:`~tests.studies.evidence.properties.control_row`).

Every estimate row carries its exact-law limit (:data:`EXACT_BIAS`) in ``exact_bias``: the
limit of the estimate minus the truth, from the weighted fit on the quadrature law at the law's
thresholds (:data:`tests.studies._option_trim_hazard_law.DECLARED_LIMIT` at 0.95 and
:data:`~tests.studies._option_trim_hazard_law.REPORTED_LIMIT` at 0.99).  A cross-fitted cell
shares its in-sample limit.  It is in outcome units, not SD units.

A replication that raises is not redrawn; the failure accounting of
``docs/development/method-benchmarking.md`` applies at :data:`FAILURE_BOUND`.
"""

from __future__ import annotations

from typing import Any

import pandas as pd
from scipy.stats import norm

from tests.parallel import STUDY_JOBS
from tests.studies import _option_trim_hazard_law as law
from tests.studies import canonical_option_ratio_trim_hazard as study
from tests.studies.evidence import property_failures as pf
from tests.studies.evidence import property_verdicts
from tests.studies.evidence.properties import (
    REPLICATE_COLUMNS,
    PropertyCell,
    control_row,
    payload_cell,
    payload_replicate,
    replicate_row,
)
from tests.studies.evidence.property_verdicts import (
    DIAGNOSTIC_ROLE,
    alternative_target_verdicts,
    apply_shared_verdicts,
    bias_role_rule,
    bias_role_verdicts,
    finish,
    reported_verdicts,
)
from tests.studies.evidence.replication import fit_properties
from tests.studies.evidence.seeds import stream_seed

STUDY = study.STUDY
FAILURE_BOUND = study.FAILURE_BOUND
CRITICAL = float(norm.ppf(1.0 - STUDY.margins.alpha / 2.0))
N = 2_000
#: Every cell's replications: the planning value of plan section 5, which the design test's
#: rule gives at the planning bias of 0.05 SD (above the primaries floor of 1,000), and which
#: the pilot rule may only raise.
REPLICATES = 1_200
STREAM = "lh"

#: The fits whose trimmed share the reported family publishes, per regimen.
SHARE_SETTINGS = (
    "iterative_in_sample_right_trim95",
    "iterative_stacked_right_trim95",
    "iterative_in_sample_right_trim99",
)
#: The nodes whose trimmed share is a cell.  A later node's factor is ``1 / c <= 1.0821``, below
#: every threshold of ``LH``, so its share is zero by construction (the design test shows it)
#: and a cell would measure nothing.
SHARE_NODES = (1,)


def _outputs(name: str) -> tuple[tuple[str, str, str], ...]:
    """The ``(family, cell, regimen)`` of every estimate row the fit ``name`` writes."""
    setting = law.SETTINGS[name]
    fold = "stacked" if setting.cross_fit else "in_sample"
    stem = f"{setting.targeting}_{fold}"
    if setting.trim == law.TRIM and setting.hazard == "right":
        return (
            ("hazard_trim_point", f"{stem}_always", "always"),
            ("hazard_trim_point", f"{stem}_policy", "policy"),
            ("hazard_trim_reported", f"{name}_never", "never"),
        )
    if setting.trim == law.TRIM:
        return (
            ("hazard_trim_necessity", f"{stem}_always_trimmed", "always"),
            ("hazard_trim_reported", f"{name}_policy", "policy"),
            ("hazard_trim_reported", f"{name}_never", "never"),
        )
    if setting.trim is None and setting.hazard == "wrong":
        return (
            ("hazard_trim_necessity", f"{stem}_always_untrimmed", "always"),
            ("hazard_trim_necessity", f"{stem}_policy_untrimmed", "policy"),
            ("hazard_trim_reported", f"{name}_never", "never"),
        )
    return tuple(("hazard_trim_reported", f"{name}_{regimen}", regimen) for regimen in law.MASS)


#: Each fit: the estimate cells it writes as ``(family, cell, regimen)``.
FITS: dict[str, tuple[tuple[str, str, str], ...]] = {name: _outputs(name) for name in law.SETTINGS}
#: The trimmed-share cells, by fit: ``(cell, regimen, node)``.
SHARES: dict[str, tuple[tuple[str, str, int], ...]] = {
    name: tuple(
        (f"share_{name}_{regimen}_node{node}", regimen, node)
        for regimen in law.MASS
        for node in SHARE_NODES
    )
    for name in SHARE_SETTINGS
}


def _exact_bias(name: str, regimen: str) -> float:
    setting = law.SETTINGS[name]
    if setting.hazard == "right" or setting.trim is None:
        return 0.0
    if setting.trim == law.TRIM:
        return law.DECLARED_LIMIT[(setting.targeting, regimen, 1, 0)]
    return law.REPORTED_LIMIT[(setting.targeting, regimen)]


#: The exact-law limit of each estimate cell's bias, recomputed by the design test on the
#: quadrature law at :data:`tests.studies._option_trim_hazard_law.DECLARED_TOLERANCE`.  The
#: correct-hazard and untrimmed cells are 0 by construction; the design test shows each below
#: ``1e-8``.
EXACT_BIAS: dict[tuple[str, str], float] = {
    (family, cell): _exact_bias(name, regimen)
    for name, outputs in FITS.items()
    for family, cell, regimen in outputs
}

#: The exact limit each control must recover, by cell: the truth plus its limit's bias.
CONTROL_TARGETS: dict[str, float] = {
    cell: law.truth(regimen) + EXACT_BIAS[(family, cell)]
    for outputs in FITS.values()
    for family, cell, regimen in outputs
    if family == "hazard_trim_necessity" and cell.endswith("_trimmed")
}

#: The families read by the bias role rule.
BIAS_FAMILIES = ("hazard_trim_point", "hazard_trim_necessity")
#: The families that state no verdict.
REPORTED_FAMILIES = ("hazard_trim_reported",)
#: The summary columns this study adds.
EXTRA_COLUMNS = ("exact_bias",)

#: The draw-level statistic the accounting reports for each lost replicate.
PROPERTY_WITNESS = property_verdicts.SAMPLE_WITNESS


def _role(family: str, cell: str) -> str:
    if family in REPORTED_FAMILIES:
        return DIAGNOSTIC_ROLE
    if cell.endswith("_trimmed"):
        return "control"
    return "positive"


def share_name(regimen: str, node: int, quantile: float) -> str:
    """The estimand name of a trimmed-share row: one per regimen, node and trim quantile."""
    return f"trimmed_share[{regimen}, node {node}, q={quantile:g}]"


def _setting_share_name(setting: str, regimen: str, node: int) -> str:
    """:func:`share_name` at the trim quantile of ``setting``."""
    quantile = law.SETTINGS[setting].trim
    assert quantile is not None
    return share_name(regimen, node, quantile)


def sample_seed(replicate: int) -> int:
    """The seed of one replication; every fit of the replicate reads the same draw."""
    return stream_seed(STUDY, "property_sample", STREAM, replicate)


class DeclaredLaw:
    """The law a declared cell reads, with its exact truths.

    Parameters
    ----------
    label : str
        The law, :data:`tests.studies._option_trim_hazard_law.LAW`.
    """

    def __init__(self, label: str) -> None:
        self.label = label
        self.name = f"option_ratio_trim_hazard__{label}"

    def truth(self) -> dict[str, float]:
        out = {law.estimand(regimen): law.truth(regimen) for regimen in law.MASS}
        for name in SHARE_SETTINGS:
            quantile = law.SETTINGS[name].trim
            assert quantile is not None
            for _, regimen, node in SHARES[name]:
                out[share_name(regimen, node, quantile)] = law.trimmed_share(
                    regimen, quantile, node
                )
        return out


def declared_cells() -> tuple[PropertyCell, ...]:
    """Every sampled cell, with its role, size and replicate count."""

    def cell(family: str, name: str, setting: str, estimand: str) -> PropertyCell:
        return PropertyCell(
            property=family,
            cell=name,
            dgp=DeclaredLaw(law.LAW),
            outcome_learner=lambda: None,
            treatment_learner=lambda: None,
            n=N,
            replicates=REPLICATES,
            seed=sample_seed(0),
            role=_role(family, name),
            estimand=estimand,
            fit_kwargs={"setting": setting},
        )

    return (
        *(
            cell(family, name, setting, law.estimand(regimen))
            for setting, outputs in FITS.items()
            for family, name, regimen in outputs
        ),
        *(
            cell("hazard_trim_reported", name, setting, _setting_share_name(setting, regimen, node))
            for setting, shares in SHARES.items()
            for name, regimen, node in shares
        ),
    )


_Key = tuple[tuple[str, str, int, int, int, int, str]]


def _draw(key: _Key) -> pd.DataFrame:
    """The sample a key fits, a function of the key alone."""
    _, _, _, n, _, seed, _ = key[0]
    return law.sample(n, seed)


def _cells_of(key: _Key) -> list[str]:
    setting = key[0][1]
    return [
        *(f"{family}/{cell}" for family, cell, _ in FITS[setting]),
        *(f"hazard_trim_reported/{cell}" for cell, _, _ in SHARES.get(setting, ())),
    ]


def node_share(trim: Any, node: int) -> float:
    """The share of node ``node``'s positive entries that a fit's trim moved."""
    positive = trim.entries[:, node - 1] > 0.0
    count = int(positive.sum())
    return float(trim.trimmed[:, node - 1][positive].sum()) / count if count else 0.0


def _fit_replication(key: _Key, frame: pd.DataFrame) -> list[dict[str, Any]]:
    _, setting, replicate, n, requested, _, _ = key[0]
    result = law.fit(frame, law.SETTINGS[setting])
    rows = [
        replicate_row(
            property_name=family,
            cell=cell,
            role=_role(family, cell),
            replicate=replicate,
            n=n,
            requested=requested,
            truth=law.truth(regimen),
            estimate=result.estimates[law.estimand(regimen)],
            alpha=STUDY.margins.alpha,
        )
        for family, cell, regimen in FITS[setting]
    ]
    quantile = law.SETTINGS[setting].trim
    for cell, regimen, node in SHARES.get(setting, ()):
        assert quantile is not None
        trim = result.fits[f"{regimen} @ t={law.T}"].ratio_trim
        rows.append(
            control_row(
                property_name="hazard_trim_reported",
                cell=cell,
                replicate=replicate,
                n=n,
                requested=requested,
                truth=law.trimmed_share(regimen, quantile, node),
                estimate=node_share(trim, node),
                standard_error=1.0,
                critical=CRITICAL,
                role=DIAGNOSTIC_ROLE,
            )
        )
    return rows


def payloads(budget: int | None = None) -> list[_Key]:
    """Every replication key; ``budget`` caps each fit for a smoke run.

    A key is ``(("fit", setting, replicate, n, requested, seed, stream),)``; its systematic
    prefix reads the fit ``fit/<setting>``.
    """
    requested = REPLICATES if budget is None else min(budget, REPLICATES)
    return [
        (("fit", setting, replicate, N, requested, sample_seed(replicate), STREAM),)
        for setting in FITS
        for replicate in range(requested)
    ]


def generate_property_rows(*, n_jobs: int = STUDY_JOBS, budget: int | None = None) -> pd.DataFrame:
    """Fit every property replication; ``budget`` caps each fit for a smoke run."""
    outcomes = fit_properties(
        payloads(budget),
        _fit_replication,
        cells_of=_cells_of,
        cell_of=payload_cell,
        replicate_of=payload_replicate,
        n_jobs=n_jobs,
        draw=_draw,
    )
    rows = pd.DataFrame([row for result in outcomes for row in result])
    return rows.loc[:, list(REPLICATE_COLUMNS)].sort_values(
        ["property", "cell", "replicate"], ignore_index=True
    )


def summarize_properties(rows: pd.DataFrame) -> pd.DataFrame:
    """The bias verdicts of the point and necessity families; the reported fits stated.

    A control passes only if it is discriminated and recovers its exact limit
    (:data:`CONTROL_TARGETS`).
    """
    summary, rates = apply_shared_verdicts(rows, STUDY, extra_columns=EXTRA_COLUMNS, rate_labels=())
    bias_role_verdicts(summary, families=BIAS_FAMILIES)
    alternative_target_verdicts(
        summary,
        rows,
        STUDY,
        family="hazard_trim_necessity",
        alternative_truths=CONTROL_TARGETS,
    )
    for (family, cell), bias in EXACT_BIAS.items():
        mask = (summary["property"] == family) & (summary["cell"] == cell)
        summary.loc[mask, "exact_bias"] = bias
    reported_verdicts(summary, families=REPORTED_FAMILIES)
    return finish(summary, rates)


def _limit_rule() -> pf.FamilyRule:
    """The bias role rule, and each control's equivalence to its exact limit."""

    def target(ctx: pf.Context, row: pd.Series) -> float:
        return CONTROL_TARGETS[str(row["cell"])]

    return pf.FamilyRule(
        families=frozenset(BIAS_FAMILIES),
        shared="summarize_properties",
        clauses=(
            *bias_role_rule(BIAS_FAMILIES).clauses,
            pf.bias_clause(
                "limit equivalent",
                kind="equivalent",
                applies=pf.cells(*CONTROL_TARGETS),
                prefix="alternative_bias",
                truth=target,
            ),
        ),
    )


#: The failure accounting's declared rules: both verdict families read
#: :func:`~tests.studies.evidence.property_verdicts.bias_role_rule`, and each control adds the
#: equivalence to its exact limit that :func:`summarize_properties` ANDs into its verdict.
PROPERTY_RULES: tuple[Any, ...] = (_limit_rule(),)


def smoke_keys(draws: int) -> list[_Key]:
    """Keys of a smoke on the first ``draws`` replicates of every fit."""
    return payloads(draws)


def fit_keys(keys: list[_Key]) -> list[list[dict[str, Any]]]:
    """Fit keys in this process, for a smoke outside the driver."""
    return [_fit_replication(key, _draw(key)) for key in keys]


__all__ = [
    "CONTROL_TARGETS",
    "EXACT_BIAS",
    "FAILURE_BOUND",
    "FITS",
    "PROPERTY_RULES",
    "PROPERTY_WITNESS",
    "REPLICATES",
    "SHARES",
    "SHARE_NODES",
    "declared_cells",
    "generate_property_rows",
    "summarize_properties",
]
