"""What a method-evidence study declares, and the register of the studies that exist.

A study is a *declaration*: a law to sample from, an estimator configuration, the estimands
it reports, the margins its verdicts are bounded by, and where its artefacts and its
documentation row live.  Everything else -- the summaries, the verdicts, the negative
controls, the manifest, the documentation gate -- is shared machinery that reads this record.
Registering a new method is therefore a matter of writing one of these, not of copying a
study module.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from importlib import import_module
from pathlib import Path
from typing import Any, Literal

from tests.studies.evidence.inference import se_ratio_for_coverage

ROOT = Path(__file__).resolve().parents[3]


# The three declarations ran on a single revision with this shared source list.
X334_MODULES = (
    "tests/studies/correlated_contrast_interval.py",
    "tests/studies/x334_gates.py",
    "tests/studies/canonical_hazard_time_varying_multinode.py",
    "tests/studies/hazard_time_varying_multinode_properties.py",
    "tests/studies/hazard_time_varying_multinode_law.py",
    "tests/studies/canonical_hazard_time_varying.py",
    "tests/studies/hazard_time_varying_properties.py",
    "tests/studies/hazard_time_varying_law.py",
    "src/cleverly/longitudinal/hazard.py",
    "src/cleverly/longitudinal/hazard_backward.py",
    "tests/studies/evidence/inference.py",
    "tests/studies/evidence/performance.py",
    "tests/studies/evidence/properties.py",
    "tests/studies/evidence/property_verdicts.py",
    "tests/studies/evidence/schema.py",
    "tests/studies/evidence/seeds.py",
    "tests/studies/evidence/simultaneous.py",
    "tests/studies/canonical_mtp_policy_variance.py",
    "tests/studies/mtp_policy_variance_properties.py",
    "tests/studies/canonical_mtp_boundaries.py",
    "tests/studies/canonical_mtp_pricing.py",
    "tests/studies/mtp_boundaries_common.py",
    "tests/studies/mtp_boundaries_properties.py",
    "tests/studies/mtp_pricing_common.py",
    "tests/studies/mtp_pricing_properties.py",
    "tests/studies/mtp_study_tools.py",
    "tests/studies/fractional_glm.py",
    "tests/studies/oracle_density_bins.py",
    "tests/diagnostics/fix5_heavy_ratios/law_p_moments.csv",
    "tests/diagnostics/fix5_heavy_ratios/quadrature.csv",
    "tests/diagnostics/fix5_heavy_ratios/law_b_own_moments.csv",
    "tests/studies/mtp_policy_variance_screen.csv.gz",
    "tests/studies/mtp_policy_variance_pilot.csv.gz",
    "tests/studies/x334_driver.py",
    "tests/studies/x334_parts.py",
    "tests/studies/x334_fits.py",
)


@dataclass(frozen=True)
class Margins:
    """Pre-declared acceptance margins.

    Every field is a statement about the estimator that does not depend on how many
    replications were run, which is what lets more Monte Carlo make a verdict easier rather
    than harder.  ``coverage_floor`` is the binding validity claim; ``se_ratio_sanity`` is a
    wider screen on the reported standard error, and :meth:`validate` refuses a pair where
    the screen would bind first and quietly become the real gate.
    """

    confidence_level: float = 0.99
    alpha: float = 0.05
    bootstrap_replicates: int = 10_000
    #: Bias must lie within this many empirical standard deviations of zero.
    standardized_bias: float = 0.25
    #: The lower bound of the exact coverage interval must clear this.
    coverage_floor: float = 0.90
    #: Reported only: coverage above this is conservative rather than invalid.
    over_coverage_ceiling: float = 0.99
    #: Two-sided sanity band on mean reported SE over empirical SD.
    se_ratio_sanity: tuple[float, float] = (0.80, 1.20)
    #: Two-sided *calibration* band, for the one property cell where both nuisances are
    #: correctly specified.  Deliberately tighter than the coverage floor implies, which
    #: :meth:`__post_init__` forbids for ``se_ratio_sanity`` -- and the two are different
    #: instruments rather than the same one declared twice.  ``se_ratio_sanity`` is a screen
    #: standing behind a one-sided validity gate, applied to every estimand of every law
    #: including the ones whose influence-curve standard error is only conservative; here the
    #: study separately tests calibration against the sampling spread, so a departure is a
    #: defect rather than a regime.  Both remain equivalence-shaped, so both still become
    #: easier to satisfy as replications are added.
    calibration_se_ratio: tuple[float, float] = (0.93, 1.07)
    #: The same claim on the coverage scale, also two-sided.  Asking whether the exact
    #: interval lies inside this band is answerable and gets easier with replications; asking
    #: whether coverage *is* 0.95 is the point test the coverage floor exists to avoid.
    calibration_coverage: tuple[float, float] = (0.92, 0.98)
    #: How far above nominal a test's size may be established to sit.  One-sided: a test that
    #: under-rejects is conservative, and a power cell is what stops an inert one passing.
    type_i_margin: float = 0.05
    #: Paired mean difference, in pooled empirical standard deviations.
    paired_difference: float = 0.15
    rmse_noninferiority: float = 1.10
    coverage_noninferiority: float = -0.025
    calibration_noninferiority: float = 0.05

    def __post_init__(self) -> None:
        implied = se_ratio_for_coverage(self.coverage_floor, alpha=self.alpha)
        if self.se_ratio_sanity[0] > implied:
            raise ValueError(
                f"the SE sanity band's lower limit {self.se_ratio_sanity[0]} is tighter than "
                f"the coverage floor {self.coverage_floor} implies ({implied:.4f}), so the "
                f"screen would bind before the validity gate does"
            )
        low, high = self.calibration_se_ratio
        if low < self.se_ratio_sanity[0] or high > self.se_ratio_sanity[1]:
            raise ValueError(
                f"the calibration band {self.calibration_se_ratio} is not inside the sanity "
                f"band {self.se_ratio_sanity}, so it adds no claim the screen does not already "
                f"make"
            )
        if not low < 1.0 < high:
            raise ValueError(
                f"the calibration band {self.calibration_se_ratio} excludes a correctly scaled "
                f"standard error, so no valid estimator could satisfy it"
            )
        nominal = 1.0 - self.alpha
        if not self.calibration_coverage[0] < nominal < self.calibration_coverage[1]:
            raise ValueError(
                f"the calibration coverage band {self.calibration_coverage} excludes the "
                f"nominal rate {nominal}, so no valid interval could satisfy it"
            )
        if not 0.0 < self.confidence_level < 1.0:
            raise ValueError(f"confidence_level must be in (0, 1); got {self.confidence_level}")

    def as_json(self) -> dict[str, object]:
        return {
            "confidence_level": self.confidence_level,
            "alpha": self.alpha,
            "bootstrap_replicates": self.bootstrap_replicates,
            "standardized_bias_margin": self.standardized_bias,
            "coverage_floor": self.coverage_floor,
            "over_coverage_ceiling": self.over_coverage_ceiling,
            "se_ratio_sanity_band": list(self.se_ratio_sanity),
            "calibration_se_ratio_band": list(self.calibration_se_ratio),
            "calibration_coverage_band": list(self.calibration_coverage),
            "type_i_margin": self.type_i_margin,
            "paired_difference_margin_sd": self.paired_difference,
            "rmse_ratio_noninferiority_margin": self.rmse_noninferiority,
            "coverage_difference_noninferiority_margin": self.coverage_noninferiority,
            "calibration_excess_noninferiority_margin": self.calibration_noninferiority,
        }


COMPARISON_KINDS = ("matching implementation", "different estimator", "related target")


@dataclass(frozen=True)
class StudyRecord:
    """One row of the implementation validation grid, and all the machinery needs to check it."""

    #: The name the documentation grid's method cell must carry, verbatim.
    name: str
    slug: str
    #: Directory holding the committed artefacts.
    artifacts: Path
    #: Reader-facing document and the heading anchor its section lives under.
    document: str
    anchor: str
    #: Scenario name -> the estimands that scenario reports.
    scenarios: Mapping[str, tuple[str, ...]]
    replicates: int
    #: The sample size of every scenario that :attr:`scenario_n` does not name.
    n: int
    seed: int
    #: Number of nuisance functions the study's correctly specified calibration cell fits.
    nuisance_count: int = 2
    #: Scenario -> the scenario whose primary sample stream it owns.  This supports one
    #: observed law reported under several intervention levels: each exported scenario keeps
    #: its own rows, while all mapped scenarios draw the owner's realized sample.
    scenario_seed_owners: Mapping[str, str] = field(default_factory=dict)
    named_sample_streams: bool = False
    #: Scenario -> its own sample size, for a study whose scenarios run at different sizes.
    #:
    #: A scenario this mapping omits runs at :attr:`n`, so an empty mapping is a single-size
    #: study, which every reader treats exactly as before the field existed.  Read a scenario's
    #: size through :meth:`n_of`, and the sizes a run draws through :meth:`sizes`.
    scenario_n: Mapping[str, int] = field(default_factory=dict)
    #: Optional independent entropy for bootstrap and Monte Carlo summary intervals.  The
    #: realized samples still use ``seed``; this exists to avoid changing costly raw rows
    #: when a newly registered study discovers a cross-study resampling-stream collision.
    resampling_seed: int | None = None
    margins: Margins = field(default_factory=Margins)
    implementation: str = "cleverly"
    #: The comparison implementation, or ``None`` for a study with no canonical comparator.
    reference: str | None = None
    #: What the comparison supports, from the roadmap's "Comparisons" table.  Required exactly
    #: when ``reference`` or ``pending_reference`` is set.  ``docs/roadmap.md`` defines the three kinds, and the
    #: decision rule is the one in ``docs/development/method-benchmarking.md``.
    comparison: (
        Literal["matching implementation", "different estimator", "related target"] | None
    ) = None
    #: Rows whose kind differs from ``comparison``, keyed ``scenario:estimand`` or
    #: ``scenario:*`` for every estimand of one scenario, as ``equivalence.csv`` names them.
    comparison_overrides: Mapping[str, str] = field(default_factory=dict)
    #: Why this study keeps a comparator that fails its *own* independent truth gates.
    #:
    #: :mod:`tests.studies.evidence.comparison` already separates the two questions: whether
    #: the subject is similar to and no worse than the reference, and whether either is any
    #: good on its own.  A reference that degrades is reported in ``reference_valid`` rather
    #: than turning the subject's row red.  The regeneration driver nonetheless refused any
    #: run whose reference failed, which made deleting the comparator the only way to publish
    #: -- and deleting it throws away the paired similarity and non-inferiority evidence,
    #: which is the strongest statement a study can make about an implementation it did not
    #: write.
    #:
    #: Setting this string keeps the comparator and records the reason: the exception is
    #: allowed and the recorded reason is the point.  It relaxes nothing about the subject.  ``passed`` still
    #: gates on similarity and non-inferiority, and ``subject_valid`` is still required.
    accepted_reference_failure: str = ""
    #: The declared comparator whose runs are pending, or ``None``.
    #:
    #: The owner's rule: a method merges once its Python studies pass, and a comparator study
    #: is registered by a later change when its runs come in.  A pending record keeps
    #: ``reference`` at ``None``, so every reader that pairs rows reads it as unpaired, and
    #: :attr:`comparator_state` reads ``"pending"``.  The regeneration driver runs no reference
    #: process for it, and the manifest records the comparator as pending with the runner bytes
    #: declared at the run.  The change that adds the comparator moves this name to
    #: ``reference`` and regenerates the study.
    pending_reference: str | None = None
    #: Why the comparator runs are pending, and the roadmap item or queue row that owns them.
    #: Required with ``pending_reference``, in the spirit of ``accepted_reference_failure``.
    pending_reason: str = ""
    #: Scenario -> the estimands the reference reports, for a comparator that reaches part of
    #: the study.  Empty means that the reference reports every declared cell.
    #:
    #: A comparator can lack an estimand or a composition that the subject ships: EconML's
    #: ``DynamicDML`` reports blips and contrasts, and no regimen level, weight or cluster.
    #: The subject still reports every cell, and the paired comparison, the reference's truth
    #: tests and its failure accounting read only these cells.  A declared subset is checked
    #: against the rows, so a reference that silently loses a cell is refused, not unpaired.
    reference_scenarios: Mapping[str, tuple[str, ...]] = field(default_factory=dict)
    #: Estimands whose reference reports its standard error on a different scale, so a raw
    #: SE comparison would compare two different reported quantities.
    incomparable_se: frozenset[str] = frozenset()
    #: Scenarios whose keys carry a point claim only: an estimated mechanism whose reported
    #: standard error is a diagnostic with no validity claim (``AdaptiveIPTW`` withholds it as
    #: inference).  Their truth rows pass on the bias leg alone; coverage and the SE ratio are
    #: still published.  Their paired rows run no calibration leg (:meth:`se_comparable`).
    point_only_scenarios: frozenset[str] = frozenset()
    #: Scenarios declared as reported stress rows: a law on which the method's guarantee is
    #: pointwise and the study measures how far the estimate sits from the target, with no
    #: verdict on it.  Their truth rows publish bias, coverage and the SE ratio, and pass by
    #: declaration on those three legs.  Their failure bound legs are published in the failure
    #: accounting, red when the bound is exceeded, so a lost replicate is not hidden, and they
    #: still gate the record unless it opts out with :attr:`reported_bounds_gate`.  Their paired
    #: rows run no calibration leg.
    reported_scenarios: frozenset[str] = frozenset()
    #: Whether a reported scenario's failure bound gates the record.  ``True`` (the default): a
    #: reported scenario over its bound fails the gate like any other cell.  ``False``: a
    #: reported scenario's failure bound is published red but gates nothing
    #: (``failures.BOUND_REPORTED``), for a record that declared after its pilot that a reported
    #: cell's failures are evidence for an owner row rather than a defect of the gated cells.
    #: Every other scenario's bound gates either way.
    reported_bounds_gate: bool = True
    #: Repository-relative modules whose content the manifest records.
    modules: tuple[str, ...] = ()
    #: Import paths for the study-specific sampling/fitting and property adapters.
    runner_module: str = "tests.studies.canonical_tmle"
    properties_module: str = "tests.studies.canonical_properties"
    #: Property name -> the cells the committed property summary must contain.
    property_cells: Mapping[str, tuple[str, ...]] = field(default_factory=dict)
    #: Estimand -> the exact standard deviation of that estimand's efficient influence curve
    #: under this study's declared law, on the scale the study reports inference on.
    #:
    #: Declared here rather than read off the property module by name, for the reason the
    #: ``margin:`` blocks in :mod:`tests.studies.evidence.claims` are keyed off the declared
    #: cells: a duck-typed guard publishes a bound because a constant happens to be
    #: importable, and it goes quiet the day the constant is renamed.  A study that can
    #: compute an exact bound at all declares it, and :func:`claims.thresholds` publishes
    #: each one as ``bound:<estimand>_standard_error`` at this study's own sample size.  A
    #: reader can then compare the bound against the ``mean_std_error`` the artefacts record
    #: for the same estimand, which is what decides a disagreement between two
    #: implementations rather than merely reporting one.
    efficiency_bounds: Mapping[str, float] = field(default_factory=dict)
    #: The outcome a horizon-indexed key reports: ``"absorbing"`` for a cumulative risk or
    #: incidence, ``"repeated"`` for the mean of a repeated outcome.  A key alone cannot
    #: tell ``ate_regimen[a vs b @ t=2]`` of the two apart, so the record declares it.
    outcome_kind: str = "absorbing"
    #: Whether interval-calibration cells publish ratios against an exact efficiency bound.
    #: A study may use an exact bound only to size a negative control without claiming that
    #: its deliberately misspecified estimator attains the bound.
    calibration_efficiency_ratio: bool = True
    #: Bias families whose rows each answer to their own standardized-bias interval.
    #:
    #: A positive passes when its interval lies inside the margin and a control when it lies
    #: wholly outside, each on an independent stream at its own n.  No displacement is computed
    #: between the two arms, so :func:`tests.studies.evidence.claims.thresholds` publishes no
    #: displacement threshold for these families and the pair test reads no displacement column.
    bias_row_families: frozenset[str] = frozenset()
    #: Measured-table quantity -> the decimal places that quantity's claim needs.
    #:
    #: :func:`tests.studies.evidence.document.render` chooses a precision from the value
    #: alone, which is all it can see.  That is enough for a claim about one number and not
    #: enough for a claim of *agreement between two rows*.  This study's exact log-odds-ratio
    #: bound is 0.13204392 and the standard error measured against it is 0.13204485; at four
    #: decimals both print as ``0.1320``, and the table then shows two numbers that happen to
    #: look equal rather than an implementation attaining its bound.
    #:
    #: A study names the quantities whose claim is agreement, and the decimals that claim
    #: needs.  Declaring nothing keeps the value-only precision for every row, so this widens
    #: no table but the one that asked.  ``document.fill`` is what applies it, which keeps the
    #: generator the source of the precision rather than the person editing the document.
    quoted_decimals: Mapping[str, int] = field(default_factory=dict)
    #: ``"gated"`` refuses publication when a scientific verdict fails. ``"reporting"``
    #: publishes the complete result, including red verdicts, but never relaxes schema,
    #: provenance, convergence, or replication-accounting checks.
    publication_policy: Literal["gated", "reporting"] = "gated"
    #: What the paired comparison with the reference claims.  ``"gated"`` publishes the
    #: similarity and non-inferiority verdict in ``equivalence.csv``'s ``passed`` column, and
    #: the regeneration gates and the red-cell ledger read it.  ``"descriptive"`` publishes the
    #: same endpoints with no ``passed`` column: the regeneration gates nothing on them, the
    #: failure accounting adds no paired row, and the ledger reads none of them.  A study
    #: declares it when the two implementations do not compute the same selected estimate by
    #: construction, so a paired verdict would test a declared difference rather than either
    #: implementation.  ``canonical-ctmle-sequences`` is the case: R ``ctmle`` scores its
    #: cross-validation after an all-row refit (X16 plan, quirk 2).
    paired_role: Literal["gated", "descriptive"] = "gated"
    #: Further committed result files that the property module writes beside its rows, through
    #: a ``generate_property_artifacts`` hook.  A record that declares them must have the
    #: hook, and the regeneration driver writes and hashes each one.
    property_artifacts: tuple[str, ...] = ()
    #: How the property record is committed. ``"replicates"``: every property row, in
    #: ``property-replicates.parquet``. ``"moments"`` (X54 (l) plan 5.7, rev 6.1): a sharded
    #: study too large to commit its rows, which commits the in-shard summary, the additive cell
    #: moments (``property-moments.parquet``), the audit block of replicates 0 to 99
    #: (``property-audit-rows.parquet``) and the study's own further tables; its regeneration is
    #: the module's own sharded run and combine, and the driver reuses the committed record. Every
    #: shared reader of ``property-replicates.parquet`` refuses or skips a moments record.
    record_kind: str = "replicates"
    #: The committed property files of a moments record beside its ``properties.csv``, in place of
    #: ``property-replicates.parquet``. The study's own module writes them, not
    #: ``manifest.write_rows``; the driver hashes each one.
    moment_files: tuple[str, ...] = ()
    #: Further committed result files supplied by a study-specific ``extra_artifacts`` hook.
    extra_artifacts: tuple[str, ...] = ()
    #: Whether each replication row carries its own truth.
    #:
    #: A data-adaptive target, such as the value of rules learned on each training fold,
    #: differs from one sample to the next.  The spread of the estimate then differs from the
    #: spread of the error, and every statistic has to read the error.  A record that sets
    #: this reads the error ``estimate - truth`` row by row in every summary and verdict,
    #: skips the schema's constancy check, publishes the mean truth with ``truth_min`` and
    #: ``truth_max``, and reports inference on the level scale only.  Every other record
    #: keeps its arithmetic byte for byte, because subtracting a constant truth first would
    #: move the last bits.  ``docs/development/method-benchmarking.md``, "A truth that varies
    #: by replication", states the rule.
    truth_varies_by_replicate: bool = False
    #: Implementation -> the share of replicates that may fail in one cell before the cell is
    #: red (RM39 part a2).  An absent implementation has bound 0, so one failure is a red cell.
    #: Every registered study declares 0.01 for each implementation, for its next run (RM39b2).
    #:
    #: Declare a bound before the study's first run under it, and never raise it after a run
    #: has shown failures: a re-run draws the same seeds and meets the same failures, so a
    #: raised bound would buy the pass.  ``tests/studies/evidence/failures.py`` applies it, and
    #: ``docs/development/method-benchmarking.md``, "Comparator fitting failures", states the
    #: rule.  The manifest records the bound a run applied; the published claims quote it from
    #: there (:func:`tests.studies.evidence.failures.applied_bounds`).
    failure_bound: Mapping[str, float] = field(default_factory=dict)
    #: Scenario -> the paired prefix: the reference fits replicates ``0 .. count - 1`` of that
    #: scenario only (X59).  A scenario it omits pairs every declared replicate.
    #:
    #: A comparator that costs hours per replicate cannot refit every committed replicate, so a
    #: record declares the prefix before the run, from timings alone.  The subject keeps every
    #: replicate for its own truth rows; the paired comparison, the reference's truth rows and
    #: its failure accounting read the prefix, and ``equivalence.csv`` records its count.  Read
    #: a cell's count through :meth:`replicates_of`.
    reference_replicates: Mapping[str, int] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if (self.record_kind == "moments") != bool(self.moment_files):
            raise ValueError("a moments record names its moment_files, and no other record has any")
        unknown = self.reported_scenarios - set(self.scenarios)
        if unknown:
            raise ValueError(f"reported_scenarios names undeclared scenarios: {sorted(unknown)}")
        unknown = self.point_only_scenarios - set(self.scenarios)
        if unknown:
            raise ValueError(f"point_only_scenarios names undeclared scenarios: {sorted(unknown)}")
        undeclared = self.bias_row_families - set(self.property_cells)
        if undeclared:
            raise ValueError(
                f"bias_row_families names families the record does not declare: {sorted(undeclared)}"
            )
        named_reference = self.reference or self.pending_reference
        if self.publication_policy not in ("gated", "reporting"):
            raise ValueError(
                "publication_policy must be 'gated' or 'reporting'; "
                f"got {self.publication_policy!r}"
            )
        if self.paired_role not in ("gated", "descriptive"):
            raise ValueError(
                f"paired_role must be 'gated' or 'descriptive'; got {self.paired_role!r}"
            )
        if self.paired_role == "descriptive" and named_reference is None:
            raise ValueError("a descriptive paired role needs a reference to pair with")
        if self.truth_varies_by_replicate and self.reference is not None:
            raise ValueError(
                "a record whose truth varies by replication cannot declare a reference: the "
                "paired comparison reads one truth per cell"
            )
        named = self.reference or self.pending_reference
        if (self.comparison is None) != (named is None):
            raise ValueError(
                "comparison is required exactly when reference or pending_reference is set; "
                f"got reference={self.reference!r}, pending_reference="
                f"{self.pending_reference!r}, comparison={self.comparison!r}"
            )
        if self.comparison is not None and self.comparison not in COMPARISON_KINDS:
            raise ValueError(
                f"comparison must be one of {COMPARISON_KINDS}; got {self.comparison!r}"
            )
        for key, kind in self.comparison_overrides.items():
            scenario, _, estimand = key.partition(":")
            if not scenario or not estimand:
                raise ValueError(
                    f"comparison_overrides key must be 'scenario:estimand'; got {key!r}"
                )
            if kind not in COMPARISON_KINDS:
                raise ValueError(
                    f"comparison_overrides[{key!r}] must be one of {COMPARISON_KINDS}; got {kind!r}"
                )
        if self.comparison_overrides and self.comparison is None:
            raise ValueError("comparison_overrides needs a comparison default")
        if self.pending_reference is not None:
            if self.reference is not None:
                raise ValueError(
                    "a record declares either a compared reference or a pending one, not both: "
                    "the change that adds the comparator moves pending_reference to reference"
                )
            if not self.pending_reason.strip():
                raise ValueError(
                    "pending_reference needs a pending_reason that names why the comparator "
                    "runs are pending and which item owns them"
                )
            if self.truth_varies_by_replicate:
                raise ValueError(
                    "a record whose truth varies by replication cannot declare a pending "
                    "reference: the paired comparison it waits for reads one truth per cell"
                )
            if self.accepted_reference_failure:
                raise ValueError(
                    "accepted_reference_failure judges a comparator run, and a pending "
                    "comparator has not run"
                )
        elif self.pending_reason:
            raise ValueError("pending_reason is set without a pending_reference")
        if self.reference_scenarios:
            if named is None:
                raise ValueError("reference_scenarios needs a reference or a pending reference")
            unknown_cells = {
                scenario: sorted(set(estimands) - set(self.scenarios.get(scenario, ())))
                for scenario, estimands in self.reference_scenarios.items()
                if scenario not in self.scenarios or set(estimands) - set(self.scenarios[scenario])
            }
            if unknown_cells:
                raise ValueError(
                    f"reference_scenarios names cells the study does not declare: {unknown_cells}"
                )
            empty = sorted(name for name, names in self.reference_scenarios.items() if not names)
            if empty:
                raise ValueError(f"reference_scenarios gives no estimand for {empty}")
        if self.reference_replicates:
            if named is None:
                raise ValueError("reference_replicates needs a reference or a pending reference")
            unknown_prefix = set(self.reference_replicates) - set(self.scenarios)
            if unknown_prefix:
                raise ValueError(
                    f"reference_replicates names unknown scenarios: {sorted(unknown_prefix)}"
                )
            wrong_prefix = {
                name: count
                for name, count in self.reference_replicates.items()
                if isinstance(count, bool)
                or not isinstance(count, int)
                or not 2 <= count <= self.replicates
            }
            if wrong_prefix:
                raise ValueError(
                    f"a reference prefix must be an integer in [2, {self.replicates}]; "
                    f"got {wrong_prefix}"
                )
        if self.resampling_seed is not None and self.resampling_seed < 0:
            raise ValueError("resampling_seed must be non-negative")
        # A bound may be declared for a pending comparator before its first run.
        declared = {*self.implementations, *filter(None, (self.pending_reference,))}
        unknown_bounds = set(self.failure_bound) - declared
        if unknown_bounds:
            raise ValueError(
                f"failure_bound names undeclared implementations: {sorted(unknown_bounds)}"
            )
        outside = {
            name: bound for name, bound in self.failure_bound.items() if not 0.0 <= bound <= 0.05
        }
        if outside:
            raise ValueError(f"a failure bound must lie in [0, 0.05]; got {outside}")
        if self.nuisance_count < 1:
            raise ValueError("nuisance_count must be positive")
        unknown_sizes = set(self.scenario_n) - set(self.scenarios)
        if unknown_sizes:
            raise ValueError(f"scenario_n names unknown scenarios: {sorted(unknown_sizes)}")
        wrong_sizes = {
            name: size
            for name, size in self.scenario_n.items()
            if isinstance(size, bool) or not isinstance(size, int) or size < 1
        }
        if wrong_sizes:
            raise ValueError(f"scenario_n sizes must be positive integers; got {wrong_sizes}")
        owners_apart = {
            scenario: owner
            for scenario, owner in self.scenario_seed_owners.items()
            if self.n_of(scenario) != self.n_of(owner)
        }
        if owners_apart:
            raise ValueError(
                "a scenario that draws its owner's sample must run at the owner's size; "
                f"scenario_n separates {owners_apart}"
            )
        scenarios = set(self.scenarios)
        unknown = set(self.scenario_seed_owners) | set(self.scenario_seed_owners.values())
        unknown -= scenarios
        if unknown:
            raise ValueError(f"scenario_seed_owners names unknown scenarios: {sorted(unknown)}")
        chained = {
            scenario: owner
            for scenario, owner in self.scenario_seed_owners.items()
            if owner in self.scenario_seed_owners and self.scenario_seed_owners[owner] != owner
        }
        if chained:
            raise ValueError(
                "scenario_seed_owners must point directly to an owning scenario; "
                f"found chained owners {chained}"
            )

    def n_of(self, scenario: str) -> int:
        """The sample size of ``scenario``: its :attr:`scenario_n` entry, else :attr:`n`."""
        return int(self.scenario_n.get(scenario, self.n))

    def sizes(self, n: int) -> dict[str, int]:
        """Scenario -> the size a run at ``n`` draws.

        At the declared ``n`` each scenario takes :meth:`n_of`.  Any other ``n`` is an
        override, such as a smoke run, and every scenario takes it.
        """
        if n == self.n:
            return {scenario: self.n_of(scenario) for scenario in self.scenarios}
        return {scenario: int(n) for scenario in self.scenarios}

    def replicates_of(self, implementation: str, scenario: str) -> int:
        """The replicates of ``scenario`` that ``implementation`` reports.

        The subject reports every declared replicate.  The reference reports the prefix that
        :attr:`reference_replicates` declares for the scenario, else every replicate.
        """
        if implementation in (self.reference, self.pending_reference):
            return int(self.reference_replicates.get(scenario, self.replicates))
        return self.replicates

    def comparison_kind(self, scenario: str, estimand: str) -> str | None:
        """The kind of one equivalence row: an exact override, a scenario override, or the default."""
        return self.comparison_overrides.get(
            f"{scenario}:{estimand}",
            self.comparison_overrides.get(f"{scenario}:*", self.comparison),
        )

    def se_comparable(self, scenario: str, estimand: str) -> bool:
        """Whether a paired cell compares the two standard errors (its calibration leg)."""
        return (
            estimand not in self.incomparable_se
            and scenario not in self.point_only_scenarios
            and scenario not in self.reported_scenarios
        )

    def reported(self, implementation: str) -> Mapping[str, tuple[str, ...]]:
        """Scenario -> the estimands ``implementation`` reports.

        The subject reports every declared cell.  The reference reports
        :attr:`reference_scenarios` when the record declares a subset, else every cell.
        """
        if self.reference_scenarios and implementation in (
            self.reference,
            self.pending_reference,
        ):
            return self.reference_scenarios
        return self.scenarios

    def paired_cells(self) -> frozenset[tuple[str, str]]:
        """The ``(scenario, estimand)`` cells the paired comparison reads."""
        named = self.reference or self.pending_reference
        cells = self.scenarios if named is None else self.reported(named)
        return frozenset((scenario, name) for scenario, names in cells.items() for name in names)

    @property
    def implementations(self) -> tuple[str, ...]:
        return (
            (self.implementation,)
            if self.reference is None
            else (self.implementation, self.reference)
        )

    @property
    def comparator_state(self) -> Literal["none", "pending", "compared"]:
        """``"compared"`` with a reference, ``"pending"`` with a pending one, else ``"none"``."""
        if self.reference is not None:
            return "compared"
        return "none" if self.pending_reference is None else "pending"

    @property
    def estimands(self) -> frozenset[str]:
        return frozenset(name for names in self.scenarios.values() for name in names)

    @property
    def cells(self) -> int:
        """Scenario-estimand cells, which is what the paired verdict table has one row per."""
        return sum(len(names) for names in self.scenarios.values())

    def artifact(self, name: str) -> Path:
        return self.artifacts / name

    @property
    def document_path(self) -> Path:
        return ROOT / self.document

    def runner(self) -> Any:
        """The study-specific module that draws samples and refits the subject."""
        return import_module(self.runner_module)

    def properties(self) -> Any:
        """The study-specific module that generates and summarizes property cells."""
        return import_module(self.properties_module)


def property_record_files(record: StudyRecord) -> tuple[str, ...]:
    """The committed files that hold ``record``'s property draws, by its ``record_kind``."""
    if record.record_kind == "moments":
        return record.moment_files
    return ("property-replicates.parquet",)


def registered() -> tuple[StudyRecord, ...]:
    """Every registered study, in registration order.

    Imported lazily so the framework modules stay importable without pulling in a study's
    estimator configuration, and so a study module can import the framework.
    """
    from tests.studies.adaptive_iptw_regime_missing_crossfit import (
        STUDY as ADAPTIVE_IPTW_REGIME_MISSING_CROSSFIT,
    )
    from tests.studies.adaptive_iptw_repeats import STUDY as ADAPTIVE_IPTW_REPEATS
    from tests.studies.adaptive_tmle_selective import STUDY as ADAPTIVE_TMLE_SELECTIVE
    from tests.studies.adaptive_tmle_trial import STUDY as ADAPTIVE_TMLE_TRIAL
    from tests.studies.asymmetric_wald import STUDY as ASYMMETRIC_WALD
    from tests.studies.band_t_reference import STUDY as BAND_T_REFERENCE
    from tests.studies.band_t_reference_held_out import STUDY as BAND_T_REFERENCE_HELD_OUT
    from tests.studies.band_t_reference_stochastic import STUDY as BAND_T_REFERENCE_STOCHASTIC
    from tests.studies.blip_projection import STUDY as BLIP_PROJECTION
    from tests.studies.blip_projection_ladder import STUDY as BLIP_PROJECTION_LADDER
    from tests.studies.boundary_node_ltmle import STUDY as BOUNDARY_NODE_LTMLE
    from tests.studies.calibration_columns import STUDY as CALIBRATION_COLUMNS
    from tests.studies.calibration_slope_warning import STUDY as CALIBRATION_SLOPE_WARNING
    from tests.studies.canonical_adaptive_iptw import STUDY as ADAPTIVE_IPTW
    from tests.studies.canonical_adaptive_iptw_pairing import STUDY as ADAPTIVE_IPTW_PAIRING
    from tests.studies.canonical_categorical_incremental import STUDY as CATEGORICAL_INCREMENTAL
    from tests.studies.canonical_categorical_ltmle import STUDY as CANONICAL_CATEGORICAL_LTMLE
    from tests.studies.canonical_categorical_ltmle_crossfit import (
        STUDY as CANONICAL_CATEGORICAL_LTMLE_CROSSFIT,
    )
    from tests.studies.canonical_cde_tmle import STUDY as CANONICAL_CDE_TMLE
    from tests.studies.canonical_clustered_tmle import STUDY as CANONICAL_CLUSTERED_TMLE
    from tests.studies.canonical_composite_drtmle import STUDY as CANONICAL_COMPOSITE_DRTMLE
    from tests.studies.canonical_composite_tmle_targets import STUDY as COMPOSITE_TMLE_TARGETS
    from tests.studies.canonical_crossfit_longitudinal_msm import (
        STUDY as CROSSFIT_LONGITUDINAL_MSM,
    )
    from tests.studies.canonical_ctmle_derivative import STUDY as CANONICAL_CTMLE_DERIVATIVE
    from tests.studies.canonical_ctmle_oat import STUDY as CANONICAL_CTMLE_OAT
    from tests.studies.canonical_ctmle_oat_per_arm import STUDY as CTMLE_OAT_PER_ARM
    from tests.studies.canonical_ctmle_oat_per_arm_parametric import (
        STUDY as CTMLE_OAT_PER_ARM_PARAMETRIC,
    )
    from tests.studies.canonical_ctmle_oat_per_arm_parametric_crossfit import (
        STUDY as CTMLE_OAT_PER_ARM_PARAMETRIC_CROSSFIT,
    )
    from tests.studies.canonical_ctmle_oat_per_arm_parametric_extensions import (
        STUDY as CTMLE_OAT_PER_ARM_PARAMETRIC_EXTENSIONS,
    )
    from tests.studies.canonical_ctmle_oat_per_arm_strata_missing import (
        STUDY as CTMLE_OAT_PER_ARM_STRATA_MISSING,
    )
    from tests.studies.canonical_ctmle_selector import STUDY as CANONICAL_CTMLE_SELECTOR
    from tests.studies.canonical_ctmle_sequences import STUDY as CANONICAL_CTMLE_SEQUENCES
    from tests.studies.canonical_cumulative_bound_omission import (
        STUDY as CUMULATIVE_BOUND_OMISSION,
    )
    from tests.studies.canonical_cvtmle import STUDY as CANONICAL_CVTMLE
    from tests.studies.canonical_deterministic_regimes import (
        STUDY as CANONICAL_DETERMINISTIC_REGIMES,
    )
    from tests.studies.canonical_drtmle import STUDY as CANONICAL_DRTMLE
    from tests.studies.canonical_full_refit_bootstrap import STUDY as FULL_REFIT_BOOTSTRAP
    from tests.studies.canonical_hazard_msm import STUDY as HAZARD_MSM
    from tests.studies.canonical_hazard_mtp import STUDY as HAZARD_MTP
    from tests.studies.canonical_hazard_multinode import STUDY as HAZARD_MULTINODE
    from tests.studies.canonical_hazard_time_varying import STUDY as HAZARD_TIME_VARYING
    from tests.studies.canonical_hazard_time_varying_multinode import (
        STUDY as HAZARD_TIME_VARYING_MULTINODE,
    )
    from tests.studies.canonical_in_sample_design_width import STUDY as IN_SAMPLE_DESIGN_WIDTH
    from tests.studies.canonical_in_sample_design_width_clusters import (
        STUDY as IN_SAMPLE_DESIGN_WIDTH_CLUSTERS,
    )
    from tests.studies.canonical_in_sample_design_width_events import (
        STUDY as IN_SAMPLE_DESIGN_WIDTH_EVENTS,
    )
    from tests.studies.canonical_in_sample_design_width_longitudinal import (
        STUDY as IN_SAMPLE_DESIGN_WIDTH_LONGITUDINAL,
    )
    from tests.studies.canonical_incremental_interventions import (
        STUDY as CANONICAL_INCREMENTAL_INTERVENTIONS,
    )
    from tests.studies.canonical_ipsi_repeated import STUDY as CANONICAL_IPSI_REPEATED
    from tests.studies.canonical_isotonic_binding import STUDY as ISOTONIC_BINDING
    from tests.studies.canonical_known_mechanism import STUDY as KNOWN_MECHANISM
    from tests.studies.canonical_known_mechanism_drtmle import STUDY as KNOWN_MECHANISM_DRTMLE
    from tests.studies.canonical_known_node_mechanisms import STUDY as KNOWN_NODE_MECHANISMS
    from tests.studies.canonical_known_sample_weights import STUDY as KNOWN_SAMPLE_WEIGHTS
    from tests.studies.canonical_learned_weighted_tmle import (
        STUDY as CANONICAL_LEARNED_WEIGHTED_TMLE,
    )
    from tests.studies.canonical_long_horizon_categorical_ltmle import (
        STUDY as LONG_HORIZON_CATEGORICAL_LTMLE,
    )
    from tests.studies.canonical_long_horizon_ltmle import STUDY as LONG_HORIZON_LTMLE
    from tests.studies.canonical_long_horizon_sdr import STUDY as LONG_HORIZON_SDR
    from tests.studies.canonical_longitudinal_incremental import STUDY as LONGITUDINAL_IPSI
    from tests.studies.canonical_longitudinal_incremental_dropout import (
        STUDY as LONGITUDINAL_IPSI_DROPOUT,
    )
    from tests.studies.canonical_longitudinal_msm import STUDY as CANONICAL_LONGITUDINAL_MSM
    from tests.studies.canonical_longitudinal_mtp import STUDY as LONGITUDINAL_MTP
    from tests.studies.canonical_longitudinal_sdr import STUDY as LONGITUDINAL_SDR
    from tests.studies.canonical_ltmle import STUDY as CANONICAL_LTMLE
    from tests.studies.canonical_ltmle_competing import STUDY as CANONICAL_LTMLE_COMPETING
    from tests.studies.canonical_ltmle_competing_crossfit import (
        STUDY as CANONICAL_LTMLE_COMPETING_CROSSFIT,
    )
    from tests.studies.canonical_ltmle_crossfit import STUDY as CANONICAL_LTMLE_CROSSFIT
    from tests.studies.canonical_ltmle_repeated import STUDY as CANONICAL_LTMLE_REPEATED
    from tests.studies.canonical_ltmle_survival import STUDY as CANONICAL_LTMLE_SURVIVAL
    from tests.studies.canonical_ltmle_survival_crossfit import (
        STUDY as CANONICAL_LTMLE_SURVIVAL_CROSSFIT,
    )
    from tests.studies.canonical_mar_arm_indexed_cvtmle import (
        STUDY as CANONICAL_MAR_ARM_INDEXED_CVTMLE,
    )
    from tests.studies.canonical_mar_attributable import STUDY as CANONICAL_MAR_ATTRIBUTABLE
    from tests.studies.canonical_mar_drtmle import STUDY as CANONICAL_MAR_DRTMLE
    from tests.studies.canonical_mar_natural_course import (
        STUDY as CANONICAL_MAR_NATURAL_COURSE,
    )
    from tests.studies.canonical_mar_natural_course_cvtmle import (
        STUDY as CANONICAL_MAR_NATURAL_COURSE_CVTMLE,
    )
    from tests.studies.canonical_mar_tmle import STUDY as CANONICAL_MAR_TMLE
    from tests.studies.canonical_msm_cumulative_bound import STUDY as MSM_CUMULATIVE_BOUND
    from tests.studies.canonical_mtp_boundaries import STUDY as MTP_BOUNDARIES
    from tests.studies.canonical_mtp_density_tails import STUDY as MTP_DENSITY_TAILS
    from tests.studies.canonical_mtp_policy_variance import STUDY as MTP_POLICY_VARIANCE
    from tests.studies.canonical_mtp_pricing import STUDY as MTP_PRICING
    from tests.studies.canonical_mtp_pricing_censored import STUDY as MTP_PRICING_CENSORED
    from tests.studies.canonical_mtp_tuning import STUDY as MTP_TUNING
    from tests.studies.canonical_mtp_tuning_extensions import STUDY as MTP_TUNING_EXTENSIONS
    from tests.studies.canonical_multi_arm_ctmle_oat import (
        STUDY as CANONICAL_MULTI_ARM_CTMLE_OAT,
    )
    from tests.studies.canonical_multi_arm_ctmle_selector import (
        STUDY as CANONICAL_MULTI_ARM_CTMLE_SELECTOR,
    )
    from tests.studies.canonical_multi_arm_drtmle import STUDY as CANONICAL_MULTI_ARM_DRTMLE
    from tests.studies.canonical_multi_arm_mar_drtmle import (
        STUDY as CANONICAL_MULTI_ARM_MAR_DRTMLE,
    )
    from tests.studies.canonical_multi_arm_tmle import STUDY as CANONICAL_MULTI_ARM_TMLE
    from tests.studies.canonical_option_markov_order import STUDY as OPTION_MARKOV_ORDER
    from tests.studies.canonical_option_outcome_by_arm import STUDY as OPTION_OUTCOME_BY_ARM
    from tests.studies.canonical_option_patience import STUDY as OPTION_PATIENCE
    from tests.studies.canonical_option_ratio_trim import STUDY as OPTION_RATIO_TRIM
    from tests.studies.canonical_option_ratio_trim_hazard import (
        STUDY as OPTION_RATIO_TRIM_HAZARD,
    )
    from tests.studies.canonical_option_stopping_ltmle import STUDY as OPTION_STOPPING_LTMLE
    from tests.studies.canonical_option_stopping_point import STUDY as OPTION_STOPPING_POINT
    from tests.studies.canonical_option_treatment_adjustment import (
        STUDY as OPTION_TREATMENT_ADJUSTMENT,
    )
    from tests.studies.canonical_parametric_gformula import STUDY as PARAMETRIC_GFORMULA
    from tests.studies.canonical_point_msm import STUDY as CANONICAL_POINT_MSM
    from tests.studies.canonical_point_mtp_tuning import STUDY as POINT_MTP_TUNING
    from tests.studies.canonical_point_survival import STUDY as POINT_SURVIVAL
    from tests.studies.canonical_point_survival_crossfit import (
        STUDY as POINT_SURVIVAL_CROSSFIT,
    )
    from tests.studies.canonical_point_survival_curve import STUDY as POINT_SURVIVAL_CURVE
    from tests.studies.canonical_point_survival_curve_crossfit import (
        STUDY as POINT_SURVIVAL_CURVE_CROSSFIT,
    )
    from tests.studies.canonical_point_survival_hazard import STUDY as POINT_SURVIVAL_HAZARD
    from tests.studies.canonical_point_survival_policies import (
        STUDY as POINT_SURVIVAL_POLICIES,
    )
    from tests.studies.canonical_policy_point_mtp import STUDY as POLICY_POINT_MTP
    from tests.studies.canonical_sdr_repeated import STUDY as CANONICAL_SDR_REPEATED
    from tests.studies.canonical_sequential_baselines import STUDY as SEQUENTIAL_BASELINES
    from tests.studies.canonical_shift_policies import STUDY as CANONICAL_SHIFT_POLICIES
    from tests.studies.canonical_stochastic_categorical_ltmle import (
        STUDY as STOCHASTIC_CATEGORICAL_LTMLE,
    )
    from tests.studies.canonical_stochastic_regimes import STUDY as CANONICAL_STOCHASTIC_REGIMES
    from tests.studies.canonical_stratified_drtmle import STUDY as CANONICAL_STRATIFIED_DRTMLE
    from tests.studies.canonical_stratified_incremental_msm import (
        STUDY as CANONICAL_STRATIFIED_INCREMENTAL_MSM,
    )
    from tests.studies.canonical_stratified_msm_identity import (
        STUDY as CANONICAL_STRATIFIED_MSM_IDENTITY,
    )
    from tests.studies.canonical_stratified_tmle import STUDY as CANONICAL_STRATIFIED_TMLE
    from tests.studies.canonical_structural_nested_mean import STUDY as STRUCTURAL_NESTED_MEAN
    from tests.studies.canonical_survival_node_bounds import STUDY as SURVIVAL_NODE_BOUNDS
    from tests.studies.canonical_thin_node_supplement import STUDY as THIN_NODE_SUPPLEMENT
    from tests.studies.canonical_tmle import STUDY as CANONICAL_TMLE
    from tests.studies.canonical_vector_mtp import STUDY as VECTOR_MTP
    from tests.studies.canonical_weighted_ltmle import STUDY as CANONICAL_WEIGHTED_LTMLE
    from tests.studies.canonical_weighted_ltmle_crossfit import (
        STUDY as CANONICAL_WEIGHTED_LTMLE_CROSSFIT,
    )
    from tests.studies.canonical_weighted_tmle import STUDY as CANONICAL_WEIGHTED_TMLE
    from tests.studies.case_control_known_prevalence import STUDY as CASE_CONTROL_KNOWN_PREVALENCE
    from tests.studies.case_control_known_prevalence_small import (
        STUDY as CASE_CONTROL_KNOWN_PREVALENCE_SMALL,
    )
    from tests.studies.clustered_arm_reference import STUDY as CLUSTERED_ARM_REFERENCE
    from tests.studies.clustered_crossfit_ltmle import STUDY as CLUSTERED_CROSSFIT_LTMLE
    from tests.studies.clustered_few_cluster_tmle import STUDY as CLUSTERED_FEW_CLUSTER_TMLE
    from tests.studies.clustered_in_sample_tmle import STUDY as CLUSTERED_IN_SAMPLE_TMLE
    from tests.studies.clustered_site_composition import STUDY as CLUSTERED_SITE_COMPOSITION
    from tests.studies.clustered_unequal_cvtmle import STUDY as CLUSTERED_UNEQUAL_CVTMLE
    from tests.studies.conditional_projection import STUDY as CONDITIONAL_PROJECTION
    from tests.studies.continuous_survival import STUDY as CONTINUOUS_SURVIVAL
    from tests.studies.continuous_survival_bootstrap import STUDY as CONTINUOUS_SURVIVAL_BOOTSTRAP
    from tests.studies.continuous_survival_bootstrap_cross_fitted import (
        STUDY as CONTINUOUS_SURVIVAL_BOOTSTRAP_CROSS_FITTED,
    )
    from tests.studies.continuous_survival_causes import STUDY as CONTINUOUS_SURVIVAL_CAUSES
    from tests.studies.continuous_survival_early_interval import (
        STUDY as CONTINUOUS_SURVIVAL_EARLY_INTERVAL,
    )
    from tests.studies.continuous_survival_functionals import (
        STUDY as CONTINUOUS_SURVIVAL_FUNCTIONALS,
    )
    from tests.studies.continuous_survival_variance import STUDY as CONTINUOUS_SURVIVAL_VARIANCE
    from tests.studies.continuous_time_longitudinal import STUDY as CONTINUOUS_TIME_LONGITUDINAL
    from tests.studies.correlated_contrast_interval import STUDY as CORRELATED
    from tests.studies.cumulative_bound_rate import STUDY as CUMULATIVE_BOUND_RATE
    from tests.studies.deep_ltmle_stack import STUDY as DEEP_LTMLE_STACK
    from tests.studies.default_bands import STUDY as DEFAULT_SIMULTANEOUS_BANDS
    from tests.studies.dose_response import STUDY as DOSE_RESPONSE
    from tests.studies.dose_response_near_floor import STUDY as DOSE_RESPONSE_NEAR_FLOOR
    from tests.studies.dose_response_npcausal import STUDY as DOSE_RESPONSE_NPCAUSAL
    from tests.studies.drtmle_foldwise import STUDY as DRTMLE_FOLDWISE
    from tests.studies.drtmle_foldwise_n1500 import STUDY as DRTMLE_FOLDWISE_N1500
    from tests.studies.drtmle_one_wrong import STUDY as DRTMLE_ONE_WRONG
    from tests.studies.eliminated_competing_events import STUDY as ELIMINATED_COMPETING_EVENTS
    from tests.studies.ep_assessment import STUDY as EP_ASSESSMENT
    from tests.studies.ep_cate import STUDY as EP_CATE
    from tests.studies.ep_crr import STUDY as EP_CRR
    from tests.studies.ep_outcome_types import STUDY as EP_OUTCOME_TYPES
    from tests.studies.evalue_limit_coverage import STUDY as EVALUE_LIMIT_COVERAGE
    from tests.studies.few_cluster_adaptive_learners import STUDY as FEW_CLUSTER_ADAPTIVE_LEARNERS
    from tests.studies.few_cluster_arm_means import STUDY as FEW_CLUSTER_ARM_MEANS
    from tests.studies.few_cluster_arm_means_ltmle import STUDY as FEW_CLUSTER_ARM_MEANS_LTMLE
    from tests.studies.few_cluster_crossfit_ltmle import STUDY as FEW_CLUSTER_CROSSFIT_LTMLE
    from tests.studies.few_cluster_floor_ltmle import STUDY as FEW_CLUSTER_FLOOR_LTMLE
    from tests.studies.few_cluster_floor_stacked import STUDY as FEW_CLUSTER_FLOOR_STACKED
    from tests.studies.few_cluster_floor_tmle import STUDY as FEW_CLUSTER_FLOOR_TMLE
    from tests.studies.few_cluster_fold_variance import STUDY as FEW_CLUSTER_FOLD_VARIANCE
    from tests.studies.few_cluster_longitudinal_designs import (
        STUDY as FEW_CLUSTER_LONGITUDINAL_DESIGNS,
    )
    from tests.studies.few_cluster_longitudinal_msm import STUDY as FEW_CLUSTER_LONGITUDINAL_MSM
    from tests.studies.few_cluster_point_estimands import STUDY as FEW_CLUSTER_POINT_ESTIMANDS
    from tests.studies.five_fold_cvtmle import STUDY as FIVE_FOLD_CVTMLE
    from tests.studies.fold_evaluated_cvtmle import STUDY as FOLD_EVALUATED_CVTMLE
    from tests.studies.fold_evaluated_strata import STUDY as FOLD_EVALUATED_STRATA
    from tests.studies.fold_targeted_cvtmle import STUDY as FOLD_TARGETED_CVTMLE
    from tests.studies.inverse_weight_calibration import STUDY as INVERSE_WEIGHT_CALIBRATION
    from tests.studies.inverse_weight_calibration_families import (
        STUDY as INVERSE_WEIGHT_CALIBRATION_FAMILIES,
    )
    from tests.studies.inverse_weight_calibration_longitudinal import (
        STUDY as INVERSE_WEIGHT_CALIBRATION_LONGITUDINAL,
    )
    from tests.studies.known_score_att import STUDY as KNOWN_SCORE_ATT
    from tests.studies.learned_regimen_fold_covariance import (
        STUDY as LEARNED_REGIMEN_FOLD_COVARIANCE,
    )
    from tests.studies.learned_regimen_ltmle import STUDY as LEARNED_REGIMEN_LTMLE
    from tests.studies.learned_regimen_ltmle_three_node import (
        STUDY as LEARNED_REGIMEN_LTMLE_THREE_NODE,
    )
    from tests.studies.learned_regimen_ltmle_three_node_adaptive import (
        STUDY as LEARNED_REGIMEN_LTMLE_THREE_NODE_ADAPTIVE,
    )
    from tests.studies.learned_rule_arms import STUDY as LEARNED_RULE_ARMS
    from tests.studies.learned_rule_compositions import STUDY as LEARNED_RULE_COMPOSITIONS
    from tests.studies.learned_rule_contrast import STUDY as LEARNED_RULE_CONTRAST
    from tests.studies.learned_rule_contrast_comparators import (
        STUDY as LEARNED_RULE_CONTRAST_COMPARATORS,
    )
    from tests.studies.learned_rule_cvtmle import STUDY as LEARNED_RULE_CVTMLE
    from tests.studies.learned_rule_cvtmle_boundary import STUDY as LEARNED_RULE_CVTMLE_BOUNDARY
    from tests.studies.learned_rule_ep import STUDY as LEARNED_RULE_EP
    from tests.studies.learned_rule_ep_declared import STUDY as LEARNED_RULE_EP_DECLARED
    from tests.studies.learned_rule_fold_covariance import STUDY as LEARNED_RULE_FOLD_COVARIANCE
    from tests.studies.learned_rule_in_sample import STUDY as LEARNED_RULE_IN_SAMPLE
    from tests.studies.learned_rule_intermediate import STUDY as LEARNED_RULE_INTERMEDIATE
    from tests.studies.learned_rule_learners import STUDY as LEARNED_RULE_LEARNERS
    from tests.studies.learned_rule_optimal_compositions import (
        STUDY as LEARNED_RULE_OPTIMAL_COMPOSITIONS,
    )
    from tests.studies.learned_rule_optimal_regret import STUDY as LEARNED_RULE_OPTIMAL_REGRET
    from tests.studies.learned_rule_optimal_value import STUDY as LEARNED_RULE_OPTIMAL_VALUE
    from tests.studies.learned_rule_ovb_limits import STUDY as LEARNED_RULE_OVB_LIMITS
    from tests.studies.learned_rule_split_mean import STUDY as LEARNED_RULE_SPLIT_MEAN
    from tests.studies.learned_rule_stacked import STUDY as LEARNED_RULE_STACKED
    from tests.studies.learned_rule_strata import STUDY as LEARNED_RULE_STRATA
    from tests.studies.learner_assessment_dose import STUDY as LEARNER_ASSESSMENT_DOSE
    from tests.studies.learner_assessment_families import STUDY as LEARNER_ASSESSMENT_FAMILIES
    from tests.studies.learner_assessment_longitudinal import (
        STUDY as LEARNER_ASSESSMENT_LONGITUDINAL,
    )
    from tests.studies.learner_assessment_point import STUDY as LEARNER_ASSESSMENT_POINT
    from tests.studies.learner_assessment_reassignment_record import (
        STUDY as LEARNER_ASSESSMENT_REASSIGNMENT,
    )
    from tests.studies.longitudinal_calibration import STUDY as LONGITUDINAL_CALIBRATION
    from tests.studies.longitudinal_repeated_crossfit import STUDY as LONGITUDINAL_REPEATED_CROSSFIT
    from tests.studies.marginal_bound_coverage import STUDY as MARGINAL_BOUND_LIMIT_COVERAGE
    from tests.studies.mediation_incremental import STUDY as MEDIATION_INCREMENTAL
    from tests.studies.mediation_incremental_slow_g import STUDY as MEDIATION_INCREMENTAL_SLOW_G
    from tests.studies.mediation_static import STUDY as MEDIATION_STATIC
    from tests.studies.missingness_tilt_inference import STUDY as MISSINGNESS_TILT_INFERENCE
    from tests.studies.multi_arm_drtmle_foldwise import STUDY as MULTI_ARM_DRTMLE_FOLDWISE
    from tests.studies.omitted_variable_bound import STUDY as OMITTED_VARIABLE_BOUND_SE
    from tests.studies.omitted_variable_bound_plugin import (
        STUDY as OMITTED_VARIABLE_BOUND_PLUGIN_SE,
    )
    from tests.studies.outcome_floor_targeting import STUDY as OUTCOME_FLOOR_TARGETING
    from tests.studies.ovb_limit_coverage import STUDY as OVB_LIMIT_COVERAGE
    from tests.studies.ovb_limit_default_level import STUDY as OVB_LIMIT_DEFAULT_LEVEL
    from tests.studies.ovb_limit_plain import STUDY as OVB_LIMIT_PLAIN
    from tests.studies.point_shift_learned_density import STUDY as POINT_SHIFT_LEARNED_DENSITY
    from tests.studies.projection_compositions import STUDY as PROJECTION_COMPOSITIONS
    from tests.studies.projection_evidence import STUDY as PROJECTION_EVIDENCE
    from tests.studies.projection_methods import STUDY as PROJECTION_METHODS
    from tests.studies.projection_thin_cells import STUDY as PROJECTION_THIN_CELLS
    from tests.studies.refuter_calibration_band import STUDY as REFUTER_CALIBRATION_BAND
    from tests.studies.refuter_calibration_continuous_survival import (
        STUDY as REFUTER_CALIBRATION_CONTINUOUS_SURVIVAL,
    )
    from tests.studies.refuter_calibration_longitudinal import (
        STUDY as REFUTER_CALIBRATION_LONGITUDINAL,
    )
    from tests.studies.refuter_calibration_point import STUDY as REFUTER_CALIBRATION_POINT
    from tests.studies.refuter_sampled import STUDY as REFUTER_SAMPLED
    from tests.studies.repeated_crossfit import STUDY as REPEATED_CROSSFIT_TMLE
    from tests.studies.replicate_thin_projections import STUDY as REPLICATE_THIN_PROJECTIONS
    from tests.studies.replicate_weight_ltmle import STUDY as REPLICATE_WEIGHT_LTMLE
    from tests.studies.replicate_weight_tmle import STUDY as REPLICATE_WEIGHT_TMLE
    from tests.studies.riesz_direct import STUDY as RIESZ_DIRECT
    from tests.studies.riesz_point import STUDY as RIESZ_POINT
    from tests.studies.riesz_regimen import STUDY as RIESZ_REGIMEN
    from tests.studies.riesz_weak_overlap import STUDY as RIESZ_WEAK_OVERLAP
    from tests.studies.score_assessment import STUDY as SCORE_ASSESSMENT
    from tests.studies.score_assessment_compositions import (
        STUDY as SCORE_ASSESSMENT_COMPOSITIONS,
    )
    from tests.studies.separable_effects import STUDY as SEPARABLE_EFFECTS
    from tests.studies.small_sample_wald import STUDY as SMALL_SAMPLE_WALD
    from tests.studies.snmm_clustered_thin import STUDY as SNMM_CLUSTERED_THIN
    from tests.studies.snmm_few_rows import STUDY as SNMM_FEW_ROWS
    from tests.studies.snmm_near_floor import STUDY as SNMM_NEAR_FLOOR
    from tests.studies.stratified_drtmle_foldwise import STUDY as STRATIFIED_DRTMLE_FOLDWISE
    from tests.studies.structural_nested_mean_repeated import (
        STUDY as STRUCTURAL_NESTED_MEAN_REPEATED,
    )
    from tests.studies.survival_calibration_continuous import (
        STUDY as SURVIVAL_CALIBRATION_CONTINUOUS,
    )
    from tests.studies.survival_calibration_local import STUDY as SURVIVAL_CALIBRATION_LOCAL
    from tests.studies.survival_ctmle import STUDY as SURVIVAL_CTMLE
    from tests.studies.survival_dr_tmle import STUDY as SURVIVAL_DR_TMLE
    from tests.studies.targeting_curves import STUDY as TARGETING_CURVES
    from tests.studies.two_phase_tmle import STUDY as TWO_PHASE_TMLE
    from tests.studies.two_phase_tmle_small import STUDY as TWO_PHASE_TMLE_SMALL
    from tests.studies.variable_importance import STUDY as VARIABLE_IMPORTANCE
    from tests.studies.working_model_few_events import STUDY as WORKING_MODEL_FEW_EVENTS

    return (
        CANONICAL_TMLE,
        CANONICAL_WEIGHTED_TMLE,
        CANONICAL_LEARNED_WEIGHTED_TMLE,
        CANONICAL_MULTI_ARM_TMLE,
        CANONICAL_STRATIFIED_TMLE,
        CANONICAL_STRATIFIED_INCREMENTAL_MSM,
        CANONICAL_STRATIFIED_MSM_IDENTITY,
        CANONICAL_STRATIFIED_DRTMLE,
        CANONICAL_CVTMLE,
        FIVE_FOLD_CVTMLE,
        CANONICAL_CLUSTERED_TMLE,
        CLUSTERED_UNEQUAL_CVTMLE,
        CLUSTERED_FEW_CLUSTER_TMLE,
        CLUSTERED_IN_SAMPLE_TMLE,
        CLUSTERED_SITE_COMPOSITION,
        CLUSTERED_CROSSFIT_LTMLE,
        FEW_CLUSTER_CROSSFIT_LTMLE,
        FOLD_EVALUATED_CVTMLE,
        FOLD_EVALUATED_STRATA,
        FOLD_TARGETED_CVTMLE,
        REPEATED_CROSSFIT_TMLE,
        LONGITUDINAL_REPEATED_CROSSFIT,
        CANONICAL_CTMLE_SELECTOR,
        CANONICAL_MULTI_ARM_CTMLE_SELECTOR,
        CANONICAL_CTMLE_SEQUENCES,
        CANONICAL_CTMLE_DERIVATIVE,
        CANONICAL_CTMLE_OAT,
        CANONICAL_MULTI_ARM_CTMLE_OAT,
        CANONICAL_DRTMLE,
        CANONICAL_MULTI_ARM_DRTMLE,
        CANONICAL_MAR_TMLE,
        CANONICAL_MAR_NATURAL_COURSE,
        CANONICAL_MAR_NATURAL_COURSE_CVTMLE,
        CANONICAL_MAR_ARM_INDEXED_CVTMLE,
        CANONICAL_MAR_ATTRIBUTABLE,
        CANONICAL_CDE_TMLE,
        MEDIATION_STATIC,
        MEDIATION_INCREMENTAL,
        MEDIATION_INCREMENTAL_SLOW_G,
        CANONICAL_MAR_DRTMLE,
        CANONICAL_MULTI_ARM_MAR_DRTMLE,
        CANONICAL_COMPOSITE_DRTMLE,
        COMPOSITE_TMLE_TARGETS,
        CANONICAL_POINT_MSM,
        CANONICAL_DETERMINISTIC_REGIMES,
        LEARNED_RULE_CVTMLE,
        LEARNED_RULE_CVTMLE_BOUNDARY,
        LEARNED_RULE_FOLD_COVARIANCE,
        LEARNED_REGIMEN_FOLD_COVARIANCE,
        LEARNED_RULE_COMPOSITIONS,
        LEARNED_RULE_SPLIT_MEAN,
        LEARNED_RULE_LEARNERS,
        LEARNED_RULE_STRATA,
        LEARNED_RULE_STACKED,
        LEARNED_RULE_IN_SAMPLE,
        LEARNED_RULE_CONTRAST,
        LEARNED_RULE_ARMS,
        LEARNED_RULE_OPTIMAL_VALUE,
        LEARNED_RULE_INTERMEDIATE,
        LEARNED_RULE_OPTIMAL_COMPOSITIONS,
        LEARNED_RULE_OPTIMAL_REGRET,
        LEARNED_RULE_CONTRAST_COMPARATORS,
        LEARNED_REGIMEN_LTMLE,
        LEARNED_REGIMEN_LTMLE_THREE_NODE,
        LEARNED_REGIMEN_LTMLE_THREE_NODE_ADAPTIVE,
        CONDITIONAL_PROJECTION,
        PROJECTION_COMPOSITIONS,
        PROJECTION_EVIDENCE,
        PROJECTION_METHODS,
        PROJECTION_THIN_CELLS,
        OUTCOME_FLOOR_TARGETING,
        REPLICATE_THIN_PROJECTIONS,
        WORKING_MODEL_FEW_EVENTS,
        EP_CATE,
        EP_CRR,
        EP_OUTCOME_TYPES,
        EP_ASSESSMENT,
        LEARNER_ASSESSMENT_POINT,
        LEARNER_ASSESSMENT_DOSE,
        LEARNER_ASSESSMENT_FAMILIES,
        LEARNER_ASSESSMENT_LONGITUDINAL,
        LEARNER_ASSESSMENT_REASSIGNMENT,
        LEARNED_RULE_EP,
        LEARNED_RULE_EP_DECLARED,
        ELIMINATED_COMPETING_EVENTS,
        SEPARABLE_EFFECTS,
        SURVIVAL_CTMLE,
        SURVIVAL_DR_TMLE,
        HAZARD_MSM,
        HAZARD_MTP,
        HAZARD_MULTINODE,
        HAZARD_TIME_VARYING,
        HAZARD_TIME_VARYING_MULTINODE,
        CONTINUOUS_SURVIVAL,
        CONTINUOUS_SURVIVAL_FUNCTIONALS,
        CONTINUOUS_SURVIVAL_VARIANCE,
        CONTINUOUS_SURVIVAL_EARLY_INTERVAL,
        CONTINUOUS_SURVIVAL_CAUSES,
        CONTINUOUS_SURVIVAL_BOOTSTRAP,
        CONTINUOUS_SURVIVAL_BOOTSTRAP_CROSS_FITTED,
        CONTINUOUS_TIME_LONGITUDINAL,
        TARGETING_CURVES,
        SCORE_ASSESSMENT,
        SCORE_ASSESSMENT_COMPOSITIONS,
        OPTION_STOPPING_POINT,
        OPTION_TREATMENT_ADJUSTMENT,
        OPTION_OUTCOME_BY_ARM,
        OPTION_PATIENCE,
        ISOTONIC_BINDING,
        SMALL_SAMPLE_WALD,
        ASYMMETRIC_WALD,
        CORRELATED,
        DOSE_RESPONSE,
        MISSINGNESS_TILT_INFERENCE,
        DOSE_RESPONSE_NEAR_FLOOR,
        DOSE_RESPONSE_NPCAUSAL,
        CANONICAL_STOCHASTIC_REGIMES,
        CANONICAL_SHIFT_POLICIES,
        POLICY_POINT_MTP,
        POINT_SHIFT_LEARNED_DENSITY,
        MTP_DENSITY_TAILS,
        CANONICAL_INCREMENTAL_INTERVENTIONS,
        CANONICAL_LTMLE,
        CANONICAL_WEIGHTED_LTMLE,
        CANONICAL_CATEGORICAL_LTMLE,
        STOCHASTIC_CATEGORICAL_LTMLE,
        LONGITUDINAL_MTP,
        VECTOR_MTP,
        MTP_BOUNDARIES,
        MTP_PRICING,
        MTP_PRICING_CENSORED,
        MTP_TUNING,
        MTP_TUNING_EXTENSIONS,
        POINT_MTP_TUNING,
        MTP_POLICY_VARIANCE,
        LONGITUDINAL_SDR,
        LONGITUDINAL_IPSI,
        LONGITUDINAL_IPSI_DROPOUT,
        CATEGORICAL_INCREMENTAL,
        CANONICAL_LONGITUDINAL_MSM,
        CROSSFIT_LONGITUDINAL_MSM,
        CANONICAL_LTMLE_CROSSFIT,
        CANONICAL_WEIGHTED_LTMLE_CROSSFIT,
        CANONICAL_CATEGORICAL_LTMLE_CROSSFIT,
        CANONICAL_LTMLE_SURVIVAL,
        CANONICAL_LTMLE_SURVIVAL_CROSSFIT,
        DEEP_LTMLE_STACK,
        CANONICAL_LTMLE_COMPETING,
        CANONICAL_LTMLE_COMPETING_CROSSFIT,
        CANONICAL_LTMLE_REPEATED,
        CANONICAL_IPSI_REPEATED,
        CANONICAL_SDR_REPEATED,
        LONG_HORIZON_LTMLE,
        LONG_HORIZON_CATEGORICAL_LTMLE,
        LONG_HORIZON_SDR,
        OPTION_STOPPING_LTMLE,
        OPTION_RATIO_TRIM,
        OPTION_MARKOV_ORDER,
        BOUNDARY_NODE_LTMLE,
        THIN_NODE_SUPPLEMENT,
        FEW_CLUSTER_FOLD_VARIANCE,
        FEW_CLUSTER_FLOOR_TMLE,
        FEW_CLUSTER_FLOOR_LTMLE,
        FEW_CLUSTER_FLOOR_STACKED,
        FEW_CLUSTER_ARM_MEANS,
        FEW_CLUSTER_ARM_MEANS_LTMLE,
        FEW_CLUSTER_POINT_ESTIMANDS,
        FEW_CLUSTER_LONGITUDINAL_DESIGNS,
        FEW_CLUSTER_LONGITUDINAL_MSM,
        FEW_CLUSTER_ADAPTIVE_LEARNERS,
        POINT_SURVIVAL,
        POINT_SURVIVAL_CROSSFIT,
        POINT_SURVIVAL_HAZARD,
        POINT_SURVIVAL_CURVE,
        POINT_SURVIVAL_CURVE_CROSSFIT,
        POINT_SURVIVAL_POLICIES,
        SURVIVAL_NODE_BOUNDS,
        ADAPTIVE_IPTW,
        ADAPTIVE_IPTW_PAIRING,
        ADAPTIVE_IPTW_REGIME_MISSING_CROSSFIT,
        ADAPTIVE_IPTW_REPEATS,
        ADAPTIVE_TMLE_TRIAL,
        ADAPTIVE_TMLE_SELECTIVE,
        RIESZ_POINT,
        RIESZ_DIRECT,
        RIESZ_REGIMEN,
        RIESZ_WEAK_OVERLAP,
        KNOWN_MECHANISM,
        KNOWN_MECHANISM_DRTMLE,
        KNOWN_SCORE_ATT,
        IN_SAMPLE_DESIGN_WIDTH,
        IN_SAMPLE_DESIGN_WIDTH_CLUSTERS,
        IN_SAMPLE_DESIGN_WIDTH_EVENTS,
        IN_SAMPLE_DESIGN_WIDTH_LONGITUDINAL,
        DRTMLE_ONE_WRONG,
        DRTMLE_FOLDWISE,
        DRTMLE_FOLDWISE_N1500,
        MULTI_ARM_DRTMLE_FOLDWISE,
        STRATIFIED_DRTMLE_FOLDWISE,
        KNOWN_NODE_MECHANISMS,
        KNOWN_SAMPLE_WEIGHTS,
        SEQUENTIAL_BASELINES,
        STRUCTURAL_NESTED_MEAN,
        SNMM_NEAR_FLOOR,
        SNMM_CLUSTERED_THIN,
        SNMM_FEW_ROWS,
        CLUSTERED_ARM_REFERENCE,
        BLIP_PROJECTION,
        BLIP_PROJECTION_LADDER,
        PARAMETRIC_GFORMULA,
        CUMULATIVE_BOUND_OMISSION,
        MSM_CUMULATIVE_BOUND,
        CUMULATIVE_BOUND_RATE,
        CTMLE_OAT_PER_ARM,
        CTMLE_OAT_PER_ARM_PARAMETRIC,
        CTMLE_OAT_PER_ARM_PARAMETRIC_CROSSFIT,
        CTMLE_OAT_PER_ARM_PARAMETRIC_EXTENSIONS,
        CTMLE_OAT_PER_ARM_STRATA_MISSING,
        OMITTED_VARIABLE_BOUND_SE,
        OMITTED_VARIABLE_BOUND_PLUGIN_SE,
        OVB_LIMIT_COVERAGE,
        OVB_LIMIT_DEFAULT_LEVEL,
        OVB_LIMIT_PLAIN,
        EVALUE_LIMIT_COVERAGE,
        MARGINAL_BOUND_LIMIT_COVERAGE,
        LEARNED_RULE_OVB_LIMITS,
        CALIBRATION_SLOPE_WARNING,
        INVERSE_WEIGHT_CALIBRATION,
        INVERSE_WEIGHT_CALIBRATION_LONGITUDINAL,
        INVERSE_WEIGHT_CALIBRATION_FAMILIES,
        REFUTER_CALIBRATION_LONGITUDINAL,
        REFUTER_CALIBRATION_POINT,
        REFUTER_CALIBRATION_BAND,
        REFUTER_CALIBRATION_CONTINUOUS_SURVIVAL,
        REFUTER_SAMPLED,
        SURVIVAL_CALIBRATION_CONTINUOUS,
        SURVIVAL_CALIBRATION_LOCAL,
        LONGITUDINAL_CALIBRATION,
        CALIBRATION_COLUMNS,
        DEFAULT_SIMULTANEOUS_BANDS,
        BAND_T_REFERENCE,
        BAND_T_REFERENCE_HELD_OUT,
        BAND_T_REFERENCE_STOCHASTIC,
        FULL_REFIT_BOOTSTRAP,
        VARIABLE_IMPORTANCE,
        OPTION_RATIO_TRIM_HAZARD,
        REPLICATE_WEIGHT_TMLE,
        REPLICATE_WEIGHT_LTMLE,
        TWO_PHASE_TMLE,
        TWO_PHASE_TMLE_SMALL,
        CASE_CONTROL_KNOWN_PREVALENCE,
        CASE_CONTROL_KNOWN_PREVALENCE_SMALL,
        STRUCTURAL_NESTED_MEAN_REPEATED,
    )
