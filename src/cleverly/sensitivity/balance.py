"""Covariate balance: how alike treated and untreated units look before and after weighting.

The standardized mean difference (SMD) of a covariate is the difference between its mean in
one treatment group and in the other, divided by a standard deviation. Inverse-propensity
weighting aims to make the groups alike on every covariate, so an SMD that stays large after
weighting says the treatment model missed something about that covariate. On a point TMLE
fit with an out-of-fold or declared treatment mechanism, each weighted difference is also
tested against the null that the score is the treatment's probability given the covariates,
with a null band and a p-value (roadmap X132, :mod:`cleverly.sensitivity._balance_bands`).
"""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Any, Literal, overload

import numpy as np

from .._refusal import RefusalReason
from .._trial_family import refuse_augmented_trial
from .._typing import FloatArray
from ..exceptions import CapabilityError, DataError
from ..utils.random import resolve_assessment_seed
from ._balance_bands import (
    DESIGN_BAND_FORMS,
    BalanceLayout,
    BandDesign,
    Bands,
    Contrast,
    check_clipped,
    check_draws,
    compute_bands,
    layout,
    level_text,
    resolution,
    smd,
)

if TYPE_CHECKING:  # pragma: no cover - typing only
    from .._summary import Detail, Summary
    from ..estimators.base import TMLEResult
    from ..longitudinal.estimator import LongitudinalResult
    from ..survival.result import ContinuousSurvivalResult
    from .balance_time import BalanceOverTime

__all__ = ["BalanceRow", "CovariateBalance", "covariate_balance"]

#: The conventional size below which a difference counts as small.
DEFAULT_THRESHOLD = 0.1

#: The estimands whose weights the balance can rebuild, keyed to the fluctuation group that
#: targets them: the arm means (the ATE and every estimand built from arm means) and the
#: two conditional effects.
BalanceEstimand = Literal["ate", "att", "atc"]
_GROUPS: dict[str, str] = {"ate": "mean", "att": "att", "atc": "atc"}


@dataclass(frozen=True)
class BalanceRow:
    """One covariate in one contrast.

    Parameters
    ----------
    contrast : str
        The two groups compared, in words.
    covariate : str
        The covariate; one level of a categorical covariate has its own row, named
        ``"column = level"``.
    mean_group : float
        The covariate's mean in the first group, with the data's weights only.
    mean_rest : float
        Its mean in the other group, with the data's weights only.
    mean_group_weighted : float
        The first group's mean under the fit's weights.
    mean_rest_weighted : float
        The other group's mean under those weights.
    spread : float
        The standard deviation both differences are divided by, computed before weighting
        by the propensity (see :attr:`CovariateBalance.estimand`). ``nan`` for a covariate
        with no spread.
    smd_unweighted : float
        The standardized mean difference before weighting.
    smd_weighted : float
        The standardized mean difference after weighting.
    smd_weighted_se : float, default=nan
        The scale of the null band: the standard error of the weighted difference when the
        score is the treatment's probability, with the within-cluster cross-products on a
        clustered fit. ``nan`` where no band is computed.
    smd_null_low : float, default=nan
        The lower end of the null band: a weighted difference below it is a finding.
    smd_null_high : float, default=nan
        The upper end of the null band: a weighted difference above it is a finding.
    smd_weighted_p : float, default=nan
        The p-value of the weighted difference against that null.
    """

    contrast: str
    covariate: str
    mean_group: float
    mean_rest: float
    mean_group_weighted: float
    mean_rest_weighted: float
    spread: float
    smd_unweighted: float
    smd_weighted: float
    smd_weighted_se: float = float("nan")
    smd_null_low: float = float("nan")
    smd_null_high: float = float("nan")
    smd_weighted_p: float = float("nan")


@dataclass(frozen=True)
class CovariateBalance:
    """The standardized mean differences of a fit's covariates, before and after weighting.

    Parameters
    ----------
    rows : tuple of BalanceRow
        One row per contrast and covariate.
    treatment : str
        The treatment's name.
    contrasts : tuple of str
        The contrasts, in order. For the ATE: the treated group against the untreated group
        for a two-arm treatment, each arm against the rest otherwise. For the ATT or ATC:
        each non-reference arm against the reference arm.
    n : int
        The units with a recorded treatment.
    n_repeats : int
        The cross-fitting repeats the fit holds; the first one's propensities are used.
    limits : tuple of float or None
        The limits the fit put on the propensities for this estimand, which the weights
        respect.
    weighted_data : bool
        Whether the data carried observation weights, which both columns use.
    estimand : {"ate", "att", "atc"}
        Whose weights and spread the differences use. ``"ate"``: each unit weighted by the
        inverse of the probability of its own arm, divided by the pooled standard deviation
        of every arm. ``"att"``: the arm the effect is among keeps its units' weights and
        the reference arm is weighted by the odds of that arm, divided by that arm's
        standard deviation. ``"atc"``: the mirror image, among the reference arm.
    cross_fitted : bool
        Whether the propensities are out-of-fold predictions; in-sample otherwise.
    declared : bool
        Whether the fit's weights read declared treatment probabilities
        (``treatment_probabilities=``) and no treatment model was fitted. A fit with
        ``mechanism_law="sample"`` fits a treatment model, so it is not declared here.
    representer : bool
        Whether the weights are a direct ``riesz_tmle`` fit's learned representer: each unit
        counts as the representer of its own arm's mean, the balancing form of Chernozhukov,
        Newey and Singh (2022, (3.9)), and no treatment model was fitted.
    n_arms : int
        The treatment's arms.
    threshold : float
        The size an absolute difference is held against.
    band_level : str or None, default=None
        The level of each null band, ``1 - 0.05 / family_size`` (such as ``"99.2%"``), or
        ``None`` when no band is computed.
    family_size : int, default=0
        The rows in the Bonferroni family: those with a finite weighted difference, spread
        and null scale, declared functions included.
    band_note : str or None, default=None
        Why the bands are empty or what they account for: the reason a fit carries no band,
        the rows left out of the family, the clip, and the large-call reference.
    functions : tuple of str, default=()
        The names of the declared balance functions, whose rows follow the covariates'.
    draws : int or None, default=None
        The treatment redraws of the reference, or ``None`` when no redraws ran.
    resolution : float or None, default=None
        The p-value's resolution ``1 / (draws + 1)`` under redraws.
    seed : int or None, default=None
        The seed of the redraws; passing it back as ``random_state=`` replays the bands.
    df : int or None, default=None
        The replicate design's degrees of freedom under ``"replicate_t"``, else ``None``.
    reference : {"randomization", "normal_clustered", "normal_large", "replicate_t", \
"normal_case_control", "normal_two_phase"} or None, default=None
        The null law of the bands: treatment redraws from the score, the normal reference
        with the within-cluster cross-products on a clustered fit, or the normal reference
        of a call above the work cap for redraws. On a fit with a survey design, the band
        uses the design's variance: the replicate variance against ``t`` on the design's
        degrees of freedom, the case-control stratified sandwich, or the two-phase
        sampling variance. Those three are descriptive, so their rows are never findings.
        ``None`` when no band is computed.

    Attributes
    ----------
    findings : tuple of BalanceRow
    passed : bool or None
    """

    rows: tuple[BalanceRow, ...]
    treatment: str
    contrasts: tuple[str, ...]
    n: int
    n_repeats: int
    limits: tuple[float, float] | None
    weighted_data: bool
    estimand: BalanceEstimand = "ate"
    cross_fitted: bool = False
    declared: bool = False
    representer: bool = False
    n_arms: int = 2
    threshold: float = DEFAULT_THRESHOLD
    band_level: str | None = None
    family_size: int = 0
    band_note: str | None = None
    functions: tuple[str, ...] = ()
    draws: int | None = None
    resolution: float | None = None
    seed: int | None = None
    df: int | None = None
    reference: (
        Literal[
            "randomization",
            "normal_clustered",
            "normal_large",
            "replicate_t",
            "normal_case_control",
            "normal_two_phase",
        ]
        | None
    ) = None

    @property
    def findings(self) -> tuple[BalanceRow, ...]:
        """The rows whose weighted difference lies outside its null band (``p < 0.05 / m``)."""
        return tuple(row for row in self.rows if _is_finding(self, row))

    @property
    def passed(self) -> bool | None:
        """``False`` when a row is a finding, ``None`` otherwise: no table shows balance."""
        return False if self.findings else None

    def to_frame(self, backend: str | None = None) -> Any:
        """Return one row per contrast and covariate.

        Parameters
        ----------
        backend : {"pandas", "polars", "pyarrow"} or None, default=None
            Dataframe backend to return. ``None`` uses pandas when installed, then the first
            available backend.

        Returns
        -------
        dataframe
            The columns ``contrast``, ``covariate``, the four group means, ``spread``,
            ``smd_unweighted``, ``smd_weighted``, ``smd_weighted_se``, ``smd_null_low``,
            ``smd_null_high`` and ``smd_weighted_p``; the last four are missing where no band
            is computed.
        """
        from ..utils.frames import frame_from_dict

        names = (
            "contrast",
            "covariate",
            "mean_group",
            "mean_rest",
            "mean_group_weighted",
            "mean_rest_weighted",
            "spread",
            "smd_unweighted",
            "smd_weighted",
            "smd_weighted_se",
            "smd_null_low",
            "smd_null_high",
            "smd_weighted_p",
        )
        return frame_from_dict(
            {name: [getattr(row, name) for row in self.rows] for name in names}, backend=backend
        )

    def rows_of(self, contrast: str) -> tuple[BalanceRow, ...]:
        """The rows of one contrast.

        Parameters
        ----------
        contrast : str
            One of :attr:`contrasts`.

        Returns
        -------
        tuple of BalanceRow
            Its covariates, in the covariates' order.
        """
        return tuple(row for row in self.rows if row.contrast == contrast)

    def summary(self, detail: Detail = "short") -> Summary:
        """Return the printed summary of the balance.

        Parameters
        ----------
        detail : {"short", "full"}, default="short"
            ``"short"`` prints each covariate's difference before and after weighting.
            ``"full"`` adds the four group means and the spread each difference divides by.

        Returns
        -------
        Summary
            A ``str`` whose value is the printed text. Its ``facts``, ``tables``, ``notes``
            and ``reading`` hold the parts as data.
        """
        from .._summary import check_detail
        from .._summary._balance import balance_summary

        return balance_summary(self, check_detail(detail))

    def plot(self, **kwargs: Any) -> Any:
        """Plot each covariate's absolute difference before and after weighting.

        Parameters
        ----------
        **kwargs
            Passed to :func:`cleverly.plotting.balance`: ``max_covariates=``,
            ``treatment_label=``, ``labels=`` and ``title=``.

        Returns
        -------
        Figure
            One panel per contrast.

        Examples
        --------
        >>> import matplotlib
        >>> matplotlib.use("Agg")
        >>> import matplotlib.pyplot as plt
        >>> from sklearn.linear_model import LinearRegression, LogisticRegression
        >>> from cleverly import ATE, CausalStudy, PointTreatment
        >>> from cleverly.datasets import make_linear_ate
        >>> from cleverly.sensitivity import covariate_balance
        >>> frame, _ = make_linear_ate(n=200, seed=0)
        >>> study = CausalStudy(
        ...     frame,
        ...     design=PointTreatment(
        ...         outcome="Y", treatment="A", adjustment=("W1", "W2", "W3", "W4")
        ...     ),
        ... )
        >>> result = study.identify(ATE()).estimate(
        ...     outcome_learner=LinearRegression(),
        ...     treatment_learner=LogisticRegression(max_iter=1000),
        ...     cross_fit=False,
        ...     random_state=0,
        ... )
        >>> fig = covariate_balance(result).plot()
        >>> fig.axes[1].get_xlabel()
        'Absolute standardized mean difference'
        >>> plt.close(fig)
        """
        from ..plotting import balance

        return balance(self, **kwargs)

    def _repr_html_(self) -> str:
        return self.summary().as_html()

    def __repr__(self) -> str:
        from .._summary import short_repr

        return short_repr(
            "CovariateBalance",
            (
                ("treatment", self.treatment),
                ("estimand", self.estimand),
                ("covariates", len({row.covariate for row in self.rows})),
                ("contrasts", len(self.contrasts)),
                (
                    "findings",
                    "descriptive"
                    if DESIGN_BAND_FORMS.get(str(self.reference)) == "descriptive"
                    else len(self.findings)
                    if self.reference
                    else "no band",
                ),
            ),
        )


def _is_finding(balance: CovariateBalance, row: BalanceRow) -> bool:
    """Whether a row lies strictly outside its null band; the bands agree with ``p < 0.05/m``."""
    if balance.reference is None or DESIGN_BAND_FORMS.get(balance.reference) == "descriptive":
        return False
    low, high, value = row.smd_null_low, row.smd_null_high, row.smd_weighted
    if not (math.isfinite(value) and not math.isnan(low) and not math.isnan(high)):
        return False
    return value < low or value > high


def _weighted_moments(values: FloatArray, weights: FloatArray) -> tuple[float, float]:
    """The weighted mean and the reliability-weighted sample variance of one column.

    With unit weights these are the ordinary mean and the sample variance. The variance
    divides by ``sum(w) - sum(w^2) / sum(w)``, which is what makes it unbiased for weights
    that mean how much a row counts rather than how often it occurred.
    """
    total = float(weights.sum())
    mean = float(np.sum(weights * values) / total)
    spread = total - float(np.sum(weights**2)) / total
    if spread <= 0.0:
        return mean, float("nan")
    return mean, float(np.sum(weights * (values - mean) ** 2) / spread)


#: Values per gathered block in :func:`_group_moments`: 2 MB, so the reductions stay in cache.
_GROUP_ELEMENTS = 2**18


def _block_moments(values: FloatArray, weights: FloatArray) -> tuple[FloatArray, FloatArray]:
    """:func:`_weighted_moments` of every column of an F-ordered block, bit for bit.

    Each column of an F-ordered array is contiguous, so numpy's ``axis=0`` sum adds it in the
    same pairwise order as the one-column sum, and every product is the same elementwise
    product. The arrays summed are allocated F-ordered so that holds.
    """
    if not values.flags.f_contiguous:
        raise ValueError("the block moments need an F-ordered block")
    total = float(weights.sum())
    product = np.empty(values.shape, order="F")
    np.multiply(weights[:, None], values, out=product)
    mean = np.sum(product, axis=0) / total
    spread = total - float(np.sum(weights**2)) / total
    if spread <= 0.0:
        return mean, np.full(values.shape[1], np.nan)
    np.subtract(values, mean, out=product)
    np.square(product, out=product)
    np.multiply(weights[:, None], product, out=product)
    return mean, np.sum(product, axis=0) / spread


def _group_moments(
    matrix: FloatArray, rows: np.ndarray, weights: FloatArray, *, means_only: bool = False
) -> tuple[FloatArray, FloatArray]:
    """Every column's :func:`_weighted_moments` on ``rows``, weighted by ``weights[rows]``.

    With ``means_only`` the variances are not formed (they come back NaN); the means are the
    same, and a zero weight total warns on the means and then raises, as
    :func:`_weighted_moments` does.
    """
    count = matrix.shape[1]
    means, variances = np.empty(count), np.full(count, np.nan)
    picked = np.asarray(weights[rows], dtype=float)
    total = float(picked.sum())
    width = max(1, _GROUP_ELEMENTS // max(rows.size, 1))
    block = np.empty((rows.size, min(width, count)), order="F")
    product = np.empty((rows.size, min(width, count)), order="F") if means_only else None
    for start in range(0, count, width):
        stop = min(count, start + width)
        part = block[:, : stop - start]
        np.take(matrix[:, start:stop], rows, axis=0, out=part)
        if product is None:
            means[start:stop], variances[start:stop] = _block_moments(part, picked)
        else:
            # The mean step of _block_moments alone.
            weighted = product[:, : stop - start]
            np.multiply(picked[:, None], part, out=weighted)
            means[start:stop] = np.sum(weighted, axis=0) / total
    if product is not None and count:
        # The per-column call's spread division, after the means as there: a zero total warns
        # on the mean (once per block, not per column) and then raises here.
        _ = total - float(np.sum(picked**2)) / total
    return means, variances


def _covariate_columns(data: Any) -> tuple[list[str], FloatArray]:
    names, columns = _covariate_column_list(data)
    return names, np.column_stack(columns) if columns else np.empty((data.n, 0))


def _covariate_column_list(data: Any) -> tuple[list[str], list[FloatArray]]:
    """The covariates by column, with every level of a categorical covariate in its own.

    The data holds a categorical covariate as indicators with one level left out as the
    reference; the left-out level's indicator is one minus the others, restored here so the
    reference level gets a row too. A two-level covariate keeps its one indicator: the
    restored level would be its mirror image. Levels are named ``"column = level"``.
    """
    names = list(data.covariate_names)
    columns = [np.asarray(data.covariates[:, index], dtype=float) for index in range(len(names))]
    position = {name: index for index, name in enumerate(names)}
    for encoding in data.encodings:
        kept = [position[name] for name in encoding.generated if name in position]
        if len(encoding.generated) == 1 and encoding.generated[0] == encoding.column:
            continue  # a boolean column: one indicator under its own name
        levels = [level for level in encoding.levels if level != encoding.dropped_level]
        for name, level in zip(encoding.generated, levels, strict=True):
            if name in position:
                names[position[name]] = f"{encoding.column} = {level}"
        if len(kept) != len(encoding.generated) or len(kept) == 1:
            continue  # a screened-out indicator, or a mirror image of the one kept
        names.append(f"{encoding.column} = {encoding.dropped_level}")
        columns.append(1.0 - np.sum([columns[index] for index in kept], axis=0))
    return names, columns


def _representer_balance(
    result: TMLEResult,
    threshold: float,
    declared: tuple[list[str], FloatArray] | None = None,
) -> CovariateBalance:
    """The balance of a direct ``riesz_tmle`` fit under its learned representer (plan 6.2).

    The representer of arm ``a``'s mean satisfies ``E[alpha_a(X) b(W)] = E[b(W)]`` for every
    ``b``: weighted by it, arm ``a``'s units have the population's covariate means
    (Chernozhukov, Newey and Singh 2022, (3.9)). Each unit counts as the representer of its
    own arm, read from the first draw's stored stage records, which is the inverse
    probability weight of the shipped balance where the representer is analytic. The
    engine refuses the ATT and the ATC (R-G1), so only the ATE balance reaches here. The
    bands are not built: the fit has no treatment mechanism to draw treatments from, and the
    table carries the redirect of
    :func:`~cleverly.validation._weight_refusals.weight_tools_refusal`.
    """
    from ..validation._weight_refusals import weight_tools_refusal

    data = result.data
    stages = result.stacks[0]  # type: ignore[attr-defined]
    treatment = np.asarray(data.treatment, dtype=float)
    recorded = np.isfinite(treatment)
    held = treatment[recorded]
    representer = {float(stage.level): np.asarray(stage.alpha, dtype=float) for stage in stages}
    arms = tuple(sorted(representer))
    own = np.zeros(held.shape[0])
    for arm in arms:
        mask = held == arm
        own[mask] = representer[arm][recorded][mask]
    base = np.asarray(data.weights, dtype=float)[recorded]
    weighted_by = base * own
    reference = float(getattr(result.config, "reference_arm", arms[0]))
    if reference not in arms:
        reference = arms[0]
    if declared is None:
        declared = ([], np.empty((data.n, 0)))
    names, matrix = _table_columns(data, declared, recorded)
    name = str(data.treatment_name)

    def words(code: float) -> str:
        return f"{name} = {data.arm_label(code)}"

    refusal = weight_tools_refusal(result, "the balance tests")
    others = [arm for arm in arms if arm != reference]
    if len(arms) == 2:
        comparisons = [
            (f"{words(others[0])} vs {words(reference)}", held == others[0], held == reference)
        ]
    else:
        comparisons = [(f"{words(arm)} vs the rest", held == arm, held != arm) for arm in arms]
    variance = np.mean(
        [_group_moments(matrix, np.flatnonzero(held == arm), base)[1] for arm in arms], axis=0
    )
    rows: list[BalanceRow] = []
    for contrast, inside, outside in comparisons:
        # Every column's moments on each group in F-ordered blocks: the per-column values.
        group_rows = (np.flatnonzero(inside), np.flatnonzero(outside))
        plain = [_group_moments(matrix, at, base, means_only=True) for at in group_rows]
        reweighted = [_group_moments(matrix, at, weighted_by, means_only=True) for at in group_rows]
        for index, covariate in enumerate(names):
            raw = [(float(mean[index]), float(var[index])) for mean, var in plain]
            weighted = [(float(mean[index]), float(var[index])) for mean, var in reweighted]
            value = float(variance[index])
            spread = float(np.sqrt(value)) if np.isfinite(value) and value > 0 else float("nan")
            rows.append(
                BalanceRow(
                    contrast=contrast,
                    covariate=covariate,
                    mean_group=raw[0][0],
                    mean_rest=raw[1][0],
                    mean_group_weighted=weighted[0][0],
                    mean_rest_weighted=weighted[1][0],
                    spread=spread,
                    smd_unweighted=(raw[0][0] - raw[1][0]) / spread,
                    smd_weighted=(weighted[0][0] - weighted[1][0]) / spread,
                )
            )
    return CovariateBalance(
        rows=tuple(rows),
        treatment=name,
        contrasts=tuple(item[0] for item in comparisons),
        n=int(recorded.sum()),
        n_repeats=len(result._repeats),
        limits=None,
        weighted_data=bool(np.ptp(base) > 0.0),
        estimand="ate",
        cross_fitted=True,
        representer=True,
        n_arms=len(arms),
        threshold=threshold,
        band_note=None if refusal is None else _no_band(refusal.message()),
        functions=tuple(declared[0]),
    )


def _reported_groups(result: TMLEResult) -> set[str]:
    """The fluctuation groups of the estimands the fit reports."""
    from ..targets import TARGETS, parameter_stem

    names = tuple(getattr(result.config, "estimands", ())) or tuple(result.estimates)
    found = set()
    for name in names:
        target = TARGETS.get(str(name)) or TARGETS.get(parameter_stem(str(name)))
        if target is not None:
            found.add(target.group)
    return found


def _choose_estimand(result: TMLEResult, estimand: str | None) -> BalanceEstimand:
    groups = _reported_groups(result)
    if estimand is not None:
        if estimand not in _GROUPS:
            raise ValueError(f"estimand must be 'ate', 'att' or 'atc'; got {estimand!r}")
        if _GROUPS[estimand] not in groups:
            raise DataError(
                f"the fit reports no {estimand} estimate, so it computed no {estimand} "
                "weights to check the balance of.",
                reason=RefusalReason.DIFFERENT_ESTIMAND,
                alternative=f"Refit with identify({estimand.upper()}()) to check its weights.",
            )
        return estimand  # type: ignore[return-value]
    for name, group in _GROUPS.items():
        if group in groups:
            return name  # type: ignore[return-value]
    raise CapabilityError(
        "the fit reports no estimand weighted by the probability of the arm each unit "
        f"received (its targets belong to {sorted(groups)}), so the balance under those "
        "weights would describe a weighting the fit did not use.",
        reason=RefusalReason.DIFFERENT_ESTIMAND,
        alternative="Check the support of this fit with diagnostics.support().",
    )


@overload
def covariate_balance(
    result: LongitudinalResult | ContinuousSurvivalResult,
    *,
    estimand: None = None,
    threshold: float = DEFAULT_THRESHOLD,
    functions: None = None,
    draws: None = None,
    random_state: None = None,
) -> BalanceOverTime: ...


@overload
def covariate_balance(
    result: TMLEResult,
    *,
    estimand: BalanceEstimand | None = None,
    threshold: float = DEFAULT_THRESHOLD,
    functions: Mapping[str, Callable[[Any], Any]] | None = None,
    draws: int | None = None,
    random_state: int | None = None,
) -> CovariateBalance: ...


def covariate_balance(
    result: Any,
    *,
    estimand: BalanceEstimand | None = None,
    threshold: float = DEFAULT_THRESHOLD,
    functions: Mapping[str, Callable[[Any], Any]] | None = None,
    draws: int | None = None,
    random_state: int | None = None,
) -> CovariateBalance | BalanceOverTime:
    """Compute each covariate's standardized mean difference, before and after weighting.

    Use it to check the treatment model on the covariates you know. A weighted difference
    near zero says the weights made the groups look alike on that covariate; one that is
    still large says the model missed something about it. The weights are the fit's own for
    the chosen estimand, after the limits the fit put on the propensity for it:

    - ``"ate"``: each unit counts as the data's weight divided by the probability of the arm
      it received, within ``g_bounds``. Each difference is divided by the pooled standard
      deviation, the square root of the average of every arm's variance before weighting
      (Austin 2009; cobalt's ``s.d.denom = "pooled"``). With more than two arms this is one
      spread per covariate, the same in every panel. Each arm is compared with all the
      others together, so imbalances of opposite sign in two other arms can cancel; cobalt
      compares pairs instead.
    - ``"att"``: the effect among an arm's own units. That arm's units keep the data's
      weights and the reference arm's units count as their weight times the odds of that
      arm against the reference, within ``g_bounds_conditional``. Each difference is divided
      by the standard deviation in that arm, as cobalt does for the ATT.
    - ``"atc"``: the mirror image, among the reference arm, whose standard deviation is the
      spread.

    The spread is computed before the propensity weighting, so the two columns of a row
    divide by the same number. Indicators of a binary covariate and of each level of a
    categorical one are standardized the same way; cobalt's default prints their raw
    difference in proportions instead. A categorical covariate gets one row per level, a
    two-level one a single row.

    The propensities are the first cross-fitting repeat's out-of-fold predictions, or the
    in-sample predictions of a fit that was not cross-fitted. A fit whose data declare the
    treatment probabilities (``treatment_probabilities=``) fits no treatment model, and its
    weights read the declared probabilities. A direct ``riesz_tmle`` fit fits no treatment
    model: each unit counts as the data's weight times its own arm's out-of-fold learned
    Riesz representer, which equals the inverse probability weight where the representer is
    analytic, and only the ATE is reported. A small difference on the covariates listed does
    not show balance on covariates that were not.

    **Null bands.** On a point TMLE fit whose treatment mechanism is out of fold or declared,
    each weighted difference is tested against the null that the score is the treatment's
    probability given the covariates, so that every unit's treatment is a draw from its
    score. The reference is the difference's law under that null: ``draws`` redraws of every
    unit's treatment from the unclipped score, each with the clipped weights, the group
    means and the spread recomputed. The p-value is
    ``min(1, 2 min(1 + k_hi, 1 + k_lo) / (B + 1))`` with ``k_hi`` and ``k_lo`` the draws at or
    above and at or below the observed difference, and a row is a finding when it is below
    ``0.05 / m`` over the ``m`` rows with a finite difference and scale. The null band
    (``smd_null_low`` to ``smd_null_high``) is the range of draws that agrees with that rule:
    a difference strictly outside it is a finding. The band is not centred on 0, because the
    clip and the ratio of the group means shift it, and it is not a confidence interval for
    the difference.

    For a declared mechanism the observed treatments are exchangeable with the redraws, so
    the p-value is exact at any ``draws``. On an out-of-fold learned score the fitted scores
    are held fixed, which a learned score is not: a learner nearly balances the functions it
    fits as terms, so the test is conservative on those and informative mainly on other
    functions; declare them with ``functions=``. A flexible learner's out-of-fold weights
    can fail the bands on most fits of a law it could represent, which describes those
    weights, not the law or the learner's quality.

    ``B`` defaults to ``max(2000, 800 m)``, reduced so the call's price (a deterministic count
    of the redraw pass's cost per unit and draw, by arms and products, about 30 seconds on one
    thread at the cap) stays within the cap, but to no fewer than ``200 m``. Below that, and on
    every clustered fit, the band is normal: centred at the plug-in null mean (the difference
    with each arm indicator replaced by its score, which is 0 without a clip) with the null-form
    standard error ``smd_weighted_se``, plus the within-cluster cross-products on a clustered
    fit. Bands are empty, with the reason in ``band_note``, on a non-TMLE fit, an in-sample
    fitted mechanism, a collaborative C-TMLE working mechanism, a direct ``riesz_tmle`` fit, a
    mechanism whose rows do not sum to one, and a fit with fewer than 40 clusters.

    A fit over time (a longitudinal TMLE or SDR fit, a discrete-time survival fit, or a
    continuous-time survival fit) returns a :class:`BalanceOverTime` instead, following
    Jackson (2016). At each treatment it compares the covariates recorded up to that
    treatment across its levels, within the units that share the same earlier treatments,
    before and after weighting by the fit's cumulative treatment and censoring
    probabilities. It adds a feedback check (covariates recorded after a treatment, across
    it) and treats leaving the study as one more treatment. A continuous-time survival fit
    has one treatment, so it reports the baseline comparison and, at each target time, the
    units whose status is known. Each row's differences are averaged over the strata of
    earlier treatments, each counting by its size. On a fit with out-of-fold or declared factors,
    each per-stratum confounding and censoring row carries a null band built the same way, with
    the exposure's labels redrawn at its own node from their fitted law given the history; feedback
    rows and the averages carry none (roadmap X132, Part B).

    Parameters
    ----------
    result : TMLEResult, LongitudinalResult or ContinuousSurvivalResult
        A fitted result with an estimated or declared treatment mechanism. A
        ``LongitudinalResult`` covers longitudinal and discrete-time survival fits.
    estimand : {"ate", "att", "atc"} or None, default=None
        Whose weights to use on a point-treatment fit. It must be one the fit reports; the
        first of ``"ate"``, ``"att"`` and ``"atc"`` that it reports when omitted. A fit over
        time takes none.
    threshold : float, default=0.1
        The absolute difference the summary and the plot hold each covariate against.
    functions : mapping of str to callable, or None, default=None
        Declared balance functions, each a row in every contrast after the covariates. Each
        callable takes the covariate frame, in the backend of the fit's data (numeric
        covariates under their names, each categorical covariate as one column of its
        levels, every row of the data), and returns one finite value per row; it is
        standardized by its own spread. A point-treatment fit only.
    draws : int or None, default=None
        The treatment redraws of the reference. ``None`` chooses them as above; a count forces
        redraws past the work cap; ``0`` gives the differences with no band. A positive count
        needs a fit without clusters.
    random_state : int or None, default=None
        The seed of the redraws. ``None`` uses the fit's seed, or fresh entropy on an
        unseeded fit; the seed used is recorded in ``seed``, and passing it back replays the
        bands.

    Returns
    -------
    CovariateBalance or BalanceOverTime
        The differences, with ``to_frame()``, ``summary()`` and ``plot()``: a
        ``CovariateBalance`` for a point-treatment fit, a ``BalanceOverTime`` for a fit over
        time.

    Raises
    ------
    CapabilityError
        When the fit estimated no treatment mechanism, reports no estimand weighted by
        the probability of each unit's own arm, is a sequential g-computation fit, which has
        no weights, is a fit over time that kept no data, or is a direct ``riesz_tmle``
        regimen fit, whose balance under its learned representer is not built.
    DataError
        When the treatment, or a treatment node of a fit over time, is continuous, which has
        no groups to compare, or the fit reports no estimate of ``estimand``.
    ValueError
        When ``threshold`` is not positive, ``estimand`` is not one of the three,
        ``estimand`` or ``functions`` is given for a fit over time, ``draws`` is negative,
        positive below ``40 m`` or positive on a clustered fit, or a declared function reads a
        column the frame does not have, returns the wrong number of values or a value that is
        not finite.

    See Also
    --------
    cleverly.sensitivity.positivity_report : Overlap of the same propensities, as numbers.
    cleverly.plotting.overlap : The propensities' distribution, as a figure.
    cleverly.plotting.balance : The differences and their null bands, as a figure.

    Examples
    --------
    >>> from sklearn.linear_model import LinearRegression, LogisticRegression
    >>> from cleverly import ATE, CausalStudy, PointTreatment
    >>> from cleverly.datasets import make_linear_ate
    >>> from cleverly.sensitivity import covariate_balance
    >>> frame, _ = make_linear_ate(n=200, seed=0)
    >>> study = CausalStudy(
    ...     frame,
    ...     design=PointTreatment(outcome="Y", treatment="A", adjustment=("W1", "W2", "W3", "W4")),
    ... )
    >>> result = study.identify(ATE()).estimate(
    ...     outcome_learner=LinearRegression(),
    ...     treatment_learner=LogisticRegression(max_iter=1000),
    ...     cross_fit=False,
    ...     random_state=0,
    ... )
    >>> balance = covariate_balance(result)
    >>> balance.to_frame()["covariate"].tolist()
    ['W1', 'W2', 'W3', 'W4']
    >>> balance.estimand, balance.cross_fitted
    ('ate', False)

    A longitudinal fit gets one comparison per treatment and covariate, and a feedback check:

    >>> from cleverly import LongitudinalTreatment, RegimeMean
    >>> from cleverly.datasets import make_longitudinal
    >>> frame, _ = make_longitudinal(n=600, seed=0)
    >>> study = CausalStudy(
    ...     frame,
    ...     design=LongitudinalTreatment(
    ...         outcome="Y",
    ...         treatment=["A1", "A2"],
    ...         baseline=["W1", "W2"],
    ...         time_varying=[[], ["L2"]],
    ...         censoring=["C1", "C2"],
    ...     ),
    ... )
    >>> result = study.identify(RegimeMean({"always": 1, "never": 0})).estimate(
    ...     outcome_learner=LinearRegression(),
    ...     treatment_learner=LogisticRegression(max_iter=1000),
    ...     censoring_learner=LogisticRegression(max_iter=1000),
    ...     cross_fit=False,
    ...     random_state=0,
    ... )
    >>> over_time = covariate_balance(result)
    >>> over_time.diagnostics
    ('confounding', 'feedback', 'censoring')
    >>> over_time.average(over="history", diagnostic="feedback")["covariate"].tolist()
    ['L2']
    """
    from ..targets.population_intervention import (
        NATURAL_COURSE_SUPPORT_REFUSAL,
        OBSERVED_LAW_NUISANCE_REFUSAL,
        is_observed_law_fit,
    )

    refuse_augmented_trial(result, "covariate_balance", "report")
    _refuse_sequential(result)
    if _over_time(result):
        from .balance_time import balance_over_time

        if estimand is not None:
            raise ValueError(
                "estimand= chooses the point-treatment weights (ate, att, atc); a fit over time "
                "is weighted by its treatment and censoring models at each node, so leave it out."
            )
        if functions is not None:
            raise ValueError(
                "functions= declares balance functions of a point-treatment fit's covariate "
                "frame; a fit over time compares the covariates recorded up to each node, so "
                "leave it out."
            )
        draws = check_draws(draws)
        if not float(threshold) > 0.0:
            raise ValueError(f"threshold must be positive; got {threshold!r}")
        return balance_over_time(
            result, threshold=float(threshold), draws=draws, random_state=random_state
        )
    direct = getattr(result.nuisance, "riesz", None) is not None
    if is_observed_law_fit(result):
        raise CapabilityError.from_refusal(OBSERVED_LAW_NUISANCE_REFUSAL)
    if not direct and not result.nuisance.fits_treatment:
        raise CapabilityError.from_refusal(NATURAL_COURSE_SUPPORT_REFUSAL)
    data = result.data
    if data.is_continuous_treatment:
        raise DataError(
            f"{data.treatment_name} is continuous, so there are no treatment groups to "
            "compare and the balance has no rows to fill.",
            reason=RefusalReason.DIFFERENT_ESTIMAND,
            alternative=(
                "Read the representer weights with plotting.weights(result) and "
                "diagnostics.nuisance_models().representer_frame(): a direct Riesz fit has "
                "no density ratio to check."
                if direct
                else "Check the density ratio of the shift with diagnostics.support()."
            ),
        )
    if not float(threshold) > 0.0:
        raise ValueError(f"threshold must be positive; got {threshold!r}")
    chosen = _choose_estimand(result, estimand)
    draws = check_draws(draws)
    declared = _declared_columns(data, functions)
    if direct:
        # The engine refuses the ATT and the ATC, so the reported groups leave the ATE only.
        return _representer_balance(result, float(threshold), declared)
    propensity = result._repeats[0].nuisance.propensity
    config = result.config
    bounds = getattr(config, "g_bounds" if chosen == "ate" else "g_bounds_conditional", None)
    limits = None if bounds is None else (float(bounds[0]), float(bounds[1]))
    raw = np.asarray(propensity.values, dtype=float)
    truncation = None if limits is None else propensity.truncate(limits)
    values = raw if truncation is None else np.asarray(truncation.values, dtype=float)
    treatment = np.asarray(data.treatment, dtype=float)
    recorded = np.isfinite(treatment)
    held = treatment[recorded]
    probabilities = values[recorded]
    arms = tuple(float(arm) for arm in propensity.arms)
    reference = float(getattr(config, "reference_arm", arms[0]))
    if reference not in arms:
        reference = arms[0]
    column = {arm: propensity.column_for(arm) for arm in arms}
    base = np.asarray(data.weights, dtype=float)[recorded]
    names, source = _table_source(data, declared)
    matrix = np.empty((int(recorded.sum()), len(source)))
    _fill_table(source, recorded, matrix)
    name = str(data.treatment_name)

    def words(code: float) -> str:
        return f"{name} = {data.arm_label(code)}"

    every = tuple(range(len(arms)))
    # One comparison per contrast, by the propensity's column of each arm.
    comparisons: list[tuple[str, Contrast]] = []
    others = [arm for arm in arms if arm != reference]
    if chosen == "ate":
        if len(arms) == 2:
            (other,) = others
            comparisons.append(
                (
                    f"{words(other)} vs {words(reference)}",
                    Contrast(column[other], (column[reference],), None, every),
                )
            )
        else:
            comparisons.extend(
                (
                    f"{words(arm)} vs the rest",
                    Contrast(column[arm], tuple(j for j in every if j != column[arm]), None, every),
                )
                for arm in arms
            )
    else:
        for arm in others:
            # The focal arm's units keep their weight; every other unit counts as the odds of
            # the focal arm against its own.
            focal = column[arm if chosen == "att" else reference]
            comparisons.append(
                (
                    f"{words(arm)} vs {words(reference)}",
                    Contrast(column[arm], (column[reference],), focal, (focal,)),
                )
            )
    observed_arm = propensity.columns_for(held).astype(np.int8 if len(arms) < 127 else np.int16)
    # smd's refusal of a zero or unbounded probability, before the moment pass, as before.
    check_clipped(probabilities)
    own = probabilities[np.arange(held.shape[0]), observed_arm]
    # Every column's moments on each group, read in cache-sized F-ordered blocks: the same
    # sums as the per-column pass, bit for bit, read before the layout centres the matrix.
    arm_rows = {j: np.flatnonzero(observed_arm == j) for j in every}
    by_arm = {j: _group_moments(matrix, arm_rows[j], base) for j in every}
    variances = {j: by_arm[j][1] for j in every}
    moments: list[tuple[tuple[FloatArray, FloatArray], ...]] = []
    for _, spec in comparisons:
        inside = arm_rows[spec.group]
        outside = np.flatnonzero(np.isin(observed_arm, spec.rest))
        if spec.focal is None:
            weighted_by = base / own
        else:
            weighted_by = np.where(
                observed_arm == spec.focal, base, base * probabilities[:, spec.focal] / own
            )
        moments.append(
            (
                # The plain moments of one arm's rows are that arm's own, already read.
                by_arm[spec.group],
                by_arm[spec.rest[0]]
                if len(spec.rest) == 1
                else _group_moments(matrix, outside, base, means_only=True),
                _group_moments(matrix, inside, weighted_by, means_only=True),
                _group_moments(matrix, outside, weighted_by, means_only=True),
            )
        )
    lay = layout(
        raw[recorded], probabilities, base, matrix, tuple(c for _, c in comparisons), owned=True
    )
    # The spread pass squares deviations in the layout's table and then writes it again from
    # the data's columns, so no second copy of the table is held.
    centre = lay.centre
    if centre is None:  # pragma: no cover - layout() always records its centre
        raise RuntimeError("the balance layout recorded no centre")
    lay = replace(lay, refill=_refill(source, recorded, centre))
    del matrix
    weighted_smd = smd(lay, observed_arm)[0]
    rows: list[BalanceRow] = []
    for position, (contrast, spec) in enumerate(comparisons):
        plain_in, plain_out, weighted_in, weighted_out = moments[position]
        variance = np.mean([variances[j] for j in spec.spread], axis=0)
        for index, covariate in enumerate(names):
            value = float(variance[index])
            spread = float(np.sqrt(value)) if np.isfinite(value) and value > 0 else float("nan")
            group_mean = float(plain_in[0][index])
            rest_mean = float(plain_out[0][index])
            rows.append(
                BalanceRow(
                    contrast=contrast,
                    covariate=covariate,
                    mean_group=group_mean,
                    mean_rest=rest_mean,
                    mean_group_weighted=float(weighted_in[0][index]),
                    mean_rest_weighted=float(weighted_out[0][index]),
                    spread=spread,
                    smd_unweighted=(group_mean - rest_mean) / spread,
                    smd_weighted=float(weighted_smd[position * len(names) + index]),
                )
            )
    declared_mechanism = getattr(config, "treatment_mechanism", None) == "known"
    table = CovariateBalance(
        rows=tuple(rows),
        treatment=name,
        contrasts=tuple(item[0] for item in comparisons),
        n=int(recorded.sum()),
        n_repeats=len(result._repeats),
        limits=limits,
        weighted_data=bool(np.ptp(base) > 0.0),
        estimand=chosen,
        cross_fitted=bool(getattr(config, "cross_fit", False)),
        declared=declared_mechanism,
        n_arms=len(arms),
        threshold=float(threshold),
        functions=tuple(declared[0]),
    )
    design = _band_design(result, recorded)
    # A case-control fit's cluster column holds its matched sets, which its design reads; a
    # survey design's variance replaces the cluster's.
    cluster = (
        None if data.cluster is None or design is not None else np.asarray(data.cluster)[recorded]
    )
    omission = _band_omission(result, propensity, lay, cluster, draws, design)
    if omission is not None:
        return replace(table, band_note=_no_band(omission))
    bands = compute_bands(
        lay,
        observed_arm,
        weighted_smd,
        cluster=cluster,
        draws=draws,
        seed_of=lambda: resolve_assessment_seed(result, random_state),
        design=design,
    )
    clipped = (
        0.0
        if truncation is None or declared_mechanism
        else float(np.mean(truncation.units[recorded]))
    )
    return _with_bands(table, bands, limits, clipped)


def _no_band(reason: str) -> str:
    """The note of a table without bands."""
    text = reason.strip().rstrip(".")
    return f"No null band is computed: {text[:1].lower()}{text[1:]}."


#: Why a drawn score cannot be used: it is not a distribution over the arms.
NOT_ON_SIMPLEX: str = (
    "the treatment mechanism's rows do not sum to one, so treatments cannot be drawn from it"
)

#: Added to the selected-mechanism reason on a collaborative C-TMLE working mechanism.
WORKING_MECHANISM: str = "the working mechanism is not meant to balance the covariates it left out"

#: Why a table carries only its differences.
NO_DRAWS: str = "draws=0 asks for the differences alone"


def _band_omission(
    result: Any,
    propensity: Any,
    lay: BalanceLayout,
    cluster: Any,
    draws: int | None,
    design: BandDesign | None = None,
) -> str | None:
    """Why a point fit's table carries no band, or ``None`` when it does (X132 plan sec. 2.7)."""
    from ..validation._weight_calibration import (
        IW_FEW_CLUSTERS,
        IW_IN_SAMPLE,
        IW_REPLICATE_DF_BAND,
        IW_SELECTED,
        few_effective_clusters,
    )
    from ..validation._weight_refusals import weight_tools_refusal

    refusal = weight_tools_refusal(result, "the balance tests", design_forms=True)
    if refusal is not None:
        return refusal.message()
    if _collaborative_working(result):
        return f"{IW_SELECTED}, and {WORKING_MECHANISM}"
    declared = getattr(result.config, "treatment_mechanism", None) == "known"
    if not declared and result._repeats[0].nuisance.folds.is_single:
        return IW_IN_SAMPLE
    if not bool(getattr(propensity, "simplex", True)) or not lay.on_simplex():
        return NOT_ON_SIMPLEX
    if cluster is not None and few_effective_clusters(cluster, _fit_weights(result)):
        return IW_FEW_CLUSTERS
    if design is not None and design.replicates is not None:
        from ..data.replicates import replicate_df

        if replicate_df(design.replicates) < 1:
            return IW_REPLICATE_DF_BAND
    if draws == 0:
        return NO_DRAWS
    return None


def _band_design(result: Any, recorded: Any) -> BandDesign | None:
    """The survey design of a point fit's recorded rows, or ``None`` without one (plan C 2.6)."""
    from ..validation._weight_calibration import _case_control_design, _phase_two_design

    data = result.data
    replicates = getattr(data, "replicates", None)
    if replicates is not None:
        return BandDesign(replicates=replicates.subset(recorded))
    sampled = getattr(data, "case_control", None)
    if sampled is not None:
        return BandDesign(case_control=_case_control_design(data, sampled).subset(recorded))
    if getattr(data, "two_phase", None) is not None:
        state = result.nuisance.design
        return BandDesign(two_phase=_phase_two_design(result, state, "balance", recorded))
    return None


def _collaborative_working(result: Any) -> bool:
    """Whether the propensity is a collaborative C-TMLE working mechanism (not C-TMLE0's)."""
    from ..estimators.ctmle import CTMLEDerivativeFit

    selection = getattr(result, "ctmle_selection", None)
    collaborative = getattr(result, "fitted_method", None) == "collaborative_tmle" or (
        selection is not None
    )
    return collaborative and not isinstance(selection, CTMLEDerivativeFit)


def _with_bands(
    table: CovariateBalance, bands: Bands, limits: tuple[float, float] | None, clipped: float
) -> CovariateBalance:
    """The table with its band columns, family, reference and note."""
    rows = tuple(
        replace(
            row,
            smd_weighted_se=float(bands.se[index]),
            smd_null_low=float(bands.low[index]),
            smd_null_high=float(bands.high[index]),
            smd_weighted_p=float(bands.p[index]),
        )
        for index, row in enumerate(table.rows)
    )
    label = [f"{row.covariate} ({row.contrast})" for row in table.rows]
    multiple = len(table.contrasts) > 1

    def named(indices: tuple[int, ...]) -> str:
        return ", ".join(label[i] if multiple else table.rows[i].covariate for i in indices)

    sentences = []
    if bands.not_finite:
        sentences.append(
            f"{named(bands.not_finite)}: no finite difference after weighting, so left out of "
            "the family."
        )
    psd = set(bands.not_psd)
    scale = tuple(i for i in bands.left_out if i not in psd)
    if scale:
        sentences.append(f"{named(scale)}: no null scale, so left out of the family.")
    if bands.not_psd:
        from ..validation._weight_calibration import IW_NOT_PSD

        sentences.append(f"{named(bands.not_psd)}: {IW_NOT_PSD}, so no band.")
    if bands.reference == "normal_large":
        sentences.append(
            "This call is above the work cap for redraws, so the band uses the normal "
            "reference; pass draws= to force redraws (about "
            f"{_seconds_text(bands.forced_seconds)})."
        )
    if bands.reference is not None and clipped > 0.0 and limits is not None:
        sentences.append(
            f"The weights are clipped to [{limits[0]:.3g}, {limits[1]:.3g}] for "
            f"{_percent_text(clipped)} of rows; the band is for the clipped SMD and already "
            "accounts for the clip."
        )
    return replace(
        table,
        rows=rows,
        band_level=None if bands.reference is None else level_text(bands.family),
        family_size=bands.family,
        band_note=" ".join(sentences) or None,
        draws=bands.draws,
        df=bands.df,
        resolution=resolution(bands.draws),
        seed=bands.seed,
        reference=bands.reference,
    )


def _seconds_text(seconds: float | None) -> str:
    value = float(seconds or 0.0)
    if value < 120:
        return f"{max(1, round(value))} s"
    return f"{round(value / 60)} min"


def _percent_text(share: float) -> str:
    percent = 100.0 * share
    return f"{percent:.2g}%" if percent < 10 else f"{percent:.0f}%"


def _covariate_frame(data: Any) -> tuple[Any, frozenset[str]]:
    """The covariate frame a declared function reads, and the categoricals it cannot rebuild.

    Numeric covariates keep their retained names; each categorical covariate is one column of
    level labels, rebuilt from its indicators and its dropped level. A categorical that lost
    an indicator at construction (a constant or duplicated column) cannot be rebuilt, because
    its rows would read as the dropped level, so it is left out and named.
    """
    from ..utils.frames import frame_from_dict

    names = list(data.covariate_names)
    position = {name: index for index, name in enumerate(names)}
    covariates = np.asarray(data.covariates, dtype=float)
    generated: dict[str, Any] = {}
    for encoding in data.encodings:
        for column in encoding.generated:
            generated[column] = encoding
    payload: dict[str, Any] = {}
    unbuildable: set[str] = set()
    for name in names:
        encoding = generated.get(name)
        if encoding is None:
            payload[name] = covariates[:, position[name]]
            continue
        if encoding.column in payload or encoding.column in unbuildable:
            continue
        if any(column not in position for column in encoding.generated):
            unbuildable.add(str(encoding.column))
            continue
        levels = [level for level in encoding.levels if level != encoding.dropped_level]
        labels = [encoding.dropped_level] * data.n
        for column, level in zip(encoding.generated, levels, strict=True):
            for row in np.flatnonzero(covariates[:, position[column]] == 1.0):
                labels[row] = level
        payload[str(encoding.column)] = labels
    return frame_from_dict(payload, backend=data.backend), frozenset(unbuildable)


def _missing_column(error: Exception) -> bool:
    return isinstance(error, KeyError) or type(error).__name__ == "ColumnNotFoundError"


def _declared_columns(
    data: Any, functions: Mapping[str, Callable[[Any], Any]] | None
) -> tuple[list[str], FloatArray]:
    """The declared balance functions' names and values over every row of the data."""
    if functions is None:
        return [], np.empty((data.n, 0))
    if not isinstance(functions, Mapping):
        raise ValueError(
            "functions must map each function's name to a callable of the covariate frame; "
            f"got {type(functions).__name__}"
        )
    frame, unbuildable = _covariate_frame(data)
    taken = set(_covariate_columns(data)[0])
    names: list[str] = []
    columns: list[FloatArray] = []
    for name, function in functions.items():
        if not isinstance(name, str) or not name:
            raise ValueError(f"each function needs a non-empty name; got {name!r}")
        if name in taken or name in names:
            raise ValueError(f"functions[{name!r}] has the name of another row of the table")
        if not callable(function):
            raise ValueError(f"functions[{name!r}] must be a callable of the covariate frame")
        try:
            value = function(frame)
        except Exception as error:
            if not _missing_column(error):
                raise
            raise ValueError(_missing_text(name, error, data, unbuildable)) from error
        try:
            array = np.asarray(value, dtype=float).reshape(-1)
        except (TypeError, ValueError) as error:
            raise ValueError(
                f"functions[{name!r}] must return one number per row; got {type(value).__name__}"
            ) from error
        if array.shape[0] != data.n:
            raise ValueError(
                f"functions[{name!r}] returned {array.shape[0]} values for the data's "
                f"{data.n} rows; it must return one per row."
            )
        if not bool(np.all(np.isfinite(array))):
            raise ValueError(f"functions[{name!r}] returned a value that is not finite.")
        names.append(name)
        columns.append(array)
    return names, np.column_stack(columns) if columns else np.empty((data.n, 0))


def _missing_text(name: str, error: Exception, data: Any, unbuildable: frozenset[str]) -> str:
    detail = str(error.args[0]) if error.args else str(error)
    dropped = [column for column in data.dropped_covariates if column == detail] or [
        column for column in data.dropped_covariates if column in detail
    ]
    lost = [column for column in unbuildable if column == detail] or [
        column for column in unbuildable if column in detail
    ]
    if lost:
        return (
            f"functions[{name!r}] reads {lost[0]!r}, a categorical covariate that lost an "
            "indicator when the data were built (a constant or duplicated level), so its "
            "levels cannot be rebuilt."
        )
    if dropped:
        return (
            f"functions[{name!r}] reads {dropped[0]!r}, which was dropped when the data were "
            "built (a constant or duplicated column), so the covariate frame does not have it."
        )
    return (
        f"functions[{name!r}] reads a column the covariate frame does not have ({detail}); "
        "the frame holds the retained covariates of the adjustment set."
    )


def _table_source(
    data: Any, declared: tuple[list[str], FloatArray]
) -> tuple[list[str], list[FloatArray]]:
    """The table's columns, the covariates then the declared functions, read in place."""
    names, columns = _covariate_column_list(data)
    extra = np.asarray(declared[1], dtype=float).reshape(data.n, -1)
    columns.extend(extra[:, index] for index in range(extra.shape[1]))
    return [*names, *declared[0]], columns


def _fill_table(columns: list[FloatArray], rows: np.ndarray, out: FloatArray) -> None:
    """Write ``columns`` on ``rows`` into ``out``, one column at a time."""
    every = bool(rows.all())
    for index, column in enumerate(columns):
        out[:, index] = column if every else column[rows]


def _table_columns(
    data: Any, declared: tuple[list[str], FloatArray], rows: np.ndarray
) -> tuple[list[str], FloatArray]:
    """The table's columns on ``rows``: one C-ordered ``(rows, columns)`` array.

    It is filled a column at a time from the data's columns in place, so the table holds one
    copy of the covariates.
    """
    names, columns = _table_source(data, declared)
    matrix = np.empty((int(rows.sum()), len(columns)))
    _fill_table(columns, rows, matrix)
    return names, matrix


def _refill(
    columns: list[FloatArray], rows: np.ndarray, centre: FloatArray
) -> Callable[[FloatArray], None]:
    """A layout's ``refill``: the table again, centred as the layout centred it."""

    def refill(out: FloatArray) -> None:
        _fill_table(columns, rows, out)
        out -= centre

    return refill


def _refuse_sequential(result: Any) -> None:
    """Refuse the fits that estimate no treatment model; a fit over time passes."""
    from .._refusal import RefusalReason
    from ..exceptions import CapabilityError
    from ..longitudinal.estimator import LongitudinalResult
    from ..survival.result import ContinuousSurvivalResult

    if isinstance(result, LongitudinalResult) and result.config.estimator in (
        "gcomp",
        "parametric_gformula",
    ):
        raise CapabilityError(
            "covariate_balance weighs the covariates by a fit's treatment model; a "
            "g-computation or parametric g-formula fit estimates none.",
            reason=RefusalReason.INVALID_DECLARATION,
        )
    if isinstance(result, (LongitudinalResult, ContinuousSurvivalResult)):
        return
    from ..estimators.mediation import MediationResult

    if not hasattr(result, "nuisance") or isinstance(result, MediationResult):
        from ..estimators.dose_response import DoseResponseResult

        if isinstance(result, DoseResponseResult):
            why = "a dose-response fit has a continuous treatment, which has no groups to compare"
        elif isinstance(result, MediationResult):
            why = (
                "a mediation fit weighs its rows by g, h and r together, and no balance of "
                "the covariates under those weights is built"
            )
        else:
            why = f"this {type(result).__name__} holds no such model"
        raise CapabilityError(
            "covariate_balance weighs the covariates by a point-treatment fit's treatment "
            f"model; {why}.",
            reason=RefusalReason.INVALID_DECLARATION,
        )


def _over_time(result: Any) -> bool:
    """Whether the fit's weights vary over time: a longitudinal or continuous-time fit."""
    from ..longitudinal.estimator import LongitudinalResult
    from ..survival.result import ContinuousSurvivalResult

    return isinstance(result, (LongitudinalResult, ContinuousSurvivalResult))


def _fit_weights(result: Any) -> Any:
    """The fit's row weights, ``None`` when unweighted or not recorded."""
    data = getattr(result, "data", None)
    if data is None or not getattr(data, "is_weighted", False):
        return None
    return data.weights
