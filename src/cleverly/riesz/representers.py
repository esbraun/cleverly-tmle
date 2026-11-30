"""The representer strategies of the Riesz engine: analytic, direct and provided.

A strategy says where each stage's Riesz representer comes from. :class:`AnalyticRepresenter`
builds it from the fitted treatment, censoring and missingness mechanisms, as the shipped
clever covariate does. :class:`DirectRiesz` learns it by the minimum-distance Lasso of
Chernozhukov, Newey and Singh (2022, equation (3.7)) and fits no mechanism.
:class:`ProvidedRepresenter` takes arrays the caller computed. Each object validates its own
declaration at construction, before any learner.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, Literal

import numpy as np

from ..exceptions import MethodConfigurationError
from ..learners.crossfit import SplitPlan
from ._refusals import R_D2, R_P1

__all__ = ["AnalyticRepresenter", "DirectRiesz", "ProvidedRepresenter", "Representer"]


def _invalid(text: str) -> MethodConfigurationError:
    return MethodConfigurationError(text)


@dataclass(frozen=True)
class AnalyticRepresenter:
    """Build each stage's representer from the fitted mechanisms.

    The representer of a point arm mean is ``1(A = a) / g(a | W)``, with the observation
    probability in the denominator when the outcome is missing at random, and the density ratio
    of the policy for a modified treatment policy. A regimen stage takes its factor of the
    cumulative weight. The arrays are the shipped clever covariates, so the fit equals the
    shipped TMLE where the submodels agree.

    Examples
    --------
    >>> from cleverly.riesz import AnalyticRepresenter
    >>> AnalyticRepresenter().kind
    'analytic'
    """

    @property
    def kind(self) -> Literal["analytic"]:
        """The strategy's name in a support key."""
        return "analytic"


@dataclass(frozen=True)
class DirectRiesz:
    """Learn each stage's representer by minimum distance, without a mechanism.

    Parameters
    ----------
    dictionary : Sieve, basis or None, default None
        The dictionary the representer is a linear combination of. ``None`` is the default
        sieve: the full tensor product of cosine bases of the ECDF-transformed continuous
        history columns, crossed with the joint categorical cells and the intervention cell.
        Any other dictionary that is not dense withholds the interval. A sieve declares an
        integer size or a schedule; a size chosen by cross-validation is refused.
    penalty : "cv" or float, default "cv"
        The penalty scale ``c1``. ``"cv"`` chooses it by cross-validation inside each outer
        training fold. A positive number fixes it.
    tuning : {"theorem", "appendix"}, default "theorem"
        ``"theorem"`` is the one scalar penalty the rate theorems analyse. ``"appendix"`` adds
        the data-driven loadings of the paper's Appendix A, which is experimental.
    c2 : float, default 0.1
        The level in the penalty's normal quantile, inside ``(0, 1)``.
    inner_folds : int, default 5
        The folds of the penalty cross-validation, drawn inside each outer training fold.
    target : {"stage"}, default "stage"
        What is learned: each stage's own representer. Learning the cumulative representer
        directly, ``target="cumulative"``, is refused.
    c3 : float or None, default None
        The appendix tuning's penalty multiplier on the cell column. ``None`` takes 0.1.
        Only ``tuning="appendix"`` reads it.
    max_iter : int or None, default None
        The appendix tuning's loading passes. ``None`` takes 10. Only ``tuning="appendix"``
        reads it.

    Raises
    ------
    MethodConfigurationError
        For ``target="cumulative"``, whose record is an implementation gap, for a value
        outside its range, and for an appendix setting beside ``tuning="theorem"``.

    Examples
    --------
    >>> from cleverly.riesz import DirectRiesz
    >>> DirectRiesz().kind, DirectRiesz().tuning
    ('direct', 'theorem')
    """

    dictionary: Any = None
    penalty: Literal["cv"] | float = "cv"
    tuning: Literal["theorem", "appendix"] = "theorem"
    c2: float = 0.1
    inner_folds: int = 5
    target: Literal["stage"] = "stage"
    c3: float | None = None
    max_iter: int | None = None

    def __post_init__(self) -> None:
        if self.target == "cumulative":
            raise MethodConfigurationError.from_refusal(R_D2)
        if self.target != "stage":
            raise _invalid(f"DirectRiesz target must be 'stage'; got {self.target!r}")
        if self.tuning not in ("theorem", "appendix"):
            raise _invalid(
                f"DirectRiesz tuning must be 'theorem' or 'appendix'; got {self.tuning!r}"
            )
        if self.tuning == "theorem" and (self.c3 is not None or self.max_iter is not None):
            raise _invalid(
                "c3= and max_iter= tune the loadings of tuning='appendix', and the theorem "
                "tuning has one scalar penalty and no loadings. Remove them, or pass "
                "tuning='appendix'"
            )
        if self.penalty != "cv" and not (
            isinstance(self.penalty, (int, float))
            and not isinstance(self.penalty, bool)
            and np.isfinite(self.penalty)
            and self.penalty > 0
        ):
            raise _invalid(
                f"DirectRiesz penalty must be 'cv' or a positive number; got {self.penalty!r}"
            )
        if not 0.0 < float(self.c2) < 1.0:
            raise _invalid(f"DirectRiesz c2 must lie inside (0, 1); got {self.c2!r}")
        if isinstance(self.inner_folds, bool) or not (
            isinstance(self.inner_folds, int) and self.inner_folds >= 2
        ):
            raise _invalid(
                f"DirectRiesz inner_folds must be an integer of at least 2; got "
                f"{self.inner_folds!r}"
            )
        if self.c3 is not None and not (np.isfinite(self.c3) and self.c3 > 0):
            raise _invalid(f"DirectRiesz c3 must be a positive number; got {self.c3!r}")
        if self.max_iter is not None and (
            isinstance(self.max_iter, bool)
            or not isinstance(self.max_iter, int)
            or self.max_iter < 1
        ):
            raise _invalid(
                f"DirectRiesz max_iter must be a positive integer; got {self.max_iter!r}"
            )
        if self.dictionary is not None:
            from ..bases import Sieve, check_basis
            from .dictionary import check_dictionary

            if not isinstance(self.dictionary, Sieve):
                check_basis(self.dictionary)
            check_dictionary(self.dictionary)

    @property
    def kind(self) -> Literal["direct"]:
        """The strategy's name in a support key."""
        return "direct"


def _stage_arrays(name: str, values: Any) -> tuple[np.ndarray, ...]:
    """One finite one-dimensional float array per stage, innermost first."""
    if isinstance(values, np.ndarray) or not isinstance(values, Sequence):
        raise _invalid(
            f"ProvidedRepresenter {name} is a sequence of arrays, one per stage, innermost first"
        )
    arrays = []
    for stage, value in enumerate(values):
        array = np.asarray(value, dtype=float)
        if array.ndim != 1:
            raise _invalid(
                f"ProvidedRepresenter {name}[{stage}] must be one-dimensional; got shape "
                f"{array.shape}"
            )
        if not np.all(np.isfinite(array)):
            raise _invalid(f"ProvidedRepresenter {name}[{stage}] holds a non-finite value")
        array.setflags(write=False)
        arrays.append(array)
    return tuple(arrays)


@dataclass(frozen=True)
class ProvidedRepresenter:
    """Use representer arrays the caller computed, one pair per stage.

    The arrays must come from fits that never saw the row they predict, on the folds of the
    fit's own split plan. The label is experimental.

    Parameters
    ----------
    alpha : sequence of array-like
        The representer at the observed state, one array per stage, innermost first.
    alpha_star : sequence of array-like
        The same function at the intervention state, one array per stage. Every stage needs
        one: the observed ``alpha`` is not a substitute.
    folds : SplitPlan
        The cross-fitting plan the arrays were fitted on. The fit must declare the same plan
        as its ``split_plan``.
    row_index : array-like of int
        The data row of each entry, so the fit can check row identity.
    provenance : str
        How the arrays were trained, recorded with the fit.

    Raises
    ------
    MethodConfigurationError
        When ``alpha_star`` misses a stage, or a shape, the row index, the folds or the
        provenance is wrong.

    Examples
    --------
    >>> from cleverly import SplitPlan
    >>> from cleverly.learners import random_partition
    >>> from cleverly.riesz import ProvidedRepresenter
    >>> plan = SplitPlan.from_folds([random_partition(4, 2, seed=0)])
    >>> provided = ProvidedRepresenter(
    ...     alpha=[[2.0, 0.0, 2.0, 0.0]],
    ...     alpha_star=[[2.0, 2.0, 2.0, 2.0]],
    ...     folds=plan,
    ...     row_index=[0, 1, 2, 3],
    ...     provenance="logistic propensity, out of fold",
    ... )
    >>> provided.kind, provided.n_stages
    ('provided', 1)
    """

    alpha: Sequence[Any]
    alpha_star: Sequence[Any]
    folds: SplitPlan
    row_index: Any
    provenance: str

    def __post_init__(self) -> None:
        alpha = _stage_arrays("alpha", self.alpha)
        if not alpha:
            raise _invalid("ProvidedRepresenter alpha holds no stage")
        stars = self.alpha_star
        if (
            stars is None
            or isinstance(stars, np.ndarray)
            or not isinstance(stars, Sequence)
            or len(stars) != len(alpha)
            or any(star is None for star in stars)
        ):
            raise MethodConfigurationError.from_refusal(R_P1)
        star = _stage_arrays("alpha_star", stars)
        rows = np.asarray(self.row_index)
        if rows.ndim != 1 or not np.issubdtype(rows.dtype, np.integer):
            raise _invalid("ProvidedRepresenter row_index is a one-dimensional integer array")
        if len(np.unique(rows)) != len(rows) or (len(rows) and rows.min() < 0):
            raise _invalid("ProvidedRepresenter row_index names each data row once")
        for name, arrays in (("alpha", alpha), ("alpha_star", star)):
            for stage, array in enumerate(arrays):
                if len(array) != len(rows):
                    raise _invalid(
                        f"ProvidedRepresenter {name}[{stage}] has {len(array)} entries and "
                        f"row_index has {len(rows)}"
                    )
        if not isinstance(self.folds, SplitPlan):
            raise _invalid("ProvidedRepresenter folds is the SplitPlan the arrays were fitted on")
        if self.folds.n != len(rows):
            raise _invalid(
                f"ProvidedRepresenter folds cover {self.folds.n} rows and row_index has {len(rows)}"
            )
        if not isinstance(self.provenance, str) or not self.provenance.strip():
            raise _invalid("ProvidedRepresenter provenance states how the arrays were trained")
        rows = rows.copy()
        rows.setflags(write=False)
        object.__setattr__(self, "alpha", alpha)
        object.__setattr__(self, "alpha_star", star)
        object.__setattr__(self, "row_index", rows)

    @property
    def kind(self) -> Literal["provided"]:
        """The strategy's name in a support key."""
        return "provided"

    @property
    def n_stages(self) -> int:
        """The number of stages the arrays cover."""
        return len(self.alpha)


#: A representer strategy of :class:`cleverly.RieszTMLEMethod`.
Representer = AnalyticRepresenter | DirectRiesz | ProvidedRepresenter
