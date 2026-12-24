"""The representer strategies of the Riesz engine: analytic, direct and provided.

A strategy says where each stage's Riesz representer comes from. :class:`AnalyticRepresenter`
builds it from the fitted treatment, censoring and missingness mechanisms, as the shipped
clever covariate does. :class:`DirectRiesz` learns it by the minimum-distance Lasso of
Chernozhukov, Newey and Singh (2022, equation (3.7)) and fits no mechanism.
:class:`ProvidedRepresenter` takes arrays the caller computed. Each object validates its own
declaration at construction, before any learner.

The internal :class:`ComposedRepresenter` holds a fitted representer of one member as the
components of each stage, stored innermost first, and forms the products the targeting reads
(plan 2.1):

.. code-block:: text

    omega_observed[j] = prod(alpha[k], k = j..J-1)
    omega_plugin[j]   = alpha_star[j] * prod(alpha[k], k = j+1..J-1)

Only the current stage is evaluated at its intervention state; the outer stages keep the
observed state, so ``omega_plugin`` is not the product of every ``alpha_star``.

A representer declared ``cumulative`` holds the products themselves, as the longitudinal
adapter's bounded cumulative mechanism gives them (plan 3.4), and derives each stage factor
from them: ``alpha[j] = omega_observed[j] / omega_observed[j+1]`` where the outer product is
nonzero, and zero elsewhere.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, Literal

import numpy as np

from .._typing import FloatArray
from ..exceptions import DataError, MethodConfigurationError
from ..learners.crossfit import SplitPlan
from ._refusals import R_D2, R_P1

__all__ = [
    "AnalyticRepresenter",
    "Component",
    "ComposedRepresenter",
    "DirectRiesz",
    "ProvidedRepresenter",
    "Representer",
]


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
        Bare indicators crossed over all categorical history columns with declared levels
        can supply inference. Other user dictionaries withhold ordinary inference.
        A declared sieve stops at its basis limits, even when its size schedule grows.
        An integer fixes the requested size. A mapping uses the last key at or below
        the training count. A callable must return a deterministic nonnegative integer
        at every required count and may be called repeatedly. Zero selects the constant.
        The fit refuses a cross-validated size and dictionaries exceeding 4,096 columns
        at any stage before any learner (R-D4).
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

    Notes
    -----
    A dictionary with more columns than the member's cell has training rows adds a test of
    whether each penalty's problem has a minimizer
    (:class:`~cleverly.riesz.min_distance.Boundedness`): one ``p x p`` eigendecomposition per
    training set, about a second at ``p = 2,048``, and at most one linear program per training
    set under the theorem tuning, about 8 s there. The appendix tuning can solve one per pass.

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

    @property
    def support_tuning(self) -> Literal["theorem", "appendix", "user"]:
        """The tuning a support key names: ``"user"`` for a changed theorem tuning.

        The registered direct studies ran the theorem tuning at the defaults: ``penalty="cv"``,
        ``c2=0.1`` and ``inner_folds=5``. A theorem tuning with any of them set to another value
        keys as ``"user"``, so no row of the studied tuning covers it (X155-F4): a fixed penalty
        shrinks the representer and its standard error with no evidence that the interval
        covers.
        """
        if self.tuning == "theorem" and any(
            getattr(self, name) != default for name, default in _STUDIED_TUNING.items()
        ):
            return "user"
        return self.tuning

    def support_dictionary(self, kind: str) -> str:
        """The dictionary a support key names, given its :func:`dictionary_kind` ``kind``.

        A callable or mapping schedule keys as ``"declared_sieve"``. This records how
        the user specified the dictionary and makes no density claim. An integer size
        keys as ``"fixed"``. Only the default can match a study of ``"sieve"`` (X155-F4).

        Parameters
        ----------
        kind : str
            The dictionary kind, as :func:`dictionary_kind` gives it.

        Returns
        -------
        str
            The kind the support key names.
        """
        from ..bases import Sieve

        if isinstance(self.dictionary, Sieve) and (
            callable(self.dictionary.size) or isinstance(self.dictionary.size, tuple)
        ):
            return "declared_sieve"
        return kind


#: The theorem-tuning settings every registered direct study ran
#: (:attr:`DirectRiesz.support_tuning`).
_STUDIED_TUNING: dict[str, Any] = {"penalty": "cv", "c2": 0.1, "inner_folds": 5}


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


@dataclass(frozen=True)
class Component:
    """One factor of a stage representer, at the observed state and at the intervention states.

    Parameters
    ----------
    name : str
        What the factor is: ``"treatment"``, ``"observation"``, ``"censoring"``, or
        ``"direct"`` for a learned representer, which is one factor.
    observed : ndarray of shape (n,)
        The factor at each row's observed state.
    intervention : ndarray of shape (n, S)
        The factor at the state of each of the ``S`` terms of the stage map.

    Raises
    ------
    DataError
        When a shape is wrong or a value is not finite.
    """

    name: str
    observed: FloatArray
    intervention: FloatArray

    def __post_init__(self) -> None:
        observed = np.asarray(self.observed, dtype=float)
        intervention = np.asarray(self.intervention, dtype=float)
        if intervention.ndim == 1:
            intervention = intervention.reshape(-1, 1)
        if observed.ndim != 1 or intervention.ndim != 2 or len(intervention) != len(observed):
            raise DataError(
                f"component {self.name!r}: observed is (n,) and intervention (n, S); got "
                f"{observed.shape} and {intervention.shape}"
            )
        if not (np.all(np.isfinite(observed)) and np.all(np.isfinite(intervention))):
            raise DataError(f"component {self.name!r} holds a non-finite value")
        object.__setattr__(self, "observed", observed)
        object.__setattr__(self, "intervention", intervention)


@dataclass(frozen=True)
class ComposedRepresenter:
    """One member's fitted representer: the components of each stage, innermost first.

    Stage ``j``'s representer ``alpha[j]`` is the product of its components at the observed
    state and ``alpha_star[j]`` their product at each term's intervention state. The products
    the targeting reads are formed here and nowhere else.

    With ``cumulative`` the products are declared rather than formed: ``omega_observed`` and
    ``omega_plugin`` return the declared arrays, and the stage factors are derived from them.
    The components then record the factors the products were built from, which need not
    multiply to the derived factor where a bound on the cumulative product binds.

    Parameters
    ----------
    components : tuple of tuple of Component
        The components of each stored stage, innermost first.
    cumulative : tuple of tuple of ndarray, or None
        For each stored stage, innermost first, the declared pair ``(omega_observed, of shape
        (n,), omega_plugin, of shape (n, S))``; ``None`` forms the products from the
        components.

    Raises
    ------
    DataError
        When a stage has no component, a name repeats within a stage, the row counts
        differ, or a declared product has the wrong count, shape or a non-finite value.
    """

    components: tuple[tuple[Component, ...], ...]
    cumulative: tuple[tuple[FloatArray, FloatArray], ...] | None = None

    def __post_init__(self) -> None:
        stages = tuple(tuple(stage) for stage in self.components)
        if not stages or any(not stage for stage in stages):
            raise DataError("a composed representer has at least one component per stage")
        rows = {len(component.observed) for stage in stages for component in stage}
        if len(rows) != 1:
            raise DataError(f"the components of a composed representer differ in rows: {rows}")
        for index, stage in enumerate(stages):
            names = [component.name for component in stage]
            if len(set(names)) != len(names):
                raise DataError(f"stage {index}: component names repeat: {names}")
            terms = {component.intervention.shape[1] for component in stage}
            if len(terms) != 1:
                raise DataError(f"stage {index}: the components differ in terms: {terms}")
        object.__setattr__(self, "components", stages)
        if self.cumulative is not None:
            object.__setattr__(self, "cumulative", self._checked_cumulative(rows.pop()))

    def _checked_cumulative(self, n: int) -> tuple[tuple[FloatArray, FloatArray], ...]:
        assert self.cumulative is not None
        declared = tuple(self.cumulative)
        if len(declared) != len(self.components):
            raise DataError(
                f"a cumulative representer declares {len(declared)} products for "
                f"{len(self.components)} stages"
            )
        checked = []
        for index, (observed, plugin) in enumerate(declared):
            observed = np.asarray(observed, dtype=float)
            plugin = np.asarray(plugin, dtype=float)
            if plugin.ndim == 1:
                plugin = plugin.reshape(-1, 1)
            terms = self.components[index][0].intervention.shape[1]
            if observed.shape != (n,) or plugin.shape != (n, terms):
                raise DataError(
                    f"stage {index}: the declared products are (n,) and (n, {terms}); got "
                    f"{observed.shape} and {plugin.shape}"
                )
            if not (np.all(np.isfinite(observed)) and np.all(np.isfinite(plugin))):
                raise DataError(f"stage {index}: a declared product holds a non-finite value")
            checked.append((observed, plugin))
        return tuple(checked)

    @property
    def n_stages(self) -> int:
        """The number of stages ``J``."""
        return len(self.components)

    def _derived(self, stage: int, product: FloatArray) -> FloatArray:
        """A declared product over the outer stages' observed product, zero where that is zero."""
        assert self.cumulative is not None
        if stage == self.n_stages - 1:
            return product.copy()
        outer = self.cumulative[stage + 1][0]
        outer = outer if product.ndim == 1 else outer[:, None]
        safe = np.where(outer != 0.0, outer, 1.0)
        return np.where(outer != 0.0, product / safe, 0.0)

    def alpha(self, stage: int) -> FloatArray:
        """``alpha[j]``: the product of stage ``j``'s components at the observed state."""
        if self.cumulative is not None:
            return self._derived(stage, self.cumulative[stage][0])
        out = np.ones_like(self.components[stage][0].observed)
        for component in self.components[stage]:
            out = out * component.observed
        return out

    def alpha_star(self, stage: int) -> FloatArray:
        """``alpha_star[j]``, shape ``(n, S)``: the product at each term's intervention state."""
        if self.cumulative is not None:
            return self._derived(stage, self.cumulative[stage][1])
        out = np.ones_like(self.components[stage][0].intervention)
        for component in self.components[stage]:
            out = out * component.intervention
        return out

    def _outer(self, stage: int) -> FloatArray:
        """``prod(alpha[k], k = j+1..J-1)``, the outer stages at the observed state."""
        out = np.ones_like(self.components[stage][0].observed)
        for outer in range(stage + 1, self.n_stages):
            out = out * self.alpha(outer)
        return out

    def omega_observed(self, stage: int) -> FloatArray:
        """``omega_observed[j] = prod(alpha[k], k = j..J-1)``, the residual's weight."""
        if self.cumulative is not None:
            return self.cumulative[stage][0]
        return self.alpha(stage) * self._outer(stage)

    def omega_plugin(self, stage: int) -> FloatArray:
        """``omega_plugin[j] = alpha_star[j] * prod(alpha[k], k = j+1..J-1)``, shape ``(n, S)``."""
        if self.cumulative is not None:
            return self.cumulative[stage][1]
        return self.alpha_star(stage) * self._outer(stage)[:, None]
