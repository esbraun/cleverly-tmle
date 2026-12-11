"""scikit-learn's logistic regression penalty under its two spellings.

scikit-learn 1.10 deprecates ``LogisticRegression(C=...)`` for ``alpha``, and
``LogisticRegressionCV(Cs=...)`` and its fitted ``C_`` for ``alphas`` and ``alpha_``. The new
strength multiplies the penalty where the old one divided the loss, so ``alpha = 1 / C`` gives
the same objective: ``C=numpy.inf`` is ``alpha=0``. scikit-learn's own docstring states that
``alpha=1/C`` gives the same results as the old ``C``.

The library builds its logistic learners through :func:`logistic_regression` and
:func:`logistic_regression_cv`, which pass the spelling the installed release reads, and it reads
a user's learner through :func:`inverse_penalty` and :func:`fitted_inverse_penalty`, which return
the old ``C`` whichever spelling the learner was given. Records, labels and penalty matrices keep
``C``, so they read the same on every release.
"""

from __future__ import annotations

import inspect
from typing import Any

import numpy as np
from numpy.typing import ArrayLike


def _accepts_alpha() -> bool:
    from sklearn.linear_model import LogisticRegression

    return "alpha" in inspect.signature(LogisticRegression).parameters


#: Whether the installed scikit-learn spells the logistic penalty ``alpha`` (1.10 and later).
ALPHA_PENALTY: bool = _accepts_alpha()


def _alpha(C: float) -> float:
    return 0.0 if np.isinf(C) else 1.0 / float(C)


def logistic_regression(*, C: float = 1.0, **params: Any) -> Any:
    """A ``LogisticRegression`` with inverse penalty strength ``C``, in the installed spelling.

    Parameters
    ----------
    C : float, default=1.0
        The inverse penalty strength; ``numpy.inf`` fits no penalty.
    **params
        Every other ``LogisticRegression`` parameter, passed through.

    Returns
    -------
    sklearn.linear_model.LogisticRegression
        The unfitted estimator, with ``alpha=1/C`` where the release reads ``alpha``.
    """
    from sklearn.linear_model import LogisticRegression

    if ALPHA_PENALTY:
        return LogisticRegression(alpha=_alpha(C), **params)
    return LogisticRegression(C=C, **params)


def logistic_regression_cv(*, Cs: ArrayLike, **params: Any) -> Any:
    """A ``LogisticRegressionCV`` over the inverse penalty grid ``Cs``, in the installed spelling.

    Parameters
    ----------
    Cs : array-like
        The inverse penalty strengths to search. The grid keeps its order, so ties between
        grid points break as they did under ``Cs``.
    **params
        Every other ``LogisticRegressionCV`` parameter, passed through.

    Returns
    -------
    sklearn.linear_model.LogisticRegressionCV
        The unfitted estimator, with ``alphas=1/Cs`` where the release reads ``alphas``.
    """
    from sklearn.linear_model import LogisticRegressionCV

    grid = np.asarray(Cs, dtype=float)
    if ALPHA_PENALTY:
        return LogisticRegressionCV(alphas=np.array([_alpha(c) for c in grid]), **params)
    return LogisticRegressionCV(Cs=grid, **params)


def inverse_penalty(params: dict[str, Any]) -> float:
    """The inverse penalty strength ``C`` of a ``LogisticRegression``'s ``get_params()``.

    A learner built with ``C`` (every release up to 1.13) reports that number; one built with
    ``alpha`` reports ``C="deprecated"`` on 1.10 and later, and its ``C`` is ``1 / alpha``.

    Parameters
    ----------
    params : dict
        The estimator's ``get_params(deep=False)``.

    Returns
    -------
    float
        ``C``, ``numpy.inf`` for an unpenalized fit.
    """
    C = params.get("C", 1.0)
    if not isinstance(C, str):
        return float(C)
    alpha = float(params.get("alpha", 1.0))
    return np.inf if alpha == 0.0 else 1.0 / alpha


def fitted_inverse_penalty(estimator: Any) -> float:
    """The inverse penalty strength a fitted ``LogisticRegressionCV`` selected.

    Parameters
    ----------
    estimator : sklearn.linear_model.LogisticRegressionCV
        The fitted estimator.

    Returns
    -------
    float
        Its chosen ``C`` (from ``alpha_`` on 1.10 and later, ``C_`` before).
    """
    if ALPHA_PENALTY and hasattr(estimator, "alpha_"):
        alpha = float(np.ravel(estimator.alpha_)[0])
        return np.inf if alpha == 0.0 else 1.0 / alpha
    return float(np.ravel(estimator.C_)[0])
