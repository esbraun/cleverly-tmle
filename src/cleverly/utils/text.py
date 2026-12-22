"""Plain-text rendering for the report objects.

Every ``summary()`` in the package is a title, a rule, one or more tables and a verdict,
rendered without pulling in a dataframe dependency -- a summary has to work whether or not
the caller installed pandas.

These lived in :mod:`cleverly.estimators.base` and were imported *upward* from there by
:mod:`cleverly.validation`, :mod:`cleverly.sensitivity` and :mod:`cleverly.longitudinal`,
which is backwards: a fixed-width table knows nothing about an estimator.  One consequence
was visible -- :mod:`cleverly.interventions` hand-rolled its own column widths rather than
import from ``estimators``, and drifted, since a hand-aligned table does not widen when a
regime's label does.
"""

from __future__ import annotations

import numpy as np

__all__ = [
    "distinct_texts",
    "format_draw",
    "format_negligible",
    "format_pvalue",
    "format_within",
]


def format_negligible(
    value: float,
    reference: float,
    *,
    digits: int,
    fraction: float = 1e-5,
) -> str:
    """Format a diagnostic value, displaying negligible floating residue as zero.

    The raw report frames retain ``value``. Summaries suppress only values at least five
    orders below the tolerance that gives them meaning. This keeps executed documentation
    stable across equivalent BLAS and interpreter arithmetic without hiding a diagnostic
    movement near its decision boundary.
    """
    if not np.isfinite(value):
        return "-"
    displayed = value
    if np.isfinite(reference) and reference > 0 and abs(value) < reference * fraction:
        displayed = 0.0
    return f"{displayed:.{digits}e}"


def format_within(value: float, bound: float, *, digits: int) -> str:
    """Format a residual that has meaning only against its bound.

    A residual at or below ``bound`` prints as ``< bound``, because its own digits are
    floating-point residue that changes between machines.  A residual above ``bound``
    prints in full, because it is the finding.  The raw report frames retain ``value``.
    """
    if not np.isfinite(value):
        return "-"
    if np.isfinite(bound) and bound > 0 and abs(value) <= bound:
        return f"< {bound:.{digits}e}"
    return f"{value:.{digits}e}"


def format_draw(reported: int, total: int) -> str:
    """Name the cross-fitting draw a report describes.

    A repeated fit retains method-specific artifacts for one draw only, so several reports
    have to say which one.  The sentence was written out by hand in
    :mod:`cleverly.validation.nuisance`, :mod:`cleverly.assessment` and
    :mod:`cleverly.sensitivity.positivity`, which is how one of them starts saying
    something the others do not.  It lives here rather than beside
    :data:`~cleverly.data.weighting.REPORTED_DRAW` because it renders text and reads no
    weight: all three callers already import this module, and none of them would import
    ``data.weighting`` for a string.

    The zero-padded spelling in :func:`~cleverly.data.weighting.format_score_load` is
    deliberately not this one.  That function serves the score-load rows, whose ``cell``
    style is a fixed-width table column, and it pads every one of its three styles so a
    row and the sentence describing it agree.  These callers have no table cell to align,
    so they read as the prose they are.

    Parameters
    ----------
    reported : int
        One-based draw the report describes.
    total : int
        Draws the fit combined.

    Returns
    -------
    str
        The phrase ``"draw R of N"``, ready to embed in a sentence.
    """
    return f"draw {reported} of {total}"


def format_pvalue(pvalue: float) -> str:
    """A p-value at the precision a report shows, with a floor rather than ``0.0000``."""
    if not np.isfinite(pvalue):
        return "nan"
    if pvalue < 1e-4:
        return "<1e-4"
    return f"{pvalue:.4f}"


def distinct_texts(*values: float, spec: str = ".4g") -> tuple[str, ...]:
    """Format numbers that a sentence compares, so that unequal numbers read as different.

    Every value takes ``spec``. When two unequal values then share a text, every value takes
    one common ``g`` precision instead: the smallest, no lower than the digits already shown,
    at which all unequal pairs differ. One precision for every value keeps their order, so a
    printed "a, above b" is true whenever ``a > b``.

    Parameters
    ----------
    *values : float
        The numbers the sentence compares, such as a setting and the limit it failed.
    spec : str, default ".4g"
        The format of the ordinary case.

    Returns
    -------
    tuple of str
        One text per value, in order.

    Examples
    --------
    >>> from cleverly.utils.text import distinct_texts
    >>> distinct_texts(0.3, 0.01)
    ('0.3', '0.01')
    >>> distinct_texts(0.010001, 0.01)
    ('0.010001', '0.01')
    """
    numbers = [float(value) for value in values]
    distinct = len(set(numbers))
    texts = [format(value, spec) for value in numbers]
    if len(set(texts)) >= distinct:
        return tuple(texts)
    digits = max(
        len("".join(c for c in text.split("e")[0] if c.isdigit()).lstrip("0")) for text in texts
    )
    for precision in range(max(digits, 1), 18):
        texts = [format(value, f".{precision}g") for value in numbers]
        if len(set(texts)) == distinct:
            break
    return tuple(texts)
