"""The core-seconds one fit of a default-library candidate costs, by rows and design shape.

:func:`cleverly.learners.library.default_library` is the only learner code whose cost the
package states: a learner the user passes is the user's, and nothing here prices it.  Each
member's single-thread CPU time has a form shaped by its algorithm (X138 plan A1 rev 7,
cleverly-beta-plans ``rows/X138/``): gradient boosting a fixed cost plus a cost per column
class, the forest a per-class tree cost with a width penalty, and the lasso its solver's
work in rows times columns.  Each current price was fitted per (member, task) on the p02c grid
and its literal emitted by ``p03c_fit.py``.  The lasso's own cross-validation is part of
its member's cost.  Prediction time is left out.

**The gate.** Every priced pair is within 1.5x of CPU seconds measured interleaved with
the calibration fits on the calibration machine, on each untouched sealed design.  A pair
that misses ships unpriced: :data:`COSTS` has no entry for it, and the stated cost says
the member is not priced and why.  The rev 5 gate (``p03b-results.txt``) failed for 5 of 6
pairs; that failure stays on record.
Boosting passed for classification and regression at one and two threads. Lasso
classification passed at one thread with at least four rarer-class events per column
in an inner training fold (0.8 times training rows times minority share, divided by width).

**Column classes.** A design column is binary (at most 2 distinct values), coded (3 to
32), mid (33 to :data:`MAX_BINS`) or dense (more than :data:`MAX_BINS`, gradient boosting's
binning cut).  Distinct values are counted on the full design, while boosting bins the
fold-training rows: a column with 256 to about 320 integer levels can show 255 or fewer in a
fold, so it is overpriced, by at most 5/6 of that column's floor. The lasso pools mid with dense.
The unpriced A2 forest form treats them separately.

A stated cost is an estimate for planning, not a measurement: :data:`SPREAD` widens the point
estimate by the calibration's tolerance (a factor of 1.5) times a declared factor of 2 for
other hardware and machine state, which no run has measured; p02b saw a state factor of up
to about 1.5 on the calibration machine itself.
Calibration used one AMD EPYC 9B14 machine with one thread per core. No second session
was measured, so the between-session factor is unknown.
"""

from __future__ import annotations

import itertools
import math
from dataclasses import dataclass, field
from typing import Any

#: The default library's members, by the names :func:`default_library` gives them.
DEFAULT_MEMBERS: tuple[str, ...] = ("hist_gradient_boosting", "random_forest", "lasso")

#: The factor a stated range spans on each side of its point estimate.
SPREAD = 3.0

#: The most training rows the calibration reached; a fit above it is not priced.
CALIBRATED_ROWS = 90_000

#: The widest design and the fewest training rows the calibration grid reached; a fit
#: outside is priced by extrapolation, and the record says so.
CALIBRATED_WIDTH = 355
CALIBRATED_MIN_ROWS = 500

#: A design's columns by class: ``(binary, coded, mid, dense)``; a mean over designs can be
#: fractional.
Shape = tuple[float, float, float, float]

#: The most distinct values of a coded column.
CODED_MAX = 32

#: Gradient boosting's binning cut, ``HistGradientBoostingClassifier().max_bins``: a column
#: with more distinct values is dense.  A unit test ties the two.
MAX_BINS = 255

#: The prefix of a column whose distinct values can settle it as dense unread.
PREFIX = 1024

#: The epochs of the lasso classifier's slowest fit: 2000 iterations over 8 x 5 folds of
#: 0.8 n and the refit, the ``66000`` of :meth:`LassoLogistic.bound`.
CEILING_EPOCHS = 66_000


def column_class(column: Any) -> int:
    """The class of one design column: 0 binary, 1 coded, 2 mid, 3 dense.

    Parameters
    ----------
    column : array-like
        One column's values.

    Returns
    -------
    int
        The index into :data:`Shape`.
    """
    import numpy as np

    values = np.asarray(column).ravel()
    # A prefix with more than MAX_BINS distinct values settles the class without the rest.
    if values.size > PREFIX and np.unique(values[:PREFIX]).size > MAX_BINS:
        return 3
    distinct = np.unique(values).size
    if distinct <= 2:
        return 0
    if distinct <= CODED_MAX:
        return 1
    return 2 if distinct <= MAX_BINS else 3


def design_shape(x: Any) -> Shape:
    """The ``(binary, coded, mid, dense)`` column counts of a design matrix.

    Parameters
    ----------
    x : array-like of shape (n, p)
        The design.

    Returns
    -------
    Shape
        The counts.
    """
    import numpy as np

    array = np.asarray(x)
    if array.ndim == 1:
        array = array[:, None]
    counts = [0.0, 0.0, 0.0, 0.0]
    for j in range(array.shape[1]):
        counts[column_class(array[:, j])] += 1.0
    return counts[0], counts[1], counts[2], counts[3]


def add_shapes(*shapes: Shape) -> Shape:
    """The column counts of designs stacked side by side."""
    return (
        sum(s[0] for s in shapes),
        sum(s[1] for s in shapes),
        sum(s[2] for s in shapes),
        sum(s[3] for s in shapes),
    )


def _width(shape: Shape) -> float:
    return float(sum(shape))


@dataclass(frozen=True)
class NotPriced:
    """Why a fit has no price, and the most it can cost when that is bounded.

    Parameters
    ----------
    reason : str
        The reason, as a clause that follows "not priced".
    ceiling : float or None, default=None
        The most CPU seconds the fit can take, or ``None`` when nothing bounds it.
    """

    reason: str
    ceiling: float | None = None


@dataclass(frozen=True)
class Boosting:
    """Form H: ``f0 + f1 n + sum_j w_j (a_j + b_j n)`` over binary, coded, mid and dense.

    Parameters
    ----------
    f0 : float
        The fixed cost.
    f1 : float
        The fixed cost per row.
    a : tuple of float
        Per class, one column's cost (``a_dense`` carries the weighted-percentile floor).
    b : tuple of float
        Per class, one column's cost per row (the histogram and binning scans).
    """

    f0: float
    f1: float
    a: tuple[float, float, float, float]
    b: tuple[float, float, float, float]

    def seconds(self, rows: float, shape: Shape, prevalence: float = 0.5) -> float:
        """Single-thread CPU seconds at ``rows`` and ``shape``."""
        return self.f0 + self.f1 * rows + sum(self.components(rows, shape)[1:])

    def components(self, rows: float, shape: Shape) -> tuple[float, ...]:
        """The fixed term and each class's term, which sum to :meth:`seconds`."""
        return (
            self.f0 + self.f1 * rows,
            *(w * (a + b * rows) for w, a, b in zip(shape, self.a, self.b, strict=True)),
        )

    def refusal(self, rows: float, shape: Shape, prevalence: float) -> NotPriced | None:
        """Gradient boosting is priced at every shape and prevalence."""
        return None


@dataclass(frozen=True)
class Forest:
    """``f0 + f1 n + p^(beta - 1) sum_j w_j a_j r_j(n)`` over binary, coded, mid and dense.

    ``r = "power"``: ``r_j = n^e_j``; ``r = "log"``: ``r_j = n log2(n / 10)^e_j``, read at 20
    rows below 20 (the grid's fewest is in the hundreds).

    Parameters
    ----------
    f0 : float
        The fixed cost.
    f1 : float
        The fixed cost per row.
    beta : float
        The width exponent (below 1, wider designs cost less per column).
    a : tuple of float
        Per class, one column's coefficient.
    r : {"power", "log"}
        The rows term.
    e : tuple of float
        Per class, the rows term's exponent.
    u : float, default=0
        Dense width interaction with log prevalence balance.
    """

    f0: float
    f1: float
    beta: float
    a: tuple[float, float, float, float]
    r: str
    e: tuple[float, float, float, float]
    u: float = 0.0

    def seconds(self, rows: float, shape: Shape, prevalence: float = 0.5) -> float:
        """Single-thread CPU seconds at ``rows`` and ``shape``."""
        b, c, m, d = shape
        p = _width(shape)
        tot = 0.0
        q = max(0.0784, 4 * prevalence * (1 - prevalence))
        dense = d * (1 - self.u * math.sqrt(d / 106) * math.log(q))
        for w, a, e in zip((b, c, m, dense), self.a, self.e, strict=True):
            if w:
                power = rows**e
                logged = rows * math.log2(max(rows, 20.0) / 10) ** e
                tot += w * a * (power if self.r == "power" else logged)
        return self.f0 + self.f1 * rows + p ** (self.beta - 1) * tot

    def refusal(self, rows: float, shape: Shape, prevalence: float) -> NotPriced | None:
        """Refuse empty designs before evaluating width powers."""
        if rows <= 0 or _width(shape) <= 0:
            return NotPriced("no training rows or columns")
        return None


#: The clause a lasso classification fit below ``v0`` is refused with.  [p03c fills: by
#: witness (d), "outside the validated domain" stays unless LC1 misses the below-v0 bracket,
#: when the docs may also say the cost is unpredictable there.]
BELOW_V0 = "outside the validated domain"


@dataclass(frozen=True)
class LassoLogistic:
    """``f0 + f1 n + c n p + ch n p / v``, ``v = 0.8 n min(pi, 1 - pi) / p``, for ``v >= v0``.

    LC1 has ``ch = 0``; LC5 (``c n p (1 + h / v)``) has ``f0 = f1 = 0`` and ``ch = c h``.

    Parameters
    ----------
    f0 : float
        The fixed cost.
    f1 : float
        The fixed cost per row.
    c : float
        The cost per row and column.
    ch : float
        The cost per row and column, over ``v``.
    v0 : float
        The fewest events per column priced.
    ceiling : tuple of float or None, default=None
        ``(c_max, u_max)``: the bound :meth:`bound` below ``v0``, or ``None`` when the grid
        check on it failed.
    """

    f0: float
    f1: float
    c: float
    ch: float
    v0: float
    ceiling: tuple[float, float] | None = None

    @staticmethod
    def v(rows: float, shape: Shape, prevalence: float) -> float:
        """Events per column: ``0.8 n min(pi, 1 - pi) / p``."""
        return 0.8 * rows * min(prevalence, 1 - prevalence) / _width(shape)

    def seconds(self, rows: float, shape: Shape, prevalence: float = 0.5) -> float:
        """Single-thread CPU seconds at ``rows``, ``shape`` and ``prevalence``."""
        p = _width(shape)
        out = self.f0 + self.f1 * rows + self.c * rows * p
        if self.ch:
            out += self.ch * rows * p / self.v(rows, shape, prevalence)
        return out

    def bound(self, rows: float, shape: Shape) -> float | None:
        """The most CPU seconds a fit can take, ``(66000 c_max + u_max) n p``, or ``None``."""
        if self.ceiling is None:
            return None
        return (CEILING_EPOCHS * self.ceiling[0] + self.ceiling[1]) * rows * _width(shape)

    def refusal(self, rows: float, shape: Shape, prevalence: float) -> NotPriced | None:
        """Below ``v0``: not priced, with :meth:`bound` as the ceiling."""
        if self.v(rows, shape, prevalence) >= self.v0:
            return None
        return NotPriced(
            f"its fits have fewer than {self.v0:g} training events of the rarer class per "
            f"column, {BELOW_V0}",
            self.bound(rows, shape),
        )


@dataclass(frozen=True)
class LassoLinear:
    """``f0 + n (a + b p + g p^2) + d p^2 + e p(p + binary) / (kappa - 1)``, ``kappa = 0.8 n / p``.

    Binary share proxies one-hot collinearity.

    Parameters
    ----------
    f0 : float
        The fixed cost.
    a : float
        The cost per row.
    b : float
        The cost per row and column.
    g : float
        The cost per row and squared column.
    d : float
        The cost per squared column.
    e : float
        The cost per width times width plus binary count over ``kappa - 1``.
    kappa_min : float
        The smallest ``kappa`` priced.
    """

    f0: float
    a: float
    b: float
    g: float
    d: float
    e: float
    kappa_min: float

    def seconds(self, rows: float, shape: Shape, prevalence: float = 0.5) -> float:
        """Single-thread CPU seconds at ``rows`` and ``shape``."""
        p = _width(shape)
        out = self.f0 + rows * (self.a + self.b * p + self.g * p * p) + self.d * p * p
        if self.e:
            out += self.e * p * (p + shape[0]) / (0.8 * rows / p - 1)
        return out

    def refusal(self, rows: float, shape: Shape, prevalence: float) -> NotPriced | None:
        """Below ``kappa_min``: refused, naming the training rows per column."""
        if rows <= 0 or _width(shape) <= 0:
            return NotPriced("no training rows or columns")
        if 0.8 * rows / _width(shape) >= self.kappa_min:
            return None
        return NotPriced(
            f"fewer than {self.kappa_min / 0.8:g} training rows per column,"
            " outside the priced range"
        )


@dataclass(frozen=True)
class Delta:
    """Boosting's thread term ``g0 + sum_j w_j (u_j + t_j n)``, added to the one-thread price.

    Parameters
    ----------
    g0 : float
        The fixed term.
    u : tuple of float
        Per class, one column's term.
    t : tuple of float
        Per class, one column's term per row.
    """

    g0: float
    u: tuple[float, float, float, float]
    t: tuple[float, float, float, float]

    def seconds(self, rows: float, shape: Shape) -> float:
        """The seconds added at ``rows`` and ``shape``."""
        return self.g0 + sum(
            w * (u + t * rows) for w, u, t in zip(shape, self.u, self.t, strict=True)
        )


@dataclass(frozen=True)
class Relative:
    """Boosting on the laptop's ``k > 4``: ``sum_j (1 + rho_j) C_j`` over the H components.

    Parameters
    ----------
    rho0 : float
        The fixed component's relative overhead.
    rho : tuple of float
        Per class, the relative overhead.
    """

    rho0: float
    rho: tuple[float, float, float, float]


#: ``(rows, factor)`` points of a thread factor, interpolated in ``log rows`` and held flat
#: outside the points.
Factor = tuple[tuple[float, float], ...]


def _interp(points: Factor, rows: float) -> float:
    if len(points) == 1 or rows <= points[0][0]:
        return points[0][1]
    if rows >= points[-1][0]:
        return points[-1][1]
    for (r0, f0), (r1, f1) in itertools.pairwise(points):
        if rows <= r1:
            t = (math.log(rows) - math.log(r0)) / (math.log(r1) - math.log(r0))
            return math.exp((1 - t) * math.log(f0) + t * math.log(f1))
    return points[-1][1]  # pragma: no cover - the loop returns


Form = Boosting | Forest | LassoLogistic | LassoLinear


@dataclass(frozen=True)
class MemberCost:
    """One member's price: the one-thread form times ``(4 pi (1 - pi))^h``, and thread terms.

    At ``k`` threads, gradient boosting adds ``cpu_delta[k]`` and ``wall_delta[k]`` (or
    applies the laptop's ``*_relative[k]``); the forest keeps its CPU and has wall
    ``max(s_1 / k, w0 + w1 p)``; the lasso classifier scales by the ``(rows, factor)``
    points; the lasso regressor adds ``*_offset[k]``.

    Parameters
    ----------
    cpu : Boosting, Forest, LassoLogistic or LassoLinear
        The one-thread form.
    h : float, default=0.0
        The prevalence exponent.
    cpu_delta : dict, default={}
        ``k -> Delta`` of CPU seconds.
    wall_delta : dict, default={}
        ``k -> Delta`` of wall seconds.
    cpu_relative : dict, default={}
        ``k -> Relative`` of CPU seconds.
    wall_relative : dict, default={}
        ``k -> Relative`` of wall seconds.
    wall_floor : dict, default={}
        ``k -> (w0, w1)``: the wall time's floor ``w0 + w1 p``.
    cpu_factor : dict, default={}
        ``k -> Factor`` over the one-thread CPU seconds.
    wall_factor : dict, default={}
        ``k -> Factor`` of wall over the one-thread CPU seconds.
    cpu_offset : dict, default={}
        ``k -> seconds`` added to the one-thread CPU seconds.
    wall_offset : dict, default={}
        ``k -> seconds`` added to the one-thread seconds for wall.
    """

    cpu: Form
    h: float = 0.0
    cpu_delta: dict[int, Delta] = field(default_factory=dict)
    wall_delta: dict[int, Delta] = field(default_factory=dict)
    cpu_relative: dict[int, Relative] = field(default_factory=dict)
    wall_relative: dict[int, Relative] = field(default_factory=dict)
    wall_floor: dict[int, tuple[float, float]] = field(default_factory=dict)
    cpu_factor: dict[int, Factor] = field(default_factory=dict)
    wall_factor: dict[int, Factor] = field(default_factory=dict)
    cpu_offset: dict[int, float] = field(default_factory=dict)
    wall_offset: dict[int, float] = field(default_factory=dict)

    @property
    def thread_counts(self) -> tuple[int, ...]:
        """The thread counts with a model, ascending."""
        return tuple(
            sorted(
                {
                    1,
                    *self.cpu_delta,
                    *self.cpu_relative,
                    *self.wall_floor,
                    *self.cpu_factor,
                    *self.cpu_offset,
                }
            )
        )

    def one(self, rows: float, shape: Shape, prevalence: float = 0.5) -> float:
        """Single-thread CPU seconds, the prevalence multiplier included."""
        s = self.cpu.seconds(rows, shape, prevalence)
        if self.h:
            q = 4 * prevalence * (1 - prevalence)
            s *= (max(0.0784, q) if isinstance(self.cpu, Forest) else q) ** self.h
        return s

    def seconds(
        self, rows: float, shape: Shape, threads: int = 1, prevalence: float = 0.5
    ) -> tuple[float, float]:
        """The CPU and wall seconds of one fit at a thread count with a model.

        Parameters
        ----------
        rows : float
            Training rows.
        shape : Shape
            Design columns by class.
        threads : int, default=1
            The fit's native threads: one of :attr:`thread_counts`.
        prevalence : float, default=0.5
            The share of ones in a binary target; 0.5 for any other target.

        Returns
        -------
        tuple of float
            ``(cpu, wall)``.

        Raises
        ------
        KeyError
            When ``threads`` has no model (:meth:`price` interpolates and extrapolates).
        """
        k = int(threads)
        s1 = self.one(rows, shape, prevalence)
        if k == 1:
            return s1, s1
        if k in self.cpu_delta:
            return (
                s1 + self.cpu_delta[k].seconds(rows, shape),
                s1 + self.wall_delta[k].seconds(rows, shape),
            )
        if k in self.cpu_relative:
            comps = self.cpu.components(rows, shape)  # type: ignore[union-attr]
            scale = s1 / sum(comps)

            def rel(r: Relative) -> float:
                return scale * sum(
                    (1 + q) * c for q, c in zip((r.rho0, *r.rho), comps, strict=True)
                )

            return rel(self.cpu_relative[k]), rel(self.wall_relative[k])
        if k in self.wall_floor:
            w0, w1 = self.wall_floor[k]
            return s1, max(s1 / k, w0 + w1 * _width(shape))
        if k in self.cpu_factor:
            return (s1 * _interp(self.cpu_factor[k], rows), s1 * _interp(self.wall_factor[k], rows))
        if k in self.cpu_offset:
            return s1 + self.cpu_offset[k], s1 + self.wall_offset[k]
        raise KeyError(f"no model at {k} threads")

    def price(
        self, rows: float, shape: Shape, threads: int = 1, prevalence: float = 0.5
    ) -> tuple[float, float, bool]:
        """The CPU and wall seconds of one fit at any thread count.

        Between modelled counts the log seconds are interpolated in ``log k``; above the
        largest, CPU and wall both stay at the largest's and the price is flagged. Extra
        threads can use more CPU time than this estimate allows.

        Parameters
        ----------
        rows : float
            Training rows.
        shape : Shape
            Design columns by class.
        threads : int, default=1
            The fit's native threads.
        prevalence : float, default=0.5
            The share of ones in a binary target; 0.5 for any other target.

        Returns
        -------
        tuple
            ``(cpu, wall, beyond)``: seconds, and whether ``threads`` is above every thread
            count with a model.
        """
        k = max(1, int(threads))
        counts = self.thread_counts
        if k in counts:
            return (*self.seconds(rows, shape, k, prevalence), False)
        top = counts[-1]
        if k > top:
            return (*self.seconds(rows, shape, top, prevalence), True)
        lo = max(c for c in counts if c < k)
        hi = min(c for c in counts if c > k)
        t = (math.log(k) - math.log(lo)) / (math.log(hi) - math.log(lo))
        below = self.seconds(rows, shape, lo, prevalence)
        above = self.seconds(rows, shape, hi, prevalence)
        cpu, wall = (
            math.exp((1 - t) * math.log(a) + t * math.log(b))
            for a, b in zip(below, above, strict=True)
        )
        return cpu, wall, False

    def screened(
        self, rows: float, shape: Shape, threads: int = 1, prevalence: float = 0.5
    ) -> tuple[float, float, bool]:
        """The most a screen of a ``shape`` design can cost, over designs no wider per class.

        Forms H, LC and LR grow in every class count, so the full design is the maximum.  The
        forest with ``beta < 1`` takes the maximum over the non-empty corners of its four
        classes.

        Returns
        -------
        tuple
            As :meth:`price`, at the costliest design by CPU.
        """
        if not isinstance(self.cpu, Forest) or self.cpu.beta >= 1:
            return self.price(rows, shape, threads, prevalence)
        b, c, m, d = shape
        corners = (
            (i, j, k, l)
            for i in (0.0, b)
            for j in (0.0, c)
            for k in (0.0, m)
            for l in (0.0, d)
            if i + j + k + l > 0
        )
        return max(
            ((self.price(rows, x, threads, prevalence), x) for x in corners),
            key=lambda t: (t[0][0], t[0][1], t[1]),
        )[0]


#: (member, task) -> its model, fitted on the X138 p02c calibration grid by ``p03c_fit.py``
#: and accepted on the sealed designs (the module docstring's gate).  A pair missing here is
#: not priced, for the reason :data:`UNPRICED` gives.
COSTS: dict[tuple[str, str], MemberCost] = {
    ("hist_gradient_boosting", "classification"): MemberCost(
        cpu=Boosting(
            f0=0.09688543,
            f1=4.238306e-06,
            a=(0.0009196025, 0.001650424, 0.001650424, 0.03193083),
            b=(1.176312e-06, 6.2481e-07, 6.2481e-07, 3.221855e-06),
        ),
        cpu_delta={
            2: Delta(
                g0=0.138746,
                u=(0.0001369446, 0.0001326676, 0.0001326676, 0.02426568),
                t=(7.986434e-08, 3.995257e-08, 3.995257e-08, 6.125487e-08),
            )
        },
        wall_delta={
            2: Delta(
                g0=4.248354e-18,
                u=(4.248354e-18, 4.248354e-18, 4.248354e-18, 0.005169071),
                t=(4.248354e-18, 4.248354e-18, 4.248354e-18, 4.248354e-18),
            )
        },
    ),
    ("lasso", "classification"): MemberCost(
        cpu=LassoLogistic(
            f0=0.05947593, f1=8.421326e-06, c=2.842969e-06, ch=0.0, v0=4.0, ceiling=None
        )
    ),
    ("hist_gradient_boosting", "regression"): MemberCost(
        cpu=Boosting(
            f0=0.09697937,
            f1=3.673683e-06,
            a=(0.000814043, 0.001577646, 0.001577646, 0.03154356),
            b=(1.302007e-06, 6.899201e-07, 6.899201e-07, 3.327173e-06),
        ),
        cpu_delta={
            2: Delta(
                g0=0.1396921,
                u=(5.977545e-05, 0.0001343452, 0.0001343452, 0.02462613),
                t=(1.059828e-07, 3.883874e-08, 3.883874e-08, 6.276597e-08),
            )
        },
        wall_delta={
            2: Delta(
                g0=4.248354e-18,
                u=(4.248354e-18, 4.248354e-18, 4.248354e-18, 0.005468449),
                t=(4.248354e-18, 4.248354e-18, 4.248354e-18, 4.248354e-18),
            )
        },
    ),
}

#: Why a (member, task) missing from :data:`COSTS` is not priced, as a clause after "not
#: priced".
_MISS = "the model predicted more than 1.5 times the measured CPU time on a test design"
UNPRICED: dict[tuple[str, str], str] = {
    ("random_forest", "classification"): _MISS,
    ("random_forest", "regression"): _MISS,
    ("lasso", "regression"): _MISS,
}

#: The reason of a missing pair :data:`UNPRICED` does not name.
NO_MODEL = "no cost model for it passed the calibration gate"


def fit_seconds(
    member: str,
    task: str,
    rows: float,
    shape: Shape,
    *,
    threads: int = 1,
    prevalence: float = 0.5,
    screened: bool = False,
) -> tuple[float, float, bool] | NotPriced:
    """The modelled CPU and wall seconds of one fit, or why it has no price.

    A fit is refused, in this order, when its pair has no model, when it trains on more than
    :data:`CALIBRATED_ROWS` rows, and when its form refuses ``shape`` (the lasso below its
    priced domain).  The domain checks use the column count, so the widest shape a fit is priced
    at decides its refusal.

    Parameters
    ----------
    member : str
        The default-library member's name.
    task : {"classification", "regression"}
        The fit's task.
    rows : float
        Training rows.
    shape : Shape
        Design columns by class.
    threads : int, default=1
        The fit's native threads.
    prevalence : float, default=0.5
        The share of ones in a binary target.
    screened : bool, default=False
        Price the costliest design a screen of ``shape`` can keep (:meth:`MemberCost.screened`).

    Returns
    -------
    tuple or NotPriced
        ``(cpu, wall, beyond threads)``, or the refusal.
    """
    model = COSTS.get((member, task))
    if model is None:
        return NotPriced(UNPRICED.get((member, task), NO_MODEL))
    if rows > CALIBRATED_ROWS:
        return NotPriced(
            f"its fits train on more than {CALIBRATED_ROWS:,} rows, beyond the rows the cost "
            "model was measured at"
        )
    refused = model.cpu.refusal(rows, shape, prevalence)
    if refused is not None:
        return refused
    price = model.screened if screened else model.price
    return price(rows, shape, threads, prevalence)


#: How the stated cost reads each default-library member.
MEMBER_WORDS: dict[str, str] = {
    "hist_gradient_boosting": "histogram gradient boosting",
    "random_forest": "random forest",
    "lasso": "lasso",
}


def duration_text(hours: float) -> str:
    """A duration in plain words: minutes under an hour, else hours, else days.

    Parameters
    ----------
    hours : float
        The duration.

    Returns
    -------
    str
        Such as ``"40 minutes"``, ``"3.2 hours"`` or ``"2.5 days"``.
    """
    if hours * 60 < 0.5:
        return "under 1 minute"
    if hours < 1.0:
        minutes = max(1, round(hours * 60))
        return f"{minutes} minute{'s' if minutes > 1 else ''}"
    if hours < 48.0:
        text = f"{hours:.2g}" if hours < 10.0 else f"{hours:.0f}"
        return f"{text} hour{'' if text == '1' else 's'}"
    return f"{hours / 24.0:.2g} days" if hours < 240.0 else f"{hours / 24.0:.0f} days"


def _figure(hours: float) -> str:
    """Hours as two significant figures of core-minutes under an hour, else core-hours."""
    scale, unit = (60.0, "core-minutes") if hours < 1.0 else (1.0, "core-hours")
    return f"{float(f'{hours * scale:.2g}'):g} {unit}"


def not_priced_notes(plan: Any) -> tuple[str, ...]:
    """What the price leaves out, why, and how to budget the missing work.

    Parameters
    ----------
    plan : PlannedFits
        The record.

    Returns
    -------
    tuple of str
        Such as ``"Lasso (classification) is not priced on 120 candidate fits: its fits have
        fewer than 3 training events ...; the solver can take up to 2.1 core-hours on them."``
    """
    notes = []
    for item in plan.unpriced_members:
        text = (
            f"{MEMBER_WORDS.get(item.member, item.member).capitalize()} ({item.task}) is not "
            f"priced on {item.fits:,} candidate fit{'s' if item.fits != 1 else ''}: "
            f"{item.reason}"
        )
        if item.ceiling is not None:
            text += f"; the solver can take up to {_figure(item.ceiling / 3600.0)} on them"
        notes.append(text + ".")
    others = plan.unpriced_fits - sum(item.fits for item in plan.unpriced_members)
    if others:
        notes.append(f"{others:,} default-library candidate fits have no price and are left out.")
    if any(item.member == "random_forest" for item in plan.unpriced_members):
        notes.append(
            "The missing forest can take most of the time. A smaller library without it can "
            "save time but may change the estimate."
        )
    notes.append(
        "Predictions and learners you supply outside the default library are excluded. "
        "Time a representative fit before budgeting the full run."
    )
    return tuple(notes)


def suppressed_text(plan: Any) -> str:
    """The sentence that stands for a total withheld because gradient boosting is not priced.

    Parameters
    ----------
    plan : PlannedFits
        A record whose :attr:`~cleverly.PlannedFits.total_suppressed` is set.

    Returns
    -------
    str
        The sentence, with the priced members' share when there is one.
    """
    text = "No total is stated because histogram gradient boosting is not priced."
    if plan.default_core_hours is not None:
        text += (
            f" The other members' {plan.priced_fits:,} priced fits alone are estimated at "
            f"{core_hours_text(*plan.default_core_hours)}."
        )
    return text


def core_hours_text(point: float, low: float, high: float) -> str:
    """A CPU-time estimate and its range in one unit (``"about 12 core-hours (4 to 36)"``).

    Parameters
    ----------
    point : float
        The point estimate in CPU hours.
    low : float
        The low end of its range.
    high : float
        The high end of its range.

    Returns
    -------
    str
        Core-minutes when the point is under an hour, else core-hours, two significant figures;
        ``"under 1 core-minute"`` below that.
    """
    if point * 60.0 < 1.0:
        return "under 1 core-minute"
    scale, unit = (60.0, "core-minutes") if point < 1.0 else (1.0, "core-hours")

    def fig(value: float) -> str:
        return f"{float(f'{value * scale:.2g}'):g}"

    return f"about {fig(point)} {unit} ({fig(low)} to {fig(high)})"


def extrapolation_notes(plan: Any) -> tuple[str, ...]:
    """The sentences that say where a record's estimate leaves the measured range.

    Parameters
    ----------
    plan : PlannedFits
        The record.

    Returns
    -------
    tuple of str
        One sentence for fits outside the measured sizes, one for threads beyond the measured
        counts and one for a design whose column classes were not read.
    """
    notes = []
    if plan.extrapolated:
        notes.append(
            f"Some fits lie outside the sizes the cost model was measured at "
            f"({CALIBRATED_MIN_ROWS:,} to {CALIBRATED_ROWS:,} training rows, up to "
            f"{CALIBRATED_WIDTH} columns), so the estimate is extrapolated."
        )
    if plan.beyond_threads:
        notes.append(
            "Some fits use more threads than the model covers. Their CPU and elapsed times "
            "stay at the estimates for two threads for boosting or one for lasso. Extra "
            "threads can increase CPU time, so the estimate can be too low."
        )
    if plan.shape_unknown:
        notes.append(
            "The design shape is unknown, so the estimate reads every column as dense "
            "and its low end every column as binary."
        )
    return tuple(notes)


def cost_lines(
    plan: Any, cores: int | None, best: float | None = None
) -> tuple[str, str | None, tuple[str, ...]]:
    """The stated cost of a record's default-library fits: CPU, wall time and notes.

    Parameters
    ----------
    plan : PlannedFits
        A record whose :attr:`~cleverly.PlannedFits.default_core_hours` is set or whose
        :attr:`~cleverly.PlannedFits.unpriced_members` is not empty.
    cores : int or None
        The cores the fit may keep busy, or ``None`` for a record read on its own, whose text
        must not depend on the machine reading it.
    best : float or None, default=None
        The shortest wall time of the CPU range's low end on the fit's thread settings, in
        hours (:func:`cleverly._cost_check.best_wall_hours` with ``end="low"``); ``None``
        divides the low end by ``cores``.  The stated wall time runs from it to the range's
        high end, on one thread.

    Returns
    -------
    tuple
        ``(cpu, wall, notes)``: the core-hours text, the wall-time text (``None`` without
        ``cores``, or with no stated total) and the sentences on what the estimate covers.
        With gradient boosting not priced (:attr:`~cleverly.PlannedFits.total_suppressed`)
        no total is stated, and a note gives the other members' share alone.
    """
    hours = plan.default_core_hours
    wall = None
    notes = []
    if plan.total_suppressed:
        cpu = "not stated: histogram gradient boosting is not priced"
        notes.append(suppressed_text(plan))
    elif hours is None:
        cpu = "not stated: no default-library fit is priced"
    else:
        point, low, high = hours
        cpu = core_hours_text(point, low, high)
        # The wall time spans the CPU range: its low end on every usable core, its high end
        # on one.
        shortest = best
        if shortest is None and cores is not None:
            shortest = low / max(1, cores)
        if shortest is not None:
            wall = f"{duration_text(shortest)} to {duration_text(high)}"
    if hours is not None:
        notes.extend(
            (
                "Only priced fits count. The full run can take longer than the high estimate.",
                "The figures allow for model error and assumed differences between machines.",
                "At threads_per_fit=None boosting uses OpenMP threads. The forest and the "
                "lasso each use one thread.",
            )
        )
    members = plan.member_core_hours
    if members and hours is not None and hours[0] > 0.0 and not plan.total_suppressed:
        member, share = members[0]
        notes.append(
            f"{MEMBER_WORDS.get(member, member).capitalize()} is about "
            f"{100.0 * share / hours[0]:.0f}% of the estimate."
        )
    notes.extend(extrapolation_notes(plan))
    notes.extend(not_priced_notes(plan))
    return cpu, wall, tuple(notes)


def serial_lines(plan: Any) -> tuple[str, tuple[str, ...]]:
    """The stated cost of a record's serial work: CPU and one sentence per piece of work.

    Parameters
    ----------
    plan : PlannedFits
        A record whose :attr:`~cleverly.PlannedFits.serial_work` is not empty.

    Returns
    -------
    tuple
        ``(cpu, notes)``: the core-hours text of the whole and a sentence per piece of work.
    """
    cpu = core_hours_text(*plan.serial_core_hours)
    notes = tuple(_serial_note(work) for work in plan.serial_work)
    return cpu, notes


def _serial_note(work: Any) -> str:
    head = (
        f"{work.name[:1].upper()}{work.name[1:]} is estimated at "
        f"{core_hours_text(*(value / 3600.0 for value in work.core_seconds))}"
    )
    if work.speedup > 1.0:
        text = (
            f"{head}; the fit's settings run it about {work.speedup:.1f} times faster than "
            f"one core, and more cores do not shorten it further. {work.why}"
        )
    else:
        text = (
            f"{head} on one core: its steps run in turn, so more cores do not shorten it. "
            f"{work.why}"
        )
    return f"{text} {work.options}" if work.options else text


def _serial_sentence(work: Any) -> str:
    low, high = (duration_text(work.wall_seconds[i] / 3600.0) for i in (1, 2))
    head = (
        f"{work.name[:1].upper()}{work.name[1:]} is estimated at "
        f"{core_hours_text(*(value / 3600.0 for value in work.core_seconds))}, a wall time of "
        f"{low if low == high else f'{low} to {high}'}"
    )
    if work.speedup > 1.0:
        text = (
            f"{head} on this fit's settings, which run it about {work.speedup:.1f} times "
            "faster than one core."
        )
    else:
        text = f"{head} on one core whatever the fit has, since its steps run in turn."
    text = f"{text} {work.why}"
    return f"{text} {work.options}" if work.options else text


def _serial_sentences(plan: Any) -> str:
    return " ".join(_serial_sentence(work) for work in plan.serial_work)


def warning_text(
    plan: Any, cores: int, best: float | None = None, *, together: float | None = None
) -> str:
    """The :class:`~cleverly.exceptions.CostWarning` message for a record over the line.

    Parameters
    ----------
    plan : PlannedFits
        The fit's record: its default-library fits are priced, its serial work is, or both.
    cores : int
        The cores the fit may keep busy.
    best : float or None, default=None
        The shortest wall time of the default-library CPU range's low end on the fit's thread
        settings, in hours.
    together : float or None, default=None
        The shortest wall time of the default-library fits and the serial work together, at
        their low ends, in hours; stated when the record has both.

    Returns
    -------
    str
        The message.  It names each member not priced, and why; with gradient boosting not
        priced it states no total, only the other members' share.
    """
    serial = _serial_sentences(plan) if plan.serial_work else ""
    unpriced = " ".join(not_priced_notes(plan)) if plan.unpriced_fits or plan.priced_fits else ""
    unpriced = f" {unpriced}" if unpriced else ""
    options = (
        "Adjust threads_per_fit and n_jobs to use more cores. A cheaper option is one "
        "gradient-boosting learner of your choice (CatBoost, LightGBM, or scikit-learn's "
        "HistGradientBoostingClassifier or Regressor). Count fits with planned_fits() "
        "before fitting. Fewer folds also cost less, but change the analysis."
    )
    if plan.total_suppressed:
        lead = suppressed_text(plan)
        return f"{lead}{unpriced}{f' {serial}' if serial else ''} {options}"
    if plan.default_core_hours is None:
        return f"{serial}{unpriced} Price a change with planned_fits() before fitting."
    cpu, wall, _ = cost_lines(plan, cores, best)
    point = plan.default_core_hours[0]
    members = plan.member_core_hours
    lead = ""
    if members and point > 0.0:
        member, hours = members[0]
        lead = (
            f" {MEMBER_WORDS.get(member, member).capitalize()} is about "
            f"{100.0 * hours / point:.0f}% of it."
        )
    caveats = extrapolation_notes(plan)
    extrapolated = f" ({' '.join(caveats)})" if caveats else ""
    both = ""
    if serial:
        both = f" {serial}"
        if together is not None:
            both += f" The low estimate for both together is {duration_text(together)}."
    return (
        f"The default learner library's {plan.priced_fits:,} priced candidate fits "
        f"alone are estimated at {cpu}{extrapolated}, a wall time of "
        f"{wall} (from the CPU range's low end with every core its thread settings let each "
        f"learner use busy, out of {cores}, to its high end on one thread).{lead}{unpriced}"
        f"{both} {options}"
    )
