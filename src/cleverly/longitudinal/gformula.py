r"""The parametric g-formula: forward simulation of the fitted longitudinal laws.

The estimator fits one parametric model per time-varying covariate column at nodes
:math:`2, \ldots, T`, one outcome model (or one hazard model per node on a survival outcome),
and, for a modified treatment policy or an odds tilt, one natural-treatment model per node.  It
then replicates every unit :math:`m` times, draws each copy's covariates forward from the fitted
models with the treatment set by the regimen, and averages the outcome functional over the
copies (Robins 1986; McGrath et al. 2020).  The outcome of a copy is the predicted outcome mean
at the last node, or on a survival outcome the discrete-time cumulative incidence
:math:`F_j(k) = \sum_{t \le k} S(t - 1)\, h_{jt}` along the copy's hazards.  A drawn outcome
never enters.

**Random numbers.**  Every draw is an inverse-CDF transform of a uniform
:math:`U(\text{stream}, \text{unit}, \text{copy}, \text{node}, \text{column})`, a pure function
of its five indices (a counter-based Philox4x32-10 generator).  Nothing about a draw depends on
the fitted parameters, so a regimen reads the same uniforms as every other regimen (common
random numbers).  Stream 0 gives the copies behind :math:`\hat\Phi_i`.  Stream 1 gives the
copies behind the parameter derivatives, so the derivative error is independent of the estimate.

**The curve.**  Augment each observation :math:`O_i` with its uniforms :math:`U_i`.  The pairs
are independent and identically distributed, and
:math:`\hat\psi = P_n[w\,\bar f(O, U; \hat\theta)] / P_n w` is a two-step estimator whose models
solve their own score equations.  The Jacobian of the stacked equations is block diagonal, and the
curve is

.. math::

    \mathrm{IF}_i = \frac{w_i}{\bar w}(\hat\Phi_i - \hat\psi)
        + \sum_k D_k^\top M_k^{-1} S_{k,i},

with :math:`D_k = \partial\psi / \partial\theta_k`, :math:`M_k` the information over :math:`n`
and :math:`S_{k,i}` the score of model :math:`k` at unit :math:`i`.  A Gaussian model adds the
variance equation :math:`P_n[w R (r^2 - \sigma^2)] = 0` with the maximum-likelihood divisor, so
the cross block vanishes.  The curve uses :math:`\hat\Phi_i` and not :math:`\Phi_i`, so its
variance is the statistical variance plus the simulation variance
:math:`E[w^2 \sigma^2] / (m \bar w^2)`.

**Derivatives.**  The outcome mean and the hazards are not drawn: their derivative is pathwise.
A drawn variable's derivative is the score-function identity
:math:`\partial_\theta E_\theta[f] = E_\theta[(f - b)\,\partial_\theta \log p_\theta]`, with
:math:`b` the leave-one-copy-out mean of the unit's other copies.  The baseline is independent of
the copy's own draw, so the identity holds exactly.

**A declared treatment mechanism.**  A tilt node, and a modified treatment policy at a node
:math:`t \ge 2`, draw the natural treatment.  When the data declares that node's mechanism
(``treatment_probabilities=``), the draw reads the declared probabilities of the unit, no
natural-treatment model is fitted, and the node has no score term.  The declaration is a function
of the unit's observed past, so the draw is the declared law only when that law does not depend
on a covariate that the simulation redraws.  A declaration read in the sample beside weights
(``mechanism_law="sample"``) is the node's law in the rows as drawn, and the weighted fit draws
from the tilted law :math:`g_0 \hat r / \sum_a g_0 \hat r`, with :math:`\hat r` the natural
treatment model fitted on the rows at risk with weights :math:`w / g_0(A_t \mid H_t)`
(:mod:`cleverly.data.known_mechanism`).  That model is a model of the book with its own block:
its draw scores with the declaration's log odds as an offset, :math:`x (a - q)`.

The estimate extrapolates every model along the simulated histories.  It exists without
positivity, so the mechanism diagnostics of the fit stay the check on overlap.
"""

from __future__ import annotations

from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import dataclass, field, replace
from typing import Any, cast

import numpy as np
from scipy.special import ndtri

from .._summary import Detail, Summary, check_detail
from .._typing import BoolArray, FloatArray, IntArray, Learner
from ..data.known_mechanism import divided_treatment_at, tilted_treatment_at
from ..data.validate import arm_indicators
from ..estimators._nuisance import ConstantClassFit, ConstantFit
from ..exceptions import CapabilityError, DataError, RefusalReason
from ..interventions.base import Stochastic, _as_array, _frame_by_level, check_regime_density
from ..interventions.incremental import Incremental
from ..interventions.policy import (
    POLICY_TYPES,
    discrete_assignments,
    lazy_frame,
    policy_branches,
)
from ..learners._fitting import (
    as_target,
    clone_learner,
    fit_learner,
    predict_mean,
    predict_probabilities,
)
from ..learners._keeping import file_fit, in_sample, inside_learner, kept_as
from ..learners.glm import GLM
from ..learners.super_learner import SuperLearner
from ..utils.bounds import OutcomeScaler
from ._node_widths import Role, width_log
from .baselines import _solve
from .data import LongitudinalData
from .regimen import DynamicRegimen, Plan, Regimen
from .sequential import (
    _FILLER,
    FitSimulation,
    Mechanism,
    RegimenFit,
    SequentialStep,
    _clever_covariate,
)

__all__ = [
    "COVARIATE_KINDS",
    "ExactTerms",
    "GFormulaReport",
    "GFormulaSettings",
    "ModelBook",
    "ModelRecord",
    "SupportRow",
    "Variable",
    "counter_uniforms",
    "has_set_dose",
    "monte_carlo_share",
    "normal_learner_refusal",
    "philox4x32",
    "plan_node",
    "resolve_covariates",
    "run_gformula",
]

#: The covariate types ``covariate_types=`` accepts.
COVARIATE_KINDS: tuple[str, ...] = ("binary", "categorical", "normal")

#: Stream 0 gives the copies behind the estimate, stream 1 the copies behind the derivatives.
STREAM_ESTIMATE = 0
STREAM_DERIVATIVE = 1

#: Column indices of the draws that are not a covariate.  A covariate column takes its position
#: in the node's variable order, so these never collide with it.
_COL_TREATMENT = 60000
_COL_NATURAL = 60001
_COL_BRANCH = 60002

#: The most elements one chunk of simulated paths holds in its tables and score rows.
_CHUNK_ELEMENTS = 20_000_000

#: A fixed or rule-set dose further than this many fitted standard deviations from the fitted mean
#: dose of a simulated history lies off the support the model has seen.
SUPPORT_Z = 2.0

_MASK32 = 0xFFFFFFFF
_PHILOX_M0 = 0xD2511F53
_PHILOX_M1 = 0xCD9E8D57
_PHILOX_W0 = 0x9E3779B9
_PHILOX_W1 = 0xBB67AE85


# ------------------------------------------------------------------------------- random numbers


def philox4x32(
    counter: Sequence[Any], key: Sequence[int], rounds: int = 10
) -> tuple[Any, Any, Any, Any]:
    """The Philox4x32 block function on arrays of counters (Salmon et al. 2011).

    Parameters
    ----------
    counter : sequence of 4 array-like
        The four 32-bit counter words.  Scalars broadcast against arrays.
    key : sequence of 2 int
        The two 32-bit key words.
    rounds : int
        The number of rounds.  Ten is the published generator.

    Returns
    -------
    tuple
        The four 32-bit output words, as ``uint32`` arrays.
    """
    c0, c1, c2, c3 = (np.asarray(word, dtype=np.uint32) for word in np.broadcast_arrays(*counter))
    k0, k1 = int(key[0]) & _MASK32, int(key[1]) & _MASK32
    multiplier0, multiplier1 = np.uint64(_PHILOX_M0), np.uint64(_PHILOX_M1)
    shift = np.uint64(32)
    for _ in range(rounds):
        product0 = multiplier0 * c0.astype(np.uint64)
        product1 = multiplier1 * c2.astype(np.uint64)
        high0 = (product0 >> shift).astype(np.uint32)
        low0 = product0.astype(np.uint32)
        high1 = (product1 >> shift).astype(np.uint32)
        low1 = product1.astype(np.uint32)
        c0, c1, c2, c3 = (
            high1 ^ c1 ^ np.uint32(k0),
            low1,
            high0 ^ c3 ^ np.uint32(k1),
            low0,
        )
        k0 = (k0 + _PHILOX_W0) & _MASK32
        k1 = (k1 + _PHILOX_W1) & _MASK32
    return c0, c1, c2, c3


def counter_uniforms(
    seed: int,
    stream: int,
    units: Any,
    copies: Any,
    node: int,
    column: int,
) -> FloatArray:
    """Uniforms on the open interval, each a pure function of its five indices.

    Parameters
    ----------
    seed : int
        The simulation seed, below ``2**64``.
    stream : int
        0 for the copies behind the estimate and 1 for the copies behind the derivatives.
    units : array-like of int
        The unit index of each draw.
    copies : array-like of int
        The copy index of each draw.
    node : int
        The node, counted from one.
    column : int
        The draw's column within the node.

    Returns
    -------
    FloatArray
        One uniform in ``(0, 1)`` per draw, from 53 random bits.
    """
    packed = np.uint32(((int(node) & 0xFFFF) << 16) | (int(column) & 0xFFFF))
    words = philox4x32(
        (
            np.asarray(units, dtype=np.uint32),
            np.asarray(copies, dtype=np.uint32),
            packed,
            np.uint32(int(stream) & _MASK32),
        ),
        (int(seed) & _MASK32, (int(seed) >> 32) & _MASK32),
    )
    high = (words[0] >> np.uint32(5)).astype(np.float64)
    low = (words[1] >> np.uint32(6)).astype(np.float64)
    return np.asarray((high * 67108864.0 + low + 0.5) / 9007199254740992.0, dtype=float)


# ---------------------------------------------------------------------------- covariate typing


@dataclass(frozen=True)
class Variable:
    """One modelled unit of a node's covariate block: a column, or a one-hot group.

    Parameters
    ----------
    node : int
        The node whose block holds the variable, counted from one.
    position : int
        The variable's place in the node's draw order.
    name : str
        The column name, or the group's names joined by ``+``.
    columns : tuple of int
        The positions of the source columns within the node's block.
    column_names : tuple of str
        The names of the source columns.
    kind : {"binary", "categorical", "normal", "raw"}
        The type.  ``"raw"`` is a node-1 column that enters designs as itself and is never
        modelled.
    levels : tuple of float
        A single categorical column's observed values in code order.  A group's levels are
        ``0.0, 1.0, ...``, one per column.  Empty otherwise.
    group : bool
        Whether the variable is a one-hot group of columns.
    """

    node: int
    position: int
    name: str
    columns: tuple[int, ...]
    column_names: tuple[str, ...]
    kind: str
    levels: tuple[float, ...] = ()
    group: bool = False

    @property
    def modelled(self) -> bool:
        """Whether a model is fitted for the variable."""
        return self.node >= 2 and self.kind != "raw"

    @property
    def width(self) -> int:
        """The design columns the variable occupies."""
        return len(self.levels) - 1 if self.kind == "categorical" else 1

    def observed_codes(self, block: FloatArray) -> IntArray:
        """The category code of each row of a categorical variable.

        Parameters
        ----------
        block : FloatArray
            The node's ``(n, p)`` covariate block.

        Returns
        -------
        IntArray
            The code of each row; a row with no observed value reads code zero.
        """
        if self.group:
            sub = np.nan_to_num(block[:, list(self.columns)], nan=0.0)
            return np.asarray(np.argmax(sub, axis=1), dtype=np.int64)
        values = np.nan_to_num(block[:, self.columns[0]], nan=self.levels[0])
        distance = np.abs(values[:, None] - np.asarray(self.levels)[None, :])
        return np.asarray(np.argmin(distance, axis=1), dtype=np.int64)

    def observed_values(self, block: FloatArray) -> FloatArray:
        """The value of each row of a binary, normal or raw variable."""
        return np.nan_to_num(np.asarray(block[:, self.columns[0]], dtype=float), nan=0.0)

    def frame_values(self, payload: Any) -> dict[str, FloatArray]:
        """The source columns' values for a simulated ``payload``: codes, or values.

        Parameters
        ----------
        payload : array-like
            Category codes of a categorical variable, else the values.

        Returns
        -------
        dict of str to FloatArray
            One array per source column, in the coding the data came in.
        """
        array = np.asarray(payload)
        if self.kind != "categorical":
            return {self.column_names[0]: np.asarray(array, dtype=float)}
        codes = array.astype(np.int64)
        if self.group:
            return {
                name: (codes == index).astype(float) for index, name in enumerate(self.column_names)
            }
        return {self.column_names[0]: np.asarray(self.levels, dtype=float)[codes]}


def _declared_kinds(
    covariate_types: Mapping[Any, str] | None, names: Sequence[Sequence[str]]
) -> dict[tuple[str, ...], str]:
    """The declared types keyed by the tuple of source columns, validated against the blocks."""
    if not covariate_types:
        return {}
    present = {name: index for index, block in enumerate(names) for name in block}
    declared: dict[tuple[str, ...], str] = {}
    seen: dict[str, tuple[str, ...]] = {}
    for key, kind in covariate_types.items():
        columns = (key,) if isinstance(key, str) else tuple(key)
        if kind not in COVARIATE_KINDS:
            raise ValueError(
                f"covariate_types= maps {key!r} to {kind!r}; a type is one of "
                f"{list(COVARIATE_KINDS)}"
            )
        missing = [name for name in columns if name not in present]
        if not columns or missing:
            raise DataError(
                f"covariate_types= names {missing or list(columns)} which is not a time-varying "
                "covariate column. The time-varying columns are "
                f"{sorted(present)}. A column that the covariate screen dropped is neither "
                "modelled nor simulated, so it takes no type"
            )
        if len(columns) > 1 and kind != "categorical":
            raise DataError(
                f"covariate_types= gives the one-hot group {list(columns)} the type {kind!r}. A "
                "tuple of columns is one categorical variable, drawn once"
            )
        if len({present[name] for name in columns}) != 1:
            raise DataError(
                f"covariate_types= groups {list(columns)} across nodes. A one-hot group lies "
                "inside one node's block"
            )
        for name in columns:
            if name in seen:
                raise DataError(
                    f"covariate_types= types the column {name!r} twice: in {list(seen[name])} "
                    f"and in {list(columns)}"
                )
            seen[name] = columns
        declared[columns] = kind
    return declared


def _refuse_encoded_categoricals(data: LongitudinalData) -> None:
    """Refuse a text or category covariate of three or more levels modelled after baseline.

    The container expands it into indicators with the first level dropped, so each would be
    drawn as an independent binary: a unit could be drawn into two levels at once.  The
    forward simulation needs the column's joint law, one categorical draw.  No
    ``covariate_types=`` declaration lifts this: declaring the indicators binary keeps the
    independent draws, and declaring them one categorical group fails on the reference
    level's all-zero row.

    Parameters
    ----------
    data : LongitudinalData
        The prepared panel.

    Raises
    ------
    CapabilityError
        For such a covariate at a node after the first.
    """
    for encoding in data.encodings:
        modelled = [
            name
            for names in data.time_varying_names[1:]
            for name in names
            if name in encoding.generated or name.rpartition("@")[0] in encoding.generated
        ]
        if len(encoding.generated) < 2 or not modelled:
            continue
        node_column = modelled[0].rpartition("@")
        recoded = f"{encoding.column}@{node_column[2]}" if node_column[1] else str(encoding.column)
        raise CapabilityError(
            f"the time-varying covariate {encoding.column!r} has {len(encoding.levels)} "
            "levels, which the data expanded into the indicators "
            f"{list(encoding.generated)}. The parametric g-formula would draw each indicator "
            "as an independent binary, so a unit could hold two levels at once; the column "
            "needs one categorical draw.",
            reason=RefusalReason.INVALID_DECLARATION,
            alternative=(
                f"Recode {encoding.column!r} as integer codes 0..{len(encoding.levels) - 1} "
                "before building the data, and declare each of its node columns categorical, "
                f"such as covariate_types={{{recoded!r}: 'categorical'}}."
            ),
        )


def resolve_covariates(
    data: LongitudinalData, covariate_types: Mapping[Any, str] | None
) -> tuple[tuple[Variable, ...], ...]:
    """The variables of every node's covariate block, in the node's draw order.

    Only a binary column is inferred: its observed values are a subset of ``{0, 1}``.  Any other
    undeclared column at nodes ``2..T`` is refused before any learner runs.

    Parameters
    ----------
    data : LongitudinalData
        The prepared panel.
    covariate_types : mapping or None
        A column name, or a tuple of one-hot column names, mapped to ``"binary"``,
        ``"categorical"`` or ``"normal"``.

    Returns
    -------
    tuple of tuple of Variable
        One tuple per node.

    Raises
    ------
    CapabilityError
        When a column at nodes ``2..T`` is neither binary nor declared.
    DataError
        When a declaration names a column that is not a covariate, or a declared type does
        not hold the observed values.
    """
    declared = _declared_kinds(covariate_types, data.time_varying_names)
    _refuse_encoded_categoricals(data)
    grouped = {name: columns for columns in declared if len(columns) > 1 for name in columns}
    blocks: list[tuple[Variable, ...]] = []
    for node in range(1, data.n_times + 1):
        names = data.time_varying_names[node - 1]
        block = data.time_varying[node - 1]
        rows = data.uncensored_through(node - 1) & data.event_free_through(node - 1)
        index = {name: position for position, name in enumerate(names)}
        variables: list[Variable] = []
        for name in names:
            if name in grouped:
                columns = grouped[name]
                if name != min(columns, key=lambda other: index[other]):
                    continue
                positions = tuple(index[other] for other in columns)
                observed = np.nan_to_num(block[rows][:, list(positions)], nan=0.0)
                if observed.size and not np.all(
                    np.isin(observed, (0.0, 1.0)) & (observed.sum(axis=1, keepdims=True) == 1.0)
                ):
                    raise DataError(
                        f"covariate_types= declares {list(columns)} a one-hot group, but a row "
                        "does not hold exactly one 1 among them"
                    )
                variables.append(
                    Variable(
                        node,
                        len(variables),
                        "+".join(columns),
                        positions,
                        tuple(columns),
                        "categorical",
                        tuple(float(code) for code in range(len(columns))),
                        group=True,
                    )
                )
                continue
            kind = declared.get((name,))
            values = block[rows, index[name]]
            finite = values[np.isfinite(values)]
            distinct = np.unique(finite)
            if kind is None and node >= 2:
                if distinct.size and np.all(np.isin(distinct, (0.0, 1.0))):
                    kind = "binary"
                else:
                    raise CapabilityError(
                        f"the time-varying column {name!r} at node {node} is not binary, and "
                        "covariate_types= does not declare it. Only a column coded 0/1 is "
                        "inferred. Each modelled covariate needs a conditional law to draw "
                        "from.",
                        reason=RefusalReason.INVALID_DECLARATION,
                        alternative=(
                            f"Pass covariate_types={{{name!r}: 'normal'}} for a Gaussian column, "
                            "'categorical' for a column of integer categories, or a tuple of "
                            "one-hot columns mapped to 'categorical'. Through a study, pass "
                            "method=ParametricGFormulaMethod(covariate_types=...)."
                        ),
                    )
            if kind == "binary" and distinct.size and not np.all(np.isin(distinct, (0.0, 1.0))):
                raise DataError(
                    f"covariate_types= declares {name!r} binary, but its observed values are "
                    f"{distinct[:6].tolist()}. A binary column is coded 0/1"
                )
            if kind == "categorical":
                if distinct.size < 2:
                    raise DataError(
                        f"covariate_types= declares {name!r} categorical, but it holds fewer "
                        "than two observed values"
                    )
                variables.append(
                    Variable(
                        node,
                        len(variables),
                        name,
                        (index[name],),
                        (name,),
                        "categorical",
                        tuple(float(value) for value in distinct),
                    )
                )
                continue
            variables.append(
                Variable(
                    node,
                    len(variables),
                    name,
                    (index[name],),
                    (name,),
                    "raw" if node == 1 else str(kind),
                )
            )
        blocks.append(tuple(variables))
    return tuple(blocks)


# ------------------------------------------------------------------------------------- layout


@dataclass(frozen=True)
class Layout:
    """Where each part of a history sits in the design table.

    The table runs ``[W, L_1, A_1, L_2, A_2, ..., L_T, A_T]``.  Every model reads a prefix of
    it, because every model conditions on the history before its own variable: the covariate at
    position ``j`` of node ``t`` reads everything before its slot, the natural treatment reads
    the columns before ``A_t``, a hazard reads through ``A_t`` and the outcome reads all of it.

    Parameters
    ----------
    n_baseline : int
        The number of baseline columns.
    variable_start : dict
        The first table column of each variable, keyed by ``(node, position)``.
    treatment_start : dict
        The first table column of each node's treatment block, keyed by node.  A node of a held
        design after the first has none.
    treatment_stop : dict
        The column after each treatment block.
    node_stop : dict
        The column after everything node ``t`` adds.
    width : int
        The number of table columns.
    """

    n_baseline: int
    variable_start: dict[tuple[int, int], int]
    treatment_start: dict[int, int]
    treatment_stop: dict[int, int]
    node_stop: dict[int, int]
    width: int

    @classmethod
    def build(cls, data: LongitudinalData, variables: Sequence[Sequence[Variable]]) -> Layout:
        """The layout of a panel's design table.

        Parameters
        ----------
        data : LongitudinalData
            The prepared panel.
        variables : sequence of sequence of Variable
            The variables of each node.

        Returns
        -------
        Layout
            The column map.
        """
        column = int(data.baseline.shape[1])
        variable_start: dict[tuple[int, int], int] = {}
        treatment_start: dict[int, int] = {}
        treatment_stop: dict[int, int] = {}
        node_stop: dict[int, int] = {}
        for node in range(1, data.n_times + 1):
            for variable in variables[node - 1]:
                variable_start[(node, variable.position)] = column
                column += variable.width
            if not data.is_held_node(node):
                treatment_start[node] = column
                column += (
                    1 if data.is_continuous_node(node) else len(data.treatment_levels[node - 1]) - 1
                )
                treatment_stop[node] = column
            node_stop[node] = column
        return cls(
            int(data.baseline.shape[1]),
            variable_start,
            treatment_start,
            treatment_stop,
            node_stop,
            column,
        )

    def natural_prefix(self, node: int) -> int:
        """The columns before ``A_t``: the history a treatment model at node ``t`` reads."""
        return self.treatment_start.get(node, self.node_stop[node])


def write_variable(
    table: FloatArray, layout: Layout, variable: Variable, payload: Any, rows: Any = slice(None)
) -> None:
    """Write a variable's design columns: indicators of the codes, or the values themselves."""
    start = layout.variable_start[(variable.node, variable.position)]
    if variable.kind == "categorical":
        table[rows, start : start + variable.width] = arm_indicators(
            np.asarray(payload), len(variable.levels)
        )
    else:
        table[rows, start] = np.asarray(payload, dtype=float)


def write_treatment(
    table: FloatArray, layout: Layout, data: LongitudinalData, node: int, payload: Any
) -> None:
    """Write node ``t``'s treatment columns: indicators of the codes, or the dose."""
    if node not in layout.treatment_start:
        return
    start = layout.treatment_start[node]
    values = np.nan_to_num(np.asarray(payload, dtype=float), nan=0.0)
    if data.is_continuous_node(node):
        table[:, start] = values
    else:
        stop = layout.treatment_stop[node]
        table[:, start:stop] = arm_indicators(values, len(data.treatment_levels[node - 1]))


def observed_table(
    data: LongitudinalData, variables: Sequence[Sequence[Variable]], layout: Layout
) -> FloatArray:
    """The design table of the observed histories, filled with zeros where a row has none."""
    table = np.zeros((data.n, layout.width))
    table[:, : layout.n_baseline] = np.nan_to_num(data.baseline, nan=0.0)
    for node in range(1, data.n_times + 1):
        block = data.time_varying[node - 1]
        for variable in variables[node - 1]:
            payload = (
                variable.observed_codes(block)
                if variable.kind == "categorical"
                else variable.observed_values(block)
            )
            write_variable(table, layout, variable, payload)
        write_treatment(table, layout, data, node, data.treatment[:, node - 1])
    return table


# -------------------------------------------------------------------------------------- models


@dataclass
class FittedModel:
    """One fitted conditional model, with the rows and weights it was fitted on.

    Parameters
    ----------
    key : str
        A unique name, such as ``"covariate:2:L2"``.
    label : str
        The name a message uses.
    role : {"covariate", "outcome", "hazard", "treatment"}
        What the model describes.
    response : {"binary", "multi", "normal", "mean"}
        A binary or categorical response gives class probabilities, a Gaussian one a mean and a
        residual variance, and an outcome a mean.
    prefix : int
        The columns of the design table the model reads.
    n_classes : int
        The number of classes of a binary or categorical response.
    learner : object
        The fitted learner, or ``None`` for a response with one observed class.
    present : tuple of int
        The classes the fit rows hold.
    sigma2 : float
        The residual variance of a Gaussian response, with the maximum-likelihood divisor.
    rows : BoolArray
        The rows the model was fitted on.
    weights : FloatArray
        The observation weights on those rows, zero elsewhere.
    target : object
        The observed target as the learner saw it, filled outside the fit rows.
    stack : bool
        Whether the estimate reads the model, so that its block joins the stacked curve.
    task : {"regression", "classification"}
        How a non-GLM outcome learner predicts.
    constant : FloatArray or None
        The class probabilities of a response with one observed class.
    """

    key: str
    label: str
    role: str
    response: str
    prefix: int
    n_classes: int
    learner: Any
    present: tuple[int, ...]
    sigma2: float
    rows: BoolArray
    weights: FloatArray
    target: Any
    stack: bool = True
    task: str = "regression"
    constant: FloatArray | None = None

    @property
    def is_glm(self) -> bool:
        """Whether the fitted learner is a :class:`~cleverly.learners.GLM`."""
        return isinstance(self.learner, GLM)

    @property
    def parametric(self) -> bool:
        """Whether the stacked equations read the model: a GLM, or a constant."""
        return self.constant is not None or self.is_glm

    @property
    def aliased(self) -> bool:
        """Whether the GLM aliased a design column on its fit rows."""
        return self.is_glm and not bool(np.all(self.learner.active_))

    def outside_span(self, x: FloatArray) -> BoolArray:
        """Rows whose design departs from the relation an aliased column held on the fit rows."""
        if not self.aliased:
            return np.zeros(x.shape[0], dtype=bool)
        return np.asarray(self.learner.outside_span(x), dtype=bool)

    def class_probabilities(self, x: FloatArray) -> FloatArray:
        """``(N, K)`` class probabilities, zero for a class the fit rows never held."""
        n = x.shape[0]
        if self.constant is not None:
            return np.tile(self.constant, (n, 1))
        out = np.zeros((n, self.n_classes))
        if self.is_glm:
            glm = self.learner
            if glm.family_ == "binomial":
                positive = glm.predict(x)
                columns = [1.0 - positive, positive]
            else:
                columns = list(glm.predict_proba(x).T)
            for class_index, column in zip(self.present, columns, strict=True):
                out[:, class_index] = column
            return out
        probabilities = predict_probabilities(self.learner, x, [float(c) for c in self.present])
        for column, class_index in enumerate(self.present):
            out[:, class_index] = probabilities[:, column]
        return out

    def mean(self, x: FloatArray) -> FloatArray:
        """``(N,)`` fitted mean of a Gaussian or outcome response."""
        if self.constant is not None:
            return np.full(x.shape[0], float(self.constant[0]))
        if self.is_glm:
            return np.asarray(self.learner.predict(x), dtype=float)
        return predict_mean(self.learner, x, self.task)  # type: ignore[arg-type]

    @property
    def n_parameters(self) -> int:
        """The length of the model's parameter vector in the stacked equations."""
        if not self.is_glm:
            return 0
        return int(self.learner.n_parameters) + (1 if self.response == "normal" else 0)

    def mean_derivative(self, x: FloatArray, row_weights: FloatArray) -> FloatArray:
        """``(P,)`` derivative of ``sum(row_weights * mean)`` of an outcome model."""
        slope = self._slope(self.learner.predict(x))
        return np.asarray(self.learner.design_tdot(x, row_weights * slope), dtype=float)

    def _slope(self, mean: FloatArray) -> FloatArray:
        """The slope of a two-family GLM's mean in its linear predictor."""
        return mean * (1.0 - mean) if self.learner.family_ == "binomial" else np.ones_like(mean)

    def class_derivative(self, x: FloatArray, class_weights: FloatArray) -> FloatArray:
        """``(k, P)`` derivatives of ``sum(class_weights[:, :, j] * class_probabilities)``.

        Parameters
        ----------
        x : FloatArray
            The design table prefix.
        class_weights : FloatArray
            ``(N, K, k)`` row weights of each class, one last axis per derivative.

        Returns
        -------
        FloatArray
            The derivatives, one row per last-axis entry of ``class_weights``.
        """
        glm = self.learner
        if glm.family_ == "binomial":
            slope = self._slope(glm.predict(x))
            lean = class_weights[:, self.present[1], :] - class_weights[:, self.present[0], :]
            return np.asarray(glm.design_tdot(x, slope[:, None] * lean).T, dtype=float)
        # The softmax slope of class k in the linear predictor of label l is
        # p_k (1{k = l} - p_l), so the weighted sum over k is p_l (w_l - sum_k p_k w_k).
        probabilities = np.asarray(glm.predict_proba(x), dtype=float)
        weights = class_weights[:, list(self.present), :]
        lean = weights[:, 1:] - np.einsum("nk,nkj->nj", probabilities, weights)[:, None]
        lean *= probabilities[:, 1:, None]
        labels, cells = lean.shape[1:]
        by_column = glm.design_tdot(x, lean.reshape(-1, labels * cells))
        return np.asarray(
            by_column.reshape(-1, labels, cells).transpose(2, 1, 0).reshape(cells, -1), dtype=float
        )

    def draw_derivative(
        self,
        x: FloatArray,
        drawn: FloatArray,
        row_weights: FloatArray,
        tilt: float | None = None,
        offset: FloatArray | None = None,
    ) -> FloatArray:
        """``(C, P)`` weighted sums of the paths' scores, one row per column of weights.

        A path's score is the derivative of the log density of ``drawn`` in the parameters. It is
        a row factor times the active design, which is read by row blocks.

        Parameters
        ----------
        x : FloatArray
            The design table prefix the draw was made from.
        drawn : FloatArray
            The drawn class index, or the drawn Gaussian value.
        row_weights : FloatArray
            ``(N, C)`` weights of the paths, one column per cell.
        tilt : float or None
            The odds multiplier of an odds tilt.  The draw is then from
            ``expit(eta + log(tilt))`` and the score is ``x (a - q)``.
        offset : FloatArray or None
            ``(N, K)`` log probabilities of a declaration read in the sample.  The draw is
            then from the class law proportional to ``exp(eta + offset)``, the declaration
            composed with the model, and the score is the model's score with that law in
            place of its own.

        Returns
        -------
        FloatArray
            One row per column of ``row_weights``.
        """
        residual = self._draw_residual(x, drawn, tilt, offset)
        if residual.ndim == 2:
            n, labels = residual.shape
            cells = row_weights.shape[1]
            values = (row_weights[:, :, None] * residual[:, None, :]).reshape(n, -1)
            by_column = self.learner.design_tdot(x, values).reshape(-1, cells, labels)
            return np.asarray(by_column.transpose(1, 2, 0).reshape(cells, -1), dtype=float)
        derivative = self.learner.design_tdot(x, row_weights * residual[:, None]).T
        if self.response == "normal":
            return np.column_stack([derivative, row_weights.T @ self._variance_score(residual)])
        return np.asarray(derivative, dtype=float)

    def _variance_score(self, residual: FloatArray) -> FloatArray:
        """The variance score of a Gaussian draw, from its residual over the variance."""
        return (residual * residual * self.sigma2 - 1.0) / (2.0 * self.sigma2)

    def _draw_residual(
        self,
        x: FloatArray,
        drawn: FloatArray,
        tilt: float | None,
        offset: FloatArray | None,
    ) -> FloatArray:
        """The row factor of a draw's score: ``(N,)``, or ``(N, K - 1)`` for a multinomial.

        With a declaration, the draw's law is a multinomial logit with the declaration's log
        probabilities as an offset, so its score in the model's parameters has the model's form
        with the composed probabilities.  An odds tilt adds ``log(tilt)`` to the last class.
        """
        glm = self.learner
        if self.response == "normal":
            return np.asarray((drawn - glm.predict(x)) / self.sigma2, dtype=float)
        if offset is None:
            if tilt is None:
                return np.asarray(glm.score_residual(x, drawn.astype(np.int64)), dtype=float)
            eta = glm.linear_predictor(x) + np.log(tilt)
            return np.asarray(drawn - 1.0 / (1.0 + np.exp(-eta)), dtype=float)
        present = list(self.present)
        shift = np.asarray(offset, dtype=float)[:, present]
        if glm.family_ == "binomial":
            eta = glm.linear_predictor(x) + shift[:, 1] - shift[:, 0]
            if tilt is not None:
                eta = eta + np.log(tilt)
            composed = 1.0 / (1.0 + np.exp(-eta))
            indicator = (np.asarray(drawn) == present[1]).astype(float)
            return np.asarray(indicator - composed, dtype=float)
        logits = np.asarray(glm.linear_predictor(x), dtype=float) + shift
        logits = logits - logits.max(axis=1, keepdims=True)
        composed = np.exp(logits)
        composed = composed / composed.sum(axis=1, keepdims=True)
        indicator = np.asarray(drawn).reshape(-1, 1) == np.asarray(present).reshape(1, -1)
        return np.asarray((indicator.astype(float) - composed)[:, 1:], dtype=float)

    def projection(self, x: FloatArray, n: int) -> FloatArray:
        """``(n, P)`` scores times the inverse information over ``n``: the curve's model term.

        The curve adds ``projection @ D`` for the model's derivative ``D``.  The scores sum to
        zero over the fit rows at the maximum likelihood estimate, so the term has mean zero.
        """
        glm = self.learner
        information = np.asarray(glm.information(x, self.weights), dtype=float) / n
        scores = np.asarray(glm.score_contributions(x, self.target, self.weights), dtype=float)
        projected = _solve(information, scores.T).T
        if self.response != "normal":
            return np.asarray(projected, dtype=float)
        residual = np.asarray(self.target, dtype=float) - glm.predict(x)
        variance = self.weights * (residual * residual - self.sigma2)
        mass = float(self.weights.sum()) / n
        return np.column_stack([projected, variance / mass])

    def curve_terms(self, x: FloatArray, n: int, derivatives: FloatArray) -> FloatArray:
        """``projection(x, n) @ derivatives`` without the ``(n, P)`` projection (X166-F1).

        Parameters
        ----------
        x : numpy.ndarray
            The model's observed design.
        n : int
            The units.
        derivatives : numpy.ndarray
            ``(P, k)``: one derivative column per plan and cell.

        Returns
        -------
        numpy.ndarray
            ``(n, k)`` curve terms.
        """
        return next(self.curve_blocks(x, n, [derivatives]))

    def curve_blocks(
        self, x: FloatArray, n: int, blocks: Sequence[FloatArray]
    ) -> Iterator[FloatArray]:
        """``projection(x, n) @ block`` for each block, one block at a time (X166-F1).

        The information is symmetric, so ``S I^{-1} D`` is ``S (I^{-1} D)``: one ``(P, k)``
        solve for every block together, then the score rows times one block's columns. The
        score rows are a row factor times the design, which is read by row blocks, so the
        generator holds a single plan's ``(n, k_b)`` terms and never an ``(n, P)`` array.

        Parameters
        ----------
        x : numpy.ndarray
            The model's observed design.
        n : int
            The units.
        blocks : sequence of numpy.ndarray
            ``(P, k_b)`` derivative columns, such as one plan's cells.

        Yields
        ------
        numpy.ndarray
            ``(n, k_b)`` curve terms of each block in turn.
        """
        glm = self.learner
        blocks = [np.asarray(block, dtype=float) for block in blocks]
        information = np.asarray(glm.information(x, self.weights), dtype=float) / n
        residual = np.asarray(glm.score_residual(x, self.target, self.weights), dtype=float)
        width = information.shape[0]
        solved = _solve(information, np.concatenate([block[:width] for block in blocks], axis=1))
        extra: FloatArray | None = None
        if self.response == "normal":
            raw = np.asarray(self.target, dtype=float) - glm.predict(x)
            variance = self.weights * (raw * raw - self.sigma2)
            extra = variance / (float(self.weights.sum()) / n)
        start = 0
        for block in blocks:
            stop = start + block.shape[1]
            part = solved[:, start:stop]
            if residual.ndim == 1:
                terms = residual[:, None] * glm.design_dot(x, part)
            else:
                # ``part`` stacks one coefficient row per non-reference label.
                labels = np.split(part, residual.shape[1])
                terms = sum(
                    residual[:, [label]] * glm.design_dot(x, coefficients)
                    for label, coefficients in enumerate(labels)
                )
            if extra is not None:
                terms = terms + np.outer(extra, block[width])
            start = stop
            yield np.asarray(terms, dtype=float)


def _instance(template: Learner | None, family: str) -> Learner:
    """A fresh learner for a response of ``family``: the template's GLM settings, or a copy."""
    if template is None:
        return GLM(family=family)  # type: ignore[arg-type]
    if isinstance(template, GLM):
        return GLM(
            family=family,  # type: ignore[arg-type]
            interactions=template.interactions,
            max_iter=template.max_iter,
            tol=template.tol,
        )
    return clone_learner(template)


def _classifier(learner: Learner) -> Learner:
    """``learner`` with the classification task when it is a ``task=None`` SuperLearner.

    A class model's response is a code, and ``infer_task`` reads only a 0/1 target as
    classification, so codes ``{0, 1, 2}`` would fit a regression ensemble with no
    ``predict_proba`` (X146-F9). The fit and :func:`plan_models` both call this, so the preview
    counts the ensemble the fit runs. The task is set on a clone; the user's template is untouched.
    """
    if isinstance(learner, SuperLearner) and learner.task is None:
        return clone_learner(learner).set_params(task="classification")
    return learner


def _fit_response(
    *,
    key: str,
    label: str,
    role: str,
    response: str,
    template: Learner | None,
    x: FloatArray,
    y: FloatArray,
    weights: FloatArray,
    rows: BoolArray,
    n_classes: int = 0,
    task: str = "regression",
    stack: bool = True,
    outcome_family: str = "gaussian",
) -> FittedModel:
    """Fit one conditional model on ``rows`` and keep what the curve and the draws read."""
    use = rows & (weights > 0.0) & np.isfinite(y)
    if not np.any(use):
        raise DataError(f"{label}: no fit row has a positive weight and an observed value")
    fit_weights = np.where(use, weights, 0.0)
    xs, ys, ws = x[use], y[use], weights[use]
    prefix = int(x.shape[1])
    common: dict[str, Any] = {
        "key": key,
        "label": label,
        "role": role,
        "response": response,
        "prefix": prefix,
        "n_classes": n_classes,
        "rows": use,
        "weights": fit_weights,
        "stack": stack,
        "task": task,
    }
    try:
        with kept_as(**_kept_fields(key)):
            return _fitted_response(
                common,
                response=response,
                template=template,
                xs=xs,
                ys=ys,
                ws=ws,
                y=y,
                use=use,
                n_classes=n_classes,
                task=task,
                outcome_family=outcome_family,
            )
    except DataError as error:
        raise DataError(f"{label}: {error}") from error


def _kept_fields(key: str) -> dict[str, Any]:
    """The kept-learner key of one g-formula model, from its ``kind:node:variable`` key.

    The scope tells a natural-treatment model apart from the treatment mechanism of the same
    node, which the fit's diagnostic clever covariate reads.
    """
    kind, *rest = key.split(":")
    return {
        "nuisance": kind,
        "role": f"{kind}_learner",
        "node": int(rest[0]) if rest else None,
        "component": rest[1] if len(rest) > 1 else None,
        "scope": "g-formula",
    }


def _fitted_response(
    common: dict[str, Any],
    *,
    response: str,
    template: Learner | None,
    xs: FloatArray,
    ys: FloatArray,
    ws: FloatArray,
    y: FloatArray,
    use: BoolArray,
    n_classes: int,
    task: str,
    outcome_family: str,
) -> FittedModel:
    """:func:`_fit_response` after the fit rows are read, under the model's kept key."""
    if response in ("binary", "multi"):
        labels = cast(FloatArray, ys.astype(np.int64))
        present = tuple(int(value) for value in np.unique(labels))
        target = np.where(use, y, 0.0).astype(np.int64)
        if len(present) == 1:
            constant = np.zeros(n_classes)
            constant[present[0]] = 1.0
            # A one-class response keeps the constant it predicts.
            if n_classes == 2:
                file_fit(ConstantFit(float(present[0])))
            else:
                file_fit(ConstantClassFit(tuple(float(value) for value in constant)))
            return FittedModel(
                **common,
                learner=None,
                present=present,
                sigma2=0.0,
                target=target,
                constant=constant,
            )
        family = "binomial" if len(present) == 2 else "multinomial"
        learner = _classifier(_instance(template, family))
        if isinstance(learner, GLM):
            with inside_learner():
                learner.fit(xs, labels, ws)
            file_fit(learner)
        else:
            learner = fit_learner(learner, xs, labels, ws, copy=False)
        return FittedModel(**common, learner=learner, present=present, sigma2=0.0, target=target)
    if response == "normal":
        learner = _instance(template, "gaussian")
        assert isinstance(learner, GLM)
        with inside_learner():
            learner.fit(xs, ys.astype(float), ws)
        file_fit(learner)
        residual = ys - learner.predict(xs)
        sigma2 = float(np.sum(ws * residual * residual) / np.sum(ws))
        if not sigma2 > 0.0:
            raise DataError("the residual variance is zero, so the Gaussian law is degenerate")
        return FittedModel(
            **common,
            learner=learner,
            present=(),
            sigma2=sigma2,
            target=np.where(use, y, 0.0),
        )
    values = np.where(use, y, 0.0)
    if task == "classification":
        values = as_target(values, "classification")
        observed = tuple(float(value) for value in np.unique(values[use]))
        if len(observed) == 1:
            # A one-class outcome has no finite binomial fit; it keeps the constant it
            # predicts, as a one-class covariate does (X166-F7).
            file_fit(ConstantFit(observed[0]))
            return FittedModel(
                **common,
                learner=None,
                present=(),
                sigma2=0.0,
                target=values,
                constant=np.array([observed[0]]),
            )
    learner = _instance(template, template.family if isinstance(template, GLM) else outcome_family)
    if isinstance(learner, GLM):
        with inside_learner():
            learner.fit(xs, values[use], ws)
        file_fit(learner)
    else:
        learner = fit_learner(learner, xs, values[use], ws, copy=False)
    return FittedModel(**common, learner=learner, present=(), sigma2=0.0, target=values)


@dataclass(frozen=True)
class GFormulaSettings:
    """What the forward simulation needs beyond the data and the regimens.

    Parameters
    ----------
    n_draws : int
        The copies of each unit behind the estimate.
    n_derivative_draws : int
        The copies of each unit behind the parameter derivatives, at least two.
    covariate_types : mapping or None
        The declared covariate types.
    covariate_learner : object or None
        The template of every covariate model.  ``None`` is a main-terms GLM.
    outcome_learner : object or None
        The outcome model.
    hazard_learner : object or None
        The template of every hazard model.
    treatment_learner : object or None
        The template of every natural-treatment model.
    seed : int
        The simulation seed.
    exact : callable or None
        A test hook, not API.  It is called with the :class:`ModelBook`, the plan and the
        cells, and returns the exact :math:`\\Phi_i` and derivatives (:class:`ExactTerms`) in
        place of the simulation.
    reference : str or None
        The label of the regimen every contrast is taken against.  ``None`` is the first plan.
    """

    n_draws: int
    n_derivative_draws: int
    covariate_types: Mapping[Any, str] | None
    covariate_learner: Learner | None
    outcome_learner: Learner | None
    hazard_learner: Learner | None
    treatment_learner: Learner | None
    seed: int
    exact: Callable[..., ExactTerms] | None = None
    reference: str | None = None


@dataclass(frozen=True)
class ExactTerms:
    """Exact simulation terms for one plan, from a test's enumeration.

    Parameters
    ----------
    phi : FloatArray
        ``(n, C)`` exact regimen means per unit and cell.
    derivatives : dict of str to FloatArray
        By model key, the ``(C, P)`` derivative of the estimate in the model's parameters.
    """

    phi: FloatArray
    derivatives: dict[str, FloatArray]


@dataclass(frozen=True)
class Cell:
    """One reported parameter of a plan: a cause at a horizon.

    Parameters
    ----------
    cause : str or None
        The absorbing cause, or ``None``.
    horizon : int
        The node the parameter is indexed by.
    cause_index : int
        The zero-based cause column, zero when there is one event.
    """

    cause: str | None
    horizon: int
    cause_index: int


def plan_node(regimen: Regimen | DynamicRegimen, time: int) -> tuple[str, Any]:
    """The kind and the declaration of a regimen's node.

    Parameters
    ----------
    regimen : Regimen or DynamicRegimen
        The regimen.
    time : int
        The node, counted from one.

    Returns
    -------
    tuple
        One of ``"label"``, ``"rule"``, ``"policy"``, ``"mtp"``, ``"tilt"`` and the node.
    """
    if isinstance(regimen, Regimen):
        return "label", regimen.at(time)
    node = regimen.plan[time - 1]
    if isinstance(node, Incremental):
        return "tilt", node
    if isinstance(node, POLICY_TYPES):
        return "mtp", node
    if isinstance(node, Stochastic):
        return "policy", node
    if callable(node):
        return "rule", node
    return "label", node


def natural_nodes(data: LongitudinalData, plans: Sequence[Plan]) -> dict[int, bool]:
    """The nodes whose natural treatment the simulation reads, and whether the estimate does.

    Parameters
    ----------
    data : LongitudinalData
        The prepared panel.
    plans : sequence of Plan
        The resolved plans.

    Returns
    -------
    dict of int to bool
        By node counted from one, ``True`` for a tilt node or a modified treatment policy at a
        node ``t >= 2`` (the draw is part of the estimate), ``False`` for a fixed dose or a rule
        that sets a dose (a model for the support diagnostic only).
    """
    needs: dict[int, bool] = {}
    for plan in plans:
        for node in range(1, data.n_times + 1):
            if data.is_held_node(node):
                continue
            kind, _ = plan_node(plan.regimen, node)
            if kind == "tilt" or (kind == "mtp" and node >= 2):
                needs[node] = True
            elif kind in ("label", "rule") and data.is_continuous_node(node):
                needs.setdefault(node, False)
    return needs


def declared_natural(data: LongitudinalData, plans: Sequence[Plan]) -> dict[int, FloatArray]:
    """The declared natural-treatment law of each node the estimate draws a natural treatment at.

    Parameters
    ----------
    data : LongitudinalData
        The prepared panel.
    plans : sequence of Plan
        The resolved plans.

    Returns
    -------
    dict of int to FloatArray
        By node, the ``(n, K)`` declared probabilities in arm-code order.  A node with no
        declaration is absent.

    Raises
    ------
    CapabilityError
        When a declared node has a missing probability on a unit with positive weight.  The
        simulation draws the natural treatment of every unit at the node, and a unit that left
        the study before it has no declared value there.
    """
    return _natural_declarations(data, plans, divided_treatment_at)


def tilted_natural(data: LongitudinalData, plans: Sequence[Plan]) -> dict[int, FloatArray]:
    """The declarations read in the sample at each node the estimate draws a natural treatment.

    Under ``mechanism_law="sample"`` beside weights the node's natural law is the tilt of the
    declaration that :func:`fit_models` estimates.

    Parameters
    ----------
    data : LongitudinalData
        The prepared panel.
    plans : sequence of Plan
        The resolved plans.

    Returns
    -------
    dict of int to FloatArray
        By node, the ``(n, K)`` declared probabilities in arm-code order.

    Raises
    ------
    CapabilityError
        As :func:`declared_natural`.
    """
    return _natural_declarations(data, plans, tilted_treatment_at)


def _natural_declarations(
    data: LongitudinalData, plans: Sequence[Plan], read: Any
) -> dict[int, FloatArray]:
    if data.known_mechanisms is None:
        return {}
    weights = np.asarray(data.weights, dtype=float)
    out: dict[int, FloatArray] = {}
    for node, stacked in natural_nodes(data, plans).items():
        declared = read(data, node)
        if declared is None or not stacked:
            continue
        matrix = np.asarray(declared, dtype=float)
        missing = (weights > 0.0) & ~np.all(np.isfinite(matrix), axis=1)
        if np.any(missing):
            name = data.treatment_names[node - 1]
            raise CapabilityError(
                f"treatment_probabilities at node {name!r} is missing for "
                f"{int(np.count_nonzero(missing))} unit(s). The parametric g-formula draws the "
                "natural treatment of every unit at a tilt or modified-treatment-policy node "
                "from the declared law, including a unit that left the study earlier, and it "
                "has no value to draw from for those units.",
                reason=RefusalReason.INVALID_DECLARATION,
                alternative=(
                    "Declare the probabilities of every unit at that node, or drop the "
                    "declaration there so that a natural-treatment model is fitted."
                ),
            )
        out[node] = matrix
    return out


@dataclass
class ModelBook:
    """Every model of a fit, with the observed design table they were fitted on.

    Parameters
    ----------
    data : LongitudinalData
        The prepared panel.
    variables : tuple of tuple of Variable
        The variables of each node.
    layout : Layout
        Where each part of a history sits in the design table.
    table : FloatArray
        The ``(n, width)`` design table of the observed histories.
    scaler : OutcomeScaler
        The outcome transformation.
    covariate : dict
        The covariate models, keyed by ``(node, position)``.
    outcome : FittedModel or None
        The outcome model of an end-of-study outcome.
    hazard : dict
        The hazard model of each node of a survival outcome.
    treatment : dict
        The natural-treatment model of each node that needs one and declares no mechanism.
    known : dict
        By node, the ``(n, K)`` declared natural-treatment law of a tilt or modified-treatment
        node whose mechanism the data declares.  Such a node has no model and no score term.
    tilted : dict
        By node, the ``(n, K)`` declaration read in the sample beside weights at a tilt or
        modified-treatment node.  The node's model in :attr:`treatment` is then the tilt
        classifier, and the natural law is the declaration composed with it.
    """

    data: LongitudinalData
    variables: tuple[tuple[Variable, ...], ...]
    layout: Layout
    table: FloatArray
    scaler: OutcomeScaler
    covariate: dict[tuple[int, int], FittedModel]
    outcome: FittedModel | None
    hazard: dict[int, FittedModel]
    treatment: dict[int, FittedModel]
    known: dict[int, FloatArray] = field(default_factory=dict)
    tilted: dict[int, FloatArray] = field(default_factory=dict)

    def natural_law(self, node: int, units: IntArray, x: FloatArray) -> FloatArray:
        """``(N, K)`` natural-treatment law of a node at simulated histories ``x``.

        The declaration of each path's unit at a divided node, the declaration composed with
        the tilt classifier at a tilted node, and the natural-treatment model elsewhere.
        """
        if node in self.known:
            return self.known[node][units]
        probabilities = self.treatment[node].class_probabilities(x)
        if node not in self.tilted:
            return probabilities
        declared = self.tilted[node][units]
        product = declared * probabilities
        total = product.sum(axis=1, keepdims=True)
        return np.where(total > 0.0, product / np.where(total > 0.0, total, 1.0), declared)

    def offset(self, node: int, units: IntArray) -> FloatArray | None:
        """The log declaration a tilted node's draw scores against, ``None`` elsewhere."""
        if node not in self.tilted:
            return None
        with np.errstate(divide="ignore"):
            return np.log(self.tilted[node][units])

    @property
    def models(self) -> list[FittedModel]:
        """Every model in stack order: covariates, treatment, outcome, hazards."""
        out = [self.covariate[key] for key in sorted(self.covariate)]
        out += [self.treatment[node] for node in sorted(self.treatment)]
        if self.outcome is not None:
            out.append(self.outcome)
        out += [self.hazard[node] for node in sorted(self.hazard)]
        return out

    @property
    def stacked(self) -> list[FittedModel]:
        """The models whose block joins the stacked curve: read by the estimate and a GLM."""
        return [model for model in self.models if model.stack and model.is_glm]

    @property
    def parametric(self) -> bool:
        """Whether every model the estimate reads is a GLM or a constant."""
        return all(model.parametric for model in self.models if model.stack)

    def projection(self, model: FittedModel) -> FloatArray:
        """The ``(n, P)`` curve term of a stacked model, built afresh: nothing caches it."""
        return model.projection(self.table[:, : model.prefix], self.data.n)

    def curve_terms(self, model: FittedModel, derivatives: FloatArray) -> FloatArray:
        """``(n, k)``: the stacked model's curve term for each derivative column."""
        return model.curve_terms(self.table[:, : model.prefix], self.data.n, derivatives)

    def curve_blocks(
        self, model: FittedModel, blocks: Sequence[FloatArray]
    ) -> Iterator[FloatArray]:
        """The stacked model's ``(n, k_b)`` curve terms for each block, one at a time."""
        return model.curve_blocks(self.table[:, : model.prefix], self.data.n, blocks)

    def design(self, model: FittedModel) -> FloatArray:
        """The observed design a model was fitted on."""
        return self.table[:, : model.prefix]


def _log_width(
    model: FittedModel,
    layout: Layout,
    node: int,
    plans: Sequence[Plan] | None = None,
) -> None:
    """Report a fitted model's width to the log in scope. A constant fits no column."""
    log = width_log()
    if log is None or model.learner is None:
        return
    classes = model.response in ("binary", "multi") or model.task == "classification"
    log.model(
        cast(Role, model.role),
        node,
        model.key,
        learner=model.learner,
        columns=model.prefix,
        weights=model.weights,
        target=model.target.astype(float) if classes else None,
        blocks=tuple(at for at, stop in layout.treatment_stop.items() if stop <= model.prefix),
        plans=plans,
    )


def fit_models(
    data: LongitudinalData,
    plans: Sequence[Plan],
    settings: GFormulaSettings,
    scaler: OutcomeScaler,
    variables: tuple[tuple[Variable, ...], ...],
) -> ModelBook:
    """Fit every conditional model the plans read.

    Parameters
    ----------
    data : LongitudinalData
        The prepared panel.
    plans : sequence of Plan
        The resolved plans, which decide the natural-treatment models.
    settings : GFormulaSettings
        The learners.
    scaler : OutcomeScaler
        The outcome transformation.
    variables : tuple of tuple of Variable
        The typed covariates.

    Returns
    -------
    ModelBook
        The fitted models.
    """
    layout = Layout.build(data, variables)
    table = observed_table(data, variables, layout)
    weights = np.asarray(data.weights, dtype=float)
    covariate: dict[tuple[int, int], FittedModel] = {}
    for node in range(2, data.n_times + 1):
        rows = data.uncensored_through(node - 1) & data.event_free_through(node - 1)
        block = data.time_varying[node - 1]
        for variable in variables[node - 1]:
            if not variable.modelled:
                continue
            start = layout.variable_start[(node, variable.position)]
            if variable.kind == "categorical":
                response, y, n_classes = (
                    "multi",
                    variable.observed_codes(block).astype(float),
                    len(variable.levels),
                )
            elif variable.kind == "binary":
                response, y, n_classes = "binary", variable.observed_values(block), 2
            else:
                response, y, n_classes = "normal", variable.observed_values(block), 0
            if response == "normal" and not (
                settings.covariate_learner is None or isinstance(settings.covariate_learner, GLM)
            ):
                raise normal_learner_refusal("covariate_learner", variable.name)
            covariate[(node, variable.position)] = _fit_response(
                key=f"covariate:{node}:{variable.name}",
                label=f"the model of {variable.name!r} at node {node}",
                role="covariate",
                response=response,
                template=settings.covariate_learner,
                x=table[:, :start],
                y=np.where(rows, y, np.nan),
                weights=weights,
                rows=rows,
                n_classes=n_classes,
            )
            _log_width(covariate[(node, variable.position)], layout, node)
    hazard: dict[int, FittedModel] = {}
    outcome: FittedModel | None = None
    if data.is_survival:
        n_causes = max(len(data.cause_labels), 1)
        for node in range(1, data.n_times + 1):
            rows = data.uncensored_through(node) & data.event_free_through(node - 1)
            if data.cause_event is None:
                codes = data.event[:, node - 1].astype(float)  # type: ignore[index]
            else:
                happened = data.cause_event[:, node - 1, :]
                codes = np.where(happened.any(axis=1), happened.argmax(axis=1) + 1.0, 0.0)
            hazard[node] = _fit_response(
                key=f"hazard:{node}",
                label=f"the hazard model at node {node}",
                role="hazard",
                response="multi",
                template=settings.hazard_learner,
                x=table[:, : layout.node_stop[node]],
                y=np.where(rows, codes, np.nan),
                weights=weights,
                rows=rows,
                n_classes=n_causes + 1,
            )
            _log_width(hazard[node], layout, node)
    else:
        rows = data.uncensored_through(data.n_times)
        scaled = scaler.scale(np.nan_to_num(data.outcome, nan=0.0))
        task = "classification" if data.family == "binomial" else "regression"
        outcome = _fit_response(
            key="outcome",
            label=f"the outcome model of {data.outcome_name!r}",
            role="outcome",
            response="mean",
            template=settings.outcome_learner,
            x=table,
            y=np.where(rows & np.isfinite(data.outcome), scaled, np.nan),
            weights=weights,
            rows=rows,
            task=task,
            outcome_family="binomial" if data.family == "binomial" else "gaussian",
        )
        _log_width(outcome, layout, data.n_times)
    treatment: dict[int, FittedModel] = {}
    needs = natural_nodes(data, plans)
    known = declared_natural(data, plans)
    tilted = tilted_natural(data, plans)
    for node, stacked in sorted(needs.items()):
        if node in known:
            continue
        rows = (
            data.uncensored_through(node - 1)
            & data.event_free_through(node - 1)
            & np.isfinite(data.treatment[:, node - 1])
        )
        observed = data.treatment[:, node - 1]
        continuous = data.is_continuous_node(node)
        n_levels = 0 if continuous else len(data.treatment_levels[node - 1])
        template = settings.treatment_learner if stacked else None
        if continuous and stacked and not (template is None or isinstance(template, GLM)):
            raise normal_learner_refusal("treatment_learner", data.treatment_names[node - 1])
        node_weights = weights
        if node in tilted:
            # The tilt classifier: the natural-treatment model fitted with weights
            # w / g0(A_t | H_t), rescaled to mean one on its rows, whose composition with
            # the declaration is the tilted law (Bayes' rule).
            codes = np.nan_to_num(observed, nan=0.0).astype(np.int64)
            chance = np.nan_to_num(tilted[node], nan=1.0)[np.arange(data.n), codes]
            fit = rows & (weights > 0.0)
            node_weights = np.where(fit, weights / np.where(fit, chance, 1.0), 0.0)
            node_weights = node_weights / float(np.mean(node_weights[fit]))
        treatment[node] = _fit_response(
            key=f"treatment:{node}",
            label=f"the natural-treatment model of {data.treatment_names[node - 1]!r}",
            role="treatment",
            response="normal" if continuous else ("binary" if n_levels == 2 else "multi"),
            template=template,
            x=table[:, : layout.natural_prefix(node)],
            y=np.where(rows, observed, np.nan),
            weights=node_weights,
            rows=rows,
            n_classes=n_levels,
            stack=stacked,
        )
        if stacked:
            readers = [plan for plan in plans if natural_nodes(data, [plan]).get(node)]
            _log_width(treatment[node], layout, node, readers)
    return ModelBook(
        data,
        variables,
        layout,
        table,
        scaler,
        covariate,
        outcome,
        hazard,
        treatment,
        known,
        tilted,
    )


def plan_models(
    data: LongitudinalData,
    plans: Sequence[Plan],
    settings: GFormulaSettings,
    *,
    nominal: bool = False,
) -> list[tuple[str, str, Any]]:
    """The fits :func:`fit_models` makes, counted without fitting.

    One fit per modelled covariate, hazard or outcome node and natural-treatment node, on
    the same rows; a binary or categorical response with one class present fits nothing.

    Parameters
    ----------
    data : LongitudinalData
        The prepared panel.
    plans : sequence of Plan
        The resolved plans, which decide the natural-treatment models.
    settings : GFormulaSettings
        The learners.
    nominal : bool
        Count each fit at the learner's nominal counts, with no one-class skip: a bootstrap
        replicate's.

    Returns
    -------
    list of tuple
        ``(role, name, Count)`` per fitted model, with ``role`` one of ``"covariate"``,
        ``"hazard"``, ``"outcome"`` and ``"treatment"`` and ``name`` the printed name of the
        learner the model fits (a GLM for a Gaussian response, whatever was passed).
    """
    from .._planned_fits import count_learner
    from .._summary._learners import learner_name

    variables = resolve_covariates(data, settings.covariate_types)
    weights = np.asarray(data.weights, dtype=float)
    out: list[tuple[str, str, Any]] = []

    def one(role: str, template: Learner | None, y: FloatArray, rows: BoolArray, kind: str) -> None:
        use = rows & (weights > 0.0) & np.isfinite(y)
        if not np.any(use):
            raise DataError(
                f"the {role} model: no fit row has a positive weight and an observed value"
            )
        values = y[use]
        if kind in ("binary", "multi") and not nominal and np.unique(values).size == 1:
            return
        learner = GLM() if template is None else template
        if kind in ("binary", "multi"):
            learner = _classifier(learner)
        target = values if kind != "normal" else None
        out.append((role, learner_name(learner), count_learner(learner, target, nominal=nominal)))

    for node in range(2, data.n_times + 1):
        rows = data.uncensored_through(node - 1) & data.event_free_through(node - 1)
        block = data.time_varying[node - 1]
        for variable in variables[node - 1]:
            if not variable.modelled:
                continue
            if variable.kind == "categorical":
                kind, y = "multi", variable.observed_codes(block).astype(float)
            elif variable.kind == "binary":
                kind, y = "binary", variable.observed_values(block)
            else:
                kind, y = "normal", variable.observed_values(block)
            if kind == "normal" and not (
                settings.covariate_learner is None or isinstance(settings.covariate_learner, GLM)
            ):
                raise normal_learner_refusal("covariate_learner", variable.name)
            template = None if kind == "normal" else settings.covariate_learner
            one("covariate", template, np.where(rows, y, np.nan), rows, kind)
    if data.is_survival:
        for node in range(1, data.n_times + 1):
            rows = data.uncensored_through(node) & data.event_free_through(node - 1)
            if data.cause_event is None:
                codes = data.event[:, node - 1].astype(float)  # type: ignore[index]
            else:
                happened = data.cause_event[:, node - 1, :]
                codes = np.where(happened.any(axis=1), happened.argmax(axis=1) + 1.0, 0.0)
            one("hazard", settings.hazard_learner, np.where(rows, codes, np.nan), rows, "multi")
    else:
        rows = data.uncensored_through(data.n_times) & np.isfinite(data.outcome)
        y = np.nan_to_num(data.outcome, nan=0.0).astype(float)
        one("outcome", settings.outcome_learner, np.where(rows, y, np.nan), rows, "mean")
    needs = natural_nodes(data, plans)
    known = declared_natural(data, plans)
    for node, stacked in sorted(needs.items()):
        if node in known:
            continue
        rows = (
            data.uncensored_through(node - 1)
            & data.event_free_through(node - 1)
            & np.isfinite(data.treatment[:, node - 1])
        )
        continuous = data.is_continuous_node(node)
        n_levels = 0 if continuous else len(data.treatment_levels[node - 1])
        template = settings.treatment_learner if stacked else None
        if continuous and stacked and not (template is None or isinstance(template, GLM)):
            raise normal_learner_refusal("treatment_learner", data.treatment_names[node - 1])
        kind = "normal" if continuous else ("binary" if n_levels == 2 else "multi")
        one(
            "treatment",
            None if kind == "normal" else template,
            np.where(rows, data.treatment[:, node - 1], np.nan),
            rows,
            kind,
        )
    return out


def normal_learner_refusal(argument: str, name: str) -> CapabilityError:
    """The refusal of a learner that is not a GLM on a Gaussian response.

    Parameters
    ----------
    argument : str
        The keyword that carried the learner, such as ``"covariate_learner"``.
    name : str
        The Gaussian column.

    Returns
    -------
    CapabilityError
        The refusal, with the ``INVALID_DECLARATION`` code.
    """
    return CapabilityError(
        f"{argument}= is not a GLM, and {name!r} is Gaussian. The forward draw of a Gaussian "
        "column needs the residual variance of the fit, and a learner other than a GLM gives "
        "only an in-sample residual that understates it.",
        reason=RefusalReason.INVALID_DECLARATION,
        alternative=f"Leave {argument}= at its GLM default, or pass a GLM.",
    )


# ----------------------------------------------------------------------------------- simulation


@dataclass
class _Draw:
    """One drawn quantity of a chunk: its model, its value, and an odds tilt's multiplier."""

    model: FittedModel
    value: FloatArray
    tilt: float | None = None
    offset: FloatArray | None = None


@dataclass
class _Paths:
    """The simulated histories of a chunk of units under one plan."""

    units: IntArray
    copies: IntArray
    table: FloatArray
    values: dict[str, FloatArray]
    labels: dict[int, Any] = field(default_factory=dict)
    draws: list[_Draw] = field(default_factory=list)

    @property
    def n(self) -> int:
        """The number of simulated histories in the chunk."""
        return int(self.units.size)


def _categorical(probabilities: FloatArray, uniforms: FloatArray) -> FloatArray:
    """Inverse-CDF draw of a class index: the first class whose cumulative mass exceeds ``u``."""
    cumulative = np.cumsum(probabilities, axis=1)
    index = (uniforms[:, None] >= cumulative).sum(axis=1)
    return np.asarray(np.minimum(index, probabilities.shape[1] - 1), dtype=float)


@dataclass(frozen=True)
class SupportRow:
    """The support of a fixed or rule-set dose at one continuous node.

    Parameters
    ----------
    plan : str
        The regimen label.
    node : int
        The node, counted from one.
    name : str
        The treatment column.
    dose : float or None
        The fixed dose, or ``None`` when a rule sets the dose from the history.
    off_support : float
        The weighted share of simulated histories whose fitted mean dose lies more than
        :data:`SUPPORT_Z` fitted standard deviations from the dose.  A rule sets the dose of
        each simulated history.
    window : float
        The weighted share of observed doses within :data:`SUPPORT_Z` fitted standard deviations
        of the dose.  A rule sets the dose of each observed history.
    """

    plan: str
    node: int
    name: str
    dose: float | None
    off_support: float
    window: float


class _Simulator:
    """Forward simulation of one plan from the fitted models, on one stream."""

    def __init__(
        self,
        book: ModelBook,
        plan: Plan,
        seed: int,
        stream: int,
        *,
        check_span: bool = False,
    ) -> None:
        self.book = book
        self.data = book.data
        self.layout = book.layout
        self.plan = plan
        self.regimen = plan.regimen
        self.seed = seed
        self.stream = stream
        self.check_span = check_span
        self.leaving: dict[str, int] = {}
        self.off_support: dict[int, float] = {}
        data = self.data
        self._observed: dict[tuple[int, int], FloatArray] = {}
        for node in range(1, data.n_times + 1):
            block = data.time_varying[node - 1]
            for variable in book.variables[node - 1]:
                if node == 1 or not variable.modelled:
                    self._observed[(node, variable.position)] = (
                        variable.observed_codes(block).astype(float)
                        if variable.kind == "categorical"
                        else variable.observed_values(block)
                    )
        self._levels = [
            self._level_array(node) if not data.is_continuous_node(node) else None
            for node in range(1, data.n_times + 1)
        ]

    def _level_array(self, node: int) -> Any:
        levels = self.data.treatment_levels[node - 1]
        array = np.empty(len(levels), dtype=object)
        for index, level in enumerate(levels):
            array[index] = level
        return array

    # -------------------------------------------------------------------------- one chunk

    def simulate(self, units: IntArray, copies: int, path_weight: FloatArray) -> _Paths:
        """Simulate ``copies`` histories of every unit in ``units``."""
        data, layout, book = self.data, self.layout, self.book
        rows = np.repeat(units, copies)
        copy_index = np.tile(np.arange(copies), units.size)
        table = np.zeros((rows.size, layout.width))
        table[:, : layout.n_baseline] = book.table[rows, : layout.n_baseline]
        baseline = np.nan_to_num(data.baseline[rows], nan=0.0)
        values: dict[str, FloatArray] = {
            name: baseline[:, index] for index, name in enumerate(data.baseline_names)
        }
        paths = _Paths(rows, copy_index, table, values)
        for node in range(1, data.n_times + 1):
            for variable in book.variables[node - 1]:
                start = layout.variable_start[(node, variable.position)]
                if (node, variable.position) in self._observed:
                    payload = self._observed[(node, variable.position)][rows]
                else:
                    payload = self._draw_covariate(paths, node, variable, start)
                write_variable(table, layout, variable, payload)
                values.update(variable.frame_values(payload))
            self._set_treatment(paths, node, path_weight)
        return paths

    def _uniforms(self, paths: _Paths, node: int, column: int) -> FloatArray:
        return counter_uniforms(self.seed, self.stream, paths.units, paths.copies, node, column)

    def _span(self, model: FittedModel, x: FloatArray) -> None:
        """Count the simulated rows that leave the span an aliased column held at the fit."""
        if not self.check_span or not model.aliased:
            return
        count = int(np.count_nonzero(model.outside_span(x)))
        if count:
            self.leaving[model.key] = self.leaving.get(model.key, 0) + count

    def _draw_covariate(
        self, paths: _Paths, node: int, variable: Variable, start: int
    ) -> FloatArray:
        model = self.book.covariate[(node, variable.position)]
        x = paths.table[:, :start]
        self._span(model, x)
        uniforms = self._uniforms(paths, node, variable.position)
        if model.response == "binary":
            drawn = (uniforms < model.class_probabilities(x)[:, 1]).astype(float)
        elif model.response == "multi":
            drawn = _categorical(model.class_probabilities(x), uniforms)
        else:
            drawn = model.mean(x) + np.sqrt(model.sigma2) * ndtri(uniforms)
        paths.draws.append(_Draw(model, drawn))
        return drawn

    # ------------------------------------------------------------------------- treatment

    def _history_frame(self, paths: _Paths, node: int) -> Any:
        names = self.data.history_names(node)
        return self.data.frame_like({name: paths.values[name] for name in names})

    def _policy_frame(self, paths: _Paths, node: int) -> Any:
        data = self.data
        payload = {name: paths.values[name] for name in data.history_names(node)}
        for earlier in range(1, min(node, data.n_decisions + 1)):
            payload[data.treatment_names[earlier - 1]] = paths.labels[earlier]
        return data.frame_like(payload)

    def _code_of(self, node: int, label: object) -> int:
        levels = self.data.treatment_levels[node - 1]
        for code, level in enumerate(levels):
            if bool(level == label):
                return code
        raise DataError(
            f"regimen {self.plan.label!r} assigns {label!r} at time {node}; treatment column "
            f"{self.data.decision_name(node)!r} has levels {list(levels)!r}"
        )

    def _codes_of(self, node: int, arms: Any) -> FloatArray:
        levels = self.data.treatment_levels[node - 1]
        raw = np.asarray(arms, dtype=object)
        codes = np.zeros(raw.size)
        matched = np.zeros(raw.size, dtype=bool)
        for code, level in enumerate(levels):
            if isinstance(level, tuple):
                here = np.fromiter((value == level for value in raw), bool, raw.size)
            else:
                here = np.asarray(raw == level, dtype=bool)
            codes[here & ~matched] = float(code)
            matched |= here
        if not np.all(matched):
            value = raw[int(np.flatnonzero(~matched)[0])]
            raise DataError(
                f"regimen {self.plan.label!r} assigns {value!r} at time {node} on a simulated "
                f"history; treatment column {self.data.decision_name(node)!r} has levels "
                f"{list(levels)!r}"
            )
        return codes

    def _set_treatment(self, paths: _Paths, node: int, path_weight: FloatArray) -> None:
        data, layout = self.data, self.layout
        if data.is_held_node(node):
            paths.labels[node] = paths.labels[1]
            return
        kind, declared = plan_node(self.regimen, node)
        continuous = data.is_continuous_node(node)
        n = paths.n
        if kind == "label":
            if continuous:
                value = np.full(n, float(declared))
                self._record_support(paths, node, float(declared), path_weight)
            else:
                value = np.full(n, float(self._code_of(node, declared)))
        elif kind == "rule" and continuous:
            value = self._rule_dose(paths, node, declared)
            self._record_support(paths, node, value, path_weight)
        elif kind == "rule":
            returned = declared(self._history_frame(paths, node))
            arms = np.asarray(_as_array(returned), dtype=object)
            if arms.ndim != 1 or arms.shape[0] != n:
                raise DataError(
                    f"the rule at time {node} of regimen {self.plan.label!r} returned "
                    f"{arms.shape} assignments for {n} simulated histories; it must return one "
                    "arm per row"
                )
            value = self._codes_of(node, arms)
        elif kind == "policy":
            value = _categorical(
                self._policy_density(paths, node, declared),
                self._uniforms(paths, node, _COL_TREATMENT),
            )
        elif kind == "tilt":
            factors = self.plan.tilt_factors(node)
            value = self._tilted(paths, node, float(factors[1] / factors[0]))
        else:
            value = self._modified(paths, node, declared, continuous)
        write_treatment(paths.table, layout, data, node, value)
        if continuous:
            paths.labels[node] = value
        else:
            levels = self._levels[node - 1]
            assert levels is not None
            paths.labels[node] = levels[value.astype(np.int64)]

    def _rule_dose(self, paths: _Paths, node: int, rule: Callable[[Any], Any]) -> FloatArray:
        """The dose a known rule sets on each simulated history, which draws nothing."""
        where = f"the rule at time {node} of regimen {self.plan.label!r}"
        returned = rule(self._history_frame(paths, node))
        try:
            dose = np.asarray(_as_array(returned), dtype=float)
        except (TypeError, ValueError) as error:
            raise DataError(f"{where} returned a value that is not a number") from error
        if dose.ndim != 1 or dose.shape[0] != paths.n:
            raise DataError(
                f"{where} returned {dose.shape} doses for {paths.n} simulated histories; it "
                "must return one dose per row"
            )
        if not np.all(np.isfinite(dose)):
            raise DataError(f"{where} returned a dose that is not finite on a simulated history")
        return dose

    def _policy_density(self, paths: _Paths, node: int, declared: Stochastic) -> FloatArray:
        data = self.data
        label = f"the policy at time {node} of regimen {self.plan.label!r}"
        levels = tuple(data.treatment_levels[node - 1])
        returned = declared.density_fn(self._policy_frame(paths, node))
        if hasattr(returned, "columns") and not isinstance(returned, np.ndarray):
            returned = _frame_by_level(
                returned, levels, label=label, name=data.treatment_names[node - 1]
            )
        density = np.asarray(_as_array(returned), dtype=float)
        if density.shape != (paths.n, len(levels)):
            raise DataError(
                f"{label} returned shape {density.shape}; expected {(paths.n, len(levels))} "
                "on the simulated histories"
            )
        check_regime_density(density, label=label)
        return density

    def _tilted(self, paths: _Paths, node: int, delta: float) -> FloatArray:
        declared = self.book.known.get(node)
        if declared is not None:
            # A declared mechanism has no parameter, so the tilted draw has no score term.
            natural = declared[paths.units, 1]
            tilted = delta * natural / (delta * natural + 1.0 - natural)
            return (self._uniforms(paths, node, _COL_TREATMENT) < tilted).astype(float)
        model = self.book.treatment[node]
        x = paths.table[:, : model.prefix]
        self._span(model, x)
        natural = self.book.natural_law(node, paths.units, x)[:, 1]
        tilted = delta * natural / (delta * natural + 1.0 - natural)
        drawn = (self._uniforms(paths, node, _COL_TREATMENT) < tilted).astype(float)
        paths.draws.append(
            _Draw(model, drawn, tilt=delta, offset=self.book.offset(node, paths.units))
        )
        return drawn

    def _modified(self, paths: _Paths, node: int, declared: Any, continuous: bool) -> FloatArray:
        data = self.data
        n = paths.n
        if node == 1:
            natural = np.nan_to_num(data.treatment[paths.units, 0], nan=0.0)
        elif node in self.book.known:
            natural = _categorical(
                self.book.known[node][paths.units], self._uniforms(paths, node, _COL_NATURAL)
            )
        else:
            model = self.book.treatment[node]
            x = paths.table[:, : model.prefix]
            self._span(model, x)
            uniforms = self._uniforms(paths, node, _COL_NATURAL)
            if continuous:
                natural = model.mean(x) + np.sqrt(model.sigma2) * ndtri(uniforms)
            else:
                natural = _categorical(self.book.natural_law(node, paths.units, x), uniforms)
            paths.draws.append(_Draw(model, natural, offset=self.book.offset(node, paths.units)))
        frame = lazy_frame(lambda: self._policy_frame(paths, node))
        branches = policy_branches(declared)
        probabilities = np.array([probability for probability, _ in branches])
        if len(branches) > 1:
            branch = _categorical(
                np.tile(probabilities, (n, 1)), self._uniforms(paths, node, _COL_BRANCH)
            ).astype(np.int64)
        else:
            branch = np.zeros(n, dtype=np.int64)
        value = np.zeros(n)
        if continuous:
            for index, (_, member) in enumerate(branches):
                assigned = np.asarray(member.assign(natural, frame), dtype=float).reshape(-1)
                value = np.where(branch == index, assigned, value)
            return value
        where = f"node {data.treatment_names[node - 1]!r} at time {node}"
        maps = discrete_assignments(
            declared, data.treatment_levels[node - 1], frame, np.ones(n, dtype=bool), where=where
        )
        rows = np.arange(n)
        for index, (_, codes) in enumerate(maps):
            value = np.where(branch == index, codes[rows, natural.astype(np.int64)], value)
        return value

    def _record_support(
        self, paths: _Paths, node: int, dose: float | FloatArray, path_weight: FloatArray
    ) -> None:
        """Accumulate the weighted share of simulated histories off the support of the dose.

        ``dose`` is the fixed dose, or the dose a rule set on each simulated history.
        """
        model = self.book.treatment.get(node)
        if model is None or not self.check_span:
            return
        mean = model.mean(paths.table[:, : model.prefix])
        off = np.abs(dose - mean) / np.sqrt(model.sigma2) > SUPPORT_Z
        self.off_support[node] = self.off_support.get(node, 0.0) + float(path_weight[off].sum())


# ----------------------------------------------------------------------------- the functional


def _cells(data: LongitudinalData, horizons: Sequence[int]) -> list[Cell]:
    causes: tuple[str | None, ...] = data.cause_labels or (None,)
    return [
        Cell(cause, int(horizon), index)
        for index, cause in enumerate(causes)
        for horizon in horizons
    ]


class _Functional:
    """The outcome functional of a simulated history, and its pathwise derivatives."""

    def __init__(self, book: ModelBook, cells: Sequence[Cell]) -> None:
        self.book = book
        self.cells = list(cells)

    def zero_derivatives(self) -> dict[str, FloatArray]:
        """Zeroed ``(C, P)`` accumulators for every stacked GLM block."""
        return {
            model.key: np.zeros((len(self.cells), model.n_parameters))
            for model in self.book.stacked
        }

    def evaluate(
        self,
        table: FloatArray,
        *,
        path_weight: FloatArray | None = None,
        derivatives: dict[str, FloatArray] | None = None,
        span: Callable[[FittedModel, FloatArray], None] | None = None,
    ) -> FloatArray:
        """``(N, C)`` functional values, adding pathwise derivatives into ``derivatives``."""
        book = self.book
        if book.outcome is not None:
            model = book.outcome
            x = table[:, : model.prefix]
            if span is not None:
                span(model, x)
            if derivatives is not None and model.stack and model.is_glm:
                assert path_weight is not None
                derivatives[model.key] += model.mean_derivative(x, path_weight)[None, :]
            return model.mean(x).reshape(-1, 1)
        return self._survival(table, path_weight, derivatives, span)

    def _survival(
        self,
        table: FloatArray,
        path_weight: FloatArray | None,
        derivatives: dict[str, FloatArray] | None,
        span: Callable[[FittedModel, FloatArray], None] | None,
    ) -> FloatArray:
        book = self.book
        data = book.data
        n_times = data.n_times
        n_causes = max(len(data.cause_labels), 1)
        hazards = np.zeros((table.shape[0], n_times, n_causes))
        for node in range(1, n_times + 1):
            model = book.hazard[node]
            x = table[:, : model.prefix]
            if span is not None:
                span(model, x)
            hazards[:, node - 1, :] = model.class_probabilities(x)[:, 1:]
        total = hazards.sum(axis=2)
        survival = np.ones((table.shape[0], n_times + 1))
        survival[:, 1:] = np.cumprod(1.0 - total, axis=1)
        incidence = np.cumsum(survival[:, :n_times, None] * hazards, axis=1)
        values = np.column_stack(
            [incidence[:, cell.horizon - 1, cell.cause_index] for cell in self.cells]
        )
        if derivatives is None:
            return np.asarray(values, dtype=float)
        assert path_weight is not None
        for node in range(1, n_times + 1):
            model = book.hazard[node]
            if not (model.stack and model.is_glm):
                continue
            tails = {node: np.zeros((table.shape[0], n_causes))}
            exclusive = survival[:, node - 1]
            running = tails[node]
            for later in range(node + 1, n_times + 1):
                running = running + exclusive[:, None] * hazards[:, later - 1, :]
                tails[later] = running
                exclusive = exclusive * (1.0 - total[:, later - 1])
            reached = [i for i, cell in enumerate(self.cells) if cell.horizon >= node]
            if not reached:
                continue
            class_weights = np.zeros((table.shape[0], n_causes + 1, len(reached)))
            for column, index in enumerate(reached):
                cell = self.cells[index]
                class_weights[:, cell.cause_index + 1, column] = path_weight * survival[:, node - 1]
                class_weights[:, 0, column] = path_weight * tails[cell.horizon][:, cell.cause_index]
            derivatives[model.key][reached] += model.class_derivative(
                table[:, : model.prefix], class_weights
            )
        return np.asarray(values, dtype=float)


# --------------------------------------------------------------------------------- plan result


@dataclass
class _PlanResult:
    """One plan's simulation: the unit means, the derivatives and the stream-1 copies."""

    phi: FloatArray
    derivatives: dict[str, FloatArray]
    copy_values: FloatArray
    support: list[SupportRow]
    exact: bool = False


def _chunk_units(n: int, copies: int, width: int) -> int:
    """Units per chunk so a chunk's tables stay near :data:`_CHUNK_ELEMENTS`."""
    return max(1, min(n, _CHUNK_ELEMENTS // max(1, copies * (width + 60))))


def _refuse_aliased(plan: Plan, book: ModelBook, simulator: _Simulator) -> None:
    """Refuse a regimen whose simulated histories leave the span of an aliased GLM column."""
    if not simulator.leaving:
        return
    by_key = {model.key: model for model in book.models}
    key = next(iter(simulator.leaving))
    raise DataError(
        f"regimen {plan.label!r} is not identified by the parametric g-formula at "
        f"{by_key[key].label}: the GLM's fit rows hold a covariate column that is constant or a "
        "combination of other columns, so it has no coefficient, and "
        f"{simulator.leaving[key]} simulated row(s) depart from that relation. No unit with "
        "those histories follows the regimen, so its mean would assume the column has no "
        "effect. Remove the regimen, or remove the column from the design"
    )


def _simulate_plan(
    book: ModelBook,
    plan: Plan,
    cells: Sequence[Cell],
    settings: GFormulaSettings,
) -> _PlanResult:
    """Simulate one plan on both streams, or take the exact terms a test supplies."""
    data = book.data
    n, n_cells = data.n, len(cells)
    weights = np.asarray(data.weights, dtype=float)
    total_weight = float(weights.sum())
    functional = _Functional(book, cells)
    if settings.exact is not None:
        terms = settings.exact(book, plan, list(cells))
        return _PlanResult(
            np.asarray(terms.phi, dtype=float),
            {key: np.asarray(value, dtype=float) for key, value in terms.derivatives.items()},
            np.zeros((n, settings.n_derivative_draws, n_cells)),
            [],
            exact=True,
        )
    # Stream 0: the copies behind the unit means.
    m = settings.n_draws
    estimate = _Simulator(book, plan, settings.seed, STREAM_ESTIMATE, check_span=True)
    phi = np.zeros((n, n_cells))
    step = _chunk_units(n, m, book.layout.width)
    for first in range(0, n, step):
        units = np.arange(first, min(first + step, n), dtype=np.int64)
        path_weight = np.repeat(weights[units], m) / (total_weight * m)
        paths = estimate.simulate(units, m, path_weight)
        values = functional.evaluate(paths.table, span=estimate._span)
        phi[units] = values.reshape(units.size, m, n_cells).mean(axis=1)
        del paths, values  # one chunk at a time
    _refuse_aliased(plan, book, estimate)
    # Stream 1: the copies behind the derivatives, with the leave-one-copy-out baseline.
    m_d = settings.n_derivative_draws
    derivative = _Simulator(book, plan, settings.seed, STREAM_DERIVATIVE, check_span=True)
    derivatives = functional.zero_derivatives()
    copy_values = np.zeros((n, m_d, n_cells))
    step = _chunk_units(n, m_d, book.layout.width)
    for first in range(0, n, step):
        units = np.arange(first, min(first + step, n), dtype=np.int64)
        path_weight = np.repeat(weights[units], m_d) / (total_weight * m_d)
        paths = derivative.simulate(units, m_d, path_weight)
        values = functional.evaluate(
            paths.table, span=derivative._span, path_weight=path_weight, derivatives=derivatives
        )
        per_unit = values.reshape(units.size, m_d, n_cells)
        copy_values[units] = per_unit
        totals = np.repeat(per_unit.sum(axis=1), m_d, axis=0)
        adjusted = (m_d * values - totals) / (m_d - 1)
        for draw in paths.draws:
            model = draw.model
            if not (model.stack and model.is_glm):
                continue
            derivatives[model.key] += model.draw_derivative(
                paths.table[:, : model.prefix],
                draw.value,
                adjusted * path_weight[:, None],
                draw.tilt,
                draw.offset,
            )
        del paths, values, per_unit, totals, adjusted  # one chunk at a time
    _refuse_aliased(plan, book, derivative)
    support = _support_rows(book, plan, estimate)
    return _PlanResult(phi, derivatives, copy_values, support)


def _support_rows(book: ModelBook, plan: Plan, simulator: _Simulator) -> list[SupportRow]:
    """The support diagnostic of each fixed or rule-set dose of a plan.

    A rule sets the dose of each observed history too, and that dose is the centre of its window.
    """
    data = book.data
    rows: list[SupportRow] = []
    for node, off_support in sorted(simulator.off_support.items()):
        model = book.treatment[node]
        kind, declared = plan_node(plan.regimen, node)
        dose = float(declared) if kind == "label" else None
        centre = np.asarray(plan.values[:, node - 1], dtype=float) if dose is None else dose
        observed = data.treatment[:, node - 1]
        fit = model.rows & np.isfinite(observed)
        near = np.abs(np.where(fit, observed, 0.0) - centre) <= SUPPORT_Z * np.sqrt(model.sigma2)
        weights = np.where(fit, data.weights, 0.0)
        window = float(np.sum(weights * near) / np.sum(weights))
        rows.append(
            SupportRow(
                plan.label,
                node,
                data.treatment_names[node - 1],
                dose,
                float(off_support),
                window,
            )
        )
    return rows


# ------------------------------------------------------------------------------------ report


@dataclass(frozen=True)
class ModelRecord:
    """One fitted model, as the report lists it.

    Parameters
    ----------
    key : str
        The model's unique name.
    label : str
        The name a message uses.
    role : str
        ``"covariate"``, ``"outcome"``, ``"hazard"`` or ``"treatment"``.
    response : str
        ``"binary"``, ``"multi"``, ``"normal"`` or ``"mean"``.
    learner : str
        The learner's class name, or ``"constant"`` for a response with one observed class.
    stacked : bool
        Whether the estimate reads the model.
    parametric : bool
        Whether the stacked equations read the model.
    n_rows : int
        The rows the model was fitted on.
    n_parameters : int
        The length of its parameter vector in the stacked equations.
    """

    key: str
    label: str
    role: str
    response: str
    learner: str
    stacked: bool
    parametric: bool
    n_rows: int
    n_parameters: int


@dataclass(frozen=True)
class GFormulaReport:
    """What a parametric g-formula fit simulated, and how much of the interval it is.

    Parameters
    ----------
    n_draws : int
        The simulated histories per unit behind each estimate.
    n_derivative_draws : int
        The simulated histories per unit behind each derivative.
    seed : int
        The simulation seed.
    covariate_types : tuple of tuple
        ``(node, variable, type)`` of every modelled covariate.
    orders : tuple of tuple of str
        The draw order of the variables of each node.
    models : tuple of ModelRecord
        Every fitted model.
    parametric : bool
        Whether every model the estimate reads is a GLM.
    model_reliance : str or None
        The statement that a fixed or rule-set continuous dose makes, ``None`` without one.
    support : tuple of SupportRow
        The support of each fixed or rule-set dose.
    monte_carlo_share : dict of str to float
        By parameter name, the share of the curve's variance that the simulation contributes.
    """

    n_draws: int
    n_derivative_draws: int
    seed: int
    covariate_types: tuple[tuple[int, str, str], ...]
    orders: tuple[tuple[str, ...], ...]
    models: tuple[ModelRecord, ...]
    parametric: bool
    model_reliance: str | None
    support: tuple[SupportRow, ...]
    monte_carlo_share: dict[str, float] = field(default_factory=dict)

    @property
    def max_share(self) -> float:
        """The largest Monte Carlo share over the reported parameters."""
        shares = [value for value in self.monte_carlo_share.values() if np.isfinite(value)]
        return max(shares) if shares else float("nan")

    def summary(self, *, detail: Detail = "short") -> Summary:
        """The models, the simulation's share of the variance and the support of set doses.

        Parameters
        ----------
        detail : {"short", "full"}, default "short"
            ``"full"`` adds how to read each table.

        Returns
        -------
        Summary
            The summary. It prints as text and renders as HTML in a notebook.
        """
        from ._gformula_summary import gformula_report_summary

        return gformula_report_summary(self, check_detail(detail))

    def __repr__(self) -> str:
        from ._gformula_summary import gformula_report_repr

        return gformula_report_repr(self)

    def _repr_html_(self) -> str:
        return self.summary().as_html()


def monte_carlo_share(
    data: LongitudinalData, fits: Sequence[RegimenFit], curve: FloatArray
) -> float:
    """The share of a parameter's curve variance that the simulation contributes.

    The within-unit variance of the stream-1 copies, divided by the number of copies behind the
    estimate, is the simulation variance of each unit's mean.  The units are independent given
    the data, so the simulation variance of the estimate adds over units.  A contrast reads the
    difference of the two regimens' copies, which share their uniforms.

    Parameters
    ----------
    data : LongitudinalData
        The prepared panel.
    fits : sequence of RegimenFit
        The fit behind a level, or the fit and its reference behind a contrast.
    curve : FloatArray
        The parameter's curve, on the scale of the fits.

    Returns
    -------
    float
        ``nan`` when a fit holds no simulation, else a share in ``[0, 1]``.
    """
    simulations = [fit.simulation for fit in fits]
    if any(simulation is None for simulation in simulations):
        return float("nan")
    first = simulations[0]
    assert first is not None
    copy_variance = first.contrast_variance if len(fits) == 2 else first.variance
    if copy_variance is None:
        return float("nan")
    per_unit = np.asarray(copy_variance, dtype=float) / first.n_draws
    weights = np.asarray(data.weights, dtype=float)
    weights = weights / weights.mean()
    simulated = float(np.sum(weights**2 * per_unit))
    if data.cluster is None:
        total = float(np.sum(curve**2))
    else:
        total = float(np.sum(np.bincount(data.cluster, weights=curve) ** 2))
    return float(min(1.0, simulated / total)) if total > 0.0 else float("nan")


# ------------------------------------------------------------------------------------ driver


def _constant_nodes(book: ModelBook, data: LongitudinalData) -> tuple[int, ...]:
    """The nodes whose pooled outcome or hazard model saw one value (X166-F7).

    An end-of-study outcome is the last node's model; a survival fit has a hazard model at each
    node, and one with no event on its rows is the constant "no event".
    """
    if book.outcome is not None:
        if data.family != "binomial":
            from ..inference.influence import one_value

            rows = data.uncensored_through(data.n_times) & (data.weights > 0)
            values = data.outcome_at(data.n_times)[rows]
            return (
                (data.n_times,)
                if one_value(values, float(np.max(np.abs(values), initial=0.0)))
                else ()
            )
        return (data.n_times,) if book.outcome.constant is not None else ()
    return tuple(node for node, model in sorted(book.hazard.items()) if model.constant is not None)


def _regimen_fit(
    data: LongitudinalData,
    plan: Plan,
    mechanism: Mechanism,
    g_bounds: tuple[float, float],
    cell: Cell,
    psi: float,
    curve: FloatArray,
    simulation: FitSimulation,
    *,
    constant_nodes: tuple[int, ...] = (),
) -> RegimenFit:
    """One cell's :class:`RegimenFit`: the estimate and curve, with the diagnostic steps.

    ``constant_nodes`` are the nodes whose pooled outcome or hazard model saw one value
    (:func:`_constant_nodes`).  Their curve term is identically zero, so the parameters read the
    ``"constant_node_plugin"`` status, as on the sequential baselines.
    """
    n = data.n
    masks = plan.masks(data)
    if plan.has_policy and plan.has_tilt:
        # The numerator contains q(A | H), so include g(A | H) in the denominator.
        # Only IPSI cancels that factor before forming its cumulative product.
        plan = replace(plan, node_factors=())
    numerator = plan.cumulative_numerator(data)
    unbounded, bounded = mechanism.cumulative_with_unbounded(data, plan, g_bounds)
    steps = []
    for time in range(1, cell.horizon + 1):
        at_risk, following = masks.at_risk(time), masks.following(time)
        _, clever = _clever_covariate(
            at_risk,
            following,
            bounded,
            time,
            numerator=None if numerator is None else numerator[:, time - 1],
        )
        steps.append(
            SequentialStep(
                time=time,
                trained_on=following,
                at_risk=at_risk,
                pseudo_outcome=np.zeros(n),
                initial=np.full(n, _FILLER),
                targeted=np.full(n, _FILLER),
                clever=clever,
                fluctuation=None,
            )
        )
    return RegimenFit(
        regimen=plan.regimen,
        psi_scaled=psi,
        influence_curve_scaled=curve,
        horizon=cell.horizon,
        cause=cell.cause,
        steps=tuple(steps),
        cumulative_unbounded=unbounded,
        cumulative=bounded,
        assignment=np.asarray(plan.values),
        obs_weights=np.asarray(data.weights, dtype=float),
        policy=plan.policy,
        cumulative_numerator=numerator,
        constant_terms=tuple(node for node in constant_nodes if node <= cell.horizon),
        simulation=simulation,
    )


def _report(
    book: ModelBook,
    settings: GFormulaSettings,
    support: Sequence[SupportRow],
    set_doses: bool,
) -> GFormulaReport:
    models = tuple(
        ModelRecord(
            model.key,
            model.label,
            model.role,
            model.response,
            "constant" if model.learner is None else type(model.learner).__name__,
            model.stack,
            model.parametric,
            int(np.count_nonzero(model.rows)),
            model.n_parameters,
        )
        for model in book.models
    )
    reliance = (
        "The mean under a fixed or rule-set dose of a continuous treatment has no estimate "
        "with a standard root-n interval unless the covariates and the outcome are modelled, "
        "because without a model it is not a smooth function of the data's law. The estimate "
        "and its interval hold inside the fitted parametric models, which are extrapolated to "
        "the dose at every time point. The interval does not cover a wrong model."
        if set_doses
        else None
    )
    return GFormulaReport(
        settings.n_draws,
        settings.n_derivative_draws,
        settings.seed,
        tuple(
            (variable.node, variable.name, variable.kind)
            for block in book.variables
            for variable in block
            if variable.modelled
        ),
        tuple(tuple(variable.name for variable in block) for block in book.variables),
        models,
        book.parametric,
        reliance,
        tuple(support),
    )


def has_set_dose(data: LongitudinalData, plans: Sequence[Plan]) -> bool:
    """Whether any plan sets a dose, by a number or a rule, at a continuous treatment node.

    Parameters
    ----------
    data : LongitudinalData
        The prepared panel.
    plans : sequence of Plan
        The resolved plans.

    Returns
    -------
    bool
        ``True`` when a plan labels a continuous, non-held node with a number or sets it by a
        rule.
    """
    return any(
        data.is_continuous_node(node)
        and not data.is_held_node(node)
        and plan_node(plan.regimen, node)[0] in ("label", "rule")
        for plan in plans
        for node in range(1, data.n_times + 1)
    )


def run_gformula(
    data: LongitudinalData,
    plans: Sequence[Plan],
    mechanism: Mechanism,
    *,
    settings: GFormulaSettings,
    scaler: OutcomeScaler,
    g_bounds: tuple[float, float],
    horizons: Sequence[int],
) -> tuple[dict[tuple[str, str | None, int], RegimenFit], GFormulaReport]:
    """Fit the models once, simulate every plan, and build one fit per reported cell.

    Parameters
    ----------
    data : LongitudinalData
        The prepared panel.
    plans : sequence of Plan
        The resolved plans.
    mechanism : Mechanism
        The diagnostic mechanism, which the estimate does not read.
    settings : GFormulaSettings
        The draws, learners and seed.
    scaler : OutcomeScaler
        The outcome transformation.
    g_bounds : tuple of float
        The cumulative bounds of the diagnostic clever covariate.
    horizons : sequence of int
        The nodes a parameter is reported at.

    Returns
    -------
    tuple
        The fits keyed by ``(label, cause, horizon)`` in plan, cause, horizon order, and the
        report.
    """
    variables = resolve_covariates(data, settings.covariate_types)
    with in_sample():
        book = fit_models(data, plans, settings, scaler, variables)
    cells = _cells(data, horizons)
    weights = np.asarray(data.weights, dtype=float)
    mean_weight = float(np.mean(weights))
    built: dict[tuple[str, str | None, int], RegimenFit] = {}
    support: list[SupportRow] = []
    set_doses = has_set_dose(data, plans)
    reference = settings.reference if settings.reference is not None else plans[0].label
    # The reference goes first, so that its copies are the only ones kept in memory: every
    # other plan reads the difference of its copies and the reference's, then drops them.
    reference_copies: FloatArray | None = None
    simulated: list[tuple[Plan, _PlanResult, FloatArray, FloatArray, FloatArray | None]] = []
    curves: dict[tuple[str, int], FloatArray] = {}
    for plan in sorted(plans, key=lambda candidate: candidate.label != reference):
        result = _simulate_plan(book, plan, cells, settings)
        support.extend(result.support)
        variance = result.copy_values.var(axis=1, ddof=1)
        contrast: FloatArray | None = None
        if plan.label == reference:
            reference_copies = result.copy_values
        elif reference_copies is not None:
            contrast = (result.copy_values - reference_copies).var(axis=1, ddof=1)
        psi = (weights @ result.phi) / weights.sum()
        for index in range(len(cells)):
            curves[(plan.label, index)] = (
                weights / mean_weight * (result.phi[:, index] - psi[index])
            )
        # The copies and phi are read into the curves; the model terms below need only the
        # derivatives, so no plan keeps its (n, draws, cells) copies or its (n, cells) phi.
        simulated.append(
            (
                plan,
                replace(result, copy_values=np.empty((0, 0, 0)), phi=np.empty((0, 0))),
                psi,
                variance,
                contrast,
            )
        )
        del result
    del reference_copies
    stacked = {model.key for model in book.stacked}
    for plan, result, *_ in simulated:
        unknown = sorted(str(key) for key in result.derivatives if key not in stacked)
        if unknown:
            raise RuntimeError(
                f"Plan {plan.label!r} has curve derivatives for models that are not stacked: "
                f"{', '.join(unknown)}. Every derivative must belong to a stacked GLM, or its "
                "term would be dropped from the curve."
            )
    # One stacked model at a time, and one plan at a time within it: the model's (n, P)
    # scores and one plan's (n, cells) terms are all the curve step holds (X166-F1).
    for model in book.stacked:
        reading = [
            (plan.label, result.derivatives[model.key])
            for plan, result, *_ in simulated
            if model.key in result.derivatives
        ]
        if not reading:
            continue
        blocks = [
            np.column_stack([derivative[index] for index in range(len(cells))])
            for _, derivative in reading
        ]
        for (label, _), terms in zip(reading, book.curve_blocks(model, blocks), strict=True):
            for index in range(len(cells)):
                curves[(label, index)] = curves[(label, index)] + terms[:, index]
    constant_nodes = _constant_nodes(book, data)
    for plan, result, psi, variance, contrast in simulated:
        for index, cell in enumerate(cells):
            simulation = FitSimulation(
                n_draws=settings.n_draws,
                n_derivative_draws=settings.n_derivative_draws,
                variance=variance[:, index],
                contrast_variance=None if contrast is None else contrast[:, index],
                exact=result.exact,
            )
            built[(plan.label, cell.cause, cell.horizon)] = _regimen_fit(
                data,
                plan,
                mechanism,
                g_bounds,
                cell,
                float(psi[index]),
                curves[(plan.label, index)],
                simulation,
                constant_nodes=constant_nodes,
            )
    fits = {
        (plan.label, cell.cause, cell.horizon): built[(plan.label, cell.cause, cell.horizon)]
        for plan in plans
        for cell in cells
    }
    report = _report(book, settings, support, set_doses)
    for fit_key, fit in fits.items():
        assert fit.simulation is not None
        fits[fit_key] = replace(fit, simulation=replace(fit.simulation, report=report))
    return fits, report
