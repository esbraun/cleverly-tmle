r"""The blip feature grammar that the history-dependent longitudinal estimators share.

:class:`~cleverly.longitudinal.StructuralNestedMean` and
:class:`~cleverly.longitudinal.BlipProjection` both read ``features`` the same way: a key per
node, counted from one or named by its treatment column, and a value that lists terms.  A term
is a column name, or a tuple of names for a product.  A blip of node :math:`t` may read the
baseline columns, the covariates through node :math:`t` and the treatments before node
:math:`t`; the intercept is always included.  The parser refuses every other column, so a
feature is a function of the history :math:`H_t` by construction.
"""

from __future__ import annotations

import itertools
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

from .._typing import FloatArray
from ..data.validate import arm_indicators
from ..exceptions import CapabilityError, RefusalReason
from .data import LongitudinalData

_INTERCEPT = "intercept"


def _invalid(condition: str, *, alternative: str | None = None) -> CapabilityError:
    """An :attr:`~cleverly.exceptions.RefusalReason.INVALID_DECLARATION` refusal."""
    return CapabilityError(
        condition, reason=RefusalReason.INVALID_DECLARATION, alternative=alternative
    )


@dataclass(frozen=True)
class _Factor:
    """One factor of a blip feature column.

    Parameters
    ----------
    kind : str
        ``"baseline"``, ``"covariate"`` or ``"treatment"``.
    node : int
        ``0`` for a baseline column, else the node whose covariate block or treatment it is.
    index : int
        The column of the baseline matrix or covariate block, or the component of the
        treatment coding.
    """

    kind: str
    node: int
    index: int

    def determined_at(self, time: int) -> bool:
        """Whether the history :math:`H_t` holds this factor."""
        if self.kind == "baseline":
            return True
        if self.kind == "treatment":
            return self.node < time
        return self.node <= time


@dataclass(frozen=True)
class _Feature:
    """One column of :math:`\\phi_t`: a product of factors, with an empty product for 1."""

    name: str
    factors: tuple[_Factor, ...]


@dataclass(frozen=True)
class _Node:
    """The blip layout of one treatment node.

    Parameters
    ----------
    time : int
        The node, counted from one.
    treatment : str
        The treatment column of the node.
    continuous : bool
        Whether the node holds a dose.
    n_levels : int
        The number of levels of a categorical node, and ``0`` for a dose.
    levels : tuple of str
        The name of each coding component: the non-reference level labels, or ``"dose"``.
    features : tuple of _Feature
        The columns of :math:`\\phi_t`, the intercept first.
    """

    time: int
    treatment: str
    continuous: bool
    n_levels: int
    levels: tuple[str, ...]
    features: tuple[_Feature, ...]

    @property
    def p(self) -> int:
        """The number of blip features."""
        return len(self.features)

    @property
    def d(self) -> int:
        """The dimension of the coding of the node's treatment."""
        return len(self.levels)

    @property
    def size(self) -> int:
        """The number of coefficients of the node."""
        return self.p * self.d


def _is_dose(data: LongitudinalData, time: int) -> bool:
    """Whether node ``time`` holds one dose."""
    return data.node_kind(time) == "continuous"


def _is_mixed(data: LongitudinalData, time: int) -> bool:
    """Whether node ``time`` is a vector with a continuous component.

    ``StructuralNestedMean`` refuses such a node before it parses its features. A blip
    projection may hold one before its first declared node, as history no feature reads.
    """
    return data.node_kind(time) == "mixed"


def _level_labels(data: LongitudinalData, time: int) -> tuple[object, ...]:
    """The labels of a categorical node's levels, in code order.

    The level set is read from the units that hold each level.  Each code ``0 .. K-1`` occurs
    at the node because the level set is built from the column itself.  A dense code set is
    checked rather than assumed.
    """
    codes = data.node_codes(time)
    present = data.node_present(time)
    present_codes, first = np.unique(codes[present], return_index=True)
    if not np.array_equal(present_codes, np.arange(present_codes.size)):
        raise _invalid(
            f"the treatment codes of node {time} are not dense; "
            f"the codes {present_codes.tolist()} occur"
        )
    return tuple(data.observed_labels(time)[present][first])


def _n_levels(data: LongitudinalData, time: int) -> int:
    """The number of levels of a categorical node: one more than its highest code."""
    return int(np.nanmax(data.node_codes(time))) + 1


def _treatment_components(data: LongitudinalData, time: int) -> tuple[str, ...]:
    """The name of each coding component of node ``time``'s treatment."""
    name = data.treatment_names[time - 1]
    if _is_dose(data, time):
        return (name,)
    levels = _level_labels(data, time)
    if len(levels) == 2:
        return (name,)
    return tuple(f"{name}={level}" for level in levels[1:])


def _node_levels(data: LongitudinalData, time: int) -> tuple[str, ...]:
    if _is_dose(data, time):
        return ("dose",)
    if _is_mixed(data, time):
        return ()
    return tuple(str(level) for level in _level_labels(data, time)[1:])


def _terms(value: Any) -> list[tuple[str, ...]]:
    """The declared terms of one node: a name, or a tuple of names for a product."""
    if value is None:
        return []
    if isinstance(value, str):
        return [(value,)]
    terms: list[tuple[str, ...]] = []
    for term in value:
        if isinstance(term, str):
            terms.append((term,))
        elif isinstance(term, (tuple, list)) and term and all(isinstance(n, str) for n in term):
            terms.append(tuple(term))
        else:
            raise _invalid(
                f"a blip feature term is a column name or a tuple of column names for a "
                f"product; got {term!r}"
            )
    return terms


def _atoms(data: LongitudinalData, name: str, time: int) -> list[tuple[str, _Factor]]:
    """The columns one name stands for in the features of node ``time``."""
    for index, column in enumerate(data.baseline_names):
        if column == name:
            return [(name, _Factor("baseline", 0, index))]
    for node, block in enumerate(data.time_varying_names, start=1):
        for index, column in enumerate(block):
            if column == name:
                if node > time:
                    raise _invalid(
                        f"the blip feature {name!r} of node {time} reads a covariate "
                        f"measured at node {node}, after the treatment it modifies"
                    )
                return [(name, _Factor("covariate", node, index))]
    for node, column in enumerate(data.treatment_names, start=1):
        if column == name:
            if node >= time:
                raise _invalid(
                    f"the blip feature {name!r} of node {time} reads the treatment of node "
                    f"{node}. A blip reads the baseline columns, the covariates through node "
                    f"{time} and the treatments before node {time}"
                )
            if _is_mixed(data, node):
                raise _invalid(
                    f"a feature of node {time} reads the mixed node {name!r}, which has no "
                    "single coding",
                    alternative="Declare a feature on a baseline column or a categorical "
                    "earlier node.",
                )
            labels = _treatment_components(data, node)
            return [(label, _Factor("treatment", node, c)) for c, label in enumerate(labels)]
    for encoding in data.encodings:
        if encoding.column == name:
            # A categorical covariate reads its indicator columns, as an earlier categorical
            # treatment reads its components (X165-F7).
            dropped = [i for i in encoding.generated if i in data.dropped_covariates]
            if dropped:
                # Fitting the indicators the screen kept would fit a different feature, with
                # the dropped levels folded into the intercept.
                raise _invalid(
                    f"the blip feature {name!r} of node {time} is a categorical column whose "
                    f"indicator(s) {dropped} the covariate screen dropped (constant, or a "
                    "duplicate of another column), so its coefficients are not all estimable",
                    alternative="Drop the feature, or name the columns it duplicates.",
                )
            for node, block in enumerate(data.time_varying_names, start=1):
                if node > time and any(i in block for i in encoding.generated):
                    raise _invalid(
                        f"the blip feature {name!r} of node {time} reads a covariate "
                        f"measured at node {node}, after the treatment it modifies"
                    )
            kept = [atom for i in encoding.generated for atom in _atoms(data, i, time)]
            if kept:
                return kept
    if name in data.dropped_covariates:
        raise _invalid(
            f"the blip feature {name!r} of node {time} names a column the covariate screen "
            "dropped (constant, or a duplicate of another column), so it has no coefficient "
            "to estimate",
            alternative="Drop the feature, or name the column it duplicates.",
        )
    known = [
        *data.baseline_names,
        *(c for block in data.time_varying_names for c in block),
        *data.treatment_names,
    ]
    raise _invalid(
        f"the blip feature {name!r} of node {time} is not a column of the data; the columns "
        f"are {known}"
    )


def _node_features(
    data: LongitudinalData, time: int, terms: Sequence[tuple[str, ...]]
) -> tuple[_Feature, ...]:
    features = [_Feature(_INTERCEPT, ())]
    for term in terms:
        options = [_atoms(data, name, time) for name in term]
        for combination in itertools.product(*options):
            label = "*".join(part[0] for part in combination)
            features.append(_Feature(label, tuple(part[1] for part in combination)))
    names = [feature.name for feature in features]
    repeated = sorted({name for name in names if names.count(name) > 1})
    if repeated:
        raise _invalid(f"the blip features of node {time} repeat {repeated}")
    return tuple(features)


def _parse_blip_features(
    data: LongitudinalData, declared: Mapping[Any, Any] | None
) -> tuple[_Node, ...]:
    """Read ``blip_features`` into one :class:`_Node` per treatment node.

    A key is a node counted from one or a treatment column name.  A node with no key holds
    the intercept only.
    """
    by_node: dict[int, list[tuple[str, ...]]] = {}
    for key, value in (declared or {}).items():
        if isinstance(key, str):
            if key not in data.treatment_names:
                raise _invalid(
                    f"blip_features names {key!r}, which is not a treatment column; the "
                    f"treatment columns are {list(data.treatment_names)}"
                )
            node = data.treatment_names.index(key) + 1
        elif isinstance(key, (int, np.integer)) and not isinstance(key, bool):
            node = int(key)
            if not 1 <= node <= data.n_times:
                raise _invalid(
                    f"blip_features names node {node}; the nodes are 1 to {data.n_times}"
                )
        else:
            raise _invalid(
                f"a blip_features key is a node counted from one or a treatment column; got {key!r}"
            )
        if node in by_node:
            raise _invalid(f"blip_features declares node {node} twice")
        by_node[node] = _terms(value)
    return tuple(
        _Node(
            time=time,
            treatment=data.treatment_names[time - 1],
            continuous=_is_dose(data, time),
            n_levels=0 if _is_dose(data, time) or _is_mixed(data, time) else _n_levels(data, time),
            levels=_node_levels(data, time),
            features=_node_features(data, time, by_node.get(time, [])),
        )
        for time in range(1, data.n_times + 1)
    )


def _reads_covariate(nodes: Sequence[_Node]) -> bool:
    return any(
        factor.kind == "covariate"
        for node in nodes
        for feature in node.features
        for factor in feature.factors
    )


# ------------------------------------------------------------------------ the coding


def _encode(codes: FloatArray, n_levels: int, continuous: bool) -> FloatArray:
    """The coding :math:`c(a)` of treatment codes: ``(n, d)``.

    A dose is itself.  A categorical node is the drop-first indicators, so the reference is
    the first level in sorted order.
    """
    if continuous:
        return np.asarray(codes, dtype=float).reshape(-1, 1)
    return arm_indicators(codes, n_levels)


def _coding(data: LongitudinalData, time: int, codes: FloatArray | None = None) -> FloatArray:
    """The coding of node ``time``'s treatment, observed or at ``codes``: ``(n, d)``."""
    raw = data.node_codes(time) if codes is None else codes
    filled = np.nan_to_num(np.asarray(raw, dtype=float), nan=0.0)
    dose = _is_dose(data, time)
    return _encode(filled, 0 if dose else _n_levels(data, time), dose)


def _factor_value(
    data: LongitudinalData, factor: _Factor, overrides: Mapping[int, FloatArray] | None
) -> FloatArray:
    if factor.kind == "baseline":
        return np.asarray(data.baseline[:, factor.index], dtype=float)
    if factor.kind == "covariate":
        return np.asarray(data.time_varying[factor.node - 1][:, factor.index], dtype=float)
    codes = None if overrides is None else overrides.get(factor.node)
    return _coding(data, factor.node, codes)[:, factor.index]


def _product(
    data: LongitudinalData,
    factors: Sequence[_Factor],
    overrides: Mapping[int, FloatArray] | None = None,
) -> FloatArray:
    out = np.ones(data.n)
    for factor in factors:
        out = out * _factor_value(data, factor, overrides)
    return out


def _phi(
    data: LongitudinalData, node: _Node, overrides: Mapping[int, FloatArray] | None = None
) -> FloatArray:
    """The feature matrix :math:`\\phi_t`, ``(n, p)``, at the treatments in ``overrides``."""
    return np.column_stack([_product(data, f.factors, overrides) for f in node.features])
