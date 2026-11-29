"""A scikit-learn-only longhand of the learned regimen's Q-learning at any number of nodes.

``LTMLE(regimens=LearnedRegimen())`` learns each fold's rules by backward plug-in Q-learning,
stratified by the arm prefix below the last node (:mod:`cleverly.longitudinal.learned`).  This
module rebuilds that learning from the panel's columns with scikit-learn alone, so a witness or
a study truth can check the stored rules without reading the library's recursion.  The unit
witnesses (``tests/unit/test_longitudinal_learned_regimen_k.py``) and the three-node study's
truth harness share it.
"""

from __future__ import annotations

import itertools
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class Longhand:
    """One fold's longhand Q-learning.

    Parameters
    ----------
    rules : numpy.ndarray
        The ``(n, K)`` arm codes of the fold's rule sequence on every row, 0 on a row censored
        before the node.
    blips : numpy.ndarray
        The ``(n, K)`` blips at those rules, ``nan`` on a row censored before the node.
    branch_blips : tuple of numpy.ndarray
        Node ``k``'s ``(n, 2^(k-1))`` blips under every arm prefix, for ``k = 2..K``, column
        ``sum_j a_j 2^(k-1-j)``.
    branch_rules : tuple of numpy.ndarray
        Node ``k``'s rule codes under every arm prefix, for ``k = 1..K`` (node 1 has one
        column).
    models : dict
        ``models[k, prefix, arm]``: the fitted regression of node ``k`` under the arm prefix
        ``prefix`` (a tuple of ``k - 1`` codes) and arm ``arm``, on ``history[k - 1]``.
    """

    rules: np.ndarray
    blips: np.ndarray
    branch_blips: tuple[np.ndarray, ...]
    branch_rules: tuple[np.ndarray, ...]
    models: dict[tuple[int, tuple[int, ...], int], Any] = field(default_factory=dict)


def prefix_index(codes: np.ndarray) -> np.ndarray:
    """Each row's big-endian index of its 0/1 arm prefix ``codes`` (``(n, m)``)."""
    width = codes.shape[1]
    if not width:
        return np.zeros(len(codes), dtype=np.int64)
    weights = 2 ** np.arange(width - 1, -1, -1, dtype=np.int64)
    return np.asarray(codes, dtype=np.int64) @ weights


def q_learning(
    frame: pd.DataFrame,
    train: np.ndarray,
    *,
    treatment: Sequence[str],
    censoring: Sequence[str],
    history: Sequence[Sequence[str]],
    outcome: str,
    outcome_model: Callable[[], Any],
    pseudo_model: Callable[[], Any],
    later_rules: dict[int, np.ndarray] | None = None,
) -> Longhand:
    """Backward plug-in Q-learning on the rows ``train``, from the last node down.

    At node ``k`` and prefix ``(a_1, ..., a_k)`` the regression is fitted on the training rows
    uncensored through ``k`` that took the prefix, on the history columns ``history[k - 1]``,
    and predicted on every row.  At the last node it is ``outcome_model`` (a classifier, its
    ``predict_proba``) on the outcome; below, ``pseudo_model`` on the next node's value at the
    next node's rule of the prefix, clipped to ``[0, 1]``.  ``later_rules`` replaces every
    prefix's rule at the nodes it names, as the library's ``later_rules`` does.

    Returns
    -------
    Longhand
        The fold's rules and blips.
    """
    later_rules = {} if later_rules is None else later_rules
    n, horizon = len(frame), len(treatment)
    arms = np.column_stack([frame[name].to_numpy(dtype=float) for name in treatment])
    uncensored = [np.ones(n, dtype=bool)]
    for name in censoring:
        uncensored.append(uncensored[-1] & (frame[name].to_numpy() == 1))
    y = np.nan_to_num(frame[outcome].to_numpy(dtype=float))
    rows = np.arange(n)
    carried: dict[tuple[int, ...], np.ndarray] = {}
    models: dict[tuple[int, tuple[int, ...], int], Any] = {}
    node_rules: dict[int, np.ndarray] = {}
    node_blips: dict[int, np.ndarray] = {}
    for time in range(horizon, 0, -1):
        x = np.nan_to_num(frame[list(history[time - 1])].to_numpy(dtype=float))
        at_risk = uncensored[time - 1]
        prefixes = list(itertools.product((0, 1), repeat=time - 1))
        rules = np.zeros((n, len(prefixes)))
        blips = np.full((n, len(prefixes)), np.nan)
        below: dict[tuple[int, ...], np.ndarray] = {}
        for column, prefix in enumerate(prefixes):
            took = np.all(arms[:, : time - 1] == np.asarray(prefix, dtype=float), axis=1)
            predictions = []
            for arm in (0, 1):
                fit = train & uncensored[time] & took & (arms[:, time - 1] == arm)
                if time == horizon:
                    model = outcome_model().fit(x[fit], y[fit])
                    predictions.append(model.predict_proba(x)[:, 1])
                else:
                    target = carried[(*prefix, arm)]
                    model = pseudo_model().fit(x[fit], target[fit])
                    predictions.append(np.clip(model.predict(x), 0.0, 1.0))
                models[time, tuple(int(code) for code in prefix), arm] = model
            blip = np.where(at_risk, predictions[1] - predictions[0], np.nan)
            rule = (
                np.where(np.nan_to_num(blip) > 0, 1.0, 0.0)
                if time not in later_rules
                else np.asarray(later_rules[time], dtype=float)
            )
            rules[:, column], blips[:, column] = rule, blip
            chosen = np.where(rule == 1.0, predictions[1], predictions[0])
            below[prefix] = np.where(at_risk, chosen, 0.0)
        node_rules[time], node_blips[time] = rules, blips
        carried = below
    assignment = np.zeros((n, horizon))
    chosen_blips = np.full((n, horizon), np.nan)
    for time in range(1, horizon + 1):
        picked = prefix_index(assignment[:, : time - 1])
        assignment[:, time - 1] = node_rules[time][rows, picked]
        chosen_blips[:, time - 1] = node_blips[time][rows, picked]
    return Longhand(
        rules=assignment,
        blips=chosen_blips,
        branch_blips=tuple(node_blips[time] for time in range(2, horizon + 1)),
        branch_rules=tuple(node_rules[time] for time in range(1, horizon + 1)),
        models=models,
    )
