"""Full-path training targets of the Deep LTMLE joint learner (``TDTransformer(td_lambda=...)``).

The :math:`\\lambda`-return target switches to the network's regimen-pass value at the node where a
unit leaves the regimen or is censored, so its conditional mean given a follower's history is the
sequential mean whenever the later heads are exact.  The identity is checked exactly on a
finite-support law whose every path is one weighted row, with the law's own sequential means as an
oracle head.  The switch has two parts that can vanish on a law without deviation or censoring, so
the law has both, and each part's mutation must break the identity.
"""

from __future__ import annotations

import itertools

import numpy as np
import pytest

from cleverly.learners.torch import TDTransformer
from cleverly.learners.torch.transformer import lambda_targets, one_step_targets
from tests.unit._torch_support import import_torch

torch = import_torch()

pytestmark = pytest.mark.torch

T = 3


def _expit(x: float) -> float:
    return 1.0 / (1.0 + np.exp(-x))


def hazard(covariate: int, treated: int) -> float:
    return _expit(-1.5 + 1.0 * covariate - 0.8 * treated)


def next_covariate(covariate: int, treated: int) -> float:
    """P(L_{t+1} = 1 | L_t, A_t)."""
    return _expit(-0.3 + 1.2 * covariate - 0.7 * treated)


def treat(covariate: int) -> float:
    """P(A_t = 1 | L_t): deviation from always-treat has positive probability."""
    return _expit(0.4 + 0.8 * covariate)


def stay(covariate: int) -> float:
    """P(C_t = 1, still observed | L_t): censoring has positive probability."""
    return _expit(1.5 - 0.9 * covariate)


def sequential_means() -> dict[int, dict[int, float]]:
    """Q_t(l) = E[Y_T-risk | L_t = l, A_t = 1, C_t = 1] under always-treat, by node."""
    q: dict[int, dict[int, float]] = {T: {l: hazard(l, 1) for l in (0, 1)}}
    for t in range(T - 1, 0, -1):
        q[t] = {}
        for l in (0, 1):
            p = next_covariate(l, 1)
            later = p * q[t + 1][1] + (1 - p) * q[t + 1][0]
            q[t][l] = hazard(l, 1) + (1 - hazard(l, 1)) * later
    return q


def paths() -> dict[str, np.ndarray]:
    """Every path of the law from node 1 as one row, with its probability as its weight.

    Node order is ``L_t, A_t, C_t, Y_t``.  A path stops after an event or censoring; later
    positions hold NaN, which the targets must never read.
    """
    q = sequential_means()
    rows: list[dict[str, np.ndarray]] = []

    def walk(t: int, covariate: int, weight: float, state: dict[str, list[float]]) -> None:
        for a, c in itertools.product((0, 1), (0, 1)):
            pa = treat(covariate) if a else 1 - treat(covariate)
            pc = stay(covariate) if c else 1 - stay(covariate)
            branch = {key: list(value) for key, value in state.items()}
            branch["L"].append(covariate)
            branch["A"].append(a)
            branch["C"].append(c)
            branch["V"].append(q[t][covariate])
            if not c:
                rows.append(_row(branch, weight * pa * pc, t))
                continue
            h = hazard(covariate, a)
            ended = {key: list(value) for key, value in branch.items()}
            ended["Y"].append(1.0)
            rows.append(_row(ended, weight * pa * pc * h, t))
            survived = {key: list(value) for key, value in branch.items()}
            survived["Y"].append(0.0)
            if t == T:
                rows.append(_row(survived, weight * pa * pc * (1 - h), t))
                continue
            p = next_covariate(covariate, a)
            for nxt, pn in ((1, p), (0, 1 - p)):
                walk(t + 1, nxt, weight * pa * pc * (1 - h) * pn, survived)

    for l1, p1 in ((1, 0.4), (0, 0.6)):
        walk(1, l1, p1, {"L": [], "A": [], "C": [], "Y": [], "V": []})
    return {key: np.stack([row[key] for row in rows]) for key in rows[0]}


def _row(state: dict[str, list[float]], weight: float, last: int) -> dict[str, np.ndarray]:
    def padded(values: list[float]) -> np.ndarray:
        out = np.full(T, np.nan)
        out[: len(values)] = values
        return out

    event = padded(state["Y"])
    if len(state["Y"]) < len(state["C"]):  # censored at the last node: Y unobserved
        event[len(state["Y"])] = np.nan
    return {
        "L": padded(state["L"]),
        "A": padded(state["A"]),
        "C": padded(state["C"]),
        "event": event,
        "later": padded(state["V"]),
        "weight": np.array(weight),
    }


def followers(rows: dict[str, np.ndarray], *, need_arm: bool = True, need_uncensored: bool = True):
    """Followed always-treat through t, still observed after t, no event before t."""
    n = rows["L"].shape[0]
    out = np.zeros((n, T), dtype=bool)
    alive = np.ones(n, dtype=bool)
    for t in range(T):
        reached = ~np.isnan(rows["L"][:, t])
        ok = alive & reached
        if need_arm:
            ok &= rows["A"][:, t] == 1
        if need_uncensored:
            ok &= rows["C"][:, t] == 1
        out[:, t] = ok
        alive = ok & (np.nan_to_num(rows["event"][:, t]) == 0)
    return out


def targets(rows, lam: float, follow: np.ndarray, fill: float = np.nan) -> list[np.ndarray]:
    later = torch.as_tensor(np.nan_to_num(rows["later"], nan=fill))
    event = torch.as_tensor(np.nan_to_num(rows["event"], nan=fill))
    out = lambda_targets(later, event, None, torch.as_tensor(follow), T, True, lam)
    return [value.numpy() for value in out]


def identity_gap(lam: float, follow_mask: np.ndarray, rows) -> float:
    """The largest |E[Z_t | L_t, follower at t] - Q_t(L_t)| over nodes and covariate values."""
    q = sequential_means()
    exact = followers(rows)
    z = targets(rows, lam, follow_mask)
    gap = 0.0
    for t in range(1, T + 1):
        for l in (0, 1):
            cell = exact[:, t - 1] & (rows["L"][:, t - 1] == l)
            w = rows["weight"][cell]
            mean = float(np.sum(w * z[t - 1][cell]) / np.sum(w))
            if not np.isfinite(mean):  # a follower's target read a masked position
                return np.inf
            gap = max(gap, abs(mean - q[t][l]))
    return gap


@pytest.fixture(scope="module")
def law() -> dict[str, np.ndarray]:
    rows = paths()
    assert abs(rows["weight"].sum() - 1.0) < 1e-12
    return rows


@pytest.mark.parametrize("lam", [0.0, 0.5, 1.0])
def test_the_lambda_target_is_unbiased_with_an_exact_head(law, lam: float) -> None:
    assert identity_gap(lam, followers(law), law) < 1e-12


def test_the_law_has_each_part_of_the_switch(law) -> None:
    # Nonzero witnesses: deviation and censoring at node 2 both occur, and treatment moves the
    # hazard, so dropping either part of the switch can change the target's mean.
    alive = followers(law)[:, 0] & (law["event"][:, 0] == 0)
    assert np.any(alive & (law["A"][:, 1] == 0)) and np.any(alive & (law["C"][:, 1] == 0))
    assert hazard(1, 1) != hazard(1, 0)


@pytest.mark.parametrize("part", ["arm", "uncensored"])
def test_dropping_a_part_of_the_switch_breaks_the_identity(law, part: str) -> None:
    wrong = followers(law, need_arm=part != "arm", need_uncensored=part != "uncensored")
    assert identity_gap(1.0, wrong, law) > 1e-3


@pytest.mark.parametrize("fill", [np.nan, 1e6])
def test_masked_later_positions_never_reach_a_follower(law, fill: float) -> None:
    follow = followers(law)
    base = targets(law, 1.0, follow, fill=0.25)
    other = targets(law, 1.0, follow, fill=fill)
    # Units with an event at node 1, and units censored at node 2, are both present.
    assert np.any(follow[:, 0] & (law["event"][:, 0] == 1))
    assert np.any(follow[:, 0] & (law["C"][:, 1] == 0))
    for t in range(T):
        rows = follow[:, t]
        np.testing.assert_array_equal(base[t][rows], other[t][rows])
        assert np.all(np.isfinite(other[t]))


def test_lambda_zero_is_the_one_step_target(law) -> None:
    later = torch.as_tensor(np.nan_to_num(law["later"], nan=0.3))
    event = torch.as_tensor(np.nan_to_num(law["event"], nan=0.0))
    follow = torch.as_tensor(followers(law))
    zero = lambda_targets(later, event, None, follow, T, True, 0.0)
    step = one_step_targets(later, event, None, T, True)
    for a, b in zip(zero, step, strict=True):
        np.testing.assert_array_equal(a.numpy(), b.numpy())


def test_the_end_of_study_target_has_no_event_term() -> None:
    later = torch.tensor([[0.2, 0.4, 0.6], [0.2, 0.4, 0.6]], dtype=torch.float64)
    final = torch.tensor([1.0, 0.0], dtype=torch.float64)
    follow = torch.tensor([[True, True, True], [True, False, False]])
    got = lambda_targets(later, None, final, follow, T, False, 1.0)
    np.testing.assert_array_equal(got[2].numpy(), [1.0, 0.0])
    np.testing.assert_array_equal(got[1].numpy(), [1.0, 0.6])
    np.testing.assert_array_equal(got[0].numpy(), [1.0, 0.4])


@pytest.mark.parametrize("value", [-0.1, 1.5])
def test_td_lambda_outside_the_unit_interval_is_refused(value: float) -> None:
    with pytest.raises(ValueError, match="td_lambda must lie in"):
        TDTransformer(td_lambda=value)._check_settings()


def test_the_full_path_ensemble_preset() -> None:
    network = TDTransformer.full_path_ensemble(max_epochs=7)
    assert type(network) is TDTransformer
    assert (network.td_lambda, network.n_networks, network.max_epochs) == (1.0, 5, 7)
    assert TDTransformer.full_path_ensemble(n_networks=2).n_networks == 2
