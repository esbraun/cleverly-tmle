r"""Laws, cells, fits and gates of ``thin-node-supplement`` (X353).

A fit whose cell of a node, a treatment path and a risk set shows no event drops that cell's term
from the influence curve.  ``LTMLE`` adds a variance that bounds the error the cell can hide.  This
study asks whether the interval covers in the samples with such a cell, when few units, or few heavy
units, carry the regimen's weight in it.

**The law.**  2,000 rows, a binary ``W`` with probability 1/2 and three visits.  At visit 1 a row is
treated with probability ``p[W]``.  Before each later visit it switches with probability .1.  The
event hazard is .1 for an untreated row and ``h[W]`` for a treated one, and a visit loses 3% of the
rows.  The policy ``stay`` treats at visit 1 with probability ``q[W]`` and then keeps the arm; a
static cell always treats.  Every nuisance model is an unpenalized main-terms logistic regression,
which is right for the hazards and, given ``W``, for the treatment, and ``g_bounds`` is .001.

**Arms.**  All arms of a draw read one fit.

==============  ==================================================================================
arm             the variance added for the cells with no event
==============  ==================================================================================
``rule``        the shipped one
``binomial``    :math:`\hat h(1-\hat h)\sum C_i^2 / n^2`, the form before X353, rebuilt here from
                the cells' rows and coefficients
``one_cut``     the shipped rule with every row in one group (``unequal`` at horizon 1)
``share_cuts``  the shipped rule with the rows ordered by the policy's share and not by the clever
                weight at the plan (``swapped`` at horizon 1)
==============  ==================================================================================

A sample is *flagged* when its estimate shows an interval and reads a cell with no event.  A withheld
estimate enters no gate.  Estimates, truths and standard errors are on the logit scale, the scale of
the shipped interval of a risk.
"""

from __future__ import annotations

import dataclasses
import hashlib
import math
import warnings
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any, Final

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

from cleverly.inference.node_variance import cell_reach
from cleverly.interventions import Stochastic
from cleverly.longitudinal import LTMLE, DynamicRegimen
from cleverly.longitudinal import sequential as sequential_module
from cleverly.utils.quantiles import beta_quantile

LEVEL: Final = 0.99
ALPHA: Final = 0.05
Z: Final = 1.959963984540054
#: The exact lower end of the rule's coverage on flagged samples must reach it.
COVERAGE_FLOOR: Final = 0.90
#: The exact upper end of a control's coverage on flagged samples must stay under it.
CONTROL_CEILING: Final = 0.90
#: The upper end of the mean standard error over the spread of the estimates must stay under it.
WIDTH_CEILING: Final = 2.0
#: The rule for unseen histories withholds a shift of at least this many standard errors.
UNSEEN_CUTOFF: Final = 0.5

N: Final = 2_000
VISITS: Final = 3
DROPOUT: Final = 0.03
SWITCH: Final = 0.1
UNTREATED_HAZARD: Final = 0.1
G_BOUNDS: Final = 1e-3
HORIZONS: Final = (1, 2, 3)

Pair = tuple[float, float]


@dataclass(frozen=True)
class Cell:
    """One law, the horizon that its gates read and what they are.

    Pairs are ``(W = 1, W = 0)``.
    """

    name: str
    #: The probability of treatment at visit 1.
    treated: Pair
    #: The policy's probability of treatment at visit 1; ``None`` always treats.
    share: Pair | None
    #: The hazard of the treated at each visit.
    hazard: tuple[Pair, Pair, Pair]
    horizon: int
    role: str = "gated"
    #: Whether the rule must cover more often than ``binomial``, with a bounded width.
    gain: bool = False
    #: The arms that must cover too little on flagged samples.
    controls: tuple[str, ...] = ()
    replicates: int = 2_400
    #: Whether the treatment model leaves ``W`` out.
    wrong_treatment: bool = False

    @property
    def extra(self) -> tuple[str, ...]:
        """The arms beside ``rule`` and ``binomial``, at the gated horizon alone."""
        return tuple(arm for arm in self.controls if arm != "binomial")

    def arms(self, horizon: int) -> tuple[str, ...]:
        """The arms published at ``horizon``."""
        return ("rule", "binomial", *(self.extra if horizon == self.horizon else ()))


def _same(value: float) -> Pair:
    return value, value


def _flat(one: float, zero: float) -> tuple[Pair, Pair, Pair]:
    return (one, zero), (one, zero), (one, zero)


PRIMARY: Final = Cell(
    "primary", _same(0.01), _same(0.05), _flat(0.3, 0.3), 3, "reported", replicates=1_000
)

CELLS: Final[dict[str, Cell]] = {
    cell.name: cell
    for cell in (
        PRIMARY,
        Cell("light", _same(0.004), _same(0.05), _flat(0.3, 0.3), 3),
        Cell("rare", _same(0.003), _same(0.2), _flat(0.4, 0.4), 3, "gated", True, ("binomial",)),
        Cell(
            "rare_mid",
            _same(0.003),
            _same(0.15),
            _flat(0.25, 0.25),
            3,
            "gated",
            True,
            ("binomial",),
            # Its coverage and its control lie nearest their lines in the pilot.
            replicates=4_000,
        ),
        Cell("rare_high", _same(0.003), _same(0.15), _flat(0.5, 0.5), 3, "gated", True),
        Cell("rare_low", _same(0.003), _same(0.2), _flat(0.05, 0.05), 3),
        Cell("rare_zero", _same(0.003), _same(0.2), _flat(0.0, 0.0), 3),
        Cell(
            "unequal",
            (0.004, 0.06),
            (0.3, 0.003),
            _flat(0.3, 0.002),
            1,
            "gated",
            True,
            ("binomial", "one_cut"),
        ),
        Cell(
            "swapped",
            (0.3, 0.004),
            (0.6, 0.15),
            _flat(0.0, 0.4),
            1,
            "gated",
            True,
            ("binomial", "share_cuts"),
        ),
        Cell(
            "static_late",
            (0.3, 0.004),
            None,
            ((0.15, 0.02), (0.0, 0.4), (0.0, 0.4)),
            2,
            "gated",
            True,
            ("binomial",),
        ),
        Cell("static", (0.3, 0.004), None, _flat(0.0, 0.4), 3, "reported", replicates=1_000),
        Cell(
            "wrong_treatment_model",
            (0.3, 0.004),
            (0.6, 0.15),
            _flat(0.0, 0.4),
            1,
            "reported",
            replicates=1_000,
            wrong_treatment=True,
        ),
    )
}


# ------------------------------------------------------------------------------ the law


def seed_of(stream: str, cell: str, index: int) -> int:
    """The draw seed of a key."""
    text = "\x1f".join(("thin-node-supplement", stream, cell, str(index))).encode()
    return int.from_bytes(hashlib.sha256(text).digest()[:8], "little")


def draw(cell: Cell, rng: np.random.Generator, n: int = N) -> pd.DataFrame:
    """``n`` rows of the cell's law."""
    w = rng.binomial(1, 0.5, n)
    arm = rng.binomial(1, np.where(w == 1, *cell.treated))
    out: dict[str, np.ndarray] = {"W": w.astype(float)}
    at_risk = np.ones(n, dtype=bool)
    for k in range(1, VISITS + 1):
        if k > 1:
            arm = np.where(rng.random(n) < SWITCH, 1 - arm, arm)
        hazard = np.where(arm == 1, np.where(w == 1, *cell.hazard[k - 1]), UNTREATED_HAZARD)
        event = rng.random(n) < hazard
        stays = rng.random(n) > DROPOUT
        out[f"A{k}"] = np.where(at_risk, arm, np.nan)
        out[f"C{k}"] = np.where(at_risk, stays, np.nan)
        seen = at_risk & stays
        out[f"Y{k}"] = np.where(seen, event, np.nan)
        at_risk = seen & ~event
    return pd.DataFrame(out)


def truth(cell: Cell, horizon: int) -> float:
    """The risk under the cell's plan by ``horizon``: each arm is kept from visit 1 on."""
    untreated = 1.0 - (1.0 - UNTREATED_HAZARD) ** horizon
    share = (1.0, 1.0) if cell.share is None else cell.share
    risk = 0.0
    for i in (0, 1):
        treated = 1.0 - math.prod(1.0 - pair[i] for pair in cell.hazard[:horizon])
        risk += 0.5 * (share[i] * treated + (1.0 - share[i]) * untreated)
    return risk


# ------------------------------------------------------------------------------ the fit


class WithoutW(LogisticRegression):
    """The logistic regression that reads every column but the first, ``W``."""

    @staticmethod
    def _rest(x: Any) -> np.ndarray:
        x = np.array(x, dtype=float)
        x[:, 0] = 0.0
        return x

    def fit(self, x: Any, y: Any, sample_weight: Any = None) -> WithoutW:
        super().fit(self._rest(x), y, sample_weight)
        return self

    def predict_proba(self, x: Any) -> np.ndarray:
        return np.asarray(super().predict_proba(self._rest(x)))


def logistic() -> LogisticRegression:
    return LogisticRegression(C=1e6, max_iter=3_000)


def plan(cell: Cell) -> Any:
    """The regimen ``stay``: draw at visit 1 and keep the arm, or always treat."""
    if cell.share is None:
        return 1
    share = cell.share

    def first(history: Any) -> np.ndarray:
        q = np.where(np.asarray(history["W"]) == 1, *share)
        return np.column_stack([1.0 - q, q])

    def keep(k: int) -> Any:
        def density(history: Any) -> np.ndarray:
            before = np.asarray(history[f"A{k - 1}"], dtype=float)
            return np.column_stack([1.0 - before, before])

        return Stochastic(density, f"keep at {k}", density_kind="known")

    return DynamicRegimen(
        "stay", (Stochastic(first, "draw", density_kind="known"), *(keep(k) for k in (2, 3)))
    )


def fit(cell: Cell, frame: pd.DataFrame) -> Any:
    """The hazard fit of ``stay`` and ``never`` by every horizon."""
    columns = range(1, VISITS + 1)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return LTMLE(
            {"stay": plan(cell), "never": 0},
            reference="never",
            n_folds=1,
            simultaneous=False,
            survival_model="hazard",
            targeting="iterative",
            random_state=0,
            g_bounds=G_BOUNDS,
            outcome_learner=logistic(),
            treatment_learner=WithoutW(C=1e6, max_iter=3_000)
            if cell.wrong_treatment
            else logistic(),
            censoring_learner=logistic(),
        ).fit(
            frame,
            treatment=[f"A{k}" for k in columns],
            outcome=[f"Y{k}" for k in columns],
            censoring=[f"C{k}" for k in columns],
            baseline=["W"],
        )


def level_name(horizon: int) -> str:
    return f"risk_regimen[stay @ t={horizon}]"


# ------------------------------------------------------------------------------ the arms


def bound(units: int) -> float:
    """The upper limit at level ``ALPHA / 2`` of a hazard with no event among ``units``."""
    return 1.0 if units == 0 else 1.0 - (ALPHA / 2.0) ** (1.0 / units)


def _policy_share(cell: Cell, frame: pd.DataFrame, rows: np.ndarray) -> np.ndarray:
    """The policy's probability of the arm of the cell with ``rows``, for every row, at visit 1."""
    (arm,) = np.unique(frame["A1"].to_numpy()[rows])
    share = (1.0, 1.0) if cell.share is None else cell.share
    q = np.where(frame["W"].to_numpy() == 1, *share)
    return np.asarray(q if arm == 1 else 1.0 - q)


def added_variance(cell: Cell, frame: pd.DataFrame, level: Any, arm: str) -> tuple[float, int]:
    """The arm's variance of the cells with no event, and the fewest units that carry one.

    Rows are independent, so the squares of the nodes add.  Each cell drops one residual.
    """
    total, fewest = 0.0, 0
    for held in sequential_module.boundary_cells(level):
        size = np.abs(sequential_module.boundary_coefficient(level, held.time)) * held.rows
        units = int(np.count_nonzero(size))
        if not units:
            continue
        fewest = min(units, fewest) if fewest else units
        h = bound(int(np.count_nonzero(held.rows)))
        spread = h * (1.0 - h) * float(np.sum(size**2)) / N**2
        if arm != "binomial":
            if held.order is None or held.mass is None:
                raise AssertionError("a shown estimate has the order and the mass of its cells")
            order = held.order
            if arm == "one_cut":
                order = np.ones(N)
            elif arm == "share_cuts":
                order = _policy_share(cell, frame, held.rows)
            reach = cell_reach(np.arange(N), order, held.mass, size, alpha=ALPHA, n=N)
            p = min(bound(units), 0.5)
            spread = max(p * (1.0 - p) * float(np.sum(size**2)) / N**2, (reach / Z) ** 2)
        total += spread
    return total, fewest


#: What a row holds beside the shared replicate columns.  ``withheld`` rows have no standard error.
RECORD_COLUMNS: Final = (
    "withheld",
    "flagged",
    "units",
    "supported",
    "unseen_status",
    "status_moved",
    "status_open",
    "risk",
)


def key_records(cell: Cell, frame: pd.DataFrame) -> list[dict[str, Any]]:
    """One record for each horizon and arm of a draw, all of them read off one fit.

    ``status_moved`` compares the shipped status with the rule for unseen histories read again from
    the binomial variance of this module.  ``status_open`` marks the only samples on which it could
    differ: the shift reaches half of the standard error with the binomial part and not half of the
    shipped one, so a rule that read the whole supplement would show the interval.
    """
    result = fit(cell, frame)
    out = []
    for horizon in HORIZONS:
        estimate = result.estimates[level_name(horizon)]
        level = result.fits[f"stay @ t={horizon}"]
        value = truth(cell, horizon)
        shown = bool(estimate.supplies_inference)
        curve = float(estimate.variance)
        if estimate.node is not None:
            curve = float(estimate.node.influence_variance)
        binomial, fewest = added_variance(cell, frame, level, "binomial")
        shift = 0.0 if estimate.unseen is None else float(estimate.unseen.shift)
        withholds = shift > 0.0 and shift >= UNSEEN_CUTOFF * math.sqrt(curve + binomial)
        opened = withholds and shift < UNSEEN_CUTOFF * math.sqrt(float(estimate.variance))
        unseen = estimate.inference == "unseen_history_plugin"
        psi = min(max(float(estimate.psi), 1e-9), 1.0 - 1e-9)
        for arm in cell.arms(horizon):
            low = high = error = math.nan
            if shown:
                version = estimate
                if arm != "rule":
                    added = binomial
                    if arm != "binomial":
                        added, _ = added_variance(cell, frame, level, arm)
                    version = dataclasses.replace(estimate, node=None, variance=curve + added)
                low, high = (float(end) for end in version.plugin_interval)
                error = float(version.plugin_std_error) / (psi * (1.0 - psi))
            out.append(
                {
                    "cell": cell.name,
                    "horizon": horizon,
                    "arm": arm,
                    "truth": math.log(value / (1.0 - value)),
                    "estimate": math.log(psi / (1.0 - psi)),
                    "std_error": error,
                    "covered": int(shown and low <= value <= high),
                    "withheld": int(not shown),
                    "flagged": int(shown and fewest > 0),
                    "units": fewest,
                    "supported": int(estimate.support.label == "supported"),
                    "unseen_status": int(unseen),
                    "status_moved": int(unseen != withholds),
                    "status_open": int(opened),
                    "risk": float(estimate.psi),
                }
            )
    return out


# ------------------------------------------------------------------------------ the gates


def exact_interval(hits: int, draws: int, level: float = LEVEL) -> tuple[float, float]:
    """The two-sided exact (Clopper-Pearson) interval of a share."""
    if draws == 0:
        return 0.0, 1.0
    tail = (1.0 - level) / 2.0
    low = 0.0 if hits == 0 else float(beta_quantile(tail, hits, draws - hits + 1))
    high = 1.0 if hits == draws else float(beta_quantile(1.0 - tail, hits + 1, draws - hits))
    return low, high


def gain_lower(gained: int, lost: int, draws: int) -> float:
    """The exact McNemar lower end of a paired difference in coverage."""
    pairs = gained + lost
    if not pairs or not draws:
        return 0.0
    return (2.0 * exact_interval(gained, pairs)[0] - 1.0) * pairs / draws


def width_upper(error: np.ndarray, std_error: np.ndarray) -> tuple[float, float]:
    """The mean standard error over the spread of the errors, and its 99% upper end.

    The delta method on the logarithm of the ratio, as
    :func:`tests.studies.few_cluster_moments.se_ratio` has it.
    """
    n = len(error)
    if n < 3:
        return math.nan, math.inf
    centred, scaled = error - error.mean(), std_error / std_error.mean()
    spread = float(np.mean(centred**2))
    if spread <= 0.0:
        return math.inf, math.inf
    # The influence of a draw on log(mean SE) - log(SD).
    influence = scaled - 1.0 - 0.5 * (centred**2 / spread - 1.0)
    ratio = float(std_error.mean() / math.sqrt(spread * n / (n - 1)))
    normal = 2.5758293035489004
    return ratio, ratio * math.exp(normal * math.sqrt(float(np.mean(influence**2)) / n))


def _arm(rows: pd.DataFrame, cell: Cell, arm: str) -> pd.DataFrame:
    """The shown rows of one arm at the cell's horizon, by replicate."""
    chosen = rows.loc[
        (rows["cell"] == cell.name) & (rows["horizon"] == cell.horizon) & (rows["arm"] == arm)
    ]
    return chosen.loc[chosen["withheld"] == 0].set_index("replicate").sort_index()


@dataclass(frozen=True)
class Gate:
    """One gate's reading.  ``slack`` is not negative where the gate passes."""

    cell: str
    arm: str
    gate: str
    value: float
    line: float
    slack: float
    draws: int

    @property
    def passed(self) -> bool:
        return self.slack >= 0.0


def gates_of(cell: Cell) -> tuple[tuple[str, str], ...]:
    """The ``(gate, arm)`` pairs that the cell declares."""
    if cell.role != "gated":
        return ()
    out = [("coverage", "rule"), ("status", "rule")]
    if cell.gain:
        out += [("width", "rule"), ("gain", "binomial")]
    return (*out, *(("control", arm) for arm in cell.controls))


def read_gate(
    cell: Cell, gate: str, arm: str, rows: pd.DataFrame, lost: int = 0, fill: str = "worst"
) -> Gate:
    """One gate, with ``lost`` draws that were never fitted read at their worst.

    A lost draw is a flagged sample: the rule misses in it, a control covers in it and it counts
    against the gain.  For the width its standard error is the largest one seen and its error the
    mean one; ``fill="low"`` puts the standard error at the smallest one seen.
    """
    own = _arm(rows, cell, arm)
    flagged = own.loc[own["flagged"] > 0.5]
    draws, hits = len(flagged) + lost, int((flagged["covered"] > 0.5).sum())
    if gate == "coverage":
        value = exact_interval(hits, draws)[0]
        return Gate(cell.name, arm, gate, value, COVERAGE_FLOOR, value - COVERAGE_FLOOR, draws)
    if gate == "control":
        value = exact_interval(hits + lost, draws)[1]
        # The gate is strict, so a value on the line fails.
        slack = CONTROL_CEILING - value if value < CONTROL_CEILING else min(-1e-12, 0.9 - value)
        return Gate(cell.name, arm, gate, value, CONTROL_CEILING, slack, draws)
    if gate == "gain":
        rule = _arm(rows, cell, "rule")["covered"].reindex(flagged.index)
        better = int(((rule > 0.5) & (flagged["covered"] < 0.5)).sum())
        worse = int(((rule < 0.5) & (flagged["covered"] > 0.5)).sum()) + lost
        value = gain_lower(better, worse, draws)
        return Gate(cell.name, arm, gate, value, 0.0, value if value > 0.0 else -1e-12, draws)
    if gate == "width":
        error = (own["estimate"] - own["truth"]).to_numpy(dtype=float)
        std_error = own["std_error"].to_numpy(dtype=float)
        if lost and len(own):
            edge = std_error.max() if fill == "worst" else std_error.min()
            error = np.append(error, np.full(lost, error.mean()))
            std_error = np.append(std_error, np.full(lost, edge))
        _, value = width_upper(error, std_error)
        slack = WIDTH_CEILING - value if value < WIDTH_CEILING else min(-1e-12, 2.0 - value)
        return Gate(cell.name, arm, gate, value, WIDTH_CEILING, slack, len(error))
    if gate == "status":
        every = rows.loc[(rows["cell"] == cell.name) & (rows["arm"] == "rule")]
        moved = float(every["status_moved"].sum())
        return Gate(cell.name, arm, gate, moved, 0.0, -abs(moved), len(every))
    raise ValueError(f"unknown gate {gate!r}")


def gate_table(rows: pd.DataFrame, lost: Mapping[str, int] | None = None) -> pd.DataFrame:
    """Every gate of the cells in ``rows``."""
    lost = lost or {}
    present = set(rows["cell"])
    out = []
    for name, cell in CELLS.items():
        if name not in present:
            continue
        for gate, arm in gates_of(cell):
            read = read_gate(cell, gate, arm, rows, lost.get(name, 0))
            row = dataclasses.asdict(read)
            row["horizon"] = cell.horizon
            row["verdict"] = "pass" if read.passed else "red"
            out.append(row)
    columns = ["cell", "horizon", "arm", "gate", "value", "line", "slack", "draws", "verdict"]
    return pd.DataFrame(out, columns=columns)


def reading_table(rows: pd.DataFrame) -> pd.DataFrame:
    """Each arm's coverage, bias and width by horizon: all shown samples, and parts of them."""
    out = []
    order = {name: i for i, name in enumerate(CELLS)}
    keys = ["cell", "horizon", "arm"]
    for key, chosen in sorted(rows.groupby(keys), key=lambda item: (order[item[0][0]], *item[0])):
        shown = chosen.loc[chosen["withheld"] == 0]
        flag = shown["flagged"] > 0.5
        parts = {
            "shown": shown,
            "flagged": shown.loc[flag],
            "not flagged": shown.loc[~flag],
            "supported": shown.loc[shown["supported"] > 0.5],
        }
        for low, high in ((1, 2), (3, 5), (6, 20), (21, N)):
            units = shown["units"].between(low, high)
            parts[
                f"flagged, {low} to {high} units" if high < N else f"flagged, over {low - 1} units"
            ] = shown.loc[flag & units]
        for part, frame in parts.items():
            if frame.empty:
                continue
            hits, draws = int(frame["covered"].sum()), len(frame)
            error = (frame["estimate"] - frame["truth"]).to_numpy(dtype=float)
            spread = float(error.std(ddof=1)) if draws > 1 else math.nan
            low_end, high_end = exact_interval(hits, draws)
            out.append(
                {
                    **dict(zip(keys, key, strict=True)),
                    "part": part,
                    "draws": draws,
                    "share": draws / len(chosen),
                    "coverage": hits / draws,
                    "coverage_low": low_end,
                    "coverage_high": high_end,
                    "bias_sd": float(error.mean()) / spread if spread else math.nan,
                    "se_ratio": float(frame["std_error"].mean()) / spread if spread else math.nan,
                    "withheld": float((chosen["withheld"] == 1).mean()),
                    "withheld_unseen": float((chosen["unseen_status"] == 1).mean()),
                    "status_open": int(chosen["status_open"].sum()),
                }
            )
    return pd.DataFrame(out)


__all__ = [
    "CELLS",
    "PRIMARY",
    "Cell",
    "draw",
    "fit",
    "gate_table",
    "gates_of",
    "key_records",
    "read_gate",
    "reading_table",
    "truth",
]
