r"""Evidence for the bound ratio of ``LTMLE`` and ``SDR`` (``cumulative-bound-omission``, X340).

A cumulative bound divides a clipped row by more than its probability.  The omitted curve is what
that removes from the influence curve, and ``bound_ratio`` compares the reported standard error
with the error at the unclipped weights.  ``omission_reach`` is the error that the bound could
hide, in standard errors.  An estimate whose ratio is below .95 and whose reach is at least .65
reports no interval.

**The claim.** Where both numbers are past their cuts, the interval would miss because of the
clipping, and it is withheld.  With a ratio of .95 or more the interval is shown and covers as the
unclipped fit does.  With a lower ratio and a small reach it is shown and covers at least .90, on
the two laws where cells ``k4`` and ``b1`` place it.  The former rule, more than 5% of a scored row
set clipped, fails the first two.

**Design.** A cell is one law, engine, fold count, bound and estimate (:data:`CELLS`).  Every key
fits its draw twice with one seed: at the cell's bound (``bounded``) and at :data:`OPEN`
(``open``), which clips nothing.  The laws are in
:mod:`tests.studies._cumulative_bound_omission_law`.  Both arms read the plug-in interval, which
is the interval that a shown estimate reports.  In cell ``z1`` a deep treatment tree reads
probabilities of exactly 0 for rows that did follow.  No fit can divide by them, so its open arm is
in sample with a tree of two leaves, which finds the law's two regions.  Cell ``k4`` is a design
of ``few-cluster-longitudinal-designs`` at 30 clusters, whose intervals the ratio alone would often
withhold although they cover.

**Gates** (:func:`gate_table`).  A limit of a coverage is an end of the two-sided 99% exact
interval, and a limit of a difference on the same draws an end of the 99% score interval of Tango
(1998), :func:`paired_interval`.

===============  ==========================  ==================================================
gate             role of the cell            statement
===============  ==========================  ==================================================
``reference``    clipped, kept, edge         the open fit covers at least .925 (lower limit),
                                             or .90 on ``k4``
``control``      clipped                     the bounded fit covers under .90 (upper limit) and
                                             at least .03 less than the open fit (paired limit)
``withheld``     clipped, auto               the share of draws withheld is at least .99, or .90
                                             on ``auto``, and so is the share whose own ratio
                                             is below .95
``old_line``     clipped, kept               the 5% rule shows at least .99 of a clipped cell,
                                             and withholds at least .90 of ``k1``
``kept``         kept                        the share of draws shown is at least .95
``shown``        kept, edge                  the shown intervals cover at least .925 (lower
                                             limit), or .90 on ``k4``, and at most .015 less than
                                             the open fit on the same draws (paired limit)
``decision``     all but reported            both numbers of every draw are finite and not
                                             negative, no draw past both cuts of the rule is
                                             shown, and under a fixed bound no other is withheld,
                                             unless a contrast reads a level with a ratio below .95
``added``        ``k4``, price               the shown intervals whose ratio is below .95 and whose
                                             reach is below .65 cover at least .90 (lower limit)
``selection``    edge, price                 between .15 and .85 of the draws are shown
``price``        price                       the shown intervals cover at least .90 (lower limit)
``derived``      derived                     where both levels have a ratio of .95 or more, the
                                             bounded contrast covers as in ``control``, and at
                                             least .99 are withheld and are past both cuts
===============  ==========================  ==================================================
"""

from __future__ import annotations

import hashlib
import math
import time
import warnings
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, Final

import numpy as np
import pandas as pd
from scipy.optimize import brentq
from scipy.stats import norm

from cleverly.utils.quantiles import beta_quantile
from tests.studies import _cumulative_bound_omission_law as law
from tests.studies import cumulative_bound_rate as rate
from tests.studies import few_cluster_longitudinal_designs as few

#: The bound of the ``open`` arm.  It clips no row of any law.
OPEN: Final = (1e-6, 1.0)
ARMS: Final = ("bounded", "open")
#: The cut of the shipped rule and the clipped share of the former one, restated.
CUT: Final = 0.95
REACH_CUT: Final = 0.65
OLD_LINE: Final = 0.05

#: The lines of the gates.
COVERAGE_FLOOR: Final = 0.925
#: The coverage that an interval shown for its small reach keeps.
PRICE_FLOOR: Final = 0.90
CONTROL_CEILING: Final = 0.90
CONTROL_LOSS: Final = 0.03
SHOWN_LOSS: Final = 0.015
WITHHELD_FLOOR: Final[Mapping[str, float]] = {"clipped": 0.99, "auto": 0.90}
OLD_SHOWN_FLOOR: Final = 0.99
OLD_WITHHELD_FLOOR: Final = 0.90
KEPT_FLOOR: Final = 0.95
EDGE_BAND: Final = (0.15, 0.85)
LEVEL: Final = 0.99

ROLES: Final = ("clipped", "kept", "edge", "auto", "derived", "price", "reported")


@dataclass(frozen=True)
class Cell:
    """One configuration, the estimate it reads and the role that selects its gates."""

    name: str
    role: str
    law: str
    n: int
    bound: Any
    estimate: str
    replicates: int = 6_000
    engine: str = "ltmle"
    folds: int = 1
    parameters: Mapping[str, float] = field(default_factory=dict)
    #: Whether the former 5% rule has a declared failure here.
    old_line: bool = False
    #: Whether the open arm is fitted in sample because the bounded arm reads probabilities of 0.
    open_in_sample: bool = False
    #: The floor of the open and of the shown coverage.
    floor: float = COVERAGE_FLOOR

    @property
    def open_folds(self) -> int:
        """The fold count of the open arm."""
        return 1 if self.open_in_sample else self.folds


def _thin(name: str, p: float, g: float, **rest: Any) -> Cell:
    given: dict[str, Any] = {"law": "thin", "estimate": "always", **rest}
    return Cell(name, parameters={"p": p, "g": g}, **given)


def _grid(name: str, **rest: Any) -> Cell:
    return Cell(name, law="grid", n=4_000, parameters={"intercept": -0.15, "shift": 0.0}, **rest)


def _square(name: str, intercept: float, slope: float, square: float, **rest: Any) -> Cell:
    given = {"intercept": intercept, "slope": slope, "square": square}
    return Cell(name, law="square", parameters=given, **rest)


_THIN_CLIPPED: Final[dict[str, Any]] = {"role": "clipped", "n": 96_000, "bound": 0.05}

CELLS: Final[Mapping[str, Cell]] = {
    cell.name: cell
    for cell in (
        _thin("c1", 0.2, 0.1, old_line=True, **_THIN_CLIPPED),
        _thin("c2", 0.2, 0.1, old_line=True, folds=5, **_THIN_CLIPPED),
        _thin("c3", 0.2, 0.1, old_line=True, engine="sdr", **_THIN_CLIPPED),
        _grid("c4", role="clipped", bound=0.25, estimate="contrast"),
        _square(
            "c5",
            0.4,
            0.8,
            0.5,
            role="clipped",
            n=16_000,
            bound=0.04,
            estimate="never",
            old_line=True,
        ),
        _thin("c6", 0.2, 0.1, **{**_THIN_CLIPPED, "law": "hazard"}),
        _thin("k1", 0.2, 0.7, role="kept", replicates=9_000, n=12_000, bound=0.37, old_line=True),
        _grid("k2", role="kept", replicates=9_000, bound=0.08, estimate="contrast"),
        _thin("k3", 0.2, 0.7, role="kept", replicates=9_000, n=12_000, bound=0.37, law="hazard"),
        _grid("e1", role="edge", bound=0.12, estimate="never", replicates=30_000),
        _square(
            "e2",
            0.0,
            0.3,
            0.3,
            role="edge",
            n=8_000,
            bound=0.10,
            estimate="always",
            replicates=30_000,
        ),
        Cell(
            "k4",
            "kept",
            "few_clusters",
            1_200,
            "auto",
            "contrast",
            replicates=9_000,
            folds=5,
            floor=PRICE_FLOOR,
        ),
        Cell("s1", "clipped", "stay", 32_000, 0.2, "always", old_line=True),
        Cell("p1", "clipped", "random", 40_000, 0.018, "random", old_line=True),
        Cell("b1", "price", "mix", 5_000, 0.4, "always", replicates=30_000),
        *(
            Cell(f"a1_{size}k_{estimate}", "auto", "law5_nv", 1_000 * size, "auto", estimate, 2_000)
            for size in (8, 32)
            for estimate in ("never", "contrast")
        ),
        Cell(
            "z1",
            "clipped",
            "region",
            4_000,
            0.05,
            "always",
            folds=5,
            old_line=True,
            open_in_sample=True,
        ),
        Cell(
            "d1",
            "derived",
            "shared",
            16_000,
            0.04,
            "contrast",
            parameters={"p": 0.2, "g": 0.12, "amplitude": 24.0},
        ),
        _grid("r1", role="reported", bound=0.15, estimate="never", replicates=2_000),
        _thin("r2", 0.05, 0.1, role="reported", n=16_000, bound=0.05, replicates=2_000),
        _thin(
            "r4",
            0.05,
            0.1,
            role="reported",
            n=2_000,
            bound=0.01,
            folds=5,
            replicates=2_000,
            open_in_sample=True,
        ),
        _square(
            "r3",
            0.4,
            0.8,
            0.0,
            role="reported",
            n=16_000,
            bound=0.04,
            estimate="never",
            replicates=2_000,
        ),
    )
}


# ---- draws and fits -----------------------------------------------------------------------------


def _seeds(stream: str, cell: str, index: int) -> tuple[int, int]:
    """The draw seed and the fit seed of a key."""
    text = "\x1f".join(("cumulative-bound-omission", stream, cell, str(index))).encode()
    digest = hashlib.sha256(text).digest()
    return int.from_bytes(digest[:8], "little"), int.from_bytes(digest[8:12], "little") >> 1


#: The design of ``few-cluster-longitudinal-designs`` that ``few_clusters`` draws, and its size law.
FEW_CLUSTERS: Final = ("k2_l3_censored_end", "equal40")


def _clusters(n: int) -> int:
    return n // few.law.CLUSTER_SIZE


def draw(cell: Cell, index: int, stream: str, n: int | None = None) -> pd.DataFrame:
    """Replicate ``index`` of ``cell`` on ``stream``."""
    seed, _ = _seeds(stream, cell.name, index)
    if cell.law == "law5_nv":
        return rate.law.draw("law5_nv", n or cell.n, seed)
    if cell.law == "few_clusters":
        name, sizes = FEW_CLUSTERS
        design = few.law.DESIGNS_BY_NAME[name]
        return few.law.draw(design, _clusters(n or cell.n), sizes, seed, latent="scaled")
    return law.draw(cell.law, n or cell.n, np.random.default_rng(seed), **cell.parameters)


def truth(cell: Cell) -> float:
    """The exact value of the cell's estimate."""
    if cell.law == "law5_nv":
        return rate.law.truths()[_names(cell)[cell.estimate]]
    if cell.law == "few_clusters":
        return few.estimand_truths(FEW_CLUSTERS[0])[_names(cell)[cell.estimate]]
    return law.truths(cell.law, **cell.parameters)[cell.estimate]


def _learners(cell: Cell, arm: str) -> dict[str, Any]:
    from sklearn.dummy import DummyClassifier, DummyRegressor
    from sklearn.linear_model import LogisticRegression
    from sklearn.tree import DecisionTreeClassifier

    from cleverly.learners import GLM
    from tests.discrete_law_hazard_time_varying import CellMeans, CellProbabilities

    if cell.law == "square":
        return dict.fromkeys(("outcome_learner", "pseudo_learner", "treatment_learner"), GLM())
    if cell.law in ("stay", "mix"):
        # A constant outcome model, which is wrong on purpose.
        outcome = DummyRegressor() if cell.law == "mix" else DummyClassifier()
        return {
            "outcome_learner": outcome,
            "pseudo_learner": DummyRegressor(),
            "treatment_learner": CellProbabilities(),
        }
    if cell.law == "region":
        # The outcome model is linear in W, which is wrong on purpose.
        size = {"min_samples_leaf": 10} if arm == "bounded" else {"max_leaf_nodes": 2}
        return {
            "outcome_learner": LogisticRegression(),
            "treatment_learner": DecisionTreeClassifier(random_state=0, **size),
        }
    out: dict[str, Any] = {
        "outcome_learner": CellMeans(),
        "treatment_learner": CellProbabilities(),
    }
    if cell.law == "random":
        out["censoring_learner"] = CellProbabilities()
    return out if cell.law == "hazard" else {**out, "pseudo_learner": CellMeans()}


def _levels(cell: Cell) -> tuple[str, ...]:
    """The plans of the cell's fit."""
    return ("random",) if cell.law == "random" else ("never", "always")


def _plans(cell: Cell) -> dict[str, Any]:
    from cleverly.interventions import Stochastic

    if cell.law == "random":
        share = law.RANDOM_PLAN

        def density(history: pd.DataFrame) -> np.ndarray:
            return np.tile([1.0 - share, share], (len(history), 1))

        return {"random": (Stochastic(density, "random", density_kind="known"),)}
    visits = len(law.roles(cell.law)["treatment"])
    return {"never": (0,) * visits, "always": (1,) * visits}


def _fit_few_clusters(cell: Cell, frame: pd.DataFrame, bound: Any) -> Any:
    """The fit of the few-cluster study with estimated nuisances, for its two static plans."""
    design = few.law.DESIGNS_BY_NAME[FEW_CLUSTERS[0]]
    others = tuple(r.name for r in few.law.regimens(design) if r.name not in _levels(cell))
    nodes = few.law.columns(design)
    subject = few.subject(
        design, _clusters(len(frame)), "ltmle_cross_fitted", "estimated", exclude=others,
        g_bounds=bound,
    )  # fmt: skip
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return subject.fit(frame, id=few.law.ID, **nodes)


def fit(cell: Cell, frame: pd.DataFrame, arm: str, seed: int) -> Any:
    """One fit of ``cell`` at its own bound, or at :data:`OPEN`."""
    from cleverly.longitudinal import LTMLE, SDR

    engine = {"ltmle": LTMLE, "sdr": SDR}[cell.engine]
    given = cell.bound if isinstance(cell.bound, str) else (cell.bound, 1.0)
    bound = given if arm == "bounded" else OPEN
    folds = cell.folds if arm == "bounded" else cell.open_folds
    if cell.law == "law5_nv":
        return rate.fit(cell.engine, frame, "auto", folds, seed, bound=bound)
    if cell.law == "few_clusters":
        return _fit_few_clusters(cell, frame, bound)
    settings: dict[str, Any] = {}
    if cell.law == "hazard":
        settings = {"survival_model": "hazard", "targeting": "one_step"}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return engine(
            _plans(cell),
            reference=_levels(cell)[0],
            g_bounds=bound,
            n_folds=folds,
            simultaneous=False,
            random_state=seed,
            **_learners(cell, arm),
            **settings,
        ).fit(frame, **law.roles(cell.law))


def _names(cell: Cell) -> dict[str, str]:
    """The result's name of each level and of the contrast."""
    if cell.law in ("hazard", "law5_nv"):
        at = 2 if cell.law == "hazard" else rate.law.HORIZON
        stem = "risk_regimen" if cell.law == "hazard" else "ey_regimen"
        levels = {name: f"{stem}[{name} @ t={at}]" for name in ("never", "always")}
        return {**levels, "contrast": f"ate_regimen[always vs never @ t={at}]"}
    levels = {name: f"ey_regimen[{name}]" for name in _levels(cell)}
    return {**levels, "contrast": "ate_regimen[always vs never]"}


def _scored(result: Any, cell: Cell) -> list[Any]:
    """The regimen fits that the cell's estimate reads."""
    wanted = ("never", "always") if cell.estimate == "contrast" else (cell.estimate,)
    last = max((f.horizon for f in result.fits.values() if f.horizon is not None), default=None)
    return [f for f in result.fits.values() if f.regimen.label in wanted and f.horizon == last]


def arm_record(cell: Cell, result: Any) -> dict[str, Any]:
    """What one fit reports for the cell's estimate."""
    names = _names(cell)
    if cell.role == "derived":
        estimate = result.contrast(
            lambda value: value[0] - value[1], [names["always"], names["never"]], name="contrast"
        )
    else:
        estimate = result.estimates[names[cell.estimate]]
    fits = _scored(result, cell)
    low, high = estimate.plugin_interval
    ratio, reach = estimate.bound_ratio, estimate.omission_reach
    levels = [result.estimates[names[name]].bound_ratio for name in _levels(cell)]
    zero = any(
        bool(
            np.any(
                np.asarray(f.cumulative_unbounded)[np.asarray(node.trained_on), node.time - 1] <= 0
            )
        )
        for f in fits
        for node in f.scored_nodes
    )
    return {
        "psi": float(estimate.psi),
        "se": float(estimate.plugin_std_error),
        "low": float(low),
        "high": float(high),
        "ratio": math.nan if ratio is None else float(ratio),
        "reach": math.nan if reach is None else float(reach),
        "level_ratio": min((float(r) for r in levels if r is not None), default=math.nan),
        "withheld": int(not estimate.supplies_inference),
        "status": str(estimate.inference),
        "clipped": max(float(result._max_truncated(f)[0]) for f in fits),
        "zero": int(zero),
    }


def key_records(
    cell: Cell, index: int, stream: str, frame: pd.DataFrame, arms: Sequence[str] = ARMS
) -> list[dict[str, Any]]:
    """One record per arm of a key."""
    _, seed = _seeds(stream, cell.name, index)
    value = truth(cell)
    out = []
    for arm in arms:
        start = time.perf_counter()
        record = arm_record(cell, fit(cell, frame, arm, seed))
        record.update(
            cell=cell.name,
            arm=arm,
            replicate=index,
            n=len(frame),
            truth=value,
            covered=int(record["low"] <= value <= record["high"]),
            seconds=time.perf_counter() - start,
        )
        out.append(record)
    return out


# ---- intervals ----------------------------------------------------------------------------------


def exact_interval(hits: int, draws: int, level: float = LEVEL) -> tuple[float, float]:
    """The two-sided exact (Clopper-Pearson) interval of a share."""
    if draws == 0:
        return 0.0, 1.0
    tail = (1.0 - level) / 2.0
    low = 0.0 if hits == 0 else float(beta_quantile(tail, hits, draws - hits + 1))
    high = 1.0 if hits == draws else float(beta_quantile(1.0 - tail, hits + 1, draws - hits))
    return low, high


def _score(difference: float, gained: int, lost: int, draws: int) -> float:
    r"""The score statistic of a paired difference of two shares (Tango 1998).

    ``gained`` pairs hit under the first arm only and ``lost`` under the second only.  At a
    difference :math:`\Delta` the restricted estimate :math:`q` of the probability of a lost pair
    solves the likelihood equation of the multinomial, a quadratic, and the variance of the
    observed difference is :math:`\{2q + \Delta(1 - \Delta)\}/n`.
    """
    a = 2.0 * draws
    b = -gained - lost + (2.0 * draws - gained + lost) * difference
    c = -lost * difference * (1.0 - difference)
    q = (math.sqrt(max(b * b - 4.0 * a * c, 0.0)) - b) / (2.0 * a)
    variance = draws * (2.0 * q + difference * (1.0 - difference))
    gap = gained - lost - draws * difference
    if variance <= 0.0:
        return 0.0 if gap == 0.0 else math.copysign(math.inf, gap)
    return gap / math.sqrt(variance)


def paired_interval(
    gained: int, lost: int, draws: int, level: float = LEVEL
) -> tuple[float, float]:
    """The score interval of the difference of two shares on the same draws."""
    if draws == 0:
        return -1.0, 1.0
    z = float(norm.ppf(0.5 + level / 2.0))
    middle = (gained - lost) / draws
    edge = 1.0 - 1e-12

    def solve(target: float, low: float, high: float, limit: float) -> float:
        at = [_score(value, gained, lost, draws) - target for value in (low, high)]
        if at[0] * at[1] > 0.0:
            return limit
        return float(brentq(lambda d: _score(d, gained, lost, draws) - target, low, high))

    lower = -1.0 if middle <= -edge else solve(z, -edge, middle, -1.0)
    upper = 1.0 if middle >= edge else solve(-z, middle, edge, 1.0)
    return lower, upper


# ---- gates --------------------------------------------------------------------------------------


def pairs(rows: pd.DataFrame, cell: str) -> pd.DataFrame:
    """One row per draw of ``cell``, the open arm's columns with the suffix ``_open``."""
    chosen = rows.loc[rows["cell"] == cell]
    arms = {arm: chosen.loc[chosen["arm"] == arm].set_index("replicate") for arm in ARMS}
    return arms["bounded"].join(arms["open"], how="inner", rsuffix="_open").sort_index()


def _coverage(name: str, hits: pd.Series) -> dict[str, float]:
    low, high = exact_interval(int(hits.sum()), len(hits))
    share = float(hits.mean()) if len(hits) else math.nan
    return {name: share, f"{name}_low": low, f"{name}_high": high}


def _loss(frame: pd.DataFrame) -> tuple[float, float, float]:
    """The bounded coverage less the open one on the same draws, with its limits."""
    gained = int(((frame["covered"] == 1) & (frame["covered_open"] == 0)).sum())
    lost = int(((frame["covered"] == 0) & (frame["covered_open"] == 1)).sum())
    low, high = paired_interval(gained, lost, len(frame))
    return ((gained - lost) / len(frame) if len(frame) else math.nan), low, high


def _old_withheld(frame: pd.DataFrame) -> pd.Series:
    return frame["clipped"] > OLD_LINE


def past_cuts(frame: pd.DataFrame) -> pd.Series:
    """The draws whose ratio and reach both lie past their cuts, so that the rule withholds."""
    return (frame["ratio"] < CUT) & (frame["reach"] >= REACH_CUT)


def added_draws(frame: pd.DataFrame) -> pd.DataFrame:
    """The shown draws that the ratio alone would withhold and a small reach keeps."""
    low = (frame["ratio"] < CUT) & (frame["reach"] < REACH_CUT)
    return frame.loc[(frame["withheld"] == 0) & low]


def cell_gates(cell: Cell, rows: pd.DataFrame) -> list[dict[str, Any]]:
    """Every gate of ``cell``: the numbers it reads, its line and its verdict."""
    frame = pairs(rows, cell.name)
    role = cell.role
    out: list[dict[str, Any]] = []

    def gate(name: str, passed: bool, line: str, draws: int, **values: float) -> None:
        reading = "; ".join(f"{key} {value:.4f}" for key, value in values.items())
        out.append(
            {
                "cell": cell.name,
                "gate": name,
                "draws": draws,
                "reading": reading,
                "line": line,
                "verdict": "pass" if passed else "red",
            }
        )

    def covers_less(name: str, chosen: pd.DataFrame) -> None:
        bounded = _coverage("bounded", chosen["covered"])
        difference, _, high = _loss(chosen)
        gate(
            name,
            len(chosen) > 0 and bounded["bounded_high"] < CONTROL_CEILING and high <= -CONTROL_LOSS,
            f"bounded_high < {CONTROL_CEILING}, difference_high <= -{CONTROL_LOSS}",
            len(chosen),
            bounded=bounded["bounded"],
            bounded_high=bounded["bounded_high"],
            difference=difference,
            difference_high=high,
        )

    def covers_alike(name: str, chosen: pd.DataFrame) -> None:
        shown = _coverage("shown", chosen["covered"])
        difference, low, _ = _loss(chosen)
        gate(
            name,
            len(chosen) > 0 and shown["shown_low"] >= cell.floor and low >= -SHOWN_LOSS,
            f"shown_low >= {cell.floor}, difference_low >= -{SHOWN_LOSS}",
            len(chosen),
            shown=shown["shown"],
            shown_low=shown["shown_low"],
            open=float(chosen["covered_open"].mean()),
            difference=difference,
            difference_low=low,
        )

    def covers_the_price(name: str, chosen: pd.DataFrame) -> None:
        covered = _coverage(name, chosen["covered"])
        gate(
            name,
            covered[f"{name}_low"] >= PRICE_FLOOR,
            f"{name}_low >= {PRICE_FLOOR}",
            len(chosen),
            **{key: covered[key] for key in (name, f"{name}_low")},
            open=float(chosen["covered_open"].mean()),
        )

    draws = len(frame)
    shown = frame.loc[frame["withheld"] == 0]
    withheld_share = float(frame["withheld"].mean())
    if role != "reported":
        # Every plan of the study has a reach, so a draw without one is a fault of the fit.
        numbers = frame[["ratio", "reach"]]
        wrong = ~(np.isfinite(numbers) & (numbers >= 0.0)).all(axis=1)
        # A draw past both cuts is withheld.  Under a fixed bound nothing else withholds one,
        # except that a contrast takes the status of a level, whose own ratio is then low.
        past = past_cuts(frame)
        wrong |= past & (frame["withheld"] == 0)
        if cell.bound != "auto":
            own = cell.estimate != "contrast" or frame["level_ratio"] >= CUT
            wrong |= ~past & (frame["withheld"] == 1) & own
        gate("decision", not wrong.any(), "unexplained = 0", draws, unexplained=float(wrong.sum()))
    if role in ("clipped", "kept", "edge"):
        reference = _coverage("open", frame["covered_open"])
        gate(
            "reference",
            reference["open_low"] >= cell.floor,
            f"open_low >= {cell.floor}",
            draws,
            open=reference["open"],
            open_low=reference["open_low"],
        )
    if role == "clipped":
        covers_less("control", frame)
    if role in WITHHELD_FLOOR:
        floor = WITHHELD_FLOOR[role]
        # A withheld level or the sparse-weight trigger can give the status alone, so the
        # estimate's own ratio must reach the floor by itself.
        values = {
            "withheld": withheld_share,
            "below_cut": float((frame["ratio"] < CUT).mean()),
        }
        line = f"withheld >= {floor}, below_cut >= {floor}"
        gate("withheld", min(values.values()) >= floor, line, draws, **values)
    if cell.old_line:
        old = float(_old_withheld(frame).mean())
        if role == "clipped":
            passed, line = 1.0 - old >= OLD_SHOWN_FLOOR, f"old_shown >= {OLD_SHOWN_FLOOR}"
            gate("old_line", passed, line, draws, old_shown=1.0 - old)
        else:
            passed, line = old >= OLD_WITHHELD_FLOOR, f"old_withheld >= {OLD_WITHHELD_FLOOR}"
            gate("old_line", passed, line, draws, old_withheld=old)
    if role == "kept":
        gate("kept", 1.0 - withheld_share >= KEPT_FLOOR, f"shown >= {KEPT_FLOOR}", draws,
             shown=1.0 - withheld_share)  # fmt: skip
    if role in ("kept", "edge"):
        covers_alike("shown", shown)
    if cell.name == "k4" or role == "price":
        covers_the_price("added", added_draws(frame))
    if role == "price":
        covers_the_price("price", shown)
    if role in ("edge", "price"):
        low, high = EDGE_BAND
        gate("selection", low <= 1.0 - withheld_share <= high, f"{low} <= shown <= {high}", draws,
             shown=1.0 - withheld_share)  # fmt: skip
    if role == "derived":
        both = frame.loc[frame["level_ratio"] >= CUT]
        covers_less("derived_control", both)
        floor = WITHHELD_FLOOR["clipped"]
        values = {
            "withheld": float(both["withheld"].mean()) if len(both) else 0.0,
            "past_cuts": float(past_cuts(both).mean()) if len(both) else 0.0,
        }
        line = f"withheld >= {floor}, past_cuts >= {floor}"
        gate("derived", min(values.values()) >= floor, line, len(both), **values)
    return out


def gate_table(rows: pd.DataFrame, cells: Iterable[str] | None = None) -> pd.DataFrame:
    """Every gate of every cell in ``rows``."""
    present = set(rows["cell"])
    chosen = [name for name in (cells or CELLS) if name in present]
    return pd.DataFrame([gate for name in chosen for gate in cell_gates(CELLS[name], rows)])


def reading_table(rows: pd.DataFrame) -> pd.DataFrame:
    """Each cell's coverage, standard-error ratio and shares, for both arms and the shown draws."""
    out = []
    for name in (name for name in CELLS if name in set(rows["cell"])):
        frame = pairs(rows, name)
        zero = frame.loc[frame["zero"] == 1]
        parts = {
            "all": frame,
            "shown": frame.loc[frame["withheld"] == 0],
            "withheld": frame.loc[frame["withheld"] == 1],
            "added": added_draws(frame),
            "raw 0": zero,
        }
        for part, chosen in parts.items():
            if chosen.empty:
                continue
            row: dict[str, Any] = {"cell": name, "part": part, "draws": len(chosen)}
            for arm, suffix in (("bounded", ""), ("open", "_open")):
                spread = float(chosen[f"psi{suffix}"].std()) if len(chosen) > 1 else math.nan
                error = chosen[f"psi{suffix}"] - chosen["truth"]
                row[f"{arm}_coverage"] = float(chosen[f"covered{suffix}"].mean())
                row[f"{arm}_se_ratio"] = float(chosen[f"se{suffix}"].mean()) / spread
                row[f"{arm}_bias_sd"] = float(error.mean()) / spread
            row["median_ratio"] = float(chosen["ratio"].median())
            row["median_reach"] = float(chosen["reach"].median())
            row["withheld"] = float(chosen["withheld"].mean())
            row["old_withheld"] = float(_old_withheld(chosen).mean())
            row["clipped"] = float(chosen["clipped"].mean())
            row["seconds"] = float((chosen["seconds"] + chosen["seconds_open"]).mean())
            out.append(row)
    return pd.DataFrame(out)
