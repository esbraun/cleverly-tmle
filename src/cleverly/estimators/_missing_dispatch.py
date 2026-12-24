"""Armwise and shared bounded steps for the two missing-data DR constructions."""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

import numpy as np

from ..fluctuation._missing_path import MissingPath
from ..fluctuation._missing_step import solve_missing_step
from ..fluctuation._treatment_fit import TreatmentFailure
from ..fluctuation.mechanism import MechanismFluctuation

if TYPE_CHECKING:
    from .._typing import FloatArray
    from ..data import CausalData
    from ._nuisance import NuisanceEstimates
    from ._treatment_transaction import Transaction
    from .targeting import StratumBlocks


class MissingDispatch:
    """Freeze groups on effective entry denominators, retaining raw offset sources."""

    def __init__(
        self,
        data: CausalData,
        nuisance: NuisanceEstimates,
        weights: FloatArray,
        blocks: StratumBlocks | None,
        bounds: tuple[float, float],
        nuisance_bound: float,
        *,
        randomized: bool,
    ) -> None:
        self.audit: list[dict[str, object]] = []
        self.arms = nuisance.arms
        self.bounds = bounds
        self.floor = nuisance_bound
        self.weights = weights
        self.rows = rows = weights > 0
        self.strata = None if blocks is None else blocks.strata
        self.n_strata = 1 if blocks is None else len(blocks.labels)
        g = nuisance.bounded_propensity(bounds)
        m = nuisance.bounded_missingness(nuisance_bound) if randomized else None
        self.path = MissingPath(
            g[rows],
            weights[rows],
            self.arms,
            bounds,
            treatment=np.asarray(data.treatment, dtype=float)[rows],
            observation=None if m is None else m[rows],
            observed=np.asarray(data.observed, dtype=bool)[rows],
            nuisance_bound=nuisance_bound,
            strata=None if self.strata is None else self.strata[rows],
            n_strata=self.n_strata,
        )

    def check(
        self,
        tx: Transaction,
        phase: str,
        treatment: FloatArray,
        observation: FloatArray | None = None,
        *,
        arm: float | None = None,
    ) -> None:
        """Use exactly the denominators of the next design, including binary subtraction."""
        g = np.clip(treatment[self.rows], *self.bounds)
        if g.ndim == 1:
            g = np.column_stack((1.0 - g, g))
        m = None if observation is None else np.clip(observation[self.rows], self.floor, 1.0)
        groups = self.path.check(g, m, arm=arm)
        self.audit.append(
            {
                "route": tx.route,
                "step": tx.step,
                "equation": tx.equation,
                "phase": phase,
                "arm": arm,
                "groups": groups,
            }
        )

    def single(
        self,
        tx: Transaction,
        response: FloatArray,
        source: FloatArray,
        covariate: FloatArray,
        weights: FloatArray,
        bounds: tuple[float, float],
        tol: float,
        arm: float,
    ) -> MechanismFluctuation:
        incoming = source if tx.component == "observation" else np.clip(source, *bounds)
        try:
            fit, details = solve_missing_step(
                response,
                source,
                incoming,
                covariate,
                weights,
                bounds=bounds,
                tol=tol,
                indicator=arm,
                component=tx.component,
                strata=self.strata,
                n_strata=self.n_strata,
                required=self.rows,
            )
            self.audit.extend(
                dict(row, route=tx.route, step=tx.step, equation=tx.equation, arm=arm)
                for row in details
            )
            tx.mechanism(fit)
            p = fit.propensity[self.rows]
            if not np.all((p >= bounds[0]) & (p <= bounds[1])):
                raise TreatmentFailure("invalid returned mechanism probability", "prediction")
        except TreatmentFailure as exc:
            exc.detail.setdefault("arm", arm)
            raise
        return fit

    def solve(
        self,
        tx: Transaction,
        treatment: FloatArray,
        source: FloatArray,
        covariate: FloatArray,
        tol: float,
        observation: FloatArray | None = None,
    ) -> MechanismFluctuation:
        """A scalar carrier alone identifies a shared binary treatment tilt."""
        if source.ndim == 1:
            upper = self.arms[1]
            fit = self.single(
                tx,
                (treatment == upper).astype(float),
                source,
                covariate,
                self.weights,
                self.bounds,
                tol,
                upper,
            )
            self.check(tx, "shared", fit.propensity, observation)
            return fit

        # The design is stratum-major. The solver and score reader concatenate arm blocks.
        updated = source.copy()
        fits: list[MechanismFluctuation] = []
        for j, arm in enumerate(self.arms):
            fit = self.single(
                tx,
                (treatment == arm).astype(float),
                source[:, j],
                covariate[:, j :: len(self.arms)],
                self.weights,
                self.bounds,
                tol,
                arm,
            )
            updated[:, j] = fit.propensity
            self.check(tx, "arm", updated, observation, arm=arm)
            fits.append(fit)
        return MechanismFluctuation(
            propensity=updated,
            epsilon=np.concatenate([fit.epsilon for fit in fits]),
            score=np.concatenate([fit.score for fit in fits]),
            score_initial=np.concatenate([fit.score_initial for fit in fits]),
            score_scale=np.concatenate([fit.score_scale for fit in fits]),
            n_iter=max(fit.n_iter for fit in fits),
            loglik=math.fsum(float(fit.loglik) for fit in fits if fit.loglik is not None),
        )
