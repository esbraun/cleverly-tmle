"""Shared entry point for saved results."""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .validation.interval_check import IntervalCheck


class IntervalCheckMixin:
    """Expose the interval check even where the analysis needs another simulation."""

    def check_interval(
        self,
        estimand: str | None = None,
        *,
        n_draws: int = 400,
        n_jobs: int = 1,
        random_state: int | None = None,
    ) -> IntervalCheck:
        """Simulate coverage of the usual interval in populations built from this fit.

        Parameters
        ----------
        estimand : str or None
            Estimate name. Required when the fit reports several.
        n_draws : int
            Independent samples per population.
        n_jobs : int
            Number of parallel refits.
        random_state : int or None
            Seed shared by the scenarios. Defaults to the fit's seed, if any.

        Returns
        -------
        IntervalCheck
            Counts and simulation ranges for the fitted population and changes in risk.
        """
        from .validation.interval_check import check_interval

        return check_interval(
            self, estimand, n_draws=n_draws, n_jobs=n_jobs, random_state=random_state
        )
