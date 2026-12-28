"""One fixed treatment-indicator fit on positive-weight production rows."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from scipy.special import expit

from .._typing import FloatArray
from ._treatment_certificate import TreatmentCertificate
from ._treatment_design import TreatmentDesign

_Bounds = tuple[float, float] | None
_SLACK = 128.0 * float(np.finfo(float).eps)


@dataclass(frozen=True)
class TreatmentResult:
    """Production endpoint before the caller's cumulative and carry checks."""

    epsilon: FloatArray
    prediction: FloatArray
    increment: FloatArray
    diagnostics: dict[str, object]


def check_probability(p: FloatArray) -> None:
    """Check both stored and complementary probabilities before consumption."""
    for value in (p, 1.0 - p):
        if not np.all((value > 1e-12) & (value < 1.0 - 1e-12)):
            raise ValueError("treatment probability in numerical exclusion zone")


def _log_odds(p: FloatArray) -> FloatArray:
    return np.log(p) - np.log1p(-p)


def _increment(h: FloatArray, epsilon: FloatArray) -> FloatArray:
    with np.errstate(over="ignore", invalid="ignore"):
        change = h @ epsilon
    if not np.all(np.isfinite(change)):
        raise ValueError("nonfinite treatment logit increment")
    return change


def _tilt(p: FloatArray, change: FloatArray) -> FloatArray:
    logits = _log_odds(p) + change
    if not np.all(np.isfinite(logits)):
        raise ValueError("nonfinite treatment proposal logit")
    raw = expit(logits)
    # A logit round trip must never reverse a small signed increment.
    return np.where(change > 0, np.maximum(p, raw), np.where(change < 0, np.minimum(p, raw), p))


def predict(p: FloatArray, h: FloatArray, epsilon: FloatArray, bounds: _Bounds) -> FloatArray:
    """Apply the production coefficient, leaving carry acceptance to the caller."""
    check_probability(p)
    raw = _tilt(p, _increment(h, epsilon))
    return raw if bounds is None else np.clip(raw, *bounds)


def _sum(values: FloatArray) -> float:
    try:
        total = math.fsum(values)
    except OverflowError as exc:
        raise ValueError("overflow in treatment sum") from exc
    if not math.isfinite(total):
        raise ValueError("nonfinite treatment sum")
    return total


def has_subnormal_weight(w: FloatArray) -> bool:
    """Inspect stored bits before floating comparisons can drop a row."""
    magnitude = np.asarray(w, dtype=float).view(np.uint64) << 1
    return bool(np.any((magnitude > 0) & (magnitude < 1 << 53)))


def _product(x: FloatArray, y: FloatArray) -> FloatArray:
    """Refuse a subnormal product, including a nonzero term flushed to zero."""
    with np.errstate(under="ignore"):
        result = x * y
    small = np.abs(result) < 2.0**-1022
    if np.any(small):
        nonzero = ((x.view(np.uint64) << 1) != 0) & ((y.view(np.uint64) << 1) != 0)
        if np.any(small & nonzero):
            raise ValueError("underflow in treatment likelihood product")
    return result


def _trial_objective(a: FloatArray, logits: FloatArray, w: FloatArray) -> float:
    """Evaluate the Bernoulli log likelihood even when expit rounds to one."""
    if not np.all(np.isfinite(logits)):
        raise ValueError("nonfinite treatment trial logit")
    loss = np.logaddexp(0.0, np.where(a == 1, -logits, logits))
    if np.any(loss < 2.0**-1022):
        raise ValueError("underflow in treatment trial loss")
    return -_sum(_product(w, loss))


class TreatmentBlock:
    """Share inner tests and a separate acceptance gate across both search routes."""

    def __init__(
        self, a: FloatArray, p: FloatArray, h: FloatArray, w: FloatArray, n: int, tol: float
    ) -> None:
        self.a, self.p, self.h, self.w = (np.array(x, dtype=float, copy=True) for x in (a, p, h, w))
        if has_subnormal_weight(self.w):
            raise ValueError("subnormal treatment weight")
        if not (
            self.a.ndim == 1
            and self.p.shape == self.w.shape == self.a.shape
            and 0 < self.a.size <= n
            and self.h.ndim == 2
            and len(self.h) == len(self.a)
            and np.all((self.a == 0) | (self.a == 1))
            and np.all(self.w > 0)
            and math.isfinite(tol)
            and tol >= 0
        ):
            raise ValueError("invalid positive-weight treatment block")
        check_probability(self.p)
        self.mass = _sum(self.w)
        # Keep the likelihood comparisons, including slack and differences,
        # in common units. Scale up tiny blocks exactly before multiplication.
        # Mixed scales can still lose individual terms, checked by _product.
        self._shift = max(0, -math.frexp(self.mass)[1]) if self.mass < 2.0**-512 else 0
        self._weights = np.ldexp(self.w, self._shift) if self._shift else self.w
        self._mass = math.ldexp(self.mass, self._shift)
        self._allow_overlap = False
        self._tol = tol
        self.threshold = tol * min(n, self.mass)
        if not math.isfinite(self.threshold):
            raise ValueError("nonfinite treatment score tolerance")
        self.design = TreatmentDesign(self.h)
        self.certificate = TreatmentCertificate(self.h, self.design.c, self.a, self.w, n, tol)
        self.updates = 0
        self._base: dict[str, object] = {
            "rank": self.design.rank,
            "pivots": self.design.pivots,
            "scales": self.design.scales,
            "condition": self.design.condition,
            "mass": self.mass,
            "threshold": self.threshold,
        }

        self.diagnostics = self._base.copy()

    def _miss(self, s: FloatArray) -> str | None:
        self.diagnostics = self._base.copy()
        return self._check(s, self.diagnostics)

    def _check(self, s: FloatArray, checks: dict[str, object]) -> str | None:
        with np.errstate(over="ignore", invalid="ignore"):
            gradient = ((self.w * (self.a - s))[:, None] * self.h).sum(axis=0)
        checks.update(gradient=tuple(map(float, gradient)), updates=self.updates)
        if not np.all(np.isfinite(gradient)):
            return "nonfinite treatment gradient"
        if np.any(np.abs(gradient) > self.threshold):
            return "treatment gradient exceeds tolerance"
        cert = self.certificate
        passed = cert.check(s)
        if not passed and self._allow_overlap and math.isfinite(cert.max_correction):
            passed = cert.check_overlap(s)
        checks.update(
            method=cert.method, max_correction=cert.max_correction, min_margin=cert.min_margin
        )
        if not passed:
            return "treatment gradient, correction or strict signed margin uncertified"
        return None

    def qualifies(self, epsilon: FloatArray, bounds: _Bounds) -> bool:
        """Test a solver proposal without applying any consumer veto."""
        try:
            mapped = self.design.project(epsilon)
            return self._check(predict(self.p, self.h, mapped, bounds), {}) is None
        except (ValueError, ArithmeticError):
            return False

    def solve_free(self) -> FloatArray:
        """Search from zero in all coordinates of the thin left singular basis."""
        self.updates = 0
        miss = self._miss(self.p)
        if miss is None:
            return np.zeros(self.h.shape[1])
        if not self.design.rank:
            raise ValueError(miss)
        try:
            with np.errstate(over="raise", invalid="raise", divide="raise", under="ignore"):
                return self._newton()
        except (np.linalg.LinAlgError, ArithmeticError) as exc:
            raise ValueError("singular or nonfinite treatment Newton system") from exc

    def _newton(self) -> FloatArray:
        u, singular, vt = np.linalg.svd(self.design.c, full_matrices=False)
        x = _log_odds(self.p)
        beta = np.zeros(self.design.rank)
        s = self.p
        objective = _trial_objective(self.a, x, self._weights)
        for update in range(1, 51):
            information = u.T @ ((self._weights * s * (1 - s))[:, None] * u)
            score = u.T @ (self._weights * (self.a - s))
            if not (np.all(np.isfinite(information)) and np.all(np.isfinite(score))):
                raise ValueError("nonfinite treatment Newton system")
            step = np.linalg.solve(information, score)
            if not np.all(np.isfinite(step)):
                raise ValueError("nonfinite treatment Newton step")
            for k in range(30):
                try:
                    trial = beta + 2.0 ** (-k) * step
                    theta = vt.T @ (trial / singular)
                    epsilon = self.design.coefficient(theta)
                    change = _increment(self.h, epsilon)
                    value = _trial_objective(self.a, x + change, self._weights)
                except (ValueError, ArithmeticError):
                    continue
                if value - objective >= -_SLACK * max(self._mass, abs(objective), abs(value)):
                    beta, objective = trial, value
                    break
            else:
                raise ValueError("treatment Newton line search exhausted")
            self.updates = update
            s = _tilt(self.p, change)
            miss = self._miss(s)
            if miss is None:
                return epsilon
        # Retain the first previously certified coefficient for bitwise
        # stability. This search no longer determines availability.
        # At saturation, rounding in the other rows can decide the sign
        # of the projected residual. Search the local floating-point
        # neighbourhood only for a fully certified coefficient. Preserve
        # the original rank map and the Newton likelihood comparison.
        if np.any((1 - s == 1) | (s == 1)) and self.certificate.max_correction <= self._tol:
            for power in range(8):
                for sign in (-1, 1):
                    factor = 1 + sign * math.ldexp(1.0, power - 52)
                    nearby = self.design.coefficient(theta * factor)
                    delta = _increment(self.h, nearby)
                    value = _trial_objective(self.a, x + delta, self._weights)
                    slack = _SLACK * max(self._mass, abs(objective), abs(value))
                    if value - objective >= -slack and self._miss(_tilt(self.p, delta)) is None:
                        return nearby
        # Retry the original final iterate, never a failed neighbour.
        # The same independent proof applies at the final recheck.
        self._allow_overlap = True
        miss = self._miss(s)
        if miss is None:
            return epsilon
        raise ValueError(f"treatment Newton update budget exhausted ({miss})")

    def finish(self, epsilon: FloatArray, bounds: _Bounds) -> TreatmentResult:
        """Recheck the selected endpoint once. A veto ends this transaction."""
        self.diagnostics = self._base.copy()
        # Free Newton already maps theta with a single rounding. Projecting
        # again could perturb a general exact dependency after that rounding.
        mapped = self.design.project(epsilon) if bounds is not None else epsilon.copy()
        change = _increment(self.h, mapped)
        raw = _tilt(self.p, change)
        s = raw if bounds is None else np.clip(raw, *bounds)
        miss = self._miss(s)
        clipped = raw != s
        self.diagnostics.update(
            max_increment=float(np.max(np.abs(change))),
            max_clipped_increment=float(np.max(np.abs(change[clipped]), initial=0.0)),
            clipped=int(clipped.sum()),
            lower_contacts=None if bounds is None else int((s == bounds[0]).sum()),
            upper_contacts=None if bounds is None else int((s == bounds[1]).sum()),
        )
        if miss is not None:
            raise ValueError(miss)
        # A free proposal only supplies a score and a segment destination.
        # The segment checks both consumed probabilities against its box.
        if bounds is not None:
            check_probability(s)
        try:
            with np.errstate(over="raise", invalid="raise", divide="raise", under="ignore"):
                self._check_gain(s, change)
        except ArithmeticError as exc:
            raise ValueError("nonfinite treatment likelihood calculation") from exc
        if np.any(np.abs(change[clipped]) > math.log(3.0)):
            raise ValueError("clipped treatment logit increment exceeds log(3)")
        return TreatmentResult(mapped, s, change, self.diagnostics.copy())

    def _check_gain(
        self, s: FloatArray, change: FloatArray, diagnostics: dict[str, object] | None = None
    ) -> None:
        w, a = self._weights, self.a
        lp, lq = np.log(self.p), np.log1p(-self.p)
        # expit can round a finite free logit to an endpoint. Price those
        # rows from the logit without taking a log of the rounded zero.
        saturated = (s == 0) | (s == 1)
        if saturated.any():
            logits = _log_odds(self.p) + change
            ls = -np.logaddexp(0.0, -logits)
            lt = -np.logaddexp(0.0, logits)
        else:
            ls, lt = np.log(s), np.log1p(-s)
        initial = _sum(_product(w, np.where(a == 1, lp, lq)))
        objective = _sum(_product(w, np.where(a == 1, ls, lt)))
        gain = objective - initial
        # For nearby endpoints retain the stored probability difference. For
        # distant free proposals avoid forming a log1p argument close to -1.
        dl, dr = ls - lp, lt - lq
        delta = s - self.p
        near = np.abs(delta) <= 0.5 * self.p
        dl[near] = np.log1p(delta[near] / self.p[near])
        near = np.abs(delta) <= 0.5 * (1 - self.p)
        dr[near] = np.log1p(-delta[near] / (1 - self.p[near]))
        kl = _product(w, s * dl + (1 - s) * dr)
        weighted = _product(w, a - s)
        actual = _product(weighted, dl - dr)
        divergence, product = _sum(kl), _sum(actual)
        discrepancy = math.fsum((gain, -divergence, -product))
        scale = max(self._mass, abs(initial), abs(objective))
        slack = _SLACK * scale
        identity_slack = _SLACK * max(scale, _sum(np.abs(kl)), _sum(np.abs(actual)))
        statistics = {
            "initial_objective": initial,
            "objective": objective,
            "gain": gain,
            "kl": divergence,
            "actual_product": product,
            "linear_product": _sum(_product(weighted, change)),
            "discrepancy": discrepancy,
            "gain_slack": slack,
            "identity_slack": identity_slack,
        }
        report = self.diagnostics if diagnostics is None else diagnostics
        report.update({k: math.ldexp(v, -self._shift) for k, v in statistics.items()})
        if gain < -slack:
            raise ValueError("negative treatment likelihood gain")
        if abs(discrepancy) > identity_slack:
            raise ValueError("treatment likelihood identity discrepancy exceeds tolerance")
        if abs(math.ldexp(objective, -self._shift)) < 2.0**-1022:
            raise ValueError("underflow reporting treatment objective")
