"""Independent binary histories and population projections for cumulative clipping."""

from functools import lru_cache
from itertools import product

import numpy as np
import pandas as pd
from scipy.special import expit
from sklearn.base import BaseEstimator, ClassifierMixin, RegressorMixin

from cleverly.learners import GLM
from cleverly.longitudinal import LTMLE, SDR, BlipProjection
from cleverly.msm import MSM
from tests.studies import cumulative_bound_omission as mixture

STREAMS = [
    "C1",
    "C2",
    "C3",
    "C4",
    "C5",
    "C6",
    "C7",
    "C8",
    "I8",
    "C9",
    "S1",
    "S2",
    "S3",
    "S4",
    "N1",
    "N2",
    "O",
    "E1",
    "E2",
    "Mix",
    "Rare",
]
ARMS = {"never": (0, 0), "first": (1, 0), "second": (0, 1), "always": (1, 1)}
PAIR = {k: ARMS[k] for k in ("never", "always")}
STRAT = {"C1", "C2", "C3", "S1", "S2", "S3", "N1"}
BLIP = {"C6", "C7", "C8", "I8", "N2", "E2"}
NORMAL = {"C8", "I8", "O", "Rare", "C9"}
TERMS = dict(
    zip(
        STREAMS,
        [
            "S1",
            "S1",
            "S1",
            "never",
            "dose",
            "W",
            "W",
            "W",
            "W",
            "always:b1",
            "always:S0",
            "always:S0",
            "always:S0",
            "second",
            "always:S1",
            "W",
            "always",
            "dose",
            "intercept",
            "always",
            "always",
        ],
        strict=True,
    )
)
BOUNDS = dict(
    zip(
        STREAMS,
        [
            0.08,
            0.08,
            0.08,
            0.12,
            0.12,
            0.35,
            0.35,
            0.30,
            0.30,
            0.07,
            0.08,
            0.08,
            0.08,
            0.12,
            "auto",
            "auto",
            "auto",
            0.055,
            0.125,
            0.4,
            "auto",
        ],
        strict=True,
    )
)


#: The root of every seed of the streams.
ROOT = 338903


def seeds(key, phase, index):
    return tuple(
        np.random.SeedSequence([ROOT, phase, STREAMS.index(key) + 1, index, p]) for p in (1, 2, 3)
    )


def identity(key, phase, index):
    """A number that the data seed of a draw alone gives, so that a row can prove its key."""
    # 52 bits survive a column of floats.
    return int(seeds(key, phase, index)[0].generate_state(1, np.uint64)[0] >> np.uint64(12))


@lru_cache(None)
def identities(key, phase, count):
    """The numbers of the first draws of a stream."""
    return np.array([identity(key, phase, index) for index in range(count)], np.int64)


def size(key):
    if key in STRAT:
        return 16000
    if key in BLIP:
        return 8000 if key in NORMAL else 12000
    if key in NORMAL:
        return 4000
    return 5000 if key == "Mix" else 6000


class _M(BaseEstimator):
    def fit(self, X, y, sample_weight=None):
        X = np.asarray(X, float)
        y = np.asarray(y, float)
        w = np.ones(len(y)) if sample_weight is None else np.asarray(sample_weight, float)
        self.classes_ = np.array([0, 1])
        u, i = np.unique(X.round(9), axis=0, return_inverse=True)
        i = i.ravel()
        self.t_ = dict(zip(map(tuple, u), np.bincount(i, w * y) / np.bincount(i, w), strict=True))
        self.g_ = np.average(y, weights=w)
        return self

    def _m(self, X):
        u, i = np.unique(np.asarray(X, float).round(9), axis=0, return_inverse=True)
        return np.array([self.t_.get(tuple(r), self.g_) for r in u])[i.ravel()]


class R(RegressorMixin, _M):
    def predict(self, X):
        return self._m(X)


class C(ClassifierMixin, _M):
    def predict_proba(self, X):
        p = self._m(X)
        return np.column_stack([1 - p, p])

    def predict(self, X):
        return (self._m(X) > 0.5).astype(int)


def outcome(key, w, s, v, a, l, b):
    if key in {"I8", "C8"}:
        return expit(
            -0.5 + 0.7 * w + 0.4 * a + 0.5 * b + 0.6 * l + 0.8 * b * w + 0.8 * (b - 0.5) * w * w
        )
    if key in BLIP:
        return expit(-0.5 + 0.5 * w + 0.4 * a + 0.5 * b + 0.6 * l + 0.6 * b * w)
    if key == "C9":
        return expit(-0.5 + 0.5 * w + 0.4 * a + 0.5 * b + 0.6 * l + 0.3 * v)
    return expit(-0.5 + 0.7 * w + 0.4 * a + 0.5 * b + 0.6 * l + 0.3 * s)


def draw(key, rng, n=None):
    n = size(key) if n is None else n
    if key == "Mix":
        return mixture.law.draw("mix", n, rng)

    def flip(p):
        return (rng.random(n) < p).astype(int)

    cols = {}
    s = v = 0
    if key == "C9":
        v = cols["V"] = rng.normal(size=n)
    if key not in NORMAL | BLIP:
        s = cols["S"] = flip(0.2)
    w = cols["W"] = rng.normal(size=n) if key in NORMAL else rng.integers(-1, 2, n)
    if key in {"C8", "I8"}:
        cols["S"] = flip(0.3)
    logit = (-0.15 + 0.8 * s if key in STRAT else {"Rare": -2.2, "O": -0.9}.get(key, 0.4)) + 0.6 * w
    if key == "C9":
        logit = 0.4 + 0.8 * v + 0.4 * w
    a = cols["A1"] = flip(0.5 if key in BLIP else expit(logit))
    if key in BLIP:
        retain = {"C6": 1.5, "N2": 1.5, "C8": 0.3, "I8": 0.3}.get(key, -1.0)
        kept = cols["C1"] = flip(expit(retain + (1.2 if key in NORMAL else 1) * w)).astype(float)
    l = cols["L2"] = flip(expit(-0.2 + 0.6 * w + 0.8 * a))
    prob = expit(logit + (0.4 if key == "C9" else 0.6) * l)
    if key in BLIP:
        prob = expit((-1 if key == "C6" else -0.5) + 0.8 * w) if key in {"C6", "N2"} else 0.5
    b = cols["A2"] = flip(prob)
    cols["Y"] = flip(outcome(key, w, s, v, a, l, b))
    if key in BLIP:
        cols["C2"] = np.ones(n)
        for col in ("L2", "A2", "C2", "Y"):
            cols[col] = np.where(kept, cols[col], np.nan)
    return pd.DataFrame(cols)


def design(key, label, w, s, v):
    t = float(label == "always")
    one = np.ones_like(w, dtype=float)
    if key in STRAT:
        return np.column_stack([1 - s, s, t * (1 - s), t * s])
    if key == "C9":
        return np.column_stack([one, v, t * one, t * v])
    if key in ("C5", "E1"):
        return np.column_stack([one, one * sum(ARMS[label])])
    if key in ("O", "Rare"):
        return np.column_stack([one, *[one * (label == arm) for arm in list(ARMS)[1:]], w])
    return np.column_stack([one * (label == arm) for arm in (PAIR if key == "Mix" else ARMS)])


def terms(key):
    if key in STRAT:
        return ("S0", "S1", "always:S0", "always:S1")
    if key == "C9":
        return ("b0", "b1", "always:b0", "always:b1")
    if key in ("O", "Rare"):
        return ("1", "first", "second", "always", "W")
    if key in ("C5", "E1"):
        return ("1", "dose")
    if key in BLIP:
        return ("intercept", "W")
    return tuple(PAIR if key == "Mix" else ARMS)


def names(key):
    """The reported name of every coefficient of a stream."""
    if key not in BLIP:
        return tuple(f"msm_regimen[{term}]" for term in terms(key))
    second = [f"{plan}:{term}" for plan in ("reference", "1.0") for term in terms(key)]
    return (
        "blip_projection[A1:1:intercept]",
        *(f"blip_projection[A2:1.0:{term}]" for term in terms(key)),
        "node1:msm_regimen[reference:intercept]",
        "node1:msm_regimen[1:intercept]",
        *(f"node2:msm_regimen[{name}]" for name in second),
    )


def target(key):
    """The name of the gated coefficient."""
    if key not in BLIP:
        return f"msm_regimen[{TERMS[key]}]"
    stem = "node2:msm_regimen" if key == "I8" else "blip_projection"
    return f"{stem}[{'' if key == 'I8' else 'A2:'}1.0:{TERMS[key]}]"


@lru_cache(None)
def truth(key, nodes=160):
    if key == "Mix":
        return {"never": 0.024, "always": 0.024}
    if key in NORMAL:
        w, m = np.polynomial.hermite_e.hermegauss(nodes)
        m /= m.sum()
    else:
        w, m = np.arange(-1.0, 2.0), np.ones(3) / 3
    s = v = np.zeros_like(w)
    if key == "C9":
        v, w = [a.ravel() for a in np.meshgrid(w, w)]
        m = np.outer(m, m).ravel()
    if key not in NORMAL | BLIP:
        s = np.repeat([0.0, 1.0], 3)
        w = np.tile(w, 2)
        m = np.r_[0.8 * m, 0.2 * m]
    dim = len(terms(key))
    gram, rhs = np.zeros((dim, dim)), np.zeros(dim)
    if key in BLIP:
        x = np.column_stack([np.ones_like(w), w])
        for a, l in product(range(2), repeat=2):
            p = expit(-0.2 + 0.6 * w + 0.8 * a)
            mass = 0.5 * m * (p if l else 1 - p)
            gram += x.T @ (mass[:, None] * x)
            rhs += x.T @ (mass * (outcome(key, w, s, v, a, l, 1) - outcome(key, w, s, v, a, l, 0)))
    else:
        for label, (a, b) in (PAIR if key in STRAT or key == "C9" else ARMS).items():
            x = design(key, label, w, s, v)
            p = expit(-0.2 + 0.6 * w + 0.8 * a)
            mean = p * outcome(key, w, s, v, a, 1, b) + (1 - p) * outcome(key, w, s, v, a, 0, b)
            gram += x.T @ (m[:, None] * x)
            rhs += x.T @ (m * mean)
    return dict(zip(terms(key), np.linalg.solve(gram, rhs), strict=True))


def fit(key, frame, bound, split, learner, *, plans_only=False):
    def model(label, h, base):
        return design(
            key, str(label), base.get("W", np.ones(len(base))), base.get("S"), base.get("V")
        )

    opts = {
        "random_state": split,
        "simultaneous": False,
        "g_bounds": bound if bound == "auto" else (bound, 1.0),
        "n_folds": 5 if key in {"C2", "C3", "S2", "S3"} else 2 if key in BLIP else 1,
    }
    columns = {
        "outcome": "Y",
        "treatment": ["A1", "A2"],
        "baseline": [name for name in frame if name in {"V", "W", "S"}],
        "time_varying": [[], ["L2"]],
    }
    if key == "Mix":
        cell = mixture.CELLS["b1"]
        opts.update(mixture._learners(cell, "bounded"))
        plans = mixture._plans(cell)
        columns = mixture.law.roles("mix")
    else:
        plans = PAIR if key in STRAT or key == "C9" else ARMS
        opts.update(
            outcome_learner=GLM() if key in NORMAL else C(),
            treatment_learner=GLM() if key in NORMAL else C(),
            pseudo_learner=GLM() if key in NORMAL else R(),
        )
    for name, obj in opts.items():
        if name.endswith("_learner") and "random_state" in obj.get_params():
            obj.set_params(random_state=learner)
    if key in BLIP:
        return BlipProjection(features={2: ["W"]}, **opts).fit(
            frame, censoring=["C1", "C2"], **columns
        )
    engine = SDR if key in {"C3", "S3"} else LTMLE
    if plans_only:
        return engine(plans, reference="never", **opts).fit(frame, **columns)
    return engine(
        plans, reference=None, msm=MSM(design=model, terms=terms(key), design_kind="known"), **opts
    ).fit(frame, **columns)
