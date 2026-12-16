r"""The block engine of the plug-in :math:`\nu^2` bias against the frozen dense engine (X143 part 4).

:class:`~cleverly.sensitivity._second_order.PluginStack` computes the Rilstone-Srivastava-Ullah
bias from the block-arrowhead structure of the stack (its module docstring).  The dense engine it
replaced is frozen in ``tests/unit/_plugin_stack_frozen``: it forms the Jacobian by
Jacobian-vector products of the base rows, the bias with ``Q = -(A - Pi)^{-1} - Pi``, and the
curvature over the eigenpairs of the sandwich.  W10 checks that engine's closed forms against
central differences (``test_omitted_variable_plugin_second_order.py``), and W11 and W12 check
the shipped engine against exact laws.

* W10b compares the two engines on every stack the unit tests build, at three block sizes: the
  point, every root coordinate, the curve, each ``V_kk``, and the block pieces (``J_k``,
  ``rho_k``, ``a``, and the first-order and curvature vectors of the assembly).
* Two null families carry an unidentified direction: a duplicated column, and a covariate that is
  zero on one fold's training rows only, so that ``rho_0`` has a component on the null direction.
* :class:`TestTheBlockMutations` commits one deliberate mutation per block of the engine, each
  with the witness that fails under it and that witness's floor.
* The engine-level invariance: one covariate scaled by ``s`` with its coefficient divided by
  ``s`` is the same model.  The block engine holds the bias at ``s = 1e7``, where the dense
  engine's eigen cutoff drops directions.  Production refuses such stacks as ``singular``.
"""

from __future__ import annotations

import contextlib
import dataclasses
import functools
from collections.abc import Callable, Iterator
from typing import Any

import numpy as np
import pytest

import cleverly.sensitivity._second_order as so
import tests.unit._plugin_stack_frozen._second_order as frozen
import tests.unit.test_omitted_variable_plugin_second_order as w
from cleverly.sensitivity._second_order import StackFold

#: The tolerance of the block engine against the dense one, relative to each value's scale.
#: The largest deviation measured was 1.1e-14.
W10B_RTOL = 1e-11

Arguments = tuple[tuple[Any, ...], dict[str, Any]]


def _captured(build: Callable[[], Any]) -> Arguments:
    """The engine arguments a test builder passes, without building an engine."""
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(w, "PluginStack", lambda *a, **k: (a, k))
        out = build()
    return out  # type: ignore[no-any-return]


def _random(case: tuple[int, str, int], cluster: bool) -> Callable[[], Arguments]:
    return lambda: w._random_stack(*case, cluster=cluster, engine=lambda *a, **k: (a, k))


@functools.cache
def _null_families() -> dict[str, Arguments]:
    """A duplicated column, and a covariate zero on fold 0's training rows and not on its tests.

    The second family's null direction is not orthogonal to ``rho_0``, a sum over test rows.
    """
    rng = np.random.default_rng(11)
    n = 60
    x = np.column_stack([np.ones(n), rng.normal(size=(n, 2))])
    labels = np.arange(n) % 3
    arms = (rng.random(n) < 0.5).astype(int)
    out: dict[str, Arguments] = {}
    for kind in ("duplicate", "train-only"):
        if kind == "duplicate":
            design = np.column_stack([x, x[:, 2]])
        else:
            design = np.column_stack([x, rng.normal(size=n) * (labels == 0)])
        theta = np.array([[0.2, 0.3, -0.1, -0.1]])
        folds = []
        for f in range(3):
            train, test = labels != f, labels == f
            coefficients = theta + 0.02 * f
            p = 1 / (1 + np.exp(-(design @ coefficients[0])))
            information = (design[train] * (p * (1 - p))[train][:, None]).T @ design[train]
            values, vectors = np.linalg.eigh(information)
            null = vectors[:, :1] if values[0] < 1e-10 * values[-1] else np.zeros((4, 0))
            folds.append(StackFold(design, coefficients, np.zeros((4, 4)), train, test, null=null))
        weights = rng.uniform(0.5, 2, n)
        out[f"{kind}-mean"] = (folds, arms, 2, weights, "mean", 1, 0, None), {}
        out[f"{kind}-att"] = (folds, arms, 2, weights, "att", 1, 0, 1), {}
    return out


def _law(name: str, off: bool) -> Callable[[], Arguments]:
    design = w.W12[name][0]
    if off:
        return lambda: _captured(lambda: design.stack(1000, theta=design.theta() + 0.1))
    return lambda: _captured(lambda: design.stack(w.LAW_ROWS))


#: Every stack W10b reads, by group.
GROUPS: dict[str, dict[str, Callable[[], Arguments]]] = {
    "random": {w._w10_id(case): _random(case, False) for case in w.W10_CASES},
    "clustered": {w._w10_id(case): _random(case, True) for case in w.W10_CASES},
    "laws": {name: _law(name, False) for name in w.W12},
    "off-law": {name: _law(name, True) for name, (d, _, _) in w.W12.items() if not d.known},
    "known": {
        "known-ate": lambda: _captured(lambda: w.Design(known=True).stack(w.LAW_ROWS)),
        "cox-snell": lambda: _captured(lambda: w.BASE.stack(400)),
        "random-design": lambda: _captured(lambda: w.random_design_stack(10**7)),
    },
    "null": {
        f"{kind}-{group}": functools.partial(lambda key: _null_families()[key], f"{kind}-{group}")
        for kind in ("duplicate", "train-only")
        for group in ("mean", "att")
    },
}

CASES = [(group, name) for group, members in GROUPS.items() for name in members]


@functools.cache
def arguments(group: str, name: str) -> Arguments:
    return GROUPS[group][name]()


def block_engine(group: str, name: str, block: int | None = None) -> so.PluginStack:
    positional, keywords = arguments(group, name)
    return so.PluginStack(*positional, **keywords, block=block)


@functools.cache
def dense_engine(group: str, name: str) -> Any:
    positional, keywords = arguments(group, name)
    return frozen.PluginStack(*positional, **keywords)


@functools.cache
def dense_bias(group: str, name: str) -> Any:
    return dense_engine(group, name).bias()


def _relative(new: Any, old: Any, scale: float | None = None) -> float:
    new, old = np.asarray(new, dtype=float), np.asarray(old, dtype=float)
    reference = float(np.max(np.abs(old))) if scale is None else scale
    return float(np.max(np.abs(new - old))) / max(reference, 1e-300)


def point_deviation(group: str, name: str, block: int | None = None) -> float:
    """The block engine's point bias against the dense engine's, relative."""
    reference = dense_bias(group, name).point
    return abs(block_engine(group, name, block).bias().point - reference) / abs(reference)


def _blocks(group: str, name: str) -> list[int | None]:
    """Block sizes 1 and 7 and every row at once."""
    rows = len(arguments(group, name)[0][1])
    return [1, 7, rows]


class TestTheBlockEngineIsTheDenseEngine:
    """W10b: the block engine equals the dense engine on every stack of the unit tests."""

    @pytest.mark.parametrize(("group", "name"), CASES, ids=[f"{g}-{n}" for g, n in CASES])
    def test_the_bias_curve_and_sandwich(self, group: str, name: str) -> None:
        old = dense_engine(group, name)
        reference = dense_bias(group, name)
        scale = max(
            float(np.max(np.abs(reference.curve))), float(np.max(np.abs(old.rows(old.root))))
        )
        variance = old.root_variance() if old.folds else None
        for block in _blocks(group, name):
            new = block_engine(group, name, block)
            bias = new.bias()
            assert abs(bias.point - reference.point) <= W10B_RTOL * abs(reference.point)
            assert _relative(bias.root, reference.root) <= W10B_RTOL
            assert _relative(bias.curve, reference.curve, scale) <= W10B_RTOL
            np.testing.assert_allclose(new.root, old.root, rtol=1e-13, atol=0)
            for k, block_variance in enumerate(new.theta_variance()):
                assert variance is not None
                dense = variance[old.layout.theta(k), old.layout.theta(k)]
                assert _relative(block_variance, dense) <= W10B_RTOL

    @pytest.mark.parametrize(
        ("group", "name"),
        [case for case in CASES if case[0] in ("random", "clustered", "null")],
        ids=[f"{g}-{n}" for g, n in CASES if g in ("random", "clustered", "null")],
    )
    def test_the_block_pieces(self, group: str, name: str) -> None:
        """``J_k``, ``rho_k`` and ``a`` against the dense ``A``; the assembly's vectors."""
        old = dense_engine(group, name)
        dense = old.information(old.root)
        new, captured = _assembled(lambda: block_engine(group, name, 7), so)
        old_captured = _assembled(lambda: dense_engine(group, name), frozen)[1]
        layout = old.layout
        informations = new.captured_information
        for k in range(layout.folds):
            theta = layout.theta(k)
            np.testing.assert_allclose(
                informations[k],
                -dense[theta, theta],
                rtol=0,
                atol=W10B_RTOL * np.abs(dense[theta, theta]).max(),
            )
            np.testing.assert_allclose(
                new.rho[k], dense[layout.nu, theta], rtol=0, atol=W10B_RTOL * np.abs(dense).max()
            )
        if layout.share is not None:
            assert new.a == pytest.approx(dense[layout.nu, layout.share], rel=W10B_RTOL)
        for part in ("first", "curvature", "penalty"):
            assert _relative(captured[part], old_captured[part]) <= W10B_RTOL, part

    @pytest.mark.parametrize(
        ("group", "name"),
        [case for case in CASES if case[0] in ("random", "clustered")],
        ids=[f"{g}-{n}" for g, n in CASES if g in ("random", "clustered")],
    )
    def test_the_dense_jacobian_is_block_arrowhead(self, group: str, name: str) -> None:
        """Every block of ``A`` outside ``theta_k theta_k``, ``nu theta_k``, ``nu p``, ``p p``
        and ``nu nu`` is exactly zero."""
        old = dense_engine(group, name)
        dense = old.information(old.root)
        layout = old.layout
        allowed = np.zeros_like(dense, dtype=bool)
        for k in range(layout.folds):
            allowed[layout.theta(k), layout.theta(k)] = True
            allowed[layout.nu, layout.theta(k)] = True
        if layout.share is not None:
            allowed[layout.share, layout.share] = True
            allowed[layout.nu, layout.share] = True
        allowed[layout.nu, layout.nu] = True
        assert np.all(dense[~allowed] == 0.0)

    def test_the_training_only_null_direction_meets_rho(self) -> None:
        """The family's witness: ``rho_0`` has a component on fold 0's null direction.

        Measured ``|rho_0 . N| / |rho_0|`` = 0.448 (ATE) and 0.315 (ATT).
        """
        for group, floor in (("mean", 0.4), ("att", 0.3)):
            engine = block_engine("null", f"train-only-{group}")
            engine.bias()
            null = engine.folds[0].null[:, 0]
            rho = engine.rho[0]
            assert abs(float(rho @ null)) / float(np.linalg.norm(rho)) > floor


def _assembled(build: Callable[[], Any], module: Any) -> tuple[Any, dict[str, Any]]:
    """The engine ``build`` makes, after its bias, and the vectors its ``_assemble`` received."""
    captured: dict[str, Any] = {}
    original = module._assemble

    def spy(q: Any, first: Any, curvature: Any, penalty: Any, layout: Any) -> Any:
        captured.update(first=first, curvature=curvature, penalty=penalty)
        return original(q, first, curvature, penalty, layout)

    informations: dict[int, Any] = {}
    original_information = so.PluginStack._fold_information

    def keep(self: Any, k: int) -> Any:
        out = original_information(self, k)
        informations[k] = out[0]
        return out

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(module, "_assemble", spy)
        patch.setattr(so.PluginStack, "_fold_information", keep)
        engine = build()
        engine.bias()
    engine.captured_information = informations
    return engine, captured


# ------------------------------------------------------------------------------ the mutations


def _drop_rho(patch: pytest.MonkeyPatch) -> None:
    original = so.PluginStack._dense

    def dense(self: Any, k: int, *arguments: Any) -> None:
        original(self, k, *arguments)
        self.nu_theta[k] = np.zeros_like(self.nu_theta[k])

    patch.setattr(so.PluginStack, "_dense", dense)


def _drop_cross_variance(patch: pytest.MonkeyPatch) -> None:
    original = so._sandwich
    patch.setattr(
        so,
        "_sandwich",
        lambda q, meat, layout: dataclasses.replace(
            original(q, meat, layout), cross=np.zeros_like(meat.cross)
        ),
    )


def _wrong_fold(patch: pytest.MonkeyPatch) -> None:
    patch.setattr(so, "_variance_of", lambda fold, folds: (fold + 1) % folds)


def _assembly(*, curvature: bool = True, penalty: bool = True) -> Callable[..., Any]:
    def assemble(q: Any, first: Any, curv: Any, pen: Any, layout: Any) -> Any:
        curv = curv.copy()
        if not curvature:
            curv[layout.thetas] = 0.0
        return q @ (first + 0.5 * curv + (pen if penalty else 0.0 * pen))

    return assemble


def _drop_theta_curvature(patch: pytest.MonkeyPatch) -> None:
    patch.setattr(so, "_assemble", _assembly(curvature=False))


def _drop_penalty_bracket(patch: pytest.MonkeyPatch) -> None:
    patch.setattr(so, "_assemble", _assembly(penalty=False))


def _drop_own_direction(patch: pytest.MonkeyPatch) -> None:
    patch.setattr(so, "_first_alpha", lambda b, g, t, alpha_p, d_p: alpha_p * d_p)


def _meat_on_rows(patch: pytest.MonkeyPatch) -> None:
    def rows(self: Any, chosen: Any, starts: Any, z: Any) -> Any:
        return z, self.mass[chosen], self.u_p[chosen]

    patch.setattr(so.PluginStack, "_meat_units", rows)


def _no_theta_centring(patch: pytest.MonkeyPatch) -> None:
    patch.setattr(so.PluginStack, "_strata_means", lambda self, k: None)


def _no_share_centring(patch: pytest.MonkeyPatch) -> None:
    original = so.PluginStack._row_units
    patch.setattr(
        so.PluginStack,
        "_row_units",
        lambda self, values: values if self.strata is not None else original(self, values),
    )


def _second_alpha(*, e: bool = True, pp: bool = True, cross: bool = True) -> Callable[..., Any]:
    def second(
        b: Any, e_: Any, g: Any, omega: Any, omega_p: Any, b_p: Any, alpha_pp: Any, v_pp: Any
    ) -> Any:
        jacobian = so._jacobian(g)
        outer = np.einsum("bcm,bml,bdl->bcd", jacobian, omega, jacobian)
        return (
            (b * so._second_g(g, omega)).sum(axis=1)
            + e * np.einsum("bcd,bcd->b", e_, outer)
            + cross * 2.0 * np.einsum("bc,bcm,bm->b", b_p, jacobian, omega_p)
            + pp * alpha_pp * v_pp
        )

    return second


def _drop_e(patch: pytest.MonkeyPatch) -> None:
    patch.setattr(so, "_second_alpha", _second_alpha(e=False))


def _drop_alpha_pp(patch: pytest.MonkeyPatch) -> None:
    patch.setattr(so, "_second_alpha", _second_alpha(pp=False))


def _drop_share_cross(patch: pytest.MonkeyPatch) -> None:
    patch.setattr(so, "_second_alpha", _second_alpha(cross=False))


def _drop_share_square(patch: pytest.MonkeyPatch) -> None:
    def square(beta_g: Any, omega: Any, omega_p: Any, alpha_p: Any, v_pp: Any) -> Any:
        return np.einsum("bm,bml,bl->b", beta_g, omega, beta_g) + 2.0 * alpha_p * np.einsum(
            "bm,bm->b", beta_g, omega_p
        )

    patch.setattr(so, "_square_alpha", square)


def _once_gog(patch: pytest.MonkeyPatch) -> None:
    def second_g(g: Any, omega: Any) -> Any:
        og = np.einsum("bcm,bm->bc", omega, g)
        gog = np.einsum("bc,bc->b", g, og)
        diag = np.einsum("bcc->bc", omega)
        dg = np.einsum("bc,bc->b", diag, g)
        return g * (diag - 2.0 * og + gog[:, None] - dg[:, None])

    patch.setattr(so, "_second_g", second_g)


def _flip_nu_share(patch: pytest.MonkeyPatch) -> None:
    original = so.PluginStack._nu_share
    patch.setattr(so.PluginStack, "_nu_share", lambda self, a: -original(self, a))


def _penalty_out_of_information(patch: pytest.MonkeyPatch) -> None:
    original = so.PluginStack._fold_information

    def information(self: Any, k: int) -> Any:
        matrix, _ = original(self, k)
        return matrix - np.asarray(self.folds[k].penalty, dtype=float), None

    patch.setattr(so.PluginStack, "_fold_information", information)


def _drop_last_block(patch: pytest.MonkeyPatch) -> None:
    original = so.PluginStack._training_blocks

    def blocks(self: Any, k: int) -> Iterator[tuple[int, int]]:
        every = list(original(self, k))
        return iter(every[:-1] if len(every) > 1 else every)

    patch.setattr(so.PluginStack, "_training_blocks", blocks)


def law_witness(name: str) -> Callable[[], float]:
    return lambda: w.w12_deviation(name)


def block_witness(group: str, block: int | None = None) -> Callable[[], float]:
    return lambda: max(point_deviation(group, name, block) for name in GROUPS[group])


#: Each mutation, the witness that fails under it, and the floor of that witness's deviation
#: (the smallest measured, rounded down).  The witnesses read relative deviations: a W12 law
#: against its exact limit, a W10b group against the dense engine (largest over the group).
MUTATIONS: dict[str, tuple[Callable[[pytest.MonkeyPatch], None], str, float]] = {
    "drop-rho": (_drop_rho, "W12a-in-sample", 0.3),  # measured 0.326
    "drop-V_kp": (_drop_cross_variance, "W12c-att-share", 1.3),  # measured 1.39
    "V_kk-of-the-wrong-fold": (_wrong_fold, "W10b-random", 0.2),  # measured 0.269
    "drop-theta-curvature": (_drop_theta_curvature, "W12a-in-sample", 0.3),  # measured 0.326
    "drop-own-fold-t": (_drop_own_direction, "W12a-in-sample", 1.9),  # measured 2.00
    "meat-on-rows-not-units": (_meat_on_rows, "W10b-clustered", 0.5),  # measured 0.568
    "no-strata-centring-theta": (_no_theta_centring, "W10b-off-law", 0.07),  # measured 0.0734
    "no-strata-centring-p-nu": (_no_share_centring, "W12c-atc-share", 0.017),  # measured 0.0177
    "drop-e-term": (_drop_e, "W12a-in-sample", 1.9),  # measured 2.00
    "drop-alpha_pp-V_pp": (_drop_alpha_pp, "W12c-att-share", 0.6),  # measured 0.651
    "drop-alpha_p^2-V_pp": (_drop_share_square, "W12c-att-share", 0.3),  # measured 0.326
    "drop-b_p-cross": (_drop_share_cross, "W12c-att-share", 0.6),  # measured 0.695
    "drop-penalty-in-bracket": (_drop_penalty_bracket, "W12f-ridge", 1.2),  # measured 1.27
    "2g'Omega-g-once": (_once_gog, "W12a-in-sample", 0.7),  # measured 0.773
    "sign-of-Q_nu_p": (_flip_nu_share, "W10b-clustered", 0.3),  # measured 0.382
    "penalty-out-of-J_k": (_penalty_out_of_information, "W10b-random", 0.2),  # measured 0.207
    "drop-the-last-short-block": (_drop_last_block, "W10b-random-block-7", 0.15),  # measured 0.155
}

WITNESSES: dict[str, Callable[[], float]] = {
    **{name: law_witness(name) for name in w.W12},
    "W10b-random": block_witness("random"),
    "W10b-clustered": block_witness("clustered"),
    "W10b-off-law": block_witness("off-law"),
    "W10b-null": block_witness("null"),
    "W10b-random-block-7": block_witness("random", 7),
}


@contextlib.contextmanager
def mutated(name: str) -> Iterator[None]:
    with pytest.MonkeyPatch.context() as patch:
        MUTATIONS[name][0](patch)
        yield


def _tolerance(witness: str) -> float:
    return w.LIMIT_RTOL if witness.startswith("W12") else W10B_RTOL


class TestTheBlockMutations:
    """Each mutation of a block fails its paired witness, by more than the witness's floor.

    "Main's ``M - Pi`` reinstated" has no control: on every vector the bias reads,
    ``(M - Pi) v = M v`` (module docstring of ``_second_order``), so no witness can see it.
    """

    @pytest.mark.parametrize("name", list(MUTATIONS))
    def test_the_mutation_fails_its_witness(self, name: str) -> None:
        _, witness, floor = MUTATIONS[name]
        assert WITNESSES[witness]() < _tolerance(witness)
        with mutated(name):
            deviation = WITNESSES[witness]()
        assert deviation > floor > _tolerance(witness)


# ------------------------------------------------------------------- engine-level invariance


def _cutoff_arguments(s: float, group: str) -> Arguments:
    """Three folds of a two-covariate design, covariate 2 scaled by ``s``, its slope by ``1/s``."""
    rng = np.random.default_rng(5)
    n, folds = 240, 3
    z = rng.normal(size=(n, 2))
    theta0 = np.array([[0.2, 0.5, -0.4]])
    x0 = np.column_stack([np.ones(n), z])
    g = 1 / (1 + np.exp(-(x0 @ theta0[0])))
    arms = (rng.random(n) < g).astype(int)
    weights = rng.uniform(0.5, 2.0, n)
    weights = weights / weights.mean()
    labels = np.arange(n) % folds
    x = x0.copy()
    x[:, 2] *= s
    theta = theta0.copy()
    theta[0, 2] /= s
    stack_folds = [
        StackFold(x, theta, np.zeros((3, 3)), labels != f, labels == f) for f in range(folds)
    ]
    conditioning = 1 if group == "att" else None
    return (stack_folds, arms, 2, weights, group, 1, 0, conditioning), {}


#: The largest drift of the block engine's point from ``s = 1`` to ``s = 1e7``.
INVARIANCE_RTOL = 1e-9

#: The floor of the dense engine's drift at ``s = 1e7``.  Measured 0.169 (mean) and 0.193 (att).
EIGEN_CUTOFF_FLOOR = 0.1


class TestTheScaleInvarianceOfTheEngine:
    """Engine level: a rescaled covariate is the same model, so the bias does not move.

    At ``s = 1e7`` the fold condition number is about 1e14, so production refuses these stacks
    as ``singular`` before an engine runs; the production-path witness is in
    ``test_plugin_stack_scale.py``.
    """

    @pytest.mark.parametrize("group", ["mean", "att"])
    def test_the_block_engine_holds_the_bias(self, group: str) -> None:
        def point(engine: Any, s: float) -> float:
            positional, keywords = _cutoff_arguments(s, group)
            return float(engine(*positional, **keywords).bias().point)

        reference = point(so.PluginStack, 1.0)
        assert abs(point(so.PluginStack, 1e7) / reference - 1.0) < INVARIANCE_RTOL
        dense = point(frozen.PluginStack, 1e7)
        assert abs(dense / point(frozen.PluginStack, 1.0) - 1.0) > EIGEN_CUTOFF_FLOOR


def test_the_engine_reads_numpy_blas_only() -> None:
    """Neither module imports scipy: ``scipy.linalg``'s BLAS links a second OpenBLAS, and
    calls that alternate between the two oversubscribe the threads."""
    import ast

    import cleverly.sensitivity._mechanism_stack as ms

    for module in (so, ms):
        assert module.__file__ is not None
        with open(module.__file__, encoding="utf-8") as handle:
            tree = ast.parse(handle.read())
        imported = [
            alias.name if isinstance(node, ast.Import) else str(node.module)
            for node in ast.walk(tree)
            if isinstance(node, ast.Import | ast.ImportFrom)
            for alias in node.names
        ]
        assert not [name for name in imported if name.startswith("scipy")], imported
