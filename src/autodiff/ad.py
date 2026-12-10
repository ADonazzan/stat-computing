from __future__ import annotations

from typing import Callable, TypeVar

from .algebra import (
    Dual,
    Elementary,
    Module,
    Nagata,
    Semiring,
    dict_module,
    dual_semiring,
    function_module,
    linear_map_module,
    nagata_semiring,
    nplus,
    ntimes,
    nunary_with,
    reverse_module,
)
from .expr import Expr, ExprAlgebra, One, Plus, Times, Var, Zero, expr_semiring, fold_expr

A = TypeVar("A")
D = TypeVar("D")
E = TypeVar("E")
V = TypeVar("V")


def scalar_algebra(
    d: Elementary[D], embed: Callable[[A], D], value_of: Callable[[V], D]
) -> ExprAlgebra[A, V, D]:

    return ExprAlgebra(
        constant=embed,
        value_of=value_of,
        zero=d.zero,
        one=d.one,
        plus=d.plus,
        times=d.times,
        unary=lambda fn, x: d.elementary_fn(fn, x)[0],
    )


def scalar_eval(d: Elementary[D], embed, value_of, expr: Expr) -> D:
    return fold_expr(scalar_algebra(d, embed, value_of), expr)


def nagata_algebra(
    d: Elementary[D], m: Module[V, D, E], embed: Callable[[A], D], value_of: Callable[[V], D]
) -> ExprAlgebra[A, V, Nagata[D, E]]:
    """Evaluation into Nagata numbers: value and derivative together."""
    return ExprAlgebra(
        constant=lambda c: Nagata(embed(c), m.zero),
        value_of=lambda v: Nagata(value_of(v), m.delta(v)),
        zero=Nagata(d.zero, m.zero),
        one=Nagata(d.one, m.zero),
        plus=lambda x, y: nplus(d, m, x, y),
        times=lambda x, y: ntimes(d, m, x, y),
        unary=lambda fn, x: nunary_with(d, m, fn, x),
    )


def abstract_ad(
    d: Elementary[D], m: Module[V, D, E], embed, value_of, expr: Expr
) -> Nagata[D, E]:
    """Generic AD: the module chosen for the tangent decides the mode."""
    return fold_expr(nagata_algebra(d, m, embed, value_of), expr)


def reverse_adm(d: Elementary[D], embed, value_of, expr: Expr) -> tuple[D, dict]:
    """Reverse mode: the value and the gradient as a dict.

    Variables the expression does not depend on are absent from the dict.
    """
    result = abstract_ad(d, reverse_module(d), embed, value_of, expr)
    return result.primal, result.tangent(d.one, {})



def delta(x, y) -> Expr:
    """Kronecker delta as an expression."""
    return One() if x == y else Zero()


def deriv(x, expr: Expr) -> tuple[Expr, Expr]:
    """Hand-written symbolic derivative: (expression, d expression / dx)."""
    match expr:
        case Var(y):
            return Var(y), delta(x, y)
        case Zero():
            return Zero(), Zero()
        case One():
            return One(), Zero()
        case Plus(e1, e2):
            f1, de1 = deriv(x, e1)
            f2, de2 = deriv(x, e2)
            return Plus(f1, f2), Plus(de1, de2)
        case Times(e1, e2):
            f1, de1 = deriv(x, e1)
            f2, de2 = deriv(x, e2)
            return Times(f1, f2), Plus(Times(f2, de1), Times(f1, de2))
        case _:
            raise TypeError(f"{expr!r} is not part of the simple language Expr1")


# --- Task 1 -----------------------------------------------------------------


def symbolic_d1(x, expr: Expr) -> Dual[Expr]:
    """Symbolic derivative with respect to x, as a Dual of two trees."""

    def gen(y):
        return Dual(Var(y), delta(x, y))

    return expr.evaluate(gen, dual_semiring(expr_semiring))


def forward_ad1(value_of: Callable[[V], D], x: V, expr: Expr, semiring: Semiring[D]) -> Dual[D]:
    """Value and derivative with respect to x, in any semiring."""

    def gen(y):
        return Dual(value_of(y), semiring.one if y == x else semiring.zero)

    return expr.evaluate(gen, dual_semiring(semiring))


# --- Task 2 -----------------------------------------------------------------


def abstract_ad1(
    module: Module[V, D, E], value_of: Callable[[V], D], expr: Expr, semiring: Semiring[D]
) -> Nagata[D, E]:
    """Generic AD: the module chosen for the tangent decides the mode."""

    def gen(y):
        return Nagata(value_of(y), module.delta(y))

    return expr.evaluate(gen, nagata_semiring(semiring, module))


def forward_ad1n(value_of, expr: Expr, semiring: Semiring[D]) -> Nagata:
    """Forward mode; the tangent is the gradient as a function of the variable."""
    return abstract_ad1(function_module(semiring), value_of, expr, semiring)


def forward_ad1s(value_of, expr: Expr, semiring: Semiring[D]) -> Nagata:
    """Forward mode; the tangent is the gradient as a sparse dict."""
    return abstract_ad1(dict_module(semiring), value_of, expr, semiring)


# --- Task 3 -----------------------------------------------------------------


def reverse_ad1s(value_of, expr: Expr, semiring: Semiring[D]) -> Nagata:
    """Reverse mode; the tangent is a function  sensitivity -> gradient dict.

    Evaluating the tree is the forward pass and only builds that function.
    Calling it with `semiring.one` runs the reverse pass.
    """
    module = linear_map_module(semiring, dict_module(semiring))
    return abstract_ad1(module, value_of, expr, semiring)
