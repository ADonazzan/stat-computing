from __future__ import annotations

import re
from dataclasses import dataclass
from functools import reduce
from typing import Any, Callable, Generic, TypeVar

from .algebra import Semiring, UnaryFn

A = TypeVar("A")  # constants
V = TypeVar("V")  # variables
R = TypeVar("R")  # results


@dataclass(frozen=True)
class ExprAlgebra(Generic[A, V, R]):
    """What to do at each kind of node when evaluating a tree into R."""

    constant: Callable[[A], R]
    value_of: Callable[[V], R]
    zero: R
    one: R
    plus: Callable[[R, R], R]
    times: Callable[[R, R], R]
    unary: Callable[[UnaryFn, R], R]


class Expr:
    def fold(self, alg: ExprAlgebra) -> Any:
        raise NotImplementedError

    def evaluate(self, value_of: Callable[[Any], Any], semiring: Semiring) -> Any:
        """Evaluate a simple (Expr1) expression into a semiring."""
        return self.fold(semiring_algebra(value_of, semiring))


@dataclass(frozen=True)
class Var(Expr):
    name: Any

    def fold(self, alg):
        return alg.value_of(self.name)


@dataclass(frozen=True)
class Constant(Expr):
    value: Any

    def fold(self, alg):
        return alg.constant(self.value)


@dataclass(frozen=True)
class Zero(Expr):
    def fold(self, alg):
        return alg.zero


@dataclass(frozen=True)
class One(Expr):
    def fold(self, alg):
        return alg.one


@dataclass(frozen=True)
class Plus(Expr):
    left: Expr
    right: Expr

    def fold(self, alg):
        return alg.plus(self.left.fold(alg), self.right.fold(alg))


@dataclass(frozen=True)
class Times(Expr):
    left: Expr
    right: Expr

    def fold(self, alg):
        return alg.times(self.left.fold(alg), self.right.fold(alg))


@dataclass(frozen=True)
class Unary(Expr):
    fn: UnaryFn
    arg: Expr

    def fold(self, alg):
        return alg.unary(self.fn, self.arg.fold(alg))


def fold_expr(alg: ExprAlgebra[A, V, R], expr: Expr) -> R:
    return expr.fold(alg)


def _not_in_expr1(kind: str):
    def fail(*_args):
        raise TypeError(f"{kind} nodes are not part of the simple language Expr1")

    return fail


def semiring_algebra(value_of: Callable[[V], R], semiring: Semiring[R]) -> ExprAlgebra:
    return ExprAlgebra(
        constant=_not_in_expr1("Constant"),
        value_of=value_of,
        zero=semiring.zero,
        one=semiring.one,
        plus=semiring.plus,
        times=semiring.times,
        unary=_not_in_expr1("Unary"),
    )

expr_semiring: Semiring[Expr] = Semiring(zero=Zero(), one=One(), plus=Plus, times=Times)


# ---------------------------------------------------------------------------
# Parser
# ---------------------------------------------------------------------------

_TOKEN = re.compile(r"\s*([()]|[^\s()]+)")

_UNARY = {
    "exp": UnaryFn.EXP,
    "log": UnaryFn.LOG,
    "sin": UnaryFn.SIN,
    "cos": UnaryFn.COS,
}


def parse(source: str) -> Expr:
    tokens = _TOKEN.findall(source)
    if not tokens:
        raise SyntaxError("empty expression")
    expr, rest = _parse(tokens)
    if rest:
        raise SyntaxError(f"unexpected {rest[0]!r} after the expression")
    return expr


def _parse(tokens: list[str]) -> tuple[Expr, list[str]]:
    if not tokens:
        raise SyntaxError("unexpected end of input")
    head, rest = tokens[0], tokens[1:]
    if head == ")":
        raise SyntaxError("unexpected ')'")
    if head != "(":
        return _atom(head), rest

    if not rest or rest[0] in "()":
        raise SyntaxError("expected an operator after '('")
    op, rest = rest[0], rest[1:]
    args = []
    while rest and rest[0] != ")":
        arg, rest = _parse(rest)
        args.append(arg)
    if not rest:
        raise SyntaxError("missing ')'")
    return _apply(op, args), rest[1:]


def _atom(token: str) -> Expr:
    if token == "0":
        return Zero()
    if token == "1":
        return One()
    try:
        return Constant(float(token))
    except ValueError:
        return Var(token)


def _apply(op: str, args: list[Expr]) -> Expr:
    n = len(args)
    if op == "+" and n >= 2:
        return reduce(Plus, args)
    if op == "*" and n >= 2:
        return reduce(Times, args)
    if op == "-" and n == 1:
        return Unary(UnaryFn.NEGATE, args[0])
    if op == "-" and n == 2:
        return Plus(args[0], Unary(UnaryFn.NEGATE, args[1]))
    if op == "/" and n == 2:
        return Times(args[0], Unary(UnaryFn.RECIP, args[1]))
    if op in _UNARY and n == 1:
        return Unary(_UNARY[op], args[0])
    raise SyntaxError(f"cannot apply {op!r} to {n} argument(s)")
