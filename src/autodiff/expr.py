from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Generic, TypeVar

from . import combinators as P
from .algebra import Semiring, UnaryFn
from .combinators import ParseError

A = TypeVar("A")  # constants
V = TypeVar("V")  # variables
R = TypeVar("R")  # results


@dataclass(frozen=True)
class ExprAlgebra(Generic[A, V, R]):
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

_atom = P.regex(r"[A-Za-z_]\w*|-?\d+(?:\.\d+)?|[-+*/]")
_sexp = P.fix(
    lambda sexp: P.alt(_atom, P.interleave(sexp, P.space, start=P.char("("), end=P.char(")")))
)


def parse(source: str) -> Expr:
    match P.parse(source.strip(), P.followedBy(_sexp, P.eof)):
        case P.Success(sexp, _):
            return _build(sexp)
        case failure:
            raise ParseError(f"{failure.message} (at position {failure.pos})")


def _build(sexp) -> Expr:
    match sexp:
        case ["+", a, b]:
            return Plus(_build(a), _build(b))
        case ["*", a, b]:
            return Times(_build(a), _build(b))
        case ["-", a]:
            return Unary(UnaryFn.NEGATE, _build(a))
        case ["-", a, b]:
            return Plus(_build(a), Unary(UnaryFn.NEGATE, _build(b)))
        case ["/", a, b]:
            return Times(_build(a), Unary(UnaryFn.RECIP, _build(b)))
        case [("exp" | "log" | "sin" | "cos") as fn, a]:
            return Unary(UnaryFn[fn.upper()], _build(a))
        case "0":
            return Zero()
        case "1":
            return One()
        case str() if sexp.isidentifier():
            return Var(sexp)
        case str() if sexp[-1].isdigit():
            return Constant(float(sexp))
        case _:
            raise ParseError(f"cannot understand {sexp!r}")
