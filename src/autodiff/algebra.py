from __future__ import annotations

import math
from dataclasses import dataclass
from enum import Enum, auto
from typing import Callable, Generic, Mapping, TypeVar

A = TypeVar("A")
D = TypeVar("D")
E = TypeVar("E")
V = TypeVar("V")


@dataclass(frozen=True)
class Semiring(Generic[D]):
    zero: D
    one: D
    plus: Callable[[D, D], D]
    times: Callable[[D, D], D]


class UnaryFn(Enum):
    EXP = auto()
    LOG = auto()
    SIN = auto()
    COS = auto()
    NEGATE = auto()
    RECIP = auto()


@dataclass(frozen=True)
class Elementary(Semiring[D]):
    functions: Mapping[UnaryFn, Callable[[D], tuple[D, D]]]

    def elementary_fn(self, fn: UnaryFn, x: D) -> tuple[D, D]:
        return self.functions[fn](x)


@dataclass(frozen=True)
class Module(Generic[V, D, E]):
    zero: E
    add: Callable[[E, E], E]
    scale: Callable[[D, E], E]
    delta: Callable[[V], E]


def _exp(x: float) -> tuple[float, float]:
    y = math.exp(x)
    return y, y


def _recip(x: float) -> tuple[float, float]:
    y = 1.0 / x
    return y, -y * y


number_semiring: Elementary[float] = Elementary(
    zero=0.0,
    one=1.0,
    plus=lambda x, y: x + y,
    times=lambda x, y: x * y,
    functions={
        UnaryFn.EXP: _exp,
        UnaryFn.LOG: lambda x: (math.log(x), 1.0 / x),
        UnaryFn.SIN: lambda x: (math.sin(x), math.cos(x)),
        UnaryFn.COS: lambda x: (math.cos(x), -math.sin(x)),
        UnaryFn.NEGATE: lambda x: (-x, -1.0),
        UnaryFn.RECIP: _recip,
    },
)


@dataclass(frozen=True)
class Dual(Generic[A]):
    primal: A
    tangent: A


def dual_semiring(base: Semiring[A]) -> Semiring[Dual[A]]:
    return Semiring(
        zero=Dual(base.zero, base.zero),
        one=Dual(base.one, base.zero),
        plus=lambda l, r: Dual(
            base.plus(l.primal, r.primal),
            base.plus(l.tangent, r.tangent),
        ),
        times=lambda l, r: Dual(
            base.times(l.primal, r.primal),
            base.plus(
                base.times(r.primal, l.tangent),
                base.times(l.primal, r.tangent),
            ),
        ),
    )

@dataclass(frozen=True)
class Nagata(Generic[D, E]):
    primal: D
    tangent: E


def nplus(d: Semiring[D], m: Module, x: Nagata[D, E], y: Nagata[D, E]) -> Nagata[D, E]:
    return Nagata(d.plus(x.primal, y.primal), m.add(x.tangent, y.tangent))


def ntimes(d: Semiring[D], m: Module, x: Nagata[D, E], y: Nagata[D, E]) -> Nagata[D, E]:
    return Nagata(
        d.times(x.primal, y.primal),
        m.add(m.scale(x.primal, y.tangent), m.scale(y.primal, x.tangent)),
    )


def nunary_with(d: Elementary[D], m: Module, fn: UnaryFn, x: Nagata[D, E]) -> Nagata[D, E]:
    y, derivative_at_x = d.elementary_fn(fn, x.primal)
    return Nagata(y, m.scale(derivative_at_x, x.tangent))


def nagata_semiring(d: Semiring[D], m: Module) -> Semiring[Nagata[D, E]]:
    return Semiring(
        zero=Nagata(d.zero, m.zero),
        one=Nagata(d.one, m.zero),
        plus=lambda x, y: nplus(d, m, x, y),
        times=lambda x, y: ntimes(d, m, x, y),
    )

Backprop = Callable[[D, dict], dict]  # sensitivity -> accumulator -> accumulator


def semiring_module(d: Semiring[D], wrt: V) -> Module[V, D, D]:
    return Module(
        zero=d.zero,
        add=d.plus,
        scale=d.times,
        delta=lambda v: d.one if v == wrt else d.zero,
    )


def function_module(d: Semiring[D]) -> Module[V, D, Callable[[V], D]]:
    return Module(
        zero=lambda _v: d.zero,
        add=lambda f, g: lambda v: d.plus(f(v), g(v)),
        scale=lambda c, f: lambda v: d.times(c, f(v)),
        delta=lambda x: lambda y: d.one if x == y else d.zero,
    )


def dict_module(d: Semiring[D]) -> Module[V, D, dict]:
    def add(f: dict, g: dict) -> dict:
        out = dict(f)
        for v, x in g.items():
            out[v] = d.plus(out[v], x) if v in out else x
        return out

    return Module(
        zero={},
        add=add,
        scale=lambda c, f: {v: d.times(c, x) for v, x in f.items()},
        delta=lambda v: {v: d.one},
    )


def linear_map_module(d: Semiring[D], inner: Module[V, D, E]) -> Module[V, D, Callable[[D], E]]:
    return Module(
        zero=lambda _s: inner.zero,
        add=lambda f, g: lambda s: inner.add(f(s), g(s)),
        scale=lambda c, f: lambda s: f(d.times(c, s)),
        delta=lambda v: lambda s: inner.scale(s, inner.delta(v)),
    )


def reverse_module(d: Semiring[D]) -> Module[V, D, Backprop]:
    def delta(var: V) -> Backprop:
        def push(seed: D, gradient: dict) -> dict:
            gradient[var] = d.plus(gradient[var], seed) if var in gradient else seed
            return gradient

        return push

    return Module(
        zero=lambda _seed, gradient: gradient,
        add=lambda left, right: lambda seed, gradient: left(seed, right(seed, gradient)),
        scale=lambda coef, pullback: lambda seed, gradient: pullback(d.times(coef, seed), gradient),
        delta=delta,
    )
