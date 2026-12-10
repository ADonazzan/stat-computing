"""Task 4: the extended language, generic AD and reverse mode."""

import math

import pytest

from autodiff import (
    abstract_ad,
    dict_module,
    number_semiring,
    parse,
    reverse_adm,
    scalar_eval,
)

POINT = {"x": 0.7, "y": 1.9, "z": -1.3}
value_of = POINT.__getitem__

EXTENDED = [
    "(* z (+ x (* x y)))",
    "(sin (* x y))",
    "(exp (- x y))",
    "(/ x y)",
    "(* x (log y))",
    "(+ (* 3 (* x x)) (* 2.5 z))",
    "(cos (+ (exp x) (/ 1 y)))",
    "(- (sin x))",
    "(* (sin x) (* (cos y) (exp z)))",
]


def numeric_gradient(expr, h=1e-6):
    def f(point):
        return scalar_eval(number_semiring, float, point.__getitem__, expr)

    return {
        v: (f({**POINT, v: POINT[v] + h}) - f({**POINT, v: POINT[v] - h})) / (2 * h)
        for v in POINT
    }


def test_scalar_eval():
    expr = parse("(+ (sin x) (/ y 2))")
    assert scalar_eval(number_semiring, float, value_of, expr) == pytest.approx(math.sin(0.7) + 0.95)


@pytest.mark.parametrize("source", EXTENDED)
def test_reverse_adm_matches_finite_differences(source):
    expr = parse(source)
    value, gradient = reverse_adm(number_semiring, float, value_of, expr)
    assert value == pytest.approx(scalar_eval(number_semiring, float, value_of, expr))
    numeric = numeric_gradient(expr)
    for v in POINT:
        assert gradient.get(v, 0.0) == pytest.approx(numeric[v], abs=1e-6)


@pytest.mark.parametrize("source", EXTENDED)
def test_forward_and_reverse_agree(source):
    expr = parse(source)
    forward = abstract_ad(number_semiring, dict_module(number_semiring), float, value_of, expr)
    value, gradient = reverse_adm(number_semiring, float, value_of, expr)
    assert forward.primal == pytest.approx(value)
    assert forward.tangent == pytest.approx(gradient)


def test_known_derivatives():
    # d/dx sin(x)/x = (x cos x - sin x) / x^2
    x = POINT["x"]
    _, gradient = reverse_adm(number_semiring, float, value_of, parse("(/ (sin x) x)"))
    assert gradient["x"] == pytest.approx((x * math.cos(x) - math.sin(x)) / x**2)


def test_constants_and_unused_variables_have_no_gradient():
    assert reverse_adm(number_semiring, float, value_of, parse("(* 3 4)")) == (12.0, {})
    assert reverse_adm(number_semiring, float, value_of, parse("(* 3 x)")) == (pytest.approx(2.1), {"x": 3.0})
