"""Tasks 1-3: the simple language, in symbolic, forward and reverse mode."""

import pytest

from autodiff import (
    Dual,
    One,
    Plus,
    Semiring,
    Times,
    Var,
    Zero,
    abstract_ad1,
    deriv,
    forward_ad1,
    forward_ad1n,
    forward_ad1s,
    number_semiring,
    parse,
    reverse_ad1s,
    semiring_module,
    symbolic_d1,
)

EXAMPLE1 = Times(Var("z"), Plus(Var("x"), Times(Var("x"), Var("y"))))

POINT = {"x": 2.0, "y": 10.0, "z": -1.0}

SIMPLE = [
    "(* z (+ x (* x y)))",
    "(+ (* x y) (* y z))",
    "(* x x)",
    "(* (* x x) x)",
    "(+ x 1)",
    "(* x 0)",
    "y",
    "1",
]


@pytest.fixture
def value_of():
    return POINT.__getitem__


@pytest.fixture(params=SIMPLE)
def simple_expr(request):
    return parse(request.param)


def test_evaluate_example(value_of):
    assert EXAMPLE1.evaluate(value_of, number_semiring) == -22.0


def test_evaluate_in_another_semiring():
    booleans = Semiring(False, True, lambda a, b: a or b, lambda a, b: a and b)
    truth = {"x": True, "y": False, "z": True}.__getitem__
    assert EXAMPLE1.evaluate(truth, booleans) is True  # z and (x or (x and y))


@pytest.mark.parametrize("wrt, expected", [("x", -11.0), ("y", -2.0), ("z", 22.0)])
def test_forward_ad1_example(value_of, wrt, expected):
    # d/dx = z(1 + y), d/dy = zx, d/dz = x + xy
    assert forward_ad1(value_of, wrt, EXAMPLE1, number_semiring) == Dual(-22.0, expected)


def test_forward_ad1_square(value_of):
    assert forward_ad1(value_of, "x", parse("(* x x)"), number_semiring) == Dual(4.0, 4.0)


def test_symbolic_d1_small_cases():
    assert symbolic_d1("x", Var("x")) == Dual(Var("x"), One())
    assert symbolic_d1("x", Var("y")) == Dual(Var("y"), Zero())
    assert symbolic_d1("x", Plus(Var("x"), Var("y"))).tangent == Plus(One(), Zero())


@pytest.mark.parametrize("wrt", ["x", "y", "z"])
def test_symbolic_d1_agrees_with_deriv(simple_expr, wrt):
    result = symbolic_d1(wrt, simple_expr)
    assert (result.primal, result.tangent) == deriv(wrt, simple_expr)
    assert result.primal == simple_expr


@pytest.mark.parametrize("wrt", ["x", "y", "z"])
def test_forward_is_evaluated_symbolic(simple_expr, value_of, wrt):
    """Question 4"""
    symbolic = symbolic_d1(wrt, simple_expr)
    evaluated = Dual(
        symbolic.primal.evaluate(value_of, number_semiring),
        symbolic.tangent.evaluate(value_of, number_semiring),
    )
    assert forward_ad1(value_of, wrt, simple_expr, number_semiring) == evaluated


def test_evaluate_rejects_the_extended_language(value_of):
    with pytest.raises(TypeError):
        parse("(sin x)").evaluate(value_of, number_semiring)


# --- Tasks 2 and 3 ----------------------------------------

VARIABLES = ["x", "y", "z"]


def expected(value_of, expr):
    """Value and gradient, one variable at a time, using Task 1's forward_ad1."""
    duals = {v: forward_ad1(value_of, v, expr, number_semiring) for v in VARIABLES}
    return duals["x"].primal, {v: d.tangent for v, d in duals.items()}


def dense(gradient: dict) -> dict:
    return {v: gradient.get(v, 0.0) for v in VARIABLES}


def test_dual_numbers_are_a_special_case(simple_expr, value_of):
    value, gradient = expected(value_of, simple_expr)
    for v in VARIABLES:
        module = semiring_module(number_semiring, v)
        result = abstract_ad1(module, value_of, simple_expr, number_semiring)
        assert (result.primal, result.tangent) == (value, gradient[v])


def test_forward_ad1n(simple_expr, value_of):
    value, gradient = expected(value_of, simple_expr)
    result = forward_ad1n(value_of, simple_expr, number_semiring)
    assert result.primal == value
    assert {v: result.tangent(v) for v in VARIABLES} == gradient


def test_forward_ad1s(simple_expr, value_of):
    value, gradient = expected(value_of, simple_expr)
    result = forward_ad1s(value_of, simple_expr, number_semiring)
    assert result.primal == value
    assert dense(result.tangent) == gradient


def test_reverse_ad1s(simple_expr, value_of):
    value, gradient = expected(value_of, simple_expr)
    result = reverse_ad1s(value_of, simple_expr, number_semiring)
    assert result.primal == value
    assert dense(result.tangent(1.0)) == gradient


def test_page_9_example(value_of):
    # r = xy + yz, so the gradient is (y, x + z, y)
    expr = parse("(+ (* x y) (* y z))")
    assert forward_ad1s(value_of, expr, number_semiring).tangent == {"x": 10.0, "y": 1.0, "z": 10.0}
    assert reverse_ad1s(value_of, expr, number_semiring).tangent(1.0) == {"x": 10.0, "y": 1.0, "z": 10.0}


def test_sparse_gradient_omits_unused_variables(value_of):
    assert forward_ad1s(value_of, parse("(* x x)"), number_semiring).tangent == {"x": 4.0}


def test_reverse_tangent_is_linear_in_the_seed(value_of):
    pullback = reverse_ad1s(value_of, parse("(* x y)"), number_semiring).tangent
    assert pullback(3.0) == {"x": 30.0, "y": 6.0}
