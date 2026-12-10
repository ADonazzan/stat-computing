import pytest

from autodiff import Constant, One, ParseError, Plus, Times, Unary, UnaryFn, Var, Zero, parse


def test_example1():
    assert parse("(* z (+ x (* x y)))") == Times(
        Var("z"), Plus(Var("x"), Times(Var("x"), Var("y")))
    )


def test_atoms():
    assert parse("x") == Var("x")
    assert parse("0") == Zero()
    assert parse("1") == One()
    assert parse("2.5") == Constant(2.5)
    assert parse("-3") == Constant(-3.0)


def test_subtraction_division_and_functions():
    assert parse("(- a)") == Unary(UnaryFn.NEGATE, Var("a"))
    assert parse("(- a b)") == Plus(Var("a"), Unary(UnaryFn.NEGATE, Var("b")))
    assert parse("(/ a b)") == Times(Var("a"), Unary(UnaryFn.RECIP, Var("b")))
    assert parse("(sin (* 2 x))") == Unary(UnaryFn.SIN, Times(Constant(2.0), Var("x")))


@pytest.mark.parametrize(
    "bad",
    ["", "(+ x", "(+ x y))", "(+ x)", "(+ x y z)", "()", "(sin x y)", ")", "(x y)", "x y", "2x", "(foo x)", "+"],
)
def test_malformed_input(bad):
    with pytest.raises(ParseError):
        parse(bad)
