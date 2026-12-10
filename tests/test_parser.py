import pytest

from autodiff import Constant, One, Plus, Times, Unary, UnaryFn, Var, Zero, parse


def test_example1():
    assert parse("(* z (+ x (* x y)))") == Times(
        Var("z"), Plus(Var("x"), Times(Var("x"), Var("y")))
    )


def test_atoms():
    assert parse("x") == Var("x")
    assert parse("0") == Zero()
    assert parse("1") == One()
    assert parse("2.5") == Constant(2.5)


def test_more_than_two_arguments_nest_to_the_left():
    assert parse("(+ a b c)") == Plus(Plus(Var("a"), Var("b")), Var("c"))


def test_subtraction_division_and_functions():
    assert parse("(- a b)") == Plus(Var("a"), Unary(UnaryFn.NEGATE, Var("b")))
    assert parse("(/ a b)") == Times(Var("a"), Unary(UnaryFn.RECIP, Var("b")))
    assert parse("(sin a)") == Unary(UnaryFn.SIN, Var("a"))


@pytest.mark.parametrize("bad", ["", "(+ x", "(+ x y))", "(+ x)", "()", "(sin x y)", ")"])
def test_malformed_input(bad):
    with pytest.raises(SyntaxError):
        parse(bad)
