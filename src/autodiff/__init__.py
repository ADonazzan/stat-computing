from .ad import (
    abstract_ad, abstract_ad1, deriv, forward_ad1, forward_ad1n, forward_ad1s,
    nagata_algebra, reverse_ad1s, reverse_adm, scalar_algebra, scalar_eval, symbolic_d1,
)
from .algebra import (
    Dual, Elementary, Module, Nagata, Semiring, UnaryFn, dict_module, dual_semiring,
    function_module, linear_map_module, nagata_semiring, number_semiring,
    reverse_module, semiring_module,
)
from .expr import (
    Constant, Expr, ExprAlgebra, One, ParseError, Plus, Times, Unary, Var, Zero,
    expr_semiring, fold_expr, parse,
)

__all__ = [
    "Constant", "Dual", "Elementary", "Expr", "ExprAlgebra", "Module", "Nagata",
    "One", "ParseError", "Plus", "Semiring", "Times", "Unary", "UnaryFn", "Var", "Zero",
    "abstract_ad", "abstract_ad1", "deriv", "dict_module", "dual_semiring",
    "expr_semiring", "fold_expr", "forward_ad1", "forward_ad1n", "forward_ad1s",
    "function_module", "linear_map_module", "main", "nagata_algebra",
    "nagata_semiring", "number_semiring", "parse", "reverse_ad1s", "reverse_adm",
    "reverse_module", "scalar_algebra", "scalar_eval", "semiring_module",
    "symbolic_d1",
]


def main() -> None:
    expr = parse("(* z (+ x (* x y)))")
    point = {"x": 2.0, "y": 10.0, "z": -1.0}
    value_of = point.__getitem__

    print("expression:", expr)
    print("value:     ", expr.evaluate(value_of, number_semiring))
    print("forward x: ", forward_ad1(value_of, "x", expr, number_semiring))
    print("symbolic x:", symbolic_d1("x", expr).tangent)
    print("gradient:  ", forward_ad1s(value_of, expr, number_semiring).tangent)
    print("reverse:   ", reverse_adm(number_semiring, float, value_of, expr))

if __name__ == "__main__":
    main()
