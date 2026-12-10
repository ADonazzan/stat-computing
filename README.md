# Automatic Differentiation

I think the most interesting part of this assignment is that by implementing one evaluator on an expression tree, we can get every different flavour of differentiation. Symbolic differentiation, forward mode, whole gradients and reverse mode depend on what tangent is used.

- `algebra.py` defines `Semiring`, `Module` and `Elementary`, the `Dual` and `Nagata` number types with their arithmetic, and the modules used as tangents (`dict_module`, `linear_map_module`, `reverse_module`, ...).
- `expr.py` defines the expression tree classes (`Var`, `Plus`, `Times`, …), the `fold` and `evaluate` functions that walk a tree, and the parser.
- `ad.py` holds the differentiation functions for Tasks 1–4.

Main choices for this assignment:

- The algebraic structures (`Semiring`, `Module`, `Elementary`, `ExprAlgebra`) are plain records of functions, passed as arguments. I did not overload `+` and `*`.
- I use the same set of tree classes for both languages. `Expr1` uses a subset of the classes, while the extended language adds `Constant` and `Unary`.
- Each node class has a `fold` method, so Python picks the case by the object's class. 
- `dict_module` builds a new dict on every add and scale, so we don't have mutation.
- `reverse_module` threads one dict through the whole reverse pass and updates it in place, so scaling and addition are cheap. Mutation is safe because `reverse_adm` creates that dict itself on each call.

## Parser

I decided to write a small parser starting from the module on Canvas. This can be found at the bottom of `expr.py`.

It first reads the text into nested lists, then `_build`, turns the lists into a tree with one `match` case per form:

```
(+ a b)   (* a b)   (- a)   (- a b)   (/ a b)
(exp a)   (log a)   (sin a)   (cos a)
```

An atom is a variable name or a number. The literals `0` and `1` become `Zero` and `One`; other numbers become `Constant`.

Malformed input raises the library's `ParseError`. I did not extend it to take more arguments or whitespace inside parentheses for the sake of time.
