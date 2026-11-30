"""A safe arithmetic evaluator (no ``eval``): numbers, + - * / // % **, parentheses."""

from __future__ import annotations

import ast
import math
import operator
from collections.abc import Callable

MAX_EXPRESSION_CHARS = 200
MAX_EXPONENT = 100
MAX_EXACT = 2**53  # floats are exact integers up to here; beyond, refuse rather than be wrong

_BINARY: dict[type[ast.operator], Callable[[float, float], float]] = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
}
_UNARY: dict[type[ast.unaryop], Callable[[float], float]] = {
    ast.UAdd: operator.pos,
    ast.USub: operator.neg,
}


class CalculatorError(ValueError):
    pass


def _eval(node: ast.expr) -> float:
    if isinstance(node, ast.Constant) and isinstance(node.value, int | float):
        if isinstance(node.value, bool):
            raise CalculatorError("booleans are not numbers")
        if abs(node.value) > MAX_EXACT:
            raise CalculatorError(f"number {node.value} is too large for exact arithmetic")
        return float(node.value)
    if isinstance(node, ast.UnaryOp) and type(node.op) in _UNARY:
        return _UNARY[type(node.op)](_eval(node.operand))
    if isinstance(node, ast.BinOp) and type(node.op) in _BINARY:
        left, right = _eval(node.left), _eval(node.right)
        if isinstance(node.op, ast.Pow) and abs(right) > MAX_EXPONENT:
            raise CalculatorError(f"exponent {right:g} is too large")
        try:
            result = _BINARY[type(node.op)](left, right)
        except ZeroDivisionError as err:
            raise CalculatorError("division by zero") from err
        except OverflowError as err:
            raise CalculatorError("result is too large") from err
        if isinstance(result, complex):  # e.g. (-8) ** 0.5
            raise CalculatorError("result is not a real number")
        return result
    raise CalculatorError(f"unsupported syntax: {type(node).__name__}")


def evaluate(expression: str) -> float:
    """The value of an arithmetic expression, rounded to 10 decimals."""
    text = expression.strip()
    if not text:
        raise CalculatorError("empty expression")
    if len(text) > MAX_EXPRESSION_CHARS:
        raise CalculatorError(f"expression longer than {MAX_EXPRESSION_CHARS} characters")
    try:
        tree = ast.parse(text, mode="eval")
    except (SyntaxError, ValueError) as err:  # ValueError: e.g. NUL bytes
        raise CalculatorError(f"not an arithmetic expression: {text!r}") from err
    value = _eval(tree.body)
    if not math.isfinite(value):
        raise CalculatorError("result is not a finite number")
    if abs(value) > MAX_EXACT:
        raise CalculatorError("result is too large for exact arithmetic")
    return round(value, 10)
