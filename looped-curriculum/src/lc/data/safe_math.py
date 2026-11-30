"""Safe parsing/evaluation of + - * / expressions with ast (never eval)."""
import ast
from fractions import Fraction

_ALLOWED_BINOPS = {ast.Add: "+", ast.Sub: "-", ast.Mult: "*", ast.Div: "/"}
MAX_LEN = 120


def parse(expr: str):
    """Return (value: Fraction, numbers: list[int]) or None if invalid."""
    if not isinstance(expr, str):
        return None
    s = expr.strip().replace("×", "*").replace("÷", "/").replace("−", "-")
    if not s or len(s) > MAX_LEN:
        return None
    try:
        tree = ast.parse(s, mode="eval")
    except (SyntaxError, ValueError):
        return None
    nums: list[int] = []

    def walk(node):
        if isinstance(node, ast.Expression):
            return walk(node.body)
        if isinstance(node, ast.BinOp) and type(node.op) in _ALLOWED_BINOPS:
            a, b = walk(node.left), walk(node.right)
            if a is None or b is None:
                return None
            op = type(node.op)
            if op is ast.Add:
                return a + b
            if op is ast.Sub:
                return a - b
            if op is ast.Mult:
                return a * b
            if b == 0:
                return None
            return a / b
        if isinstance(node, ast.Constant) and type(node.value) is int and node.value >= 0:
            nums.append(node.value)
            return Fraction(node.value)
        return None

    val = walk(tree)
    if val is None:
        return None
    return val, nums
