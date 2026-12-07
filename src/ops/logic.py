"""Logical evaluation, counting, and result operators."""

import ast
import html
import operator
import re
from typing import Any
from ..dsl import PLACEHOLDER_RE
from ..vis import format_val
from .base import BaseModule

_XOR_RE = re.compile(r"\bxor\b", flags=re.IGNORECASE)
_ALLOWED_AST = (
    ast.Expression, ast.BoolOp, ast.BinOp, ast.UnaryOp, ast.Compare, ast.IfExp,
    ast.Constant, ast.Name, ast.Load, ast.And, ast.Or, ast.Not, ast.Add, ast.Sub,
    ast.Mult, ast.Div, ast.FloorDiv, ast.Mod, ast.Pow, ast.Eq, ast.NotEq, ast.Lt, ast.LtE,
    ast.Gt, ast.GtE, ast.In, ast.NotIn, ast.UAdd, ast.USub, ast.Call, ast.Attribute,
)
_SAFE_CALLS: dict[str, Any] = {
    "int": int,
    "float": float,
    "abs": abs,
    "round": round,
    "min": min,
    "max": max,
}
_ALLOWED_FUNCS = frozenset({"len", *_SAFE_CALLS.keys()})
_ALLOWED_STR_METHODS = frozenset({
    "lower", "upper", "strip", "count", "split", "startswith", "endswith", "replace",
})
_BIN_OPS = {
    ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul,
    ast.Div: operator.truediv, ast.FloorDiv: operator.floordiv, ast.Mod: operator.mod,
    ast.Pow: operator.pow,
}
_CMP_OPS = {
    ast.Eq: operator.eq, ast.NotEq: operator.ne, ast.Lt: operator.lt,
    ast.LtE: operator.le, ast.Gt: operator.gt, ast.GtE: operator.ge,
    ast.In: lambda a, b: a in b, ast.NotIn: lambda a, b: a not in b,
}


def _coerce_val(val: Any) -> Any:
    """Coerce string outputs from VLM/OCR into Python bool, int, or float scalars when possible."""
    if not isinstance(val, str):
        return val
    low = val.strip().lower()
    # Intentional multilingual input normalization (accepts English and Portuguese boolean tokens).
    if low in ("yes", "true", "sim"):
        return True
    if low in ("no", "false", "não", "nao"):
        return False
    if low.isdigit() or (low.startswith("-") and low[1:].isdigit()):
        return int(low)
    try:
        return float(low)
    except ValueError:
        return val


def expand_eval_expr(expr: str, state: dict[str, Any]) -> str:
    """Substitute `{VAR}` placeholders with coerced representations from `state`."""
    scope = {k: _coerce_val(v) for k, v in state.items()}

    def _preview(m: re.Match[str]) -> str:
        name = m.group(1)
        if name not in scope:
            raise ValueError(f"Variable `{name}` is not defined.")
        return repr(scope[name])

    return PLACEHOLDER_RE.sub(_preview, expr)


def safe_eval_expr(expr: str, state: dict[str, Any]) -> tuple[Any, str]:
    """Safely evaluate `EVAL` expressions via a restricted AST walker.

    Maintains two scopes: `scope` (coerced bool/numeric values for arithmetic and logic)
    and `raw_state` (uncoerced strings preserved for `str` methods, `in`, and `len()` so
    literal OCR tokens like `'No'` or `'255'` are not prematurely converted).
    """
    raw_state = dict(state)
    scope = {k: _coerce_val(v) for k, v in state.items()}
    expanded = expand_eval_expr(expr, state)
    cleaned = _XOR_RE.sub("!=", PLACEHOLDER_RE.sub(r"\1", expr))
    tree = ast.parse(cleaned, mode="eval")

    for node in ast.walk(tree):
        if not isinstance(node, _ALLOWED_AST):
            raise ValueError(f"Disallowed AST node in EVAL: {type(node).__name__}")
        if isinstance(node, ast.Call):
            if node.keywords:
                raise ValueError("Keyword arguments are not allowed in EVAL calls.")
            if isinstance(node.func, ast.Name):
                if node.func.id not in _ALLOWED_FUNCS:
                    raise ValueError(f"Disallowed function in EVAL: `{node.func.id}`.")
            elif isinstance(node.func, ast.Attribute):
                if node.func.attr not in _ALLOWED_STR_METHODS:
                    raise ValueError(f"Disallowed method in EVAL: `{node.func.attr}`.")
            else:
                raise ValueError("Unsupported call target in EVAL.")
        elif isinstance(node, ast.Attribute) and node.attr not in _ALLOWED_STR_METHODS:
            raise ValueError(f"Disallowed attribute in EVAL: `{node.attr}`.")

    def _ev_str(node: ast.AST) -> str:
        if isinstance(node, ast.Name) and node.id in raw_state:
            rv = raw_state[node.id]
            return rv if isinstance(rv, str) else str(rv)
        val = _ev(node)
        return val if isinstance(val, str) else str(val)

    def _ev(node: ast.AST) -> Any:
        if isinstance(node, ast.Expression):
            return _ev(node.body)
        if isinstance(node, ast.Constant):
            return node.value
        if isinstance(node, ast.Name):
            if node.id not in scope:
                raise ValueError(f"Variable `{node.id}` is not defined.")
            return scope[node.id]
        if isinstance(node, ast.UnaryOp):
            v = _ev(node.operand)
            return (not bool(v)) if isinstance(node.op, ast.Not) else (-v if isinstance(node.op, ast.USub) else +v)
        if isinstance(node, ast.BinOp):
            return _BIN_OPS[type(node.op)](_ev(node.left), _ev(node.right))
        if isinstance(node, ast.BoolOp):
            vals = (bool(_ev(v)) for v in node.values)
            return all(vals) if isinstance(node.op, ast.And) else any(vals)
        if isinstance(node, ast.Compare):
            left = _ev(node.left)
            for op, comp in zip(node.ops, node.comparators):
                if isinstance(op, (ast.In, ast.NotIn)) and isinstance(left, str) and isinstance(comp, ast.Name):
                    rv = raw_state.get(comp.id)
                    right = rv if isinstance(rv, str) else _ev(comp)
                else:
                    right = _ev(comp)
                ok = (
                    (bool(left) != bool(right))
                    if (isinstance(op, ast.NotEq) and isinstance(left, bool) and isinstance(right, bool))
                    else _CMP_OPS[type(op)](left, right)
                )
                if not ok:
                    return False
                left = right
            return True
        if isinstance(node, ast.IfExp):
            return _ev(node.body if _ev(node.test) else node.orelse)
        if isinstance(node, ast.Call):
            if isinstance(node.func, ast.Name):
                fname = node.func.id
                if fname == "len":
                    if len(node.args) != 1:
                        raise ValueError("`len` expects exactly 1 argument in EVAL.")
                    arg_node = node.args[0]
                    if isinstance(arg_node, ast.Name) and isinstance(raw_state.get(arg_node.id), str):
                        return len(raw_state[arg_node.id])
                    return len(_ev(arg_node))
                if fname in _SAFE_CALLS:
                    return _SAFE_CALLS[fname](*[_ev(a) for a in node.args])
            if isinstance(node.func, ast.Attribute) and node.func.attr in _ALLOWED_STR_METHODS:
                receiver = _ev_str(node.func.value)
                call_args = [_ev(a) for a in node.args]
                return getattr(receiver, node.func.attr)(*call_args)
            raise ValueError("Unsupported call in EVAL.")
        raise ValueError(f"Unsupported AST node: {type(node).__name__}")

    return _ev(tree), expanded


class EvalModule(BaseModule):
    name = "EVAL"
    signature = "EVAL(expr: str) -> Any"
    description = (
        "Evaluate a safe arithmetic, boolean, or string expression using unquoted `{VAR}` placeholders "
        "(e.g. `'yes' if {N0} > 0 else 'no'`, `{TXT0}.lower().count('e')`, "
        "`'yes' if 'word' in {TXT0}.lower() else 'no'`, `len({TXT0}.split())`)."
    )
    required_args = ("expr",)

    def execute(self, args: dict[str, Any], state: dict[str, Any], target: str) -> Any:
        val, _ = safe_eval_expr(str(args["expr"]), state)
        return val

    def html(self, args: dict[str, Any], output: Any, state: dict[str, Any], target: str) -> str:
        expr = str(args["expr"])
        try:
            exp = expand_eval_expr(expr, state)
        except Exception:
            exp = expr
        return (
            f"<b style='color:#1d4ed8;'>{target}</b> = <b style='color:#b91c1c;'>EVAL</b>("
            f"expr=\"{html.escape(expr)}\") <span style='color:#64748b;'>[{html.escape(exp)}]</span> &rarr; {format_val(output)}"
        )


class ResultModule(BaseModule):
    name = "RESULT"
    signature = "RESULT(var: Any) -> Any"
    description = "Declare the final output variable of the program."
    required_args = ("var",)

    def execute(self, args: dict[str, Any], state: dict[str, Any], target: str) -> Any:
        return args["var"]


class CountModule(BaseModule):
    name = "COUNT"
    signature = "COUNT(region: list) -> int"
    description = "Count how many detected regions are in `region`."
    required_args = ("region",)

    def execute(self, args: dict[str, Any], state: dict[str, Any], target: str) -> int:
        return len(args["region"])
