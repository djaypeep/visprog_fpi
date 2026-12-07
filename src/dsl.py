"""AST-based DSL parser and static validator for visual programs."""

import ast
from dataclasses import dataclass
import io
import re
import tokenize
from typing import Any

_FENCE_RE = re.compile(r"```(?:python|py|text)?\s*(.*?)```", re.DOTALL | re.IGNORECASE)
PLACEHOLDER_RE = re.compile(r"\{([A-Za-z_][A-Za-z0-9_]*)\}")
_PLACEHOLDER_RE = PLACEHOLDER_RE
_QUOTED_PLACEHOLDER_RE = re.compile(r"""(['"])\s*\{([A-Za-z_][A-Za-z0-9_]*)\}\s*\1""")


def _has_quoted_placeholder(expr: str) -> bool:
    """Return True if any string literal token in `expr` contains a `{VAR}` placeholder."""
    try:
        for tok in tokenize.generate_tokens(io.StringIO(expr).readline):
            if tok.type == tokenize.STRING and PLACEHOLDER_RE.search(tok.string):
                return True
    except tokenize.TokenError:
        return bool(_QUOTED_PLACEHOLDER_RE.search(expr))
    return False


@dataclass(frozen=True)
class VarRef:
    name: str


@dataclass(frozen=True)
class StepCall:
    target: str
    op_name: str
    args: dict[str, Any]
    line_no: int
    raw_line: str


def clean_program(text: str) -> str:
    """Strip markdown code fences, comments, and blank lines from LLM output."""
    txt = text.strip()
    m = _FENCE_RE.search(txt)
    if m:
        txt = m.group(1).strip()
    lines = []
    for line in txt.splitlines():
        s = line.strip()
        # Intentional multilingual input normalization (accepts English and Portuguese header tokens).
        if not s or s.startswith("#") or s.lower() in ("program:", "programa:"):
            continue
        lines.append(s)
    return "\n".join(lines)


def _ast_to_val(node: ast.AST, line_no: int) -> Any:
    """Recursively convert a safe AST argument node into a Python literal or `VarRef`."""
    if isinstance(node, ast.Constant):
        return node.value
    if isinstance(node, ast.Name):
        return VarRef(node.id)
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.USub, ast.UAdd)):
        v = _ast_to_val(node.operand, line_no)
        if isinstance(v, (int, float)) and not isinstance(v, bool):
            return -v if isinstance(node.op, ast.USub) else +v
    if isinstance(node, (ast.List, ast.Tuple)):
        return [_ast_to_val(e, line_no) for e in node.elts]
    raise ValueError(f"Line {line_no}: unsupported argument literal ({type(node).__name__}).")


def parse_program(program_text: str) -> list[StepCall]:
    """Parse Python-like `VAR = OP(k=v, ...)` lines using `ast.parse`."""
    cleaned = clean_program(program_text)
    if not cleaned:
        raise ValueError("Empty program.")
    steps: list[StepCall] = []
    for idx, line in enumerate(cleaned.splitlines(), start=1):
        try:
            tree = ast.parse(line, mode="exec")
        except SyntaxError as exc:
            raise ValueError(f"Line {idx}: syntax error ({exc.msg}).") from exc
        if len(tree.body) != 1 or not isinstance(tree.body[0], ast.Assign):
            raise ValueError(f"Line {idx}: expected `VAR = MODULE(...)`, got `{line}`.")
        stmt = tree.body[0]
        if len(stmt.targets) != 1 or not isinstance(stmt.targets[0], ast.Name):
            raise ValueError(f"Line {idx}: invalid assignment target.")
        if not isinstance(stmt.value, ast.Call) or not isinstance(stmt.value.func, ast.Name):
            raise ValueError(f"Line {idx}: right-hand side must be `MODULE(...)`.")
        if stmt.value.args:
            raise ValueError(f"Line {idx}: use keyword arguments only (`k=v`).")

        args = {kw.arg: _ast_to_val(kw.value, idx) for kw in stmt.value.keywords if kw.arg}
        steps.append(StepCall(stmt.targets[0].id, stmt.value.func.id, args, idx, line))
    return steps


def validate_program(
    steps: list[StepCall],
    registry: dict[str, Any],
    initial_vars: tuple[str, ...] = ("IMAGE",),
) -> None:
    """Validate module names, required/allowed keyword args, variable scope, and coordinate spaces."""
    if not steps:
        raise ValueError("Empty program.")
    defined = set(initial_vars)
    distinct_dual = "LEFT" in defined and "RIGHT" in defined
    coord_space: dict[str, str] = {
        v: (v if distinct_dual and v in ("LEFT", "RIGHT") else "__input__")
        for v in initial_vars
    }
    select_vars: set[str] = set()
    for s in steps:
        if s.op_name not in registry:
            raise ValueError(f"Line {s.line_no}: unknown module `{s.op_name}`.")
        mod = registry[s.op_name]
        missing = set(mod.required_args) - set(s.args)
        if missing:
            raise ValueError(f"Line {s.line_no}: missing arguments in `{s.op_name}`: {sorted(missing)}.")
        allowed = set(mod.required_args) | set(mod.optional_args)
        unknown = set(s.args) - allowed
        if unknown:
            raise ValueError(f"Line {s.line_no}: unknown argument(s) in `{s.op_name}`: {sorted(unknown)}.")
        for val in s.args.values():
            if isinstance(val, VarRef) and val.name not in defined:
                raise ValueError(f"Line {s.line_no}: variable `{val.name}` is not defined.")
        # Static check 1: reject quoted `{VAR}` placeholders in EVAL and verify all placeholder vars exist.
        if s.op_name == "EVAL" and isinstance(s.args.get("expr"), str):
            expr = s.args["expr"]
            if _has_quoted_placeholder(expr):
                raise ValueError(
                    f"Line {s.line_no}: do not quote placeholders like `{{VAR}}` in EVAL; "
                    "values are substituted directly."
                )
            for m in PLACEHOLDER_RE.finditer(expr):
                if m.group(1) not in defined:
                    raise ValueError(f"Line {s.line_no}: `{{{m.group(1)}}}` is not defined in EVAL.")

        # Static check 2: prevent cardinality collapse (`SELECT` always returns <= 1 region).
        if s.op_name == "COUNT":
            reg_ref = s.args.get("region")
            if isinstance(reg_ref, VarRef) and reg_ref.name in select_vars:
                raise ValueError(
                    f"Line {s.line_no}: `COUNT` must not receive the output of `SELECT` (`{reg_ref.name}`), "
                    "because `SELECT` returns at most 1 region. "
                    "Pass the `LOC`/`SEG`/`LOC_TEXT` variable directly to `COUNT`."
                )

        # Static check 3: verify image and region variables belong to the same coordinate space.
        if getattr(mod, "checks_image_region_space", False):
            img_ref = s.args.get("image")
            reg_ref = s.args.get("region")
            if isinstance(img_ref, VarRef) and isinstance(reg_ref, VarRef):
                img_space = coord_space.get(img_ref.name)
                reg_space = coord_space.get(reg_ref.name)
                if img_space is not None and reg_space is not None and img_space != reg_space:
                    raise ValueError(
                        f"Line {s.line_no}: coordinate space mismatch in `{s.op_name}`: "
                        f"region `{reg_ref.name}` belongs to `{reg_space}`, not `{img_ref.name}`. "
                        f"Run detection/segmentation directly on `{img_ref.name}`."
                    )

        if s.op_name == "SELECT":
            select_vars.add(s.target)
        else:
            select_vars.discard(s.target)

        # Propagate coordinate space: crops start a new space; regional/preserving ops inherit their source space.
        mode = getattr(mod, "coord_space_mode", "none")
        if mode == "crop":
            coord_space[s.target] = s.target
        elif mode in ("preserve_image", "produce_region"):
            img_ref = s.args.get("image")
            if isinstance(img_ref, VarRef) and img_ref.name in coord_space:
                coord_space[s.target] = coord_space[img_ref.name]
        elif mode == "preserve_region":
            reg_ref = s.args.get("region")
            if isinstance(reg_ref, VarRef) and reg_ref.name in coord_space:
                coord_space[s.target] = coord_space[reg_ref.name]

        defined.add(s.target)
    if steps[-1].op_name != "RESULT":
        raise ValueError(f"Final line must be `RESULT(...)`, got `{steps[-1].op_name}`.")
