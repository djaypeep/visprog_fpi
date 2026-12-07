"""Unit tests for DSL parsing, static validation (required + unknown args), and safe EVAL."""

import pytest

from src.dsl import VarRef, parse_program, validate_program
from src.ops import build_registry
from src.ops.logic import expand_eval_expr, safe_eval_expr


def test_parse_and_validate() -> None:
    raw = """
    ```python
    Program:
    N0 = COUNT(region=BOX0)
    ANS = EVAL(expr="'yes' if {N0} > 0 else 'no'")
    FINAL = RESULT(var=ANS)
    ```
    """
    steps = parse_program(raw)
    assert len(steps) == 3
    assert steps[0].args == {"region": VarRef("BOX0")}

    reg = build_registry(include_vision=False)
    validate_program(steps, reg, initial_vars=("IMAGE", "BOX0"))

    with pytest.raises(ValueError, match="unknown module"):
        validate_program(parse_program("A = NOOP(x=1)\nF = RESULT(var=A)"), reg)
    with pytest.raises(ValueError, match="missing arguments"):
        validate_program(parse_program("A = COUNT()\nF = RESULT(var=A)"), reg)
    with pytest.raises(ValueError, match="unknown argument"):
        validate_program(parse_program("A = COUNT(region=BOX0, extra=1)\nF = RESULT(var=A)"), reg, ("IMAGE", "BOX0"))
    with pytest.raises(ValueError, match="MISSING"):
        validate_program(parse_program("A = COUNT(region=MISSING)\nF = RESULT(var=A)"), reg)
    with pytest.raises(ValueError, match="RESULT"):
        validate_program(parse_program("A = COUNT(region=BOX0)"), reg, ("IMAGE", "BOX0"))


def test_safe_eval_expand_and_security() -> None:
    val, expanded = safe_eval_expr("{A} + {B} == 5", {"A": 2, "B": "3"})
    assert val is True
    assert expanded == "2 + 3 == 5"
    assert expand_eval_expr("'{A}'", {"A": "yes"}) == "'True'"

    val_xor, _ = safe_eval_expr("{X} xor {Y}", {"X": "yes", "Y": "no"})
    assert val_xor is True

    with pytest.raises(ValueError):
        safe_eval_expr("__import__('os').system('echo x')", {})


def test_validate_coordinate_space_and_quoted_eval_placeholders() -> None:
    reg = build_registry(include_vision=True)

    # Region detected on cropped IMG0 must NOT be applied back to IMAGE
    bad_coord = """
    BOX0 = LOC(image=IMAGE, object='people')
    IMG0 = CROP(image=IMAGE, region=BOX0)
    FACES0 = FACEDET(image=IMG0)
    IMG1 = FILTER(image=IMAGE, filter='blur', region=FACES0)
    FINAL = RESULT(var=IMG1)
    """
    with pytest.raises(ValueError, match="coordinate space mismatch"):
        validate_program(parse_program(bad_coord), reg)

    # Region detected on IMG0 applied to IMG0 is valid
    good_crop_local = """
    BOX0 = LOC(image=IMAGE, object='sign')
    IMG0 = CROP(image=IMAGE, region=BOX0)
    BOX1 = LOC_TEXT(image=IMG0, text='EXIT')
    TXT0 = OCR(image=IMG0, region=BOX1)
    FINAL = RESULT(var=TXT0)
    """
    validate_program(parse_program(good_crop_local), reg)

    # Quoted placeholder in EVAL must be rejected
    bad_quoted = """
    TXT0 = OCR(image=IMAGE)
    ANS0 = EVAL(expr="'left' if '{TXT0}' != '' else 'right'")
    FINAL = RESULT(var=ANS0)
    """
    with pytest.raises(ValueError, match="do not quote placeholders"):
        validate_program(parse_program(bad_quoted), reg)

    # COUNT must NOT receive the output of SELECT (SELECT returns at most 1 region)
    bad_count_select = """
    BOX0 = LOC(image=IMAGE, object='car')
    BOX1 = SELECT(region=BOX0, image=IMAGE, query='red car', index=1)
    N0 = COUNT(region=BOX1)
    FINAL = RESULT(var=N0)
    """
    with pytest.raises(ValueError, match="COUNT.*SELECT"):
        validate_program(parse_program(bad_count_select), reg)

    # Counting directly from LOC is valid
    good_count = """
    BOX0 = LOC(image=IMAGE, object='red car')
    N0 = COUNT(region=BOX0)
    FINAL = RESULT(var=N0)
    """
    validate_program(parse_program(good_count), reg)

    # FILTER(filter='recolor', color=..., source_color=...) validates cleanly and rejects CROP->IMAGE mismatch
    good_recolor = """
    SEG0 = SEG(image=IMAGE, object='bicycle')
    IMG0 = FILTER(image=IMAGE, filter='recolor', region=SEG0, color='blue', source_color='red')
    FINAL = RESULT(var=IMG0)
    """
    validate_program(parse_program(good_recolor), reg)


def test_safe_eval_string_operations_and_security() -> None:
    val_cnt, _ = safe_eval_expr("{TXT0}.upper().count('R')", {"TXT0": "Strawberry Bubblegums"})
    assert val_cnt == 3

    val_in, _ = safe_eval_expr("'yes' if 'organic' in {TXT0}.lower() else 'no'", {"TXT0": "100% ORGANIC TEA"})
    assert val_in == "yes"

    val_words, _ = safe_eval_expr("len({TXT0}.split())", {"TXT0": "Grand Army Plaza"})
    assert val_words == 3

    # Raw string preserved for string methods even when value coerces to bool/int
    val_raw_no, _ = safe_eval_expr("{TXT0}.lower().count('n')", {"TXT0": "No"})
    assert val_raw_no == 1
    val_raw_int, _ = safe_eval_expr("{TXT0}.count('5')", {"TXT0": "255"})
    assert val_raw_int == 2

    # Disallowed functions, attributes, and dunders remain blocked
    for bad_expr in (
        "open('secret.txt')",
        "{TXT0}.__class__",
        "eval('1+1')",
        "{TXT0}.format(1)",
        "len({TXT0}, extra=1)",
    ):
        with pytest.raises(ValueError):
            safe_eval_expr(bad_expr, {"TXT0": "abc"})


def test_validate_rejects_embedded_quoted_placeholders_and_allows_unquoted() -> None:
    reg = build_registry(include_vision=True)

    bad_embedded_single = """
    TXT0 = OCR(image=IMAGE)
    ANS0 = EVAL(expr="'prefix {TXT0}' != ''")
    FINAL = RESULT(var=ANS0)
    """
    with pytest.raises(ValueError, match="do not quote placeholders"):
        validate_program(parse_program(bad_embedded_single), reg)

    bad_embedded_double = """
    TXT0 = OCR(image=IMAGE)
    ANS0 = EVAL(expr='"prefix {TXT0}" != ""')
    FINAL = RESULT(var=ANS0)
    """
    with pytest.raises(ValueError, match="do not quote placeholders"):
        validate_program(parse_program(bad_embedded_double), reg)

    good_unquoted = """
    TXT0 = OCR(image=IMAGE)
    ANS0 = EVAL(expr="'yes' if 'organic' in {TXT0}.lower() else 'no'")
    FINAL = RESULT(var=ANS0)
    """
    validate_program(parse_program(good_unquoted), reg)
