"""Enum members whose value names something the stub does not define."""

from __future__ import annotations

import ast

import pytest

from stubgen_pyx import StubgenPyx
from stubgen_pyx.postprocessing.trim_not_defined import trim_not_defined


def _trim(code: str) -> str:
    return ast.unparse(trim_not_defined(ast.parse(code)))


def test_member_with_pxd_constant_value_stays_unannotated(tmp_path):
    (tmp_path / "enums_demo.pxd").write_text(
        "ctypedef enum CythonEnum:\n    CY_ONE = 1\n    CY_TWO = 2\n",
        encoding="utf-8",
    )
    pyx = tmp_path / "enums_demo.pyx"
    pyx.write_text(
        "from enum import IntEnum\n"
        "DEFAULT = CY_ONE\n"
        "class PythonEnum(IntEnum):\n"
        "    ONE = CY_ONE\n"
        "    TWO = CY_TWO\n"
        "    THREE = 3\n",
        encoding="utf-8",
    )
    StubgenPyx().convert_single_file(pyx)
    result = pyx.with_suffix(".pyi").read_text(encoding="utf-8")
    assert (
        "class PythonEnum(IntEnum):\n    ONE = ...\n    TWO = ...\n    THREE = 3\n"
    ) in result
    assert "DEFAULT: Incomplete = ..." in result


@pytest.mark.parametrize(
    ("import_line", "bases"),
    [
        ("from enum import Enum", "Enum"),
        ("from enum import IntEnum as _IntEnum", "_IntEnum"),
        ("from enum import *", "IntFlag"),
        ("import enum", "enum.Flag"),
        ("import enum as en", "en.StrEnum"),
        ("from enum import Enum", "str, Enum"),
        ("from enum import EnumMeta", "metaclass=EnumMeta"),
    ],
)
def test_every_enum_spelling_is_recognized(import_line, bases):
    result = _trim(f"{import_line}\nclass E({bases}):\n    A = UNDEFINED\n")
    assert result == f"{import_line}\n\nclass E({bases}):\n    A = ..."


def test_enum_derived_from_a_local_enum():
    result = _trim(
        "from enum import Enum\n"
        "class Base(Enum):\n    def f(self): ...\n"
        "class Derived(Base):\n    A = UNDEFINED\n"
    )
    assert result.endswith("class Derived(Base):\n    A = ...")


def test_enum_nested_in_a_plain_class():
    """Only the enum's own members lose the annotation."""
    result = _trim(
        "from enum import Enum\n"
        "class Outer:\n"
        "    class Inner(Enum):\n        A = UNDEFINED\n"
        "    b = UNDEFINED\n"
        "class Other(Inner):\n    C = UNDEFINED\n"
    )
    assert "        A = ..." in result
    assert "    b: _typeshed.Incomplete = ..." in result
    assert "    C: _typeshed.Incomplete = ..." in result


@pytest.mark.parametrize(
    "code",
    [
        "class E:\n    A = UNDEFINED\n",
        "from other import Enum\nclass E(Enum):\n    A = UNDEFINED\n",
    ],
)
def test_other_classes_keep_the_annotation(code):
    assert _trim(code).endswith("    A: _typeshed.Incomplete = ...")
