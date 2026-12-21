"""`pxd_to_stubs=False` hides what only the companion `.pxd` declares."""

from __future__ import annotations

import sys
from textwrap import dedent
from unittest.mock import patch

import pytest

from stubgen_pyx import StubgenPyx, cli
from stubgen_pyx.config import StubgenPyxConfig


def _write(directory, files: dict[str, str]) -> None:
    for name, content in files.items():
        (directory / name).write_text(dedent(content), encoding="utf-8")


def _convert(directory, *stems: str, **options) -> list[str]:
    config = StubgenPyxConfig(
        exclude_attribution=True, **{"pxd_to_stubs": False, **options}
    )
    results = StubgenPyx(config).convert_multiple_files(
        [directory / stem for stem in stems]
    )
    assert [r.diagnostics for r in results] == [[] for _ in stems]
    return [r.pyi_file.read_text(encoding="utf-8") for r in results]


def test_cli_flag_hides_a_pxd_struct(tmp_path):
    _write(
        tmp_path,
        {
            "file.pyx": "class Number:\n    ONE = 1\n",
            "file.pxd": "cdef struct structOne:\n    int field1\n",
        },
    )
    argv = ["stubgen-pyx", str(tmp_path), "--no-pxd-to-stubs", "--exclude-attribution"]
    with patch.object(sys, "argv", argv), pytest.raises(SystemExit) as exit_info:
        cli.main()
    assert exit_info.value.code == 0
    result = (tmp_path / "file.pyi").read_text(encoding="utf-8")
    assert result == "class Number:\n    ONE = 1\n"


ALL_KINDS = {
    "mod.pxd": """
        include "defs.pxi"
        cdef struct S:
            int a
        cdef enum E:
            EA
        cpdef enum PE:
            PEA
        cdef extern from "x.h":
            cpdef int ext(int x)
        cdef class K:
            cdef public int pub
            cdef readonly int ro
            cpdef int meth(self, int x)
        cpdef int fwd(int a)
        """,
    "defs.pxi": "cdef struct FromPxi:\n    int a\n",
    "mod.pyx": """
        cdef class K:
            cpdef int meth(self, int x):
                return x
            @property
            def prop(self) -> int:
                return 1
        cpdef int fwd(int a):
            return a
        """,
}


def test_every_kind_of_pxd_only_declaration_is_hidden(tmp_path):
    _write(tmp_path, ALL_KINDS)
    (result,) = _convert(tmp_path, "mod.pyx")
    assert result == dedent("""\
        class K:
            def meth(self, x: int) -> int: ...
            @property
            def prop(self) -> int: ...

        def fwd(a: int) -> int: ...
        """)


def test_pxd_declarations_are_emitted_by_default(tmp_path):
    _write(tmp_path, ALL_KINDS)
    (result,) = _convert(tmp_path, "mod.pyx", pxd_to_stubs=True)
    for expected in (
        "class S(TypedDict):",
        "class FromPxi(TypedDict):",
        "class PE(IntEnum):",
        "E: TypeAlias = int",
        "    pub: int",
        "    ro: Final[int]",
        "def ext(x: int) -> int: ...",
    ):
        assert expected in result


def test_struct_defined_in_the_pyx_is_kept_after_a_pxd_forward_declaration(tmp_path):
    _write(
        tmp_path,
        {"mod.pxd": "cdef struct S\n", "mod.pyx": "cdef struct S:\n    int a\n"},
    )
    (result,) = _convert(tmp_path, "mod.pyx")
    assert "class S(TypedDict):\n    a: int" in result


@pytest.mark.parametrize("order", [("a.pyx", "b.pyx"), ("b.pyx", "a.pyx")])
def test_conversion_order_does_not_matter(tmp_path, order):
    """A `cimport` from `b` loads `a.pxd` into the scope that `a` uses later."""
    _write(
        tmp_path,
        {
            "a.pxd": "cdef struct S:\n    int x\n",
            "a.pyx": "def f(): ...\n",
            "b.pyx": "from a cimport S\ndef g(): ...\n",
        },
    )
    _convert(tmp_path, *order)
    assert (tmp_path / "a.pyi").read_text(encoding="utf-8") == "def f(): ...\n"


def test_standalone_pxd_is_still_converted(tmp_path):
    _write(tmp_path, {"only.pxd": "cdef struct S:\n    int x\n"})
    (result,) = _convert(tmp_path, "only.pxd")
    assert "class S(TypedDict):\n    x: int" in result


def test_pxd_still_resolves_ctypedef_aliases(tmp_path):
    _write(
        tmp_path,
        {
            "mod.pxd": "ctypedef int myint\n",
            "mod.pyx": "def f(myint x): ...\n",
        },
    )
    (result,) = _convert(tmp_path, "mod.pyx", resolve_ctypedef_aliases=True)
    assert result == "def f(x: int): ...\n"


def test_hidden_dataclass_field_keeps_its_init_type(tmp_path):
    _write(
        tmp_path,
        {
            "mod.pxd": "cdef class D:\n    cdef public double z\n",
            "mod.pyx": """
                cimport cython
                @cython.dataclasses.dataclass
                cdef class D:
                    pass
                """,
        },
    )
    (result,) = _convert(tmp_path, "mod.pyx")
    assert "    z: float\n" not in result
    assert "def __init__(self, z: float): ..." in result
