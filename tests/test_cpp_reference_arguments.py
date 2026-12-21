"""Arguments declared as C++ references (`T&`, `const T&`, `T&&`)."""

from __future__ import annotations

from textwrap import dedent
from types import SimpleNamespace

import pytest

from stubgen_pyx import StubgenPyx
from stubgen_pyx.conversion.signature import _to_argument


def _convert(source: str) -> str:
    return StubgenPyx().convert_str(dedent(source))


@pytest.mark.parametrize(
    ("declaration", "expected"),
    [
        ("const string& x", "x: bytes"),
        ("string& x", "x: bytes"),
        ("int& x", "x: int"),
        ("const int& x", "x: int"),
        ("int&& x", "x: int"),
        # The same fallback as a by-value `vector[int]`.
        ("vector[int]& x", "x: Incomplete"),
    ],
)
@pytest.mark.parametrize("keyword", ["def", "cpdef int"])
def test_reference_argument_keeps_its_name_and_type(keyword, declaration, expected):
    result = _convert(f"""
        from libcpp.string cimport string
        from libcpp.vector cimport vector

        {keyword} f({declaration}):
            pass

        cdef class K:
            {keyword} g(self, {declaration}):
                pass
    """)
    assert f"def f({expected})" in result
    assert f"def g(self, {expected})" in result


def test_reference_argument_of_extern_cpdef_function():
    """A bodiless `cpdef` renders from its resolved `CFuncType`, not from the AST."""
    result = _convert("""
        from libcpp.string cimport string

        cdef extern from "x.h":
            cpdef int f(const string& s, int& q, int&& r)
    """)
    assert "def f(s: bytes, q: int, r: int) -> int: ..." in result


def test_unnamed_argument_error_gives_the_source_position():
    arg = SimpleNamespace(
        declarator=SimpleNamespace(),
        base_type=None,
        annotation=None,
        default=None,
        pos=(SimpleNamespace(filename="helpers.pxi"), 12, 6),
    )
    with pytest.raises(ValueError, match=r"^helpers\.pxi:12:6: "):
        _to_argument(arg)
