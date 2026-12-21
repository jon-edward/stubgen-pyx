"""`libc`/`libcpp` types spelled through a cimport alias or a module name."""

from __future__ import annotations

import ast

import pytest

from stubgen_pyx import StubgenPyx
from stubgen_pyx.postprocessing.normalize_names import normalize_names


@pytest.mark.parametrize("pxd", [None, "cdef int unrelated\n"], ids=["pyx", "pyx+pxd"])
@pytest.mark.parametrize(
    ("cimport", "spelling", "expected"),
    [
        ("from libcpp cimport bool", "bool", "bool"),
        ("from libcpp cimport bool as cbool", "cbool", "bool"),
        ("cimport libcpp", "libcpp.bool", "bool"),
        ("cimport libcpp as cpp", "cpp.bool", "bool"),
        ("from libc.stdint cimport int64_t as i64", "i64", "int"),
        ("cimport libc.stdint", "libc.stdint.int64_t", "int"),
        ("cimport libc.stdint as si", "si.int64_t", "int"),
        ("from libc cimport stdint", "stdint.int64_t", "int"),
        ("from libc cimport stdint as si", "si.int64_t", "int"),
        ("cimport libcpp.string", "libcpp.string.string", "bytes"),
    ],
)
def test_spelling_resolves_to_the_python_type(
    tmp_path, cimport, spelling, expected, pxd
):
    pyx = tmp_path / "mod.pyx"
    pyx.write_text(
        f"{cimport}\n"
        f"def arg({spelling} x): ...\n"
        f"def annotated(x) -> {spelling}: ...\n"
        f"cpdef {spelling} returned(): ...\n",
        encoding="utf-8",
    )
    if pxd is not None:
        pyx.with_suffix(".pxd").write_text(pxd, encoding="utf-8")
    StubgenPyx().convert_single_file(pyx)
    result = pyx.with_suffix(".pyi").read_text(encoding="utf-8")
    assert f"def arg(x: {expected}): ..." in result
    assert f"def annotated(x) -> {expected}: ..." in result
    assert f"def returned() -> {expected}: ..." in result


def test_alias_from_the_companion_pxd(tmp_path):
    pyx = tmp_path / "mod.pyx"
    pyx.write_text("def f(cbool x): ...\n", encoding="utf-8")
    pyx.with_suffix(".pxd").write_text(
        "from libcpp cimport bool as cbool\n", encoding="utf-8"
    )
    StubgenPyx().convert_single_file(pyx)
    result = pyx.with_suffix(".pyi").read_text(encoding="utf-8")
    assert "def f(x: bool): ..." in result


def test_unrelated_attributes_are_unchanged():
    code = "x: other.bool\ny = f().cbool\nz = libcpp.unknown"
    tree = normalize_names(
        ast.parse(code), extra_translations={"libcpp.bool": "bool", "cbool": "bool"}
    )
    assert ast.unparse(tree) == code
