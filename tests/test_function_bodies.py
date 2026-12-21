"""Function bodies are stripped before analysis and never affect a stub."""

from __future__ import annotations

import os

from stubgen_pyx.config import StubgenPyxConfig
from stubgen_pyx.parsing.parser import parse_str
from stubgen_pyx.stubgen import StubgenPyx


def _messages(source: str) -> list[str]:
    return [getattr(d, "message_only", str(d)) for d in parse_str(source).diagnostics]


def test_local_declaration_of_unresolved_type_records_no_diagnostic():
    source = """
from missing_pkg_xyz cimport Thing

def f(x):
    cdef Thing y
    return x

cdef class K:
    def m(self):
        cdef Thing z
"""
    assert _messages(source) == [
        "'missing_pkg_xyz.pxd' not found",
        f"'missing_pkg_xyz{os.sep}Thing.pxd' not found",
    ]


def test_signature_use_of_unresolved_type_still_records_diagnostic():
    source = """
from missing_pkg_xyz cimport Thing

cpdef f(Thing x):
    return x
"""
    assert _messages(source) == [
        "'missing_pkg_xyz.pxd' not found",
        f"'missing_pkg_xyz{os.sep}Thing.pxd' not found",
        "'Thing' is not a type identifier",
    ]


def test_method_local_annotation_does_not_override_class_attribute_type():
    source = """
cdef class D:
    cdef public double v
    def g(self):
        v: str = "a"
        return v
"""
    result = StubgenPyx(config=StubgenPyxConfig(exclude_attribution=True)).convert_str(
        source
    )
    assert result == "class D:\n    v: float\n\n    def g(self): ...\n"
