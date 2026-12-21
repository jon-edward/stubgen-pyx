"""Normalizes Cython type names to Python equivalents in .pyi files."""

from __future__ import annotations

import ast
import logging
from dataclasses import dataclass, field

from .utils import dotted_name

_logger = logging.getLogger(__name__)


def normalize_names(
    tree: ast.AST, extra_translations: dict[str, str] | None = None
) -> ast.AST:
    """Replace Cython type names with their Python equivalents in an AST.

    A key of `extra_translations` is a plain name (``cbool``) or a dotted one
    (``libcpp.bool``).
    """
    return _NameNormalizer(extra_translations=extra_translations or {}).visit(tree)


_CYTHON_INTS: tuple[str, ...] = (
    "char",
    "short",
    "Py_UNICODE",
    "Py_UCS4",
    "long",
    "longlong",
    "Py_hash_t",
    "Py_ssize_t",
    "size_t",
    "ssize_t",
    "ptrdiff_t",
    "intptr_t",
    "uintptr_t",
    "int8_t",
    "int16_t",
    "int32_t",
    "int64_t",
    "uint8_t",
    "uint16_t",
    "uint32_t",
    "uint64_t",
)

_CYTHON_FLOATS: tuple[str, ...] = (
    "double",
    "longdouble",
)

_CYTHON_COMPLEXES: tuple[str, ...] = (
    "longdoublecomplex",
    "doublecomplex",
    "floatcomplex",
)

_CYTHON_TRANSLATIONS: dict[str, str] = {
    "bint": "bool",
    # Lets an alias of C++ `bool` resolve the same way as any other C type.
    "bool": "bool",
    "string": "bytes",
    "unicode": "str",
    "void": "None",
    "long double": "float",
    "long long": "int",
    "signed char": "int",
    "unsigned char": "int",
    "unsigned int": "int",
    "unsigned long": "int",
    "unsigned long long": "int",
    "unsigned short": "int",
}

for int_type in _CYTHON_INTS:
    _CYTHON_TRANSLATIONS[int_type] = "int"
for float_type in _CYTHON_FLOATS:
    _CYTHON_TRANSLATIONS[float_type] = "float"
for complex_type in _CYTHON_COMPLEXES:
    _CYTHON_TRANSLATIONS[complex_type] = "complex"


@dataclass
class _NameNormalizer(ast.NodeTransformer):
    """Transform Cython type names to Python equivalents."""

    extra_translations: dict[str, str] = field(default_factory=dict)

    def visit_Attribute(self, node: ast.Attribute) -> ast.expr:
        old_name = dotted_name(node)
        # Without a dot, the attribute's base is not a name (`f().cbool`).
        if "." in old_name and old_name in self.extra_translations:
            name = self.extra_translations[old_name]
            _logger.debug("Normalized %s to %s", old_name, name)
            return ast.Name(id=name, ctx=node.ctx)
        self.generic_visit(node)
        return node

    def visit_Name(self, node: ast.Name) -> ast.Name:
        old_name = node.id
        name = _CYTHON_TRANSLATIONS.get(node.id) or self.extra_translations.get(
            node.id, node.id
        )

        if name == old_name:
            return node

        _logger.debug("Normalized %s to %s", old_name, name)
        return ast.Name(id=name, ctx=node.ctx)
