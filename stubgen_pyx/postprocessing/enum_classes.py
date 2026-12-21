"""Finds the enum classes in Python .pyi files."""

from __future__ import annotations

import ast
from collections.abc import Iterable

from .utils import dotted_name

_ENUM_BASES = frozenset({"Enum", "IntEnum", "StrEnum", "ReprEnum", "Flag", "IntFlag"})
_ENUM_METACLASSES = frozenset({"EnumMeta", "EnumType"})


def find_enum_classes(tree: ast.AST) -> set[tuple[str, ...]]:
    """Return the scope key of every enum class, e.g. ``("Outer", "Color")``.

    A class is an enum if it has a base or a metaclass from the ``enum``
    module, or if it derives from an enum class in the same file. An enum base
    imported from any other module is not recognized.
    """
    bases = _imported_names(tree, _ENUM_BASES)
    metaclasses = _imported_names(tree, _ENUM_METACLASSES)
    enum_classes: set[tuple[str, ...]] = set()
    _collect_enum_classes(
        getattr(tree, "body", []), (), bases, metaclasses, enum_classes
    )
    return enum_classes


def _imported_names(tree: ast.AST, names: Iterable[str]) -> set[str]:
    """Return every spelling that `tree`'s imports give to `names` of ``enum``."""
    spellings: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name == "enum":
                    module = alias.asname or alias.name
                    spellings.update(f"{module}.{name}" for name in names)
        elif isinstance(node, ast.ImportFrom) and node.module == "enum":
            for alias in node.names:
                if alias.name == "*":
                    spellings.update(names)
                elif alias.name in names:
                    spellings.add(alias.asname or alias.name)
    return spellings


def _collect_enum_classes(
    body: list[ast.stmt],
    scope_key: tuple[str, ...],
    bases: set[str],
    metaclasses: set[str],
    enum_classes: set[tuple[str, ...]],
) -> None:
    # Names bound in a class body are not visible outside it.
    bases = set(bases)
    for node in body:
        if not isinstance(node, ast.ClassDef):
            continue
        key = (*scope_key, node.name)
        if any(dotted_name(base) in bases for base in node.bases) or any(
            keyword.arg == "metaclass" and dotted_name(keyword.value) in metaclasses
            for keyword in node.keywords
        ):
            enum_classes.add(key)
            bases.add(node.name)
        _collect_enum_classes(node.body, key, bases, metaclasses, enum_classes)
