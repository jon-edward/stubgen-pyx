"""Map imported Cython symbols to their public Python names."""

from __future__ import annotations

import ast
import importlib.util
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

from ..parsing.parser import path_to_module_name

if TYPE_CHECKING:
    from pathlib import Path


def apply_import_remaps(
    tree: ast.Module,
    remaps: dict[str, str],
    pyx_path: Path | None = None,
) -> ast.Module:
    """Rewrite imported symbols while preserving names in their defining module."""
    if not remaps:
        return tree
    module = path_to_module_name(pyx_path) if pyx_path is not None else None
    is_package = pyx_path is not None and pyx_path.stem == "__init__"
    if is_package and module is not None:
        module = module.removesuffix(".__init__")
    package = module if is_package else module.rpartition(".")[0] if module else None
    active = {
        source: target
        for source, target in remaps.items()
        if source != target
        and source.rpartition(".")[0] != module
        and target.rpartition(".")[0] != module
    }
    if not active:
        return tree
    return _ImportRemapper(active, package).visit(tree)


def _import_module(node: ast.ImportFrom, package: str | None) -> str:
    if node.level == 0:
        return node.module or ""
    if not package:
        raise ValueError("import remaps need a source path to resolve relative imports")
    try:
        return importlib.util.resolve_name(
            "." * node.level + (node.module or ""), package
        )
    except ImportError as error:
        raise ValueError(
            f"cannot resolve relative import: {ast.unparse(node)}"
        ) from error


def _dotted_name(node: ast.expr) -> str | None:
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Attribute):
        base = _dotted_name(node.value)
        if base is not None:
            return base + "." + node.attr
    return None


def _declared_names(tree: ast.Module) -> set[str]:
    names = set()
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            names.add(node.name)
        elif isinstance(node, ast.Name) and isinstance(node.ctx, ast.Store):
            names.add(node.id)
        elif isinstance(node, ast.arg):
            names.add(node.arg)
    return names


@dataclass
class _ImportRemapper(ast.NodeTransformer):
    remaps: dict[str, str]
    package: str | None
    bindings: dict[str, str] = field(default_factory=dict, init=False)
    occupied: dict[str, set[str | None]] = field(default_factory=dict, init=False)
    targets: dict[str, str] = field(default_factory=dict, init=False)
    imports: list[ast.ImportFrom] = field(default_factory=list, init=False)

    def visit_Module(self, node: ast.Module) -> ast.Module:
        self.occupied = {name: {None} for name in _declared_names(node)}
        body = []
        mapped_imports = []
        for statement in node.body:
            if not isinstance(statement, (ast.Import, ast.ImportFrom)):
                body.append(statement)
                continue
            module = (
                _import_module(statement, self.package)
                if isinstance(statement, ast.ImportFrom)
                else None
            )
            kept = []
            for alias in statement.names:
                if alias.name == "*":
                    kept.append(alias)
                    continue
                canonical = (
                    f"{module}.{alias.name}" if module is not None else alias.name
                )
                local = alias.asname or (
                    alias.name if module is not None else alias.name.split(".")[0]
                )
                bound = canonical if module is not None or alias.asname else local
                self.bindings[local] = bound
                if canonical in self.remaps:
                    mapped_imports.append(self.remaps[canonical])
                else:
                    kept.append(alias)
                    self.occupied.setdefault(local, set()).add(bound)
                    if module is not None and alias.asname is None:
                        self.targets[canonical] = local
            if kept:
                statement.names = kept
                body.append(statement)
        node.body = body
        # Plan all bindings before rewriting so file order cannot hide a collision.
        for target in mapped_imports:
            self._target_name(target)
        self.generic_visit(node)
        index = 0
        while index < len(node.body) and (
            isinstance(node.body[index], ast.ImportFrom)
            and node.body[index].module == "__future__"
        ):
            index += 1
        node.body[index:index] = self.imports
        return node

    def _target_name(self, target: str) -> str:
        module, _, name = target.rpartition(".")
        if self.occupied.get(name, set()) - {target}:
            raise ValueError(
                f"cannot remap import to {target!r}: name {name!r} is already taken"
            )
        if target in self.targets:
            return self.targets[target]
        self.imports.append(
            ast.ImportFrom(module=module, names=[ast.alias(name=name)], level=0)
        )
        self.occupied.setdefault(name, set()).add(target)
        self.targets[target] = name
        return name

    def _replacement(self, node: ast.expr) -> ast.expr | None:
        dotted = _dotted_name(node)
        if dotted is None:
            return None
        root, _, suffix = dotted.partition(".")
        if root not in self.bindings:
            return None
        canonical = self.bindings[root] + ("." + suffix if suffix else "")
        source = max(
            (
                source
                for source in self.remaps
                if canonical == source or canonical.startswith(source + ".")
            ),
            key=len,
            default=None,
        )
        if source is None:
            return None
        replacement: ast.expr = ast.Name(
            id=self._target_name(self.remaps[source]), ctx=ast.Load()
        )
        for part in canonical[len(source) :].lstrip(".").split("."):
            if part:
                replacement = ast.Attribute(
                    value=replacement, attr=part, ctx=ast.Load()
                )
        return ast.copy_location(replacement, node)

    def visit_Name(self, node: ast.Name) -> ast.expr:
        if not isinstance(node.ctx, ast.Load):
            return node
        return self._replacement(node) or node

    def visit_Attribute(self, node: ast.Attribute) -> ast.expr:
        if isinstance(node.ctx, ast.Load):
            replacement = self._replacement(node)
            if replacement is not None:
                return replacement
        return self.generic_visit(node)

    def _annotation(self, node: ast.expr | None) -> ast.expr | None:
        if isinstance(node, ast.Constant) and isinstance(node.value, str):
            try:
                parsed = ast.parse(node.value, mode="eval").body
            except SyntaxError:
                return node
            parsed = self._annotation(parsed)
            if any(
                self._replacement(part) is not None
                for part in ast.walk(parsed)
                if isinstance(part, ast.expr)
            ):
                return parsed
            return node
        if isinstance(node, ast.Subscript):
            name = _dotted_name(node.value) or ""
            root, _, suffix = name.partition(".")
            canonical = self.bindings.get(root, root) + ("." + suffix if suffix else "")
            if canonical in ("typing.Literal", "typing_extensions.Literal"):
                return node
            if canonical in (
                "typing.Annotated",
                "typing_extensions.Annotated",
            ) and isinstance(node.slice, ast.Tuple):
                node.slice.elts[0] = self._annotation(node.slice.elts[0])
                return node
        if node is not None:
            for field_name, value in ast.iter_fields(node):
                if isinstance(value, ast.expr):
                    setattr(node, field_name, self._annotation(value))
                elif isinstance(value, list):
                    setattr(
                        node,
                        field_name,
                        [
                            self._annotation(v) if isinstance(v, ast.expr) else v
                            for v in value
                        ],
                    )
        return node

    def visit_arg(self, node: ast.arg) -> ast.arg:
        node.annotation = self._annotation(node.annotation)
        return self.generic_visit(node)

    def visit_AnnAssign(self, node: ast.AnnAssign) -> ast.AnnAssign:
        node.annotation = self._annotation(node.annotation)
        return self.generic_visit(node)

    def visit_FunctionDef(self, node: ast.FunctionDef) -> ast.FunctionDef:
        node.returns = self._annotation(node.returns)
        return self.generic_visit(node)

    def visit_AsyncFunctionDef(
        self, node: ast.AsyncFunctionDef
    ) -> ast.AsyncFunctionDef:
        node.returns = self._annotation(node.returns)
        return self.generic_visit(node)
