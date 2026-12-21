"""Map imported Cython symbols to their public Python names."""

from __future__ import annotations

import ast
import importlib.util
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
    return _remap_module(tree, active, package)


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


def _declared_names(body):
    for stmt in body:
        if isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            yield stmt.name
        elif isinstance(stmt, (ast.Assign, ast.AnnAssign)):
            for target in (
                stmt.targets if isinstance(stmt, ast.Assign) else [stmt.target]
            ):
                for node in ast.walk(target):
                    if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Store):
                        yield node.id


def _binding(module: str | None, alias: ast.alias) -> tuple[str, str]:
    if module is not None:
        return alias.asname or alias.name, f"{module}.{alias.name}"
    if alias.asname:
        return alias.asname, alias.name
    # An unaliased dotted import binds only its first component.
    root = alias.name.partition(".")[0]
    return root, root


def _remap_module(tree, rules, package):
    bindings = {}
    owners = dict.fromkeys(_declared_names(tree.body))
    exports = set()
    existing = {}
    mapped = {}
    body = []
    for stmt in tree.body:
        if isinstance(stmt, ast.Assign) and any(
            isinstance(t, ast.Name) and t.id == "__all__" for t in stmt.targets
        ):
            exports.update(
                n.value for n in ast.walk(stmt.value) if isinstance(n, ast.Constant)
            )
        if not isinstance(stmt, (ast.Import, ast.ImportFrom)):
            body.append(stmt)
            continue
        module = (
            _import_module(stmt, package) if isinstance(stmt, ast.ImportFrom) else None
        )
        kept = []
        for alias in stmt.names:
            local, bound = _binding(module, alias)
            bindings[local] = bound
            if bound in rules:
                mapped[local] = rules[bound]
                if alias.name == alias.asname:
                    exports.add(local)
                continue
            kept.append(alias)
            if module is not None and local == alias.name:
                existing[bound] = alias
                if owners.setdefault(local, bound) != bound:
                    owners[local] = None
            else:
                owners[local] = None
        if kept:
            stmt.names = kept
            body.append(stmt)

    if not mapped:
        prefixes = set()
        for source in rules:
            while "." in source:
                source = source.rpartition(".")[0]
                prefixes.add(source)
        if prefixes.isdisjoint(bindings.values()):
            return tree
    tree.body = body
    visitor = _ImportRemapper(rules, bindings, existing, owners)
    aliases = []
    for local, target in mapped.items():
        name = visitor.target_name(target)
        if local in exports:
            if name == local:
                visitor.targets[target].asname = name
            else:
                aliases.append(ast.parse(f"{local} = {name}").body[0])
    visitor.visit(tree)
    # Module docstrings and future imports must precede ordinary imports.
    index = int(ast.get_docstring(tree) is not None)
    while (
        index < len(body)
        and isinstance(body[index], ast.ImportFrom)
        and body[index].module == "__future__"
    ):
        index += 1
    body[index:index] = visitor.imports
    # A reused target import must precede its exported alias.
    body.extend(aliases)
    return tree


class _ImportRemapper(ast.NodeTransformer):
    def __init__(self, rules, bindings, existing, owners):
        self.rules = rules
        self.bindings = bindings
        self.targets = existing
        self.owners = owners
        self.imports = []
        self.shadowed = set()
        self.in_annotation = False

    def target_name(self, target):
        module, _, name = target.rpartition(".")
        if name in self.shadowed or self.owners.get(name, target) != target:
            raise ValueError(
                f"cannot remap import to {target!r}: name {name!r} is already taken"
            )
        if target not in self.targets:
            self.owners[name] = target
            alias = self.targets[target] = ast.alias(name=name)
            self.imports.append(ast.ImportFrom(module=module, names=[alias], level=0))
        return name

    def visit_ClassDef(self, node):
        node.bases = [self.visit(base) for base in node.bases]
        node.decorator_list = [self.visit(d) for d in node.decorator_list]
        for keyword in node.keywords:
            self.visit(keyword)
        outer = self.shadowed
        self.shadowed = set()
        for stmt in node.body:
            self.visit(stmt)
            # Defaults see class attributes only after their declaration.
            self.shadowed.update(_declared_names([stmt]))
        self.shadowed = outer
        return node

    def canonical(self, node):
        root, _, suffix = (_dotted_name(node) or "").partition(".")
        if root in self.shadowed or root not in self.bindings:
            return None
        return self.bindings[root] + ("." + suffix if suffix else "")

    def _rewrite_reference(self, node):
        if isinstance(node.ctx, ast.Load):
            target = self.rules.get(self.canonical(node))
            if target:
                return ast.copy_location(
                    ast.Name(id=self.target_name(target), ctx=ast.Load()), node
                )
        return node

    visit_Name = _rewrite_reference

    def visit_Attribute(self, node):
        # Trying the full path before its base gives the most specific rule priority.
        replacement = self._rewrite_reference(node)
        return self.generic_visit(node) if replacement is node else replacement

    def visit_Constant(self, node):
        if not self.in_annotation or not isinstance(node.value, str):
            return node
        try:
            parsed = ast.parse(node.value, mode="eval").body
        except SyntaxError:
            return node
        if any(
            self.canonical(part) in self.rules
            for part in ast.walk(parsed)
            if isinstance(part, (ast.Name, ast.Attribute))
        ):
            return self.visit(parsed)
        return node

    def visit_Subscript(self, node):
        kind = self.canonical(node.value)
        if kind in ("typing.Literal", "typing_extensions.Literal"):
            previous = self.in_annotation
            self.in_annotation = False
            self.generic_visit(node)
            self.in_annotation = previous
            return node
        if kind in ("typing.Annotated", "typing_extensions.Annotated") and isinstance(
            node.slice, ast.Tuple
        ):
            node.slice.elts[0] = self.visit(node.slice.elts[0])
            return node
        return self.generic_visit(node)

    def _annotation(self, node):
        if node is None:
            return None
        self.in_annotation = True
        result = self.visit(node)
        self.in_annotation = False
        return result

    def visit_arg(self, node):
        node.annotation = self._annotation(node.annotation)
        return node

    def visit_AnnAssign(self, node):
        node.annotation = self._annotation(node.annotation)
        if node.value is not None:
            node.value = self.visit(node.value)
        return node

    def visit_FunctionDef(self, node):
        node.returns = self._annotation(node.returns)
        self.visit(node.args)
        node.decorator_list = [self.visit(d) for d in node.decorator_list]
        return node

    visit_AsyncFunctionDef = visit_FunctionDef
