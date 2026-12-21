"""Post-processing pipeline for generated .pyi files.

Applies transformations like import normalization, trimming, and sorting.
"""

from __future__ import annotations

import ast
import logging
from typing import TYPE_CHECKING

from .add_type_imports import add_type_imports
from .attribution import stubgen_attribution
from .canonicalize_import_aliases import canonicalize_import_aliases
from .collapse_funcdefs import collapse_funcdefs
from .collect_names import collect_names
from .declaration_overrides import apply_declaration_overrides
from .deduplicate_imports import deduplicate_imports
from .fix_scalar_defaults import fix_scalar_defaults
from .normalize_member_spacing import normalize_member_spacing
from .normalize_names import normalize_names
from .overload_singledispatch import overload_singledispatch
from .remove_identity_assignment import remove_identity_assignment
from .remove_overload_implementations import remove_overload_implementations
from .sort_imports import sort_imports
from .symbol_overrides import apply_symbol_overrides
from .trim_imports import trim_imports
from .trim_not_defined import trim_not_defined
from .unquote_annotations import unquote_annotations

if TYPE_CHECKING:
    from pathlib import Path

    from ..config import StubgenPyxConfig

logger = logging.getLogger(__name__)


def postprocessing_pipeline(
    pyi_code: str,
    config: StubgenPyxConfig,
    pyx_path: Path | None = None,
    extra_translations: dict[str, str] | None = None,
) -> str:
    """Apply post-processing transformations to .pyi code.

    Args:
        pyi_code: Generated .pyi code to postprocess.
        config: Configuration options for processing.
        pyx_path: Optional source file path for stubgen attribution comments.

    Returns:
        Processed .pyi code after all enabled transformations.
    """
    pyi_ast = ast.parse(pyi_code, type_comments=True)
    pyi_ast = _ast_transforms(pyi_ast, config, extra_translations, pyx_path)
    pyi_code = ast.unparse(pyi_ast)

    pyi_code = collapse_funcdefs(pyi_code)
    pyi_code = normalize_member_spacing(pyi_code)

    if config.sort_imports:
        pyi_code = sort_imports(pyi_code)

    if not config.exclude_attribution:
        pyi_code = f"{stubgen_attribution(pyx_path)}\n{pyi_code}"

    return pyi_code


def _ast_transforms(
    tree: ast.AST,
    config: StubgenPyxConfig,
    extra_translations: dict[str, str] | None = None,
    pyx_path: Path | None = None,
) -> ast.AST:
    """Apply all enabled AST-level transforms in the correct order."""
    if config.deduplicate_imports:
        tree = deduplicate_imports(tree)

    if config.normalize_names:
        tree = normalize_names(tree, extra_translations=extra_translations or {})

    tree = apply_symbol_overrides(
        tree,
        config.symbol_overrides,
        module_root=config.module_root,
        source_root=config.source_root,
        pyx_path=pyx_path,
    )

    tree = apply_declaration_overrides(
        tree,
        config.declaration_overrides,
        module_root=config.module_root,
        source_root=config.source_root,
        pyx_path=pyx_path,
    )

    tree = remove_identity_assignment(tree)

    # Runs before import trimming so that imports which only the dropped
    # implementation referenced are then seen as unused.
    tree = remove_overload_implementations(tree)
    tree = unquote_annotations(tree)

    if config.canonicalize_import_aliases:
        tree = canonicalize_import_aliases(tree)

    tree = add_type_imports(tree)

    if config.trim_not_defined:
        tree = trim_not_defined(tree)
        tree = add_type_imports(tree)

    tree = overload_singledispatch(tree)

    if config.fix_scalar_defaults:
        # Runs after normalize_names/strip_artifacts so `bint` has already
        # become `bool` where possible; matches both spellings regardless.
        tree = fix_scalar_defaults(tree)

    if config.trim_imports:
        used_names = collect_names(tree)
        tree = trim_imports(tree, used_names)

    return tree
