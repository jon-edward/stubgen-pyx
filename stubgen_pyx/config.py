"""Configuration for stubgen-pyx code generation."""

import keyword
import logging
from dataclasses import dataclass, field

logger = logging.getLogger(__name__)


@dataclass
class StubgenPyxConfig:
    """Options controlling .pyi generation behavior.

    Attributes:
        sort_imports: Sort imports in the output (default: True).
        trim_imports: Remove unused imports (default: True).
        pxd_to_stubs: Merge .pxd file contents into stubs (default: True).
            When False, the companion ``.pxd`` still resolves types, but
            nothing that only it declares is emitted, including a ``cpdef
            enum`` or a ``cdef public`` attribute.
        normalize_names: Normalize Cython type names to Python equivalents (default: True).
        deduplicate_imports: Remove duplicate imports (default: True).
        canonicalize_import_aliases: Use one name for a module imported under
            several names (``import numpy as np`` and ``import numpy as cnp``):
            the first import in the file wins (default: True).
        trim_not_defined: Replace undefined names with ``...`` (default: True).
        fix_scalar_defaults: Coerce str/int literal defaults on bytes/bool
            args (from ``char *``/``bint`` params) to match their annotation
            (default: True).
        exclude_attribution: Skip adding generation attribution comment (default: False).
        continue_on_error: Continue processing files that failed (default: False).
        include_private: Include private members (default: False).
        verbose: Enable verbose logging (default: False).
        import_remaps: Fully qualified imported symbols mapped to public Python
            symbols. Targets are trusted to exist; local definitions keep their
            original names (default: empty).
        include_dirs: Extra directories to search when resolving ``cimport``/
            ``include`` targets that aren't part of the project itself (e.g.
            a third-party ``.pxd``-only package). Each converted file's own
            project root is always searched automatically; this is only for
            paths outside that (default: empty).
        resolve_ctypedef_aliases: Replace a ``ctypedef`` alias
            (``ctypedef double MyFloat``) with its underlying resolved type
            (``float``), and a ``cdef enum`` name with ``int`` (its
            ``Name: TypeAlias = int`` stand-in is dropped the same way; a
            ``cpdef enum`` stays an ``IntEnum``), in function/method
            argument and return annotations
            and in class/module attribute declarations, wherever it can be
            resolved -- rather than referencing the alias name itself. A
            ``ctypedef`` has no Python-level binding at runtime at all
            (``from mod import MyFloat`` raises ``ImportError`` even
            though ``mod.pyx`` declares ``ctypedef double MyFloat``), so
            once every usage in the stub
            is substituted this way, the alias's own
            ``MyFloat: TypeAlias = float`` declaration -- which would
            otherwise claim a module-level name that was never really
            importable -- is dropped too, if and only if nothing else
            still needs it. That "nothing else" check is whole-batch
            aware when converting more than one file at once
            (``convert_multiple_files``/``convert_glob``): another file
            in the same run whose output still imports the alias keeps
            its declaration -- an explicit ``X as X`` re-export, any
            import left in place when ``trim_imports`` is off, or an
            import whose bound name is still used in that file's
            annotations or assignments (e.g. ``mod.Alias``). An import
            that ``trim_imports`` is about to remove because every
            usage was substituted does not count. A single-file
            conversion (``convert_str``/``compile_str_to_module``, or
            ``convert_single_file`` outside a batch) has no other files
            to check against and keeps the simpler, immediate, local
            -only version of this check -- correct and sufficient for a
            self-contained snippet. This only affects where the alias
            name would otherwise have been *used*. Off by default:
            referencing the alias by name is valid and often more
            meaningful/readable than its expansion, so this is only for
            callers who'd rather see the concrete type everywhere it's
            resolvable (default: False).
        replace_defaults_with_ellipsis: Render every argument default as
            ``...`` instead of its real value (``def f(x: int = ...)``
            rather than ``def f(x: int = 5)``), matching the convention
            most ``.pyi`` stubs use. Applied only at rendering time, after
            a real default of exactly ``None`` has already widened its
            argument's annotation with ``| None`` where applicable, so
            that inference is unaffected either way (default: False).
    """

    sort_imports: bool = True
    trim_imports: bool = True
    pxd_to_stubs: bool = True
    normalize_names: bool = True
    deduplicate_imports: bool = True
    canonicalize_import_aliases: bool = True
    trim_not_defined: bool = True
    fix_scalar_defaults: bool = True
    include_docstrings: bool = True
    exclude_attribution: bool = False
    continue_on_error: bool = False
    include_private: bool = False
    verbose: bool = False
    include_dirs: list[str] = field(default_factory=list)
    resolve_ctypedef_aliases: bool = False
    replace_defaults_with_ellipsis: bool = False
    import_remaps: dict[str, str] = field(default_factory=dict)

    def __post_init__(self):
        """Validate configuration and log warnings for unusual settings."""
        for source, target in self.import_remaps.items():
            validate_import_remap(source, target)
        if not any(
            [
                self.sort_imports,
                self.trim_imports,
                self.normalize_names,
                self.deduplicate_imports,
                self.trim_not_defined,
            ]
        ):
            logger.warning(
                "All postprocessing steps are disabled. Output may be verbose."
            )

        if self.continue_on_error:
            logger.info("Continuing on errors - failed files will be skipped")


def validate_import_remap(source: str, target: str) -> None:
    for name in (source, target):
        if (
            not isinstance(name, str)
            or "." not in name
            or any(
                not part.isidentifier() or keyword.iskeyword(part)
                for part in name.split(".")
            )
        ):
            raise ValueError(
                f"import remap must use fully qualified Python names: {name!r}"
            )
