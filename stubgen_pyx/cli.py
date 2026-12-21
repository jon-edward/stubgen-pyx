"""Main entry point for stubgen-pyx."""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

from ._version import __version__
from .config import StubgenPyxConfig, validate_import_remap
from .stubgen import ConversionResult, StubgenPyx

logger = logging.getLogger(__name__)


def _parse_import_remap(value: str) -> tuple[str, str]:
    source, separator, target = value.partition(":")
    try:
        if not separator:
            raise ValueError("expected OLD:NEW")
        validate_import_remap(source, target)
    except ValueError as error:
        raise argparse.ArgumentTypeError(
            f"invalid import remap {value!r}: {error}"
        ) from error
    return source, target


def _create_parser() -> argparse.ArgumentParser:
    """Create the argument parser with all options."""
    parser = argparse.ArgumentParser(
        description="Generate Python stub files (.pyi) from Cython source code (.pyx/.pxd)",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""\
Examples:
  %(prog)s .                         # Convert all .pyx files in current directory
  %(prog)s src/ --file "**/*.pyx"    # Convert all .pyx files in src/
  %(prog)s . --output-dir stubs/     # Write stubs to stubs/ directory
  %(prog)s . --dry-run               # Preview conversions without writing
  %(prog)s . --verbose               # Show detailed processing information
  %(prog)s src/ --cwd src/           # Convert all .pyx files in src/ directory
                                        # with specified current working directory
  %(prog)s src/ --file in.pyx --output-file out/out.pyi  # Convert a single pyx file
                                                            # to an output file
        """,
    )

    parser.add_argument(
        "--version",
        "-V",
        action="version",
        version=f"%(prog)s {__version__}",
    )

    parser.add_argument(
        "dir",
        help="Directory to search for Cython modules",
        type=str,
        default=".",
        nargs="?",
    )

    parser.add_argument(
        "--file",
        help="Glob pattern for files to generate stubs for (default: **/*.pyx)",
        type=str,
        default=None,
    )

    parser.add_argument(
        "--exclude-pattern",
        help="Glob pattern for files to exclude from conversion. This option can be used multiple times (default: None)",
        type=str,
        nargs="*",
        default=None,
    )

    parser.add_argument(
        "--output-dir",
        help="Directory to write .pyi files (default: same as source). "
        "This option cannot be used with option '--output-file'.",
        type=Path,
        default=None,
    )

    parser.add_argument(
        "--output-file",
        help="Path to a .pyi file. Use to generate a specific file. "
        "To use this option, the list of matching input pyx files "
        "must contain a single file. "
        "This option cannot be used with option '--output-dir'.",
        type=Path,
        default=None,
    )

    parser.add_argument(
        "--verbose",
        "-v",
        help="Enable verbose logging",
        action="store_true",
    )

    parser.add_argument(
        "--dry-run",
        help="Preview conversions without writing files",
        action="store_true",
    )

    parser.add_argument(
        "--no-sort-imports",
        help="Disable sorting of imports",
        action="store_true",
    )

    parser.add_argument(
        "--no-trim-imports",
        help="Disable trimming of unused imports",
        action="store_true",
    )

    parser.add_argument(
        "--no-normalize-names",
        help="Disable normalization of Cython type names to Python equivalents",
        action="store_true",
    )

    parser.add_argument(
        "--no-pxd-to-stubs",
        help="Exclude everything that only the companion .pxd declares",
        action="store_true",
    )

    parser.add_argument(
        "--no-deduplicate-imports",
        help="Do not deduplicate imports in the output stub",
        action="store_true",
    )

    parser.add_argument(
        "--no-canonicalize-import-aliases",
        help="Do not collapse a module imported under several names to one name",
        action="store_true",
    )

    parser.add_argument(
        "--no-trim-not-defined",
        help="Do not replace names that are not builtin and not defined with `...`",
        action="store_true",
    )

    parser.add_argument(
        "--no-fix-scalar-defaults",
        help="Do not coerce str/int literal defaults on bytes/bool-annotated "
        "arguments (from `char *`/`bint` params) to match their annotation",
        action="store_true",
    )

    parser.add_argument(
        "--exclude-attribution",
        help="Exclude stubgen-pyx attribution comment from the output stub",
        action="store_true",
    )

    parser.add_argument(
        "--continue-on-error",
        help="Continue processing even if a file fails to convert",
        action="store_true",
    )

    parser.add_argument(
        "--include-private",
        help="Include private functions (starting with _ and not ending with _) in the output stub",
        action="store_true",
    )

    parser.add_argument(
        "--exclude-docstrings",
        help="Exclude docstrings in the output stub",
        action="store_true",
    )

    parser.add_argument(
        "--resolve-ctypedef-aliases",
        help="Replace a ctypedef alias with its underlying resolved type, and a "
        "cdef enum name with int, in annotations and attribute declarations "
        "wherever it can be resolved, instead of referencing the alias name. "
        "A ctypedef or cdef enum has no Python-level binding at runtime, so "
        "once every usage is substituted, its own declaration is dropped too "
        "if nothing else in the stub needs it. A cpdef enum stays an IntEnum",
        action="store_true",
    )

    parser.add_argument(
        "--include-dir",
        help="Extra directory to search when resolving cimport/include targets "
        "that aren't part of the project itself (e.g. a third-party .pxd-only "
        "package). Each file's own project root is always searched "
        "automatically; this is only for paths outside that. This option can "
        "be used multiple times (default: None)",
        type=str,
        nargs="*",
        default=None,
    )

    parser.add_argument(
        "--replace-defaults-with-ellipsis",
        help="Render every argument default as `...` instead of its real "
        "value (`def f(x: int = ...)` rather than `def f(x: int = 5)`), "
        "matching the convention most .pyi stubs use",
        action="store_true",
    )

    parser.add_argument(
        "--import-remap",
        metavar="OLD:NEW",
        type=_parse_import_remap,
        action="append",
        default=[],
        help="Remap an imported fully qualified symbol to a public Python symbol "
        "in imports, annotations, and defaults. Repeat for multiple symbols. "
        "Targets are trusted to exist; defining modules keep their names",
    )

    return parser


def _create_dir(path: Path, dry_run: bool = False):
    """Create given directory if not already existing."""
    if not path.exists():
        if dry_run:
            logger.info(f"Would create output directory: {path}")
        else:
            path.mkdir(parents=True, exist_ok=True)
            logger.info(f"Created output directory: {path}")


def _parse_args() -> argparse.Namespace | None:
    parser = _create_parser()
    args = parser.parse_args()

    if args.output_dir is not None and args.output_file is not None:
        logger.error(
            "Error: options '--output-dir' and '--output-file' cannot be used together"
        )
        return None

    return args


def main() -> None:
    """Main entry point for stubgen-pyx. Returns exit code."""

    args = _parse_args()
    if args is None:
        sys.exit(1)

    log_level = logging.DEBUG if args.verbose else logging.INFO
    logging.basicConfig(
        level=log_level,
        format="%(asctime)s - %(levelname)s - %(message)s",
    )

    logger.info(f"stubgen-pyx v{__version__}")

    # CLI uses --no-* flags; config now uses positive booleans
    config = StubgenPyxConfig(
        sort_imports=not args.no_sort_imports,
        trim_imports=not args.no_trim_imports,
        normalize_names=not args.no_normalize_names,
        pxd_to_stubs=not args.no_pxd_to_stubs,
        deduplicate_imports=not args.no_deduplicate_imports,
        canonicalize_import_aliases=not args.no_canonicalize_import_aliases,
        trim_not_defined=not args.no_trim_not_defined,
        fix_scalar_defaults=not args.no_fix_scalar_defaults,
        include_docstrings=not args.exclude_docstrings,
        exclude_attribution=args.exclude_attribution,
        continue_on_error=args.continue_on_error,
        include_private=args.include_private,
        verbose=args.verbose,
        import_remaps=dict(args.import_remap),
        resolve_ctypedef_aliases=args.resolve_ctypedef_aliases,
        include_dirs=list(args.include_dir) if args.include_dir else [],
        replace_defaults_with_ellipsis=args.replace_defaults_with_ellipsis,
    )

    source_dir = Path(args.dir) if args.dir else Path(".")
    if args.file:
        pyx_file_pattern = str(source_dir / args.file)
    else:
        pyx_file_pattern = str(source_dir / "**" / "*.pyx")
    logger.debug(f"Using pattern: {pyx_file_pattern}")

    stubgen = StubgenPyx(config=config)

    pyx_files = tuple(stubgen.resolve_glob(pyx_file_pattern, args.exclude_pattern))

    # Validate no-files before single-file check to give clearer error messages
    if not pyx_files:
        logger.error(f"No .pyx files found matching pattern: {pyx_file_pattern}")
        sys.exit(1)

    if args.output_file is not None and ((_num := len(pyx_files)) != 1):
        logger.error(
            "Option --output-file requires a single input pyx file in "
            f"'{pyx_file_pattern}': {_num} found"
        )
        sys.exit(1)

    output_dir = None
    if args.output_dir:
        output_dir = Path(args.output_dir)
        _create_dir(output_dir, args.dry_run)
    elif args.output_file:
        output_dir = Path(args.output_file).parent
        _create_dir(output_dir, args.dry_run)

    if args.dry_run:
        logger.info("DRY RUN MODE - no files will be written")

    results: list[ConversionResult]
    if args.output_file is None:
        results = stubgen.convert_multiple_files(
            pyx_files, output_dir=output_dir, dry_run=args.dry_run
        )
    else:
        assert len(pyx_files) == 1
        results = [
            stubgen.convert_single_file(
                pyx_files[0], args.output_file, dry_run=args.dry_run
            )
        ]

    successful_count = sum(1 for r in results if r.success)
    logger.info(f"Successfully converted {successful_count} file(s)")

    failed_count = sum(1 for r in results if not r.success)
    if failed_count > 0:
        logger.error(f"{failed_count} file(s) failed to convert")
        sys.exit(1)

    sys.exit(0)
