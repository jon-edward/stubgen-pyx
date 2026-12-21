# stubgen-pyx

[![codecov](https://codecov.io/github/jon-edward/stubgen-pyx/graph/badge.svg?token=8APMN9M6SQ)](https://codecov.io/github/jon-edward/stubgen-pyx)
![PyPI - Version](https://img.shields.io/pypi/v/stubgen-pyx)
[![CodeFactor](https://www.codefactor.io/repository/github/jon-edward/stubgen-pyx/badge)](https://www.codefactor.io/repository/github/jon-edward/stubgen-pyx)
[![Test workflow](https://github.com/jon-edward/stubgen-pyx/actions/workflows/tests.yml/badge.svg)](https://github.com/jon-edward/stubgen-pyx/actions/workflows/tests.yml)

**Generate Python stub files (.pyi) from Cython source code (.pyx/.pxd)**

Automatic stub file generation for Cython extensions that enables full IDE support and type checking for Cython modules.

## Used By

- [NVIDIA](https://github.com/NVIDIA/cuda-python)
- [cyndilib](https://github.com/cyndilib/cyndilib)

<small>Are you using this project in production or in an open-source tool? We'd love to feature you!
Please open a [pull request](https://github.com/jon-edward/stubgen-pyx/pulls) to add your project, company, or application to this list.</small>

## Sponsors

<p align="center">
  Thank you to the contributors and sponsors who make it possible to keep maintaining this project.<br />
  If stubgen-pyx has saved you or your team time and effort, please consider
  <a href="https://github.com/sponsors/jon-edward">sponsoring</a> to have your avatar or logo shown here.
</p>

<p align="center">
<!-- sponsors-premium --><!-- sponsors-premium -->
</p>

<p align="center">
<!-- sponsors --><!-- sponsors -->
</p>

## Table of Contents

- [Sponsors](#sponsors)
- [Features](#features)
- [Installation](#installation)
- [Quick Start](#quick-start)
- [Usage](#usage)
- [How It Works](#how-it-works)
- [Supported Cython Features](#supported-cython-features)
- [Configuration Options](#configuration-options)
- [Development](#development)
- [Contributing](#contributing)

## Features

**Comprehensive Cython Support**

- Extracts type information from Cython source files
- Preserves docstrings (if specified) and function signatures
- Handles both `.pyx` and `.pxd` files
- Supports class hierarchies and inheritance

**Smart Processing**

- Automatic import trimming and deduplication
- Cython type normalization (e.g., `bint` → `bool`, `unicode` → `str`)
- Undefined name elimination from type hints and defaults
- Proper handling of positional-only and keyword-only arguments
- Preserves decorators and class metadata

## Installation

```bash
pip install stubgen-pyx
```

## Quick Start

Generate stubs for all Cython files in the current directory:

```bash
stubgen-pyx .
```

Or use the Python API:

```python
from stubgen_pyx import StubgenPyx
from pathlib import Path

stubgen = StubgenPyx()
results = stubgen.convert_glob("**/*.pyx")

for result in results:
    if result.success:
        print(f"Generated: {result.pyi_file}")
    else:
        print(f"Failed: {result.pyx_file}")
        print(f"  Error: {result.error}")
```

## Usage

### Command Line

**Basic usage:**

```bash
# Convert all .pyx files in current directory
stubgen-pyx .

# Convert files in a specific directory
stubgen-pyx /path/to/cython/package

# Use custom glob pattern
stubgen-pyx . --file "**/*.pyx"
```

**Advanced options:**

```bash
# Preview changes without writing
stubgen-pyx . --dry-run

# Enable verbose logging
stubgen-pyx . --verbose

# Continue processing even if some files fail
stubgen-pyx . --continue-on-error
```

**Output options:**

```bash
# Note: --output-dir and --output-file are mutually exclusive

# Write all .pyi files to a custom directory
stubgen-pyx . --output-dir stubs/

# Convert a single .pyx file to a specific output path
# (requires exactly one matching input file)
stubgen-pyx . --file mymodule.pyx --output-file output/mymodule.pyi

# Exclude certain files from conversion
stubgen-pyx . --exclude-pattern "**/tests/**" --exclude-pattern "vendor/**"

# Search extra directories for cimport/include targets outside the project
# (e.g. a third-party .pxd-only package)
stubgen-pyx . --include-dir /path/to/vendored/pxds
```

**Remap imported symbols to their public Python names:**

```bash
stubgen-pyx . --import-remap pkg.kinds.thing_kind_t:pkg.kinds.ThingKind \
    --import-remap pkg.internal.Widget:pkg.public.Widget
```

Each repeatable `--import-remap OLD:NEW` rule uses fully qualified symbol names.
For example, references to an imported `pkg.kinds.thing_kind_t` become `ThingKind`
in annotations and default values, with `from pkg.kinds import ThingKind` in the
stub. Import aliases and relative imports are resolved using the source package.
The defining module keeps its original declarations. Targets must be importable
Python symbols; their existence is trusted without importing them. If a target
name conflicts with another binding, generation reports an error.

The Python API accepts the same rules as a dictionary:

```python
config = StubgenPyxConfig(
    import_remaps={"pkg.kinds.thing_kind_t": "pkg.kinds.ThingKind"},
)
```

**Disable specific transformations:**

```bash
# Disable import sorting
stubgen-pyx . --no-sort-imports

# Don't trim unused imports
stubgen-pyx . --no-trim-imports

# Don't normalize Cython types (keep bint, unicode, etc.)
stubgen-pyx . --no-normalize-names

# Exclude everything that only the companion .pxd declares
stubgen-pyx . --no-pxd-to-stubs

# Skip deduplicating imports
stubgen-pyx . --no-deduplicate-imports

# Keep a module imported under several names (np and cnp) as is
stubgen-pyx . --no-canonicalize-import-aliases

# Skip trimming undefined names from annotations and defaults
stubgen-pyx . --no-trim-not-defined

# Skip coercing char*/bint default literals (e.g. `x: bytes = '.'`) to match
# their annotation (e.g. `x: bytes = b'.'`)
stubgen-pyx . --no-fix-scalar-defaults

# Skip preserving docstrings from the stub
stubgen-pyx . --exclude-docstrings

# Skip adding stubgen-pyx attribution comment
stubgen-pyx . --exclude-attribution

# Include private functions in the stub
stubgen-pyx . --include-private

# Replace a ctypedef alias with its underlying resolved type instead of
# referencing the alias name
stubgen-pyx . --resolve-ctypedef-aliases

# Render every argument default as `...` instead of its real value,
# matching the convention most .pyi stubs use
stubgen-pyx . --replace-defaults-with-ellipsis
```

### Python API

**Basic conversion:**

```python
from stubgen_pyx import StubgenPyx
from pathlib import Path

stubgen = StubgenPyx()

# Convert a single file
pyx_code = Path("mymodule.pyx").read_text()
pyi_stub = stubgen.convert_str(pyx_code)
print(pyi_stub)
```

**Batch processing with results:**

```python
from stubgen_pyx import StubgenPyx

stubgen = StubgenPyx()
results = stubgen.convert_glob("src/**/*.pyx")

successful = sum(1 for r in results if r.success)
failed = sum(1 for r in results if not r.success)

print(f"Converted: {successful}/{len(results)} files")
if failed > 0:
    for result in results:
        if not result.success:
            print(f"  - {result.pyx_file}: {result.error}")
```

**Custom configuration:**

```python
from stubgen_pyx import StubgenPyx
from stubgen_pyx.config import StubgenPyxConfig

config = StubgenPyxConfig(
    trim_imports=False,  # Don't trim unused imports
    normalize_names=False,  # Don't normalize Cython types
    sort_imports=False,  # Don't sort imports
    deduplicate_imports=False,  # Don't deduplicate imports
    canonicalize_import_aliases=False,  # Don't merge aliases of one module
    exclude_attribution=False,  # Don't skip stubgen-pyx attribution comment
    continue_on_error=True,  # Continue on errors
    include_private=False,  # Exclude private functions
    fix_scalar_defaults=True,  # Coerce char*/bint default literals to match their annotation
    verbose=True,  # Show details
)

stubgen = StubgenPyx(config=config)
results = stubgen.convert_glob("**/*.pyx")
```

## How It Works

stubgen-pyx works in several stages:

1. **Parsing**: Cython source code is parsed using the Cython compiler's AST
2. **Analysis**: The AST is visited to extract type information, signatures, and docstrings
3. **Conversion**: Cython-specific constructs are converted to intermediate PyiElements
4. **Building**: PyiElements are transformed into Python stub code
5. **Postprocessing**: Generated code is optimized (imports trimmed, types normalized, etc.)

### Why stubgen-pyx vs mypy's stubgen?

While mypy's `stubgen` can generate stubs for compiled extension modules through runtime introspection, it cannot access Cython-specific metadata embedded in the source code. This results in:

- Missing type annotations
- Incomplete function signatures
- No support for Cython-specific constructs (cdef classes, memory views)

**stubgen-pyx** directly analyzes the Cython source, providing:

- Complete type information
- Accurate function signatures with annotations
- Preserved docstrings and decorators

## Supported Cython Features

### Supported

- Python functions (`def`)
- C functions (`cdef`)
- C/Python functions (`cpdef`)
- Classes (both Python `class` and Cython `cdef class`)
- Class inheritance and metaclasses
- Type annotations on arguments and return values
- Docstrings
- Decorators
- Default arguments
- \*args and \*\*kwargs
- Keyword-only arguments
- Positional-only arguments
- Cython enums (`cdef enum`)
- Import statements (including `cimport`)
- Public attributes and properties
- Typed memoryviews (e.g. `double[:, :]` → `numpy.typing.NDArray[numpy.double]`)
- Fixed-size C arrays (e.g. `char[100]` → `bytes`, `int[100][100]` → `list[list[int]]`)
- Pointer-to-char declarations (`char *` → `bytes`)
- Fused types (e.g. `FooOrBar` → `TypeVar('FooOrBar', Foo, Bar)` or `Foo | Bar` as appropriate)
- Default value coercion for `char *`/`bint` parameters (e.g. `char *x = '.'` → `x: bytes = b'.'`, `bint flag = 0` → `flag: bool = False`)

## Configuration Options

All configuration is handled through the `StubgenPyxConfig` dataclass:

| Option                | Type | Default | Description                                          |
| --------------------- | ---- | ------- | ----------------------------------------------------- |
| `sort_imports`        | bool | True    | Sort imports                                           |
| `trim_imports`        | bool | True    | Trim unused imports                                    |
| `deduplicate_imports` | bool | True    | Deduplicate imports for the same name                  |
| `canonicalize_import_aliases` | bool | True | Use one name for a module imported under several names |
| `trim_not_defined`    | bool | True    | Trim undefined names from annotations                  |
| `fix_scalar_defaults` | bool | True    | Coerce char\*/bint literal defaults to match `bytes`/`bool` |
| `pxd_to_stubs`        | bool | True    | Include what only the companion .pxd declares          |
| `normalize_names`     | bool | True    | Normalize Cython types to Python equivalents           |
| `exclude_attribution` | bool | False   | Skip adding stubgen-pyx attribution comment            |
| `continue_on_error`   | bool | False   | Continue processing even if a file fails               |
| `include_private`     | bool | False   | Include private functions in the generated stub        |
| `verbose`             | bool | False   | Enable verbose logging output                          |
| `import_remaps` | dict[str, str] | {} | Map imported symbols to public Python names |
| `include_docstrings`  | bool | True    | Include docstrings in the generated stub               |

## Example

### Input: Cython module

```cython
# signal_processing.pyx
"""Signal processing utilities for scientific computing."""

cdef class Filter:
    """A digital signal filter."""

    cdef public char *name
    cdef public int order
    cdef double[32] _coeffs

    def __init__(self, char *name, int order, user_data: tuple[str, ...] = ()):
        """Initialize the filter."""
        self.name = name
        self.order = order

    cpdef double[:] apply(self, double[:] signal):
        """Apply the filter to a 1-D signal."""
        pass

    cpdef double[:, :] apply_batch(self, double[:, :] signals):
        """Apply the filter to a batch of signals (one per row)."""
        pass

    cdef int _validate_coeffs(self):
        """Internal coefficient validation."""
        return 0
```

### Output: Generated stub

```python
# signal_processing.pyi

# This file was generated by stubgen-pyx v0.x.x from signal_processing.pyx
"""Signal processing utilities for scientific computing."""

import numpy


class Filter:
    """A digital signal filter."""

    name: bytes
    order: int

    def __init__(self, name: bytes, order: int, user_data: tuple[str, ...] = ()):
        """Initialize the filter."""

    def apply(
        self, signal: numpy.typing.NDArray[numpy.double]
    ) -> numpy.typing.NDArray[numpy.double]:
        """Apply the filter to a 1-D signal."""

    def apply_batch(
        self, signals: numpy.typing.NDArray[numpy.double]
    ) -> numpy.typing.NDArray[numpy.double]:
        """Apply the filter to a batch of signals (one per row)."""
```

Note:

- Public methods and attributes are included; private ones (`_validate_coeffs`, `_coeffs`) are excluded
- `char *` and `char[N]` declarations map to `bytes`
- Typed memoryviews map to `numpy.typing.NDArray[dtype]`
- Cdef functions without Python wrappers are excluded from the stub
- Docstrings and default argument values are preserved

## Development

### Setup

```bash
# Clone the repository
git clone https://github.com/jon-edward/stubgen-pyx.git
cd stubgen-pyx

# Create virtual environment
python -m venv .venv
source .venv/bin/activate  # On Windows: .venv\Scripts\activate

# Install in development mode with test dependencies
pip install -e ".[test]"
```

### Running Tests

```bash
# Run all tests
pytest

# Run specific test file
pytest tests/test_config.py
```

### Project Structure

```
stubgen-pyx/
├── stubgen_pyx/              # Main package
│   ├── analysis/             # AST analysis (visitors)
│   ├── builders/             # Code generation
│   ├── conversion/           # AST conversion
│   ├── models/               # Data models (PyiElements)
│   ├── parsing/              # Cython parser
│   ├── postprocessing/       # Output optimization
│   ├── cli.py                # Command-line interface
│   ├── config.py             # Configuration
│   └── stubgen.py            # Main entry point
├── tests/                    # Test suite
├── README.md                 # This file
└── pyproject.toml            # Project metadata
```

## Contributing

Contributions are welcome! Please:

1. Fork the repository
2. Create a feature branch (`git checkout -b feature/amazing-feature`)
3. Write tests for new functionality
4. Ensure all tests pass (`pytest`)
5. Commit your changes (`git commit -m 'Add amazing feature'`)
6. Push to your fork (`git push origin feature/amazing-feature`)
7. Open a Pull Request

## License

See LICENSE file for details.

## Acknowledgments

- Built on top of the [Cython](https://cython.readthedocs.io/) compiler infrastructure
- Inspired by [mypy's stubgen](https://mypy.readthedocs.io/)
