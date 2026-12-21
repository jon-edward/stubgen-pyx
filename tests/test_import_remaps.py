"""Import remapping across public annotations, defaults, and package boundaries."""

from __future__ import annotations

import ast
import subprocess
import sys

import pytest

from stubgen_pyx import cli
from stubgen_pyx.config import StubgenPyxConfig
from stubgen_pyx.postprocessing.pipeline import postprocessing_pipeline

SOURCE = "pkg.kinds.thing_kind_t"
TARGET = "pkg.public.ThingKind"


def process(code, path=None, remaps=None, **options):
    return postprocessing_pipeline(
        code,
        StubgenPyxConfig(
            import_remaps={SOURCE: TARGET} if remaps is None else remaps,
            exclude_attribution=True,
            sort_imports=False,
            **options,
        ),
        path,
    )


@pytest.mark.parametrize(
    "import_line, reference",
    [
        ("from pkg.kinds import thing_kind_t", "thing_kind_t"),
        ("from pkg.kinds import thing_kind_t as local", "local"),
        ("import pkg.kinds as kinds", "kinds.thing_kind_t"),
        ("from pkg import kinds", "kinds.thing_kind_t"),
        ("import pkg.kinds", "pkg.kinds.thing_kind_t"),
    ],
)
def test_remap_imports_annotations_and_defaults(import_line, reference):
    result = process(
        f"{import_line}\ndef f(x: {reference} = {reference}.SMALL) -> {reference}: ..."
    )
    assert result == (
        "from pkg.public import ThingKind\n"
        "def f(x: ThingKind=ThingKind.SMALL) -> ThingKind: ..."
    )


def test_plain_target_import_without_trimming():
    result = process(
        "from pkg.kinds import thing_kind_t as old\ndef f(x: old): ...",
        trim_imports=False,
    )
    assert result == "from pkg.public import ThingKind\ndef f(x: ThingKind): ..."


def test_import_without_annotation_is_remapped():
    assert process("from pkg.kinds import thing_kind_t", trim_imports=False) == (
        "from pkg.public import ThingKind"
    )


def test_existing_target_import_is_reused():
    result = process(
        "from pkg.public import ThingKind\n"
        "from pkg.kinds import thing_kind_t\n"
        "def f(x: thing_kind_t) -> ThingKind: ..."
    )
    assert (
        result
        == "from pkg.public import ThingKind\ndef f(x: ThingKind) -> ThingKind: ..."
    )


def test_existing_target_alias_does_not_alias_the_new_import():
    result = process(
        "from pkg.public import ThingKind as Public\n"
        "from pkg.kinds import thing_kind_t\n"
        "def f(x: thing_kind_t) -> Public: ..."
    )
    assert "from pkg.public import ThingKind\n" in result
    assert "def f(x: ThingKind) -> Public: ..." in result


def test_multiple_sources_share_one_target_import():
    result = process(
        "from pkg.kinds import thing_kind_t, other_kind\n"
        "def f(x: thing_kind_t) -> other_kind: ...",
        remaps={SOURCE: TARGET, "pkg.kinds.other_kind": TARGET},
    )
    assert (
        result
        == "from pkg.public import ThingKind\ndef f(x: ThingKind) -> ThingKind: ..."
    )


def test_longest_symbol_match_and_attribute_suffix():
    result = process(
        "from pkg.kinds import thing_kind_t\n"
        "def f(x: thing_kind_t=thing_kind_t.SMALL) -> thing_kind_t: ...",
        remaps={SOURCE: TARGET, SOURCE + ".SMALL": "pkg.defaults.DEFAULT_KIND"},
    )
    assert result == (
        "from pkg.public import ThingKind\n"
        "from pkg.defaults import DEFAULT_KIND\n"
        "def f(x: ThingKind=DEFAULT_KIND) -> ThingKind: ..."
    )


def test_unrelated_imports_and_module_members_are_preserved():
    result = process(
        "import pkg.kinds as kinds\n"
        "def f(x: kinds.thing_kind_t, y: kinds.thing_kind_t_other) -> kinds.Other: ..."
    )
    assert "import pkg.kinds as kinds" in result
    assert (
        "def f(x: ThingKind, y: kinds.thing_kind_t_other) -> kinds.Other: ..." in result
    )


def test_quoted_annotations_are_remapped_but_string_defaults_are_preserved():
    result = process(
        "from pkg.kinds import thing_kind_t\n"
        'def f(x: "thing_kind_t", label: str="thing_kind_t") -> "thing_kind_t": ...'
    )
    assert result == (
        "from pkg.public import ThingKind\n"
        "def f(x: ThingKind, label: str='thing_kind_t') -> ThingKind: ..."
    )


def test_remapping_attributes_preserves_store_targets():
    result = process(
        "from pkg.kinds import thing_kind_t\n"
        "value: thing_kind_t = thing_kind_t.SMALL\n"
        "class Box:\n    kind: thing_kind_t\n"
        "    def get(self) -> thing_kind_t: ..."
    )
    assert "value: ThingKind = ThingKind.SMALL" in result
    assert "kind: ThingKind" in result
    assert "def get(self) -> ThingKind: ..." in result


@pytest.mark.parametrize(
    "binding",
    [
        "class ThingKind: ...",
        "ThingKind: int = 1",
        "def ThingKind(): ...",
        "from other import ThingKind",
        "from pkg.public import ThingKind\nclass ThingKind: ...",
    ],
)
def test_target_collisions_are_clear_errors(binding):
    with pytest.raises(ValueError, match="ThingKind.*already taken"):
        process(
            "from pkg.kinds import thing_kind_t\n"
            + binding
            + "\ndef f(x: thing_kind_t): ..."
        )


def test_two_targets_with_the_same_name_collide():
    with pytest.raises(ValueError, match="ThingKind.*already taken"):
        process(
            "from pkg.kinds import thing_kind_t, other\n"
            "def f(x: thing_kind_t) -> other: ...",
            remaps={SOURCE: TARGET, "pkg.kinds.other": "other.ThingKind"},
        )


def test_same_spelling_can_replace_a_removed_source_import():
    assert (
        process(
            "from pkg.internal import ThingKind\ndef f(x: ThingKind): ...",
            remaps={"pkg.internal.ThingKind": TARGET},
        )
        == "from pkg.public import ThingKind\ndef f(x: ThingKind): ..."
    )


def package(tmp_path):
    pkg = tmp_path / "pkg"
    pkg.mkdir()
    (pkg / "__init__.py").touch()
    return pkg


@pytest.mark.parametrize(
    "filename, relative",
    [
        ("widget.pyx", ".kinds"),
        ("models/widget.pyx", "..kinds"),
        ("models/__init__.pyx", "..kinds"),
    ],
)
def test_relative_imports_use_the_source_package(tmp_path, filename, relative):
    pkg = package(tmp_path)
    source = pkg / filename
    source.parent.mkdir(exist_ok=True)
    if source.parent != pkg:
        (source.parent / "__init__.py").touch()
    source.touch()
    assert (
        process(
            f"from {relative} import thing_kind_t\ndef f(x: thing_kind_t): ...", source
        )
        == "from pkg.public import ThingKind\ndef f(x: ThingKind): ..."
    )


def test_relative_import_needs_path_context():
    with pytest.raises(ValueError, match="source path"):
        process("from .kinds import thing_kind_t\ndef f(x: thing_kind_t): ...")


def test_relative_import_cannot_escape_the_package(tmp_path):
    pkg = package(tmp_path)
    with pytest.raises(ValueError, match="cannot resolve relative import"):
        process("from ...kinds import thing_kind_t", pkg / "widget.pyx")


def test_defining_module_keeps_its_original_names(tmp_path):
    pkg = package(tmp_path)
    code = (
        "from enum import IntEnum\nclass thing_kind_t(IntEnum):\n    SMALL = ...\n"
        "def f(x: thing_kind_t=thing_kind_t.SMALL) -> thing_kind_t: ..."
    )
    result = process(code, pkg / "kinds.pyx")
    assert "class thing_kind_t(IntEnum):" in result
    assert "def f(x: thing_kind_t=thing_kind_t.SMALL) -> thing_kind_t: ..." in result
    assert "pkg.public" not in result


@pytest.mark.parametrize("remaps", [{}, {SOURCE: SOURCE}])
def test_noop_rules_preserve_output(remaps):
    code = "from pkg.kinds import thing_kind_t\ndef f(x: thing_kind_t): ..."
    assert process(code, remaps=remaps) == code


@pytest.mark.parametrize(
    "source,target",
    [
        ("kind", TARGET),
        (SOURCE, "Kind"),
        ("pkg..kind", TARGET),
        (SOURCE, "pkg.class"),
        (SOURCE, "pkg.Kind:Other"),
        (SOURCE, "pkg.Kind()"),
    ],
)
def test_config_rejects_invalid_names(source, target):
    with pytest.raises(ValueError, match="fully qualified Python names"):
        StubgenPyxConfig(import_remaps={source: target})


@pytest.mark.parametrize(
    "value", ["no-colon", "pkg.kind:", ":pkg.Kind", "pkg.kind:pkg.Kind:other"]
)
def test_cli_rejects_invalid_remaps(value):
    with pytest.raises(SystemExit) as error:
        cli._create_parser().parse_args([".", "--import-remap", value])
    assert error.value.code == 2


def test_config_defaults_are_independent():
    first = StubgenPyxConfig()
    first.import_remaps[SOURCE] = TARGET
    assert StubgenPyxConfig().import_remaps == {}


def test_cli_remaps_a_valid_cython_package(tmp_path):
    pkg = package(tmp_path)
    (pkg / "kinds.pxd").write_text(
        "cpdef enum thing_kind_t:\n    SMALL = 0\n    LARGE = 1\ncpdef enum color_t:\n    RED = 0\n"
    )
    (pkg / "kinds.pyx").touch()
    source = pkg / "widget.pyx"
    source.write_text(
        "from .kinds cimport thing_kind_t, color_t\n\n"
        "def make(color_t color, thing_kind_t kind=thing_kind_t.SMALL):\n    return kind\n"
    )
    output = tmp_path / "stubs"
    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "stubgen_pyx",
            str(pkg),
            "--output-dir",
            str(output),
            "--import-remap",
            f"{SOURCE}:{TARGET}",
            "--import-remap",
            "pkg.kinds.color_t:pkg.public.Color",
            "--exclude-attribution",
            "--exclude-docstrings",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr
    assert (output / "widget.pyi").read_text() == (
        "from pkg.public import Color, ThingKind\n\n\ndef make(color: Color, kind: ThingKind=ThingKind.SMALL): ...\n"
    )
    assert "class thing_kind_t(IntEnum):" in (output / "kinds.pyi").read_text()
    assert "ThingKind" not in (output / "kinds.pyi").read_text()
    ast.parse((output / "widget.pyi").read_text())


def test_public_defining_module_does_not_import_itself(tmp_path):
    pkg = package(tmp_path)
    code = "from pkg.kinds import thing_kind_t as ThingKind\n__all__ = ['ThingKind']"
    assert process(code, pkg / "public.pyx") == code


def test_nested_forward_references_preserve_literal_and_annotated_metadata():
    result = process(
        "from pkg.kinds import thing_kind_t\n"
        "from typing import Literal, Annotated\n"
        'def f(x: list["thing_kind_t"], y: Literal["thing_kind_t"]) -> Annotated["thing_kind_t", "thing_kind_t"]: ...'
    )
    assert "from pkg.public import ThingKind" in result
    assert "list[ThingKind]" in result
    assert "Literal['thing_kind_t']" in result
    assert "Annotated[ThingKind, 'thing_kind_t']" in result


def test_unmatched_nested_forward_references_keep_their_spelling():
    code = "from pkg.other import Other\ndef f(x: list['Other']): ..."
    assert process(code, trim_imports=False) == code


def test_positional_config_compatibility():
    config = StubgenPyxConfig(*([True] * 13), ["headers"], True, False)
    assert config.include_dirs == ["headers"]
    assert config.resolve_ctypedef_aliases is True
    assert config.import_remaps == {}


@pytest.mark.parametrize("export", [" as thing_kind_t", "\n__all__ = ['thing_kind_t']"])
def test_preserve_exports(export):
    result = process("from pkg.kinds import thing_kind_t" + export)
    assert "from pkg.public import ThingKind" in result
    assert "thing_kind_t = ThingKind" in result


def test_same_name_reexport():
    assert (
        process(
            "from pkg.internal import ThingKind as ThingKind",
            remaps={"pkg.internal.ThingKind": TARGET},
        )
        == "from pkg.public import ThingKind as ThingKind"
    )


def test_class_shadowing_is_local():
    result = process(
        "from pkg.kinds import thing_kind_t\n"
        "class Box:\n    def before(self, x: thing_kind_t): ...\n    thing_kind_t: int = 1\n    def f(self, x: int = thing_kind_t): ...\n"
        "def g(ThingKind: thing_kind_t): ..."
    )
    assert "def before(self, x: ThingKind)" in result
    assert "def f(self, x: int=thing_kind_t): ..." in result
    assert "def g(ThingKind: ThingKind): ..." in result


def test_target_collision_only_in_affected_class():
    code = "from pkg.kinds import thing_kind_t\nclass Box:\n    ThingKind: int = 1\n"
    assert "def f(x: ThingKind)" in process(code + "def f(x: thing_kind_t): ...")
    with pytest.raises(ValueError, match="ThingKind.*already taken"):
        process(code + "    def f(self, x: thing_kind_t): ...")
