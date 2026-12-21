"""Tests for CLI module."""

from __future__ import annotations

import logging
import sys
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

from stubgen_pyx import cli


class TestCreateParser:
    """Test the argument parser creation."""

    def test_parser_creation(self):
        """Test that parser is created successfully."""
        parser = cli._create_parser()
        assert parser is not None

    def test_parser_with_version(self):
        """Test parser with --version flag."""
        parser = cli._create_parser()
        with pytest.raises(SystemExit) as exc_info:
            parser.parse_args(["--version"])
        assert exc_info.value.code == 0

    def test_parser_with_directory_argument(self):
        """Test parser with directory argument."""
        parser = cli._create_parser()
        args = parser.parse_args(["."])
        assert args.dir == "."

    def test_parser_with_file_pattern(self):
        """Test parser with --file pattern."""
        parser = cli._create_parser()
        args = parser.parse_args([".", "--file", "**/*.pyx"])
        assert args.file == "**/*.pyx"

    def test_parser_with_output_dir(self):
        """Test parser with --output-dir."""
        parser = cli._create_parser()
        args = parser.parse_args([".", "--output-dir", "stubs/"])
        assert args.output_dir == Path("stubs/")

    def test_parser_with_output_file(self):
        """Test parser with --output-file."""
        parser = cli._create_parser()
        args = parser.parse_args([".", "--output-file", "stubs/output.pyi"])
        assert args.output_file == Path("stubs/output.pyi")

    def test_parser_with_verbose_flag(self):
        """Test parser with --verbose flag."""
        parser = cli._create_parser()
        args = parser.parse_args([".", "-v"])
        assert args.verbose is True

    def test_parser_with_dry_run_flag(self):
        """Test parser with --dry-run flag."""
        parser = cli._create_parser()
        args = parser.parse_args([".", "--dry-run"])
        assert args.dry_run is True

    def test_parser_with_no_sort_imports(self):
        """Test parser with --no-sort-imports flag."""
        parser = cli._create_parser()
        args = parser.parse_args([".", "--no-sort-imports"])
        assert args.no_sort_imports is True

    def test_parser_with_no_trim_imports(self):
        """Test parser with --no-trim-imports flag."""
        parser = cli._create_parser()
        args = parser.parse_args([".", "--no-trim-imports"])
        assert args.no_trim_imports is True

    def test_parser_with_no_normalize_names(self):
        """Test parser with --no-normalize-names flag."""
        parser = cli._create_parser()
        args = parser.parse_args([".", "--no-normalize-names"])
        assert args.no_normalize_names is True

    def test_parser_with_no_pxd_to_stubs(self):
        """Test parser with --no-pxd-to-stubs flag."""
        parser = cli._create_parser()
        args = parser.parse_args([".", "--no-pxd-to-stubs"])
        assert args.no_pxd_to_stubs is True

    def test_parser_with_no_canonicalize_import_aliases(self):
        """Test parser with --no-canonicalize-import-aliases flag."""
        parser = cli._create_parser()
        args = parser.parse_args([".", "--no-canonicalize-import-aliases"])
        assert args.no_canonicalize_import_aliases is True

    def test_parser_with_no_deduplicate_imports(self):
        """Test parser with --no-deduplicate-imports flag."""
        parser = cli._create_parser()
        args = parser.parse_args([".", "--no-deduplicate-imports"])
        assert args.no_deduplicate_imports is True

    def test_parser_with_no_fix_scalar_defaults(self):
        """Test parser with --no-fix-scalar-defaults flag."""
        parser = cli._create_parser()
        args = parser.parse_args([".", "--no-fix-scalar-defaults"])
        assert args.no_fix_scalar_defaults is True

    def test_parser_with_exclude_attribution(self):
        """Test parser with --exclude-attribution flag."""
        parser = cli._create_parser()
        args = parser.parse_args([".", "--exclude-attribution"])
        assert args.exclude_attribution is True

    def test_parser_with_continue_on_error(self):
        """Test parser with --continue-on-error flag."""
        parser = cli._create_parser()
        args = parser.parse_args([".", "--continue-on-error"])
        assert args.continue_on_error is True

    def test_parser_with_include_private(self):
        """Test parser with --include-private flag."""
        parser = cli._create_parser()
        args = parser.parse_args([".", "--include-private"])
        assert args.include_private is True

    def test_parser_with_symbol_overrides(self):
        parser = cli._create_parser()
        args = parser.parse_args([".", "--symbol-overrides", "overrides.toml"])
        assert args.symbol_overrides == Path("overrides.toml")

    def test_parser_with_resolve_ctypedef_aliases(self):
        """Test parser with --resolve-ctypedef-aliases flag."""
        parser = cli._create_parser()
        args = parser.parse_args([".", "--resolve-ctypedef-aliases"])
        assert args.resolve_ctypedef_aliases is True

    def test_parser_resolve_ctypedef_aliases_defaults_false(self):
        parser = cli._create_parser()
        args = parser.parse_args(["."])
        assert args.resolve_ctypedef_aliases is False

    def test_parser_with_include_dir(self):
        """Test parser with --include-dir flag accepting multiple paths."""
        parser = cli._create_parser()
        args = parser.parse_args([".", "--include-dir", "/some/path", "/other/path"])
        assert args.include_dir == ["/some/path", "/other/path"]

    def test_parser_include_dir_defaults_none(self):
        parser = cli._create_parser()
        args = parser.parse_args(["."])
        assert args.include_dir is None

    def test_parser_with_replace_defaults_with_ellipsis(self):
        parser = cli._create_parser()
        args = parser.parse_args([".", "--replace-defaults-with-ellipsis"])
        assert args.replace_defaults_with_ellipsis is True

    def test_parser_replace_defaults_with_ellipsis_defaults_false(self):
        parser = cli._create_parser()
        args = parser.parse_args(["."])
        assert args.replace_defaults_with_ellipsis is False

    def test_parser_default_directory(self):
        """Test parser with default directory."""
        parser = cli._create_parser()
        args = parser.parse_args([])
        assert args.dir == "."

    def test_parser_all_flags_combined_1(self):
        """Test parser with multiple flags."""
        parser = cli._create_parser()
        args = parser.parse_args(
            [
                "src/",
                "--file",
                "**/*.pyx",
                "--output-dir",
                "stubs/",
                "-v",
                "--dry-run",
                "--no-sort-imports",
                "--no-trim-imports",
                "--continue-on-error",
            ]
        )
        assert args.dir == "src/"
        assert args.file == "**/*.pyx"
        assert args.output_dir == Path("stubs/")
        assert args.verbose is True
        assert args.dry_run is True
        assert args.no_sort_imports is True
        assert args.no_trim_imports is True
        assert args.continue_on_error is True

    def test_parser_all_flags_combined_2(self):
        """Test parser with multiple flags."""
        parser = cli._create_parser()
        args = parser.parse_args(
            [
                "src/",
                "--file",
                "**/*.pyx",
                "--output-file",
                "stubs/output.pyi",
                "-v",
                "--dry-run",
                "--no-sort-imports",
                "--no-trim-imports",
                "--continue-on-error",
            ]
        )
        assert args.dir == "src/"
        assert args.file == "**/*.pyx"
        assert args.output_dir is None
        assert args.output_file == Path("stubs/output.pyi")
        assert args.verbose is True
        assert args.dry_run is True
        assert args.no_sort_imports is True
        assert args.no_trim_imports is True
        assert args.continue_on_error is True


class TestMain:
    """Test the main function."""

    @patch("stubgen_pyx.cli.logging.basicConfig")
    @patch("stubgen_pyx.cli.load_symbol_overrides")
    def test_main_rejects_malformed_override_shapes(
        self, mock_load_overrides, mock_logging
    ):
        """Malformed TOML shapes are reported as CLI errors, not tracebacks."""
        mock_load_overrides.side_effect = TypeError("must define string module_root")

        with (
            patch.object(
                sys,
                "argv",
                ["stubgen-pyx", ".", "--symbol-overrides", "overrides.toml"],
            ),
            pytest.raises(SystemExit) as exc_info,
        ):
            cli.main()

        assert exc_info.value.code == 1
        mock_logging.assert_called_once()

    @patch("stubgen_pyx.cli.StubgenPyx")
    @patch("stubgen_pyx.cli.logging.basicConfig")
    def test_main_basic_success(self, mock_logging, mock_stubgen_class):
        """Test main function with basic successful conversion."""
        mock_stubgen = MagicMock()
        mock_stubgen_class.return_value = mock_stubgen
        mock_result = MagicMock()
        mock_result.success = True
        mock_stubgen.resolve_glob.return_value = [Path("test.pyx")]
        mock_stubgen.convert_multiple_files.return_value = [mock_result]

        with patch.object(sys, "argv", ["stubgen-pyx", "."]):
            with pytest.raises(SystemExit) as exc_info:
                cli.main()
            assert exc_info.value.code == 0

    @patch("stubgen_pyx.cli.StubgenPyx")
    @patch("stubgen_pyx.cli.logging.basicConfig")
    def test_main_with_verbose_logging(self, mock_logging, mock_stubgen_class):
        """Test main function with verbose logging."""
        mock_stubgen = MagicMock()
        mock_stubgen_class.return_value = mock_stubgen
        mock_result = MagicMock()
        mock_result.success = True
        mock_stubgen.resolve_glob.return_value = [Path("test.pyx")]
        mock_stubgen.convert_multiple_files.return_value = [mock_result]

        with patch.object(sys, "argv", ["stubgen-pyx", ".", "-v"]):
            with pytest.raises(SystemExit) as exc_info:
                cli.main()
            assert exc_info.value.code == 0
            # Verify DEBUG logging was configured
            call_args = mock_logging.call_args
            assert call_args[1]["level"] == logging.DEBUG

    @patch("stubgen_pyx.cli.StubgenPyx")
    @patch("stubgen_pyx.cli.logging.basicConfig")
    def test_main_with_output_dir_creation(self, mock_logging, mock_stubgen_class):
        """Test main function creates output directory if needed."""
        import tempfile

        mock_stubgen = MagicMock()
        mock_stubgen_class.return_value = mock_stubgen
        mock_result = MagicMock()
        mock_result.success = True
        mock_stubgen.resolve_glob.return_value = [Path("test.pyx")]
        mock_stubgen.convert_multiple_files.return_value = [mock_result]

        with tempfile.TemporaryDirectory() as tmpdir:
            output_dir = Path(tmpdir) / "new_stubs"
            with patch.object(
                sys,
                "argv",
                ["stubgen-pyx", ".", "--output-dir", str(output_dir)],
            ):
                with pytest.raises(SystemExit) as exc_info:
                    cli.main()
                assert exc_info.value.code == 0
                assert output_dir.exists()

    @patch("stubgen_pyx.cli.StubgenPyx")
    @patch("stubgen_pyx.cli.logging.basicConfig")
    def test_main_with_dry_run(self, mock_logging, mock_stubgen_class):
        """Test main function with dry-run mode."""
        mock_stubgen = MagicMock()
        mock_stubgen_class.return_value = mock_stubgen
        mock_result = MagicMock()
        mock_result.success = True
        mock_stubgen.resolve_glob.return_value = [Path("test.pyx")]
        mock_stubgen.convert_multiple_files.return_value = [mock_result]

        with patch.object(sys, "argv", ["stubgen-pyx", ".", "--dry-run"]):
            with pytest.raises(SystemExit) as exc_info:
                cli.main()
            assert exc_info.value.code == 0

    @patch("stubgen_pyx.cli.StubgenPyx")
    @patch("stubgen_pyx.cli.logging.basicConfig")
    def test_main_with_failed_conversions(self, mock_logging, mock_stubgen_class):
        """Test main function when conversions fail."""
        mock_stubgen = MagicMock()
        mock_stubgen_class.return_value = mock_stubgen
        mock_result = MagicMock()
        mock_result.success = False
        mock_stubgen.resolve_glob.return_value = [Path("test.pyx")]
        mock_stubgen.resolve_glob.return_value = [Path("test.pyx")]
        mock_stubgen.convert_multiple_files.return_value = [mock_result]

        with patch.object(sys, "argv", ["stubgen-pyx", "."]):
            with pytest.raises(SystemExit) as exc_info:
                cli.main()
            assert exc_info.value.code == 1

    @patch("stubgen_pyx.cli.StubgenPyx")
    @patch("stubgen_pyx.cli.logging.basicConfig")
    def test_main_no_files_found(self, mock_logging, mock_stubgen_class):
        """Test main function when no files are found."""
        mock_stubgen = MagicMock()
        mock_stubgen_class.return_value = mock_stubgen
        mock_stubgen.resolve_glob.return_value = []
        mock_stubgen.convert_multiple_files.return_value = []

        with patch.object(sys, "argv", ["stubgen-pyx", "."]):
            with pytest.raises(SystemExit) as exc_info:
                cli.main()
            assert exc_info.value.code == 1

    @patch("stubgen_pyx.cli.StubgenPyx")
    @patch("stubgen_pyx.cli.logging.basicConfig")
    def test_main_mixed_results(self, mock_logging, mock_stubgen_class):
        """Test main function with mixed success/failure results."""
        mock_stubgen = MagicMock()
        mock_stubgen_class.return_value = mock_stubgen
        mock_result1 = MagicMock()
        mock_result1.success = True
        mock_result2 = MagicMock()
        mock_result2.success = False
        mock_stubgen.resolve_glob.return_value = [Path("a.pyx"), Path("b.pyx")]
        mock_stubgen.convert_multiple_files.return_value = [
            mock_result1,
            mock_result2,
        ]

        with patch.object(sys, "argv", ["stubgen-pyx", "."]):
            with pytest.raises(SystemExit) as exc_info:
                cli.main()
            assert exc_info.value.code == 1

    @patch("stubgen_pyx.cli.StubgenPyx")
    @patch("stubgen_pyx.cli.logging.basicConfig")
    def test_main_with_custom_file_pattern(self, mock_logging, mock_stubgen_class):
        """Test main function with custom file pattern."""
        mock_stubgen = MagicMock()
        mock_stubgen_class.return_value = mock_stubgen
        mock_result = MagicMock()
        mock_result.success = True
        mock_stubgen.resolve_glob.return_value = [Path("test.pyx")]
        mock_stubgen.convert_multiple_files.return_value = [mock_result]

        with patch.object(sys, "argv", ["stubgen-pyx", "src/", "--file", "*.pyx"]):
            with pytest.raises(SystemExit) as exc_info:
                cli.main()
            assert exc_info.value.code == 0

    @patch("stubgen_pyx.cli.StubgenPyx")
    @patch("stubgen_pyx.cli.logging.basicConfig")
    def test_main_single_file_mode(self, mock_logging, mock_stubgen_class):
        """Test main function with single input and single output mode."""
        mock_stubgen = MagicMock()
        mock_stubgen_class.return_value = mock_stubgen
        mock_result = MagicMock()
        mock_result.success = True
        mock_stubgen.resolve_glob.return_value = [Path("input.pyx")]
        mock_stubgen.convert_single_file.return_value = mock_result

        with patch.object(
            sys,
            "argv",
            [
                "stubgen-pyx",
                ".",
                "--file",
                "*.pyx",
                "--output-file",
                "out.pyi",
            ],
        ):
            with pytest.raises(SystemExit) as exc_info:
                cli.main()
            assert exc_info.value.code == 0

    @patch("stubgen_pyx.cli.StubgenPyx")
    @patch("stubgen_pyx.cli.logging.basicConfig")
    def test_main_single_file_mode_no_input_files(
        self, mock_logging, mock_stubgen_class
    ):
        """Test main function with zero inputs and single output mode."""
        mock_stubgen = MagicMock()
        mock_stubgen_class.return_value = mock_stubgen
        mock_result = MagicMock()
        mock_result.success = False
        mock_stubgen.resolve_glob.return_value = []
        mock_stubgen.convert_single_file.return_value = mock_result

        with patch.object(
            sys,
            "argv",
            [
                "stubgen-pyx",
                ".",
                "--file",
                "*.pyx",
                "--output-file",
                "out.pyi",
            ],
        ):
            with pytest.raises(SystemExit) as exc_info:
                cli.main()
            assert exc_info.value.code == 1

    @patch("stubgen_pyx.cli.StubgenPyx")
    @patch("stubgen_pyx.cli.logging.basicConfig")
    def test_main_single_file_mode_too_many_input_files(
        self, mock_logging, mock_stubgen_class
    ):
        """Test main function with multiple inputs and single output mode."""
        mock_stubgen = MagicMock()
        mock_stubgen_class.return_value = mock_stubgen
        mock_result = MagicMock()
        mock_result.success = False
        mock_stubgen.resolve_glob.return_value = [
            Path("input1.pyx"),
            Path("input2.pyx"),
        ]
        mock_stubgen.convert_single_file.return_value = mock_result

        with patch.object(
            sys,
            "argv",
            [
                "stubgen-pyx",
                ".",
                "--file",
                "*.pyx",
                "--output-file",
                "out.pyi",
            ],
        ):
            with pytest.raises(SystemExit) as exc_info:
                cli.main()
            assert exc_info.value.code == 1

    @patch("stubgen_pyx.cli.StubgenPyx")
    @patch("stubgen_pyx.cli.logging.basicConfig")
    def test_main_output_dir_and_output_file(self, mock_logging, mock_stubgen_class):
        """Test main function with output dir and output file."""
        mock_stubgen = MagicMock()
        mock_stubgen_class.return_value = mock_stubgen
        mock_result = MagicMock()
        mock_result.success = False
        mock_stubgen.resolve_glob.return_value = [
            Path("input1.pyx"),
            Path("input2.pyx"),
        ]
        mock_stubgen.convert_single_file.return_value = mock_result

        with patch.object(
            sys,
            "argv",
            [
                "stubgen-pyx",
                ".",
                "--output-dir",
                "out",
                "--output-file",
                "out.pyi",
            ],
        ):
            with pytest.raises(SystemExit) as exc_info:
                cli.main()
            assert exc_info.value.code == 1
