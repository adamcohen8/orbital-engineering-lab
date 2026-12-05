from __future__ import annotations

from contextlib import redirect_stdout
from io import StringIO

from sim.installation.cli import _build_parser
from sim.installation.parser import build_top_level_parser


def _help(parser) -> str:
    output = StringIO()
    with redirect_stdout(output):
        parser.print_help()
    return output.getvalue()


def test_fast_top_level_parser_matches_full_launcher_help() -> None:
    full = _build_parser()
    fast = build_top_level_parser()
    full.prog = fast.prog = "__main__.py"

    assert _help(fast) == _help(full)


def test_fast_parser_leaves_downstream_arguments_for_full_parser() -> None:
    parser = build_top_level_parser()

    parsed, unknown = parser.parse_known_args(["sim", "--help"])

    assert parsed.command == "sim"
    assert parsed.arguments == []
    assert unknown == ["--help"]
