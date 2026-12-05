import sys

from .parser import build_top_level_parser

build_top_level_parser().parse_known_args(sys.argv[1:])

from .cli import main  # noqa: E402

raise SystemExit(main())
