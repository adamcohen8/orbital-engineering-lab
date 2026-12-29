"""Read-only discovery commands shared by source and installed clients."""

import argparse
import json


def dispatch(opener, *, development=False, changes=None, check_installed=None):
    parser = argparse.ArgumentParser(description=__doc__)
    cmds = parser.add_subparsers(dest="command", required=True)
    names = ["coverage", "search", "explain", "consumers", "path", "why", "impact", "explore", "compose", "preflight"]
    if development:
        names.extend(["check", "build"])
    for name in names:
        sub = cmds.add_parser(name)
        if name not in {"build", "check"}:
            sub.add_argument("--active-tools", help="Comma-separated MCP tool IDs in this session. Empty hides all.")
        if name in {"search", "explain", "consumers", "path", "why", "impact", "preflight"}:
            sub.add_argument("key")
        if name == "compose":
            sub.add_argument("keys", nargs="+", help="Unordered capability IDs to compare")
        if name == "preflight":
            sub.add_argument("--limit", type=int, default=5, choices=range(1, 11))
        if name == "explore":
            sub.add_argument("output")
            sub.add_argument("--compare")
        if name == "check":
            sub.add_argument("--changed", action="store_true", help="Compare current worktree to HEAD")
        if name == "impact":
            sub.add_argument("--depth", type=int, default=3)
        if name == "search":
            sub.add_argument("--limit", type=int, default=5, choices=range(1, 21))
        if name == "path":
            sub.add_argument("target")
        if name == "explain":
            sub.add_argument("--offset", type=int, default=0)
        if name == "why":
            sub.add_argument("--property", default="product_activation_required")
    args = parser.parse_args()
    if getattr(args, "compare", None) and args.active_tools is not None:
        parser.error("Compare complete snapshots separately from session-filtered discovery.")
    cmd = args.command
    changed = getattr(args, "changed", False)
    full = cmd in {"check", "build"} and not changed
    diagnostics = cmd in {"coverage", "check", "build"}
    index = opener(rebuild=full, full=full, diagnostics=diagnostics) if development else opener()
    try:
        if getattr(args, "active_tools", None) is not None:
            filtered = index.with_active_tools(t.strip() for t in args.active_tools.split(",") if t.strip())
            index.db.close()
            index = filtered
        if cmd == "check" and check_installed:
            index.findings.extend(check_installed(index))
        if changed:
            result = changes(index)
        elif diagnostics:
            result = dict(coverage=index.coverage, findings=index.findings)
        elif cmd == "explore":
            from .explorer import write

            result = write(index, args.output, args.compare)
        elif cmd == "compose":
            result = index.compose(args.keys)
        elif cmd == "preflight":
            result = index.preflight(args.key, args.limit)
        elif cmd == "impact":
            result = index.impact(args.key, args.depth)
        elif cmd == "search":
            result = index.search(args.key, args.limit)
        elif cmd == "explain":
            result = index.explain(args.key, max(0, args.offset))
        elif cmd == "path":
            result = index.path(args.key, args.target)
        elif cmd == "why":
            result = index.why(args.key, args.property)
        else:
            result = index.consumers(args.key)
        print(
            json.dumps(
                dict(
                    revision=index.identity["revision"],
                    snapshot=index.digest,
                    audience=index.identity["audience"],
                    discovery_only=True,
                    result=result,
                ),
                indent=2,
            )
        )
        return int(bool(index.findings))
    finally:
        index.db.close()
