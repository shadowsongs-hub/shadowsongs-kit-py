"""CLI entry point for ``ss-db-hygiene``."""

from __future__ import annotations

import argparse
import dataclasses
import sys
from collections.abc import Sequence
from pathlib import Path

from shadowsongs_kit.db_hygiene.checker import check_paths
from shadowsongs_kit.db_hygiene.config import load_config


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="ss-db-hygiene",
        description="Stdlib-only AST lint for PostgreSQL / SQLAlchemy / FastAPI performance hygiene.",
    )
    parser.add_argument(
        "paths",
        nargs="*",
        help="Files or directories to check (defaults to ./src if present, else current directory).",
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=None,
        help="Explicit pyproject.toml path (default: auto-discover nearest pyproject.toml).",
    )
    parser.add_argument(
        "--ignore",
        action="append",
        default=[],
        metavar="CODE",
        help="Rule code to ignore (e.g. --ignore DB004). May be repeated.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)

    cwd = Path.cwd().resolve()
    if args.paths:
        targets = [Path(p) for p in args.paths]
    elif (cwd / "src").is_dir():
        targets = [cwd / "src"]
    else:
        targets = [cwd]

    cfg = load_config(args.config, start_dir=cwd)
    if args.ignore:
        cfg = dataclasses.replace(
            cfg,
            ignore_codes=cfg.ignore_codes | frozenset(c.upper() for c in args.ignore),
        )

    violations = check_paths(targets, cfg, root=cwd)
    if violations:
        for v in violations:
            print(v.format(cwd), file=sys.stderr)
        print(f"ss-db-hygiene: {len(violations)} violation(s) found.", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
