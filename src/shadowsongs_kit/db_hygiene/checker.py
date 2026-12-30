"""Stdlib-only AST linter for PostgreSQL / SQLAlchemy / FastAPI performance hygiene.

Checks:
  DB001  Sync DB call (``repo.*`` / ``session.*``) directly on the event loop inside a
         FastAPI ``async def`` route handler. Offload via ``run_in_threadpool`` /
         ``asyncio.to_thread`` with a per-request session or make the route plain ``def``.
         Suppress with ``# db-hygiene: allow-async-db``.
  DB002  ``aliased(...)`` called inside a function body (not module-level and not under
         ``@functools.cache`` / ``@lru_cache``). Per-call ``aliased(Model)`` clones column
         proxies and busts SQLAlchemy's statement compile cache.
         Suppress with ``# db-hygiene: allow-aliased``.
  DB003  Multi-pass Pydantic validation: ``*.model_validate({**...model_dump()...})``.
         Extract ORM attributes once into a dict helper and validate a single time.
         Suppress with ``# db-hygiene: allow-double-validate``.
  DB004  SQLAlchemy model defines a configured time-window column (default ``ingested_at``)
         without a covering ``Index(...)`` or ``UniqueConstraint(...)`` in ``__table_args__``.
         Suppress with ``# db-hygiene: allow-unindexed``.
  DB005  Direct synchronous factory/session call (e.g. ``session_factory()`` or configured
         ``ClassName(...)()``) inside an ``async def`` function body.
         Suppress with ``# db-hygiene: allow-async-db``.
"""

from __future__ import annotations

import ast
from dataclasses import dataclass
from fnmatch import fnmatch
from pathlib import Path

from shadowsongs_kit.db_hygiene.config import DbHygieneConfig

_CACHE_DECORATORS = frozenset({"cache", "lru_cache"})


@dataclass(frozen=True)
class Violation:
    """A single DB hygiene lint violation."""

    path: Path
    lineno: int
    code: str
    message: str

    def format(self, root: Path | None = None) -> str:
        rel = (
            self.path.relative_to(root)
            if root and self.path.is_relative_to(root)
            else self.path
        )
        return f"{rel}:{self.lineno}: {self.code} {self.message}"


def _has_marker(lines: list[str], lineno: int, marker: str) -> bool:
    if 1 <= lineno <= len(lines):
        return marker in lines[lineno - 1]
    return False


def _decorator_is_cache(dec: ast.expr) -> bool:
    target = dec.func if isinstance(dec, ast.Call) else dec
    if isinstance(target, ast.Name):
        return target.id in _CACHE_DECORATORS
    if isinstance(target, ast.Attribute):
        return target.attr in _CACHE_DECORATORS
    return False


def _decorator_is_fastapi_route(dec: ast.expr, methods: frozenset[str]) -> bool:
    return (
        isinstance(dec, ast.Call)
        and isinstance(dec.func, ast.Attribute)
        and dec.func.attr in methods
    )


def _check_async_route_db(
    path: Path, node: ast.AsyncFunctionDef, lines: list[str], cfg: DbHygieneConfig
) -> list[Violation]:
    if "DB001" in cfg.ignore_codes or _has_marker(
        lines, node.lineno, "db-hygiene: allow-async-db"
    ):
        return []
    violations: list[Violation] = []

    def _visit(cur: ast.AST) -> None:
        if cur is not node and isinstance(cur, (ast.FunctionDef, ast.AsyncFunctionDef)):
            return
        if (
            isinstance(cur, ast.Call)
            and isinstance(cur.func, ast.Attribute)
            and isinstance(cur.func.value, ast.Name)
            and cur.func.value.id in cfg.async_db_receivers
            and not _has_marker(lines, cur.lineno, "db-hygiene: allow-async-db")
        ):
            violations.append(
                Violation(
                    path=path,
                    lineno=cur.lineno,
                    code="DB001",
                    message=(
                        f"sync DB call `{cur.func.value.id}.{cur.func.attr}()` directly inside "
                        f"async route `{node.name}()`; offload via run_in_threadpool or use plain def"
                    ),
                )
            )
        for child in ast.iter_child_nodes(cur):
            _visit(child)

    _visit(node)
    return violations


def _check_per_call_aliased(
    path: Path,
    node: ast.FunctionDef | ast.AsyncFunctionDef,
    lines: list[str],
    cfg: DbHygieneConfig,
) -> list[Violation]:
    if "DB002" in cfg.ignore_codes:
        return []
    if any(_decorator_is_cache(d) for d in node.decorator_list):
        return []
    if _has_marker(lines, node.lineno, "db-hygiene: allow-aliased"):
        return []
    violations: list[Violation] = []

    def _visit(cur: ast.AST) -> None:
        if cur is not node and isinstance(cur, (ast.FunctionDef, ast.AsyncFunctionDef)):
            return
        if (
            isinstance(cur, ast.Call)
            and isinstance(cur.func, ast.Name)
            and cur.func.id == "aliased"
            and not _has_marker(lines, cur.lineno, "db-hygiene: allow-aliased")
        ):
            violations.append(
                Violation(
                    path=path,
                    lineno=cur.lineno,
                    code="DB002",
                    message=(
                        f"`aliased(...)` called inside `{node.name}()`; hoist to module-level "
                        "`aliased(Model, name=...)` to avoid per-call proxy cloning & compile-cache misses"
                    ),
                )
            )
        for child in ast.iter_child_nodes(cur):
            _visit(child)

    _visit(node)
    return violations


def _check_double_validate(
    path: Path, tree: ast.Module, lines: list[str], cfg: DbHygieneConfig
) -> list[Violation]:
    if "DB003" in cfg.ignore_codes:
        return []
    violations: list[Violation] = []
    for node in ast.walk(tree):
        if (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and node.func.attr == "model_validate"
            and not _has_marker(lines, node.lineno, "db-hygiene: allow-double-validate")
        ):
            for child in ast.walk(node):
                if (
                    isinstance(child, ast.Call)
                    and isinstance(child.func, ast.Attribute)
                    and child.func.attr == "model_dump"
                    and not _has_marker(
                        lines, child.lineno, "db-hygiene: allow-double-validate"
                    )
                ):
                    violations.append(
                        Violation(
                            path=path,
                            lineno=node.lineno,
                            code="DB003",
                            message=(
                                "`model_validate(...)` wraps a `model_dump()` call; extract fields "
                                "directly and validate once"
                            ),
                        )
                    )
                    break
    return violations


def _check_async_sync_callables(
    path: Path, node: ast.AsyncFunctionDef, lines: list[str], cfg: DbHygieneConfig
) -> list[Violation]:
    if "DB005" in cfg.ignore_codes or _has_marker(
        lines, node.lineno, "db-hygiene: allow-async-db"
    ):
        return []
    violations: list[Violation] = []

    def _visit(cur: ast.AST) -> None:
        if cur is not node and isinstance(cur, (ast.FunctionDef, ast.AsyncFunctionDef)):
            return
        if isinstance(cur, ast.Call) and not _has_marker(
            lines, cur.lineno, "db-hygiene: allow-async-db"
        ):
            called_name: str | None = None
            if (
                isinstance(cur.func, ast.Name)
                and cur.func.id in cfg.async_sync_callables
            ):
                called_name = f"{cur.func.id}()"
            elif (
                isinstance(cur.func, ast.Call)
                and isinstance(cur.func.func, ast.Name)
                and cur.func.func.id in cfg.async_sync_factory_calls
            ):
                called_name = f"{cur.func.func.id}(...)()"
            if called_name is not None:
                violations.append(
                    Violation(
                        path=path,
                        lineno=cur.lineno,
                        code="DB005",
                        message=(
                            f"sync DB call `{called_name}` directly inside async function "
                            f"`{node.name}()`; offload via asyncio.to_thread or run_in_threadpool"
                        ),
                    )
                )
        for child in ast.iter_child_nodes(cur):
            _visit(child)

    _visit(node)
    return violations


def _indexed_columns_from_table_args(cls_node: ast.ClassDef) -> set[str]:
    indexed: set[str] = set()
    for stmt in cls_node.body:
        if isinstance(stmt, ast.Assign) and any(
            isinstance(t, ast.Name) and t.id == "__table_args__" for t in stmt.targets
        ):
            for sub in ast.walk(stmt.value):
                if (
                    isinstance(sub, ast.Call)
                    and isinstance(sub.func, ast.Name)
                    and sub.func.id in {"Index", "UniqueConstraint"}
                ):
                    col_args = sub.args[1:] if sub.func.id == "Index" else sub.args
                    for arg in col_args:
                        if isinstance(arg, ast.Constant) and isinstance(arg.value, str):
                            indexed.add(arg.value)
    return indexed


def _check_model_time_indexes(
    path: Path, tree: ast.Module, lines: list[str], cfg: DbHygieneConfig
) -> list[Violation]:
    if "DB004" in cfg.ignore_codes or not cfg.index_required_time_columns:
        return []
    violations: list[Violation] = []
    for node in tree.body:
        if not isinstance(node, ast.ClassDef):
            continue
        if not any(
            isinstance(stmt, ast.Assign)
            and any(
                isinstance(t, ast.Name) and t.id == "__tablename__"
                for t in stmt.targets
            )
            for stmt in node.body
        ):
            continue
        if _has_marker(lines, node.lineno, "db-hygiene: allow-unindexed"):
            continue
        indexed = _indexed_columns_from_table_args(node)
        for stmt in node.body:
            if (
                isinstance(stmt, ast.AnnAssign)
                and isinstance(stmt.target, ast.Name)
                and stmt.target.id in cfg.index_required_time_columns
                and stmt.target.id not in indexed
                and not _has_marker(lines, stmt.lineno, "db-hygiene: allow-unindexed")
            ):
                violations.append(
                    Violation(
                        path=path,
                        lineno=stmt.lineno,
                        code="DB004",
                        message=(
                            f"model `{node.name}` defines time-window column `{stmt.target.id}` "
                            "without an Index in `__table_args__`"
                        ),
                    )
                )
    return violations


def check_source(
    source: str, path: Path, config: DbHygieneConfig | None = None
) -> list[Violation]:
    """Inspect a single Python source string and return all DB hygiene violations."""
    cfg = config or DbHygieneConfig()
    has_async = "async def " in source
    check_async_db = (
        "DB001" not in cfg.ignore_codes
        and has_async
        and any(f".{m}(" in source for m in cfg.async_route_methods)
    )
    check_async_sync = (
        "DB005" not in cfg.ignore_codes
        and has_async
        and (
            any(f"{name}(" in source for name in cfg.async_sync_callables)
            or any(f"{name}(" in source for name in cfg.async_sync_factory_calls)
        )
    )
    check_aliased = "DB002" not in cfg.ignore_codes and "aliased(" in source
    check_double_val = (
        "DB003" not in cfg.ignore_codes
        and "model_validate" in source
        and "model_dump" in source
    )
    check_time_idx = (
        "DB004" not in cfg.ignore_codes
        and "__tablename__" in source
        and any(col in source for col in cfg.index_required_time_columns)
    )
    if not (
        check_async_db
        or check_async_sync
        or check_aliased
        or check_double_val
        or check_time_idx
    ):
        return []

    lines = source.splitlines()
    tree = ast.parse(source, filename=str(path))
    violations: list[Violation] = []

    if check_async_db or check_async_sync or check_aliased:
        for node in ast.walk(tree):
            if isinstance(node, ast.AsyncFunctionDef):
                if check_async_db and any(
                    _decorator_is_fastapi_route(d, cfg.async_route_methods)
                    for d in node.decorator_list
                ):
                    violations.extend(_check_async_route_db(path, node, lines, cfg))
                if check_async_sync:
                    violations.extend(
                        _check_async_sync_callables(path, node, lines, cfg)
                    )
                if check_aliased:
                    violations.extend(_check_per_call_aliased(path, node, lines, cfg))
            elif check_aliased and isinstance(node, ast.FunctionDef):
                violations.extend(_check_per_call_aliased(path, node, lines, cfg))

    if check_double_val:
        violations.extend(_check_double_validate(path, tree, lines, cfg))
    if check_time_idx:
        violations.extend(_check_model_time_indexes(path, tree, lines, cfg))
    violations.sort(key=lambda v: (v.lineno, v.code))
    return violations


def _is_excluded(path: Path, root: Path, patterns: tuple[str, ...]) -> bool:
    if not patterns:
        return False
    rel = (
        path.relative_to(root).as_posix()
        if path.is_relative_to(root)
        else path.as_posix()
    )
    return any(fnmatch(rel, pat) or fnmatch(path.name, pat) for pat in patterns)


def check_paths(
    paths: list[Path],
    config: DbHygieneConfig | None = None,
    *,
    root: Path | None = None,
) -> list[Violation]:
    """Check all Python files under *paths* and return sorted violations."""
    cfg = config or DbHygieneConfig()
    base = (root or Path.cwd()).resolve()
    violations: list[Violation] = []
    files: list[Path] = []
    for raw in paths:
        resolved = raw.resolve()
        if resolved.is_dir():
            files.extend(sorted(resolved.rglob("*.py")))
        elif resolved.suffix == ".py" and resolved.is_file():
            files.append(resolved)
    for file_path in files:
        if _is_excluded(file_path, base, cfg.exclude):
            continue
        violations.extend(
            check_source(file_path.read_text(encoding="utf-8"), file_path, cfg)
        )
    return violations
