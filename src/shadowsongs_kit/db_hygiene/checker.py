"""Stdlib-only AST linter for PostgreSQL / SQLAlchemy / FastAPI performance hygiene.

Checks:
  DB001  Sync DB access directly on the event loop inside a FastAPI ``async def`` route
         handler: a direct DB call on a handle chain (``repo.session.scalars(...)``),
         a DB handle (``repo``, ``session``, ``read_repo``, ``<handle>.session``) passed to
         a helper, a shared handle passed to or captured by a worker callable
         (``run_in_threadpool``, ``to_thread``, ``run_sync``, ``run_in_executor``,
         ``units.run``), or a nested function / assigned lambda the handler invokes on the
         event loop. Worker units that own their session, factory use inside workers,
         introspection builtins, and plain-typed handler parameters (``repo: str``) are
         accepted. Suppress one reported line with ``# db-hygiene: allow-async-db -- <reason>``.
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
import io
import tokenize
from collections.abc import Mapping
from dataclasses import dataclass
from fnmatch import fnmatch
from pathlib import Path
from types import MappingProxyType

from shadowsongs_kit.db_hygiene.config import DbHygieneConfig

_CACHE_DECORATORS = frozenset({"cache", "lru_cache"})
_ASYNC_DB_MARKER = "db-hygiene: allow-async-db"
_INTROSPECTION_BUILTINS = frozenset(
    {"isinstance", "type", "getattr", "hasattr", "callable", "id"}
)
_WORKER_CALL_NAMES = frozenset(
    {"run_in_threadpool", "to_thread", "run_sync", "run_in_executor"}
)
_WORKER_ATTR_CALLS = frozenset(
    {"run_in_threadpool", "to_thread", "run_sync", "run_in_executor"}
)
_PLAIN_PARAM_TYPES = frozenset(
    {"str", "int", "float", "bool", "bytes", "UUID", "datetime", "None"}
)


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


def _chain_names(expr: ast.expr) -> tuple[str | None, list[str]]:
    attrs: list[str] = []
    cur = expr
    while isinstance(cur, ast.Attribute):
        attrs.append(cur.attr)
        cur = cur.value
    attrs.reverse()
    if isinstance(cur, ast.Name):
        return cur.id, attrs
    return None, attrs


def _dotted_name(expr: ast.expr) -> str:
    root, attrs = _chain_names(expr)
    if root is None:
        return ast.unparse(expr)
    return ".".join([root, *attrs])


def _is_handle(expr: ast.expr, handles: frozenset[str] | set[str]) -> bool:
    if isinstance(expr, ast.Name):
        return expr.id in handles
    if isinstance(expr, ast.Attribute):
        root, attrs = _chain_names(expr)
        return root in handles and bool(attrs) and attrs[-1] == "session"
    return False


def _is_direct_db_call(call: ast.Call, handles: frozenset[str] | set[str]) -> bool:
    if not isinstance(call.func, ast.Attribute):
        return False
    root, attrs = _chain_names(call.func)
    return root in handles and bool(attrs)


def _is_introspection_builtin(func: ast.expr) -> bool:
    if isinstance(func, ast.Name):
        return func.id in _INTROSPECTION_BUILTINS
    if isinstance(func, ast.Attribute):
        _root, attrs = _chain_names(func)
        return bool(attrs) and attrs[-1] in _INTROSPECTION_BUILTINS
    return False


def _is_worker_call(call: ast.Call) -> bool:
    func = call.func
    if isinstance(func, ast.Name):
        return func.id in _WORKER_CALL_NAMES
    if isinstance(func, ast.Attribute):
        root, attrs = _chain_names(func)
        if not attrs:
            return False
        if attrs[-1] in _WORKER_ATTR_CALLS:
            return True
        if attrs[-1] == "run":
            return root in {"units", "_units"} or "_units" in attrs[:-1]
    return False


def _call_args(call: ast.Call) -> list[ast.expr]:
    return [*call.args, *(kw.value for kw in call.keywords)]


def _function_args(
    node: ast.FunctionDef | ast.AsyncFunctionDef | ast.Lambda,
) -> list[ast.arg]:
    args = node.args
    result = [*args.posonlyargs, *args.args, *args.kwonlyargs]
    if args.vararg is not None:
        result.append(args.vararg)
    if args.kwarg is not None:
        result.append(args.kwarg)
    return result


def _annotation_is_plain(annotation: ast.expr | None) -> bool:
    if annotation is None:
        return False
    if isinstance(annotation, ast.Constant):
        return annotation.value is None
    if isinstance(annotation, ast.Name):
        return annotation.id in _PLAIN_PARAM_TYPES
    if isinstance(annotation, ast.Attribute):
        return annotation.attr in _PLAIN_PARAM_TYPES
    if isinstance(annotation, ast.BinOp) and isinstance(annotation.op, ast.BitOr):
        return _annotation_is_plain(annotation.left) and _annotation_is_plain(
            annotation.right
        )
    if isinstance(annotation, ast.Subscript):
        base = _dotted_name(annotation.value)
        short = base.rsplit(".", 1)[-1]
        if short == "Annotated":
            if isinstance(annotation.slice, ast.Tuple) and annotation.slice.elts:
                return _annotation_is_plain(annotation.slice.elts[0])
            return _annotation_is_plain(annotation.slice)
        if short == "Optional":
            return _annotation_is_plain(annotation.slice)
        if short == "Union":
            if isinstance(annotation.slice, ast.Tuple):
                return all(_annotation_is_plain(elt) for elt in annotation.slice.elts)
            return _annotation_is_plain(annotation.slice)
    return False


def _handles_for_function(
    node: ast.FunctionDef | ast.AsyncFunctionDef | ast.Lambda,
    base_handles: frozenset[str] | set[str],
) -> set[str]:
    handles = set(base_handles)
    for arg in _function_args(node):
        if arg.arg in handles and _annotation_is_plain(arg.annotation):
            handles.discard(arg.arg)
    return handles


def _comment_tokens(source: str) -> dict[int, str]:
    """Map each line number to the comment token text that starts on that line."""
    comments: dict[int, str] = {}
    try:
        for tok in tokenize.generate_tokens(io.StringIO(source).readline):
            if tok.type == tokenize.COMMENT:
                comments[tok.start[0]] = tok.string
    except (SyntaxError, IndentationError, tokenize.TokenError):
        return {}
    return comments


def _db001_line_marker(comments: dict[int, str], lineno: int) -> str:
    """Return ``exempt``, ``needs-reason`` or ``none`` for DB001's line marker."""
    comment = comments.get(lineno)
    if comment is None:
        return "none"
    idx = comment.find(_ASYNC_DB_MARKER)
    if idx == -1:
        return "none"
    rest = comment[idx + len(_ASYNC_DB_MARKER) :].strip()
    if rest.startswith("--") and rest[2:].strip():
        return "exempt"
    return "needs-reason"


def _assigned_lambda(node: ast.AST) -> tuple[str, ast.Lambda] | None:
    if (
        isinstance(node, ast.Assign)
        and len(node.targets) == 1
        and isinstance(node.targets[0], ast.Name)
        and isinstance(node.value, ast.Lambda)
    ):
        return node.targets[0].id, node.value
    if (
        isinstance(node, ast.AnnAssign)
        and isinstance(node.target, ast.Name)
        and isinstance(node.value, ast.Lambda)
    ):
        return node.target.id, node.value
    return None


def _collect_nested_defs(
    fn_node: ast.FunctionDef | ast.AsyncFunctionDef,
) -> dict[str, ast.FunctionDef | ast.AsyncFunctionDef | ast.Lambda]:
    found: dict[str, ast.FunctionDef | ast.AsyncFunctionDef | ast.Lambda] = {}

    def walk(node: ast.AST) -> None:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            found[node.name] = node
            return
        if isinstance(node, ast.Lambda):
            return
        assigned = _assigned_lambda(node)
        if assigned is not None:
            found[assigned[0]] = assigned[1]
            return
        for child in ast.iter_child_nodes(node):
            walk(child)

    for stmt in fn_node.body:
        walk(stmt)
    return found


def _collect_bound_names(node: ast.AST) -> set[str]:
    bound: set[str] = set()

    def target(t: ast.expr) -> None:
        if isinstance(t, ast.Name):
            bound.add(t.id)
        elif isinstance(t, (ast.Tuple, ast.List)):
            for elt in t.elts:
                target(elt)
        elif isinstance(t, ast.Starred):
            target(t.value)

    for cur in ast.walk(node):
        if isinstance(cur, (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda)):
            args = cur.args
            for arg in [*args.posonlyargs, *args.args, *args.kwonlyargs]:
                bound.add(arg.arg)
            if args.vararg is not None:
                bound.add(args.vararg.arg)
            if args.kwarg is not None:
                bound.add(args.kwarg.arg)
        elif isinstance(cur, ast.Assign):
            for t in cur.targets:
                target(t)
        elif isinstance(cur, (ast.AnnAssign, ast.AugAssign)):
            target(cur.target)
        elif isinstance(cur, ast.NamedExpr):
            target(cur.target)
        elif isinstance(cur, (ast.For, ast.AsyncFor)):
            target(cur.target)
        elif isinstance(cur, (ast.With, ast.AsyncWith)):
            for item in cur.items:
                if item.optional_vars is not None:
                    target(item.optional_vars)
        elif isinstance(cur, ast.comprehension):
            target(cur.target)
        elif isinstance(cur, ast.ExceptHandler) and cur.name:
            bound.add(cur.name)
    return bound


def _first_capture(
    callable_node: ast.AST, handles: frozenset[str] | set[str]
) -> ast.Name | None:
    bound = _collect_bound_names(callable_node)
    best: ast.Name | None = None
    for cur in ast.walk(callable_node):
        if (
            isinstance(cur, ast.Name)
            and isinstance(cur.ctx, ast.Load)
            and cur.id in handles
            and cur.id not in bound
        ):
            if best is None or (cur.lineno, cur.col_offset) < (
                best.lineno,
                best.col_offset,
            ):
                best = cur
    return best


@dataclass(frozen=True)
class _Finding:
    lineno: int
    kind: str
    description: str = ""
    callee: str = ""
    nested_name: str = ""


@dataclass(frozen=True)
class _DefEntry:
    node: ast.FunctionDef | ast.AsyncFunctionDef | ast.Lambda
    defining_scope: Mapping[str, _DefEntry]


def _scope_with_defs(
    enclosing_defs: Mapping[str, _DefEntry] | None,
    local_defs: Mapping[str, ast.FunctionDef | ast.AsyncFunctionDef | ast.Lambda],
) -> Mapping[str, _DefEntry]:
    scope: dict[str, _DefEntry] = dict(enclosing_defs or {})
    view: Mapping[str, _DefEntry] = MappingProxyType(scope)
    for name, def_node in local_defs.items():
        scope[name] = _DefEntry(def_node, view)
    return view


class _HandlerScan:
    def __init__(self, handles: set[str]) -> None:
        self.handles = handles
        self._first_cache: dict[int, _Finding | None] = {}
        self._active: set[int] = set()

    def scan_handler(self, node: ast.AsyncFunctionDef) -> list[_Finding]:
        return self._scan_function(node, self.handles)

    def _first_in_def(self, entry: _DefEntry, handles: set[str]) -> _Finding | None:
        fn_node = entry.node
        key = id(fn_node)
        if key in self._first_cache:
            return self._first_cache[key]
        if key in self._active:
            return None
        self._active.add(key)
        try:
            scoped_handles = _handles_for_function(fn_node, handles)
            if isinstance(fn_node, ast.Lambda):
                findings = self._scan_lambda(
                    fn_node, scoped_handles, entry.defining_scope
                )
            else:
                findings = self._scan_function(
                    fn_node, scoped_handles, entry.defining_scope
                )
        finally:
            self._active.discard(key)
        first = findings[0] if findings else None
        self._first_cache[key] = first
        return first

    def _scan_function(
        self,
        fn_node: ast.FunctionDef | ast.AsyncFunctionDef,
        handles: set[str],
        enclosing_defs: Mapping[str, _DefEntry] | None = None,
    ) -> list[_Finding]:
        nested_defs = _scope_with_defs(enclosing_defs, _collect_nested_defs(fn_node))
        return self._scan_nodes(list(fn_node.body), handles, nested_defs)

    def _scan_lambda(
        self,
        lambda_node: ast.Lambda,
        handles: set[str],
        enclosing_defs: Mapping[str, _DefEntry] | None = None,
    ) -> list[_Finding]:
        nested_defs = _scope_with_defs(enclosing_defs, {})
        return self._scan_nodes([lambda_node.body], handles, nested_defs)

    def _scan_nodes(
        self,
        nodes: list[ast.AST],
        handles: set[str],
        nested_defs: Mapping[str, _DefEntry],
    ) -> list[_Finding]:
        findings: list[_Finding] = []

        def visit_lambda_defaults(lambda_node: ast.Lambda) -> None:
            for default in lambda_node.args.defaults:
                visit(default)
            for kw_default in lambda_node.args.kw_defaults:
                if kw_default is not None:
                    visit(kw_default)

        def visit_definition_time(
            def_node: ast.FunctionDef | ast.AsyncFunctionDef,
        ) -> None:
            for decorator in def_node.decorator_list:
                visit(decorator)
            for default in def_node.args.defaults:
                visit(default)
            for kw_default in def_node.args.kw_defaults:
                if kw_default is not None:
                    visit(kw_default)

        def visit(node: ast.AST) -> None:
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                visit_definition_time(node)
                return
            if isinstance(node, ast.Lambda):
                visit_lambda_defaults(node)
                return
            if isinstance(node, ast.Call):
                finding = self._finding_for_call(node, handles, nested_defs)
                if finding is not None:
                    findings.append(finding)
                for child in ast.iter_child_nodes(node):
                    if isinstance(child, ast.Lambda):
                        visit_lambda_defaults(child)
                        if child is node.func:
                            visit(child.body)
                        continue
                    visit(child)
                return
            for child in ast.iter_child_nodes(node):
                visit(child)

        for node in nodes:
            visit(node)
        return findings

    def _worker_capture(
        self,
        call: ast.Call,
        handles: set[str],
        nested_defs: Mapping[str, _DefEntry],
    ) -> _Finding | None:
        callee = _dotted_name(call.func)
        for expr in _call_args(call):
            callable_node: ast.AST | None = None
            if isinstance(expr, ast.Lambda):
                callable_node = expr
            elif isinstance(expr, ast.Name) and expr.id in nested_defs:
                callable_node = nested_defs[expr.id].node
            if callable_node is None:
                continue
            capture = _first_capture(callable_node, handles)
            if capture is not None:
                return _Finding(
                    capture.lineno,
                    "worker_capture",
                    description=capture.id,
                    callee=callee,
                )
        return None

    def _finding_for_call(
        self,
        call: ast.Call,
        handles: set[str],
        nested_defs: Mapping[str, _DefEntry],
    ) -> _Finding | None:
        callee = _dotted_name(call.func)
        if _is_direct_db_call(call, handles):
            return _Finding(call.lineno, "direct", description=f"{callee}()")

        is_worker = _is_worker_call(call)
        handle_arg = any(_is_handle(arg, handles) for arg in _call_args(call))
        if handle_arg and not _is_introspection_builtin(call.func):
            if is_worker:
                return _Finding(call.lineno, "worker_arg", callee=callee)
            return _Finding(call.lineno, "helper", description=callee)

        if is_worker:
            capture = self._worker_capture(call, handles, nested_defs)
            if capture is not None:
                return capture

        if isinstance(call.func, ast.Name) and call.func.id in nested_defs:
            first = self._first_in_def(nested_defs[call.func.id], handles)
            if first is not None:
                return _Finding(
                    call.lineno,
                    "nested",
                    description=first.description,
                    nested_name=call.func.id,
                )
        return None


def _format_finding(handler_name: str, finding: _Finding) -> str:
    if finding.kind == "direct":
        return (
            f"sync DB call `{finding.description}` directly inside async route "
            f"`{handler_name}()`; offload via run_in_threadpool or use plain def"
        )
    if finding.kind == "helper":
        return (
            f"helper `{finding.description}` called with a DB handle inside async "
            f"route `{handler_name}()`; offload in a worker unit or pass a session "
            "owned by the worker"
        )
    if finding.kind == "worker_arg":
        return (
            f"shared session passed to a worker (`{finding.callee}`) inside async "
            f"route `{handler_name}()`; give the worker its own session"
        )
    if finding.kind == "worker_capture":
        return (
            f"shared session passed to a worker (`{finding.callee}`) captured from "
            f"`{finding.description}` inside async route `{handler_name}()`; "
            "give the worker its own session"
        )
    return (
        f"nested function `{finding.nested_name}()` called on the event loop inside "
        f"async route `{handler_name}()` reads `{finding.description}`; offload "
        "the call in a worker unit or add a reasoned db-hygiene marker on this line"
    )


def _check_async_route_db(
    path: Path,
    node: ast.AsyncFunctionDef,
    comments: dict[int, str],
    cfg: DbHygieneConfig,
) -> list[Violation]:
    if "DB001" in cfg.ignore_codes:
        return []
    handles = _handles_for_function(node, cfg.async_db_receivers)
    findings = _HandlerScan(handles).scan_handler(node)
    violations: list[Violation] = []
    for finding in findings:
        marker = _db001_line_marker(comments, finding.lineno)
        if marker == "exempt":
            continue
        message = _format_finding(node.name, finding)
        if marker == "needs-reason":
            message += (
                " (the `db-hygiene: allow-async-db` exemption needs a reason: "
                "add `-- <reason>`)"
            )
        violations.append(
            Violation(path=path, lineno=finding.lineno, code="DB001", message=message)
        )
    violations.sort(key=lambda v: v.lineno)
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
    if "DB005" in cfg.ignore_codes or _has_marker(lines, node.lineno, _ASYNC_DB_MARKER):
        return []
    violations: list[Violation] = []

    def _visit(cur: ast.AST) -> None:
        if cur is not node and isinstance(cur, (ast.FunctionDef, ast.AsyncFunctionDef)):
            return
        if isinstance(cur, ast.Call) and not _has_marker(
            lines, cur.lineno, _ASYNC_DB_MARKER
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
    comments = _comment_tokens(source) if check_async_db else {}
    violations: list[Violation] = []

    if check_async_db or check_async_sync or check_aliased:
        for node in ast.walk(tree):
            if isinstance(node, ast.AsyncFunctionDef):
                if check_async_db and any(
                    _decorator_is_fastapi_route(d, cfg.async_route_methods)
                    for d in node.decorator_list
                ):
                    violations.extend(_check_async_route_db(path, node, comments, cfg))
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
