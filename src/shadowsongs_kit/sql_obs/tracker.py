"""Low-overhead SQLAlchemy cursor event hook + ContextVar per-scope tracker."""

from __future__ import annotations

import time
import weakref
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from typing import Any

from sqlalchemy import event
from sqlalchemy.engine import Connection, Engine, ExceptionContext, ExecutionContext

from shadowsongs_kit.sql_obs.metrics import SqlMetricsCollector

_ATTACHED_ENGINES: weakref.WeakSet[Engine] = weakref.WeakSet()
_CURRENT_STATS: ContextVar[SqlScopeStats | None] = ContextVar(
    "shadowsongs_kit_sql_obs_stats", default=None
)
_MAX_SQL_PREVIEW = 180


@dataclass(frozen=True)
class SqlRecord:
    """One recorded SQL execution (only captured when ``record_statements=True``)."""

    statement: str
    duration_ms: float


@dataclass(frozen=True)
class SqlScopeSnapshot:
    """Immutable summary emitted when an observed SQL scope or HTTP request finishes."""

    name: str
    total_ms: float
    sql_ms: float
    sql_count: int
    slowest_sql_ms: float
    slowest_sql: str | None
    status_code: int | None = None

    @property
    def py_ms(self) -> float:
        return max(0.0, self.total_ms - self.sql_ms)


@dataclass
class SqlScopeStats:
    """Mutable hot-path accumulator bound to the active request/task via ``ContextVar``."""

    name: str
    started_at: float
    sql_count: int = 0
    sql_ms: float = 0.0
    slowest_sql_ms: float = 0.0
    slowest_sql: str | None = None
    statements: list[SqlRecord] | None = None
    parent: SqlScopeStats | None = None

    def record_query(self, duration_ms: float, statement: str) -> None:
        self.sql_count += 1
        self.sql_ms += duration_ms
        if duration_ms > self.slowest_sql_ms:
            self.slowest_sql_ms = duration_ms
            self.slowest_sql = _compact_sql(statement)
        if self.statements is not None:
            self.statements.append(
                SqlRecord(statement=_compact_sql(statement), duration_ms=duration_ms)
            )
        if self.parent is not None:
            self.parent.record_query(duration_ms, statement)

    def snapshot(
        self, *, now: float | None = None, status_code: int | None = None
    ) -> SqlScopeSnapshot:
        end = time.perf_counter() if now is None else now
        total_ms = max(0.0, (end - self.started_at) * 1000.0)
        return SqlScopeSnapshot(
            name=self.name,
            total_ms=total_ms,
            sql_ms=self.sql_ms,
            sql_count=self.sql_count,
            slowest_sql_ms=self.slowest_sql_ms,
            slowest_sql=self.slowest_sql,
            status_code=status_code,
        )


def _compact_sql(statement: str) -> str:
    compact = " ".join(statement.split())
    if len(compact) <= _MAX_SQL_PREVIEW:
        return compact
    return compact[: _MAX_SQL_PREVIEW - 3] + "..."


def _sanitize_comment_tag(name: str) -> str:
    return (
        name.replace("*/", "")
        .replace("/*", "")
        .replace("\n", " ")
        .replace("\r", " ")
        .strip()
    )


def current_sql_stats() -> SqlScopeStats | None:
    """Return the active ``SqlScopeStats`` for the current async task or thread, if any."""
    return _CURRENT_STATS.get()


def attach_sqlalchemy(engine: Engine, *, tag_sql_comments: bool = False) -> None:
    """Attach low-overhead per-query SQL timing hooks to *engine* (idempotent).

    When no ``observe_sql_scope`` or ``SqlObservabilityMiddleware`` is active, the hooks perform
    only a single ``ContextVar.get()`` no-op (~0.3 us). Set ``tag_sql_comments=True`` to prepend
    a static ``/* op=<scope> */`` comment to queries executed inside an active scope (useful for
    correlating ``pg_stat_statements`` and Postgres slow logs back to routes or background jobs).
    """
    if engine in _ATTACHED_ENGINES:
        return
    _ATTACHED_ENGINES.add(engine)

    if tag_sql_comments:

        def _before_with_comment(
            conn: Connection,
            cursor: Any,
            statement: str,
            parameters: Any,
            context: ExecutionContext | None,
            executemany: bool,
        ) -> tuple[str, Any]:
            stats = _CURRENT_STATS.get()
            if stats is not None and context is not None:
                context._sql_obs_t0 = time.perf_counter()  # type: ignore[attr-defined]
                tag = _sanitize_comment_tag(stats.name)
                if tag:
                    statement = f"/* op={tag} */ {statement}"
            return statement, parameters

        event.listen(engine, "before_cursor_execute", _before_with_comment, retval=True)
    else:

        def _before(
            conn: Connection,
            cursor: Any,
            statement: str,
            parameters: Any,
            context: ExecutionContext | None,
            executemany: bool,
        ) -> None:
            if _CURRENT_STATS.get() is not None and context is not None:
                context._sql_obs_t0 = time.perf_counter()  # type: ignore[attr-defined]

        event.listen(engine, "before_cursor_execute", _before)

    def _after(
        conn: Connection,
        cursor: Any,
        statement: str,
        parameters: Any,
        context: ExecutionContext | None,
        executemany: bool,
    ) -> None:
        stats = _CURRENT_STATS.get()
        if stats is None or context is None:
            return
        t0: float | None = getattr(context, "_sql_obs_t0", None)
        if t0 is None:
            return
        dt_ms = (time.perf_counter() - t0) * 1000.0
        stats.record_query(dt_ms, statement)

    def _on_error(exception_context: ExceptionContext) -> None:
        ctx = exception_context.execution_context
        if ctx is not None and hasattr(ctx, "_sql_obs_t0"):
            delattr(ctx, "_sql_obs_t0")

    event.listen(engine, "after_cursor_execute", _after)
    event.listen(engine, "handle_error", _on_error)


@contextmanager
def observe_sql_scope(
    name: str,
    *,
    record_statements: bool = False,
    propagate_to_parent: bool = True,
    collector: SqlMetricsCollector | None = None,
    on_exit: Callable[[SqlScopeSnapshot], None] | None = None,
) -> Iterator[SqlScopeStats]:
    """Measure SQL query count and duration for a block (daemon ticks, workers, RPCs, or tests).

    Propagates automatically into ``asyncio.to_thread()`` / Starlette ``run_in_threadpool()``.
    """
    parent = _CURRENT_STATS.get() if propagate_to_parent else None
    stats = SqlScopeStats(
        name=name,
        started_at=time.perf_counter(),
        statements=[] if record_statements else None,
        parent=parent,
    )
    token = _CURRENT_STATS.set(stats)
    try:
        yield stats
    finally:
        _CURRENT_STATS.reset(token)
        snap = stats.snapshot()
        if collector is not None:
            collector.record_scope(
                name=snap.name,
                total_ms=snap.total_ms,
                sql_ms=snap.sql_ms,
                sql_count=snap.sql_count,
            )
        if on_exit is not None:
            on_exit(snap)
