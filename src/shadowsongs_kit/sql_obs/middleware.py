"""Pure ASGI middleware for per-request SQL observability, Server-Timing, and N+1 alerts.

Implemented as a pure ASGI callable (not Starlette's ``BaseHTTPMiddleware``) so SSE and NDJSON
streaming responses are never buffered and hot-path overhead stays minimal.
"""

from __future__ import annotations

import logging
import time
from collections.abc import Callable
from typing import Any

from starlette.types import ASGIApp, Message, Receive, Scope, Send

from shadowsongs_kit.sql_obs.metrics import SqlMetricsCollector
from shadowsongs_kit.sql_obs.tracker import (
    _CURRENT_STATS,
    SqlScopeSnapshot,
    SqlScopeStats,
)

_LOGGER = logging.getLogger("shadowsongs_kit.sql_obs")
_DEFAULT_EXCLUDED_PATHS: frozenset[str] = frozenset({"/metrics", "/health", "/healthz"})


def _route_label(scope: Scope) -> str:
    route = scope.get("route")
    path = getattr(route, "path", None)
    if isinstance(path, str) and path:
        return path
    return "unmatched"


def _status_class(status_code: int) -> str:
    if 100 <= status_code < 600:
        return f"{status_code // 100}xx"
    return "unknown"


def _server_timing_header(snap: SqlScopeSnapshot) -> bytes:
    value = (
        f'sql;dur={snap.sql_ms:.1f};desc="{snap.sql_count}q", '
        f"py;dur={snap.py_ms:.1f}, "
        f"total;dur={snap.total_ms:.1f}"
    )
    return value.encode("latin-1")


class SqlObservabilityMiddleware:
    """Attach per-request SQL counters, ``Server-Timing`` headers, slow/N+1 logs, and metrics."""

    def __init__(
        self,
        app: ASGIApp,
        *,
        collector: SqlMetricsCollector | None = None,
        slow_ms: float = 500.0,
        nplus1_queries: int = 25,
        server_timing: bool = True,
        on_slow: Callable[[SqlScopeSnapshot], None] | None = None,
        exclude_paths: frozenset[str] | tuple[str, ...] = _DEFAULT_EXCLUDED_PATHS,
    ) -> None:
        self.app = app
        self._collector = collector
        self._slow_ms = slow_ms
        self._nplus1_queries = nplus1_queries
        self._server_timing = server_timing
        self._on_slow = on_slow
        self._exclude_paths = frozenset(exclude_paths)

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return

        raw_path: str = scope.get("path", "")
        if raw_path in self._exclude_paths:
            await self.app(scope, receive, send)
            return

        method: str = scope.get("method", "GET").upper()
        stats = SqlScopeStats(
            name=f"{method} {raw_path}", started_at=time.perf_counter()
        )
        token = _CURRENT_STATS.set(stats)
        status_code = 500

        async def _send(message: Message) -> None:
            nonlocal status_code
            if message["type"] == "http.response.start":
                status_code = int(message.get("status", 200))
                if self._server_timing:
                    snap_so_far = stats.snapshot(status_code=status_code)
                    headers: list[tuple[bytes, bytes]] = list(
                        message.get("headers", [])
                    )
                    headers.append(
                        (b"server-timing", _server_timing_header(snap_so_far))
                    )
                    message = {**message, "headers": headers}
            await send(message)

        try:
            await self.app(scope, receive, _send)
        finally:
            _CURRENT_STATS.reset(token)
            route = _route_label(scope)
            stats.name = f"{method} {route}"
            snap = stats.snapshot(status_code=status_code)
            if self._collector is not None:
                self._collector.record_http(
                    method=method,
                    route=route,
                    status_class=_status_class(status_code),
                    total_ms=snap.total_ms,
                    sql_ms=snap.sql_ms,
                    sql_count=snap.sql_count,
                )
            if snap.total_ms >= self._slow_ms or snap.sql_count >= self._nplus1_queries:
                if self._on_slow is not None:
                    self._on_slow(snap)
                else:
                    _log_default_slow(snap)


def _log_default_slow(snap: SqlScopeSnapshot) -> None:
    _LOGGER.warning(
        "%s -> %s in %.1fms (sql=%dq/%.1fms py=%.1fms slowest=%.1fms sql_preview=%r)",
        snap.name,
        snap.status_code,
        snap.total_ms,
        snap.sql_count,
        snap.sql_ms,
        snap.py_ms,
        snap.slowest_sql_ms,
        snap.slowest_sql,
    )


def get_asgi_middleware_kwargs(
    *,
    collector: SqlMetricsCollector | None = None,
    slow_ms: float = 500.0,
    nplus1_queries: int = 25,
    server_timing: bool = True,
    on_slow: Callable[[SqlScopeSnapshot], None] | None = None,
) -> dict[str, Any]:
    """Convenience helper when passing options into ``app.add_middleware(...)``."""
    return {
        "collector": collector,
        "slow_ms": slow_ms,
        "nplus1_queries": nplus1_queries,
        "server_timing": server_timing,
        "on_slow": on_slow,
    }
