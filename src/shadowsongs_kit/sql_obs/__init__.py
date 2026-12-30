"""Low-overhead SQLAlchemy + FastAPI/Starlette SQL observability and pytest query budgets.

Install with ``pip install 'shadowsongs-kit-py[sql-obs]'`` (or ``uv add 'shadowsongs-kit-py[sql-obs]'``).
"""

from __future__ import annotations

try:
    from shadowsongs_kit.sql_obs.metrics import (
        DEFAULT_DURATION_BUCKETS,
        DEFAULT_QUERY_BUCKETS,
        SqlMetricsCollector,
    )
    from shadowsongs_kit.sql_obs.testing import assert_sql_budget
    from shadowsongs_kit.sql_obs.tracker import (
        SqlRecord,
        SqlScopeSnapshot,
        SqlScopeStats,
        attach_sqlalchemy,
        current_sql_stats,
        observe_sql_scope,
    )
except ModuleNotFoundError as exc:  # pragma: no cover
    raise ImportError(
        "shadowsongs_kit.sql_obs requires the [sql-obs] extra: "
        "install with `uv add 'shadowsongs-kit-py[sql-obs]'`"
    ) from exc

try:
    from shadowsongs_kit.sql_obs.middleware import SqlObservabilityMiddleware
except (
    ModuleNotFoundError
):  # pragma: no cover - allows SQLAlchemy-only workers without Starlette
    SqlObservabilityMiddleware = None  # type: ignore[misc, assignment]

__all__ = [
    "DEFAULT_DURATION_BUCKETS",
    "DEFAULT_QUERY_BUCKETS",
    "SqlMetricsCollector",
    "SqlObservabilityMiddleware",
    "SqlRecord",
    "SqlScopeSnapshot",
    "SqlScopeStats",
    "assert_sql_budget",
    "attach_sqlalchemy",
    "current_sql_stats",
    "observe_sql_scope",
]
