"""Pytest regression helpers for bounding SQL query count and execution time."""

from __future__ import annotations

from collections import Counter
from collections.abc import Iterator
from contextlib import contextmanager

from sqlalchemy.engine import Engine

from shadowsongs_kit.sql_obs.tracker import (
    SqlScopeStats,
    attach_sqlalchemy,
    observe_sql_scope,
)


@contextmanager
def assert_sql_budget(
    engine: Engine,
    *,
    max_queries: int,
    max_sql_ms: float | None = None,
    label: str = "sql_budget",
) -> Iterator[SqlScopeStats]:
    """Fail with a clear summary if the block exceeds *max_queries* or *max_sql_ms*.

    Automatically attaches SQLAlchemy hooks to *engine* (idempotent) and records statement
    previews during the block so failures pinpoint exact N+1 queries immediately.
    """
    attach_sqlalchemy(engine)
    with observe_sql_scope(
        label, record_statements=True, propagate_to_parent=False
    ) as stats:
        yield stats

    over_queries = stats.sql_count > max_queries
    over_ms = max_sql_ms is not None and stats.sql_ms > max_sql_ms
    if not (over_queries or over_ms):
        return

    reasons: list[str] = []
    if over_queries:
        reasons.append(
            f"executed {stats.sql_count} SQL queries (budget: <= {max_queries})"
        )
    if over_ms:
        reasons.append(
            f"spent {stats.sql_ms:.1f}ms in SQL (budget: <= {max_sql_ms:.1f}ms)"
        )

    counts = Counter(rec.statement[:90] for rec in (stats.statements or ()))
    top_lines = "\n".join(f"  {n:3d}x  {sql}" for sql, n in counts.most_common(5))
    raise AssertionError(
        f"[{label}] SQL budget exceeded: {'; '.join(reasons)}.\nTop statements:\n{top_lines}"
    )
