"""Unit tests for ``shadowsongs_kit.sql_obs`` (hooks, ASGI middleware, metrics, budgets)."""

from __future__ import annotations

import asyncio
from collections.abc import Iterator

import pytest
from fastapi import FastAPI
from fastapi.responses import StreamingResponse
from fastapi.testclient import TestClient
from sqlalchemy import create_engine, event, text
from sqlalchemy.engine import Engine
from sqlalchemy.pool import StaticPool

from shadowsongs_kit.sql_obs import (
    SqlMetricsCollector,
    SqlObservabilityMiddleware,
    SqlScopeSnapshot,
    assert_sql_budget,
    attach_sqlalchemy,
    current_sql_stats,
    observe_sql_scope,
)


@pytest.fixture
def engine() -> Iterator[Engine]:
    eng = create_engine(
        "sqlite:///:memory:",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
    )
    with eng.begin() as conn:
        conn.execute(text("CREATE TABLE items (id INTEGER PRIMARY KEY, name TEXT)"))
        conn.execute(
            text("INSERT INTO items (id, name) VALUES (1, 'alpha'), (2, 'beta')")
        )
    yield eng
    eng.dispose()


def test_attach_sqlalchemy_is_idempotent_and_tracks_nested_scopes(
    engine: Engine,
) -> None:
    attach_sqlalchemy(engine)
    attach_sqlalchemy(engine)

    # Outside any scope: should be a safe no-op.
    assert current_sql_stats() is None
    with engine.connect() as conn:
        assert conn.execute(text("SELECT count(*) FROM items")).scalar_one() == 2

    collector = SqlMetricsCollector(prefix="worker")
    snapshots: list[SqlScopeSnapshot] = []
    with observe_sql_scope(
        "tick.outer", collector=collector, on_exit=snapshots.append
    ) as outer:
        with engine.connect() as conn:
            conn.execute(text("SELECT id FROM items WHERE id = 1")).fetchall()
            with observe_sql_scope("tick.inner") as inner:
                conn.execute(text("SELECT id FROM items WHERE id = 2")).fetchall()
                conn.execute(text("SELECT count(*) FROM items")).scalar_one()
        assert inner.sql_count == 2
        assert outer.sql_count == 3

    assert len(snapshots) == 1
    assert snapshots[0].sql_count == 3
    assert snapshots[0].slowest_sql is not None
    prom = collector.render_prometheus()
    assert 'worker_sql_scope_sql_queries_count{scope="tick.outer"} 1' in prom


def test_tag_sql_comments_prepends_sanitized_op_tag() -> None:
    eng = create_engine("sqlite:///:memory:")
    seen: list[str] = []
    attach_sqlalchemy(eng, tag_sql_comments=True)

    @event.listens_for(eng, "before_cursor_execute")
    def _capture(_conn, _cursor, statement, _params, _ctx, _many) -> None:
        seen.append(statement)

    with observe_sql_scope("GET /items/{id} */ bad"), eng.connect() as conn:
        conn.execute(text("SELECT 1")).scalar_one()

    eng.dispose()
    assert seen == ["/* op=GET /items/{id}  bad */ SELECT 1"]


def test_middleware_tracks_sync_async_streaming_and_normalizes_routes(
    engine: Engine,
) -> None:
    attach_sqlalchemy(engine)
    collector = SqlMetricsCollector(prefix="demo")
    slow_events: list[SqlScopeSnapshot] = []

    app = FastAPI()
    app.add_middleware(
        SqlObservabilityMiddleware,
        collector=collector,
        slow_ms=10_000.0,
        nplus1_queries=3,
        server_timing=True,
        on_slow=slow_events.append,
    )

    @app.get("/items/{item_id}")
    def get_item(item_id: int) -> dict[str, object]:
        with engine.connect() as conn:
            row = conn.execute(
                text("SELECT id, name FROM items WHERE id = :id"), {"id": item_id}
            ).first()
        return {"id": row[0] if row else None}

    @app.get("/nplus1")
    async def nplus1_route() -> dict[str, int]:
        def _run() -> int:
            with engine.connect() as conn:
                for i in (1, 2, 1, 2):
                    conn.execute(
                        text("SELECT name FROM items WHERE id = :id"), {"id": i}
                    ).first()
            return 4

        count = await asyncio.to_thread(_run)
        return {"ran": count}

    @app.get("/stream")
    async def stream_route() -> StreamingResponse:
        async def _gen():
            yield b"chunk-1\n"
            yield b"chunk-2\n"

        return StreamingResponse(_gen(), media_type="text/event-stream")

    client = TestClient(app)

    # Dynamic path params fold to normalized route template `/items/{item_id}`.
    r1 = client.get("/items/1")
    r2 = client.get("/items/2")
    assert r1.status_code == 200 and r2.status_code == 200
    assert "sql;dur=" in r1.headers["server-timing"]
    assert 'desc="1q"' in r1.headers["server-timing"]

    # Async route offloading via asyncio.to_thread propagates ContextVar and fires N+1 callback.
    r3 = client.get("/nplus1")
    assert r3.status_code == 200
    assert 'desc="4q"' in r3.headers["server-timing"]
    assert len(slow_events) == 1
    assert slow_events[0].name == "GET /nplus1"
    assert slow_events[0].sql_count == 4

    # Streaming response works unbuffered under pure ASGI middleware.
    r4 = client.get("/stream")
    assert r4.status_code == 200
    assert r4.text == "chunk-1\nchunk-2\n"

    # Unmatched 404 routes fold to `unmatched` so scanners cannot blow up cardinality.
    r404 = client.get("/does-not-exist-99999")
    assert r404.status_code == 404

    prom = collector.render_prometheus()
    assert (
        'demo_http_request_sql_queries_count{method="GET",route="/items/{item_id}"} 2'
        in prom
    )
    assert 'demo_http_request_sql_queries_count{method="GET",route="/nplus1"} 1' in prom
    assert (
        'demo_http_request_duration_seconds_count{method="GET",route="unmatched",status_class="4xx"} 1'
        in prom
    )
    assert "/items/1" not in prom
    assert "does-not-exist-99999" not in prom


def test_metrics_collector_caps_route_cardinality() -> None:
    collector = SqlMetricsCollector(prefix="cap", max_routes=2)
    collector.record_http(
        method="GET", route="/a", status_class="2xx", total_ms=10, sql_ms=2, sql_count=1
    )
    collector.record_http(
        method="GET", route="/b", status_class="2xx", total_ms=10, sql_ms=2, sql_count=1
    )
    collector.record_http(
        method="GET", route="/c", status_class="2xx", total_ms=10, sql_ms=2, sql_count=1
    )
    prom = collector.render_prometheus()
    assert 'route="/a"' in prom
    assert 'route="/b"' in prom
    assert 'route="__other__"' in prom
    assert 'route="/c"' not in prom


def test_assert_sql_budget_passes_and_fails_with_top_statements(engine: Engine) -> None:
    with assert_sql_budget(engine, max_queries=2, label="ok_case") as stats:
        with engine.connect() as conn:
            conn.execute(text("SELECT 1")).scalar_one()
    assert stats.sql_count == 1

    with pytest.raises(
        AssertionError, match=r"\[nplus1_case\].*executed 4 SQL queries.*<= 2"
    ):
        with assert_sql_budget(engine, max_queries=2, label="nplus1_case"):
            with engine.connect() as conn:
                for _ in range(4):
                    conn.execute(text("SELECT name FROM items")).fetchall()
