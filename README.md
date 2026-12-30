# shadowsongs-kit-py

Shared Python & FastAPI/SQLAlchemy engineering toolkit:
- **`shadowsongs_kit.db_hygiene`** (core, **zero external dependencies**): Fast stdlib-only AST linter (`ss-db-hygiene`) catching sync DB calls in `async def` routes, per-call `aliased()`, double Pydantic validation, and unindexed append-only time-window columns.
- **`shadowsongs_kit.sql_obs`** (`[sql-obs]` extra: `sqlalchemy>=2.0`, `starlette>=0.38`): Low-overhead (`<1%`) SQLAlchemy cursor hook, pure-ASGI FastAPI/Starlette middleware (`Server-Timing` header, slow & N+1 logging, bounded-cardinality Prometheus `/metrics`), non-HTTP scope tracking (`observe_sql_scope`), and `pytest` query-budget guards (`assert_sql_budget`).

## Installation

```bash
# Core only (stdlib-only DB hygiene CLI, zero dependencies)
uv add --dev shadowsongs-kit-py

# With FastAPI/SQLAlchemy runtime & test SQL observability
uv add 'shadowsongs-kit-py[sql-obs]'
```

## 1. DB Hygiene Lint (`ss-db-hygiene`)

Run locally, in CI, or via `pre-commit`:

```bash
uv run ss-db-hygiene src
```

Rules:
- **`DB001`**: Sync DB access directly on the event loop inside an `async def` route handler — direct handle chains (`repo.session.scalars(...)`), DB handles passed to helpers, shared handles passed to or captured by worker callables (`run_in_threadpool`, `to_thread`, `run_sync`, `run_in_executor`, `units.run`), and nested functions or assigned lambdas invoked on the loop. Suppress one line with a reason: `# db-hygiene: allow-async-db -- <reason>`.
- **`DB002`**: `aliased(...)` called inside a non-cached function body (`# db-hygiene: allow-aliased`).
- **`DB003`**: `*.model_validate({**...model_dump()...})` double Pydantic validation (`# db-hygiene: allow-double-validate`).
- **`DB004`**: SQLAlchemy model defines a time-window column (default `ingested_at`) without a covering `Index(...)` in `__table_args__` (`# db-hygiene: allow-unindexed`).
- **`DB005`**: Direct synchronous factory/session call (`session_factory()`, or repo-configured `ClassName(...)()`) inside `async def` (`# db-hygiene: allow-async-db`).

Configure per-repo extensions in `pyproject.toml`:

```toml
[tool.shadowsongs-kit.db-hygiene]
extra_async_sync_factory_calls = ["ChatEngineReader"]
extra_index_required_time_columns = ["occurred_at"]
async_route_methods = ["get", "post"]
exclude = ["**/migrations/**"]
```

`pre-commit` hook (`.pre-commit-config.yaml`):

```yaml
- repo: https://github.com/shadowsongs-hub/shadowsongs-kit-py
  rev: v0.2.0
  hooks:
    - id: ss-db-hygiene
```

## 2. Per-Request & Background SQL Observability (`sql_obs`)

Wire any FastAPI + SQLAlchemy 2.0 service in 3 lines:

```python
from fastapi import FastAPI, PlainTextResponse
from shadowsongs_kit.sql_obs import (
    SqlMetricsCollector,
    SqlObservabilityMiddleware,
    attach_sqlalchemy,
)

collector = SqlMetricsCollector(prefix="myapp")
attach_sqlalchemy(engine)

app = FastAPI()
app.add_middleware(
    SqlObservabilityMiddleware,
    collector=collector,
    slow_ms=500.0,
    nplus1_queries=25,
)


@app.get("/metrics", response_class=PlainTextResponse)
def metrics() -> str:
    return collector.render_prometheus()
```

Every HTTP response automatically gets a `Server-Timing: sql;dur=12.4;desc="4q", py;dur=3.1, total;dur=15.5` header (visible directly in browser DevTools), slow or N+1 requests log a structured warning with the slowest query preview, and Prometheus scrapes bounded-cardinality histograms keyed by normalized route templates.

For daemon ticks, background jobs, or RPC handlers:

```python
from shadowsongs_kit.sql_obs import observe_sql_scope

with observe_sql_scope("tick.dispatch", collector=collector):
    run_dispatch_tick()
```

For CI N+1 regression tests (`pytest`):

```python
from shadowsongs_kit.sql_obs import assert_sql_budget


def test_roadmap_query_budget(engine, session):
    with assert_sql_budget(engine, max_queries=20, label="roadmap"):
        load_roadmap(session)
```

## Design Principles
- **Zero mandatory dependencies:** Core stays stdlib-only so CLI/pre-commit installs stay instant.
- **Strict submodule isolation:** Enforced via `import-linter` (`db_hygiene` never imports `sql_obs`, `sqlalchemy`, or `starlette`).
- **Pure ASGI middleware:** Never buffers SSE or NDJSON streams.
- **Bounded Prometheus cardinality:** Route labels use normalized route templates (and cap overflow into `__other__`), never raw UUIDs or SQL text.
