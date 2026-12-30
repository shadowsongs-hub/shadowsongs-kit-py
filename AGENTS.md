# AGENTS.md — shadowsongs-kit-py

Shared, domain-neutral Python & FastAPI/SQLAlchemy engineering utilities.

## Invariants
- **Zero mandatory runtime dependencies (`dependencies = []`):** Core modules (such as `db_hygiene`) must remain stdlib-only. Verify with `uv run --no-extra sql-obs --no-dev python -c "import shadowsongs_kit.db_hygiene"`.
- **Submodule isolation:** Enforced via `uv run lint-imports`. Submodules never import each other.
- **Domain neutrality:** No homelab hostnames, IPs, credentials, or app-specific identifiers in code (repo-specific names belong in consumer `pyproject.toml` config).
- **Pure ASGI middleware:** Never use Starlette's `BaseHTTPMiddleware` in `sql_obs` (breaks SSE / NDJSON streaming).
- **Bounded metrics cardinality:** Never put raw URL paths, UUIDs, or SQL strings into Prometheus labels.

## Local Verification
```bash
uv sync --extra sql-obs --group dev
uv run ruff check .
uv run ruff format --check .
uv run lint-imports
uv run ss-db-hygiene src
uv run mypy src
uv run pytest tests/unit
```
