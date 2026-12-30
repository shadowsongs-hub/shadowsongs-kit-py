"""Unit tests for ``shadowsongs_kit.db_hygiene`` (rules DB001-DB005, config, and CLI)."""

from __future__ import annotations

from pathlib import Path

import pytest

from shadowsongs_kit.db_hygiene import (
    DbHygieneConfig,
    check_paths,
    check_source,
    load_config,
)
from shadowsongs_kit.db_hygiene.cli import main as cli_main


def _codes(src: str, cfg: DbHygieneConfig | None = None) -> list[str]:
    return [v.code for v in check_source(src, Path("sample.py"), cfg)]


def test_db001_flags_sync_db_in_async_route_and_allows_offloaded_or_marked() -> None:
    bad = """
@app.get("/items")
async def get_items(repo):
    return repo.list_items()
"""
    assert _codes(bad) == ["DB001"]

    ok_nested = """
@app.get("/items")
async def get_items():
    def _load():
        with session_factory() as s:
            return s.scalars(stmt)
    return await run_in_threadpool(_load)
"""
    assert _codes(ok_nested) == []

    ok_plain = """
@app.get("/items")
def get_items(repo):
    return repo.list_items()
"""
    assert _codes(ok_plain) == []

    ok_marked = """
@app.get("/items")
async def get_items(repo):
    return repo.list_items()  # db-hygiene: allow-async-db -- test double only
"""
    assert _codes(ok_marked) == []

    post_route = """
@app.post("/items")
async def create_item(session):
    return session.add(1)
"""
    assert _codes(post_route) == []
    assert _codes(
        post_route, DbHygieneConfig(async_route_methods=frozenset({"get", "post"}))
    ) == ["DB001"]


def test_db002_flags_per_call_aliased_and_allows_module_or_cached() -> None:
    bad = """
def query_items():
    other = aliased(Item)
    return other
"""
    assert _codes(bad) == ["DB002"]

    ok_module = """
_OTHER = aliased(Item, name="other")
"""
    assert _codes(ok_module) == []

    ok_cached = """
@functools.cache
def expr():
    return aliased(Item)
"""
    assert _codes(ok_cached) == []

    ok_marked = """
def query_items():
    other = aliased(Item)  # db-hygiene: allow-aliased
    return other
"""
    assert _codes(ok_marked) == []


def test_db003_flags_double_pydantic_validation() -> None:
    bad = """
def convert(row):
    return Out.model_validate({**Base.model_validate(row).model_dump(), "extra": 1})
"""
    assert _codes(bad) == ["DB003"]

    ok_marked = """
def convert(row):
    return Out.model_validate({**Base.model_validate(row).model_dump(), "extra": 1})  # db-hygiene: allow-double-validate
"""
    assert _codes(ok_marked) == []


def test_db004_flags_unindexed_time_column_and_ignores_index_name_arg() -> None:
    bad_no_index = """
class TokenUsage(Base):
    __tablename__ = "token_usage"
    ingested_at: Mapped[datetime] = mapped_column()
"""
    assert _codes(bad_no_index) == ["DB004"]

    bad_name_only = """
class TokenUsage(Base):
    __tablename__ = "token_usage"
    ingested_at: Mapped[datetime] = mapped_column()
    __table_args__ = (
        Index("ix_token_usage_ingested_at", "kind"),
    )
"""
    assert _codes(bad_name_only) == ["DB004"]

    ok_indexed = """
class TokenUsage(Base):
    __tablename__ = "token_usage"
    ingested_at: Mapped[datetime] = mapped_column()
    __table_args__ = (
        Index("ix_token_usage_ingested_at", "ingested_at"),
    )
"""
    assert _codes(ok_indexed) == []

    ok_unique = """
class TokenUsage(Base):
    __tablename__ = "token_usage"
    ingested_at: Mapped[datetime] = mapped_column()
    __table_args__ = (
        UniqueConstraint("ingested_at"),
    )
"""
    assert _codes(ok_unique) == []

    ok_marked = """
class TokenUsage(Base):
    __tablename__ = "token_usage"
    ingested_at: Mapped[datetime] = mapped_column()  # db-hygiene: allow-unindexed
"""
    assert _codes(ok_marked) == []


def test_db005_flags_sync_factory_calls_in_async_functions() -> None:
    bad_session_factory = """
async def handler():
    with session_factory() as s:
        return s
"""
    assert _codes(bad_session_factory) == ["DB005"]

    nested_factory = """
async def run_turn():
    return ChatEngineReader(db)()
"""
    assert _codes(nested_factory) == []
    cfg = DbHygieneConfig(async_sync_factory_calls=frozenset({"ChatEngineReader"}))
    assert _codes(nested_factory, cfg) == ["DB005"]

    ok_offloaded = """
async def run_turn():
    def _work():
        return ChatEngineReader(db)()
    return await asyncio.to_thread(_work)
"""
    assert _codes(ok_offloaded, cfg) == []


def test_load_config_and_cli_round_trip(tmp_path: Path) -> None:
    pyproject = tmp_path / "pyproject.toml"
    pyproject.write_text(
        """
[tool.shadowsongs-kit.db-hygiene]
extra_async_sync_factory_calls = ["ChatEngineReader"]
extra_index_required_time_columns = ["occurred_at"]
exclude = ["**/ignored.py"]
""",
        encoding="utf-8",
    )
    src_dir = tmp_path / "src"
    src_dir.mkdir()
    (src_dir / "bad.py").write_text(
        """
async def turn():
    return ChatEngineReader(x)()
""",
        encoding="utf-8",
    )
    (src_dir / "ignored.py").write_text(
        """
async def turn():
    return ChatEngineReader(x)()
""",
        encoding="utf-8",
    )

    cfg = load_config(pyproject)
    assert "ChatEngineReader" in cfg.async_sync_factory_calls
    assert "occurred_at" in cfg.index_required_time_columns

    violations = check_paths([src_dir], cfg, root=tmp_path)
    assert len(violations) == 1
    assert violations[0].path.name == "bad.py"
    assert violations[0].code == "DB005"

    assert cli_main(["--config", str(pyproject), str(src_dir)]) == 1
    assert (
        cli_main(["--config", str(pyproject), "--ignore", "DB005", str(src_dir)]) == 0
    )


_DB001_FIXTURES = [
    pytest.param(
        """
@app.get("/api/v1/hosts/{key}/placement")
async def placement(key):
    return answer(200, _view(repo, key, connections))
""",
        ["DB001"],
        ["_view"],
        None,
        id="host-placement-helper-handle",
    ),
    pytest.param(
        """
@app.get("/api/v1/usage")
async def usage():
    return usage_stats_document(repo, window, granularity, utcnow())
""",
        ["DB001"],
        ["usage_stats_document"],
        None,
        id="usage-helper-handle",
    ),
    pytest.param(
        """
@app.get("/api/v1/hosts/{host}/setup-notes")
async def setup_notes(host):
    record = registry.find_host(repo.session, host)
    return answer(200, record)
""",
        ["DB001"],
        ["registry.find_host"],
        None,
        id="session-chain-helper-handle",
    ),
    pytest.param(
        """
@app.get("/api/v1/items")
async def items():
    return repo.session.scalars(stmt)
""",
        ["DB001"],
        ["repo.session.scalars"],
        None,
        id="direct-session-chain-call",
    ),
    pytest.param(
        """
@app.get("/api/v1/gate-resumes")
async def gate_resumes():
    return await run_in_threadpool(read, repo.session)
""",
        ["DB001"],
        ["shared session passed to a worker", "run_in_threadpool"],
        None,
        id="worker-handle-argument",
    ),
    pytest.param(
        """
@app.get("/api/v1/items/{k}")
async def item(k):
    return await run_in_threadpool(lambda: repo.item_runs(k))
""",
        ["DB001"],
        ["shared session passed to a worker"],
        None,
        id="worker-lambda-capture",
    ),
    pytest.param(
        """
@app.get("/api/v1/items")
async def items():
    def _w():
        return repo.x()
    return await units.run(_w)
""",
        ["DB001"],
        ["shared session passed to a worker"],
        None,
        id="worker-nested-def-capture",
    ),
    pytest.param(
        """
@app.get("/api/v1/items/{k}")
async def item(k):
    def _read():
        return repo.item_runs(k)
    return _read()
""",
        ["DB001"],
        ["_read", "repo.item_runs"],
        "return _read()",
        id="direct-nested-read-invocation",
    ),
    pytest.param(
        """
@app.get("/api/v1/items")
async def items():
    def _unit(read):
        return read.session.scalars(s)
    return await units.run(_unit)
""",
        [],
        [],
        None,
        id="accepted-worker-unit",
    ),
    pytest.param(
        """
@app.get("/api/v1/items")
async def items():
    def _unit():
        with session_factory() as session:
            return session.scalars(s)
    return await run_in_threadpool(_unit)
""",
        [],
        [],
        None,
        id="accepted-session-factory-inside-worker-callable",
    ),
    pytest.param(
        """
@app.get("/api/v1/items")
async def items():
    def _read(read_repo):
        return read_repo.item_runs(k)
    return await _run_repo_read(_read)
""",
        [],
        [],
        None,
        id="accepted-nested-read-handed-off-to-wrapper",
    ),
    pytest.param(
        """
@app.get("/api/v1/state")
async def state():
    if isinstance(repo, Repository):
        return answer(200, {})
    return answer(200, {})
""",
        [],
        [],
        None,
        id="accepted-isinstance-introspection",
    ),
    pytest.param(
        """
@app.get("/api/v1/state")
async def state():
    return getattr(repo, "session", None)
""",
        [],
        [],
        None,
        id="accepted-getattr-introspection",
    ),
    pytest.param(
        """
@app.get("/api/v1/x/{repo}")
async def doc(owner: str, repo: str):
    return _scope(owner, repo)
""",
        [],
        [],
        None,
        id="accepted-plain-typed-repo-param",
    ),
    pytest.param(
        """
@app.get("/api/v1/x/{repo}")
async def pr(owner: str, repo: Annotated[str | None, Query()] = None):
    return _scope(owner, repo)
""",
        [],
        [],
        None,
        id="accepted-annotated-plain-typed-repo-param",
    ),
    pytest.param(
        """
@app.get("/api/v1/x")
async def x():
    def _fmt(value):
        return str(value)
    return _fmt(1)
""",
        [],
        [],
        None,
        id="accepted-direct-nested-formatter-without-db-call",
    ),
    pytest.param(
        """
@app.get("/api/v1/x")
async def x():
    return _view(repo, key)  # db-hygiene: allow-async-db -- fake path
""",
        [],
        [],
        None,
        id="db001-reasoned-line-marker-exempts",
    ),
    pytest.param(
        """
@app.get("/api/v1/x")
async def x():
    return _view(repo, key)  # db-hygiene: allow-async-db
""",
        ["DB001"],
        ["exemption needs a reason"],
        None,
        id="db001-bare-line-marker-needs-reason",
    ),
    pytest.param(
        """
@app.get("/api/v1/x")
async def x():  # db-hygiene: allow-async-db -- old handler-wide marker
    return _view(repo, key)
""",
        ["DB001"],
        ["_view"],
        None,
        id="db001-async-def-line-marker-no-longer-exempts",
    ),
    pytest.param(
        """
async def handler():
    with session_factory() as session:  # db-hygiene: allow-async-db
        return session
""",
        [],
        [],
        None,
        id="db005-bare-marker-unchanged",
    ),
    pytest.param(
        """
@app.get("/api/v1/items/{k}")
async def item(k):
    def read():
        return repo.item_runs(k)
    def render():
        return read()
    return render()
""",
        ["DB001"],
        ["render", "repo.item_runs"],
        "return render()",
        id="direct-nested-read-transitive-invocation",
    ),
    pytest.param(
        """
@app.get("/api/v1/items/{k}")
async def item(k):
    return (lambda: repo.item_runs(k))()
""",
        ["DB001"],
        ["repo.item_runs"],
        "lambda: repo.item_runs(k)",
        id="immediately-invoked-lambda-on-loop",
    ),
    pytest.param(
        """
@app.get("/api/v1/x")
async def x():
    return _view(repo, "db-hygiene: allow-async-db -- example")
""",
        ["DB001"],
        ["_view"],
        None,
        id="db001-marker-text-inside-string-does-not-exempt",
    ),
    pytest.param(
        """
@app.get("/api/v1/items/{k}")
async def item(k):
    def read():
        return repo.item_runs(k)
    def load():
        return read()
    def render():
        def read():
            return []
        return load()
    return render()
""",
        ["DB001"],
        ["render", "repo.item_runs"],
        "return render()",
        id="nested-call-resolves-names-in-defining-scope",
    ),
    pytest.param(
        """
@app.get("/api/v1/items/{k}")
async def item(k):
    return (lambda rows=repo.item_runs(k): rows)()
""",
        ["DB001"],
        ["repo.item_runs"],
        "lambda rows=repo.item_runs(k)",
        id="lambda-default-evaluated-on-loop",
    ),
    pytest.param(
        """
@app.get("/api/v1/items/{k}")
async def item(k):
    read = lambda read_repo: read_repo.item_runs(k)
    return await _run_repo_read(read)
""",
        [],
        [],
        None,
        id="accepted-assigned-lambda-handed-off-to-wrapper",
    ),
    pytest.param(
        """
@app.get("/api/v1/items/{k}")
async def item(k):
    read = lambda: repo.item_runs(k)
    return read()
""",
        ["DB001"],
        ["read", "repo.item_runs"],
        "return read()",
        id="assigned-lambda-called-by-name-on-loop",
    ),
    pytest.param(
        """
@app.get("/api/v1/items/{k}")
async def item(k):
    read = lambda r: r.item_runs(k)
    return await _run_repo_read(read)
""",
        [],
        [],
        None,
        id="accepted-assigned-lambda-parameter-handed-off",
    ),
    pytest.param(
        """
@app.get("/api/v1/items/{k}")
async def item(k):
    read = lambda rows=repo.item_runs(k): rows  # db-hygiene: allow-async-db -- default evaluated at assignment
    return read()
""",
        [],
        [],
        None,
        id="accepted-assigned-lambda-default-marker-exempts-call",
    ),
    pytest.param(
        """
@app.get("/api/v1/items/{k}")
async def item(k):
    read = lambda rows=repo.item_runs(k): rows
    return read()
""",
        ["DB001"],
        ["repo.item_runs"],
        "read = lambda rows=repo.item_runs(k): rows",
        id="assigned-lambda-default-reported-once-at-assignment",
    ),
]


@pytest.mark.parametrize(
    ("source", "expected_codes", "mentions", "line_snippet"), _DB001_FIXTURES
)
def test_db001_catches_indirect_loop_sql_and_session_escapes(
    source: str,
    expected_codes: list[str],
    mentions: list[str],
    line_snippet: str | None,
) -> None:
    violations = check_source(source, Path("demo.py"))
    assert [v.code for v in violations] == expected_codes
    messages = " ".join(v.message for v in violations)
    for needle in mentions:
        assert needle in messages
    if line_snippet is not None:
        assert len(violations) == 1
        assert line_snippet in source.splitlines()[violations[0].lineno - 1]
