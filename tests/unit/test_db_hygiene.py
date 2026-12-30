"""Unit tests for ``shadowsongs_kit.db_hygiene`` (rules DB001-DB005, config, and CLI)."""

from __future__ import annotations

from pathlib import Path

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
async def get_items(repo):
    def _load():
        return repo.list_items()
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
    return repo.list_items()  # db-hygiene: allow-async-db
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
