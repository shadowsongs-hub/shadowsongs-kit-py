"""Configuration loading for ``db_hygiene`` (stdlib ``tomllib`` only)."""

from __future__ import annotations

import tomllib
from dataclasses import dataclass
from pathlib import Path
from typing import Any

DEFAULT_ASYNC_DB_RECEIVERS: frozenset[str] = frozenset({"repo", "session", "read_repo"})
DEFAULT_ASYNC_SYNC_CALLABLES: frozenset[str] = frozenset({"session_factory"})
DEFAULT_INDEX_REQUIRED_TIME_COLUMNS: frozenset[str] = frozenset({"ingested_at"})
DEFAULT_ASYNC_ROUTE_METHODS: frozenset[str] = frozenset({"get"})


@dataclass(frozen=True)
class DbHygieneConfig:
    """Rule configuration for ``shadowsongs_kit.db_hygiene``.

    All fields have safe generic defaults; individual repositories can extend or override them
    under ``[tool.shadowsongs-kit.db-hygiene]`` in ``pyproject.toml``.
    """

    async_db_receivers: frozenset[str] = DEFAULT_ASYNC_DB_RECEIVERS
    async_sync_callables: frozenset[str] = DEFAULT_ASYNC_SYNC_CALLABLES
    async_sync_factory_calls: frozenset[str] = frozenset()
    index_required_time_columns: frozenset[str] = DEFAULT_INDEX_REQUIRED_TIME_COLUMNS
    async_route_methods: frozenset[str] = DEFAULT_ASYNC_ROUTE_METHODS
    ignore_codes: frozenset[str] = frozenset()
    exclude: tuple[str, ...] = ()


def _str_set(
    table: dict[str, Any], key: str, default: frozenset[str]
) -> frozenset[str]:
    raw = table.get(key)
    if raw is None:
        return default
    if not isinstance(raw, list) or not all(isinstance(x, str) for x in raw):
        raise ValueError(
            f"[tool.shadowsongs-kit.db-hygiene].{key} must be a list of strings"
        )
    return frozenset(raw)


def _str_tuple(table: dict[str, Any], key: str) -> tuple[str, ...]:
    raw = table.get(key)
    if raw is None:
        return ()
    if not isinstance(raw, list) or not all(isinstance(x, str) for x in raw):
        raise ValueError(
            f"[tool.shadowsongs-kit.db-hygiene].{key} must be a list of strings"
        )
    return tuple(raw)


def find_pyproject(start_dir: Path | None = None) -> Path | None:
    """Walk upward from *start_dir* (default cwd) to locate the nearest ``pyproject.toml``."""
    cur = (start_dir or Path.cwd()).resolve()
    if cur.is_file():
        cur = cur.parent
    for directory in (cur, *cur.parents):
        candidate = directory / "pyproject.toml"
        if candidate.is_file():
            return candidate
    return None


def load_config(
    config_path: Path | None = None, *, start_dir: Path | None = None
) -> DbHygieneConfig:
    """Load ``[tool.shadowsongs-kit.db-hygiene]`` from *config_path* or nearest ``pyproject.toml``."""
    path = config_path if config_path is not None else find_pyproject(start_dir)
    if path is None or not path.is_file():
        return DbHygieneConfig()

    data = tomllib.loads(path.read_text(encoding="utf-8"))
    section = data.get("tool", {}).get("shadowsongs-kit", {}).get("db-hygiene")
    if not isinstance(section, dict):
        return DbHygieneConfig()

    receivers = _str_set(
        section, "async_db_receivers", DEFAULT_ASYNC_DB_RECEIVERS
    ) | _str_set(section, "extra_async_db_receivers", frozenset())
    callables = _str_set(
        section, "async_sync_callables", DEFAULT_ASYNC_SYNC_CALLABLES
    ) | _str_set(section, "extra_async_sync_callables", frozenset())
    factory_calls = _str_set(
        section, "async_sync_factory_calls", frozenset()
    ) | _str_set(section, "extra_async_sync_factory_calls", frozenset())
    time_cols = _str_set(
        section, "index_required_time_columns", DEFAULT_INDEX_REQUIRED_TIME_COLUMNS
    ) | _str_set(section, "extra_index_required_time_columns", frozenset())
    route_methods = _str_set(
        section, "async_route_methods", DEFAULT_ASYNC_ROUTE_METHODS
    )
    ignore_codes = frozenset(
        c.upper() for c in _str_set(section, "ignore", frozenset())
    )
    exclude = _str_tuple(section, "exclude")

    return DbHygieneConfig(
        async_db_receivers=receivers,
        async_sync_callables=callables,
        async_sync_factory_calls=factory_calls,
        index_required_time_columns=time_cols,
        async_route_methods=route_methods,
        ignore_codes=ignore_codes,
        exclude=exclude,
    )
