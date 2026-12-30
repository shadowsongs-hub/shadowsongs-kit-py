"""Zero-dependency Prometheus text-format metrics collector for SQL & route observability."""

from __future__ import annotations

import threading
from dataclasses import dataclass, field

DEFAULT_DURATION_BUCKETS: tuple[float, ...] = (
    0.01,
    0.025,
    0.05,
    0.1,
    0.25,
    0.5,
    1.0,
    2.5,
    5.0,
    10.0,
)
DEFAULT_QUERY_BUCKETS: tuple[float, ...] = (
    0.0,
    1.0,
    2.0,
    5.0,
    10.0,
    20.0,
    40.0,
    80.0,
    160.0,
)


def _escape_label(value: str) -> str:
    return value.replace("\\", "\\\\").replace('"', '\\"').replace("\n", "\\n")


def _format_labels(pairs: tuple[tuple[str, str], ...]) -> str:
    inner = ",".join(f'{k}="{_escape_label(v)}"' for k, v in pairs)
    return "{" + inner + "}"


@dataclass
class _HistogramSeries:
    buckets: tuple[float, ...]
    counts: list[int] = field(init=False)
    total_count: int = 0
    total_sum: float = 0.0

    def __post_init__(self) -> None:
        self.counts = [0] * len(self.buckets)

    def observe(self, value: float) -> None:
        self.total_count += 1
        self.total_sum += value
        for i, bound in enumerate(self.buckets):
            if value <= bound:
                self.counts[i] += 1


class SqlMetricsCollector:
    """Thread-safe, bounded-cardinality Prometheus collector for HTTP routes & SQL scopes.

    Stores only fixed-bucket histograms keyed by normalized route templates or named scopes
    (never raw UUID paths or SQL text), keeping memory flat (~a few KB per service).
    """

    def __init__(
        self,
        *,
        prefix: str = "app",
        max_routes: int = 256,
        max_scopes: int = 128,
        duration_buckets: tuple[float, ...] = DEFAULT_DURATION_BUCKETS,
        query_buckets: tuple[float, ...] = DEFAULT_QUERY_BUCKETS,
    ) -> None:
        self._prefix = prefix
        self._max_routes = max_routes
        self._max_scopes = max_scopes
        self._duration_buckets = duration_buckets
        self._query_buckets = query_buckets
        self._lock = threading.Lock()

        self._http_dur: dict[tuple[str, str, str], _HistogramSeries] = {}
        self._http_sql_dur: dict[tuple[str, str], _HistogramSeries] = {}
        self._http_sql_q: dict[tuple[str, str], _HistogramSeries] = {}
        self._known_routes: set[tuple[str, str]] = set()

        self._scope_dur: dict[str, _HistogramSeries] = {}
        self._scope_sql_dur: dict[str, _HistogramSeries] = {}
        self._scope_sql_q: dict[str, _HistogramSeries] = {}
        self._known_scopes: set[str] = set()

    def _normalize_route_key(self, method: str, route: str) -> tuple[str, str]:
        key = (method.upper(), route)
        if key in self._known_routes:
            return key
        if len(self._known_routes) < self._max_routes:
            self._known_routes.add(key)
            return key
        return (method.upper(), "__other__")

    def _normalize_scope_key(self, name: str) -> str:
        if name in self._known_scopes:
            return name
        if len(self._known_scopes) < self._max_scopes:
            self._known_scopes.add(name)
            return name
        return "__other__"

    def record_http(
        self,
        *,
        method: str,
        route: str,
        status_class: str,
        total_ms: float,
        sql_ms: float,
        sql_count: int,
    ) -> None:
        """Record one completed HTTP request's total duration, SQL time, and SQL count."""
        total_s = max(0.0, total_ms / 1000.0)
        sql_s = max(0.0, sql_ms / 1000.0)
        with self._lock:
            norm_method, norm_route = self._normalize_route_key(method, route)
            dur_key = (norm_method, norm_route, status_class)
            if dur_key not in self._http_dur:
                self._http_dur[dur_key] = _HistogramSeries(self._duration_buckets)
            self._http_dur[dur_key].observe(total_s)

            sql_key = (norm_method, norm_route)
            if sql_key not in self._http_sql_dur:
                self._http_sql_dur[sql_key] = _HistogramSeries(self._duration_buckets)
            self._http_sql_dur[sql_key].observe(sql_s)

            if sql_key not in self._http_sql_q:
                self._http_sql_q[sql_key] = _HistogramSeries(self._query_buckets)
            self._http_sql_q[sql_key].observe(float(sql_count))

    def record_scope(
        self,
        *,
        name: str,
        total_ms: float,
        sql_ms: float,
        sql_count: int,
    ) -> None:
        """Record one non-HTTP observed scope (e.g. daemon tick, worker task, host RPC)."""
        total_s = max(0.0, total_ms / 1000.0)
        sql_s = max(0.0, sql_ms / 1000.0)
        with self._lock:
            key = self._normalize_scope_key(name)
            if key not in self._scope_dur:
                self._scope_dur[key] = _HistogramSeries(self._duration_buckets)
            self._scope_dur[key].observe(total_s)

            if key not in self._scope_sql_dur:
                self._scope_sql_dur[key] = _HistogramSeries(self._duration_buckets)
            self._scope_sql_dur[key].observe(sql_s)

            if key not in self._scope_sql_q:
                self._scope_sql_q[key] = _HistogramSeries(self._query_buckets)
            self._scope_sql_q[key].observe(float(sql_count))

    def render_prometheus(self) -> str:
        """Render all recorded histograms in Prometheus text exposition format."""
        lines: list[str] = []
        with self._lock:
            if self._http_dur:
                self._render_histogram(
                    lines,
                    name=f"{self._prefix}_http_request_duration_seconds",
                    help_text="Total HTTP request duration in seconds.",
                    series=[
                        ((("method", m), ("route", r), ("status_class", sc)), s)
                        for (m, r, sc), s in sorted(self._http_dur.items())
                    ],
                )
            if self._http_sql_dur:
                self._render_histogram(
                    lines,
                    name=f"{self._prefix}_http_request_sql_duration_seconds",
                    help_text="SQL execution time spent inside HTTP requests in seconds.",
                    series=[
                        ((("method", m), ("route", r)), s)
                        for (m, r), s in sorted(self._http_sql_dur.items())
                    ],
                )
            if self._http_sql_q:
                self._render_histogram(
                    lines,
                    name=f"{self._prefix}_http_request_sql_queries",
                    help_text="Number of SQL queries executed per HTTP request.",
                    series=[
                        ((("method", m), ("route", r)), s)
                        for (m, r), s in sorted(self._http_sql_q.items())
                    ],
                )
            if self._scope_dur:
                self._render_histogram(
                    lines,
                    name=f"{self._prefix}_sql_scope_duration_seconds",
                    help_text="Total duration of named non-HTTP SQL scopes in seconds.",
                    series=[
                        ((("scope", sc),), s)
                        for sc, s in sorted(self._scope_dur.items())
                    ],
                )
            if self._scope_sql_dur:
                self._render_histogram(
                    lines,
                    name=f"{self._prefix}_sql_scope_sql_duration_seconds",
                    help_text="SQL execution time inside named non-HTTP scopes in seconds.",
                    series=[
                        ((("scope", sc),), s)
                        for sc, s in sorted(self._scope_sql_dur.items())
                    ],
                )
            if self._scope_sql_q:
                self._render_histogram(
                    lines,
                    name=f"{self._prefix}_sql_scope_sql_queries",
                    help_text="Number of SQL queries executed inside named non-HTTP scopes.",
                    series=[
                        ((("scope", sc),), s)
                        for sc, s in sorted(self._scope_sql_q.items())
                    ],
                )
        return "\n".join(lines) + ("\n" if lines else "")

    @staticmethod
    def _render_histogram(
        lines: list[str],
        *,
        name: str,
        help_text: str,
        series: list[tuple[tuple[tuple[str, str], ...], _HistogramSeries]],
    ) -> None:
        lines.append(f"# HELP {name} {help_text}")
        lines.append(f"# TYPE {name} histogram")
        for labels, hist in series:
            for bound, count in zip(hist.buckets, hist.counts, strict=True):
                bound_str = f"{bound:g}"
                lbl = _format_labels((*labels, ("le", bound_str)))
                lines.append(f"{name}_bucket{lbl} {count}")
            inf_lbl = _format_labels((*labels, ("le", "+Inf")))
            base_lbl = _format_labels(labels)
            lines.append(f"{name}_bucket{inf_lbl} {hist.total_count}")
            lines.append(f"{name}_sum{base_lbl} {hist.total_sum:.6f}")
            lines.append(f"{name}_count{base_lbl} {hist.total_count}")
