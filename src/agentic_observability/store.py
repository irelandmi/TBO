"""
Storage Layer — event store and materialized views for observability data.

Provides an abstract EventStore interface and an in-memory implementation.
Production deployments should implement against PostgreSQL, ClickHouse,
BigQuery, or Snowflake.
"""

from __future__ import annotations

import threading
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any

from agentic_observability.models import (
    Chapter,
    IntentDistribution,
    SessionHealth,
    ToolCallRecord,
)
from agentic_observability.taxonomy import Intent, Phase, Scope


class EventStore(ABC):
    """Abstract interface for tool call event storage.

    Append-only store for tool call records. Each record is immutable
    once written. Supports time-range queries and filtering.
    """

    @abstractmethod
    def append(self, record: ToolCallRecord) -> None:
        """Append a single tool call record."""

    @abstractmethod
    def append_batch(self, records: list[ToolCallRecord]) -> None:
        """Append a batch of tool call records."""

    @abstractmethod
    def get_session(self, session_id: str) -> list[ToolCallRecord]:
        """Get all records for a session, ordered by timestamp."""

    @abstractmethod
    def get_by_agent(self, agent_id: str) -> list[ToolCallRecord]:
        """Get all records for an agent."""

    @abstractmethod
    def query(
        self,
        session_id: str | None = None,
        agent_id: str | None = None,
        intent: Intent | None = None,
        phase: Phase | None = None,
        scope: Scope | None = None,
        limit: int = 1000,
    ) -> list[ToolCallRecord]:
        """Query records with filters."""

    @abstractmethod
    def save_chapter(self, chapter: Chapter) -> None:
        """Save a chapter record."""

    @abstractmethod
    def get_chapters(self, session_id: str) -> list[Chapter]:
        """Get all chapters for a session."""

    @abstractmethod
    def save_session_health(self, health: SessionHealth) -> None:
        """Save session health metrics."""

    @abstractmethod
    def get_session_health(self, session_id: str) -> SessionHealth | None:
        """Get session health metrics."""

    @abstractmethod
    def count(self, session_id: str | None = None) -> int:
        """Count records, optionally filtered by session."""


class InMemoryEventStore(EventStore):
    """Thread-safe in-memory event store for development and testing."""

    def __init__(self) -> None:
        self._records: list[ToolCallRecord] = []
        self._chapters: list[Chapter] = []
        self._health: dict[str, SessionHealth] = {}
        self._lock = threading.Lock()

    def append(self, record: ToolCallRecord) -> None:
        with self._lock:
            self._records.append(record)

    def append_batch(self, records: list[ToolCallRecord]) -> None:
        with self._lock:
            self._records.extend(records)

    def get_session(self, session_id: str) -> list[ToolCallRecord]:
        with self._lock:
            return sorted(
                [r for r in self._records if r.session_id == session_id],
                key=lambda r: r.timestamp,
            )

    def get_by_agent(self, agent_id: str) -> list[ToolCallRecord]:
        with self._lock:
            return sorted(
                [r for r in self._records if r.agent_id == agent_id],
                key=lambda r: r.timestamp,
            )

    def query(
        self,
        session_id: str | None = None,
        agent_id: str | None = None,
        intent: Intent | None = None,
        phase: Phase | None = None,
        scope: Scope | None = None,
        limit: int = 1000,
    ) -> list[ToolCallRecord]:
        with self._lock:
            results = self._records
            if session_id is not None:
                results = [r for r in results if r.session_id == session_id]
            if agent_id is not None:
                results = [r for r in results if r.agent_id == agent_id]
            if intent is not None:
                results = [r for r in results if r.intent == intent]
            if phase is not None:
                results = [r for r in results if r.phase == phase]
            if scope is not None:
                results = [r for r in results if r.scope == scope]
            return sorted(results, key=lambda r: r.timestamp)[:limit]

    def save_chapter(self, chapter: Chapter) -> None:
        with self._lock:
            self._chapters.append(chapter)

    def get_chapters(self, session_id: str) -> list[Chapter]:
        with self._lock:
            return [c for c in self._chapters if c.session_id == session_id]

    def save_session_health(self, health: SessionHealth) -> None:
        with self._lock:
            self._health[health.session_id] = health

    def get_session_health(self, session_id: str) -> SessionHealth | None:
        with self._lock:
            return self._health.get(session_id)

    def count(self, session_id: str | None = None) -> int:
        with self._lock:
            if session_id is None:
                return len(self._records)
            return sum(1 for r in self._records if r.session_id == session_id)

    def clear(self) -> None:
        """Clear all stored data."""
        with self._lock:
            self._records.clear()
            self._chapters.clear()
            self._health.clear()


@dataclass
class RunSummaryView:
    """Materialized view: per-run intent distribution, residuals, health metrics."""

    session_id: str
    cohort: str
    total_calls: int
    intent_distribution: IntentDistribution
    residual_magnitude: float
    validate_act_ratio: float
    error_count: int
    phases_seen: list[str]


@dataclass
class CohortBaselineView:
    """Materialized view: rolling baseline fingerprints per cohort."""

    cohort_name: str
    fingerprint: IntentDistribution
    sample_count: int
    std_devs: dict[str, float] = field(default_factory=dict)


class MaterializedViewManager:
    """Manages materialized views derived from the event store.

    Pre-computes aggregations for dashboard performance:
    - run_summaries: Per-run intent distribution, residuals, health metrics
    - cohort_baselines: Rolling baseline fingerprints per cohort
    """

    def __init__(self, store: EventStore) -> None:
        self._store = store
        self._run_summaries: list[RunSummaryView] = []
        self._cohort_baselines: dict[str, CohortBaselineView] = {}

    def refresh_run_summary(
        self,
        session_id: str,
        cohort: str,
        residual_magnitude: float = 0.0,
    ) -> RunSummaryView:
        """Compute and store a run summary."""
        records = self._store.get_session(session_id)
        dist = IntentDistribution.from_records(records)

        act_count = sum(1 for r in records if r.intent == Intent.ACT)
        val_count = sum(1 for r in records if r.intent == Intent.VALIDATE)
        va_ratio = val_count / act_count if act_count > 0 else float("inf")

        summary = RunSummaryView(
            session_id=session_id,
            cohort=cohort,
            total_calls=len(records),
            intent_distribution=dist,
            residual_magnitude=residual_magnitude,
            validate_act_ratio=va_ratio,
            error_count=sum(1 for r in records if r.error is not None),
            phases_seen=list({r.phase.value for r in records}),
        )
        self._run_summaries.append(summary)
        return summary

    def get_run_summaries(self, cohort: str | None = None) -> list[RunSummaryView]:
        """Get run summaries, optionally filtered by cohort."""
        if cohort is None:
            return list(self._run_summaries)
        return [s for s in self._run_summaries if s.cohort == cohort]

    def update_cohort_baseline(
        self,
        cohort_name: str,
        new_fingerprint: IntentDistribution,
        alpha: float = 0.3,
    ) -> CohortBaselineView:
        """Update a cohort baseline using exponential moving average.

        Args:
            cohort_name: The cohort to update.
            new_fingerprint: The fingerprint from a recent healthy run.
            alpha: Blend factor (0-1). Higher = more weight on new data.
        """
        existing = self._cohort_baselines.get(cohort_name)

        if existing is None:
            view = CohortBaselineView(
                cohort_name=cohort_name,
                fingerprint=new_fingerprint,
                sample_count=1,
            )
        else:
            old = existing.fingerprint.as_vector()
            new = new_fingerprint.as_vector()
            blended = [alpha * n + (1 - alpha) * o for o, n in zip(old, new)]

            intent_names = ["observe", "plan", "act", "validate", "delegate", "report"]
            blended_dict = dict(zip(intent_names, blended))

            view = CohortBaselineView(
                cohort_name=cohort_name,
                fingerprint=IntentDistribution.from_dict(blended_dict),
                sample_count=existing.sample_count + 1,
            )

        self._cohort_baselines[cohort_name] = view
        return view

    def get_cohort_baseline(self, cohort_name: str) -> CohortBaselineView | None:
        return self._cohort_baselines.get(cohort_name)
