"""
Data models for tool call records, chapters, and session health.
"""

from __future__ import annotations

import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any

from agentic_observability.taxonomy import Intent, Phase, Scope


def _new_id() -> str:
    return str(uuid.uuid4())


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


@dataclass
class ErrorInfo:
    """Error information for a failed tool call."""

    code: str
    message: str
    recoverable: bool = True


@dataclass
class ToolCallRecord:
    """Schema for a single tool call event in a trace.

    The atomic unit of observability data. Every tool invocation produces
    exactly one record.
    """

    # Required fields
    tool_name: str
    intent: Intent
    phase: Phase
    scope: Scope
    agent_id: str
    session_id: str
    detail: str = ""
    tool_parameters: dict[str, Any] = field(default_factory=dict)
    duration_ms: int = 0
    depth: int = 0
    parent_call_id: str | None = None

    # Auto-generated
    id: str = field(default_factory=_new_id)
    timestamp: str = field(default_factory=_now_iso)

    # Optional fields
    chapter_id: str | None = None
    cohort: str | None = None
    error: ErrorInfo | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        d: dict[str, Any] = {
            "id": self.id,
            "session_id": self.session_id,
            "timestamp": self.timestamp,
            "agent_id": self.agent_id,
            "intent": self.intent.value,
            "phase": self.phase.value,
            "scope": self.scope.value,
            "tool_name": self.tool_name,
            "tool_parameters": self.tool_parameters,
            "detail": self.detail,
            "duration_ms": self.duration_ms,
            "depth": self.depth,
            "parent_call_id": self.parent_call_id,
        }
        if self.chapter_id is not None:
            d["chapter_id"] = self.chapter_id
        if self.cohort is not None:
            d["cohort"] = self.cohort
        if self.error is not None:
            d["error"] = {
                "code": self.error.code,
                "message": self.error.message,
                "recoverable": self.error.recoverable,
            }
        if self.metadata:
            d["metadata"] = self.metadata
        return d

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> ToolCallRecord:
        error = None
        if "error" in data and data["error"] is not None:
            error = ErrorInfo(**data["error"])
        return cls(
            id=data["id"],
            session_id=data["session_id"],
            timestamp=data["timestamp"],
            agent_id=data["agent_id"],
            intent=Intent(data["intent"]),
            phase=Phase(data["phase"]),
            scope=Scope(data["scope"]),
            tool_name=data["tool_name"],
            tool_parameters=data.get("tool_parameters", {}),
            detail=data.get("detail", ""),
            duration_ms=data.get("duration_ms", 0),
            depth=data.get("depth", 0),
            parent_call_id=data.get("parent_call_id"),
            chapter_id=data.get("chapter_id"),
            cohort=data.get("cohort"),
            error=error,
            metadata=data.get("metadata", {}),
        )


@dataclass
class IntentDistribution:
    """A distribution over the six intent categories.

    Values should sum to ~1.0 (normalized) or represent raw counts.
    """

    observe: float = 0.0
    plan: float = 0.0
    act: float = 0.0
    validate: float = 0.0
    delegate: float = 0.0
    report: float = 0.0

    def as_vector(self) -> list[float]:
        return [
            self.observe,
            self.plan,
            self.act,
            self.validate,
            self.delegate,
            self.report,
        ]

    def as_dict(self) -> dict[str, float]:
        return {
            "observe": self.observe,
            "plan": self.plan,
            "act": self.act,
            "validate": self.validate,
            "delegate": self.delegate,
            "report": self.report,
        }

    @classmethod
    def from_dict(cls, data: dict[str, float]) -> IntentDistribution:
        return cls(
            observe=data.get("observe", 0.0),
            plan=data.get("plan", 0.0),
            act=data.get("act", 0.0),
            validate=data.get("validate", 0.0),
            delegate=data.get("delegate", 0.0),
            report=data.get("report", 0.0),
        )

    @classmethod
    def from_records(cls, records: list[ToolCallRecord]) -> IntentDistribution:
        """Compute normalized intent distribution from a list of tool call records."""
        if not records:
            return cls()
        counts: dict[str, int] = {i.value: 0 for i in Intent}
        for r in records:
            counts[r.intent.value] += 1
        total = len(records)
        return cls(
            observe=counts["observe"] / total,
            plan=counts["plan"] / total,
            act=counts["act"] / total,
            validate=counts["validate"] / total,
            delegate=counts["delegate"] / total,
            report=counts["report"] / total,
        )

    def normalized(self) -> IntentDistribution:
        total = sum(self.as_vector())
        if total == 0:
            return IntentDistribution()
        return IntentDistribution(
            observe=self.observe / total,
            plan=self.plan / total,
            act=self.act / total,
            validate=self.validate / total,
            delegate=self.delegate / total,
            report=self.report / total,
        )


@dataclass
class TransitionInfo:
    """How an agent transitioned between chapters."""

    type: str  # planned, reactive, escalation, return
    description: str = ""
    from_chapter_id: str | None = None
    to_chapter_id: str | None = None


@dataclass
class Chapter:
    """A contiguous block of tool calls serving a single objective."""

    session_id: str
    label: str
    objective: str
    cohort: str
    start_call_id: str
    end_call_id: str
    call_count: int
    duration_ms: int
    intent_distribution: IntentDistribution
    residual_magnitude: float = 0.0
    id: str = field(default_factory=_new_id)
    transition_in: TransitionInfo | None = None
    transition_out: TransitionInfo | None = None


@dataclass
class SessionHealth:
    """Aggregate health metrics for a segmented session."""

    session_id: str
    planned_transitions: int = 0
    reactive_transitions: int = 0
    escalation_transitions: int = 0
    return_transitions: int = 0
    total_chapters: int = 0
    stated_objectives: int = 1
    max_detour_depth: int = 0
    return_completeness: float = 1.0
    avg_chapter_length: float = 0.0

    @property
    def planned_reactive_ratio(self) -> float:
        if self.reactive_transitions == 0:
            return float("inf") if self.planned_transitions > 0 else 0.0
        return self.planned_transitions / self.reactive_transitions

    @property
    def chapter_count_ratio(self) -> float:
        if self.stated_objectives == 0:
            return float("inf")
        return self.total_chapters / self.stated_objectives

    @property
    def health_status(self) -> str:
        """Overall health: healthy, warning, or critical."""
        if self.return_completeness < 1.0:
            return "critical"
        if self.max_detour_depth >= 4:
            return "critical"
        if self.max_detour_depth >= 3:
            return "warning"
        if self.planned_reactive_ratio < 1.0 and self.reactive_transitions > 0:
            return "critical"
        if self.planned_reactive_ratio < 3.0 and self.reactive_transitions > 0:
            return "warning"
        return "healthy"
