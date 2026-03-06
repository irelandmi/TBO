"""
Analytics — derived views and metrics for single runs and sessions.

Provides structured data suitable for dashboard rendering:
- Single-run views: trace timeline, intent breakdown, phase-intent heatmap
- Longitudinal views: residual trends, V:A sparklines
- Session views: chapter strips, transition analysis
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from agentic_observability.models import (
    Chapter,
    IntentDistribution,
    SessionHealth,
    ToolCallRecord,
)
from agentic_observability.taxonomy import Intent, Phase, Scope


@dataclass
class IntentBreakdown:
    """Count of calls per intent for a run."""

    counts: dict[str, int] = field(default_factory=dict)
    percentages: dict[str, float] = field(default_factory=dict)
    total: int = 0


@dataclass
class PhaseTimelineEntry:
    """Time/calls spent in each phase."""

    phase: str
    call_count: int
    duration_ms: int
    percentage: float


@dataclass
class HeatmapCell:
    """A cell in the phase-intent heatmap."""

    phase: str
    intent: str
    count: int
    intensity: float  # 0.0 to 1.0


@dataclass
class AgentProfile:
    """Per-agent intent distribution in a multi-agent session."""

    agent_id: str
    call_count: int
    intent_distribution: IntentDistribution
    depth: int


@dataclass
class TraceEntry:
    """A single entry in a trace timeline."""

    id: str
    timestamp: str
    tool_name: str
    intent: str
    phase: str
    scope: str
    duration_ms: int
    detail: str
    agent_id: str
    depth: int
    has_error: bool


class RunAnalytics:
    """Analytics for a single agent run."""

    def __init__(self, records: list[ToolCallRecord]) -> None:
        self.records = records

    def trace_timeline(self) -> list[TraceEntry]:
        """Sequential trace timeline with intent badges and latency."""
        return [
            TraceEntry(
                id=r.id,
                timestamp=r.timestamp,
                tool_name=r.tool_name,
                intent=r.intent.value,
                phase=r.phase.value,
                scope=r.scope.value,
                duration_ms=r.duration_ms,
                detail=r.detail,
                agent_id=r.agent_id,
                depth=r.depth,
                has_error=r.error is not None,
            )
            for r in self.records
        ]

    def intent_breakdown(self) -> IntentBreakdown:
        """Count and percentage of calls per intent."""
        counts: dict[str, int] = {i.value: 0 for i in Intent}
        for r in self.records:
            counts[r.intent.value] += 1

        total = len(self.records)
        percentages = {k: v / total if total > 0 else 0.0 for k, v in counts.items()}

        return IntentBreakdown(counts=counts, percentages=percentages, total=total)

    def phase_timeline(self) -> list[PhaseTimelineEntry]:
        """Time and calls per phase."""
        phase_data: dict[str, dict[str, int]] = {}
        for r in self.records:
            p = r.phase.value
            if p not in phase_data:
                phase_data[p] = {"call_count": 0, "duration_ms": 0}
            phase_data[p]["call_count"] += 1
            phase_data[p]["duration_ms"] += r.duration_ms

        total_calls = len(self.records)
        entries = []
        for phase in Phase:
            p = phase.value
            if p in phase_data:
                entries.append(PhaseTimelineEntry(
                    phase=p,
                    call_count=phase_data[p]["call_count"],
                    duration_ms=phase_data[p]["duration_ms"],
                    percentage=phase_data[p]["call_count"] / total_calls if total_calls else 0.0,
                ))
        return entries

    def phase_intent_heatmap(self) -> list[HeatmapCell]:
        """2D grid with phases as rows and intents as columns."""
        grid: dict[tuple[str, str], int] = {}
        for r in self.records:
            key = (r.phase.value, r.intent.value)
            grid[key] = grid.get(key, 0) + 1

        max_count = max(grid.values()) if grid else 1

        cells = []
        for phase in Phase:
            for intent in Intent:
                count = grid.get((phase.value, intent.value), 0)
                cells.append(HeatmapCell(
                    phase=phase.value,
                    intent=intent.value,
                    count=count,
                    intensity=count / max_count if max_count > 0 else 0.0,
                ))
        return cells

    def agent_profiles(self) -> list[AgentProfile]:
        """Per-agent intent distribution for multi-agent sessions."""
        agents: dict[str, list[ToolCallRecord]] = {}
        for r in self.records:
            agents.setdefault(r.agent_id, []).append(r)

        profiles = []
        for agent_id, agent_records in agents.items():
            dist = IntentDistribution.from_records(agent_records)
            depth = min(r.depth for r in agent_records) if agent_records else 0
            profiles.append(AgentProfile(
                agent_id=agent_id,
                call_count=len(agent_records),
                intent_distribution=dist,
                depth=depth,
            ))
        return sorted(profiles, key=lambda p: p.depth)

    def summary(self) -> dict[str, Any]:
        """Complete run summary for dashboards."""
        breakdown = self.intent_breakdown()
        dist = IntentDistribution.from_records(self.records)
        total_duration = sum(r.duration_ms for r in self.records)
        error_count = sum(1 for r in self.records if r.error is not None)
        phases_seen = list({r.phase.value for r in self.records})

        return {
            "total_calls": len(self.records),
            "total_duration_ms": total_duration,
            "error_count": error_count,
            "intent_distribution": dist.as_dict(),
            "intent_counts": breakdown.counts,
            "phases_seen": phases_seen,
            "agent_count": len({r.agent_id for r in self.records}),
        }


class SessionAnalytics:
    """Analytics for a segmented session with chapters."""

    def __init__(
        self,
        chapters: list[Chapter],
        health: SessionHealth,
        records: list[ToolCallRecord] | None = None,
    ) -> None:
        self.chapters = chapters
        self.health = health
        self.records = records or []

    def chapter_strip(self) -> list[dict[str, Any]]:
        """Chapter strip visualization data."""
        strip = []
        for ch in self.chapters:
            entry: dict[str, Any] = {
                "id": ch.id,
                "label": ch.label,
                "objective": ch.objective,
                "cohort": ch.cohort,
                "call_count": ch.call_count,
                "duration_ms": ch.duration_ms,
                "intent_distribution": ch.intent_distribution.as_dict(),
                "residual_magnitude": ch.residual_magnitude,
            }
            if ch.transition_in:
                entry["transition_in"] = {
                    "type": ch.transition_in.type,
                    "description": ch.transition_in.description,
                }
            if ch.transition_out:
                entry["transition_out"] = {
                    "type": ch.transition_out.type,
                    "description": ch.transition_out.description,
                }
            strip.append(entry)
        return strip

    def transition_analysis(self) -> dict[str, Any]:
        """List of transitions with session health metrics."""
        transitions = []
        for i, ch in enumerate(self.chapters):
            if ch.transition_in:
                transitions.append({
                    "index": i,
                    "type": ch.transition_in.type,
                    "from_chapter": self.chapters[i - 1].label if i > 0 else None,
                    "to_chapter": ch.label,
                })

        return {
            "transitions": transitions,
            "health": {
                "planned_reactive_ratio": self.health.planned_reactive_ratio,
                "return_completeness": self.health.return_completeness,
                "max_detour_depth": self.health.max_detour_depth,
                "chapter_count_ratio": self.health.chapter_count_ratio,
                "avg_chapter_length": self.health.avg_chapter_length,
                "status": self.health.health_status,
            },
        }

    def summary(self) -> dict[str, Any]:
        """Complete session summary."""
        return {
            "session_id": self.health.session_id,
            "total_chapters": self.health.total_chapters,
            "total_calls": sum(ch.call_count for ch in self.chapters),
            "total_duration_ms": sum(ch.duration_ms for ch in self.chapters),
            "chapter_strip": self.chapter_strip(),
            "transition_analysis": self.transition_analysis(),
        }
