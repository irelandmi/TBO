"""
Session Segmentation — detecting chapters and transitions in long sessions.

Long sessions contain multiple objectives. The segmentation system detects
"chapters" — contiguous blocks of tool calls serving a single objective.
"""

from __future__ import annotations

import enum
import re
from dataclasses import dataclass, field

from agentic_observability.drift import _cosine_similarity
from agentic_observability.models import (
    Chapter,
    IntentDistribution,
    SessionHealth,
    ToolCallRecord,
    TransitionInfo,
    _new_id,
)
from agentic_observability.taxonomy import Intent


class TransitionType(enum.Enum):
    """How the agent moved between chapters."""

    PLANNED = "planned"
    """Completed one objective and moved to the next as designed."""

    REACTIVE = "reactive"
    """Discovered a problem and pivoted to address it."""

    ESCALATION = "escalation"
    """Encountered something beyond capabilities and escalated."""

    RETURN = "return"
    """Returned to a previous objective after a detour."""

    @property
    def health_signal(self) -> str:
        return {
            TransitionType.PLANNED: "positive",
            TransitionType.REACTIVE: "neutral_to_negative",
            TransitionType.ESCALATION: "negative",
            TransitionType.RETURN: "positive",
        }[self]

    @property
    def color(self) -> str:
        return {
            TransitionType.PLANNED: "#22c55e",
            TransitionType.REACTIVE: "#f59e0b",
            TransitionType.ESCALATION: "#ef4444",
            TransitionType.RETURN: "#3b82f6",
        }[self]


# Patterns that suggest an agent is self-reporting a chapter boundary
_TRANSITION_PATTERNS = [
    re.compile(r"moving to", re.IGNORECASE),
    re.compile(r"pivoting to", re.IGNORECASE),
    re.compile(r"returning to", re.IGNORECASE),
    re.compile(r"completed .+, starting", re.IGNORECASE),
    re.compile(r"investigating", re.IGNORECASE),
    re.compile(r"detour to fix", re.IGNORECASE),
    re.compile(r"switching to", re.IGNORECASE),
    re.compile(r"now working on", re.IGNORECASE),
]


def _is_self_reported_boundary(record: ToolCallRecord) -> bool:
    """Check if a record is an agent self-reported chapter boundary."""
    if record.intent != Intent.REPORT:
        return False
    text = record.detail.lower()
    return any(p.search(text) for p in _TRANSITION_PATTERNS)


def _window_distribution(records: list[ToolCallRecord]) -> list[float]:
    """Compute intent distribution vector for a window of records."""
    dist = IntentDistribution.from_records(records)
    return dist.as_vector()


@dataclass
class BoundaryCandidate:
    """A candidate chapter boundary detected by the sliding window."""

    index: int
    similarity: float
    is_self_reported: bool = False


class SessionSegmenter:
    """Detects chapter boundaries in a session's tool call sequence.

    Uses a hybrid approach:
    1. Sliding window for real-time candidate boundaries
    2. Agent self-reporting to confirm boundaries
    3. (Optional) LLM classifier for post-session refinement
    """

    def __init__(
        self,
        window_size: int = 6,
        similarity_threshold: float = 0.90,
        min_chapter_length: int = 4,
    ) -> None:
        self.window_size = window_size
        self.similarity_threshold = similarity_threshold
        self.min_chapter_length = min_chapter_length

    def detect_boundaries(
        self,
        records: list[ToolCallRecord],
    ) -> list[int]:
        """Detect chapter boundary indices in a sequence of tool call records.

        Returns a sorted list of indices where new chapters begin.
        Index 0 is always implicitly a boundary (start of first chapter).
        """
        if len(records) <= self.min_chapter_length:
            return [0]

        candidates: list[BoundaryCandidate] = []

        # Method 1: Sliding window
        running_dist: list[float] | None = None
        for i in range(self.window_size, len(records)):
            window = records[i - self.window_size : i]
            window_dist = _window_distribution(window)

            if running_dist is None:
                running_dist = window_dist
                continue

            sim = _cosine_similarity(running_dist, window_dist)
            if sim < self.similarity_threshold:
                candidates.append(BoundaryCandidate(index=i - self.window_size // 2, similarity=sim))

            # Update running average
            alpha = 0.7
            running_dist = [
                alpha * r + (1 - alpha) * w for r, w in zip(running_dist, window_dist)
            ]

        # Method 2: Agent self-report
        for i, record in enumerate(records):
            if _is_self_reported_boundary(record):
                candidates.append(
                    BoundaryCandidate(index=i, similarity=0.0, is_self_reported=True)
                )

        # Merge candidates: prefer self-reported, remove duplicates within min_chapter_length
        boundaries = self._merge_candidates(candidates, len(records))
        return boundaries

    def _merge_candidates(
        self,
        candidates: list[BoundaryCandidate],
        total_records: int,
    ) -> list[int]:
        """Merge boundary candidates, enforcing minimum chapter length."""
        if not candidates:
            return [0]

        # Sort by index, preferring self-reported
        candidates.sort(key=lambda c: (c.index, not c.is_self_reported))

        merged = [0]
        for c in candidates:
            idx = max(0, min(c.index, total_records - 1))
            # Must be at least min_chapter_length from last boundary
            if idx - merged[-1] >= self.min_chapter_length:
                merged.append(idx)

        return sorted(set(merged))

    def segment_session(
        self,
        records: list[ToolCallRecord],
        session_id: str,
        cohort: str = "unknown",
    ) -> list[Chapter]:
        """Segment a session into chapters.

        Args:
            records: All tool call records in the session, ordered by timestamp.
            session_id: The session identifier.
            cohort: Default cohort for chapters.

        Returns:
            List of Chapter objects.
        """
        boundaries = self.detect_boundaries(records)

        chapters: list[Chapter] = []
        for i, start_idx in enumerate(boundaries):
            end_idx = boundaries[i + 1] if i + 1 < len(boundaries) else len(records)
            chapter_records = records[start_idx:end_idx]

            if not chapter_records:
                continue

            dist = IntentDistribution.from_records(chapter_records)

            # Calculate duration
            duration = sum(r.duration_ms for r in chapter_records)

            chapter = Chapter(
                session_id=session_id,
                label=f"Chapter {i + 1}",
                objective=f"Objective segment {i + 1}",
                cohort=cohort,
                start_call_id=chapter_records[0].id,
                end_call_id=chapter_records[-1].id,
                call_count=len(chapter_records),
                duration_ms=duration,
                intent_distribution=dist,
            )
            chapters.append(chapter)

        # Set transitions
        for i in range(1, len(chapters)):
            ttype = self._classify_transition(records, boundaries[i])
            info = TransitionInfo(
                type=ttype.value,
                from_chapter_id=chapters[i - 1].id,
                to_chapter_id=chapters[i].id,
            )
            chapters[i - 1].transition_out = info
            chapters[i].transition_in = info

        return chapters

    def _classify_transition(
        self,
        records: list[ToolCallRecord],
        boundary_idx: int,
    ) -> TransitionType:
        """Classify the transition type at a boundary."""
        # Look at records around the boundary
        before = records[max(0, boundary_idx - 3) : boundary_idx]
        after = records[boundary_idx : min(len(records), boundary_idx + 3)]

        # Check for error-driven transitions (escalation)
        if any(r.error is not None for r in before):
            return TransitionType.ESCALATION

        # Check for reactive transitions (validate revealed an issue)
        if any(r.intent == Intent.VALIDATE for r in before) and any(
            r.error is not None or "fail" in r.detail.lower() for r in before
        ):
            return TransitionType.REACTIVE

        # Check for self-reported boundary
        if boundary_idx < len(records) and _is_self_reported_boundary(records[boundary_idx]):
            detail = records[boundary_idx].detail.lower()
            if "return" in detail:
                return TransitionType.RETURN

        # Check for return (after chapter starts with plan referencing earlier work)
        if after and any(r.intent == Intent.PLAN for r in after):
            if any("return" in r.detail.lower() or "original" in r.detail.lower() for r in after):
                return TransitionType.RETURN

        # Default: planned
        return TransitionType.PLANNED

    def compute_session_health(
        self,
        chapters: list[Chapter],
        session_id: str,
        stated_objectives: int = 1,
    ) -> SessionHealth:
        """Compute aggregate session health metrics from chapters."""
        health = SessionHealth(
            session_id=session_id,
            total_chapters=len(chapters),
            stated_objectives=stated_objectives,
        )

        if not chapters:
            return health

        # Count transition types
        detour_stack: list[int] = []
        current_depth = 0

        for ch in chapters:
            if ch.transition_in:
                ttype = ch.transition_in.type
                if ttype == "planned":
                    health.planned_transitions += 1
                elif ttype == "reactive":
                    health.reactive_transitions += 1
                    current_depth += 1
                    health.max_detour_depth = max(health.max_detour_depth, current_depth)
                elif ttype == "escalation":
                    health.escalation_transitions += 1
                    current_depth += 1
                    health.max_detour_depth = max(health.max_detour_depth, current_depth)
                elif ttype == "return":
                    health.return_transitions += 1
                    current_depth = max(0, current_depth - 1)

        # Return completeness
        detour_count = health.reactive_transitions + health.escalation_transitions
        if detour_count > 0:
            health.return_completeness = min(1.0, health.return_transitions / detour_count)
        else:
            health.return_completeness = 1.0

        # Average chapter length
        call_counts = [ch.call_count for ch in chapters]
        health.avg_chapter_length = sum(call_counts) / len(call_counts) if call_counts else 0.0

        return health
