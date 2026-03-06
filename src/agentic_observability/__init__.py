"""
Agentic Observability Framework v1.0.0

A universal framework for classifying, monitoring, and analyzing tool calls
in any agentic system.
"""

from agentic_observability.taxonomy import Intent, Phase, Scope
from agentic_observability.models import ToolCallRecord, Chapter, SessionHealth
from agentic_observability.cohorts import TaskCohort, CohortClassifier, CohortRegistry
from agentic_observability.drift import DriftDetector, ResidualResult
from agentic_observability.segmentation import SessionSegmenter, TransitionType
from agentic_observability.alerting import AlertEngine, Severity, Alert
from agentic_observability.guardrails import GuardrailEngine, Violation
from agentic_observability.instrumentation import (
    observe_tool_call,
    IntentClassifier,
    PhaseTracker,
)
from agentic_observability.analytics import RunAnalytics, SessionAnalytics
from agentic_observability.store import EventStore, InMemoryEventStore

__version__ = "1.0.0"

__all__ = [
    # Taxonomy
    "Intent",
    "Phase",
    "Scope",
    # Models
    "ToolCallRecord",
    "Chapter",
    "SessionHealth",
    # Cohorts
    "TaskCohort",
    "CohortClassifier",
    "CohortRegistry",
    # Drift
    "DriftDetector",
    "ResidualResult",
    # Segmentation
    "SessionSegmenter",
    "TransitionType",
    # Alerting
    "AlertEngine",
    "Severity",
    "Alert",
    # Guardrails
    "GuardrailEngine",
    "Violation",
    # Instrumentation
    "observe_tool_call",
    "IntentClassifier",
    "PhaseTracker",
    # Analytics
    "RunAnalytics",
    "SessionAnalytics",
    # Storage
    "EventStore",
    "InMemoryEventStore",
]
