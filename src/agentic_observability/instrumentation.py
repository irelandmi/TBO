"""
Instrumentation Utilities — decorators and classifiers for adding observability.

Provides the minimal-viable instrumentation path:
1. Tool call decorator for automatic recording
2. Intent classifier (rules-based with optional LLM override)
3. Phase tracker (state machine through lifecycle phases)
"""

from __future__ import annotations

import functools
import re
import time
import uuid
from typing import Any, Callable

from agentic_observability.models import ErrorInfo, ToolCallRecord
from agentic_observability.taxonomy import Intent, Phase, Scope


class IntentClassifier:
    """Classifies tool calls into intents using rules and optional context overrides.

    Default strategy: map tool names to intents. Override with context-aware rules.
    """

    def __init__(self) -> None:
        self._tool_defaults: dict[str, Intent] = {}
        self._overrides: list[tuple[str, Callable[[dict[str, Any]], bool], Intent]] = []

    def register_default(self, tool_name: str, intent: Intent) -> None:
        """Register a default intent for a tool name."""
        self._tool_defaults[tool_name] = intent

    def register_defaults(self, mappings: dict[str, Intent]) -> None:
        """Register multiple default intent mappings."""
        self._tool_defaults.update(mappings)

    def register_override(
        self,
        tool_name: str,
        condition: Callable[[dict[str, Any]], bool],
        intent: Intent,
    ) -> None:
        """Register a context-aware override for a tool.

        Args:
            tool_name: The tool to apply the override to.
            condition: A function that takes tool_parameters and returns True
                       if the override should apply.
            intent: The intent to use when the condition is met.
        """
        self._overrides.append((tool_name, condition, intent))

    def classify(
        self,
        tool_name: str,
        tool_parameters: dict[str, Any] | None = None,
        recent_records: list[ToolCallRecord] | None = None,
    ) -> Intent:
        """Classify a tool call's intent.

        Args:
            tool_name: Name of the tool being called.
            tool_parameters: Parameters passed to the tool.
            recent_records: Recent tool call records for context-aware classification.

        Returns:
            The classified Intent.
        """
        params = tool_parameters or {}

        # Check overrides first (most specific)
        for override_tool, condition, intent in self._overrides:
            if override_tool == tool_name:
                try:
                    if condition(params):
                        return intent
                except Exception:
                    continue

        # Check if reading a recently written resource (validate pattern)
        if recent_records and tool_name in self._tool_defaults:
            default = self._tool_defaults[tool_name]
            if default == Intent.OBSERVE:
                # If the same resource was written recently, this is validation
                resource = self._extract_resource(params)
                if resource:
                    for rec in reversed(recent_records[-10:]):
                        if rec.intent == Intent.ACT and resource in str(rec.tool_parameters):
                            return Intent.VALIDATE

        # Fall back to default
        return self._tool_defaults.get(tool_name, Intent.OBSERVE)

    @staticmethod
    def _extract_resource(params: dict[str, Any]) -> str | None:
        """Try to extract a resource identifier from parameters."""
        for key in ("file", "path", "file_path", "table", "resource", "url", "query"):
            if key in params:
                return str(params[key])
        return None

    @classmethod
    def with_common_defaults(cls) -> IntentClassifier:
        """Create a classifier with common tool->intent mappings."""
        c = cls()
        c.register_defaults({
            # Observe tools
            "read_file": Intent.OBSERVE,
            "list_directory": Intent.OBSERVE,
            "search": Intent.OBSERVE,
            "grep": Intent.OBSERVE,
            "glob": Intent.OBSERVE,
            "web_fetch": Intent.OBSERVE,
            "web_search": Intent.OBSERVE,
            "query_warehouse": Intent.OBSERVE,
            "get_status": Intent.OBSERVE,
            # Plan tools
            "llm_reason": Intent.PLAN,
            "generate_plan": Intent.PLAN,
            "decompose_task": Intent.PLAN,
            # Act tools
            "write_file": Intent.ACT,
            "edit_file": Intent.ACT,
            "create_file": Intent.ACT,
            "delete_file": Intent.ACT,
            "execute_command": Intent.ACT,
            "run_build": Intent.ACT,
            "deploy": Intent.ACT,
            # Validate tools
            "run_tests": Intent.VALIDATE,
            "run_linter": Intent.VALIDATE,
            "type_check": Intent.VALIDATE,
            "diff": Intent.VALIDATE,
            # Delegate tools
            "spawn_agent": Intent.DELEGATE,
            "request_review": Intent.DELEGATE,
            "forward_task": Intent.DELEGATE,
            # Report tools
            "return_result": Intent.REPORT,
            "log_progress": Intent.REPORT,
            "stream_status": Intent.REPORT,
        })

        # Context-aware overrides
        c.register_override(
            "query_warehouse",
            lambda p: bool(re.search(
                r"\b(CREATE|ALTER|DROP|INSERT|UPDATE|DELETE)\b",
                str(p.get("query", "")),
                re.IGNORECASE,
            )),
            Intent.ACT,
        )

        return c


class PhaseTracker:
    """Tracks the current lifecycle phase using a state machine.

    Transitions through phases based on intent patterns:
    Discovery -> Planning -> Execution -> Verification -> Delivery
    """

    def __init__(self) -> None:
        self._current_phase = Phase.DISCOVERY
        self._intent_counts: dict[Phase, dict[Intent, int]] = {p: {} for p in Phase}
        self._call_count = 0

    @property
    def current_phase(self) -> Phase:
        return self._current_phase

    def advance(self, intent: Intent) -> Phase:
        """Record an intent and potentially advance the phase.

        Returns the current phase after considering the new intent.
        """
        self._call_count += 1

        # Track intent within current phase first
        counts = self._intent_counts[self._current_phase]
        counts[intent] = counts.get(intent, 0) + 1

        # Then check for phase transition
        new_phase = self._maybe_transition(intent)
        if new_phase != self._current_phase:
            self._current_phase = new_phase

        return self._current_phase

    def _maybe_transition(self, intent: Intent) -> Phase:
        """Determine if we should transition to a new phase."""
        current = self._current_phase

        if current == Phase.DISCOVERY:
            # Move to Planning when we see Plan intents after some Observe
            observe_count = self._intent_counts[current].get(Intent.OBSERVE, 0)
            if intent == Intent.PLAN and observe_count >= 2:
                return Phase.PLANNING
            # Skip to Execution if we see Act early
            if intent == Intent.ACT:
                return Phase.EXECUTION

        elif current == Phase.PLANNING:
            # Move to Execution when we see Act intents
            if intent == Intent.ACT:
                return Phase.EXECUTION

        elif current == Phase.EXECUTION:
            # Move to Verification when we see consecutive validates
            # (i.e., current intent is Validate and we've already seen at least one)
            validate_count = self._intent_counts[current].get(Intent.VALIDATE, 0)
            if intent == Intent.VALIDATE and validate_count >= 2:
                return Phase.VERIFICATION

        elif current == Phase.VERIFICATION:
            # Move to Delivery when we see Report intents
            if intent == Intent.REPORT:
                return Phase.DELIVERY

        return current

    def reset(self) -> None:
        """Reset the phase tracker."""
        self._current_phase = Phase.DISCOVERY
        self._intent_counts = {p: {} for p in Phase}
        self._call_count = 0


def observe_tool_call(
    tool_name: str | None = None,
    intent: Intent | None = None,
    scope: Scope = Scope.LOCAL,
    agent_id: str = "default",
    session_id: str | None = None,
    classifier: IntentClassifier | None = None,
    phase_tracker: PhaseTracker | None = None,
    collector: list[ToolCallRecord] | None = None,
) -> Callable:
    """Decorator that wraps a tool function with observability instrumentation.

    Usage:
        records = []
        classifier = IntentClassifier.with_common_defaults()
        tracker = PhaseTracker()

        @observe_tool_call(
            tool_name="read_file",
            scope=Scope.LOCAL,
            classifier=classifier,
            phase_tracker=tracker,
            collector=records,
        )
        def read_file(path: str) -> str:
            return open(path).read()
    """
    _session = session_id or str(uuid.uuid4())

    def decorator(func: Callable) -> Callable:
        @functools.wraps(func)
        def wrapper(*args: Any, **kwargs: Any) -> Any:
            name = tool_name or func.__name__
            params = kwargs.copy()

            # Classify intent
            if intent is not None:
                classified_intent = intent
            elif classifier is not None:
                recent = collector[-10:] if collector else None
                classified_intent = classifier.classify(name, params, recent)
            else:
                classified_intent = Intent.OBSERVE

            # Track phase
            phase = Phase.EXECUTION
            if phase_tracker is not None:
                phase = phase_tracker.advance(classified_intent)

            # Execute and time
            start = time.monotonic()
            error_info = None
            try:
                result = func(*args, **kwargs)
                return result
            except Exception as e:
                error_info = ErrorInfo(
                    code=type(e).__name__,
                    message=str(e),
                    recoverable=True,
                )
                raise
            finally:
                duration = int((time.monotonic() - start) * 1000)
                record = ToolCallRecord(
                    tool_name=name,
                    intent=classified_intent,
                    phase=phase,
                    scope=scope,
                    agent_id=agent_id,
                    session_id=_session,
                    tool_parameters=params,
                    detail=f"{name}({', '.join(f'{k}={v!r}' for k, v in params.items())})",
                    duration_ms=duration,
                    error=error_info,
                )
                if collector is not None:
                    collector.append(record)

        return wrapper
    return decorator
