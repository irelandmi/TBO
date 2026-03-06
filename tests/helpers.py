"""Shared test helpers for agentic observability tests."""

from __future__ import annotations

from agentic_observability.models import ErrorInfo, ToolCallRecord
from agentic_observability.taxonomy import Intent, Phase, Scope


def make_record(
    intent: Intent = Intent.OBSERVE,
    phase: Phase = Phase.EXECUTION,
    scope: Scope = Scope.LOCAL,
    tool_name: str = "test_tool",
    agent_id: str = "agent-1",
    session_id: str = "session-1",
    duration_ms: int = 100,
    detail: str = "",
    error: ErrorInfo | None = None,
    depth: int = 0,
    **kwargs,
) -> ToolCallRecord:
    """Helper to create a ToolCallRecord with defaults."""
    return ToolCallRecord(
        tool_name=tool_name,
        intent=intent,
        phase=phase,
        scope=scope,
        agent_id=agent_id,
        session_id=session_id,
        duration_ms=duration_ms,
        detail=detail,
        error=error,
        depth=depth,
        **kwargs,
    )


def make_greenfield_run(session_id: str = "session-1") -> list[ToolCallRecord]:
    """Create a realistic greenfield build run with ~40 records."""
    records = []

    # Discovery: 11 observe + plan calls
    for i in range(8):
        records.append(make_record(Intent.OBSERVE, Phase.DISCOVERY, session_id=session_id, tool_name="read_file"))
    for i in range(3):
        records.append(make_record(Intent.PLAN, Phase.DISCOVERY, session_id=session_id, tool_name="llm_reason"))

    # Planning: 5 plan + observe calls
    for i in range(3):
        records.append(make_record(Intent.PLAN, Phase.PLANNING, session_id=session_id, tool_name="llm_reason"))
    for i in range(2):
        records.append(make_record(Intent.OBSERVE, Phase.PLANNING, session_id=session_id, tool_name="read_file"))

    # Execution: 10 act + 3 observe + 4 validate calls
    for i in range(10):
        records.append(make_record(Intent.ACT, Phase.EXECUTION, session_id=session_id, tool_name="write_file"))
    for i in range(3):
        records.append(make_record(Intent.OBSERVE, Phase.EXECUTION, session_id=session_id, tool_name="read_file"))
    for i in range(4):
        records.append(make_record(Intent.VALIDATE, Phase.EXECUTION, session_id=session_id, tool_name="run_tests"))

    # Verification: 3 validate + 1 observe
    for i in range(3):
        records.append(make_record(Intent.VALIDATE, Phase.VERIFICATION, session_id=session_id, tool_name="run_tests"))
    records.append(make_record(Intent.OBSERVE, Phase.VERIFICATION, session_id=session_id, tool_name="read_file"))

    # Delivery: 2 report + 1 delegate
    for i in range(2):
        records.append(make_record(Intent.REPORT, Phase.DELIVERY, session_id=session_id, tool_name="return_result"))
    records.append(make_record(Intent.DELEGATE, Phase.DELIVERY, session_id=session_id, tool_name="spawn_agent"))

    return records


def make_debug_run(session_id: str = "session-2") -> list[ToolCallRecord]:
    """Create a realistic debug/fix run with ~25 records."""
    records = []

    # Heavy discovery
    for i in range(10):
        records.append(make_record(Intent.OBSERVE, Phase.DISCOVERY, session_id=session_id, tool_name="read_file"))
    for i in range(3):
        records.append(make_record(Intent.PLAN, Phase.DISCOVERY, session_id=session_id, tool_name="llm_reason"))

    # Execution: some fixes
    for i in range(4):
        records.append(make_record(Intent.ACT, Phase.EXECUTION, session_id=session_id, tool_name="edit_file"))
    for i in range(2):
        records.append(make_record(Intent.OBSERVE, Phase.EXECUTION, session_id=session_id, tool_name="read_file"))

    # Heavy verification
    for i in range(5):
        records.append(make_record(Intent.VALIDATE, Phase.VERIFICATION, session_id=session_id, tool_name="run_tests"))

    # Delivery
    records.append(make_record(Intent.REPORT, Phase.DELIVERY, session_id=session_id, tool_name="return_result"))

    return records
