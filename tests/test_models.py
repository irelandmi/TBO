"""Tests for data models — ToolCallRecord, IntentDistribution, SessionHealth."""

from agentic_observability.models import (
    ErrorInfo,
    IntentDistribution,
    SessionHealth,
    ToolCallRecord,
)
from agentic_observability.taxonomy import Intent, Phase, Scope

from tests.helpers import make_record, make_greenfield_run


class TestToolCallRecord:
    def test_creation(self):
        r = make_record(tool_name="read_file", detail="Read config")
        assert r.tool_name == "read_file"
        assert r.intent == Intent.OBSERVE
        assert r.id  # auto-generated
        assert r.timestamp  # auto-generated

    def test_to_dict(self):
        r = make_record(tool_name="write_file", intent=Intent.ACT)
        d = r.to_dict()
        assert d["tool_name"] == "write_file"
        assert d["intent"] == "act"
        assert d["phase"] == "execution"
        assert d["scope"] == "local"

    def test_roundtrip(self):
        original = make_record(
            tool_name="query_warehouse",
            intent=Intent.OBSERVE,
            scope=Scope.EXTERNAL,
            error=ErrorInfo(code="TIMEOUT", message="Query timed out", recoverable=True),
        )
        d = original.to_dict()
        restored = ToolCallRecord.from_dict(d)
        assert restored.tool_name == original.tool_name
        assert restored.intent == original.intent
        assert restored.error is not None
        assert restored.error.code == "TIMEOUT"

    def test_error_serialization(self):
        r = make_record(error=ErrorInfo(code="E001", message="fail", recoverable=False))
        d = r.to_dict()
        assert d["error"]["code"] == "E001"
        assert d["error"]["recoverable"] is False


class TestIntentDistribution:
    def test_from_records(self):
        records = make_greenfield_run()
        dist = IntentDistribution.from_records(records)
        # Should sum to ~1.0
        total = sum(dist.as_vector())
        assert abs(total - 1.0) < 0.001

    def test_as_dict(self):
        dist = IntentDistribution(observe=0.3, plan=0.1, act=0.2, validate=0.2, delegate=0.1, report=0.1)
        d = dist.as_dict()
        assert d["observe"] == 0.3
        assert len(d) == 6

    def test_from_dict(self):
        d = {"observe": 0.5, "plan": 0.1, "act": 0.2, "validate": 0.1, "delegate": 0.05, "report": 0.05}
        dist = IntentDistribution.from_dict(d)
        assert dist.observe == 0.5

    def test_normalized(self):
        dist = IntentDistribution(observe=5, plan=2, act=3, validate=0, delegate=0, report=0)
        n = dist.normalized()
        assert abs(sum(n.as_vector()) - 1.0) < 0.001

    def test_empty_records(self):
        dist = IntentDistribution.from_records([])
        assert all(v == 0.0 for v in dist.as_vector())


class TestSessionHealth:
    def test_planned_reactive_ratio(self):
        h = SessionHealth(session_id="s1", planned_transitions=6, reactive_transitions=2)
        assert h.planned_reactive_ratio == 3.0

    def test_planned_reactive_ratio_no_reactive(self):
        h = SessionHealth(session_id="s1", planned_transitions=5, reactive_transitions=0)
        assert h.planned_reactive_ratio == float("inf")

    def test_health_status_healthy(self):
        h = SessionHealth(session_id="s1", planned_transitions=4, reactive_transitions=1)
        assert h.health_status == "healthy"

    def test_health_status_critical_return(self):
        h = SessionHealth(session_id="s1", return_completeness=0.5)
        assert h.health_status == "critical"

    def test_health_status_critical_detour(self):
        h = SessionHealth(session_id="s1", max_detour_depth=4)
        assert h.health_status == "critical"

    def test_health_status_warning_detour(self):
        h = SessionHealth(session_id="s1", max_detour_depth=3)
        assert h.health_status == "warning"
