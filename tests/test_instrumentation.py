"""Tests for instrumentation utilities — classifiers, phase tracker, decorator."""

from agentic_observability.instrumentation import (
    IntentClassifier,
    PhaseTracker,
    observe_tool_call,
)
from agentic_observability.taxonomy import Intent, Phase, Scope


class TestIntentClassifier:
    def test_common_defaults(self):
        c = IntentClassifier.with_common_defaults()
        assert c.classify("read_file") == Intent.OBSERVE
        assert c.classify("write_file") == Intent.ACT
        assert c.classify("run_tests") == Intent.VALIDATE
        assert c.classify("spawn_agent") == Intent.DELEGATE
        assert c.classify("llm_reason") == Intent.PLAN
        assert c.classify("return_result") == Intent.REPORT

    def test_unknown_tool_defaults_to_observe(self):
        c = IntentClassifier()
        assert c.classify("unknown_tool") == Intent.OBSERVE

    def test_context_override_sql_dml(self):
        c = IntentClassifier.with_common_defaults()
        result = c.classify("query_warehouse", {"query": "INSERT INTO table VALUES (1)"})
        assert result == Intent.ACT

    def test_context_override_sql_select(self):
        c = IntentClassifier.with_common_defaults()
        result = c.classify("query_warehouse", {"query": "SELECT * FROM table"})
        assert result == Intent.OBSERVE

    def test_validate_pattern_recent_write(self):
        from tests.helpers import make_record

        c = IntentClassifier.with_common_defaults()
        # Simulate: write_file("config.yaml"), then read_file("config.yaml")
        recent = [make_record(Intent.ACT, tool_name="write_file", tool_parameters={"file_path": "config.yaml"})]
        result = c.classify("read_file", {"file_path": "config.yaml"}, recent)
        assert result == Intent.VALIDATE

    def test_custom_registration(self):
        c = IntentClassifier()
        c.register_default("my_tool", Intent.DELEGATE)
        assert c.classify("my_tool") == Intent.DELEGATE


class TestPhaseTracker:
    def test_starts_in_discovery(self):
        tracker = PhaseTracker()
        assert tracker.current_phase == Phase.DISCOVERY

    def test_discovery_to_planning(self):
        tracker = PhaseTracker()
        tracker.advance(Intent.OBSERVE)
        tracker.advance(Intent.OBSERVE)
        phase = tracker.advance(Intent.PLAN)
        assert phase == Phase.PLANNING

    def test_planning_to_execution(self):
        tracker = PhaseTracker()
        tracker.advance(Intent.OBSERVE)
        tracker.advance(Intent.OBSERVE)
        tracker.advance(Intent.PLAN)
        phase = tracker.advance(Intent.ACT)
        assert phase == Phase.EXECUTION

    def test_execution_to_verification(self):
        tracker = PhaseTracker()
        # Skip to execution
        tracker.advance(Intent.ACT)
        assert tracker.current_phase == Phase.EXECUTION
        # Add more acts and validates
        tracker.advance(Intent.ACT)
        tracker.advance(Intent.VALIDATE)
        phase = tracker.advance(Intent.VALIDATE)
        assert phase == Phase.VERIFICATION

    def test_verification_to_delivery(self):
        tracker = PhaseTracker()
        tracker.advance(Intent.ACT)  # -> execution
        tracker.advance(Intent.VALIDATE)
        tracker.advance(Intent.VALIDATE)  # -> verification
        phase = tracker.advance(Intent.REPORT)
        assert phase == Phase.DELIVERY

    def test_reset(self):
        tracker = PhaseTracker()
        tracker.advance(Intent.ACT)
        tracker.reset()
        assert tracker.current_phase == Phase.DISCOVERY


class TestObserveToolCallDecorator:
    def test_basic_decoration(self):
        records = []

        @observe_tool_call(
            tool_name="my_read",
            intent=Intent.OBSERVE,
            scope=Scope.LOCAL,
            collector=records,
        )
        def read_data(path="test.txt"):
            return "data"

        result = read_data(path="test.txt")
        assert result == "data"
        assert len(records) == 1
        assert records[0].tool_name == "my_read"
        assert records[0].intent == Intent.OBSERVE

    def test_error_recording(self):
        records = []

        @observe_tool_call(
            tool_name="bad_tool",
            intent=Intent.ACT,
            collector=records,
        )
        def failing_tool():
            raise ValueError("something broke")

        try:
            failing_tool()
        except ValueError:
            pass

        assert len(records) == 1
        assert records[0].error is not None
        assert records[0].error.code == "ValueError"

    def test_duration_tracking(self):
        import time
        records = []

        @observe_tool_call(tool_name="slow_tool", intent=Intent.ACT, collector=records)
        def slow_tool():
            time.sleep(0.05)
            return "done"

        slow_tool()
        assert records[0].duration_ms >= 40  # Allow some tolerance

    def test_with_classifier(self):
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
        def read_file(path=""):
            return "contents"

        read_file(path="test.py")
        assert len(records) == 1
        assert records[0].intent == Intent.OBSERVE
