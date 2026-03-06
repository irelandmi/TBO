"""Tests for the taxonomy module — Intent, Phase, Scope enums."""

from agentic_observability.taxonomy import Intent, Phase, Scope


class TestIntent:
    def test_all_values(self):
        assert set(i.value for i in Intent) == {
            "observe", "plan", "act", "validate", "delegate", "report"
        }

    def test_from_string(self):
        assert Intent("observe") == Intent.OBSERVE
        assert Intent("act") == Intent.ACT


class TestPhase:
    def test_ordering(self):
        assert Phase.DISCOVERY.order < Phase.PLANNING.order
        assert Phase.PLANNING.order < Phase.EXECUTION.order
        assert Phase.EXECUTION.order < Phase.VERIFICATION.order
        assert Phase.VERIFICATION.order < Phase.DELIVERY.order

    def test_typical_intents(self):
        assert Intent.OBSERVE in Phase.DISCOVERY.typical_intents
        assert Intent.ACT in Phase.EXECUTION.typical_intents
        assert Intent.VALIDATE in Phase.VERIFICATION.typical_intents
        assert Intent.REPORT in Phase.DELIVERY.typical_intents


class TestScope:
    def test_latency_profiles(self):
        assert Scope.INTERNAL.latency_profile == "low"
        assert Scope.LOCAL.latency_profile == "low"
        assert Scope.EXTERNAL.latency_profile == "variable"
        assert Scope.INTERAGENT.latency_profile == "variable"

    def test_failure_risks(self):
        assert Scope.INTERNAL.failure_risk == "low"
        assert Scope.EXTERNAL.failure_risk == "medium"
