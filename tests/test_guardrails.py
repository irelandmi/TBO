"""Tests for the guardrails engine."""

from agentic_observability.guardrails import Enforcement, GuardrailEngine, Violation
from agentic_observability.taxonomy import Intent, Phase

from tests.helpers import make_record


class TestActRateLimit:
    def test_blocks_after_consecutive_acts(self):
        engine = GuardrailEngine()
        records = [make_record(Intent.ACT, Phase.EXECUTION) for _ in range(6)]
        violation = engine.check_before_call(Intent.ACT, records, "greenfield")
        assert violation is not None
        assert violation.guardrail == "act_rate_limit"
        assert violation.enforcement == Enforcement.SOFT_BLOCK

    def test_allows_after_validate(self):
        engine = GuardrailEngine()
        records = [
            make_record(Intent.ACT, Phase.EXECUTION),
            make_record(Intent.ACT, Phase.EXECUTION),
            make_record(Intent.VALIDATE, Phase.VERIFICATION),
        ]
        violation = engine.check_before_call(Intent.ACT, records, "greenfield")
        assert violation is None

    def test_allows_observe_intent(self):
        engine = GuardrailEngine()
        records = [make_record(Intent.ACT, Phase.EXECUTION) for _ in range(10)]
        violation = engine.check_before_call(Intent.OBSERVE, records, "greenfield")
        assert violation is None


class TestDelegationBudget:
    def test_blocks_over_budget(self):
        engine = GuardrailEngine()
        # Already 5 delegates out of 10 calls = 50%
        records = [make_record(Intent.DELEGATE) for _ in range(5)] + [
            make_record(Intent.ACT) for _ in range(5)
        ]
        violation = engine.check_before_call(Intent.DELEGATE, records, "greenfield")
        assert violation is not None
        assert violation.guardrail == "delegation_budget"

    def test_allows_within_budget(self):
        engine = GuardrailEngine()
        records = [make_record(Intent.DELEGATE)] + [make_record(Intent.ACT) for _ in range(20)]
        violation = engine.check_before_call(Intent.DELEGATE, records, "greenfield")
        assert violation is None


class TestValidateGate:
    def test_blocks_delivery_without_validation(self):
        engine = GuardrailEngine()
        records = [make_record(Intent.ACT, Phase.EXECUTION) for _ in range(10)]
        violation = engine.check_before_delivery(records, "greenfield")
        assert violation is not None
        assert violation.guardrail == "validate_gate"
        assert violation.enforcement == Enforcement.HARD_BLOCK

    def test_allows_delivery_with_validation(self):
        engine = GuardrailEngine()
        records = [make_record(Intent.ACT, Phase.EXECUTION) for _ in range(5)] + [
            make_record(Intent.VALIDATE, Phase.VERIFICATION) for _ in range(5)
        ]
        violation = engine.check_before_delivery(records, "greenfield")
        assert violation is None


class TestPhaseCompleteness:
    def test_warns_on_few_phases(self):
        engine = GuardrailEngine()
        records = [
            make_record(Intent.ACT, Phase.EXECUTION),
            make_record(Intent.VALIDATE, Phase.VERIFICATION),
        ]
        violation = engine.check_phase_completeness(records)
        assert violation is not None
        assert violation.enforcement == Enforcement.WARNING

    def test_no_warning_on_complete_phases(self):
        engine = GuardrailEngine()
        records = [
            make_record(Intent.OBSERVE, Phase.DISCOVERY),
            make_record(Intent.PLAN, Phase.PLANNING),
            make_record(Intent.ACT, Phase.EXECUTION),
            make_record(Intent.VALIDATE, Phase.VERIFICATION),
        ]
        violation = engine.check_phase_completeness(records)
        assert violation is None


class TestResidualCircuitBreaker:
    def test_trips_after_consecutive(self):
        engine = GuardrailEngine()
        for mag in [0.20, 0.18, 0.22]:
            v = engine.check_residual_circuit_breaker("greenfield", mag)
        assert v is not None
        assert v.guardrail == "residual_circuit_breaker"
        assert v.enforcement == Enforcement.HARD_BLOCK

    def test_resets_on_normal(self):
        engine = GuardrailEngine()
        engine.check_residual_circuit_breaker("greenfield", 0.20)
        engine.check_residual_circuit_breaker("greenfield", 0.20)
        # Normal run resets counter
        engine.check_residual_circuit_breaker("greenfield", 0.05)
        v = engine.check_residual_circuit_breaker("greenfield", 0.20)
        assert v is None  # Only 1 consecutive, not 3


class TestViolation:
    def test_should_block(self):
        v = Violation(guardrail="test", enforcement=Enforcement.HARD_BLOCK, message="blocked")
        assert v.should_block

        v2 = Violation(guardrail="test", enforcement=Enforcement.WARNING, message="warned")
        assert not v2.should_block
