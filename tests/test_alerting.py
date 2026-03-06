"""Tests for the alerting engine."""

from agentic_observability.alerting import AlertEngine, Severity
from agentic_observability.models import SessionHealth
from agentic_observability.taxonomy import Intent, Phase

from tests.helpers import make_record, make_greenfield_run


class TestRunAlerts:
    def test_no_alerts_healthy_run(self):
        engine = AlertEngine()
        records = make_greenfield_run()
        alerts = engine.evaluate_run(records, "greenfield")
        # A healthy-ish greenfield run should not produce critical alerts
        critical = [a for a in alerts if a.severity == Severity.CRITICAL]
        assert len(critical) == 0

    def test_validate_collapse_alert(self):
        engine = AlertEngine()
        # 10 acts, 0 validates
        records = [make_record(Intent.ACT, Phase.EXECUTION) for _ in range(10)] + [
            make_record(Intent.OBSERVE, Phase.DISCOVERY) for _ in range(5)
        ]
        alerts = engine.evaluate_run(records, "greenfield")
        rule_names = [a.rule for a in alerts]
        assert "validate_collapse" in rule_names

    def test_act_without_validate_alert(self):
        engine = AlertEngine()
        # 8 consecutive acts (greenfield max is 5)
        records = [make_record(Intent.ACT, Phase.EXECUTION) for _ in range(8)] + [
            make_record(Intent.OBSERVE, Phase.DISCOVERY) for _ in range(5)
        ] + [
            make_record(Intent.VALIDATE, Phase.VERIFICATION) for _ in range(5)
        ]
        alerts = engine.evaluate_run(records, "greenfield")
        rule_names = [a.rule for a in alerts]
        assert "act_without_validate" in rule_names

    def test_delegation_explosion_alert(self):
        engine = AlertEngine()
        # 50% delegate calls (greenfield max is 20%)
        records = [make_record(Intent.DELEGATE, Phase.EXECUTION) for _ in range(5)] + [
            make_record(Intent.ACT, Phase.EXECUTION) for _ in range(3)
        ] + [
            make_record(Intent.OBSERVE, Phase.DISCOVERY) for _ in range(2)
        ]
        alerts = engine.evaluate_run(records, "greenfield")
        rule_names = [a.rule for a in alerts]
        assert "delegation_explosion" in rule_names

    def test_unknown_cohort_info_alert(self):
        engine = AlertEngine()
        alerts = engine.evaluate_run([], "nonexistent")
        assert len(alerts) == 1
        assert alerts[0].severity == Severity.INFO
        assert alerts[0].rule == "unknown_cohort"


class TestSessionAlerts:
    def test_deep_detour_warning(self):
        engine = AlertEngine()
        health = SessionHealth(session_id="s1", max_detour_depth=3)
        alerts = engine.evaluate_session(health)
        assert any(a.rule == "session_detour_depth" for a in alerts)

    def test_incomplete_return_critical(self):
        engine = AlertEngine()
        health = SessionHealth(
            session_id="s1",
            reactive_transitions=3,
            return_transitions=1,
            return_completeness=0.33,
        )
        alerts = engine.evaluate_session(health)
        critical = [a for a in alerts if a.rule == "incomplete_return"]
        assert len(critical) == 1
        assert critical[0].severity == Severity.CRITICAL

    def test_healthy_session_no_alerts(self):
        engine = AlertEngine()
        health = SessionHealth(session_id="s1")
        alerts = engine.evaluate_session(health)
        assert len(alerts) == 0
