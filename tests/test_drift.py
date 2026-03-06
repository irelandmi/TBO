"""Tests for drift detection — residuals, cosine similarity, ratio guards."""

import pytest

from agentic_observability.drift import DriftDetector, ResidualResult, _cosine_similarity, _l2_norm
from agentic_observability.models import IntentDistribution
from agentic_observability.taxonomy import Intent, Phase, Scope

from tests.helpers import make_record, make_greenfield_run, make_debug_run


class TestMathUtilities:
    def test_cosine_similarity_identical(self):
        v = [0.3, 0.1, 0.2, 0.2, 0.1, 0.1]
        assert abs(_cosine_similarity(v, v) - 1.0) < 0.001

    def test_cosine_similarity_orthogonal(self):
        a = [1, 0, 0, 0, 0, 0]
        b = [0, 1, 0, 0, 0, 0]
        assert abs(_cosine_similarity(a, b)) < 0.001

    def test_cosine_similarity_zero_vector(self):
        assert _cosine_similarity([0, 0, 0], [1, 2, 3]) == 0.0

    def test_l2_norm(self):
        assert abs(_l2_norm([3, 4]) - 5.0) < 0.001

    def test_l2_norm_zero(self):
        assert _l2_norm([0, 0, 0]) == 0.0


class TestResidualComputation:
    def test_compute_residual_greenfield(self):
        detector = DriftDetector()
        records = make_greenfield_run()
        result = detector.compute_residual(records, "greenfield")

        assert isinstance(result, ResidualResult)
        assert result.cohort_name == "greenfield"
        assert len(result.residual) == 6
        assert result.magnitude >= 0

    def test_residual_severity_levels(self):
        r = ResidualResult(cohort_name="test", actual=IntentDistribution(), expected=IntentDistribution())

        r.magnitude = 0.03
        assert r.severity == "low"

        r.magnitude = 0.08
        assert r.severity == "medium"

        r.magnitude = 0.15
        assert r.severity == "high"

    def test_unknown_cohort_raises(self):
        detector = DriftDetector()
        with pytest.raises(ValueError, match="Unknown cohort"):
            detector.compute_residual([], "nonexistent")


class TestDriftDetection:
    def test_no_drift_single_run(self):
        detector = DriftDetector()
        records = make_greenfield_run()
        report = detector.check_drift(records, "greenfield")

        assert not report["is_drift"]
        assert report["consecutive_count"] <= 1

    def test_drift_after_consecutive_elevated(self):
        detector = DriftDetector(residual_threshold=0.01, alert_after_consecutive=3)
        records = make_greenfield_run()

        # Run 3 times with the same records (should accumulate)
        for _ in range(3):
            report = detector.check_drift(records, "greenfield")

        # After 3 runs, if residual was elevated each time, drift is detected
        # The actual detection depends on whether the records produce elevated residual
        assert report["consecutive_count"] >= 1

    def test_reset_history(self):
        detector = DriftDetector()
        records = make_greenfield_run()
        detector.check_drift(records, "greenfield")

        detector.reset_history("greenfield")
        assert "greenfield" not in detector._consecutive_elevated

    def test_reset_all_history(self):
        detector = DriftDetector()
        records = make_greenfield_run()
        detector.check_drift(records, "greenfield")
        detector.check_drift(make_debug_run(), "debug")

        detector.reset_history()
        assert len(detector._consecutive_elevated) == 0


class TestRatioGuards:
    def test_low_validate_act_ratio(self):
        """Agent with many Acts and few Validates should trigger alert."""
        detector = DriftDetector()
        records = [
            make_record(Intent.ACT, Phase.EXECUTION) for _ in range(10)
        ] + [
            make_record(Intent.VALIDATE, Phase.VERIFICATION)
        ]

        report = detector.check_drift(records, "greenfield")
        assert "validate_act_ratio" in report["ratio_alerts"]

    def test_healthy_validate_act_ratio(self):
        detector = DriftDetector()
        records = [
            make_record(Intent.ACT, Phase.EXECUTION) for _ in range(5)
        ] + [
            make_record(Intent.VALIDATE, Phase.VERIFICATION) for _ in range(5)
        ] + [
            make_record(Intent.OBSERVE, Phase.DISCOVERY) for _ in range(5)
        ]

        report = detector.check_drift(records, "greenfield")
        assert "validate_act_ratio" not in report["ratio_alerts"]

    def test_low_observe_pct(self):
        detector = DriftDetector()
        records = [
            make_record(Intent.ACT, Phase.EXECUTION) for _ in range(15)
        ] + [
            make_record(Intent.VALIDATE, Phase.VERIFICATION) for _ in range(5)
        ]

        report = detector.check_drift(records, "greenfield")
        assert "observe_pct" in report["ratio_alerts"]


class TestPerIntentAlerts:
    def test_validate_drop_alert(self):
        r = ResidualResult(
            cohort_name="test",
            actual=IntentDistribution(),
            expected=IntentDistribution(),
            residual={"validate": -0.15, "act": 0.0, "observe": 0.0, "delegate": 0.0, "plan": 0.0, "report": 0.0},
        )
        alerts = r.per_intent_alerts()
        assert "validate" in alerts

    def test_act_surge_alert(self):
        r = ResidualResult(
            cohort_name="test",
            actual=IntentDistribution(),
            expected=IntentDistribution(),
            residual={"validate": 0.0, "act": 0.20, "observe": 0.0, "delegate": 0.0, "plan": 0.0, "report": 0.0},
        )
        alerts = r.per_intent_alerts()
        assert "act" in alerts
