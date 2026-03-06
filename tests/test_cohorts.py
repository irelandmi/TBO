"""Tests for the cohort system — classification and registry."""

from agentic_observability.cohorts import (
    CohortClassifier,
    CohortRegistry,
    DEFAULT_COHORTS,
    GREENFIELD,
    DEBUG,
    EXPLORE,
)


class TestCohortRegistry:
    def test_default_cohorts(self):
        registry = CohortRegistry()
        assert len(registry.all()) == 6
        assert "greenfield" in registry.names()
        assert "debug" in registry.names()

    def test_get(self):
        registry = CohortRegistry()
        cohort = registry.get("greenfield")
        assert cohort is not None
        assert cohort.label == "Greenfield Build"

    def test_get_unknown(self):
        registry = CohortRegistry()
        assert registry.get("nonexistent") is None

    def test_register_custom(self):
        from agentic_observability.cohorts import TaskCohort, HealthThresholds
        from agentic_observability.models import IntentDistribution

        registry = CohortRegistry(cohorts=[])
        custom = TaskCohort(
            name="custom",
            label="Custom Task",
            description="A custom task type",
            expected_fingerprint=IntentDistribution(
                observe=0.25, plan=0.25, act=0.25, validate=0.25
            ),
        )
        registry.register(custom)
        assert registry.get("custom") is not None


class TestCohortClassifier:
    def test_rules_based_greenfield(self):
        classifier = CohortClassifier()
        assert classifier.classify("Build a new data pipeline") == "greenfield"

    def test_rules_based_debug(self):
        classifier = CohortClassifier()
        assert classifier.classify("Fix the failing tests") == "debug"

    def test_rules_based_explore(self):
        classifier = CohortClassifier()
        assert classifier.classify("What tables does the API expose?") == "explore"

    def test_rules_based_modify(self):
        classifier = CohortClassifier()
        assert classifier.classify("Add a column to the existing table") == "modify"

    def test_rules_based_validate(self):
        classifier = CohortClassifier()
        assert classifier.classify("Run the full test suite and verify results") == "validate_qa"

    def test_agent_self_report_priority(self):
        classifier = CohortClassifier()
        # Even though prompt matches debug keywords, self-report wins
        result = classifier.classify("Fix the broken pipeline", agent_self_report="greenfield")
        assert result == "greenfield"

    def test_llm_classifier_priority(self):
        def mock_llm(prompt: str) -> str:
            return "orchestrate"

        classifier = CohortClassifier(llm_classifier=mock_llm)
        result = classifier.classify("Build a simple page")
        assert result == "orchestrate"

    def test_default_fallback(self):
        classifier = CohortClassifier()
        # Ambiguous prompt falls back to default ("modify")
        result = classifier.classify("do the thing")
        assert result == "modify"


class TestCohortFingerprints:
    def test_fingerprints_sum_to_one(self):
        for cohort in DEFAULT_COHORTS:
            total = sum(cohort.expected_fingerprint.as_vector())
            assert abs(total - 1.0) < 0.01, f"{cohort.name} fingerprint sums to {total}"

    def test_expected_call_ranges_valid(self):
        for cohort in DEFAULT_COHORTS:
            lo, hi = cohort.expected_call_range
            assert lo < hi, f"{cohort.name}: {lo} >= {hi}"
            assert lo > 0
