"""
Drift Detection — comparing actual behavior against cohort baselines.

Strips away prompt-driven variation to reveal only agent-driven behavioral
changes through residual computation and multiple detection methods.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any

from agentic_observability.cohorts import CohortRegistry, TaskCohort
from agentic_observability.models import IntentDistribution, ToolCallRecord


@dataclass
class ResidualResult:
    """Result of a residual computation between actual and expected distributions."""

    cohort_name: str
    actual: IntentDistribution
    expected: IntentDistribution
    residual: dict[str, float] = field(default_factory=dict)
    magnitude: float = 0.0
    cosine_similarity: float = 1.0

    @property
    def severity(self) -> str:
        """Interpret the residual magnitude."""
        if self.magnitude < 0.05:
            return "low"
        elif self.magnitude <= 0.12:
            return "medium"
        else:
            return "high"

    def per_intent_alerts(self) -> dict[str, str]:
        """Check per-intent thresholds and return any alerts."""
        thresholds = {
            "validate": ("drop", -0.08),
            "act": ("surge", 0.12),
            "observe": ("drop", -0.10),
            "delegate": ("spike", 0.15),
        }
        alerts: dict[str, str] = {}
        for intent, (direction, threshold) in thresholds.items():
            val = self.residual.get(intent, 0.0)
            if direction == "drop" and val < threshold:
                alerts[intent] = f"{intent}_{direction}: {val:.3f} (threshold: {threshold})"
            elif direction in ("surge", "spike") and val > threshold:
                alerts[intent] = f"{intent}_{direction}: {val:.3f} (threshold: {threshold})"
        return alerts


def _cosine_similarity(a: list[float], b: list[float]) -> float:
    """Compute cosine similarity between two vectors."""
    dot = sum(x * y for x, y in zip(a, b))
    mag_a = math.sqrt(sum(x * x for x in a))
    mag_b = math.sqrt(sum(x * x for x in b))
    if mag_a == 0 or mag_b == 0:
        return 0.0
    return dot / (mag_a * mag_b)


def _l2_norm(values: list[float]) -> float:
    """Compute L2 norm (Euclidean magnitude) of a vector."""
    return math.sqrt(sum(v * v for v in values))


class DriftDetector:
    """Detects behavioral drift by comparing actual behavior to cohort baselines.

    Supports multiple detection methods:
    - Cosine similarity (shape changes)
    - Residual magnitude (total deviation)
    - Per-intent monitoring (specific pathological patterns)
    - Ratio guards (leading indicators)
    """

    def __init__(
        self,
        registry: CohortRegistry | None = None,
        cosine_threshold: float = 0.985,
        residual_threshold: float = 0.12,
        alert_after_consecutive: int = 3,
    ) -> None:
        self.registry = registry or CohortRegistry()
        self.cosine_threshold = cosine_threshold
        self.residual_threshold = residual_threshold
        self.alert_after_consecutive = alert_after_consecutive
        # Track consecutive elevated residuals per cohort
        self._consecutive_elevated: dict[str, list[float]] = {}

    def compute_residual(
        self,
        records: list[ToolCallRecord],
        cohort_name: str,
    ) -> ResidualResult:
        """Compute the residual between actual and expected intent distributions.

        Args:
            records: Tool call records from a single run.
            cohort_name: Name of the task cohort for baseline comparison.

        Returns:
            ResidualResult with magnitude, cosine similarity, and per-intent residuals.
        """
        cohort = self.registry.get(cohort_name)
        if cohort is None:
            raise ValueError(f"Unknown cohort: {cohort_name}")

        actual = IntentDistribution.from_records(records)
        expected = cohort.expected_fingerprint

        actual_vec = actual.as_vector()
        expected_vec = expected.as_vector()

        # Per-intent residual
        residual_vec = [a - e for a, e in zip(actual_vec, expected_vec)]
        intent_names = ["observe", "plan", "act", "validate", "delegate", "report"]
        residual_dict = dict(zip(intent_names, residual_vec))

        magnitude = _l2_norm(residual_vec)
        cosine = _cosine_similarity(actual_vec, expected_vec)

        return ResidualResult(
            cohort_name=cohort_name,
            actual=actual,
            expected=expected,
            residual=residual_dict,
            magnitude=magnitude,
            cosine_similarity=cosine,
        )

    def check_drift(
        self,
        records: list[ToolCallRecord],
        cohort_name: str,
    ) -> dict[str, Any]:
        """Run all drift detection methods and return a combined report.

        Returns a dict with:
        - residual: ResidualResult
        - is_anomaly: bool
        - is_drift: bool
        - cosine_alert: bool
        - per_intent_alerts: dict
        - ratio_alerts: dict
        - consecutive_count: int
        """
        result = self.compute_residual(records, cohort_name)
        cohort = self.registry.get(cohort_name)
        assert cohort is not None

        # Track consecutive elevated residuals
        if cohort_name not in self._consecutive_elevated:
            self._consecutive_elevated[cohort_name] = []

        history = self._consecutive_elevated[cohort_name]
        if result.magnitude > self.residual_threshold:
            history.append(result.magnitude)
        else:
            history.clear()

        is_drift = len(history) >= self.alert_after_consecutive
        is_anomaly = result.magnitude > self.residual_threshold and not is_drift

        # Cosine similarity check
        cosine_alert = result.cosine_similarity < self.cosine_threshold

        # Per-intent alerts
        per_intent_alerts = result.per_intent_alerts()

        # Ratio guards
        ratio_alerts = self._check_ratios(records, cohort)

        return {
            "residual": result,
            "is_anomaly": is_anomaly,
            "is_drift": is_drift,
            "cosine_alert": cosine_alert,
            "per_intent_alerts": per_intent_alerts,
            "ratio_alerts": ratio_alerts,
            "consecutive_count": len(history),
        }

    def _check_ratios(
        self,
        records: list[ToolCallRecord],
        cohort: TaskCohort,
    ) -> dict[str, str]:
        """Check ratio guards against cohort thresholds."""
        from agentic_observability.taxonomy import Intent

        alerts: dict[str, str] = {}
        counts = {i: 0 for i in Intent}
        for r in records:
            counts[r.intent] += 1

        act_count = counts[Intent.ACT]
        validate_count = counts[Intent.VALIDATE]
        observe_count = counts[Intent.OBSERVE]
        delegate_count = counts[Intent.DELEGATE]
        total = len(records)

        # Validate:Act ratio
        if act_count > 0:
            va_ratio = validate_count / act_count
            if va_ratio < cohort.health_thresholds.min_validate_act_ratio:
                alerts["validate_act_ratio"] = (
                    f"V:A ratio {va_ratio:.2f} below threshold "
                    f"{cohort.health_thresholds.min_validate_act_ratio}"
                )

        # Observe percentage
        if total > 0:
            obs_pct = observe_count / total
            if obs_pct < cohort.health_thresholds.min_observe_pct:
                alerts["observe_pct"] = (
                    f"Observe {obs_pct:.2f} below threshold "
                    f"{cohort.health_thresholds.min_observe_pct}"
                )

        # Delegate percentage
        if total > 0:
            del_pct = delegate_count / total
            if del_pct > cohort.health_thresholds.max_delegate_pct:
                alerts["delegate_pct"] = (
                    f"Delegate {del_pct:.2f} above threshold "
                    f"{cohort.health_thresholds.max_delegate_pct}"
                )

        return alerts

    def reset_history(self, cohort_name: str | None = None) -> None:
        """Reset consecutive residual tracking."""
        if cohort_name:
            self._consecutive_elevated.pop(cohort_name, None)
        else:
            self._consecutive_elevated.clear()
