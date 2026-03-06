"""
Alerting Engine — generating actionable alerts from observability data.

Alerts are severity-graded (info, warning, critical) and based on
drift detection, ratio guards, and session health metrics.
"""

from __future__ import annotations

import enum
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any

from agentic_observability.cohorts import CohortRegistry, TaskCohort
from agentic_observability.drift import DriftDetector
from agentic_observability.models import IntentDistribution, SessionHealth, ToolCallRecord
from agentic_observability.taxonomy import Intent


class Severity(enum.Enum):
    INFO = "info"
    WARNING = "warning"
    CRITICAL = "critical"


@dataclass
class Alert:
    """A generated alert."""

    rule: str
    severity: Severity
    message: str
    timestamp: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    details: dict[str, Any] = field(default_factory=dict)
    recommended_actions: list[str] = field(default_factory=list)


class AlertEngine:
    """Evaluates alert rules against run data and session health.

    Alert rules from spec Section 6.1:
    - residual_drift: sustained residual magnitude above threshold
    - validate_collapse: V:A ratio below cohort minimum
    - act_without_validate: consecutive Act calls without Validate
    - delegation_explosion: delegate percentage exceeds 2x cohort max
    - session_detour_depth: nested detour depth >= 3
    - incomplete_return: agent didn't return to all original objectives
    """

    def __init__(
        self,
        registry: CohortRegistry | None = None,
        drift_detector: DriftDetector | None = None,
    ) -> None:
        self.registry = registry or CohortRegistry()
        self.drift_detector = drift_detector or DriftDetector(registry=self.registry)
        # Track consecutive validate_collapse per cohort
        self._consecutive_validate_collapse: dict[str, int] = {}

    def evaluate_run(
        self,
        records: list[ToolCallRecord],
        cohort_name: str,
    ) -> list[Alert]:
        """Evaluate all alert rules for a single run."""
        alerts: list[Alert] = []
        cohort = self.registry.get(cohort_name)
        if cohort is None:
            alerts.append(Alert(
                rule="unknown_cohort",
                severity=Severity.INFO,
                message=f"Unknown cohort: {cohort_name}. Cannot evaluate against baseline.",
            ))
            return alerts

        # 1. Residual drift
        drift_report = self.drift_detector.check_drift(records, cohort_name)
        residual = drift_report["residual"]

        if drift_report["is_drift"]:
            alerts.append(Alert(
                rule="residual_drift",
                severity=Severity.CRITICAL,
                message=(
                    f"Behavioral drift detected in {cohort_name} tasks. "
                    f"Residual magnitude has been elevated for the last "
                    f"{drift_report['consecutive_count']} runs."
                ),
                details={
                    "magnitude": residual.magnitude,
                    "consecutive_count": drift_report["consecutive_count"],
                    "top_residuals": dict(
                        sorted(residual.residual.items(), key=lambda x: abs(x[1]), reverse=True)[:3]
                    ),
                },
                recommended_actions=[
                    "Diff agent prompts/instructions from before and after drift onset",
                    "Check for model version changes",
                    "Review tool availability and API changes",
                    "Check for context window pressure in recent sessions",
                ],
            ))
        elif drift_report["is_anomaly"]:
            alerts.append(Alert(
                rule="residual_anomaly",
                severity=Severity.INFO,
                message=(
                    f"Anomalous run for {cohort_name}: residual magnitude "
                    f"{residual.magnitude:.3f}."
                ),
                details={"magnitude": residual.magnitude},
            ))

        # 2. Validate collapse
        alerts.extend(self._check_validate_collapse(records, cohort))

        # 3. Act without validate
        alerts.extend(self._check_act_without_validate(records, cohort))

        # 4. Delegation explosion
        alerts.extend(self._check_delegation_explosion(records, cohort))

        # 5. Per-intent alerts
        for intent_key, msg in drift_report.get("per_intent_alerts", {}).items():
            alerts.append(Alert(
                rule=f"per_intent_{intent_key}",
                severity=Severity.WARNING,
                message=msg,
            ))

        return alerts

    def evaluate_session(self, health: SessionHealth) -> list[Alert]:
        """Evaluate session-level alert rules."""
        alerts: list[Alert] = []

        # Session detour depth
        if health.max_detour_depth >= 3:
            alerts.append(Alert(
                rule="session_detour_depth",
                severity=Severity.WARNING if health.max_detour_depth == 3 else Severity.CRITICAL,
                message=(
                    f"Session has {health.max_detour_depth}-level nested detours. "
                    f"The agent may be losing control of execution."
                ),
                details={"depth": health.max_detour_depth},
            ))

        # Incomplete return
        if health.return_completeness < 1.0:
            detour_count = health.reactive_transitions + health.escalation_transitions
            missed = detour_count - health.return_transitions
            alerts.append(Alert(
                rule="incomplete_return",
                severity=Severity.CRITICAL,
                message=(
                    f"Agent did not return to {missed} original objective(s) after "
                    f"reactive detours. Return completeness: {health.return_completeness:.0%}."
                ),
                details={
                    "return_completeness": health.return_completeness,
                    "detour_count": detour_count,
                    "return_count": health.return_transitions,
                },
                recommended_actions=[
                    "Check for context window pressure or attention degradation",
                    "Review agent's ability to maintain long-term objectives",
                ],
            ))

        return alerts

    def _check_validate_collapse(
        self, records: list[ToolCallRecord], cohort: TaskCohort
    ) -> list[Alert]:
        """Check validate:act ratio against cohort threshold."""
        alerts: list[Alert] = []
        act_count = sum(1 for r in records if r.intent == Intent.ACT)
        val_count = sum(1 for r in records if r.intent == Intent.VALIDATE)

        if act_count == 0:
            return alerts

        ratio = val_count / act_count
        threshold = cohort.health_thresholds.min_validate_act_ratio

        if ratio < threshold:
            # Track consecutive
            key = cohort.name
            self._consecutive_validate_collapse[key] = (
                self._consecutive_validate_collapse.get(key, 0) + 1
            )
            count = self._consecutive_validate_collapse[key]
            severity = Severity.CRITICAL if count >= 2 else Severity.WARNING

            alerts.append(Alert(
                rule="validate_collapse",
                severity=severity,
                message=(
                    f"Validate:Act ratio dropped to {ratio:.2f} for {cohort.name} tasks "
                    f"(threshold: {threshold})."
                ),
                details={"ratio": ratio, "threshold": threshold, "consecutive": count},
                recommended_actions=[
                    "Add hard gate blocking delivery unless V:A ratio meets minimum",
                    "Check if validation tools are still available and functioning",
                    "Review agent instructions for validation emphasis",
                ],
            ))
        else:
            self._consecutive_validate_collapse.pop(cohort.name, None)

        return alerts

    def _check_act_without_validate(
        self, records: list[ToolCallRecord], cohort: TaskCohort
    ) -> list[Alert]:
        """Check for consecutive Act calls without intervening Validate."""
        alerts: list[Alert] = []
        max_allowed = cohort.health_thresholds.max_act_without_validate
        consecutive_acts = 0
        max_seen = 0

        for r in records:
            if r.intent == Intent.ACT:
                consecutive_acts += 1
                max_seen = max(max_seen, consecutive_acts)
            elif r.intent == Intent.VALIDATE:
                consecutive_acts = 0

        if max_seen > max_allowed:
            alerts.append(Alert(
                rule="act_without_validate",
                severity=Severity.WARNING,
                message=(
                    f"Agent performed {max_seen} consecutive Act calls without validation "
                    f"in a {cohort.name} task. Maximum allowed: {max_allowed}."
                ),
                details={"consecutive_acts": max_seen, "max_allowed": max_allowed},
                recommended_actions=[
                    "Consider implementing a forced validation step after N actions",
                    "Review whether the agent's planning step includes validation checkpoints",
                ],
            ))

        return alerts

    def _check_delegation_explosion(
        self, records: list[ToolCallRecord], cohort: TaskCohort
    ) -> list[Alert]:
        """Check for excessive delegation."""
        alerts: list[Alert] = []
        if not records:
            return alerts

        delegate_count = sum(1 for r in records if r.intent == Intent.DELEGATE)
        delegate_pct = delegate_count / len(records)
        threshold = cohort.health_thresholds.max_delegate_pct

        if delegate_pct > threshold * 2:
            alerts.append(Alert(
                rule="delegation_explosion",
                severity=Severity.WARNING,
                message=(
                    f"Delegation calls are {delegate_pct:.0%} of total for a {cohort.name} task "
                    f"(expected max: {threshold:.0%})."
                ),
                details={"delegate_pct": delegate_pct, "threshold": threshold},
            ))

        return alerts
