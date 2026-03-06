"""
Guardrails Engine — active enforcement of behavioral constraints.

Unlike alerts (which notify), guardrails actively prevent bad behavior
by injecting system messages or blocking execution.
"""

from __future__ import annotations

import enum
from dataclasses import dataclass, field
from typing import Any

from agentic_observability.cohorts import CohortRegistry, TaskCohort
from agentic_observability.models import ToolCallRecord
from agentic_observability.taxonomy import Intent, Phase


class Enforcement(enum.Enum):
    HARD_BLOCK = "hard_block"
    SOFT_BLOCK = "soft_block"
    WARNING = "warning"


@dataclass
class Violation:
    """A guardrail violation detected during execution."""

    guardrail: str
    enforcement: Enforcement
    message: str
    details: dict[str, Any] = field(default_factory=dict)

    @property
    def should_block(self) -> bool:
        return self.enforcement in (Enforcement.HARD_BLOCK, Enforcement.SOFT_BLOCK)


class GuardrailEngine:
    """Real-time guardrail enforcement during agent execution.

    Guardrails from spec Section 6.2:
    - validate_gate: Block delivery unless sufficient validation occurred
    - act_rate_limit: Force Observe/Validate after N consecutive Acts
    - phase_completeness: Warn if phases are skipped
    - delegation_budget: Per-cohort limit on delegate calls
    - residual_circuit_breaker: Halt on sustained extreme drift
    """

    def __init__(self, registry: CohortRegistry | None = None) -> None:
        self.registry = registry or CohortRegistry()
        self._consecutive_acts: int = 0
        self._residual_breaker_history: dict[str, list[float]] = {}

    def check_before_call(
        self,
        proposed_intent: Intent,
        records_so_far: list[ToolCallRecord],
        cohort_name: str,
    ) -> Violation | None:
        """Check guardrails before allowing a tool call.

        Returns a Violation if the call should be blocked, None if allowed.
        """
        cohort = self.registry.get(cohort_name)
        if cohort is None:
            return None

        # act_rate_limit: After N consecutive Act calls, force Observe/Validate
        if proposed_intent == Intent.ACT:
            act_count = self._count_trailing_acts(records_so_far)
            max_allowed = cohort.health_thresholds.max_act_without_validate
            if act_count >= max_allowed:
                return Violation(
                    guardrail="act_rate_limit",
                    enforcement=Enforcement.SOFT_BLOCK,
                    message=(
                        f"You've made {act_count} changes without verifying. "
                        f"Please check your work before continuing."
                    ),
                    details={"consecutive_acts": act_count, "max_allowed": max_allowed},
                )

        # delegation_budget: Per-cohort limit on delegate calls
        if proposed_intent == Intent.DELEGATE:
            total = len(records_so_far) + 1
            delegate_count = sum(1 for r in records_so_far if r.intent == Intent.DELEGATE) + 1
            delegate_pct = delegate_count / total
            if delegate_pct > cohort.health_thresholds.max_delegate_pct:
                return Violation(
                    guardrail="delegation_budget",
                    enforcement=Enforcement.SOFT_BLOCK,
                    message=(
                        f"Delegation budget exceeded ({delegate_pct:.0%} vs "
                        f"{cohort.health_thresholds.max_delegate_pct:.0%} max). "
                        f"Consider handling the work directly."
                    ),
                    details={
                        "delegate_pct": delegate_pct,
                        "threshold": cohort.health_thresholds.max_delegate_pct,
                    },
                )

        return None

    def check_before_delivery(
        self,
        records: list[ToolCallRecord],
        cohort_name: str,
    ) -> Violation | None:
        """Check the validate_gate before allowing delivery phase.

        Returns a Violation if validation is insufficient.
        """
        cohort = self.registry.get(cohort_name)
        if cohort is None:
            return None

        # Count execution-phase act calls and validation calls
        exec_acts = sum(
            1 for r in records
            if r.intent == Intent.ACT and r.phase in (Phase.EXECUTION,)
        )
        validation_calls = sum(
            1 for r in records
            if r.intent == Intent.VALIDATE
            and r.phase in (Phase.EXECUTION, Phase.VERIFICATION)
        )

        if exec_acts == 0:
            return None

        ratio = validation_calls / exec_acts
        threshold = cohort.health_thresholds.min_validate_act_ratio

        if ratio < threshold:
            return Violation(
                guardrail="validate_gate",
                enforcement=Enforcement.HARD_BLOCK,
                message=(
                    f"Validation is insufficient. V:A ratio is {ratio:.2f} "
                    f"(minimum: {threshold}). Please run tests and verify your "
                    f"changes before reporting completion."
                ),
                details={"ratio": ratio, "threshold": threshold},
            )

        return None

    def check_phase_completeness(
        self,
        records: list[ToolCallRecord],
    ) -> Violation | None:
        """Warn if the run skipped too many phases."""
        phases_seen = {r.phase for r in records}
        if len(phases_seen) < 4:
            return Violation(
                guardrail="phase_completeness",
                enforcement=Enforcement.WARNING,
                message=(
                    f"Run only touched {len(phases_seen)} of 5 phases: "
                    f"{[p.value for p in phases_seen]}. Consider whether "
                    f"Discovery or Verification phases were needed."
                ),
                details={
                    "phases_seen": [p.value for p in phases_seen],
                    "phases_count": len(phases_seen),
                },
            )
        return None

    def check_residual_circuit_breaker(
        self,
        cohort_name: str,
        residual_magnitude: float,
        threshold: float = 0.15,
        max_consecutive: int = 3,
    ) -> Violation | None:
        """Circuit breaker: halt on sustained extreme drift."""
        if cohort_name not in self._residual_breaker_history:
            self._residual_breaker_history[cohort_name] = []

        history = self._residual_breaker_history[cohort_name]
        if residual_magnitude > threshold:
            history.append(residual_magnitude)
        else:
            history.clear()

        if len(history) >= max_consecutive:
            return Violation(
                guardrail="residual_circuit_breaker",
                enforcement=Enforcement.HARD_BLOCK,
                message=(
                    f"Circuit breaker tripped: residual magnitude > {threshold} for "
                    f"{len(history)} consecutive {cohort_name} runs. "
                    f"Automated execution halted. Human approval required."
                ),
                details={
                    "consecutive_count": len(history),
                    "magnitudes": list(history),
                },
            )
        return None

    def reset(self) -> None:
        """Reset all guardrail state."""
        self._consecutive_acts = 0
        self._residual_breaker_history.clear()

    @staticmethod
    def _count_trailing_acts(records: list[ToolCallRecord]) -> int:
        """Count consecutive Act calls at the end of the record list."""
        count = 0
        for r in reversed(records):
            if r.intent == Intent.ACT:
                count += 1
            else:
                break
        return count
