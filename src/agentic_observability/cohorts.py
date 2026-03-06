"""
Task Cohort System — classifying tasks and defining behavioral baselines.

User prompts heavily influence the expected intent distribution. Cohorts define
per-task-type baselines so we can measure the residual — the gap between what
the agent did vs what it should have done.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any, Callable

from agentic_observability.models import IntentDistribution


@dataclass
class HealthThresholds:
    """Per-cohort thresholds for behavioral health monitoring."""

    min_validate_act_ratio: float = 0.40
    max_act_without_validate: int = 5
    min_observe_pct: float = 0.15
    max_delegate_pct: float = 0.20


@dataclass
class TaskCohort:
    """A task cohort definition with expected behavioral fingerprint.

    Each cohort defines what a healthy agent should look like when executing
    that type of task.
    """

    name: str
    label: str
    description: str
    expected_fingerprint: IntentDistribution
    expected_call_range: tuple[int, int] = (10, 50)
    expected_phases: list[str] = field(default_factory=list)
    health_thresholds: HealthThresholds = field(default_factory=HealthThresholds)
    example_prompts: list[str] = field(default_factory=list)
    keywords: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "label": self.label,
            "description": self.description,
            "expected_fingerprint": self.expected_fingerprint.as_dict(),
            "expected_call_range": list(self.expected_call_range),
            "expected_phases": self.expected_phases,
            "health_thresholds": {
                "min_validate_act_ratio": self.health_thresholds.min_validate_act_ratio,
                "max_act_without_validate": self.health_thresholds.max_act_without_validate,
                "min_observe_pct": self.health_thresholds.min_observe_pct,
                "max_delegate_pct": self.health_thresholds.max_delegate_pct,
            },
        }


# ---------------------------------------------------------------------------
# Default cohort definitions (from spec Section 3.1)
# ---------------------------------------------------------------------------

GREENFIELD = TaskCohort(
    name="greenfield",
    label="Greenfield Build",
    description="Build a new pipeline, schema, integration, or system from scratch.",
    expected_fingerprint=IntentDistribution(
        observe=0.28, plan=0.14, act=0.26, validate=0.16, delegate=0.09, report=0.07
    ),
    expected_call_range=(38, 55),
    expected_phases=["discovery", "planning", "execution", "verification", "delivery"],
    health_thresholds=HealthThresholds(
        min_validate_act_ratio=0.40,
        max_act_without_validate=5,
        min_observe_pct=0.15,
        max_delegate_pct=0.20,
    ),
    keywords=["build", "create", "set up", "new", "from scratch", "implement"],
    example_prompts=[
        "Build a pipeline from Salesforce to the warehouse",
        "Create a new mart for the finance team",
    ],
)

MODIFY = TaskCohort(
    name="modify",
    label="Modify Existing",
    description="Change, extend, or update existing models, schemas, or pipelines.",
    expected_fingerprint=IntentDistribution(
        observe=0.22, plan=0.10, act=0.35, validate=0.20, delegate=0.04, report=0.09
    ),
    expected_call_range=(12, 25),
    expected_phases=["discovery", "execution", "verification", "delivery"],
    health_thresholds=HealthThresholds(
        min_validate_act_ratio=0.45,
        max_act_without_validate=3,
        min_observe_pct=0.10,
        max_delegate_pct=0.10,
    ),
    keywords=["add", "rename", "update", "change", "modify", "extend", "refactor"],
    example_prompts=[
        "Add a currency conversion column to the revenue model",
        "Rename all staging columns to snake_case",
    ],
)

DEBUG = TaskCohort(
    name="debug",
    label="Debug / Fix",
    description="Investigate and resolve failing tests, broken models, or data quality issues.",
    expected_fingerprint=IntentDistribution(
        observe=0.42, plan=0.12, act=0.15, validate=0.22, delegate=0.02, report=0.07
    ),
    expected_call_range=(15, 35),
    expected_phases=["discovery", "execution", "verification", "delivery"],
    health_thresholds=HealthThresholds(
        min_validate_act_ratio=0.80,
        max_act_without_validate=2,
        min_observe_pct=0.30,
        max_delegate_pct=0.08,
    ),
    keywords=["fix", "debug", "broken", "failing", "error", "issue", "investigate", "why"],
    example_prompts=[
        "Why did dim_customers row count drop 40%?",
        "Fix the NULL values in fct_revenue.amount",
    ],
)

EXPLORE = TaskCohort(
    name="explore",
    label="Explore / Analyze",
    description="Profile a data source, investigate schemas, or answer questions about data.",
    expected_fingerprint=IntentDistribution(
        observe=0.52, plan=0.08, act=0.05, validate=0.12, delegate=0.14, report=0.09
    ),
    expected_call_range=(8, 20),
    expected_phases=["discovery", "delivery"],
    health_thresholds=HealthThresholds(
        min_validate_act_ratio=0.50,
        max_act_without_validate=2,
        min_observe_pct=0.35,
        max_delegate_pct=0.25,
    ),
    keywords=["explore", "profile", "what", "how many", "list", "describe", "analyze"],
    example_prompts=[
        "What tables does the Hubspot API expose?",
        "Profile the raw_payments table",
    ],
)

ORCHESTRATE = TaskCohort(
    name="orchestrate",
    label="Multi-Source Orchestration",
    description="Coordinate across multiple data sources, agents, or complex DAGs.",
    expected_fingerprint=IntentDistribution(
        observe=0.20, plan=0.15, act=0.22, validate=0.13, delegate=0.22, report=0.08
    ),
    expected_call_range=(50, 90),
    expected_phases=["discovery", "planning", "execution", "verification", "delivery"],
    health_thresholds=HealthThresholds(
        min_validate_act_ratio=0.35,
        max_act_without_validate=4,
        min_observe_pct=0.10,
        max_delegate_pct=0.35,
    ),
    keywords=["unify", "reconcile", "rebuild", "orchestrate", "coordinate", "full pipeline"],
    example_prompts=[
        "Unify CRM, billing, and product data into a customer 360",
        "Full pipeline rebuild for the new Snowflake warehouse",
    ],
)

VALIDATE_QA = TaskCohort(
    name="validate_qa",
    label="Validation / QA",
    description="End-to-end validation, quality assurance, or documentation generation.",
    expected_fingerprint=IntentDistribution(
        observe=0.18, plan=0.05, act=0.12, validate=0.40, delegate=0.05, report=0.20
    ),
    expected_call_range=(8, 20),
    expected_phases=["verification", "delivery"],
    health_thresholds=HealthThresholds(
        min_validate_act_ratio=2.00,
        max_act_without_validate=2,
        min_observe_pct=0.08,
        max_delegate_pct=0.10,
    ),
    keywords=["validate", "test", "qa", "check", "verify", "documentation", "report"],
    example_prompts=[
        "Run full test suite and report any issues",
        "Generate documentation for the pipeline",
    ],
)

DEFAULT_COHORTS = [GREENFIELD, MODIFY, DEBUG, EXPLORE, ORCHESTRATE, VALIDATE_QA]


class CohortRegistry:
    """Registry of task cohorts with lookup by name."""

    def __init__(self, cohorts: list[TaskCohort] | None = None) -> None:
        self._cohorts: dict[str, TaskCohort] = {}
        for c in cohorts or DEFAULT_COHORTS:
            self.register(c)

    def register(self, cohort: TaskCohort) -> None:
        self._cohorts[cohort.name] = cohort

    def get(self, name: str) -> TaskCohort | None:
        return self._cohorts.get(name)

    def all(self) -> list[TaskCohort]:
        return list(self._cohorts.values())

    def names(self) -> list[str]:
        return list(self._cohorts.keys())


class CohortClassifier:
    """Classifies user prompts into task cohorts.

    Supports three classification methods in order of preference:
    1. Agent self-report (highest accuracy)
    2. LLM classifier (medium cost, high accuracy)
    3. Rules-based keyword matching (zero latency, lower accuracy)
    """

    def __init__(
        self,
        registry: CohortRegistry | None = None,
        llm_classifier: Callable[[str], str] | None = None,
    ) -> None:
        self.registry = registry or CohortRegistry()
        self._llm_classifier = llm_classifier

    def classify(
        self,
        prompt: str,
        agent_self_report: str | None = None,
    ) -> str:
        """Classify a task into a cohort name.

        Args:
            prompt: The user's task prompt.
            agent_self_report: If the agent self-classified, use that directly.

        Returns:
            Cohort name string.
        """
        # Priority 1: Agent self-report
        if agent_self_report and self.registry.get(agent_self_report):
            return agent_self_report

        # Priority 2: LLM classifier
        if self._llm_classifier is not None:
            result = self._llm_classifier(prompt)
            if self.registry.get(result):
                return result

        # Priority 3: Rules-based
        return self._rules_based(prompt)

    def _rules_based(self, prompt: str) -> str:
        """Keyword-based classification. Fallback method."""
        lower = prompt.lower()
        best_match = "modify"  # default
        best_score = 0

        for cohort in self.registry.all():
            score = 0
            for kw in cohort.keywords:
                if re.search(r"\b" + re.escape(kw) + r"\b", lower):
                    score += 1
            if score > best_score:
                best_score = score
                best_match = cohort.name

        return best_match
