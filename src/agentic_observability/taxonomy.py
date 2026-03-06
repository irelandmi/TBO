"""
Tool Call Taxonomy — Intent, Phase, and Scope classifications.

Every tool call is classified along three dimensions:
  Intent (what), Phase (when), and Scope (where).

The triple (Intent, Phase, Scope) is the atomic unit of analysis.
"""

from __future__ import annotations

import enum


class Intent(enum.Enum):
    """What is the call trying to accomplish?

    Six mutually exclusive categories. Every tool call maps to exactly one.
    """

    OBSERVE = "observe"
    """Gathering information without side effects."""

    PLAN = "plan"
    """Reasoning about what to do next."""

    ACT = "act"
    """Mutating state in the world."""

    VALIDATE = "validate"
    """Checking whether a previous action achieved its intended goal."""

    DELEGATE = "delegate"
    """Handing work to another agent, subprocess, or human."""

    REPORT = "report"
    """Communicating results back to the caller or user."""


class Phase(enum.Enum):
    """When in the lifecycle does this call occur?

    Phases are ordered linearly. The same intent can appear in multiple
    phases — the combination reveals behavioral patterns.
    """

    DISCOVERY = "discovery"
    """Understanding the problem space. Order: 1."""

    PLANNING = "planning"
    """Designing the approach. Order: 2."""

    EXECUTION = "execution"
    """Performing the work. Order: 3."""

    VERIFICATION = "verification"
    """Checking that everything works. Order: 4."""

    DELIVERY = "delivery"
    """Communicating results. Order: 5."""

    @property
    def order(self) -> int:
        return {
            Phase.DISCOVERY: 1,
            Phase.PLANNING: 2,
            Phase.EXECUTION: 3,
            Phase.VERIFICATION: 4,
            Phase.DELIVERY: 5,
        }[self]

    @property
    def typical_intents(self) -> list[Intent]:
        return {
            Phase.DISCOVERY: [Intent.OBSERVE, Intent.PLAN, Intent.DELEGATE],
            Phase.PLANNING: [Intent.PLAN, Intent.OBSERVE],
            Phase.EXECUTION: [Intent.ACT, Intent.OBSERVE, Intent.VALIDATE],
            Phase.VERIFICATION: [Intent.VALIDATE, Intent.OBSERVE],
            Phase.DELIVERY: [Intent.REPORT, Intent.ACT],
        }[self]


class Scope(enum.Enum):
    """What boundary does the call cross?

    Important for latency analysis, failure modes, and security auditing.
    """

    INTERNAL = "internal"
    """Operations on the agent's own memory/state. Low latency, low risk."""

    LOCAL = "local"
    """Operations on the local filesystem/processes. Low latency, low risk."""

    EXTERNAL = "external"
    """Operations crossing a network boundary. Variable latency, medium risk."""

    INTERAGENT = "interagent"
    """Communication between agents. Variable latency, medium risk."""

    @property
    def latency_profile(self) -> str:
        return {
            Scope.INTERNAL: "low",
            Scope.LOCAL: "low",
            Scope.EXTERNAL: "variable",
            Scope.INTERAGENT: "variable",
        }[self]

    @property
    def failure_risk(self) -> str:
        return {
            Scope.INTERNAL: "low",
            Scope.LOCAL: "low",
            Scope.EXTERNAL: "medium",
            Scope.INTERAGENT: "medium",
        }[self]
