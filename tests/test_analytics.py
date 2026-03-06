"""Tests for analytics — run and session analytics."""

from agentic_observability.analytics import RunAnalytics, SessionAnalytics
from agentic_observability.models import SessionHealth
from agentic_observability.segmentation import SessionSegmenter
from agentic_observability.taxonomy import Intent, Phase

from tests.helpers import make_record, make_greenfield_run


class TestRunAnalytics:
    def test_trace_timeline(self):
        records = make_greenfield_run()
        analytics = RunAnalytics(records)
        timeline = analytics.trace_timeline()
        assert len(timeline) == len(records)
        assert timeline[0].intent == "observe"

    def test_intent_breakdown(self):
        records = make_greenfield_run()
        analytics = RunAnalytics(records)
        breakdown = analytics.intent_breakdown()
        assert breakdown.total == len(records)
        assert sum(breakdown.counts.values()) == len(records)
        assert all(0 <= v <= 1.0 for v in breakdown.percentages.values())

    def test_phase_timeline(self):
        records = make_greenfield_run()
        analytics = RunAnalytics(records)
        phases = analytics.phase_timeline()
        assert len(phases) > 0
        total_calls = sum(p.call_count for p in phases)
        assert total_calls == len(records)

    def test_phase_intent_heatmap(self):
        records = make_greenfield_run()
        analytics = RunAnalytics(records)
        heatmap = analytics.phase_intent_heatmap()
        # 5 phases * 6 intents = 30 cells
        assert len(heatmap) == 30
        assert all(0 <= cell.intensity <= 1.0 for cell in heatmap)

    def test_agent_profiles(self):
        records = make_greenfield_run()
        analytics = RunAnalytics(records)
        profiles = analytics.agent_profiles()
        assert len(profiles) == 1
        assert profiles[0].agent_id == "agent-1"

    def test_multi_agent_profiles(self):
        records = [
            make_record(Intent.OBSERVE, agent_id="orchestrator", depth=0),
            make_record(Intent.DELEGATE, agent_id="orchestrator", depth=0),
            make_record(Intent.OBSERVE, agent_id="sub-agent", depth=1),
            make_record(Intent.ACT, agent_id="sub-agent", depth=1),
            make_record(Intent.REPORT, agent_id="sub-agent", depth=1),
        ]
        analytics = RunAnalytics(records)
        profiles = analytics.agent_profiles()
        assert len(profiles) == 2
        assert profiles[0].depth == 0  # orchestrator first

    def test_summary(self):
        records = make_greenfield_run()
        analytics = RunAnalytics(records)
        summary = analytics.summary()
        assert summary["total_calls"] == len(records)
        assert summary["agent_count"] == 1
        assert "intent_distribution" in summary


class TestSessionAnalytics:
    def test_chapter_strip(self):
        records = make_greenfield_run()
        seg = SessionSegmenter()
        chapters = seg.segment_session(records, "s1")
        health = seg.compute_session_health(chapters, "s1")

        analytics = SessionAnalytics(chapters, health)
        strip = analytics.chapter_strip()
        assert len(strip) == len(chapters)
        assert "label" in strip[0]
        assert "intent_distribution" in strip[0]

    def test_transition_analysis(self):
        records = make_greenfield_run()
        seg = SessionSegmenter()
        chapters = seg.segment_session(records, "s1")
        health = seg.compute_session_health(chapters, "s1")

        analytics = SessionAnalytics(chapters, health)
        analysis = analytics.transition_analysis()
        assert "transitions" in analysis
        assert "health" in analysis
        assert "status" in analysis["health"]

    def test_summary(self):
        records = make_greenfield_run()
        seg = SessionSegmenter()
        chapters = seg.segment_session(records, "s1")
        health = seg.compute_session_health(chapters, "s1")

        analytics = SessionAnalytics(chapters, health)
        summary = analytics.summary()
        assert summary["session_id"] == "s1"
        assert summary["total_chapters"] >= 1
