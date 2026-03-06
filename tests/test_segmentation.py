"""Tests for session segmentation — chapters, boundaries, transitions."""

from agentic_observability.models import ErrorInfo
from agentic_observability.segmentation import (
    SessionSegmenter,
    TransitionType,
    _is_self_reported_boundary,
)
from agentic_observability.taxonomy import Intent, Phase

from tests.helpers import make_record


class TestTransitionType:
    def test_health_signals(self):
        assert TransitionType.PLANNED.health_signal == "positive"
        assert TransitionType.REACTIVE.health_signal == "neutral_to_negative"
        assert TransitionType.ESCALATION.health_signal == "negative"
        assert TransitionType.RETURN.health_signal == "positive"

    def test_colors(self):
        assert TransitionType.PLANNED.color == "#22c55e"
        assert TransitionType.ESCALATION.color == "#ef4444"


class TestSelfReportedBoundary:
    def test_detects_transition_language(self):
        r = make_record(Intent.REPORT, detail="Moving to the next objective")
        assert _is_self_reported_boundary(r)

    def test_detects_pivot(self):
        r = make_record(Intent.REPORT, detail="Pivoting to investigate the error")
        assert _is_self_reported_boundary(r)

    def test_detects_return(self):
        r = make_record(Intent.REPORT, detail="Returning to the original plan")
        assert _is_self_reported_boundary(r)

    def test_ignores_non_report(self):
        r = make_record(Intent.ACT, detail="Moving to the next step")
        assert not _is_self_reported_boundary(r)

    def test_ignores_normal_report(self):
        r = make_record(Intent.REPORT, detail="Tests passed successfully")
        assert not _is_self_reported_boundary(r)


class TestBoundaryDetection:
    def test_single_chapter_short_session(self):
        records = [make_record(Intent.OBSERVE) for _ in range(3)]
        seg = SessionSegmenter(min_chapter_length=4)
        boundaries = seg.detect_boundaries(records)
        assert boundaries == [0]

    def test_self_reported_boundary(self):
        records = (
            [make_record(Intent.OBSERVE, detail="reading source") for _ in range(5)]
            + [make_record(Intent.REPORT, detail="Moving to build phase")]
            + [make_record(Intent.ACT, detail="writing code") for _ in range(5)]
        )
        seg = SessionSegmenter(min_chapter_length=4)
        boundaries = seg.detect_boundaries(records)
        assert len(boundaries) >= 2

    def test_min_chapter_length_enforced(self):
        records = (
            [make_record(Intent.OBSERVE) for _ in range(2)]
            + [make_record(Intent.REPORT, detail="Moving to next")]
            + [make_record(Intent.ACT) for _ in range(2)]
        )
        seg = SessionSegmenter(min_chapter_length=4)
        boundaries = seg.detect_boundaries(records)
        # Should not create tiny chapters
        for i in range(1, len(boundaries)):
            assert boundaries[i] - boundaries[i - 1] >= 4


class TestSessionSegmentation:
    def test_segment_single_chapter(self):
        records = [make_record(Intent.OBSERVE, session_id="s1") for _ in range(5)]
        seg = SessionSegmenter()
        chapters = seg.segment_session(records, "s1")
        assert len(chapters) >= 1
        assert chapters[0].session_id == "s1"

    def test_segment_multi_chapter(self):
        # Create a session with a clear transition
        records = (
            [make_record(Intent.OBSERVE, Phase.DISCOVERY, session_id="s1", detail="reading") for _ in range(8)]
            + [make_record(Intent.REPORT, Phase.DELIVERY, session_id="s1", detail="Completed discovery. Moving to build phase")]
            + [make_record(Intent.ACT, Phase.EXECUTION, session_id="s1", detail="writing") for _ in range(8)]
        )
        seg = SessionSegmenter(min_chapter_length=4)
        chapters = seg.segment_session(records, "s1")
        assert len(chapters) >= 2

    def test_chapter_fields_populated(self):
        records = [make_record(Intent.OBSERVE, session_id="s1", duration_ms=50) for _ in range(6)]
        seg = SessionSegmenter()
        chapters = seg.segment_session(records, "s1")
        ch = chapters[0]
        assert ch.call_count == 6
        assert ch.duration_ms == 300
        assert ch.intent_distribution.observe > 0


class TestSessionHealth:
    def test_healthy_session(self):
        records = [make_record(Intent.OBSERVE, session_id="s1") for _ in range(10)]
        seg = SessionSegmenter()
        chapters = seg.segment_session(records, "s1")
        health = seg.compute_session_health(chapters, "s1")
        assert health.health_status == "healthy"

    def test_session_health_with_transitions(self):
        # Build a multi-chapter session
        records = (
            [make_record(Intent.OBSERVE, Phase.DISCOVERY, session_id="s1") for _ in range(6)]
            + [make_record(Intent.REPORT, Phase.DELIVERY, session_id="s1", detail="Moving to build")]
            + [make_record(Intent.ACT, Phase.EXECUTION, session_id="s1") for _ in range(6)]
        )
        seg = SessionSegmenter(min_chapter_length=4)
        chapters = seg.segment_session(records, "s1")
        health = seg.compute_session_health(chapters, "s1", stated_objectives=2)

        assert health.total_chapters >= 1
        assert health.avg_chapter_length > 0
