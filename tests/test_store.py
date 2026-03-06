"""Tests for the storage layer — event store and materialized views."""

from agentic_observability.models import IntentDistribution, SessionHealth
from agentic_observability.segmentation import SessionSegmenter
from agentic_observability.store import InMemoryEventStore, MaterializedViewManager
from agentic_observability.taxonomy import Intent, Phase

from tests.helpers import make_record, make_greenfield_run


class TestInMemoryEventStore:
    def test_append_and_count(self):
        store = InMemoryEventStore()
        r = make_record()
        store.append(r)
        assert store.count() == 1

    def test_append_batch(self):
        store = InMemoryEventStore()
        records = [make_record() for _ in range(5)]
        store.append_batch(records)
        assert store.count() == 5

    def test_get_session(self):
        store = InMemoryEventStore()
        store.append(make_record(session_id="s1"))
        store.append(make_record(session_id="s2"))
        store.append(make_record(session_id="s1"))

        results = store.get_session("s1")
        assert len(results) == 2
        assert all(r.session_id == "s1" for r in results)

    def test_get_by_agent(self):
        store = InMemoryEventStore()
        store.append(make_record(agent_id="a1"))
        store.append(make_record(agent_id="a2"))
        store.append(make_record(agent_id="a1"))

        results = store.get_by_agent("a1")
        assert len(results) == 2

    def test_query_filters(self):
        store = InMemoryEventStore()
        store.append(make_record(intent=Intent.OBSERVE, phase=Phase.DISCOVERY, session_id="s1"))
        store.append(make_record(intent=Intent.ACT, phase=Phase.EXECUTION, session_id="s1"))
        store.append(make_record(intent=Intent.OBSERVE, phase=Phase.EXECUTION, session_id="s1"))

        obs = store.query(intent=Intent.OBSERVE)
        assert len(obs) == 2

        exec_obs = store.query(intent=Intent.OBSERVE, phase=Phase.EXECUTION)
        assert len(exec_obs) == 1

    def test_query_limit(self):
        store = InMemoryEventStore()
        for _ in range(20):
            store.append(make_record())
        results = store.query(limit=5)
        assert len(results) == 5

    def test_save_and_get_chapters(self):
        store = InMemoryEventStore()
        records = make_greenfield_run()
        seg = SessionSegmenter()
        chapters = seg.segment_session(records, "s1")

        for ch in chapters:
            store.save_chapter(ch)

        retrieved = store.get_chapters("s1")
        assert len(retrieved) == len(chapters)

    def test_save_and_get_session_health(self):
        store = InMemoryEventStore()
        health = SessionHealth(session_id="s1", total_chapters=3)
        store.save_session_health(health)

        retrieved = store.get_session_health("s1")
        assert retrieved is not None
        assert retrieved.total_chapters == 3

    def test_count_by_session(self):
        store = InMemoryEventStore()
        store.append(make_record(session_id="s1"))
        store.append(make_record(session_id="s1"))
        store.append(make_record(session_id="s2"))

        assert store.count("s1") == 2
        assert store.count("s2") == 1
        assert store.count() == 3

    def test_clear(self):
        store = InMemoryEventStore()
        store.append(make_record())
        store.clear()
        assert store.count() == 0


class TestMaterializedViewManager:
    def test_run_summary(self):
        store = InMemoryEventStore()
        records = make_greenfield_run()
        store.append_batch(records)

        manager = MaterializedViewManager(store)
        summary = manager.refresh_run_summary("session-1", "greenfield")

        assert summary.total_calls == len(records)
        assert summary.cohort == "greenfield"
        assert summary.validate_act_ratio > 0

    def test_cohort_baseline_update(self):
        store = InMemoryEventStore()
        manager = MaterializedViewManager(store)

        fp1 = IntentDistribution(observe=0.3, plan=0.1, act=0.2, validate=0.2, delegate=0.1, report=0.1)
        view = manager.update_cohort_baseline("greenfield", fp1)
        assert view.sample_count == 1
        assert view.fingerprint.observe == 0.3

        fp2 = IntentDistribution(observe=0.4, plan=0.1, act=0.2, validate=0.2, delegate=0.05, report=0.05)
        view = manager.update_cohort_baseline("greenfield", fp2, alpha=0.5)
        assert view.sample_count == 2
        # Blended: 0.5 * 0.4 + 0.5 * 0.3 = 0.35
        assert abs(view.fingerprint.observe - 0.35) < 0.001

    def test_get_run_summaries_by_cohort(self):
        store = InMemoryEventStore()
        records = make_greenfield_run()
        store.append_batch(records)

        manager = MaterializedViewManager(store)
        manager.refresh_run_summary("session-1", "greenfield")
        manager.refresh_run_summary("session-1", "debug")

        greenfield_summaries = manager.get_run_summaries("greenfield")
        assert len(greenfield_summaries) == 1

        all_summaries = manager.get_run_summaries()
        assert len(all_summaries) == 2
